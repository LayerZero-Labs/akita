use super::*;
use akita_constant_time::run_secret;
use akita_error::checked::ceil_log2;
use akita_types::zk::ImageCompression;
use akita_zk_common::absorb_sigma_statement;

use crate::completion::SharedCompletionCoordinates;
use crate::profile::Stopwatch;

use crate::gaussian::transport::{accept, start, TransportSampler};
use crate::gaussian::{SamplerPlan, SecretRng};
use zeroize::Zeroize;
mod nonce;

mod secret;
use crate::secret::{wipe_fields, SecretFields};
use secret::{SecretRing, SecretRings};

/// Sigma attempt count and subphase timings, summed across attempts in
/// nanoseconds. The prover records them only with the `profiling` feature.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SigmaTimings {
    /// Attempts executed before acceptance (`1..=max_attempts`).
    pub attempts: usize,
    /// ChaCha20 coin generation, summed across sampler workers.
    pub coins_ns: u64,
    /// CDT comparisons, summed across sampler workers.
    pub cdt_ns: u64,
    /// Bernoulli correction, summed across sampler workers.
    pub exp_ns: u64,
    /// Linear first-message map.
    pub map_ns: u64,
    /// Quadratic first-message evaluation.
    pub quadratic_ns: u64,
    /// First-message binary encoding.
    pub bin_ns: u64,
    /// First-message commitment and compression.
    pub commit_ns: u64,
    /// Transport, response checks, and accepted quotient.
    pub response_ns: u64,
}

/// Compute `f = opening_matrix * v_full` (`f_res_inner || f_res_outer || f_pad`) on a full Group-0 vector `v_full: &[i32]`.
pub(crate) fn apply_linear_map_n_i32<
    F: Field + CanonicalEncoding,
    E: jolt_field::ExtField<F>,
    const D1: usize,
    const D2: usize,
    const N: usize,
>(
    v_full: &[i32],
    layout: &SigmaWitnessLayout,
    residual: Option<&ResidualCommitmentSetup<F, D1, D2, N>>,
    pad_setup: &PadCommitmentSetup<F, E, D1, D2, N>,
) -> Result<Vec<F>, AkitaError> {
    let mut f = SecretFields::new(Vec::with_capacity(
        layout.f_res_inner_len + layout.f_res_outer_len + layout.f_pad_len,
    ));
    if let Some(a) = residual {
        let block_w_len = a.block_width() * a.ring_dim();
        let block_t_len = a.inner_rank() * a.outer_digits() * a.ring_dim();
        let image_len = a.inner_rank() * a.ring_dim();
        f.resize(layout.f_res_inner_len, F::zero());
        let apply_block = |(blk, dst): (usize, &mut [F])| -> Result<(), AkitaError> {
            let w_start = layout.w_k_offset + blk * block_w_len;
            let t_start = layout.t_hat_res_offset + blk * block_t_len;
            let aw = SecretFields::new(apply_residual(
                a,
                false,
                &v_full[w_start..w_start + block_w_len],
            )?);
            let gt = SecretFields::new(super::residual::apply_g_outer_block(
                a,
                &v_full[t_start..t_start + block_t_len],
            )?);
            for ((dest, &lhs), &rhs) in dst.iter_mut().zip(aw.iter()).zip(gt.iter()) {
                *dest = lhs - rhs;
            }
            Ok(())
        };
        #[cfg(feature = "parallel")]
        if a.live_blocks() > 1 && akita_constant_time::in_secret_pool() {
            use rayon::prelude::*;
            f.par_chunks_exact_mut(image_len)
                .enumerate()
                .try_for_each(apply_block)?;
        } else {
            f.chunks_exact_mut(image_len)
                .enumerate()
                .try_for_each(apply_block)?;
        }
        #[cfg(not(feature = "parallel"))]
        f.chunks_exact_mut(image_len)
            .enumerate()
            .try_for_each(apply_block)?;

        let b_input = &v_full[layout.t_hat_res_offset..layout.pad_offset];
        let b_out = SecretFields::new(apply_residual(a, true, b_input)?);
        f.extend_from_slice(&b_out);
    }
    let v_p = &v_full[layout.pad_offset..layout.pad_offset + layout.pad_len];
    let f_pad = SecretFields::new(apply_a_p(pad_setup, v_p)?);
    f.extend_from_slice(&f_pad);
    Ok(core::mem::take(&mut *f))
}

/// Output of [`prove_sigma`]: accepted wire message, derived public state, and
/// unexpanded Group 0 (`[z]`) + binary Group 1 (`[aux]`) witnesses for completion.
pub struct SigmaProverOutput<F: Field + CanonicalEncoding, E: Field = F> {
    /// Wire proof fragment (`rho_pow_nonce`, `cm(t_fm)`, `attempt_nonce`, lift).
    pub message: SigmaProofMessage<F>,
    /// Compiled residual quadratic `Q_\mu` for the drawn `\rho`.
    pub quadratic: CompiledResidualQuadratic<E>,
    /// Accepted challenge lift `c ∈ R_64`.
    pub lift: ChallengeLift,
    /// Accepted raw Group-0 response `z = y + c s` (length `layout.n_z`).
    pub z: SharedCompletionCoordinates<i32>,
    /// Accepted binary Group-1 auxiliary witness `[aux] ∈ {-1, 0}^{layout.n_aux}`.
    pub aux: SharedCompletionCoordinates<i8>,
    /// Exact polynomial quotient `\theta` (`deg <= 62`, 63 coefficients).
    pub theta: [E; QUOTIENT_THETA_LEN],
    /// First-message witness `first_msg = (f, e0, e1, e2)`.
    pub first_msg: Vec<F>,
    /// Attempt count and time spent in each proving phase.
    #[cfg(feature = "profiling")]
    pub timings: SigmaTimings,
    pub(crate) response_pairs: (SecretRings<E>, SecretRings<E>),
}
impl<F: Field + CanonicalEncoding, E: Field> Drop for SigmaProverOutput<F, E> {
    fn drop(&mut self) {
        wipe_fields(&mut self.theta);
        wipe_fields(&mut self.first_msg);
    }
}

/// Apply the secret matrix kernel to the disjoint strided slices of `Bin(first_msg)`.
fn apply_sliced_first_message<
    F: Field + CanonicalEncoding,
    const D: usize,
    const D1: usize,
    const D2: usize,
    const N: usize,
    const S: usize,
>(
    setup: &FirstMessageCommitSetup<F, D, D1, D2, N, S>,
    bin_first_msg: &[i8],
    slice: &mut [i8],
    t_fm: &mut [F],
) -> Result<(), AkitaError> {
    if bin_first_msg.len() != setup.bin_first_msg_len() {
        return Err(AkitaError::InvalidSize {
            expected: setup.bin_first_msg_len(),
            actual: bin_first_msg.len(),
        });
    }
    let expected_image_len = FirstMessageCommitSetup::<F, D, D1, D2, N, S>::IMAGE_LEN;
    if t_fm.len() != expected_image_len {
        return Err(AkitaError::InvalidSize {
            expected: expected_image_len,
            actual: t_fm.len(),
        });
    }
    let slice_len = setup.slice_cols() * D;
    if S != 1 && slice.len() != slice_len {
        return Err(AkitaError::InvalidSize {
            expected: slice_len,
            actual: slice.len(),
        });
    }
    let matrix = setup.a_fm_ntt()?;
    for (s, output) in t_fm.chunks_exact_mut(FIRST_MSG_RANK * D).enumerate() {
        let coords: &[i8] = if S == 1 {
            bin_first_msg
        } else {
            for (dest, src) in slice
                .chunks_exact_mut(D)
                .zip(bin_first_msg.chunks_exact(D).skip(s).step_by(S))
            {
                dest.copy_from_slice(src);
            }
            slice
        };
        let image = SecretFields::new(apply_ring_matrix(
            &matrix.rings,
            FIRST_MSG_RANK,
            setup.slice_cols(),
            &matrix.params,
            coords,
        )?);
        output.copy_from_slice(&image);
    }
    Ok(())
}

/// Precomputes `e2 = Q_\mu(1, s)` and `L s = L r_p` once, then runs up to
/// `params.max_attempts()` Gaussian transport attempts using a
/// non-mutating transcript oracle before committing only the accepted
/// `(cm(t_fm), attempt_nonce, lift)` to `transcript`.
///
/// It first binds the statement with
/// [`akita_zk_common::absorb_sigma_statement`]: the pad setup seed, σ from
/// `params`, the pad payload of `pad_opening` and `residual_commitment`.
///
/// # Errors
///
/// Returns [`AkitaZkProverError::AttemptsExhausted`] if all attempts reject
/// (rerunnable with fresh coins), or a fatal error on invalid inputs/relations.
#[allow(clippy::too_many_arguments)]
pub fn prove_sigma<
    F,
    E,
    T,
    R,
    const D: usize,
    const D1: usize,
    const D2: usize,
    const N: usize,
    const S: usize,
>(
    relation: &ResidualRelation<E>,
    pad_setup: &PadCommitmentSetup<F, E, D1, D2, N>,
    pad_opening: &PadOpening<F, E>,
    residual_setup: Option<&ResidualCommitmentSetup<F, D1, D2, N>>,
    residual_commitment: Option<&ResidualCommitment<F, E>>,
    residual_witness: Option<&ResidualWitness<F>>,
    first_msg_setup: &FirstMessageCommitSetup<F, D, D1, D2, N, S>,
    layout: &SigmaWitnessLayout,
    params: &SigmaParams,
    transcript: &mut T,
    rng: &mut R,
) -> Result<SigmaProverOutput<F, E>, AkitaZkProverError>
where
    F: Field + CanonicalEncoding + Encoding,
    E: jolt_field::ExtField<F> + jolt_field::Unreduced + Encoding,
    T: FieldTranscript<E> + FieldTranscript<ChallengeBytes<24>> + ProverTranscript + Send + Sync,
    R: RngCore + CryptoRng,
{
    let has_residual = residual_setup.is_some();
    if has_residual != residual_commitment.is_some() || has_residual != residual_witness.is_some() {
        return Err(AkitaZkProverError::InvalidParameters(
            "residual setup, commitment, and witness presence must match".into(),
        ));
    }
    if !(1..=DEFAULT_MAX_SIGMA_ATTEMPTS).contains(&params.max_attempts()) {
        return Err(AkitaZkProverError::InvalidParameters(format!(
            "max_attempts must be in 1..={DEFAULT_MAX_SIGMA_ATTEMPTS}"
        )));
    }

    if layout.n_z > params.n_z() || layout.n_z > params.projection_plan().domain_len() {
        return Err(AkitaZkProverError::InvalidParameters(
            "response length exceeds the admitted Gaussian precision budget".into(),
        ));
    }

    if pad_opening.params() != pad_setup.params() {
        return Err(
            AkitaError::InvalidInput("pad opening does not match setup geometry".into()).into(),
        );
    }
    if *layout != SigmaWitnessLayout::compute(residual_setup, pad_setup, first_msg_setup)? {
        return Err(
            AkitaError::InvalidInput("Sigma witness layout does not match setup".into()).into(),
        );
    }
    if let (Some(setup), Some(commitment), Some(witness)) =
        (residual_setup, residual_commitment, residual_witness)
    {
        // Stage 2 pads the point to cover w_k, but cannot exceed the
        // successor's opening capacity, including its padded block index.
        let min_vars = ceil_log2(setup.w_k_len()).ok_or(AkitaError::InvalidProof)?;
        let max_vars = ceil_log2(setup.w_k_padded_len()).ok_or(AkitaError::InvalidProof)?;
        if !(min_vars..=max_vars).contains(&commitment.eval_point_htl.len()) {
            return Err(
                AkitaError::InvalidInput("residual point outside Stage 2 geometry".into()).into(),
            );
        }

        let compression_len = setup
            .u_res_compression()
            .witness_len(setup.outer_image_len())?;
        for (expected, actual) in [
            (setup.w_k_len(), witness.w_k.len()),
            (setup.t_hat_res_len(), witness.t_hat_res.len()),
            (setup.r_res_len(), witness.r_res.len()),
            (compression_len, witness.u_res_compression_witness.len()),
        ] {
            if actual != expected {
                return Err(AkitaError::InvalidSize { expected, actual }.into());
            }
        }
    }

    // Step 1: Draw rho with local PoW pricing.
    let ell = compute_aggregation_ell(relation, pad_setup.params().num_operand_pads)?;
    let rho_pow_bits = aggregation_rho_pow_bits(ell);
    absorb_sigma_statement::<F, E>(
        transcript,
        &pad_setup.seed(),
        params.sigma(),
        &pad_opening.compressed().payload,
        residual_commitment,
    );
    let rho_pow_nonce = transcript
        .public_grind(rho_pow_bits)
        .map_err(|_| AkitaError::InvalidProof)?;
    let rho = FieldTranscript::<E>::challenge_vector(transcript, ell)
        .map_err(|_| AkitaError::InvalidProof)?;
    let quadratic = CompiledResidualQuadratic::compile(relation, pad_setup, has_residual, &rho)?;

    let zero_r64 = CyclotomicRing::<E, CHALLENGE_RING_DIM>::zero();
    let (s_i8, xs_one, ys_one, e2, l_s_ring, _residual_mle_s, witness_satisfies_relation) =
        run_secret(|| {
            // Assemble the exact full residual witness s (in i8 and i32 forms).
            let mut s_i8 = Zeroizing::new(vec![0i8; layout.n_z]);
            if let Some(a_wit) = residual_witness {
                s_i8[layout.w_k_offset..layout.w_k_offset + a_wit.w_k.len()]
                    .copy_from_slice(&a_wit.w_k);
                s_i8[layout.t_hat_res_offset..layout.t_hat_res_offset + a_wit.t_hat_res.len()]
                    .copy_from_slice(&a_wit.t_hat_res);
                s_i8[layout.r_res_offset..layout.r_res_offset + a_wit.r_res.len()]
                    .copy_from_slice(&a_wit.r_res);
            }
            s_i8[layout.pad_offset..layout.pad_offset + layout.pad_len]
                .copy_from_slice(pad_opening.witness_digits());

            let s_i32 = Zeroizing::new(s_i8.iter().map(|&d| i32::from(d)).collect::<Vec<_>>());

            // Precompute witness-only R_64 quantities ONCE before the attempt loop:
            //   e2 = Q_mu(1, s), L s = L r_p, X_p(1, s), Y_p(1, s).
            let one_r64 = CyclotomicRing::<E, CHALLENGE_RING_DIM>::one();
            let residual_mle_s = SecretRing(match (residual_setup, residual_commitment) {
                (Some(a_setup), Some(a_cm)) => eval_residual_mle_r64_i32(
                    a_setup,
                    &a_cm.eval_point_htl,
                    &s_i32[..layout.w_k_padded_len],
                )?,
                _ => zero_r64,
            });

            let pads_s =
                PadRingValues::new(pad_setup, &s_i32[layout.pad_offset..][..layout.pad_len]);
            let mut xs_one = SecretRings(Vec::with_capacity(quadratic.product_pairs.len()));
            let mut ys_one = SecretRings(Vec::with_capacity(quadratic.product_pairs.len()));
            let mut e2 = SecretRing(CyclotomicRing::<E, CHALLENGE_RING_DIM>::from_coefficients(
                {
                    let mut c = [E::zero(); CHALLENGE_RING_DIM];
                    c[0] = quadratic.kappa_const;
                    c
                },
            ));
            for pair in &quadratic.product_pairs {
                let (x_s, y_s) = eval_pair_xy_r64(pair, one_r64, residual_mle_s.0, &pads_s);
                let prod = SecretRing(super::ring::mul_r64(x_s, y_s));
                e2.0 +=
                    CyclotomicRing::from_coefficients(prod.0.coefficients().map(|v| v * pair.mu));
                xs_one.0.push(x_s);
                ys_one.0.push(y_s);
            }
            e2.0 += eval_lambda_tot_r64(&quadratic, residual_mle_s.0, &pads_s);

            let witness_satisfies_relation = e2.0.coefficients()[0].is_zero();
            let l_s_ring = SecretRing(CyclotomicRing::<E, CHALLENGE_RING_DIM>::from_coefficients(
                *pad_opening.cross_term_image(),
            ));
            Ok::<_, AkitaError>((
                s_i8,
                xs_one,
                ys_one,
                e2,
                l_s_ring,
                residual_mle_s,
                witness_satisfies_relation,
            ))
        })
        .map_err(|err| AkitaZkProverError::SecretPool(err.to_string()))??;

    // Report only whether the caller supplied a valid witness for the relation.
    if !witness_satisfies_relation {
        return Err(AkitaZkProverError::Zk(ZkError::InvalidRelation {
            reason: "witness fails residual relation (ct(h) != 0)",
        }));
    }

    let transport =
        run_secret(|| TransportSampler::new(&s_i8, layout.ring_layout(), params.sigma()))
            .map_err(|err| AkitaZkProverError::SecretPool(err.to_string()))??;
    drop(s_i8);
    let sampler = SamplerPlan::for_sigma(f64::from(params.sigma()))?;
    let mut timings = SigmaTimings::default();
    for _ in 0..params.max_attempts() {
        timings.attempts += 1;
        let mut seed = Zeroizing::new([0u8; 32]);
        rng.fill_bytes(&mut *seed);
        let accepted = run_secret(|| -> Result<_, AkitaZkProverError> {
            // Drop the buffered ChaCha coins and key with this attempt.
            let mut attempt_rng = SecretRng::from_seed(&seed);
            // Attempt-local buffers wipe on every exit, including a failed nonce search.
            let mut z = Zeroizing::new(vec![0; layout.n_z]);
            let mut y = Zeroizing::new(vec![0; layout.n_z]);
            let mut bin_first_msg = Zeroizing::new(Vec::new());
            let mut bin_slice = Zeroizing::new(if S == 1 {
                Vec::new()
            } else {
                vec![0i8; first_msg_setup.slice_cols() * D]
            });
            let mut t_fm = SecretFields::new(vec![
                F::zero();
                FirstMessageCommitSetup::<F, D, D1, D2, N, S>::IMAGE_LEN
            ]);
            let c0 = start::sample(&mut attempt_rng);
            let sampler_timing = sampler.sample_into(&mut z, &mut attempt_rng)?;
            timings.coins_ns += sampler_timing.coins_ns;
            timings.cdt_ns += sampler_timing.cdt_ns;
            timings.exp_ns += sampler_timing.exp_ns;
            let dots = transport.windows.mask_and_correlations(&z, &c0, &mut y);
            let y_full = y.as_slice();

            // 2. Compute f = opening_matrix * y, e0 = L y + Q_mu(0, y), e1 = L s + P_mu((1, s), (0, y)).
            let map_ns = &mut timings.map_ns;
            #[cfg_attr(feature = "parallel", allow(unused_mut))]
            let mut linear = || {
                let start = Stopwatch::start();
                let out = apply_linear_map_n_i32(y_full, layout, residual_setup, pad_setup)
                    .map(SecretFields::new);
                start.add_to(map_ns);
                out
            };
            let quadratic_ns = &mut timings.quadratic_ns;
            #[cfg_attr(feature = "parallel", allow(unused_mut))]
            let mut quadratic_terms = || -> Result<_, AkitaError> {
                let start = Stopwatch::start();
                let y_blinding =
                    &y_full[layout.pad_offset + pad_setup.params().blinding_digit_offset()..];
                let l_y_ring = CyclotomicRing::<E, CHALLENGE_RING_DIM>::from_coefficients(apply_l(
                    pad_setup, y_blinding,
                )?);
                let residual_mle_y = SecretRing(match (residual_setup, residual_commitment) {
                    (Some(a_setup), Some(a_cm)) => eval_residual_mle_r64_i32(
                        a_setup,
                        &a_cm.eval_point_htl,
                        &y_full[..layout.w_k_padded_len],
                    )?,
                    _ => zero_r64,
                });

                let pads_y =
                    PadRingValues::new(pad_setup, &y_full[layout.pad_offset..][..layout.pad_len]);
                let mut e0 = SecretRing(l_y_ring);
                let mut e1 = SecretRing(l_s_ring.0);
                let mut xs = SecretRings(Vec::with_capacity(quadratic.product_pairs.len()));
                let mut ys = SecretRings(Vec::with_capacity(quadratic.product_pairs.len()));
                for (idx, pair) in quadratic.product_pairs.iter().enumerate() {
                    let (x_y, y_y) = eval_pair_xy_r64(pair, zero_r64, residual_mle_y.0, &pads_y);
                    let x_y = SecretRing(x_y);
                    let y_y = SecretRing(y_y);
                    let q0_term = SecretRing(super::ring::mul_r64(x_y.0, y_y.0));
                    let b_term = SecretRing(
                        super::ring::mul_r64(xs_one.0[idx], y_y.0)
                            + super::ring::mul_r64(x_y.0, ys_one.0[idx]),
                    );
                    e0.0 += CyclotomicRing::from_coefficients(
                        q0_term.0.coefficients().map(|v| v * pair.mu),
                    );
                    e1.0 += CyclotomicRing::from_coefficients(
                        b_term.0.coefficients().map(|v| v * pair.mu),
                    );
                    xs.0.push(x_y.0);
                    ys.0.push(y_y.0);
                }
                e1.0 += eval_lambda_tot_r64(&quadratic, residual_mle_y.0, &pads_y);
                start.add_to(quadratic_ns);

                Ok((e0, e1, residual_mle_y, xs, ys))
            };
            #[cfg(feature = "parallel")]
            let (f, e) = rayon::join(linear, quadratic_terms);
            #[cfg(not(feature = "parallel"))]
            let (f, e) = (linear(), quadratic_terms());
            let f = f?;
            let (e0, e1, _residual_mle_y, mut xs, mut ys) = e?;

            // 3. Form first_msg = (f, e0, e1, e2), Bin(first_msg), the sliced image t_fm, and cm(t_fm).
            let mut first_msg = SecretFields::new(Vec::with_capacity(layout.first_msg_len));
            first_msg.extend_from_slice(&f);
            for ring in [&e0, &e1, &e2] {
                for coeff in ring.0.coefficients() {
                    first_msg.extend((0..E::DEGREE).map(|k| coeff.base_coefficient(k)));
                }
            }
            debug_assert_eq!(first_msg.len(), layout.first_msg_len);

            let start = Stopwatch::start();
            super::ring::encode_negative_binary_bit_major_into(&first_msg, &mut bin_first_msg)?;
            start.add_to(&mut timings.bin_ns);
            let start = Stopwatch::start();
            apply_sliced_first_message(first_msg_setup, &bin_first_msg, &mut bin_slice, &mut t_fm)?;
            let compressed_fm = compress_image(first_msg_setup.compression(), &t_fm)?;
            start.add_to(&mut timings.commit_ns);
            debug_assert_eq!(compressed_fm.payload.len(), D2);

            let mut cm_t_fm = SecretFields::new(compressed_fm.payload);
            let compression_witness = Zeroizing::new(compressed_fm.witness);
            let mut query = nonce::search(
                &cm_t_fm,
                transcript.verifier_message_oracle(),
                &mut attempt_rng,
            )?;
            let start = Stopwatch::start();
            let (t, ok) = transport.run_steps(&c0, &dots, &query.label, &mut attempt_rng);
            let (l2, linf) = transport.windows.response_and_norms(&mut z, &t);
            let mut lift = ChallengeLift(core::array::from_fn(|j| c0[j] + t[j]));
            let accepted = accept(
                ok,
                &lift,
                (l2, linf),
                params.z_l2_sq_bound(),
                params.z_linf_bound(),
            );
            // This is the only sampler decision disclosed by the attempt.
            if !core::hint::black_box(accepted) {
                lift.0.zeroize();
                start.add_to(&mut timings.response_ns);
                return Ok(None);
            }

            // Compute exact polynomial quotient theta (deg <= 62):
            //   sum_p mu_p [X_p(c, z)](X) [Y_p(c, z)](X) = [H_{z, aux}](X) + (X^64 + 1) theta(X).
            let c_ring = lift.to_ring::<E>();
            let mut unreduced_lhs = SecretFields::new([E::zero(); 2 * CHALLENGE_RING_DIM - 1]);
            // Each pair is R_64-linear in (u, v), including the residual MLE.
            // Reuse its evaluations on (0, y) and (1, s) for (c, y + c s).
            for (idx, pair) in quadratic.product_pairs.iter().enumerate() {
                let x_z = &mut xs.0[idx];
                let y_z = &mut ys.0[idx];
                *x_z += super::ring::mul_r64(c_ring, xs_one.0[idx]);
                *y_z += super::ring::mul_r64(c_ring, ys_one.0[idx]);
                add_unreduced_r64_poly_mul(
                    pair.mu,
                    x_z.coefficients(),
                    y_z.coefficients(),
                    &mut unreduced_lhs,
                );
            }
            // Any degree-<=126 polynomial P(X) satisfies P(X) = [P mod (X^64+1)](X) + (X^64 + 1) * theta(X)
            // where theta[k] = P[64 + k] for k = 0..63!
            let theta = SecretFields::new(core::array::from_fn(|k| {
                unreduced_lhs[CHALLENGE_RING_DIM + k]
            }));

            // Debug sanity check: verify [LHS mod (X^64 + 1)] == H_{z, aux}!
            #[cfg(debug_assertions)]
            {
                let residual_mle_z = SecretRing(_residual_mle_y.0 + c_ring * _residual_mle_s.0);
                let pads_z =
                    PadRingValues::new(pad_setup, &z[layout.pad_offset..][..layout.pad_len]);
                let mut reduced_lhs = SecretFields::new([E::zero(); CHALLENGE_RING_DIM]);
                reduced_lhs.copy_from_slice(&unreduced_lhs[..CHALLENGE_RING_DIM]);
                for k in 0..QUOTIENT_THETA_LEN {
                    reduced_lhs[k] -= theta[k];
                }
                let z_blinding =
                    &z[layout.pad_offset + pad_setup.params().blinding_digit_offset()..];
                let l_z = CyclotomicRing::<E, CHALLENGE_RING_DIM>::from_coefficients(apply_l(
                    pad_setup, z_blinding,
                )?);
                let lam_z = eval_lambda_tot_r64(&quadratic, residual_mle_z.0, &pads_z);
                let c_sq = c_ring * c_ring;
                let kappa_c_sq = CyclotomicRing::from_coefficients(
                    c_sq.coefficients().map(|v| v * quadratic.kappa_const),
                );
                let h_rhs = SecretRing(
                    (c_sq * e2.0 + c_ring * e1.0 + e0.0) - l_z - (c_ring * lam_z) - kappa_c_sq,
                );
                let mismatch = reduced_lhs
                    .iter()
                    .zip(h_rhs.0.coefficients())
                    .fold(0, |mask, (lhs, rhs)| mask | u32::from(lhs != rhs));
                debug_assert_eq!(mismatch, 0, "ring-product identity failed on accepted z!");
            }

            // Pack Group 1 ([aux]) = Bin(first_msg) || Bin(theta) || xi_res || xi_p || xi_fm (all in {-1, 0}).
            let theta_base = SecretFields::new(
                theta
                    .iter()
                    .flat_map(|e| (0..E::DEGREE).map(|k| e.base_coefficient(k)))
                    .collect::<Vec<F>>(),
            );
            let bin_theta = Zeroizing::new(encode_negative_binary_bit_major(&theta_base)?);
            let mut aux = Zeroizing::new(Vec::with_capacity(layout.n_aux));
            aux.extend_from_slice(&bin_first_msg);
            aux.extend_from_slice(&bin_theta);
            if let Some(a_wit) = residual_witness {
                aux.extend_from_slice(&a_wit.u_res_compression_witness);
            }
            aux.extend_from_slice(&pad_opening.compressed().witness);
            aux.extend_from_slice(&compression_witness);
            debug_assert_eq!(aux.len(), layout.n_aux);

            start.add_to(&mut timings.response_ns);
            let payload = core::mem::take(&mut *cm_t_fm);
            let nonce = core::mem::take(&mut query.nonce);
            Ok(Some((
                aux,
                theta,
                first_msg,
                (xs, ys),
                z,
                lift,
                payload,
                nonce,
            )))
        })
        .map_err(|err| AkitaZkProverError::SecretPool(err.to_string()))??;
        let Some((aux, theta, mut first_msg, response_pairs, z, lift, cm_t_fm, attempt_nonce)) =
            accepted
        else {
            continue;
        };

        transcript.append_values(&cm_t_fm);
        transcript.append(&attempt_nonce);
        let bytes = FieldTranscript::<ChallengeBytes<24>>::challenge(transcript)
            .map_err(|_| AkitaError::InvalidProof)?;
        let challenge = SigmaChallenge::from_challenge(&bytes);
        let encoding = lift.encode();
        if challenge.pow_bit || ChallengeLift::decode(&challenge.label, &encoding)? != lift {
            return Err(AkitaError::InvalidProof.into());
        }
        transcript.append(&encoding);

        return Ok(SigmaProverOutput {
            message: SigmaProofMessage {
                rho_pow_nonce,
                cm_t_fm,
                attempt_nonce,
                lift: encoding,
            },
            quadratic,
            lift,
            z: z.into(),
            aux: aux.into(),
            theta: *theta,
            first_msg: core::mem::take(&mut *first_msg),
            #[cfg(feature = "profiling")]
            timings,
            response_pairs,
        });
    }

    Err(AkitaZkProverError::AttemptsExhausted {
        attempts: params.max_attempts(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolt_field::{Prime128Offset6A23801F, Prime64Offset59};
    use rand_chacha::ChaCha20Rng;
    use rand_core::SeedableRng;

    fn check_sliced_first_message<
        F: Field + CanonicalEncoding,
        const D: usize,
        const D1: usize,
        const D2: usize,
        const N: usize,
        const S: usize,
    >() {
        let setup = FirstMessageCommitSetup::<F, D, D1, D2, N, S>::new([17; 32], 24).unwrap();
        let mut rng = ChaCha20Rng::from_seed([19; 32]);
        let x: Vec<_> = (0..setup.bin_first_msg_len())
            .map(|_| -((rng.next_u32() & 1) as i8))
            .collect();
        let cols = setup.slice_cols();
        let image_len = FirstMessageCommitSetup::<F, D, D1, D2, N, S>::IMAGE_LEN;
        let mut actual = vec![F::zero(); image_len];
        apply_sliced_first_message(&setup, &x, &mut vec![0; cols * D], &mut actual).unwrap();

        let matrix = setup
            .expanded()
            .shared_matrix()
            .ring_view::<D>(FIRST_MSG_RANK, cols)
            .unwrap();
        let mut expected = Vec::with_capacity(image_len);
        for s in 0..S {
            for row in matrix.as_slice().chunks_exact(cols) {
                let product = row
                    .iter()
                    .enumerate()
                    .fold(CyclotomicRing::zero(), |sum, (j, a)| {
                        let x_col = (s + j * S) * D;
                        let ring = CyclotomicRing::from_coefficients(core::array::from_fn(|k| {
                            F::from_i64(i64::from(x[x_col + k]))
                        }));
                        sum + *a * ring
                    });
                expected.extend_from_slice(product.coefficients());
            }
        }
        assert_eq!(actual, expected);

        let weights: Vec<_> = (0..image_len)
            .map(|_| F::from_u64(rng.next_u64()))
            .collect();
        let adjoint = setup.eval_a_fm_transpose(&weights).unwrap();
        let x: Vec<_> = x
            .into_iter()
            .map(|digit| F::from_i64(i64::from(digit)))
            .collect();
        assert_eq!(
            F::dot_product(&weights, &actual),
            F::dot_product(&adjoint, &x)
        );
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn parallel_sigma_linear_map_matches_sequential() {
        use akita_zk_common::{AkitaZkProfile, Q128Profile};
        use jolt_zk::masking::PadLayout;
        type F = Prime128Offset6A23801F;
        let mut pad_layout = PadLayout::new(4, 1).unwrap();
        pad_layout.operand_pads = vec![PadIndex(0), PadIndex(1)];
        let pad_setup =
            PadCommitmentSetup::<F>::for_layout([0x51; 32], 128, 2, &pad_layout).unwrap();
        assert!(pad_setup.params().total_cols > 16);
        let first_msg_len = SigmaWitnessLayout::required_v_len(None, &pad_setup.params()).unwrap();
        let first_message =
            FirstMessageCommitSetup::<_, 128, 32, 16, 6, { Q128Profile::FIRST_MSG_SLICES }>::new(
                [0x52; 32],
                first_msg_len,
            )
            .unwrap();
        let layout = SigmaWitnessLayout::compute(None, &pad_setup, &first_message).unwrap();
        let coords: Vec<i32> = (0..layout.n_z)
            .map(|i| (i as i32).wrapping_mul(1_234_567) >> 3)
            .collect();
        let sequential = apply_linear_map_n_i32(&coords, &layout, None, &pad_setup).unwrap();
        let parallel = run_secret(|| apply_linear_map_n_i32(&coords, &layout, None, &pad_setup))
            .unwrap()
            .unwrap();
        assert_eq!(parallel, sequential);
    }

    #[test]
    fn sliced_first_message_matches_direct_products_and_adjoint() {
        check_sliced_first_message::<Prime128Offset6A23801F, 128, 32, 16, 6, 8>();
        check_sliced_first_message::<Prime64Offset59, 64, 64, 32, 4, 1>();
        check_sliced_first_message::<Prime64Offset59, 64, 64, 32, 4, 8>();
    }
}
