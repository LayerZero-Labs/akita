use super::*;
use akita_constant_time::run_secret;
use std::time::Instant;

use crate::completion::SharedCompletionCoordinates;

use crate::gaussian::{SamplerPlan, SecretRng};

mod secret;
use crate::secret::{wipe_fields, SecretFields};
use secret::{SecretRing, SecretRings};

/// Rings of one product pair: the two operand rings and the two scaled products.
type PairTerms<F> = (SecretRing<F>, SecretRing<F>, SecretRing<F>, SecretRing<F>);

/// Sigma proving subphase timings, summed across attempts in nanoseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SigmaTimings {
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
    /// Response construction, Rej1, and accepted quotient.
    pub response_ns: u64,
}

/// Compute `f = opening_matrix * v_full` (`f_res_inner || f_res_outer || f_pad`) on a full Group-0 vector `v_full: &[i32]`.
pub fn apply_linear_map_n_i32<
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
            let aw = SecretFields::new(
                a.apply_a_res_block_i32(&v_full[w_start..w_start + block_w_len])?,
            );
            let gt = SecretFields::new(
                a.apply_g_outer_block_i32(&v_full[t_start..t_start + block_t_len])?,
            );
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
        let b_out = SecretFields::new(a.apply_b_res_i32(b_input)?);
        f.extend_from_slice(&b_out);
    }
    let v_p = &v_full[layout.pad_offset..layout.pad_offset + layout.pad_len];
    let f_pad = SecretFields::new(pad_setup.apply_a_p_i32(v_p)?);
    f.extend_from_slice(&f_pad);
    Ok(core::mem::take(&mut *f))
}

/// Output of [`prove_sigma`]: accepted wire message, derived public state, and
/// unexpanded Group 0 (`[z]`) + binary Group 1 (`[aux]`) witnesses for completion.
pub struct SigmaProverOutput<F: Field + CanonicalEncoding, E: Field = F> {
    /// Wire proof fragment (`rho_pow_nonce`, `cm(t_fm)`, `attempt_nonce`).
    pub message: SigmaProofMessage<F>,
    /// Compiled residual quadratic `Q_\mu` for the drawn `\rho`.
    pub quadratic: CompiledResidualQuadratic<E>,
    /// Accepted sparse challenge `c ∈ R_64`.
    pub challenge: SparseChallenge,
    /// Accepted raw Group-0 response `z = y + c s` (length `layout.n_z`).
    pub z: SharedCompletionCoordinates<i32>,
    /// Accepted binary Group-1 auxiliary witness `[aux] ∈ {-1, 0}^{layout.n_aux}`.
    pub aux: SharedCompletionCoordinates<i8>,
    /// Exact polynomial quotient `\theta` (`deg <= 62`, 63 coefficients).
    pub theta: [E; QUOTIENT_THETA_LEN],
    /// First-message witness `first_msg = (f, e0, e1, e2)`.
    pub first_msg: Vec<F>,
    /// Number of attempts executed before acceptance (`1..=max_attempts`).
    pub attempts_used: usize,
    pub(crate) timings: SigmaTimings,
    pub(crate) response_pairs: (SecretRings<E>, SecretRings<E>),
}
impl<F: Field + CanonicalEncoding, E: Field> Drop for SigmaProverOutput<F, E> {
    fn drop(&mut self) {
        wipe_fields(&mut self.theta);
        wipe_fields(&mut self.first_msg);
    }
}

/// Output of [`prove_sigma_transport`] for candidate C1 (`SigmaSamplerMode::TransportMod5`).
pub struct TransportSigmaProverOutput<F: Field + CanonicalEncoding, E: Field = F> {
    /// Wire proof fragment including 48-byte `z_u_packed`.
    pub message: TransportSigmaProofMessage<F>,
    /// Compiled residual quadratic `Q_\mu` for the drawn `\rho`.
    pub quadratic: CompiledResidualQuadratic<E>,
    /// Accepted mod-5 challenge $c \in \mathcal{C}_{\mathsf{mod5}}$.
    pub challenge_mod5: [u8; CHALLENGE_RING_DIM],
    /// Clear accepted leading coordinate $z_u \in [-22, 21]^{64}$ (dense $R_{64}$ multiplier).
    pub z_u: [i8; CHALLENGE_RING_DIM],
    /// Accepted raw Group-0 response `z = y + (z_u - y_u) s` (length `layout.n_z`).
    pub z: SharedCompletionCoordinates<i32>,
    /// Accepted binary Group-1 auxiliary witness `[aux] ∈ {-1, 0}^{layout.n_aux}`.
    pub aux: SharedCompletionCoordinates<i8>,
    /// Exact polynomial quotient `\theta` (`deg <= 62`, 63 coefficients).
    pub theta: [E; QUOTIENT_THETA_LEN],
    /// First-message witness `first_msg = (f, e0, e1, e2)`.
    pub first_msg: Vec<F>,
    /// Number of attempts executed before acceptance (`1..=19`).
    pub attempts_used: usize,
    pub(crate) timings: SigmaTimings,
    pub(crate) response_pairs: (SecretRings<E>, SecretRings<E>),
}
impl<F: Field + CanonicalEncoding, E: Field> Drop for TransportSigmaProverOutput<F, E> {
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
    let matrix = setup.a_fm_ntt();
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
/// `params.max_attempts` constant-time Gaussian + `Rej1` attempts using a
/// non-mutating transcript oracle before committing only the accepted
/// `(cm(t_fm), attempt_nonce)` to `transcript`.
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
    E: jolt_field::ExtField<F> + jolt_field::Unreduced + Encoding + ChallengeCodec,
    T: FieldTranscript<E> + ProverTranscript,
    R: RngCore + CryptoRng,
{
    let has_residual = residual_setup.is_some();
    if has_residual != residual_commitment.is_some() || has_residual != residual_witness.is_some() {
        return Err(AkitaZkProverError::InvalidParameters(
            "residual setup, commitment, and witness presence must match".into(),
        ));
    }
    if !(1..=DEFAULT_MAX_SIGMA_ATTEMPTS).contains(&params.max_attempts) {
        return Err(AkitaZkProverError::InvalidParameters(format!(
            "max_attempts must be in 1..={DEFAULT_MAX_SIGMA_ATTEMPTS}"
        )));
    }

    if layout.n_priv > params.projection_plan.domain_len() {
        return Err(AkitaZkProverError::InvalidParameters(
            "private response length exceeds the admitted Gaussian precision budget".into(),
        ));
    }

    // Step 1: Combine — draw rho with local PoW pricing.
    let ell = compute_aggregation_ell(relation, pad_setup.params().num_operand_pads)?;
    let rho_pow_bits = aggregation_rho_pow_bits(ell);
    transcript.append_bytes(SIGMA_TRANSCRIPT_DOMAIN);
    let rho_pow_nonce = transcript
        .public_grind(rho_pow_bits)
        .map_err(|_| AkitaError::InvalidProof)?;
    let rho = transcript
        .challenge_vector(ell)
        .map_err(|_| AkitaError::InvalidProof)?;
    let quadratic = CompiledResidualQuadratic::compile(relation, pad_setup, has_residual, &rho)?;

    let zero_r64 = CyclotomicRing::<E, CHALLENGE_RING_DIM>::zero();
    let (s_i8, xs_one, ys_one, e2, l_s_ring, _residual_mle_s, valid_relation) =
        run_secret(|| -> Result<_, AkitaZkProverError> {
            // Assemble the exact full residual witness s (in i8 and i32 forms).
            let mut s_i8 = Zeroizing::new(vec![0i8; layout.n_z]);
            if let (Some(a_setup), Some(a_wit)) = (residual_setup, residual_witness) {
                if a_wit.w_k.len() != a_setup.w_k_len() {
                    return Err(AkitaError::InvalidSize {
                        expected: a_setup.w_k_len(),
                        actual: a_wit.w_k.len(),
                    }
                    .into());
                }
                if a_wit.t_hat_res.len() != a_setup.t_hat_res_len() {
                    return Err(AkitaError::InvalidSize {
                        expected: a_setup.t_hat_res_len(),
                        actual: a_wit.t_hat_res.len(),
                    }
                    .into());
                }
                if a_wit.r_res.len() != a_setup.r_res_len() {
                    return Err(AkitaError::InvalidSize {
                        expected: a_setup.r_res_len(),
                        actual: a_wit.r_res.len(),
                    }
                    .into());
                }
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
                ),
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
            let eval_pre_pair = |pair: &CompiledProductPair<E>| {
                let (x_s, y_s) = eval_pair_xy_r64(pair, one_r64, residual_mle_s.0, &pads_s);
                let x_s = SecretRing(x_s);
                let y_s = SecretRing(y_s);
                let prod = SecretRing(super::ring::mul_r64(x_s.0, y_s.0));
                let e2_term = SecretRing(CyclotomicRing::from_coefficients(
                    prod.0.coefficients().map(|v| v * pair.mu),
                ));
                (x_s, y_s, e2_term)
            };
            #[cfg(feature = "parallel")]
            let pre_terms: Vec<(SecretRing<E>, SecretRing<E>, SecretRing<E>)> =
                if quadratic.product_pairs.len() > 1 && akita_constant_time::in_secret_pool() {
                    use rayon::prelude::*;
                    quadratic
                        .product_pairs
                        .par_iter()
                        .map(eval_pre_pair)
                        .collect()
                } else {
                    quadratic.product_pairs.iter().map(eval_pre_pair).collect()
                };
            #[cfg(not(feature = "parallel"))]
            let pre_terms: Vec<(SecretRing<E>, SecretRing<E>, SecretRing<E>)> =
                quadratic.product_pairs.iter().map(eval_pre_pair).collect();
            // Read every term where it lies: dropping the vector then wipes each
            // ring in the heap buffer. Moving the terms out would free it unwiped.
            for (x_s, y_s, e2_term) in &pre_terms {
                e2.0 += e2_term.0;
                xs_one.0.push(x_s.0);
                ys_one.0.push(y_s.0);
            }
            drop(pre_terms);
            e2.0 += eval_lambda_tot_r64(&quadratic, residual_mle_s.0, &pads_s);

            let valid_relation = e2.0.coefficients()[0].is_zero();
            let l_s_ring = SecretRing(CyclotomicRing::<E, CHALLENGE_RING_DIM>::from_coefficients(
                *pad_opening.cross_term_image(),
            ));
            Ok((
                s_i8,
                xs_one,
                ys_one,
                e2,
                l_s_ring,
                residual_mle_s,
                valid_relation,
            ))
        })
        .map_err(|err| AkitaZkProverError::SecretPool(err.to_string()))??;

    // Report only whether the caller supplied a valid witness for the relation.
    if !valid_relation {
        return Err(AkitaZkProverError::Zk(ZkError::InvalidRelation {
            reason: "witness fails residual relation (ct(h) != 0)",
        }));
    }

    // Non-mutating transcript oracle for trial attempts.
    let oracle = transcript.verifier_message_oracle();
    let challenge_tape_len = <E as ChallengeCodec>::challenge_bytes(3)
        .ok_or_else(|| AkitaError::InvalidSetup("challenge_bytes(3) unsupported".into()))?;
    let mut challenge_tape = Zeroizing::new(vec![0u8; challenge_tape_len]);

    // Precompute private index list when public spans are non-empty.
    let has_public_spans = layout.n_pub > 0;
    let priv_indices: Vec<usize> = if has_public_spans {
        (0..layout.n_z).filter(|&i| !layout.is_public(i)).collect()
    } else {
        Vec::new()
    };

    // Step 2-4: Staged Rej1 attempt loop.
    let mut master_seed = Zeroizing::new([0u8; 32]);
    rng.fill_bytes(&mut *master_seed);
    let mut attempt_rng = run_secret(move || SecretRng::from_seed(&master_seed))
        .map_err(|err| AkitaZkProverError::SecretPool(err.to_string()))?;

    let sampler = SamplerPlan::for_sigma(params.sigma)?;
    let mut y_priv = Zeroizing::new(vec![0; layout.n_priv]);
    let mut y_with_public = Zeroizing::new(if has_public_spans {
        vec![0; layout.n_z]
    } else {
        Vec::new()
    });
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
    let mut shift_full = Zeroizing::new(vec![0i32; layout.n_z]);
    let mut z = Zeroizing::new(vec![0i32; layout.n_z]);
    let mut z_priv = Zeroizing::new(vec![0i32; priv_indices.len()]);
    let mut v_priv = Zeroizing::new(vec![0i32; priv_indices.len()]);
    let mut timings = SigmaTimings::default();

    'attempts: for attempt in 1..=params.max_attempts {
        let (cm_t_fm, attempt_secrets) = run_secret(|| -> Result<_, AkitaZkProverError> {
            // 1. Sample y_priv ← D_sigma^{N_priv}, y_pub = 0.
            let sampler_timing = sampler.sample_into(&mut y_priv, &mut attempt_rng)?;
            timings.coins_ns += sampler_timing.coins_ns;
            timings.cdt_ns += sampler_timing.cdt_ns;
            timings.exp_ns += sampler_timing.exp_ns;
            let y_full = if has_public_spans {
                for (&idx, &val) in priv_indices.iter().zip(y_priv.iter()) {
                    y_with_public[idx] = val;
                }
                y_with_public.as_slice()
            } else {
                y_priv.as_slice()
            };

            // 2. Compute f = opening_matrix * y, e0 = L y + Q_mu(0, y), e1 = L s + P_mu((1, s), (0, y)).
            let map_ns = &mut timings.map_ns;
            #[cfg_attr(feature = "parallel", allow(unused_mut))]
            let mut linear = || {
                let start = Instant::now();
                let out = apply_linear_map_n_i32(y_full, layout, residual_setup, pad_setup)
                    .map(SecretFields::new);
                *map_ns += start.elapsed().as_nanos() as u64;
                out
            };
            let quadratic_ns = &mut timings.quadratic_ns;
            #[cfg_attr(feature = "parallel", allow(unused_mut))]
            let mut quadratic_terms = || -> Result<_, AkitaError> {
                let start = Instant::now();
                let y_blinding =
                    &y_full[layout.pad_offset + pad_setup.params().blinding_digit_offset()..];
                let l_y_ring = CyclotomicRing::<E, CHALLENGE_RING_DIM>::from_coefficients(
                    pad_setup.apply_l_i32(y_blinding)?,
                );
                let residual_mle_y = SecretRing(match (residual_setup, residual_commitment) {
                    (Some(a_setup), Some(a_cm)) => eval_residual_mle_r64_i32(
                        a_setup,
                        &a_cm.eval_point_htl,
                        &y_full[..layout.w_k_padded_len],
                    ),
                    _ => zero_r64,
                });

                let pads_y =
                    PadRingValues::new(pad_setup, &y_full[layout.pad_offset..][..layout.pad_len]);
                let mut e0 = SecretRing(l_y_ring);
                let mut e1 = SecretRing(l_s_ring.0);
                let mut xs = SecretRings(Vec::with_capacity(quadratic.product_pairs.len()));
                let mut ys = SecretRings(Vec::with_capacity(quadratic.product_pairs.len()));
                let eval_pair = |(idx, pair): (usize, &CompiledProductPair<E>)| {
                    let (x_y, y_y) = eval_pair_xy_r64(pair, zero_r64, residual_mle_y.0, &pads_y);
                    let x_y = SecretRing(x_y);
                    let y_y = SecretRing(y_y);
                    let q0_term = SecretRing(super::ring::mul_r64(x_y.0, y_y.0));
                    let b_term = SecretRing(
                        super::ring::mul_r64(xs_one.0[idx], y_y.0)
                            + super::ring::mul_r64(x_y.0, ys_one.0[idx]),
                    );
                    let q0_scaled = SecretRing(CyclotomicRing::from_coefficients(
                        q0_term.0.coefficients().map(|v| v * pair.mu),
                    ));
                    let b_scaled = SecretRing(CyclotomicRing::from_coefficients(
                        b_term.0.coefficients().map(|v| v * pair.mu),
                    ));
                    (x_y, y_y, q0_scaled, b_scaled)
                };
                #[cfg(feature = "parallel")]
                let pair_terms: Vec<PairTerms<E>> =
                    if quadratic.product_pairs.len() > 1 && akita_constant_time::in_secret_pool() {
                        use rayon::prelude::*;
                        quadratic
                            .product_pairs
                            .par_iter()
                            .enumerate()
                            .map(eval_pair)
                            .collect()
                    } else {
                        quadratic
                            .product_pairs
                            .iter()
                            .enumerate()
                            .map(eval_pair)
                            .collect()
                    };
                #[cfg(not(feature = "parallel"))]
                let pair_terms: Vec<PairTerms<E>> = quadratic
                    .product_pairs
                    .iter()
                    .enumerate()
                    .map(eval_pair)
                    .collect();
                // Read in place, then drop: the vector's drop wipes each ring.
                for (x_y, y_y, q0_scaled, b_scaled) in &pair_terms {
                    e0.0 += q0_scaled.0;
                    e1.0 += b_scaled.0;
                    xs.0.push(x_y.0);
                    ys.0.push(y_y.0);
                }
                drop(pair_terms);
                e1.0 += eval_lambda_tot_r64(&quadratic, residual_mle_y.0, &pads_y);
                *quadratic_ns += start.elapsed().as_nanos() as u64;

                Ok((e0, e1, residual_mle_y, xs, ys))
            };
            #[cfg(feature = "parallel")]
            let (f, e) = rayon::join(linear, quadratic_terms);
            #[cfg(not(feature = "parallel"))]
            let (f, e) = (linear(), quadratic_terms());
            let f = f?;
            let (e0, e1, residual_mle_y, xs, ys) = e?;

            // 3. Form first_msg = (f, e0, e1, e2), Bin(first_msg), the sliced image t_fm, and cm(t_fm).
            let mut first_msg = SecretFields::new(Vec::with_capacity(layout.first_msg_len));
            first_msg.extend_from_slice(&f);
            for ring in [&e0, &e1, &e2] {
                for coeff in ring.0.coefficients() {
                    first_msg.extend((0..E::DEGREE).map(|k| coeff.base_coefficient(k)));
                }
            }
            debug_assert_eq!(first_msg.len(), layout.first_msg_len);

            let start = Instant::now();
            super::ring::encode_negative_binary_bit_major_into(&first_msg, &mut bin_first_msg)?;
            timings.bin_ns += start.elapsed().as_nanos() as u64;
            let start = Instant::now();
            apply_sliced_first_message(first_msg_setup, &bin_first_msg, &mut bin_slice, &mut t_fm)?;
            let compressed_fm =
                PreparedCompression(first_msg_setup.compression()).compress(&t_fm)?;
            timings.commit_ns += start.elapsed().as_nanos() as u64;
            debug_assert_eq!(compressed_fm.payload.len(), D2);

            Ok((
                compressed_fm.payload,
                (
                    e0,
                    e1,
                    first_msg,
                    Zeroizing::new(compressed_fm.witness),
                    residual_mle_y,
                    xs,
                    ys,
                ),
            ))
        })
        .map_err(|err| AkitaZkProverError::SecretPool(err.to_string()))??;

        // Encode cm(t_fm) once into the 288-byte trial buffer [cm(t_fm) (256B) || nonce (32B)].
        let mut candidate = Zeroizing::new([0u8; 256 + 32]);
        for (i, elem) in cm_t_fm.iter().enumerate() {
            candidate[i * F::NUM_BYTES..(i + 1) * F::NUM_BYTES]
                .copy_from_slice(elem.encode().as_ref());
        }

        // 4. Inner nonce loop for 1-bit work gate W = 0 + constant-time challenge draw.
        let mut chosen: Option<([u8; 32], SparseChallenge)> = None;
        for _ in 0..MAX_ATTEMPT_NONCE_TRIALS {
            let mut nonce = [0u8; 32];
            rng.fill_bytes(&mut nonce);
            candidate[256..].copy_from_slice(&nonce);
            oracle(&*candidate, &mut challenge_tape);
            let Some(raw) = <E as ChallengeCodec>::decode_challenges(&challenge_tape, 3) else {
                continue;
            };
            // 1-bit work gate W = 0.
            let [gate, left, right] = raw.as_slice() else {
                return Err(AkitaError::InvalidProof.into());
            };
            if gate
                .encode()
                .as_ref()
                .first()
                .ok_or(AkitaError::InvalidProof)?
                & 1
                != 0
            {
                continue;
            }
            let c_seed = Zeroizing::new(akita_zk_common::completion::seed_from_challenge_pair(
                left, right,
            )?);
            let c = match run_secret(|| sample_challenge_ct(&*c_seed))
                .map_err(|err| AkitaZkProverError::SecretPool(err.to_string()))?
            {
                Ok(c) => c,
                // With the fixed 32-byte root and certified table, InvalidInput
                // is the operator-norm rejection budget being exhausted.
                Err(AkitaError::InvalidInput(_)) => continue 'attempts,
                Err(err) => return Err(err.into()),
            };
            chosen = Some((nonce, c));
            break;
        }
        let Some((attempt_nonce, challenge)) = chosen else {
            continue;
        };

        let start = Instant::now();
        let accepted = run_secret(|| -> Result<_, AkitaZkProverError> {
            let (
                _e0_ring,
                _e1_ring,
                first_msg,
                compression_witness,
                _residual_mle_y,
                mut xs,
                mut ys,
            ) = attempt_secrets;
            // This challenge has yet to pass Rej1. Scan every input tap when
            // forming each coefficient and apply it at a fixed ring position.
            let coefficients =
                Zeroizing::new(core::array::from_fn::<_, CHALLENGE_RING_DIM, _>(|pos| {
                    challenge.positions.iter().zip(&challenge.coeffs).fold(
                        0i8,
                        |acc, (&tap, &value)| {
                            let diff = tap ^ pos as u32;
                            let nonzero = core::hint::black_box((diff | diff.wrapping_neg()) >> 31);
                            acc | (value & (nonzero as i8).wrapping_sub(1))
                        },
                    )
                }));
            let positions = core::array::from_fn::<_, CHALLENGE_RING_DIM, _>(|pos| pos as u8);
            shift_full.fill(0);
            let (residual_digits, pad_digits) = s_i8.split_at(layout.pad_offset);
            let (residual_shift, pad_shift) = shift_full.split_at_mut(layout.pad_offset);
            if let Some(a_setup) = residual_setup {
                super::ring::mul_challenge_into::<true>(
                    &positions,
                    &*coefficients,
                    a_setup.ring_dim(),
                    residual_digits,
                    residual_shift,
                );
            }
            super::ring::mul_challenge_into::<true>(
                &positions,
                &*coefficients,
                pad_setup.params().ring_dim,
                pad_digits,
                pad_shift,
            );

            // The public Gaussian and challenge supports bound the sum in i32.
            let y_full = if has_public_spans {
                &y_with_public
            } else {
                &y_priv
            };
            #[cfg(feature = "parallel")]
            {
                use rayon::prelude::*;
                z.par_iter_mut()
                    .with_min_len(1 << 14)
                    .zip(y_full.par_iter().zip(shift_full.par_iter()))
                    .for_each(|(dest, (&y, &v))| *dest = y + v);
            }
            #[cfg(not(feature = "parallel"))]
            for (dest, (&y, &v)) in z.iter_mut().zip(y_full.iter().zip(shift_full.iter())) {
                *dest = y + v;
            }
            let (z_for_rej, v_for_rej) = if has_public_spans {
                for ((z_priv, v_priv), &idx) in
                    z_priv.iter_mut().zip(v_priv.iter_mut()).zip(&priv_indices)
                {
                    *z_priv = z[idx];
                    *v_priv = shift_full[idx];
                }
                (z_priv.as_slice(), v_priv.as_slice())
            } else {
                (z.as_slice(), shift_full.as_slice())
            };
            let outcome = rej1_decide_with_stats_ct(
                z_for_rej,
                v_for_rej,
                params.sigma,
                params.alpha,
                params.tau_rej,
                params.h_priv,
                params.l_box,
                &mut attempt_rng,
            )?;
            // The protocol discloses whether each attempt succeeds.
            if !outcome.accepted {
                return Ok(None);
            }

            // Compute exact polynomial quotient theta (deg <= 62):
            //   sum_p mu_p [X_p(c, z)](X) [Y_p(c, z)](X) = [H_{z, aux}](X) + (X^64 + 1) theta(X).
            let c_ring = sparse_challenge_to_ring::<E>(&challenge);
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
                let l_z = CyclotomicRing::<E, CHALLENGE_RING_DIM>::from_coefficients(
                    pad_setup.apply_l_i32(z_blinding)?,
                );
                let lam_z = eval_lambda_tot_r64(&quadratic, residual_mle_z.0, &pads_z);
                let c_sq = c_ring * c_ring;
                let kappa_c_sq = CyclotomicRing::from_coefficients(
                    c_sq.coefficients().map(|v| v * quadratic.kappa_const),
                );
                let h_rhs = SecretRing(
                    (c_sq * e2.0 + c_ring * _e1_ring.0 + _e0_ring.0)
                        - l_z
                        - (c_ring * lam_z)
                        - kappa_c_sq,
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

            Ok(Some((aux, theta, first_msg, (xs, ys))))
        })
        .map_err(|err| AkitaZkProverError::SecretPool(err.to_string()))??;
        timings.response_ns += start.elapsed().as_nanos() as u64;
        let Some((aux, theta, mut first_msg, response_pairs)) = accepted else {
            continue;
        };

        transcript.append_values(&cm_t_fm);
        transcript.append(&attempt_nonce);
        let raw_commit = transcript
            .challenge_vector(3)
            .map_err(|_| AkitaError::InvalidProof)?;
        debug_assert_eq!(raw_commit[0].encode().as_ref()[0] & 1, 0);

        return Ok(SigmaProverOutput {
            message: SigmaProofMessage {
                rho_pow_nonce,
                cm_t_fm,
                attempt_nonce,
            },
            quadratic,
            challenge,
            z: z.into(),
            aux: aux.into(),
            theta: *theta,
            first_msg: core::mem::take(&mut *first_msg),
            attempts_used: attempt,
            timings,
            response_pairs,
        });
    }

    Err(AkitaZkProverError::AttemptsExhausted {
        attempts: params.max_attempts,
    })
}

/// Execute the candidate C1 (`SigmaSamplerMode::TransportMod5`) $\Sigma$-protocol.
///
/// Kept beside [`prove_sigma`] so the default `Rej1` hot path and its code
/// generation are completely untouched.
#[allow(clippy::too_many_arguments)]
pub fn prove_sigma_transport<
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
) -> Result<TransportSigmaProverOutput<F, E>, AkitaZkProverError>
where
    F: Field + CanonicalEncoding + Encoding,
    E: jolt_field::ExtField<F> + jolt_field::Unreduced + Encoding + ChallengeCodec,
    T: FieldTranscript<E> + ProverTranscript,
    R: RngCore + CryptoRng,
{
    let transport = params.transport_params().ok_or_else(|| {
        AkitaZkProverError::InvalidParameters(
            "SigmaParams is not configured for TransportMod5".into(),
        )
    })?;
    let has_residual = residual_setup.is_some();
    if has_residual != residual_commitment.is_some() || has_residual != residual_witness.is_some() {
        return Err(AkitaZkProverError::InvalidParameters(
            "residual setup, commitment, and witness presence must match".into(),
        ));
    }
    // Fix 2: forbid public response coordinates. With no public span the
    // response and the private mask have the same length; the transport pass
    // copies one onto the other and would otherwise panic (review F19).
    if layout.n_pub != 0
        || params.n_pub() != 0
        || !layout.public_spans.is_empty()
        || layout.n_priv != layout.n_z
        || !layout.n_z.is_multiple_of(CHALLENGE_RING_DIM)
    {
        return Err(AkitaZkProverError::InvalidParameters(
            "TransportMod5 requires n_pub == 0 and a 64-aligned private response".into(),
        ));
    }
    if params.max_attempts != TRANSPORT_MAX_ATTEMPTS {
        return Err(AkitaZkProverError::InvalidParameters(format!(
            "TransportMod5 requires witness-independent attempt budget {TRANSPORT_MAX_ATTEMPTS}"
        )));
    }
    if layout.n_priv > params.projection_plan.domain_len() {
        return Err(AkitaZkProverError::InvalidParameters(
            "private response length exceeds the admitted Gaussian precision budget".into(),
        ));
    }

    // Step 1: Combine — draw rho with local PoW pricing under transport domain.
    let ell = compute_aggregation_ell(relation, pad_setup.params().num_operand_pads)?;
    let rho_pow_bits = aggregation_rho_pow_bits(ell);
    transcript.append_bytes(TRANSPORT_SIGMA_TRANSCRIPT_DOMAIN);
    let rho_pow_nonce = transcript
        .public_grind(rho_pow_bits)
        .map_err(|_| AkitaError::InvalidProof)?;
    let rho = transcript
        .challenge_vector(ell)
        .map_err(|_| AkitaError::InvalidProof)?;
    let quadratic = CompiledResidualQuadratic::compile(relation, pad_setup, has_residual, &rho)?;

    let zero_r64 = CyclotomicRing::<E, CHALLENGE_RING_DIM>::zero();
    let (s_i8, precomp, xs_one, ys_one, e2, l_s_ring, lam_s_ring, _residual_mle_s, valid_relation) =
        run_secret(|| -> Result<_, AkitaZkProverError> {
            let mut s_i8 = Zeroizing::new(vec![0i8; layout.n_z]);
            if let (Some(a_setup), Some(a_wit)) = (residual_setup, residual_witness) {
                if a_wit.w_k.len() != a_setup.w_k_len()
                    || a_wit.t_hat_res.len() != a_setup.t_hat_res_len()
                    || a_wit.r_res.len() != a_setup.r_res_len()
                {
                    return Err(AkitaError::InvalidSetup(
                        "residual witness segment length mismatch".into(),
                    )
                    .into());
                }
                s_i8[layout.w_k_offset..layout.w_k_offset + a_wit.w_k.len()]
                    .copy_from_slice(&a_wit.w_k);
                s_i8[layout.t_hat_res_offset..layout.t_hat_res_offset + a_wit.t_hat_res.len()]
                    .copy_from_slice(&a_wit.t_hat_res);
                s_i8[layout.r_res_offset..layout.r_res_offset + a_wit.r_res.len()]
                    .copy_from_slice(&a_wit.r_res);
            }
            s_i8[layout.pad_offset..layout.pad_offset + layout.pad_len]
                .copy_from_slice(pad_opening.witness_digits());

            // Fix 1: enforces exact ||s||_2^2 <= s_priv_l2_sq_bound before any attempt runs.
            let precomp = crate::gaussian::TransportWitnessPrecomp::new(
                &s_i8,
                residual_setup.map(|a| a.ring_dim()),
                layout.pad_offset,
                pad_setup.params().ring_dim,
                transport.s_priv_l2_sq_bound,
            )?;

            let s_i32 = Zeroizing::new(s_i8.iter().map(|&d| i32::from(d)).collect::<Vec<_>>());
            let one_r64 = CyclotomicRing::<E, CHALLENGE_RING_DIM>::one();
            let residual_mle_s = SecretRing(match (residual_setup, residual_commitment) {
                (Some(a_setup), Some(a_cm)) => eval_residual_mle_r64_i32(
                    a_setup,
                    &a_cm.eval_point_htl,
                    &s_i32[..layout.w_k_padded_len],
                ),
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
            let lam_s_ring = SecretRing(eval_lambda_tot_r64(&quadratic, residual_mle_s.0, &pads_s));
            e2.0 += lam_s_ring.0;
            let valid_relation = e2.0.coefficients()[0].is_zero();
            let l_s_ring = SecretRing(CyclotomicRing::<E, CHALLENGE_RING_DIM>::from_coefficients(
                *pad_opening.cross_term_image(),
            ));
            Ok((
                s_i8,
                precomp,
                xs_one,
                ys_one,
                e2,
                l_s_ring,
                lam_s_ring,
                residual_mle_s,
                valid_relation,
            ))
        })
        .map_err(|err| AkitaZkProverError::SecretPool(err.to_string()))??;

    if !valid_relation {
        return Err(AkitaZkProverError::Zk(ZkError::InvalidRelation {
            reason: "witness fails residual relation (ct(h) != 0)",
        }));
    }

    let oracle = transcript.verifier_message_oracle();
    let challenge_tape_len = <E as ChallengeCodec>::challenge_bytes(3)
        .ok_or_else(|| AkitaError::InvalidSetup("challenge_bytes(3) unsupported".into()))?;
    let mut challenge_tape = Zeroizing::new(vec![0u8; challenge_tape_len]);

    let mut master_seed = Zeroizing::new([0u8; 32]);
    rng.fill_bytes(&mut *master_seed);
    let mut attempt_rng = run_secret(move || SecretRng::from_seed(&master_seed))
        .map_err(|err| AkitaZkProverError::SecretPool(err.to_string()))?;

    let sampler = SamplerPlan::for_sigma(params.sigma)?;
    let mut y_priv = Zeroizing::new(vec![0i32; layout.n_priv]);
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
    let mut z = Zeroizing::new(vec![0i32; layout.n_z]);
    let mut timings = SigmaTimings::default();

    for attempt in 1..=TRANSPORT_MAX_ATTEMPTS {
        let (cm_t_fm, attempt_secrets) = run_secret(|| -> Result<_, AkitaZkProverError> {
            // 1. Sample (y_u, y_priv) <- (5 * D_{0.9}^{64}) x D_sigma^{N_priv}.
            let y_u = crate::gaussian::sample_head_d09_ct(&mut attempt_rng);
            let sampler_timing = sampler.sample_into(&mut y_priv, &mut attempt_rng)?;
            timings.coins_ns += sampler_timing.coins_ns;
            timings.cdt_ns += sampler_timing.cdt_ns;
            timings.exp_ns += sampler_timing.exp_ns;

            // 2. Compute first_msg for w = y - y_u * s via R_64-linearity without
            //    materializing w in integer form.
            let map_ns = &mut timings.map_ns;
            #[cfg_attr(feature = "parallel", allow(unused_mut))]
            let mut linear = || -> Result<_, AkitaError> {
                let start = Instant::now();
                let mut f = SecretFields::new(apply_linear_map_n_i32(
                    &y_priv,
                    layout,
                    residual_setup,
                    pad_setup,
                )?);
                if let (Some(a_setup), Some(a_wit)) = (residual_setup, residual_witness) {
                    let outer_dst = &mut f
                        [layout.f_res_inner_len..layout.f_res_inner_len + layout.f_res_outer_len];
                    super::ring::sub_mul_r64_i8_on_rd_field_ct(
                        &y_u,
                        a_setup.ring_dim(),
                        &a_wit.u_res_raw,
                        outer_dst,
                    );
                }
                let pad_dst = &mut f[layout.f_res_inner_len + layout.f_res_outer_len..];
                super::ring::sub_mul_r64_i8_on_rd_field_ct(
                    &y_u,
                    pad_setup.params().ring_dim,
                    pad_opening.raw_image(),
                    pad_dst,
                );
                *map_ns += start.elapsed().as_nanos() as u64;
                Ok(f)
            };

            let quadratic_ns = &mut timings.quadratic_ns;
            #[cfg_attr(feature = "parallel", allow(unused_mut))]
            let mut quadratic_terms = || -> Result<_, AkitaError> {
                let start = Instant::now();
                let y_u_ring =
                    SecretRing(CyclotomicRing::<E, CHALLENGE_RING_DIM>::from_coefficients(
                        y_u.map(|v| super::ring::field_from_i32_ct(i32::from(v))),
                    ));
                let y_blinding =
                    &y_priv[layout.pad_offset + pad_setup.params().blinding_digit_offset()..];
                let l_y_ring = CyclotomicRing::<E, CHALLENGE_RING_DIM>::from_coefficients(
                    pad_setup.apply_l_i32(y_blinding)?,
                );
                let l_w_ring = SecretRing(l_y_ring - super::ring::mul_r64(y_u_ring.0, l_s_ring.0));

                let residual_mle_y = SecretRing(match (residual_setup, residual_commitment) {
                    (Some(a_setup), Some(a_cm)) => eval_residual_mle_r64_i32(
                        a_setup,
                        &a_cm.eval_point_htl,
                        &y_priv[..layout.w_k_padded_len],
                    ),
                    _ => zero_r64,
                });
                let pads_y =
                    PadRingValues::new(pad_setup, &y_priv[layout.pad_offset..][..layout.pad_len]);
                let mut e0 = SecretRing(l_w_ring.0);
                let mut e1 = SecretRing(l_s_ring.0);
                let mut xs = SecretRings(Vec::with_capacity(quadratic.product_pairs.len()));
                let mut ys = SecretRings(Vec::with_capacity(quadratic.product_pairs.len()));
                for (idx, pair) in quadratic.product_pairs.iter().enumerate() {
                    // (0, w) = (y_u, y) - y_u * (1, s) => X_p(0, w) = X_p(y_u, y) - y_u * X_p(1, s).
                    let (x_uy, y_uy) =
                        eval_pair_xy_r64(pair, y_u_ring.0, residual_mle_y.0, &pads_y);
                    let x_w = SecretRing(x_uy - super::ring::mul_r64(y_u_ring.0, xs_one.0[idx]));
                    let y_w = SecretRing(y_uy - super::ring::mul_r64(y_u_ring.0, ys_one.0[idx]));
                    let q0_term = SecretRing(super::ring::mul_r64(x_w.0, y_w.0));
                    let b_term = SecretRing(
                        super::ring::mul_r64(xs_one.0[idx], y_w.0)
                            + super::ring::mul_r64(x_w.0, ys_one.0[idx]),
                    );
                    e0.0 += CyclotomicRing::from_coefficients(
                        q0_term.0.coefficients().map(|v| v * pair.mu),
                    );
                    e1.0 += CyclotomicRing::from_coefficients(
                        b_term.0.coefficients().map(|v| v * pair.mu),
                    );
                    xs.0.push(x_w.0);
                    ys.0.push(y_w.0);
                }
                let lam_y = SecretRing(eval_lambda_tot_r64(&quadratic, residual_mle_y.0, &pads_y));
                let lam_w = SecretRing(lam_y.0 - super::ring::mul_r64(y_u_ring.0, lam_s_ring.0));
                e1.0 += lam_w.0;
                *quadratic_ns += start.elapsed().as_nanos() as u64;
                Ok((e0, e1, xs, ys))
            };

            #[cfg(feature = "parallel")]
            let (f, e) = rayon::join(linear, quadratic_terms);
            #[cfg(not(feature = "parallel"))]
            let (f, e) = (linear(), quadratic_terms());
            let f = f?;
            let (e0, e1, xs, ys) = e?;

            let mut first_msg = SecretFields::new(Vec::with_capacity(layout.first_msg_len));
            first_msg.extend_from_slice(&f);
            for ring in [&e0, &e1, &e2] {
                for coeff in ring.0.coefficients() {
                    first_msg.extend((0..E::DEGREE).map(|k| coeff.base_coefficient(k)));
                }
            }
            debug_assert_eq!(first_msg.len(), layout.first_msg_len);

            let start = Instant::now();
            super::ring::encode_negative_binary_bit_major_into(&first_msg, &mut bin_first_msg)?;
            timings.bin_ns += start.elapsed().as_nanos() as u64;
            let start = Instant::now();
            apply_sliced_first_message(first_msg_setup, &bin_first_msg, &mut bin_slice, &mut t_fm)?;
            let compressed_fm =
                PreparedCompression(first_msg_setup.compression()).compress(&t_fm)?;
            timings.commit_ns += start.elapsed().as_nanos() as u64;

            Ok((
                compressed_fm.payload,
                (
                    y_u,
                    first_msg,
                    Zeroizing::new(compressed_fm.witness),
                    xs,
                    ys,
                ),
            ))
        })
        .map_err(|err| AkitaZkProverError::SecretPool(err.to_string()))??;

        let mut candidate = Zeroizing::new([0u8; 256 + 32]);
        for (i, elem) in cm_t_fm.iter().enumerate() {
            candidate[i * F::NUM_BYTES..(i + 1) * F::NUM_BYTES]
                .copy_from_slice(elem.encode().as_ref());
        }

        let mut chosen: Option<([u8; 32], [u8; CHALLENGE_RING_DIM])> = None;
        for _ in 0..MAX_ATTEMPT_NONCE_TRIALS {
            let mut nonce = [0u8; 32];
            rng.fill_bytes(&mut nonce);
            candidate[256..].copy_from_slice(&nonce);
            oracle(&*candidate, &mut challenge_tape);
            let Some(raw) = <E as ChallengeCodec>::decode_challenges(&challenge_tape, 3) else {
                continue;
            };
            let [gate, left, right] = raw.as_slice() else {
                return Err(AkitaError::InvalidProof.into());
            };
            if gate
                .encode()
                .as_ref()
                .first()
                .ok_or(AkitaError::InvalidProof)?
                & 1
                != 0
            {
                continue;
            }
            let c_seed = Zeroizing::new(akita_zk_common::completion::seed_from_challenge_pair(
                left, right,
            )?);
            let c_mod5 = run_secret(|| sample_mod5_challenge_ct(&c_seed))
                .map_err(|err| AkitaZkProverError::SecretPool(err.to_string()))?;
            chosen = Some((nonce, c_mod5));
            break;
        }
        let Some((attempt_nonce, challenge_mod5)) = chosen else {
            continue;
        };

        let start = Instant::now();
        let accepted = run_secret(|| -> Result<_, AkitaZkProverError> {
            let (y_u, first_msg, compression_witness, mut xs, mut ys) = attempt_secrets;
            let outcome = crate::gaussian::transport_attempt_decide_ct(
                &y_u,
                &y_priv,
                &s_i8,
                &precomp,
                &challenge_mod5,
                transport.scale_k,
                params.sigma,
                params.h_priv,
                params.l_box,
                &mut z,
                &mut attempt_rng,
            )?;
            // Single merged accept bit declassification per attempt.
            if !outcome.accepted {
                return Ok(None);
            }

            let z_u = *outcome.z_u;
            let z_u_packed = PackedTransportHead::pack(&z_u)?;
            let z_u_ring = dense_r64_to_ring::<E>(&z_u);
            let mut unreduced_lhs = SecretFields::new([E::zero(); 2 * CHALLENGE_RING_DIM - 1]);
            for (idx, pair) in quadratic.product_pairs.iter().enumerate() {
                let x_z = &mut xs.0[idx];
                let y_z = &mut ys.0[idx];
                *x_z += super::ring::mul_r64(z_u_ring, xs_one.0[idx]);
                *y_z += super::ring::mul_r64(z_u_ring, ys_one.0[idx]);
                add_unreduced_r64_poly_mul(
                    pair.mu,
                    x_z.coefficients(),
                    y_z.coefficients(),
                    &mut unreduced_lhs,
                );
            }
            let theta = SecretFields::new(core::array::from_fn(|k| {
                unreduced_lhs[CHALLENGE_RING_DIM + k]
            }));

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

            Ok(Some((z_u, z_u_packed, aux, theta, first_msg, (xs, ys))))
        })
        .map_err(|err| AkitaZkProverError::SecretPool(err.to_string()))??;
        timings.response_ns += start.elapsed().as_nanos() as u64;
        let Some((z_u, z_u_packed, aux, theta, mut first_msg, response_pairs)) = accepted else {
            continue;
        };

        // Commit accepted (cm_t_fm, attempt_nonce), replay challenge, then absorb z_u (Fix 4).
        transcript.append_values(&cm_t_fm);
        transcript.append(&attempt_nonce);
        let raw_commit = transcript
            .challenge_vector(3)
            .map_err(|_| AkitaError::InvalidProof)?;
        debug_assert_eq!(raw_commit[0].encode().as_ref()[0] & 1, 0);
        transcript.append_bytes(z_u_packed.as_bytes());

        return Ok(TransportSigmaProverOutput {
            message: TransportSigmaProofMessage {
                rho_pow_nonce,
                cm_t_fm,
                attempt_nonce,
                z_u_packed,
            },
            quadratic,
            challenge_mod5,
            z_u,
            z: z.into(),
            aux: aux.into(),
            theta: *theta,
            first_msg: core::mem::take(&mut *first_msg),
            attempts_used: attempt,
            timings,
            response_pairs,
        });
    }

    Err(AkitaZkProverError::AttemptsExhausted {
        attempts: TRANSPORT_MAX_ATTEMPTS,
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

    #[test]
    fn sliced_first_message_matches_direct_products_and_adjoint() {
        check_sliced_first_message::<Prime128Offset6A23801F, 128, 32, 16, 6, 8>();
        check_sliced_first_message::<Prime64Offset59, 64, 64, 32, 4, 1>();
        check_sliced_first_message::<Prime64Offset59, 64, 64, 32, 4, 8>();
    }
}
