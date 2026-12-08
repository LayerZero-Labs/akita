use super::*;
use akita_constant_time::run_secret;

/// Compute `f = N * v_full` (`f_A || f_B || f_p`) on a full Group-0 vector `v_full: &[i32]`.
#[cfg(feature = "prover")]
pub(super) fn apply_linear_map_n_i32<F: Field + CanonicalEncoding>(
    v_full: &[i32],
    layout: &SigmaWitnessLayout,
    anchor: Option<&ResidualAnchorSetup<F>>,
    pad_setup: &PadCommitmentSetup<F>,
) -> Result<Vec<F>, AkitaError> {
    let mut f = Vec::with_capacity(layout.f_a_len + layout.f_b_len + layout.f_p_len);
    if let Some(a) = anchor {
        let block_w_len = a.cols_a() * a.ring_dim();
        let block_t_len = a.n_a() * a.outer_digits() * a.ring_dim();
        for blk in 0..a.live_blocks() {
            let w_blk = &v_full[layout.w_k_offset + blk * block_w_len
                ..layout.w_k_offset + (blk + 1) * block_w_len];
            let t_blk = &v_full[layout.t_hat_a_offset + blk * block_t_len
                ..layout.t_hat_a_offset + (blk + 1) * block_t_len];
            let aw = a.apply_a_a_block_i32(w_blk)?;
            let gt = a.apply_g_outer_block_i32(t_blk)?;
            for (lhs, rhs) in aw.into_iter().zip(gt) {
                f.push(lhs - rhs);
            }
        }
        let b_input = &v_full[layout.t_hat_a_offset..layout.pad_offset];
        let b_out = a.apply_b_a_i32(b_input)?;
        f.extend_from_slice(&b_out);
    }
    let v_p = &v_full[layout.pad_offset..layout.pad_offset + layout.pad_len];
    let f_p = pad_setup.apply_a_p_i32(v_p)?;
    f.extend_from_slice(&f_p);
    Ok(f)
}

/// Output of [`prove_sigma`]: accepted wire message, derived public state, and
/// unexpanded Group 0 (`[z]`) + binary Group 1 (`[aux]`) witnesses for completion.
#[cfg(feature = "prover")]
pub struct SigmaProverOutput<F: Field + CanonicalEncoding> {
    /// Wire proof fragment (`rho_pow_nonce`, `cm(t_D)`, `attempt_nonce`).
    pub message: SigmaProofMessage<F>,
    /// Compiled residual quadratic `Q_\mu` for the drawn `\rho`.
    pub quadratic: CompiledResidualQuadratic<F>,
    /// Accepted sparse challenge `c ∈ R_64`.
    pub challenge: SparseChallenge,
    /// Accepted raw Group-0 response `z = y + c s` (length `layout.n_z`).
    pub z: Vec<i32>,
    /// Accepted binary Group-1 auxiliary witness `[aux] ∈ {-1, 0}^{layout.n_aux}`.
    pub aux: Vec<i8>,
    /// Exact polynomial quotient `\theta` (`deg <= 62`, 63 coefficients).
    pub theta: [F; QUOTIENT_THETA_LEN],
    /// First-message witness `V = (f, E_0, E_1, h)`.
    pub v_first_msg: Vec<F>,
    /// Number of attempts executed before acceptance (`1..=max_attempts`).
    pub attempts_used: usize,
}
/// Precomputes `h = Q_\mu(1, s)` and `L s = L r_p` once, then runs up to
/// `params.max_attempts` constant-time Gaussian + `Rej1` attempts using a
/// non-mutating transcript oracle before committing only the accepted
/// `(cm(t_D), attempt_nonce)` to `transcript`.
///
/// # Errors
///
/// Returns [`WhiteoutProverError::AttemptsExhausted`] if all attempts reject
/// (rerunnable with fresh coins), or a fatal error on invalid inputs/relations.
#[cfg(feature = "prover")]
#[allow(clippy::too_many_arguments)]
pub fn prove_sigma<F, T, R>(
    relation: &ResidualRelation<F>,
    pad_setup: &PadCommitmentSetup<F>,
    pad_opening: &PadOpening<F>,
    anchor_setup: Option<&ResidualAnchorSetup<F>>,
    anchor_commitment: Option<&ResidualAnchorCommitment<F>>,
    anchor_witness: Option<&ResidualAnchorWitness<F>>,
    first_msg_setup: &FirstMessageCommitSetup<F>,
    layout: &SigmaWitnessLayout,
    params: &SigmaParams,
    transcript: &mut T,
    rng: &mut R,
) -> Result<SigmaProverOutput<F>, WhiteoutProverError>
where
    F: Field + CanonicalEncoding + Encoding + ChallengeCodec,
    T: FieldTranscript<F> + ProverTranscript,
    R: RngCore + CryptoRng,
{
    let has_anchor = anchor_setup.is_some();
    if has_anchor != anchor_commitment.is_some() || has_anchor != anchor_witness.is_some() {
        return Err(WhiteoutProverError::InvalidParameters(
            "anchor setup, commitment, and witness presence must match".into(),
        ));
    }
    if params.max_attempts == 0 {
        return Err(WhiteoutProverError::InvalidParameters(
            "max_attempts must be positive".into(),
        ));
    }

    // Step 1: Combine — draw rho with local PoW pricing.
    let ell = compute_aggregation_ell(relation, pad_setup.params().num_operand_pads)?;
    let rho_pow_bits = aggregation_rho_pow_bits(ell);
    let rho_pow_nonce = transcript
        .public_grind(rho_pow_bits)
        .map_err(|_| AkitaError::InvalidProof)?;
    let rho = transcript
        .challenge_vector(ell)
        .map_err(|_| AkitaError::InvalidProof)?;
    let quadratic = CompiledResidualQuadratic::compile(relation, pad_setup, has_anchor, &rho)?;

    // Assemble the exact full residual witness s (in i8 and i32 forms).
    let mut s_i8 = Zeroizing::new(vec![0i8; layout.n_z]);
    if let (Some(a_setup), Some(a_wit)) = (anchor_setup, anchor_witness) {
        if a_wit.w_k.len() != a_setup.w_k_len() {
            return Err(AkitaError::InvalidSize {
                expected: a_setup.w_k_len(),
                actual: a_wit.w_k.len(),
            }
            .into());
        }
        if a_wit.t_hat_a.len() != a_setup.t_hat_a_len() {
            return Err(AkitaError::InvalidSize {
                expected: a_setup.t_hat_a_len(),
                actual: a_wit.t_hat_a.len(),
            }
            .into());
        }
        if a_wit.r_a.len() != a_setup.r_a_len() {
            return Err(AkitaError::InvalidSize {
                expected: a_setup.r_a_len(),
                actual: a_wit.r_a.len(),
            }
            .into());
        }
        s_i8[layout.w_k_offset..layout.w_k_offset + a_wit.w_k.len()].copy_from_slice(&a_wit.w_k);
        s_i8[layout.t_hat_a_offset..layout.t_hat_a_offset + a_wit.t_hat_a.len()]
            .copy_from_slice(&a_wit.t_hat_a);
        s_i8[layout.r_a_offset..layout.r_a_offset + a_wit.r_a.len()].copy_from_slice(&a_wit.r_a);
    }
    s_i8[layout.pad_offset..layout.pad_offset + layout.pad_len]
        .copy_from_slice(pad_opening.witness_digits());

    let s_i32: Vec<i32> = s_i8.iter().map(|&d| i32::from(d)).collect();

    // Precompute witness-only R_64 quantities ONCE before the attempt loop:
    //   h = Q_mu(1, s), L s = L r_p, X_p(1, s), Y_p(1, s).
    let one_r64 = CyclotomicRing::<F, CHALLENGE_RING_DIM>::one();
    let zero_r64 = CyclotomicRing::<F, CHALLENGE_RING_DIM>::zero();
    let anchor_mle_s = match (anchor_setup, anchor_commitment) {
        (Some(a_setup), Some(a_cm)) => eval_anchor_mle_r64_i32(
            a_setup,
            &a_cm.eval_point_htl,
            &s_i32[..layout.w_k_padded_len],
        ),
        _ => zero_r64,
    };

    let mut xs_one = Vec::with_capacity(quadratic.product_pairs.len());
    let mut ys_one = Vec::with_capacity(quadratic.product_pairs.len());
    let mut h_ring = CyclotomicRing::<F, CHALLENGE_RING_DIM>::from_coefficients({
        let mut c = [F::zero(); CHALLENGE_RING_DIM];
        c[0] = quadratic.kappa_const;
        c
    });
    for pair in &quadratic.product_pairs {
        let (x_s, y_s) = eval_pair_xy_r64(
            pair,
            one_r64,
            &s_i32,
            layout,
            anchor_setup,
            anchor_mle_s,
            pad_setup,
        );
        let prod = x_s * y_s;
        h_ring += CyclotomicRing::from_coefficients(prod.coefficients().map(|v| v * pair.mu));
        xs_one.push(x_s);
        ys_one.push(y_s);
    }
    h_ring += eval_lambda_tot_r64(
        &quadratic,
        &s_i32,
        layout,
        anchor_setup,
        anchor_mle_s,
        pad_setup,
    );

    // Honest sanity check: ct(h) MUST equal 0 whenever s satisfies R_res and ct(g) == 0.
    if !h_ring.coefficients()[0].is_zero() {
        return Err(WhiteoutProverError::Zk(ZkError::InvalidRelation {
            reason: "witness fails residual relation (ct(h) != 0)",
        }));
    }
    let l_s_ring =
        CyclotomicRing::<F, CHALLENGE_RING_DIM>::from_coefficients(*pad_opening.cross_term_image());

    // Non-mutating transcript oracle for trial attempts.
    let oracle = transcript.verifier_message_oracle();
    let challenge_tape_len = <F as ChallengeCodec>::challenge_bytes(3)
        .ok_or_else(|| AkitaError::InvalidSetup("challenge_bytes(3) unsupported".into()))?;
    let mut challenge_tape = vec![0u8; challenge_tape_len];

    // Precompute private index list when public spans are non-empty.
    let has_public_spans = layout.n_pub > 0;
    let priv_indices: Vec<usize> = if has_public_spans {
        (0..layout.n_z).filter(|&i| !layout.is_public(i)).collect()
    } else {
        Vec::new()
    };

    // Step 2-4: Staged Rej1 attempt loop.
    for attempt in 1..=params.max_attempts {
        // 1. Sample y_priv ← D_sigma^{N_priv}, y_pub = 0.
        let y_priv = sample_gaussian_i32_vec(layout.n_priv, params.sigma, rng)?;
        let y_full: Vec<i32> = if !has_public_spans {
            y_priv
        } else {
            let mut full = vec![0i32; layout.n_z];
            for (&idx, &val) in priv_indices.iter().zip(y_priv.iter()) {
                full[idx] = val;
            }
            full
        };

        // 2. Compute f = N y, E_0 = L y + Q_mu(0, y), E_1 = L s + B_mu((1, s), (0, y)).
        let f = run_secret(|| apply_linear_map_n_i32(&y_full, layout, anchor_setup, pad_setup))
            .map_err(|err| WhiteoutProverError::SecretPool(err.to_string()))??;
        let y_salt = &y_full[layout.pad_offset + pad_setup.params().salt_digit_offset()..];
        let l_y_ring = CyclotomicRing::<F, CHALLENGE_RING_DIM>::from_coefficients(
            pad_setup.apply_l_i32(y_salt)?,
        );
        let anchor_mle_y = match (anchor_setup, anchor_commitment) {
            (Some(a_setup), Some(a_cm)) => eval_anchor_mle_r64_i32(
                a_setup,
                &a_cm.eval_point_htl,
                &y_full[..layout.w_k_padded_len],
            ),
            _ => zero_r64,
        };

        let mut e0_ring = l_y_ring;
        let mut e1_ring = l_s_ring;
        for (idx, pair) in quadratic.product_pairs.iter().enumerate() {
            let (x_y, y_y) = eval_pair_xy_r64(
                pair,
                zero_r64,
                &y_full,
                layout,
                anchor_setup,
                anchor_mle_y,
                pad_setup,
            );
            let q0_term = x_y * y_y;
            let b_term = xs_one[idx] * y_y + x_y * ys_one[idx];
            e0_ring +=
                CyclotomicRing::from_coefficients(q0_term.coefficients().map(|v| v * pair.mu));
            e1_ring +=
                CyclotomicRing::from_coefficients(b_term.coefficients().map(|v| v * pair.mu));
        }
        e1_ring += eval_lambda_tot_r64(
            &quadratic,
            &y_full,
            layout,
            anchor_setup,
            anchor_mle_y,
            pad_setup,
        );

        // 3. Form V = (f, E_0, E_1, h), Bin(V), t_D = A_D Bin(V), and cm(t_D).
        let mut v_first_msg = Vec::with_capacity(layout.v_len);
        v_first_msg.extend_from_slice(&f);
        v_first_msg.extend_from_slice(e0_ring.coefficients());
        v_first_msg.extend_from_slice(e1_ring.coefficients());
        v_first_msg.extend_from_slice(h_ring.coefficients());
        debug_assert_eq!(v_first_msg.len(), layout.v_len);

        let bin_v = encode_negative_binary_bit_major(&v_first_msg)?;
        let t_d = first_msg_setup.apply_a_d_i8(&bin_v)?;
        let compressed_d = first_msg_setup.compression().compress(&t_d)?;
        debug_assert_eq!(compressed_d.payload.len(), COMPRESSED_PAYLOAD_LEN);

        // Encode cm(t_D) once into the 288-byte trial buffer [cm(t_D) (256B) || nonce (32B)].
        let mut candidate = [0u8; COMPRESSED_PAYLOAD_LEN * 16 + 32];
        for (i, elem) in compressed_d.payload.iter().enumerate() {
            candidate[i * 16..(i + 1) * 16].copy_from_slice(elem.encode().as_ref());
        }

        // 4. Inner nonce loop for 1-bit work gate W = 0 + constant-time challenge draw.
        let mut chosen: Option<([u8; 32], SparseChallenge)> = None;
        for _ in 0..MAX_ATTEMPT_NONCE_TRIALS {
            let mut nonce = [0u8; 32];
            rng.fill_bytes(&mut nonce);
            candidate[COMPRESSED_PAYLOAD_LEN * 16..].copy_from_slice(&nonce);
            oracle(&candidate, &mut challenge_tape);
            let Some(raw) = <F as ChallengeCodec>::decode_challenges(&challenge_tape, 3) else {
                continue;
            };
            // 1-bit work gate W = 0.
            if (raw[0].encode().as_ref()[0] & 1) != 0 {
                continue;
            }
            let mut c_seed = [0u8; 32];
            c_seed[..16].copy_from_slice(raw[1].encode().as_ref());
            c_seed[16..].copy_from_slice(raw[2].encode().as_ref());
            let c = sample_challenge_ct(&c_seed)?;
            chosen = Some((nonce, c));
            break;
        }
        let Some((attempt_nonce, challenge)) = chosen else {
            continue;
        };

        // 5. Compute shift v = c * s and z = y + v; run constant-time Rej1 on z_priv!
        let c_dense = sparse_challenge_to_dense_r64(&challenge);
        let mut shift_full = vec![0i32; layout.n_z];
        if let Some(a_setup) = anchor_setup {
            let anchor_shift = mul_r64_challenge_on_rd_i8(
                &c_dense,
                a_setup.ring_dim(),
                &s_i8[..layout.pad_offset],
            );
            shift_full[..layout.pad_offset].copy_from_slice(&anchor_shift);
        }
        let pad_shift = mul_r64_challenge_on_rd_i8(
            &c_dense,
            pad_setup.params().ring_dim,
            &s_i8[layout.pad_offset..],
        );
        shift_full[layout.pad_offset..].copy_from_slice(&pad_shift);

        let rej_outcome = if !has_public_spans {
            let mut z_cand = vec![0i32; layout.n_z];
            for ((dst, &y), &v) in z_cand.iter_mut().zip(y_full.iter()).zip(shift_full.iter()) {
                *dst = y.checked_add(v).ok_or_else(|| {
                    WhiteoutProverError::InvalidParameters("z coordinate overflowed i32".into())
                })?;
            }
            let outcome = rej1_decide_with_stats_ct(
                &z_cand,
                &shift_full,
                params.sigma,
                params.alpha,
                params.tau_rej,
                params.h_priv,
                params.l_box,
                rng,
            )?;
            if !outcome.accepted {
                continue;
            }
            (outcome, z_cand)
        } else {
            let mut z_priv_cand = Vec::with_capacity(layout.n_priv);
            let mut v_priv = Vec::with_capacity(layout.n_priv);
            for &idx in &priv_indices {
                let v = shift_full[idx];
                let z = y_full[idx].checked_add(v).ok_or_else(|| {
                    WhiteoutProverError::InvalidParameters("z_priv overflowed i32".into())
                })?;
                z_priv_cand.push(z);
                v_priv.push(v);
            }
            let outcome = rej1_decide_with_stats_ct(
                &z_priv_cand,
                &v_priv,
                params.sigma,
                params.alpha,
                params.tau_rej,
                params.h_priv,
                params.l_box,
                rng,
            )?;
            if !outcome.accepted {
                continue;
            }
            // Only on accept: assemble full z including z_pub = c * s_pub.
            let mut z_full = shift_full;
            for (&idx, &zp) in priv_indices.iter().zip(z_priv_cand.iter()) {
                z_full[idx] = zp;
            }
            (outcome, z_full)
        };
        let (_outcome, z) = rej_outcome;

        // 6. Commit accepted (cm(t_D), attempt_nonce) to the real transcript!
        transcript.append_values(&compressed_d.payload);
        transcript.append(&attempt_nonce);
        let raw_commit = transcript
            .challenge_vector(3)
            .map_err(|_| AkitaError::InvalidProof)?;
        debug_assert_eq!(raw_commit[0].encode().as_ref()[0] & 1, 0);

        // Compute exact polynomial quotient theta (deg <= 62):
        //   sum_p mu_p [X_p(c, z)](X) [Y_p(c, z)](X) = [H_{z, aux}](X) + (X^64 + 1) theta(X).
        let c_ring = sparse_challenge_to_ring::<F>(&challenge);
        let anchor_mle_z = match (anchor_setup, anchor_commitment) {
            (Some(a_setup), Some(a_cm)) => {
                eval_anchor_mle_r64_i32(a_setup, &a_cm.eval_point_htl, &z[..layout.w_k_padded_len])
            }
            _ => zero_r64,
        };
        let mut unreduced_lhs = [F::zero(); 2 * CHALLENGE_RING_DIM - 1];
        for pair in &quadratic.product_pairs {
            let (x_z, y_z) = eval_pair_xy_r64(
                pair,
                c_ring,
                &z,
                layout,
                anchor_setup,
                anchor_mle_z,
                pad_setup,
            );
            add_unreduced_r64_poly_mul(
                pair.mu,
                x_z.coefficients(),
                y_z.coefficients(),
                &mut unreduced_lhs,
            );
        }
        // Any degree-<=126 polynomial P(X) satisfies P(X) = [P mod (X^64+1)](X) + (X^64 + 1) * theta(X)
        // where theta[k] = P[64 + k] for k = 0..63!
        let theta: [F; QUOTIENT_THETA_LEN] =
            core::array::from_fn(|k| unreduced_lhs[CHALLENGE_RING_DIM + k]);

        // Debug sanity check: verify [LHS mod (X^64 + 1)] == H_{z, aux}!
        #[cfg(debug_assertions)]
        {
            let mut reduced_lhs = [F::zero(); CHALLENGE_RING_DIM];
            reduced_lhs.copy_from_slice(&unreduced_lhs[..CHALLENGE_RING_DIM]);
            for k in 0..QUOTIENT_THETA_LEN {
                reduced_lhs[k] -= theta[k];
            }
            let z_salt = &z[layout.pad_offset + pad_setup.params().salt_digit_offset()..];
            let l_z = CyclotomicRing::<F, CHALLENGE_RING_DIM>::from_coefficients(
                pad_setup.apply_l_i32(z_salt)?,
            );
            let lam_z = eval_lambda_tot_r64(
                &quadratic,
                &z,
                layout,
                anchor_setup,
                anchor_mle_z,
                pad_setup,
            );
            let c_sq = c_ring * c_ring;
            let kappa_c_sq = CyclotomicRing::from_coefficients(
                c_sq.coefficients().map(|v| v * quadratic.kappa_const),
            );
            let h_rhs =
                (c_sq * h_ring + c_ring * e1_ring + e0_ring) - l_z - (c_ring * lam_z) - kappa_c_sq;
            debug_assert_eq!(
                &reduced_lhs,
                h_rhs.coefficients(),
                "ring-product identity failed on accepted z!"
            );
        }

        // Pack Group 1 ([aux]) = Bin(V) || Bin(theta) || xi_a || xi_p || xi_D (all in {-1, 0}).
        let bin_theta = encode_negative_binary_bit_major(&theta)?;
        let mut aux = Vec::with_capacity(layout.n_aux);
        aux.extend_from_slice(&bin_v);
        aux.extend_from_slice(&bin_theta);
        if let Some(a_wit) = anchor_witness {
            aux.extend_from_slice(&a_wit.u_a_compression_witness);
        }
        aux.extend_from_slice(&pad_opening.compressed().witness);
        aux.extend_from_slice(&compressed_d.witness);
        debug_assert_eq!(aux.len(), layout.n_aux);

        return Ok(SigmaProverOutput {
            message: SigmaProofMessage {
                rho_pow_nonce,
                cm_t_d: compressed_d.payload,
                attempt_nonce,
            },
            quadratic,
            challenge,
            z,
            aux,
            theta,
            v_first_msg,
            attempts_used: attempt,
        });
    }

    Err(WhiteoutProverError::AttemptsExhausted {
        attempts: params.max_attempts,
    })
}
