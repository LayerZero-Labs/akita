use super::*;

/// Succinct verifier evaluation of `(A_z_lin(r_z), A_aux_lin(r_aux))` using
/// structured matrix adjoints and `O(nu)` tensor MLE evaluation (NEVER allocating
/// `O(2^nu_z)` or `O(2^nu_aux)` tables).
#[allow(clippy::too_many_arguments)]
fn eval_verifier_linear_weights<F: Field + CanonicalEncoding>(
    batch: &AffineBatchWeights<F>,
    layout: &SigmaWitnessLayout,
    pad_setup: &PadCommitmentSetup<F>,
    anchor_setup: Option<&ResidualAnchorSetup<F>>,
    anchor_cm: Option<&ResidualAnchorCommitment<F>>,
    first_msg_setup: &FirstMessageCommitSetup<F>,
    quadratic: &CompiledResidualQuadratic<F>,
    challenge: &SparseChallenge,
    r_z: &[F],
    r_aux: &[F],
) -> Result<(F, F), AkitaError> {
    let rows = batch.rows;
    let mut a_z_eval = F::zero();
    let mut a_aux_eval = F::zero();

    // --- Group 0 ([z]) MLE at r_z ---
    if let Some(a_setup) = anchor_setup {
        let block_w_len = a_setup.cols_a() * a_setup.ring_dim();
        let block_t_len = a_setup.n_a() * a_setup.outer_digits() * a_setup.ring_dim();
        let block_fa_len = a_setup.n_a() * a_setup.ring_dim();
        for blk in 0..a_setup.live_blocks() {
            let w_fa_blk = &batch.eta_w
                [rows.fa_start + blk * block_fa_len..rows.fa_start + (blk + 1) * block_fa_len];
            a_z_eval += a_setup.eval_a_a_transpose_mle_le(
                w_fa_blk,
                layout.w_k_offset + blk * block_w_len,
                r_z,
            )?;
            let g_t = a_setup.eval_g_outer_transpose(w_fa_blk)?;
            a_z_eval -= eval_segment_mle_le(layout.t_hat_a_offset + blk * block_t_len, &g_t, r_z);
        }
        let w_fb = &batch.eta_w[rows.fb_start..rows.fb_start + layout.f_b_len];
        a_z_eval += a_setup.eval_b_a_transpose_mle_le(w_fb, layout.t_hat_a_offset, r_z)?;
    }

    // Pad A_p^T and -w_lift * L^T(alpha_pows).
    let w_fp = &batch.eta_w[rows.fp_start..rows.fp_start + layout.f_p_len];
    a_z_eval += pad_setup.eval_a_p_transpose_mle_le(w_fp, layout.pad_offset, r_z)?;

    let l_weights: [F; CHALLENGE_RING_DIM] =
        core::array::from_fn(|t| -(batch.w_lift * batch.alpha_pows.coefficients()[t]));
    a_z_eval += pad_setup.eval_l_transpose_mle_le(
        &l_weights,
        layout.pad_offset + pad_setup.params().salt_digit_offset(),
        r_z,
    )?;

    // Lambda_tot(z) lift weights on pads:
    a_z_eval += eval_pad_terms_adjoint_mle_le(
        pad_setup,
        layout.pad_offset,
        &quadratic.total_pad_weights,
        batch.w_lam_r64,
        r_z,
    );
    // Mask g(z_p):
    let radix = F::from_u64(16);
    {
        let mut power = F::one();
        for h in 0..PAD_DIGITS_PER_SCALAR {
            let mut plane = F::zero();
            for t in 0..CHALLENGE_RING_DIM {
                let idx = layout.pad_offset + pad_setup.params().mask_g_scalar_offset(h, t);
                plane += batch.w_lam_r64.coefficients()[t] * eq_eval_le_index(r_z, idx);
            }
            a_z_eval += power * plane;
            power *= radix;
        }
    }
    // Scalarity rows:
    let c_ring = sparse_challenge_to_ring::<F>(challenge);
    let neg_c = CyclotomicRing::from_coefficients(c_ring.coefficients().map(|v| -v));
    for (op_idx, scal_mult) in quadratic.scalarity_multipliers.iter().enumerate() {
        let adj = r64_eval_adjoint_weights(neg_c * *scal_mult, batch.alpha_pows);
        let mut power = F::one();
        for h in 0..PAD_DIGITS_PER_SCALAR {
            let scale = batch.w_lift * power;
            let mut plane = F::zero();
            for (t, &weight) in adj.iter().enumerate() {
                let idx =
                    layout.pad_offset + pad_setup.params().const_op_scalar_offset(op_idx, h, t);
                plane += weight * eq_eval_le_index(r_z, idx);
            }
            a_z_eval += scale * plane;
            power *= radix;
        }
    }
    // Product Row U on const_ops:
    for (op_idx, &op_scale) in batch.u_const_op_scales.iter().enumerate() {
        if op_scale.is_zero() {
            continue;
        }
        let mut power = F::one();
        for h in 0..PAD_DIGITS_PER_SCALAR {
            let scale = op_scale * power;
            let mut plane = F::zero();
            for t in 0..CHALLENGE_RING_DIM {
                let idx =
                    layout.pad_offset + pad_setup.params().const_op_scalar_offset(op_idx, h, t);
                plane += batch.alpha_pows.coefficients()[t] * eq_eval_le_index(r_z, idx);
            }
            a_z_eval += scale * plane;
            power *= radix;
        }
    }
    // Product Row W on pads:
    if !batch.y_pad_weights.is_empty() {
        a_z_eval += eval_pad_terms_adjoint_mle_le(
            pad_setup,
            layout.pad_offset,
            &batch.y_pad_weights,
            batch.w_y_r64,
            r_z,
        );
    }

    // Anchor w_k evaluation claims (O(nu_z + d_a)!):
    if let (Some(a_setup), Some(a_cm)) = (anchor_setup, anchor_cm) {
        a_z_eval += eval_anchor_mle_adjoint_at_r_z(
            a_setup,
            &a_cm.eval_point_htl,
            quadratic.total_witness_weight,
            batch.w_lam_r64,
            r_z,
        );
        a_z_eval += eval_anchor_mle_adjoint_at_r_z(
            a_setup,
            &a_cm.eval_point_htl,
            batch.y_witness_weight,
            batch.w_y_r64,
            r_z,
        );
    }

    // --- Group 1 ([aux]) MLE at r_aux ---
    // 1. Bin(V): G_1^T v_weights + A_D^T w_ad.
    a_aux_eval += eval_g1_transpose_mle_le(layout.bin_v_offset, &batch.v_weights, r_aux);
    let w_ad = &batch.eta_w[rows.ad_start..rows.ad_start + FIRST_MSG_IMAGE_LEN];
    a_aux_eval += first_msg_setup.eval_a_d_transpose_mle_le(w_ad, layout.bin_v_offset, r_aux)?;

    // 2. Bin(theta): G_1^T theta_weights.
    a_aux_eval += eval_g1_transpose_mle_le(layout.bin_theta_offset, &batch.theta_weights, r_aux);

    // 3. Compression chains (xi_a, xi_p, xi_D).
    let mut eval_chain = |comp: &TwoLevelBinaryCompression<F>,
                          base_offset: usize,
                          xi1_g1_w: &[F],
                          l1_start: usize,
                          l2_start: usize|
     -> Result<(), AkitaError> {
        let xi1_len = comp.xi1_len();
        a_aux_eval += eval_g1_transpose_mle_le(base_offset, xi1_g1_w, r_aux);
        let w_l1: [F; COMPRESSION_D1] = core::array::from_fn(|i| batch.eta_w[l1_start + i]);
        let w_l2: [F; COMPRESSION_D2] = core::array::from_fn(|i| batch.eta_w[l2_start + i]);
        a_aux_eval += comp.eval_k1_transpose_mle_le(&w_l1, base_offset, r_aux)?;
        a_aux_eval -= eval_g1_transpose_mle_le(base_offset + xi1_len, &w_l1, r_aux);
        a_aux_eval += comp.eval_k2_transpose_mle_le(&w_l2, base_offset + xi1_len, r_aux)?;
        Ok(())
    };

    if let Some(a_setup) = anchor_setup {
        eval_chain(
            a_setup.u_a_compression(),
            layout.xi_a_offset,
            &batch.xi_a1_g1_weights,
            rows.xi_a_l1_start,
            rows.xi_a_l2_start,
        )?;
    }
    eval_chain(
        pad_setup.compression(),
        layout.xi_p_offset,
        &batch.xi_p1_g1_weights,
        rows.xi_p_l1_start,
        rows.xi_p_l2_start,
    )?;
    eval_chain(
        first_msg_setup.compression(),
        layout.xi_d_offset,
        &batch.xi_d1_g1_weights,
        rows.xi_d_l1_start,
        rows.xi_d_l2_start,
    )?;

    Ok((a_z_eval, a_aux_eval))
}

/// Verify Whiteout's unexpanded two-group clear completion over a [`CheckedTranscript`].
///
/// Enforces the exact Fiat-Shamir transcript order, fail-fast integer projection
/// bounds, succinct verifier evaluation of `(A_z_lin(r_z), A_aux_lin(r_aux))`,
/// exact limb recombination `v_z == v_z_lo + 2^16 * v_z_hi`, and unified clear
/// Akita multi-group opening verification.
#[allow(clippy::too_many_arguments)]
pub fn verify_completion<F, T, Pcs>(
    quadratic: &CompiledResidualQuadratic<F>,
    challenge: &SparseChallenge,
    cm_t_d_payload: &[F],
    pad_setup: &PadCommitmentSetup<F>,
    pad_cm_payload: &[F],
    anchor_setup: Option<&ResidualAnchorSetup<F>>,
    anchor_cm: Option<&ResidualAnchorCommitment<F>>,
    first_msg_setup: &FirstMessageCommitSetup<F>,
    layout: &SigmaWitnessLayout,
    params: &SigmaParams,
    pcs: &Pcs,
    proof: &CompletionProof<F, Pcs::Commitment, Pcs::OpeningProof>,
    transcript: &mut T,
) -> Result<(), AkitaError>
where
    F: Field + CanonicalEncoding + Encoding,
    T: FieldTranscript<F> + CheckedTranscript,
    Pcs: CompletionPcsVerifier<F>,
{
    let nu_z = params.projection_plan.nu_z() as usize;
    let nu_aux = layout.nu_aux;
    let nu = nu_z.max(nu_aux);

    // 1. Absorb pre-seed completion root commitments BEFORE drawing seed_Pi.
    pcs.absorb_commitment(&proof.root_commitment, transcript)?;

    // 2. Draw seed_Pi (0 PoW bits), absorb packed_projection, and fail-fast verify (y_Pi, B_z).
    let seed_pi = derive_32_byte_seed::<F, _>(transcript)?;
    transcript.append_bytes(&proof.packed_projection);
    let proj_resp =
        ProjectionResponse::decode_packed(&params.projection_plan, &proof.packed_projection)?;

    // 3. Replay alpha_eval (7-bit PoW) and product sumcheck (when n_prod > 0).
    transcript
        .check_public_grind(ALPHA_EVAL_POW_BITS, proof.alpha_eval_nonce)
        .map_err(|_| AkitaError::InvalidProof)?;
    let alpha_eval: F = transcript
        .challenge()
        .map_err(|_| AkitaError::InvalidProof)?;

    let n_prod = quadratic.product_pairs.len();
    let prod_verif = if n_prod > 0 {
        let (t_prod, p_proof) = proof
            .product_sumcheck
            .as_ref()
            .ok_or(AkitaError::InvalidProof)?;
        let a = if n_prod <= 1 {
            0
        } else {
            (usize::BITS - (n_prod - 1).leading_zeros()) as usize
        };
        if a > MAX_PRODUCT_SUMCHECK_VARS {
            return Err(AkitaError::InvalidProof);
        }
        let pv =
            verify_product_sumcheck(a, *t_prod, PRODUCT_SUMCHECK_POW_BITS, p_proof, transcript)?;
        // Since Z_p = 0 identically in our product sumcheck, v_eval MUST be 0!
        if !pv.v_eval.is_zero() {
            return Err(AkitaError::InvalidProof);
        }
        Some((*t_prod, pv))
    } else {
        if proof.product_sumcheck.is_some() {
            return Err(AkitaError::InvalidProof);
        }
        None
    };

    // 4. Replay fused-sumcheck batching challenges with exact PoW verification.
    let m_pi = params.projection_plan.num_outputs();
    transcript
        .check_public_grind(LAMBDA_POW_BITS, proof.lambda_nonce)
        .map_err(|_| AkitaError::InvalidProof)?;
    let lambda = transcript
        .challenge_vector(m_pi)
        .map_err(|_| AkitaError::InvalidProof)?;

    let row_layout = AffineRowLayout::compute(layout, n_prod > 0)?;
    transcript
        .check_public_grind(ETA_TAU_PAD_POW_BITS, proof.eta_tau_pad_nonce)
        .map_err(|_| AkitaError::InvalidProof)?;
    let eta_and_pad = transcript
        .challenge_vector(row_layout.b_row + 1 + nu)
        .map_err(|_| AkitaError::InvalidProof)?;
    let eta = &eta_and_pad[..row_layout.b_row];
    let tau_grp = eta_and_pad[row_layout.b_row];
    let tau_pad = eta_and_pad[row_layout.b_row + 1..].to_vec();

    transcript
        .check_public_grind(TAU_AUX_POW_BITS, proof.tau_aux_nonce)
        .map_err(|_| AkitaError::InvalidProof)?;
    let tau_aux = transcript
        .challenge_vector(nu_aux)
        .map_err(|_| AkitaError::InvalidProof)?;

    transcript
        .check_public_grind(GAMMA_ZETA_POW_BITS, proof.gamma_zeta_nonce)
        .map_err(|_| AkitaError::InvalidProof)?;
    let gz = transcript
        .challenge_vector(2)
        .map_err(|_| AkitaError::InvalidProof)?;
    let gamma_lin = gz[0];
    let zeta = gz[1];

    // 5. Compute small row weights and run succinct fused sumcheck verification.
    let prod_claims = prod_verif.as_ref().map(|(t_prod, pv)| ProdTerminalClaims {
        t_prod: *t_prod,
        r_prod: &pv.r_prod,
        u_eval: pv.u_eval,
        w_eval: pv.w_eval,
    });
    let batch = compute_affine_batch_weights(
        layout,
        pad_setup,
        anchor_setup,
        anchor_cm,
        pad_cm_payload,
        cm_t_d_payload,
        quadratic,
        challenge,
        alpha_eval,
        prod_claims,
        eta,
    )?;

    let fused_instance = FusedSumcheckInstance {
        projection_plan: params.projection_plan,
        seed_pi,
        active_z_len: layout.n_z,
        nu_aux,
        active_aux_len: layout.n_aux,
        b_z: proj_resp.b_z,
        y_pi: proj_resp.y,
        b_eta: batch.b_eta,
        lambda,
        tau_grp,
        tau_pad,
        tau_aux,
        gamma_lin,
        zeta,
        pow_bits_per_round: FUSED_SUMCHECK_POW_BITS,
    };

    let fused_verif = verify_fused_sumcheck(
        &fused_instance,
        &proof.fused_sumcheck,
        transcript,
        |r_z, r_aux| {
            eval_verifier_linear_weights(
                &batch,
                layout,
                pad_setup,
                anchor_setup,
                anchor_cm,
                first_msg_setup,
                quadratic,
                challenge,
                r_z,
                r_aux,
            )
        },
    )?;

    // 6. Absorb and check exact limb recombination v_z == v_z_lo + 2^16 * v_z_hi!
    transcript.append_values(&[proof.v_z_lo, proof.v_z_hi]);
    if proof.v_z_lo + F::from_u64(LIMB_RADIX_U64) * proof.v_z_hi != fused_verif.v_z {
        return Err(AkitaError::InvalidProof);
    }

    // 7. Derive 32-byte session tag and verify ONE unified clear Akita opening!
    let session_tag = derive_32_byte_seed::<F, _>(transcript)?;
    pcs.verify_opening(
        &proof.root_commitment,
        nu_z,
        nu_aux,
        &fused_verif.r_z,
        proof.v_z_lo,
        proof.v_z_hi,
        &fused_verif.r_aux,
        fused_verif.v_aux,
        &proof.opening_proof,
        &session_tag,
    )
}
