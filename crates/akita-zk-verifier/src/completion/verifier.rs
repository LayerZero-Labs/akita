use super::*;
use crate::backend::telemetry::VerifyTimer;

/// Succinct verifier evaluation of `(A_z_lin(r_z), A_resux_lin(r_aux))` using
/// structured matrix adjoints and `O(nu)` tensor MLE evaluation (NEVER allocating
/// `O(2^nu_z)` or `O(2^nu_aux)` tables).
#[allow(clippy::too_many_arguments)]
pub fn eval_verifier_linear_weights<
    B: Field + CanonicalEncoding,
    F: ExtField<B> + MatrixWeight<B>,
    const D1: usize,
    const D2: usize,
    const N: usize,
    const S: usize,
    const A_FM: usize,
>(
    batch: &AffineBatchWeights<F>,
    layout: &SigmaWitnessLayout,
    pad_setup: &PadCommitmentSetup<B, F, D1, D2, N>,
    residual_setup: Option<&ResidualCommitmentSetup<B, D1, D2, N>>,
    residual_cm: Option<&ResidualCommitment<B, F>>,
    first_msg_setup: &FirstMessageCommitSetup<B, A_FM, D1, D2, N, S>,
    quadratic: &CompiledResidualQuadratic<F>,
    challenge: &SparseChallenge,
    r_z: &[F],
    r_aux: &[F],
    matrix_answers: Option<[F; 2]>,
) -> Result<(F, F), AkitaError> {
    let c_dense = sparse_challenge_to_dense_r64(challenge);
    eval_verifier_linear_weights_dense(
        batch,
        layout,
        pad_setup,
        residual_setup,
        residual_cm,
        first_msg_setup,
        quadratic,
        &c_dense,
        r_z,
        r_aux,
        matrix_answers,
    )
}

/// Succinct verifier evaluation of `(A_z_lin(r_z), A_aux_lin(r_aux))` for an
/// arbitrary dense $R_{64}$ multiplier (`c_dense` = sparse challenge or verified `z_u`).
#[allow(clippy::too_many_arguments)]
pub fn eval_verifier_linear_weights_dense<
    B: Field + CanonicalEncoding,
    F: ExtField<B> + MatrixWeight<B>,
    const D1: usize,
    const D2: usize,
    const N: usize,
    const S: usize,
    const A_FM: usize,
>(
    batch: &AffineBatchWeights<F>,
    layout: &SigmaWitnessLayout,
    pad_setup: &PadCommitmentSetup<B, F, D1, D2, N>,
    residual_setup: Option<&ResidualCommitmentSetup<B, D1, D2, N>>,
    residual_cm: Option<&ResidualCommitment<B, F>>,
    first_msg_setup: &FirstMessageCommitSetup<B, A_FM, D1, D2, N, S>,
    quadratic: &CompiledResidualQuadratic<F>,
    c_dense: &[i8; akita_zk_common::pad_commit::CHALLENGE_RING_DIM],
    r_z: &[F],
    r_aux: &[F],
    matrix_answers: Option<[F; 2]>,
) -> Result<(F, F), AkitaError> {
    let rows = batch.rows;
    let side_timer = VerifyTimer::start(|t| &mut t.matrix_scan);
    let shared = match matrix_answers {
        Some([z, aux]) => Some((z, aux)),
        None => super::matrix_scan::eval_tail_matrix_terms(
            batch,
            layout,
            pad_setup,
            residual_setup,
            first_msg_setup,
            r_z,
            r_aux,
        )?,
    };
    drop(side_timer);
    let (mut a_z_eval, mut a_aux_eval) = shared.unwrap_or_else(|| (F::zero(), F::zero()));

    // --- Group 0 ([z]) MLE at r_z ---
    if let Some(a_setup) = residual_setup {
        let block_w_len = a_setup.block_width() * a_setup.ring_dim();
        let block_t_len = a_setup.inner_rank() * a_setup.outer_digits() * a_setup.ring_dim();
        let block_fa_len = a_setup.inner_rank() * a_setup.ring_dim();
        let eval_block = |blk| -> Result<F, AkitaError> {
            let w_fa_blk = &batch.eta_w[rows.res_inner_rows_start + blk * block_fa_len
                ..rows.res_inner_rows_start + (blk + 1) * block_fa_len];
            let inner = if shared.is_none() {
                a_setup.eval_a_a_transpose_mle_le(
                    w_fa_blk,
                    layout.w_k_offset + blk * block_w_len,
                    r_z,
                )?
            } else {
                F::zero()
            };
            let g_t = a_setup.eval_g_outer_transpose_mle_le(
                &batch.eta_point,
                batch.eta_scale,
                rows.res_inner_rows_start + blk * block_fa_len,
                layout.t_hat_res_offset + blk * block_t_len,
                r_z,
            )?;
            Ok(inner - g_t)
        };
        let blocks = 0..a_setup.live_blocks();
        #[cfg(feature = "parallel")]
        let block_sum = {
            use rayon::prelude::*;
            blocks
                .into_par_iter()
                .map(eval_block)
                .try_reduce(F::zero, |a, b| Ok(a + b))?
        };
        #[cfg(not(feature = "parallel"))]
        let block_sum = blocks
            .map(eval_block)
            .try_fold(F::zero(), |a, b| b.map(|b| a + b))?;
        a_z_eval += block_sum;
        if shared.is_none() {
            let w_fb = &batch.eta_w
                [rows.res_outer_rows_start..rows.res_outer_rows_start + layout.f_res_outer_len];
            a_z_eval += a_setup.eval_b_a_transpose_mle_le(w_fb, layout.t_hat_res_offset, r_z)?;
        }
    }

    if shared.is_none() {
        let w_fp = &batch.eta_w[rows.pad_rows_start..rows.pad_rows_start + layout.f_pad_len];
        a_z_eval += pad_setup.eval_a_p_transpose_mle_le(w_fp, layout.pad_offset, r_z)?;
        let l_weights =
            core::array::from_fn(|t| -(batch.w_lift * batch.alpha_pows.coefficients()[t]));
        for k in 0..F::DEGREE {
            let u = F::from_base_fn(|i| if i == k { B::one() } else { B::zero() });
            a_z_eval += u * pad_setup.eval_l_transpose_mle_le(
                k,
                &l_weights,
                layout.pad_offset + pad_setup.params().blinding_digit_offset(),
                r_z,
            )?;
        }
    }

    let pad_timer = VerifyTimer::start(|t| &mut t.pad_adjoint_eval);
    let pad = pad_setup.params();
    let pad_adjoint = PadAdjoint::new(pad_setup, layout.pad_offset, r_z)?;
    a_z_eval += pad_adjoint.eval_terms(pad_setup, &quadratic.total_pad_weights, batch.w_lam_r64);
    a_z_eval += pad_adjoint.scalar_radix(pad.mask_g_scalar_offset(0, 0))
        * pad_adjoint.lane_dot(batch.w_lam_r64.coefficients());

    if !quadratic.scalarity_scales.is_empty() {
        let neg_c = -dense_r64_to_ring::<F>(c_dense);
        let adj = r64_eval_adjoint_weights(neg_c * quadratic.rho_scal_conj, batch.alpha_pows);
        let common_scal_dot = batch.w_lift * pad_adjoint.lane_dot(&adj);
        let u_dot = pad_adjoint.lane_dot(batch.alpha_pows.coefficients());
        for (op_idx, &scale) in quadratic.scalarity_scales.iter().enumerate() {
            let scalar = pad_adjoint.scalar_radix(pad.const_op_scalar_offset(op_idx, 0, 0));
            a_z_eval +=
                scalar * (scale * common_scal_dot + batch.u_const_op_scales[op_idx] * u_dot);
        }
    }
    a_z_eval += pad_adjoint.eval_terms(pad_setup, &batch.y_pad_weights, batch.w_y_r64);
    drop(pad_timer);

    // Residual w_k evaluation claims (O(nu_z + d_a)!):
    if let (Some(a_setup), Some(a_cm)) = (residual_setup, residual_cm) {
        a_z_eval += eval_residual_mle_adjoint_at_r_z(
            a_setup,
            &a_cm.eval_point_htl,
            quadratic.total_witness_weight,
            batch.w_lam_r64,
            r_z,
        );
        a_z_eval += eval_residual_mle_adjoint_at_r_z(
            a_setup,
            &a_cm.eval_point_htl,
            batch.y_witness_weight,
            batch.w_y_r64,
            r_z,
        );
    }

    // --- Group 1 ([aux]) MLE at r_aux ---
    // 1. Bin(first_msg): G_1^T first_msg_weights + A_fm^T w_a_fm.
    a_aux_eval += eval_g1_transpose_mle_le::<B, _>(
        layout.bin_first_msg_offset,
        &batch.first_msg_weights,
        r_aux,
    );
    if shared.is_none() {
        let w_a_fm = &batch.eta_w
            [rows.a_fm_rows_start..rows.a_fm_rows_start + layout.first_msg_commitment_len];
        a_aux_eval += first_msg_setup.eval_a_fm_transpose_mle_le(
            w_a_fm,
            layout.bin_first_msg_offset,
            r_aux,
        )?;
    }

    // 2. Bin(theta): G_1^T theta_weights.
    a_aux_eval +=
        eval_g1_transpose_mle_le::<B, _>(layout.bin_theta_offset, &batch.theta_weights, r_aux);

    // 3. Compression chains (xi_res, xi_p, xi_fm).
    let mut eval_chain = |comp: &TwoLevelBinaryCompression<B, D1, D2, N>,
                          base_offset: usize,
                          xi1_g1_w: &[F],
                          l1_start: usize,
                          l2_start: usize|
     -> Result<(), AkitaError> {
        let xi1_len = comp.xi1_len();
        a_aux_eval += eval_g1_transpose_mle_le::<B, _>(base_offset, xi1_g1_w, r_aux);
        let w_l1: [F; D1] = core::array::from_fn(|i| batch.eta_w[l1_start + i]);
        a_aux_eval -= eval_g1_transpose_mle_le::<B, _>(base_offset + xi1_len, &w_l1, r_aux);
        if shared.is_none() {
            let w_l2 = core::array::from_fn(|i| batch.eta_w[l2_start + i]);
            a_aux_eval += comp.eval_k1_transpose_mle_le(&w_l1, base_offset, r_aux)?;
            a_aux_eval += comp.eval_k2_transpose_mle_le(&w_l2, base_offset + xi1_len, r_aux)?;
        }
        Ok(())
    };

    if let Some(a_setup) = residual_setup {
        eval_chain(
            a_setup.u_res_compression(),
            layout.xi_res_offset,
            &batch.xi_a1_g1_weights,
            rows.xi_res_l1_start,
            rows.xi_res_l2_start,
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
        layout.xi_fm_offset,
        &batch.xi_fm1_g1_weights,
        rows.xi_fm_l1_start,
        rows.xi_fm_l2_start,
    )?;

    Ok((a_z_eval, a_aux_eval))
}

/// Verify Whiteout's unexpanded two-group clear completion over a [`CheckedTranscript`].
///
/// Enforces the exact Fiat-Shamir transcript order, fail-fast integer projection
/// bounds, succinct verifier evaluation of `(A_z_lin(r_z), A_resux_lin(r_aux))`,
/// and unified clear
/// Akita multi-group opening verification.
#[allow(clippy::too_many_arguments)]
pub fn verify_completion<
    B,
    F,
    T,
    Pcs,
    const A_FM: usize,
    const D1: usize,
    const D2: usize,
    const N: usize,
    const S: usize,
>(
    quadratic: &CompiledResidualQuadratic<F>,
    challenge: &SparseChallenge,
    cm_t_fm_payload: &[B],
    pad_setup: &PadCommitmentSetup<B, F, D1, D2, N>,
    pad_cm_payload: &[B],
    residual_setup: Option<&ResidualCommitmentSetup<B, D1, D2, N>>,
    residual_cm: Option<&ResidualCommitment<B, F>>,
    first_msg_setup: &FirstMessageCommitSetup<B, A_FM, D1, D2, N, S>,
    layout: &SigmaWitnessLayout,
    params: &SigmaParams,
    pcs: &Pcs,
    proof: &CompletionProof<F, Pcs::Commitment, Pcs::OpeningProof>,
    transcript: &mut T,
) -> Result<(), AkitaError>
where
    B: Field + CanonicalEncoding,
    F: ExtField<B> + MatrixWeight<B> + Encoding + 'static,
    T: FieldTranscript<F> + CheckedTranscript,
    Pcs: CompletionPcsVerifier<B, F>,
{
    let nu_z = params.projection_plan.nu_z() as usize;
    let nu_aux = layout.nu_aux;
    let nu = nu_z.max(nu_aux);

    // 1. Absorb pre-seed completion root commitments BEFORE drawing seed_Pi.
    let verify_opening = pcs.prepare_opening(&proof.root_commitment, nu_z, nu_aux, transcript)?;

    // 2. Draw seed_Pi (0 PoW bits), absorb packed_projection, and fail-fast verify (y_Pi, B_z).
    let projection_timer = VerifyTimer::start(|t| &mut t.projection);
    let seed_pi = derive_32_byte_seed::<F, _>(transcript)?;
    transcript.append_bytes(&proof.packed_projection);
    let proj_resp =
        ProjectionResponse::decode_packed(&params.projection_plan, &proof.packed_projection)?;
    drop(projection_timer);

    // 3. Replay alpha_eval (7-bit PoW) and product sumcheck (when n_prod > 0).
    transcript
        .check_public_grind(ALPHA_EVAL_POW_BITS, proof.alpha_eval_nonce)
        .map_err(|_| AkitaError::InvalidProof)?;
    let alpha_eval: F = transcript
        .challenge()
        .map_err(|_| AkitaError::InvalidProof)?;

    let product_timer = VerifyTimer::start(|t| &mut t.product_sumcheck);
    let n_prod = quadratic.product_pairs.len();
    let prod_verif = if n_prod > 0 {
        let (v_prod, p_proof) = proof
            .product_sumcheck
            .as_ref()
            .ok_or(AkitaError::InvalidProof)?;
        let nu_prod = if n_prod <= 1 {
            0
        } else {
            (usize::BITS - (n_prod - 1).leading_zeros()) as usize
        };
        if nu_prod > MAX_PRODUCT_SUMCHECK_VARS {
            return Err(AkitaError::InvalidProof);
        }
        let pv = verify_product_sumcheck(
            nu_prod,
            *v_prod,
            PRODUCT_SUMCHECK_POW_BITS,
            p_proof,
            transcript,
        )?;
        Some((*v_prod, pv))
    } else {
        if proof.product_sumcheck.is_some() {
            return Err(AkitaError::InvalidProof);
        }
        None
    };
    drop(product_timer);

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
    let prod_claims = prod_verif.as_ref().map(|(v_prod, pv)| ProdTerminalClaims {
        v_prod: *v_prod,
        r_prod: &pv.r_prod,
        v_u: pv.v_u,
        v_w: pv.v_w,
    });
    let batch = compute_affine_batch_weights(
        layout,
        pad_setup,
        residual_setup,
        residual_cm,
        pad_cm_payload,
        cm_t_fm_payload,
        quadratic,
        challenge,
        alpha_eval,
        prod_claims,
        eta,
        F::one(),
    )?;

    let fused_instance = FusedSumcheckInstance {
        projection_plan: params.projection_plan,
        seed_pi,
        active_z_len: layout.n_z,
        nu_aux,
        active_aux_len: layout.n_aux,
        sum_sq_z: proj_resp.sum_sq_z,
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

    let polynomial = pcs.tail_polynomial(pad_setup.expanded())?;
    let answers = polynomial
        .as_ref()
        .map(|_| pcs.tail_values(&proof.opening_proof))
        .transpose()?;
    let fused_timer = VerifyTimer::start(|t| &mut t.fused_sumcheck);
    let fused_verif = verify_fused_sumcheck(
        &fused_instance,
        &proof.fused_sumcheck,
        transcript,
        |r_z, r_aux| {
            eval_verifier_linear_weights(
                &batch,
                layout,
                pad_setup,
                residual_setup,
                residual_cm,
                first_msg_setup,
                quadratic,
                challenge,
                r_z,
                r_aux,
                answers,
            )
        },
    )?;
    drop(fused_timer);

    // 6. Open the evaluations already absorbed by the fused sumcheck.
    let session_tag = derive_32_byte_seed::<F, _>(transcript)?;
    let _opening_timer = VerifyTimer::start(|t| &mut t.completion_opening);
    let inherited = match (polynomial, answers) {
        (Some(polynomial), Some(values)) => Some(
            TailSetupQueries::new(
                polynomial,
                &batch,
                layout,
                pad_setup,
                residual_setup,
                first_msg_setup,
                &fused_verif.r_z,
                &fused_verif.r_aux,
            )?
            .into_batch(values)?,
        ),
        (None, None) => None,
        _ => return Err(AkitaError::InvalidProof),
    };
    verify_opening(&fused_verif, &proof.opening_proof, inherited, &session_tag)
}

/// Verify Whiteout's completion for candidate C1 (`TransportMod5`), using the
/// verified clear dense leading coordinate `z_u` as the $R_{64}$ multiplier.
#[allow(clippy::too_many_arguments)]
pub fn verify_completion_transport<
    B,
    F,
    T,
    Pcs,
    const A_FM: usize,
    const D1: usize,
    const D2: usize,
    const N: usize,
    const S: usize,
>(
    quadratic: &CompiledResidualQuadratic<F>,
    z_u: &[i8; akita_zk_common::pad_commit::CHALLENGE_RING_DIM],
    cm_t_fm_payload: &[B],
    pad_setup: &PadCommitmentSetup<B, F, D1, D2, N>,
    pad_cm_payload: &[B],
    residual_setup: Option<&ResidualCommitmentSetup<B, D1, D2, N>>,
    residual_cm: Option<&ResidualCommitment<B, F>>,
    first_msg_setup: &FirstMessageCommitSetup<B, A_FM, D1, D2, N, S>,
    layout: &SigmaWitnessLayout,
    params: &SigmaParams,
    pcs: &Pcs,
    proof: &CompletionProof<F, Pcs::Commitment, Pcs::OpeningProof>,
    transcript: &mut T,
) -> Result<(), AkitaError>
where
    B: Field + CanonicalEncoding,
    F: ExtField<B> + MatrixWeight<B> + Encoding + 'static,
    T: FieldTranscript<F> + CheckedTranscript,
    Pcs: CompletionPcsVerifier<B, F>,
{
    let nu_z = params.projection_plan.nu_z() as usize;
    let nu_aux = layout.nu_aux;
    let nu = nu_z.max(nu_aux);

    // Additional admission condition on the selected catalog row: the digit box
    // of the Z commitment must fit the coefficientwise table radius divided by
    // the transport weak-opening factor. This is a conservative filter. It is
    // not a bound on the extracted response and not a step of the soundness
    // argument: the verifier enforces the exact Euclidean bound on the response
    // (squared-norm claim and projection check), and binding of the pad, inner
    // and outer tail matrices at that radius is certified at setup against the
    // Euclidean table with the mode's weak-opening factor
    // (`akita-zk-common/src/backend/setup.rs`). A PCS without the hook fails
    // closed.
    let certified_box = pcs.certified_response_box(&proof.root_commitment)?;
    if certified_box > transport_max_certified_response_box()? {
        return Err(AkitaError::InvalidProof);
    }

    let verify_opening = pcs.prepare_opening(&proof.root_commitment, nu_z, nu_aux, transcript)?;

    let projection_timer = VerifyTimer::start(|t| &mut t.projection);
    let seed_pi = derive_32_byte_seed::<F, _>(transcript)?;
    transcript.append_bytes(&proof.packed_projection);
    let proj_resp =
        ProjectionResponse::decode_packed(&params.projection_plan, &proof.packed_projection)?;
    drop(projection_timer);

    transcript
        .check_public_grind(ALPHA_EVAL_POW_BITS, proof.alpha_eval_nonce)
        .map_err(|_| AkitaError::InvalidProof)?;
    let alpha_eval: F = transcript
        .challenge()
        .map_err(|_| AkitaError::InvalidProof)?;

    let product_timer = VerifyTimer::start(|t| &mut t.product_sumcheck);
    let n_prod = quadratic.product_pairs.len();
    let prod_verif = if n_prod > 0 {
        let (v_prod, p_proof) = proof
            .product_sumcheck
            .as_ref()
            .ok_or(AkitaError::InvalidProof)?;
        let nu_prod = if n_prod <= 1 {
            0
        } else {
            (usize::BITS - (n_prod - 1).leading_zeros()) as usize
        };
        if nu_prod > MAX_PRODUCT_SUMCHECK_VARS {
            return Err(AkitaError::InvalidProof);
        }
        let pv = verify_product_sumcheck(
            nu_prod,
            *v_prod,
            PRODUCT_SUMCHECK_POW_BITS,
            p_proof,
            transcript,
        )?;
        Some((*v_prod, pv))
    } else {
        if proof.product_sumcheck.is_some() {
            return Err(AkitaError::InvalidProof);
        }
        None
    };
    drop(product_timer);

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

    let prod_claims = prod_verif.as_ref().map(|(v_prod, pv)| ProdTerminalClaims {
        v_prod: *v_prod,
        r_prod: &pv.r_prod,
        v_u: pv.v_u,
        v_w: pv.v_w,
    });
    let batch = compute_affine_batch_weights_dense(
        layout,
        pad_setup,
        residual_setup,
        residual_cm,
        pad_cm_payload,
        cm_t_fm_payload,
        quadratic,
        z_u,
        alpha_eval,
        prod_claims,
        eta,
        F::one(),
    )?;

    let fused_instance = FusedSumcheckInstance {
        projection_plan: params.projection_plan,
        seed_pi,
        active_z_len: layout.n_z,
        nu_aux,
        active_aux_len: layout.n_aux,
        sum_sq_z: proj_resp.sum_sq_z,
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

    let polynomial = pcs.tail_polynomial(pad_setup.expanded())?;
    let answers = polynomial
        .as_ref()
        .map(|_| pcs.tail_values(&proof.opening_proof))
        .transpose()?;
    let fused_timer = VerifyTimer::start(|t| &mut t.fused_sumcheck);
    let fused_verif = verify_fused_sumcheck(
        &fused_instance,
        &proof.fused_sumcheck,
        transcript,
        |r_z, r_aux| {
            eval_verifier_linear_weights_dense(
                &batch,
                layout,
                pad_setup,
                residual_setup,
                residual_cm,
                first_msg_setup,
                quadratic,
                z_u,
                r_z,
                r_aux,
                answers,
            )
        },
    )?;
    drop(fused_timer);

    let session_tag = derive_32_byte_seed::<F, _>(transcript)?;
    let _opening_timer = VerifyTimer::start(|t| &mut t.completion_opening);
    let inherited = match (polynomial, answers) {
        (Some(polynomial), Some(values)) => Some(
            TailSetupQueries::new(
                polynomial,
                &batch,
                layout,
                pad_setup,
                residual_setup,
                first_msg_setup,
                &fused_verif.r_z,
                &fused_verif.r_aux,
            )?
            .into_batch(values)?,
        ),
        (None, None) => None,
        _ => return Err(AkitaError::InvalidProof),
    };
    verify_opening(&fused_verif, &proof.opening_proof, inherited, &session_tag)
}
