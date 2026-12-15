use super::*;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use akita_error::checked::product;
use akita_zk_common::pad_commit::matrix::{PadMatrixFixed, PadMatrixImpl};
use akita_zk_common::sigma::residual::matrix::{ResidualMatrixFixed, ResidualMatrixImpl};

fn add_residual_transpose<B: Field + CanonicalEncoding, E: ExtField<B>, const N: usize>(
    matrix: &ResidualMatrixImpl<B, N>,
    outer: bool,
    weights: &[E],
    out: &mut [E],
) -> Result<(), AkitaError> {
    fn add<B: Field + CanonicalEncoding, E: ExtField<B>, const D: usize, const N: usize>(
        matrix: &ResidualMatrixFixed<B, D, N>,
        outer: bool,
        weights: &[E],
        out: &mut [E],
    ) -> Result<(), AkitaError> {
        let (rows, cols) = matrix.shape(outer);
        let width = product([rows, cols])
            .ok_or_else(|| AkitaError::InvalidSetup("residual matrix size overflow".into()))?;
        // For the inner bases, contract each row with the same single weight ring.
        let cols = if outer { cols } else { width };
        matrix
            .prepared()
            .add_transpose::<B, E>(0..width, cols, 1, weights, out)
    }

    match matrix {
        ResidualMatrixImpl::D128(matrix) => add(matrix, outer, weights, out),
        ResidualMatrixImpl::D256(matrix) => add(matrix, outer, weights, out),
        ResidualMatrixImpl::D512(matrix) => add(matrix, outer, weights, out),
    }
}

fn add_pad_matrix_adjoints<
    B: Field + CanonicalEncoding,
    E: ExtField<B>,
    const D: usize,
    const N: usize,
>(
    matrix: &PadMatrixFixed<B, D, N>,
    weights: &[E],
    lift_weights: &[E; CHALLENGE_RING_DIM],
    blinding_offset: usize,
    out: &mut [E],
) -> Result<(), AkitaError> {
    let width = product([matrix.rank_p, matrix.total_cols])
        .ok_or_else(|| AkitaError::InvalidSetup("pad matrix size overflow".into()))?;
    matrix
        .a_p_ntt()
        .add_transpose::<B, E>(0..width, matrix.total_cols, 1, weights, out)?;

    let stride = D / CHALLENGE_RING_DIM;
    let blinding = &mut out[blinding_offset..];
    for component in 0..E::DEGREE {
        // The blinding row is base-linear. Multiply its weights by the basis
        // element up front, then transpose directly into the destination.
        let basis = E::from_base_fn(|i| if i == component { B::one() } else { B::zero() });
        let mut embedded = [E::zero(); D];
        for (t, &weight) in lift_weights.iter().enumerate() {
            embedded[t * stride] = basis * weight;
        }
        let row = component * matrix.blinding_cols..(component + 1) * matrix.blinding_cols;
        matrix.a_extra_ntt().add_transpose::<B, E>(
            row,
            matrix.blinding_cols,
            1,
            &embedded,
            blinding,
        )?;
    }
    Ok(())
}

fn zero_vec<F: Field>(len: usize) -> Vec<F> {
    #[cfg(feature = "parallel")]
    if len >= (1 << 14) {
        return (0..len)
            .into_par_iter()
            .with_min_len(1 << 12)
            .map(|_| F::zero())
            .collect();
    }
    vec![F::zero(); len]
}

/// `(layout.n_z, layout.n_aux)` from [`AffineBatchWeights`].
#[allow(clippy::too_many_arguments)]
pub fn build_prover_linear_weights<
    B: Field + CanonicalEncoding,
    F: ExtField<B>,
    const D: usize,
    const D1: usize,
    const D2: usize,
    const N: usize,
    const S: usize,
>(
    batch: &AffineBatchWeights<F>,
    layout: &SigmaWitnessLayout,
    pad_setup: &PadCommitmentSetup<B, F, D1, D2, N>,
    residual_setup: Option<&ResidualCommitmentSetup<B, D1, D2, N>>,
    residual_cm: Option<&ResidualCommitment<B, F>>,
    first_msg_setup: &FirstMessageCommitSetup<B, D, D1, D2, N, S>,
    quadratic: &CompiledResidualQuadratic<F>,
    challenge: &SparseChallenge,
) -> Result<(Vec<F>, Vec<F>), AkitaError> {
    let c_dense = sparse_challenge_to_dense_r64(challenge);
    build_prover_linear_weights_dense(
        batch,
        layout,
        pad_setup,
        residual_setup,
        residual_cm,
        first_msg_setup,
        quadratic,
        &c_dense,
    )
}

/// Build prover linear weights `(a_z_lin, a_aux_lin)` for an arbitrary dense $R_{64}$ multiplier.
#[allow(clippy::too_many_arguments)]
pub fn build_prover_linear_weights_dense<
    B: Field + CanonicalEncoding,
    F: ExtField<B>,
    const D: usize,
    const D1: usize,
    const D2: usize,
    const N: usize,
    const S: usize,
>(
    batch: &AffineBatchWeights<F>,
    layout: &SigmaWitnessLayout,
    pad_setup: &PadCommitmentSetup<B, F, D1, D2, N>,
    residual_setup: Option<&ResidualCommitmentSetup<B, D1, D2, N>>,
    residual_cm: Option<&ResidualCommitment<B, F>>,
    first_msg_setup: &FirstMessageCommitSetup<B, D, D1, D2, N, S>,
    quadratic: &CompiledResidualQuadratic<F>,
    c_dense: &[i8; CHALLENGE_RING_DIM],
) -> Result<(Vec<F>, Vec<F>), AkitaError> {
    let rows = batch.rows;
    let build_z = || -> Result<Vec<F>, AkitaError> {
        let mut a_z = zero_vec(layout.n_z);
        let (residual_dst, z_p_slice) = a_z.split_at_mut(layout.pad_offset);
        #[cfg_attr(feature = "parallel", allow(unused_mut))]
        let mut build_residual = move || -> Result<(), AkitaError> {
            // --- Group 0 ([z]) weights ---
            // 1. Residual inner + outer equations.
            if let Some(a_setup) = residual_setup {
                let block_w_len = a_setup.block_width() * a_setup.ring_dim();
                let block_t_len =
                    a_setup.inner_rank() * a_setup.outer_digits() * a_setup.ring_dim();
                let d = a_setup.ring_dim();
                let rank = a_setup.inner_rank();
                let block_fa_len = rank * d;
                let log_d = d.trailing_zeros() as usize;
                let (lo, hi) = batch.eta_point.split_at(log_d);
                let eq_lo = eq_table_le(lo);
                let eq_hi = eq_table_le_scaled(hi, batch.eta_scale);
                // The row index starts at zero; the low log2(d) bits
                // are shared by every row of every inner residual block.
                let mut row_bases = zero_vec(rank * block_w_len);
                add_residual_transpose(a_setup.matrix(), false, &eq_lo, &mut row_bases)?;
                let row_bases: Vec<_> = row_bases.chunks_exact(block_w_len).collect();
                let (w_dst, rest) = residual_dst.split_at_mut(layout.t_hat_res_offset);
                let w_dst = &mut w_dst[layout.w_k_offset..][..a_setup.live_blocks() * block_w_len];
                let t_dst = &mut rest[..a_setup.live_blocks() * block_t_len];
                let fill_block = |(blk, (w_dst, t_dst)): (usize, (&mut [F], &mut [F]))| {
                    let w_fa_blk = &batch.eta_w[rows.res_inner_rows_start + blk * block_fa_len
                        ..rows.res_inner_rows_start + (blk + 1) * block_fa_len];
                    let row_weights = &eq_hi[blk * rank..][..rank];
                    const CHUNK_LEN: usize = 2048;
                    let fill_columns = |(chunk, out): (usize, &mut [F])| {
                        let start = chunk * CHUNK_LEN;
                        match (row_bases.as_slice(), row_weights) {
                            ([a, b, c, d], &[w0, w1, w2, w3]) => {
                                let len = out.len();
                                let a = &a[start..][..len];
                                let b = &b[start..][..len];
                                let c = &c[start..][..len];
                                let d = &d[start..][..len];
                                for i in 0..len {
                                    out[i] = d[i]
                                        .mul_add(w3, c[i].mul_add(w2, b[i].mul_add(w1, a[i] * w0)));
                                }
                            }
                            _ => {
                                for (i, dst) in out.iter_mut().enumerate() {
                                    *dst = row_bases
                                        .iter()
                                        .zip(row_weights)
                                        .fold(F::zero(), |acc, (row, &w)| {
                                            row[start + i].mul_add(w, acc)
                                        });
                                }
                            }
                        }
                    };
                    #[cfg(feature = "parallel")]
                    w_dst
                        .par_chunks_mut(CHUNK_LEN)
                        .enumerate()
                        .for_each(fill_columns);
                    #[cfg(not(feature = "parallel"))]
                    w_dst
                        .chunks_mut(CHUNK_LEN)
                        .enumerate()
                        .for_each(fill_columns);
                    a_setup.eval_g_outer_transpose_into(w_fa_blk, t_dst)?;
                    t_dst.iter_mut().for_each(|value| *value = -*value);
                    Ok::<_, AkitaError>(())
                };
                #[cfg(feature = "parallel")]
                {
                    w_dst
                        .par_chunks_exact_mut(block_w_len)
                        .zip(t_dst.par_chunks_exact_mut(block_t_len))
                        .enumerate()
                        .try_for_each(fill_block)?;
                }
                #[cfg(not(feature = "parallel"))]
                w_dst
                    .chunks_exact_mut(block_w_len)
                    .zip(t_dst.chunks_exact_mut(block_t_len))
                    .enumerate()
                    .try_for_each(fill_block)?;
                let w_fb = &batch.eta_w
                    [rows.res_outer_rows_start..rows.res_outer_rows_start + layout.f_res_outer_len];
                add_residual_transpose(
                    a_setup.matrix(),
                    true,
                    w_fb,
                    &mut residual_dst[layout.t_hat_res_offset..],
                )?;
            }

            // Residual w_k evaluation claims (from Lambda_tot and Product Row W):
            if let (Some(a_setup), Some(a_cm)) = (residual_setup, residual_cm) {
                let w_k_dst =
                    &mut residual_dst[layout.w_k_offset..layout.w_k_offset + layout.w_k_padded_len];
                let weights = batch.w_lam_r64.scale(&quadratic.total_witness_weight)
                    + batch.w_y_r64.scale(&batch.y_witness_weight);
                add_residual_mle_adjoint_into(a_setup, &a_cm.eval_point_htl, weights, w_k_dst);
            }

            Ok(())
        };
        #[cfg_attr(feature = "parallel", allow(unused_mut))]
        let mut build_pad = move || -> Result<(), AkitaError> {
            // 2. Pad A_p^T and -w_lift * L^T(alpha_pows).
            let w_fp = &batch.eta_w[rows.pad_rows_start..rows.pad_rows_start + layout.f_pad_len];
            let lift_weights: [F; CHALLENGE_RING_DIM] =
                core::array::from_fn(|t| -(batch.w_lift * batch.alpha_pows.coefficients()[t]));
            let offset = pad_setup.params().blinding_digit_offset();
            match pad_setup.matrix() {
                PadMatrixImpl::D128(matrix) => {
                    add_pad_matrix_adjoints(matrix, w_fp, &lift_weights, offset, z_p_slice)
                }
                PadMatrixImpl::D256(matrix) => {
                    add_pad_matrix_adjoints(matrix, w_fp, &lift_weights, offset, z_p_slice)
                }
                PadMatrixImpl::D512(matrix) => {
                    add_pad_matrix_adjoints(matrix, w_fp, &lift_weights, offset, z_p_slice)
                }
            }?;

            // 3. Lambda_tot(z) lift weights (-c * Lambda_tot(z) at alpha_eval).
            add_pad_terms_adjoint_into(
                pad_setup,
                &quadratic.total_pad_weights,
                batch.w_lam_r64,
                z_p_slice,
            );
            // Mask g(z_p):
            let powers = pad_setup.radix_weights();
            {
                for (h, &power) in powers.iter().enumerate() {
                    for t in 0..CHALLENGE_RING_DIM {
                        let idx = pad_setup.params().mask_g_scalar_offset(h, t);
                        z_p_slice[idx] += power * batch.w_lam_r64.coefficients()[t];
                    }
                }
            }
            // The ring factor in the scalarity adjoint is shared by all operands.
            let common = if quadratic.scalarity_scales.is_empty() {
                [F::zero(); CHALLENGE_RING_DIM]
            } else {
                let neg_c = -dense_r64_to_ring::<F>(c_dense);
                r64_eval_adjoint_weights(neg_c * quadratic.rho_scal_conj, batch.alpha_pows)
                    .map(|w| w * batch.w_lift)
            };
            for (op_idx, &scalarity_scale) in quadratic.scalarity_scales.iter().enumerate() {
                let adj = common.map(|w| w * scalarity_scale);
                for (h, &power) in powers.iter().enumerate() {
                    for (t, &weight) in adj.iter().enumerate() {
                        let idx = pad_setup.params().const_op_scalar_offset(op_idx, h, t);
                        z_p_slice[idx] += power * weight;
                    }
                }
            }
            // Product Row U on const_ops:
            for (op_idx, &op_scale) in batch.u_const_op_scales.iter().enumerate() {
                if op_scale.is_zero() {
                    continue;
                }
                for (h, &power) in powers.iter().enumerate() {
                    let scale = op_scale * power;
                    for t in 0..CHALLENGE_RING_DIM {
                        let idx = pad_setup.params().const_op_scalar_offset(op_idx, h, t);
                        z_p_slice[idx] += scale * batch.alpha_pows.coefficients()[t];
                    }
                }
            }
            // Product Row W on pads:
            if !batch.y_pad_weights.is_empty() {
                add_pad_terms_adjoint_into(
                    pad_setup,
                    &batch.y_pad_weights,
                    batch.w_y_r64,
                    z_p_slice,
                );
            }

            Ok(())
        };
        #[cfg(feature = "parallel")]
        let (residual_result, pad_result) = rayon::join(build_residual, build_pad);
        #[cfg(not(feature = "parallel"))]
        let (residual_result, pad_result) = (build_residual(), build_pad());
        residual_result?;
        pad_result?;
        Ok(a_z)
    };
    let build_aux = || -> Result<Vec<F>, AkitaError> {
        let mut a_aux = zero_vec(layout.n_aux);
        let (first_dst, compression_dst) = a_aux.split_at_mut(layout.xi_res_offset);
        let (residual_dst, compression_dst) =
            compression_dst.split_at_mut(layout.xi_p_offset - layout.xi_res_offset);
        let (pad_dst, first_cm_dst) =
            compression_dst.split_at_mut(layout.xi_fm_offset - layout.xi_p_offset);
        #[cfg_attr(feature = "parallel", allow(unused_mut))]
        let mut build_first = move || -> Result<(), AkitaError> {
            // --- Group 1 ([aux]) weights ---
            // 1. Bin(first_msg): G_1^T first_msg_weights + A_fm^T w_a_fm.
            let first = &mut first_dst[..layout.bin_first_msg_len];
            TwoLevelBinaryCompression::<B, D1, D2, N>::add_g1_transpose(
                &batch.first_msg_weights,
                F::one(),
                first,
            )?;
            let w_a_fm = &batch.eta_w
                [rows.a_fm_rows_start..rows.a_fm_rows_start + layout.first_msg_commitment_len];
            first_msg_setup.eval_a_fm_transpose_into(w_a_fm, first)?;

            // 2. Bin(theta): G_1^T theta_weights.
            TwoLevelBinaryCompression::<B, D1, D2, N>::add_g1_transpose(
                &batch.theta_weights,
                F::one(),
                &mut first_dst[layout.bin_theta_offset..],
            )?;

            Ok(())
        };
        // Fill the two digit segments of each compression chain.
        let fill_chain = |comp: &TwoLevelBinaryCompression<B, D1, D2, N>,
                          dst: &mut [F],
                          xi1_g1_w: &[F],
                          l1_start: usize,
                          l2_start: usize|
         -> Result<(), AkitaError> {
            let (xi1, xi2) = dst.split_at_mut(comp.xi1_len());
            let w_l1 = &batch.eta_w[l1_start..][..D1];
            let w_l2 = &batch.eta_w[l2_start..][..D2];
            TwoLevelBinaryCompression::<B, D1, D2, N>::add_g1_transpose(xi1_g1_w, F::one(), xi1)?;
            TwoLevelBinaryCompression::<B, D1, D2, N>::add_g1_transpose(w_l1, -F::one(), xi2)?;
            let k1_cols = comp.map1().input_width();
            let k2_cols = comp.map2().input_width();
            comp.k1_ntt()
                .add_transpose::<B, F>(0..k1_cols, k1_cols, 1, w_l1, xi1)?;
            comp.k2_ntt()
                .add_transpose::<B, F>(0..k2_cols, k2_cols, 1, w_l2, xi2)?;
            Ok(())
        };

        let build_compression = || -> Result<(), AkitaError> {
            let chains = [
                residual_setup.map(|residual| {
                    (
                        residual.u_res_compression(),
                        residual_dst,
                        &batch.xi_a1_g1_weights[..],
                        rows.xi_res_l1_start,
                        rows.xi_res_l2_start,
                    )
                }),
                Some((
                    pad_setup.compression(),
                    pad_dst,
                    &batch.xi_p1_g1_weights[..],
                    rows.xi_p_l1_start,
                    rows.xi_p_l2_start,
                )),
                Some((
                    first_msg_setup.compression(),
                    first_cm_dst,
                    &batch.xi_fm1_g1_weights[..],
                    rows.xi_fm_l1_start,
                    rows.xi_fm_l2_start,
                )),
            ];
            #[cfg(feature = "parallel")]
            let chains = chains.into_par_iter().flatten();
            #[cfg(not(feature = "parallel"))]
            let mut chains = chains.into_iter().flatten();
            chains
                .try_for_each(|(comp, dst, weights, l1, l2)| fill_chain(comp, dst, weights, l1, l2))
        };
        #[cfg(feature = "parallel")]
        let (first_result, compression_result) = rayon::join(build_first, build_compression);
        #[cfg(not(feature = "parallel"))]
        let (first_result, compression_result) = (build_first(), build_compression());
        first_result?;
        compression_result?;
        Ok(a_aux)
    };
    #[cfg(feature = "parallel")]
    let (a_z, a_aux) = rayon::join(build_z, build_aux);
    #[cfg(not(feature = "parallel"))]
    let (a_z, a_aux) = (build_z(), build_aux());
    Ok((a_z?, a_aux?))
}

/// Optional per-stage wall-clock timing breakdown (nanoseconds) for benchmarking.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CompletionTimingsNs {
    /// Akita completion root commitment for `(Z, Aux)`.
    pub commit_ns: u64,
    /// Forward structured ternary projection + exact `B_z = ||z||_2^2`.
    pub projection_ns: u64,
    /// Small degree-2 product sumcheck.
    pub product_sumcheck_ns: u64,
    /// Affine batch weight construction.
    pub linear_weights_ns: u64,
    /// Single fused `nu`-round degree-3 sumcheck.
    pub fused_sumcheck_ns: u64,
    /// Unified clear Akita multi-group opening proof.
    pub akita_opening_ns: u64,
}

/// Execute the prover side of Whiteout's unexpanded two-group clear completion
/// (Section 4.3) in the exact Fiat-Shamir transcript order.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn prove_completion<
    B,
    F,
    T,
    Pcs,
    const D: usize,
    const D1: usize,
    const D2: usize,
    const N: usize,
    const S: usize,
>(
    sigma_out: &SigmaProverOutput<B, F>,
    pad_setup: &PadCommitmentSetup<B, F, D1, D2, N>,
    pad_cm_payload: &[B],
    residual_setup: Option<&ResidualCommitmentSetup<B, D1, D2, N>>,
    residual_cm: Option<&ResidualCommitment<B, F>>,
    first_msg_setup: &FirstMessageCommitSetup<B, D, D1, D2, N, S>,
    layout: &SigmaWitnessLayout,
    params: &SigmaParams,
    pcs: &Pcs,
    transcript: &mut T,
) -> Result<
    (
        CompletionProof<F, Pcs::Commitment, Pcs::OpeningProof>,
        CompletionTimingsNs,
    ),
    AkitaError,
>
where
    B: Field + CanonicalEncoding,
    F: jolt_field::Unreduced + jolt_field::Fold + ExtField<B> + Encoding + 'static,
    T: FieldTranscript<F> + ProverTranscript,
    Pcs: CompletionPcsProver<B, F>,
{
    use std::time::Instant;
    let mut timings = CompletionTimingsNs::default();

    let nu_z = params.projection_plan.nu_z() as usize;
    let nu_aux = layout.nu_aux;
    let nu = nu_z.max(nu_aux);

    // 1. Fix both commitments before drawing seed_Pi.
    let t0 = Instant::now();
    let (root_commitment, hint) = pcs.commit_shared_completion_groups(
        sigma_out.z.clone(),
        sigma_out.aux.clone(),
        nu_z,
        nu_aux,
    )?;
    pcs.absorb_commitment(&root_commitment, transcript)?;
    timings.commit_ns = t0.elapsed().as_nanos() as u64;

    // 2. Draw seed_Pi (0 PoW bits!), compute (y_Pi, B_z), pack & absorb.
    let t1 = Instant::now();
    let seed_pi = derive_32_byte_seed::<F, _>(transcript)?;
    let projection = akita_projection::Projection::sample(params.projection_plan, seed_pi);
    let (y_pi, sum_sq_z) = projection.project_and_l2_sq_i32(&sigma_out.z)?;
    let proj_resp = ProjectionResponse::new(y_pi, sum_sq_z);
    let packed_projection = proj_resp.encode_packed(&params.projection_plan)?;
    transcript.append_bytes(&packed_projection);
    timings.projection_ns = t1.elapsed().as_nanos() as u64;

    // 3. Draw alpha_eval (7-bit PoW) and run product sumcheck if n_prod > 0.
    let t2 = Instant::now();
    let alpha_eval_nonce = transcript
        .public_grind(ALPHA_EVAL_POW_BITS)
        .map_err(|_| AkitaError::InvalidProof)?;
    let alpha_eval: F = transcript
        .challenge()
        .map_err(|_| AkitaError::InvalidProof)?;

    let n_prod = sigma_out.quadratic.product_pairs.len();
    let (product_sumcheck, prod_verif) = if n_prod > 0 {
        let nu_prod = if n_prod <= 1 {
            0
        } else {
            (usize::BITS - (n_prod - 1).leading_zeros()) as usize
        };
        if nu_prod > MAX_PRODUCT_SUMCHECK_VARS {
            return Err(AkitaError::InvalidSetup(
                "product sumcheck variable count exceeds max".into(),
            ));
        }
        let (mu_vec, x_vec, y_vec, v_prod) = akita_constant_time::run_secret(|| {
            let (xs, ys) = &sigma_out.response_pairs;
            let alpha = alpha_powers_r64(alpha_eval);
            let mut mu_vec = Vec::with_capacity(n_prod);
            let mut x_vec = crate::secret::SecretFields::new(Vec::with_capacity(n_prod));
            let mut y_vec = crate::secret::SecretFields::new(Vec::with_capacity(n_prod));
            let mut v_prod = F::zero();
            for (idx, pair) in sigma_out.quadratic.product_pairs.iter().enumerate() {
                let x_z = &xs.0[idx];
                let y_z = &ys.0[idx];
                let xv = akita_projection::transpose::dot_product(
                    x_z.coefficients(),
                    alpha.coefficients(),
                );
                let yv = akita_projection::transpose::dot_product(
                    y_z.coefficients(),
                    alpha.coefficients(),
                );
                v_prod += pair.mu * xv * yv;
                mu_vec.push(pair.mu);
                x_vec.push(xv);
                y_vec.push(yv);
            }
            (mu_vec, x_vec, y_vec, v_prod)
        })
        .map_err(|err| AkitaError::InvalidSetup(format!("product sumcheck secret pool: {err}")))?;
        let (p_proof, p_verif) = prove_product_sumcheck(
            nu_prod,
            &mu_vec,
            &x_vec,
            &y_vec,
            v_prod,
            PRODUCT_SUMCHECK_POW_BITS,
            transcript,
        )?;
        (Some((v_prod, p_proof)), Some((v_prod, p_verif)))
    } else {
        (None, None)
    };
    timings.product_sumcheck_ns = t2.elapsed().as_nanos() as u64;

    // 4. Draw fused-sumcheck batching challenges with exact Table 1 PoW bits.
    let m_pi = params.projection_plan.num_outputs();
    let lambda_nonce = transcript
        .public_grind(LAMBDA_POW_BITS)
        .map_err(|_| AkitaError::InvalidProof)?;
    let lambda = transcript
        .challenge_vector(m_pi)
        .map_err(|_| AkitaError::InvalidProof)?;

    let row_layout = AffineRowLayout::compute(layout, n_prod > 0)?;
    let eta_tau_pad_nonce = transcript
        .public_grind(ETA_TAU_PAD_POW_BITS)
        .map_err(|_| AkitaError::InvalidProof)?;
    let eta_and_pad = transcript
        .challenge_vector(row_layout.b_row + 1 + nu)
        .map_err(|_| AkitaError::InvalidProof)?;
    let eta = &eta_and_pad[..row_layout.b_row];
    let tau_grp = eta_and_pad[row_layout.b_row];
    let tau_pad = eta_and_pad[row_layout.b_row + 1..].to_vec();

    let tau_aux_nonce = transcript
        .public_grind(TAU_AUX_POW_BITS)
        .map_err(|_| AkitaError::InvalidProof)?;
    let tau_aux = transcript
        .challenge_vector(nu_aux)
        .map_err(|_| AkitaError::InvalidProof)?;

    let gamma_zeta_nonce = transcript
        .public_grind(GAMMA_ZETA_POW_BITS)
        .map_err(|_| AkitaError::InvalidProof)?;
    let gz = transcript
        .challenge_vector(2)
        .map_err(|_| AkitaError::InvalidProof)?;
    let gamma_lin = gz[0];
    let zeta = gz[1];

    // 5. Build exact batched affine weights (a_z_lin, a_aux_lin, b_eta).
    let t3 = Instant::now();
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
        &sigma_out.message.cm_t_fm,
        &sigma_out.quadratic,
        &sigma_out.challenge,
        alpha_eval,
        prod_claims,
        eta,
        gamma_lin,
    )?;
    let (a_z_lin, a_aux_lin) = build_prover_linear_weights(
        &batch,
        layout,
        pad_setup,
        residual_setup,
        residual_cm,
        first_msg_setup,
        &sigma_out.quadratic,
        &sigma_out.challenge,
    )?;
    timings.linear_weights_ns = t3.elapsed().as_nanos() as u64;

    // 6. Run single fused nu-round degree-3 sumcheck.
    let t4 = Instant::now();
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
        gamma_lin: F::one(),
        zeta,
        pow_bits_per_round: FUSED_SUMCHECK_POW_BITS,
    };
    let (fused_sumcheck, fused_verif) =
        crate::sumcheck::prove_fused_sumcheck_with_weights::<F, T, true>(
            &fused_instance,
            &projection,
            gamma_lin,
            &sigma_out.z,
            &sigma_out.aux,
            &a_z_lin,
            &a_aux_lin,
            transcript,
        )?;
    timings.fused_sumcheck_ns = t4.elapsed().as_nanos() as u64;

    // 7. Open the evaluations already absorbed by the fused sumcheck.
    let t5 = Instant::now();
    let session_tag = derive_32_byte_seed::<F, _>(transcript)?;
    let tail = pcs
        .tail_polynomial(pad_setup.expanded())?
        .map(|polynomial| {
            TailSetupQueries::new(
                polynomial,
                &batch,
                layout,
                pad_setup,
                residual_setup,
                first_msg_setup,
                &fused_verif.r_z,
                &fused_verif.r_aux,
            )
        })
        .transpose()?;
    let opening_proof = pcs.prove_opening(
        &root_commitment,
        hint,
        &fused_verif.r_z,
        fused_verif.v_z,
        &fused_verif.r_aux,
        fused_verif.v_aux,
        tail,
        &session_tag,
    )?;
    timings.akita_opening_ns = t5.elapsed().as_nanos() as u64;

    Ok((
        CompletionProof {
            root_commitment,
            packed_projection,
            alpha_eval_nonce,
            product_sumcheck,
            lambda_nonce,
            eta_tau_pad_nonce,
            tau_aux_nonce,
            gamma_zeta_nonce,
            fused_sumcheck,

            opening_proof,
        },
        timings,
    ))
}

/// Execute the prover side of Whiteout's completion for candidate C1 (`TransportMod5`),
/// substituting the verified dense `sigma_out.z_u` as the $R_{64}$ multiplier.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn prove_completion_transport<
    B,
    F,
    T,
    Pcs,
    const D: usize,
    const D1: usize,
    const D2: usize,
    const N: usize,
    const S: usize,
>(
    sigma_out: &TransportSigmaProverOutput<B, F>,
    pad_setup: &PadCommitmentSetup<B, F, D1, D2, N>,
    pad_cm_payload: &[B],
    residual_setup: Option<&ResidualCommitmentSetup<B, D1, D2, N>>,
    residual_cm: Option<&ResidualCommitment<B, F>>,
    first_msg_setup: &FirstMessageCommitSetup<B, D, D1, D2, N, S>,
    layout: &SigmaWitnessLayout,
    params: &SigmaParams,
    pcs: &Pcs,
    transcript: &mut T,
) -> Result<
    (
        CompletionProof<F, Pcs::Commitment, Pcs::OpeningProof>,
        CompletionTimingsNs,
    ),
    AkitaError,
>
where
    B: Field + CanonicalEncoding,
    F: jolt_field::Unreduced + jolt_field::Fold + ExtField<B> + Encoding + 'static,
    T: FieldTranscript<F> + ProverTranscript,
    Pcs: CompletionPcsProver<B, F>,
{
    use std::time::Instant;
    let mut timings = CompletionTimingsNs::default();
    let nu_z = params.projection_plan.nu_z() as usize;
    let nu_aux = layout.nu_aux;
    let nu = nu_z.max(nu_aux);

    let t0 = Instant::now();
    let (root_commitment, hint) = pcs.commit_shared_completion_groups(
        sigma_out.z.clone(),
        sigma_out.aux.clone(),
        nu_z,
        nu_aux,
    )?;
    pcs.absorb_commitment(&root_commitment, transcript)?;
    timings.commit_ns = t0.elapsed().as_nanos() as u64;

    let t1 = Instant::now();
    let seed_pi = derive_32_byte_seed::<F, _>(transcript)?;
    let projection = akita_projection::Projection::sample(params.projection_plan, seed_pi);
    let (y_pi, sum_sq_z) = projection.project_and_l2_sq_i32(&sigma_out.z)?;
    let proj_resp = ProjectionResponse::new(y_pi, sum_sq_z);
    let packed_projection = proj_resp.encode_packed(&params.projection_plan)?;
    transcript.append_bytes(&packed_projection);
    timings.projection_ns = t1.elapsed().as_nanos() as u64;

    let t2 = Instant::now();
    let alpha_eval_nonce = transcript
        .public_grind(ALPHA_EVAL_POW_BITS)
        .map_err(|_| AkitaError::InvalidProof)?;
    let alpha_eval: F = transcript
        .challenge()
        .map_err(|_| AkitaError::InvalidProof)?;

    let n_prod = sigma_out.quadratic.product_pairs.len();
    let (product_sumcheck, prod_verif) = if n_prod > 0 {
        let nu_prod = if n_prod <= 1 {
            0
        } else {
            (usize::BITS - (n_prod - 1).leading_zeros()) as usize
        };
        if nu_prod > MAX_PRODUCT_SUMCHECK_VARS {
            return Err(AkitaError::InvalidSetup(
                "product sumcheck variable count exceeds max".into(),
            ));
        }
        let (mu_vec, x_vec, y_vec, v_prod) = akita_constant_time::run_secret(|| {
            let (xs, ys) = &sigma_out.response_pairs;
            let alpha = alpha_powers_r64(alpha_eval);
            let mut mu_vec = Vec::with_capacity(n_prod);
            let mut x_vec = crate::secret::SecretFields::new(Vec::with_capacity(n_prod));
            let mut y_vec = crate::secret::SecretFields::new(Vec::with_capacity(n_prod));
            let mut v_prod = F::zero();
            for (idx, pair) in sigma_out.quadratic.product_pairs.iter().enumerate() {
                let xv = akita_projection::transpose::dot_product(
                    xs.0[idx].coefficients(),
                    alpha.coefficients(),
                );
                let yv = akita_projection::transpose::dot_product(
                    ys.0[idx].coefficients(),
                    alpha.coefficients(),
                );
                v_prod += pair.mu * xv * yv;
                mu_vec.push(pair.mu);
                x_vec.push(xv);
                y_vec.push(yv);
            }
            (mu_vec, x_vec, y_vec, v_prod)
        })
        .map_err(|err| AkitaError::InvalidSetup(format!("product sumcheck secret pool: {err}")))?;
        let (p_proof, p_verif) = prove_product_sumcheck(
            nu_prod,
            &mu_vec,
            &x_vec,
            &y_vec,
            v_prod,
            PRODUCT_SUMCHECK_POW_BITS,
            transcript,
        )?;
        (Some((v_prod, p_proof)), Some((v_prod, p_verif)))
    } else {
        (None, None)
    };
    timings.product_sumcheck_ns = t2.elapsed().as_nanos() as u64;

    let m_pi = params.projection_plan.num_outputs();
    let lambda_nonce = transcript
        .public_grind(LAMBDA_POW_BITS)
        .map_err(|_| AkitaError::InvalidProof)?;
    let lambda = transcript
        .challenge_vector(m_pi)
        .map_err(|_| AkitaError::InvalidProof)?;

    let row_layout = AffineRowLayout::compute(layout, n_prod > 0)?;
    let eta_tau_pad_nonce = transcript
        .public_grind(ETA_TAU_PAD_POW_BITS)
        .map_err(|_| AkitaError::InvalidProof)?;
    let eta_and_pad = transcript
        .challenge_vector(row_layout.b_row + 1 + nu)
        .map_err(|_| AkitaError::InvalidProof)?;
    let eta = &eta_and_pad[..row_layout.b_row];
    let tau_grp = eta_and_pad[row_layout.b_row];
    let tau_pad = eta_and_pad[row_layout.b_row + 1..].to_vec();

    let tau_aux_nonce = transcript
        .public_grind(TAU_AUX_POW_BITS)
        .map_err(|_| AkitaError::InvalidProof)?;
    let tau_aux = transcript
        .challenge_vector(nu_aux)
        .map_err(|_| AkitaError::InvalidProof)?;

    let gamma_zeta_nonce = transcript
        .public_grind(GAMMA_ZETA_POW_BITS)
        .map_err(|_| AkitaError::InvalidProof)?;
    let gz = transcript
        .challenge_vector(2)
        .map_err(|_| AkitaError::InvalidProof)?;
    let gamma_lin = gz[0];
    let zeta = gz[1];

    let t3 = Instant::now();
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
        &sigma_out.message.cm_t_fm,
        &sigma_out.quadratic,
        &sigma_out.z_u,
        alpha_eval,
        prod_claims,
        eta,
        gamma_lin,
    )?;
    let (a_z_lin, a_aux_lin) = build_prover_linear_weights_dense(
        &batch,
        layout,
        pad_setup,
        residual_setup,
        residual_cm,
        first_msg_setup,
        &sigma_out.quadratic,
        &sigma_out.z_u,
    )?;
    timings.linear_weights_ns = t3.elapsed().as_nanos() as u64;

    let t4 = Instant::now();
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
        gamma_lin: F::one(),
        zeta,
        pow_bits_per_round: FUSED_SUMCHECK_POW_BITS,
    };
    let (fused_sumcheck, fused_verif) =
        crate::sumcheck::prove_fused_sumcheck_with_weights::<F, T, true>(
            &fused_instance,
            &projection,
            gamma_lin,
            &sigma_out.z,
            &sigma_out.aux,
            &a_z_lin,
            &a_aux_lin,
            transcript,
        )?;
    timings.fused_sumcheck_ns = t4.elapsed().as_nanos() as u64;

    let t5 = Instant::now();
    let session_tag = derive_32_byte_seed::<F, _>(transcript)?;
    let tail = pcs
        .tail_polynomial(pad_setup.expanded())?
        .map(|polynomial| {
            TailSetupQueries::new(
                polynomial,
                &batch,
                layout,
                pad_setup,
                residual_setup,
                first_msg_setup,
                &fused_verif.r_z,
                &fused_verif.r_aux,
            )
        })
        .transpose()?;
    let opening_proof = pcs.prove_opening(
        &root_commitment,
        hint,
        &fused_verif.r_z,
        fused_verif.v_z,
        &fused_verif.r_aux,
        fused_verif.v_aux,
        tail,
        &session_tag,
    )?;
    timings.akita_opening_ns = t5.elapsed().as_nanos() as u64;

    Ok((
        CompletionProof {
            root_commitment,
            packed_projection,
            alpha_eval_nonce,
            product_sumcheck,
            lambda_nonce,
            eta_tau_pad_nonce,
            tau_aux_nonce,
            gamma_zeta_nonce,
            fused_sumcheck,
            opening_proof,
        },
        timings,
    ))
}
