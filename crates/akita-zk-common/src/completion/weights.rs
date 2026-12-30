use super::*;

/// Exact row-count metadata for the batched affine system `H_z z + H_aux aux = b`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AffineRowLayout {
    pub res_inner_rows_start: usize,
    pub res_outer_rows_start: usize,
    pub pad_rows_start: usize,
    e2_constant_term_row: usize,
    pub a_fm_rows_start: usize,
    pub xi_res_l1_start: usize,
    pub xi_res_l2_start: usize,
    pub xi_p_l1_start: usize,
    pub xi_p_l2_start: usize,
    pub xi_fm_l1_start: usize,
    pub xi_fm_l2_start: usize,
    pub(super) lift_row: usize,
    prod_u_row: Option<usize>,
    prod_w_row: Option<usize>,
    num_rows: usize,
    pub b_row: usize,
}

impl AffineRowLayout {
    pub fn compute(layout: &SigmaWitnessLayout, has_products: bool) -> Result<Self, AkitaError> {
        let mut cursor = 0usize;
        let res_inner_rows_start = cursor;
        cursor += layout.f_res_inner_len;
        let res_outer_rows_start = cursor;
        cursor += layout.f_res_outer_len;
        let pad_rows_start = cursor;
        cursor += layout.f_pad_len;
        let e2_constant_term_row = cursor;
        cursor += 1;
        let a_fm_rows_start = cursor;
        cursor += layout.first_msg_commitment_len;

        let xi_res_l1_start = cursor;
        if layout.has_residual {
            cursor += layout.compression_d1;
        }
        let xi_res_l2_start = cursor;
        if layout.has_residual {
            cursor += layout.compression_d2;
        }

        let xi_p_l1_start = cursor;
        cursor += layout.compression_d1;
        let xi_p_l2_start = cursor;
        cursor += layout.compression_d2;

        let xi_fm_l1_start = cursor;
        cursor += layout.compression_d1;
        let xi_fm_l2_start = cursor;
        cursor += layout.compression_d2;

        let lift_row = cursor;
        cursor += 1;

        let (prod_u_row, prod_w_row) = if has_products {
            let u = cursor;
            cursor += 1;
            let w = cursor;
            cursor += 1;
            (Some(u), Some(w))
        } else {
            (None, None)
        };

        let num_rows = cursor;
        let b_row = if num_rows <= 1 {
            1
        } else {
            (usize::BITS - (num_rows - 1).leading_zeros()) as usize
        };
        if b_row > MAX_AFFINE_ROW_BITS {
            return Err(AkitaError::InvalidSetup(format!(
                "affine row bits {b_row} exceeds MAX_AFFINE_ROW_BITS ({MAX_AFFINE_ROW_BITS})"
            )));
        }
        Ok(Self {
            res_inner_rows_start,
            res_outer_rows_start,
            pad_rows_start,
            e2_constant_term_row,
            a_fm_rows_start,
            xi_res_l1_start,
            xi_res_l2_start,
            xi_p_l1_start,
            xi_p_l2_start,
            xi_fm_l1_start,
            xi_fm_l2_start,
            lift_row,
            prod_u_row,
            prod_w_row,
            num_rows,
            b_row,
        })
    }
}

/// Shared row-weight breakdown computed from `eta` (small, `O(num_rows)` where `num_rows ~ 2000..5000`).
pub struct AffineBatchWeights<F: Field> {
    pub rows: AffineRowLayout,
    pub eta_w: Vec<F>,
    pub eta_point: Vec<F>,
    pub eta_scale: F,
    pub b_eta: F,
    /// Combined weights on `first_msg` (`f_res_inner || f_res_outer || f_pad || e0 || e1 || e2`), length `layout.first_msg_len`.
    pub first_msg_weights: Vec<F>,
    /// Combined weights on `theta[0..63]`.
    pub theta_weights: Vec<F>,
    /// Combined weights on `u_res` reconstructed image (`xi_{res,1}`) from outer `B_res` equation.
    pub xi_a1_g1_weights: Vec<F>,
    /// Combined weights on `t_p` reconstructed image (`xi_{p,1}`) from `A_p` equation.
    pub xi_p1_g1_weights: Vec<F>,
    /// Combined weights on `t_fm` reconstructed image (`xi_{fm,1}`) from `A_fm` equation.
    pub xi_fm1_g1_weights: Vec<F>,
    /// Combined `R_64` adjoint weight `w_lift * r64_eval_adjoint_weights(-c, alpha_pows)`.
    pub w_lam_r64: CyclotomicRing<F, CHALLENGE_RING_DIM>,
    /// Combined `R_64` adjoint weight on `Y` from product sumcheck (`w_w * alpha_pows`, zero if no products).
    pub w_y_r64: CyclotomicRing<F, CHALLENGE_RING_DIM>,
    /// Combined per-pad weights for `Y` from product sumcheck (empty if no products).
    pub y_pad_weights: Vec<(PadIndex, F)>,
    /// Combined witness weight for `Y` from product sumcheck.
    pub y_witness_weight: F,
    /// Per-const-op extra `R_64` weight from Row U (`-w_u * sum_p eq(r_prod, p) * mu_p * alpha_pows`).
    pub u_const_op_scales: Vec<F>,
    /// Scalar weight `w_lift` on the ring-product lift row.
    pub w_lift: F,
    /// `[1, alpha_eval, ..., alpha_eval^63]`.
    pub alpha_pows: CyclotomicRing<F, CHALLENGE_RING_DIM>,
}

impl<F: Field> AffineBatchWeights<F> {
    /// Check the public offsets and vector lengths before either terminal
    /// evaluator indexes rows or builds equality tables from the points.
    pub fn validate_for_evaluation<
        B: Field + CanonicalEncoding,
        const D1: usize,
        const D2: usize,
        const N: usize,
        const S: usize,
        const A_FM: usize,
    >(
        &self,
        layout: &SigmaWitnessLayout,
        pad: &PadCommitmentSetup<B, F, D1, D2, N>,
        residual: Option<&ResidualCommitmentSetup<B, D1, D2, N>>,
        first: &crate::sigma::FirstMessageCommitSetup<B, A_FM, D1, D2, N, S>,
        r_z: &[F],
        r_aux: &[F],
    ) -> Result<(), AkitaError>
    where
        F: jolt_field::ExtField<B>,
    {
        if *layout != SigmaWitnessLayout::compute(residual, pad, first)? {
            return Err(AkitaError::InvalidSetup(
                "completion layout disagrees with commitment setups".into(),
            ));
        }
        let rows = AffineRowLayout::compute(layout, self.rows.prod_u_row.is_some())?;
        if self.rows != rows
            || self.eta_w.len() != rows.num_rows
            || self.eta_point.len() != rows.b_row
            || self.first_msg_weights.len() != layout.first_msg_len
            || self.theta_weights.len() != QUOTIENT_THETA_LEN * F::DEGREE
            || self.xi_a1_g1_weights.len() != layout.f_res_outer_len
            || self.xi_p1_g1_weights.len() != layout.f_pad_len
            || self.xi_fm1_g1_weights.len() != layout.first_msg_commitment_len
            || self.u_const_op_scales.len() != pad.params().num_operand_pads
            || self
                .y_pad_weights
                .iter()
                .any(|&(index, _)| pad.pad_location(index).is_none())
        {
            return Err(AkitaError::InvalidInput(
                "affine batch disagrees with completion layout".into(),
            ));
        }
        if r_z.len() > crate::MAX_FUSED_SUMCHECK_VARS
            || akita_error::checked::pow2(r_z.len()).is_none_or(|domain| layout.n_z > domain)
            || r_aux.len() != layout.nu_aux
        {
            return Err(AkitaError::InvalidInput(
                "invalid completion evaluation dimensions".into(),
            ));
        }
        Ok(())
    }
}

/// Product sumcheck terminal summary passed into affine batching.
pub struct ProdTerminalClaims<'a, F> {
    pub v_prod: F,
    pub r_prod: &'a [F],
    pub v_u: F,
    pub v_w: F,
}

/// Apply -M_c^T to a range of rows of the scaled equality table.
/// The challenge acts only on the six lane bits. For aligned rows,
/// conjugate the lane convolution once and scale it by the slot and
/// ring factors. A pad row can start partway through a ring when the
/// residual and pad dimensions differ.
fn challenge_weights<F: Field>(
    challenge: &ChallengeLift,
    d: usize,
    start: usize,
    weights: &[F],
    eta: &[F],
) -> Result<Vec<F>, AkitaError> {
    use crate::pad_commit::RingAdjointKernel;

    if !start.is_multiple_of(d) {
        let mut out = mul_r64_challenge_transpose_on_rd_field(&challenge.0, d, weights)?;
        for value in &mut out {
            *value = -*value;
        }
        return Ok(out);
    }
    let log_d = d.trailing_zeros() as usize;
    let log_stride = log_d - CHALLENGE_RING_DIM.trailing_zeros() as usize;
    let (slot, rest) = eta
        .split_at_checked(log_stride)
        .ok_or(AkitaError::InvalidProof)?;
    let (lane, _) = rest
        .split_at_checked(log_d - log_stride)
        .ok_or(AkitaError::InvalidProof)?;
    let kernel = RingAdjointKernel::<F, CHALLENGE_RING_DIM>::new(lane);
    let product =
        CyclotomicRing::from_coefficients(kernel.convolve(challenge.to_ring::<F>().coefficients()))
            .sigma_m1();
    let slots = eq_evals(slot)?;
    let mut out = Vec::with_capacity(weights.len());
    for row in weights.chunks_exact(d) {
        // The equality factors within a ring sum to one, even at Boolean points.
        let ring = -row.iter().copied().sum::<F>();
        for &coefficient in product.coefficients() {
            let factor = ring * coefficient;
            out.extend(slots.iter().map(|&s| factor * s));
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn compute_affine_batch_weights<
    B: Field + CanonicalEncoding,
    F: jolt_field::ExtField<B>,
    const D1: usize,
    const D2: usize,
    const N: usize,
    const D: usize,
    const S: usize,
>(
    layout: &SigmaWitnessLayout,
    first_msg_setup: &crate::sigma::FirstMessageCommitSetup<B, D, D1, D2, N, S>,
    pad_setup: &PadCommitmentSetup<B, F, D1, D2, N>,
    residual_setup: Option<&ResidualCommitmentSetup<B, D1, D2, N>>,
    residual_cm: Option<&ResidualCommitment<B, F>>,
    pad_cm_payload: &[B],
    cm_t_fm_payload: &[B],
    quadratic: &CompiledResidualQuadratic<F>,
    challenge: &ChallengeLift,
    alpha_eval: F,
    prod_claims: Option<ProdTerminalClaims<'_, F>>,
    eta: &[F],
    eta_scale: F,
) -> Result<AffineBatchWeights<F>, AkitaError> {
    // Reject mismatched commitments before indexing rows or combining payloads
    // with zip, which would silently discard a missing or extra coefficient.
    if layout.has_residual != residual_setup.is_some()
        || layout.has_residual != residual_cm.is_some()
        || residual_cm.is_some_and(|cm| cm.cm_u_res.len() != D2)
        || pad_cm_payload.len() != D2
        || cm_t_fm_payload.len() != D2
    {
        return Err(AkitaError::InvalidProof);
    }
    if *layout != SigmaWitnessLayout::compute(residual_setup, pad_setup, first_msg_setup)? {
        return Err(AkitaError::InvalidSetup(
            "affine layout disagrees with commitment setups".into(),
        ));
    }
    let has_products = prod_claims.is_some();
    let rows = AffineRowLayout::compute(layout, has_products)?;
    if eta.len() != rows.b_row {
        return Err(AkitaError::InvalidPointDimension {
            expected: rows.b_row,
            actual: eta.len(),
        });
    }
    let mut eta_w = eq_evals_prefix(eta, rows.num_rows)?;
    eta_w.iter_mut().for_each(|weight| *weight *= eta_scale);

    let c_ring = challenge.to_ring::<F>();
    let c_sq = c_ring * c_ring;
    let alpha_pows = alpha_powers_r64(alpha_eval);

    let mut b_eta = F::zero();
    let mut first_msg_weights = vec![F::zero(); layout.first_msg_len];

    // 1. Inner residual rows: A_res z_w - G_outer z_t_hat - first_msg_res_inner = 0.
    for i in 0..layout.f_res_inner_len {
        first_msg_weights[i] -= eta_w[rows.res_inner_rows_start + i];
    }

    // 2. Outer residual rows: B_res (z_t_hat, z_r_res) - first_msg_res_outer - M_c G_1 xi_{res,1} = 0.
    let xi_a1_g1_weights = if let Some(a_setup) = residual_setup {
        let w_fb =
            &eta_w[rows.res_outer_rows_start..rows.res_outer_rows_start + layout.f_res_outer_len];
        for (i, &w) in w_fb.iter().enumerate() {
            first_msg_weights[layout.f_res_inner_len + i] -= w;
        }
        challenge_weights(
            challenge,
            a_setup.ring_dim(),
            rows.res_outer_rows_start,
            w_fb,
            eta,
        )?
    } else {
        Vec::new()
    };

    // 3. Pad opening rows: A_p applied to the pad segment of z, minus f_pad and M_c G_1 xi_{p,1}.
    let w_fp = &eta_w[rows.pad_rows_start..rows.pad_rows_start + layout.f_pad_len];
    for (i, &w) in w_fp.iter().enumerate() {
        first_msg_weights[layout.f_res_inner_len + layout.f_res_outer_len + i] -= w;
    }
    let xi_p1_g1_weights = challenge_weights(
        challenge,
        pad_setup.params().ring_dim,
        rows.pad_rows_start,
        w_fp,
        eta,
    )?;

    // 4. ct(e2) = 0 -> first_msg[e2_offset] = 0.
    let basis: Vec<F> = (0..F::DEGREE)
        .map(|k| F::from_base_fn(|i| if i == k { B::one() } else { B::zero() }))
        .collect();
    for (k, &u) in basis.iter().enumerate() {
        first_msg_weights[layout.e2_offset() + k] += eta_w[rows.e2_constant_term_row] * u;
    }

    // 5. A_fm Bin(first_msg) - G_1 xi_{fm,1} = 0.
    let w_a_fm =
        &eta_w[rows.a_fm_rows_start..rows.a_fm_rows_start + layout.first_msg_commitment_len];
    let xi_fm1_g1_weights: Vec<F> = w_a_fm.iter().map(|&w| -w).collect();

    // 6-8. Compression chain RHS targets (K_2 xi_2 = cm(...)).
    if let Some(a_cm) = residual_cm {
        let w_a2 = &eta_w[rows.xi_res_l2_start..rows.xi_res_l2_start + layout.compression_d2];
        for (&w, &c) in w_a2.iter().zip(a_cm.cm_u_res.iter()) {
            b_eta += w.mul_base(c);
        }
    }
    let w_p2 = &eta_w[rows.xi_p_l2_start..rows.xi_p_l2_start + layout.compression_d2];
    for (&w, &c) in w_p2.iter().zip(pad_cm_payload.iter()) {
        b_eta += w.mul_base(c);
    }
    let w_fm2 = &eta_w[rows.xi_fm_l2_start..rows.xi_fm_l2_start + layout.compression_d2];
    for (&w, &c) in w_fm2.iter().zip(cm_t_fm_payload.iter()) {
        b_eta += w.mul_base(c);
    }

    // 9. Ring-product lift equation at alpha_eval:
    //   [c^2 e2 + c e1 + e0 - L z_blinding - c Lambda_tot(z)](alpha) + (alpha^64 + 1) theta(alpha)
    //     = v_prod + [c^2](alpha) * kappa_const.
    let w_lift = eta_w[rows.lift_row];
    let v_prod = prod_claims.as_ref().map_or(F::zero(), |p| p.v_prod);
    let c_sq_at_alpha = eval_poly_at(c_sq.coefficients(), alpha_eval);
    b_eta += w_lift * (v_prod + c_sq_at_alpha * quadratic.kappa_const);

    // e0, e1, e2 weights inside first_msg:
    let e0_off = layout.e0_offset();
    let e1_off = layout.e1_offset();
    let e2_offset = layout.e2_offset();
    let adj_c = r64_eval_adjoint_weights(c_ring, alpha_pows);
    let adj_c_sq = r64_eval_adjoint_weights(c_sq, alpha_pows);
    for t in 0..CHALLENGE_RING_DIM {
        for (k, &u) in basis.iter().enumerate() {
            let idx = t * F::DEGREE + k;
            let w = w_lift * u;
            first_msg_weights[e0_off + idx] += w * alpha_pows.coefficients()[t];
            first_msg_weights[e1_off + idx] += w * adj_c[t];
            first_msg_weights[e2_offset + idx] += w * adj_c_sq[t];
        }
    }

    // theta weights: w_lift * (alpha^64 + 1) * alpha^k for k in 0..63.
    let alpha_64_plus_1 = alpha_pows.coefficients()[CHALLENGE_RING_DIM - 1] * alpha_eval + F::one();
    let theta_scale = w_lift * alpha_64_plus_1;
    let theta_weights = alpha_pows.coefficients()[..QUOTIENT_THETA_LEN]
        .iter()
        .flat_map(|&a| basis.iter().map(move |&u| theta_scale * a * u))
        .collect();

    // w_lam_r64 = w_lift * r64_eval_adjoint_weights(-c, alpha_pows) = -w_lift * adj_c.
    let w_lam_r64 = CyclotomicRing::from_coefficients(adj_c.map(|v| -(w_lift * v)));

    // 10. Product sumcheck terminal rows U and W (when n_prod > 0).
    let num_ops = pad_setup.params().num_operand_pads;
    let mut u_const_op_scales = vec![F::zero(); num_ops];
    let mut y_pad_accum = vec![F::zero(); pad_setup.params().num_pads];
    let mut y_witness_weight = F::zero();
    let mut w_y_r64 = CyclotomicRing::<F, CHALLENGE_RING_DIM>::zero();

    if let Some(p_claims) = prod_claims {
        let row_weight = |row: Option<usize>| {
            row.and_then(|i| eta_w.get(i).copied())
                .ok_or(AkitaError::InvalidProof)
        };
        let w_u = row_weight(rows.prod_u_row)?;
        let w_w = row_weight(rows.prod_w_row)?;
        if p_claims.r_prod.len() > crate::MAX_PRODUCT_SUMCHECK_VARS {
            return Err(AkitaError::InvalidProof);
        }
        let eq_rp = eq_evals_prefix(p_claims.r_prod, quadratic.product_pairs.len())?;
        let c_at_alpha = eval_poly_at(c_ring.coefficients(), alpha_eval);

        let mut u_const_sum = F::zero();
        let mut w_const_sum = F::zero();
        for (pair, e_p) in quadratic.product_pairs.iter().zip(eq_rp) {
            if e_p.is_zero() {
                continue;
            }
            let e_mu = e_p * pair.mu;
            u_const_sum += e_mu * pair.x_masked;
            *u_const_op_scales
                .get_mut(pair.x_op_index)
                .ok_or(AkitaError::InvalidProof)? -= w_u * e_mu;

            w_const_sum += e_p * pair.y_form.constant;
            for &(pad, coeff) in &pair.y_form.pad_terms {
                *y_pad_accum.get_mut(pad.0).ok_or(AkitaError::InvalidProof)? += e_p * coeff;
            }
            y_witness_weight += e_p * pair.y_form.witness_coeff;
        }
        b_eta += w_u * (p_claims.v_u - c_at_alpha * u_const_sum);
        b_eta += w_w * (p_claims.v_w - c_at_alpha * w_const_sum);
        w_y_r64 = CyclotomicRing::from_coefficients(alpha_pows.coefficients().map(|v| w_w * v));
    }

    let y_pad_weights: Vec<(PadIndex, F)> = y_pad_accum
        .into_iter()
        .enumerate()
        .filter(|&(_, c)| !c.is_zero())
        .map(|(idx, c)| (PadIndex(idx), c))
        .collect();

    Ok(AffineBatchWeights {
        rows,
        eta_w,
        eta_point: eta.to_vec(),
        eta_scale,
        b_eta,
        first_msg_weights,
        theta_weights,
        xi_a1_g1_weights,
        xi_p1_g1_weights,
        xi_fm1_g1_weights,
        w_lam_r64,
        w_y_r64,
        y_pad_weights,
        y_witness_weight,
        u_const_op_scales,
        w_lift,
        alpha_pows,
    })
}
/// Add the adjoint weights of `pad_terms` lifted via `w_r64` into the dense buffer for the pad segment of `s`
/// (length `pad_setup.params().total_digits()`).
///
/// # Errors
///
/// Returns [`AkitaError::InvalidSize`] if `dst_s_p` is shorter than the pad
/// segment, and [`AkitaError::InvalidInput`] if a pad index is out of range.
pub fn add_pad_terms_adjoint_into<
    B: Field + CanonicalEncoding,
    F: jolt_field::ExtField<B>,
    const D1: usize,
    const D2: usize,
    const N: usize,
>(
    pad_setup: &PadCommitmentSetup<B, F, D1, D2, N>,
    pad_terms: &[(PadIndex, F)],
    w_r64: CyclotomicRing<F, CHALLENGE_RING_DIM>,
    dst_s_p: &mut [F],
) -> Result<(), AkitaError> {
    let params = pad_setup.params();
    let required = params.total_digits();
    if dst_s_p.len() < required {
        return Err(AkitaError::InvalidSize {
            expected: required,
            actual: dst_s_p.len(),
        });
    }
    let d_p = params.ring_dim;
    let stride = params.stride_to_r64();
    let powers = pad_setup.radix_weights();

    let num_reg_slices = params.pad_ring_cols * stride;
    let mut reg_betas: Vec<Option<[F; CHALLENGE_RING_DIM]>> = vec![None; num_reg_slices];
    for &(pad, coeff) in pad_terms {
        if coeff.is_zero() {
            continue;
        }
        match pad_location(pad_setup, pad)? {
            PadSlotLocation::ConstOp { op_index } => {
                for (h, &power) in powers.iter().enumerate() {
                    let scale = coeff * power;
                    for t in 0..CHALLENGE_RING_DIM {
                        let dst_idx = params.const_op_scalar_offset(op_index, h, t);
                        dst_s_p[dst_idx] += scale * w_r64.coefficients()[t];
                    }
                }
            }
            PadSlotLocation::Regular { regular_slot } => {
                let base_idx = regular_slot * PAD_DIGITS_PER_FIELD_ELEMENT;
                for (h, &power) in powers.iter().enumerate() {
                    let scalar_idx = base_idx + h;
                    let col = scalar_idx / d_p;
                    let in_col = scalar_idx % d_p;
                    let t = in_col / stride;
                    let r = in_col % stride;
                    let slice_id = col * stride + r;
                    let entry =
                        reg_betas[slice_id].get_or_insert_with(|| [F::zero(); CHALLENGE_RING_DIM]);
                    entry[t] += coeff * power;
                }
            }
        }
    }
    let add_column = |(dst, betas): (&mut [F], &[Option<[F; CHALLENGE_RING_DIM]>])| {
        for (r, beta) in betas.iter().enumerate() {
            let Some(coefficients) = beta else { continue };
            let prod = CyclotomicRing::from_coefficients(*coefficients) * w_r64;
            for (t, &val) in prod.coefficients().iter().enumerate() {
                dst[t * stride + r] += val;
            }
        }
    };
    let regular = &mut dst_s_p[..params.pad_ring_cols * d_p];
    #[cfg(feature = "parallel")]
    if params.pad_ring_cols >= 16 {
        use rayon::prelude::*;
        regular
            .par_chunks_exact_mut(d_p)
            .zip(reg_betas.par_chunks_exact(stride))
            .with_min_len(4)
            .for_each(add_column);
        return Ok(());
    }
    regular
        .chunks_exact_mut(d_p)
        .zip(reg_betas.chunks_exact(stride))
        .for_each(add_column);
    Ok(())
}

fn pad_location<
    B: Field + CanonicalEncoding,
    F,
    const D1: usize,
    const D2: usize,
    const N: usize,
>(
    pad_setup: &PadCommitmentSetup<B, F, D1, D2, N>,
    pad: PadIndex,
) -> Result<PadSlotLocation, AkitaError> {
    pad_setup
        .pad_location(pad)
        .ok_or_else(|| AkitaError::InvalidInput("pad index out of range".into()))
}

fn pad_radix_dot<B: Field, F: jolt_field::ExtField<B>>(
    powers: &[F],
    values: &[F],
    start_digit: usize,
) -> F {
    let digits_per_coefficient = PAD_DIGITS_PER_FIELD_ELEMENT / F::DEGREE;
    let mut sum = F::zero();
    let mut offset = 0;
    while offset < values.len() {
        let digit = start_digit + offset;
        let coefficient = digit / digits_per_coefficient;
        let count =
            (digits_per_coefficient - digit % digits_per_coefficient).min(values.len() - offset);
        let range = offset..offset + count;
        let scaled = values[range.clone()]
            .iter()
            .zip(&powers[range])
            .fold(F::zero(), |sum, (&value, power)| {
                sum + value.mul_base(power.base_coefficient(coefficient))
            });
        if coefficient == 0 {
            sum += scaled;
        } else {
            let basis = F::from_base_fn(|i| {
                if i == coefficient {
                    B::one()
                } else {
                    B::zero()
                }
            });
            sum += scaled * basis;
        }
        offset += count;
    }
    sum
}

/// Tensor factors of the verifier point over pad columns, slots and R_64 lanes.
pub struct PadAdjoint<F: Field> {
    columns: Vec<F>,
    lane: [F; CHALLENGE_RING_DIM],
    slot: Vec<F>,
    radix_powers: [F; PAD_DIGITS_PER_FIELD_ELEMENT],
    scalar_radix_columns: Vec<F>,
    ring_dim: usize,
}

impl<F: Field> PadAdjoint<F> {
    /// Split a pad segment across the two possible column carries when
    /// residual rings end partway through a pad column. The offset is a
    /// multiple of 64, so it shifts whole lanes and preserves every slot.
    /// The aligned case still constructs just one tensor.
    pub fn components<
        B: Field + CanonicalEncoding,
        const D1: usize,
        const D2: usize,
        const N: usize,
    >(
        setup: &PadCommitmentSetup<B, F, D1, D2, N>,
        offset: usize,
        r: &[F],
    ) -> Result<impl Iterator<Item = Self>, AkitaError>
    where
        F: jolt_field::ExtField<B>,
    {
        let d = setup.params().ring_dim;
        let base = offset - offset % d;
        let mut first = Self::new(setup, base, r)?;
        let second = if base == offset {
            None
        } else {
            let stride = first.slot.len();
            if !offset.is_multiple_of(stride) {
                return Err(AkitaError::InvalidSetup("pad offset splits a lane".into()));
            }
            let next = base
                .checked_add(d)
                .ok_or_else(|| AkitaError::InvalidSetup("pad offset overflow".into()))?;
            let mut carried = Self::new(setup, next, r)?;
            let shift = (offset - base) / stride;
            let split = CHALLENGE_RING_DIM - shift;
            first.lane.rotate_left(shift);
            carried.lane = first.lane;
            first.lane[split..].fill(F::zero());
            carried.lane[..split].fill(F::zero());
            Some(carried)
        };
        Ok(core::iter::once(first).chain(second))
    }

    pub fn new<B: Field + CanonicalEncoding, const D1: usize, const D2: usize, const N: usize>(
        setup: &PadCommitmentSetup<B, F, D1, D2, N>,
        offset: usize,
        r: &[F],
    ) -> Result<Self, AkitaError>
    where
        F: jolt_field::ExtField<B>,
    {
        let d = setup.params().ring_dim;
        let log_d = d.trailing_zeros() as usize;
        if !d.is_power_of_two()
            || d < CHALLENGE_RING_DIM
            || !offset.is_multiple_of(d)
            || r.len() < log_d
        {
            return Err(AkitaError::InvalidSetup(
                "invalid pad adjoint geometry or offset".into(),
            ));
        }
        let log_stride = log_d - CHALLENGE_RING_DIM.trailing_zeros() as usize;
        let base_col = offset / d;
        let end_col = base_col
            .checked_add(setup.params().total_cols)
            .ok_or_else(|| AkitaError::InvalidSetup("pad adjoint column overflow".into()))?;
        if Some(end_col) > 1usize.checked_shl((r.len() - log_d) as u32) {
            return Err(AkitaError::InvalidSetup(
                "pad adjoint exceeds the evaluation domain".into(),
            ));
        }
        let slot = eq_evals(&r[..log_stride])?;
        let col_point = tensor_eq_table(&r[log_d..])?;
        let columns = (base_col..end_col)
            .map(|col| col_point.evaluate_index(col))
            .collect();
        let radix_powers = setup.radix_weights();
        let scalar_radix_columns = radix_powers
            .chunks_exact(slot.len())
            .enumerate()
            .map(|(col, powers)| pad_radix_dot::<B, F>(powers, &slot, col * slot.len()))
            .collect();
        Ok(Self {
            columns,
            lane: eq_evals(&r[log_stride..log_d])?
                .try_into()
                .map_err(|_| AkitaError::InvalidProof)?,
            slot,
            radix_powers,
            scalar_radix_columns,
            ring_dim: d,
        })
    }

    /// Scalar factor of a radix-16 polynomial starting at an aligned pad offset.
    pub fn scalar_radix(&self, base: usize) -> F {
        let col = base / self.ring_dim;
        F::dot_product(
            &self.scalar_radix_columns,
            &self.columns[col..][..self.scalar_radix_columns.len()],
        )
    }

    pub fn lane_dot(&self, weights: &[F; CHALLENGE_RING_DIM]) -> F {
        F::dot_product(&self.lane, weights)
    }

    pub fn eval_terms<
        B: Field + CanonicalEncoding,
        const D1: usize,
        const D2: usize,
        const N: usize,
    >(
        &self,
        pad_setup: &PadCommitmentSetup<B, F, D1, D2, N>,
        terms: &[(PadIndex, F)],
        weights: CyclotomicRing<F, CHALLENGE_RING_DIM>,
    ) -> Result<F, AkitaError>
    where
        F: jolt_field::ExtField<B>,
    {
        if terms.is_empty() {
            return Ok(F::zero());
        }
        let params = pad_setup.params();
        let stride = self.slot.len();
        let const_dot = self.lane_dot(weights.coefficients());
        // Move the R_64 multiplication onto the common lane tensor by adjointness.
        let regular = CyclotomicRing::from_coefficients(self.lane) * weights.sigma_m1();
        // A ring holds eight regular pads at dimension 256 and at most 16.
        let pads_per_col = self.ring_dim / PAD_DIGITS_PER_FIELD_ELEMENT;
        let mut pad_weights = [F::zero(); 512 / PAD_DIGITS_PER_FIELD_ELEMENT];
        for (i, weight) in pad_weights[..pads_per_col].iter_mut().enumerate() {
            let base = i * PAD_DIGITS_PER_FIELD_ELEMENT;
            let lanes: [F; PAD_DIGITS_PER_FIELD_ELEMENT] = core::array::from_fn(|h| {
                let index = base + h;
                self.slot[index % stride] * regular.coefficients()[index / stride]
            });
            *weight = pad_radix_dot::<B, F>(&self.radix_powers, &lanes, 0);
        }
        let eval_term = |&(pad, coeff): &(PadIndex, F)| {
            let value = match pad_location(pad_setup, pad)? {
                PadSlotLocation::ConstOp { op_index } => {
                    let base = params.const_op_scalar_offset(op_index, 0, 0);
                    const_dot * self.scalar_radix(base)
                }
                PadSlotLocation::Regular { regular_slot } => {
                    self.columns[regular_slot / pads_per_col]
                        * pad_weights[regular_slot % pads_per_col]
                }
            };
            Ok(coeff * value)
        };
        #[cfg(feature = "parallel")]
        if terms.len() >= 128 {
            use rayon::prelude::*;
            return terms
                .par_iter()
                .with_min_len(64)
                .map(eval_term)
                .try_reduce(F::zero, |a, b| Ok(a + b));
        }
        terms
            .iter()
            .map(eval_term)
            .try_fold(F::zero(), |a, b| Ok(a + b?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AkitaZkProfile, AkitaZkSetup, PadCommitmentParams, Q64Ext2Profile};
    use jolt_field::{Ext2, Prime128Offset6A23801F as F, Prime64Offset59 as B, Ring, Zero};
    use jolt_zk::masking::{PadLayout, ResidualRelation};

    type E = Ext2<B>;
    type Setup = AkitaZkSetup<Q64Ext2Profile, ()>;

    fn q64_setup() -> (Setup, CompiledResidualQuadratic<E>) {
        let layout = PadLayout::new(1, 0).unwrap();
        let params =
            PadCommitmentParams::new(Q64Ext2Profile::MODULUS_PROFILE, 256, 6, &layout).unwrap();
        let setup = Setup::new_verifier_only([7; 32].into(), params, &layout, None, ()).unwrap();
        let relation = ResidualRelation::<E>::new(layout, 0);
        let quadratic =
            CompiledResidualQuadratic::compile(&relation, setup.pad_setup(), false, &[E::zero()])
                .unwrap();
        (setup, quadratic)
    }

    #[test]
    fn batch_rejects_inconsistent_first_message_length() {
        let (setup, quadratic) = q64_setup();
        let mut layout = setup.layout().clone();
        layout.first_msg_len = 0;
        let rows = AffineRowLayout::compute(&layout, false).unwrap();
        let payload = [B::zero(); 32];
        let result = compute_affine_batch_weights(
            &layout,
            setup.first_msg_setup(),
            setup.pad_setup(),
            None,
            None,
            &payload,
            &payload,
            &quadratic,
            &ChallengeLift([0; 64]),
            E::zero(),
            None,
            &vec![E::zero(); rows.b_row],
            E::zero(),
        );
        assert!(matches!(result, Err(AkitaError::InvalidSetup(_))));
    }

    fn q64_batch(
        setup: &Setup,
        quadratic: &CompiledResidualQuadratic<E>,
        pad: &[B],
        first: &[B],
    ) -> Result<AffineBatchWeights<E>, AkitaError> {
        let rows = AffineRowLayout::compute(setup.layout(), false).unwrap();
        let eta = vec![E::zero(); rows.b_row];

        compute_affine_batch_weights(
            setup.layout(),
            setup.first_msg_setup(),
            setup.pad_setup(),
            None,
            None,
            pad,
            first,
            quadratic,
            &ChallengeLift([0; 64]),
            E::zero(),
            None,
            &eta,
            E::zero(),
        )
    }

    #[test]
    fn affine_batch_requires_exact_compressed_payload_lengths() {
        let (setup, quadratic) = q64_setup();
        let batch = |pad: &[B], first: &[B]| q64_batch(&setup, &quadratic, pad, first);
        let payload = [B::zero(); 32];
        assert!(batch(&payload, &payload).is_ok());
        assert!(matches!(
            batch(&payload[..31], &payload),
            Err(AkitaError::InvalidProof)
        ));
        assert!(matches!(
            batch(&payload, &[B::zero(); 33]),
            Err(AkitaError::InvalidProof)
        ));
    }

    #[test]
    fn tail_queries_bind_the_stream_without_materializing_the_offloaded_prefix() {
        use akita_types::{setup_claims::SetupPolynomialId, AkitaExpandedSetup};

        let (setup, quadratic) = q64_setup();
        let payload = [B::zero(); 32];
        let batch = q64_batch(&setup, &quadratic, &payload, &payload).unwrap();
        let pad = setup.pad_setup();
        let expanded = pad.expanded();
        let domain = (expanded.shared_matrix().num_field_elements() + 1).next_power_of_two();
        let rz = vec![E::zero(); setup.sigma_params().projection_plan().nu_z() as usize];
        let ra = vec![E::zero(); setup.layout().nu_aux];
        let queries = |id| {
            TailSetupQueries::new(
                id,
                &batch,
                setup.layout(),
                pad,
                None,
                setup.first_msg_setup(),
                &rz,
                &ra,
            )
        };
        let matching = SetupPolynomialId::new::<B, E>(expanded, domain).unwrap();
        assert_eq!(queries(matching.clone()).unwrap().polynomial, matching);

        let other = AkitaExpandedSetup::<B>::derive_stream([8; 32].into(), 1).unwrap();
        let crossed = SetupPolynomialId::new::<B, E>(&other, domain).unwrap();
        let wrong_degree = SetupPolynomialId::new::<B, B>(expanded, domain).unwrap();
        for id in [crossed, wrong_degree] {
            assert!(matches!(queries(id), Err(AkitaError::InvalidSetup(_))));
        }
        let short = SetupPolynomialId::new::<B, E>(expanded, 1).unwrap();
        assert!(matches!(queries(short), Err(AkitaError::InvalidInput(_))));
    }

    #[test]
    fn challenge_transpose_matches_negacyclic_rotation() {
        let challenge = ChallengeLift(core::array::from_fn(|j| (j % 51) as i8 - 25));
        for d in [128, 256, 512] {
            for start in [0, d, d / 2] {
                let mut eta = core::array::from_fn::<_, 11, _>(|j| F::from_u64(j as u64 + 3));
                for value in [3, 0, 1] {
                    eta[2] = F::from_u64(value);
                    let table =
                        akita_algebra::eq_evals_mapped(&eta, |weight| weight * F::from_u64(17))
                            .unwrap();
                    let row = &table[start..start + 2 * d];
                    let expected =
                        mul_r64_challenge_transpose_on_rd_field(&challenge.0, d, row).unwrap();
                    let actual = challenge_weights(&challenge, d, start, row, &eta).unwrap();
                    assert_eq!(actual, expected.into_iter().map(|x| -x).collect::<Vec<_>>());
                }
            }
        }
    }
}
