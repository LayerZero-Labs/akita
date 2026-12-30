use super::*;

/// Evaluate `sum_{k=0}^{w.len()-1} sum_{bit=0}^{127} (2^bit * w[k]) * eq_LE(r, offset + bit * w.len() + k)`
/// with `O(1024)` memory without materializing the `128 * w.len()` vector.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidInput`] if the bit planes end past `2^r.len()`.
pub fn eval_g1_transpose_mle_le<B: Field + CanonicalEncoding, F: Field>(
    offset: usize,
    w: &[F],
    r: &[F],
) -> Result<F, AkitaError> {
    if w.is_empty() {
        return Ok(F::zero());
    }
    let planes = B::MODULUS_BITS as usize;
    let fits = akita_error::checked::mul_add(planes, w.len(), offset)
        .is_some_and(|end| akita_error::checked::pow2(r.len()).is_none_or(|domain| end <= domain));
    if !fits {
        return Err(AkitaError::InvalidInput(
            "G_1 adjoint exceeds the evaluation domain".into(),
        ));
    }
    // All bit planes share the low tensor on their common alignment.
    let lo_bits = (offset | w.len()).trailing_zeros().min(r.len() as u32) as usize;
    let width = 1usize << lo_bits;
    let lo = eq_evals(&r[..lo_bits])?;
    let groups = w.len() / width;
    let start = offset / width;
    let hi_point = &r[lo_bits..];
    if groups == 1 && planes.is_power_of_two() && start.is_multiple_of(planes) {
        let plane_bits = planes.trailing_zeros() as usize;
        if hi_point.len() >= plane_bits {
            let (plane_point, row_point) = hi_point.split_at(plane_bits);
            let mut radix = F::one() + F::one();
            let mut plane_eval = F::one();
            for &coordinate in plane_point {
                plane_eval *= (radix - F::one()).mul_add(coordinate, F::one());
                radix *= radix;
            }
            return Ok(F::dot_product(w, &lo)
                * plane_eval
                * eq_eval_at_index(row_point, start / planes));
        }
    }
    let hi = tensor_eq_table(hi_point)?;
    let mut power = F::one();
    let mut powers = [F::zero(); 128];
    let powers = &mut powers[..planes];
    for slot in powers.iter_mut() {
        *slot = power;
        power += power;
    }
    let group_value = |(group, weights): (usize, &[F])| {
        let mut tensor = [F::zero(); 128];
        let tensor = &mut tensor[..powers.len()];
        for (bit, slot) in tensor.iter_mut().enumerate() {
            *slot = hi.evaluate_index(start + bit * groups + group);
        }
        F::dot_product(weights, &lo) * F::dot_product(powers, tensor)
    };
    #[cfg(feature = "parallel")]
    if groups >= 64 {
        use rayon::prelude::*;
        return Ok(w
            .par_chunks_exact(width)
            .enumerate()
            .with_min_len(16)
            .map(group_value)
            .reduce(F::zero, |a, b| a + b));
    }
    Ok(w.chunks_exact(width)
        .enumerate()
        .map(group_value)
        .fold(F::zero(), |a, b| a + b))
}

/// Add the adjoint weights of `w̃_k(eval_point_htl)` lifted via `w_r64`
/// into `dst_w_k` (length `w_k_padded_len`).
///
/// # Errors
///
/// Returns [`AkitaError::InvalidSize`] if `dst_w_k` is shorter than the
/// ring-padded live prefix of `w_k`.
pub fn add_residual_mle_adjoint_into<
    B: Field + CanonicalEncoding,
    F: Field,
    const D1: usize,
    const D2: usize,
    const N: usize,
>(
    residual: &ResidualCommitmentSetup<B, D1, D2, N>,
    eval_point_htl: &[F],
    w_r64: CyclotomicRing<F, CHALLENGE_RING_DIM>,
    dst_w_k: &mut [F],
) -> Result<(), AkitaError> {
    if w_r64.coefficients().iter().all(|v| v.is_zero()) {
        return Ok(());
    }
    let d_a = residual.ring_dim();
    let stride = d_a / CHALLENGE_RING_DIM;
    let w_k_len = residual.w_k_len();
    let mut rev_point = eval_point_htl.to_vec();
    rev_point.reverse();
    let log_d = d_a.trailing_zeros() as usize;
    let log_s = stride.trailing_zeros() as usize;
    let live = w_k_len.min(akita_error::checked::pow2(rev_point.len()).unwrap_or(usize::MAX));
    let required = live.div_ceil(d_a) * d_a;
    if dst_w_k.len() < required {
        return Err(AkitaError::InvalidSize {
            expected: required,
            actual: dst_w_k.len(),
        });
    }
    rev_point.resize(rev_point.len().max(log_d), F::zero());
    let eq_hi = eq_evals(&rev_point[log_d..])?;
    let eq_t = eq_evals(&rev_point[log_s..log_d])?;
    let eq_s = eq_evals(&rev_point[..log_s])?;
    let full = live / d_a;
    let prod = CyclotomicRing::from_slice(&eq_t) * w_r64;
    let low: Vec<_> = (0..d_a)
        .map(|i| eq_s[i % stride] * prod.coefficients()[i / stride])
        .collect();
    let (complete, tail) = dst_w_k.split_at_mut(full * d_a);
    let add_ring = |(dst, &hi): (&mut [F], &F)| {
        for (slot, &weight) in dst.iter_mut().zip(&low) {
            *slot = weight.mul_add(hi, *slot);
        }
    };
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        complete
            .par_chunks_exact_mut(d_a)
            .zip(&eq_hi[..full])
            .with_min_len(16)
            .for_each(add_ring);
    }
    #[cfg(not(feature = "parallel"))]
    complete
        .chunks_exact_mut(d_a)
        .zip(&eq_hi[..full])
        .for_each(add_ring);

    let rem = live % d_a;
    if rem != 0 {
        for (r, &slot_weight) in eq_s.iter().enumerate() {
            let beta = CyclotomicRing::from_coefficients(core::array::from_fn(|t| {
                if t * stride + r < rem {
                    eq_t[t] * slot_weight * eq_hi[full]
                } else {
                    F::zero()
                }
            }));
            let prod = beta * w_r64;
            for (t, &val) in prod.coefficients().iter().enumerate() {
                tail[t * stride + r] += val;
            }
        }
    }
    Ok(())
}

/// Succinctly evaluate the MLE at `r_z` of the `w_k` evaluation adjoint in
/// `O(nu_z + d_a)` field operations (zero `O(w_k_len)` loop!).
///
/// # Errors
///
/// See [`eval_residual_mle_adjoint_inner`].
pub fn eval_residual_mle_adjoint_at_r_z<
    B: Field + CanonicalEncoding,
    F: Field,
    const D1: usize,
    const D2: usize,
    const N: usize,
>(
    residual: &ResidualCommitmentSetup<B, D1, D2, N>,
    eval_point_htl: &[F],
    scale: F,
    w_r64: CyclotomicRing<F, CHALLENGE_RING_DIM>,
    r_z: &[F],
) -> Result<F, AkitaError> {
    eval_residual_mle_adjoint_inner(
        residual.ring_dim(),
        residual.w_k_len(),
        eval_point_htl,
        scale,
        w_r64,
        r_z,
    )
}

/// Evaluate the `w_k` adjoint of [`eval_residual_mle_adjoint_at_r_z`] from
/// the residual ring dimension `d_a` and the length `w_k_len`.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidInput`] if `d_a` is not a power of two of at
/// least 64, if `r_z` has fewer than `log2(d_a)` coordinates, or if the live
/// prefix of `w_k` ends past `2^r_z.len()`.
pub fn eval_residual_mle_adjoint_inner<F: Field>(
    d_a: usize,
    w_k_len: usize,
    eval_point_htl: &[F],
    scale: F,
    w_r64: CyclotomicRing<F, CHALLENGE_RING_DIM>,
    r_z: &[F],
) -> Result<F, AkitaError> {
    let invalid = || AkitaError::InvalidInput("invalid residual adjoint geometry".into());
    let nu_z = r_z.len();
    if !d_a.is_power_of_two() || d_a < CHALLENGE_RING_DIM || nu_z < d_a.trailing_zeros() as usize {
        return Err(invalid());
    }
    let cut_vars = eval_point_htl.len();
    let eff_len = w_k_len.min(akita_error::checked::pow2(cut_vars).unwrap_or(usize::MAX));
    if akita_error::checked::pow2(nu_z).is_some_and(|domain| eff_len > domain) {
        return Err(invalid());
    }
    if scale.is_zero() {
        return Ok(F::zero());
    }
    let stride = d_a / CHALLENGE_RING_DIM;
    let log_s = stride.trailing_zeros() as usize;
    let log_d = d_a.trailing_zeros() as usize;

    // Reverse HIGH_TO_LOW point to little-endian; pad/align to nu_z.
    let mut rev_point = eval_point_htl.to_vec();
    rev_point.reverse();

    // Build full cut_point padded with 0s to at least max(cut_vars, nu_z) so
    // eq_LE(cut_ext, idx) == eq_LE(rev_point, idx) for idx < 2^cut_vars and 0 past it.
    let mut total = F::zero();
    let full_rings = eff_len / d_a;
    let rem = eff_len % d_a;

    if full_rings > 0 {
        // Every index in 0..(full_rings * d_a) is active, so eq_cut factors cleanly as:
        //   eq_cut_hi(ring_idx) * eq_cut_t(t) * eq_cut_r(r).
        let cut_r: Vec<F> = (0..log_s)
            .map(|i| rev_point.get(i).copied().unwrap_or(F::zero()))
            .collect();
        let cut_t: Vec<F> = (log_s..log_d)
            .map(|i| rev_point.get(i).copied().unwrap_or(F::zero()))
            .collect();
        let hi_vars = nu_z - log_d;
        // High coordinates beyond cut_vars are implicitly 0 in cut_point;
        // if cut_vars > nu_z, multiply by prod_{b >= nu_z} (1 - rev_point[b]).
        let mut cut_hi = vec![F::zero(); hi_vars];
        for (i, dst) in cut_hi.iter_mut().enumerate() {
            if log_d + i < cut_vars {
                *dst = rev_point[log_d + i];
            }
        }
        let extra_cut_hi = if cut_vars > nu_z {
            rev_point[nu_z..]
                .iter()
                .fold(F::one(), |acc, &c| acc * (F::one() - c))
        } else {
            F::one()
        };

        let r_sum = eq_mle(&cut_r, &r_z[..log_s])?;
        let eq_cut_t = eq_evals(&cut_t)?;
        let eq_rz_t = eq_evals(&r_z[log_s..log_d])?;
        let prod_t = CyclotomicRing::<F, CHALLENGE_RING_DIM>::from_slice(&eq_cut_t) * w_r64;
        let t_sum = F::dot_product(prod_t.coefficients(), &eq_rz_t);

        // sum_{ring=0}^{full_rings-1} eq_LE(cut_hi, ring) * eq_LE(r_z[log_d..], ring)
        //   = eq_mle(cut_hi, r_z[log_d..]) - eval_suffix_eq_mle(hi_vars, full_rings, cut_hi, r_z[log_d..])
        let ring_sum = eq_mle(&cut_hi, &r_z[log_d..])?
            - eval_suffix_eq_mle(hi_vars, full_rings, &cut_hi, &r_z[log_d..])?;

        total += extra_cut_hi * ring_sum * r_sum * t_sum;
    }

    if rem > 0 {
        // Handle the single partial tail ring `ring_idx = full_rings` explicitly in O(d_a).
        let ring_base = full_rings * d_a;
        let eq_rz_ring = eq_eval_at_index(&r_z[log_d..], full_rings);
        let eq_rz_lo = eq_evals(&r_z[..log_d])?;
        let mut ring_acc = F::zero();
        for r in 0..stride {
            let mut beta_coeffs = [F::zero(); CHALLENGE_RING_DIM];
            let mut any = false;
            for (t, beta) in beta_coeffs.iter_mut().enumerate() {
                let in_ring = t * stride + r;
                if in_ring < rem {
                    let idx = ring_base + in_ring;
                    let w = eq_eval_at_index(&rev_point, idx);
                    if !w.is_zero() {
                        *beta = w;
                        any = true;
                    }
                }
            }
            if any {
                let prod = CyclotomicRing::from_coefficients(beta_coeffs) * w_r64;
                for (t, &val) in prod.coefficients().iter().enumerate() {
                    if !val.is_zero() {
                        ring_acc += val * eq_rz_lo[t * stride + r];
                    }
                }
            }
        }
        total += eq_rz_ring * ring_acc;
    }

    Ok(scale * total)
}
