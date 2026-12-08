use super::*;

/// Evaluate `sum_{k=0}^{w.len()-1} sum_{bit=0}^{127} (2^bit * w[k]) * eq_LE(r, offset + bit * w.len() + k)`
/// with `O(1024)` memory without materializing the `128 * w.len()` vector.
pub(super) fn eval_g1_transpose_mle_le<F: Field + CanonicalEncoding>(
    offset: usize,
    w: &[F],
    r: &[F],
) -> F {
    let n = w.len();
    if n == 0 {
        return F::zero();
    }
    let field_bits = F::MODULUS_BITS as usize;
    let lo_bits = r.len().min(10);
    let lo_mask = (1usize << lo_bits) - 1;
    let eq_lo = eq_table_le(&r[..lo_bits]);
    let hi_point = &r[lo_bits..];

    let mut total = F::zero();
    let mut power = F::one();
    for bit in 0..field_bits {
        let base = offset + bit * n;
        let mut bit_sum = F::zero();
        let mut cur_hi = usize::MAX;
        let mut block_acc = F::zero();
        for (k, &wk) in w.iter().enumerate() {
            if wk.is_zero() {
                continue;
            }
            let idx = base + k;
            let hi = idx >> lo_bits;
            if hi != cur_hi {
                if cur_hi != usize::MAX && !block_acc.is_zero() {
                    bit_sum += eq_eval_le_index(hi_point, cur_hi) * block_acc;
                }
                cur_hi = hi;
                block_acc = F::zero();
            }
            block_acc += wk * eq_lo[idx & lo_mask];
        }
        if cur_hi != usize::MAX && !block_acc.is_zero() {
            bit_sum += eq_eval_le_index(hi_point, cur_hi) * block_acc;
        }
        total += power * bit_sum;
        power += power;
    }
    total
}
/// Add the adjoint weights of `scale * w̃_k(eval_point_htl)` lifted via `w_r64`
/// into `dst_w_k` (length `w_k_padded_len`).
#[cfg(feature = "prover")]
pub(super) fn add_anchor_mle_adjoint_into<F: Field + CanonicalEncoding>(
    anchor: &ResidualAnchorSetup<F>,
    eval_point_htl: &[F],
    scale: F,
    w_r64: CyclotomicRing<F, CHALLENGE_RING_DIM>,
    dst_w_k: &mut [F],
) {
    if scale.is_zero() {
        return;
    }
    let d_a = anchor.ring_dim();
    let stride = d_a / CHALLENGE_RING_DIM;
    let w_k_len = anchor.w_k_len();
    let mut rev_point = eval_point_htl.to_vec();
    rev_point.reverse();
    let eq_weights = eq_table_le(&rev_point);
    let scaled_w = CyclotomicRing::from_coefficients(w_r64.coefficients().map(|v| v * scale));

    let num_rings = w_k_len.div_ceil(d_a);
    for ring_idx in 0..num_rings {
        let ring_base = ring_idx * d_a;
        for r in 0..stride {
            let mut beta_coeffs = [F::zero(); CHALLENGE_RING_DIM];
            let mut any = false;
            for (t, beta) in beta_coeffs.iter_mut().enumerate() {
                let idx = ring_base + t * stride + r;
                if idx < w_k_len && idx < eq_weights.len() {
                    let w = eq_weights[idx];
                    if !w.is_zero() {
                        *beta = w;
                        any = true;
                    }
                }
            }
            if any {
                let prod = CyclotomicRing::from_coefficients(beta_coeffs) * scaled_w;
                for (t, &val) in prod.coefficients().iter().enumerate() {
                    dst_w_k[ring_base + t * stride + r] += val;
                }
            }
        }
    }
}

/// Succinctly evaluate the MLE at `r_z` of the `w_k` evaluation adjoint in
/// `O(nu_z + d_a)` field operations (zero `O(w_k_len)` loop!).
pub(crate) fn eval_anchor_mle_adjoint_at_r_z<F: Field + CanonicalEncoding>(
    anchor: &ResidualAnchorSetup<F>,
    eval_point_htl: &[F],
    scale: F,
    w_r64: CyclotomicRing<F, CHALLENGE_RING_DIM>,
    r_z: &[F],
) -> F {
    eval_anchor_mle_adjoint_inner(
        anchor.ring_dim(),
        anchor.w_k_len(),
        eval_point_htl,
        scale,
        w_r64,
        r_z,
    )
}

pub(super) fn eval_anchor_mle_adjoint_inner<F: Field>(
    d_a: usize,
    w_k_len: usize,
    eval_point_htl: &[F],
    scale: F,
    w_r64: CyclotomicRing<F, CHALLENGE_RING_DIM>,
    r_z: &[F],
) -> F {
    if scale.is_zero() {
        return F::zero();
    }
    let stride = d_a / CHALLENGE_RING_DIM;
    let log_s = stride.trailing_zeros() as usize;
    let log_d = d_a.trailing_zeros() as usize;
    debug_assert_eq!(log_d, log_s + 6);
    let nu_z = r_z.len();
    debug_assert!(nu_z >= log_d);

    // Reverse HIGH_TO_LOW point to little-endian; pad/align to nu_z.
    let mut rev_point = eval_point_htl.to_vec();
    rev_point.reverse();
    let cut_vars = rev_point.len();
    let eff_len = w_k_len.min(1usize << cut_vars);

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

        let r_sum = eq_eval_le(&cut_r, &r_z[..log_s]);
        let eq_cut_t = eq_table_le(&cut_t);
        let eq_rz_t = eq_table_le(&r_z[log_s..log_d]);
        let prod_t = CyclotomicRing::<F, CHALLENGE_RING_DIM>::from_slice(&eq_cut_t) * w_r64;
        let t_sum = prod_t
            .coefficients()
            .iter()
            .zip(eq_rz_t.iter())
            .fold(F::zero(), |acc, (&a, &b)| acc + a * b);

        // sum_{ring=0}^{full_rings-1} eq_LE(cut_hi, ring) * eq_LE(r_z[log_d..], ring)
        //   = eq_eval_le(cut_hi, r_z[log_d..]) - eval_suffix_eq_mle(hi_vars, full_rings, cut_hi, r_z[log_d..])
        let ring_sum = eq_eval_le(&cut_hi, &r_z[log_d..])
            - eval_suffix_eq_mle(hi_vars, full_rings, &cut_hi, &r_z[log_d..]);

        total += extra_cut_hi * ring_sum * r_sum * t_sum;
    }

    if rem > 0 {
        // Handle the single partial tail ring `ring_idx = full_rings` explicitly in O(d_a).
        let ring_base = full_rings * d_a;
        let eq_rz_ring = eq_eval_le_index(&r_z[log_d..], full_rings);
        let eq_rz_lo = eq_table_le(&r_z[..log_d]);
        let mut ring_acc = F::zero();
        for r in 0..stride {
            let mut beta_coeffs = [F::zero(); CHALLENGE_RING_DIM];
            let mut any = false;
            for (t, beta) in beta_coeffs.iter_mut().enumerate() {
                let in_ring = t * stride + r;
                if in_ring < rem {
                    let idx = ring_base + in_ring;
                    let w = eq_eval_le_index(&rev_point, idx);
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

    scale * total
}
