use super::*;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Compute `M^T w` for a row-major `rows × cols` matrix `M` over `R_D` using
/// precomputed CRT+NTT entries `m_ntt` and 5 × 26-bit limbs of `sigma_{-1}(w)`.
///
/// Exact identity: `sum_r sigma_{-1}(M_{r,c}) * w_r = sigma_{-1}(sum_r M_{r,c} * sigma_{-1}(w_r))`.
/// Each 26-bit limb product stays far below `P_CRT / 2 > 2^{178}` (`rows * D * 2^{154}`),
/// avoiding `O(D^2)` schoolbook field multiplication.
#[cfg(feature = "prover")]
pub(crate) fn eval_ring_mat_transpose_ntt<F: Field + CanonicalEncoding, const D: usize>(
    m_ntt: &[CyclotomicCrtNtt<i32, Q128_NUM_PRIMES, D>],
    rows: usize,
    cols: usize,
    crt_params: &CrtNttParamSet<i32, Q128_NUM_PRIMES, D>,
    row_weights: &[F],
) -> Vec<F> {
    const LIMB_BITS: u32 = 26;
    const NUM_LIMBS: usize = 5; // 5 * 26 = 130 >= 128
    const LIMB_MASK: u128 = (1u128 << LIMB_BITS) - 1;

    debug_assert_eq!(m_ntt.len(), rows * cols);
    debug_assert_eq!(row_weights.len(), rows * D);

    let limb_radix = F::from_u64(1u64 << LIMB_BITS);
    let mut u_ntt: Vec<[CyclotomicCrtNtt<i32, Q128_NUM_PRIMES, D>; NUM_LIMBS]> = (0..rows)
        .map(|_| core::array::from_fn(|_| CyclotomicCrtNtt::<i32, Q128_NUM_PRIMES, D>::zero()))
        .collect();
    for (row, limbs) in u_ntt.iter_mut().enumerate() {
        let u_ring =
            CyclotomicRing::<F, D>::from_slice(&row_weights[row * D..(row + 1) * D]).sigma_m1();
        for (limb_idx, limb) in limbs.iter_mut().enumerate() {
            let shift = limb_idx as u32 * LIMB_BITS;
            let mut coeffs = [0i32; D];
            for (dst, &val) in coeffs.iter_mut().zip(u_ring.coefficients().iter()) {
                let raw = val
                    .to_u128_checked()
                    .expect("Whiteout Q128 field element fits u128");
                *dst = ((raw >> shift) & LIMB_MASK) as i32;
            }
            limb.assign_centered_i32_ct(&coeffs, crt_params);
        }
    }

    let eval_column = |(col, dst): (usize, &mut [F])| {
        let mut col_sum = CyclotomicRing::<F, D>::zero();
        for limb_idx in (0..NUM_LIMBS).rev() {
            let mut acc = CyclotomicCrtNtt::<i32, Q128_NUM_PRIMES, D>::zero();
            for (row, u_row) in u_ntt.iter().enumerate() {
                acc.add_assign_pointwise_mul(
                    &m_ntt[row * cols + col],
                    &u_row[limb_idx],
                    crt_params,
                );
            }
            let ring_k = acc.to_ring::<F>(crt_params);
            if limb_idx == NUM_LIMBS - 1 {
                col_sum = ring_k;
            } else {
                for (dst, &rk) in col_sum
                    .coefficients_mut()
                    .iter_mut()
                    .zip(ring_k.coefficients().iter())
                {
                    *dst = dst.mul_add(limb_radix, rk);
                }
            }
        }
        let transposed = col_sum.sigma_m1();
        dst.copy_from_slice(transposed.coefficients());
    };

    let mut out = vec![F::zero(); cols * D];
    #[cfg(feature = "parallel")]
    if cols >= 32 && rayon::current_num_threads() > 1 {
        out.par_chunks_exact_mut(D)
            .with_min_len(8)
            .enumerate()
            .for_each(eval_column);
        return out;
    }
    out.chunks_exact_mut(D).enumerate().for_each(eval_column);
    out
}

/// Coefficient weights for contracting a matrix ring with the low equality tensor.
pub(crate) struct RingAdjointKernel<F, const D: usize>(Vec<F>);

impl<F: Field, const D: usize> RingAdjointKernel<F, D> {
    pub(crate) fn new(low_point: &[F]) -> Self {
        let eq = CyclotomicRing::<F, D>::from_slice(&crate::sumcheck::eq_table_le(low_point));
        let conjugate = eq.sigma_m1();
        let kernel = conjugate.coefficients();
        // Sliding windows encode the negacyclic convolution against a reversed row.
        Self(
            kernel[1..]
                .iter()
                .map(|&v| -v)
                .chain(kernel.iter().copied())
                .collect(),
        )
    }

    pub(crate) fn convolve(&self, row: &[F]) -> [F; D] {
        let reversed: [F; D] = core::array::from_fn(|i| row[D - 1 - i]);
        core::array::from_fn(|i| F::dot_product(&reversed, &self.0[i..i + D]))
    }
}

/// Coefficient-domain adjoint for public inputs, including verifier fallback.
pub(crate) fn eval_ring_mat_transpose<F: Field, const D: usize>(
    rings: &[CyclotomicRing<F, D>],
    cols: usize,
    row_weights: &[F],
) -> Vec<F> {
    let weights: Vec<_> = row_weights
        .chunks_exact(D)
        .map(CyclotomicRing::from_slice)
        .collect();
    (0..cols)
        .flat_map(|col| {
            let sum = rings
                .chunks_exact(cols)
                .zip(&weights)
                .fold(CyclotomicRing::zero(), |acc, (row, &weight)| {
                    acc + row[col].sigma_m1() * weight
                });
            *sum.coefficients()
        })
        .collect()
}

/// Succinctly evaluate the MLE at `r` of `M^T w` placed at a `D`-aligned `offset`
/// (`offset % D == 0`) with only `rows` ring multiplications and `O(cols)` memory.
///
/// Exact identity: for `e_lo = eq_table_le(&r[..log_d])` and `u_r = w_r * sigma_{-1}(e_lo)`,
/// `<sigma_{-1}(M_{r,c}) * w_r, e_lo> == <u_r, M_{r,c}>`.
pub(crate) fn eval_ring_mat_transpose_mle_le<F: Field, const D: usize>(
    m_rings: &[CyclotomicRing<F, D>],
    rows: usize,
    cols: usize,
    row_weights: &[F],
    offset: usize,
    r: &[F],
) -> Result<F, AkitaError> {
    let log_d = D.trailing_zeros() as usize;
    if !D.is_power_of_two()
        || !offset.is_multiple_of(D)
        || r.len() < log_d
        || rows.checked_mul(cols) != Some(m_rings.len())
        || rows.checked_mul(D) != Some(row_weights.len())
        || cols
            .checked_mul(D)
            .and_then(|n| n.checked_add(offset))
            .is_none()
    {
        return Err(AkitaError::InvalidInput(
            "invalid ring adjoint dimensions or offset".into(),
        ));
    }

    let kernel = RingAdjointKernel::<F, D>::new(&r[..log_d]);
    let u_rows: Vec<_> = row_weights
        .chunks_exact(D)
        .map(|row| kernel.convolve(row))
        .collect();

    let hi = &r[log_d..];
    let start = offset >> log_d;
    let Some(domain) = 1usize.checked_shl(hi.len() as u32) else {
        return Err(AkitaError::InvalidInput(
            "invalid ring adjoint point dimension".into(),
        ));
    };
    if start > domain || cols > domain - start {
        return Err(AkitaError::InvalidInput(
            "ring adjoint exceeds evaluation domain".into(),
        ));
    }
    let eq_hi = crate::sumcheck::SplitEqLe::new(hi);
    // Contract each entry with the low tensor before applying the column weight.
    let eval_column = |col: usize| {
        let dot = u_rows.iter().enumerate().fold(F::zero(), |acc, (row, u)| {
            let m = &m_rings[row * cols + col];
            acc + F::dot_product(u, m.coefficients())
        });
        dot * eq_hi.eval(start + col)
    };
    #[cfg(feature = "parallel")]
    if cols >= 32 {
        return Ok((0..cols)
            .into_par_iter()
            .with_min_len(16)
            .map(eval_column)
            .reduce(F::zero, |a, b| a + b));
    }
    Ok((0..cols).map(eval_column).fold(F::zero(), |a, b| a + b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolt_field::{Prime128Offset6A23801F as F, Zero};

    #[test]
    fn succinct_adjoint_rejects_invalid_geometry() {
        let rows = [CyclotomicRing::<F, 16>::zero()];
        let weights = [F::zero(); 16];
        let point = [F::zero(); 4];
        assert!(eval_ring_mat_transpose_mle_le(&rows, 1, 1, &weights, 0, &point).is_ok());
        assert!(eval_ring_mat_transpose_mle_le(&rows, 1, 1, &weights, 1, &point).is_err());
        assert!(eval_ring_mat_transpose_mle_le(&rows, 1, 1, &weights, 0, &point[..3]).is_err());
    }
}
