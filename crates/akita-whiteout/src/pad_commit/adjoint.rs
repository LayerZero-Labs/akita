use super::*;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Compute the public coefficient adjoint as
/// `sigma_{-1}(M^T * sigma_{-1}(w))` with the batched CRT transpose.
#[cfg(feature = "prover")]
pub(crate) fn eval_ring_mat_transpose_ntt<F: Field + CanonicalEncoding, const D: usize>(
    m_ntt: &[CyclotomicCrtNtt<i32, Q128_NUM_PRIMES, D>],
    rows: usize,
    cols: usize,
    crt_params: &CrtNttParamSet<i32, Q128_NUM_PRIMES, D>,
    row_weights: &[F],
) -> Result<Vec<F>, AkitaError> {
    if cols == 0 {
        return Ok(Vec::new());
    }
    if rows.checked_mul(cols) != Some(m_ntt.len()) || rows.checked_mul(D) != Some(row_weights.len())
    {
        return Err(AkitaError::InvalidSetup(
            "invalid prepared ring adjoint dimensions".into(),
        ));
    }
    let matrix: Vec<_> = m_ntt.chunks_exact(cols).collect();
    let weights: Vec<_> = row_weights
        .chunks_exact(D)
        .map(|row| CyclotomicRing::from_slice(row).sigma_m1())
        .collect();
    let out = CyclotomicCrtNtt::mat_vec_transposed(&matrix, &weights, crt_params)?;
    Ok(out
        .into_iter()
        .flat_map(|ring| *ring.sigma_m1().coefficients())
        .collect())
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
