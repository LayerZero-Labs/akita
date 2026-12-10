use super::*;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Compute the public coefficient adjoint as
/// `sigma_{-1}(M^T * sigma_{-1}(w))` with the batched CRT transpose.
pub fn eval_ring_mat_transpose_ntt<F: Field + CanonicalEncoding, const D: usize, const N: usize>(
    m_ntt: &[CyclotomicCrtNtt<i32, N, D>],
    rows: usize,
    cols: usize,
    crt_params: &CrtNttParamSet<i32, N, D>,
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
pub struct RingAdjointKernel<F, const D: usize>(Vec<F>);

impl<F: Field, const D: usize> RingAdjointKernel<F, D> {
    pub fn new(low_point: &[F]) -> Self {
        Self(low_point.to_vec())
    }

    pub fn convolve(&self, row: &[F]) -> [F; D] {
        let mut current = core::array::from_fn(|i| row[i]);
        let mut next = [F::zero(); D];
        // The conjugated equality tensor factors as
        // Π_b (1 - r_b + r_b X^(-2^b)) in F[X]/(X^D + 1).
        for (bit, &r) in self.0.iter().enumerate() {
            let shift = 1 << bit;
            let (plain, wrapped) = next.split_at_mut(D - shift);
            for ((out, &src), &rotated) in plain.iter_mut().zip(&current).zip(&current[shift..]) {
                *out = r.mul_add(rotated - src, src);
            }
            for ((out, &src), &rotated) in wrapped
                .iter_mut()
                .zip(&current[D - shift..])
                .zip(&current[..shift])
            {
                *out = r.mul_add(-rotated - src, src);
            }
            core::mem::swap(&mut current, &mut next);
        }
        current
    }
}

/// Coefficient-domain adjoint for public inputs, including verifier fallback.
pub fn eval_ring_mat_transpose<F: Field, E: MatrixWeight<F>, const D: usize>(
    rings: &[CyclotomicRing<F, D>],
    cols: usize,
    row_weights: &[E],
) -> Vec<E> {
    let weights: Vec<_> = row_weights
        .chunks_exact(D)
        .map(CyclotomicRing::from_slice)
        .collect();
    (0..cols)
        .flat_map(|col| {
            let sum = rings.chunks_exact(cols).zip(&weights).fold(
                CyclotomicRing::zero(),
                |acc, (row, &weight)| {
                    acc + CyclotomicRing::from_coefficients(row[col].coefficients().map(E::embed))
                        .sigma_m1()
                        * weight
                },
            );
            *sum.coefficients()
        })
        .collect()
}

/// Dot product of claim-field weights with base-field matrix coefficients.
pub trait MatrixWeight<F: Field>: Field {
    fn embed(value: F) -> Self;
    fn dot_base(weights: &[Self], coefficients: &[F]) -> Self;

    fn sum_weighted(products: impl Iterator<Item = (Self, Self)>) -> Self {
        products.fold(Self::zero(), |sum, (left, right)| left.mul_add(right, sum))
    }
}

impl<F: Field> MatrixWeight<F> for F {
    fn embed(value: F) -> Self {
        value
    }
    fn dot_base(weights: &[Self], coefficients: &[F]) -> Self {
        Self::dot_product(weights, coefficients)
    }
}

impl MatrixWeight<jolt_field::Prime64Offset59> for jolt_field::Ext2<jolt_field::Prime64Offset59> {
    fn embed(value: jolt_field::Prime64Offset59) -> Self {
        jolt_field::ExtField::lift_base(value)
    }
    #[inline]
    fn dot_base(weights: &[Self], coefficients: &[jolt_field::Prime64Offset59]) -> Self {
        use jolt_field::{ExtField, Prime64Offset59 as Base, Unreduced, Zero};

        let mut c0 = <Base as Unreduced>::Product::zero();
        let mut c1 = <Base as Unreduced>::Product::zero();
        for (&weight, &base) in weights.iter().zip(coefficients) {
            c0 += weight.base_coefficient(0).mul_unreduced(base);
            c1 += weight.base_coefficient(1).mul_unreduced(base);
        }
        let reduced = [Base::reduce_product(c0), Base::reduce_product(c1)];
        Self::from_base_fn(|i| reduced[i])
    }

    #[inline]
    fn sum_weighted(products: impl Iterator<Item = (Self, Self)>) -> Self {
        use jolt_field::{Unreduced, Zero};

        let sum = products.fold(<Self as Unreduced>::Product::zero(), |mut sum, (a, b)| {
            sum += a.mul_unreduced(b);
            sum
        });
        Self::reduce_product(sum)
    }
}

/// Succinctly evaluate the MLE at `r` of `M^T w` placed at a `D`-aligned `offset`
/// (`offset % D == 0`) with only `rows` ring multiplications and `O(cols)` memory.
///
/// Exact identity: for `e_lo = eq_table_le(&r[..log_d])` and `u_r = w_r * sigma_{-1}(e_lo)`,
/// `<sigma_{-1}(M_{r,c}) * w_r, e_lo> == <u_r, M_{r,c}>`.
pub fn eval_ring_mat_transpose_mle_le<F: Field, E: MatrixWeight<F>, const D: usize>(
    m_rings: &[CyclotomicRing<F, D>],
    rows: usize,
    cols: usize,
    row_weights: &[E],
    offset: usize,
    r: &[E],
) -> Result<E, AkitaError> {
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

    let kernel = RingAdjointKernel::<E, D>::new(&r[..log_d]);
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
        let dot = u_rows.iter().enumerate().fold(E::zero(), |acc, (row, u)| {
            let m = &m_rings[row * cols + col];
            acc + E::dot_base(u, m.coefficients())
        });
        dot * eq_hi.eval(start + col)
    };
    #[cfg(feature = "parallel")]
    if cols >= 32 {
        return Ok((0..cols)
            .into_par_iter()
            .with_min_len(16)
            .map(eval_column)
            .reduce(E::zero, |a, b| a + b));
    }
    Ok((0..cols).map(eval_column).fold(E::zero(), |a, b| a + b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolt_field::{Prime128Offset6A23801F as F, Ring, Zero};

    #[test]
    fn factored_adjoint_matches_schoolbook_convolution() {
        fn check<const D: usize>() {
            let point: Vec<_> = (0..D.trailing_zeros())
                .map(|i| F::from_u64(11 + u64::from(i) * 7))
                .collect();
            let row: [F; D] = core::array::from_fn(|i| F::from_u64((i * i + 1) as u64));
            let eq = crate::sumcheck::eq_table_le(&point);
            let mut schoolbook = [F::zero(); D];
            for (i, &value) in row.iter().enumerate() {
                for (j, &weight) in eq.iter().enumerate() {
                    let term = value * weight;
                    if i >= j {
                        schoolbook[i - j] += term;
                    } else {
                        schoolbook[D + i - j] -= term;
                    }
                }
            }
            assert_eq!(
                RingAdjointKernel::<_, D>::new(&point).convolve(&row),
                schoolbook
            );
        }

        check::<16>();
        check::<32>();
        check::<64>();
        check::<128>();
        check::<256>();
        check::<512>();
    }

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
