use super::*;
use akita_error::checked::{exact_div, product};
use core::ops::Range;
use jolt_field::ExtField;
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
    if D == 0
        || rows.checked_mul(cols) != Some(m_ntt.len())
        || rows.checked_mul(D) != Some(row_weights.len())
    {
        return Err(AkitaError::InvalidSetup(
            "invalid prepared ring adjoint dimensions".into(),
        ));
    }
    let matrix: Vec<_> = m_ntt.chunks_exact(cols).collect();
    let out = transpose_ntt_rings(&matrix, crt_params, row_weights, |&value| value)?;
    Ok(out
        .into_iter()
        .flat_map(|ring| *ring.sigma_m1().coefficients())
        .collect())
}

fn transpose_ntt_rings<F: Field + CanonicalEncoding, W, const D: usize, const N: usize>(
    matrix: &[&[CyclotomicCrtNtt<i32, N, D>]],
    params: &CrtNttParamSet<i32, N, D>,
    row_weights: &[W],
    coefficient: impl Fn(&W) -> F,
) -> Result<Vec<CyclotomicRing<F, D>>, AkitaError> {
    let weights: Vec<_> = row_weights
        .chunks_exact(D)
        .map(|row| {
            CyclotomicRing::from_coefficients(core::array::from_fn(|i| coefficient(&row[i])))
                .sigma_m1()
        })
        .collect();
    CyclotomicCrtNtt::mat_vec_transposed(matrix, &weights, params)
}

impl<const D: usize, const N: usize> PreparedMatrix<D, N> {
    /// Accumulate a coefficient adjoint over a row-major matrix view.
    /// Each slice uses the same matrix. The input is slice-major and the
    /// destination is column-major, with slices consecutive within a column.
    #[doc(hidden)]
    pub fn add_transpose<B: Field + CanonicalEncoding, E: ExtField<B>>(
        &self,
        matrix_range: Range<usize>,
        cols: usize,
        slices: usize,
        row_weights: &[E],
        out: &mut [E],
    ) -> Result<(), AkitaError> {
        self.add_transpose_with(
            matrix_range,
            cols,
            slices,
            E::DEGREE,
            row_weights,
            out,
            |value, k| value.base_coefficient(k),
            |planes, column| {
                if let [base] = planes {
                    CyclotomicRing::from_coefficients(base[column].coefficients().map(E::lift_base))
                } else {
                    CyclotomicRing::from_coefficients(core::array::from_fn(|i| {
                        E::from_base_fn(|k| planes[k][column].coefficients()[i])
                    }))
                }
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_transpose_with<B: Field + CanonicalEncoding, E: Field>(
        &self,
        matrix_range: Range<usize>,
        cols: usize,
        slices: usize,
        degree: usize,
        row_weights: &[E],
        out: &mut [E],
        coefficient: impl Fn(&E, usize) -> B + Sync,
        reconstruct: impl Fn(&[Vec<CyclotomicRing<B, D>>], usize) -> CyclotomicRing<E, D> + Sync,
    ) -> Result<(), AkitaError> {
        let invalid_geometry =
            || AkitaError::InvalidInput("invalid prepared ring adjoint geometry".into());
        let matrix = self.rings.get(matrix_range).ok_or_else(invalid_geometry)?;
        let rows = exact_div(matrix.len(), cols).ok_or_else(invalid_geometry)?;
        let weights_per_slice = rows.checked_mul(D).ok_or_else(invalid_geometry)?;
        let column_len = slices.checked_mul(D).ok_or_else(invalid_geometry)?;
        if column_len == 0
            || cols.checked_mul(column_len) != Some(out.len())
            || slices.checked_mul(weights_per_slice) != Some(row_weights.len())
        {
            return Err(invalid_geometry());
        }
        if rows == 0 {
            return Ok(());
        }
        let jobs = product([slices, degree])
            .filter(|&jobs| jobs != 0)
            .ok_or_else(invalid_geometry)?;
        let matrix: Vec<_> = matrix.chunks_exact(cols).collect();
        let apply = |job: usize| {
            let slice = job / degree;
            let k = job % degree;
            let weights = &row_weights[slice * weights_per_slice..][..weights_per_slice];
            transpose_ntt_rings(&matrix, &self.params, weights, |value| {
                coefficient(value, k)
            })
        };
        let single;
        let multiple;
        let images = if jobs == 1 {
            single = apply(0)?;
            core::slice::from_ref(&single)
        } else {
            #[cfg(feature = "parallel")]
            let jobs = (0..jobs).into_par_iter();
            #[cfg(not(feature = "parallel"))]
            let jobs = 0..jobs;
            multiple = jobs.map(apply).collect::<Result<Vec<_>, _>>()?;
            &multiple
        };
        let add_column = |(column, dst): (usize, &mut [E])| {
            for (planes, dst) in images.chunks_exact(degree).zip(dst.chunks_exact_mut(D)) {
                let ring = reconstruct(planes, column).sigma_m1();
                for (out, &coefficient) in dst.iter_mut().zip(ring.coefficients()) {
                    *out += coefficient;
                }
            }
        };
        #[cfg(feature = "parallel")]
        if cols >= 32 {
            out.par_chunks_exact_mut(column_len)
                .enumerate()
                .with_min_len(16)
                .for_each(add_column);
            return Ok(());
        }
        out.chunks_exact_mut(column_len)
            .enumerate()
            .for_each(add_column);
        Ok(())
    }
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
///
/// # Errors
///
/// Returns [`AkitaError::InvalidSetup`] unless `row_weights` holds whole
/// `R_D` rows and `rings` holds `cols` rings for each of them.
pub fn eval_ring_mat_transpose<F: Field, E: MatrixWeight<F>, const D: usize>(
    rings: &[CyclotomicRing<F, D>],
    cols: usize,
    row_weights: &[E],
) -> Result<Vec<E>, AkitaError> {
    if cols == 0 {
        return Ok(Vec::new());
    }
    if D == 0
        || !row_weights.len().is_multiple_of(D)
        || (row_weights.len() / D).checked_mul(cols) != Some(rings.len())
    {
        return Err(AkitaError::InvalidSetup(
            "invalid ring adjoint dimensions".into(),
        ));
    }
    let weights: Vec<_> = row_weights
        .chunks_exact(D)
        .map(CyclotomicRing::from_slice)
        .collect();
    Ok((0..cols)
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
        .collect())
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
/// Exact identity: for `e_lo = eq_evals(&r[..log_d])` and `u_r = w_r * sigma_{-1}(e_lo)`,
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
    let eq_hi = akita_algebra::tensor_eq_table(hi)?;
    // Contract each entry with the low tensor before applying the column weight.
    let eval_column = |col: usize| {
        let dot = u_rows.iter().enumerate().fold(E::zero(), |acc, (row, u)| {
            let m = &m_rings[row * cols + col];
            acc + E::dot_base(u, m.coefficients())
        });
        dot * eq_hi.evaluate_index(start + col)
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
            let eq = akita_algebra::eq_evals(&point).unwrap();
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
    fn prepared_transpose_accumulates_slices_and_extension_coordinates() {
        use jolt_field::{Ext2, Prime64Offset59 as Q64};

        fn check<B: Field + CanonicalEncoding, E: ExtField<B>, const D: usize, const N: usize>(
            cols: usize,
            slices: usize,
        ) {
            const ROWS: usize = 2;
            let rings: Vec<_> = (0..ROWS * cols)
                .map(|j| {
                    CyclotomicRing::from_coefficients(core::array::from_fn(|i| {
                        B::from_i64(((j * 593 + i * 13) % 257) as i64 - 128)
                    }))
                })
                .collect();
            let primes = q128_primes();
            let matrix = PreparedMatrix::<D, N>::new(&rings, core::array::from_fn(|i| primes[i]));
            let weights: Vec<E> = (0..slices * ROWS * D)
                .map(|i| E::from_base_fn(|k| B::from_i64((i * 79 + k * 313) as i64 - 700)))
                .collect();
            let offset = E::from_u64(63);
            let mut out = vec![offset; cols * slices * D];
            matrix
                .add_transpose::<B, E>(0..ROWS * cols, cols, slices, &weights, &mut out)
                .unwrap();

            for (slice, weights) in weights.chunks_exact(ROWS * D).enumerate() {
                let reference: Vec<_> = (0..E::DEGREE)
                    .map(|k| {
                        let base: Vec<_> = weights.iter().map(|w| w.base_coefficient(k)).collect();
                        eval_ring_mat_transpose_ntt(
                            &matrix.rings,
                            ROWS,
                            cols,
                            &matrix.params,
                            &base,
                        )
                        .unwrap()
                    })
                    .collect();
                for (column, dest) in out.chunks_exact(slices * D).enumerate() {
                    for (i, &value) in dest[slice * D..][..D].iter().enumerate() {
                        assert_eq!(
                            value,
                            offset + E::from_base_fn(|k| reference[k][column * D + i])
                        );
                    }
                }
            }
            assert!(matrix
                .add_transpose::<B, E>(0..ROWS * cols, 0, slices, &weights, &mut out)
                .is_err());
            assert!(matrix
                .add_transpose::<B, E>(0..ROWS * cols, cols, usize::MAX, &weights, &mut out)
                .is_err());
            assert!(matrix
                .add_transpose::<B, E>(0..ROWS * cols + 1, cols, slices, &weights, &mut out)
                .is_err());
        }

        check::<F, F, 128, 6>(1024, 8);
        check::<Q64, Ext2<Q64>, 64, 4>(1952, 8);
        check::<Q64, Ext2<Q64>, 64, 4>(1952 * 8, 1);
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
