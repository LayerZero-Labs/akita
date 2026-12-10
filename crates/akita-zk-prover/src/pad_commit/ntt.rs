use super::*;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

pub(crate) trait CrtNttCoordinates: Sync + Sized {
    const BYTES: usize;
    fn signed_byte(&self, plane: usize) -> i32;
    fn assign<const D: usize, const N: usize>(
        input: &[Self; D],
        output: &mut CyclotomicCrtNtt<i32, N, D>,
        params: &CrtNttParamSet<i32, N, D>,
    );
}

impl CrtNttCoordinates for i8 {
    const BYTES: usize = 1;
    fn signed_byte(&self, _: usize) -> i32 {
        i32::from(*self)
    }
    fn assign<const D: usize, const N: usize>(
        input: &[Self; D],
        output: &mut CyclotomicCrtNtt<i32, N, D>,
        params: &CrtNttParamSet<i32, N, D>,
    ) {
        output.assign_i8_with_params(input, params);
    }
}

impl CrtNttCoordinates for i32 {
    const BYTES: usize = 4;
    fn signed_byte(&self, plane: usize) -> i32 {
        let byte = self.to_le_bytes()[plane];
        if plane == 3 {
            i32::from(byte as i8)
        } else {
            i32::from(byte)
        }
    }
    fn assign<const D: usize, const N: usize>(
        input: &[Self; D],
        output: &mut CyclotomicCrtNtt<i32, N, D>,
        params: &CrtNttParamSet<i32, N, D>,
    ) {
        output.assign_centered_i32_ct(input, params);
    }
}

/// Multiply a row-major ring matrix by signed coordinates using constant-time
/// NTT transforms and centered reconstruction.
pub(crate) fn apply_ring_matrix<
    F: Field + CanonicalEncoding,
    T: CrtNttCoordinates,
    const D: usize,
    const N: usize,
>(
    matrix: &[CyclotomicCrtNtt<i32, N, D>],
    rows: usize,
    cols: usize,
    params: &CrtNttParamSet<i32, N, D>,
    coords: &[T],
) -> Result<Vec<F>, AkitaError> {
    let expected = cols * D;
    if coords.len() != expected {
        return Err(AkitaError::InvalidSize {
            expected,
            actual: coords.len(),
        });
    }

    if N == 3 {
        // The Q64 CRT product exceeds 2^89. Each partial convolution sums at
        // most 2^16 products of a 64-bit coefficient and an 8-bit digit,
        // strictly below half the CRT product. Reduce to F before combining.
        // These internal byte planes do not change the response or its opening.
        let mut out = vec![F::zero(); rows * D];
        let chunk_cols = (1usize << 16) / D;
        let mut transformed = CyclotomicCrtNtt::<i32, N, D>::zero();
        for plane in 0..T::BYTES {
            let weight = F::from_u64(1u64 << (8 * plane));
            for (block, chunk) in coords.chunks(chunk_cols * D).enumerate() {
                let mut sums = vec![CyclotomicCrtNtt::<i32, N, D>::zero(); rows];
                for (column, ring) in chunk.chunks_exact(D).enumerate() {
                    let mut bytes: [i32; D] = core::array::from_fn(|j| ring[j].signed_byte(plane));
                    transformed.assign_centered_i32_ct(&bytes, params);
                    zeroize::Zeroize::zeroize(&mut bytes[..]);
                    for (row, sum) in sums.iter_mut().enumerate() {
                        sum.add_assign_pointwise_mul(
                            &matrix[row * cols + block * chunk_cols + column],
                            &transformed,
                            params,
                        );
                    }
                }
                for (dest, sum) in out.chunks_exact_mut(D).zip(&mut sums) {
                    let mut ring = sum.to_ring_ct::<F>(params);
                    for (value, &partial) in dest.iter_mut().zip(ring.coefficients()) {
                        *value += partial * weight;
                    }
                    crate::secret::wipe_fields(ring.coefficients_mut());
                    sum.wipe();
                }
            }
        }
        transformed.wipe();
        return Ok(out);
    }

    let accumulate = |start_col: usize, input: &[T]| {
        let mut accs = vec![CyclotomicCrtNtt::<i32, N, D>::zero(); rows];
        let mut col_ntt = CyclotomicCrtNtt::<i32, N, D>::zero();
        for (col, chunk) in (start_col..).zip(input.chunks_exact(D)) {
            T::assign(
                chunk.try_into().expect("exact ring width"),
                &mut col_ntt,
                params,
            );
            for (row, acc) in accs.iter_mut().enumerate() {
                acc.add_assign_pointwise_mul(&matrix[row * cols + col], &col_ntt, params);
            }
        }
        col_ntt.wipe();
        accs
    };

    // Only dispatch secret work from the DIT-enabled secret pool. Shard bounds
    // depend on public matrix dimensions and the worker count.
    #[cfg(feature = "parallel")]
    let mut accs = if akita_constant_time::in_secret_pool() {
        let cols_per_shard = cols.div_ceil(rayon::current_num_threads()).max(16);
        if cols > cols_per_shard {
            coords
                .par_chunks(cols_per_shard * D)
                .enumerate()
                .map(|(shard, input)| accumulate(shard * cols_per_shard, input))
                .reduce_with(|mut lhs, mut rhs| {
                    for (dst, src) in lhs.iter_mut().zip(&mut rhs) {
                        dst.add_assign_reduced(src, params);
                        src.wipe();
                    }
                    lhs
                })
                .unwrap_or_else(|| accumulate(0, coords))
        } else {
            accumulate(0, coords)
        }
    } else {
        accumulate(0, coords)
    };
    #[cfg(not(feature = "parallel"))]
    let mut accs = accumulate(0, coords);

    let mut out = Vec::with_capacity(rows * D);
    for acc in &mut accs {
        let ring = acc.to_ring_ct::<F>(params);
        out.extend_from_slice(ring.coefficients());
        acc.wipe();
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use akita_algebra::{tables::Q64_PRIMES, CyclotomicRing};
    use jolt_field::{Prime64Offset59 as F, Ring};

    #[test]
    fn q64_full_width_signed_response_matches_ring_product() {
        let matrix = CyclotomicRing::<F, 64>::from_coefficients(core::array::from_fn(|i| {
            F::from_u64((1u64 << 62) + i as u64)
        }));
        let coords: [i32; 64] =
            core::array::from_fn(|i| if i % 3 == 0 { i32::MIN } else { i32::MAX });
        let expected =
            matrix * CyclotomicRing::from_coefficients(coords.map(|x| F::from_i64(i64::from(x))));
        let prepared = PreparedMatrix::new(&[matrix], Q64_PRIMES);
        let actual: Vec<F> =
            apply_ring_matrix(&prepared.rings, 1, 1, &prepared.params, &coords).unwrap();
        assert_eq!(actual.as_slice(), expected.coefficients());
    }
}
