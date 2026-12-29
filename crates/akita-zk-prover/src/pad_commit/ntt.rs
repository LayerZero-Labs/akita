use super::*;
use akita_types::zk::Secret;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Signed coordinates that the prover's constant-time NTT matrix products
/// accept: `i8` digits and `i32` masks and responses.
pub trait CrtNttCoordinates: Sync + Sized {
    /// Bound on the absolute value of a coordinate.
    const ABS_BOUND: u64;
    /// Load one ring of coordinates into CRT-NTT form.
    fn assign<const D: usize, const N: usize>(
        input: &[Self; D],
        output: &mut CyclotomicCrtNtt<i32, N, D>,
        params: &CrtNttParamSet<i32, N, D>,
    );
}

impl CrtNttCoordinates for i8 {
    const ABS_BOUND: u64 = 1 << 7;
    fn assign<const D: usize, const N: usize>(
        input: &[Self; D],
        output: &mut CyclotomicCrtNtt<i32, N, D>,
        params: &CrtNttParamSet<i32, N, D>,
    ) {
        output.assign_i8_with_params(input, params);
    }
}

impl CrtNttCoordinates for i32 {
    const ABS_BOUND: u64 = 1 << 31;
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

    if rows.checked_mul(cols) != Some(matrix.len()) {
        return Err(AkitaError::InvalidSetup(
            "invalid prepared matrix dimensions".into(),
        ));
    }
    if !params.crt_capacity().supports::<F, D>(cols, T::ABS_BOUND) {
        return Err(AkitaError::InvalidSetup(
            "CRT profile cannot reconstruct a full signed matrix product".into(),
        ));
    }

    let accumulate = |start_col: usize, input: &[T]| {
        let mut accs = Secret::new(
            vec![CyclotomicCrtNtt::<i32, N, D>::zero(); rows].into_boxed_slice(),
            true,
        );
        let mut col_ntt = Secret::new(CyclotomicCrtNtt::<i32, N, D>::zero(), true);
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
        accs
    };

    // Only dispatch secret work from the DIT-enabled secret pool. Shard bounds
    // depend on public matrix dimensions and the worker count.
    #[cfg(feature = "parallel")]
    let accs = if akita_constant_time::in_secret_pool() {
        let cols_per_shard = cols.div_ceil(rayon::current_num_threads()).max(16);
        if cols > cols_per_shard {
            coords
                .par_chunks(cols_per_shard * D)
                .enumerate()
                .map(|(shard, input)| accumulate(shard * cols_per_shard, input))
                .reduce_with(|mut lhs, rhs| {
                    for (dst, src) in lhs.iter_mut().zip(rhs.iter()) {
                        dst.add_assign_reduced(src, params);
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
    let accs = accumulate(0, coords);

    let mut out = Vec::with_capacity(rows * D);
    for acc in accs.iter() {
        let mut ring = acc.to_ring_ct::<F>(params);
        out.extend_from_slice(ring.coefficients());
        crate::secret::wipe_fields(ring.coefficients_mut());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use akita_algebra::{tables::q128_primes, CyclotomicRing};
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
        let prepared = PreparedMatrix::new(
            &[matrix],
            core::array::from_fn::<_, 4, _>(|i| q128_primes()[i]),
        );
        let actual: Vec<F> =
            apply_ring_matrix(&prepared.rings, 1, 1, &prepared.params, &coords).unwrap();
        assert_eq!(actual.as_slice(), expected.coefficients());
    }
}
