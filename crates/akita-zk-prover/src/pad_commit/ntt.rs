use super::*;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

pub(crate) trait CrtNttCoordinates: Sync + Sized {
    fn assign<const D: usize>(
        input: &[Self; D],
        output: &mut CyclotomicCrtNtt<i32, Q128_NUM_PRIMES, D>,
        params: &CrtNttParamSet<i32, Q128_NUM_PRIMES, D>,
    );
}

impl CrtNttCoordinates for i8 {
    fn assign<const D: usize>(
        input: &[Self; D],
        output: &mut CyclotomicCrtNtt<i32, Q128_NUM_PRIMES, D>,
        params: &CrtNttParamSet<i32, Q128_NUM_PRIMES, D>,
    ) {
        output.assign_i8_with_params(input, params);
    }
}

impl CrtNttCoordinates for i32 {
    fn assign<const D: usize>(
        input: &[Self; D],
        output: &mut CyclotomicCrtNtt<i32, Q128_NUM_PRIMES, D>,
        params: &CrtNttParamSet<i32, Q128_NUM_PRIMES, D>,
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
>(
    matrix: &[CyclotomicCrtNtt<i32, Q128_NUM_PRIMES, D>],
    rows: usize,
    cols: usize,
    params: &CrtNttParamSet<i32, Q128_NUM_PRIMES, D>,
    coords: &[T],
) -> Result<Vec<F>, AkitaError> {
    let expected = cols * D;
    if coords.len() != expected {
        return Err(AkitaError::InvalidSize {
            expected,
            actual: coords.len(),
        });
    }

    let accumulate = |start_col: usize, input: &[T]| {
        let mut accs = vec![CyclotomicCrtNtt::<i32, Q128_NUM_PRIMES, D>::zero(); rows];
        let mut col_ntt = CyclotomicCrtNtt::<i32, Q128_NUM_PRIMES, D>::zero();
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
