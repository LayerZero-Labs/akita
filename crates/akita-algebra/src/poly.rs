//! Multilinear polynomial evaluation utilities.

#[cfg(feature = "parallel")]
use super::eq_poly::EqPolynomial;
use crate::Field;
use akita_error::AkitaError;
#[allow(unused_imports)]
use jolt_field::solinas::parallel::*;
use jolt_field::Fold;

/// Evaluate a multilinear polynomial (given by boolean-hypercube evaluations in
/// little-endian bit order) at an arbitrary point via iterated folding.
///
/// # Errors
///
/// Returns an error if the evaluation table length is not a power of two or
/// does not match `2^point.len()`.
pub fn multilinear_eval<E: Field>(evals: &[E], point: &[E]) -> Result<E, AkitaError> {
    let point_len = u32::try_from(point.len()).map_err(|_| AkitaError::InvalidSize {
        expected: usize::BITS as usize,
        actual: point.len(),
    })?;
    let expected = 1usize
        .checked_shl(point_len)
        .ok_or(AkitaError::InvalidSize {
            expected: usize::MAX,
            actual: evals.len(),
        })?;
    if !evals.len().is_power_of_two() {
        return Err(AkitaError::InvalidSize {
            expected,
            actual: evals.len(),
        });
    }
    if evals.len() != expected {
        return Err(AkitaError::InvalidSize {
            expected,
            actual: evals.len(),
        });
    }

    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        const PARALLEL_THRESHOLD: usize = 14;
        if point.len() > PARALLEL_THRESHOLD
            && evals.len() <= akita_serialization::DEFAULT_MAX_SEQUENCE_LEN
        {
            let eq_table = EqPolynomial::evals_parallel(point, None)?;
            return Ok(evals
                .par_iter()
                .zip(eq_table.par_iter())
                .fold(|| E::zero(), |acc, (e, eq)| acc + *e * *eq)
                .reduce(|| E::zero(), |a, b| a + b));
        }
    }

    Ok(multilinear_eval_ref(evals, point))
}

#[inline]
fn multilinear_eval_ref<E: Field>(evals: &[E], point: &[E]) -> E {
    match point.split_last() {
        None => {
            debug_assert_eq!(evals.len(), 1);
            evals[0]
        }
        Some((&r, rest)) => {
            let half = evals.len() / 2;
            let lo = multilinear_eval_ref(&evals[..half], rest);
            let hi = multilinear_eval_ref(&evals[half..], rest);
            lo + r * (hi - lo)
        }
    }
}

/// Fold a nonempty evaluation prefix in place by binding its first variable
/// to `r`, treating a missing final odd entry as implicit zero-padding.
///
/// # Panics
///
/// Panics if the evaluation prefix is empty. This is a prover-only helper where
/// the caller guarantees a nonempty live domain.
#[tracing::instrument(skip_all, name = "fold_evals_in_place")]
pub fn fold_evals_in_place<E: Fold>(evals: &mut Vec<E>, r: E) {
    assert!(!evals.is_empty(), "evaluation prefix must be nonempty");
    let next_len = evals.len().div_ceil(2);
    let ctx = E::precompute(r);

    // A parallel in-place loop races because output `i` can clobber an input
    // needed by an earlier output. Large tables therefore use one parallel
    // destination allocation; small and late-round prefixes stay serial and
    // allocation-free to avoid Rayon and allocation overhead. On x86-64 the
    // large tables fold in place in waves (`fold_pairs_in_place`): fresh
    // destinations cost a page fault per 4 KiB there.
    #[cfg(feature = "parallel")]
    {
        const PAR_FOLD_THRESHOLD: usize = 1 << 12;
        #[cfg(target_arch = "x86_64")]
        if next_len >= PAR_FOLD_THRESHOLD {
            fold_pairs_in_place(evals, E::zero(), |left, right| {
                E::fold_one(&ctx, left, right)
            });
            return;
        }
        if next_len >= PAR_FOLD_THRESHOLD {
            let source: &[E] = evals;
            let folded = (0..next_len)
                .into_par_iter()
                .map(|target| {
                    let source_index = 2 * target;
                    let left = source[source_index];
                    let right = source
                        .get(source_index + 1)
                        .copied()
                        .unwrap_or_else(E::zero);
                    E::fold_one(&ctx, left, right)
                })
                .collect();
            *evals = folded;
            return;
        }
    }

    for target in 0..next_len {
        let source = 2 * target;
        let left = evals[source];
        let right = evals.get(source + 1).copied().unwrap_or_else(E::zero);
        evals[target] = E::fold_one(&ctx, left, right);
    }
    evals.truncate(next_len);
}

/// Outputs per task of [`fold_pairs_in_place`].
const IN_PLACE_FOLD_CHUNK: usize = 1 << 12;

/// Set `values[i] = fold(values[2i], values[2i + 1])` for every output `i`,
/// reading a missing final odd entry as `pad`, and truncate `values` to the
/// `values.len().div_ceil(2)` outputs; in place and in parallel.
///
/// Output chunk `c` (of [`IN_PLACE_FOLD_CHUNK`] entries) overwrites inputs
/// that only chunk `c / 2` reads, and reads inputs that only chunks `2c` and
/// `2c + 1` overwrite. So chunk 0 runs first, serially in index order (each
/// output reads entries at or after its own position), and then chunks
/// `2^(l-1)..2^l` run in parallel for `l = 1, 2, ...`: a wave writes only
/// below `2^l` chunk widths, which the earlier waves have read, and reads
/// only at or above it, which no task has written yet. No destination is
/// allocated, and every output is the same value as in a separate table.
/// Without the `parallel` feature the outputs run serially in index order.
pub fn fold_pairs_in_place<E: Copy + Send + Sync>(
    values: &mut Vec<E>,
    pad: E,
    fold: impl Fn(E, E) -> E + Sync,
) {
    let len = values.len();
    let outputs = len.div_ceil(2);
    let pair = |input: &[E], index: usize| {
        fold(input[index], input.get(index + 1).copied().unwrap_or(pad))
    };
    let first = IN_PLACE_FOLD_CHUNK.min(outputs);
    for output in 0..first {
        values[output] = pair(values, 2 * output);
    }
    #[cfg(not(feature = "parallel"))]
    for output in first..outputs {
        values[output] = pair(values, 2 * output);
    }
    #[cfg(feature = "parallel")]
    {
        let mut start = first;
        while start < outputs {
            // This wave writes outputs `start..end` and reads from `2 start`.
            let end = (2 * start).min(outputs);
            let (head, input) = values.split_at_mut(2 * start);
            head[start..end]
                .par_chunks_mut(IN_PLACE_FOLD_CHUNK)
                .enumerate()
                .for_each(|(chunk, out)| {
                    let offset = 2 * chunk * IN_PLACE_FOLD_CHUNK;
                    for (k, value) in out.iter_mut().enumerate() {
                        *value = pair(input, offset + 2 * k);
                    }
                });
            start = end;
        }
    }
    values.truncate(outputs);
}

/// Remove trailing zero coefficients from a coefficient vector, preserving
/// at least one element.
#[inline]
pub fn trim_trailing_zeros<E: Field>(coeffs: &mut Vec<E>) {
    while coeffs.len() > 1 && coeffs.last().is_some_and(|c| c.is_zero()) {
        coeffs.pop();
    }
}

#[cfg(test)]
mod fold_tests {
    use super::fold_evals_in_place;
    use jolt_field::{Prime64Offset59, Ring, Zero};

    /// The wave schedule against a separate table, at lengths around every
    /// chunk and wave boundary, odd and even, with a non-commutative fold
    /// that exposes any swapped or stale input.
    #[test]
    fn in_place_waves_match_a_separate_table() {
        use super::{fold_pairs_in_place, IN_PLACE_FOLD_CHUNK as K};
        let fold = |left: u64, right: u64| left.wrapping_mul(1_000_003) ^ right.rotate_left(17);
        let mut lengths = vec![0, 1, 2, 3, 4, 5, 2 * K - 1, 2 * K, 2 * K + 1, 4 * K + 3];
        for waves in 1..6 {
            let outputs = K << waves;
            lengths.extend([
                2 * outputs - 2,
                2 * outputs - 1,
                2 * outputs,
                2 * outputs + 1,
            ]);
            lengths.extend([2 * outputs + 2 * K + 1, 3 * outputs]);
        }
        for len in lengths {
            let original: Vec<u64> = (0..len as u64)
                .map(|x| x.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 7)
                .collect();
            let expected: Vec<u64> = original
                .chunks(2)
                .map(|pair| fold(pair[0], pair.get(1).copied().unwrap_or(u64::MAX)))
                .collect();
            let mut actual = original;
            fold_pairs_in_place(&mut actual, u64::MAX, fold);
            assert_eq!(actual, expected, "len {len}");
        }
    }

    #[test]
    fn fold_matches_independent_pair_evaluation() {
        type F = Prime64Offset59;
        let original = (0..1 << 14)
            .map(|index| F::from_u64((index as u64).wrapping_mul(17).wrapping_add(11)))
            .collect::<Vec<_>>();
        let challenge = F::from_u64(29);
        let expected = original
            .chunks_exact(2)
            .map(|pair| pair[0] + challenge * (pair[1] - pair[0]))
            .collect::<Vec<_>>();
        let mut folded = original;

        fold_evals_in_place(&mut folded, challenge);

        assert_eq!(folded, expected);
    }

    #[test]
    fn fold_zero_pads_an_odd_live_prefix() {
        type F = Prime64Offset59;
        let original = (0..(1 << 14) + 1)
            .map(|index| F::from_u64(index as u64 + 3))
            .collect::<Vec<_>>();
        let challenge = F::from_u64(13);
        let expected = (0..original.len().div_ceil(2))
            .map(|target| {
                let left = original[2 * target];
                let right = original
                    .get(2 * target + 1)
                    .copied()
                    .unwrap_or_else(F::zero);
                left + challenge * (right - left)
            })
            .collect::<Vec<_>>();
        let mut actual = original;

        fold_evals_in_place(&mut actual, challenge);

        assert_eq!(actual, expected);
    }
}
