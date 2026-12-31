//! Multilinear polynomial evaluation utilities.

#[cfg(feature = "parallel")]
use super::eq_poly::EqPolynomial;
use crate::pair_fold::PairFold;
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
pub fn fold_evals_in_place<E: Fold + 'static>(evals: &mut Vec<E>, r: E) {
    fold_evals_with_spare(evals, &mut Vec::new(), r);
}

/// [`fold_evals_in_place`] for a table that is folded round after round.
///
/// A large table folds into the allocation of `spare`, and `spare` takes the
/// table's previous allocation. A caller that passes the same `spare` every
/// round therefore folds between two allocations: only the first large fold
/// writes memory that the table did not already own. `spare` is left empty.
/// Once the table folds on the caller, [`release_fold_spare`] returns the
/// memory that the two allocations no longer need.
///
/// # Panics
///
/// Panics if the evaluation prefix is empty.
#[tracing::instrument(skip_all, name = "fold_evals_in_place")]
pub fn fold_evals_with_spare<E: Fold + 'static>(evals: &mut Vec<E>, spare: &mut Vec<E>, r: E) {
    assert!(!evals.is_empty(), "evaluation prefix must be nonempty");
    let next_len = evals.len().div_ceil(2);
    let pairs = evals.len() / 2;
    let fold = PairFold::new(r);
    // An odd table's last output folds its final entry with the padding.
    let last = (evals.len() % 2 == 1).then(|| fold.fold(evals[2 * pairs], E::zero()));

    // A parallel in-place loop races because output `i` can clobber an input
    // needed by an earlier output. Large tables therefore use one parallel
    // pass into a separate destination; small and late-round prefixes stay
    // serial and allocation-free to avoid Rayon and allocation overhead. A
    // pool task folds at least `ROUND_TASK_MIN_ITEMS` outputs, so a table
    // just above the threshold is cut into a few tasks, not one per thread.
    #[cfg(feature = "parallel")]
    {
        const PAR_FOLD_THRESHOLD: usize = 1 << 12;
        if next_len >= PAR_FOLD_THRESHOLD {
            let source: &[E] = evals;
            spare.clear();
            spare.reserve(next_len);
            spare.spare_capacity_mut()[..next_len]
                .par_chunks_mut(crate::round_grain::ROUND_TASK_MIN_ITEMS)
                .enumerate()
                .for_each(|(task, out)| {
                    for slot in out.iter_mut() {
                        slot.write(E::zero());
                    }
                    // SAFETY: every slot of `out` was written above.
                    let out = unsafe { &mut *(core::ptr::from_mut(out) as *mut [E]) };
                    let start = task * crate::round_grain::ROUND_TASK_MIN_ITEMS;
                    let full = out.len().min(pairs - start);
                    fold.fold_pairs(&source[2 * start..], &mut out[..full]);
                    if let (Some(slot), Some(last)) = (out.get_mut(full), last) {
                        *slot = last;
                    }
                });
            // SAFETY: the tasks above wrote all `next_len` outputs.
            unsafe { spare.set_len(next_len) };
            std::mem::swap(evals, spare);
            spare.clear();
            return;
        }
    }

    // In place in blocks: block outputs `start..start + n` overwrite cells
    // that no later block reads.
    let mut block = [E::zero(); FOLD_BLOCK];
    for start in (0..pairs).step_by(FOLD_BLOCK) {
        let block = &mut block[..FOLD_BLOCK.min(pairs - start)];
        fold.fold_pairs(&evals[2 * start..], block);
        evals[start..start + block.len()].copy_from_slice(block);
    }
    if let Some(last) = last {
        evals[pairs] = last;
    }
    evals.truncate(next_len);
    release_fold_spare(evals, spare);
}

/// Outputs per block of an in-place fold.
const FOLD_BLOCK: usize = 64;

/// Release the spare of a table that no longer folds on the pool, and the
/// table's unused capacity with it. A table that never had a spare is left
/// as it is.
pub fn release_fold_spare<E>(evals: &mut Vec<E>, spare: &mut Vec<E>) {
    if spare.capacity() != 0 {
        *spare = Vec::new();
        evals.shrink_to_fit();
    }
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
    use super::{fold_evals_in_place, fold_evals_with_spare};
    use crate::Field;
    use jolt_field::{Prime64Offset59, Ring, Zero};

    type F = Prime64Offset59;

    fn folded_into_a_new_table<E: Field>(evals: &[E], challenge: E) -> Vec<E> {
        (0..evals.len().div_ceil(2))
            .map(|target| {
                let left = evals[2 * target];
                let right = evals.get(2 * target + 1).copied().unwrap_or_else(E::zero);
                left + challenge * (right - left)
            })
            .collect()
    }

    /// The Fp128 kernel of [`crate::PairFold`], in place and pooled, on
    /// even and odd tables whose pair counts are not whole vector blocks.
    #[test]
    fn fp128_fold_matches_a_new_table_in_place_and_pooled() {
        type G = jolt_field::Prime128Offset6A23801F;
        let challenge = G::from_u128(0x1234_5678_9abc_def0_0fed_cba9_8765_4321);
        for len in [1, 2, 3, 17, 130, 8191, 8192, 8193, 16385, 24577] {
            let original = (0..len)
                .map(|index| {
                    G::from_u128((index as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15_f39c) | 1)
                })
                .collect::<Vec<_>>();
            let expected = folded_into_a_new_table(&original, challenge);
            let mut actual = original;

            fold_evals_with_spare(&mut actual, &mut Vec::new(), challenge);

            assert_eq!(actual, expected, "length {len}");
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

    #[test]
    fn fold_with_spare_matches_a_new_table_at_the_pooled_threshold() {
        let challenge = F::from_u64(0x9e37_79b9);
        for len in [1, 2, 3, 8189, 8190, 8191, 8192, 8193, 8194, 16385, 24577] {
            let original = (0..len)
                .map(|index| F::from_u64(index as u64 * 0x1f3d + 7))
                .collect::<Vec<_>>();
            let expected = folded_into_a_new_table(&original, challenge);
            // A spare with stale entries and one without capacity.
            for mut spare in [vec![F::from_u64(5); 3 * len], Vec::new()] {
                let mut actual = original.clone();

                fold_evals_with_spare(&mut actual, &mut spare, challenge);

                assert_eq!(actual, expected, "length {len}");
                assert!(spare.is_empty(), "length {len}");
            }
        }
    }

    #[test]
    fn pooled_fold_matches_a_new_table_around_whole_tasks() {
        use crate::round_grain::ROUND_TASK_MIN_ITEMS as TASK;
        let challenge = F::from_u64(0x51ed_270b);
        // Folded lengths of one task and a remainder, of whole tasks, and of
        // an odd source, from the pooled threshold up to sixteen tasks.
        for next_len in [
            4 * TASK,
            4 * TASK + 1,
            5 * TASK - 1,
            8 * TASK,
            16 * TASK + 3,
        ] {
            for len in [2 * next_len - 1, 2 * next_len] {
                let original = (0..len)
                    .map(|index| F::from_u64(index as u64 * 0x2f1b + 9))
                    .collect::<Vec<_>>();
                let expected = folded_into_a_new_table(&original, challenge);
                let mut actual = original;

                fold_evals_in_place(&mut actual, challenge);

                assert_eq!(actual, expected, "length {len}");
            }
        }
    }

    #[test]
    fn repeated_folds_with_one_spare_match_new_tables_down_to_one_entry() {
        for len in [(1 << 15) + 5, 1 << 16, 3 << 13] {
            let mut reference = (0..len)
                .map(|index| F::from_u64(index as u64 * 3 + 1))
                .collect::<Vec<_>>();
            let mut actual = reference.clone();
            let mut spare = Vec::new();
            let mut round = 0;
            while reference.len() > 1 {
                let challenge = F::from_u64(101 + round);
                reference = folded_into_a_new_table(&reference, challenge);

                fold_evals_with_spare(&mut actual, &mut spare, challenge);

                assert_eq!(actual, reference, "length {len}, round {round}");
                round += 1;
            }
            assert_eq!(spare.capacity(), 0, "length {len}");
        }
    }
}
