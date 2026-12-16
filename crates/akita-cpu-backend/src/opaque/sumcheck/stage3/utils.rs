use jolt_field::solinas::parallel::*;
use jolt_field::Field;

/// Pairs below which a dense left round stays on the calling thread: the last
/// rounds of the sum-check read and bind tables of a few entries.
const SEQUENTIAL_ROUND_PAIRS: usize = akita_algebra::round_grain::ROUND_TASK_MIN_ITEMS / 2;

#[cfg(test)]
pub(super) fn product_claim<E: Field>(table: &[E], left_factor: &[E], right_factor: &[E]) -> E {
    let right_len = right_factor.len();
    cfg_fold_reduce!(
        0..left_factor.len(),
        E::zero,
        |mut acc, left_idx| {
            let left_weight = left_factor[left_idx];
            let row = &table[left_idx * right_len..(left_idx + 1) * right_len];
            for (&value, &right_weight) in row.iter().zip(right_factor) {
                acc += value * left_weight * right_weight;
            }
            acc
        },
        |lhs, rhs| lhs + rhs
    )
}

#[cfg(test)]
pub(super) fn accumulate_right_round<E: Field>(
    table: &[E],
    left_factor: &[E],
    right_factor: &[E],
) -> (E, E, E) {
    let right_len = right_factor.len();
    let half = right_len / 2;
    cfg_fold_reduce!(
        0..left_factor.len(),
        || (E::zero(), E::zero(), E::zero()),
        |(mut constant, mut linear, mut quadratic), left_idx| {
            let left_weight = left_factor[left_idx];
            let row_base = left_idx * right_len;
            for pair_idx in 0..half {
                let s0 = table[row_base + 2 * pair_idx];
                let s1 = table[row_base + 2 * pair_idx + 1];
                let f0 = left_weight * right_factor[2 * pair_idx];
                let f1 = left_weight * right_factor[2 * pair_idx + 1];
                let ds = s1 - s0;
                let df = f1 - f0;
                constant += s0 * f0;
                linear += s0 * df + ds * f0;
                quadratic += ds * df;
            }
            (constant, linear, quadratic)
        },
        |lhs, rhs| (lhs.0 + rhs.0, lhs.1 + rhs.1, lhs.2 + rhs.2)
    )
}

/// Left-round polynomial of `value(i) * left_factor[i] * right_weight`;
/// `value` reads the dense table, or a table not yet materialized.
pub(in crate::opaque::sumcheck) fn accumulate_left_round<E: Field>(
    value: impl Fn(usize) -> E + Sync + Send,
    left_factor: &[E],
    right_weight: E,
) -> (E, E, E) {
    let half = left_factor.len() / 2;
    let add_pair = |(mut constant, mut linear, mut quadratic): (E, E, E), pair_idx: usize| {
        let s0 = value(2 * pair_idx);
        let s1 = value(2 * pair_idx + 1);
        let f0 = left_factor[2 * pair_idx] * right_weight;
        let f1 = left_factor[2 * pair_idx + 1] * right_weight;
        let ds = s1 - s0;
        let df = f1 - f0;
        constant += s0 * f0;
        linear += s0 * df + ds * f0;
        quadratic += ds * df;
        (constant, linear, quadratic)
    };
    if half < SEQUENTIAL_ROUND_PAIRS {
        (0..half).fold((E::zero(), E::zero(), E::zero()), add_pair)
    } else {
        cfg_fold_reduce!(
            0..half,
            || (E::zero(), E::zero(), E::zero()),
            add_pair,
            |lhs, rhs| (lhs.0 + rhs.0, lhs.1 + rhs.1, lhs.2 + rhs.2)
        )
    }
}

pub(super) fn fold_pair<E: Field>(left: E, right: E, challenge: E) -> E {
    left + challenge * (right - left)
}

pub(in crate::opaque::sumcheck) fn fold_factor_in_place<E: Field>(
    factor: &mut Vec<E>,
    challenge: E,
) {
    let half = factor.len() / 2;
    let fold = |idx: usize| fold_pair(factor[2 * idx], factor[2 * idx + 1], challenge);
    *factor = if half < SEQUENTIAL_ROUND_PAIRS {
        (0..half).map(fold).collect()
    } else {
        cfg_into_iter!(0..half).map(fold).collect()
    };
}

#[cfg(test)]
pub(super) fn fold_right_round<E: Field>(
    table: &mut Vec<E>,
    right_factor: &mut Vec<E>,
    challenge: E,
) {
    let right_len = right_factor.len();
    let half = right_len / 2;
    let left_len = table.len() / right_len;
    let mut folded = vec![E::zero(); left_len * half];
    cfg_chunks_mut!(&mut folded, half)
        .enumerate()
        .for_each(|(left_idx, row)| {
            let row_base = left_idx * right_len;
            for (pair_idx, slot) in row.iter_mut().enumerate() {
                *slot = fold_pair(
                    table[row_base + 2 * pair_idx],
                    table[row_base + 2 * pair_idx + 1],
                    challenge,
                );
            }
        });
    fold_factor_in_place(right_factor, challenge);
    *table = folded;
}

#[cfg(test)]
pub(super) fn fold_left_round<E: Field>(
    table: &mut Vec<E>,
    left_factor: &mut Vec<E>,
    challenge: E,
) {
    let half = left_factor.len() / 2;
    let folded_table = cfg_into_iter!(0..half)
        .map(|idx| fold_pair(table[2 * idx], table[2 * idx + 1], challenge))
        .collect();
    fold_factor_in_place(left_factor, challenge);
    *table = folded_table;
}

/// Bind the lowest variable of the `len`-entry table `value` to `challenge`.
pub(in crate::opaque::sumcheck) fn fold_dense_left_round<E: Field>(
    len: usize,
    value: impl Fn(usize) -> E + Sync + Send,
    challenge: E,
) -> Vec<E> {
    let half = len / 2;
    let fold = |idx: usize| fold_pair(value(2 * idx), value(2 * idx + 1), challenge);
    if half < SEQUENTIAL_ROUND_PAIRS {
        (0..half).map(fold).collect()
    } else {
        cfg_into_iter!(0..half).map(fold).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolt_field::{Prime128Offset275 as F, Ring, Zero};

    #[test]
    fn left_round_helpers_agree_around_the_sequential_threshold() {
        let challenge = F::from_u64(29);
        let right_weight = F::from_u64(31);
        for pairs in [
            SEQUENTIAL_ROUND_PAIRS - 1,
            SEQUENTIAL_ROUND_PAIRS,
            2 * SEQUENTIAL_ROUND_PAIRS,
        ] {
            let table = (0..2 * pairs)
                .map(|index| F::from_u64((index * 17 + 5) as u64))
                .collect::<Vec<_>>();
            let mut factor = (0..2 * pairs)
                .map(|index| F::from_u64((index * index + 3) as u64))
                .collect::<Vec<_>>();

            let mut expected = (F::zero(), F::zero(), F::zero());
            for pair in 0..pairs {
                let (s0, s1) = (table[2 * pair], table[2 * pair + 1]);
                let f0 = factor[2 * pair] * right_weight;
                let f1 = factor[2 * pair + 1] * right_weight;
                expected.0 += s0 * f0;
                expected.1 += s0 * (f1 - f0) + (s1 - s0) * f0;
                expected.2 += (s1 - s0) * (f1 - f0);
            }
            assert_eq!(
                accumulate_left_round(|index| table[index], &factor, right_weight),
                expected
            );

            let fold = |values: &[F]| {
                values
                    .chunks_exact(2)
                    .map(|pair| fold_pair(pair[0], pair[1], challenge))
                    .collect::<Vec<_>>()
            };
            assert_eq!(
                fold_dense_left_round(table.len(), |index| table[index], challenge),
                fold(&table)
            );
            let folded_factor = fold(&factor);
            fold_factor_in_place(&mut factor, challenge);
            assert_eq!(factor, folded_factor);
        }
    }
}
