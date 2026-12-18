use jolt_field::solinas::parallel::*;
use jolt_field::Field;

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

pub(in crate::opaque::sumcheck) fn accumulate_left_round<E: Field>(
    table: &[E],
    left_factor: &[E],
    right_weight: E,
) -> (E, E, E) {
    let half = left_factor.len() / 2;
    cfg_fold_reduce!(
        0..half,
        || (E::zero(), E::zero(), E::zero()),
        |(mut constant, mut linear, mut quadratic), pair_idx| {
            let s0 = table[2 * pair_idx];
            let s1 = table[2 * pair_idx + 1];
            let f0 = left_factor[2 * pair_idx] * right_weight;
            let f1 = left_factor[2 * pair_idx + 1] * right_weight;
            let ds = s1 - s0;
            let df = f1 - f0;
            constant += s0 * f0;
            linear += s0 * df + ds * f0;
            quadratic += ds * df;
            (constant, linear, quadratic)
        },
        |lhs, rhs| (lhs.0 + rhs.0, lhs.1 + rhs.1, lhs.2 + rhs.2)
    )
}

pub(super) fn fold_pair<E: Field>(left: E, right: E, challenge: E) -> E {
    left + challenge * (right - left)
}

pub(in crate::opaque::sumcheck) fn fold_factor_in_place<E: Field>(
    factor: &mut Vec<E>,
    challenge: E,
) {
    let half = factor.len() / 2;
    *factor = cfg_into_iter!(0..half)
        .map(|idx| fold_pair(factor[2 * idx], factor[2 * idx + 1], challenge))
        .collect();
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

pub(in crate::opaque::sumcheck) fn fold_dense_left_round<E: Field>(
    table: &mut Vec<E>,
    challenge: E,
) {
    let half = table.len() / 2;
    *table = cfg_into_iter!(0..half)
        .map(|idx| fold_pair(table[2 * idx], table[2 * idx + 1], challenge))
        .collect();
}

/// Folded pairs per task of [`fold_and_accumulate_left_round`].
const FOLD_ACCUMULATE_TASK_PAIRS: usize = 1 << 10;

/// Fold `table` and `factor` at `challenge` into `next_table` and
/// `next_factor`, and return the next round's
/// `accumulate_left_round(next_table, next_factor, E::one())` in the same pass
/// when the folded tables still hold a pair.
pub(in crate::opaque::sumcheck) fn fold_and_accumulate_left_round<E: Field>(
    table: &[E],
    factor: &[E],
    challenge: E,
    next_table: &mut Vec<E>,
    next_factor: &mut Vec<E>,
) -> Option<(E, E, E)> {
    let next_len = table.len() / 2;
    next_table.resize(next_len, E::zero());
    next_factor.resize(next_len, E::zero());
    let fold =
        |values: &[E], index: usize| fold_pair(values[2 * index], values[2 * index + 1], challenge);
    if next_len < 2 {
        for index in 0..next_len {
            next_table[index] = fold(table, index);
            next_factor[index] = fold(factor, index);
        }
        return None;
    }
    let task_len = 2 * FOLD_ACCUMULATE_TASK_PAIRS;
    let partials: Vec<(E, E, E)> = cfg_chunks_mut!(next_table, task_len)
        .zip(cfg_chunks_mut!(next_factor, task_len))
        .enumerate()
        .map(|(task, (next_table, next_factor))| {
            let start = task * task_len;
            let mut sums = (E::zero(), E::zero(), E::zero());
            for (pair, (s, f)) in next_table
                .chunks_exact_mut(2)
                .zip(next_factor.chunks_exact_mut(2))
                .enumerate()
            {
                let index = start + 2 * pair;
                let (s0, s1) = (fold(table, index), fold(table, index + 1));
                let (f0, f1) = (fold(factor, index), fold(factor, index + 1));
                s[0] = s0;
                s[1] = s1;
                f[0] = f0;
                f[1] = f1;
                let (ds, df) = (s1 - s0, f1 - f0);
                sums.0 += s0 * f0;
                sums.1 += s0 * df + ds * f0;
                sums.2 += ds * df;
            }
            sums
        })
        .collect();
    Some(
        partials
            .into_iter()
            .fold((E::zero(), E::zero(), E::zero()), |lhs, rhs| {
                (lhs.0 + rhs.0, lhs.1 + rhs.1, lhs.2 + rhs.2)
            }),
    )
}
