//! The compact witness after its first bind, before materialization.
//!
//! Binding the first variable of a compact digit witness used to write one
//! field element per digit pair at once (hundreds of megabytes at the binary
//! root), which the next round then read back and folded in half. Every such
//! element is one of the few values `left + r (right - left)` of the bind's
//! pair table, so the next round reads them through the table from the
//! compact digits instead, and the second bind writes the half-size folded
//! table directly. The values are those of the materialized table, entry for
//! entry, so every round message and fold is unchanged.

use super::*;

/// Entry `j` is the first fold of digits `2j` and `2j + 1` (a missing digit
/// past the end reads as zero), through the pair table of that fold.
pub(super) struct CompactFoldedWitness<E: Field> {
    digits: PackedSignedDigits,
    lut: CompactPairFoldLut<E>,
}

impl<E: Field + Ring + Unreduced> CompactFoldedWitness<E> {
    /// Bind the first variable of `digits` to `r`.
    pub(super) fn bind(digits: PackedSignedDigits, r: E) -> Self {
        let lut = RelationRoundState::build_compact_w_fold_lut(digits.view(), r);
        Self { digits, lut }
    }

    /// Entries of the folded table.
    #[inline]
    pub(super) fn len(&self) -> usize {
        self.digits.len().div_ceil(2)
    }

    /// Folded entry `j`, for `j < self.len()`.
    #[inline]
    pub(super) fn value(&self, view: PackedSignedDigitView<'_>, j: usize) -> E {
        self.lut.fold(
            view.get(2 * j).map_or(0, i16::from),
            view.get(2 * j + 1).map_or(0, i16::from),
        )
    }

    /// Folded entry `j`, or zero past the end, as a materialized table reads.
    #[inline]
    pub(super) fn value_or_zero(&self, view: PackedSignedDigitView<'_>, j: usize) -> E {
        if j < self.len() {
            self.value(view, j)
        } else {
            E::zero()
        }
    }

    pub(super) fn view(&self) -> PackedSignedDigitView<'_> {
        self.digits.view()
    }

    /// The folded table this witness stands for.
    pub(super) fn materialize(&self) -> Vec<E> {
        RelationRoundState::materialize_compact_witness(self.digits.view(), &self.lut)
    }
}

impl<E: Field + Ring + Unreduced + Fold> CompactFoldedWitness<E> {
    /// The folded table bound once more, at `r`: entry `j` folds entries
    /// `2j` and `2j + 1` (zero past the end), as `fold_evals_in_place` does
    /// on the materialized table.
    pub(super) fn fold(&self, r: E) -> Vec<E> {
        let ctx = E::precompute(r);
        let view = self.digits.view();
        let len = self.len();
        cfg_into_iter!(0..len.div_ceil(2))
            .map(|j| {
                E::fold_one(
                    &ctx,
                    self.value(view, 2 * j),
                    self.value_or_zero(view, 2 * j + 1),
                )
            })
            .collect()
    }
}

/// Whether the first bind of a compact witness keeps it compact for one more
/// round. On x86-64 the materialized table costs a fresh page per page and a
/// second read; elsewhere the table is materialized at once, as before.
pub(super) const DEFER_FIRST_MATERIALIZATION: bool = cfg!(target_arch = "x86_64");

#[cfg(test)]
mod tests {
    use super::*;
    use jolt_field::Prime128Offset275 as E;

    /// The deferred table against the materialized one and its in-place
    /// fold, at odd and even lengths, for i8 and packed digit storage.
    #[test]
    fn deferred_values_and_fold_match_the_materialized_table() {
        for len in [1usize, 2, 3, 4, 5, 8, 33, 64, 4097, 9000] {
            for bound in [3i8, 7] {
                let digits = (0..len)
                    .map(|index| ((index * 7 + 3) % (2 * bound as usize + 1)) as i8 - bound)
                    .collect::<Vec<_>>();
                let packed = PackedSignedDigits::from_i8_digits_auto(digits);
                let (r0, r1) = (E::from_u64(0x1234_5678_9abc), E::from_u64(987_654_321));
                let deferred = CompactFoldedWitness::bind(packed.clone(), r0);
                let lut = RelationRoundState::build_compact_w_fold_lut(packed.view(), r0);
                let mut expected =
                    RelationRoundState::materialize_compact_witness(packed.view(), &lut);
                assert_eq!(deferred.len(), expected.len());
                assert_eq!(deferred.materialize(), expected);
                let view = deferred.view();
                for j in 0..expected.len() + 2 {
                    let value = expected.get(j).copied().unwrap_or_else(E::zero);
                    assert_eq!(
                        deferred.value_or_zero(view, j),
                        value,
                        "len {len} entry {j}"
                    );
                }
                let folded = deferred.fold(r1);
                fold_evals_in_place(&mut expected, r1);
                assert_eq!(folded, expected, "len {len}");
            }
        }
    }
}
