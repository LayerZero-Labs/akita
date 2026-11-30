//! Wide-column response folding: the bit-sliced carry-save fold of
//! [`fold`](super::fold) (two rows per task, offset-split
//! counters) with twenty bit planes and a 32-bit input counter.
//!
//! The narrow kernel counts at most `i16::MAX` inputs per sign, which caps the
//! weight-46 root at `C = 512` columns (`46 * 512 = 23,552`). The wide-column
//! geometries need `C = 1024` (`46 * 1024 = 47,104`). Here the checked weight
//! sum `B` may reach `2^20 - 1`: twenty unsigned planes hold every count,
//! including pending vectors, and final normalization cannot emit a nonzero
//! weight-`2^20` carry. The signed product has magnitude at most `B`, and the
//! reduction at most `4B < 2^22` in the response, so `i64` arithmetic cannot
//! overflow. Larger or overflowing weight sums use the checked reference
//! accumulator [`fold_integer_wide`](super::fold::fold_integer_wide).

#![deny(
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::panic_in_result_fn,
    clippy::unreachable,
    clippy::unwrap_used
)]

use akita_algebra::binary::field_switch::SwitchField;
use akita_challenges::{BinaryChallenge, BinaryChallengeProfile};
use akita_error::{checked, AkitaError};

/// Bit planes of the wide counter: weights `1..=2^19`.
const PLANES: usize = 20;
/// Largest checked weight sum the wide counter holds exactly.
pub const WIDE_FOLD_WEIGHT_BOUND: usize = (1 << PLANES) - 1;

/// Fold source columns with the scalar-ring validation and integer semantics,
/// counting up to [`WIDE_FOLD_WEIGHT_BOUND`] inputs per sign.
///
/// Weight sums above the bound, or overflowing ones, use the checked reference
/// accumulator. Results equal [`super::fold::fold_integer_wide`] on every input.
pub fn fold_integer_wide_counted<H: SwitchField>(
    source: &[H::Source],
    scalar_rows: usize,
    columns: usize,
    challenges: &[BinaryChallenge],
    profile: &BinaryChallengeProfile,
) -> Result<Vec<[i64; 162]>, AkitaError> {
    super::fold::validate_fold(source.len(), scalar_rows, columns, challenges, profile)?;
    let bound = checked::sum(challenges.iter().map(BinaryChallenge::weight));
    fold_validated_wide::<H>(source, scalar_rows, columns, challenges, profile, bound)
}

/// The wide fold after the caller validated geometry and challenges.
///
/// `bound` is the checked weight sum (`None` on overflow).
pub(crate) fn fold_validated_wide<H: SwitchField>(
    source: &[H::Source],
    scalar_rows: usize,
    columns: usize,
    challenges: &[BinaryChallenge],
    profile: &BinaryChallengeProfile,
    bound: Option<usize>,
) -> Result<Vec<[i64; 162]>, AkitaError> {
    if bound.is_none_or(|bound| bound > WIDE_FOLD_WEIGHT_BOUND) {
        return super::fold::fold_integer_wide::<H>(
            source,
            scalar_rows,
            columns,
            challenges,
            profile,
        );
    }
    // The narrow kernel's two-row, offset-split counters with twenty planes.
    super::fold::fold_rows::<H, PLANES>(source, scalar_rows, challenges)
}
