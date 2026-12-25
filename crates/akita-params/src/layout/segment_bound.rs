//! What a fold proves about one segment of its witness.

/// Bound a fold proves on the coefficients of one committed witness segment.
///
/// The bound a fold proves and the key a matrix is priced by are separate
/// facts. [`crate::sis::collision_bound`] is the one map from the first to the
/// collision norm the second must cover.
///
/// Extension seam: projected L2 norm check (#538). A fold that proves a squared
/// Euclidean norm cap instead of a digit range adds a variant here and its arm
/// in [`crate::sis::collision_bound`]; the consumers of that function do not
/// change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SegmentBound {
    /// Every coefficient is a balanced digit in base `2^log_basis`.
    DigitRange {
        /// Base-two logarithm of the digit base.
        log_basis: u32,
    },
}
