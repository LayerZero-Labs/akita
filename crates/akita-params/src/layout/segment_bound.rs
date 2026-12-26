//! What a fold proves about one segment of its witness.

/// Bound a fold proves on the coefficients of one committed witness segment.
///
/// The bound a fold proves and the key a matrix is priced by are separate
/// facts. [`crate::sis::collision_bound`] maps the first to the collision the
/// second must cover.
///
/// Extension seam: projected L2 norm check (#538). A projected-L2 level
/// proves [`Self::L2Squared`] on the square sets of `I_T` and `I_E`, and
/// [`crate::sis::rounded_up_collision_bound`] prices it on the Euclidean
/// table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SegmentBound {
    /// Every coefficient is a balanced digit in base `2^log_basis`.
    DigitRange {
        /// Base-two logarithm of the digit base.
        log_basis: u32,
    },
    /// The segment's squared Euclidean norm is at most `cap`, as a
    /// projected-L2 level proves for its square sets.
    L2Squared {
        /// Largest accepted squared norm.
        cap: u128,
    },
}
