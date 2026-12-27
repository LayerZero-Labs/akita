//! Where a policy places a projected-L2 level, and the response digits it
//! gives that level: one named level, or every level the planner searches.

use crate::dispatch::{opening_ring_dim_supported_for_tier, outer_ring_dim_supported_for_tier};
use crate::sis::is_narrow_outer_opening_dimension;
use crate::{
    protocol_dispatch_tier_for_sis_profile, SisModulusProfileId, SisTableDigest, MAX_I8_LOG_BASIS,
};
use akita_error::AkitaError;

/// Extension seam: projected L2 norm check (#538). Where the planner places
/// a projected-L2 level, the response digits it gives that level and the
/// rings B and D may take in its schedule. A policy without one places none.
///
/// The planner offers projected-L2 folds beside the digit-range ones at the
/// levels and in the response digits `levels` names, after a digit-range
/// fold, and ends no schedule at the level that reads a projected-L2
/// witness; a planned schedule has at most one projected-L2 level. The
/// placement only adds candidates, so the planned schedule is never worse
/// under the policy's selection objective (setup, then exact work score,
/// then proof bytes) than the one planned without it; its proof bytes do not
/// grow while its setup and score tie.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProjectedL2Placement {
    /// The levels the planner offers projected-L2 forms at, and their
    /// response digits.
    pub levels: ProjectedL2Levels,
    /// The ring dimensions B and D may take at every level of a schedule
    /// with a placement, ascending, beside the B and D domains of the
    /// policy's ring-dimension schedule; the planner offers each one that
    /// divides the level's `d_A`, fits the role's ceiling and, when narrow,
    /// has a key in the policy's L∞ table.
    pub outer_opening_ring_dims: &'static [usize],
    /// The opening radices `2^b` a projected-L2 level may take, inclusive,
    /// in place of the policy's opening range, which the level's L∞ forms
    /// keep. A direct-route response takes its level's opening radix, so
    /// this range bounds it too.
    pub opening_basis_range: (u32, u32),
}

impl ProjectedL2Placement {
    /// Reject a placement this build cannot plan under `sis_modulus_profile`
    /// and the L∞ table `sis_table_digest`.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::UnsupportedSchedule`] without the
    /// `projected-l2` feature, and [`AkitaError::InvalidSetup`] for a level
    /// at the root, for split response digits whose count is not a power of
    /// two above one or whose radix has no balanced digit bound below `2^31`,
    /// for a ring list that is empty, not ascending, names a ring the
    /// profile's B or D dispatch does not admit, or names a narrow ring the
    /// L∞ table has no key for, or for an opening range outside
    /// `1..=MAX_I8_LOG_BASIS`, the radices of the opening digits' `i8`
    /// kernels.
    pub fn validate(
        self,
        sis_modulus_profile: SisModulusProfileId,
        sis_table_digest: SisTableDigest,
    ) -> Result<(), AkitaError> {
        if !cfg!(feature = "projected-l2") {
            return Err(AkitaError::UnsupportedSchedule(
                "a projected-L2 placement requires the projected-l2 feature".into(),
            ));
        }
        if let ProjectedL2Levels::At {
            fold_level,
            response_digits,
        } = self.levels
        {
            if fold_level == 0 {
                return Err(AkitaError::InvalidSetup(
                    "a projected-L2 placement at the root".into(),
                ));
            }
            if let ProjectedResponseDigits::DigitNorm {
                fold_digits,
                log_basis,
            } = response_digits
            {
                if fold_digits < 2 || !fold_digits.is_power_of_two() {
                    return Err(AkitaError::InvalidSetup(format!(
                        "a projected-L2 placement of {fold_digits} split response digits"
                    )));
                }
                if !(1..=31).contains(&log_basis) {
                    return Err(AkitaError::InvalidSetup(format!(
                        "a projected-L2 placement of response radix 2^{log_basis}"
                    )));
                }
            }
        }
        let (min, max) = self.opening_basis_range;
        if min == 0 || min > max || max > MAX_I8_LOG_BASIS {
            return Err(AkitaError::InvalidSetup(format!(
                "a projected-L2 opening range [{min}, {max}] outside 1..={MAX_I8_LOG_BASIS}"
            )));
        }
        let tier = protocol_dispatch_tier_for_sis_profile(sis_modulus_profile);
        let rings = self.outer_opening_ring_dims;
        if rings.is_empty()
            || rings.windows(2).any(|pair| pair[0] >= pair[1])
            || rings.iter().any(|&d| {
                !outer_ring_dim_supported_for_tier(tier, d)
                    || !opening_ring_dim_supported_for_tier(tier, d)
                    || (is_narrow_outer_opening_dimension(d)
                        && SisTableDigest::for_outer_opening_dimensions([d]) != sis_table_digest)
            })
        {
            return Err(AkitaError::InvalidSetup(format!(
                "a projected-L2 placement of B and D rings {rings:?} under {sis_modulus_profile:?} \
                 and {sis_table_digest:?}"
            )));
        }
        Ok(())
    }
}

/// Extension seam: projected L2 norm check (#538). The levels a placement
/// offers projected-L2 forms at, and the response digits of each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProjectedL2Levels {
    /// Fold level `fold_level`, not the root, in `response_digits`.
    At {
        fold_level: usize,
        response_digits: ProjectedResponseDigits,
    },
    /// Every fold level but the root, in every response digits of
    /// [`ProjectedResponseDigits::full_search`], from every split of the
    /// level: the reference search a guided placement is measured against.
    Full,
    /// The forms the planner's measured priors give the shape: the planner
    /// plans the schedule without a placement, then searches, within that
    /// schedule's setup field elements, the projected-L2 forms its priors
    /// table names for the shape's field, source and size.
    Guided,
    /// Every fold level but the root, in every response digits of
    /// [`ProjectedResponseDigits::full_search`], from every split of the
    /// level, with any number of projected-L2 levels in a schedule: each
    /// level takes its cheapest form among its projected-L2 and L∞ forms,
    /// and a projected-L2 level may read a projected-L2 witness at its
    /// closed bound. The planner plans the schedule without a placement,
    /// then searches within that schedule's setup field elements.
    Every,
}

/// The widest response radix [`ProjectedResponseDigits::full_search`]
/// offers: a balanced digit of radix `2^16` fits the `i16` witness cell of
/// the level that reads it.
const FULL_SEARCH_MAX_LOG_BASIS: u32 = 16;

/// The largest top-plane weight exponent `b·(δ−1)`
/// [`ProjectedResponseDigits::full_search`] offers. At `2^32` the lower
/// `δ−1` planes alone hold every `i32` response coefficient, the prover's
/// response carrier, so the top plane would be zero.
const FULL_SEARCH_MAX_TOP_PLANE_LOG_WEIGHT: u32 = 31;

/// Extension seam: projected L2 norm check (#538). The response digits `ẑ` a
/// placement gives its projected-L2 level. Their count `δ` fixes the level's
/// response-norm route.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProjectedResponseDigits {
    /// `δ = 1`, checked on the direct route. The one digit takes the level's
    /// opening radix, the value the level checks hold it to
    /// ([`ProjectedL2Params::response_log_basis`]).
    ///
    /// [`ProjectedL2Params::response_log_basis`]: super::ProjectedL2Params::response_log_basis
    Direct,
    /// `δ = fold_digits`, at least two, digits of radix `2^log_basis`,
    /// checked on the digit-norm route.
    DigitNorm { fold_digits: usize, log_basis: u32 },
}

impl ProjectedResponseDigits {
    /// `δ`, the fold-digit count of the response.
    #[must_use]
    pub const fn fold_digits(self) -> usize {
        match self {
            Self::Direct => 1,
            Self::DigitNorm { fold_digits, .. } => fold_digits,
        }
    }

    /// The response digits [`ProjectedL2Levels::Full`] offers: the direct
    /// route, then every split into `δ ≥ 2` digits of radix `2^b` with
    /// `b ≤ 16` and `b·(δ−1) ≤ 31`. `δ` is a power of two because the plane
    /// indicators read a plane's cells as fixed bits of their addresses
    /// (`SquareSetCells::indicator_at`), and the level checks refuse any
    /// other count. The level checks then prune each split.
    pub fn full_search() -> impl Iterator<Item = Self> {
        let splits = (1..u32::BITS)
            .map(|log_fold_digits| 1u32 << log_fold_digits)
            .take_while(|fold_digits| fold_digits - 1 <= FULL_SEARCH_MAX_TOP_PLANE_LOG_WEIGHT)
            .flat_map(|fold_digits| {
                (1..=FULL_SEARCH_MAX_LOG_BASIS)
                    .take_while(move |log_basis| {
                        log_basis * (fold_digits - 1) <= FULL_SEARCH_MAX_TOP_PLANE_LOG_WEIGHT
                    })
                    .map(move |log_basis| Self::DigitNorm {
                        fold_digits: fold_digits as usize,
                        log_basis,
                    })
            });
        std::iter::once(Self::Direct).chain(splits)
    }

    /// The stored response radix ([`ProjectedL2Params::response_log_basis`])
    /// of a level whose opening radix is `2^log_basis_open`.
    ///
    /// [`ProjectedL2Params::response_log_basis`]: super::ProjectedL2Params::response_log_basis
    #[must_use]
    pub const fn log_basis(self, log_basis_open: u32) -> u32 {
        match self {
            Self::Direct => log_basis_open,
            Self::DigitNorm { log_basis, .. } => log_basis,
        }
    }
}

#[cfg(test)]
mod tests;
