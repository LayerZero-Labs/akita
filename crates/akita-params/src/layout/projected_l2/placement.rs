//! Where a policy places a projected-L2 level, and the response digits it
//! gives that level: one named level, or every level the planner searches.

use crate::dispatch::{opening_ring_dim_supported_for_tier, outer_ring_dim_supported_for_tier};
use crate::sis::is_narrow_outer_opening_dimension;
use crate::{
    protocol_dispatch_tier_for_sis_profile, SisModulusProfileId, SisTableDigest, MAX_I8_LOG_BASIS,
};
use akita_error::AkitaError;

/// Extension seam: projected L2 norm check (#538). Directory under the
/// workspace `artifacts/` that holds the schedules planned under a
/// projected-L2 placement, one `.aks` file per family. Neither
/// [`SCHEDULE_ARTIFACT_SET`](crate::SCHEDULE_ARTIFACT_SET) can hold them: the
/// current set's readers on `main` reject their stored forms, and the
/// dev-protocol set is priced for another wire format.
#[cfg(feature = "projected-l2")]
pub const PROJECTED_L2_SCHEDULE_ARTIFACT_SET: &str = "schedules-projected-l2";

/// Extension seam: projected L2 norm check (#538). Snapshot under the
/// workspace `artifacts/` that records [`PROJECTED_L2_SCHEDULE_ARTIFACT_SET`].
#[cfg(feature = "projected-l2")]
pub const PROJECTED_L2_SCHEDULE_CATALOG_SNAPSHOT: &str = "schedule-catalog-projected-l2.tsv";

/// Extension seam: projected L2 norm check (#538). Where the planner places
/// projected-L2 levels, the response digits it gives them and the rings B
/// and D their forms may take. A policy without one places none.
///
/// The planner offers projected-L2 folds beside the digit-range ones at the
/// levels and in the response digits `levels` names. At one level
/// ([`ProjectedL2Levels::At`]) that is the root at 0, whose cells the
/// committed source bounds, or a level after a digit-range fold; the
/// placement only adds candidates there, so the planned schedule is never
/// worse under the policy's selection objective (setup, then exact work
/// score, then proof bytes) than the one planned without it. At every level
/// ([`ProjectedL2Levels::Every`]) a projected-L2 level may also follow
/// another, and a level reading a projected-L2 witness takes a projected-L2
/// form or the terminal; the planner plans the schedule without a placement
/// first and searches the placed forms within its setup, so that schedule
/// bounds the result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProjectedL2Placement {
    /// The levels the planner offers projected-L2 forms at, and their
    /// response digits.
    pub levels: ProjectedL2Levels,
    /// The ring dimensions B and D of a placed level's projected-L2 forms
    /// may take, ascending, beside the B and D domains of the policy's
    /// ring-dimension schedule; the planner offers each one that divides the
    /// level's `d_A` and, when narrow, has a key in the policy's L∞ table,
    /// above the ring the level before took too. The levels after a form
    /// that takes one outside the policy's domain may keep it.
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
    /// `projected-l2` feature, and [`AkitaError::InvalidSetup`] for split
    /// response digits whose count is not a power of two above one or whose
    /// radix has no balanced digit bound below `2^31`, for a ring list that
    /// is empty, not ascending, names a ring the profile's B or D dispatch
    /// does not admit, or names a narrow ring the L∞ table has no key for, or
    /// for an opening range outside `1..=MAX_I8_LOG_BASIS`, the radices of
    /// the opening digits' `i8` kernels.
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
            response_digits:
                ProjectedResponseDigits::DigitNorm {
                    fold_digits,
                    log_basis,
                },
            ..
        } = self.levels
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
    /// Fold level `fold_level`, the root at 0, in `response_digits`.
    At {
        fold_level: usize,
        response_digits: ProjectedResponseDigits,
    },
    /// Every fold level, the root included, with any number of projected-L2
    /// levels in a schedule: each level takes its cheapest form among its
    /// projected-L2 and L∞ forms, and a projected-L2 level may read a
    /// projected-L2 witness at its closed bound. The planner offers the
    /// response digits of [`ProjectedL2Levels::EVERY_LEVEL_RESPONSE_DIGITS`],
    /// which the policy digest writes, at every split of each level, and
    /// searches within the setup field elements of the schedule it plans
    /// without a placement.
    Every,
}

impl ProjectedL2Levels {
    /// The response digits [`ProjectedL2Levels::Every`] offers at each
    /// level: the direct route, and splits around those of the projected-L2
    /// study's recommended schedules for the dense fp128 and fp64 and the
    /// one-hot fp128 shapes, whose recursive levels store `δ = 2` digits of
    /// radix `2^5` or `2^6`, whose roots store `δ = 4` digits of radix
    /// `2^6`, and whose fp64 shape stores one level in `δ = 4` digits of
    /// radix `2^2`. Each response digits offered multiplies the search
    /// states of every later level, whose witness bounds it sets.
    pub const EVERY_LEVEL_RESPONSE_DIGITS: [ProjectedResponseDigits; 7] = [
        ProjectedResponseDigits::Direct,
        ProjectedResponseDigits::DigitNorm {
            fold_digits: 2,
            log_basis: 4,
        },
        ProjectedResponseDigits::DigitNorm {
            fold_digits: 2,
            log_basis: 5,
        },
        ProjectedResponseDigits::DigitNorm {
            fold_digits: 2,
            log_basis: 6,
        },
        ProjectedResponseDigits::DigitNorm {
            fold_digits: 4,
            log_basis: 2,
        },
        ProjectedResponseDigits::DigitNorm {
            fold_digits: 4,
            log_basis: 5,
        },
        ProjectedResponseDigits::DigitNorm {
            fold_digits: 4,
            log_basis: 6,
        },
    ];
}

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
