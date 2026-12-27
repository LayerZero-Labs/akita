//! Where a policy places a projected-L2 level, and the response digits it
//! gives that level.

use crate::dispatch::{opening_ring_dim_supported_for_tier, outer_ring_dim_supported_for_tier};
use crate::sis::is_narrow_outer_opening_dimension;
use crate::{protocol_dispatch_tier_for_sis_profile, SisModulusProfileId, SisTableDigest};
use akita_error::AkitaError;

/// Extension seam: projected L2 norm check (#538). Where the planner places
/// a projected-L2 level, the response digits it gives that level and the
/// rings B and D may take in its schedule. A policy without one places none.
///
/// The planner offers projected-L2 folds beside the digit-range ones at
/// `fold_level`, after a digit-range fold, and ends no schedule at the level
/// that reads a projected-L2 witness; a planned schedule has at most one
/// projected-L2 level. The placement only adds candidates, so the planned
/// schedule is never worse under the policy's selection objective (setup,
/// then exact work score, then proof bytes) than the one planned without it;
/// its proof bytes do not grow while its setup and score tie.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProjectedL2Placement {
    /// The fold level of the projected-L2 level; the root has none.
    pub fold_level: usize,
    /// The response digits `ẑ` of the projected-L2 level.
    pub response_digits: ProjectedResponseDigits,
    /// The ring dimensions B and D may take at every level of a schedule
    /// with a placement, ascending, beside the B and D domains of the
    /// policy's ring-dimension schedule; the planner offers each one that
    /// divides the level's `d_A`, fits the role's ceiling and, when narrow,
    /// has a key in the policy's L∞ table.
    pub outer_opening_ring_dims: &'static [usize],
}

impl ProjectedL2Placement {
    /// Reject a placement this build cannot plan under `sis_modulus_profile`
    /// and the L∞ table `sis_table_digest`.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::UnsupportedSchedule`] without the
    /// `projected-l2` feature, and [`AkitaError::InvalidSetup`] at the root,
    /// for split response digits whose count is not a
    /// power of two above one or whose radix has no balanced digit bound
    /// below `2^31`, or for a ring list that is empty, not ascending, names a
    /// ring the profile's B or D dispatch does not admit, or names a narrow
    /// ring the L∞ table has no key for.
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
        if self.fold_level == 0 {
            return Err(AkitaError::InvalidSetup(
                "a projected-L2 placement at the root".into(),
            ));
        }
        if let ProjectedResponseDigits::DigitNorm {
            fold_digits,
            log_basis,
        } = self.response_digits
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
