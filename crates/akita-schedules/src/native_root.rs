//! Explicit trusted admission for an experimental native-root transition.
//!
//! This validates the ordinary suffix, not the native root's cryptographic
//! contract. The caller supplies that contract and explicitly selects this
//! experimental admission path. Native rows are never ordinary artifacts.

use crate::artifact::validate_schedule_challenge_hooks;
use crate::resolve::RootTransitionValidation;
use crate::{PlannerPolicy, ResolvedScheduleRow, ValidatedScheduleCatalog};
use akita_challenges::FoldChallengeDistribution;
use akita_error::{checked, AkitaError};
use akita_params::{CommittedGroupBatchProfile, FoldParams, FoldSchedule, OpeningClaimsLayout};

/// Trusted geometry of the native root's balanced-digit output and of its
/// setup transition: a typed A prefix of a declared size, or none.
///
/// The transition is not stored in a schedule row. A row selects it by the
/// presence of its first successor's setup prefix, and admission requires that
/// the row and this geometry agree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeRootTransition {
    physical_cells: usize,
    log_digit_bound: u32,
    setup_prefix_natural_cells: Option<usize>,
}

impl NativeRootTransition {
    /// Check geometry before planning or admitting an experimental native row.
    ///
    /// The current binary root emits balanced base-eight digits, and requires
    /// a typed A prefix. Its physical live span may have virtual zero tails;
    /// its commitment domain is derived independently from that live span.
    pub fn new(
        physical_cells: usize,
        log_digit_bound: u32,
        setup_prefix_natural_cells: usize,
    ) -> Result<Self, AkitaError> {
        Self::checked(
            physical_cells,
            log_digit_bound,
            Some(setup_prefix_natural_cells),
        )
    }

    /// Check geometry of a native root whose first successor consumes no setup
    /// prefix: the root's setup contribution is not carried by a typed A prefix.
    ///
    /// This admits catalog rows only. The binary root's prover and verifier
    /// audit such a row against the claims they open before they run the
    /// direct setup transition under it.
    pub fn new_direct_setup(
        physical_cells: usize,
        log_digit_bound: u32,
    ) -> Result<Self, AkitaError> {
        Self::checked(physical_cells, log_digit_bound, None)
    }

    fn checked(
        physical_cells: usize,
        log_digit_bound: u32,
        setup_prefix_natural_cells: Option<usize>,
    ) -> Result<Self, AkitaError> {
        if physical_cells == 0 || log_digit_bound != 3 || setup_prefix_natural_cells == Some(0) {
            return Err(AkitaError::InvalidSetup(
                "native root requires a nonempty base-eight witness and no empty A prefix".into(),
            ));
        }
        for cells in std::iter::once(physical_cells).chain(setup_prefix_natural_cells) {
            checked::ceil_log2(cells)
                .and_then(checked::pow2)
                .ok_or_else(|| AkitaError::InvalidSetup("native root domain overflow".into()))?;
        }
        Ok(Self {
            physical_cells,
            log_digit_bound,
            setup_prefix_natural_cells,
        })
    }

    /// Physical live span, including virtual tails between witness segments.
    pub const fn physical_cells(self) -> usize {
        self.physical_cells
    }
    /// Logarithm of the balanced digit alphabet.
    pub const fn log_digit_bound(self) -> u32 {
        self.log_digit_bound
    }
    /// Natural cells of the typed A product's padded rank/coefficient tensor;
    /// `None` when the first successor consumes no setup prefix.
    pub const fn setup_prefix_natural_cells(self) -> Option<usize> {
        self.setup_prefix_natural_cells
    }

    /// Re-audit an explicitly selected native transition and every ordinary suffix field.
    pub fn resolve(
        self,
        profiles: CommittedGroupBatchProfile,
        schedule: FoldSchedule,
        policy: &PlannerPolicy,
    ) -> Result<ResolvedScheduleRow, AkitaError> {
        ResolvedScheduleRow::with_root_transition(profiles, schedule, policy, &self)
    }
}

impl RootTransitionValidation for NativeRootTransition {
    fn validate_root(
        &self,
        _root_layout: &OpeningClaimsLayout,
        schedule: &FoldSchedule,
        _policy: &PlannerPolicy,
    ) -> Result<usize, AkitaError> {
        Self::checked(
            self.physical_cells,
            self.log_digit_bound,
            self.setup_prefix_natural_cells,
        )?;
        // The row's whole agreement with this geometry, the first successor
        // included: the root's own gate runs the same audit on the row.
        schedule.audit_native_root(
            self.physical_cells,
            self.log_digit_bound,
            self.setup_prefix_natural_cells,
        )?;
        Ok(self.physical_cells)
    }

    fn validate_first_successor(
        &self,
        _producer: &FoldParams,
        _producer_opening: &OpeningClaimsLayout,
        _step: &FoldParams,
        _expected_input: usize,
        _policy: &PlannerPolicy,
    ) -> Result<(), AkitaError> {
        // `validate_root` audited the first successor with the root.
        Ok(())
    }

    fn is_ordinary(&self) -> bool {
        false
    }
}

impl ValidatedScheduleCatalog {
    /// Explicitly admit trusted native rows beside ordinary producer rows.
    ///
    /// This experimental path does not certify native security. The caller
    /// owns provenance and must reconstruct admission in each process from
    /// trusted native geometry; ordinary artifact decoders never accept it.
    pub fn try_new_native_root(
        family_name: impl Into<String>,
        ordinary_rows: impl IntoIterator<Item = (CommittedGroupBatchProfile, FoldSchedule)>,
        native_rows: impl IntoIterator<
            Item = (
                CommittedGroupBatchProfile,
                FoldSchedule,
                NativeRootTransition,
            ),
        >,
        policy: &PlannerPolicy,
        ring_challenge_config: impl Fn(usize) -> Result<FoldChallengeDistribution, AkitaError>,
    ) -> Result<Self, AkitaError> {
        let mut resolved = Vec::new();
        for (profiles, schedule) in ordinary_rows
            .into_iter()
            .take(crate::artifact::MAX_TRUSTED_CATALOG_ROWS + 1)
        {
            resolved.push(ResolvedScheduleRow::try_new(profiles, schedule, policy)?);
        }
        for (profiles, schedule, transition) in native_rows
            .into_iter()
            .take(crate::artifact::MAX_TRUSTED_CATALOG_ROWS + 1)
        {
            if resolved.len() >= crate::artifact::MAX_TRUSTED_CATALOG_ROWS {
                return Err(AkitaError::InvalidSetup(
                    "trusted native catalog row count exceeds limit".into(),
                ));
            }
            resolved.push(transition.resolve(profiles, schedule, policy)?);
        }
        for row in &resolved {
            validate_schedule_challenge_hooks(row.schedule(), &ring_challenge_config)?;
        }
        Self::from_resolved_rows(family_name.into(), resolved, policy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_empty_wrong_alphabet_and_overflowing_geometry() {
        for (cells, basis, prefix) in [
            (0, 3, 1024),
            (1024, 0, 1024),
            (1024, 4, 1024),
            (1024, 3, 0),
            (usize::MAX, 3, 1024),
            (1024, 3, usize::MAX),
        ] {
            assert!(NativeRootTransition::new(cells, basis, prefix).is_err());
        }
        let transition = NativeRootTransition::new(25_956_096, 3, 16_777_216).unwrap();
        assert_eq!(transition.physical_cells(), 25_956_096);
        assert_eq!(transition.setup_prefix_natural_cells(), Some(16_777_216));
    }

    #[test]
    fn direct_setup_geometry_rejects_empty_wrong_alphabet_and_overflowing_witness() {
        for (cells, basis) in [(0, 3), (1024, 0), (1024, 4), (usize::MAX, 3)] {
            assert!(NativeRootTransition::new_direct_setup(cells, basis).is_err());
        }
        let direct = NativeRootTransition::new_direct_setup(25_956_096, 3).unwrap();
        assert_eq!(direct.physical_cells(), 25_956_096);
        assert_eq!(direct.setup_prefix_natural_cells(), None);
        let typed = NativeRootTransition::new(25_956_096, 3, 16_777_216).unwrap();
        assert_ne!(direct, typed);
    }
}
