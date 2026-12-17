//! Coefficient selection for the first ordinary evaluation batch.

use super::{GrindingPlan, GRINDING_PLAN_DOMAIN};
use crate::OpeningClaimsLayout;
use akita_error::AkitaError;

/// The ordinary root evaluation row, independent of schedule geometry.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub enum RootRowBatching {
    /// Draw one coefficient per claim when there is more than one claim.
    #[default]
    Independent,
    /// Two groups of one polynomial each, with weights (1, zeta) in claim order.
    #[cfg(feature = "root-row-powers")]
    TwoSingletonPowers,
}

impl RootRowBatching {
    pub(super) const fn plan_domain(self) -> &'static [u8] {
        match self {
            Self::Independent => GRINDING_PLAN_DOMAIN,
            #[cfg(feature = "root-row-powers")]
            Self::TwoSingletonPowers => b"akita/grinding-plan/root-row-powers/v1",
        }
    }
}

#[cfg(feature = "root-row-powers")]
impl OpeningClaimsLayout {
    /// Check the entire ordered group list, including singleton layouts
    /// that would otherwise take the no-challenge shortcut.
    pub fn check_root_row_powers(&self) -> Result<(), AkitaError> {
        match self.groups() {
            [first, second] if first.num_polynomials() == 1 && second.num_polynomials() == 1 => {
                Ok(())
            }
            _ => Err(AkitaError::InvalidSetup(
                "root row powers require exactly two single-polynomial groups".into(),
            )),
        }
    }
}

impl GrindingPlan {
    /// Row rule committed by this plan's domain.
    #[must_use]
    pub const fn root_row_batching(&self) -> RootRowBatching {
        self.root_row_batching
    }

    /// Select the ordinary root rule without changing any scheduled work.
    ///
    /// # Errors
    ///
    /// Rejects powers unless the layout and work entry both match the rule.
    pub fn with_root_row_batching(
        mut self,
        batching: RootRowBatching,
        layout: &OpeningClaimsLayout,
    ) -> Result<Self, AkitaError> {
        match (batching, layout) {
            (RootRowBatching::Independent, _) => {}
            #[cfg(feature = "root-row-powers")]
            (RootRowBatching::TwoSingletonPowers, layout) => {
                use super::{independent_batch_loss_factor, GrindingSite};

                layout.check_root_row_powers()?;
                // GrindingPlan::new already checked each work target and nonce width.
                let expected = independent_batch_loss_factor(layout.num_total_polynomials())?;
                let entries = self
                    .runs()
                    .iter()
                    .filter(|run| matches!(run.site(), GrindingSite::EvaluationBatch { level: 0 }))
                    .map(|run| run.loss_factor());
                if !entries.eq([expected]) {
                    return Err(AkitaError::InvalidSetup(
                        "root row powers require one ordinary root evaluation work entry".into(),
                    ));
                }
            }
        }
        self.root_row_batching = batching;
        Ok(self)
    }
}
