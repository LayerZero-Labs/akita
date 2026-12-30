//! Offline interpretation of catalog-bound planner policy data.

use akita_error::AkitaError;
use akita_params::sis::FoldWitnessNorms;
use akita_params::MAX_I16_LOG_BASIS;
use akita_schedules::{DecompositionParams, PlannerPolicy};

/// Coefficient source whose A-matrix decomposition basis is being selected.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InnerBasisSource {
    /// Raw coefficients that may benefit from a full basis sweep.
    RawCoefficients { log_bound: u32 },
    /// Unit one-hot coefficients already represented by one exact digit.
    UnitOneHot,
    /// A recursive witness already represented as balanced digits.
    BalancedDigits { log_basis: u32 },
    /// Extension seam: projected L2 norm check (#538). The witness of a
    /// projected-L2 level, committed as one digit at `log_basis`: its cells
    /// are within the producer's closed bound `coeff_abs`
    /// ([`akita_params::CommittedGroupParams::witness_coeff_abs`]), which can
    /// exceed the balanced range of `log_basis`, and its squared norm on an
    /// honest accepted attempt within `honest_energy`
    /// ([`ProjectedWitnessEnergies::honest`](akita_params::ProjectedWitnessEnergies::honest)).
    ProjectedCells {
        log_basis: u32,
        coeff_abs: u64,
        honest_energy: u128,
    },
}

impl InnerBasisSource {
    /// Inclusive A/source basis domain for this coefficient shape.
    pub fn search_range(self, policy: &PlannerPolicy) -> Result<(u32, u32), AkitaError> {
        let (min, max) = policy.inner_basis_range;
        match self {
            Self::RawCoefficients { log_bound } => Ok((min, max.min(log_bound.max(min)))),
            Self::UnitOneHot => Ok((min, min)),
            Self::BalancedDigits { log_basis } | Self::ProjectedCells { log_basis, .. }
                if (1..=MAX_I16_LOG_BASIS).contains(&log_basis) =>
            {
                Ok((log_basis, log_basis))
            }
            Self::BalancedDigits { log_basis } | Self::ProjectedCells { log_basis, .. } => Err(AkitaError::InvalidSetup(format!(
                "recursive digit basis {log_basis} is outside the supported range [1, {MAX_I16_LOG_BASIS}]"
            ))),
        }
    }

    /// Exact source digit depth for a selected A basis.
    pub fn num_digits_inner(
        self,
        decomposition: DecompositionParams,
        selected_log_basis: u32,
    ) -> Result<usize, AkitaError> {
        match self {
            Self::RawCoefficients { log_bound } => Ok(akita_params::sis::num_digits_inner_for_bound(
                DecompositionParams {
                    log_basis: selected_log_basis,
                    ..decomposition
                },
                log_bound,
            )),
            Self::UnitOneHot => Ok(1),
            Self::BalancedDigits { log_basis } | Self::ProjectedCells { log_basis, .. }
                if log_basis == selected_log_basis =>
            {
                Ok(1)
            }
            Self::BalancedDigits { log_basis } | Self::ProjectedCells { log_basis, .. } => Err(AkitaError::InvalidSetup(format!(
                "balanced source basis {log_basis} cannot be re-decomposed at basis {selected_log_basis}"
            ))),
        }
    }

    /// Norms of the witness a fold commits at `selected_log_basis`, per ring
    /// element of dimension `ring_dimension`: balanced digits of that basis,
    /// or the closed bound of a projected-L2 producer's cells.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`FoldWitnessNorms::bounded`].
    pub(crate) fn fold_witness_norms(
        self,
        selected_log_basis: u32,
        ring_dimension: usize,
    ) -> Result<FoldWitnessNorms, AkitaError> {
        match self {
            Self::ProjectedCells { coeff_abs, .. } => {
                Ok(FoldWitnessNorms::dense(coeff_abs, ring_dimension))
            }
            Self::RawCoefficients { .. } | Self::UnitOneHot | Self::BalancedDigits { .. } => {
                FoldWitnessNorms::bounded(selected_log_basis, ring_dimension)
            }
        }
    }
}

pub(crate) fn log_basis_search_range_at_level(policy: &PlannerPolicy, level: usize) -> (u32, u32) {
    let (configured_min, max) = policy.opening_basis_range;
    if level == 0 {
        (configured_min, configured_min)
    } else {
        (configured_min, max)
    }
}
