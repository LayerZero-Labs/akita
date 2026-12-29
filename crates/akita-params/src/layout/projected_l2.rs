//! Stored form and derived shape of a projected-L2 level (#538).
//!
//! A level whose [`CommittedGroupParams::projected_l2`] is set bounds
//! its response, opening and inner-image digits by an integer projection and
//! exact square sums instead of the Stage 1 digit-range proof
//! (`specs/projected-l2-norm-check.md`). [`ProjectedL2Params`] is the stored
//! form a schedule carries; [`ProjectedL2Shape`] is what
//! [`crate::FoldProofShape::derive`] resolves it to once the level passes its
//! admissibility checks, which need the `projected-l2` feature.
//!
//! [`CommittedGroupParams::projected_l2`]: crate::CommittedGroupParams::projected_l2

#[cfg(not(feature = "projected-l2"))]
use crate::CommittedGroupParams;
#[cfg(not(feature = "projected-l2"))]
use akita_error::AkitaError;

#[cfg(feature = "projected-l2")]
mod cells;
#[cfg(feature = "projected-l2")]
mod checks;
mod filter;
mod placement;
mod planes;
mod response_cap;
mod shape;
mod shift;
mod stored;
#[cfg(feature = "projected-l2")]
pub use cells::SquareSetCells;
#[cfg(feature = "projected-l2")]
pub(crate) use checks::{check_level, derive_shape, has_plan};
pub use filter::{ChallengeFilter, FoldChallengeRule, TerminalSource};
pub use placement::{ProjectedL2Placement, ProjectedResponseDigits};
pub use planes::ResponsePlanes;
use planes::{digit_norm_bound, response_norm_bound, response_plane_sums};
pub(crate) use response_cap::response_mean_coeff_sq;
pub use response_cap::{projected_acceptance_cap, FoldAcceptance, ProjectedWitnessEnergies};
pub(crate) use response_cap::{
    projected_digit_abs, response_plane_envelope, response_top_plane, ResponsePlaneWeights,
};
pub use shape::{
    FieldSegmentShift, ProjectedCellBounds, ProjectedL2Shape, ProjectedPartShape,
    ProjectedSquareSet, ResponseShift, ShiftedResponseSums,
};
pub use shift::{choose_response_shift, shifted_field_segment_digits, signed_value_bytes};
pub(crate) use shift::{field_segment_shift_stays_balanced, FieldSegmentShiftForm};
use shift::{
    response_shift_bound, shifted_lower_plane_cap, shifted_response_norm_cap, shifted_top_plane_cap,
};
pub use stored::{
    ProjectedCells, ProjectedL2Params, ProjectedLayout, ProjectedPart, ProjectedPiece,
    ProjectedShifts,
};

/// Without the `projected-l2` feature a build cannot run the check: a level
/// that selects it is a capability gap of the build, not a malformed row.
#[cfg(not(feature = "projected-l2"))]
pub(crate) fn derive_shape(
    _lp: &CommittedGroupParams,
    _stored: &ProjectedL2Params,
    _opening_batch: &crate::OpeningClaimsLayout,
    _extension_degree: usize,
    _domain_vars: usize,
    _predecessor_coeff_abs: Option<u64>,
    _successor_inner_image_shift: bool,
) -> Result<ProjectedL2Shape, AkitaError> {
    Err(AkitaError::UnsupportedSchedule(
        "projected L2 norm check requires the projected-l2 feature".into(),
    ))
}

/// Without the `projected-l2` feature a build cannot run the check.
#[cfg(not(feature = "projected-l2"))]
pub(crate) fn has_plan(
    _lp: &CommittedGroupParams,
    _stored: &ProjectedL2Params,
    _opening_batch: &crate::OpeningClaimsLayout,
    _extension_degree: usize,
    _predecessor_coeff_abs: Option<u64>,
    _domain_vars: usize,
) -> Result<bool, AkitaError> {
    Err(AkitaError::UnsupportedSchedule(
        "projected L2 norm check requires the projected-l2 feature".into(),
    ))
}

/// Without the `projected-l2` feature a build cannot run the check.
#[cfg(not(feature = "projected-l2"))]
pub(crate) fn check_level(
    _lp: &CommittedGroupParams,
    _stored: &ProjectedL2Params,
    _opening_batch: &crate::OpeningClaimsLayout,
    _extension_degree: usize,
    _predecessor_coeff_abs: Option<u64>,
) -> Result<(), AkitaError> {
    Err(AkitaError::UnsupportedSchedule(
        "projected L2 norm check requires the projected-l2 feature".into(),
    ))
}

#[cfg(all(test, feature = "projected-l2"))]
mod tests;
