//! Extension seam: projected L2 norm check (#538). Families whose schedules
//! may place a projected-L2 level.
//!
//! Each family mirrors a shipped preset (field, source, decomposition, A
//! dimensions, chunking, inner and opening ranges and challenge policy) under
//! a family name of its own, and names four policy items explicitly: its
//! ring-dimension schedule, the selection objective, the terminal response
//! policy and a projected-L2 placement at every level
//! ([`ProjectedL2Levels::Every`]). `policy_of` reads all four, so they enter
//! the policy digest: a projected-L2 family's artifacts bind to it alone, and
//! every other config rejects them by policy. Their schedules live in
//! [`akita_params::PROJECTED_L2_SCHEDULE_ARTIFACT_SET`].

use super::{fp128, fp64};
use crate::CommitmentConfig;
use akita_params::{ProjectedL2Levels, ProjectedL2Placement, TerminalResponsePolicyId};
use akita_schedules::RingDimensionSchedule;

/// B and D at ring dimension 32 beside the 128-bit presets' 64 and 128, which
/// a terminal after a replayed level may take.
const FP128_OUTER_OPENING_RING_DIMENSIONS: [usize; 3] = [32, 64, 128];

/// The opening radices `2^3` to `2^8` a projected-L2 level may take.
const PROJECTED_OPENING_BASIS_RANGE: (u32, u32) = (3, 8);

/// A placement at every fold level, with B and D on `outer_opening_ring_dims`.
const fn every_level(
    outer_opening_ring_dims: &'static [usize],
    opening_basis_range: (u32, u32),
) -> ProjectedL2Placement {
    ProjectedL2Placement {
        levels: ProjectedL2Levels::Every,
        outer_opening_ring_dims,
        opening_basis_range,
    }
}

/// `base` with B and D on [`FP128_OUTER_OPENING_RING_DIMENSIONS`].
const fn fp128_ring_dimensions(base: RingDimensionSchedule) -> RingDimensionSchedule {
    RingDimensionSchedule {
        potential_b_dimensions: &FP128_OUTER_OPENING_RING_DIMENSIONS,
        potential_d_dimensions: &FP128_OUTER_OPENING_RING_DIMENSIONS,
        ..base
    }
}

/// [`fp128::Dense`] with a projected-L2 level at every fold, B and D at ring
/// dimension 32.
#[derive(Clone, Copy, Debug, Default)]
pub struct Fp128DenseProjectedL2;

/// [`fp128::OneHot`] with a projected-L2 level at every fold, B and D at ring
/// dimension 32.
#[derive(Clone, Copy, Debug, Default)]
pub struct Fp128OneHotProjectedL2;

/// [`fp64::Dense`] with projected-L2 levels wherever the planner finds them
/// cheaper. The set holds no row of it until its replay table exists.
#[derive(Clone, Copy, Debug, Default)]
pub struct Fp64DenseProjectedL2;

impl_catalog_family!(
    Fp128DenseProjectedL2,
    fp128::Dense,
    "fp128_dense_projected_l2",
    ring_dimension_schedule =
        fp128_ring_dimensions(<fp128::Dense as CommitmentConfig>::RING_DIMENSION_SCHEDULE),
    selection_policy = <fp128::Dense as CommitmentConfig>::selection_policy(),
    terminal_response_policy = TerminalResponsePolicyId::I32CellsSearchedRiceV1,
    projected_l2_placement = Some(every_level(&[32], PROJECTED_OPENING_BASIS_RANGE)),
);

impl_catalog_family!(
    Fp128OneHotProjectedL2,
    fp128::OneHot,
    "fp128_onehot_projected_l2",
    ring_dimension_schedule =
        fp128_ring_dimensions(<fp128::OneHot as CommitmentConfig>::RING_DIMENSION_SCHEDULE),
    selection_policy = <fp128::OneHot as CommitmentConfig>::selection_policy(),
    terminal_response_policy = TerminalResponsePolicyId::I32CellsSearchedRiceV1,
    projected_l2_placement = Some(every_level(&[32], PROJECTED_OPENING_BASIS_RANGE)),
);

impl_catalog_family!(
    Fp64DenseProjectedL2,
    fp64::Dense,
    "fp64_dense_projected_l2",
    ring_dimension_schedule = <fp64::Dense as CommitmentConfig>::RING_DIMENSION_SCHEDULE,
    selection_policy = <fp64::Dense as CommitmentConfig>::selection_policy(),
    terminal_response_policy = TerminalResponsePolicyId::I32CellsSearchedRiceV1,
    projected_l2_placement = Some(every_level(
        fp64::B_RING_DIMENSIONS,
        <fp64::Dense as CommitmentConfig>::opening_basis_range(),
    )),
);
