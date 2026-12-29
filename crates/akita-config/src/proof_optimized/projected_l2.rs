//! Extension seam: projected L2 norm check (#538). Families whose schedules
//! may place a projected-L2 level.
//!
//! Each family mirrors a shipped preset (field, source, decomposition, ring
//! dimensions, chunking, opening ranges and challenge policy) under a family
//! name of its own, and adds three explicit policy items: the selection
//! objective, the terminal response policy and a projected-L2 placement at
//! every level ([`ProjectedL2Levels::Every`]). `policy_of` reads all three,
//! so they enter the policy digest: a projected-L2 family's artifacts bind to
//! it alone, and every other config rejects them by policy. Their schedules
//! live in [`akita_params::PROJECTED_L2_SCHEDULE_ARTIFACT_SET`].

use super::{fp128, fp64};
use crate::CommitmentConfig;
use akita_params::{ProjectedL2Levels, ProjectedL2Placement, TerminalResponsePolicyId};

/// A placement at every fold level, with B and D on `outer_opening_ring_dims`
/// and the base preset's opening range.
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

/// [`fp128::Dense`] with projected-L2 levels wherever the planner finds them
/// cheaper.
#[derive(Clone, Copy, Debug, Default)]
pub struct Fp128DenseProjectedL2;

/// [`fp128::OneHot`] with projected-L2 levels wherever the planner finds them
/// cheaper.
#[derive(Clone, Copy, Debug, Default)]
pub struct Fp128OneHotProjectedL2;

/// [`fp64::Dense`] with projected-L2 levels wherever the planner finds them
/// cheaper.
#[derive(Clone, Copy, Debug, Default)]
pub struct Fp64DenseProjectedL2;

impl_catalog_family!(
    Fp128DenseProjectedL2,
    fp128::Dense,
    "fp128_dense_projected_l2",
    selection_policy = <fp128::Dense as CommitmentConfig>::selection_policy(),
    terminal_response_policy = TerminalResponsePolicyId::I32CellsSearchedRiceV1,
    projected_l2_placement = Some(every_level(
        &fp128::Dense::B_RING_DIMENSIONS,
        <fp128::Dense as CommitmentConfig>::opening_basis_range(),
    )),
);

impl_catalog_family!(
    Fp128OneHotProjectedL2,
    fp128::OneHot,
    "fp128_onehot_projected_l2",
    selection_policy = <fp128::OneHot as CommitmentConfig>::selection_policy(),
    terminal_response_policy = TerminalResponsePolicyId::I32CellsSearchedRiceV1,
    projected_l2_placement = Some(every_level(
        &fp128::OneHot::B_RING_DIMENSIONS,
        <fp128::OneHot as CommitmentConfig>::opening_basis_range(),
    )),
);

impl_catalog_family!(
    Fp64DenseProjectedL2,
    fp64::Dense,
    "fp64_dense_projected_l2",
    selection_policy = <fp64::Dense as CommitmentConfig>::selection_policy(),
    terminal_response_policy = TerminalResponsePolicyId::I32CellsSearchedRiceV1,
    projected_l2_placement = Some(every_level(
        fp64::B_RING_DIMENSIONS,
        <fp64::Dense as CommitmentConfig>::opening_basis_range(),
    )),
);
