//! Extension seam: projected L2 norm check (#538). Families whose schedules
//! may place a projected-L2 level.
//!
//! Each family mirrors a shipped preset (field, source, decomposition, A
//! dimensions, chunking, inner and opening ranges and challenge policy) under
//! a family name of its own, and names three policy items explicitly: its
//! ring-dimension schedule, the terminal response policy and a projected-L2
//! placement at every level ([`ProjectedL2Levels::Every`]). `policy_of` reads
//! all three, so they enter the policy digest: a projected-L2 family's artifacts bind to it alone, and
//! every other config rejects them by policy. Their schedules live in
//! [`akita_params::PROJECTED_L2_SCHEDULE_ARTIFACT_SET`].

use super::{fp128, fp64};
use crate::CommitmentConfig;
use akita_params::{ProjectedL2Levels, ProjectedL2Placement, TerminalResponsePolicyId};
use akita_schedules::RingDimensionSchedule;

/// B and D at ring dimension 32 beside the 128-bit presets' 64 and 128, which
/// a terminal after a replayed level may take.
const FP128_OUTER_OPENING_RING_DIMENSIONS: [usize; 3] = [32, 64, 128];

/// B and D at ring dimension 32 beside the 64-bit preset's 64, 128 and 256.
const FP64_OUTER_OPENING_RING_DIMENSIONS: [usize; 4] = [32, 64, 128, 256];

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

/// `base` with B and D on `outer_opening_ring_dims`.
const fn with_outer_opening_ring_dimensions(
    base: RingDimensionSchedule,
    outer_opening_ring_dims: &'static [usize],
) -> RingDimensionSchedule {
    RingDimensionSchedule {
        potential_b_dimensions: outer_opening_ring_dims,
        potential_d_dimensions: outer_opening_ring_dims,
        ..base
    }
}

/// [`fp128::Dense`] with a projected-L2 placement at every fold level, B and
/// D placed and offered at ring dimensions 32, 64 and 128, and the `I32`
/// terminal policy.
#[derive(Clone, Copy, Debug, Default)]
pub struct Fp128DenseProjectedL2;

/// [`fp128::OneHot`] with a projected-L2 placement at every fold level, B and
/// D placed at ring dimensions 32 and 128 and offered at 32, 64 and 128, and
/// the `I32` terminal policy. A placed level takes B and D from the policy's
/// domains, which hold 64, up to its predecessor's rings, and from its
/// placement's rings above them too; leaving 64 out of the placement stops a
/// placed level from widening B or D to 64 after a narrower predecessor.
#[derive(Clone, Copy, Debug, Default)]
pub struct Fp128OneHotProjectedL2;

/// [`fp64::Dense`] with a projected-L2 placement at every fold level, B and D
/// placed and offered at ring dimensions 32 to 256, opening at the preset's
/// radices `2^3` to `2^6`, and the `I32` terminal policy.
#[derive(Clone, Copy, Debug, Default)]
pub struct Fp64DenseProjectedL2;

impl_catalog_family!(
    Fp128DenseProjectedL2,
    fp128::Dense,
    "fp128_dense_projected_l2",
    ring_dimension_schedule = with_outer_opening_ring_dimensions(
        <fp128::Dense as CommitmentConfig>::RING_DIMENSION_SCHEDULE,
        &FP128_OUTER_OPENING_RING_DIMENSIONS,
    ),
    terminal_response_policy = TerminalResponsePolicyId::I32CellsSearchedRiceV1,
    projected_l2_placement = Some(every_level(
        &FP128_OUTER_OPENING_RING_DIMENSIONS,
        PROJECTED_OPENING_BASIS_RANGE
    )),
);

impl_catalog_family!(
    Fp128OneHotProjectedL2,
    fp128::OneHot,
    "fp128_onehot_projected_l2",
    ring_dimension_schedule = with_outer_opening_ring_dimensions(
        <fp128::OneHot as CommitmentConfig>::RING_DIMENSION_SCHEDULE,
        &FP128_OUTER_OPENING_RING_DIMENSIONS,
    ),
    terminal_response_policy = TerminalResponsePolicyId::I32CellsSearchedRiceV1,
    projected_l2_placement = Some(every_level(&[32, 128], PROJECTED_OPENING_BASIS_RANGE)),
);

impl_catalog_family!(
    Fp64DenseProjectedL2,
    fp64::Dense,
    "fp64_dense_projected_l2",
    ring_dimension_schedule = with_outer_opening_ring_dimensions(
        <fp64::Dense as CommitmentConfig>::RING_DIMENSION_SCHEDULE,
        &FP64_OUTER_OPENING_RING_DIMENSIONS,
    ),
    terminal_response_policy = TerminalResponsePolicyId::I32CellsSearchedRiceV1,
    projected_l2_placement = Some(every_level(
        &FP64_OUTER_OPENING_RING_DIMENSIONS,
        <fp64::Dense as CommitmentConfig>::opening_basis_range(),
    )),
);
