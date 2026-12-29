//! Offline schedule planner for the Akita polynomial commitment scheme.
//!
//! This crate is a **pure, `Cfg`-free DP library**. The DP entry point
//! is [`find_schedule`], which runs a dynamic program to optimize a schedule
//! lookup key under its catalog-bound selection policy. Root precommit opening
//! products above 256 are sized exhaustively and retain the 256 assignments with
//! the smallest combined next witness in each fixed root context.
//! [`find_adapted_schedule`] is the fast path for adding exact precommitted
//! producers to an approved scalar row while retaining its structural schedule
//! skeleton; it falls back to [`find_schedule`] when that skeleton is
//! infeasible.
//! Every per-preset input is carried by the plain-value [`PlannerPolicy`] plus a `ring_challenge_config` /
//! ring-challenge closure, so the planner names no `CommitmentConfig`
//! types and depends only on `akita-schedules` / `akita-types` /
//! `akita-challenges` / `akita-error`.
//! Scalar and mixed-D planning are selected internally by the grouped gate from
//! the policy-bound ring-dimension domain.
//!
//! With the `catalog-gen` feature enabled, this crate also owns the offline
//! artifact-family list and `gen_schedule_artifacts` binary. That feature
//! is allowed to name `akita-config` presets; normal planner use remains
//! preset-free.

pub use akita_schedules::{
    ChunkedWitnessCfg, DecompositionParams, PlannerCostModelId, PlannerPolicy,
    RecursiveSetupSearchPolicy, RecursiveSplitSearchPolicy, RingDimensionSchedule,
    SelectionPolicyId, SelectiveL2ResponseModelId, SisModulusProfileId, SisSecurityPolicyId,
    DEFAULT_SIS_SECURITY_POLICY,
};

mod diagnostics;
pub mod emit;
#[cfg(feature = "catalog-gen")]
pub mod generated_families;
/// Extension seam: opt-in native-root suffix planning; <https://github.com/LayerZero-Labs/akita/issues/285>.
#[cfg(feature = "binary")]
pub mod native_root;
mod planner;
mod policy;
/// Extension seam: opt-in binary plane pricing; <https://github.com/LayerZero-Labs/akita/issues/285>.
#[cfg(feature = "binary")]
pub mod prime_planes;
mod projected_l2_priors;
mod response_model;
mod root_setup;
pub mod schedule_params;

pub use akita_schedules::policy_digest;
pub use emit::{
    publish_artifact_outputs, render_schedule_artifact_outputs_with_validation, ArtifactOutput,
    EmitSpec, MaterializationDiagnostics,
};
pub use planner::{find_adapted_schedule, find_schedule};
#[cfg(feature = "test-support")]
pub use planner::{
    find_schedule_for_test_relation_mode, find_schedule_with_required_projected_l2_level,
};
#[cfg(feature = "catalog-gen")]
pub use planner::{find_schedule_replaying, find_schedule_with_objective, SelectedObjective};
pub use policy::InnerBasisSource;
pub use projected_l2_priors::GUIDED_OUTER_OPENING_RING_DIMS;
#[cfg(feature = "catalog-gen")]
pub use projected_l2_priors::{
    projected_l2_guidance, render_projected_l2_prior, render_projected_l2_priors,
};
pub use root_setup::find_schedule_with_root_setup_mode;
pub use schedule_params::suffix_opening_layout;
#[cfg(feature = "test-support")]
pub use schedule_params::ProjectedL2Suffix;
#[cfg(feature = "test-support")]
pub use schedule_params::TestRelationModeFilter;
pub use schedule_params::{FieldDigits, ProjectedL2Replay, ReplayLevel, ReplayOpening, ReplayRoot};

/// Whether the build carries `akita-params/projected-l2`, which the
/// projected-L2 tests need and the planner has no feature of its own for:
/// [`akita_params::TerminalResponsePolicyId::validate`] refuses the `I32`
/// policy exactly without it. A test that probes this way still fails when
/// the build plans projected-L2 levels but refuses its placement.
#[cfg(test)]
fn projected_l2_build() -> bool {
    akita_params::TerminalResponsePolicyId::I32CellsSearchedRiceV1
        .validate()
        .is_ok()
}
