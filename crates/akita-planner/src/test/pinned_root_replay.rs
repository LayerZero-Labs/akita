//! A replay that pins its root ([`crate::ReplayRoot::Pinned`]) plans that
//! root exactly, and refuses a root that is none of the search's candidates.

use super::*;
use akita_config::proof_optimized::fp128::OneHot;
use akita_config::{policy_of, CommitmentConfig};
use akita_params::{ChunkedWitnessCfg, ProjectedL2Levels, ProjectedL2Placement};

use crate::{ProjectedL2Replay, ReplayRoot};

/// The one-hot preset's policy with a placement at every level, B and D on 64.
fn every_level_policy() -> PlannerPolicy {
    let mut policy = policy_of::<OneHot>(ChunkedWitnessCfg::default_non_chunked());
    policy.projected_l2 = Some(ProjectedL2Placement {
        levels: ProjectedL2Levels::Every,
        outer_opening_ring_dims: &[64],
        opening_basis_range: (3, 6),
    });
    policy
}

fn key(num_vars: usize) -> ScheduleLookupKey {
    ScheduleLookupKey::single(PolynomialGroupLayout::singleton(num_vars))
}

/// The schedule the policy plans for `num_vars` without its placement.
fn opted_out_schedule(policy: &PlannerPolicy, num_vars: usize) -> akita_params::FoldSchedule {
    find_schedule(
        &key(num_vars),
        OneHot::committed_source_contract().unwrap(),
        &[],
        &PlannerPolicy {
            projected_l2: None,
            ..*policy
        },
        OneHot::ring_challenge_config,
    )
    .unwrap()
    .schedule
}

fn replay_pinned(
    policy: &PlannerPolicy,
    num_vars: usize,
    root: &akita_params::CommittedGroupParams,
) -> Result<PlannedFoldSchedule, AkitaError> {
    find_schedule_replaying(
        &key(num_vars),
        OneHot::committed_source_contract().unwrap(),
        policy,
        OneHot::ring_challenge_config,
        &ProjectedL2Replay {
            root: ReplayRoot::Pinned(root),
            levels: &[],
            terminal_ring_dimension: None,
        },
    )
    .map(|(planned, _)| planned)
}

#[test]
fn a_pinned_root_replays_to_that_root() {
    let policy = every_level_policy();
    let shipped = opted_out_schedule(&policy, 12);
    assert!(shipped.root.params.projected_l2.is_none());
    let planned = replay_pinned(&policy, 12, &shipped.root.params).unwrap();
    assert_eq!(planned.schedule.root.params, shipped.root.params);
}

#[test]
fn a_pinned_root_outside_the_candidates_is_refused() {
    let policy = every_level_policy();
    let other = opted_out_schedule(&policy, 14);
    assert!(matches!(
        replay_pinned(&policy, 12, &other.root.params),
        Err(AkitaError::UnsupportedSchedule(_))
    ));
}
