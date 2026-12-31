//! A replay after the policy's root ([`crate::ReplayRoot::PolicyRoot`])
//! plans the root the policy plans without its placement, a resolved root
//! that is none of the search's candidates is refused, and a replayed level
//! on a B or D ring the policy does not offer is refused before the search.

use super::*;
use akita_config::proof_optimized::fp128::OneHot;
use akita_config::{policy_of, CommitmentConfig};
use akita_params::{
    ChallengeFilter, ChunkedWitnessCfg, CommitmentPayloadMode, CommitmentRingDims,
    ProjectedL2Levels, ProjectedL2Placement, ProjectedResponseDigits,
};

use crate::schedule_params::{ResolvedReplay, ResolvedRoot};
use crate::{ProjectedL2Replay, ReplayLevel, ReplayOpening, ReplayRoot};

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

const AFTER_POLICY_ROOT: ProjectedL2Replay<'static> = ProjectedL2Replay {
    root: ReplayRoot::PolicyRoot,
    levels: &[],
    terminal_ring_dimension: None,
};

#[test]
fn a_policy_root_replay_takes_the_root_the_policy_plans_without_its_placement() {
    let policy = every_level_policy();
    let opted_out = opted_out_schedule(&policy, 12);
    assert!(opted_out.root.params.projected_l2.is_none());
    let (planned, _) = find_schedule_replaying(
        &key(12),
        OneHot::committed_source_contract().unwrap(),
        &policy,
        OneHot::ring_challenge_config,
        &AFTER_POLICY_ROOT,
    )
    .unwrap();
    assert_eq!(planned.schedule.root.params, opted_out.root.params);
}

#[test]
fn a_policy_root_outside_the_candidates_is_refused() {
    let policy = every_level_policy();
    let other = opted_out_schedule(&policy, 14);
    let resolved = ResolvedReplay {
        root: ResolvedRoot::Policy(&other.root.params),
        levels: AFTER_POLICY_ROOT.levels,
        terminal_ring_dimension: AFTER_POLICY_ROOT.terminal_ring_dimension,
    };
    let planned = find_schedule_in_relation_order(
        &key(12),
        OneHot::committed_source_contract().unwrap(),
        &[],
        &policy,
        OneHot::ring_challenge_config,
        ScheduleSearchOptions {
            projected_l2_replay: Some(&resolved),
            ..ScheduleSearchOptions::canonical()
        },
    );
    assert!(matches!(planned, Err(AkitaError::UnsupportedSchedule(_))));
}

#[test]
fn a_policy_root_replay_refuses_a_level_on_a_ring_the_policy_does_not_offer() {
    let level = ReplayLevel {
        log_basis_open: 4,
        log_basis_inner: None,
        response_digits: Some(ProjectedResponseDigits::Direct),
        dimensions: CommitmentRingDims {
            inner: 64,
            outer: 32,
            opening: 64,
        },
        positions_per_block: None,
        opening: ReplayOpening::Any,
        challenge_filter: Some(ChallengeFilter::Unfiltered),
        payload_mode: CommitmentPayloadMode::Raw,
    };
    let refused = find_schedule_replaying(
        &key(12),
        OneHot::committed_source_contract().unwrap(),
        &every_level_policy(),
        OneHot::ring_challenge_config,
        &ProjectedL2Replay {
            levels: &[level],
            ..AFTER_POLICY_ROOT
        },
    );
    assert!(matches!(
        refused,
        Err(AkitaError::InvalidInput(message)) if message.contains("replayed level 0")
    ));
}
