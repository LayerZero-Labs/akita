use super::*;
use akita_config::{policy_of, proof_optimized::fp128::Dense, CommitmentConfig};
use akita_params::{
    ChunkedWitnessCfg, CommittedGroupBatchProfile, ProjectedL2Placement, PROVER_CAPACITY,
};
use akita_schedules::ResolvedScheduleRow;

const PLACEMENT: ProjectedL2Placement = ProjectedL2Placement {
    fold_level: 2,
    response_fold_digits: 2,
    response_log_basis: 8,
    outer_opening_ring_dims: &[32, 64, 128, 256],
};

fn dense_policy(placement: Option<ProjectedL2Placement>) -> PlannerPolicy {
    let mut policy = policy_of::<Dense>(ChunkedWitnessCfg::default_non_chunked());
    policy.projected_l2 = placement;
    policy
}

fn dense_key(num_vars: usize) -> ScheduleLookupKey {
    ScheduleLookupKey::single(PolynomialGroupLayout::singleton(num_vars))
}

/// Whether this build plans a projected-L2 level; without the
/// `projected-l2` feature the planner refuses a placement.
fn plans_projected_levels() -> bool {
    PLACEMENT
        .validate(dense_policy(None).sis_modulus_profile)
        .is_ok()
}

#[test]
fn a_required_projected_level_is_admitted_and_fits_the_prover() {
    let policy = dense_policy(Some(PLACEMENT));
    let planned = find_schedule_in_relation_order(
        &dense_key(16),
        Dense::committed_source_contract().unwrap(),
        &[],
        &policy,
        Dense::ring_challenge_config,
        ScheduleSearchOptions {
            projected_l2_route: crate::schedule_params::ProjectedL2Route::Required,
            ..ScheduleSearchOptions::canonical()
        },
    );
    if !plans_projected_levels() {
        assert!(matches!(planned, Err(AkitaError::InvalidSetup(_))));
        return;
    }
    let schedule = planned.unwrap().schedule;
    let levels: Vec<_> = std::iter::once(&schedule.root)
        .chain(&schedule.recursive_folds)
        .map(|fold| fold.params.projected_l2.is_some())
        .collect();
    assert_eq!(
        levels.iter().position(|&projected| projected),
        Some(PLACEMENT.fold_level),
        "{levels:?}"
    );
    assert_eq!(levels.iter().filter(|&&projected| projected).count(), 1);
    schedule
        .validate_fold_response_capacity(policy.claim_ext_degree, &PROVER_CAPACITY)
        .unwrap();
    let profiles = CommittedGroupBatchProfile {
        final_group: schedule.root.params.own_group().profile,
        precommitteds: vec![],
    };
    ResolvedScheduleRow::try_new(profiles, schedule, &policy).unwrap();
}

/// A placement offers routes beside the digit-range ones and never removes
/// one, so the planned proof is never longer than without it.
#[test]
fn opting_in_to_a_projected_level_never_lengthens_the_proof() {
    if !plans_projected_levels() {
        return;
    }
    let bytes = |placement| {
        find_schedule(
            &dense_key(18),
            Dense::committed_source_contract().unwrap(),
            &[],
            &dense_policy(placement),
            Dense::ring_challenge_config,
        )
        .unwrap()
        .estimate
        .estimated_proof_payload_bytes()
        .unwrap()
    };
    assert!(bytes(Some(PLACEMENT)) <= bytes(None));
}
