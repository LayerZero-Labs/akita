use super::*;
use akita_config::{policy_of, proof_optimized::fp128::Dense, CommitmentConfig};
use akita_params::{
    ChunkedWitnessCfg, CommittedGroupBatchProfile, ProjectedL2Placement, ProjectedResponseDigits,
    PROVER_CAPACITY,
};
use akita_schedules::ResolvedScheduleRow;

use crate::schedule_params::ProjectedL2Route;

const PLACEMENT: ProjectedL2Placement = ProjectedL2Placement {
    fold_level: 2,
    response_digits: ProjectedResponseDigits::DigitNorm {
        fold_digits: 2,
        log_basis: 8,
    },
    outer_opening_ring_dims: &[64, 128, 256],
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
    let policy = dense_policy(None);
    PLACEMENT
        .validate(policy.sis_modulus_profile, policy.sis_table_digest)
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
            projected_l2_route: ProjectedL2Route::Required,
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

/// A placement only adds candidates, so the planned schedule is never worse
/// under the policy's selection objective than the one planned without it,
/// nor than the best one with the placed level required, which shows the
/// shape has a projected-L2 candidate.
#[test]
fn opting_in_to_a_projected_level_never_worsens_the_objective() {
    if !plans_projected_levels() {
        return;
    }
    let plan = |placement, projected_l2_route| {
        let policy = dense_policy(placement);
        let (planned, diagnostics) = crate::diagnostics::capture(true, || {
            find_schedule_in_relation_order(
                &dense_key(18),
                Dense::committed_source_contract().unwrap(),
                &[],
                &policy,
                Dense::ring_challenge_config,
                ScheduleSearchOptions {
                    projected_l2_route,
                    ..ScheduleSearchOptions::canonical()
                },
            )
        });
        let objective = diagnostics.unwrap().selected_objective(&policy).unwrap();
        (
            planned.unwrap().schedule.has_projected_l2_level(),
            objective,
        )
    };
    let (_, opted_out) = plan(None, ProjectedL2Route::Offered);
    let (_, opted_in) = plan(Some(PLACEMENT), ProjectedL2Route::Offered);
    let (projected, required) = plan(Some(PLACEMENT), ProjectedL2Route::Required);
    assert!(projected);
    assert!(opted_in <= opted_out, "{opted_in:?} > {opted_out:?}");
    assert!(opted_in <= required, "{opted_in:?} > {required:?}");
}

/// A placement whose response digits reach past the widest witness cell has
/// no projected-L2 form the prover admits, so the planner keeps the
/// digit-range level there.
#[test]
fn a_placement_the_prover_cannot_hold_falls_back_to_digit_range() {
    if !plans_projected_levels() {
        return;
    }
    let placement = ProjectedL2Placement {
        response_digits: ProjectedResponseDigits::DigitNorm {
            fold_digits: 2,
            log_basis: 16,
        },
        ..PLACEMENT
    };
    let planned = find_schedule(
        &dense_key(16),
        Dense::committed_source_contract().unwrap(),
        &[],
        &dense_policy(Some(placement)),
        Dense::ring_challenge_config,
    )
    .unwrap();
    assert!(!planned.schedule.has_projected_l2_level());
}
