use super::*;
use akita_config::proof_optimized::fp128::{Dense, OneHot};
use akita_config::{policy_of, CommitmentConfig};
use akita_params::{
    ChunkedWitnessCfg, CommitmentPayloadMode, CommittedGroupBatchProfile, GadgetDigits,
    ProjectedL2Levels, ProjectedL2Placement, ProjectedResponseDigits,
};
use akita_schedules::ResolvedScheduleRow;

use crate::schedule_params::ProjectedL2Route;

const FOLD_LEVEL: usize = 2;

const PLACEMENT: ProjectedL2Placement = ProjectedL2Placement {
    levels: ProjectedL2Levels::At {
        fold_level: FOLD_LEVEL,
        response_digits: ProjectedResponseDigits::DigitNorm {
            fold_digits: 2,
            log_basis: 8,
        },
    },
    outer_opening_ring_dims: &[64, 128, 256],
    opening_basis_range: (3, 6),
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
/// `projected-l2` feature the planner refuses a placement. With it,
/// [`PLACEMENT`] must validate.
fn plans_projected_levels() -> bool {
    if !crate::projected_l2_build() {
        return false;
    }
    let policy = dense_policy(None);
    PLACEMENT
        .validate(policy.sis_modulus_profile, policy.sis_table_digest)
        .unwrap();
    true
}

/// The dense schedule with the placed fold-2 level required plans that level
/// on a compressed payload, which costs less there than a raw one, and passes
/// the schedule audit.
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
            projected_l2_route: ProjectedL2Route::Required(
                crate::schedule_params::ProjectedL2Suffix::Searched,
            ),
            ..ScheduleSearchOptions::canonical()
        },
    );
    if !plans_projected_levels() {
        assert!(matches!(planned, Err(AkitaError::UnsupportedSchedule(_))));
        return;
    }
    let schedule = planned.unwrap().schedule;
    let levels: Vec<_> = std::iter::once(&schedule.root)
        .chain(&schedule.recursive_folds)
        .map(|fold| fold.params.projected_l2.is_some())
        .collect();
    assert_eq!(
        levels.iter().position(|&projected| projected),
        Some(FOLD_LEVEL),
        "{levels:?}"
    );
    assert_eq!(levels.iter().filter(|&&projected| projected).count(), 1);
    // A placement's rings widen B and D for the placed level's projected-L2
    // forms and the levels after one that takes a ring outside the policy's
    // domain, so every level before the placed one keeps the policy's rings.
    for (level, fold) in std::iter::once(&schedule.root)
        .chain(&schedule.recursive_folds)
        .enumerate()
    {
        let dims = fold.params.role_dims();
        let admits = |domain: &[usize], ring: usize| {
            domain.contains(&ring)
                || (level >= FOLD_LEVEL && PLACEMENT.outer_opening_ring_dims.contains(&ring))
        };
        assert!(
            admits(&Dense::B_RING_DIMENSIONS, dims.d_b())
                && admits(&Dense::D_RING_DIMENSIONS, dims.d_d()),
            "{level}: {dims:?}"
        );
    }
    assert_eq!(
        schedule.recursive_folds[FOLD_LEVEL - 1].params.payload_mode,
        CommitmentPayloadMode::Compressed
    );
    let profiles = CommittedGroupBatchProfile {
        final_group: schedule.root.params.own_group().profile,
        precommitteds: vec![],
    };
    ResolvedScheduleRow::try_new(profiles, schedule, &policy).unwrap();
}

/// A placement only adds candidates, so the planned schedule needs no more
/// first direct setup and no more proof bytes than the one planned without
/// it, and is never worse under the policy's selection objective than the
/// best one with the placed level required, which shows the shape has a
/// projected-L2 candidate.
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
    let (projected, required) = plan(
        Some(PLACEMENT),
        ProjectedL2Route::Required(crate::schedule_params::ProjectedL2Suffix::Searched),
    );
    assert!(projected);
    // A placement prices norm-check work a policy without one does not
    // (`norm_check_work_elements`), so the plan without it is compared on the
    // coordinates both price alike.
    let setup_and_bytes = |objective| match objective {
        crate::schedule_params::CompleteObjectiveBound::SetupFirst {
            first_direct_setup_capacity,
            proof_bytes,
            ..
        } => (first_direct_setup_capacity, proof_bytes),
        other => panic!("a setup-first objective, not {other:?}"),
    };
    assert!(
        setup_and_bytes(opted_in) <= setup_and_bytes(opted_out),
        "{opted_in:?} > {opted_out:?}"
    );
    assert!(opted_in <= required, "{opted_in:?} > {required:?}");
}

/// An every-level placement plans a schedule whose levels take their
/// projected-L2 forms. At 8 variables, one radix and one ring, that schedule
/// needs no more setup than the one planned without a placement and is no
/// worse under the policy's selection objective (a projected-L2 root on half
/// the first direct setup), and the search takes well under a second.
#[test]
fn an_every_level_placement_never_worsens_the_objective() {
    if !plans_projected_levels() {
        return;
    }
    let plan = |placement| {
        let policy = dense_policy(placement);
        let (planned, diagnostics) = crate::diagnostics::capture(true, || {
            find_schedule_in_relation_order(
                &dense_key(8),
                Dense::committed_source_contract().unwrap(),
                &[],
                &policy,
                Dense::ring_challenge_config,
                ScheduleSearchOptions::canonical(),
            )
        });
        let objective = diagnostics.unwrap().selected_objective(&policy).unwrap();
        (planned.unwrap(), objective)
    };
    let (opted_out, opted_out_objective) = plan(None);
    let (every, every_objective) = plan(Some(ProjectedL2Placement {
        levels: ProjectedL2Levels::Every,
        outer_opening_ring_dims: &[64],
        opening_basis_range: (4, 4),
    }));
    assert!(every.schedule.has_projected_l2_level());
    assert!(
        every.estimate.estimated_num_setup_field_elements
            <= opted_out.estimate.estimated_num_setup_field_elements
    );
    assert!(
        every_objective <= opted_out_objective,
        "{every_objective:?} > {opted_out_objective:?}"
    );
}

/// A `Direct` level's response cells hold whole response coefficients, so
/// the dense fold after a fold-2 `Direct` level at 16 variables takes three
/// radix-32 fold digits. The audit refuses the schedule with two: their
/// reach falls below the response floor of the witness the fold reads.
#[test]
fn the_audit_refuses_a_fold_below_its_projected_source_floor() {
    if !plans_projected_levels() {
        return;
    }
    let direct = ProjectedL2Placement {
        levels: ProjectedL2Levels::At {
            fold_level: FOLD_LEVEL,
            response_digits: ProjectedResponseDigits::Direct,
        },
        ..PLACEMENT
    };
    let policy = dense_policy(Some(direct));
    let mut schedule = find_schedule_in_relation_order(
        &dense_key(16),
        Dense::committed_source_contract().unwrap(),
        &[],
        &policy,
        Dense::ring_challenge_config,
        ScheduleSearchOptions {
            projected_l2_route: ProjectedL2Route::Required(
                crate::schedule_params::ProjectedL2Suffix::Searched,
            ),
            ..ScheduleSearchOptions::canonical()
        },
    )
    .unwrap()
    .schedule;
    let profiles = CommittedGroupBatchProfile {
        final_group: schedule.root.params.own_group().profile,
        precommitteds: vec![],
    };
    let successor = &schedule.recursive_folds[FOLD_LEVEL].params;
    assert_eq!(
        (
            successor.open().digits.log_basis,
            successor.num_digits_fold()
        ),
        (5, 3)
    );
    ResolvedScheduleRow::try_new(profiles.clone(), schedule.clone(), &policy).unwrap();
    schedule.recursive_folds[FOLD_LEVEL]
        .params
        .own_group_mut()
        .opening
        .num_digits_fold = 2;
    let error = ResolvedScheduleRow::try_new(profiles, schedule, &policy).unwrap_err();
    assert!(error.to_string().contains("response floor"), "{error}");
}

/// The one-hot schedule with a `Direct` projected-L2 root required plans
/// that root on a compressed payload as its one projected-L2 level, with B
/// and D searched down to ring dimension 32, passes the schedule audit, and
/// passes the prover admission the planner runs on the root's witness.
#[test]
fn a_required_projected_root_is_admitted_and_fits_the_prover() {
    if !crate::projected_l2_build() {
        return;
    }
    let mut policy = policy_of::<OneHot>(ChunkedWitnessCfg::default_non_chunked());
    let rings = &mut policy.ring_dimension_schedule;
    rings.potential_b_dimensions = &[32, 64, 128];
    rings.potential_d_dimensions = &[32, 64, 128];
    policy.sis_table_digest = rings.sis_table_digest();
    let placement = ProjectedL2Placement {
        levels: ProjectedL2Levels::At {
            fold_level: 0,
            response_digits: ProjectedResponseDigits::Direct,
        },
        outer_opening_ring_dims: &[32],
        opening_basis_range: OneHot::opening_basis_range(),
    };
    placement
        .validate(policy.sis_modulus_profile, policy.sis_table_digest)
        .unwrap();
    policy.projected_l2 = Some(placement);
    let schedule = find_schedule_in_relation_order(
        &dense_key(16),
        OneHot::committed_source_contract().unwrap(),
        &[],
        &policy,
        OneHot::ring_challenge_config,
        ScheduleSearchOptions {
            projected_l2_route: ProjectedL2Route::Required(
                crate::schedule_params::ProjectedL2Suffix::Searched,
            ),
            ..ScheduleSearchOptions::canonical()
        },
    )
    .unwrap()
    .schedule;
    let root = &schedule.root.params;
    assert_eq!(root.payload_mode, CommitmentPayloadMode::Compressed);
    assert_eq!(
        root.projected_response_digits(),
        Some(GadgetDigits {
            log_basis: root.open().digits.log_basis,
            num_digits: 1,
        })
    );
    assert!(schedule
        .recursive_folds
        .iter()
        .all(|fold| fold.params.projected_l2.is_none()));
    let profiles = CommittedGroupBatchProfile {
        final_group: root.own_group().profile,
        precommitteds: vec![],
    };
    ResolvedScheduleRow::try_new(profiles, schedule, &policy).unwrap();
}
