use super::*;
use akita_config::{policy_of, proof_optimized::fp128::Dense, CommitmentConfig};
use akita_params::{
    ChunkedWitnessCfg, CommittedGroupBatchProfile, ProjectedL2Levels, ProjectedL2Placement,
    ProjectedResponseDigits,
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
    // forms alone, so every level keeps the policy's rings.
    for fold in std::iter::once(&schedule.root).chain(&schedule.recursive_folds) {
        let dims = fold.params.role_dims();
        assert!(
            Dense::B_RING_DIMENSIONS.contains(&dims.d_b())
                && Dense::D_RING_DIMENSIONS.contains(&dims.d_d()),
            "{dims:?}"
        );
    }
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
    let (projected, required) = plan(
        Some(PLACEMENT),
        ProjectedL2Route::Required(crate::schedule_params::ProjectedL2Suffix::Searched),
    );
    assert!(projected);
    assert!(opted_in <= opted_out, "{opted_in:?} > {opted_out:?}");
    assert!(opted_in <= required, "{opted_in:?} > {required:?}");
}

/// The guided search's second search, started from the memo its opted-out
/// search left, plans the schedule it plans from a fresh memo, and does
/// reuse some states.
#[test]
fn the_guided_search_reuses_only_states_it_would_repeat() {
    use crate::schedule_params::{GuidedForm, ProjectedL2Offer, ProjectedSplits, ScheduleMemo};
    use akita_config::proof_optimized::fp64;
    if !plans_projected_levels() {
        return;
    }
    fn second_searches<Cfg: CommitmentConfig>(num_vars: usize) -> [String; 2] {
        let mut policy = policy_of::<Cfg>(ChunkedWitnessCfg::default_non_chunked());
        let key = dense_key(num_vars);
        let source = Cfg::committed_source_contract().unwrap();
        let search = |policy: &PlannerPolicy, offer, memo| {
            search_schedule(
                &key,
                source,
                &[],
                policy,
                &Cfg::ring_challenge_config,
                ScheduleSearchOptions::canonical(),
                offer,
                memo,
            )
            .unwrap()
        };
        let (opted_out, memo) = search(&policy, None, ScheduleMemo::new());
        let setup_field_budget = opted_out.estimate.estimated_num_setup_field_elements;
        policy.projected_l2 = Some(ProjectedL2Placement {
            levels: ProjectedL2Levels::Guided,
            outer_opening_ring_dims: &[64, 128, 256],
        });
        policy.setup_field_budget = Some(setup_field_budget);
        let forms = [2, 3].map(|fold_level| GuidedForm {
            fold_level,
            response_digits: ProjectedResponseDigits::Direct,
            splits: ProjectedSplits::Every,
        });
        let reused_memo = memo.reusable_under(setup_field_budget, 3);
        assert!(reused_memo.len() > 0);
        [reused_memo, ScheduleMemo::new()].map(|memo| {
            let (planned, _) = search(&policy, Some(ProjectedL2Offer::Guided(&forms)), memo);
            akita_params::digest_descriptor_bytes(&planned.schedule.canonical_descriptor_bytes())
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect()
        })
    }
    let [reused, fresh] = second_searches::<fp64::Dense>(10);
    assert_eq!(reused, fresh);
    let [reused, fresh] = second_searches::<Dense>(10);
    assert_eq!(reused, fresh);
}
