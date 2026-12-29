use super::*;
use akita_config::proof_optimized::fp128::{Dense, OneHot, OneHotMultiChunkW2R3};
use akita_config::{policy_of, CommitmentConfig};
use akita_params::{
    ChallengeFilter, ChunkedWitnessCfg, CommitmentPayloadMode, CommittedGroupBatchProfile,
    FoldSchedule, GadgetDigits, MultiChunkProfileId, OpeningMethod, ProjectedL2Levels,
    ProjectedL2Placement, ProjectedResponseDigits, ProverCapacity, WitnessConsumer,
    PROVER_CAPACITY,
};
use akita_schedules::ResolvedScheduleRow;
use std::sync::OnceLock;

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
    // forms alone, so every level keeps the policy's rings.
    for fold in std::iter::once(&schedule.root).chain(&schedule.recursive_folds) {
        let dims = fold.params.role_dims();
        assert!(
            Dense::B_RING_DIMENSIONS.contains(&dims.d_b())
                && Dense::D_RING_DIMENSIONS.contains(&dims.d_d()),
            "{dims:?}"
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

/// The dense schedule ending at its placed fold-2 level, its terminal reading
/// the level's witness, prices the terminal's A at the acceptance cap of that
/// witness's exact energy, which the audit recomputes from the schedule: the
/// row passes the schedule audit.
#[test]
fn a_terminal_reading_a_projected_level_is_priced_at_its_exact_cap() {
    if !plans_projected_levels() {
        return;
    }
    let policy = PlannerPolicy {
        terminal_response_policy: akita_params::TerminalResponsePolicyId::I32CellsSearchedRiceV1,
        ..dense_policy(Some(PLACEMENT))
    };
    let schedule = find_schedule_in_relation_order(
        &dense_key(16),
        Dense::committed_source_contract().unwrap(),
        &[],
        &policy,
        Dense::ring_challenge_config,
        ScheduleSearchOptions {
            projected_l2_route: ProjectedL2Route::Required(
                crate::schedule_params::ProjectedL2Suffix::Terminal,
            ),
            ..ScheduleSearchOptions::canonical()
        },
    )
    .unwrap()
    .schedule;
    assert_eq!(schedule.recursive_folds.len(), FOLD_LEVEL);
    assert!(schedule.recursive_folds[FOLD_LEVEL - 1]
        .params
        .projected_l2
        .is_some());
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
            opening_basis_range: (3, 6),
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

/// The W2R3 one-hot policy with a `Direct` projected-L2 level at fold 1,
/// which packs on two chunks.
fn w2r3_policy() -> PlannerPolicy {
    let mut policy = policy_of::<OneHotMultiChunkW2R3>(MultiChunkProfileId::W2R3.cfg());
    policy.projected_l2 = Some(ProjectedL2Placement {
        levels: ProjectedL2Levels::At {
            fold_level: 1,
            response_digits: ProjectedResponseDigits::Direct,
        },
        outer_opening_ring_dims: &[64],
        opening_basis_range: (3, 6),
    });
    policy
}

/// The schedule [`w2r3_policy`] plans for one `2^16` polynomial with its
/// projected-L2 level required; `None` when the build refuses the placement.
fn planned_w2r3() -> Option<&'static FoldSchedule> {
    static PLANNED: OnceLock<Option<FoldSchedule>> = OnceLock::new();
    PLANNED
        .get_or_init(|| {
            let planned = find_schedule_in_relation_order(
                &dense_key(16),
                OneHotMultiChunkW2R3::committed_source_contract().unwrap(),
                &[],
                &w2r3_policy(),
                OneHotMultiChunkW2R3::ring_challenge_config,
                ScheduleSearchOptions {
                    projected_l2_route: ProjectedL2Route::Required(
                        crate::schedule_params::ProjectedL2Suffix::Searched,
                    ),
                    ..ScheduleSearchOptions::canonical()
                },
            );
            if !plans_projected_levels() {
                assert!(matches!(planned, Err(AkitaError::UnsupportedSchedule(_))));
                return None;
            }
            Some(planned.unwrap().schedule)
        })
        .as_ref()
}

/// A `Direct` level at a two-chunk packed fold 1 plans: it draws the
/// certified production family at the packing subring `s = 256` and carries
/// one opening-radix response digit, so its witness outgrows the packed
/// cells, and the packed fold 2 reads it. The row passes the schedule audit.
#[test]
fn a_packed_projected_level_hands_a_wide_witness_to_a_packed_fold() {
    let Some(schedule) = planned_w2r3() else {
        return;
    };
    let level = &schedule.recursive_folds[0].params;
    assert_eq!(
        level.opening_method(),
        OpeningMethod::SubringCoefficientPacking {
            challenge_subring_dimension: 256
        }
    );
    assert_eq!(
        level.projected_l2.as_ref().unwrap().challenge_filter,
        ChallengeFilter::Unfiltered
    );
    assert_eq!(level.witness_chunk.num_chunks, 2);
    assert_eq!(level.payload_mode, CommitmentPayloadMode::Compressed);
    assert_eq!(
        level.projected_response_digits(),
        Some(GadgetDigits {
            log_basis: level.open().digits.log_basis,
            num_digits: 1,
        })
    );
    assert!(matches!(
        schedule.recursive_folds[1].params.opening_method(),
        OpeningMethod::SubringCoefficientPacking { .. }
    ));
    assert!(!schedule.witness_coeff_abs(1).unwrap().fits_packed());
    let profiles = CommittedGroupBatchProfile {
        final_group: schedule.root.params.own_group().profile,
        precommitteds: vec![],
    };
    ResolvedScheduleRow::try_new(profiles, schedule.clone(), &w2r3_policy()).unwrap();
}

/// The packed fold reading the level's wide witness needs a coefficient
/// packing kernel for wide cells, which the prover has; a prover with one for
/// packed cells only refuses the schedule there.
#[test]
fn a_wide_witness_needs_a_wide_coefficient_packing_kernel() {
    let Some(schedule) = planned_w2r3() else {
        return;
    };
    let extension_degree = w2r3_policy().claim_ext_degree;
    schedule
        .validate_fold_response_capacity(extension_degree, &PROVER_CAPACITY)
        .unwrap();
    let packed_only = ProverCapacity {
        packed_only_consumers: &[
            WitnessConsumer::DigitRange,
            WitnessConsumer::CoefficientPacking,
        ],
        ..PROVER_CAPACITY
    };
    match schedule.validate_fold_response_capacity(extension_degree, &packed_only) {
        Err(AkitaError::UnsupportedSchedule(message)) => {
            assert!(message.contains("CoefficientPacking reads"), "{message}");
        }
        other => panic!("{other:?}"),
    }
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
