use super::*;
use crate::planner::{find_schedule_in_relation_order, ScheduleSearchOptions};
use crate::schedule_params::CompleteObjectiveBound;
use akita_config::proof_optimized::{fp128, fp128::Dense, fp64};
use akita_config::{policy_of, CommitmentConfig};
use akita_params::{
    digest_descriptor_bytes, ChunkedWitnessCfg, CommitmentRingDims, CommittedGroupBatchProfile,
    PolynomialGroupLayout, ProjectedL2Placement, RingRelationMode, ScheduleLookupKey,
};
use akita_schedules::ResolvedScheduleRow;

/// The largest prior the guided equality test replans: the bounded full
/// search takes seconds there in release builds.
const EQUALITY_MAX_NUM_VARS: usize = 11;

/// `Cfg`'s policy with `levels` placed at the priors' rings and
/// `setup_field_budget`.
fn policy<Cfg: CommitmentConfig>(
    levels: Option<ProjectedL2Levels>,
    setup_field_budget: Option<usize>,
) -> PlannerPolicy {
    let mut policy = policy_of::<Cfg>(ChunkedWitnessCfg::default_non_chunked());
    policy.projected_l2 = levels.map(|levels| ProjectedL2Placement {
        levels,
        outer_opening_ring_dims: GUIDED_OUTER_OPENING_RING_DIMS,
        opening_basis_range: (3, 6),
    });
    policy.setup_field_budget = setup_field_budget;
    policy
}

fn guided_policy() -> PlannerPolicy {
    policy::<Dense>(Some(ProjectedL2Levels::Guided), None)
}

/// Whether `prior` is a shape of `Cfg`'s field and source.
fn is_prior_of<Cfg: CommitmentConfig>(prior: &ProjectedL2Prior) -> bool {
    let source = Cfg::committed_source_contract().unwrap();
    prior.field == Cfg::sis_modulus_profile()
        && prior.source == source.class()
        && prior.log_commit_bound == source.decomposition().log_commit_bound
}

struct Planned {
    schedule: akita_params::FoldSchedule,
    objective: CompleteObjectiveBound,
}

impl Planned {
    fn digest(&self) -> String {
        digest_descriptor_bytes(&self.schedule.canonical_descriptor_bytes())
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }
}

fn plan<Cfg: CommitmentConfig>(policy: &PlannerPolicy, num_vars: usize) -> Planned {
    let (planned, diagnostics) = crate::diagnostics::capture(true, || {
        find_schedule_in_relation_order(
            &ScheduleLookupKey::single(PolynomialGroupLayout::singleton(num_vars)),
            Cfg::committed_source_contract().unwrap(),
            &[],
            policy,
            Cfg::ring_challenge_config,
            ScheduleSearchOptions::canonical(),
        )
    });
    Planned {
        schedule: planned.unwrap().schedule,
        objective: diagnostics.unwrap().selected_objective(policy).unwrap(),
    }
}

/// Replan `Cfg`'s priors up to [`EQUALITY_MAX_NUM_VARS`] variables without
/// a placement, by the bounded full search and guided; returns how many.
fn replan_priors<Cfg: CommitmentConfig>() -> usize {
    let mut replanned = 0;
    for prior in table::PRIORS
        .iter()
        .filter(|prior| is_prior_of::<Cfg>(prior) && prior.num_vars <= EQUALITY_MAX_NUM_VARS)
    {
        let num_vars = prior.num_vars;
        let reference = prior.reference;
        let CompleteObjectiveBound::SetupFirst {
            setup_field_elements: budget,
            ..
        } = plan::<Cfg>(&policy::<Cfg>(None, None), num_vars).objective
        else {
            panic!("a setup-first policy selected another objective");
        };
        assert_eq!(budget, reference.setup_field_budget, "{num_vars} variables");
        let budgeted = plan::<Cfg>(
            &policy::<Cfg>(Some(ProjectedL2Levels::Full), Some(budget)),
            num_vars,
        );
        let guided_policy = policy::<Cfg>(Some(ProjectedL2Levels::Guided), None);
        let guided = plan::<Cfg>(&guided_policy, num_vars);
        assert_eq!(guided.digest(), budgeted.digest(), "{num_vars} variables");
        assert_eq!(guided.objective, budgeted.objective, "{num_vars} variables");
        assert_eq!(
            guided.digest(),
            reference.descriptor_digest,
            "{num_vars} variables"
        );
        assert_eq!(
            guided.objective,
            CompleteObjectiveBound::SetupFirst {
                first_direct_setup_capacity: reference.first_direct_setup_capacity,
                exact_score: reference.exact_score,
                proof_bytes: reference.proof_bytes,
                setup_field_elements: reference.setup_field_elements,
            },
            "{num_vars} variables"
        );
        assert_eq!(prior_levels(&guided.schedule), prior.levels);
        let profiles = CommittedGroupBatchProfile {
            final_group: guided.schedule.root.params.own_group().profile,
            precommitteds: vec![],
        };
        ResolvedScheduleRow::try_new(profiles, guided.schedule, &guided_policy).unwrap();
        replanned += 1;
    }
    replanned
}

/// On every prior small enough to replan, the guided search selects the
/// bounded full search's schedule, the prior's, and the schedule passes the
/// audit.
#[test]
fn guided_plans_the_budgeted_full_schedule() {
    if !crate::projected_l2_build() {
        return;
    }
    let replanned = replan_priors::<fp128::Dense>()
        + replan_priors::<fp128::OneHot>()
        + replan_priors::<fp64::Dense>()
        + replan_priors::<fp64::OneHot>();
    assert!(replanned > 0);
}

/// A policy change forces the priors' regeneration.
#[test]
fn every_prior_was_planned_under_its_configuration_policy() {
    let signature = |policy: PlannerPolicy| prior_policy_signature(&policy).unwrap();
    let configurations = [
        (
            is_prior_of::<fp128::Dense> as fn(&ProjectedL2Prior) -> bool,
            signature(policy::<fp128::Dense>(
                Some(ProjectedL2Levels::Guided),
                None,
            )),
        ),
        (
            is_prior_of::<fp128::OneHot>,
            signature(policy::<fp128::OneHot>(
                Some(ProjectedL2Levels::Guided),
                None,
            )),
        ),
        (
            is_prior_of::<fp64::Dense>,
            signature(policy::<fp64::Dense>(Some(ProjectedL2Levels::Guided), None)),
        ),
        (
            is_prior_of::<fp64::OneHot>,
            signature(policy::<fp64::OneHot>(
                Some(ProjectedL2Levels::Guided),
                None,
            )),
        ),
    ];
    for prior in table::PRIORS {
        let (_, signature) = configurations
            .iter()
            .find(|(is_prior_of, _)| is_prior_of(prior))
            .unwrap_or_else(|| panic!("no configuration for {prior:?}"));
        assert_eq!(prior.policy_signature, signature, "{prior:?}");
    }
}

fn prior(
    field: SisModulusProfileId,
    num_vars: usize,
    policy_signature: &'static str,
    levels: &'static [PriorLevel],
) -> ProjectedL2Prior {
    let source = Dense::committed_source_contract().unwrap();
    ProjectedL2Prior {
        field,
        source: source.class(),
        log_commit_bound: source.decomposition().log_commit_bound,
        num_vars,
        policy_signature,
        levels,
        reference: PriorReference {
            setup_field_budget: 0,
            descriptor_digest: "",
            first_direct_setup_capacity: 0,
            setup_field_elements: 0,
            exact_score: 0,
            proof_bytes: 0,
        },
    }
}

#[test]
fn a_guided_shape_takes_its_prior_then_its_neighbours_then_the_generic_forms() {
    let policy = guided_policy();
    let source = Dense::committed_source_contract().unwrap();
    let signature: &'static str =
        Box::leak(prior_policy_signature(&policy).unwrap().into_boxed_str());
    let split = ProjectedSplit {
        log_basis_open: 6,
        dimensions: CommitmentRingDims {
            inner: 128,
            outer: 64,
            opening: 64,
        },
        positions_per_block: 256,
        relation_mode: RingRelationMode::QuotientLift,
    };
    let digit_norm = |fold_digits, log_basis| ProjectedResponseDigits::DigitNorm {
        fold_digits,
        log_basis,
    };
    let level = |fold_level, response_digits| PriorLevel {
        fold_level,
        response_digits,
        split,
    };
    let at_12: &'static [PriorLevel] =
        Box::leak(Box::new([level(2, ProjectedResponseDigits::Direct)]));
    let at_16: &'static [PriorLevel] = Box::leak(Box::new([level(3, digit_norm(2, 8))]));
    let other_field: &'static [PriorLevel] = Box::leak(Box::new([level(2, digit_norm(4, 4))]));
    let field = policy.sis_modulus_profile;
    let other = match field {
        SisModulusProfileId::Q64Offset59 => SisModulusProfileId::Q32Offset99,
        _ => SisModulusProfileId::Q64Offset59,
    };
    let priors = [
        prior(field, 12, signature, at_12),
        prior(field, 16, signature, at_16),
        prior(other, 14, "another policy", other_field),
        prior(field, 30, signature, &[]),
    ];
    let forms = |num_vars| guided_forms_from(&priors, &policy, source, num_vars).unwrap();
    let every = |fold_level, response_digits| GuidedForm {
        fold_level,
        response_digits,
        splits: ProjectedSplits::Every,
    };
    let direct = ProjectedResponseDigits::Direct;

    assert_eq!(
        forms(12),
        (
            GuidedRule::Measured,
            vec![GuidedForm {
                fold_level: 2,
                response_digits: direct,
                splits: ProjectedSplits::Only(split),
            }]
        )
    );
    // The field and source's two priors tie at one level each, so both
    // digits are its most frequent; the direct route comes first.
    assert_eq!(
        forms(14),
        (
            GuidedRule::Neighbours {
                below: Some(12),
                above: Some(16),
            },
            vec![
                every(1, direct),
                every(1, digit_norm(2, 8)),
                every(2, direct),
                every(2, digit_norm(2, 8)),
                every(3, direct),
                every(3, digit_norm(2, 8)),
                every(4, digit_norm(2, 8)),
                every(4, direct),
            ]
        )
    );
    assert_eq!(
        forms(19),
        (
            GuidedRule::Neighbours {
                below: Some(16),
                above: None,
            },
            vec![
                every(2, digit_norm(2, 8)),
                every(2, direct),
                every(3, digit_norm(2, 8)),
                every(3, direct),
                every(4, digit_norm(2, 8)),
                every(4, direct),
            ]
        )
    );
    // Every prior's digits tie once; the two most frequent are the direct
    // route and the fewer digits.
    assert_eq!(
        forms(21),
        (
            GuidedRule::Generic,
            vec![
                every(2, direct),
                every(2, digit_norm(2, 8)),
                every(3, direct),
                every(3, digit_norm(2, 8)),
            ]
        )
    );
    // A neighbour without a level leaves the generic forms alone.
    assert_eq!(
        forms(31),
        (
            GuidedRule::Neighbours {
                below: Some(30),
                above: None,
            },
            vec![
                every(2, direct),
                every(2, digit_norm(2, 8)),
                every(3, direct),
                every(3, digit_norm(2, 8)),
            ]
        )
    );

    let stale = [prior(field, 12, "another policy", at_12)];
    assert!(matches!(
        guided_forms_from(&stale, &policy, source, 20),
        Err(AkitaError::InvalidSetup(_))
    ));
}
