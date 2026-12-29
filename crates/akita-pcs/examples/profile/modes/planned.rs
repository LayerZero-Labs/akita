//! Profile modes whose schedule the planner builds at runtime, in pairs at one
//! shape: an fp128 preset under its default policy (`*_planned`) and the same
//! preset with a projected-L2 level at [`PLACEMENT`] (`*_projected_l2`), the
//! projected L2 norm check (#538).
//!
//! Each mode declares its preset's catalog family in `workloads.json`, so
//! `scripts/check_profile_ci_features.sh` admits a CI shape only where that
//! family's checked-in catalog has a row; the schedule itself never comes from
//! that catalog. Planning is timed as `schedule_plan`, apart from setup, prove
//! and verify, and the `runtime schedule plan` event names the planner entry
//! and the projected level with its response digits.

use super::{fp128_prime_label, run_dense_mode, F};
use crate::report::{print_layout, report_timing};
use crate::workload::{onehot_k_for_num_vars, run_onehot};
use akita_config::proof_optimized::fp128;
use akita_config::{
    policy_of, validate_config_policy, CommitmentConfig, RingDimensionSchedule, RootRowBatching,
    TrustedScheduleCatalog, ValidatedScheduleCatalog,
};
use akita_error::AkitaError;
use akita_params::{
    ChunkedWitnessCfg, CommittedGroupBatchProfile, DecompositionParams, FoldSchedule,
    GroupCommitPhaseParams, PolynomialGroupLayout, ProjectedL2Levels, ProjectedL2Placement,
    ProjectedResponseDigits, ScheduleLookupKey, SisModulusProfileId,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_planner::{ProjectedL2Suffix, TestRelationModeFilter};
use std::marker::PhantomData;
use std::time::Instant;

/// The placement of `crates/akita-pcs/tests/projected_l2_e2e.rs`: fold level
/// 2, two response digits of radix `2^8` on the digit-norm route, and B and D
/// rings 64, 128 and 256 for the level's projected-L2 forms.
const PLACEMENT: ProjectedL2Placement = ProjectedL2Placement {
    levels: ProjectedL2Levels::At {
        fold_level: 2,
        response_digits: ProjectedResponseDigits::DigitNorm {
            fold_digits: 2,
            log_basis: 8,
        },
    },
    outer_opening_ring_dims: &[64, 128, 256],
    opening_basis_range: (3, 6),
};

const CHUNKING: ChunkedWitnessCfg = ChunkedWitnessCfg::default_non_chunked();

/// An fp128 preset that the projected-L2 profile modes place a level in.
trait ProjectedL2Base: CommitmentConfig {
    /// Family name of the runtime catalog that holds the projected schedule.
    const PROJECTED_L2_FAMILY: &'static str;
}

impl ProjectedL2Base for fp128::Dense {
    const PROJECTED_L2_FAMILY: &'static str = "profile_fp128_dense_projected_l2";
}

impl ProjectedL2Base for fp128::OneHot {
    const PROJECTED_L2_FAMILY: &'static str = "profile_fp128_onehot_projected_l2";
}

/// `Base` with [`PLACEMENT`] and its own family name. Every other
/// `CommitmentConfig` item, defaulted ones included, forwards to `Base`.
#[derive(Clone, Copy, Debug, Default)]
struct ProjectedL2Preset<Base>(PhantomData<Base>);

impl<Base: ProjectedL2Base> CommitmentConfig for ProjectedL2Preset<Base> {
    type Field = Base::Field;
    type ExtField = Base::ExtField;

    const EXT_DEGREE: usize = Base::EXT_DEGREE;
    const ROOT_ROW_BATCHING: RootRowBatching = Base::ROOT_ROW_BATCHING;
    const RING_DIMENSION_SCHEDULE: RingDimensionSchedule = Base::RING_DIMENSION_SCHEDULE;
    const IS_ZK: bool = Base::IS_ZK;
    const ZK_SCHEDULE_FAMILY_NAME: Option<&'static str> = Base::ZK_SCHEDULE_FAMILY_NAME;

    fn decomposition() -> DecompositionParams {
        Base::decomposition()
    }
    fn ring_challenge_config(
        d: usize,
    ) -> Result<akita_challenges::FoldChallengeDistribution, AkitaError> {
        Base::ring_challenge_config(d)
    }
    fn sis_modulus_profile() -> SisModulusProfileId {
        Base::sis_modulus_profile()
    }
    fn validate_sis_modulus_profile() -> Result<(), AkitaError> {
        Base::validate_sis_modulus_profile()
    }
    fn opening_basis_range() -> (u32, u32) {
        Base::opening_basis_range()
    }
    fn inner_basis_range() -> (u32, u32) {
        Base::inner_basis_range()
    }
    fn committed_source_class() -> akita_params::sis::CommittedSourceClass {
        Base::committed_source_class()
    }
    fn committed_source_contract() -> Result<akita_params::sis::CommittedSourceContract, AkitaError>
    {
        Base::committed_source_contract()
    }
    fn recursive_setup_planning() -> bool {
        Base::recursive_setup_planning()
    }
    fn selection_policy() -> akita_schedules::SelectionPolicyId {
        Base::selection_policy()
    }
    fn selective_l2_response_model() -> akita_schedules::SelectiveL2ResponseModelId {
        Base::selective_l2_response_model()
    }
    fn terminal_response_policy() -> akita_params::TerminalResponsePolicyId {
        Base::terminal_response_policy()
    }
    fn projected_l2_placement() -> Option<ProjectedL2Placement> {
        Some(PLACEMENT)
    }
    fn schedule_family_name() -> &'static str {
        Base::PROJECTED_L2_FAMILY
    }
}

/// The planner entry a mode builds its schedule with.
#[derive(Clone, Copy)]
enum Search {
    /// The canonical search under the config's policy.
    Canonical,
    /// The search that places the policy's projected-L2 level, whether or not
    /// it is the cheaper route there, with the cheapest suffix after it.
    RequiredProjectedL2Level,
}

impl Search {
    fn planner(self) -> &'static str {
        match self {
            Self::Canonical => "find_schedule",
            Self::RequiredProjectedL2Level => "find_schedule_with_required_projected_l2_level",
        }
    }

    fn policy(self) -> &'static str {
        match self {
            Self::Canonical => "default policy",
            Self::RequiredProjectedL2Level => "projected-L2 placement",
        }
    }
}

/// Plans the single-group schedule of `Cfg` for `group` with `search`,
/// reports the planning time and the projected-L2 level, and returns a scheme
/// whose catalog holds that one schedule.
fn planned_scheme<Cfg: CommitmentConfig<Field = F, ExtField = F>>(
    label: &str,
    group: PolynomialGroupLayout,
    search: Search,
) -> (AkitaCommitmentScheme<Cfg>, FoldSchedule) {
    validate_config_policy::<Cfg>(CHUNKING).expect("profile config policy");
    let key = ScheduleLookupKey::single(group);
    let policy = policy_of::<Cfg>(CHUNKING);
    let source = Cfg::committed_source_contract().expect("profile source contract");
    let started = Instant::now();
    let planned = match search {
        Search::Canonical => {
            akita_planner::find_schedule(&key, source, &[], &policy, Cfg::ring_challenge_config)
        }
        Search::RequiredProjectedL2Level => {
            akita_planner::find_schedule_with_required_projected_l2_level(
                &key,
                source,
                &[],
                &policy,
                Cfg::ring_challenge_config,
                ProjectedL2Suffix::Searched,
                TestRelationModeFilter::All,
            )
        }
    }
    .expect("runtime schedule plan");
    report_timing(label, "schedule_plan", started.elapsed().as_secs_f64());
    let schedule = planned.schedule;

    let projected = std::iter::once(&schedule.root)
        .chain(&schedule.recursive_folds)
        .enumerate()
        .find_map(|(level, fold)| {
            fold.params
                .projected_response_digits()
                .map(|digits| (level, digits))
        });
    tracing::info!(
        label,
        planner = search.planner(),
        projected_l2_fold_level = ?projected.map(|(level, _)| level),
        projected_l2_response_digits = ?projected.map(|(_, digits)| digits.num_digits),
        projected_l2_response_log_basis = ?projected.map(|(_, digits)| digits.log_basis),
        "runtime schedule plan"
    );
    match projected {
        Some((level, digits)) => eprintln!(
            "[{label}] runtime schedule plan: planner={}, projected_l2_fold_level={level}, response_digits={} of radix 2^{}",
            search.planner(),
            digits.num_digits,
            digits.log_basis,
        ),
        None => eprintln!(
            "[{label}] runtime schedule plan: planner={}, no projected-L2 level",
            search.planner(),
        ),
    }

    let profiles = CommittedGroupBatchProfile {
        final_group: GroupCommitPhaseParams::try_from_params(group, &schedule.root.params)
            .expect("planned root profile"),
        precommitteds: Vec::new(),
    };
    let catalog = ValidatedScheduleCatalog::try_new(
        Cfg::schedule_family_name(),
        [(profiles, schedule.clone())],
        &policy,
        Cfg::ring_challenge_config,
    )
    .expect("validated runtime schedule");
    let catalog = TrustedScheduleCatalog::new(catalog, CHUNKING).expect("trusted runtime catalog");
    (AkitaCommitmentScheme::new(catalog), schedule)
}

fn run_dense_planned<Cfg: CommitmentConfig<Field = F, ExtField = F>>(
    label: &str,
    nv: usize,
    num_polys: usize,
    search: Search,
) {
    crate::contract::attest::<fp128::Dense>(label, nv, num_polys);
    let (scheme, schedule) =
        planned_scheme::<Cfg>(label, PolynomialGroupLayout::singleton(nv), search);
    let title = format!(
        "=== {label} (fp128, {}, {}, schedule planned at runtime) ===",
        fp128_prime_label(),
        search.policy(),
    );
    match schedule.root.params.d_a() {
        256 => run_dense_mode::<256, Cfg>(&scheme, label, &title, nv),
        512 => run_dense_mode::<512, Cfg>(&scheme, label, &title, nv),
        1024 => run_dense_mode::<1024, Cfg>(&scheme, label, &title, nv),
        dimension => panic!("{label} profile does not compile ring dimension D={dimension}"),
    }
}

fn run_onehot_planned<Cfg: CommitmentConfig<Field = F, ExtField = F>>(
    label: &str,
    nv: usize,
    num_polys: usize,
    search: Search,
) {
    crate::contract::attest::<fp128::OneHot>(label, nv, num_polys);
    let (scheme, schedule) =
        planned_scheme::<Cfg>(label, PolynomialGroupLayout::singleton(nv), search);
    let layout = schedule.root.params.clone();
    tracing::info!(
        "=== {label} (fp128, {}, {}, schedule planned at runtime, 1-of-{}) ===",
        fp128_prime_label(),
        search.policy(),
        onehot_k_for_num_vars::<Cfg>(nv),
    );
    print_layout(&layout, 1, Cfg::decomposition().field_bits()).expect("profile B geometry");
    run_onehot::<F, 256, Cfg>(&scheme, label, nv, &layout, Some(&schedule), false);
}

pub(super) fn run_profile_dense_fp128_planned(nv: usize, num_polys: usize) {
    run_dense_planned::<fp128::Dense>("dense_fp128_planned", nv, num_polys, Search::Canonical);
}

pub(super) fn run_profile_dense_fp128_projected_l2(nv: usize, num_polys: usize) {
    run_dense_planned::<ProjectedL2Preset<fp128::Dense>>(
        "dense_fp128_projected_l2",
        nv,
        num_polys,
        Search::RequiredProjectedL2Level,
    );
}

pub(super) fn run_profile_onehot_fp128_planned(nv: usize, num_polys: usize) {
    run_onehot_planned::<fp128::OneHot>("onehot_fp128_planned", nv, num_polys, Search::Canonical);
}

pub(super) fn run_profile_onehot_fp128_projected_l2(nv: usize, num_polys: usize) {
    run_onehot_planned::<ProjectedL2Preset<fp128::OneHot>>(
        "onehot_fp128_projected_l2",
        nv,
        num_polys,
        Search::RequiredProjectedL2Level,
    );
}
