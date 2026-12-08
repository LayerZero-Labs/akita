use std::sync::LazyLock;

use akita_config::{policy_of, proof_optimized::fp128::OneHot, CommitmentConfig};
use akita_error::AkitaError;
use akita_params::sis::{CommittedSourceClass, CommittedSourceContract};
use akita_params::whiteout::ZkOpeningSchedule;
use akita_params::{
    ChunkedWitnessCfg, CommittedGroupBatchProfile, FoldSchedule, PolynomialGroupLayout,
    ScheduleLookupKey,
};
use akita_schedules::{ScheduleAdmission, ValidatedScheduleCatalog};

use crate::planner::{find_schedule, find_zk_schedule};
use crate::PlannerPolicy;

pub(super) const CHUNKING: ChunkedWitnessCfg = ChunkedWitnessCfg::default_non_chunked();

pub(super) fn zk_policy_for<Cfg: CommitmentConfig>() -> PlannerPolicy {
    policy_of::<Cfg>(CHUNKING)
}

pub(super) static CLEAR_SCHEDULE: LazyLock<FoldSchedule> = LazyLock::new(|| {
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(16));
    find_schedule(
        &key,
        OneHot::committed_source_contract().unwrap(),
        &[],
        &zk_policy_for::<OneHot>(),
        OneHot::ring_challenge_config,
    )
    .expect("clear schedule")
    .schedule
});

pub(super) static DEFAULT_ZK_SCHEDULE: LazyLock<FoldSchedule> = LazyLock::new(|| {
    plan_zk_schedule(
        &zk_policy_for::<OneHot>(),
        OneHot::committed_source_contract().unwrap(),
    )
});

pub(super) fn plan_zk_schedule(
    policy: &PlannerPolicy,
    source: CommittedSourceContract,
) -> FoldSchedule {
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(24));
    find_zk_schedule(
        &key,
        source,
        &[],
        policy,
        OneHot::ring_challenge_config,
        ZkOpeningSchedule::DEFAULT,
    )
    .expect("ZK schedule")
    .schedule
}

pub(super) fn catalog_row(schedule: FoldSchedule) -> (CommittedGroupBatchProfile, FoldSchedule) {
    let profiles =
        CommittedGroupBatchProfile::from_profiles(vec![schedule.root.params.own_group().profile])
            .unwrap();
    (profiles, schedule)
}

pub(super) struct SingleRowCatalog {
    pub(super) catalog: ValidatedScheduleCatalog,
    pub(super) json: Vec<u8>,
    pub(super) view: Vec<u8>,
}

impl SingleRowCatalog {
    pub(super) fn new(catalog: ValidatedScheduleCatalog) -> Self {
        let json = catalog.to_artifact_bytes().expect("catalog JSON");
        let selection = catalog.rows().next().unwrap().selection();
        let view = catalog
            .to_verifier_view(&[selection])
            .expect("catalog verifier view");
        Self {
            catalog,
            json,
            view,
        }
    }

    pub(super) fn one_hot_zk(
        schedule: FoldSchedule,
        policy: &PlannerPolicy,
        source: CommittedSourceContract,
    ) -> Self {
        Self::new(
            ValidatedScheduleCatalog::try_new_admitting(
                OneHot::schedule_family_name(),
                [catalog_row(schedule)],
                policy,
                OneHot::ring_challenge_config,
                ScheduleAdmission::ZeroKnowledge(source),
            )
            .expect("ZK catalog"),
        )
    }
}

pub(super) static CLEAR_CATALOG: LazyLock<SingleRowCatalog> = LazyLock::new(|| {
    SingleRowCatalog::new(
        ValidatedScheduleCatalog::try_new(
            OneHot::schedule_family_name(),
            [catalog_row(CLEAR_SCHEDULE.clone())],
            &zk_policy_for::<OneHot>(),
            OneHot::ring_challenge_config,
        )
        .expect("clear catalog"),
    )
});

pub(super) static ZK_CATALOG: LazyLock<SingleRowCatalog> = LazyLock::new(|| {
    SingleRowCatalog::one_hot_zk(
        DEFAULT_ZK_SCHEDULE.clone(),
        &zk_policy_for::<OneHot>(),
        OneHot::committed_source_contract().unwrap(),
    )
});

// Both alternate-basis catalogs use the original ZK row. The first keeps the
// original policy so a rejection can be attributed to the producer contract.
pub(super) static ALT_BASIS_SAME_POLICY: LazyLock<SingleRowCatalog> = LazyLock::new(|| {
    SingleRowCatalog::one_hot_zk(
        DEFAULT_ZK_SCHEDULE.clone(),
        &zk_policy_for::<OneHot>(),
        TestZkOneHotAltDefaultBasis::committed_source_contract().unwrap(),
    )
});

pub(super) static ALT_BASIS_OWN_POLICY: LazyLock<SingleRowCatalog> = LazyLock::new(|| {
    SingleRowCatalog::one_hot_zk(
        DEFAULT_ZK_SCHEDULE.clone(),
        &zk_policy_for::<TestZkOneHotAltDefaultBasis>(),
        TestZkOneHotAltDefaultBasis::committed_source_contract().unwrap(),
    )
});

#[derive(Clone, Copy, Debug)]
pub(super) struct TestZkOneHot<const DEFAULT_BASIS_OFFSET: u32 = 0>;

pub(super) type TestZkOneHotAltDefaultBasis = TestZkOneHot<1>;

impl<const DEFAULT_BASIS_OFFSET: u32> CommitmentConfig for TestZkOneHot<DEFAULT_BASIS_OFFSET> {
    type Field = <OneHot as CommitmentConfig>::Field;
    type ExtField = <OneHot as CommitmentConfig>::ExtField;

    const RING_DIMENSION_SCHEDULE: akita_config::RingDimensionSchedule =
        OneHot::RING_DIMENSION_SCHEDULE;
    const EXT_DEGREE: usize = OneHot::EXT_DEGREE;
    const IS_ZK: bool = true;

    fn schedule_family_name() -> &'static str {
        OneHot::schedule_family_name()
    }

    fn decomposition() -> akita_params::DecompositionParams {
        let mut decomposition = OneHot::decomposition();
        decomposition.log_basis += DEFAULT_BASIS_OFFSET;
        decomposition
    }

    fn ring_challenge_config(
        d: usize,
    ) -> Result<akita_challenges::SparseChallengeConfig, AkitaError> {
        OneHot::ring_challenge_config(d)
    }

    fn sis_modulus_profile() -> akita_params::SisModulusProfileId {
        OneHot::sis_modulus_profile()
    }

    fn opening_basis_range() -> (u32, u32) {
        OneHot::opening_basis_range()
    }

    fn inner_basis_range() -> (u32, u32) {
        OneHot::inner_basis_range()
    }

    fn committed_source_class() -> CommittedSourceClass {
        OneHot::committed_source_class()
    }

    fn recursive_setup_planning() -> bool {
        OneHot::recursive_setup_planning()
    }
}
