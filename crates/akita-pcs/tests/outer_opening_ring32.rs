//! End-to-end check of ring dimension 32 for the outer (B) and opening (D)
//! matrices, which only the `projected-l2` feature admits.
//!
//! No shipped preset offers D=32 on a coefficient-L∞ level; the projected-L2
//! schedule set takes it only on projected-L2 levels. Each configuration here
//! takes a dense preset's policy, adds 32 to its B and D domains, and plans
//! its own schedule on the coefficient-L∞ fold protocol.

#![allow(missing_docs)]

mod common;

use akita_config::{
    policy_of,
    proof_optimized::{fp128, fp64},
    validate_config_policy, CommitmentConfig, RingDimensionSchedule, TrustedScheduleCatalog,
    ValidatedScheduleCatalog,
};
use akita_cpu_backend::{CpuBackend, DensePoly, GroupContext};
use akita_params::{
    lagrange_weights, BasisMode, ChunkedWitnessCfg, CommitmentPayloadMode, CommitmentRingDims,
    CommittedGroupBatchProfile, GroupCommitPhaseParams, PolynomialGroupLayout, ScheduleLookupKey,
    SisTableDigest,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_prover::SelectedProverOpeningData;
use akita_types::{GroupBatchStatement, OpeningClaims, PolynomialGroupClaims};
use akita_verifier::SetupPolicy;
use common::test_family::{FamilySpec, TestFamily};
use jolt_field::{ExtField, One, Ring, Zero};

/// The dense fp128 preset with B and D also at ring dimension 32.
#[derive(Clone, Copy, Debug, Default)]
struct Fp128Spec;

impl FamilySpec for Fp128Spec {
    type Base = fp128::Dense;
    const FAMILY: &'static str = "test_fp128_dense_outer_opening_ring32";
    const RING_DIMENSION_SCHEDULE: RingDimensionSchedule = RingDimensionSchedule {
        potential_b_dimensions: &[32, 64, 128],
        potential_d_dimensions: &[32, 64, 128],
        ..<fp128::Dense as CommitmentConfig>::RING_DIMENSION_SCHEDULE
    };
}

/// The dense fp64 preset with B and D also at ring dimension 32.
#[derive(Clone, Copy, Debug, Default)]
struct Fp64Spec;

impl FamilySpec for Fp64Spec {
    type Base = fp64::Dense;
    const FAMILY: &'static str = "test_fp64_dense_outer_opening_ring32";
    const RING_DIMENSION_SCHEDULE: RingDimensionSchedule = RingDimensionSchedule {
        potential_b_dimensions: &[32, 64, 128, 256],
        potential_d_dimensions: &[32, 64, 128, 256],
        ..<fp64::Dense as CommitmentConfig>::RING_DIMENSION_SCHEDULE
    };
}

type Fp128Ring32 = TestFamily<Fp128Spec>;
type Fp64Ring32 = TestFamily<Fp64Spec>;

/// The fp128 case's variable count.
const FP128_NV: usize = 14;
/// The fp64 case's variable count; at `2^10` its plan has one level.
const FP64_NV: usize = 12;
const SESSION: &[u8] = b"outer-opening-ring32-e2e";
const CHUNKING: ChunkedWitnessCfg = ChunkedWitnessCfg::default_non_chunked();

/// Role dimensions and payload mode of one planned fold.
type PlannedLevel = (CommitmentRingDims, CommitmentPayloadMode);

/// Plans the single-group schedule of `Cfg`, checks that it places no
/// projected-L2 level, and returns its folds with the trusted catalog
/// holding it.
fn planned_catalog<Cfg: CommitmentConfig>(
    num_vars: usize,
) -> (Vec<PlannedLevel>, TrustedScheduleCatalog<Cfg>) {
    validate_config_policy::<Cfg>(CHUNKING).unwrap();
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(num_vars));
    let policy = policy_of::<Cfg>(CHUNKING);
    assert_eq!(
        policy.sis_table_digest,
        SisTableDigest::RING32_OUTER_OPENING
    );
    let planned = akita_planner::find_schedule(
        &key,
        Cfg::committed_source_contract().unwrap(),
        &[],
        &policy,
        Cfg::ring_challenge_config,
    )
    .unwrap();
    assert!(!planned.schedule.has_projected_l2_level());
    let profiles = CommittedGroupBatchProfile {
        final_group: GroupCommitPhaseParams::try_from_params(
            key.final_group,
            &planned.schedule.root.params,
        )
        .unwrap(),
        precommitteds: key.precommitteds.clone(),
    };
    let levels = std::iter::once(&planned.schedule.root)
        .chain(&planned.schedule.recursive_folds)
        .map(|step| (step.params.role_dims(), step.params.payload_mode))
        .collect();
    let validated = ValidatedScheduleCatalog::try_new(
        Cfg::schedule_family_name(),
        [(profiles, planned.schedule)],
        &policy,
        Cfg::ring_challenge_config,
    )
    .unwrap();
    (
        levels,
        TrustedScheduleCatalog::new(validated, CHUNKING).unwrap(),
    )
}

/// Commits one dense polynomial under `$cfg`, proves one opening, and checks
/// that the verifier accepts it and rejects a shifted claim.
macro_rules! roundtrip {
    ($cfg:ty, $catalog:expr, $num_vars:expr) => {{
        const NV: usize = $num_vars;
        type Cfg = $cfg;
        type F = <Cfg as CommitmentConfig>::Field;
        type E = <Cfg as CommitmentConfig>::ExtField;
        let scheme = AkitaCommitmentScheme::<Cfg>::new($catalog);
        let setup = scheme.setup_prover(NV, 1).unwrap();
        let backend = CpuBackend::new(setup.expanded.clone()).unwrap();
        let evals: Vec<F> = (0..(1 << NV))
            .map(|index| Ring::from_u64(index as u64))
            .collect();
        let poly = DensePoly::from_field_evals(NV, &evals).unwrap();
        let output = backend
            .commit(
                scheme.schedules(),
                &backend.import_source(vec![poly]).unwrap(),
                GroupContext::scheduler_without_precommitted_groups(),
            )
            .unwrap();
        let commitment = output.committed_group;
        let point: Vec<E> = (0..NV)
            .map(|index| Ring::from_u64((index + 2) as u64))
            .collect();
        let opening = evals
            .iter()
            .zip(lagrange_weights(&point).unwrap())
            .fold(E::zero(), |sum, (&value, weight)| {
                sum + weight * <E as ExtField<F>>::lift_base(value)
            });
        let group =
            PolynomialGroupClaims::new(point.clone(), vec![opening], commitment.clone()).unwrap();
        let claims = OpeningClaims::from_groups(vec![group]).unwrap();
        let prover_data = SelectedProverOpeningData::from_committed_claims::<Cfg>(
            claims,
            vec![output.private_handle],
            scheme.schedules(),
        )
        .unwrap();
        let selection = prover_data.selection();
        let proof = scheme
            .batched_prove(&setup, prover_data, &backend, SESSION, BasisMode::Lagrange)
            .unwrap();

        let verifier = scheme
            .verifier(scheme.setup_verifier(&setup).unwrap())
            .unwrap();
        let verify = |claimed| {
            let group =
                PolynomialGroupClaims::new(point.clone(), vec![claimed], &commitment).unwrap();
            let claims = OpeningClaims::from_groups(vec![group]).unwrap();
            let statement = GroupBatchStatement::new(selection, claims).unwrap();
            verifier.batched_verify(
                &proof,
                SESSION,
                statement,
                BasisMode::Lagrange,
                SetupPolicy::Check(None),
            )
        };
        verify(opening).unwrap();
        assert!(verify(opening + E::one()).is_err());
    }};
}

#[test]
fn fp128_ring32_outer_and_opening_commit_open_and_verify() {
    common::run_on_large_stack(|| {
        let (levels, catalog) = planned_catalog::<Fp128Ring32>(FP128_NV);
        assert!(
            levels.iter().any(|(dims, _)| dims.d_b() == 32),
            "{levels:?}"
        );
        assert!(
            levels.iter().any(|(dims, _)| dims.d_d() == 32),
            "{levels:?}"
        );
        roundtrip!(Fp128Ring32, catalog, FP128_NV);
    });
}

/// The fp64 compression ladder starts at D=64, so a D=32 B or D image has
/// no compressed form and travels raw, which the payload phase admits only
/// from level 2.
#[test]
fn fp64_ring32_outer_and_opening_use_raw_payloads_and_verify() {
    common::run_on_large_stack(|| {
        let (levels, catalog) = planned_catalog::<Fp64Ring32>(FP64_NV);
        let narrow = |(dims, _): &PlannedLevel| dims.d_b() == 32 || dims.d_d() == 32;
        assert!(levels.iter().skip(2).any(narrow), "{levels:?}");
        assert!(!levels.iter().take(2).any(narrow), "{levels:?}");
        assert!(
            levels
                .iter()
                .filter(|&level| narrow(level))
                .all(|&(_, mode)| mode == CommitmentPayloadMode::Raw),
            "{levels:?}"
        );
        roundtrip!(Fp64Ring32, catalog, FP64_NV);
    });
}
