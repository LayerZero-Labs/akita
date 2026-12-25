//! End-to-end check of ring dimension 32 for the outer (B) and opening (D)
//! matrices, which only the `projected-l2` feature admits.
//!
//! No preset or checked-in schedule artifact offers D=32. Each configuration
//! here takes a dense preset's policy, adds 32 to its B and D domains, and
//! plans its own schedule on the existing coefficient-L∞ fold protocol.

#![allow(missing_docs)]

mod common;

use akita_config::{
    policy_of,
    proof_optimized::{fp128, fp64},
    validate_config_policy, CommitmentConfig, RingDimensionSchedule, TrustedScheduleCatalog,
    ValidatedScheduleCatalog,
};
use akita_cpu_backend::{CpuBackend, DensePoly, GroupContext};
use akita_error::AkitaError;
use akita_params::{
    lagrange_weights, BasisMode, ChunkedWitnessCfg, CommitmentPayloadMode, CommitmentRingDims,
    CommittedGroupBatchProfile, GroupCommitPhaseParams, PolynomialGroupLayout, ScheduleLookupKey,
    SisModulusProfileId, SisTableDigest,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_prover::SelectedProverOpeningData;
use akita_types::{GroupBatchStatement, OpeningClaims, PolynomialGroupClaims};
use akita_verifier::SetupPolicy;
use jolt_field::{ExtField, One, Ring, Zero};

/// Declares a config that takes everything from the dense `$preset` except
/// its B and D domains, which become `$b_d`.
macro_rules! ring32_config {
    ($name:ident, $preset:ty, $b_d:expr, $family:literal) => {
        #[derive(Clone, Copy, Debug, Default)]
        struct $name;

        impl CommitmentConfig for $name {
            type Field = <$preset as CommitmentConfig>::Field;
            type ExtField = <$preset as CommitmentConfig>::ExtField;

            const RING_DIMENSION_SCHEDULE: RingDimensionSchedule = RingDimensionSchedule {
                potential_b_dimensions: $b_d,
                potential_d_dimensions: $b_d,
                ..<$preset>::RING_DIMENSION_SCHEDULE
            };

            fn decomposition() -> akita_params::DecompositionParams {
                <$preset>::decomposition()
            }
            fn ring_challenge_config(
                d: usize,
            ) -> Result<akita_challenges::FoldChallengeDistribution, AkitaError> {
                <$preset>::ring_challenge_config(d)
            }
            fn sis_modulus_profile() -> SisModulusProfileId {
                <$preset>::sis_modulus_profile()
            }
            fn opening_basis_range() -> (u32, u32) {
                <$preset>::opening_basis_range()
            }
            fn inner_basis_range() -> (u32, u32) {
                <$preset>::inner_basis_range()
            }
            fn committed_source_class() -> akita_params::sis::CommittedSourceClass {
                <$preset>::committed_source_class()
            }
            fn schedule_family_name() -> &'static str {
                $family
            }
        }
    };
}

ring32_config!(
    Fp128Ring32,
    fp128::Dense,
    &[32, 64, 128],
    "test_fp128_dense_outer_opening_ring32"
);
ring32_config!(
    Fp64Ring32,
    fp64::Dense,
    &[32, 64, 128, 256],
    "test_fp64_dense_outer_opening_ring32"
);

const NV: usize = 14;
const SESSION: &[u8] = b"outer-opening-ring32-e2e";
const CHUNKING: ChunkedWitnessCfg = ChunkedWitnessCfg::default_non_chunked();

/// Role dimensions and payload mode of one planned fold.
type PlannedLevel = (CommitmentRingDims, CommitmentPayloadMode);

/// Plans the single-group schedule of `Cfg` and returns its folds with the
/// trusted catalog holding it.
fn planned_catalog<Cfg: CommitmentConfig>() -> (Vec<PlannedLevel>, TrustedScheduleCatalog<Cfg>) {
    validate_config_policy::<Cfg>(CHUNKING).unwrap();
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(NV));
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
    ($cfg:ty, $catalog:expr) => {{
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
        let (levels, catalog) = planned_catalog::<Fp128Ring32>();
        assert!(
            levels.iter().any(|(dims, _)| dims.d_b() == 32),
            "{levels:?}"
        );
        assert!(
            levels.iter().any(|(dims, _)| dims.d_d() == 32),
            "{levels:?}"
        );
        roundtrip!(Fp128Ring32, catalog);
    });
}

/// The fp64 compression ladder starts at D=64, so a D=32 B or D image has
/// no compressed form and travels raw, which the payload phase admits only
/// from level 2.
#[test]
fn fp64_ring32_outer_and_opening_use_raw_payloads_and_verify() {
    common::run_on_large_stack(|| {
        let (levels, catalog) = planned_catalog::<Fp64Ring32>();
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
        roundtrip!(Fp64Ring32, catalog);
    });
}
