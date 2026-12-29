//! A dense fp64 schedule planned with its fold-3 level projected-L2 on the
//! digit-norm route. That level opens by evaluation trace, so it commits its
//! source by the tensor subfield projection of the extension's coordinates,
//! and its witness leaves the packed cells, so fold 4 tensor-packs that
//! witness from `I16` cells. The opening proves, verifies, rejects a wrong
//! claim and keeps its bytes.

use super::{assert_golden, golden_line, CHUNKING, NV, SESSION};
use crate::common;
use crate::common::proof_size::prove_matching_byte_model;
use akita_config::proof_optimized::fp64;
use akita_config::{
    policy_of, validate_config_policy, CommitmentConfig, TrustedScheduleCatalog,
    ValidatedScheduleCatalog,
};
use akita_cpu_backend::{CommitOutput, CpuBackend, DensePoly, GroupContext};
use akita_error::AkitaError;
use akita_params::{
    lagrange_weights, BasisMode, CommittedGroupBatchProfile, CommittedSourceEncoding,
    GroupCommitPhaseParams, OpeningMethod, PolynomialGroupLayout, ProjectedL2Levels,
    ProjectedL2Placement, ProjectedResponseDigits, ScheduleLookupKey, PROVER_CAPACITY,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_planner::{ProjectedL2Suffix, TestRelationModeFilter};
use akita_prover::SelectedProverOpeningData;
use akita_serialization::AkitaSerialize;
use akita_types::{GroupBatchStatement, OpeningClaims, PolynomialGroupClaims};
use akita_verifier::SetupPolicy;
use jolt_field::{CanonicalEncoding, ExtField, One, Zero};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

pub(super) type F = <fp64::Dense as CommitmentConfig>::Field;
pub(super) type E = <fp64::Dense as CommitmentConfig>::ExtField;

const FOLD_LEVEL: usize = 3;

const PLACEMENT: ProjectedL2Placement = ProjectedL2Placement {
    levels: ProjectedL2Levels::At {
        fold_level: FOLD_LEVEL,
        response_digits: ProjectedResponseDigits::DigitNorm {
            fold_digits: 2,
            log_basis: 8,
        },
    },
    outer_opening_ring_dims: &[64],
    opening_basis_range: (3, 6),
};

/// Commitment digest, proof length and proof digest of the opening below.
/// To regenerate, copy the `actual` line from the failure message.
const GOLDEN: &str = "fp64_dense_tensor_projected final=16:1 commitments=ba1c5f7b0a4720c8ace67dd9d140bd316770cc731a160482305da455b85f8fa0 proof_len=69437 proof=e940aba3a0f6b7444d46c9ed83f9c5cba1801b4029fe5c971200b4d0a1572d17";

/// Every parameter of the dense fp64 preset, with [`PLACEMENT`].
#[derive(Clone, Copy, Debug, Default)]
struct Fp64DenseProjected;

impl CommitmentConfig for Fp64DenseProjected {
    type Field = F;
    type ExtField = E;

    const RING_DIMENSION_SCHEDULE: akita_config::RingDimensionSchedule =
        <fp64::Dense as CommitmentConfig>::RING_DIMENSION_SCHEDULE;

    fn decomposition() -> akita_params::DecompositionParams {
        fp64::Dense::decomposition()
    }
    fn ring_challenge_config(
        d: usize,
    ) -> Result<akita_challenges::FoldChallengeDistribution, AkitaError> {
        fp64::Dense::ring_challenge_config(d)
    }
    fn sis_modulus_profile() -> akita_params::SisModulusProfileId {
        fp64::Dense::sis_modulus_profile()
    }
    fn opening_basis_range() -> (u32, u32) {
        fp64::Dense::opening_basis_range()
    }
    fn inner_basis_range() -> (u32, u32) {
        fp64::Dense::inner_basis_range()
    }
    fn committed_source_class() -> akita_params::sis::CommittedSourceClass {
        fp64::Dense::committed_source_class()
    }
    fn projected_l2_placement() -> Option<ProjectedL2Placement> {
        Some(PLACEMENT)
    }
    fn schedule_family_name() -> &'static str {
        "test_fp64_dense_tensor_projected_l2"
    }
}

/// Plans the schedule with its projected-L2 level required, checks that the
/// level and the fold reading its witness both commit by the tensor
/// subfield projection, from witness cells past the packed range but within
/// `I16`, and returns the trusted catalog holding it.
fn planned_catalog() -> TrustedScheduleCatalog<Fp64DenseProjected> {
    type Cfg = Fp64DenseProjected;
    validate_config_policy::<Cfg>(CHUNKING).unwrap();
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(NV));
    let policy = policy_of::<Cfg>(CHUNKING);
    let planned = akita_planner::find_schedule_with_required_projected_l2_level(
        &key,
        Cfg::committed_source_contract().unwrap(),
        &[],
        &policy,
        Cfg::ring_challenge_config,
        ProjectedL2Suffix::Searched,
        TestRelationModeFilter::All,
    )
    .unwrap();
    let schedule = planned.schedule;
    let tensor = CommittedSourceEncoding::TensorSubfieldProjection {
        extension_degree: E::DEGREE,
    };
    let level = &schedule.recursive_folds[FOLD_LEVEL - 1].params;
    assert!(level.projected_l2.is_some());
    assert_eq!(level.opening_method(), OpeningMethod::EvaluationTrace);
    assert_eq!(level.source_encoding, tensor);
    let reader = &schedule.recursive_folds[FOLD_LEVEL].params;
    assert!(reader.projected_l2.is_none());
    assert_eq!(reader.source_encoding, tensor);
    let witness = schedule.witness_coeff_abs(FOLD_LEVEL).unwrap();
    assert!(!witness.fits_packed(), "{witness:?}");
    assert!(witness.fits_cells(PROVER_CAPACITY.cell_abs), "{witness:?}");
    let profiles = CommittedGroupBatchProfile {
        final_group: GroupCommitPhaseParams::try_from_params(
            key.final_group,
            &schedule.root.params,
        )
        .unwrap(),
        precommitteds: key.precommitteds.clone(),
    };
    let validated = ValidatedScheduleCatalog::try_new(
        Cfg::schedule_family_name(),
        [(profiles, schedule)],
        &policy,
        Cfg::ring_challenge_config,
    )
    .unwrap();
    TrustedScheduleCatalog::new(validated, CHUNKING).unwrap()
}

#[test]
fn an_fp64_projected_level_tensor_packed_from_i16_cells_proves_verifies_and_keeps_its_bytes() {
    prove_verify_and_keep_bytes(planned_catalog(), NV, "fp64_dense_tensor_projected", GOLDEN);
}

/// Opens a random dense fp64 polynomial of `num_vars` variables under `catalog` at
/// a random point; the proof verifies, a wrong claim is rejected, and the
/// commitment and proof keep the bytes `golden` pins under `label`.
pub(super) fn prove_verify_and_keep_bytes<Cfg>(
    catalog: TrustedScheduleCatalog<Cfg>,
    num_vars: usize,
    label: &'static str,
    golden: &'static str,
) where
    Cfg: CommitmentConfig<Field = F, ExtField = E> + 'static,
{
    common::run_on_large_stack(move || {
        let scheme = AkitaCommitmentScheme::<Cfg>::new(catalog);
        let setup = scheme.setup_prover(num_vars, 1).unwrap();
        let backend = CpuBackend::<F, E>::new(setup.expanded.clone()).unwrap();
        let mut rng = StdRng::seed_from_u64(0x9a01_0064);
        let evals: Vec<F> = (0..1usize << num_vars)
            .map(|_| F::from_u128_reduced(rng.gen::<u128>()))
            .collect();
        let point: Vec<E> = (0..num_vars)
            .map(|_| {
                let coordinates: Vec<F> = (0..E::DEGREE)
                    .map(|_| F::from_u128_reduced(rng.gen::<u128>()))
                    .collect();
                E::from_base_slice(&coordinates)
            })
            .collect();
        // Each half of the point's weight table stays within the table bound
        // a `2^26` opening's whole table would pass.
        let (low, high) = point.split_at(point.len() / 2);
        let (low, high) = (
            lagrange_weights(low).unwrap(),
            lagrange_weights(high).unwrap(),
        );
        let opening = evals
            .chunks(low.len())
            .zip(high)
            .fold(E::zero(), |sum, (chunk, high)| {
                let inner = chunk
                    .iter()
                    .zip(&low)
                    .fold(E::zero(), |sum, (&value, &weight)| {
                        sum + E::lift_base(value) * weight
                    });
                sum + high * inner
            });
        let poly = DensePoly::from_field_evals(num_vars, &evals).unwrap();
        let CommitOutput {
            committed_group: commitment,
            private_handle,
        } = backend
            .commit(
                scheme.schedules(),
                &backend.import_source(vec![poly]).unwrap(),
                GroupContext::scheduler_without_precommitted_groups(),
            )
            .unwrap();
        let group =
            PolynomialGroupClaims::new(point.clone(), vec![opening], commitment.clone()).unwrap();
        let prover_data = SelectedProverOpeningData::from_committed_claims::<Cfg>(
            OpeningClaims::from_groups(vec![group]).unwrap(),
            vec![private_handle],
            scheme.schedules(),
        )
        .unwrap();
        let selection = prover_data.selection();
        let proof = prove_matching_byte_model(scheme.schedules(), selection, || {
            scheme.batched_prove(&setup, prover_data, &backend, SESSION, BasisMode::Lagrange)
        });
        let verifier = scheme
            .verifier(scheme.setup_verifier(&setup).unwrap())
            .unwrap();
        let verify = |claimed| {
            let group =
                PolynomialGroupClaims::new(point.clone(), vec![claimed], &commitment).unwrap();
            let claims = OpeningClaims::from_groups(vec![group]).unwrap();
            verifier.batched_verify(
                &proof,
                SESSION,
                GroupBatchStatement::new(selection, claims).unwrap(),
                BasisMode::Lagrange,
                SetupPolicy::Check(None),
            )
        };
        verify(opening).unwrap();
        assert!(verify(opening + E::one()).is_err());

        let mut commitment_bytes = Vec::new();
        commitment
            .serialize_compressed(&mut commitment_bytes)
            .unwrap();
        assert_golden(
            &golden_line(
                label,
                PolynomialGroupLayout::singleton(num_vars),
                &commitment_bytes,
                &proof,
            ),
            golden,
        );
    });
}
