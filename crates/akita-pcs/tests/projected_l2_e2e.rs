//! End-to-end checks of the projected L2 norm check (#538). The rows of the
//! projected-L2 schedule set prove from the set's artifacts, match their byte
//! model, verify, refuse a wrong claim and keep their bytes
//! ([`schedule_set`]). A deferred setup policy refuses a set row, whose levels
//! shift their segments, before reading the proof. Planned dense fp128
//! schedules that place one projected-L2 level at `2^16` carry the checks a
//! small opening serves: a failed image check retries the level
//! ([`image_check_retry`]), and a projected root's commitment on another
//! Euclidean key is refused ([`root`]).

#![allow(missing_docs)]

mod common;
#[path = "common/forwarding_backend.rs"]
mod forwarding_backend;
#[path = "projected_l2_e2e/image_check_retry.rs"]
mod image_check_retry;
#[path = "projected_l2_e2e/root.rs"]
mod root;
#[path = "projected_l2_e2e/schedule_set.rs"]
mod schedule_set;

use akita_config::proof_optimized::fp128;
use akita_config::proof_optimized::projected_l2::Fp128DenseProjectedL2;
use akita_config::{
    policy_of, validate_config_policy, CommitmentConfig, TrustedScheduleCatalog,
    ValidatedScheduleCatalog,
};
use akita_cpu_backend::{
    AkitaProverSetup, CommitOutput, CommitmentHandle, CpuBackend, DensePoly, GroupContext,
};
use akita_error::AkitaError;
use akita_params::{
    lagrange_weights, BasisMode, ChunkedWitnessCfg, CommittedGroupBatchProfile,
    GroupCommitPhaseParams, OpeningScheduleSelection, PolynomialGroupLayout, ProjectedL2Levels,
    ProjectedL2Placement, ProjectedResponseDigits, ScheduleLookupKey,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_planner::{ProjectedL2Suffix, TestRelationModeFilter};
use akita_prover::SelectedProverOpeningData;
use akita_serialization::AkitaSerialize;
use akita_types::setup_claims::SetupPolynomialId;
use akita_types::{CommittedGroup, GroupBatchStatement, OpeningClaims, PolynomialGroupClaims};
use akita_verifier::{SetupClaimAccumulator, SetupPolicy};
use common::proof_size::prove_matching_byte_model;
use common::test_family::{FamilySpec, TestFamily};
use jolt_field::{ExtField, One, Ring};
use std::sync::Arc;

/// The dense fp128 preset with a projected-L2 level at fold 2 on the
/// digit-norm route, two fold digits of radix `2^8`.
#[derive(Clone, Copy, Debug, Default)]
struct FoldTwo;

impl FamilySpec for FoldTwo {
    type Base = fp128::Dense;
    const FAMILY: &'static str = "test_fp128_dense_projected_l2";

    fn projected_l2_placement() -> Option<ProjectedL2Placement> {
        Some(ProjectedL2Placement {
            levels: ProjectedL2Levels::At {
                fold_level: 2,
                response_digits: ProjectedResponseDigits::DigitNorm {
                    fold_digits: 2,
                    log_basis: 8,
                },
            },
            outer_opening_ring_dims: &[64, 128, 256],
            opening_basis_range: (3, 6),
        })
    }
}

type Fp128DenseProjected = TestFamily<FoldTwo>;

type F = <fp128::Dense as CommitmentConfig>::Field;
type E = <fp128::Dense as CommitmentConfig>::ExtField;
type NativeBackend = CpuBackend<F, E>;
type OpeningData<'a> = SelectedProverOpeningData<'a, E, CommitmentHandle<F, E>, F>;

const NV: usize = 16;
const SESSION: &[u8] = b"projected-l2-e2e";
const CHUNKING: ChunkedWitnessCfg = ChunkedWitnessCfg::default_non_chunked();

/// Commitment digest, proof length and proof digest of the fixture opening on
/// the [`Fp128DenseProjected`] schedule with the cheapest suffix after its
/// projected-L2 level. To regenerate, copy the `actual` line from the failure
/// message.
const GOLDEN: &str = "fp128_dense_projected final=16:1 commitments=e35f20c835b4dae33abd63ee14faa7657994115e78cb698da1635a57a4a96290 proof_len=71055 proof=b4e785cebedfb07f4e5f332658597630aafb7a3426749033910521c8fa71a374";

const SHA3_256_EMPTY: [u8; 32] = [
    0xa7, 0xff, 0xc6, 0xf8, 0xbf, 0x1e, 0xd7, 0x66, 0x51, 0xc1, 0x47, 0x56, 0xa0, 0x61, 0xd6, 0x62,
    0xf5, 0x80, 0xff, 0x4d, 0xe4, 0x3b, 0x49, 0xfa, 0x82, 0xd8, 0x0a, 0x4b, 0x80, 0xf8, 0x43, 0x4a,
];

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Plans the single-group schedule of `Cfg` for a group of `layout` with the
/// level `Cfg`'s placement names required and the cheapest suffix after it,
/// and returns the trusted catalog holding it.
fn required_level_catalog<Cfg: CommitmentConfig>(
    layout: PolynomialGroupLayout,
) -> TrustedScheduleCatalog<Cfg> {
    validate_config_policy::<Cfg>(CHUNKING).unwrap();
    let key = ScheduleLookupKey::single(layout);
    let policy = policy_of::<Cfg>(CHUNKING);
    let schedule = akita_planner::find_schedule_with_required_projected_l2_level(
        &key,
        Cfg::committed_source_contract().unwrap(),
        &[],
        &policy,
        Cfg::ring_challenge_config,
        ProjectedL2Suffix::Searched,
        TestRelationModeFilter::All,
    )
    .unwrap()
    .schedule;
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

/// The multilinear extension of `Cfg`'s base-field `evals` at its extension
/// `point`, in the Lagrange basis: the little-endian equality table is the
/// tensor of the tables of the point's low and high halves, so neither table
/// outgrows the bound [`lagrange_weights`] enforces.
fn lagrange_opening<Cfg: CommitmentConfig>(
    evals: &[Cfg::Field],
    point: &[Cfg::ExtField],
) -> Cfg::ExtField {
    let (low, high) = point.split_at(point.len() / 2);
    let low = lagrange_weights(low).unwrap();
    let high = lagrange_weights(high).unwrap();
    let zero = <Cfg::ExtField as Ring>::from_u64(0);
    evals
        .chunks(low.len())
        .zip(high)
        .fold(zero, |sum, (chunk, high)| {
            let inner = chunk.iter().zip(&low).fold(zero, |sum, (&value, &weight)| {
                sum + weight * <Cfg::ExtField as ExtField<Cfg::Field>>::lift_base(value)
            });
            sum + high * inner
        })
}

/// The scheme of a catalog, its prover setup and the CPU backend over it.
struct Fixture<Cfg: CommitmentConfig> {
    scheme: AkitaCommitmentScheme<Cfg>,
    setup: AkitaProverSetup<F>,
    backend: Arc<NativeBackend>,
    num_vars: usize,
}

impl<Cfg: CommitmentConfig<Field = F, ExtField = E>> Fixture<Cfg> {
    /// The fixture for one polynomial of `num_vars` variables.
    fn new(catalog: TrustedScheduleCatalog<Cfg>, num_vars: usize) -> Self {
        let scheme = AkitaCommitmentScheme::<Cfg>::new(catalog);
        let setup = scheme.setup_prover(num_vars, 1).unwrap();
        let backend = Arc::new(CpuBackend::new(setup.expanded.clone()).unwrap());
        Self {
            scheme,
            setup,
            backend,
            num_vars,
        }
    }

    /// Commits the fixture polynomial and returns its commitment, opening
    /// point and value, and the prover's data for that opening.
    fn commit(&self) -> (CommittedGroup<F>, Vec<F>, F, OpeningData<'_>) {
        let backend = &self.backend;
        let evals = common::dense_field_evals(self.num_vars, 0x9a01_0001);
        let point = common::random_point(self.num_vars, 0x9a01_0002);
        let poly = DensePoly::from_field_evals(self.num_vars, &evals).unwrap();
        let output = backend
            .commit(
                self.scheme.schedules(),
                &backend.import_source(vec![poly]).unwrap(),
                GroupContext::scheduler_without_precommitted_groups(),
            )
            .unwrap();
        let commitment = output.committed_group;
        let opening = lagrange_opening::<Cfg>(&evals, &point);
        let group =
            PolynomialGroupClaims::new(point.clone(), vec![opening], commitment.clone()).unwrap();
        let prover_data = SelectedProverOpeningData::from_committed_claims::<Cfg>(
            OpeningClaims::from_groups(vec![group]).unwrap(),
            vec![output.private_handle],
            self.scheme.schedules(),
        )
        .unwrap();
        (commitment, point, opening, prover_data)
    }

    /// Verifies `proof` for the opening `claimed` at `point` of `commitment`
    /// under `setup_policy`.
    fn verify(
        &self,
        proof: &[u8],
        selection: OpeningScheduleSelection,
        (commitment, point, claimed): (&CommittedGroup<F>, &[F], F),
        setup_policy: SetupPolicy<'_, '_, E>,
    ) -> Result<(), AkitaError> {
        let verifier = self
            .scheme
            .verifier(self.scheme.setup_verifier(&self.setup).unwrap())
            .unwrap();
        let group = PolynomialGroupClaims::new(point.to_vec(), vec![claimed], commitment).unwrap();
        let statement =
            GroupBatchStatement::new(selection, OpeningClaims::from_groups(vec![group]).unwrap())
                .unwrap();
        verifier.batched_verify(proof, SESSION, statement, BasisMode::Lagrange, setup_policy)
    }

    /// Commits the fixture polynomial and proves its opening with `prove`,
    /// checks the proof against the schedule's byte model, verifies it and
    /// rejects a wrong claim, and returns the commitment and proof bytes.
    fn prove_and_verify(
        &self,
        prove: impl FnOnce(OpeningData<'_>) -> Result<Vec<u8>, AkitaError>,
    ) -> (Vec<u8>, Vec<u8>) {
        let (commitment, point, opening, prover_data) = self.commit();
        let selection = prover_data.selection();
        let proof =
            prove_matching_byte_model(self.scheme.schedules(), selection, || prove(prover_data));
        let verify = |claimed| {
            self.verify(
                &proof,
                selection,
                (&commitment, &point, claimed),
                SetupPolicy::Check(None),
            )
        };
        verify(opening).unwrap();
        assert!(verify(opening + F::one()).is_err());

        let mut commitment_bytes = Vec::new();
        commitment
            .serialize_compressed(&mut commitment_bytes)
            .unwrap();
        (commitment_bytes, proof)
    }
}

/// The errors of a verifier, set up to check its setup obligations, on an
/// empty proof of the fixture opening under a checked and a deferred setup
/// policy; the deferred policy's accumulator is left with no pending claim.
fn empty_proof_errors<Cfg: CommitmentConfig<Field = F, ExtField = E>>(
    fixture: &Fixture<Cfg>,
) -> (AkitaError, AkitaError) {
    let (commitment, point, opening, prover_data) = fixture.commit();
    let selection = prover_data.selection();
    let empty_proof = |setup_policy| {
        fixture
            .verify(&[], selection, (&commitment, &point, opening), setup_policy)
            .unwrap_err()
    };
    let checked = empty_proof(SetupPolicy::Check(None));
    let polynomial = SetupPolynomialId::new::<F, E>(&fixture.setup.expanded, 32).unwrap();
    let mut accumulator = SetupClaimAccumulator::new(polynomial);
    let deferred = empty_proof(SetupPolicy::Defer(&mut accumulator));
    assert!(accumulator.into_pending().is_empty());
    (checked, deferred)
}

/// A verifier set up to check its setup obligations, replaying the fp128
/// dense set row under a deferred setup policy, refuses the schedule before
/// it reads a proof byte: a shifted level's `ω₀` reads the relation's setup
/// share, which a deferred contribution leaves to an external claim. Under a
/// checked setup policy the same opening, and under a deferred one the
/// shipped dense fp128 schedule, which shifts nothing, reach the empty proof
/// instead.
#[test]
fn a_deferred_setup_policy_refuses_a_shifted_level_before_reading_the_proof() {
    common::run_on_large_stack(|| {
        let shifted = Fixture::new(schedule_set::set_catalog::<Fp128DenseProjectedL2>(), 26);
        let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(26));
        let row = shifted.scheme.schedules().resolve_key(&key).unwrap();
        assert!(row.schedule().shifts_a_projected_segment());
        let (checked, deferred) = empty_proof_errors(&shifted);
        assert!(
            matches!(&deferred, AkitaError::UnsupportedSchedule(message)
                if message.contains("shifted projected L2 segment")),
            "{deferred:?}"
        );
        let shipped = Fixture::new(
            akita_config::test_support::workspace_schedule_catalog::<fp128::Dense>(CHUNKING)
                .unwrap(),
            NV,
        );
        let (_, unshifted) = empty_proof_errors(&shipped);
        for reached in [checked, unshifted] {
            assert!(
                !matches!(reached, AkitaError::UnsupportedSchedule(_)),
                "{reached:?}"
            );
        }
    });
}

/// Whether [`GOLDEN`] pins this build: it pins the default keccak transcript
/// and SHA3-256 digests, which another workspace dependency can switch.
fn golden_applies() -> bool {
    cfg!(all(
        feature = "transcript-keccak",
        not(feature = "keccak256-digests")
    )) && akita_params::digest_descriptor_bytes(&[]) == SHA3_256_EMPTY
}

/// The golden line labelled `label` of a proof opening a group of `layout`.
fn golden_line(
    label: &str,
    layout: PolynomialGroupLayout,
    commitment: &[u8],
    proof: &[u8],
) -> String {
    format!(
        "{label} final={}:{} commitments={} proof_len={} proof={}",
        layout.num_vars(),
        layout.num_polynomials(),
        hex(&akita_params::digest_descriptor_bytes(commitment)),
        proof.len(),
        hex(&akita_params::digest_descriptor_bytes(proof)),
    )
}

/// Checks `actual` against `golden` where [`golden_applies`].
fn assert_golden(actual: &str, golden: &str) {
    if golden_applies() {
        assert_eq!(actual, golden, "actual:\n{actual}");
    }
}

/// Commits a group of `layout` one-hot polynomials under `catalog`, proves
/// their openings at one point matching the schedule's byte model, verifies
/// them, rejects a wrong claim, and returns the golden line of the commitment
/// and proof.
fn prove_and_verify_one_hot<Cfg>(
    catalog: TrustedScheduleCatalog<Cfg>,
    label: &str,
    layout: PolynomialGroupLayout,
) -> String
where
    Cfg: CommitmentConfig<Field = F, ExtField = E>,
{
    let (num_vars, num_polys) = (layout.num_vars(), layout.num_polynomials());
    let scheme = AkitaCommitmentScheme::<Cfg>::new(catalog);
    let setup = scheme.setup_prover(num_vars, num_polys).unwrap();
    let backend = NativeBackend::new(setup.expanded.clone()).unwrap();
    let polys: Vec<_> = (0..num_polys as u64)
        .map(|index| common::make_onehot_poly::<Cfg>(num_vars, 0x9a01_0003 + index))
        .collect();
    let point = common::random_point(num_vars, 0x9a01_0004);
    let openings: Vec<F> = polys
        .iter()
        .map(|poly| common::onehot_opening_lagrange(poly, &point))
        .collect();
    let CommitOutput {
        committed_group: commitment,
        private_handle,
    } = backend
        .commit(
            scheme.schedules(),
            &backend.import_source(polys).unwrap(),
            GroupContext::scheduler_without_precommitted_groups(),
        )
        .unwrap();
    let data = common::prove_input::<Cfg>(
        &point,
        &openings,
        &commitment,
        private_handle,
        scheme.schedules(),
    );
    let proof = prove_matching_byte_model(scheme.schedules(), data.selection(), || {
        scheme.batched_prove(&setup, data, &backend, SESSION, BasisMode::Lagrange)
    });
    let verifier = scheme
        .verifier(scheme.setup_verifier(&setup).unwrap())
        .unwrap();
    let verify = |claims: &[F]| {
        let statement =
            common::verify_input::<Cfg>(&point, claims, &commitment, scheme.schedules());
        verifier.batched_verify(
            &proof,
            SESSION,
            statement,
            BasisMode::Lagrange,
            SetupPolicy::Check(None),
        )
    };
    verify(&openings).unwrap();
    let mut wrong = openings.clone();
    wrong[0] += F::one();
    assert!(verify(&wrong).is_err());

    let mut commitment_bytes = Vec::new();
    commitment
        .serialize_compressed(&mut commitment_bytes)
        .unwrap();
    golden_line(label, layout, &commitment_bytes, &proof)
}
