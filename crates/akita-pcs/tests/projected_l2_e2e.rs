//! End-to-end check of a projected-L2 level (#538) that the planner places:
//! a dense fp128 schedule whose fold-2 level bounds its response by the
//! projected L2 norm check under the digit-norm route, two fold digits of
//! radix `2^8`. At this size the digit-range route is cheaper, so the test
//! plans with the placement required. The proof's length matches the
//! schedule's byte model, and its commitment and proof bytes are pinned by
//! one golden line. A backend that fails the first image check drives the
//! level through a second fold attempt. The same schedule with the level's
//! response shifted, or with its opening digits shifted, proves and verifies
//! under its own golden line.

#![allow(missing_docs)]

mod common;
#[path = "common/forwarding_backend.rs"]
mod forwarding_backend;

use akita_config::{
    policy_of, proof_optimized::fp128, validate_config_policy, CommitmentConfig,
    TrustedScheduleCatalog, ValidatedScheduleCatalog,
};
use akita_cpu_backend::{AkitaProverSetup, CommitmentHandle, CpuBackend, DensePoly, GroupContext};
use akita_error::AkitaError;
use akita_params::{
    lagrange_weights, BasisMode, ChunkedWitnessCfg, CommittedGroupBatchProfile,
    GroupCommitPhaseParams, OpeningScheduleSelection, PolynomialGroupLayout, ProjectedCells,
    ProjectedL2Placement, ProjectedL2Shape, ProjectedResponseDigits, ScheduleLookupKey,
    SisModulusProfileId,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_projection::Projection;
use akita_prover::backend::{OpaqueRecursiveWitnessBuildKernel, ProverHandleFamily};
use akita_prover::{BackendRegistry, FixedFoldRoute, SelectedProverOpeningData};
use akita_serialization::AkitaSerialize;
use akita_transcript::{ProtocolSiteId, SITE_FAMILY_PROJECTED_L2};
use akita_types::setup_claims::SetupPolynomialId;
use akita_types::{
    CommittedGroup, GroupBatchStatement, OpeningClaims, PolynomialGroupClaims, ProjectedL2Message,
};
use akita_verifier::{SetupClaimAccumulator, SetupPolicy};
use common::proof_size::prove_matching_byte_model;
use forwarding_backend::{Forwarding, Hooks};
use jolt_field::{CanonicalBytes, CanonicalEncoding, One, Ring};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

const PLACEMENT: ProjectedL2Placement = ProjectedL2Placement {
    fold_level: 2,
    response_digits: ProjectedResponseDigits::DigitNorm {
        fold_digits: 2,
        log_basis: 8,
    },
    outer_opening_ring_dims: &[64, 128, 256],
};

/// Every parameter of the dense fp128 preset, with [`PLACEMENT`].
#[derive(Clone, Copy, Debug, Default)]
struct Fp128DenseProjected;

impl CommitmentConfig for Fp128DenseProjected {
    type Field = <fp128::Dense as CommitmentConfig>::Field;
    type ExtField = <fp128::Dense as CommitmentConfig>::ExtField;

    const RING_DIMENSION_SCHEDULE: akita_config::RingDimensionSchedule =
        <fp128::Dense as CommitmentConfig>::RING_DIMENSION_SCHEDULE;

    fn decomposition() -> akita_params::DecompositionParams {
        fp128::Dense::decomposition()
    }
    fn ring_challenge_config(
        d: usize,
    ) -> Result<akita_challenges::FoldChallengeDistribution, AkitaError> {
        fp128::Dense::ring_challenge_config(d)
    }
    fn sis_modulus_profile() -> SisModulusProfileId {
        fp128::Dense::sis_modulus_profile()
    }
    fn opening_basis_range() -> (u32, u32) {
        fp128::Dense::opening_basis_range()
    }
    fn inner_basis_range() -> (u32, u32) {
        fp128::Dense::inner_basis_range()
    }
    fn committed_source_class() -> akita_params::sis::CommittedSourceClass {
        fp128::Dense::committed_source_class()
    }
    fn projected_l2_placement() -> Option<ProjectedL2Placement> {
        Some(PLACEMENT)
    }
    fn schedule_family_name() -> &'static str {
        "test_fp128_dense_projected_l2"
    }
}

type F = <Fp128DenseProjected as CommitmentConfig>::Field;
type E = <Fp128DenseProjected as CommitmentConfig>::ExtField;
type NativeBackend = CpuBackend<F, E>;
type OpeningData<'a> = SelectedProverOpeningData<'a, E, CommitmentHandle<F, E>, F>;

const NV: usize = 16;
const SESSION: &[u8] = b"projected-l2-e2e";
const CHUNKING: ChunkedWitnessCfg = ChunkedWitnessCfg::default_non_chunked();

/// Commitment digest, proof length and proof digest of the opening below.
/// To regenerate, copy the `actual` line from the failure message.
const GOLDEN: &str = "fp128_dense_projected final=16:1 commitments=e35f20c835b4dae33abd63ee14faa7657994115e78cb698da1635a57a4a96290 proof_len=73965 proof=af9002098ee9cee384553fd23b76bee69d5ba75311628e55a543bb7cbed59e0b";

/// Commitment digest, proof length and proof digest of the opening below on
/// the schedule whose projected level shifts its response.
const GOLDEN_SHIFTED: &str = "fp128_dense_projected_shifted final=16:1 commitments=e35f20c835b4dae33abd63ee14faa7657994115e78cb698da1635a57a4a96290 proof_len=73955 proof=c5a24f48ce8f1e55d9b830a65b4e90d7e4da36e453c06db6562d5ee68427aebb";

/// Commitment digest, proof length and proof digest of the opening below on
/// the schedule whose projected level shifts its opening digits.
const GOLDEN_OPENING_SHIFTED: &str =
    "fp128_dense_projected_opening_shifted final=16:1 commitments=e35f20c835b4dae33abd63ee14faa7657994115e78cb698da1635a57a4a96290 proof_len=74035 proof=58c9c795a85da1be2a697bba7ea4821ca61020f938c30a518985c30ab1703fa0";

/// What the schedule's projected level shifts.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Shift {
    Nothing,
    /// The response ([`akita_params::ProjectedL2Params::shift_response`]).
    Response,
    /// The opening digits `ê`
    /// ([`akita_params::ProjectedL2Params::shift_field_segment`]).
    Opening,
}

/// Plans the single-group schedule and returns the trusted catalog holding
/// it, after checking that its fold-2 level, and only that one, is projected,
/// and shifts that level as `shift` says.
fn planned_catalog(shift: Shift) -> TrustedScheduleCatalog<Fp128DenseProjected> {
    validate_config_policy::<Fp128DenseProjected>(CHUNKING).unwrap();
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(NV));
    let policy = policy_of::<Fp128DenseProjected>(CHUNKING);
    let mut planned = akita_planner::find_schedule_with_required_projected_l2_level(
        &key,
        Fp128DenseProjected::committed_source_contract().unwrap(),
        &[],
        &policy,
        Fp128DenseProjected::ring_challenge_config,
    )
    .unwrap();
    let projected: Vec<_> = std::iter::once(&planned.schedule.root)
        .chain(&planned.schedule.recursive_folds)
        .map(|fold| fold.params.projected_response_digits())
        .collect();
    assert_eq!(
        projected.iter().position(Option::is_some),
        Some(PLACEMENT.fold_level),
        "{projected:?}"
    );
    assert_eq!(projected.iter().flatten().count(), 1, "{projected:?}");
    let digits = projected[PLACEMENT.fold_level].unwrap();
    assert_eq!(
        ProjectedResponseDigits::DigitNorm {
            fold_digits: digits.num_digits,
            log_basis: digits.log_basis,
        },
        PLACEMENT.response_digits
    );
    let params = &mut planned.schedule.recursive_folds[PLACEMENT.fold_level - 1].params;
    if shift == Shift::Opening {
        // D is priced at the opening digits' segment bound, which the shift
        // lowers, so the planned D still covers it.
        let digits = params.open().digits;
        params
            .projected_l2
            .as_mut()
            .unwrap()
            .shift_field_segment(ProjectedCells::Opening, digits)
            .unwrap();
    }
    if shift == Shift::Response {
        params
            .projected_l2
            .as_mut()
            .unwrap()
            .shift_response(digits)
            .unwrap();
        // A is priced at the level's `cap_Z2`, which the shift changes; the
        // re-priced A keeps its rank, so the schedule's geometry stands.
        let a = params.inner().matrix;
        let family = params
            .own_group()
            .fold_challenge_family(params.fold_challenge_rule())
            .unwrap();
        let repriced = akita_schedules::planner_support::l2_inner_matrix(
            &policy,
            a.ring_dimension(),
            a.input_width(),
            family.collision_operator_bound(),
            params.projected_response_cap().unwrap().unwrap(),
            akita_params::PhysicalL2NormProofShape::Direct {
                physical_response_len: a.input_width() * a.ring_dimension(),
            },
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            (repriced.output_rank(), repriced.input_width()),
            (a.output_rank(), a.input_width())
        );
        params.own_group_mut().profile.inner.matrix = repriced;
    }
    let profiles = CommittedGroupBatchProfile {
        final_group: GroupCommitPhaseParams::try_from_params(
            key.final_group,
            &planned.schedule.root.params,
        )
        .unwrap(),
        precommitteds: key.precommitteds.clone(),
    };
    let validated = ValidatedScheduleCatalog::try_new(
        Fp128DenseProjected::schedule_family_name(),
        [(profiles, planned.schedule)],
        &policy,
        Fp128DenseProjected::ring_challenge_config,
    )
    .unwrap();
    TrustedScheduleCatalog::new(validated, CHUNKING).unwrap()
}

const SHA3_256_EMPTY: [u8; 32] = [
    0xa7, 0xff, 0xc6, 0xf8, 0xbf, 0x1e, 0xd7, 0x66, 0x51, 0xc1, 0x47, 0x56, 0xa0, 0x61, 0xd6, 0x62,
    0xf5, 0x80, 0xff, 0x4d, 0xe4, 0x3b, 0x49, 0xfa, 0x82, 0xd8, 0x0a, 0x4b, 0x80, 0xf8, 0x43, 0x4a,
];

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// The planned scheme, its prover setup and the CPU backend over it.
struct Fixture {
    scheme: AkitaCommitmentScheme<Fp128DenseProjected>,
    setup: AkitaProverSetup<F>,
    backend: Arc<NativeBackend>,
}

impl Fixture {
    fn new(shift: Shift) -> Self {
        let scheme = AkitaCommitmentScheme::<Fp128DenseProjected>::new(planned_catalog(shift));
        let setup = scheme.setup_prover(NV, 1).unwrap();
        let backend = Arc::new(CpuBackend::new(setup.expanded.clone()).unwrap());
        Self {
            scheme,
            setup,
            backend,
        }
    }

    /// Commits the fixture polynomial and returns its commitment, opening
    /// point and value, and the prover's data for that opening.
    fn commit(&self) -> (CommittedGroup<F>, Vec<F>, F, OpeningData<'_>) {
        let backend = &self.backend;
        let evals = common::dense_field_evals(NV, 0x9a01_0001);
        let point = common::random_point(NV, 0x9a01_0002);
        let poly = DensePoly::from_field_evals(NV, &evals).unwrap();
        let output = backend
            .commit(
                self.scheme.schedules(),
                &backend.import_source(vec![poly]).unwrap(),
                GroupContext::scheduler_without_precommitted_groups(),
            )
            .unwrap();
        let commitment = output.committed_group;
        let opening = evals
            .iter()
            .zip(lagrange_weights(&point).unwrap())
            .fold(F::from_u64(0), |sum, (&value, weight)| sum + weight * value);
        let group =
            PolynomialGroupClaims::new(point.clone(), vec![opening], commitment.clone()).unwrap();
        let prover_data = SelectedProverOpeningData::from_committed_claims::<Fp128DenseProjected>(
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
    /// rejects a wrong claim and every proof `tamper` makes from it, and
    /// returns the commitment and proof bytes.
    fn prove_and_verify(
        &self,
        prove: impl FnOnce(OpeningData<'_>) -> Result<Vec<u8>, AkitaError>,
        tamper: impl FnOnce(&[u8]) -> Vec<Vec<u8>>,
    ) -> (Vec<u8>, Vec<u8>) {
        let (commitment, point, opening, prover_data) = self.commit();
        let selection = prover_data.selection();
        let proof =
            prove_matching_byte_model(self.scheme.schedules(), selection, || prove(prover_data));
        let verify = |proof: &[u8], claimed| {
            self.verify(
                proof,
                selection,
                (&commitment, &point, claimed),
                SetupPolicy::Check(None),
            )
        };
        verify(&proof, opening).unwrap();
        assert!(verify(&proof, opening + F::one()).is_err());
        for tampered in tamper(&proof) {
            assert!(verify(&tampered, opening).is_err());
        }

        let mut commitment_bytes = Vec::new();
        commitment
            .serialize_compressed(&mut commitment_bytes)
            .unwrap();
        (commitment_bytes, proof)
    }

    /// Proves `data` on `backend` through the prover's backend registry, as
    /// [`AkitaCommitmentScheme::batched_prove`] does; that method takes the
    /// concrete CPU backend, so it cannot run a wrapper.
    fn prove_on(
        &self,
        backend: &Forwarding<NativeBackend, FirstImageCheckFails>,
        data: OpeningData<'_>,
    ) -> Result<Vec<u8>, AkitaError> {
        let schedules = self.scheme.schedules();
        let resolved = schedules.resolve_selection(data.selection())?;
        let prefix_ids = akita_config::required_setup_prefix_slot_ids_for_schedule(
            resolved.schedule(),
            data.opening_layout(),
        )?;
        let prefixes = self
            .backend
            .import_setup_prefixes(&self.setup.prefix_slots, &prefix_ids)?;
        let mut registry = BackendRegistry::<Fp128DenseProjected>::new()?;
        let id = registry.register(backend, &prefixes)?;
        let mut route = FixedFoldRoute::new(vec![id; resolved.schedule().num_fold_levels()]);
        let mut channel = akita_transcript::new_prover_channel(SESSION);
        akita_prover::batched_prove_embedded::<Fp128DenseProjected, _>(
            self.setup.expanded.descriptor(),
            schedules,
            &registry,
            data,
            &mut channel,
            BasisMode::Lagrange,
            &mut route,
        )?;
        Ok(channel.narg_string().to_vec())
    }
}

/// A verifier set up to check its setup obligations, replaying a level with
/// its response or opening digits shifted under a deferred setup policy,
/// refuses the schedule before it reads a proof byte: the level's `ω₀` reads
/// the relation's setup share, which a deferred contribution leaves to an
/// external claim. The unshifted schedule reaches the empty proof instead.
#[test]
fn a_deferred_setup_policy_refuses_a_shifted_level_before_reading_the_proof() {
    common::run_on_large_stack(|| {
        for shift in [Shift::Nothing, Shift::Response, Shift::Opening] {
            let shifted = !matches!(shift, Shift::Nothing);
            let fixture = Fixture::new(shift);
            let (commitment, point, opening, prover_data) = fixture.commit();
            let polynomial = SetupPolynomialId::new::<F, E>(&fixture.setup.expanded, 32).unwrap();
            let mut accumulator = SetupClaimAccumulator::new(polynomial);
            let error = fixture
                .verify(
                    &[],
                    prover_data.selection(),
                    (&commitment, &point, opening),
                    SetupPolicy::Defer(&mut accumulator),
                )
                .unwrap_err();
            assert_eq!(
                matches!(error, AkitaError::UnsupportedSchedule(_)),
                shifted,
                "{error:?}"
            );
            assert!(accumulator.into_pending().is_empty());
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

/// Proves the fixture opening on the schedule `shift` selects through the
/// CPU backend, verifies it, rejects every proof `tamper` makes from it, and
/// checks its `label` line against `golden`.
fn proves_and_keeps_its_bytes(
    shift: Shift,
    label: &str,
    golden: &str,
    tamper: impl FnOnce(&[u8]) -> Vec<Vec<u8>>,
) {
    let fixture = Fixture::new(shift);
    let (commitment, proof) = fixture.prove_and_verify(
        |data| {
            fixture.scheme.batched_prove(
                &fixture.setup,
                data,
                &fixture.backend,
                SESSION,
                BasisMode::Lagrange,
            )
        },
        tamper,
    );
    let actual = format!(
        "{label} final={NV}:1 commitments={} proof_len={} proof={}",
        hex(&akita_params::digest_descriptor_bytes(&commitment)),
        proof.len(),
        hex(&akita_params::digest_descriptor_bytes(&proof)),
    );
    if golden_applies() {
        assert_eq!(actual, golden, "actual:\n{actual}");
    }
}

#[test]
fn a_planned_projected_level_proves_verifies_and_keeps_its_bytes() {
    common::run_on_large_stack(|| {
        proves_and_keeps_its_bytes(Shift::Nothing, "fp128_dense_projected", GOLDEN, |_| {
            Vec::new()
        });
    });
}

/// The level's response shift costs the shift message and one linear sum per
/// plane, which the byte model prices; the proof verifies and a wrong claim
/// is rejected.
#[test]
fn a_shifted_projected_level_proves_verifies_and_keeps_its_bytes() {
    common::run_on_large_stack(|| {
        proves_and_keeps_its_bytes(
            Shift::Response,
            "fp128_dense_projected_shifted",
            GOLDEN_SHIFTED,
            |_| Vec::new(),
        );
    });
}

/// The level's opening shift `T_E` costs one canonical field element after
/// its opening payload, which the byte model prices. The proof verifies, and
/// a wrong claim and the proof with `T_E + 1` in its place are rejected.
#[test]
fn a_projected_level_with_its_opening_shifted_proves_verifies_and_keeps_its_bytes() {
    common::run_on_large_stack(|| {
        akita_transcript::clear_thread_events();
        proves_and_keeps_its_bytes(
            Shift::Opening,
            "fp128_dense_projected_opening_shifted",
            GOLDEN_OPENING_SHIFTED,
            |proof| {
                // `T_E` is the level's first projected-L2 message: it follows
                // the opening payload, and the level shifts nothing else.
                let opening_shift = akita_transcript::thread_proof_ranges()
                    .into_iter()
                    .find(|range| {
                        let site = ProtocolSiteId::from_bytes(range.context.site_id);
                        site.family == SITE_FAMILY_PROJECTED_L2
                            && site.level as usize == PLACEMENT.fold_level
                    })
                    .unwrap();
                let bytes = opening_shift.start..opening_shift.start + opening_shift.len;
                assert_eq!(bytes.len(), F::NUM_BYTES);
                let shift = F::from_bytes_le_checked(&proof[bytes.clone()]).unwrap();
                let mut tampered = proof.to_vec();
                tampered[bytes].copy_from_slice(&(shift + F::one()).to_bytes_le_vec());
                vec![tampered]
            },
        );
    });
}

/// Hooks that fail the CPU backend's first projected-L2 image check: the
/// first `project_recursive_witness` call answers `None`, as when an image
/// misses its plan's acceptance check, and every other call forwards. They
/// count the witness-build forks, one per fold attempt, and the projections.
#[derive(Default)]
struct FirstImageCheckFails {
    forks: AtomicUsize,
    projections: AtomicUsize,
}

type WitnessBuild = <NativeBackend as ProverHandleFamily<F, E>>::WitnessBuildHandle;
type Witness = <NativeBackend as ProverHandleFamily<F, E>>::WitnessHandle;

impl Hooks<NativeBackend, F, E> for FirstImageCheckFails {
    fn fork_recursive_witness_build(
        &self,
        inner: &NativeBackend,
        build_handle: &WitnessBuild,
    ) -> Result<WitnessBuild, AkitaError> {
        self.forks.fetch_add(1, Ordering::SeqCst);
        inner.fork_recursive_witness_build(build_handle)
    }

    fn project_recursive_witness(
        &self,
        inner: &NativeBackend,
        witness: &Witness,
        shape: &ProjectedL2Shape,
        projections: &[Projection],
    ) -> Result<Option<ProjectedL2Message>, AkitaError> {
        if self.projections.fetch_add(1, Ordering::SeqCst) == 0 {
            return Ok(None);
        }
        inner.project_recursive_witness(witness, shape, projections)
    }
}

/// A failed image check aborts the projected level's fold attempt; the
/// prover forks the witness build again for an attempt at a later nonce,
/// and the proof of the accepted attempt verifies. The schedule's one
/// projected-L2 level is the only one that forks or projects. The counts
/// hold because the transcript is fixed and its second attempt passes the
/// cap.
#[test]
fn a_failed_image_check_retries_the_projected_level() {
    common::run_on_large_stack(|| {
        let fixture = Fixture::new(Shift::Nothing);
        let backend = Forwarding {
            inner: Arc::clone(&fixture.backend),
            hooks: FirstImageCheckFails::default(),
        };
        let (_, proof) =
            fixture.prove_and_verify(|data| fixture.prove_on(&backend, data), |_| Vec::new());
        assert_eq!(backend.hooks.projections.load(Ordering::SeqCst), 2);
        assert_eq!(backend.hooks.forks.load(Ordering::SeqCst), 2);
        if golden_applies() {
            let retried = hex(&akita_params::digest_descriptor_bytes(&proof));
            assert!(
                !GOLDEN.ends_with(&retried),
                "the retried proof equals the first attempt's"
            );
        }
    });
}
