//! End-to-end checks of a projected-L2 level (#538) that the planner places:
//! dense fp128 schedules whose fold-2 level bounds its response by the
//! projected L2 norm check under the digit-norm route, two fold digits of
//! radix `2^8`. At this size the digit-range route is cheaper, so the tests
//! plan with the placement required. One schedule folds on after the level
//! with the cheapest suffix; the other ends there, its terminal reading the
//! level's witness under the `I32` terminal policy that the terminal's
//! response bound needs. Each proof's length matches the schedule's byte
//! model, and its commitment and proof bytes are pinned by a golden line. A
//! backend that fails the first image check drives the level through a
//! second fold attempt. Each schedule with the level's response shifted, and
//! the first with its opening digits shifted, proves and verifies under its
//! own golden line; those folding on past the level plan it on a raw payload,
//! and the one ending at the level with its response shifted is planned over
//! quotient-lift relations. The schedule ending at the level, with the level
//! opening at radix `2^10`, proves its opening digits in 16-bit planes.
//! Checked-in one-hot schedules whose fold 1 packs, on one chunk and on two,
//! prove and verify with that fold made a projected-L2 level. The planner's own W2R3 schedule with a `Direct` level
//! at its compressed, two-chunk packed fold 1, drawing certified challenges
//! at the packing subring, proves and verifies with a packed fold 2 reading
//! the level's wide witness. W2R3's checked-in nv16 schedule with every
//! recursive fold made projected-L2, each after the first reading its
//! predecessor's projected witness, and an `I32` terminal reading the last,
//! proves and verifies.

#![allow(missing_docs)]

mod common;
#[path = "common/forwarding_backend.rs"]
mod forwarding_backend;

use akita_challenges::FoldChallengeDistribution;
use akita_config::{
    policy_of, proof_optimized::fp128, validate_config_policy, CommitmentConfig,
    TrustedScheduleCatalog, ValidatedScheduleCatalog,
};
use akita_cpu_backend::{
    AkitaProverSetup, CommitOutput, CommitmentHandle, CpuBackend, DensePoly, GroupContext,
};
use akita_error::AkitaError;
use akita_params::sis::{collision_bound, num_digits_open, sis_l2_table_key_for_collision_sq};
use akita_params::{
    lagrange_weights, padded_boolean_opening_vars, projected_acceptance_cap, suffix_opening_layout,
    BasisMode, BlockGeometry, ChallengeFilter, CheckedFoldLevel, ChunkedWitnessCfg, CommitmentPayloadMode,
    CommittedGroupBatchProfile, CommittedGroupParams, DecompositionParams, FoldParams,
    FoldSchedule, FoldSuccessor, GroupCommitPhaseParams, MultiChunkProfileId,
    OpenCommitMatrixParams, OpeningMethod, OpeningScheduleSelection, OuterCommitMatrixParams,
    PhysicalL2NormProofShape, PolynomialGroupLayout, ProjectedCells, ProjectedL2Levels,
    ProjectedL2Params, ProjectedL2Placement, ProjectedL2Shape, ProjectedResponseDigits, RelationQuotientPlan,
    RelationWitnessGeometry, RingRelationMode, ScheduleLookupKey, ScheduleSisBound, SegmentBound,
    SisL2TableKey, SisModulusProfileId, TerminalResponsePolicyId, TerminalResponseShape,
    TerminalSource, WitnessCoeffBound, WitnessLayout,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_planner::{ProjectedL2Suffix, TestRelationModeFilter};
use akita_projection::Projection;
use akita_prover::backend::{OpaqueRecursiveWitnessBuildKernel, ProverHandleFamily};
use akita_prover::{BackendRegistry, FixedFoldRoute, SelectedProverOpeningData};
use akita_schedules::PlannerPolicy;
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

const FOLD_LEVEL: usize = 2;

const RESPONSE_DIGITS: ProjectedResponseDigits = ProjectedResponseDigits::DigitNorm {
    fold_digits: 2,
    log_basis: 8,
};

const PLACEMENT: ProjectedL2Placement = ProjectedL2Placement {
    levels: ProjectedL2Levels::At {
        fold_level: FOLD_LEVEL,
        response_digits: RESPONSE_DIGITS,
    },
    outer_opening_ring_dims: &[64, 128, 256],
    opening_basis_range: (3, 6),
};

/// A config with every parameter of the dense fp128 preset, [`PLACEMENT`],
/// and the terminal response policy `$terminal_policy`.
macro_rules! dense_projected_config {
    ($(#[$doc:meta])* $config:ident, $family:literal, $terminal_policy:expr) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, Default)]
        struct $config;

        impl CommitmentConfig for $config {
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
            fn terminal_response_policy() -> TerminalResponsePolicyId {
                $terminal_policy
            }
            fn projected_l2_placement() -> Option<ProjectedL2Placement> {
                Some(PLACEMENT)
            }
            fn schedule_family_name() -> &'static str {
                $family
            }
        }
    };
}

dense_projected_config!(
    /// The dense fp128 preset with [`PLACEMENT`].
    Fp128DenseProjected,
    "test_fp128_dense_projected_l2",
    fp128::Dense::terminal_response_policy()
);
dense_projected_config!(
    /// [`Fp128DenseProjected`] under the `I32` terminal policy, which a
    /// terminal reading the projected-L2 witness needs: its responses reach
    /// `X_term = min(⌊√cap_term⌋, β_∞)`, above `i16`.
    Fp128DenseProjectedI32Terminal,
    "test_fp128_dense_projected_l2_i32_terminal",
    TerminalResponsePolicyId::I32CellsSearchedRiceV1
);

type W2R3 = fp128::OneHotMultiChunkW2R3;

/// A config with every parameter of [`fp128::OneHotMultiChunkW2R3`], a
/// `Direct` projected-L2 placement at its fold 1, which packs on two chunks,
/// and the terminal response policy `$terminal_policy`.
macro_rules! w2r3_projected_config {
    ($(#[$doc:meta])* $config:ident, $family:literal, $terminal_policy:expr) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, Default)]
        struct $config;

        impl CommitmentConfig for $config {
            type Field = <W2R3 as CommitmentConfig>::Field;
            type ExtField = <W2R3 as CommitmentConfig>::ExtField;

            const RING_DIMENSION_SCHEDULE: akita_config::RingDimensionSchedule =
                <W2R3 as CommitmentConfig>::RING_DIMENSION_SCHEDULE;
            const ROOT_ROW_BATCHING: akita_config::RootRowBatching =
                <W2R3 as CommitmentConfig>::ROOT_ROW_BATCHING;
            const EXT_DEGREE: usize = <W2R3 as CommitmentConfig>::EXT_DEGREE;
            const IS_ZK: bool = <W2R3 as CommitmentConfig>::IS_ZK;
            const ZK_SCHEDULE_FAMILY_NAME: Option<&'static str> =
                <W2R3 as CommitmentConfig>::ZK_SCHEDULE_FAMILY_NAME;

            fn decomposition() -> akita_params::DecompositionParams {
                W2R3::decomposition()
            }
            fn ring_challenge_config(
                d: usize,
            ) -> Result<akita_challenges::FoldChallengeDistribution, AkitaError> {
                W2R3::ring_challenge_config(d)
            }
            fn sis_modulus_profile() -> SisModulusProfileId {
                W2R3::sis_modulus_profile()
            }
            fn opening_basis_range() -> (u32, u32) {
                W2R3::opening_basis_range()
            }
            fn inner_basis_range() -> (u32, u32) {
                W2R3::inner_basis_range()
            }
            fn committed_source_class() -> akita_params::sis::CommittedSourceClass {
                W2R3::committed_source_class()
            }
            fn recursive_setup_planning() -> bool {
                W2R3::recursive_setup_planning()
            }
            fn selective_l2_response_model() -> akita_schedules::SelectiveL2ResponseModelId {
                W2R3::selective_l2_response_model()
            }
            fn terminal_response_policy() -> TerminalResponsePolicyId {
                $terminal_policy
            }
            fn projected_l2_placement() -> Option<ProjectedL2Placement> {
                Some(ProjectedL2Placement {
                    levels: ProjectedL2Levels::At {
                        fold_level: 1,
                        response_digits: ProjectedResponseDigits::Direct,
                    },
                    outer_opening_ring_dims: &[64],
                    opening_basis_range: (3, 6),
                })
            }
            fn schedule_family_name() -> &'static str {
                $family
            }
        }
    };
}

w2r3_projected_config!(
    /// [`fp128::OneHotMultiChunkW2R3`] with a `Direct` projected-L2 level at
    /// its fold 1.
    Fp128OneHotW2R3Projected,
    "test_fp128_onehot_w2r3_projected_l2",
    W2R3::terminal_response_policy()
);
w2r3_projected_config!(
    /// [`Fp128OneHotW2R3Projected`] under the `I32` terminal policy, which a
    /// terminal reading a projected-L2 witness needs.
    Fp128OneHotW2R3ProjectedI32Terminal,
    "test_fp128_onehot_w2r3_projected_l2_i32_terminal",
    TerminalResponsePolicyId::I32CellsSearchedRiceV1
);

type F = <fp128::Dense as CommitmentConfig>::Field;
type E = <fp128::Dense as CommitmentConfig>::ExtField;
type NativeBackend = CpuBackend<F, E>;
type OpeningData<'a> = SelectedProverOpeningData<'a, E, CommitmentHandle<F, E>, F>;

const NV: usize = 16;
const SESSION: &[u8] = b"projected-l2-e2e";
const CHUNKING: ChunkedWitnessCfg = ChunkedWitnessCfg::default_non_chunked();

/// Commitment digest, proof length and proof digest of the opening below,
/// on the schedule with the cheapest suffix after the projected-L2 level.
/// To regenerate, copy the `actual` line from the failure message.
const GOLDEN: &str = "fp128_dense_projected final=16:1 commitments=e35f20c835b4dae33abd63ee14faa7657994115e78cb698da1635a57a4a96290 proof_len=71005 proof=70be710d7b9886c3a74d9cdb727cfebeeb4bc3196e248f7cac450774a210f40b";

/// Commitment digest, proof length and proof digest of the opening below on
/// the schedule whose projected level shifts its response.
const GOLDEN_SHIFTED: &str = "fp128_dense_projected_shifted final=16:1 commitments=e35f20c835b4dae33abd63ee14faa7657994115e78cb698da1635a57a4a96290 proof_len=73955 proof=c5a24f48ce8f1e55d9b830a65b4e90d7e4da36e453c06db6562d5ee68427aebb";

/// Commitment digest, proof length and proof digest of the opening below on
/// the schedule whose projected level shifts its opening digits.
const GOLDEN_OPENING_SHIFTED: &str =
    "fp128_dense_projected_opening_shifted final=16:1 commitments=e35f20c835b4dae33abd63ee14faa7657994115e78cb698da1635a57a4a96290 proof_len=74035 proof=58c9c795a85da1be2a697bba7ea4821ca61020f938c30a518985c30ab1703fa0";

/// [`GOLDEN`] for the schedule whose terminal reads the projected-L2
/// witness.
const GOLDEN_TERMINAL_AFTER_PROJECTED: &str = "fp128_dense_projected final=16:1 commitments=e35f20c835b4dae33abd63ee14faa7657994115e78cb698da1635a57a4a96290 proof_len=87236 proof=b8ade1128c713dabcdbd17512902c875d03db08dd30a27308e6157c83c24f888";

/// [`GOLDEN_TERMINAL_AFTER_PROJECTED`] for the schedule whose projected level
/// opens at radix 2^10 ([`LevelEdit::WideOpening`]).
const GOLDEN_WIDE_OPENING: &str = "fp128_dense_projected_wide_opening final=16:1 commitments=e35f20c835b4dae33abd63ee14faa7657994115e78cb698da1635a57a4a96290 proof_len=96383 proof=1a2fc073ecaf852d3ce8e50712f729d89c6875011c1dc67955ddadbcd0c20684";

/// [`GOLDEN_SHIFTED`] for the schedule whose terminal reads the shifted
/// projected-L2 witness.
const GOLDEN_TERMINAL_AFTER_SHIFTED: &str = "fp128_dense_projected_shifted final=16:1 commitments=e35f20c835b4dae33abd63ee14faa7657994115e78cb698da1635a57a4a96290 proof_len=87248 proof=358381edfc14dafb9ebeaa397a4fb4a86c4fa9465902c6906b9a6378bc414817";

/// Commitment digest, proof length and proof digest of the one-hot opening on
/// the schedule whose packed fold 1 is projected.
const GOLDEN_PACKED: &str = "fp128_onehot_packed_projected final=15:4 commitments=3e20ae00a41f71da3d39d4cd9321e4c53859c6859df0f91236749ba8a2b2a6c7 proof_len=64160 proof=c2bd0c401a380f0004a2e1b89a38b3187946b2e72f2e616f2054224fc402669f";

/// Commitment digest, proof length and proof digest of the one-hot opening on
/// the two-chunk schedule whose packed fold 1 is projected.
const GOLDEN_PACKED_TWO_CHUNK: &str = "fp128_onehot_w2r3_packed_projected final=16:1 commitments=a5ad8d85c307bb34b43589b417fa33d48ad48d220f8befff3471889f46647b9e proof_len=77286 proof=9d6c8463fbef2b28411c08e0e1bff4638968f9b47fc850098557a76c136f46c1";

/// Commitment digest, proof length and proof digest of the one-hot opening on
/// the planned two-chunk schedule whose packed fold 1 is projected.
const GOLDEN_PLANNED_PACKED: &str = "fp128_onehot_w2r3_planned_projected final=16:1 commitments=69cbde024c833c9514d4aafdc370cece5e22db544f5acf6ca8305dacec768ff2 proof_len=73396 proof=87cb52c7fb7e092cbb3790a6ef558e43793ba91a77612e1f34b249b8ee7ac2e3";

/// Commitment digest, proof length and proof digest of the one-hot opening on
/// the two-chunk checked-in schedule with every recursive fold projected.
const GOLDEN_W2R3_EVERY_RECURSIVE_FOLD: &str = "fp128_onehot_w2r3_every_recursive_fold_projected final=16:1 commitments=a5ad8d85c307bb34b43589b417fa33d48ad48d220f8befff3471889f46647b9e proof_len=117389 proof=43669664a8856ad68047d8deedd79ee2a19ba5b45badad91bfe69b22a96d60aa";

/// What a test changes on the schedule's planned projected level.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LevelEdit {
    Nothing,
    /// Shifts the response ([`akita_params::ProjectedL2Params::shift_response`]).
    Response,
    /// Shifts the opening digits `ê`
    /// ([`akita_params::ProjectedL2Params::shift_field_segment`]).
    Opening,
    /// Opens at radix [`WIDE_OPENING_LOG_BASIS`] ([`open_projected_level_at`]).
    WideOpening,
}

impl LevelEdit {
    /// The golden-line label of a schedule edited as `self` says.
    fn label(self) -> &'static str {
        match self {
            Self::Nothing => "fp128_dense_projected",
            Self::Response => "fp128_dense_projected_shifted",
            Self::Opening => "fp128_dense_projected_opening_shifted",
            Self::WideOpening => "fp128_dense_projected_wide_opening",
        }
    }
}

/// An opening radix past the 8-bit digit planes, whose digits `ê` the
/// prover stores in `i16` cells.
const WIDE_OPENING_LOG_BASIS: u32 = 10;

/// Plans the single-group schedule of `Cfg` with `suffix` after its
/// projected-L2 level and returns the trusted catalog holding it, after
/// checking that its fold-2 level, and only that one, is projected, and
/// that under [`ProjectedL2Suffix::Terminal`] the terminal reads it, and
/// edits that level as `edit` says. A response shift needs a quotient-lift
/// relation at the level, which the cheapest schedule ending at the level
/// does not give it, so that schedule is planned over quotient-lift
/// relations alone. A shifted level the search continues past is planned
/// with [`ProjectedL2Suffix::Raw`]: on a compressed payload the cheapest
/// level takes a reduced-evaluation relation, under which the audit refuses
/// a shift, and over quotient-lift relations alone its opening digits leave
/// the balanced range of the prover's digit kernels.
fn planned_catalog<Cfg: CommitmentConfig>(
    suffix: ProjectedL2Suffix,
    edit: LevelEdit,
) -> TrustedScheduleCatalog<Cfg> {
    validate_config_policy::<Cfg>(CHUNKING).unwrap();
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(NV));
    let policy = policy_of::<Cfg>(CHUNKING);
    let relation_mode_filter =
        if edit == LevelEdit::Response && suffix == ProjectedL2Suffix::Terminal {
            TestRelationModeFilter::QuotientOnly
        } else {
            TestRelationModeFilter::All
        };
    let mut planned = akita_planner::find_schedule_with_required_projected_l2_level(
        &key,
        Cfg::committed_source_contract().unwrap(),
        &[],
        &policy,
        Cfg::ring_challenge_config,
        suffix,
        relation_mode_filter,
    )
    .unwrap();
    let projected: Vec<_> = std::iter::once(&planned.schedule.root)
        .chain(&planned.schedule.recursive_folds)
        .map(|fold| fold.params.projected_response_digits())
        .collect();
    assert_eq!(
        projected.iter().position(Option::is_some),
        Some(FOLD_LEVEL),
        "{projected:?}"
    );
    assert_eq!(projected.iter().flatten().count(), 1, "{projected:?}");
    if suffix == ProjectedL2Suffix::Terminal {
        assert_eq!(projected.len(), FOLD_LEVEL + 1, "{projected:?}");
        let layout = &planned.schedule.terminal.response_shape.layout;
        assert_eq!(layout.challenge_filter(), ChallengeFilter::Certified);
    }
    let digits = projected[FOLD_LEVEL].unwrap();
    assert_eq!(
        ProjectedResponseDigits::DigitNorm {
            fold_digits: digits.num_digits,
            log_basis: digits.log_basis,
        },
        RESPONSE_DIGITS
    );
    let params = &mut planned.schedule.recursive_folds[FOLD_LEVEL - 1].params;
    if edit == LevelEdit::Opening {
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
    if edit == LevelEdit::Response {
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
            PhysicalL2NormProofShape::Direct {
                physical_response_len: a.input_width() * a.ring_dimension(),
            },
        )
        .unwrap()
        .unwrap();
        assert_eq!(repriced.output_rank(), a.output_rank());
        params.own_group_mut().profile.inner.matrix = repriced;
        if suffix == ProjectedL2Suffix::Terminal {
            reprice_terminal(&mut planned.schedule, &policy);
        }
    }
    if edit == LevelEdit::WideOpening {
        assert_eq!(suffix, ProjectedL2Suffix::Terminal);
        open_projected_level_at(&mut planned.schedule, &policy, WIDE_OPENING_LOG_BASIS);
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
        Cfg::schedule_family_name(),
        [(profiles, planned.schedule)],
        &policy,
        Cfg::ring_challenge_config,
    )
    .unwrap();
    TrustedScheduleCatalog::new(validated, CHUNKING).unwrap()
}

/// Re-price the terminal of `schedule`, which reads its last fold, a
/// projected-L2 level, at the acceptance cap of that level's witness energy
/// under the terminal's draw and filter: A at the cap, and the response shape
/// at `X_term = min(⌊√cap⌋, β_∞)` in the cells the policy fixes for it.
fn reprice_terminal(schedule: &mut FoldSchedule, policy: &PlannerPolicy) {
    let producer = schedule.recursive_folds.len();
    let level = &schedule.recursive_folds.last().unwrap().params;
    let energy = CheckedFoldLevel::new(
        level,
        &level.opening_layout_for_final_group(level.group()).unwrap(),
        policy.claim_ext_degree,
        schedule.fold_predecessor(producer).unwrap(),
    )
    .unwrap()
    .projected_witness_energy()
    .unwrap();
    let witness_abs = schedule.witness_coeff_abs(producer).unwrap().abs();
    let rule = schedule.terminal_fold_challenge_rule();
    let terminal = &mut schedule.terminal;
    let cap = terminal
        .projected_acceptance_cap(policy.claim_ext_degree, energy)
        .unwrap();
    let a = terminal.inner.matrix;
    let repriced = akita_schedules::planner_support::l2_inner_matrix(
        policy,
        a.ring_dimension(),
        a.input_width(),
        terminal
            .fold_challenge_family(rule)
            .unwrap()
            .collision_operator_bound(),
        cap,
        akita_params::PhysicalL2NormProofShape::Direct {
            physical_response_len: a.input_width() * a.ring_dimension(),
        },
    )
    .unwrap()
    .unwrap();
    terminal.inner.matrix = repriced;
    let encoding_scale = cap.isqrt().min(
        terminal
            .response_beta_inf(policy.claim_ext_degree, witness_abs)
            .unwrap(),
    );
    let filter = terminal.response_shape.layout.challenge_filter();
    terminal.response_shape =
        TerminalResponseShape::derive(terminal, encoding_scale, policy.terminal_response_policy)
            .unwrap()
            .with_challenge_filter(filter)
            .unwrap();
    schedule
        .fix_terminal_coeff_width(policy.terminal_response_policy, policy.claim_ext_degree)
        .unwrap();
}

const SHA3_256_EMPTY: [u8; 32] = [
    0xa7, 0xff, 0xc6, 0xf8, 0xbf, 0x1e, 0xd7, 0x66, 0x51, 0xc1, 0x47, 0x56, 0xa0, 0x61, 0xd6, 0x62,
    0xf5, 0x80, 0xff, 0x4d, 0xe4, 0x3b, 0x49, 0xfa, 0x82, 0xd8, 0x0a, 0x4b, 0x80, 0xf8, 0x43, 0x4a,
];

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// The planned scheme, its prover setup and the CPU backend over it.
struct Fixture<Cfg: CommitmentConfig> {
    scheme: AkitaCommitmentScheme<Cfg>,
    setup: AkitaProverSetup<F>,
    backend: Arc<NativeBackend>,
}

impl<Cfg: CommitmentConfig<Field = F, ExtField = E>> Fixture<Cfg> {
    fn new(suffix: ProjectedL2Suffix, edit: LevelEdit) -> Self {
        let scheme = AkitaCommitmentScheme::<Cfg>::new(planned_catalog(suffix, edit));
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
        let mut registry = BackendRegistry::<Cfg>::new()?;
        let id = registry.register(backend, &prefixes)?;
        let mut route = FixedFoldRoute::new(vec![id; resolved.schedule().num_fold_levels()]);
        let mut channel = akita_transcript::new_prover_channel(SESSION);
        akita_prover::batched_prove_embedded::<Cfg, _>(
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
        for edit in [LevelEdit::Nothing, LevelEdit::Response, LevelEdit::Opening] {
            let shifted = edit != LevelEdit::Nothing;
            let fixture = Fixture::<Fp128DenseProjected>::new(ProjectedL2Suffix::Raw, edit);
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

/// Proves and verifies the planned opening of `Cfg` with `suffix` after its
/// projected-L2 level, edited as `edit` says, rejects every proof `tamper`
/// makes from it, and checks its bytes against `golden`.
fn assert_keeps_its_bytes<Cfg: CommitmentConfig<Field = F, ExtField = E>>(
    suffix: ProjectedL2Suffix,
    edit: LevelEdit,
    golden: &'static str,
    tamper: impl FnOnce(&[u8]) -> Vec<Vec<u8>> + Send + 'static,
) {
    common::run_on_large_stack(move || {
        let fixture = Fixture::<Cfg>::new(suffix, edit);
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
            "{} final={NV}:1 commitments={} proof_len={} proof={}",
            edit.label(),
            hex(&akita_params::digest_descriptor_bytes(&commitment)),
            proof.len(),
            hex(&akita_params::digest_descriptor_bytes(&proof)),
        );
        assert_golden(&actual, golden);
    });
}

/// Checks `actual` against `golden` where [`golden_applies`].
fn assert_golden(actual: &str, golden: &str) {
    if golden_applies() {
        assert_eq!(actual, golden, "actual:\n{actual}");
    }
}

#[test]
fn a_planned_projected_level_proves_verifies_and_keeps_its_bytes() {
    assert_keeps_its_bytes::<Fp128DenseProjected>(
        ProjectedL2Suffix::Searched,
        LevelEdit::Nothing,
        GOLDEN,
        |_| Vec::new(),
    );
}

/// The level's response shift costs the shift message and one linear sum per
/// plane, which the byte model prices; the proof verifies and a wrong claim
/// is rejected.
#[test]
fn a_shifted_projected_level_proves_verifies_and_keeps_its_bytes() {
    assert_keeps_its_bytes::<Fp128DenseProjected>(
        ProjectedL2Suffix::Raw,
        LevelEdit::Response,
        GOLDEN_SHIFTED,
        |_| Vec::new(),
    );
}

/// The level's opening shift `T_E` costs one canonical field element after
/// its opening payload, which the byte model prices. The proof verifies, and
/// a wrong claim and the proof with `T_E + 1` in its place are rejected.
#[test]
fn a_projected_level_with_its_opening_shifted_proves_verifies_and_keeps_its_bytes() {
    assert_keeps_its_bytes::<Fp128DenseProjected>(
        ProjectedL2Suffix::Raw,
        LevelEdit::Opening,
        GOLDEN_OPENING_SHIFTED,
        |proof| {
            // `T_E` is the level's first projected-L2 message: it follows the
            // opening payload, and the level shifts nothing else.
            let opening_shift = akita_transcript::thread_proof_ranges()
                .into_iter()
                .find(|range| {
                    let site = ProtocolSiteId::from_bytes(range.context.site_id);
                    site.family == SITE_FAMILY_PROJECTED_L2
                        && site.level as usize == FOLD_LEVEL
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
}

#[test]
fn a_terminal_reading_a_projected_witness_proves_verifies_and_keeps_its_bytes() {
    assert_keeps_its_bytes::<Fp128DenseProjectedI32Terminal>(
        ProjectedL2Suffix::Terminal,
        LevelEdit::Nothing,
        GOLDEN_TERMINAL_AFTER_PROJECTED,
        |_| Vec::new(),
    );
}

/// A projected level opening at radix 2^10 decomposes its opening digits
/// `ê` into 16-bit planes, multiplies them by D exactly, and writes them into
/// 16-bit witness cells, which the terminal reads; the proof matches the byte
/// model and verifies, and a wrong claim is rejected.
#[test]
fn a_projected_level_opening_at_radix_2_10_proves_verifies_and_keeps_its_bytes() {
    assert_keeps_its_bytes::<Fp128DenseProjectedI32Terminal>(
        ProjectedL2Suffix::Terminal,
        LevelEdit::WideOpening,
        GOLDEN_WIDE_OPENING,
        |_| Vec::new(),
    );
}

/// The terminal reads the shifted level's witness at the acceptance cap of
/// its shifted envelopes, which the audit derives, and the proof verifies.
#[test]
fn a_terminal_reading_a_shifted_projected_witness_proves_verifies_and_keeps_its_bytes() {
    assert_keeps_its_bytes::<Fp128DenseProjectedI32Terminal>(
        ProjectedL2Suffix::Terminal,
        LevelEdit::Response,
        GOLDEN_TERMINAL_AFTER_SHIFTED,
        |_| Vec::new(),
    );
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
fn assert_a_failed_image_check_retries<Cfg: CommitmentConfig<Field = F, ExtField = E>>(
    suffix: ProjectedL2Suffix,
    golden: &'static str,
) {
    common::run_on_large_stack(move || {
        let fixture = Fixture::<Cfg>::new(suffix, LevelEdit::Nothing);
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
                !golden.ends_with(&retried),
                "the retried proof equals the first attempt's"
            );
        }
    });
}

#[test]
fn a_failed_image_check_retries_the_projected_level() {
    assert_a_failed_image_check_retries::<Fp128DenseProjected>(ProjectedL2Suffix::Searched, GOLDEN);
}

#[test]
fn a_failed_image_check_retries_the_projected_level_the_terminal_reads() {
    assert_a_failed_image_check_retries::<Fp128DenseProjectedI32Terminal>(
        ProjectedL2Suffix::Terminal,
        GOLDEN_TERMINAL_AFTER_PROJECTED,
    );
}

/// The honest abort bits `a_j` of a converted level's one part.
const HONEST_ABORT_BITS: u32 = 40;

/// The Euclidean table key at `ring_dimension` that covers
/// [`collision_bound`] of a square-sum cap `cap`.
fn euclidean_key(policy: &PlannerPolicy, ring_dimension: usize, cap: u128) -> SisL2TableKey {
    let Some(ScheduleSisBound::L2Squared(collision)) =
        collision_bound(SegmentBound::L2Squared { cap })
    else {
        panic!("a Euclidean collision bound for cap {cap}");
    };
    sis_l2_table_key_for_collision_sq(
        policy.sis_security_policy,
        policy.sis_l2_table_digest,
        policy.sis_modulus_profile,
        ring_dimension as u32,
        collision,
    )
    .expect("a Euclidean table row")
}

/// A draw a projected-L2 level makes: a family and the filter it is drawn
/// under.
type Draw = (FoldChallengeDistribution, ChallengeFilter);

/// `lp` as a projected-L2 level of one part drawing `config` under `filter`
/// ([`ProjectedL2Params::whole_segments`]): response digits of radix
/// `2^log_basis`, the acceptance cap `⌈t·κ₂²·E_s⌉` over its sources' honest
/// energy at `predecessor_abs`, and its keys priced under that form
/// ([`price_projected_keys`]). The `Γ` of a packed certified draw reads A's
/// route, so no row makes one.
fn projected_draw(
    lp: &CommittedGroupParams,
    policy: &PlannerPolicy,
    predecessor_abs: u64,
    log_basis: u32,
    (config, filter): Draw,
) -> CommittedGroupParams {
    let mut lp = lp.clone();
    assert!(
        filter == ChallengeFilter::Unfiltered
            || lp.opening_method() == OpeningMethod::EvaluationTrace
    );
    lp.own_group_mut().opening.fold_challenge_config = config;
    let energy = lp.honest_source_energy(Some(predecessor_abs)).unwrap();
    let acceptance_cap = projected_acceptance_cap(config.challenge_l2_sq_max(), energy).unwrap();
    attach_stored_form(&mut lp, policy, acceptance_cap, log_basis, filter);
    price_projected_keys(&mut lp, policy);
    // A's rank and the level's block count size `t̂` and `ê`, so the stored
    // form is rebuilt once A, B and D take their ranks and widths.
    attach_stored_form(&mut lp, policy, acceptance_cap, log_basis, filter);
    price_projected_keys(&mut lp, policy);
    lp
}

/// Gives `lp` the stored form of a projected-L2 level of one part at
/// `acceptance_cap` ([`ProjectedL2Params::whole_segments`]), its pieces
/// sized by `lp`'s current geometry.
fn attach_stored_form(
    lp: &mut CommittedGroupParams,
    policy: &PlannerPolicy,
    acceptance_cap: u128,
    log_basis: u32,
    filter: ChallengeFilter,
) {
    let opening = lp.opening_layout_for_final_group(lp.group()).unwrap();
    lp.projected_l2 = Some(
        ProjectedL2Params::whole_segments(
            lp,
            &opening,
            policy.claim_ext_degree,
            acceptance_cap,
            log_basis,
            filter,
            HONEST_ABORT_BITS,
        )
        .unwrap(),
    );
}

/// Prices the keys of the projected-L2 level `lp` under its stored form: A
/// on the Euclidean key of the level's `cap_Z2` at the drawn family's `Γ`,
/// and B and D, at their widths in `lp`'s geometry, on the Euclidean keys of
/// their square-sum caps.
fn price_projected_keys(lp: &mut CommittedGroupParams, policy: &PlannerPolicy) {
    let gamma = lp
        .own_group()
        .fold_challenge_family(lp.fold_challenge_rule())
        .unwrap()
        .collision_operator_bound();
    let cap_z2 = lp.projected_response_cap().unwrap().unwrap();
    let a = lp.inner().matrix;
    lp.own_group_mut().profile.inner.matrix = akita_schedules::planner_support::l2_inner_matrix(
        policy,
        a.ring_dimension(),
        a.input_width(),
        gamma,
        cap_z2,
        PhysicalL2NormProofShape::Direct {
            physical_response_len: a.input_width() * a.ring_dimension(),
        },
    )
    .unwrap()
    .unwrap();
    let stored = lp.projected_l2.clone().unwrap();
    let cap = |cells| match stored.segment_bound(cells) {
        Some(SegmentBound::L2Squared { cap }) => cap,
        bound => panic!("{cells:?} bound {bound:?}"),
    };
    let outer_width = lp
        .own_group()
        .profile
        .derive_slice_geometry()
        .unwrap()
        .physical_input_width();
    let outer = lp.outer().matrix;
    lp.own_group_mut().profile.outer.matrix = OuterCommitMatrixParams::try_new_l2_with_min_rank(
        euclidean_key(
            policy,
            outer.ring_dimension(),
            cap(ProjectedCells::InnerImage),
        ),
        outer_width,
    )
    .unwrap();
    assert!(lp.precommitted_groups().is_empty() && lp.setup_prefix().is_none());
    let open_width = lp
        .own_group()
        .d_segment_width(policy.claim_ext_degree, lp.role_dims().d_d())
        .unwrap();
    lp.open_matrix = OpenCommitMatrixParams::try_new_l2_with_min_rank(
        euclidean_key(
            policy,
            lp.open_matrix.ring_dimension(),
            cap(ProjectedCells::Opening),
        ),
        open_width,
    )
    .unwrap();
}

/// Makes `schedule.recursive_folds[fold]` a projected-L2 level of one part
/// under `draw` ([`projected_draw`]) and carries its output into its
/// successor ([`carry_output`]).
fn project_fold(
    schedule: &mut FoldSchedule,
    policy: &PlannerPolicy,
    fold: usize,
    log_basis: u32,
    draw: Draw,
) {
    let predecessor_abs = schedule.witness_coeff_abs(fold).unwrap().abs();
    let lp = &mut schedule.recursive_folds[fold].params;
    *lp = projected_draw(lp, policy, predecessor_abs, log_basis, draw);
    carry_output(schedule, policy, fold);
}

/// Makes the projected-L2 level of `schedule`, which its terminal reads,
/// open at radix `2^log_basis`: the canonical opening depth there and D's
/// segment width at that depth, the stored form rebuilt over the resized `ê` as one
/// part ([`attach_stored_form`]) at the planned acceptance cap, response
/// radix and challenge filter, its keys priced under that form
/// ([`price_projected_keys`]), and the terminal fitted to the resized witness
/// ([`carry_output`]) and re-priced ([`reprice_terminal`]). The level keeps
/// its reduced evaluation relation, the one under which the prover admits
/// `i16` opening digits.
fn open_projected_level_at(schedule: &mut FoldSchedule, policy: &PlannerPolicy, log_basis: u32) {
    let fold = FOLD_LEVEL - 1;
    let lp = &mut schedule.recursive_folds[fold].params;
    assert_eq!(lp.ring_relation_mode, RingRelationMode::ReducedEvaluation);
    let planned = lp.projected_l2.clone().unwrap();
    let d_width = |lp: &CommittedGroupParams| {
        lp.own_group()
            .d_segment_width(policy.claim_ext_degree, lp.open_matrix.ring_dimension())
            .unwrap()
    };
    assert_eq!(d_width(lp), lp.open_matrix.input_width());
    let opening = &mut lp.own_group_mut().opening;
    opening.log_basis_open = log_basis;
    opening.num_digits_open = num_digits_open(DecompositionParams {
        log_basis,
        ..policy.decomposition
    });
    lp.open_matrix = lp.open_matrix.with_input_width(d_width(lp));
    attach_stored_form(
        lp,
        policy,
        planned.response_acceptance_cap,
        planned.response_log_basis,
        planned.challenge_filter,
    );
    price_projected_keys(lp, policy);
    carry_output(schedule, policy, fold);
    reprice_terminal(schedule, policy);
}

/// Sets the output of `schedule.recursive_folds[fold]` to the length its
/// geometry produces and carries it into its successor, a fold or the
/// terminal, whose block count and group grow with it. A fold successor
/// takes the chunk ends it inherits from the level's witness
/// ([`inherited_chunks`]).
fn carry_output(schedule: &mut FoldSchedule, policy: &PlannerPolicy, fold: usize) {
    let params = &schedule.recursive_folds[fold].params;
    let output = akita_schedules::planner_support::planned_next_witness_len(
        policy.decomposition.field_bits(),
        policy.claim_ext_degree,
        params,
        1,
        params.witness_chunk.num_chunks,
    )
    .unwrap()
    .unwrap();
    schedule.recursive_folds[fold].output_witness_len = output;
    let producer = schedule.recursive_folds[fold].clone();
    let grow = |blocks: &mut BlockGeometry, ring_dimension: usize| {
        blocks.live_ring_elements_per_claim = output.div_ceil(ring_dimension);
        blocks.live_blocks = blocks
            .live_ring_elements_per_claim
            .div_ceil(blocks.positions_per_block);
    };
    match schedule.recursive_folds.get_mut(fold + 1) {
        Some(successor) => {
            let (input_witness_len, ends) = inherited_chunks(&producer, &successor.params, policy);
            assert_eq!(input_witness_len, output);
            successor.input_witness_len = output;
            successor.params.witness_chunk_ends = ends;
            let ring_dimension = successor.params.d_a();
            let profile = &mut successor.params.own_group_mut().profile;
            grow(&mut profile.blocks, ring_dimension);
            profile.group = PolynomialGroupLayout::new(
                padded_boolean_opening_vars(
                    profile.blocks.live_ring_elements_per_claim * ring_dimension,
                )
                .unwrap(),
                profile.group.num_polynomials(),
            );
        }
        None => {
            let terminal = &mut schedule.terminal;
            terminal.input_witness_len = output;
            let ring_dimension = terminal.d_a();
            grow(&mut terminal.blocks, ring_dimension);
        }
    }
}

/// The input length and chunk ends a fold of `successor`'s parameters
/// inherits from the witness of `producer`, a recursive fold without a setup
/// prefix: the producer's witness chunks aligned to the successor's source
/// blocks, as the audit derives them.
fn inherited_chunks(
    producer: &FoldParams,
    successor: &CommittedGroupParams,
    policy: &PlannerPolicy,
) -> (usize, Vec<usize>) {
    let params = &producer.params;
    let opening = suffix_opening_layout(producer.input_witness_len, None).unwrap();
    WitnessLayout::new(
        params,
        &opening,
        &RelationWitnessGeometry::for_level(params, &opening, policy.claim_ext_degree).unwrap(),
        params.witness_chunk.num_chunks,
        RelationQuotientPlan::for_field_bits(params, policy.decomposition.field_bits()).unwrap(),
    )
    .unwrap()
    .chunk_shape()
    .unwrap()
    .align(
        FoldSuccessor::Recursive(successor)
            .source_block_len()
            .unwrap(),
        successor.witness_chunk.num_chunks,
    )
    .unwrap()
}

/// The checked-in `Base` catalog's schedule for a group of `layout`, edited
/// by `edit` under the policy of `Cfg`, as a trusted `Cfg` catalog.
fn edited_catalog<Base: CommitmentConfig, Cfg: CommitmentConfig>(
    chunking: ChunkedWitnessCfg,
    layout: PolynomialGroupLayout,
    edit: impl FnOnce(&mut FoldSchedule, &PlannerPolicy),
) -> TrustedScheduleCatalog<Cfg> {
    let policy = policy_of::<Cfg>(chunking);
    let catalog = akita_config::test_support::workspace_schedule_catalog::<Base>(chunking).unwrap();
    let row = catalog
        .resolve_key(&ScheduleLookupKey::single(layout))
        .unwrap();
    let (profiles, mut schedule) = (row.profiles().clone(), row.schedule().clone());
    edit(&mut schedule, &policy);
    let validated = ValidatedScheduleCatalog::try_new(
        Cfg::schedule_family_name(),
        [(profiles, schedule)],
        &policy,
        Cfg::ring_challenge_config,
    )
    .unwrap();
    TrustedScheduleCatalog::new(validated, chunking).unwrap()
}

/// The checked-in `Cfg` catalog's schedule for a group of `layout`, whose
/// fold 1 packs at `s` on `num_chunks` chunks, with that fold made a
/// projected-L2 level ([`project_fold`]).
fn packed_projected_catalog<Cfg: CommitmentConfig>(
    chunking: ChunkedWitnessCfg,
    layout: PolynomialGroupLayout,
    (s, num_chunks): (usize, usize),
    log_basis: u32,
) -> TrustedScheduleCatalog<Cfg> {
    edited_catalog::<Cfg, Cfg>(chunking, layout, |schedule, policy| {
        let lp = &schedule.recursive_folds[0].params;
        assert_eq!(
            (lp.opening_method(), lp.witness_chunk.num_chunks),
            (
                OpeningMethod::SubringCoefficientPacking {
                    challenge_subring_dimension: s,
                },
                num_chunks
            )
        );
        let production = FoldChallengeDistribution::production_for_ring_dim(s).unwrap();
        project_fold(
            schedule,
            policy,
            0,
            log_basis,
            (production, ChallengeFilter::Unfiltered),
        );
    })
}

/// A recursive fold of a checked-in schedule, by its opening method, chunk
/// count and payload mode, and the draw it makes as a projected-L2 level.
#[derive(Clone, Copy)]
struct ProjectedFold {
    opening_method: OpeningMethod,
    num_chunks: usize,
    payload_mode: CommitmentPayloadMode,
    draw: Draw,
}

/// The checked-in `Base` catalog's schedule for a group of `layout`, whose
/// recursive folds have the shapes of `folds`, as a `Cfg` catalog with each
/// fold made a projected-L2 level at its opening radix under its draw
/// ([`project_fold`]), each but the first reading its predecessor's projected
/// witness, and the terminal re-priced to read the last drawing the production
/// family unfiltered ([`reprice_terminal`]).
fn every_recursive_fold_catalog<Base: CommitmentConfig, Cfg: CommitmentConfig>(
    chunking: ChunkedWitnessCfg,
    layout: PolynomialGroupLayout,
    folds: &[ProjectedFold],
) -> TrustedScheduleCatalog<Cfg> {
    edited_catalog::<Base, Cfg>(chunking, layout, |schedule, policy| {
        let shape = |fold: &FoldParams| {
            (
                fold.params.opening_method(),
                fold.params.witness_chunk.num_chunks,
                fold.params.payload_mode,
            )
        };
        assert_eq!(
            schedule
                .recursive_folds
                .iter()
                .map(shape)
                .collect::<Vec<_>>(),
            folds
                .iter()
                .map(|fold| (fold.opening_method, fold.num_chunks, fold.payload_mode))
                .collect::<Vec<_>>()
        );
        for (index, fold) in folds.iter().enumerate() {
            let log_basis = schedule.recursive_folds[index]
                .params
                .open()
                .digits
                .log_basis;
            project_fold(schedule, policy, index, log_basis, fold.draw);
        }
        schedule.terminal.fold_challenge_config =
            FoldChallengeDistribution::production_for_ring_dim(64).unwrap();
        reprice_terminal(schedule, policy);
    })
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
    format!(
        "{label} final={num_vars}:{num_polys} commitments={} proof_len={} proof={}",
        hex(&akita_params::digest_descriptor_bytes(&commitment_bytes)),
        proof.len(),
        hex(&akita_params::digest_descriptor_bytes(&proof)),
    )
}

/// A one-chunk fold-1 level that packs at `s = 128` on `d_A = 256` proves as
/// a projected-L2 level, on a group of four polynomials.
#[test]
fn a_packed_projected_fold_one_proves_and_verifies() {
    common::run_on_large_stack(|| {
        let chunking = ChunkedWitnessCfg::default_non_chunked();
        let layout = PolynomialGroupLayout::new(15, 4);
        let catalog = packed_projected_catalog::<fp128::OneHot>(chunking, layout, (128, 1), 4);
        let actual = prove_and_verify_one_hot(catalog, "fp128_onehot_packed_projected", layout);
        assert_golden(&actual, GOLDEN_PACKED);
    });
}

/// A two-chunk fold-1 level that packs at `s = d_A = 64` proves as a
/// projected-L2 level, whose pieces each lie in one chunk's segment and whose
/// acceptance bounds the sum of the chunks' squared response norms.
#[test]
fn a_packed_two_chunk_projected_fold_proves_and_verifies() {
    common::run_on_large_stack(|| {
        let chunking = MultiChunkProfileId::W2R3.cfg();
        let layout = PolynomialGroupLayout::singleton(16);
        let catalog =
            packed_projected_catalog::<fp128::OneHotMultiChunkW2R3>(chunking, layout, (64, 2), 5);
        let actual =
            prove_and_verify_one_hot(catalog, "fp128_onehot_w2r3_packed_projected", layout);
        assert_golden(&actual, GOLDEN_PACKED_TWO_CHUNK);
    });
}

/// The planner's schedule for [`Fp128OneHotW2R3Projected`]: its compressed,
/// two-chunk packed fold 1 is a `Direct` projected-L2 level drawing the
/// certified production family at `s = 128`, so its challenges are
/// symmetrized; its witness outgrows the packed cells, and its packed fold 2
/// reads that witness.
#[test]
fn a_planned_packed_projected_level_proves_and_verifies() {
    common::run_on_large_stack(|| {
        let chunking = MultiChunkProfileId::W2R3.cfg();
        validate_config_policy::<Fp128OneHotW2R3Projected>(chunking).unwrap();
        let layout = PolynomialGroupLayout::singleton(NV);
        let key = ScheduleLookupKey::single(layout);
        let policy = policy_of::<Fp128OneHotW2R3Projected>(chunking);
        let schedule = akita_planner::find_schedule_with_required_projected_l2_level(
            &key,
            Fp128OneHotW2R3Projected::committed_source_contract().unwrap(),
            &[],
            &policy,
            Fp128OneHotW2R3Projected::ring_challenge_config,
            ProjectedL2Suffix::Searched,
            TestRelationModeFilter::All,
        )
        .unwrap()
        .schedule;
        let level = &schedule.recursive_folds[0].params;
        assert_eq!(
            level.opening_method(),
            OpeningMethod::SubringCoefficientPacking {
                challenge_subring_dimension: 128
            }
        );
        assert_eq!(
            level.projected_l2.as_ref().unwrap().challenge_filter,
            ChallengeFilter::Certified
        );
        assert!(!schedule.witness_coeff_abs(1).unwrap().fits_packed());
        let profiles = CommittedGroupBatchProfile {
            final_group: GroupCommitPhaseParams::try_from_params(
                key.final_group,
                &schedule.root.params,
            )
            .unwrap(),
            precommitteds: vec![],
        };
        let validated = ValidatedScheduleCatalog::try_new(
            Fp128OneHotW2R3Projected::schedule_family_name(),
            [(profiles, schedule)],
            &policy,
            Fp128OneHotW2R3Projected::ring_challenge_config,
        )
        .unwrap();
        let catalog: TrustedScheduleCatalog<Fp128OneHotW2R3Projected> =
            TrustedScheduleCatalog::new(validated, chunking).unwrap();
        let actual =
            prove_and_verify_one_hot(catalog, "fp128_onehot_w2r3_planned_projected", layout);
        assert_golden(&actual, GOLDEN_PLANNED_PACKED);
    });
}

/// The two-chunk one-hot checked-in schedule with every recursive fold a
/// projected-L2 level drawing the production family at 64 unfiltered:
/// packed folds 1 and 2 at `s = 64` on two chunks, compressed then raw, then
/// two evaluation-trace folds, where the certified `(31, 11)` shell leaves A's
/// rank unchanged at a larger acceptance cap. Each fold after the first reads
/// its predecessor's `Closed` bound, and the terminal reads the last.
#[test]
fn every_recursive_fold_of_a_packed_schedule_projected_proves_and_verifies() {
    common::run_on_large_stack(|| {
        let chunking = MultiChunkProfileId::W2R3.cfg();
        let layout = PolynomialGroupLayout::singleton(16);
        let draw = (
            FoldChallengeDistribution::production_for_ring_dim(64).unwrap(),
            ChallengeFilter::Unfiltered,
        );
        let packed = |payload_mode| ProjectedFold {
            opening_method: OpeningMethod::SubringCoefficientPacking {
                challenge_subring_dimension: 64,
            },
            num_chunks: 2,
            payload_mode,
            draw,
        };
        let evaluation_trace = ProjectedFold {
            opening_method: OpeningMethod::EvaluationTrace,
            num_chunks: 1,
            payload_mode: CommitmentPayloadMode::Raw,
            draw,
        };
        let folds = [
            packed(CommitmentPayloadMode::Compressed),
            packed(CommitmentPayloadMode::Raw),
            evaluation_trace,
            evaluation_trace,
        ];
        let catalog = every_recursive_fold_catalog::<W2R3, Fp128OneHotW2R3ProjectedI32Terminal>(
            chunking, layout, &folds,
        );
        let schedule = catalog
            .resolve_key(&ScheduleLookupKey::single(layout))
            .unwrap()
            .schedule()
            .clone();
        assert_eq!(schedule.recursive_folds.len(), folds.len());
        for (fold, expected) in schedule.recursive_folds.iter().zip(&folds) {
            assert_eq!(
                (
                    fold.params.fold_challenge_config(),
                    fold.params
                        .projected_l2
                        .as_ref()
                        .map(|stored| stored.challenge_filter)
                ),
                (expected.draw.0, Some(expected.draw.1))
            );
        }
        for level in 1..=folds.len() {
            assert!(matches!(
                schedule.witness_coeff_abs(level).unwrap(),
                WitnessCoeffBound::Closed(_)
            ));
        }
        assert_eq!(schedule.terminal_source(), TerminalSource::ProjectedL2);
        let actual = prove_and_verify_one_hot(
            catalog,
            "fp128_onehot_w2r3_every_recursive_fold_projected",
            layout,
        );
        assert_golden(&actual, GOLDEN_W2R3_EVERY_RECURSIVE_FOLD);
    });
}
