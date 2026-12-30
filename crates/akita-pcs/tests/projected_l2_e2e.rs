//! End-to-end checks of a projected-L2 level (#538) that the planner places:
//! dense fp128 schedules whose fold-2 level bounds its response by the
//! projected L2 norm check under the digit-norm route, two fold digits of
//! radix `2^8`. At this size the digit-range route is cheaper, so the tests
//! plan with the placement required. One schedule folds on after the level
//! with the cheapest suffix; the other ends there, its terminal reading the
//! level's witness under the `I32` terminal policy that the terminal's
//! response bound needs. Each proof's length matches the schedule's byte
//! model, and its commitment and proof bytes are pinned by a golden line.
//! Each schedule with the level's response shifted, and the first with its
//! opening digits shifted, proves and verifies under its own golden line;
//! those folding on past the level plan it on a raw payload, and the one
//! ending at the level with its response shifted is planned over
//! quotient-lift relations. The schedule ending at the level, with the level
//! opening at radix `2^10`, proves its opening digits in 16-bit planes.
//! Checked-in one-hot schedules whose fold 1 packs, on one chunk and on two,
//! prove and verify with that fold made a projected-L2 level. The planner's
//! own W2R3 schedule with a `Direct` level at its compressed, two-chunk
//! packed fold 1, drawing certified challenges at the packing subring,
//! proves and verifies with a packed fold 2 reading the level's wide
//! witness. The first schedule with its level in the twelve-group
//! projection layout proves and verifies under its own golden line. The
//! dense `2^26` and one-hot `2^30` schedules with a projected-L2 level at
//! every fold, replayed through the planner, prove and verify, as do the
//! rows of the projected-L2 schedule set (ignored by default for their
//! size). Each submodule under `projected_l2_e2e/` holds the rows of one
//! feature.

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
    lagrange_weights, padded_boolean_opening_vars, projected_acceptance_cap,
    shifted_field_segment_digits, BasisMode, BlockGeometry, ChallengeFilter, CheckedFoldLevel,
    ChunkedWitnessCfg, CommittedGroupBatchProfile, CommittedGroupParams, DecompositionParams,
    FoldSchedule, GroupCommitPhaseParams, HonestSource, MultiChunkProfileId,
    OpenCommitMatrixParams, OpeningMethod, OpeningScheduleSelection, OuterCommitMatrixParams,
    PhysicalL2NormProofShape, PolynomialGroupLayout, ProjectedCells, ProjectedL2Levels,
    ProjectedL2Params, ProjectedL2Placement, ProjectedLayout, ProjectedResponseDigits,
    ProjectedShifts, RingRelationMode, ScheduleLookupKey, ScheduleSisBound, SegmentBound,
    SisL2TableKey, SisModulusProfileId, TerminalResponsePolicyId, TerminalResponseShape,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_planner::{ProjectedL2Suffix, TestRelationModeFilter};
use akita_prover::SelectedProverOpeningData;
use akita_schedules::PlannerPolicy;
use akita_serialization::AkitaSerialize;
use akita_transcript::{ProtocolSiteId, SITE_FAMILY_PROJECTED_L2};
use akita_types::setup_claims::SetupPolynomialId;
use akita_types::{CommittedGroup, GroupBatchStatement, OpeningClaims, PolynomialGroupClaims};
use akita_verifier::{SetupClaimAccumulator, SetupPolicy};
use common::proof_size::prove_matching_byte_model;
use jolt_field::{CanonicalBytes, CanonicalEncoding, One, Ring};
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

/// A config with every parameter of the dense fp128 preset, the placement
/// `$placement`, and the terminal response policy `$terminal_policy`.
macro_rules! dense_projected_config {
    ($(#[$doc:meta])* $config:ident, $family:literal, $placement:expr, $terminal_policy:expr) => {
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
                Some($placement)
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
    PLACEMENT,
    fp128::Dense::terminal_response_policy()
);
dense_projected_config!(
    /// [`Fp128DenseProjected`] under the `I32` terminal policy, which a
    /// terminal reading the projected-L2 witness needs: its responses reach
    /// `X_term = min(⌊√cap_term⌋, β_∞)`, above `i16`.
    Fp128DenseProjectedI32Terminal,
    "test_fp128_dense_projected_l2_i32_terminal",
    PLACEMENT,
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

// Declared after the config macros, which these modules invoke.
#[path = "projected_l2_e2e/direct.rs"]
mod direct;
#[path = "projected_l2_e2e/every_recursive_fold.rs"]
mod every_recursive_fold;
#[path = "projected_l2_e2e/fp64_tensor.rs"]
mod fp64_tensor;
#[path = "projected_l2_e2e/image_check_retry.rs"]
mod image_check_retry;
#[path = "projected_l2_e2e/layout.rs"]
mod layout;
#[path = "projected_l2_e2e/packed_shifts.rs"]
mod packed_shifts;
#[path = "projected_l2_e2e/root.rs"]
mod root;
#[path = "projected_l2_e2e/schedule_set.rs"]
mod schedule_set;
#[path = "projected_l2_e2e/study_rows.rs"]
mod study_rows;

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
const GOLDEN: &str = "fp128_dense_projected final=16:1 commitments=e35f20c835b4dae33abd63ee14faa7657994115e78cb698da1635a57a4a96290 proof_len=71055 proof=b4e785cebedfb07f4e5f332658597630aafb7a3426749033910521c8fa71a374";

/// Commitment digest, proof length and proof digest of the opening below on
/// the schedule whose projected level shifts its response alone.
const GOLDEN_SHIFTED: &str = "fp128_dense_projected_shifted final=16:1 commitments=e35f20c835b4dae33abd63ee14faa7657994115e78cb698da1635a57a4a96290 proof_len=74919 proof=5b16b21dba018495b560aa95db253518e000be813d28878d77b6e608d9123243";

/// Commitment digest, proof length and proof digest of the opening below on
/// the schedule ending at its projected level, which shifts its opening
/// digits alone.
const GOLDEN_OPENING_SHIFTED: &str =
    "fp128_dense_projected_opening_shifted final=16:1 commitments=e35f20c835b4dae33abd63ee14faa7657994115e78cb698da1635a57a4a96290 proof_len=92676 proof=652701952695f28ee24296d5d4c1610ca9b59b993b6c8e82fb901e6824fdd001";

/// [`GOLDEN`] for the schedule whose terminal reads the projected-L2
/// witness.
const GOLDEN_TERMINAL_AFTER_PROJECTED: &str = "fp128_dense_projected final=16:1 commitments=e35f20c835b4dae33abd63ee14faa7657994115e78cb698da1635a57a4a96290 proof_len=83959 proof=889de2814e6f2b68f2e751231d2f9c3dbd02ec6428ba892491d417da79f23320";

/// [`GOLDEN_TERMINAL_AFTER_PROJECTED`] for the schedule whose projected level
/// opens at radix 2^10 ([`LevelEdit::WideOpening`]).
const GOLDEN_WIDE_OPENING: &str = "fp128_dense_projected_wide_opening final=16:1 commitments=e35f20c835b4dae33abd63ee14faa7657994115e78cb698da1635a57a4a96290 proof_len=95742 proof=3819e0a460f36b47be8c9372890d728987cdbeac63806dba3236a126eef57bc2";

/// [`GOLDEN_SHIFTED`] for the schedule whose terminal reads the projected-L2
/// witness, the level's response shifted alone.
const GOLDEN_TERMINAL_AFTER_SHIFTED: &str = "fp128_dense_projected_shifted final=16:1 commitments=e35f20c835b4dae33abd63ee14faa7657994115e78cb698da1635a57a4a96290 proof_len=87248 proof=358381edfc14dafb9ebeaa397a4fb4a86c4fa9465902c6906b9a6378bc414817";

/// Commitment digest, proof length and proof digest of the one-hot opening on
/// the schedule whose packed fold 1 is projected.
const GOLDEN_PACKED: &str = "fp128_onehot_packed_projected final=15:4 commitments=3e20ae00a41f71da3d39d4cd9321e4c53859c6859df0f91236749ba8a2b2a6c7 proof_len=64160 proof=c2bd0c401a380f0004a2e1b89a38b3187946b2e72f2e616f2054224fc402669f";

/// Commitment digest, proof length and proof digest of the one-hot opening on
/// the two-chunk schedule whose packed fold 1 is projected.
const GOLDEN_PACKED_TWO_CHUNK: &str = "fp128_onehot_w2r3_packed_projected final=16:1 commitments=a5ad8d85c307bb34b43589b417fa33d48ad48d220f8befff3471889f46647b9e proof_len=77286 proof=9d6c8463fbef2b28411c08e0e1bff4638968f9b47fc850098557a76c136f46c1";

/// Commitment digest, proof length and proof digest of the one-hot opening on
/// the planned two-chunk schedule whose packed fold 1 is projected.
const GOLDEN_PLANNED_PACKED: &str = "fp128_onehot_w2r3_planned_projected final=16:1 commitments=a5ad8d85c307bb34b43589b417fa33d48ad48d220f8befff3471889f46647b9e proof_len=73378 proof=d4995a7de3f5c96ae4edf71fe4655ab41bdc52e673e3887c30383ebd7cec186f";

/// What a test changes on the schedule's planned projected level.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LevelEdit {
    Nothing,
    /// Gives the level its unshifted stored form ([`unshift_level`]); the
    /// planner's own form may shift the level's segments.
    Unshifted,
    /// Gives the level its unshifted stored form, then shifts its response
    /// alone ([`ProjectedL2Params::shift_response`]).
    Response,
    /// Gives the level its unshifted stored form, then shifts its opening
    /// digits `ê` alone ([`ProjectedL2Params::shift_field_segment`]).
    Opening,
    /// Opens at radix [`WIDE_OPENING_LOG_BASIS`] ([`open_projected_level_at`]).
    WideOpening,
    /// Plans the level's parts in the twelve-group projection layout.
    TwelveGroup,
}

impl LevelEdit {
    /// The golden-line label of a schedule edited as `self` says.
    fn label(self) -> &'static str {
        match self {
            Self::Nothing => "fp128_dense_projected",
            Self::Unshifted => "fp128_dense_projected_unshifted",
            Self::Response => "fp128_dense_projected_shifted",
            Self::Opening => "fp128_dense_projected_opening_shifted",
            Self::WideOpening => "fp128_dense_projected_wide_opening",
            Self::TwelveGroup => "fp128_dense_projected_twelve_group",
        }
    }
}

/// An opening radix past the 8-bit digit planes, whose digits `ê` the
/// prover stores in `i16` cells.
const WIDE_OPENING_LOG_BASIS: u32 = 10;

/// Plans the single-group schedule of `Cfg` with `suffix` after its
/// projected-L2 level and returns the trusted catalog holding it, after
/// checking that the level `Cfg`'s placement names, and only that one, is
/// projected at the placement's response digits, and that under
/// [`ProjectedL2Suffix::Terminal`] the terminal reads it, and edits that
/// level as `edit` says. The schedule ending at a level with its response
/// shifted is planned over quotient-lift relations alone, and a shifted
/// level the search continues past is planned with
/// [`ProjectedL2Suffix::Raw`]: the schedules their golden lines pin.
fn planned_catalog<Cfg: CommitmentConfig>(
    suffix: ProjectedL2Suffix,
    edit: LevelEdit,
) -> TrustedScheduleCatalog<Cfg> {
    validate_config_policy::<Cfg>(CHUNKING).unwrap();
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(NV));
    let policy = policy_of::<Cfg>(CHUNKING);
    let ProjectedL2Levels::At {
        fold_level,
        response_digits,
    } = Cfg::projected_l2_placement().unwrap().levels
    else {
        panic!("an end-to-end placement names one level");
    };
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
        Some(fold_level),
        "{projected:?}"
    );
    assert_eq!(projected.iter().flatten().count(), 1, "{projected:?}");
    if suffix == ProjectedL2Suffix::Terminal {
        assert_eq!(projected.len(), fold_level + 1, "{projected:?}");
        let layout = &planned.schedule.terminal.response_shape.layout;
        assert_eq!(layout.challenge_filter(), ChallengeFilter::Certified);
    }
    let digits = projected[fold_level].unwrap();
    let params = &mut planned.schedule.recursive_folds[fold_level - 1].params;
    assert_eq!(
        (digits.num_digits, digits.log_basis),
        (
            response_digits.fold_digits(),
            response_digits.log_basis(params.open().digits.log_basis)
        )
    );
    let planned_output = planned.schedule.recursive_folds[fold_level - 1].output_witness_len;
    if edit == LevelEdit::Unshifted {
        assert_eq!(suffix, ProjectedL2Suffix::Terminal);
    }
    if matches!(
        edit,
        LevelEdit::Unshifted | LevelEdit::Response | LevelEdit::Opening
    ) {
        unshift_level(&mut planned.schedule, &policy, fold_level - 1, suffix);
    }
    let params = &mut planned.schedule.recursive_folds[fold_level - 1].params;
    if edit == LevelEdit::Opening {
        let opening = Shifts {
            opening: true,
            ..Shifts::default()
        };
        shift_level(params, &policy, opening);
        assert_eq!(
            params.projected_l2.as_ref().unwrap().shifts,
            ProjectedShifts {
                opening: true,
                ..ProjectedShifts::default()
            }
        );
    }
    if edit == LevelEdit::TwelveGroup {
        params.projected_l2.as_mut().unwrap().layout = ProjectedLayout::TwelveGroup;
    }
    if edit == LevelEdit::Response {
        let response = Shifts {
            response: true,
            ..Shifts::default()
        };
        shift_level(params, &policy, response);
        assert_eq!(
            params.projected_l2.as_ref().unwrap().shifts,
            ProjectedShifts {
                response: true,
                ..ProjectedShifts::default()
            }
        );
    }
    if matches!(edit, LevelEdit::Response | LevelEdit::Opening) {
        // The terminal reads the shifted level's witness at its energy;
        // a successor fold stands only on the planned witness length.
        if suffix == ProjectedL2Suffix::Terminal {
            carry_output(&mut planned.schedule, &policy, fold_level - 1);
            reprice_terminal(&mut planned.schedule, &policy);
        } else {
            carry_output(&mut planned.schedule, &policy, fold_level - 1);
            assert_eq!(
                planned.schedule.recursive_folds[fold_level - 1].output_witness_len,
                planned_output
            );
        }
    }
    if edit == LevelEdit::WideOpening {
        assert_eq!(suffix, ProjectedL2Suffix::Terminal);
        open_projected_level_at(&mut planned.schedule, &policy, WIDE_OPENING_LOG_BASIS);
    }
    planned_trusted_catalog(&key, planned.schedule, &policy, CHUNKING)
}

/// What a projected-L2 level shifts and flips.
#[derive(Clone, Copy, Default)]
struct Shifts {
    response: bool,
    opening: bool,
    inner_image: bool,
    flip: bool,
}

impl Shifts {
    const ALL: Self = Self {
        response: true,
        opening: true,
        inner_image: true,
        flip: true,
    };

    /// Gives each field segment of `lp` that `self` shifts the depth its
    /// shift stores ([`shifted_field_segment_digits`]): one more digit, a
    /// carry plane, where the canonical depth leaves no room above the field.
    /// A segment with no stored depth, as at radix `2`, keeps its own for the
    /// audit to refuse. B's and D's widths follow when their keys are priced.
    fn deepen(self, lp: &mut CommittedGroupParams) {
        let modulus = lp.inner().matrix.sis_modulus_profile().modulus();
        if self.opening {
            if let Some(digits) = shifted_field_segment_digits(lp.open().digits, modulus) {
                lp.own_group_mut().opening.num_digits_open = digits.num_digits;
            }
        }
        if self.inner_image {
            if let Some(digits) = shifted_field_segment_digits(lp.outer().digits, modulus) {
                lp.own_group_mut().profile.outer.digits = digits;
            }
        }
    }

    /// Shifts the stored form of the projected-L2 level `lp` as `self` says.
    fn apply(self, lp: &mut CommittedGroupParams) {
        let response = lp.projected_response_digits().unwrap();
        let (opening, inner_image) = (lp.open().digits, lp.outer().digits);
        let modulus = lp.inner().matrix.sis_modulus_profile().modulus();
        let stored = lp.projected_l2.as_mut().unwrap();
        if self.response {
            assert!(stored.shift_response(response).unwrap());
        }
        if self.opening {
            assert!(stored
                .shift_field_segment(ProjectedCells::Opening, opening, modulus)
                .unwrap());
        }
        if self.inner_image {
            assert!(stored
                .shift_field_segment(ProjectedCells::InnerImage, inner_image, modulus)
                .unwrap());
        }
        stored.shifts.compression_flip = self.flip;
    }
}

/// Shifts the projected-L2 level `lp` as `shifts` says and prices its keys
/// under the shifted form ([`price_projected_keys`]). A's rank sizes `t̂`, so
/// when it moves, the stored form is rebuilt at the level's acceptance cap,
/// response radix and filter ([`attach_stored_form`]) and shifted again.
fn shift_level(lp: &mut CommittedGroupParams, policy: &PlannerPolicy, shifts: Shifts) {
    let planned = lp.projected_l2.clone().unwrap();
    loop {
        let rank = lp.inner().matrix.output_rank();
        shifts.apply(lp);
        price_projected_keys(lp, policy);
        if lp.inner().matrix.output_rank() == rank {
            return;
        }
        attach_stored_form(
            lp,
            policy,
            planned.response_acceptance_cap,
            planned.response_log_basis,
            planned.challenge_filter,
        );
    }
}

/// Gives `schedule.recursive_folds[fold]`, a projected-L2 level, its
/// unshifted stored form at its acceptance cap, with A, B and D re-priced
/// ([`rebuild_stored_form`]). Under [`ProjectedL2Suffix::Terminal`] its output
/// is carried into the terminal, which is re-priced ([`reprice_terminal`]);
/// a successor fold is left as planned, for an edit that restores the
/// planned witness length.
fn unshift_level(
    schedule: &mut FoldSchedule,
    policy: &PlannerPolicy,
    fold: usize,
    suffix: ProjectedL2Suffix,
) {
    let params = &mut schedule.recursive_folds[fold].params;
    let stored = params.projected_l2.clone().unwrap();
    rebuild_stored_form(
        params,
        policy,
        stored.response_acceptance_cap,
        stored.response_log_basis,
        stored.challenge_filter,
    );
    assert!(params.projected_l2.as_ref().unwrap().shifts.is_none());
    if suffix == ProjectedL2Suffix::Terminal {
        carry_output(schedule, policy, fold);
        reprice_terminal(schedule, policy);
    }
}

/// The trusted catalog of `schedule` for `key` under `policy`, loaded through the audit.
fn planned_trusted_catalog<Cfg: CommitmentConfig>(
    key: &ScheduleLookupKey,
    schedule: FoldSchedule,
    policy: &PlannerPolicy,
    chunking: ChunkedWitnessCfg,
) -> TrustedScheduleCatalog<Cfg> {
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
        policy,
        Cfg::ring_challenge_config,
    )
    .unwrap();
    TrustedScheduleCatalog::new(validated, chunking).unwrap()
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
    .projected_witness_energies()
    .unwrap()
    .witness;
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
        PhysicalL2NormProofShape::Direct {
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

/// The multilinear extension of `evals` at `point`, in the Lagrange basis:
/// the little-endian equality table is the tensor of the tables of the
/// point's low and high halves, so neither table outgrows the bound
/// [`lagrange_weights`] enforces.
fn lagrange_opening(evals: &[F], point: &[F]) -> F {
    let (low, high) = point.split_at(point.len() / 2);
    let low = lagrange_weights(low).unwrap();
    let high = lagrange_weights(high).unwrap();
    evals
        .chunks(low.len())
        .zip(high)
        .fold(F::from_u64(0), |sum, (chunk, high)| {
            let inner = chunk
                .iter()
                .zip(&low)
                .fold(F::from_u64(0), |sum, (&value, &weight)| {
                    sum + weight * value
                });
            sum + high * inner
        })
}

/// The planned scheme, its prover setup and the CPU backend over it.
struct Fixture<Cfg: CommitmentConfig> {
    scheme: AkitaCommitmentScheme<Cfg>,
    setup: AkitaProverSetup<F>,
    backend: Arc<NativeBackend>,
    num_vars: usize,
}

impl<Cfg: CommitmentConfig<Field = F, ExtField = E>> Fixture<Cfg> {
    fn new(catalog: TrustedScheduleCatalog<Cfg>) -> Self {
        Self::with_num_vars(catalog, NV)
    }

    /// The fixture for one polynomial of `num_vars` variables.
    fn with_num_vars(catalog: TrustedScheduleCatalog<Cfg>, num_vars: usize) -> Self {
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
        let opening = lagrange_opening(&evals, &point);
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
}

/// The error of a verifier set up to check its setup obligations, under a
/// deferred setup policy, on an empty proof of the fixture opening of
/// `catalog`'s schedule; the policy's accumulator is left with no pending
/// claim.
fn deferred_setup_error<Cfg: CommitmentConfig<Field = F, ExtField = E>>(
    catalog: TrustedScheduleCatalog<Cfg>,
) -> AkitaError {
    let fixture = Fixture::<Cfg>::new(catalog);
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
    assert!(accumulator.into_pending().is_empty());
    error
}

/// A verifier set up to check its setup obligations, replaying a level with
/// its response alone, or, on the schedule ending at the level, its opening
/// digits alone, shifted under a deferred setup policy,
/// refuses the schedule before it reads a proof byte: the level's `ω₀` reads
/// the relation's setup share, which a deferred contribution leaves to an
/// external claim. The schedule ending at the level, with the level
/// unshifted, reaches the empty proof instead.
#[test]
fn a_deferred_setup_policy_refuses_a_shifted_level_before_reading_the_proof() {
    common::run_on_large_stack(|| {
        let unshifted = deferred_setup_error(planned_catalog::<Fp128DenseProjectedI32Terminal>(
            ProjectedL2Suffix::Terminal,
            LevelEdit::Unshifted,
        ));
        assert!(
            !matches!(unshifted, AkitaError::UnsupportedSchedule(_)),
            "{unshifted:?}"
        );
        let response = deferred_setup_error(planned_catalog::<Fp128DenseProjected>(
            ProjectedL2Suffix::Raw,
            LevelEdit::Response,
        ));
        let opening = deferred_setup_error(planned_catalog::<Fp128DenseProjectedI32Terminal>(
            ProjectedL2Suffix::Terminal,
            LevelEdit::Opening,
        ));
        for shifted in [response, opening] {
            assert!(
                matches!(shifted, AkitaError::UnsupportedSchedule(_)),
                "{shifted:?}"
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
        let fixture = Fixture::<Cfg>::new(planned_catalog(suffix, edit));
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
        let layout = PolynomialGroupLayout::singleton(NV);
        let actual = golden_line(edit.label(), layout, &commitment, &proof);
        assert_golden(&actual, golden);
    });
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

#[test]
fn a_planned_projected_level_proves_verifies_and_keeps_its_bytes() {
    assert_keeps_its_bytes::<Fp128DenseProjected>(
        ProjectedL2Suffix::Searched,
        LevelEdit::Nothing,
        GOLDEN,
        |_| Vec::new(),
    );
}

/// The level's response shift, its only shift, costs the shift message and
/// one linear sum per plane, which the byte model prices; the proof verifies
/// and a wrong claim is rejected.
#[test]
fn a_shifted_projected_level_proves_verifies_and_keeps_its_bytes() {
    assert_keeps_its_bytes::<Fp128DenseProjected>(
        ProjectedL2Suffix::Raw,
        LevelEdit::Response,
        GOLDEN_SHIFTED,
        |_| Vec::new(),
    );
}

/// The level's opening shift `T_E`, its only shift, costs one canonical field
/// element after its opening payload, which the byte model prices. The
/// schedule ends at the level: with its response unshifted, A takes a higher
/// rank and the level's witness outgrows the planned successor fold. The
/// proof verifies, and a wrong claim and the proof with `T_E + 1` in its
/// place are rejected.
#[test]
fn a_projected_level_with_its_opening_shifted_proves_verifies_and_keeps_its_bytes() {
    assert_keeps_its_bytes::<Fp128DenseProjectedI32Terminal>(
        ProjectedL2Suffix::Terminal,
        LevelEdit::Opening,
        GOLDEN_OPENING_SHIFTED,
        |proof| {
            // `T_E` is the level's first projected-L2 message: it follows the
            // opening payload, and the level shifts nothing else.
            let opening_shift = akita_transcript::thread_proof_ranges()
                .into_iter()
                .find(|range| {
                    let site = ProtocolSiteId::from_bytes(range.context.site_id);
                    site.family == SITE_FAMILY_PROJECTED_L2 && site.level as usize == FOLD_LEVEL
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

/// The terminal reads the witness of the level with its response shifted
/// alone, at the acceptance cap of its shifted envelopes, which the audit
/// derives, and the proof verifies.
#[test]
fn a_terminal_reading_a_shifted_projected_witness_proves_verifies_and_keeps_its_bytes() {
    assert_keeps_its_bytes::<Fp128DenseProjectedI32Terminal>(
        ProjectedL2Suffix::Terminal,
        LevelEdit::Response,
        GOLDEN_TERMINAL_AFTER_SHIFTED,
        |_| Vec::new(),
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
/// `2^log_basis`, the acceptance cap `⌈t·κ₂²·E_s⌉` at the source energy
/// `energy`, and its keys priced under that form
/// ([`price_projected_keys`]). The `Γ` of a packed certified draw reads A's
/// route, so no row makes one.
fn projected_draw(
    lp: &CommittedGroupParams,
    policy: &PlannerPolicy,
    energy: u128,
    log_basis: u32,
    (config, filter): Draw,
) -> CommittedGroupParams {
    let mut lp = lp.clone();
    assert!(
        filter == ChallengeFilter::Unfiltered
            || lp.opening_method() == OpeningMethod::EvaluationTrace
    );
    lp.own_group_mut().opening.fold_challenge_config = config;
    let acceptance_cap = projected_acceptance_cap(config.challenge_l2_sq_max(), energy).unwrap();
    rebuild_stored_form(&mut lp, policy, acceptance_cap, log_basis, filter);
    lp
}

/// Gives `lp` the unshifted stored form of a projected-L2 level of one part
/// at `acceptance_cap` ([`attach_stored_form`]) with its keys priced under it
/// ([`price_projected_keys`]). A's rank and the level's block count size `t̂`
/// and `ê`, so the stored form is rebuilt once A, B and D take their ranks and
/// widths.
fn rebuild_stored_form(
    lp: &mut CommittedGroupParams,
    policy: &PlannerPolicy,
    acceptance_cap: u128,
    log_basis: u32,
    filter: ChallengeFilter,
) {
    for _ in 0..2 {
        attach_stored_form(lp, policy, acceptance_cap, log_basis, filter);
        price_projected_keys(lp, policy);
    }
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
        .unwrap()
        .unwrap(),
    );
}

/// Prices A of the projected-L2 level `lp` on the Euclidean key of the
/// level's `cap_Z2` at the drawn family's `Γ`.
fn price_projected_a(lp: &mut CommittedGroupParams, policy: &PlannerPolicy) {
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
}

/// Prices the keys of the projected-L2 level `lp` under its stored form: A
/// ([`price_projected_a`]), and B and D, at their widths in `lp`'s geometry,
/// on the Euclidean keys of their square-sum caps.
fn price_projected_keys(lp: &mut CommittedGroupParams, policy: &PlannerPolicy) {
    price_projected_a(lp, policy);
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
/// under `draw` ([`projected_draw`]), at the energy of its honest source
/// ([`honest_source`]), and carries its output into its successor
/// ([`carry_output`]).
fn project_fold(
    schedule: &mut FoldSchedule,
    policy: &PlannerPolicy,
    fold: usize,
    log_basis: u32,
    draw: Draw,
) {
    let source = honest_source(schedule, policy, fold);
    let lp = &mut schedule.recursive_folds[fold].params;
    let energy = lp.honest_source_energy(source).unwrap().unwrap();
    *lp = projected_draw(lp, policy, energy, log_basis, draw);
    carry_output(schedule, policy, fold);
}

/// The honest source `schedule.recursive_folds[fold]` commits: its
/// predecessor's honest witness energy when that predecessor, the root or a
/// recursive fold, is a projected-L2 fold, its predecessor's witness bound
/// otherwise.
fn honest_source(schedule: &FoldSchedule, policy: &PlannerPolicy, fold: usize) -> HonestSource {
    let predecessor = match fold.checked_sub(1) {
        Some(index) => &schedule.recursive_folds[index].params,
        None => &schedule.root.params,
    };
    if predecessor.projected_l2.is_none() {
        return HonestSource::Coefficients(schedule.witness_coeff_abs(fold).unwrap().abs());
    }
    let opening = predecessor
        .opening_layout_for_final_group(predecessor.group())
        .unwrap();
    HonestSource::ProjectedL2 {
        honest_witness_energy: CheckedFoldLevel::new(
            predecessor,
            &opening,
            policy.claim_ext_degree,
            schedule.fold_predecessor(fold).unwrap(),
        )
        .unwrap()
        .projected_witness_energies()
        .unwrap()
        .honest,
    }
}

/// Makes the projected-L2 level of `schedule`, which its terminal reads,
/// open at radix `2^log_basis`: the canonical opening depth there and D's
/// segment width at that depth, the unshifted stored form rebuilt over the
/// resized `ê` as one part at the planned acceptance cap, response radix and
/// challenge filter, with its keys priced under it ([`rebuild_stored_form`]),
/// and the terminal fitted to the resized witness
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
    rebuild_stored_form(
        lp,
        policy,
        planned.response_acceptance_cap,
        planned.response_log_basis,
        planned.challenge_filter,
    );
    carry_output(schedule, policy, fold);
    reprice_terminal(schedule, policy);
}

/// Sets the output of `schedule.recursive_folds[fold]` to the length its
/// geometry produces and carries it into its successor, a fold or the
/// terminal, whose block count and group grow with it.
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
    let grow = |blocks: &mut BlockGeometry, ring_dimension: usize| {
        blocks.live_ring_elements_per_claim = output.div_ceil(ring_dimension);
        blocks.live_blocks = blocks
            .live_ring_elements_per_claim
            .div_ceil(blocks.positions_per_block);
    };
    match schedule.recursive_folds.get_mut(fold + 1) {
        Some(successor) => {
            successor.input_witness_len = output;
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

/// The checked-in `Base` catalog's schedule for a group of `layout`, edited
/// by `edit` under the policy of `Cfg`, through the audit.
fn audited_edit<Base: CommitmentConfig, Cfg: CommitmentConfig>(
    chunking: ChunkedWitnessCfg,
    layout: PolynomialGroupLayout,
    edit: impl FnOnce(&mut FoldSchedule, &PlannerPolicy),
) -> Result<ValidatedScheduleCatalog, AkitaError> {
    let policy = policy_of::<Cfg>(chunking);
    let catalog = akita_config::test_support::workspace_schedule_catalog::<Base>(chunking).unwrap();
    let row = catalog
        .resolve_key(&ScheduleLookupKey::single(layout))
        .unwrap();
    let (profiles, mut schedule) = (row.profiles().clone(), row.schedule().clone());
    edit(&mut schedule, &policy);
    ValidatedScheduleCatalog::try_new(
        Cfg::schedule_family_name(),
        [(profiles, schedule)],
        &policy,
        Cfg::ring_challenge_config,
    )
}

/// [`audited_edit`] as a trusted `Cfg` catalog.
fn edited_catalog<Base: CommitmentConfig, Cfg: CommitmentConfig>(
    chunking: ChunkedWitnessCfg,
    layout: PolynomialGroupLayout,
    edit: impl FnOnce(&mut FoldSchedule, &PlannerPolicy),
) -> TrustedScheduleCatalog<Cfg> {
    let validated = audited_edit::<Base, Cfg>(chunking, layout, edit).unwrap();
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
/// certified production family at `s = 256`, so its challenges are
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
                challenge_subring_dimension: 256
            }
        );
        assert_eq!(
            level.projected_l2.as_ref().unwrap().challenge_filter,
            ChallengeFilter::Unfiltered
        );
        assert!(!schedule.witness_coeff_abs(1).unwrap().fits_packed());
        let catalog: TrustedScheduleCatalog<Fp128OneHotW2R3Projected> =
            planned_trusted_catalog(&key, schedule, &policy, chunking);
        let actual =
            prove_and_verify_one_hot(catalog, "fp128_onehot_w2r3_planned_projected", layout);
        assert_golden(&actual, GOLDEN_PLANNED_PACKED);
    });
}
