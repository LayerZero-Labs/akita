use super::support::checked_in_catalog;
#[cfg(feature = "projected-l2")]
use akita_challenges::FoldChallengeSymmetry;
use akita_challenges::{FoldChallengeDistribution, D64_SELECTIVE_L2_CHALLENGE_CONFIG};
use akita_config::proof_optimized::fp128;
#[cfg(feature = "projected-l2")]
use akita_config::proof_optimized::fp64;
#[cfg(feature = "projected-l2")]
use akita_config::TrustedScheduleCatalog;
use akita_config::{policy_of, CommitmentConfig, ValidatedScheduleCatalog};
use akita_error::AkitaError;
use akita_params::sis::{
    role_a_collision_l2_sq_for_response_bound, sis_l2_table_key_for_collision_sq, SisL2TableDigest,
};
use akita_params::{
    ChallengeFilter, ChunkedWitnessCfg, CommittedGroupBatchProfile, CommittedGroupParams,
    CommittedSourceEncoding, FoldSchedule, InnerCommitMatrixParams, OpenCommitMatrixParams,
    OpeningMethod, OuterCommitMatrixParams, PhysicalL2NormProofShape, ProjectedCells,
    ProjectedL2Params, ProjectedPart, ProjectedPiece, ProjectedShifts, RingRelationMode,
    SisL2TableKey,
};
#[cfg(feature = "projected-l2")]
use akita_params::{InnerCommitSecurityRoute, MultiChunkProfileId, SegmentBound};
use akita_schedules::planner_support::planned_next_witness_len;
use akita_schedules::{PlannerPolicy, SelectiveL2ResponseModelId};

/// The level a load edits: its geometry on a checked-in row, the radix it
/// gives the response digits, and what the edit does to B's and D's ranks.
struct Level {
    ring: usize,
    /// A's input width.
    a_width: usize,
    opening_method: OpeningMethod,
    open_log_basis: u32,
    fold_digits: usize,
    response_log_basis: u32,
    /// The family a certified choice draws, when it is not the production
    /// one.
    certified_shell: Option<FoldChallengeDistribution>,
    /// B's and D's Euclidean ranks at their envelopes, above their
    /// coefficient-L∞ ranks on the row.
    outer_rank_growth: usize,
    open_rank_growth: usize,
}

impl Level {
    /// Response coefficients `|z|`: A's width times `d_A`.
    const fn response_cells(&self) -> usize {
        self.a_width * self.ring
    }

    /// The ring dimension the fold challenge is drawn at: the packed
    /// subring's, or `d_A`'s.
    #[cfg(feature = "projected-l2")]
    const fn challenge_ring(&self) -> usize {
        match self.opening_method {
            OpeningMethod::SubringCoefficientPacking {
                challenge_subring_dimension,
            } => challenge_subring_dimension,
            _ => self.ring,
        }
    }

    /// Whether `lp` is a level of one group and one chunk with this geometry.
    fn matches(&self, lp: &CommittedGroupParams) -> bool {
        lp.opening_method() == self.opening_method
            && lp.groups().len() == 1
            && lp.witness_chunk.num_chunks == 1
            && lp.d_a() == self.ring
            && lp.inner().matrix.input_width() == self.a_width
            && lp.open().digits.log_basis == self.open_log_basis
            && lp.num_digits_fold() == self.fold_digits
    }
}

/// An Fp128 dense row's fold-2 level: width 4096 at ring dimension 64 with
/// four base-8 fold digits, given response digits of radix 4. Only the
/// `(31, 11)` shell has a certificate row at 64.
const D64: Level = Level {
    ring: 64,
    a_width: 4096,
    opening_method: OpeningMethod::EvaluationTrace,
    open_log_basis: 3,
    fold_digits: 4,
    response_log_basis: 2,
    certified_shell: Some(FoldChallengeDistribution::SignedSparse(
        D64_SELECTIVE_L2_CHALLENGE_CONFIG,
    )),
    outer_rank_growth: 1,
    open_rank_growth: 0,
};

/// An Fp64 dense row's fold-2 level: width 512 at ring dimension 128 with
/// two base-32 fold digits, given response digits of radix 8. The
/// production shell has the certificate row at 128.
#[cfg(feature = "projected-l2")]
const D128: Level = Level {
    ring: 128,
    a_width: 512,
    opening_method: OpeningMethod::EvaluationTrace,
    open_log_basis: 5,
    fold_digits: 2,
    response_log_basis: 3,
    certified_shell: None,
    outer_rank_growth: 1,
    open_rank_growth: 1,
};

/// An Fp64 dense row's fold-2 level packed at `s = 64`: width 1024 at ring
/// dimension 128 with four base-8 fold digits, given response digits of
/// radix 4. Its packed draw is the production family at 64, not at 128.
#[cfg(feature = "projected-l2")]
const P128: Level = Level {
    ring: 128,
    a_width: 1024,
    opening_method: OpeningMethod::SubringCoefficientPacking {
        challenge_subring_dimension: 64,
    },
    open_log_basis: 3,
    fold_digits: 4,
    response_log_basis: 2,
    certified_shell: None,
    outer_rank_growth: 1,
    open_rank_growth: 0,
};

/// An Fp128 one-hot row's fold-1 level, packed at `s = d_A = 128`: width
/// 4096 with four base-8 fold digits, given response digits of radix 4. No
/// checked-in level past fold 1 packs at 128: its A ring would need
/// `d_A ≥ k·128`.
#[cfg(feature = "projected-l2")]
const FOLD1_D128: Level = Level {
    ring: 128,
    a_width: 4096,
    opening_method: OpeningMethod::SubringCoefficientPacking {
        challenge_subring_dimension: 128,
    },
    open_log_basis: 3,
    fold_digits: 4,
    response_log_basis: 2,
    certified_shell: None,
    outer_rank_growth: 0,
    open_rank_growth: 0,
};

/// An Fp128 one-hot row's root, packed at `s = 128`: width 64 at ring
/// dimension 256 with two base-8 fold digits, given response digits of
/// radix 16. B and D are at ring dimension 64, where their Euclidean ranks
/// at their envelopes equal their coefficient-L∞ ranks.
#[cfg(feature = "projected-l2")]
const ROOT_D256: Level = Level {
    ring: 256,
    a_width: 64,
    opening_method: OpeningMethod::SubringCoefficientPacking {
        challenge_subring_dimension: 128,
    },
    open_log_basis: 3,
    fold_digits: 2,
    response_log_basis: 4,
    certified_shell: None,
    outer_rank_growth: 0,
    open_rank_growth: 0,
};

/// An acceptance cap `Z_acc` and the response caps it derives.
struct ResponseCaps {
    acceptance: u128,
    /// The cap of each lower plane, `n·(B/2)²`.
    low_plane: u128,
    top_plane: u128,
    cap_z2: u128,
}

/// At [`D64`], with `B = 4`, four fold digits, `M = 64` and
/// `H_low = 2·63/3 = 42`, a lower plane of `512²` cells caps at
/// `512²·2² = 1024²`, the top plane at `⌈((√Z_acc + 512·42)/64)²⌉`, and
/// `cap_Z2 = (1024·(1 + 4 + 16) + 64·⌈√top⌉)²`.
///
/// `Z_acc = (2^17)²`: the top plane caps at `((2^17 + 21,504)/64)² = 2384²`
/// exactly, and `cap_Z2 = (21,504 + 64·2384)² = 174080²`. With the production
/// family at `κ₁ = 51`, `64·51²·cap_Z2 ≈ 2^52.16` prices A at bucket `2^53`.
const D64_UNFILTERED: ResponseCaps = ResponseCaps {
    acceptance: 1 << 34,
    low_plane: 1024 * 1024,
    top_plane: 2384 * 2384,
    cap_z2: 174_080 * 174_080,
};

/// At [`D64`], `Z_acc = (2^19)²`: the top plane caps at
/// `((2^19 + 21,504)/64)² = 8528²` exactly, and
/// `cap_Z2 = (21,504 + 64·8528)² = 567296²`. Under the D64 certificate's
/// `Γ = 18`, `64·18²·cap_Z2 ≈ 2^52.57` prices A at bucket `2^53`, at the
/// row's rank 6; at its shell's `κ₁ = 53`, `≈ 2^55.68` would price it at
/// `2^56`.
#[cfg(feature = "projected-l2")]
const D64_CERTIFIED: ResponseCaps = ResponseCaps {
    acceptance: 1 << 38,
    low_plane: 1024 * 1024,
    top_plane: 8528 * 8528,
    cap_z2: 567_296 * 567_296,
};

/// At [`D128`], with `B = 8`, two fold digits, `M = 8` and `H_low = 4`, a
/// lower plane of `2^16` cells caps at `2^16·4² = 1024²`. `Z_acc = 77824²`,
/// above the honest cap `5,867,723,750` of the row's fold-2 source: the top
/// plane caps at `((77824 + 256·4)/8)² = 9856²` exactly, and
/// `cap_Z2 = (1024 + 8·9856)² = 79872²`. Under the D128 certificate's
/// `Γ = 13`, `64·13²·cap_Z2 ≈ 2^45.97` prices A at bucket `2^46`, at the
/// row's rank 4; at the production shell's `κ₁ = 31`, `≈ 2^48.48` would
/// price it at `2^49`.
#[cfg(feature = "projected-l2")]
const D128_CERTIFIED: ResponseCaps = ResponseCaps {
    acceptance: 77_824 * 77_824,
    low_plane: 1024 * 1024,
    top_plane: 9856 * 9856,
    cap_z2: 79_872 * 79_872,
};

/// At [`P128`], with `B = 4`, four fold digits, `M = 64` and `H_low = 42`,
/// a lower plane of `2^17` cells caps at `2^17·2² = 2^19`, whose root rounds
/// up to 725. `Z_acc = 2^36`: the top plane caps at
/// `⌈((2^18 + √2^17·42)/64)²⌉ = ⌈18,779,983.90…⌉`, whose root rounds up to
/// 4334, and `cap_Z2 = (21·725 + 64·4334)² = 292601²`. Under the packed
/// draw's `Γ = κ₁ = 51`, `64·51²·cap_Z2 ≈ 2^53.66` prices A at bucket `2^54`;
/// under the `d_A = 128` production family's `κ₁ = 31`, `≈ 2^52.23` would
/// price it at `2^53`. Both are at the row's rank 6. Computed independently
/// at 60 significant digits.
#[cfg(feature = "projected-l2")]
const P128_UNFILTERED: ResponseCaps = ResponseCaps {
    acceptance: 1 << 36,
    low_plane: 1 << 19,
    top_plane: 18_779_984,
    cap_z2: 292_601 * 292_601,
};

/// At [`FOLD1_D128`], with `B = 4`, four fold digits, `M = 64` and `H_low = 42`,
/// a lower plane of `2^19` cells caps at `2^19·2² = 2^21`, whose root rounds
/// up to 1449. `Z_acc = 3·2^34`, above the honest cap `45,874,931,135` of
/// the row's fold-1 source: the top plane caps at
/// `⌈((√(3·2^34) + √2^19·42)/64)²⌉ = ⌈16,179,828.95…⌉`, whose root rounds up
/// to 4023, and `cap_Z2 = (21·1449 + 64·4023)² = 287901²`. Under the D128
/// certificate's `Γ = 13`, `64·13²·cap_Z2 ≈ 2^49.67` prices A at bucket
/// `2^50`, at the row's rank 3; at the production family's `κ₁ = 31`,
/// `≈ 2^52.18` would price it at `2^53`. Computed independently at 60
/// significant digits.
#[cfg(feature = "projected-l2")]
const FOLD1_D128_CERTIFIED: ResponseCaps = ResponseCaps {
    acceptance: 3 << 34,
    low_plane: 1 << 21,
    top_plane: 16_179_829,
    cap_z2: 287_901 * 287_901,
};

/// At [`ROOT_D256`], with `B = 16`, two fold digits, `M = 16` and
/// `H_low = 8`, a lower plane of `2^14` cells caps at `2^14·8² = 1024²`.
/// `Z_acc = 30720²`: the top plane caps at `((30720 + 128·8)/16)² = 1984²`
/// exactly, and `cap_Z2 = (1024 + 16·1984)² = 2^30`. Under the production
/// family at 128, `κ₁ = 31`, `64·31²·2^30 ≈ 2^45.91` prices A at bucket
/// `2^46`, at the row's rank 1.
#[cfg(feature = "projected-l2")]
const ROOT_D256_UNFILTERED: ResponseCaps = ResponseCaps {
    acceptance: 30_720 * 30_720,
    low_plane: 1024 * 1024,
    top_plane: 1984 * 1984,
    cap_z2: 1 << 30,
};

/// At [`ROOT_D256`], `Z_acc = 496²`, below the honest cap
/// `⌈(40/39)·31·8192⌉ = 260,464` of the row's one-hot source, whose honest
/// energy is 8192 at the production family's `κ₂² = 31`: the top plane caps
/// at `((496 + 128·8)/16)² = 95²` exactly, and
/// `cap_Z2 = (1024 + 16·95)² = 2544²`, at which A keeps the row's rank 1.
#[cfg(feature = "projected-l2")]
const ROOT_D256_BELOW_HONEST: ResponseCaps = ResponseCaps {
    acceptance: 496 * 496,
    low_plane: 1024 * 1024,
    top_plane: 95 * 95,
    cap_z2: 2544 * 2544,
};

fn policy<Cfg: CommitmentConfig>() -> PlannerPolicy {
    policy_of::<Cfg>(ChunkedWitnessCfg::default_non_chunked())
}

fn l2_key(policy: &PlannerPolicy, ring: usize, collision_l2_sq: u128) -> SisL2TableKey {
    sis_l2_table_key_for_collision_sq(
        policy.sis_security_policy,
        SisL2TableDigest::CURRENT,
        policy.sis_modulus_profile,
        ring as u32,
        collision_l2_sq,
    )
    .expect("a Euclidean table row")
}

/// A checked-in row whose fold-2 level matches `level`.
fn row_with_a_fold_two_level<Cfg: CommitmentConfig>(
    level: &Level,
) -> (CommittedGroupBatchProfile, FoldSchedule) {
    let catalog = checked_in_catalog::<Cfg>(ChunkedWitnessCfg::default_non_chunked());
    let row = catalog
        .rows()
        .find(|row| {
            row.schedule()
                .recursive_folds
                .get(1)
                .is_some_and(|fold| level.matches(&fold.params))
        })
        .expect("a fold-2 level of the pinned geometry");
    (row.profiles().clone(), row.schedule().clone())
}

/// Turn the fold-2 level into a projected-L2 level ([`project_level`]), then
/// carry its longer output into fold 3.
fn make_projected(
    schedule: &mut FoldSchedule,
    policy: &PlannerPolicy,
    level: &Level,
    filter: ChallengeFilter,
    caps: &ResponseCaps,
) {
    project_level(
        &mut schedule.recursive_folds[1].params,
        policy,
        level,
        filter,
        caps,
    );
    carry_output(schedule, policy, 2, 1);
}

/// Turn `lp` into a projected-L2 level of `level` under `filter` at the
/// acceptance cap of `caps`, with A, B and D on the Euclidean keys its stored
/// form prices. A certified choice draws `level`'s certified shell. A keeps
/// the rank the row gives it.
fn project_level(
    lp: &mut CommittedGroupParams,
    policy: &PlannerPolicy,
    level: &Level,
    filter: ChallengeFilter,
    caps: &ResponseCaps,
) {
    if let (ChallengeFilter::Certified, Some(shell)) = (filter, level.certified_shell) {
        lp.own_group_mut().opening.fold_challenge_config = shell;
    }
    let ring = level.ring;
    let digit_sq = |log_basis: u32| (1u128 << (log_basis - 1)).pow(2);
    let outer_ring = lp.outer().matrix.ring_dimension();
    let open_ring = lp.open_matrix.ring_dimension();
    let outer_cells = lp
        .own_group()
        .profile
        .derive_slice_geometry()
        .unwrap()
        .logical_input_width()
        * outer_ring;
    let opening_cells = lp.open_matrix.input_width() * open_ring;
    let mut pieces = (0..level.fold_digits as u32)
        .map(|plane| ProjectedPiece {
            cells: ProjectedCells::ResponsePlane { plane },
            start: 0,
            end: level.fold_digits * level.response_cells(),
            part: 0,
            cap: if plane + 1 < level.fold_digits as u32 {
                caps.low_plane
            } else {
                caps.top_plane
            },
        })
        .collect::<Vec<_>>();
    // `t̂` and `ê` at their digit-range envelopes `n·(b/2)²`.
    let outer_cap = outer_cells as u128 * digit_sq(lp.outer().digits.log_basis);
    let opening_cap = opening_cells as u128 * digit_sq(lp.open().digits.log_basis);
    pieces.push(ProjectedPiece {
        cells: ProjectedCells::InnerImage,
        start: 0,
        end: outer_cells,
        part: 0,
        cap: outer_cap,
    });
    pieces.push(ProjectedPiece {
        cells: ProjectedCells::Opening,
        start: 0,
        end: opening_cells,
        part: 0,
        cap: opening_cap,
    });
    lp.projected_l2 = Some(ProjectedL2Params {
        response_acceptance_cap: caps.acceptance,
        response_log_basis: level.response_log_basis,
        parts: vec![ProjectedPart {
            honest_abort_bits: 40,
        }],
        pieces,
        challenge_filter: filter,
        shifts: ProjectedShifts::default(),
        layout: Default::default(),
    });

    let ranks = (
        lp.inner().matrix.output_rank(),
        lp.outer().matrix.output_rank(),
        lp.open_matrix.output_rank(),
    );
    let a_width = lp.inner().matrix.input_width();
    let response_shape = PhysicalL2NormProofShape::Direct {
        physical_response_len: level.response_cells(),
    };
    if filter == ChallengeFilter::Certified
        && matches!(
            level.opening_method,
            OpeningMethod::SubringCoefficientPacking { .. }
        )
    {
        // A certified filter on a packed group draws only on an L2 A route.
        // Any Euclidean key serves here; A is priced below.
        lp.own_group_mut().profile.inner.matrix =
            InnerCommitMatrixParams::try_new_l2_with_min_rank(
                l2_key(policy, ring, caps.cap_z2),
                a_width,
                caps.cap_z2,
                response_shape,
            )
            .unwrap();
    }
    let gamma = lp
        .own_group()
        .fold_challenge_family(lp.fold_challenge_rule())
        .unwrap()
        .collision_operator_bound();
    lp.own_group_mut().profile.inner.matrix = InnerCommitMatrixParams::try_new_l2_with_min_rank(
        l2_key(
            policy,
            ring,
            role_a_collision_l2_sq_for_response_bound(gamma, caps.cap_z2).unwrap(),
        ),
        a_width,
        caps.cap_z2,
        response_shape,
    )
    .unwrap();
    let outer_width = lp.outer().matrix.input_width();
    lp.own_group_mut().profile.outer.matrix = OuterCommitMatrixParams::try_new_l2_with_min_rank(
        l2_key(policy, outer_ring, 4 * outer_cap),
        outer_width,
    )
    .unwrap();
    lp.open_matrix = OpenCommitMatrixParams::try_new_l2_with_min_rank(
        l2_key(policy, open_ring, 4 * opening_cap),
        lp.open_matrix.input_width(),
    )
    .unwrap();
    assert_eq!(lp.inner().matrix.output_rank(), ranks.0);
    assert_eq!(
        lp.outer().matrix.output_rank(),
        ranks.1 + level.outer_rank_growth
    );
    assert_eq!(
        lp.open_matrix.output_rank(),
        ranks.2 + level.open_rank_growth
    );
}

/// Carry the output witness of nonterminal fold `level`, the root at 0, over
/// `num_polys` final polynomials into its successor, which keeps its block
/// count.
fn carry_output(
    schedule: &mut FoldSchedule,
    policy: &PlannerPolicy,
    level: usize,
    num_polys: usize,
) {
    let (params, output_witness_len) = match level.checked_sub(1) {
        None => (&schedule.root.params, &mut schedule.root.output_witness_len),
        Some(index) => {
            let fold = &mut schedule.recursive_folds[index];
            (&fold.params, &mut fold.output_witness_len)
        }
    };
    let output = planned_next_witness_len(
        policy.decomposition.field_bits(),
        policy.claim_ext_degree,
        params,
        num_polys,
        params.witness_chunk.num_chunks,
    )
    .unwrap()
    .unwrap();
    *output_witness_len = output;
    let successor = &mut schedule.recursive_folds[level];
    successor.input_witness_len = output;
    let ring_dimension = successor.params.d_a();
    let blocks = &mut successor.params.own_group_mut().profile.blocks;
    let live_blocks = blocks.live_blocks;
    blocks.live_ring_elements_per_claim = output / ring_dimension;
    assert_eq!(
        blocks
            .live_ring_elements_per_claim
            .div_ceil(blocks.positions_per_block),
        live_blocks
    );
}

fn admit<Cfg: CommitmentConfig>(
    row: (CommittedGroupBatchProfile, FoldSchedule),
) -> Result<ValidatedScheduleCatalog, AkitaError> {
    ValidatedScheduleCatalog::try_new(
        Cfg::schedule_family_name(),
        [row],
        &policy::<Cfg>(),
        Cfg::ring_challenge_config,
    )
}

#[cfg(not(feature = "projected-l2"))]
#[test]
fn a_projected_level_needs_the_feature_to_load() {
    let policy = policy::<fp128::Dense>();
    let (profiles, mut schedule) = row_with_a_fold_two_level::<fp128::Dense>(&D64);
    make_projected(
        &mut schedule,
        &policy,
        &D64,
        ChallengeFilter::Unfiltered,
        &D64_UNFILTERED,
    );
    for row in [(profiles, schedule), packed_d64_row(&policy)] {
        let error = admit::<fp128::Dense>(row).expect_err("a build without projected L2");
        assert!(
            matches!(&error, AkitaError::UnsupportedSchedule(message)
                if message.contains("projected-l2 feature")),
            "{error:?}"
        );
    }
}

#[cfg(feature = "projected-l2")]
#[test]
fn a_projected_level_at_fold_two_loads_as_trusted() {
    let policy = policy::<fp128::Dense>();
    let (profiles, mut schedule) = row_with_a_fold_two_level::<fp128::Dense>(&D64);
    make_projected(
        &mut schedule,
        &policy,
        &D64,
        ChallengeFilter::Unfiltered,
        &D64_UNFILTERED,
    );
    let catalog =
        admit::<fp128::Dense>((profiles.clone(), schedule.clone())).expect("trusted admission");
    let trusted = TrustedScheduleCatalog::<fp128::Dense>::new(
        catalog,
        ChunkedWitnessCfg::default_non_chunked(),
    )
    .expect("config binding");

    // A verifier view carrying the row is written at version 3 and reads
    // back; relabelled as version 2 it is refused.
    let selection = trusted.rows().next().unwrap().selection();
    let view = trusted.to_verifier_view(&[selection]).unwrap();
    assert_eq!(view[..8], *b"AKSCVFY3");
    let read = TrustedScheduleCatalog::<fp128::Dense>::from_verifier_view(
        &view,
        ChunkedWitnessCfg::default_non_chunked(),
    )
    .expect("a version-3 view");
    assert_eq!(
        read.resolve_selection(selection).unwrap().schedule(),
        &schedule
    );
    let mut relabelled = view;
    relabelled[7] = b'2';
    let error = TrustedScheduleCatalog::<fp128::Dense>::from_verifier_view(
        &relabelled,
        ChunkedWitnessCfg::default_non_chunked(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("not canonically encoded"), "{error}");

    // B priced one bucket above its radius's price: the price test covers.
    let width = schedule.recursive_folds[1]
        .params
        .outer()
        .matrix
        .input_width();
    schedule.recursive_folds[1]
        .params
        .own_group_mut()
        .profile
        .outer
        .matrix = OuterCommitMatrixParams::try_new_l2_with_min_rank(
        l2_key(&policy, D64.ring, 1 << 27),
        width,
    )
    .unwrap();
    admit::<fp128::Dense>((profiles, schedule)).expect("a B key above its price");
}

#[cfg(feature = "projected-l2")]
#[test]
fn trusted_admission_rebuilds_a_projected_level_from_its_stored_form() {
    let policy = policy::<fp128::Dense>();
    let (profiles, digit_range) = row_with_a_fold_two_level::<fp128::Dense>(&D64);
    let mut schedule = digit_range.clone();
    make_projected(
        &mut schedule,
        &policy,
        &D64,
        ChallengeFilter::Unfiltered,
        &D64_UNFILTERED,
    );
    let digit_range = &digit_range.recursive_folds[1].params;
    let stored = schedule.recursive_folds[1]
        .params
        .projected_l2
        .clone()
        .unwrap();
    let rejection = |lp_edit: &dyn Fn(&mut CommittedGroupParams)| {
        let mut schedule = schedule.clone();
        lp_edit(&mut schedule.recursive_folds[1].params);
        admit::<fp128::Dense>((profiles.clone(), schedule))
            .expect_err("a level off its stored form")
            .to_string()
    };

    // Response pieces stored for a smaller acceptance cap than the level's.
    let error = rejection(&|lp| {
        let mut larger = stored.clone();
        larger.response_acceptance_cap = 4 * D64_UNFILTERED.acceptance;
        lp.projected_l2 = Some(larger);
    });
    assert!(error.contains("not its envelope"), "{error}");
    // A one bucket below its rebuild (`64·51²·cap_Z2 ≈ 2^52.16`, bucket
    // `2^53`), at the same rank.
    let error = rejection(&|lp| {
        let width = lp.inner().matrix.input_width();
        lp.own_group_mut().profile.inner.matrix =
            InnerCommitMatrixParams::try_new_l2_with_min_rank(
                l2_key(&policy, D64.ring, 1 << 52),
                width,
                D64_UNFILTERED.cap_z2,
                PhysicalL2NormProofShape::Direct {
                    physical_response_len: D64.response_cells(),
                },
            )
            .unwrap();
    });
    assert!(error.contains("L2 A matrix disagrees"), "{error}");

    // B priced one bucket below the bound the verifier enforces on `I_T`
    // (`4·n·4² ≈ 2^25.3`, bucket `2^26`), at the same rank.
    let error = rejection(&|lp| {
        let width = lp.outer().matrix.input_width();
        lp.own_group_mut().profile.outer.matrix =
            OuterCommitMatrixParams::try_new_l2_with_min_rank(
                l2_key(&policy, D64.ring, 1 << 25),
                width,
            )
            .unwrap();
    });
    assert!(error.contains("is below required bound"), "{error}");

    // A certified choice of the production (31, 10) family at 64, which has
    // no certificate row.
    let error = rejection(&|lp| {
        let mut certified = stored.clone();
        certified.challenge_filter = ChallengeFilter::Certified;
        lp.projected_l2 = Some(certified);
    });
    assert!(error.contains("certified challenge filter"), "{error}");

    // The stored form on a level whose A key stays on the coefficient-L∞
    // table.
    let error = rejection(&|lp| {
        lp.own_group_mut().profile.inner.matrix = digit_range.inner().matrix;
    });
    assert!(error.contains("A is not on the Euclidean route"), "{error}");

    // B keyed under the coefficient-L∞ table, whose bound covers no
    // Euclidean one.
    let error = rejection(&|lp| {
        lp.own_group_mut().profile.outer.matrix = digit_range.outer().matrix;
    });
    assert!(
        error.contains("Linf(7) is below required bound L2Squared"),
        "{error}"
    );

    // A stored form whose `I_T` square set misses its last ring element, at
    // the same cap.
    let error = rejection(&|lp| {
        let mut short = stored.clone();
        let inner_image = short
            .pieces
            .iter_mut()
            .find(|piece| piece.cells == ProjectedCells::InnerImage)
            .unwrap();
        inner_image.end -= D64.ring;
        lp.projected_l2 = Some(short);
    });
    assert!(error.contains("do not partition it"), "{error}");

    // A `ẑ` radix of 2^40, whose balanced digits exceed the 2^31 − 1 cell
    // bound. Four digits of any radix up to 2^31 decompose the 128-bit
    // field, so the field-decomposition limit is not reachable here.
    let error = rejection(&|lp| {
        let mut wide = stored.clone();
        wide.response_log_basis = 40;
        lp.projected_l2 = Some(wide);
    });
    assert!(error.contains("2^31 - 1 cell bound"), "{error}");
}

#[test]
fn a_projected_level_needs_the_current_euclidean_table() {
    let mut policy = policy::<fp128::Dense>();
    let (profiles, mut schedule) = row_with_a_fold_two_level::<fp128::Dense>(&D64);
    make_projected(
        &mut schedule,
        &policy,
        &D64,
        ChallengeFilter::Unfiltered,
        &D64_UNFILTERED,
    );
    // Without the selective-L2 model the policy check leaves the table
    // digest to the projected-L2 audit.
    policy.selective_l2_response_model = SelectiveL2ResponseModelId::Disabled;
    policy.sis_l2_table_digest = SisL2TableDigest([7; 32]);
    let error = ValidatedScheduleCatalog::try_new(
        fp128::Dense::schedule_family_name(),
        [(profiles, schedule)],
        &policy,
        fp128::Dense::ring_challenge_config,
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("requires the current audited Euclidean table"),
        "{error}"
    );
}

#[cfg(feature = "projected-l2")]
#[test]
fn a_certified_projected_level_prices_a_at_its_certificate() {
    // At 64 the certified family is the `(31, 11)` shell, whose `κ₁` is 53,
    // under the D64 certificate's `Γ = 18`. At 128 it is the production shell,
    // whose `κ₁` is 31, and only the operator bound changes, to the D128
    // certificate's `Γ = 13`.
    let d64 = certified_fold_two_row::<fp128::Dense>(&D64, &D64_CERTIFIED);
    prices_a_at_its_certificate::<fp128::Dense>(d64, &D64, &D64_CERTIFIED, 18, 53, 1 << 53, 6);
    let d128 = certified_fold_two_row::<fp64::Dense>(&D128, &D128_CERTIFIED);
    prices_a_at_its_certificate::<fp64::Dense>(d128, &D128, &D128_CERTIFIED, 13, 31, 1 << 46, 4);
}

/// A checked-in row whose fold-2 level is made a certified projected-L2
/// level of `level` at `caps` ([`make_projected`]).
#[cfg(feature = "projected-l2")]
fn certified_fold_two_row<Cfg: CommitmentConfig>(
    level: &Level,
    caps: &ResponseCaps,
) -> (CommittedGroupBatchProfile, FoldSchedule) {
    let (profiles, mut schedule) = row_with_a_fold_two_level::<Cfg>(level);
    make_projected(
        &mut schedule,
        &policy::<Cfg>(),
        level,
        ChallengeFilter::Certified,
        caps,
    );
    (profiles, schedule)
}

/// A certified packed level draws the production family at its subring,
/// filtered by that ring's certificate and symmetrized, and A is priced at the
/// certificate's operator bound.
#[cfg(feature = "projected-l2")]
#[test]
fn a_filtered_packed_level_prices_a_at_its_certificate() {
    let policy = policy::<fp128::OneHot>();
    let catalog = checked_in_catalog::<fp128::OneHot>(ChunkedWitnessCfg::default_non_chunked());
    let row = catalog
        .rows()
        .find(|row| {
            let folds = &row.schedule().recursive_folds;
            folds.len() > 1 && FOLD1_D128.matches(&folds[0].params)
        })
        .expect("a fold-1 level of the pinned geometry");
    let (profiles, mut schedule) = (row.profiles().clone(), row.schedule().clone());
    project_level(
        &mut schedule.recursive_folds[0].params,
        &policy,
        &FOLD1_D128,
        ChallengeFilter::Certified,
        &FOLD1_D128_CERTIFIED,
    );
    carry_output(&mut schedule, &policy, 1, 1);
    let lp = &schedule.recursive_folds[0].params;
    let family = lp
        .own_group()
        .fold_challenge_family(lp.fold_challenge_rule())
        .unwrap();
    assert_eq!(family.symmetry(), FoldChallengeSymmetry::SignedAutomorphism);
    prices_a_at_its_certificate::<fp128::OneHot>(
        (profiles, schedule),
        &FOLD1_D128,
        &FOLD1_D128_CERTIFIED,
        13,
        31,
        1 << 50,
        3,
    );
}

/// The certified projected-L2 level of `level` in `row` draws a family of
/// operator bound `gamma` and loads with A on the Euclidean table bucket
/// `bucket` at rank `rank`. A is refused when priced at the unfiltered
/// draw's `kappa_1` instead, when one rank above `rank` on `bucket`, each
/// with B as wide as A's rank makes it, and when left at `gamma` after the
/// level turns unfiltered on the production family.
#[cfg(feature = "projected-l2")]
fn prices_a_at_its_certificate<Cfg: CommitmentConfig>(
    (profiles, schedule): (CommittedGroupBatchProfile, FoldSchedule),
    level: &Level,
    caps: &ResponseCaps,
    gamma: u128,
    kappa_1: u128,
    bucket: u128,
    rank: usize,
) {
    let policy = policy::<Cfg>();
    let fold = schedule
        .recursive_folds
        .iter()
        .position(|fold| fold.params.projected_l2.is_some())
        .unwrap();
    let lp = &schedule.recursive_folds[fold].params;
    let family = lp
        .own_group()
        .fold_challenge_family(lp.fold_challenge_rule())
        .unwrap();
    assert_eq!(family.collision_operator_bound(), gamma);
    let InnerCommitSecurityRoute::L2 { table_key, .. } = lp.inner().matrix.security_route() else {
        panic!("a projected-L2 level on an L2 A route");
    };
    assert_eq!(table_key.collision_l2_sq, bucket);
    assert_eq!(lp.inner().matrix.output_rank(), rank);
    admit::<Cfg>((profiles.clone(), schedule.clone())).expect("a certified level at its Γ");
    let rejection = |lp_edit: &dyn Fn(&mut CommittedGroupParams)| {
        let mut schedule = schedule.clone();
        lp_edit(&mut schedule.recursive_folds[fold].params);
        admit::<Cfg>((profiles.clone(), schedule))
            .expect_err("a level priced off its drawn family")
            .to_string()
    };
    let fit_b = |lp: &mut CommittedGroupParams| {
        let profile = &mut lp.own_group_mut().profile;
        let outer_width = profile
            .derive_slice_geometry()
            .unwrap()
            .physical_input_width();
        profile.outer.matrix = profile.outer.matrix.with_input_width(outer_width);
    };

    let error = rejection(&|lp| {
        let width = lp.inner().matrix.input_width();
        lp.own_group_mut().profile.inner.matrix =
            InnerCommitMatrixParams::try_new_l2_with_min_rank(
                l2_key(
                    &policy,
                    level.ring,
                    role_a_collision_l2_sq_for_response_bound(kappa_1, caps.cap_z2).unwrap(),
                ),
                width,
                caps.cap_z2,
                PhysicalL2NormProofShape::Direct {
                    physical_response_len: level.response_cells(),
                },
            )
            .unwrap();
        fit_b(lp);
    });
    assert!(error.contains("L2 A matrix disagrees"), "{error}");

    let error = rejection(&|lp| {
        let mut matrix = serde_json::to_value(lp.inner().matrix).unwrap();
        matrix["output_rank"] = (rank + 1).into();
        lp.own_group_mut().profile.inner.matrix = serde_json::from_value(matrix).unwrap();
        lp.inner().matrix.validate().unwrap();
        fit_b(lp);
    });
    assert!(error.contains("L2 A matrix disagrees"), "{error}");

    let error = rejection(&|lp| {
        lp.own_group_mut().opening.fold_challenge_config =
            FoldChallengeDistribution::production_for_ring_dim(level.challenge_ring()).unwrap();
        lp.projected_l2.as_mut().unwrap().challenge_filter = ChallengeFilter::Unfiltered;
    });
    assert!(error.contains("L2 A matrix disagrees"), "{error}");
}

/// A checked-in Fp128 dense row whose fold-2 level is a projected-L2 level
/// of [`D64`] that packs at `s = d_A = 64` in the quotient-lift prefix, the
/// one relation mode packing admits. At `k = 1` the packed opening is as wide
/// as the evaluation trace, so only the opening method changes, and the
/// packed draw is the production family A is priced at.
fn packed_d64_row(policy: &PlannerPolicy) -> (CommittedGroupBatchProfile, FoldSchedule) {
    let (profiles, mut schedule) = row_with_a_fold_two_level::<fp128::Dense>(&D64);
    make_projected(
        &mut schedule,
        policy,
        &D64,
        ChallengeFilter::Unfiltered,
        &D64_UNFILTERED,
    );
    assert_eq!(
        schedule.recursive_folds[0].params.ring_relation_mode,
        RingRelationMode::QuotientLift
    );
    let lp = &mut schedule.recursive_folds[1].params;
    lp.own_group_mut().opening.opening_method = OpeningMethod::SubringCoefficientPacking {
        challenge_subring_dimension: D64.ring,
    };
    lp.source_encoding = CommittedSourceEncoding::CanonicalCoefficientTable;
    lp.ring_relation_mode = RingRelationMode::QuotientLift;
    carry_output(&mut schedule, policy, 2, 1);
    (profiles, schedule)
}

/// Assert that the opening validator refused a packed L2 A route.
#[cfg(feature = "projected-l2")]
fn assert_packing_refused(admission: Result<ValidatedScheduleCatalog, AkitaError>) {
    let error = admission.expect_err("a packed L2 A route off a projected-L2 level");
    assert!(
        matches!(&error, AkitaError::InvalidSetup(message)
            if message.contains("coefficient packing requires the L-infinity A security route")),
        "{error:?}"
    );
}

#[cfg(feature = "projected-l2")]
#[test]
fn an_l2_a_route_packs_only_on_a_projected_level() {
    let policy = policy::<fp128::Dense>();
    let (profiles, schedule) = packed_d64_row(&policy);
    admit::<fp128::Dense>((profiles.clone(), schedule.clone()))
        .expect("a packed projected-L2 level at fold 2");
    let mut digit_range = schedule;
    digit_range.recursive_folds[1].params.projected_l2 = None;
    assert_packing_refused(admit::<fp128::Dense>((profiles, digit_range)));
}

#[cfg(feature = "projected-l2")]
#[test]
fn a_packed_level_prices_a_at_its_subring_family() {
    let policy = policy::<fp64::Dense>();
    // A row whose fold 3 has room in its live blocks for the longer output
    // B's rank growth gives the level.
    let catalog = checked_in_catalog::<fp64::Dense>(ChunkedWitnessCfg::default_non_chunked());
    let row = catalog
        .rows()
        .find(|row| {
            let folds = &row.schedule().recursive_folds;
            folds.len() > 2 && P128.matches(&folds[1].params) && {
                let successor = &folds[2].params;
                let blocks = successor.own_group().profile.blocks;
                let capacity = blocks.live_blocks * blocks.positions_per_block * successor.d_a();
                capacity - folds[1].output_witness_len >= 1 << 15
            }
        })
        .expect("a packed fold-2 level of the pinned geometry");
    let (profiles, mut schedule) = (row.profiles().clone(), row.schedule().clone());
    make_projected(
        &mut schedule,
        &policy,
        &P128,
        ChallengeFilter::Unfiltered,
        &P128_UNFILTERED,
    );
    let lp = &schedule.recursive_folds[1].params;
    let family = lp
        .own_group()
        .fold_challenge_family(lp.fold_challenge_rule())
        .unwrap();
    assert_eq!(family.collision_operator_bound(), 51);
    admit::<fp64::Dense>((profiles.clone(), schedule.clone()))
        .expect("a packed level priced at its drawn family");

    // A priced at the `d_A = 128` production family's `κ₁ = 31`, at the
    // same rank.
    let lp = &mut schedule.recursive_folds[1].params;
    let rank = lp.inner().matrix.output_rank();
    lp.own_group_mut().profile.inner.matrix = InnerCommitMatrixParams::try_new_l2_with_min_rank(
        l2_key(
            &policy,
            P128.ring,
            role_a_collision_l2_sq_for_response_bound(31, P128_UNFILTERED.cap_z2).unwrap(),
        ),
        P128.a_width,
        P128_UNFILTERED.cap_z2,
        PhysicalL2NormProofShape::Direct {
            physical_response_len: P128.response_cells(),
        },
    )
    .unwrap();
    assert_eq!(lp.inner().matrix.output_rank(), rank);
    let error = admit::<fp64::Dense>((profiles, schedule))
        .expect_err("A priced off its drawn family")
        .to_string();
    assert!(error.contains("L2 A matrix disagrees"), "{error}");
}

/// The audit leaves a projected root's honest acceptance cap to the config
/// binding, which refuses a root below it.
#[cfg(feature = "projected-l2")]
#[test]
fn a_packed_projected_root_loads_on_an_l2_a_route() {
    let policy = policy::<fp128::OneHot>();
    let chunking = ChunkedWitnessCfg::default_non_chunked();
    let catalog = checked_in_catalog::<fp128::OneHot>(chunking);
    let row = catalog
        .rows()
        .find(|row| {
            let schedule = row.schedule();
            !schedule.recursive_folds.is_empty() && ROOT_D256.matches(&schedule.root.params)
        })
        .expect("a root of the pinned geometry with a recursive successor");
    let projected_row = |caps: &ResponseCaps| {
        let mut profiles = row.profiles().clone();
        let mut schedule = row.schedule().clone();
        project_level(
            &mut schedule.root.params,
            &policy,
            &ROOT_D256,
            ChallengeFilter::Unfiltered,
            caps,
        );
        profiles.final_group = schedule.root.params.own_group().profile;
        let num_polys = profiles.final_group.group.num_polynomials();
        carry_output(&mut schedule, &policy, 0, num_polys);
        (profiles, schedule)
    };
    let (profiles, mut schedule) = projected_row(&ROOT_D256_UNFILTERED);
    let admitted = admit::<fp128::OneHot>((profiles.clone(), schedule.clone()))
        .expect("a packed projected-L2 root");
    TrustedScheduleCatalog::<fp128::OneHot>::new(admitted, chunking)
        .expect("a root above its honest acceptance cap");
    let below = admit::<fp128::OneHot>(projected_row(&ROOT_D256_BELOW_HONEST))
        .expect("the audit leaves the root's honest cap to the binding");
    let error = TrustedScheduleCatalog::<fp128::OneHot>::new(below, chunking).unwrap_err();
    assert!(
        matches!(&error, AkitaError::InvalidSetup(message)
            if message.contains("falls below the honest prover's")),
        "{error:?}"
    );
    schedule.root.params.projected_l2 = None;
    assert_packing_refused(admit::<fp128::OneHot>((profiles, schedule)));
}

#[cfg(feature = "projected-l2")]
#[test]
fn a_projected_level_past_the_pool_exhaustion_limit_is_refused() {
    // A part that aborts an honest attempt with probability `2^-4` leaves the
    // attempt below the margin `m(n_L) ≈ 2^-8.3`.
    let policy = policy::<fp128::Dense>();
    let (profiles, mut schedule) = row_with_a_fold_two_level::<fp128::Dense>(&D64);
    make_projected(
        &mut schedule,
        &policy,
        &D64,
        ChallengeFilter::Unfiltered,
        &D64_UNFILTERED,
    );
    let stored = schedule.recursive_folds[1]
        .params
        .projected_l2
        .as_mut()
        .unwrap();
    stored.parts[0].honest_abort_bits = 4;
    assert!(matches!(
        admit::<fp128::Dense>((profiles, schedule)),
        Err(AkitaError::InvalidSetup(message))
            if message.starts_with("recursive fold 1:") && message.contains("above the margin")
    ));
}

/// `cap_Z2` of a packed fold-2 level over two chunks of `N = 512·64 = 32,768`
/// cells per plane, at two fold digits of radix 64, where
/// `B(M − 1)/(B − 1) = 64` and `Σ_k B^k = 65`, and `Z_acc = 2^36`: the square
/// `(√(2·Z_acc) + 2·(√N·64 + 65))²` expanded with each cross term rounded up,
/// `2^37 + 2^29 + 16,900 + √2^68 + ⌈√(65²·2^41)⌉ + ⌈√(65²·2^33)⌉
/// = 2^37 + 2^29 + 16,900 + 2^34 + 96,389,177 + 6,024,324`, one above the
/// square's ceiling `⌈155,258,123,967.53…⌉`. Computed independently at 80
/// significant digits.
#[cfg(feature = "projected-l2")]
const TWO_CHUNK_CAP_Z2: u128 = 155_258_123_969;

#[cfg(feature = "projected-l2")]
#[test]
fn a_packed_two_chunk_level_prices_a_at_its_chunked_cap() {
    let chunking = MultiChunkProfileId::W2R3.cfg();
    let policy = policy_of::<fp128::OneHotMultiChunkW2R3>(chunking);
    let catalog = checked_in_catalog::<fp128::OneHotMultiChunkW2R3>(chunking);
    let row = catalog
        .rows()
        .find(|row| {
            row.schedule().recursive_folds.get(1).is_some_and(|fold| {
                let lp = &fold.params;
                lp.witness_chunk.num_chunks == 2
                    && lp.groups().len() == 1
                    && lp.opening_method()
                        == OpeningMethod::SubringCoefficientPacking {
                            challenge_subring_dimension: 64,
                        }
                    && lp.d_a() == 64
                    && lp.inner().matrix.input_width() == 512
                    && lp.num_digits_fold() == 2
            })
        })
        .expect("a packed two-chunk fold-2 level of the pinned geometry");
    let (profiles, mut schedule) = (row.profiles().clone(), row.schedule().clone());
    let lp = &mut schedule.recursive_folds[1].params;
    let opening = lp.opening_layout_for_final_group(lp.group()).unwrap();
    lp.projected_l2 = Some(
        ProjectedL2Params::whole_segments(
            lp,
            &opening,
            policy.claim_ext_degree,
            1 << 36,
            6,
            ChallengeFilter::Unfiltered,
            40,
        )
        .unwrap()
        .unwrap(),
    );
    assert_eq!(lp.projected_response_cap().unwrap(), Some(TWO_CHUNK_CAP_Z2));
    let family = lp
        .own_group()
        .fold_challenge_family(lp.fold_challenge_rule())
        .unwrap();
    assert_eq!(family.collision_operator_bound(), 51);
    let price_a = |lp: &mut CommittedGroupParams, cap: u128| {
        lp.own_group_mut().profile.inner.matrix =
            InnerCommitMatrixParams::try_new_l2_with_min_rank(
                l2_key(
                    &policy,
                    64,
                    role_a_collision_l2_sq_for_response_bound(51, cap).unwrap(),
                ),
                512,
                cap,
                PhysicalL2NormProofShape::Direct {
                    physical_response_len: 512 * 64,
                },
            )
            .unwrap();
    };
    // `64·51²·cap_Z2 ≈ 2^54.52` prices A at bucket `2^55`, at the row's
    // rank 6.
    let rank = lp.inner().matrix.output_rank();
    price_a(lp, TWO_CHUNK_CAP_Z2);
    let InnerCommitSecurityRoute::L2 { table_key, .. } = lp.inner().matrix.security_route() else {
        panic!("an L2 A route");
    };
    assert_eq!(table_key.collision_l2_sq, 1 << 55);
    assert_eq!((lp.inner().matrix.output_rank(), rank), (6, 6));
    let stored = lp.projected_l2.clone().unwrap();
    let bound = |cells| match stored.segment_bound(cells) {
        Some(SegmentBound::L2Squared { cap }) => cap,
        bound => panic!("{cells:?} bound {bound:?}"),
    };
    let (outer_ring, outer_width) = (
        lp.outer().matrix.ring_dimension(),
        lp.outer().matrix.input_width(),
    );
    lp.own_group_mut().profile.outer.matrix = OuterCommitMatrixParams::try_new_l2_with_min_rank(
        l2_key(&policy, outer_ring, 4 * bound(ProjectedCells::InnerImage)),
        outer_width,
    )
    .unwrap();
    lp.open_matrix = OpenCommitMatrixParams::try_new_l2_with_min_rank(
        l2_key(
            &policy,
            lp.open_matrix.ring_dimension(),
            4 * bound(ProjectedCells::Opening),
        ),
        lp.open_matrix.input_width(),
    )
    .unwrap();
    carry_output(&mut schedule, &policy, 2, 1);
    let admit = |schedule| {
        ValidatedScheduleCatalog::try_new(
            fp128::OneHotMultiChunkW2R3::schedule_family_name(),
            [(profiles.clone(), schedule)],
            &policy,
            fp128::OneHotMultiChunkW2R3::ring_challenge_config,
        )
    };
    admit(schedule.clone()).expect("a packed two-chunk level priced at its chunked cap");

    // A priced at the one-chunk cap `Z_acc`.
    price_a(&mut schedule.recursive_folds[1].params, 1 << 36);
    let error = admit(schedule)
        .expect_err("A priced off the chunked cap")
        .to_string();
    assert!(error.contains("L2 A matrix disagrees"), "{error}");
}
