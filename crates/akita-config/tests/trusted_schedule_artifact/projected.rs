use super::support::checked_in_catalog;
use akita_challenges::{FoldChallengeDistribution, D64_SELECTIVE_L2_CHALLENGE_CONFIG};
#[cfg(feature = "projected-l2")]
use akita_config::TrustedScheduleCatalog;
use akita_config::{policy_of, proof_optimized::fp128, CommitmentConfig, ValidatedScheduleCatalog};
use akita_error::AkitaError;
use akita_params::sis::{
    role_a_collision_l2_sq_for_response_bound, sis_l2_table_key_for_collision_sq, SisL2TableDigest,
};
#[cfg(feature = "projected-l2")]
use akita_params::CommittedGroupParams;
use akita_params::{
    ChallengeFilter, ChunkedWitnessCfg, CommittedGroupBatchProfile, FoldSchedule,
    InnerCommitMatrixParams, OpenCommitMatrixParams, OpeningMethod, OuterCommitMatrixParams,
    PhysicalL2NormProofShape, ProjectedCells, ProjectedL2Params, ProjectedPart, ProjectedPiece,
    SisL2TableKey,
};
use akita_schedules::planner_support::planned_next_witness_len;
use akita_schedules::{PlannerPolicy, SelectiveL2ResponseModelId};

const RING: usize = 64;
/// Response coefficients `|z|` of the edited level: A's width times `d_A`.
const RESPONSE_CELLS: usize = 4096 * RING;
const FOLD_DIGITS: usize = 4;
/// The response digits have radix `B = 4`; the opening digits keep radix 8.
const RESPONSE_LOG_BASIS: u32 = 2;
/// With `B = 4` and four fold digits a lower plane of `512²` cells has cap
/// `512²·2² = 1024²`.
const LOW_PLANE_CAP: u128 = 1024 * 1024;

/// An acceptance cap `Z_acc` and the caps it derives: at `M = 64` and
/// `H_low = 2·63/3 = 42` the top plane caps at
/// `⌈((√Z_acc + 512·42)/64)²⌉`, and
/// `cap_Z2 = (1024·(1 + 4 + 16) + 64·⌈√top⌉)²`.
struct ResponseCaps {
    acceptance: u128,
    top_plane: u128,
    cap_z2: u128,
}

/// `Z_acc = (2^17)²`: the top plane caps at `((2^17 + 21,504)/64)² = 2384²`
/// exactly, and `cap_Z2 = (21,504 + 64·2384)² = 174080²`. With the production
/// family at `κ₁ = 51`, `64·51²·cap_Z2 ≈ 2^52.16` prices A at bucket `2^53`.
const UNFILTERED: ResponseCaps = ResponseCaps {
    acceptance: 1 << 34,
    top_plane: 2384 * 2384,
    cap_z2: 174_080 * 174_080,
};

/// `Z_acc = (2^19)²`: the top plane caps at `((2^19 + 21,504)/64)² = 8528²`
/// exactly, and `cap_Z2 = (21,504 + 64·8528)² = 567296²`. Under the D64
/// certificate's `Γ = 18`, `64·18²·cap_Z2 ≈ 2^52.57` prices A at bucket
/// `2^53`; at its shell's `κ₁ = 53`, `≈ 2^55.68` would price it at `2^56`.
const CERTIFIED: ResponseCaps = ResponseCaps {
    acceptance: 1 << 38,
    top_plane: 8528 * 8528,
    cap_z2: 567_296 * 567_296,
};

fn policy() -> PlannerPolicy {
    policy_of::<fp128::Dense>(ChunkedWitnessCfg::default_non_chunked())
}

fn l2_key(policy: &PlannerPolicy, collision_l2_sq: u128) -> SisL2TableKey {
    sis_l2_table_key_for_collision_sq(
        policy.sis_security_policy,
        SisL2TableDigest::CURRENT,
        policy.sis_modulus_profile,
        RING as u32,
        collision_l2_sq,
    )
    .expect("a Euclidean table row")
}

/// A checked-in row whose fold-2 level is an evaluation-trace fold of width
/// 4096 at ring dimension 64 with four base-8 fold digits.
fn row_with_a_fold_two_level() -> (CommittedGroupBatchProfile, FoldSchedule) {
    let catalog = checked_in_catalog::<fp128::Dense>(ChunkedWitnessCfg::default_non_chunked());
    let row = catalog
        .rows()
        .find(|row| {
            row.schedule().recursive_folds.get(1).is_some_and(|fold| {
                let lp = &fold.params;
                lp.opening_method() == OpeningMethod::EvaluationTrace
                    && lp.groups().len() == 1
                    && lp.witness_chunk.num_chunks == 1
                    && lp.d_a() == RING
                    && lp.inner().matrix.input_width() * RING == RESPONSE_CELLS
                    && lp.open().digits.log_basis == 3
                    && lp.num_digits_fold() == FOLD_DIGITS
            })
        })
        .expect("a fold-2 evaluation-trace level of the pinned geometry");
    (row.profiles().clone(), row.schedule().clone())
}

/// Turn the fold-2 level into a projected-L2 level under `filter` whose
/// response digits have radix 4, with A, B and D on the Euclidean keys its
/// stored form prices, then carry its longer output into fold 3. Unfiltered,
/// the level keeps its production family at the acceptance cap of
/// [`UNFILTERED`]; certified, it draws the D64 certificate's `(31, 11)` shell
/// at that of [`CERTIFIED`]. Either way A keeps its bucket.
fn make_projected(schedule: &mut FoldSchedule, policy: &PlannerPolicy, filter: ChallengeFilter) {
    let lp = &mut schedule.recursive_folds[1].params;
    let caps = match filter {
        ChallengeFilter::Unfiltered => UNFILTERED,
        ChallengeFilter::Certified => {
            lp.own_group_mut().opening.fold_challenge_config =
                FoldChallengeDistribution::SignedSparse(D64_SELECTIVE_L2_CHALLENGE_CONFIG);
            CERTIFIED
        }
    };
    let digit_sq = |log_basis: u32| (1u128 << (log_basis - 1)).pow(2);
    let outer_cells = lp.outer().matrix.input_width() * RING;
    let opening_cells = lp.open_matrix.input_width() * RING;
    let mut pieces = (0..FOLD_DIGITS as u32)
        .map(|plane| ProjectedPiece {
            cells: ProjectedCells::ResponsePlane { plane },
            start: 0,
            end: FOLD_DIGITS * RESPONSE_CELLS,
            part: 0,
            cap: if plane + 1 < FOLD_DIGITS as u32 {
                LOW_PLANE_CAP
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
        response_log_basis: RESPONSE_LOG_BASIS,
        parts: vec![ProjectedPart {
            honest_abort_bits: 40,
        }],
        pieces,
        challenge_filter: filter,
    });

    let ranks = (
        lp.inner().matrix.output_rank(),
        lp.outer().matrix.output_rank(),
        lp.open_matrix.output_rank(),
    );
    let gamma = lp
        .own_group()
        .fold_challenge_family(lp.fold_challenge_rule())
        .unwrap()
        .collision_operator_bound();
    let a_width = lp.inner().matrix.input_width();
    lp.own_group_mut().profile.inner.matrix = InnerCommitMatrixParams::try_new_l2_with_min_rank(
        l2_key(
            policy,
            role_a_collision_l2_sq_for_response_bound(gamma, caps.cap_z2).unwrap(),
        ),
        a_width,
        caps.cap_z2,
        PhysicalL2NormProofShape::Direct {
            physical_response_len: RESPONSE_CELLS,
        },
    )
    .unwrap();
    let outer_width = lp.outer().matrix.input_width();
    lp.own_group_mut().profile.outer.matrix = OuterCommitMatrixParams::try_new_l2_with_min_rank(
        l2_key(policy, 4 * outer_cap),
        outer_width,
    )
    .unwrap();
    lp.open_matrix = OpenCommitMatrixParams::try_new_l2_with_min_rank(
        l2_key(policy, 4 * opening_cap),
        lp.open_matrix.input_width(),
    )
    .unwrap();
    // A and D keep their ranks. B's Euclidean rank at its envelope is one
    // above its digit-range rank, so the level's output grows; fold 3 keeps
    // its block count and takes the longer input.
    assert_eq!(lp.inner().matrix.output_rank(), ranks.0);
    assert_eq!(lp.outer().matrix.output_rank(), ranks.1 + 1);
    assert_eq!(lp.open_matrix.output_rank(), ranks.2);
    let output = planned_next_witness_len(
        policy.decomposition.field_bits(),
        policy.claim_ext_degree,
        lp,
        1,
        1,
    )
    .unwrap()
    .unwrap();
    schedule.recursive_folds[1].output_witness_len = output;
    let successor = &mut schedule.recursive_folds[2];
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

fn admit(
    row: (CommittedGroupBatchProfile, FoldSchedule),
) -> Result<ValidatedScheduleCatalog, AkitaError> {
    ValidatedScheduleCatalog::try_new(
        fp128::Dense::schedule_family_name(),
        [row],
        &policy(),
        fp128::Dense::ring_challenge_config,
    )
}

#[cfg(not(feature = "projected-l2"))]
#[test]
fn a_projected_level_needs_the_feature_to_load() {
    let policy = policy();
    let (profiles, mut schedule) = row_with_a_fold_two_level();
    make_projected(&mut schedule, &policy, ChallengeFilter::Unfiltered);
    assert!(matches!(
        admit((profiles, schedule)),
        Err(AkitaError::UnsupportedSchedule(message)) if message.contains("projected-l2 feature")
    ));
}

#[cfg(feature = "projected-l2")]
#[test]
fn a_projected_level_at_fold_two_loads_as_trusted() {
    let policy = policy();
    let (profiles, mut schedule) = row_with_a_fold_two_level();
    make_projected(&mut schedule, &policy, ChallengeFilter::Unfiltered);
    let catalog = admit((profiles.clone(), schedule.clone())).expect("trusted admission");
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
        .matrix =
        OuterCommitMatrixParams::try_new_l2_with_min_rank(l2_key(&policy, 1 << 27), width).unwrap();
    admit((profiles, schedule)).expect("a B key above its price");
}

#[cfg(feature = "projected-l2")]
#[test]
fn trusted_admission_rebuilds_a_projected_level_from_its_stored_form() {
    let policy = policy();
    let (profiles, digit_range) = row_with_a_fold_two_level();
    let mut schedule = digit_range.clone();
    make_projected(&mut schedule, &policy, ChallengeFilter::Unfiltered);
    let digit_range = &digit_range.recursive_folds[1].params;
    let stored = schedule.recursive_folds[1]
        .params
        .projected_l2
        .clone()
        .unwrap();
    let rejection = |lp_edit: &dyn Fn(&mut CommittedGroupParams)| {
        let mut schedule = schedule.clone();
        lp_edit(&mut schedule.recursive_folds[1].params);
        admit((profiles.clone(), schedule))
            .expect_err("a level off its stored form")
            .to_string()
    };

    // Response pieces stored for a smaller acceptance cap than the level's.
    let error = rejection(&|lp| {
        let mut larger = stored.clone();
        larger.response_acceptance_cap = 4 * UNFILTERED.acceptance;
        lp.projected_l2 = Some(larger);
    });
    assert!(error.contains("not its envelope"), "{error}");
    // A one bucket below its rebuild (`64·51²·cap_Z2 ≈ 2^52.16`, bucket
    // `2^53`), at the same rank.
    let error = rejection(&|lp| {
        let width = lp.inner().matrix.input_width();
        lp.own_group_mut().profile.inner.matrix =
            InnerCommitMatrixParams::try_new_l2_with_min_rank(
                l2_key(&policy, 1 << 52),
                width,
                UNFILTERED.cap_z2,
                PhysicalL2NormProofShape::Direct {
                    physical_response_len: RESPONSE_CELLS,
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
            OuterCommitMatrixParams::try_new_l2_with_min_rank(l2_key(&policy, 1 << 25), width)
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
        inner_image.end -= RING;
        lp.projected_l2 = Some(short);
    });
    assert!(error.contains("do not partition it"), "{error}");

    // A `ẑ` radix whose four digits exceed the field decomposition.
    let error = rejection(&|lp| {
        let mut wide = stored.clone();
        wide.response_log_basis = 40;
        lp.projected_l2 = Some(wide);
    });
    assert!(error.contains("exceeds the field decomposition"), "{error}");
}

#[test]
fn a_projected_level_needs_the_current_euclidean_table() {
    let mut policy = policy();
    let (profiles, mut schedule) = row_with_a_fold_two_level();
    make_projected(&mut schedule, &policy, ChallengeFilter::Unfiltered);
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
    let policy = policy();
    let (profiles, mut schedule) = row_with_a_fold_two_level();
    make_projected(&mut schedule, &policy, ChallengeFilter::Certified);
    admit((profiles.clone(), schedule.clone())).expect("a certified level at its Γ");
    let rejection = |lp_edit: &dyn Fn(&mut CommittedGroupParams)| {
        let mut schedule = schedule.clone();
        lp_edit(&mut schedule.recursive_folds[1].params);
        admit((profiles.clone(), schedule))
            .expect_err("a level priced off its drawn family")
            .to_string()
    };

    // A priced at the shell's `κ₁ = 53` instead of `Γ`: bucket `2^56`, at
    // the same rank.
    let error = rejection(&|lp| {
        let width = lp.inner().matrix.input_width();
        lp.own_group_mut().profile.inner.matrix =
            InnerCommitMatrixParams::try_new_l2_with_min_rank(
                l2_key(
                    &policy,
                    role_a_collision_l2_sq_for_response_bound(53, CERTIFIED.cap_z2).unwrap(),
                ),
                width,
                CERTIFIED.cap_z2,
                PhysicalL2NormProofShape::Direct {
                    physical_response_len: RESPONSE_CELLS,
                },
            )
            .unwrap();
    });
    assert!(error.contains("L2 A matrix disagrees"), "{error}");

    // Unfiltered on the production family, with A left at the certificate's
    // `Γ`: the rebuild prices it at `κ₁ = 51`, `≈ 2^55.57`, bucket `2^56`.
    let error = rejection(&|lp| {
        lp.own_group_mut().opening.fold_challenge_config =
            FoldChallengeDistribution::production_for_ring_dim(RING).unwrap();
        lp.projected_l2.as_mut().unwrap().challenge_filter = ChallengeFilter::Unfiltered;
    });
    assert!(error.contains("L2 A matrix disagrees"), "{error}");
}
