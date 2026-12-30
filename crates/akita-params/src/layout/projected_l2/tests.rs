use super::checks::{cell_abs_bound, check_domain, check_plane_layout, check_topology};
use super::*;
use crate::sis::{
    InnerCommitMatrixParams, OpenCommitMatrixParams, OuterCommitMatrixParams, SisKey,
    SisL2TableKey, SisModulusProfileId,
};
use crate::test_fixtures::{
    committed_params_with_geometry, projected_l2_relation_geometry, sample_multi_group_root_params,
    ProjectedL2Fixture,
};
use crate::{
    CheckedFoldLevel, CommittedGroupParams, FoldPredecessor, FoldProofShape, GadgetDigits,
    InnerCommitSecurityRoute, OpeningClaimsLayout, PhysicalL2NormProofShape,
};
use akita_challenges::{FoldChallengeDistribution, D64_SELECTIVE_L2_CHALLENGE_CONFIG};
use akita_error::AkitaError;
use akita_projection::{ProjectionPlan, Q64_MODULUS};

const RING: usize = ProjectedL2Fixture::RING;
const RESPONSE_CAP: u128 = ProjectedL2Fixture::RESPONSE_CAP;
const PART: ProjectedPart = ProjectedL2Fixture::PART;
type Fixture = ProjectedL2Fixture;

fn piece(cells: ProjectedCells, end: usize, part: u32, cap: u128) -> ProjectedPiece {
    ProjectedPiece {
        cells,
        start: 0,
        end,
        part,
        cap,
    }
}

impl ProjectedL2Fixture {
    fn derive(&self, stored: ProjectedL2Params) -> Result<FoldProofShape, AkitaError> {
        let mut lp = self.lp.clone();
        lp.projected_l2 = Some(stored);
        self.derive_level(&lp)
    }

    /// The fixture's parameters carrying `stored`.
    fn lp_with(&self, stored: ProjectedL2Params) -> CommittedGroupParams {
        let mut lp = self.lp.clone();
        lp.projected_l2 = Some(stored);
        lp
    }

    /// Derive `lp` at this fixture's relation geometry.
    fn derive_level(&self, lp: &CommittedGroupParams) -> Result<FoldProofShape, AkitaError> {
        derive_at(
            lp,
            &self.opening,
            projected_l2_relation_geometry(&self.lp, &self.opening),
        )
    }
}

fn derive_at(
    lp: &CommittedGroupParams,
    opening: &OpeningClaimsLayout,
    geometry: crate::RelationAddressGeometry,
) -> Result<FoldProofShape, AkitaError> {
    FoldProofShape::derive(lp, opening, 1, geometry, FoldPredecessor::Root, None)
}

/// The digit-norm route at two fold digits and the acceptance cap
/// [`RESPONSE_CAP`]: one square set per plane, at its envelope.
fn digit_norms(fixture: &Fixture) -> ProjectedL2Params {
    let mut stored = fixture.stored();
    stored.pieces[0] = piece(
        ProjectedCells::ResponsePlane { plane: 0 },
        fixture.response_len,
        0,
        LOW_PLANE_CAP,
    );
    stored.pieces.push(piece(
        ProjectedCells::ResponsePlane { plane: 1 },
        fixture.response_len,
        0,
        TOP_PLANE_CAP,
    ));
    stored
}

// At two fold digits of radix 8 each plane has 512 cells, `M = 8` and
// `H_low = 4`. Computed independently at 60 significant digits:
/// `512·4²`.
const LOW_PLANE_CAP: u128 = 8_192;
/// `⌈((√2^30 + √512·4)/8)²⌉`, of `16,870,025.90…`.
const TOP_PLANE_CAP: u128 = 16_870_026;
/// `(⌈√8,192⌉ + 8·⌈√16,870,026⌉)² = (91 + 8·4,108)²`.
const DIGIT_NORMS_CAP_Z2: u128 = 1_086_032_025;

/// A two-digit level whose A cap is [`DIGIT_NORMS_CAP_Z2`] plus `offset`.
fn digit_norm_fixture(offset: u128) -> Fixture {
    Fixture::new(2).with_a_cap(DIGIT_NORMS_CAP_Z2 + offset)
}

fn assert_rejects(result: Result<FoldProofShape, AkitaError>, reason: &str) {
    let error = result.expect_err("the level must be rejected");
    assert!(
        matches!(&error, AkitaError::InvalidSetup(message) if message.contains(reason)),
        "expected {reason:?}, got {error:?}"
    );
}

#[test]
fn both_routes_derive_their_shape() {
    let direct = Fixture::new(1);
    let shape = direct.derive(direct.stored()).unwrap();
    let projected = shape.projected_l2().unwrap();
    assert_eq!(projected.square_sets().len(), 3);
    assert_eq!(projected.cap_z2(), RESPONSE_CAP);
    assert!(matches!(
        shape.digit_range_plan(),
        Err(AkitaError::UnsupportedSchedule(_))
    ));

    let planes = digit_norm_fixture(0);
    let shape = planes.derive(digit_norms(&planes)).unwrap();
    let projected = shape.projected_l2().unwrap();
    assert_eq!(projected.square_sets().len(), 4);
    assert_eq!(projected.cap_z2(), DIGIT_NORMS_CAP_Z2);
}

#[test]
fn rejects_an_a_matrix_off_the_euclidean_route() {
    let fixture = Fixture::new(1);
    let mut lp = fixture.lp.clone();
    lp.own_group_mut().profile.inner.matrix =
        committed_params_with_geometry(RING, 4, 4).inner().matrix;
    lp.projected_l2 = Some(fixture.stored());
    assert_rejects(fixture.derive_level(&lp), "A is not on the Euclidean route");
}

/// A part without lift budget has no plan at `ν`, a refusal the checks that
/// do not read `ν` leave to the shape derivation.
#[test]
fn a_part_without_lift_budget_has_no_plan() {
    let fixture = Fixture::new(1);
    let mut stored = fixture.stored();
    stored.pieces[1].cap = 1 << 117;
    let mut lp = fixture.lp.clone();
    lp.projected_l2 = Some(stored.clone());
    CheckedFoldLevel::new(&lp, &fixture.opening, 1, FoldPredecessor::Root).unwrap();
    let error = fixture.derive(stored).unwrap_err();
    assert!(
        matches!(&error, AkitaError::UnsupportedSchedule(message) if message.contains("has no lift budget")),
        "{error:?}"
    );
}

#[test]
fn rejects_a_piece_outside_every_part() {
    let fixture = Fixture::new(1);
    let mut stored = fixture.stored();
    stored.pieces[2].part = 1;
    assert_rejects(fixture.derive(stored), "names no part of the level");
}

#[test]
fn the_challenge_filter_fixes_the_family_shell() {
    // The level's production (31, 10) family at 64 has no certificate row.
    let fixture = Fixture::new(1);
    let mut stored = fixture.stored();
    stored.challenge_filter = ChallengeFilter::Certified;
    assert_rejects(fixture.derive(stored.clone()), "without a certificate row");
    // The certified (31, 11) shell is drawn filtered, never unfiltered.
    let mut lp = fixture.lp.clone();
    lp.own_group_mut().opening.fold_challenge_config =
        FoldChallengeDistribution::SignedSparse(D64_SELECTIVE_L2_CHALLENGE_CONFIG);
    lp.projected_l2 = Some(stored);
    fixture.derive_level(&lp).unwrap();
    lp.projected_l2.as_mut().unwrap().challenge_filter = ChallengeFilter::Unfiltered;
    assert_rejects(fixture.derive_level(&lp), "not the production family");
}

#[test]
fn rejects_more_than_256_parts() {
    let fixture = Fixture::new(1);
    let mut stored = fixture.stored();
    stored.parts = vec![PART; 257];
    assert_rejects(fixture.derive(stored), "257 parts");
}

#[test]
fn rejects_a_plane_piece_off_the_plane_stride() {
    let fixture = digit_norm_fixture(0);
    let mut stored = digit_norms(&fixture);
    stored.pieces[0].end = RING;
    stored.pieces.push(ProjectedPiece {
        start: RING,
        ..piece(
            ProjectedCells::ResponsePlane { plane: 0 },
            fixture.response_len,
            0,
            0,
        )
    });
    assert_rejects(fixture.derive(stored), "off the plane stride");
}

#[test]
fn direct_route_response_pieces_lie_in_distinct_parts() {
    let fixture = Fixture::new(1);
    let half = fixture.response_len / 2;
    let mut stored = fixture.stored();
    stored.pieces[0].end = half;
    stored.pieces.push(ProjectedPiece {
        start: half,
        ..piece(
            ProjectedCells::Response,
            fixture.response_len,
            0,
            RESPONSE_CAP,
        )
    });
    assert_rejects(
        fixture.derive(stored.clone()),
        "part 0 holds two pieces of the response",
    );

    stored.parts.push(PART);
    stored.pieces[3].part = 1;
    let shape = fixture.derive(stored.clone()).unwrap();
    let projected = shape.projected_l2().unwrap();
    assert_eq!(projected.square_sets().len(), 4);
    assert_eq!(projected.cap_z2(), RESPONSE_CAP);

    stored.pieces[3].cap = RESPONSE_CAP / 2;
    assert_rejects(fixture.derive(stored), "not its envelope");
}

#[test]
fn every_response_plane_piece_carries_its_envelope() {
    let fixture = digit_norm_fixture(0);
    for (piece, cap) in [(0, LOW_PLANE_CAP), (3, TOP_PLANE_CAP)] {
        for wrong in [cap - 1, cap + 1] {
            let mut stored = digit_norms(&fixture);
            stored.pieces[piece].cap = wrong;
            assert_rejects(fixture.derive(stored), "not its envelope");
        }
    }
}

#[test]
fn each_route_takes_its_own_response_square_sets() {
    let fixture = Fixture::new(1);
    let mut stored = fixture.stored();
    stored.pieces[0].cells = ProjectedCells::ResponsePlane { plane: 0 };
    assert_rejects(fixture.derive(stored), "pieces of the whole response");

    let fixture = digit_norm_fixture(0);
    assert_rejects(
        fixture.derive(fixture.stored()),
        "pieces of the response planes",
    );
}

#[test]
fn rejects_a_fallback_topology() {
    // At this cap the Q64 search leaves the primary topologies.
    let plan = ProjectionPlan::select_for_modulus(Q64_MODULUS, 16, 1 << 56, 1 << 15, 40).unwrap();
    let error = check_topology(&plan).unwrap_err();
    assert!(
        matches!(error, AkitaError::UnsupportedSchedule(message) if message.contains("fallback topology"))
    );
}

#[test]
fn rejects_a_masked_opening() {
    let fixture = Fixture::new(1);
    let mut lp = fixture.lp.clone();
    lp.eval_blinding_cols = 1;
    lp.projected_l2 = Some(fixture.stored());
    assert_rejects(fixture.derive_level(&lp), "masks its opening");
}

/// A root source bound has one encoding: below the root's inner digit bound
/// (4 at radix 8), and on the root alone.
#[test]
fn rejects_a_root_source_bound_off_its_one_encoding() {
    let fixture = Fixture::new(1);
    let bounded = |bound| {
        let mut stored = fixture.stored();
        stored.root_source_coeff_abs = Some(bound);
        fixture.lp_with(stored)
    };
    assert!(fixture.derive_level(&bounded(3)).is_ok());
    for bound in [4, 5] {
        assert_rejects(
            fixture.derive_level(&bounded(bound)),
            "is not below the inner digit bound",
        );
    }
    assert_rejects(
        derive_after_level(&fixture, &bounded(3), None),
        "a root source bound on a level past the root",
    );
}

#[test]
fn rejects_a_small_modulus_group() {
    let fixture = Fixture::new(1);
    let mut lp = fixture.lp.clone();
    let InnerCommitSecurityRoute::Linf(key) = committed_params_with_geometry(RING, 4, 4)
        .inner()
        .matrix
        .security_route()
    else {
        panic!("L infinity fixture A")
    };
    lp.own_group_mut().profile.inner.matrix.security_route =
        InnerCommitSecurityRoute::LinfSmallModulus {
            key,
            prime: crate::SmallCommitPrime::try_new(65_537).unwrap(),
        };
    lp.projected_l2 = Some(fixture.stored());
    assert_rejects(fixture.derive_level(&lp), "small-modulus group");
}

#[test]
fn rejects_a_precommitted_group() {
    let fixture = Fixture::new(1);
    let (mut lp, opening) = sample_multi_group_root_params();
    let geometry = projected_l2_relation_geometry(&lp, &opening);
    lp.projected_l2 = Some(fixture.stored());
    assert_rejects(
        derive_at(&lp, &opening, geometry),
        "opens a precommitted or setup-prefix group",
    );
}

#[test]
fn rejects_an_a_cap_other_than_the_derived_response_cap() {
    let fixture = Fixture::new(1).with_a_cap(RESPONSE_CAP + 1);
    assert_rejects(fixture.derive(fixture.stored()), "not the derived cap_Z2");
    // The digit-norm route's cap_Z2 is not the acceptance cap.
    let fixture = Fixture::new(2).with_a_cap(RESPONSE_CAP);
    assert_rejects(
        fixture.derive(digit_norms(&fixture)),
        "not the derived cap_Z2",
    );
    let fixture = digit_norm_fixture(1);
    assert_rejects(
        fixture.derive(digit_norms(&fixture)),
        "not the derived cap_Z2",
    );
}

#[test]
fn rejects_an_a_norm_proof_shape_other_than_direct() {
    let fixture = Fixture::new(1);
    let mut lp = fixture.lp.clone();
    let InnerCommitSecurityRoute::L2 { table_key, .. } = lp.inner().matrix.security_route() else {
        panic!("L2 A")
    };
    let width = lp.inner().matrix.input_width();
    lp.own_group_mut().profile.inner.matrix = InnerCommitMatrixParams::try_new_l2_with_min_rank(
        table_key,
        width,
        RESPONSE_CAP,
        PhysicalL2NormProofShape::LimbGram {
            physical_response_len: width * RING,
            block_len: RING,
            limb_count: 2,
        },
    )
    .unwrap();
    lp.projected_l2 = Some(fixture.stored());
    assert_rejects(fixture.derive_level(&lp), "A's norm-proof shape");
}

#[test]
fn rejects_a_one_digit_response_radix_off_the_opening_radix() {
    let fixture = Fixture::new(1);
    let mut stored = fixture.stored();
    stored.response_log_basis = 4;
    assert_rejects(fixture.derive(stored), "is not the opening radix 2^3");
}

#[test]
fn rejects_square_sets_that_miss_a_cell() {
    let fixture = Fixture::new(1);
    let mut stored = fixture.stored();
    stored.pieces[1].end -= 1;
    assert_rejects(fixture.derive(stored), "do not partition it");
}

#[test]
fn rejects_an_empty_part() {
    let fixture = Fixture::new(1);
    let mut stored = fixture.stored();
    stored.parts.push(PART);
    assert_rejects(fixture.derive(stored), "covers no cells");
}

#[test]
fn rejects_an_outer_or_opening_key_off_the_euclidean_table() {
    let fixture = Fixture::new(1);
    let linf = committed_params_with_geometry(RING, 4, 4);
    let SisKey::Linf(outer_key) = linf.outer().matrix.security_key() else {
        panic!("L infinity fixture B")
    };
    let mut lp = fixture.lp.clone();
    let width = lp.outer().matrix.input_width();
    lp.own_group_mut().profile.outer.matrix =
        OuterCommitMatrixParams::try_new_with_min_rank(outer_key, width).unwrap();
    lp.projected_l2 = Some(fixture.stored());
    assert_rejects(fixture.derive_level(&lp), "B is not priced in L2");

    let mut lp = fixture.lp.clone();
    lp.open_matrix = linf.open_matrix;
    lp.projected_l2 = Some(fixture.stored());
    assert_rejects(fixture.derive_level(&lp), "D is not priced in L2");
}

#[test]
fn rejects_a_projection_domain_out_of_range() {
    for vars in [9, 27] {
        let error = check_domain(vars, 0).unwrap_err();
        assert!(
            matches!(&error, AkitaError::UnsupportedSchedule(message) if message.contains("10..=26")),
            "{error:?}"
        );
    }
    check_domain(12, 1 << 12).unwrap();
    let error = check_domain(12, (1 << 12) + 1).unwrap_err();
    assert!(
        matches!(&error, AkitaError::InvalidSetup(message) if message.contains("exceeds the projection domain")),
        "{error:?}"
    );
}

#[test]
fn rejects_a_cell_bound_above_2_31_minus_1() {
    assert_eq!(cell_abs_bound((1 << 31) - 1).unwrap(), i32::MAX as u32);
    let error = cell_abs_bound(1 << 31).unwrap_err();
    assert!(
        matches!(&error, AkitaError::InvalidSetup(message) if message.contains("exceeds 2^31 - 1")),
        "{error:?}"
    );
}

#[test]
fn rejects_a_fold_digit_count_off_a_power_of_two() {
    let fixture = Fixture::new(3);
    let mut stored = fixture.stored();
    stored.pieces.remove(0);
    for plane in 0..3 {
        stored.pieces.push(piece(
            ProjectedCells::ResponsePlane { plane },
            fixture.response_len,
            0,
            1,
        ));
    }
    assert_rejects(fixture.derive(stored), "3 fold digits, not a power of two");
}

#[test]
fn refuses_a_level_of_several_witness_chunks() {
    let fixture = Fixture::new(1);
    let mut lp = fixture.lp.clone();
    lp.witness_chunk.num_chunks = 2;
    lp.projected_l2 = Some(fixture.stored());
    assert!(matches!(
        fixture.derive_level(&lp),
        Err(AkitaError::UnsupportedSchedule(message)) if message.contains("several witness chunks")
    ));
}

#[test]
fn rejects_a_blinded_inner_image() {
    let fixture = Fixture::new(1);
    let mut lp = fixture.lp.clone();
    lp.own_group_mut().profile.blinding_cols = 1;
    lp.projected_l2 = Some(fixture.stored());
    assert_rejects(fixture.derive_level(&lp), "blinds its inner image");
}

#[test]
fn rejects_a_modulus_without_a_projection_plan() {
    let fixture = Fixture::new(1);
    let profile = SisModulusProfileId::Q128Offset275;
    let rekey = |key: SisL2TableKey| SisL2TableKey {
        modulus_profile: profile,
        ..key
    };
    let mut lp = fixture.lp.clone();
    let InnerCommitSecurityRoute::L2 {
        table_key,
        response_l2_sq_cap,
        norm_proof_shape,
    } = lp.inner().matrix.security_route()
    else {
        panic!("L2 A")
    };
    let SisKey::L2(outer_key) = lp.outer().matrix.security_key() else {
        panic!("L2 B")
    };
    let SisKey::L2(open_key) = lp.open().matrix.security_key() else {
        panic!("L2 D")
    };
    let inner_width = lp.inner().matrix.input_width();
    let outer_width = lp.outer().matrix.input_width();
    lp.own_group_mut().profile.inner.matrix = InnerCommitMatrixParams::try_new_l2_with_min_rank(
        rekey(table_key),
        inner_width,
        response_l2_sq_cap,
        norm_proof_shape,
    )
    .unwrap();
    lp.own_group_mut().profile.outer.matrix =
        OuterCommitMatrixParams::try_new_l2_with_min_rank(rekey(outer_key), outer_width).unwrap();
    lp.open_matrix = OpenCommitMatrixParams::try_new_l2_with_min_rank(
        rekey(open_key),
        lp.open_matrix.input_width(),
    )
    .unwrap();
    lp.projected_l2 = Some(fixture.stored());
    assert_rejects(fixture.derive_level(&lp), "no projection plan");
}

#[test]
fn rejects_a_plane_piece_off_the_plane_stride_in_witness_addresses() {
    let fixture = digit_norm_fixture(0);
    let stored = digit_norms(&fixture);
    let planes = ResponsePlanes::new(GadgetDigits::new(3, 2), RING).unwrap();
    check_plane_layout(&stored, planes, 2 * RING).unwrap();
    let error = check_plane_layout(&stored, planes, RING).unwrap_err();
    assert!(
        matches!(&error, AkitaError::InvalidSetup(message) if message.contains("off the plane stride")),
        "{error:?}"
    );
}

/// [`digit_norms`] with its top plane split in two pieces, each at the
/// whole plane's cap.
fn split_top_plane(fixture: &Fixture) -> ProjectedL2Params {
    let half = fixture.response_len / 2;
    let mut stored = digit_norms(fixture);
    stored.pieces[3].end = half;
    stored.pieces.push(ProjectedPiece {
        start: half,
        ..piece(
            ProjectedCells::ResponsePlane { plane: 1 },
            fixture.response_len,
            0,
            TOP_PLANE_CAP,
        )
    });
    stored
}

#[test]
fn every_piece_of_a_split_top_plane_caps_at_the_whole_plane() {
    let fixture = digit_norm_fixture(0);
    let mut stored = split_top_plane(&fixture);
    let shape = fixture.derive(stored.clone()).unwrap();
    assert_eq!(shape.projected_l2().unwrap().cap_z2(), DIGIT_NORMS_CAP_Z2);

    // `⌈((√2^30 + √256·4)/8)²⌉`, the envelope of the piece's own cells, is
    // not its cap.
    stored.pieces[4].cap = 16_842_816;
    assert_rejects(fixture.derive(stored), "not its envelope");
}

#[test]
fn the_response_norm_check_holds_square_sums_to_cap_z2() {
    // Two direct-route pieces, each at its cap `Z_acc`, together exceed it.
    let direct = Fixture::new(1);
    let half = direct.response_len / 2;
    let mut stored = direct.stored();
    stored.parts.push(PART);
    stored.pieces[0].end = half;
    stored.pieces.push(ProjectedPiece {
        start: half,
        ..piece(
            ProjectedCells::Response,
            direct.response_len,
            1,
            RESPONSE_CAP,
        )
    });
    let shape = direct.derive(stored).unwrap();
    let shape = shape.projected_l2().unwrap();
    let mut sums = vec![0, 16, 16, RESPONSE_CAP];
    shape.check_response_norm(&sums, None).unwrap();
    sums[0] = 1;
    assert!(matches!(
        shape.check_response_norm(&sums, None),
        Err(AkitaError::InvalidProof)
    ));

    let planes = digit_norm_fixture(0);
    let shape = planes.derive(digit_norms(&planes)).unwrap();
    let shape = shape.projected_l2().unwrap();
    let mut sums = shape
        .square_sets()
        .iter()
        .map(|set| set.cap())
        .collect::<Vec<_>>();
    // At the caps, `(Σ_k B^k·⌈√S_k⌉)²` is `cap_Z2` itself.
    shape.check_response_norm(&sums, None).unwrap();
    let top = shape
        .square_sets()
        .iter()
        .position(|set| set.cells() == ProjectedCells::ResponsePlane { plane: 1 })
        .unwrap();
    // `4,108² + 1` is the least top-plane sum whose root rounds above the
    // top cap's.
    for top_sum in [4_108 * 4_108 + 1, u128::MAX] {
        sums[top] = top_sum;
        assert!(matches!(
            shape.check_response_norm(&sums, None),
            Err(AkitaError::InvalidProof)
        ));
    }
}

/// `⌈((√2^30 + √512·292)/512)²⌉`, of `5,914.33…`: the top plane's cap at
/// four fold digits of radix 8, where `M = 512` and `H_low = 292`.
const FOUR_DIGIT_TOP_PLANE_CAP: u128 = 5_915;

/// Square sums of `z`'s cells on each square set of `shape`: the whole
/// response, or its planes in balanced digits of radix 8 below the top one
/// and the carry in the top digit. Every other set is empty.
fn response_square_sums(shape: &ProjectedL2Shape, planes: usize, z: &[i64]) -> Vec<u128> {
    let mut plane_sums = vec![0u128; planes];
    for &c in z {
        let mut rest = c;
        for (plane, sum) in plane_sums.iter_mut().enumerate() {
            let digit = if plane + 1 == planes {
                rest
            } else {
                (rest + 4).rem_euclid(8) - 4
            };
            *sum += (digit * digit) as u128;
            rest = (rest - digit) / 8;
        }
    }
    shape
        .square_sets()
        .iter()
        .map(|set| match set.cells() {
            ProjectedCells::Response => z.iter().map(|c| (c * c) as u128).sum(),
            ProjectedCells::ResponsePlane { plane } => plane_sums[plane as usize],
            ProjectedCells::Opening | ProjectedCells::InnerImage => 0,
        })
        .collect()
}

/// Acceptance at `‖z‖² ≤ Z_acc` implies the verifier's response checks at
/// one, two and four fold digits: responses with `‖z‖² = Z_acc` exactly
/// keep every response square set within its cap and pass the
/// response-norm check. At one digit the response is one square set; at two
/// and four the worst cases put every low digit at `−4`, the lower planes'
/// cap exactly, and carry the rest into the top plane.
#[test]
fn an_accepted_response_passes_the_response_norm_check() {
    let direct = Fixture::new(1);
    let mut lp = direct.lp.clone();
    lp.projected_l2 = Some(direct.stored());
    let planes = digit_norm_fixture(0);
    let mut planes_lp = planes.lp.clone();
    planes_lp.projected_l2 = Some(digit_norms(&planes));
    let four = Fixture::with_form(4, 4, |fixture| fixture.stored_planes(false));
    let worst_two = [vec![1_364; 302], vec![1_412; 209], vec![9_756]].concat();
    let worst_four = [vec![1_244; 449], vec![1_756; 61], vec![-9_508, -10_020]].concat();
    let levels = [
        (&direct, &lp, 1, vec![vec![-(1 << 14); 4]]),
        (&planes, &planes_lp, 2, vec![worst_two]),
        (&four, &four.lp, 4, vec![worst_four]),
    ];
    for (fixture, lp, digits, worst) in levels {
        assert_eq!(
            lp.fold_acceptance(&lp.groups()[0]),
            FoldAcceptance {
                digit_range: None,
                response_l2_sq_cap: Some(RESPONSE_CAP),
            }
        );
        let shape = fixture.derive_level(lp).unwrap();
        let shape = shape.projected_l2().unwrap();
        let coefficients = fixture.response_len / digits;
        if digits == 4 {
            assert_eq!(coefficients, 512);
            let top = shape
                .square_sets()
                .iter()
                .find(|set| set.cells() == ProjectedCells::ResponsePlane { plane: 3 })
                .unwrap();
            assert_eq!(top.cap(), FOUR_DIGIT_TOP_PLANE_CAP);
        }
        let responses = [vec![1 << 15], vec![2_048; 256]].into_iter().chain(
            worst
                .iter()
                .flat_map(|z| [z.clone(), z.iter().map(|c| -c).collect()]),
        );
        for mut z in responses {
            assert!(z.len() <= coefficients);
            z.resize(coefficients, 0);
            assert_eq!(
                z.iter().map(|c| (c * c) as u128).sum::<u128>(),
                RESPONSE_CAP
            );
            let sums = response_square_sums(shape, digits, &z);
            for (set, &sum) in shape.square_sets().iter().zip(&sums) {
                assert!(
                    sum <= set.cap(),
                    "{:?}: {sum} above {}",
                    set.cells(),
                    set.cap()
                );
            }
            shape.check_response_norm(&sums, None).unwrap();
        }
    }
}

#[test]
fn the_response_digits_take_their_own_radix() {
    // At two fold digits of radix 4 beside opening digits of radix 8,
    // computed independently: a lower plane of 512 cells caps at `512·2²`;
    // at `M = 4` and `H_low = 2` the top plane caps at
    // `⌈((√2^30 + √512·2)/4)²⌉`, of `67,294,355.80…`; and
    // `cap_Z2 = (⌈√2,048⌉ + 4·⌈√67,294,356⌉)² = (46 + 4·8,204)²`.
    const CAP_Z2: u128 = 32_862 * 32_862;
    let fixture = Fixture::new(2).with_a_cap(CAP_Z2);
    let mut stored = digit_norms(&fixture);
    stored.response_log_basis = 2;
    stored.pieces[0].cap = 2_048;
    stored.pieces[3].cap = 67_294_356;
    let shape = fixture.derive(stored.clone()).unwrap();
    let shape = shape.projected_l2().unwrap();
    assert_eq!(shape.cap_z2(), CAP_Z2);

    // The response-norm check weights the top plane by 4: at the caps it
    // reaches `cap_Z2` exactly, where weights of the opening radix 8 would
    // give `46 + 8·8,204 = 65,678 > 32,862`. `8,204² + 1` is the least
    // top-plane sum whose root rounds above the top cap's.
    let mut sums = shape
        .square_sets()
        .iter()
        .map(|set| set.cap())
        .collect::<Vec<_>>();
    shape.check_response_norm(&sums, None).unwrap();
    let top = shape
        .square_sets()
        .iter()
        .position(|set| set.cells() == ProjectedCells::ResponsePlane { plane: 1 })
        .unwrap();
    sums[top] = 8_204 * 8_204 + 1;
    assert!(matches!(
        shape.check_response_norm(&sums, None),
        Err(AkitaError::InvalidProof)
    ));

    // The opening digits' radix prices the planes differently.
    stored.response_log_basis = 3;
    assert_rejects(fixture.derive(stored), "not its envelope");
}

#[test]
fn the_response_cap_refuses_a_digit_norm_radix_below_2() {
    let fixture = digit_norm_fixture(0);
    let mut lp = fixture.lp.clone();
    let mut stored = digit_norms(&fixture);
    stored.response_log_basis = 0;
    lp.projected_l2 = Some(stored);
    assert!(matches!(
        lp.projected_response_cap(),
        Err(AkitaError::InvalidSetup(message)) if message.contains("radix is below 2")
    ));
}

#[test]
fn a_split_top_plane_is_held_to_cap_z2_by_the_response_norm_alone() {
    let fixture = digit_norm_fixture(0);
    let shape = fixture.derive(split_top_plane(&fixture)).unwrap();
    let shape = shape.projected_l2().unwrap();
    let mut sums = shape
        .square_sets()
        .iter()
        .map(|set| set.cap())
        .collect::<Vec<_>>();
    let top = shape
        .square_sets()
        .iter()
        .enumerate()
        .filter(|(_, set)| set.cells() == ProjectedCells::ResponsePlane { plane: 1 })
        .map(|(index, _)| index)
        .collect::<Vec<_>>();
    assert_eq!(top.len(), 2);
    // Each half at the plane's cap passes its own cap, but
    // `⌈√33,740,052⌉ = 5,809` and `91 + 8·5,809 = 46,563` exceed
    // `√cap_Z2 = 32,955`.
    assert!(matches!(
        shape.check_response_norm(&sums, None),
        Err(AkitaError::InvalidProof)
    ));
    sums[top[1]] = 0;
    shape.check_response_norm(&sums, None).unwrap();
}

#[test]
fn rejects_a_cap_whose_multiple_reaches_2_127() {
    let fixture = Fixture::new(1);
    let mut stored = fixture.stored();
    stored.pieces[1].cap = u128::MAX / fixture.response_len as u128;
    assert_rejects(fixture.derive(stored), "reaches 2^127");
}

#[test]
fn plane_cells_are_the_layouts_fold_digit_planes() {
    use akita_algebra::poly::multilinear_eval;
    use jolt_field::{Prime128Offset6A23801F, Ring};
    type F = Prime128Offset6A23801F;

    let fixture = digit_norm_fixture(0);
    let mut lp = fixture.lp.clone();
    lp.projected_l2 = Some(digit_norms(&fixture));
    let shape = fixture.derive_level(&lp).unwrap();
    let shape = shape.projected_l2().unwrap();
    let relation = crate::RelationWitnessGeometry::for_level(&lp, &fixture.opening, 1).unwrap();
    let field_bits = lp.inner().matrix.sis_modulus_profile().field_bits();
    let layout = crate::WitnessLayout::new(
        &lp,
        &fixture.opening,
        &relation,
        1,
        crate::RelationQuotientPlan::for_field_bits(&lp, field_bits).unwrap(),
    )
    .unwrap();
    let [unit] = layout.units() else {
        panic!("one witness unit")
    };
    let (planes, width) = (lp.num_digits_fold(), lp.d_a());
    let ring_elements = fixture.response_len / (planes * width);
    let mut fold_digit = vec![None; 1 << shape.domain_vars()];
    for element in 0..ring_elements {
        for digit in 0..planes {
            for coefficient in 0..width {
                let address = unit
                    .z_coefficient_index(
                        width,
                        ring_elements,
                        1,
                        planes,
                        element,
                        0,
                        digit,
                        coefficient,
                    )
                    .unwrap();
                fold_digit[address] = Some(digit);
            }
        }
    }
    let point = (0..shape.domain_vars())
        .map(|i| F::from_u64(0x9e37_79b9 + 7 * i as u64))
        .collect::<Vec<_>>();
    let mut checked = 0;
    for (cells, set) in shape.square_set_cells().zip(shape.square_sets()) {
        let ProjectedCells::ResponsePlane { plane } = set.cells() else {
            continue;
        };
        let table = (0..fold_digit.len())
            .map(|address| {
                F::from_bool(
                    set.span().contains(&address) && fold_digit[address] == Some(plane as usize),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(
            cells.indicator_at(&point).unwrap(),
            multilinear_eval(&table, &point).unwrap()
        );
        checked += 1;
    }
    assert_eq!(checked, planes);
}

// At two fold digits of radix 8 over 512-cell planes and `Z_acc = 2^30`,
// computed independently: the shifted lower plane caps at
// `⌈512·66/12⌉ = 2,816`, the top plane at `⌈((√2^30 + √2,816)/8)² + 128⌉ =
// 16,831,728` (its root rounded up), and `T_max = 4 + 8·⌊(⌈√2,097,152⌉ + 8)/8
// + 1/2⌋ = 1,460`.
const SHIFTED_LOW_CAP: u128 = 2_816;
const SHIFTED_TOP_CAP: u128 = 16_831_728;
const SHIFT_BOUND: u128 = 1_460;

fn shifted_fixture() -> Fixture {
    Fixture::with_form(4, 2, Fixture::stored_shifted_planes)
}

fn shifted_shape(fixture: &Fixture) -> ProjectedL2Shape {
    fixture
        .derive_level(&fixture.lp)
        .unwrap()
        .projected_l2()
        .unwrap()
        .clone()
}

#[test]
fn a_shifted_level_derives_its_shift_and_message() {
    let fixture = shifted_fixture();
    assert_eq!(fixture.response_len, 1024);
    let shape = shifted_shape(&fixture);
    let caps: Vec<u128> = shape.square_sets().iter().map(|set| set.cap()).collect();
    assert!(
        caps.starts_with(&[SHIFTED_LOW_CAP, SHIFTED_TOP_CAP]),
        "{caps:?}"
    );
    let shift = shape.response_shift().unwrap();
    assert_eq!(shift.bound(), SHIFT_BOUND);
    assert_eq!(shift.plane_cells(), 512);
    assert_eq!(shift.weight_sum(), 9);
    // `⌊√(512·2,816)⌋ = 1,200` and `⌊√(512·16,831,728)⌋ = 92,832`.
    assert_eq!(shift.linear_sum_bounds(), &[1_200, 92_832]);
    assert_eq!(shape.shift_message_bytes(16), 2);

    let mut unshifted = fixture.lp.clone();
    let stored = unshifted.projected_l2.as_mut().unwrap();
    stored.shifts = ProjectedShifts::default();
    let unshifted = fixture.derive_level(&unshifted);
    // The unshifted form keeps the shifted caps, which are not its envelopes.
    assert_rejects(unshifted, "not its envelope");
    assert_eq!(
        shape.stage2_batching_coefficients(),
        shape.square_sets().len() + shape.parts().len() + 2
    );
    let unshifted_bytes: usize = shape
        .parts()
        .iter()
        .map(ProjectedPartShape::packed_image_bytes)
        .chain(
            shape
                .square_sets()
                .iter()
                .map(ProjectedSquareSet::square_sum_bytes),
        )
        .sum();
    // Linear sums of 2 and 3 bytes.
    assert_eq!(shape.message_bytes(), unshifted_bytes + 5);
}

/// A response at `‖z‖² = Z_acc` exactly, shifted by the greedy choice, keeps
/// each plane within its shifted cap and passes the shifted response-norm
/// check; its digits are balanced digits of `z + T`.
#[test]
fn a_greedily_shifted_accepted_response_passes_the_shifted_checks() {
    let fixture = shifted_fixture();
    let shape = shifted_shape(&fixture);
    let digits = GadgetDigits::new(Fixture::RESPONSE_LOG_BASIS, 2);
    // Every cell at `B/2`, whose unshifted low plane is at `N·(B/2)²`, and
    // the worst unshifted responses at two digits.
    let responses = [
        vec![4; 512],
        [vec![1_364; 302], vec![1_412; 209], vec![9_756]].concat(),
        vec![1 << 15],
    ];
    for mut z in responses {
        z.resize(512, 0);
        let norm: u128 = z.iter().map(|&c| (c * c) as u128).sum();
        assert!(norm <= RESPONSE_CAP, "{norm}");
        let shift = choose_response_shift(&z, digits).unwrap();
        let shifted: Vec<i64> = z.iter().map(|&c| c + shift as i64).collect();
        let sums = response_square_sums(&shape, 2, &shifted);
        let mut linear = [0i128; 2];
        for &c in &shifted {
            let low = (c + 4).rem_euclid(8) - 4;
            linear[0] += i128::from(low);
            linear[1] += i128::from((c - low) / 8);
        }
        for (set, &sum) in shape.square_sets().iter().zip(&sums) {
            assert!(
                sum <= set.cap(),
                "{:?}: {sum} above {}",
                set.cells(),
                set.cap()
            );
        }
        shape
            .check_response_norm(
                &sums,
                Some(ShiftedResponseSums {
                    shift,
                    linear_sums: &linear,
                }),
            )
            .unwrap();
    }
}

#[test]
fn the_shifted_response_norm_check_rejects_each_mutation() {
    let shape = shifted_shape(&shifted_fixture());
    let mut sums = vec![0u128; shape.square_sets().len()];
    sums[0] = SHIFTED_LOW_CAP;
    sums[1] = SHIFTED_TOP_CAP;
    let check = |shift: i128, linear: [i128; 2]| {
        shape.check_response_norm(
            &sums,
            Some(ShiftedResponseSums {
                shift,
                linear_sums: &linear,
            }),
        )
    };
    // Planes at their caps with zero mean: `U ≤ Σ_k B^k·⌈√(N·cap_k)⌉`.
    check(0, [0, 0]).unwrap();
    assert!(matches!(
        check(SHIFT_BOUND as i128 + 1, [0, 0]),
        Err(AkitaError::InvalidProof)
    ));
    // `L_0² ≤ N·S_0`: `1,201² > 512·2,816`, past the static bound too.
    assert!(matches!(
        check(0, [1_201, 0]),
        Err(AkitaError::InvalidProof)
    ));
    // `S_0 = 0` admits no nonzero `L_0`, however far below the static bound.
    let empty = vec![0u128; shape.square_sets().len()];
    assert!(matches!(
        shape.check_response_norm(
            &empty,
            Some(ShiftedResponseSums {
                shift: 0,
                linear_sums: &[1, 0],
            }),
        ),
        Err(AkitaError::InvalidProof)
    ));
    // `Δ = −T_max·N` with the planes at their caps.
    assert!(matches!(
        check(-(SHIFT_BOUND as i128), [0, 0]),
        Err(AkitaError::InvalidProof)
    ));
    assert!(matches!(
        shape.check_response_norm(&sums, None),
        Err(AkitaError::InvalidInput(_))
    ));
}

#[test]
fn rejects_a_shift_off_whole_planes_or_on_the_direct_route() {
    let direct = Fixture::new(1);
    let mut stored = direct.stored();
    stored.shifts = ProjectedShifts {
        response: true,
        ..ProjectedShifts::default()
    };
    let error = direct.derive(stored).unwrap_err();
    assert!(
        matches!(&error, AkitaError::InvalidSetup(message) if message.contains("direct route")),
        "{error:?}"
    );

    // The shifted form with its top plane split in two pieces, each at the
    // whole plane's shifted cap.
    let fixture = shifted_fixture();
    let mut split = fixture.lp.projected_l2.clone().unwrap();
    let half = fixture.response_len / 2;
    let top = split.pieces[1];
    assert_eq!(top.cells, ProjectedCells::ResponsePlane { plane: 1 });
    assert_eq!(top.cap, SHIFTED_TOP_CAP);
    split.pieces[1].end = half;
    split.pieces.push(ProjectedPiece { start: half, ..top });
    assert_rejects(fixture.derive(split), "not whole planes");
}

/// A shifted level's plane count is checked against its stored pieces
/// before anything is sized by it, every plane has its one piece, and the
/// planes divide their span.
#[test]
fn a_shifted_level_refuses_a_plane_count_its_pieces_do_not_hold() {
    let fixture = shifted_fixture();
    let mut lp = fixture.lp.clone();
    lp.own_group_mut().opening.num_digits_fold = usize::MAX;
    let error = lp.projected_response_shift_bound().unwrap_err();
    assert!(
        matches!(&error, AkitaError::InvalidSetup(message) if message.contains("not whole planes")),
        "{error:?}"
    );

    let mut lp = fixture.lp.clone();
    let stored = lp.projected_l2.as_mut().unwrap();
    stored
        .pieces
        .retain(|piece| piece.cells != ProjectedCells::ResponsePlane { plane: 0 });
    let error = lp.projected_response_shift_bound().unwrap_err();
    assert!(
        matches!(&error, AkitaError::InvalidSetup(message) if message.contains("not whole planes")),
        "{error:?}"
    );

    let mut lp = fixture.lp.clone();
    for piece in &mut lp.projected_l2.as_mut().unwrap().pieces {
        if matches!(piece.cells, ProjectedCells::ResponsePlane { .. }) {
            piece.end -= 1;
        }
    }
    let error = lp.projected_response_shift_bound().unwrap_err();
    assert!(
        matches!(&error, AkitaError::InvalidSetup(message) if message.contains("do not divide its span")),
        "{error:?}"
    );
}

#[test]
fn a_shifted_form_round_trips_in_text_and_binary() {
    let fixture = shifted_fixture();
    let stored = fixture.lp.projected_l2.clone().unwrap();
    let text = serde_json::to_string(&stored).unwrap();
    assert!(text.ends_with(",\"shifts\":{\"response\":true}}"), "{text}");
    assert_eq!(
        serde_json::from_str::<ProjectedL2Params>(&text).unwrap(),
        stored
    );
    let binary = postcard::to_allocvec(&stored).unwrap();
    assert_eq!(
        postcard::from_bytes::<ProjectedL2Params>(&binary).unwrap(),
        stored
    );
    let mut unshifted = stored.clone();
    unshifted.shifts = ProjectedShifts::default();
    let unshifted_binary = postcard::to_allocvec(&unshifted).unwrap();
    // The form tail's third state, then the unfiltered filter and the flag.
    assert_eq!(binary.len(), unshifted_binary.len() + 2);
    assert_eq!(&binary[unshifted_binary.len() - 1..], &[2, 0, 1]);
    let mut empty_shift = unshifted_binary.clone();
    *empty_shift.last_mut().unwrap() = 2;
    empty_shift.extend([0, 0]);
    assert!(postcard::from_bytes::<ProjectedL2Params>(&empty_shift).is_err());
}

#[test]
fn a_flip_bit_round_trips_in_text_and_binary() {
    let fixture = shifted_fixture();
    let mut stored = fixture.lp.projected_l2.clone().unwrap();
    stored.shifts.compression_flip = true;
    let text = serde_json::to_string(&stored).unwrap();
    assert!(
        text.ends_with(",\"shifts\":{\"response\":true,\"compression_flip\":true}}"),
        "{text}"
    );
    assert_eq!(
        serde_json::from_str::<ProjectedL2Params>(&text).unwrap(),
        stored
    );
    let binary = postcard::to_allocvec(&stored).unwrap();
    assert_eq!(binary.last(), Some(&0b11));
    assert_eq!(
        postcard::from_bytes::<ProjectedL2Params>(&binary).unwrap(),
        stored
    );
    let mut unknown = binary.clone();
    *unknown.last_mut().unwrap() = 0b1_0011;
    assert!(postcard::from_bytes::<ProjectedL2Params>(&unknown).is_err());
}

#[test]
fn a_flip_bit_adds_one_byte_to_the_shift_message_of_a_compressed_level() {
    let fixture = Fixture::new(1);
    let mut stored = fixture.stored();
    let derived = |stored: &ProjectedL2Params| {
        fixture
            .derive(stored.clone())
            .unwrap()
            .projected_l2()
            .unwrap()
            .clone()
    };
    let plain = derived(&stored);
    stored.shifts.compression_flip = true;
    let flipped = derived(&stored);
    assert!(!plain.compression_flip() && flipped.compression_flip());
    assert_eq!(plain.shift_message_bytes(16), 0);
    assert_eq!(flipped.shift_message_bytes(16), 1);

    let mut raw = fixture.lp.clone();
    raw.payload_mode = crate::CommitmentPayloadMode::Raw;
    raw.projected_l2 = Some(stored.clone());
    let error = fixture.derive_level(&raw).unwrap_err();
    assert!(
        matches!(&error, AkitaError::InvalidSetup(message) if message.contains("compression digits")),
        "{error:?}"
    );
    let mut reduced = fixture.lp.clone();
    reduced.ring_relation_mode = crate::RingRelationMode::ReducedEvaluation;
    reduced.projected_l2 = Some(stored);
    let shape = fixture.derive_level(&reduced).unwrap();
    assert!(shape.projected_l2().unwrap().compression_flip());
}

/// A successor that consumes a setup prefix gives the level a Stage 3 setup
/// claim over the whole setup term, of which a shifted response reads the
/// `A` share alone.
#[test]
fn a_shifted_level_refuses_a_successor_with_a_setup_prefix() {
    let (mut successor, _) = sample_multi_group_root_params();
    successor
        .preceding_group_mut_for_test(0)
        .unwrap()
        .setup_natural_len = Some(64);
    assert!(successor.setup_prefix().is_some());
    let derive = |fixture: &Fixture| {
        FoldProofShape::derive(
            &fixture.lp,
            &fixture.opening,
            1,
            projected_l2_relation_geometry(&fixture.lp, &fixture.opening),
            FoldPredecessor::Root,
            Some(&successor),
        )
    };
    let unshifted = Fixture::with_form(4, 2, |fixture| fixture.stored_planes(false));
    derive(&unshifted).unwrap();
    let Err(AkitaError::UnsupportedSchedule(message)) = derive(&shifted_fixture()) else {
        panic!("a shifted level derived a shape before a setup prefix");
    };
    assert!(message.contains("setup contribution"), "{message}");
}

/// Derive `lp` at `fixture`'s geometry after a level whose witness bound is
/// 4, before the successor `next`.
fn derive_after_level(
    fixture: &Fixture,
    lp: &CommittedGroupParams,
    next: Option<&CommittedGroupParams>,
) -> Result<FoldProofShape, AkitaError> {
    FoldProofShape::derive(
        lp,
        &fixture.opening,
        1,
        projected_l2_relation_geometry(&fixture.lp, &fixture.opening),
        FoldPredecessor::Level(crate::WitnessCoeffBound::Closed(4)),
        next,
    )
}

/// The fixture's stored form with its `cells` segments shifted, enveloped as
/// segments of [`Fixture::SEGMENT_MODULUS`].
fn shifted_segments(fixture: &Fixture, cells: &[ProjectedCells]) -> ProjectedL2Params {
    let mut stored = fixture.stored();
    for &cells in cells {
        let digits = match cells {
            ProjectedCells::Opening => fixture.lp.open().digits,
            _ => fixture.lp.outer().digits,
        };
        assert!(stored
            .shift_field_segment(cells, digits, Fixture::SEGMENT_MODULUS)
            .unwrap());
    }
    stored
}

#[test]
fn shifted_field_segments_derive_their_spans_caps_and_cell_bounds() {
    let fixture = Fixture::new(1);
    let mut lp = fixture.lp.clone();
    lp.projected_l2 = Some(shifted_segments(
        &fixture,
        &[ProjectedCells::Opening, ProjectedCells::InnerImage],
    ));
    let shape = derive_after_level(&fixture, &lp, None).unwrap();
    let projected = shape.projected_l2().unwrap();
    let opening = projected.opening_shift().unwrap();
    let inner_image = projected.inner_image_shift().unwrap();
    assert_eq!(opening.span().len(), fixture.opening_len);
    assert_eq!(inner_image.span().len(), fixture.inner_image_len);
    // `1 + 8`, the weights of two radix-8 planes.
    assert_eq!(opening.weight_residue(), 9);
    assert_eq!(inner_image.weight_residue(), 9);
    // `n` scalars of two radix-8 digits: `⌈n·(66/12 + 5²)⌉ = ⌈30.5·n⌉`.
    let envelope = |cells: usize| (cells as u128 / 2 * 61).div_ceil(2);
    let caps: Vec<u128> = projected
        .square_sets()
        .iter()
        .map(|set| set.cap())
        .collect();
    assert_eq!(
        caps[1..],
        [
            envelope(fixture.opening_len),
            envelope(fixture.inner_image_len)
        ]
    );
    // A shifted digit of radix 8 reaches `8/2 + 1`.
    let bounds = lp.projected_cell_bounds(Some(4)).unwrap().unwrap();
    assert_eq!(bounds.pieces[1..], [5, 5]);
    assert!(lp.witness_coeff_abs(Some(4)).unwrap().abs() >= 5);
    assert_eq!(projected.opening_shift_bytes(8), 8);
    assert!(!projected.has_shift_message());
    assert_eq!(projected.shift_message_bytes(8), 0);

    let plain = derive_after_level(&fixture, &fixture.lp_with(fixture.stored()), None).unwrap();
    let plain = plain.projected_l2().unwrap();
    assert!(plain.opening_shift().is_none() && plain.inner_image_shift().is_none());
    assert_eq!(plain.opening_shift_bytes(8), 0);
}

#[test]
fn a_successor_inner_image_shift_adds_one_field_element_to_the_shift_message() {
    let fixture = Fixture::new(1);
    let lp = fixture.lp_with(fixture.stored());
    let successor = fixture.lp_with(shifted_segments(&fixture, &[ProjectedCells::InnerImage]));
    let plain = derive_after_level(&fixture, &lp, Some(&lp)).unwrap();
    let plain = plain.projected_l2().unwrap();
    assert!(!plain.successor_inner_image_shift() && !plain.has_shift_message());
    let carrying = derive_after_level(&fixture, &lp, Some(&successor)).unwrap();
    let carrying = carrying.projected_l2().unwrap();
    assert!(carrying.successor_inner_image_shift() && carrying.has_shift_message());
    assert_eq!(carrying.shift_message_bytes(8), 8);
}

#[test]
fn rejects_field_segment_shifts_against_their_shift_rules() {
    let fixture = Fixture::new(1);
    assert_rejects(
        fixture.derive(shifted_segments(&fixture, &[ProjectedCells::Opening])),
        "the root fold shifts its opening digits",
    );
    assert_rejects(
        fixture.derive(shifted_segments(&fixture, &[ProjectedCells::InnerImage])),
        "the root fold shifts its inner-image digits",
    );

    let mut split = shifted_segments(&fixture, &[ProjectedCells::Opening]);
    let half = fixture.opening_len / 2;
    split.pieces[1].end = half;
    split.pieces.push(ProjectedPiece {
        start: half,
        end: fixture.opening_len,
        ..split.pieces[1]
    });
    assert_rejects(
        derive_after_level(&fixture, &fixture.lp_with(split), None),
        "is not the whole segment",
    );

    let mut digit_range = fixture.lp.clone();
    digit_range.projected_l2 = None;
    let successor = fixture.lp_with(shifted_segments(&fixture, &[ProjectedCells::InnerImage]));
    assert_rejects(
        derive_after_level(&fixture, &digit_range, Some(&successor)),
        "after a digit-range level",
    );
}
