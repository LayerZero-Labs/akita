use super::checks::check_topology;
use super::*;
use crate::sis::{InnerCommitMatrixParams, OuterCommitMatrixParams};
use crate::test_fixtures::{
    committed_params_with_geometry, projected_l2_relation_geometry, sample_multi_group_root_params,
    ProjectedL2Fixture,
};
use crate::{
    CommittedGroupParams, FoldProofShape, InnerCommitSecurityRoute, OpeningClaimsLayout,
    PhysicalL2NormProofShape,
};
use akita_challenges::{FoldChallengeDistribution, D64_SELECTIVE_L2_CHALLENGE_CONFIG};
use akita_error::AkitaError;
use akita_projection::{ProjectionPlan, Q64_MODULUS};

const RING: usize = ProjectedL2Fixture::RING;
const RESPONSE_CAP: u128 = ProjectedL2Fixture::RESPONSE_CAP;
const DIGIT_SQ: u128 = ProjectedL2Fixture::DIGIT_SQ;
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
    fn with_a_cap(mut self, cap: u128) -> Self {
        let InnerCommitSecurityRoute::L2 {
            table_key,
            norm_proof_shape,
            ..
        } = self.lp.inner().matrix.security_route()
        else {
            panic!("L2 A")
        };
        let width = self.lp.inner().matrix.input_width();
        self.lp.own_group_mut().profile.inner.matrix =
            InnerCommitMatrixParams::try_new_l2_with_min_rank(
                table_key,
                width,
                cap,
                norm_proof_shape,
            )
            .unwrap();
        self
    }

    fn derive(&self, stored: ProjectedL2Params) -> Result<FoldProofShape, AkitaError> {
        let mut lp = self.lp.clone();
        lp.projected_l2 = Some(stored);
        self.derive_level(&lp)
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
    FoldProofShape::derive(lp, opening, 1, geometry, None, None)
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

#[test]
fn rejects_a_part_without_lift_budget() {
    let fixture = Fixture::new(1);
    let mut stored = fixture.stored();
    stored.pieces[1].cap = 1 << 117;
    assert_rejects(fixture.derive(stored), "has no lift budget");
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
        matches!(error, AkitaError::InvalidSetup(message) if message.contains("fallback topology"))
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
fn rejects_an_outer_key_off_its_cap() {
    let fixture = Fixture::new(1);
    let mut lp = fixture.lp.clone();
    let width = lp.outer().matrix.input_width();
    lp.own_group_mut().profile.outer.matrix = OuterCommitMatrixParams::try_new_l2_with_min_rank(
        Fixture::l2_key(8 * DIGIT_SQ * fixture.inner_image_len as u128),
        width,
    )
    .unwrap();
    lp.projected_l2 = Some(fixture.stored());
    assert_rejects(fixture.derive_level(&lp), "Outer is priced at");
}

#[test]
fn rejects_a_cap_whose_multiple_reaches_2_127() {
    let fixture = Fixture::new(1);
    let mut stored = fixture.stored();
    stored.pieces[1].cap = u128::MAX / fixture.response_len as u128;
    assert_rejects(fixture.derive(stored), "reaches 2^127");
}
