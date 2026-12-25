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

/// Route (b) at two fold digits: one square set per plane.
fn digit_norms(fixture: &Fixture, top_cap: u128) -> ProjectedL2Params {
    let mut stored = fixture.stored();
    let low_cap = (fixture.response_len as u128 / 2) * DIGIT_SQ;
    stored.pieces[0] = piece(
        ProjectedCells::ResponsePlane { plane: 0 },
        fixture.response_len,
        0,
        low_cap,
    );
    stored.pieces.push(piece(
        ProjectedCells::ResponsePlane { plane: 1 },
        fixture.response_len,
        0,
        top_cap,
    ));
    stored
}

/// Route (b)'s `cap_Z2 = (⌈√cap_0⌉ + 8·⌈√cap_1⌉)²` at the caps of
/// [`digit_norms`] with `top_cap = 2^20`.
fn digit_norms_cap(fixture: &Fixture) -> u128 {
    let low = (fixture.response_len as u128 / 2) * DIGIT_SQ;
    let low_root = (1u128..).find(|root| root * root >= low).unwrap();
    (low_root + 8 * 1024).pow(2)
}

/// A two-digit level whose A cap is [`digit_norms_cap`] plus `offset`.
fn route_b_fixture(offset: u128) -> Fixture {
    let fixture = Fixture::new(2);
    let cap = digit_norms_cap(&fixture) + offset;
    fixture.with_a_cap(cap)
}

fn assert_rejects(result: Result<FoldProofShape, AkitaError>, check: &str) {
    let error = result.expect_err("the level must be rejected");
    assert!(
        matches!(&error, AkitaError::InvalidSetup(message) if message.contains(&format!("fails {check}:"))),
        "expected {check}, got {error:?}"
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

    let planes = route_b_fixture(0);
    let shape = planes.derive(digit_norms(&planes, 1 << 20)).unwrap();
    let projected = shape.projected_l2().unwrap();
    assert_eq!(projected.square_sets().len(), 4);
    assert_eq!(projected.cap_z2(), digit_norms_cap(&planes));
}

#[test]
fn d1_rejects_a_matrix_off_the_euclidean_route() {
    let fixture = Fixture::new(1);
    let mut lp = fixture.lp.clone();
    lp.own_group_mut().profile.inner.matrix =
        committed_params_with_geometry(RING, 4, 4).inner().matrix;
    lp.projected_l2 = Some(fixture.stored());
    assert_rejects(fixture.derive_level(&lp), "D1");
}

#[test]
fn d2_rejects_a_part_without_lift_budget() {
    let fixture = Fixture::new(1);
    let mut stored = fixture.stored();
    stored.pieces[0].cap = 1 << 117;
    assert_rejects(fixture.derive(stored), "D2");
}

#[test]
fn d3_rejects_a_piece_outside_every_part() {
    let fixture = Fixture::new(1);
    let mut stored = fixture.stored();
    stored.pieces[2].part = 1;
    assert_rejects(fixture.derive(stored), "D3");
}

#[test]
fn a_certified_filter_without_a_certificate_row_is_rejected() {
    // The level's (31, 10) family at ring dimension 64 has no certificate row.
    let fixture = Fixture::new(1);
    let mut stored = fixture.stored();
    stored.challenge_filter = ChallengeFilter::Certified;
    assert_rejects(fixture.derive(stored), "the challenge filter");
}

#[test]
fn d5_rejects_more_than_256_parts() {
    let fixture = Fixture::new(1);
    let mut stored = fixture.stored();
    stored.parts = vec![PART; 257];
    assert_rejects(fixture.derive(stored), "D5");
}

#[test]
fn d7_rejects_a_plane_piece_off_the_plane_stride() {
    let fixture = route_b_fixture(0);
    let mut stored = digit_norms(&fixture, 1 << 20);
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
    assert_rejects(fixture.derive(stored), "D7");
}

#[test]
fn d9_rejects_response_square_sets_off_the_route() {
    // Route (a) has one square set on all of I_Z.
    let fixture = Fixture::new(1);
    let mut stored = fixture.stored();
    let half = fixture.response_len / 2;
    stored.pieces[0].end = half;
    stored.pieces.push(ProjectedPiece {
        start: half,
        ..piece(ProjectedCells::Response, fixture.response_len, 0, 0)
    });
    assert_rejects(fixture.derive(stored), "D9");
    // Route (b) has pieces of planes, not the whole response.
    let fixture = route_b_fixture(0);
    assert_rejects(fixture.derive(fixture.stored()), "D9");
}

#[test]
fn d10_rejects_a_fallback_topology() {
    // At this cap the Q64 search leaves the primary topologies.
    let plan = ProjectionPlan::select_for_modulus(Q64_MODULUS, 16, 1 << 56, 1 << 15, 40).unwrap();
    let error = check_topology(&plan).unwrap_err();
    assert!(matches!(error, AkitaError::InvalidSetup(message) if message.contains("fails D10:")));
}

#[test]
fn d11_rejects_a_masked_opening() {
    let fixture = Fixture::new(1);
    let mut lp = fixture.lp.clone();
    lp.eval_blinding_cols = 1;
    lp.projected_l2 = Some(fixture.stored());
    assert_rejects(fixture.derive_level(&lp), "D11");
}

#[test]
fn d12_rejects_a_small_modulus_group() {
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
    assert_rejects(fixture.derive_level(&lp), "D12");
}

#[test]
fn d13_rejects_a_precommitted_group() {
    let fixture = Fixture::new(1);
    let (mut lp, opening) = sample_multi_group_root_params();
    let geometry = projected_l2_relation_geometry(&lp, &opening);
    lp.projected_l2 = Some(fixture.stored());
    assert_rejects(derive_at(&lp, &opening, geometry), "D13");
}

#[test]
fn d14_rejects_a_response_cap_off_the_route_table() {
    let fixture = route_b_fixture(1);
    assert_rejects(fixture.derive(digit_norms(&fixture, 1 << 20)), "D14");
}

#[test]
fn d14_rejects_an_a_norm_proof_shape_other_than_direct() {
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
    assert_rejects(fixture.derive_level(&lp), "D14");
}

#[test]
fn d15_rejects_square_sets_that_miss_a_cell() {
    let fixture = Fixture::new(1);
    let mut stored = fixture.stored();
    stored.pieces[1].end -= 1;
    assert_rejects(fixture.derive(stored), "D15");
}

#[test]
fn d16_rejects_an_empty_part() {
    let fixture = Fixture::new(1);
    let mut stored = fixture.stored();
    stored.parts.push(PART);
    assert_rejects(fixture.derive(stored), "D16");
}

#[test]
fn d17_rejects_an_outer_key_off_its_cap() {
    let fixture = Fixture::new(1);
    let mut lp = fixture.lp.clone();
    let width = lp.outer().matrix.input_width();
    lp.own_group_mut().profile.outer.matrix = OuterCommitMatrixParams::try_new_l2_with_min_rank(
        Fixture::l2_key(8 * DIGIT_SQ * fixture.inner_image_len as u128),
        width,
    )
    .unwrap();
    lp.projected_l2 = Some(fixture.stored());
    assert_rejects(fixture.derive_level(&lp), "D17");
}

#[test]
fn d18_rejects_a_cap_whose_multiple_reaches_2_127() {
    let fixture = Fixture::new(1);
    let mut stored = fixture.stored();
    stored.pieces[0].cap = u128::MAX / fixture.response_len as u128;
    assert_rejects(fixture.derive(stored), "D18");
}
