use super::*;
use crate::eor_sites::masked_tests::{MaskedMockChannel, MaskedMockReplay};
use crate::{ProverGrinding, VerifierGrinding};
use akita_params::test_fixtures::{projected_l2_relation_geometry, ProjectedL2Fixture};
use akita_params::{
    ChallengeFieldOrder, FoldPredecessor, FoldProofShape, GrindingPlan, ProjectedCells,
    ProjectedL2Params, ProjectedPiece,
};
use akita_transcript::{new_prover_channel, new_verifier_channel};
use jolt_field::Prime32Offset99;

type F = Prime32Offset99;

fn derive(fixture: &ProjectedL2Fixture, stored: ProjectedL2Params) -> ProjectedL2Shape {
    let mut lp = fixture.lp.clone();
    lp.projected_l2 = Some(stored);
    let geometry = projected_l2_relation_geometry(&lp, &fixture.opening);
    FoldProofShape::derive(
        &lp,
        &fixture.opening,
        1,
        geometry,
        FoldPredecessor::Root,
        None,
    )
    .unwrap()
    .projected_l2()
    .unwrap()
    .clone()
}

fn route_a_shape() -> ProjectedL2Shape {
    let fixture = ProjectedL2Fixture::new(1);
    derive(&fixture, fixture.stored())
}

/// The direct route with the response split between two parts, each piece
/// capped at the acceptance cap.
fn split_response_shape() -> ProjectedL2Shape {
    let fixture = ProjectedL2Fixture::new(1);
    let half = fixture.response_len / 2;
    let mut stored = fixture.stored();
    stored.parts.push(ProjectedL2Fixture::PART);
    stored.pieces[0].end = half;
    stored.pieces.push(ProjectedPiece {
        start: half,
        part: 1,
        ..stored.pieces[0]
    });
    stored.pieces[3].end = fixture.response_len;
    derive(&fixture, stored)
}

/// The digit-norm route at two fold digits with the top plane split in two
/// pieces, each capped at the whole plane's cap.
fn split_top_plane_shape() -> ProjectedL2Shape {
    let fixture = ProjectedL2Fixture::new(2).with_a_cap(CAP_Z2);
    let mut stored = fixture.stored();
    let half = fixture.response_len / 2;
    let plane = |plane, start, end, cap| ProjectedPiece {
        start,
        end,
        part: 0,
        cells: ProjectedCells::ResponsePlane { plane },
        cap,
    };
    stored.pieces[0] = plane(0, 0, fixture.response_len, LOW_PLANE_CAP);
    stored.pieces.push(plane(1, 0, half, TOP_PLANE_CAP));
    stored
        .pieces
        .push(plane(1, half, fixture.response_len, TOP_PLANE_CAP));
    let shape = derive(&fixture, stored);
    assert_eq!(shape.cap_z2(), CAP_Z2);
    shape
}

// At two fold digits of radix 8, computed independently: each plane has 512
// cells, `M = 8` and `H_low = 4`; a lower plane caps at `512·4²`, the top plane
// at `⌈((√2^30 + √512·4)/8)²⌉`, and `cap_Z2 = (⌈√8,192⌉ + 8·⌈√16,870,026⌉)²`.
const LOW_PLANE_CAP: u128 = 8_192;
const TOP_PLANE_CAP: u128 = 16_870_026;
const CAP_Z2: u128 = 32_955 * 32_955;

/// Where the square sums start in an encoded message.
fn square_sums_offset(shape: &ProjectedL2Shape) -> usize {
    shape
        .parts()
        .iter()
        .map(|part| part.packed_image_bytes())
        .sum()
}

fn message(shape: &ProjectedL2Shape) -> ProjectedL2Message {
    ProjectedL2Message {
        images: shape
            .parts()
            .iter()
            .map(|part| {
                ProjectionImage::new((0..part.outputs() as i64).map(|i| i % 3 - 1).collect())
            })
            .collect(),
        square_sums: shape.square_sets().iter().map(|set| set.cap()).collect(),
    }
}

fn plan() -> GrindingPlan {
    GrindingPlan::new(
        Vec::new(),
        ChallengeFieldOrder::from_full_capacity(128).unwrap(),
    )
    .unwrap()
}

#[test]
fn message_round_trips_at_the_shape_length() {
    let shape = route_a_shape();
    let sent = message(&shape);
    assert_eq!(sent.encode(&shape).unwrap().len(), shape.message_bytes());
    let plan = plan();
    let mut state = new_prover_channel(b"projected-l2");
    let mut prover = ProverGrinding::new(&mut state, &plan);
    assert_eq!(
        projected_l2_message::<F, _>(&mut prover, 3, &shape, Some(&sent)).unwrap(),
        sent
    );
    prover.finish().unwrap();
    let proof = state.narg_string().to_vec();

    let mut state = new_verifier_channel(b"projected-l2", &proof);
    let mut verifier = VerifierGrinding::new(&mut state, &plan);
    assert_eq!(
        projected_l2_message::<F, _>(&mut verifier, 3, &shape, None).unwrap(),
        sent
    );
    verifier.finish().unwrap().check_eof(state).unwrap();
}

#[test]
fn a_square_sum_above_its_cap_is_rejected() {
    let shape = route_a_shape();
    let mut sent = message(&shape);
    let mut bytes = sent.encode(&shape).unwrap();
    let width = shape.square_sets().last().unwrap().square_sum_bytes();
    let len = bytes.len();
    bytes[len - width..].fill(u8::MAX);
    assert!(matches!(
        ProjectedL2Message::decode(&shape, &bytes),
        Err(AkitaError::InvalidProof)
    ));
    *sent.square_sums.last_mut().unwrap() += 1;
    assert!(matches!(
        sent.encode(&shape),
        Err(AkitaError::InvalidInput(_))
    ));
}

#[test]
fn a_masked_channel_is_refused_before_any_transcript_activity() {
    let shape = route_a_shape();
    let mut replay = MaskedMockReplay {
        channel: MaskedMockChannel { touched: false },
        grinding_touched: false,
    };
    assert!(matches!(
        projected_l2_message::<F, _>(&mut replay, 3, &shape, None),
        Err(AkitaError::InvalidInput(message)) if message.contains("clear channel")
    ));
    assert!(!replay.channel.touched);
    assert!(!replay.grinding_touched);
}

/// Accept `sent` with the square sum of set `set` at zero, then reject it at
/// `sum`, which fits the set's own cap: the encoder with
/// [`AkitaError::InvalidInput`], the decoder with [`AkitaError::InvalidProof`].
fn assert_only_the_response_norm_rejects(shape: &ProjectedL2Shape, set: usize, sum: u128) {
    let mut sent = message(shape);
    sent.square_sums[set] = 0;
    let mut bytes = sent.encode(shape).unwrap();
    assert_eq!(ProjectedL2Message::decode(shape, &bytes).unwrap(), sent);
    assert!(sum <= shape.square_sets()[set].cap());
    let offset = square_sums_offset(shape)
        + shape.square_sets()[..set]
            .iter()
            .map(|set| set.square_sum_bytes())
            .sum::<usize>();
    let width = shape.square_sets()[set].square_sum_bytes();
    bytes[offset..offset + width].copy_from_slice(&sum.to_le_bytes()[..width]);
    assert!(matches!(
        ProjectedL2Message::decode(shape, &bytes),
        Err(AkitaError::InvalidProof)
    ));
    sent.square_sums[set] = sum;
    assert!(matches!(
        sent.encode(shape),
        Err(AkitaError::InvalidInput(message)) if message.contains("cap_Z2")
    ));
}

#[test]
fn response_square_sums_that_each_fit_but_exceed_cap_z2_together_are_rejected() {
    // The direct route's response pieces are the first and last square sets.
    assert_only_the_response_norm_rejects(&split_response_shape(), 0, 1);

    // Both halves of a split top plane at the plane's cap give
    // `⌈√33,740,052⌉ = 5,809` and `91 + 8·5,809 = 46,563 > √cap_Z2 = 32,955`.
    let shape = split_top_plane_shape();
    let top = shape
        .square_sets()
        .iter()
        .position(|set| set.cells() == ProjectedCells::ResponsePlane { plane: 1 })
        .unwrap();
    assert_only_the_response_norm_rejects(&shape, top, TOP_PLANE_CAP);
}
