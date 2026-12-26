use super::*;
use crate::eor_sites::masked_tests::{MaskedMockChannel, MaskedMockReplay};
use crate::{ProverGrinding, VerifierGrinding};
use akita_params::test_fixtures::{projected_l2_relation_geometry, ProjectedL2Fixture};
use akita_params::{
    ChallengeFieldOrder, FoldPredecessor, FoldProofShape, GrindingPlan, ProjectedPiece,
};
use akita_transcript::{new_prover_channel, new_verifier_channel};
use jolt_field::Prime32Offset99;

type F = Prime32Offset99;

fn route_a_shape() -> ProjectedL2Shape {
    let fixture = ProjectedL2Fixture::new(1);
    let mut lp = fixture.lp.clone();
    lp.projected_l2 = Some(fixture.stored());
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

#[test]
fn response_square_sums_that_each_fit_but_exceed_cap_z2_together_are_rejected() {
    let shape = split_response_shape();
    let mut sent = message(&shape);
    // The response pieces are the first and last square sets.
    sent.square_sums[0] = 0;
    let bytes = sent.encode(&shape).unwrap();
    assert_eq!(ProjectedL2Message::decode(&shape, &bytes).unwrap(), sent);
    sent.square_sums[0] = 1;
    let bytes = sent.encode(&shape).unwrap();
    assert!(matches!(
        ProjectedL2Message::decode(&shape, &bytes),
        Err(AkitaError::InvalidProof)
    ));
}
