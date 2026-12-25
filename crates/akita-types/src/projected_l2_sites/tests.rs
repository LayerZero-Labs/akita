use super::*;
use crate::{ProverGrinding, VerifierGrinding};
use akita_params::test_fixtures::{projected_l2_relation_geometry, ProjectedL2Fixture};
use akita_params::{ChallengeFieldOrder, FoldProofShape, GrindingPlan};
use akita_transcript::{new_prover_channel, new_verifier_channel};
use jolt_field::Prime32Offset99;

type F = Prime32Offset99;

fn route_a_shape() -> ProjectedL2Shape {
    let fixture = ProjectedL2Fixture::new(1);
    let mut lp = fixture.lp.clone();
    lp.projected_l2 = Some(fixture.stored());
    let geometry = projected_l2_relation_geometry(&lp, &fixture.opening);
    FoldProofShape::derive(&lp, &fixture.opening, 1, geometry, None, None)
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
    let mut bytes = sent.encode(&shape).unwrap();
    assert_eq!(bytes.len(), shape.message_bytes());
    let plan = plan();
    let mut state = new_prover_channel(b"projected-l2");
    let mut prover = ProverGrinding::new(&mut state, &plan);
    assert_eq!(
        projected_l2_message::<F, _>(&mut prover, 3, &shape, &mut bytes).unwrap(),
        sent
    );
    prover.finish().unwrap();
    let proof = state.narg_string().to_vec();

    let mut state = new_verifier_channel(b"projected-l2", &proof);
    let mut verifier = VerifierGrinding::new(&mut state, &plan);
    let mut received = vec![0; shape.message_bytes()];
    assert_eq!(
        projected_l2_message::<F, _>(&mut verifier, 3, &shape, &mut received).unwrap(),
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
