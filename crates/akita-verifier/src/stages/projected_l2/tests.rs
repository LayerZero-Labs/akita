use super::*;
use akita_params::test_fixtures::{projected_l2_relation_geometry, ProjectedL2Fixture};
use akita_params::{
    ChallengeFieldOrder, FoldPredecessor, FoldProofShape, GrindingPlan, GrindingRun,
    ProjectedCells, ProjectedPiece,
};
use akita_projection::ProjectionImage;
use akita_transcript::{new_prover_channel, new_verifier_channel};
use akita_types::{GrindingReplay, ProverGrinding, VerifierGrinding};
use jolt_field::Prime128Offset6A23801F as F;

const LEVEL: u32 = 2;
const RESPONSE_CAP: u128 = ProjectedL2Fixture::RESPONSE_CAP;

/// A direct-route level whose response is split between two parts, so that
/// each response set's cap is `cap_Z2` itself and only the response-norm
/// check bounds their total.
fn split_response_shape() -> ProjectedL2Shape {
    let fixture = ProjectedL2Fixture::new(1);
    let half = fixture.response_len / 2;
    let mut stored = fixture.stored();
    stored.pieces[0].end = half;
    stored.pieces.push(ProjectedPiece {
        start: half,
        part: 1,
        ..stored.pieces[0]
    });
    stored.pieces[3].end = fixture.response_len;
    stored.parts.push(ProjectedL2Fixture::PART);
    let mut lp = fixture.lp.clone();
    lp.projected_l2 = Some(stored);
    let geometry = projected_l2_relation_geometry(&lp, &fixture.opening);
    let shape = FoldProofShape::derive(
        &lp,
        &fixture.opening,
        1,
        geometry,
        FoldPredecessor::Root,
        None,
    )
    .unwrap();
    let shape = shape.projected_l2().unwrap().clone();
    assert_eq!(shape.cap_z2(), RESPONSE_CAP);
    shape
}

/// A message within every cap: each response half at `cap_Z2 / 2`.
fn message(shape: &ProjectedL2Shape, coordinate: i64) -> ProjectedL2Message {
    ProjectedL2Message {
        images: shape
            .parts()
            .iter()
            .map(|part| ProjectionImage::new(vec![coordinate; part.outputs()]))
            .collect(),
        square_sums: shape
            .square_sets()
            .iter()
            .map(|set| match set.cells() {
                ProjectedCells::Response => RESPONSE_CAP / 2,
                _ => set.cap(),
            })
            .collect(),
    }
}

fn plan(shape: &ProjectedL2Shape) -> GrindingPlan {
    let order = ChallengeFieldOrder::from_full_capacity(128).unwrap();
    let batch = |site, coefficients: usize| {
        GrindingRun::proof_of_work(site, coefficients as u64, order).unwrap()
    };
    GrindingPlan::new(
        vec![
            GrindingRun::projection_seeds(LEVEL, shape.parts().len()).unwrap(),
            batch(
                GrindingSite::ProjectionLambda { level: LEVEL },
                shape.image_challenges(),
            ),
            batch(
                GrindingSite::Stage2Batch { level: LEVEL },
                shape.stage2_batching_coefficients(),
            ),
        ],
        order,
    )
    .unwrap()
}

/// The prover's draws around its message.
struct Draws {
    seeds: Vec<[u8; 32]>,
    lambda: Vec<F>,
    batching: Vec<F>,
}

/// The prover's side: its draws and proof bytes.
fn prove(shape: &ProjectedL2Shape, sent: &ProjectedL2Message) -> (Draws, Vec<u8>) {
    let plan = plan(shape);
    let mut state = new_prover_channel(b"projected-l2-front");
    let mut prover = ProverGrinding::new(&mut state, &plan);
    let seeds = prover.projection_seeds(LEVEL, shape.parts().len()).unwrap();
    projected_l2_message::<F, _>(&mut prover, LEVEL, shape, Some(sent)).unwrap();
    let lambda = prover
        .grinded_ext_challenges::<F>(
            GrindingSite::ProjectionLambda { level: LEVEL },
            shape.image_challenges(),
        )
        .unwrap();
    let batching = prover
        .grinded_ext_challenges::<F>(
            GrindingSite::Stage2Batch { level: LEVEL },
            shape.stage2_batching_coefficients(),
        )
        .unwrap();
    prover.finish().unwrap();
    let draws = Draws {
        seeds,
        lambda,
        batching,
    };
    (draws, state.narg_string().to_vec())
}

fn receive(shape: &ProjectedL2Shape, proof: &[u8]) -> Result<ProjectedL2Terms<F>, AkitaError> {
    let plan = plan(shape);
    let mut state = new_verifier_channel(b"projected-l2-front", proof);
    let mut verifier = VerifierGrinding::new(&mut state, &plan);
    let terms = ProjectedL2Front::receive::<F, _>(&mut verifier, LEVEL, shape)?
        .terms::<F, _>(&mut verifier, LEVEL)?;
    verifier.finish()?.check_eof(state)?;
    Ok(terms)
}

/// `proof` with its message, the first bytes of the front end, replaced.
fn with_message(proof: &[u8], message: &[u8]) -> Vec<u8> {
    let mut proof = proof.to_vec();
    proof[..message.len()].copy_from_slice(message);
    proof
}

/// The verifier forms its terms from the prover's draws, and only the draws
/// after the message depend on it: the seeds precede the message, and `λ` and
/// the Stage 2 coefficients follow it.
#[test]
fn seeds_precede_the_message_and_lambda_and_the_coefficients_follow_it() {
    let shape = split_response_shape();
    let sent = message(&shape, 1);
    let (draws, proof) = prove(&shape, &sent);
    assert_eq!(
        receive(&shape, &proof).unwrap(),
        ProjectedL2Terms::new(&shape, &draws.seeds, &sent, &draws.lambda, &draws.batching).unwrap()
    );

    let (other, _) = prove(&shape, &message(&shape, -1));
    assert_eq!(other.seeds, draws.seeds);
    assert_ne!(other.lambda, draws.lambda);
    assert_ne!(other.batching, draws.batching);
}

#[test]
fn an_image_outside_its_plan_is_rejected() {
    let shape = split_response_shape();
    let (_, proof) = prove(&shape, &message(&shape, 0));
    let image_bytes = shape.parts()[0].packed_image_bytes();
    let proof = with_message(&proof, &vec![u8::MAX; image_bytes]);
    assert!(matches!(
        receive(&shape, &proof),
        Err(AkitaError::InvalidProof)
    ));
}

#[test]
fn response_sets_within_their_caps_above_cap_z2_are_rejected() {
    let shape = split_response_shape();
    let (_, proof) = prove(&shape, &message(&shape, 0));
    let mut over = message(&shape, 0);
    for (sum, set) in over.square_sums.iter_mut().zip(shape.square_sets()) {
        if set.cells() == ProjectedCells::Response {
            *sum = set.cap();
        }
    }
    let proof = with_message(&proof, &over.encode(&shape).unwrap());
    assert!(matches!(
        receive(&shape, &proof),
        Err(AkitaError::InvalidProof)
    ));
}
