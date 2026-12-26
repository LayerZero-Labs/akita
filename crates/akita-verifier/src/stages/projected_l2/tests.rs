use super::*;
use crate::relation::RingSwitchReplay;
use crate::stages::ring_switch::ring_switch_verifier;
use akita_challenges::{Challenges, SparseChallenge};
use akita_params::test_fixtures::{projected_l2_relation_geometry, ProjectedL2Fixture};
use akita_params::{
    ChallengeFieldOrder, CommitmentPayloadMode, CommittedGroupParams, FlatMatrix, FoldPredecessor,
    FoldProofShape, GrindingPlan, GrindingRun, ProjectedCells, ProjectedPiece,
    RelationWitnessGeometry, RingOpeningPoint,
};
use akita_projection::ProjectionImage;
use akita_transcript::{new_prover_channel, new_verifier_channel};
use akita_types::{
    relation_rhs_coeff_len, AkitaExpandedSetup, AkitaSetupDescriptor, GrindingReplay,
    ProverGrinding, RelationRangeImagePlan, RingMultiplierOpeningPoint, RingRelationGroupOpening,
    RingRelationInstance, RingVec, VerifierGrinding,
};
use jolt_field::{Prime128Offset6A23801F as F, Ring, Zero};

const LEVEL: u32 = 2;
const RESPONSE_CAP: u128 = ProjectedL2Fixture::RESPONSE_CAP;

/// A direct-route level whose response is split between two parts.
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

/// The fixture's one-part level under a payload mode, with the relation
/// instance and setup its ring switch reads.
struct RingSwitchLevel {
    lp: CommittedGroupParams,
    fold_shape: FoldProofShape,
    relation: RingRelationInstance<F>,
    relation_plan: RelationRangeImagePlan,
    setup: AkitaExpandedSetup<F>,
    opening_source_len: usize,
}

impl RingSwitchLevel {
    const RING: usize = ProjectedL2Fixture::RING;

    fn new(payload_mode: CommitmentPayloadMode) -> Self {
        let fixture = ProjectedL2Fixture::new(1);
        let mut lp = fixture.lp.clone();
        lp.payload_mode = payload_mode;
        lp.projected_l2 = Some(fixture.stored());
        let geometry = projected_l2_relation_geometry(&lp, &fixture.opening);
        let fold_shape = FoldProofShape::derive(
            &lp,
            &fixture.opening,
            1,
            geometry,
            FoldPredecessor::Root,
            None,
        )
        .unwrap();
        let blocks = lp.blocks();
        let challenges = Challenges::from_sparse(
            (0..blocks.live_blocks)
                .map(|block| SparseChallenge {
                    positions: vec![(block % Self::RING) as u32].into(),
                    coeffs: vec![1].into(),
                })
                .collect(),
            blocks.live_blocks,
            1,
        )
        .unwrap();
        let mut row_coefficient_ring = vec![F::zero(); Self::RING];
        row_coefficient_ring[0] = F::from_u64(31);
        let rhs_len = relation_rhs_coeff_len(
            RelationWitnessGeometry::for_level(&lp, &fixture.opening, 1)
                .unwrap()
                .rhs_layout(),
        )
        .unwrap();
        let relation = RingRelationInstance::new(
            vec![RingRelationGroupOpening::evaluation_trace(
                challenges,
                RingMultiplierOpeningPoint::from_base(&RingOpeningPoint {
                    position_weights: (0..blocks.positions_per_block)
                        .map(|index| F::from_u64(41 + index as u64))
                        .collect(),
                    live_block_weights: vec![F::zero(); blocks.live_blocks],
                }),
            )],
            1,
            fixture.opening.clone(),
            vec![F::from_u64(31)],
            RingVec::from_coeffs_with_ring_dim(row_coefficient_ring, Self::RING).unwrap(),
            RingVec::from_coeffs(vec![F::zero(); rhs_len]),
            lp.role_dims(),
        )
        .unwrap();
        let relation_plan =
            RelationRangeImagePlan::for_relation(&relation, &lp, Self::RING).unwrap();
        let layout = relation.segment_layout(&lp, None).unwrap();
        let opening_source_len = layout
            .live_coeff_len()
            .div_ceil(Self::RING)
            .next_power_of_two();
        let setup_len = layout
            .compression_layers()
            .iter()
            .flat_map(|layer| {
                layer
                    .f_spans()
                    .iter()
                    .map(|(_, span)| span)
                    .chain(std::iter::once(layer.h_span()))
            })
            .map(|span| span.map().input_width() * span.map().ring_dimension())
            .max()
            .unwrap_or(1);
        let setup = AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(
            AkitaSetupDescriptor {
                max_num_vars: 0,
                max_num_batched_polys: 1,
                num_field_elements: setup_len,
                setup_seed: [7; 32].into(),
            },
            FlatMatrix::from_flat_data(
                (0..setup_len)
                    .map(|index| F::from_u64(101 + index as u64))
                    .collect(),
            ),
        );
        Self {
            lp,
            fold_shape,
            relation,
            relation_plan,
            setup,
            opening_source_len,
        }
    }

    /// Every draw of the level after its message, in transcript order, with
    /// its count: `τ_C` and `ρ_C` only on a compressed payload.
    fn draws_after_the_message(&self) -> Vec<(GrindingSite, usize)> {
        let shape = self.fold_shape.projected_l2().unwrap();
        let compressed = self.lp.payload_mode.is_compressed();
        let tau0 = self
            .relation_plan
            .relation_address_geometry()
            .relation_point_variable_count();
        let tau1 = self
            .lp
            .relation_row_index_num_vars(self.relation.opening_batch())
            .unwrap();
        [
            Some((
                GrindingSite::ProjectionLambda { level: LEVEL },
                shape.image_challenges(),
            )),
            Some((GrindingSite::RingSwitchAlpha { level: LEVEL }, 1)),
            compressed.then_some((GrindingSite::Tau0Point { level: LEVEL }, tau0)),
            Some((GrindingSite::Tau1Point { level: LEVEL }, tau1)),
            compressed.then_some((GrindingSite::CompressionBinary { level: LEVEL }, 1)),
            Some((
                GrindingSite::Stage2Batch { level: LEVEL },
                shape.stage2_batching_coefficients(),
            )),
        ]
        .into_iter()
        .flatten()
        .collect()
    }
}

/// A compressed level draws `τ_C` in its ring switch and `ρ_C` at that point
/// before its Stage 2 coefficients; an uncompressed level draws neither.
#[test]
fn only_a_compressed_level_draws_tau_c_and_rho_c_before_its_stage2_coefficients() {
    for payload_mode in [
        CommitmentPayloadMode::Compressed,
        CommitmentPayloadMode::Raw,
    ] {
        let level = RingSwitchLevel::new(payload_mode);
        let shape = level.fold_shape.projected_l2().unwrap();
        let draws = level.draws_after_the_message();
        let order = ChallengeFieldOrder::from_full_capacity(128).unwrap();
        let plan = GrindingPlan::new(
            std::iter::once(GrindingRun::projection_seeds(LEVEL, shape.parts().len()).unwrap())
                .chain(draws.iter().map(|&(site, count)| {
                    GrindingRun::proof_of_work(site, count as u64, order).unwrap()
                }))
                .collect(),
            order,
        )
        .unwrap();

        let sent = message(shape, 1);
        let mut state = new_prover_channel(b"projected-l2-ring-switch");
        let mut prover = ProverGrinding::new(&mut state, &plan);
        let seeds = prover.projection_seeds(LEVEL, shape.parts().len()).unwrap();
        projected_l2_message::<F, _>(&mut prover, LEVEL, shape, Some(&sent)).unwrap();
        let drawn = draws
            .iter()
            .map(|&(site, count)| {
                (
                    site,
                    prover.grinded_ext_challenges::<F>(site, count).unwrap(),
                )
            })
            .collect::<Vec<_>>();
        prover.finish().unwrap();
        let proof = state.narg_string().to_vec();
        let drawn_at = |site: GrindingSite| {
            drawn
                .iter()
                .find(|(drawn_site, _)| *drawn_site == site)
                .map(|(_, values)| values.clone())
        };

        let mut state = new_verifier_channel(b"projected-l2-ring-switch", &proof);
        let mut verifier = VerifierGrinding::new(&mut state, &plan);
        let front = ProjectedL2Front::receive::<F, _>(&mut verifier, LEVEL, shape).unwrap();
        let replay = RingSwitchReplay {
            setup: &level.setup,
            relation: &level.relation,
            row_coefficients: &[F::from_u64(31)],
            lp: &level.lp,
            opening_source_len: level.opening_source_len,
            opening_ring_dim: RingSwitchLevel::RING,
        };
        let rs = ring_switch_verifier::<F, F, _>(
            &replay,
            &level.relation_plan,
            &level.fold_shape,
            &mut verifier,
            LEVEL,
        )
        .unwrap();
        let ProjectedL2Replay { terms, compression } = front
            .stage2_terms::<F, _>(&rs, &mut verifier, LEVEL)
            .unwrap();
        verifier.finish().unwrap().check_eof(state).unwrap();

        let tau_c = drawn_at(GrindingSite::Tau0Point { level: LEVEL });
        assert_eq!(rs.tau0, tau_c);
        assert_eq!(
            compression.map(|compression| (compression.point, compression.binary_batching)),
            tau_c.zip(drawn_at(GrindingSite::CompressionBinary { level: LEVEL }).map(|rho| rho[0]))
        );
        assert_eq!(
            terms,
            ProjectedL2Terms::new(
                shape,
                &seeds,
                &sent,
                &drawn_at(GrindingSite::ProjectionLambda { level: LEVEL }).unwrap(),
                &drawn_at(GrindingSite::Stage2Batch { level: LEVEL }).unwrap(),
            )
            .unwrap()
        );
    }
}
