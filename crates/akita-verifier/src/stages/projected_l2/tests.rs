use super::*;
use crate::relation::RingSwitchReplay;
use crate::stages::ring_switch::ring_switch_verifier;
use akita_challenges::{Challenges, SparseChallenge};
use akita_params::test_fixtures::{projected_l2_relation_geometry, ProjectedL2Fixture};
use akita_params::{
    ChallengeFieldOrder, CommitmentPayloadMode, CommittedGroupParams, FlatMatrix, FoldPredecessor,
    FoldProofShape, GrindingPlan, GrindingRun, OpeningClaimsLayout, ProjectedCells, ProjectedPiece,
    RelationWitnessGeometry, RingOpeningPoint,
};
use akita_projection::ProjectionImage;
use akita_transcript::{new_prover_channel, new_verifier_channel};
use akita_types::{
    relation_rhs_coeff_len, AkitaExpandedSetup, AkitaSetupDescriptor, GrindingReplay,
    ProverGrinding, RelationRangeImagePlan, RingMultiplierOpeningPoint, RingRelationGroupOpening,
    RingRelationInstance, RingVec, VerifierGrinding,
};
use jolt_field::{One, Prime128Offset6A23801F as F, Ring, Zero};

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

/// A projected-L2 level with the relation instance and setup its ring switch
/// reads.
struct RingSwitchLevel {
    lp: CommittedGroupParams,
    fold_shape: FoldProofShape,
    relation: RingRelationInstance<F>,
    relation_plan: RelationRangeImagePlan,
    setup: AkitaExpandedSetup<F>,
    row_coefficients: Vec<F>,
    opening_source_len: usize,
}

/// The prover's side of a whole-level replay after the successor witness.
struct LevelProof {
    plan: GrindingPlan,
    seeds: Vec<[u8; 32]>,
    sent: ProjectedL2Message,
    drawn: Vec<(GrindingSite, Vec<F>)>,
    proof: Vec<u8>,
}

impl LevelProof {
    fn drawn_at(&self, site: GrindingSite) -> Option<Vec<F>> {
        self.drawn
            .iter()
            .find(|(drawn_site, _)| *drawn_site == site)
            .map(|(_, values)| values.clone())
    }
}

impl RingSwitchLevel {
    const RING: usize = ProjectedL2Fixture::RING;
    const LABEL: &'static [u8] = b"projected-l2-ring-switch";

    /// The fixture's one-part level on the direct route under `payload_mode`.
    fn direct(payload_mode: CommitmentPayloadMode) -> Self {
        let fixture = ProjectedL2Fixture::new(1);
        let mut lp = fixture.lp.clone();
        lp.payload_mode = payload_mode;
        lp.projected_l2 = Some(fixture.stored());
        Self::new(lp, &fixture.opening)
    }

    fn new(lp: CommittedGroupParams, opening: &OpeningClaimsLayout) -> Self {
        let geometry = projected_l2_relation_geometry(&lp, opening);
        let fold_shape =
            FoldProofShape::derive(&lp, opening, 1, geometry, FoldPredecessor::Root, None).unwrap();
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
        let row_coefficients = vec![F::from_u64(31)];
        let mut row_coefficient_ring = vec![F::zero(); Self::RING];
        row_coefficient_ring[0] = row_coefficients[0];
        let rhs_len = relation_rhs_coeff_len(
            RelationWitnessGeometry::for_level(&lp, opening, 1)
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
            opening.clone(),
            row_coefficients.clone(),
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
            row_coefficients,
            opening_source_len,
        }
    }

    fn shape(&self) -> &ProjectedL2Shape {
        self.fold_shape.projected_l2().unwrap()
    }

    /// Every draw of the level after its message, in transcript order, with
    /// its count: `τ_C` and `ρ_C` only on a compressed payload.
    fn draws_after_the_message(&self) -> Vec<(GrindingSite, usize)> {
        let shape = self.shape();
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

    /// The prover's seeds, a message within every cap, and its draws in the
    /// order of [`Self::draws_after_the_message`].
    fn prove(&self) -> LevelProof {
        let shape = self.shape();
        let draws = self.draws_after_the_message();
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
        let mut state = new_prover_channel(Self::LABEL);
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
            .collect();
        prover.finish().unwrap();
        let proof = state.narg_string().to_vec();
        LevelProof {
            plan,
            seeds,
            sent,
            drawn,
            proof,
        }
    }

    /// Replay `proven` through the verifier's front, ring switch and Stage 2
    /// draws, and hand their outputs to `check`.
    fn verify(
        &self,
        proven: &LevelProof,
        check: impl FnOnce(&RingSwitchVerifyOutput<F>, ProjectedL2Replay<'_, F>),
    ) {
        let mut state = new_verifier_channel(Self::LABEL, &proven.proof);
        let mut verifier = VerifierGrinding::new(&mut state, &proven.plan);
        let front = ProjectedL2Front::receive::<F, _>(&mut verifier, LEVEL, self.shape()).unwrap();
        let replay = RingSwitchReplay {
            setup: &self.setup,
            relation: &self.relation,
            row_coefficients: &self.row_coefficients,
            lp: &self.lp,
            opening_source_len: self.opening_source_len,
            opening_ring_dim: Self::RING,
        };
        let rs = ring_switch_verifier::<F, F, _>(
            &replay,
            &self.relation_plan,
            &self.fold_shape,
            &mut verifier,
            LEVEL,
        )
        .unwrap();
        let stage2 = front
            .stage2_terms::<F, _>(&rs, &mut verifier, LEVEL)
            .unwrap();
        verifier.finish().unwrap().check_eof(state).unwrap();
        check(&rs, stage2);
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
        let level = RingSwitchLevel::direct(payload_mode);
        let proven = level.prove();
        level.verify(&proven, |rs, ProjectedL2Replay { terms, compression }| {
            let tau_c = proven.drawn_at(GrindingSite::Tau0Point { level: LEVEL });
            assert_eq!(rs.tau0, tau_c);
            let rho_c = proven
                .drawn_at(GrindingSite::CompressionBinary { level: LEVEL })
                .map(|rho| rho[0]);
            assert_eq!(
                compression.map(|compression| (compression.point, compression.binary_batching)),
                tau_c.zip(rho_c)
            );
            assert_eq!(
                terms,
                ProjectedL2Terms::new(
                    level.shape(),
                    &proven.seeds,
                    &proven.sent,
                    &proven
                        .drawn_at(GrindingSite::ProjectionLambda { level: LEVEL })
                        .unwrap(),
                    &proven
                        .drawn_at(GrindingSite::Stage2Batch { level: LEVEL })
                        .unwrap(),
                )
                .unwrap()
            );
        });
    }
}

/// Two fold digits of radix `2^6` over opening digits of radix `2^3`, on the
/// digit-norm route: `N = 512` cells per plane, `M = 64` and `H_low = 32`.
/// Computed independently: the lower plane caps at `512·32²`, the top plane
/// at `⌈((√2^30 + √512·32)/64)²⌉` of `273,857.2…`, and
/// `cap_Z2 = (⌈√524,288⌉ + 64·⌈√273,858⌉)² = (725 + 64·524)²`.
const WIDE_LOG_BASIS: u32 = 6;
const WIDE_LOW_PLANE_CAP: u128 = 524_288;
const WIDE_TOP_PLANE_CAP: u128 = 273_858;
const WIDE_CAP_Z2: u128 = 1_173_816_121;

/// The fold gadget handed to Stage 2's relation and setup weights recomposes
/// `z` from `ẑ` in the response radix, not the opening radix, and the level's
/// message and Stage 2 terms replay at the response radix's caps.
#[test]
fn a_response_radix_off_the_opening_radix_recomposes_the_response() {
    let fixture = ProjectedL2Fixture::new(2).with_a_cap(WIDE_CAP_Z2);
    assert_ne!(fixture.lp.open().digits.log_basis, WIDE_LOG_BASIS);
    let mut stored = fixture.stored();
    stored.response_log_basis = WIDE_LOG_BASIS;
    let plane = |plane, cap| ProjectedPiece {
        cells: ProjectedCells::ResponsePlane { plane },
        start: 0,
        end: fixture.response_len,
        part: 0,
        cap,
    };
    stored.pieces[0] = plane(0, WIDE_LOW_PLANE_CAP);
    stored.pieces.push(plane(1, WIDE_TOP_PLANE_CAP));
    let mut lp = fixture.lp.clone();
    lp.projected_l2 = Some(stored);
    let level = RingSwitchLevel::new(lp, &fixture.opening);
    assert_eq!(level.shape().cap_z2(), WIDE_CAP_Z2);

    let proven = level.prove();
    level.verify(&proven, |rs, ProjectedL2Replay { terms, .. }| {
        assert_eq!(
            rs.relation_matrix_evaluator
                .setup_contribution_fold_gadget::<F>()
                .unwrap(),
            Some(vec![F::one(), F::from_u64(1 << WIDE_LOG_BASIS)])
        );
        assert_eq!(
            terms,
            ProjectedL2Terms::new(
                level.shape(),
                &proven.seeds,
                &proven.sent,
                &proven
                    .drawn_at(GrindingSite::ProjectionLambda { level: LEVEL })
                    .unwrap(),
                &proven
                    .drawn_at(GrindingSite::Stage2Batch { level: LEVEL })
                    .unwrap(),
            )
            .unwrap()
        );
    });
}
