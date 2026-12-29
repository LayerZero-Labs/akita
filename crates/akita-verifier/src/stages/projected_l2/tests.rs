use super::*;
use crate::relation::RingSwitchReplay;
use crate::stages::ring_switch::ring_switch_verifier;
use akita_challenges::{Challenges, SparseChallenge};
use akita_params::test_fixtures::{projected_l2_relation_geometry, ProjectedL2Fixture};
use akita_params::{
    ChallengeFieldOrder, CommitmentPayloadMode, CommittedGroupParams, FlatMatrix, FoldPredecessor,
    FoldProofShape, GrindingPlan, GrindingRun, OpeningClaimsLayout, ProjectedCells, ProjectedPiece,
    RelationWitnessGeometry, RingOpeningPoint, RingRelationMode, SquareSetCells, WitnessCoeffBound,
};
use akita_projection::ProjectionImage;
use akita_transcript::{new_prover_channel, new_verifier_channel};
use akita_types::{
    relation_rhs_coeff_len, AkitaExpandedSetup, AkitaSetupDescriptor, GrindingReplay,
    ProverGrinding, RelationRangeImagePlan, RingMultiplierOpeningPoint, RingRelationGroupOpening,
    RingRelationInstance, RingVec, SegmentShiftScales, VerifierGrinding,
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

/// The shift a shifted level's prover sends: with every plane at its cap
/// and zero linear sums, `|T|·N` stays within the shifted response-norm
/// check's slack at 512 cells per plane.
const SHIFT: i128 = -3;

/// A message within every cap: each response half at `cap_Z2 / 2`, or on a
/// shifted level every plane at its cap with zero linear sums.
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
                ProjectedCells::ResponsePlane { .. } => set.cap(),
                ProjectedCells::Opening | ProjectedCells::InnerImage
                    if shape.response_shift().is_some() =>
                {
                    0
                }
                ProjectedCells::Opening | ProjectedCells::InnerImage => set.cap(),
            })
            .collect(),
        linear_sums: shape
            .response_shift()
            .map_or_else(Vec::new, |shift| vec![0; shift.linear_sum_bounds().len()]),
    }
}

/// `T_T` of a level whose predecessor carries it, and the one a carrying
/// level's prover sends.
const INNER_IMAGE_SHIFT: u64 = 0x5eed;

/// `T_E` of a level that shifts its opening digits.
const OPENING_SHIFT: u64 = 0x0be7;

/// The shift message of `shape`: `SHIFT`, `T_T = INNER_IMAGE_SHIFT` and the
/// flip bit `f = 1`, where it has them.
fn shifts_of(shape: &ProjectedL2Shape) -> ProjectedL2Shifts<F> {
    ProjectedL2Shifts {
        response: shape.response_shift().map(|_| SHIFT),
        successor_inner_image: shape
            .successor_inner_image_shift()
            .then(|| F::from_u64(INNER_IMAGE_SHIFT)),
        compression_flip: shape.compression_flip().then_some(true),
    }
}

/// The Stage 2 shifts of `shape` under [`shifts_of`], without `ê` and `t̂`
/// shifts.
fn level_shifts_of(shape: &ProjectedL2Shape) -> ProjectedL2LevelShifts<F> {
    let shifts = shifts_of(shape);
    ProjectedL2LevelShifts {
        response: shifts.response,
        compression_flip: shifts.compression_flip,
        ..ProjectedL2LevelShifts::default()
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

/// The prover's draws around `sent`.
fn prove(shape: &ProjectedL2Shape, sent: &ProjectedL2Message) -> Draws {
    let plan = plan(shape);
    let mut state = new_prover_channel(b"projected-l2-front");
    let mut prover = ProverGrinding::new(&mut state, &plan);
    let seeds = prover.projection_seeds(LEVEL, shape.parts().len()).unwrap();
    projected_l2_message::<F, _>(&mut prover, LEVEL, shape, None, Some(sent)).unwrap();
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
    Draws {
        seeds,
        lambda,
        batching,
    }
}

/// Only the draws after the message depend on it: the seeds precede the
/// message, and `λ` and the Stage 2 coefficients follow it.
#[test]
fn seeds_precede_the_message_and_lambda_and_the_coefficients_follow_it() {
    let shape = split_response_shape();
    let draws = prove(&shape, &message(&shape, 1));
    let other = prove(&shape, &message(&shape, -1));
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
        Self::between(lp, opening, FoldPredecessor::Root, None)
    }

    /// The level between `predecessor` and `next`.
    fn between(
        lp: CommittedGroupParams,
        opening: &OpeningClaimsLayout,
        predecessor: FoldPredecessor,
        next: Option<&CommittedGroupParams>,
    ) -> Self {
        let geometry = projected_l2_relation_geometry(&lp, opening);
        let fold_shape =
            FoldProofShape::derive(&lp, opening, 1, geometry, predecessor, next).unwrap();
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
        let shifts = shifts_of(shape);
        let mut state = new_prover_channel(Self::LABEL);
        let mut prover = ProverGrinding::new(&mut state, &plan);
        projected_l2_shifts::<F, _>(&mut prover, LEVEL, shape, Some(&shifts)).unwrap();
        let seeds = prover.projection_seeds(LEVEL, shape.parts().len()).unwrap();
        projected_l2_message::<F, _>(&mut prover, LEVEL, shape, shifts.response, Some(&sent))
            .unwrap();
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

    /// Replay `proven` through `ProjectedL2Received::receive`, the ring switch
    /// and the Stage 2 draws, and hand their outputs to `check`.
    fn verify(
        &self,
        proven: &LevelProof,
        check: impl FnOnce(&RingSwitchVerifyOutput<F>, ProjectedL2Replay<'_, F>),
    ) {
        let mut state = new_verifier_channel(Self::LABEL, &proven.proof);
        let mut verifier = VerifierGrinding::new(&mut state, &proven.plan);
        let segment_shifts = SegmentShifts {
            opening: self
                .shape()
                .opening_shift()
                .map(|_| F::from_u64(OPENING_SHIFT)),
            inner_image: self
                .shape()
                .inner_image_shift()
                .map(|_| F::from_u64(INNER_IMAGE_SHIFT)),
        };
        let received =
            ProjectedL2Received::receive(&mut verifier, LEVEL, self.shape(), segment_shifts)
                .unwrap();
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
        let stage2 = received.stage2_terms(&rs, &mut verifier, LEVEL).unwrap();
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
                    &ProjectedL2LevelShifts::default(),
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
    level.verify(&proven, |rs, _| {
        assert_eq!(
            rs.relation_matrix_evaluator
                .setup_contribution_fold_gadget::<F>()
                .unwrap(),
            Some(vec![F::one(), F::from_u64(1 << WIDE_LOG_BASIS)])
        );
    });
}

/// Both ring relation modes, each of which reads its shifted segments' and
/// flipped digits' weights apart.
const RELATION_MODES: [RingRelationMode; 2] = [
    RingRelationMode::QuotientLift,
    RingRelationMode::ReducedEvaluation,
];

/// The fixture's two-digit level with a shifted response under `mode`.
fn shifted_level(mode: RingRelationMode) -> RingSwitchLevel {
    let fixture = ProjectedL2Fixture::with_form(4, 2, ProjectedL2Fixture::stored_shifted_planes);
    let mut lp = fixture.lp.clone();
    lp.ring_relation_mode = mode;
    RingSwitchLevel::new(lp, &fixture.opening)
}

/// A shifted level receives its shift before its seeds: the seeds depend on
/// the shift, and the Stage 2 terms carry it with one linear-sum term per
/// plane.
#[test]
fn a_shifted_level_receives_its_shift_before_its_seeds() {
    let level = shifted_level(RingRelationMode::QuotientLift);
    let proven = level.prove();
    level.verify(&proven, |_, ProjectedL2Replay { terms, .. }| {
        assert_eq!(terms.linear_sums().len(), 2);
        assert_eq!(
            terms,
            ProjectedL2Terms::new(
                level.shape(),
                &proven.seeds,
                &proven.sent,
                &level_shifts_of(level.shape()),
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

    let plan = &proven.plan;
    let seeds_after = |shift: i128| {
        let mut state = new_prover_channel(RingSwitchLevel::LABEL);
        let mut prover = ProverGrinding::new(&mut state, plan);
        let shifts = ProjectedL2Shifts {
            response: Some(shift),
            ..ProjectedL2Shifts::default()
        };
        projected_l2_shifts::<F, _>(&mut prover, LEVEL, level.shape(), Some(&shifts)).unwrap();
        prover
            .projection_seeds(LEVEL, level.shape().parts().len())
            .unwrap()
    };
    assert_eq!(seeds_after(SHIFT), proven.seeds);
    assert_ne!(seeds_after(SHIFT + 1), proven.seeds);
}

/// One mutation of a shifted level's proof: its shift raised past `T_max`,
/// a linear sum outside its plane's square sum, or the shift moved so that
/// `U² + Δ²` passes `N·cap_Z2`. `ProjectedL2Received::receive` rejects each.
#[test]
fn a_shifted_level_rejects_each_mutation_of_its_shift_messages() {
    let level = shifted_level(RingRelationMode::QuotientLift);
    let shape = level.shape();
    let proven = level.prove();
    let bound = shape.response_shift().unwrap().bound() as i128;
    let encoded = proven.sent.encode(shape, Some(SHIFT)).unwrap();
    let message_end = encoded.len()
        + proven
            .proof
            .windows(encoded.len())
            .position(|window| window == encoded)
            .unwrap();
    let reject = |tamper: &dyn Fn(&mut Vec<u8>)| {
        let mut proof = proven.proof.clone();
        tamper(&mut proof);
        let mut state = new_verifier_channel(RingSwitchLevel::LABEL, &proof);
        let mut verifier = VerifierGrinding::new(&mut state, &proven.plan);
        ProjectedL2Received::<F, F>::receive(&mut verifier, LEVEL, shape, SegmentShifts::default())
            .err()
    };
    assert!(reject(&|_| {}).is_none());
    for tamper in [
        &(|proof: &mut Vec<u8>| proof[..2].copy_from_slice(&(bound + 1).to_le_bytes()[..2]))
            as &dyn Fn(&mut Vec<u8>),
        &|proof| proof[message_end - 5..message_end - 3].copy_from_slice(&1_201i16.to_le_bytes()),
        &|proof| proof[..2].copy_from_slice(&(-bound).to_le_bytes()[..2]),
    ] {
        assert!(matches!(reject(tamper), Some(AkitaError::InvalidProof)));
    }
}

/// At each vertex `x` the relation weight's share on the response cells is
/// the relation weight at `x` when `x` is a response cell and zero
/// elsewhere.
#[test]
fn the_response_share_is_the_relation_weight_on_the_response_cells() {
    for mode in RELATION_MODES {
        let level = shifted_level(mode);
        let proven = level.prove();
        level.verify(&proven, |rs, _| {
            let shape = level.shape();
            let response = shape
                .square_set_cells()
                .find_map(|cells| match cells {
                    SquareSetCells::Plane { span, .. } => Some(span),
                    SquareSetCells::Interval(_) => None,
                })
                .unwrap();
            let vars = shape.domain_vars();
            let vertices = [0, 1, response.start, response.end - 1, response.end]
                .into_iter()
                .chain((0..12).map(|step| step * (1 << vars) / 12 + step));
            let mut inside = 0;
            for vertex in vertices.filter(|&vertex| vertex < 1 << vars) {
                let point = (0..vars)
                    .map(|bit| F::from_u64(((vertex >> bit) & 1) as u64))
                    .collect::<Vec<_>>();
                let (weight, share) = rs
                    .relation_matrix_evaluator
                    .eval_flat_at_point_with_shifts::<F>(
                        &point,
                        &level.setup,
                        rs.alpha,
                        &SegmentShiftScales {
                            response: Some(F::one()),
                            ..SegmentShiftScales::default()
                        },
                    )
                    .unwrap();
                assert_eq!(
                    weight,
                    rs.relation_matrix_evaluator
                        .eval_flat_at_point::<F>(&point, &level.setup, rs.alpha)
                        .unwrap()
                );
                if response.contains(&vertex) {
                    inside += usize::from(weight != F::zero());
                    assert_eq!(share, weight, "response cell {vertex}");
                } else {
                    assert_eq!(share, F::zero(), "cell {vertex}");
                }
            }
            assert!(inside > 0);
        });
    }
}

/// The fixture's shifted level with a flip bit under `mode`.
fn flipped_level(mode: RingRelationMode) -> RingSwitchLevel {
    let fixture = ProjectedL2Fixture::with_form(4, 2, |fixture| {
        let mut stored = fixture.stored_shifted_planes();
        stored.shifts.compression_flip = true;
        stored
    });
    let mut lp = fixture.lp.clone();
    lp.ring_relation_mode = mode;
    RingSwitchLevel::new(lp, &fixture.opening)
}

/// Under `f = 1` the compression digits `y'` stand for `−y' − 1`: at each
/// vertex of the binary check's support `I_C`, `ω₀` and `ω₁` hold minus the
/// unflipped compression weight; off it they hold `0` and the unflipped
/// weight, which keeps the quotient digits' weight and is zero under reduced
/// evaluation, whose compression rows have no quotient digits. The binary
/// check's weight is unchanged.
#[test]
fn a_flip_bit_negates_the_compression_weight_on_its_digits_alone() {
    for mode in RELATION_MODES {
        let level = flipped_level(mode);
        let proven = level.prove();
        level.verify(&proven, |_, ProjectedL2Replay { terms, compression }| {
            assert_eq!(terms.compression_flip(), Some(true));
            let flipped = compression.unwrap();
            assert!(flipped.flipped);
            let unflipped = CompressionTerms {
                relation: flipped.relation,
                support: flipped.support,
                point: flipped.point.clone(),
                binary_batching: flipped.binary_batching,
                flipped: false,
            };
            let vars = level.shape().domain_vars();
            let (mut digits, mut quotients) = (0, 0);
            for vertex in 0..1usize << vars {
                let point = (0..vars)
                    .map(|bit| F::from_u64(((vertex >> bit) & 1) as u64))
                    .collect::<Vec<_>>();
                let at = |terms: &CompressionTerms<'_, F>| {
                    terms.weights_at(&level.setup, &point).unwrap().accumulate()
                };
                let (plain, flip) = (at(&unflipped), at(&flipped));
                assert_eq!(flip.quadratic, plain.quadratic, "cell {vertex}");
                assert_eq!(plain.public, F::zero());
                let on_digits = flipped
                    .support
                    .intervals()
                    .iter()
                    .any(|cells| cells.contains(&vertex));
                if on_digits {
                    digits += usize::from(plain.linear != F::zero());
                    assert_eq!((flip.public, flip.linear), (-plain.linear, -plain.linear));
                } else {
                    quotients += usize::from(plain.linear != F::zero());
                    assert_eq!((flip.public, flip.linear), (F::zero(), plain.linear));
                }
            }
            let lifted = mode == RingRelationMode::QuotientLift;
            assert!(
                digits > 0 && (quotients > 0) == lifted,
                "{digits} {quotients}"
            );
        });
    }
}

/// The flip byte follows the shift and precedes the seeds:
/// `ProjectedL2Received::receive` reads the honest byte, and rejects a
/// toggled one, under which the seeds' proof of work no longer verifies, and
/// a byte other than `0` or `1`.
#[test]
fn a_flipped_level_reads_its_flip_byte_after_its_shift() {
    let level = flipped_level(RingRelationMode::QuotientLift);
    let shape = level.shape();
    let proven = level.prove();
    let width = shape.response_shift().unwrap().shift_bytes();
    assert_eq!(proven.proof[width], 1);
    let receive = |tamper: &dyn Fn(&mut Vec<u8>)| {
        let mut proof = proven.proof.clone();
        tamper(&mut proof);
        let mut state = new_verifier_channel(RingSwitchLevel::LABEL, &proof);
        let mut verifier = VerifierGrinding::new(&mut state, &proven.plan);
        ProjectedL2Received::<F, F>::receive(&mut verifier, LEVEL, shape, SegmentShifts::default())
    };
    let honest = receive(&|_| {}).unwrap();
    assert_eq!(honest.shifts, shifts_of(shape));
    assert_eq!(honest.seeds, proven.seeds);
    for byte in [0, 2] {
        assert!(matches!(
            receive(&|proof| proof[width] = byte),
            Err(AkitaError::InvalidProof)
        ));
    }
}

/// The fixture's shifted level under `mode` after a level of witness bound
/// 4, with its opening and inner-image digits shifted too, over a zero
/// setup, under which the `D` and `B` rows weigh nothing.
fn segment_shifted_level(mode: RingRelationMode) -> RingSwitchLevel {
    let fixture = ProjectedL2Fixture::with_form(4, 2, |fixture| {
        let mut stored = fixture.stored_shifted_planes();
        assert!(stored
            .shift_field_segment(
                ProjectedCells::Opening,
                fixture.lp.open().digits,
                fixture.lp.inner().matrix.sis_modulus_profile().modulus(),
            )
            .unwrap());
        assert!(stored
            .shift_field_segment(
                ProjectedCells::InnerImage,
                fixture.lp.outer().digits,
                fixture.lp.inner().matrix.sis_modulus_profile().modulus(),
            )
            .unwrap());
        stored
    });
    let mut lp = fixture.lp.clone();
    lp.ring_relation_mode = mode;
    let mut level = RingSwitchLevel::between(
        lp,
        &fixture.opening,
        FoldPredecessor::Level(WitnessCoeffBound::Closed(4)),
        None,
    );
    level.setup = AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(
        level.setup.descriptor().clone(),
        FlatMatrix::from_flat_data(vec![F::zero(); level.setup.descriptor().num_field_elements]),
    );
    level
}

/// Over a zero setup the relation weight on `ê` is the consistency rows' and
/// on `t̂` the inner rows': at each vertex `x` the opening and inner-image
/// shares are the relation weight at `x` on their segment's cells and zero
/// elsewhere, and a shifted level's public weight sums its scaled shares.
#[test]
fn the_opening_and_inner_image_shares_are_the_relation_weight_on_their_cells() {
    for mode in RELATION_MODES {
        let level = segment_shifted_level(mode);
        let shape = level.shape();
        let opening = shape.opening_shift().unwrap().span();
        let inner_image = shape.inner_image_shift().unwrap().span();
        let proven = level.prove();
        level.verify(&proven, |rs, _| {
            let vars = shape.domain_vars();
            let share = |point: &[F], scales: SegmentShiftScales<F>| {
                rs.relation_matrix_evaluator
                    .eval_flat_at_point_with_shifts::<F>(point, &level.setup, rs.alpha, &scales)
                    .unwrap()
            };
            let (mut on_opening, mut on_inner_image) = (0, 0);
            for vertex in 0..1usize << vars {
                let point = (0..vars)
                    .map(|bit| F::from_u64(((vertex >> bit) & 1) as u64))
                    .collect::<Vec<_>>();
                let (weight, opening_share) = share(
                    &point,
                    SegmentShiftScales {
                        opening: Some(F::one()),
                        ..SegmentShiftScales::default()
                    },
                );
                let (_, inner_image_share) = share(
                    &point,
                    SegmentShiftScales {
                        inner_image: Some(F::one()),
                        ..SegmentShiftScales::default()
                    },
                );
                let on = |span: &std::ops::Range<usize>| span.contains(&vertex);
                assert_eq!(opening_share, if on(&opening) { weight } else { F::zero() });
                assert_eq!(
                    inner_image_share,
                    if on(&inner_image) { weight } else { F::zero() }
                );
                on_opening += usize::from(on(&opening) && weight != F::zero());
                on_inner_image += usize::from(on(&inner_image) && weight != F::zero());
                let (_, both) = share(
                    &point,
                    SegmentShiftScales {
                        opening: Some(F::from_u64(3)),
                        inner_image: Some(F::from_u64(5)),
                        ..SegmentShiftScales::default()
                    },
                );
                assert_eq!(
                    both,
                    F::from_u64(3) * opening_share + F::from_u64(5) * inner_image_share
                );
            }
            assert!(
                on_opening > 0 && on_inner_image > 0,
                "{on_opening} {on_inner_image}"
            );
        });
    }
}

/// The fixture's shifted level before a successor that shifts its
/// inner-image digits.
fn carrying_level() -> RingSwitchLevel {
    let fixture = ProjectedL2Fixture::with_form(4, 2, ProjectedL2Fixture::stored_shifted_planes);
    let mut successor = fixture.lp.clone();
    let mut successor_form = fixture.lp.projected_l2.clone().unwrap();
    assert!(successor_form
        .shift_field_segment(
            ProjectedCells::InnerImage,
            fixture.lp.outer().digits,
            fixture.lp.inner().matrix.sis_modulus_profile().modulus(),
        )
        .unwrap());
    successor.projected_l2 = Some(successor_form);
    RingSwitchLevel::between(
        fixture.lp.clone(),
        &fixture.opening,
        FoldPredecessor::Root,
        Some(&successor),
    )
}

/// The successor's `T_T` follows the shift and precedes the seeds:
/// `ProjectedL2Received::receive` hands on the honest value, and rejects a
/// changed one, under which the seeds' proof of work no longer verifies, and
/// a non-canonical one.
#[test]
fn a_carrying_level_reads_its_successors_inner_image_shift_before_its_seeds() {
    let level = carrying_level();
    let shape = level.shape();
    let proven = level.prove();
    let at = shape.response_shift().unwrap().shift_bytes();
    let receive = |tamper: &dyn Fn(&mut Vec<u8>)| {
        let mut proof = proven.proof.clone();
        tamper(&mut proof);
        let mut state = new_verifier_channel(RingSwitchLevel::LABEL, &proof);
        let mut verifier = VerifierGrinding::new(&mut state, &proven.plan);
        ProjectedL2Received::<F, F>::receive(&mut verifier, LEVEL, shape, SegmentShifts::default())
    };
    let honest = receive(&|_| {}).unwrap();
    assert_eq!(
        honest.successor_inner_image_shift(),
        Some(F::from_u64(INNER_IMAGE_SHIFT))
    );
    assert_eq!(honest.seeds, proven.seeds);
    for tamper in [
        &(|proof: &mut Vec<u8>| proof[at] ^= 1) as &dyn Fn(&mut Vec<u8>),
        &|proof| proof[at..at + 16].copy_from_slice(&[0xff; 16]),
    ] {
        assert!(matches!(receive(tamper), Err(AkitaError::InvalidProof)));
    }
}
