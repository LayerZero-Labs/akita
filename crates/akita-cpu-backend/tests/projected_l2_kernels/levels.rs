//! Derived projected-L2 levels of one part at ring dimension 64 over Fp128,
//! shared by the kernel tests and benchmarks.

use akita_challenges::FoldChallengeDistribution;
use akita_params::test_fixtures::{projected_l2_relation_geometry, ProjectedL2Fixture};
use akita_params::{
    ChallengeFilter, CommittedGroupParams, FoldPredecessor, FoldProofShape,
    InnerCommitMatrixParams, OpenCommitMatrixParams, OpeningClaimsLayout, OuterCommitMatrixParams,
    PhysicalL2NormProofShape, ProjectedCells, ProjectedL2Params, ProjectedL2Shape, ProjectedPiece,
    RelationQuotientPlan, RelationWitnessGeometry, SisModulusProfileId, WitnessLayout,
};

const RING: usize = ProjectedL2Fixture::RING;
const DIGIT_SQ: u128 = ProjectedL2Fixture::DIGIT_SQ;

/// A derived level and the length of its live next witness.
pub(crate) struct Level {
    pub(crate) shape: ProjectedL2Shape,
    pub(crate) witness_len: usize,
}

/// The level of `positions` positions per block at `fold_digits` fold
/// digits: at one, the response is one square set; at two, one per plane.
/// One part holds every segment.
pub(crate) fn level(positions: usize, fold_digits: usize) -> Level {
    derive_level(positions, fold_digits, false)
}

/// The level of `positions` positions per block at two fold digits, with
/// the low response plane alone in the first part and the top plane, the
/// opening and the inner image in the second.
pub(crate) fn plane_parts_level(positions: usize) -> Level {
    derive_level(positions, 2, true)
}

fn derive_level(positions: usize, fold_digits: usize, plane_parts: bool) -> Level {
    let challenges = FoldChallengeDistribution::production_for_ring_dim(RING).unwrap();
    let mut lp = CommittedGroupParams::params_only(
        SisModulusProfileId::Q128Offset6A23801F,
        RING,
        3,
        8,
        8,
        8,
        challenges,
    );
    lp.own_group_mut().opening.num_digits_fold = fold_digits;
    let mut lp = lp.with_decomp(positions, 4, 2, 2, 2).unwrap();
    let opening = OpeningClaimsLayout::new(lp.group().num_vars(), 1).unwrap();
    let field_bits = lp.inner().matrix.sis_modulus_profile().field_bits();
    // Matrix ranks move the segments; three passes reach their fixed point.
    let mut segments = (0, 0, 0, 0);
    for _ in 0..3 {
        let relation = RelationWitnessGeometry::for_level(&lp, &opening, 1).unwrap();
        let quotients = RelationQuotientPlan::for_field_bits(&lp, field_bits).unwrap();
        let layout = WitnessLayout::new(&lp, &opening, &relation, 1, quotients).unwrap();
        let [unit] = layout.units() else {
            panic!("one witness unit")
        };
        segments = (
            unit.z_range().len(),
            unit.e_range().len(),
            unit.t_range().len(),
            layout.live_coeff_len(),
        );
        let (response_len, opening_len, inner_image_len, _) = segments;
        set_stored(
            &mut lp,
            response_len,
            opening_len,
            inner_image_len,
            plane_parts,
        );
        let a_cap = lp.projected_response_cap().unwrap().unwrap();
        let inner_width = lp.inner().matrix.input_width();
        lp.own_group_mut().profile.inner.matrix =
            InnerCommitMatrixParams::try_new_l2_with_min_rank(
                ProjectedL2Fixture::l2_key(1 << 50),
                inner_width,
                a_cap,
                PhysicalL2NormProofShape::Direct {
                    physical_response_len: inner_width * RING,
                },
            )
            .unwrap();
        let outer_width = lp.outer().matrix.input_width();
        lp.own_group_mut().profile.outer.matrix =
            OuterCommitMatrixParams::try_new_l2_with_min_rank(
                ProjectedL2Fixture::l2_key(4 * DIGIT_SQ * inner_image_len as u128),
                outer_width,
            )
            .unwrap();
        lp.open_matrix = OpenCommitMatrixParams::try_new_l2_with_min_rank(
            ProjectedL2Fixture::l2_key(4 * DIGIT_SQ * opening_len as u128),
            lp.open_matrix.input_width(),
        )
        .unwrap();
    }
    let witness_len = segments.3;
    let geometry = projected_l2_relation_geometry(&lp, &opening);
    let shape = FoldProofShape::derive(&lp, &opening, 1, geometry, FoldPredecessor::Root, None)
        .unwrap()
        .projected_l2()
        .unwrap()
        .clone();
    Level { shape, witness_len }
}

/// Store the level's form at the acceptance cap [`ProjectedL2Fixture::RESPONSE_CAP`]:
/// one part holding every segment, the response one square set per plane at
/// its envelope.
fn set_stored(
    lp: &mut CommittedGroupParams,
    response_len: usize,
    opening_len: usize,
    inner_image_len: usize,
    plane_parts: bool,
) {
    let piece = |cells, end: usize, cap| ProjectedPiece {
        cells,
        start: 0,
        end,
        part: u32::from(plane_parts && cells != ProjectedCells::ResponsePlane { plane: 0 }),
        cap,
    };
    let planes = lp.num_digits_fold();
    let acceptance_cap = ProjectedL2Fixture::RESPONSE_CAP;
    let mut pieces = vec![
        piece(
            ProjectedCells::Opening,
            opening_len,
            DIGIT_SQ * opening_len as u128,
        ),
        piece(
            ProjectedCells::InnerImage,
            inner_image_len,
            DIGIT_SQ * inner_image_len as u128,
        ),
    ];
    if planes == 1 {
        pieces.insert(
            0,
            piece(ProjectedCells::Response, response_len, acceptance_cap),
        );
    } else {
        // Every plane below the top is at its digit bound; the top plane's
        // envelope is the cap that `projected_response_cap` accepts near
        // `((√Z_acc + √n·H_low)/M)²`.
        let cells = (response_len / planes) as f64;
        let radix = (1u64 << ProjectedL2Fixture::RESPONSE_LOG_BASIS) as f64;
        let top_scale = radix.powi(planes as i32 - 1);
        let low_reach = radix / 2.0 * (top_scale - 1.0) / (radix - 1.0);
        let estimate = (((acceptance_cap as f64).sqrt() + cells.sqrt() * low_reach) / top_scale)
            .powi(2) as u128;
        let plane_pieces = |top_cap| {
            (0..planes).map(move |plane| {
                piece(
                    ProjectedCells::ResponsePlane {
                        plane: plane as u32,
                    },
                    response_len,
                    if plane + 1 < planes {
                        DIGIT_SQ * cells as u128
                    } else {
                        top_cap
                    },
                )
            })
        };
        let top_cap = (estimate.saturating_sub(2)..=estimate + 2)
            .find(|&top_cap| {
                let mut probe = lp.clone();
                probe.projected_l2 = Some(stored(
                    acceptance_cap,
                    plane_pieces(top_cap).collect(),
                    plane_parts,
                ));
                probe.projected_response_cap().is_ok()
            })
            .expect("the top plane's envelope lies near its estimate");
        pieces.splice(0..0, plane_pieces(top_cap));
    }
    lp.projected_l2 = Some(stored(acceptance_cap, pieces, plane_parts));
}

fn stored(
    response_acceptance_cap: u128,
    pieces: Vec<ProjectedPiece>,
    plane_parts: bool,
) -> ProjectedL2Params {
    ProjectedL2Params {
        response_acceptance_cap,
        response_log_basis: ProjectedL2Fixture::RESPONSE_LOG_BASIS,
        parts: vec![ProjectedL2Fixture::PART; 1 + usize::from(plane_parts)],
        pieces,
        challenge_filter: ChallengeFilter::Unfiltered,
    }
}
