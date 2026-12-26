//! Derived projected-L2 levels at ring dimension 64 over Fp128, with one part
//! or two, shared by the kernel tests and benchmarks.

use akita_params::test_fixtures::{projected_l2_relation_geometry, ProjectedL2Fixture};
use akita_params::{
    FoldPredecessor, FoldProofShape, ProjectedCells, ProjectedL2Params, ProjectedL2Shape,
    ProjectedPiece,
};

/// A derived level and the length of its live next witness.
pub(crate) struct Level {
    pub(crate) shape: ProjectedL2Shape,
    pub(crate) witness_len: usize,
}

/// The level of `positions` positions per block at `fold_digits` fold
/// digits: at one, the response is one square set; at two, one per plane.
/// One part holds every segment.
pub(crate) fn level(positions: usize, fold_digits: usize) -> Level {
    derive(ProjectedL2Fixture::with_form(
        positions,
        fold_digits,
        |fixture| {
            if fold_digits == 1 {
                fixture.stored()
            } else {
                fixture.stored_planes(false)
            }
        },
    ))
}

/// The level of `positions` positions per block at two fold digits, with
/// the low response plane alone in the first part and the top plane, the
/// opening and the inner image in the second.
pub(crate) fn plane_parts_level(positions: usize) -> Level {
    derive(ProjectedL2Fixture::with_form(positions, 2, |fixture| {
        fixture.stored_planes(true)
    }))
}

/// The level of `positions` positions per block at two fold digits whose
/// response is shifted, each plane in its own square set at its shifted cap.
pub(crate) fn shifted_level(positions: usize) -> Level {
    derive(ProjectedL2Fixture::with_form(positions, 2, |fixture| {
        fixture.stored_shifted_planes()
    }))
}

/// The level of `positions` positions per block at one fold digit, whose
/// two parts split the opening and the inner image at odd cells: the
/// response, opening cells `[0, 37)` and `[38, 51)` and inner-image cells
/// `[0, 5)` in the first part, and the rest, a one-cell run included, in the
/// second. Its parts' edges fall inside layer-zero fibers.
pub(crate) fn odd_parts_level(positions: usize) -> Level {
    derive(ProjectedL2Fixture::with_form(positions, 1, |fixture| {
        let piece = |cells, start: usize, end: usize, part| ProjectedPiece {
            cells,
            start,
            end,
            part,
            cap: ProjectedL2Fixture::DIGIT_SQ * (end - start) as u128,
        };
        let mut stored: ProjectedL2Params = fixture.stored();
        stored
            .pieces
            .retain(|piece| piece.cells == ProjectedCells::Response);
        stored.pieces.extend([
            piece(ProjectedCells::Opening, 0, 37, 0),
            piece(ProjectedCells::Opening, 37, 38, 1),
            piece(ProjectedCells::Opening, 38, 51, 0),
            piece(ProjectedCells::Opening, 51, fixture.opening_len, 1),
            piece(ProjectedCells::InnerImage, 0, 5, 0),
            piece(ProjectedCells::InnerImage, 5, fixture.inner_image_len, 1),
        ]);
        stored.parts.push(ProjectedL2Fixture::PART);
        stored
    }))
}

/// The derived level of `fixture`.
fn derive(fixture: ProjectedL2Fixture) -> Level {
    let geometry = projected_l2_relation_geometry(&fixture.lp, &fixture.opening);
    let shape = FoldProofShape::derive(
        &fixture.lp,
        &fixture.opening,
        1,
        geometry,
        FoldPredecessor::Root,
        None,
    )
    .unwrap()
    .projected_l2()
    .unwrap()
    .clone();
    Level {
        shape,
        witness_len: fixture.witness_len,
    }
}
