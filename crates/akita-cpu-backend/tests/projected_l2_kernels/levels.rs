//! Derived projected-L2 levels at ring dimension 64 over Fp128, with one part
//! or two, shared by the kernel tests and benchmarks.

use akita_params::test_fixtures::{projected_l2_relation_geometry, ProjectedL2Fixture};
use akita_params::{FoldPredecessor, FoldProofShape, ProjectedL2Shape};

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

/// The derived level of `fixture`.
pub(crate) fn derive(fixture: ProjectedL2Fixture) -> Level {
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
