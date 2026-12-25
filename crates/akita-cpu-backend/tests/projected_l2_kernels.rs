//! Projected L2 norm check kernels against their definitions and the
//! verifier's evaluators.

#[path = "projected_l2_kernels/levels.rs"]
mod levels;

use akita_algebra::EqPolynomial;
use akita_cpu_backend::benchmark_support::PackedSignedDigits;
use akita_cpu_backend::projected_l2::{
    add_square_set_weights, fill_projection_transpose, project_segments,
};
use akita_error::AkitaError;
use akita_params::{ProjectedCells, ProjectedL2Shape, ProjectedSquareSet};
use akita_projection::{eval_transpose_slab, Projection};
use akita_types::ProjectedL2Terms;
use jolt_field::{Prime128Offset6A23801F as F, Ring};
use levels::{level, Level};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::ops::Range;

const SEED: [u8; 32] = [0x5e; 32];

fn random_field(rng: &mut StdRng, len: usize) -> Vec<F> {
    (0..len).map(|_| F::from_u64(rng.gen())).collect()
}

/// `MLE(table)(r)` by direct summation against the equality table.
fn mle(table: &[F], r: &[F]) -> F {
    EqPolynomial::evals(r)
        .unwrap()
        .iter()
        .zip(table)
        .map(|(&eq, &value)| eq * value)
        .sum()
}

/// Whether witness cell `i` lies in `set`, by the definition of its cells.
fn contains(level: &Level, set: &ProjectedSquareSet, i: usize) -> bool {
    let span = set.span();
    span.contains(&i)
        && match set.cells() {
            ProjectedCells::ResponsePlane { plane } => {
                let planes = level.shape.response_planes();
                (i - span.start) / planes.width() % planes.count() == plane as usize
            }
            ProjectedCells::Response | ProjectedCells::Opening | ProjectedCells::InnerImage => true,
        }
}

fn projections(shape: &ProjectedL2Shape) -> Vec<Projection> {
    (0..shape.parts().len())
        .map(|part| Projection::sample(shape.projection_plan(part).unwrap(), SEED))
        .collect()
}

/// A witness whose projected cells sit at `±bound` of their set, the largest
/// magnitude within the part's cell bound that keeps every square sum at or
/// below its cap; or, with `random`, anywhere in `[−bound, bound]`. Cells
/// outside every set take any `i8`.
fn witness(level: &Level, rng: &mut StdRng, random: bool) -> Vec<i8> {
    let sets = level.shape.square_sets();
    let bounds: Vec<(i8, i8)> = sets
        .iter()
        .map(|set| {
            let cells = set.span().filter(|&i| contains(level, set, i)).count() as u128;
            let cell_bound = level.shape.parts()[set.part()].cell_abs_bound();
            let bound = (set.cap() / cells).isqrt().min(cell_bound.into()).min(128) as i16;
            (-bound as i8, bound.min(127) as i8)
        })
        .collect();
    (0..level.witness_len)
        .map(|i| {
            let Some(set) = (0..sets.len()).find(|&set| contains(level, &sets[set], i)) else {
                return rng.gen();
            };
            let (negative, bound) = bounds[set];
            match (random, i % 2) {
                (true, _) => rng.gen_range(negative..=bound),
                (false, 0) => negative,
                (false, _) => bound,
            }
        })
        .collect()
}

#[test]
fn images_and_square_sums_match_their_definitions() {
    let mut rng = StdRng::seed_from_u64(11);
    for fold_digits in [1, 2] {
        let level = level(4, fold_digits);
        let shape = &level.shape;
        let projections = projections(shape);
        for random in [true, false] {
            let digits = witness(&level, &mut rng, random);
            let message = project_segments(
                &PackedSignedDigits::from_i8_digits_auto(digits.clone()),
                shape,
                &projections,
            )
            .unwrap()
            .expect("an honest image passes its plan");

            for (set, &sum) in shape.square_sets().iter().zip(&message.square_sums) {
                let expected: u128 = set
                    .span()
                    .filter(|&i| contains(&level, set, i))
                    .map(|i| u128::from(digits[i].unsigned_abs()).pow(2))
                    .sum();
                assert_eq!(
                    sum,
                    expected,
                    "{:?} at {fold_digits} fold digits",
                    set.cells()
                );
            }
            for (part, image) in message.images.iter().enumerate() {
                let plan = shape.projection_plan(part).unwrap();
                let mut cells = vec![F::from_u64(0); plan.domain_len()];
                for set in shape.square_sets().iter().filter(|set| set.part() == part) {
                    for i in set.span().filter(|&i| contains(&level, set, i)) {
                        cells[i] = F::from_i64(i64::from(digits[i]));
                    }
                }
                // ⟨λ, Πw⟩ = ⟨Πᵀλ, w⟩ at random λ fixes the image.
                for _ in 0..2 {
                    let lambda = random_field(&mut rng, plan.num_outputs());
                    let mut transpose = vec![F::from_u64(0); plan.domain_len()];
                    eval_transpose_slab(&plan, SEED, &lambda, 0, &mut transpose).unwrap();
                    let projected: F = lambda
                        .iter()
                        .zip(&image.y)
                        .map(|(&l, &y)| l * F::from_i64(y))
                        .sum();
                    let adjoint: F = transpose.iter().zip(&cells).map(|(&v, &w)| v * w).sum();
                    assert_eq!(
                        projected, adjoint,
                        "part {part} at {fold_digits} fold digits"
                    );
                }
            }
        }
    }
}

#[test]
fn a_square_sum_above_its_cap_is_rejected() {
    let level = level(4, 1);
    let mut digits = witness(&level, &mut StdRng::seed_from_u64(3), false);
    let opening = level
        .shape
        .square_sets()
        .iter()
        .find(|set| set.cells() == ProjectedCells::Opening)
        .unwrap();
    digits[opening.span()].fill(5);
    let result = project_segments(
        &PackedSignedDigits::from_i8_digits_auto(digits),
        &level.shape,
        &projections(&level.shape),
    );
    assert!(
        matches!(result, Err(AkitaError::InvalidInput(_))),
        "{result:?}"
    );
}

/// Splits of a `len`-cell domain into windows off every alignment.
fn windows(len: usize) -> [Range<usize>; 3] {
    [0..777, 777..len / 2 + 333, len / 2 + 333..len]
}

/// The table of `Σ_σ coefficients[σ]·χ_σ`, filled window by window.
fn square_set_table(shape: &ProjectedL2Shape, coefficients: &[F]) -> Vec<F> {
    let len = 1 << shape.domain_vars();
    let mut table = vec![F::from_u64(0); len];
    for window in windows(len) {
        let start = window.start;
        add_square_set_weights(shape, coefficients, start, &mut table[window]).unwrap();
    }
    table
}

/// The prover's Stage 2 tables (the square weights, each part's indicator
/// and `Π_jᵀ(ρ_{Π,j}·λ_j)`) evaluate to the verifier's weights at a random
/// point, and with the message of an honest witness they sum to the
/// verifier's input claim.
#[test]
fn stage2_tables_match_the_verifier_terms() {
    let mut rng = StdRng::seed_from_u64(5);
    for fold_digits in [1, 2] {
        let level = level(4, fold_digits);
        let shape = &level.shape;
        let len = 1 << shape.domain_vars();
        let projections = projections(shape);
        let digits = witness(&level, &mut rng, true);
        let message = project_segments(
            &PackedSignedDigits::from_i8_digits_auto(digits.clone()),
            shape,
            &projections,
        )
        .unwrap()
        .expect("an honest image passes its plan");
        let lambda = random_field(&mut rng, shape.image_challenges());
        let batching = random_field(&mut rng, shape.stage2_batching_coefficients());
        let seeds = vec![SEED; shape.parts().len()];
        let terms = ProjectedL2Terms::new(shape, &seeds, &message, &lambda, &batching).unwrap();
        let terms = terms.norm_check::<F>();

        let (square_batching, projection_batching) = batching.split_at(shape.square_sets().len());
        let quadratic = square_set_table(shape, square_batching);
        let negated: Vec<F> = square_batching.iter().map(|&rho| -rho).collect();
        let square_linear = square_set_table(shape, &negated);
        let mut lambda_rest = lambda.as_slice();
        let products: Vec<(Vec<F>, Vec<F>)> = projections
            .iter()
            .enumerate()
            .map(|(part, projection)| {
                let membership: Vec<F> = shape
                    .square_sets()
                    .iter()
                    .map(|set| F::from_u64(u64::from(set.part() == part)))
                    .collect();
                let (part_lambda, rest) = lambda_rest.split_at(shape.parts()[part].outputs());
                lambda_rest = rest;
                let scaled: Vec<F> = part_lambda
                    .iter()
                    .map(|&challenge| challenge * projection_batching[part])
                    .collect();
                let mut transpose = vec![F::from_u64(0); len];
                for window in windows(len) {
                    let start = window.start;
                    fill_projection_transpose(projection, &scaled, start, &mut transpose[window])
                        .unwrap();
                }
                (square_set_table(shape, &membership), transpose)
            })
            .collect();

        let r = random_field(&mut rng, shape.domain_vars());
        let weights = terms.weights_at(&r).unwrap();
        assert_eq!(
            mle(&quadratic, &r),
            weights.quadratic,
            "{fold_digits} fold digits"
        );
        let linear = mle(&square_linear, &r)
            + products
                .iter()
                .map(|(indicator, transpose)| mle(indicator, &r) * mle(transpose, &r))
                .sum::<F>();
        assert_eq!(linear, weights.linear, "{fold_digits} fold digits");

        let sum: F = (0..len)
            .map(|x| {
                let w = digits
                    .get(x)
                    .map_or(F::from_u64(0), |&digit| F::from_i64(digit.into()));
                let linear = square_linear[x]
                    + products
                        .iter()
                        .map(|(indicator, transpose)| indicator[x] * transpose[x])
                        .sum::<F>();
                linear * w + quadratic[x] * w * (w + F::from_u64(1))
            })
            .sum();
        assert_eq!(sum, terms.claim(), "{fold_digits} fold digits");
    }
}
