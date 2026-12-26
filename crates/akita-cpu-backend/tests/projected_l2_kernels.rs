//! Projected L2 norm check kernels against their definitions and the
//! verifier's evaluators.

#[path = "projected_l2_kernels/levels.rs"]
mod levels;

use akita_algebra::poly::multilinear_eval;
use akita_cpu_backend::benchmark_support::{PackedSignedDigits, WitnessCoeffs};
use akita_cpu_backend::projected_l2::{
    add_projection_weights, add_square_set_weights, project_segments, PartCells, ProjectionBoundary,
};
use akita_error::AkitaError;
use akita_params::{ProjectedCells, ProjectedL2Shape, ProjectedSquareSet, SquareSetCells};
use akita_projection::transpose::PreparedTranspose;
use akita_projection::{eval_transpose_at_point, eval_transpose_slab, Projection};
use akita_types::ProjectedL2Terms;
use jolt_field::{Field, Prime128Offset6A23801F as F, Ring};
use levels::{level, odd_parts_level, plane_parts_level, Level};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::ops::Range;

const SEED: [u8; 32] = [0x5e; 32];

fn random_field(rng: &mut StdRng, len: usize) -> Vec<F> {
    (0..len).map(|_| F::from_u64(rng.gen())).collect()
}

/// Whether witness cell `i` lies in `set`, by the definition of its cells.
fn contains(level: &Level, set: &ProjectedSquareSet, i: usize) -> bool {
    let span = set.span();
    span.contains(&i)
        && match set.cells() {
            ProjectedCells::ResponsePlane { plane } => {
                let planes = level
                    .shape
                    .square_set_cells()
                    .find_map(|cells| match cells {
                        SquareSetCells::Plane { planes, .. } => Some(planes),
                        SquareSetCells::Interval(_) => None,
                    })
                    .unwrap();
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
                &WitnessCoeffs::Packed(PackedSignedDigits::from_i8_digits_auto(digits.clone())),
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
                // ⟨λ, Πw⟩ = ⟨Πᵀλ, w⟩ at random λ fixes the image, with the
                // table of Πᵀλ pinned to the verifier's point evaluation.
                for _ in 0..2 {
                    let lambda = random_field(&mut rng, plan.num_outputs());
                    let mut transpose = vec![F::from_u64(0); plan.domain_len()];
                    eval_transpose_slab(&plan, SEED, &lambda, 0, &mut transpose).unwrap();
                    let point = random_field(&mut rng, shape.domain_vars());
                    assert_eq!(
                        multilinear_eval(&transpose, &point).unwrap(),
                        eval_transpose_at_point(&plan, SEED, &lambda, &point).unwrap(),
                        "part {part} at {fold_digits} fold digits"
                    );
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
        &WitnessCoeffs::Packed(PackedSignedDigits::from_i8_digits_auto(digits)),
        &level.shape,
        &projections(&level.shape),
    );
    assert!(
        matches!(&result, Err(AkitaError::InvalidInput(message)) if message.contains("above its cap")),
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

/// The table on the line through the children of pair `pair`, at `t`.
fn line(table: &[F], pair: usize, t: F) -> F {
    table[2 * pair] + t * (table[2 * pair + 1] - table[2 * pair])
}

fn bind(table: &mut Vec<F>, r: F) {
    *table = (0..table.len() / 2)
        .map(|pair| line(table, pair, r))
        .collect();
}

/// The degree-3 polynomial through `values` at `0, 1, 2, 3`, at `r`.
fn interpolate(values: [F; 4], r: F) -> F {
    let nodes = [0u64, 1, 2, 3].map(F::from_u64);
    (0..4)
        .map(|i| {
            let (numerator, denominator) = (0..4)
                .filter(|&j| j != i)
                .fold((F::from_u64(1), F::from_u64(1)), |(n, d), j| {
                    (n * (r - nodes[j]), d * (nodes[i] - nodes[j]))
                });
            values[i] * numerator * denominator.inverse().unwrap()
        })
        .sum()
}

/// A Stage 2 sumcheck over the prover's tables (the square weights, each
/// part's merged projection term `χ_{P_j}·Π_jᵀ(ρ_{Π,j}·λ_j)` in the linear
/// table, and the straddling-pair corrections) meets the verifier: its
/// first round sums to the input claim, every round to the previous
/// round's value, and the last value to the verifier's weights at the
/// bound point. Tables are filled window by window. With plane parts, a
/// part has a boundary at every plane, so many pairs straddle per round,
/// and at sixteen positions enough that the folds split their block reads
/// across threads. With odd parts, edges fall on odd cells and inside
/// layer-zero fibers, a part has a one-cell run, and pairs straddle from the
/// first round on, while layer zero is bound: at `2^16` cells layer zero has
/// radix 16, and at `2^20` radix 256 (`layer_zero_straddle`).
#[test]
fn stage2_rounds_match_the_verifier_terms() {
    let mut rng = StdRng::seed_from_u64(5);
    for (label, level, layer_zero_straddle) in [
        ("one plane", level(4, 1), None),
        ("two planes", level(4, 2), None),
        ("plane parts", plane_parts_level(4), None),
        ("plane parts, many edges", plane_parts_level(16), None),
        ("odd parts, radix 16", odd_parts_level(4), Some(16)),
        ("odd parts, radix 256", odd_parts_level(4096), Some(256)),
    ] {
        let shape = &level.shape;
        let len = 1 << shape.domain_vars();
        let projections = projections(shape);
        let digits = witness(&level, &mut rng, true);
        let message = project_segments(
            &WitnessCoeffs::Packed(PackedSignedDigits::from_i8_digits_auto(digits.clone())),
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
        let mut quadratic = square_set_table(shape, square_batching);
        let negated: Vec<F> = square_batching.iter().map(|&rho| -rho).collect();
        let mut linear = square_set_table(shape, &negated);
        let parts: Vec<PartCells> = (0..shape.parts().len())
            .map(|part| PartCells::new(shape, part).unwrap())
            .collect();
        let mut lambda_rest = lambda.as_slice();
        let scaled: Vec<Vec<F>> = (0..parts.len())
            .map(|part| {
                let (part_lambda, rest) = lambda_rest.split_at(shape.parts()[part].outputs());
                lambda_rest = rest;
                part_lambda
                    .iter()
                    .map(|&challenge| challenge * projection_batching[part])
                    .collect()
            })
            .collect();
        let prepared: Vec<_> = projections
            .iter()
            .zip(&scaled)
            .map(|(projection, lambda)| PreparedTranspose::new(projection, lambda).unwrap())
            .collect();
        for (prepared, part) in prepared.iter().zip(&parts) {
            for window in windows(len) {
                let start = window.start;
                add_projection_weights(prepared, part, start, &mut linear[window]).unwrap();
            }
        }
        let mut boundaries: Vec<_> = prepared
            .iter()
            .zip(&parts)
            .map(|(prepared, part)| ProjectionBoundary::new(prepared, part).unwrap())
            .collect();
        let mut w: Vec<F> = (0..len)
            .map(|x| {
                digits
                    .get(x)
                    .map_or(F::from_u64(0), |&d| F::from_i64(d.into()))
            })
            .collect();

        if let Some(radix) = layer_zero_straddle {
            assert_eq!(projections[0].plan().radices()[0], radix, "{label}");
            let first_round: usize = boundaries.iter().map(|b| b.pairs().len()).sum();
            assert!(first_round > 0, "{label}");
        }

        let mut claim = terms.claim();
        let mut point = Vec::with_capacity(shape.domain_vars());
        let mut straddled = 0;
        for _ in 0..shape.domain_vars() {
            let round: [F; 4] = std::array::from_fn(|t| {
                let t = F::from_u64(t as u64);
                let dense: F = (0..linear.len() / 2)
                    .map(|pair| {
                        let w = line(&w, pair, t);
                        line(&linear, pair, t) * w
                            + line(&quadratic, pair, t) * w * (w + F::from_u64(1))
                    })
                    .sum();
                let corrections: F = boundaries
                    .iter()
                    .flat_map(ProjectionBoundary::pairs)
                    .map(|pair| pair.correction(t) * line(&w, pair.pair, t))
                    .sum();
                dense + corrections
            });
            assert_eq!(round[0] + round[1], claim, "{label}");
            straddled += boundaries.iter().map(|b| b.pairs().len()).sum::<usize>();
            let r = F::from_u64(rng.gen());
            claim = interpolate(round, r);
            point.push(r);
            for table in [&mut linear, &mut quadratic, &mut w] {
                bind(table, r);
            }
            for boundary in &mut boundaries {
                boundary.bind(r).unwrap();
            }
        }
        assert!(straddled > 0, "{label}");

        let weights = terms.weights_at(&point).unwrap();
        assert_eq!(quadratic[0], weights.quadratic, "{label}");
        let corrections: F = boundaries
            .iter()
            .map(|boundary| boundary.final_correction().unwrap())
            .sum();
        assert_eq!(linear[0] + corrections, weights.linear, "{label}");
        let w = w[0];
        assert_eq!(
            claim,
            weights.linear * w + weights.quadratic * w * (w + F::from_u64(1)),
            "{label}"
        );
    }
}
