//! Projected L2 norm check kernels against their definitions and the
//! verifier's evaluators.

#[path = "projected_l2_kernels/levels.rs"]
mod levels;

use akita_algebra::poly::multilinear_eval;
use akita_cpu_backend::benchmark_support::{PackedSignedDigits, WitnessCoeffs};
use akita_cpu_backend::projected_l2::{
    add_projection_window, add_square_set_weights, project_parts, shift_field_planes, PartCells,
    ProjectionBoundary,
};
use akita_error::AkitaError;
use akita_params::test_fixtures::{projected_l2_relation_geometry, ProjectedL2Fixture};
use akita_params::{
    choose_response_shift, FoldPredecessor, FoldProofShape, GadgetDigits, ProjectedCells,
    ProjectedL2Shape, ProjectedSquareSet, SquareSetCells, WitnessCoeffBound,
};
use akita_projection::transpose::PreparedTranspose;
use akita_projection::{eval_transpose_at_point, Projection, TransposeEvaluator};
use akita_types::{ProjectedL2LevelShifts, ProjectedL2Message, ProjectedL2Terms};
use jolt_field::{Field, Prime128Offset6A23801F as F, Ring};
use levels::{derive, level, odd_parts_level, plane_parts_level, Level};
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

/// Checks `message` against its definitions over the witness `cells`: each
/// square sum is its set's sum of squares, and each image is `Π·w`.
fn assert_message_matches_its_definitions(
    level: &Level,
    cells: &[i32],
    message: &ProjectedL2Message,
    rng: &mut StdRng,
    context: &str,
) {
    let shape = &level.shape;
    for (set, &sum) in shape.square_sets().iter().zip(&message.square_sums) {
        let expected: u128 = set
            .span()
            .filter(|&i| contains(level, set, i))
            .map(|i| u128::from(cells[i].unsigned_abs()).pow(2))
            .sum();
        assert_eq!(sum, expected, "{:?} {context}", set.cells());
    }
    for (part, image) in message.images.iter().enumerate() {
        let plan = shape.projection_plan(part).unwrap();
        let mut part_cells = vec![F::from_u64(0); plan.domain_len()];
        for set in shape.square_sets().iter().filter(|set| set.part() == part) {
            for i in set.span().filter(|&i| contains(level, set, i)) {
                part_cells[i] = F::from_i64(i64::from(cells[i]));
            }
        }
        // ⟨λ, Πw⟩ = ⟨Πᵀλ, w⟩ at random λ fixes the image, with the table of
        // Πᵀλ pinned to the verifier's point evaluation.
        for _ in 0..2 {
            let lambda = random_field(rng, plan.num_outputs());
            let mut transpose = vec![F::from_u64(0); plan.domain_len()];
            TransposeEvaluator::from_seed(plan, SEED, &lambda)
                .and_then(|mut eval| eval.eval_slab(0, &mut transpose))
                .unwrap();
            let point = random_field(rng, shape.domain_vars());
            assert_eq!(
                multilinear_eval(&transpose, &point).unwrap(),
                eval_transpose_at_point(&plan, SEED, &lambda, &point).unwrap(),
                "part {part} {context}"
            );
            let projected: F = lambda
                .iter()
                .zip(&image.y)
                .map(|(&l, &y)| l * F::from_i64(y))
                .sum();
            let adjoint: F = transpose
                .iter()
                .zip(&part_cells)
                .map(|(&v, &w)| v * w)
                .sum();
            assert_eq!(projected, adjoint, "part {part} {context}");
        }
    }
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
            let message = project_parts(
                &WitnessCoeffs::Packed(PackedSignedDigits::from_i8_digits_auto(digits.clone())),
                shape,
                &projections,
                None,
            )
            .unwrap()
            .expect("an honest image passes its plan");
            let cells: Vec<i32> = digits.iter().map(|&digit| digit.into()).collect();
            assert_message_matches_its_definitions(
                &level,
                &cells,
                &message,
                &mut rng,
                &format!("at {fold_digits} fold digits"),
            );
        }
    }
}

/// An `I16` store projects at the `i16` extremes, `±(2^15 − 1)` and
/// `−2^15`, on a level whose part bound reaches past them: a response cap of
/// `2^34` over a predecessor bound of `2^12`.
#[test]
fn an_i16_store_projects_at_the_cell_extremes() {
    let cap = 1u128 << 34;
    let fixture = ProjectedL2Fixture::with_form(4, 1, |fixture| {
        let mut stored = fixture.stored();
        stored.response_acceptance_cap = cap;
        stored.pieces[0].cap = cap;
        stored
    });
    let shape = FoldProofShape::derive(
        &fixture.lp,
        &fixture.opening,
        1,
        projected_l2_relation_geometry(&fixture.lp, &fixture.opening),
        FoldPredecessor::Level(WitnessCoeffBound::Closed(1 << 12)),
        None,
    )
    .unwrap()
    .projected_l2()
    .unwrap()
    .clone();
    let level = Level {
        shape,
        witness_len: fixture.witness_len,
    };
    assert!(level.shape.parts()[0].cell_abs_bound() >= 1 << 15);
    let response = level
        .shape
        .square_sets()
        .iter()
        .find(|set| set.cells() == ProjectedCells::Response)
        .unwrap();
    let mut cells = vec![0i16; level.witness_len];
    for (i, cell) in response.span().zip([i16::MAX, -i16::MAX, i16::MIN]) {
        cells[i] = cell;
    }
    let message = project_parts(
        &WitnessCoeffs::from_i16_coeffs(cells.clone()),
        &level.shape,
        &projections(&level.shape),
        None,
    )
    .unwrap()
    .expect("an honest image passes its plan");
    let cells: Vec<i32> = cells.into_iter().map(i32::from).collect();
    assert_message_matches_its_definitions(
        &level,
        &cells,
        &message,
        &mut StdRng::seed_from_u64(5),
        "at the i16 extremes",
    );
}

/// On a shifted level the message carries each response plane's digit sum
/// and passes the shifted checks, and the projection refuses a shift that
/// differs from the level's.
#[test]
fn a_shifted_level_sends_each_planes_digit_sum() {
    // Two fold digits, each plane one square set at its shifted cap.
    let shifted = derive(ProjectedL2Fixture::with_form(4, 2, |fixture| {
        fixture.stored_shifted_planes()
    }));
    let shape = &shifted.shape;
    let radix = 1i64 << ProjectedL2Fixture::RESPONSE_LOG_BASIS;
    // Responses across `[−200, 200]`, within the level's response bound.
    let z: Vec<i64> = (0..512).map(|j| (j * 37 % 401) - 200).collect();
    let shift = choose_response_shift(
        &z,
        GadgetDigits::new(ProjectedL2Fixture::RESPONSE_LOG_BASIS, 2),
    )
    .unwrap();
    assert_ne!(shift, 0);
    // Balanced digits of `z + T`: the low digit in `[−B/2, B/2)` and the
    // carry on top.
    let planes: Vec<[i16; 2]> = z
        .iter()
        .map(|&c| {
            let c = c + i64::try_from(shift).unwrap();
            let low = (c + radix / 2).rem_euclid(radix) - radix / 2;
            [low, (c - low) / radix].map(|digit| i16::try_from(digit).unwrap())
        })
        .collect();
    let mut cells = vec![0i16; shifted.witness_len];
    let mut expected = [0i128; 2];
    for set in shape.square_sets() {
        let ProjectedCells::ResponsePlane { plane } = set.cells() else {
            continue;
        };
        let plane = plane as usize;
        let span = set.span().filter(|&i| contains(&shifted, set, i));
        for (i, digits) in span.zip(&planes) {
            cells[i] = digits[plane];
            expected[plane] += i128::from(digits[plane]);
        }
    }
    let coeffs = WitnessCoeffs::from_i16_coeffs(cells.clone());
    let message = project_parts(&coeffs, shape, &projections(shape), Some(shift))
        .unwrap()
        .expect("an honest image passes its plan");
    assert_eq!(message.linear_sums, expected);
    let cells: Vec<i32> = cells.into_iter().map(i32::from).collect();
    assert_message_matches_its_definitions(
        &shifted,
        &cells,
        &message,
        &mut StdRng::seed_from_u64(9),
        "on a shifted level",
    );

    let unshifted = project_parts(&coeffs, shape, &projections(shape), None);
    assert!(
        matches!(&unshifted, Err(AkitaError::InvalidInput(message)) if message.contains("shift")),
        "{unshifted:?}"
    );
    let plain = level(4, 2);
    let digits = witness(&plain, &mut StdRng::seed_from_u64(4), true);
    let refused = project_parts(
        &WitnessCoeffs::Packed(PackedSignedDigits::from_i8_digits_auto(digits)),
        &plain.shape,
        &projections(&plain.shape),
        Some(0),
    );
    assert!(
        matches!(&refused, Err(AkitaError::InvalidInput(message)) if message.contains("shift")),
        "{refused:?}"
    );
}

/// Balanced digits of radix `2^log_basis` of `value`, the top one holding
/// the rest.
fn balanced_digits(mut value: i64, depth: usize, log_basis: u32) -> Vec<i8> {
    let radix = 1i64 << log_basis;
    let mut out = Vec::with_capacity(depth);
    for _ in 0..depth - 1 {
        let digit = (value + radix / 2).rem_euclid(radix) - radix / 2;
        out.push(i8::try_from(digit).unwrap());
        value = (value - digit) / radix;
    }
    out.push(i8::try_from(value).unwrap());
    out
}

/// Shifts the balanced digits of `values` at `depth` planes of radix
/// `2^log_basis` ([`shift_field_planes`]), `values.len()` a multiple of
/// four, and checks that each scalar's shifted digits recompose `x + T` for
/// the returned shift `T`, every lower digit is balanced, and every lower
/// plane's square sum is within its mean over the shift, `n·(b² + 2)/12`.
/// Returns `T` and each scalar's unshifted and shifted top digits.
fn shift_balanced_values(values: &[i64], depth: usize, log_basis: u32) -> (i64, Vec<(i8, i8)>) {
    const D: usize = 4;
    let radix = 1i64 << log_basis;
    let groups = values.len() / D;
    let mut planes = vec![[0i8; D]; groups * depth];
    for (scalar, &value) in values.iter().enumerate() {
        let (group, lane) = (scalar / D, scalar % D);
        for (plane, digit) in balanced_digits(value, depth, log_basis)
            .into_iter()
            .enumerate()
        {
            planes[group * depth + plane][lane] = digit;
        }
    }
    let unshifted = planes.clone();
    let shift: F = shift_field_planes(&mut planes, depth, log_basis).unwrap();
    let recomposed = |planes: &[[i8; D]], scalar: usize| {
        let (group, lane) = (scalar / D, scalar % D);
        (0..depth).rev().fold(0i64, |acc, plane| {
            acc * radix + i64::from(planes[group * depth + plane][lane])
        })
    };
    let integer_shift = recomposed(&planes, 0) - values[0];
    assert_eq!(F::from_i64(integer_shift), shift);
    for (scalar, value) in values.iter().enumerate() {
        assert_eq!(recomposed(&planes, scalar), value + integer_shift);
    }
    let mean =
        (u64::try_from(groups * D).unwrap() * (radix * radix + 2).unsigned_abs()).div_ceil(12);
    for plane in 0..depth - 1 {
        let squares: u64 = (0..groups)
            .flat_map(|group| planes[group * depth + plane])
            .map(|digit| {
                assert!((-radix / 2..radix / 2).contains(&i64::from(digit)));
                u64::from(digit.unsigned_abs()).pow(2)
            })
            .sum();
        assert!(squares <= mean, "plane {plane}: {squares} > {mean}");
    }
    let tops = (0..values.len())
        .map(|scalar| {
            let top = (scalar / D) * depth + depth - 1;
            (unshifted[top][scalar % D], planes[top][scalar % D])
        })
        .collect();
    (integer_shift, tops)
}

/// Under a top-carry shift every top digit moves by at most one.
#[test]
fn shifted_field_planes_recompose_the_shifted_values_within_their_envelope() {
    let (depth, log_basis) = (5, 3);
    let radix = 1i64 << log_basis;
    let mut rng = StdRng::seed_from_u64(9);
    let values: Vec<i64> = (0..37 * 4)
        .map(|_| rng.gen_range(-3 * radix.pow(4)..3 * radix.pow(4)))
        .collect();
    let (shift, tops) = shift_balanced_values(&values, depth, log_basis);
    assert_ne!(shift, 0);
    for (unshifted, shifted) in tops {
        assert!((i16::from(shifted) - i16::from(unshifted)).abs() <= 1);
    }
}

/// Values within the top digit's weight `M = b^{δ − 1}`, the extremes `±M`
/// and a cluster of half-radix residues among them, leave a carry in
/// `{−1, 0, 1}` in the top plane: the carry-plane shift.
#[test]
fn a_carry_plane_holds_the_last_carry_of_values_within_its_weight() {
    let (depth, log_basis) = (5, 3);
    let weight = (1i64 << log_basis).pow(4);
    let mut rng = StdRng::seed_from_u64(10);
    let mut values = vec![weight, -weight, weight - 4, 4 - weight];
    values.extend((0..64).map(|i| 8 * (i - 32) + 4));
    values.extend((0..36 * 4).map(|_| rng.gen_range(-weight..=weight)));
    let (shift, tops) = shift_balanced_values(&values, depth, log_basis);
    assert_ne!(shift, 0);
    for (_, shifted) in tops {
        assert!((-1..=1).contains(&shifted), "{shifted}");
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
    let result = project_parts(
        &WitnessCoeffs::Packed(PackedSignedDigits::from_i8_digits_auto(digits)),
        &level.shape,
        &projections(&level.shape),
        None,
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
/// part's merged part-image term `χ_{P_j}·Π_jᵀ(ρ_{Π,j}·λ_j)` in the linear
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
        let message = project_parts(
            &WitnessCoeffs::Packed(PackedSignedDigits::from_i8_digits_auto(digits.clone())),
            shape,
            &projections,
            None,
        )
        .unwrap()
        .expect("an honest image passes its plan");
        let lambda = random_field(&mut rng, shape.image_challenges());
        let batching = random_field(&mut rng, shape.stage2_batching_coefficients());
        let seeds = vec![SEED; shape.parts().len()];
        let terms = ProjectedL2Terms::new(
            shape,
            &seeds,
            &message,
            &ProjectedL2LevelShifts::default(),
            &lambda,
            &batching,
        )
        .unwrap();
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
            let mut evaluator = prepared.evaluator();
            for window in windows(len) {
                let start = window.start;
                add_projection_window(&mut evaluator, part, start, &mut linear[window]).unwrap();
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
