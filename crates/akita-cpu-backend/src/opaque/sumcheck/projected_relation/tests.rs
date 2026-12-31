//! The projected-L2 Stage 2 prover against the verifier's weights.

#[path = "../../../../tests/projected_l2_kernels/levels.rs"]
mod levels;

use super::*;
use crate::opaque::relation_weights::RelationWeightFactorization;
use crate::opaque::sumcheck::relation_range_image::opening_trace_fixture;
use crate::projected_l2::project_parts;
use crate::sources::packed_digits::PackedSignedDigits;
use akita_algebra::offset_eq::OffsetEqWindow;
use akita_params::test_fixtures::ProjectedL2Fixture;
use akita_types::{ProjectedL2LevelShifts, ProjectedL2Terms};
use jolt_field::{One, Prime128Offset6A23801F as F, Zero};
use levels::{derive, level, odd_parts_level, plane_parts_level, Level};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

const SEED: [u8; 32] = [0x3c; 32];

fn random_field(rng: &mut StdRng, len: usize) -> Vec<F> {
    (0..len).map(|_| F::from_u64(rng.gen())).collect()
}

/// The multilinear extension of `table` at `point`, binding its lowest
/// variable first.
fn extension_at(table: &[F], point: &[F]) -> F {
    let mut table = table.to_vec();
    for &r in point {
        table = table
            .chunks_exact(2)
            .map(|pair| pair[0] + r * (pair[1] - pair[0]))
            .collect();
    }
    table[0]
}

/// The relation part of a test level: its dense table, and how the prover
/// receives it.
enum Relation {
    Reduced,
    Factored,
}

/// Which term, if any, sets the extent of a test level's tables short of
/// its domain.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Trim {
    /// The opening and relation terms cover the domain.
    Full,
    /// One sparse weight lies past every other term.
    Sparse,
    /// The relation lanes reach furthest, past the witness.
    Relation,
    /// The opening's live lanes reach furthest, past the witness.
    Opening,
}

/// Run the prover over every round of `level` with an honest witness, a
/// random relation table in the form `relation`, evaluation-trace opening
/// terms, sparse linear weights and a compression check, and on a shifted
/// level the response shift `shift`, and compare its last round with the
/// verifier's weights at the bound point.
///
/// Short of [`Trim::Full`] the relation lanes vanish from an odd lane on,
/// the opening terms cover fewer lanes than the domain, and the sparse
/// weights and the compression check stay inside the witness; `trim` names
/// the term that reaches furthest, and the prover's tables stop at its
/// extent padded to four cells, so they halve through odd lengths.
fn prove_level(
    level: &Level,
    relation: Relation,
    shift: Option<i128>,
    trim: Trim,
    rng: &mut StdRng,
) {
    let shape = &level.shape;
    let domain_len = 1usize << shape.domain_vars();
    // Small projected cells keep every square sum below its cap and every
    // image within its plan.
    let digits: Vec<i8> = (0..level.witness_len)
        .map(|_| rng.gen_range(-1..=1))
        .collect();
    let projections: Vec<Projection> = (0..shape.parts().len())
        .map(|part| Projection::sample(shape.projection_plan(part).unwrap(), SEED))
        .collect();
    let coeffs = WitnessCoeffs::Packed(PackedSignedDigits::from_i8_digits_auto(digits.clone()));
    let message = project_parts(&coeffs, shape, &projections, shift)
        .unwrap()
        .expect("an honest image passes its plan");
    let lambda = random_field(rng, shape.image_challenges());
    let batching = random_field(rng, shape.stage2_batching_coefficients());
    let seeds = vec![SEED; shape.parts().len()];
    let shifts = ProjectedL2LevelShifts {
        response: shift,
        ..ProjectedL2LevelShifts::default()
    };
    let terms =
        ProjectedL2Terms::new(shape, &seeds, &message, &shifts, &lambda, &batching).unwrap();

    let coefficients = 16;
    let alpha = random_field(rng, coefficients);
    let mut lanes = random_field(rng, domain_len / coefficients);
    let witness_lanes = level.witness_len.div_ceil(coefficients);
    let (live_lanes, relation_end) = match trim {
        Trim::Full => (lanes.len(), lanes.len()),
        Trim::Sparse => (lanes.len() * 3 / 8, (lanes.len() * 3 / 16) | 1),
        Trim::Relation => ((witness_lanes / 2).max(8), (witness_lanes + 3) | 1),
        Trim::Opening => (witness_lanes + 5, (witness_lanes / 2) | 1),
    };
    assert!(live_lanes.max(relation_end) <= lanes.len());
    lanes[relation_end..].fill(F::zero());
    let relation_table: Vec<F> = (0..domain_len)
        .map(|cell| lanes[cell / coefficients] * alpha[cell % coefficients])
        .collect();
    let ordinary = match relation {
        Relation::Reduced => RelationWeightDescription::ReducedEvaluations {
            evaluations: relation_table.clone(),
            live_len: level.witness_len,
        },
        Relation::Factored => RelationWeightDescription::QuotientFactored(
            RelationWeightFactorization::new(alpha, lanes).unwrap(),
        ),
    };
    let reach = if trim == Trim::Full {
        domain_len
    } else {
        level.witness_len
    };
    let mut sparse: Vec<(usize, F)> = (0..9)
        .map(|_| (rng.gen_range(0..reach), F::from_u64(rng.gen())))
        .collect();
    let binary = PreparedCompressionBinaryTerm {
        intervals: vec![5..40, reach / 2 + 3..reach / 2 + 70],
        point: random_field(rng, shape.domain_vars()),
        batching: F::from_u64(rng.gen()),
    };
    let (opening, opening_table) = opening_trace_fixture::<F>(live_lanes, coefficients);
    let sparse_end = (trim == Trim::Sparse).then(|| {
        let last = (level.witness_len.max(live_lanes * coefficients) + 37) | 1;
        assert!(last + 1 < domain_len);
        sparse.push((last, F::from_u64(rng.gen())));
        last + 1
    });
    let opening_at = |cell: usize| opening_table.get(cell).copied().unwrap_or(F::zero());
    // `ω₀`: `−T·μ_Z`, with `μ_Z` the inverse of the response planes' weight
    // sum, times the relation and opening weights on the response cells.
    let mut public_table = vec![F::zero(); domain_len];
    if let Some(shift) = shift {
        let weight_sum = F::from_u128(shape.response_shift().unwrap().weight_sum());
        let scale = -(F::from_i128(shift) * weight_sum.inverse().unwrap());
        assert_eq!(terms.response_shift_scale(), Some(&scale));
        let response = shape
            .square_set_cells()
            .find_map(|cells| match cells {
                SquareSetCells::Plane { span, .. } => Some(span),
                SquareSetCells::Interval(_) => None,
            })
            .unwrap();
        for cell in response {
            public_table[cell] = scale * (relation_table[cell] + opening_at(cell));
        }
    }
    let mut linear_table = relation_table;
    for (cell, &weight) in opening_table.iter().enumerate() {
        linear_table[cell] += weight;
    }
    for &(cell, weight) in &sparse {
        linear_table[cell] += weight;
    }
    let mut binary_table = vec![F::zero(); domain_len];
    let equality = OffsetEqWindow::new(&binary.point).unwrap();
    for cell in binary.intervals.iter().flat_map(Clone::clone) {
        binary_table[cell] = binary.batching * equality.eval(cell);
    }
    let w: Vec<F> = (0..domain_len)
        .map(|cell| {
            digits
                .get(cell)
                .map_or(F::zero(), |&d| F::from_i64(d.into()))
        })
        .collect();
    let norm_check = terms.norm_check::<F>();
    let input_claim = (0..domain_len)
        .map(|x| public_table[x] + w[x] * (linear_table[x] + binary_table[x] * (w[x] + F::one())))
        .sum::<F>()
        + norm_check.claim();

    let weights = CompiledStage2Weights {
        response_norm: None,
        ordinary,
        linear: sparse,
        public: Vec::new(),
        recomposed_et: None,
        binary: Some(binary),
    };
    let mut prover = ProjectedRelationProver::new(
        coeffs,
        domain_len,
        weights,
        opening,
        ProjectedL2NormCheckInputs {
            shape,
            terms: &terms,
            projections: &projections,
        },
        input_claim,
    )
    .unwrap();
    if trim != Trim::Full {
        let len = prover.linear.len;
        assert!(
            len < domain_len && !len.is_power_of_two(),
            "the trimmed tables stop short"
        );
        let reached = match trim {
            Trim::Relation => relation_end * coefficients,
            Trim::Opening => live_lanes * coefficients,
            Trim::Sparse => sparse_end.expect("sparse fixture"),
            Trim::Full => unreachable!("full tables are not trimmed"),
        };
        assert_eq!(
            len,
            reached.next_multiple_of(4),
            "the furthest term sets the tables' extent"
        );
    }
    let mut claim = input_claim;
    let mut point = Vec::with_capacity(shape.domain_vars());
    for _ in 0..prover.num_rounds() {
        let polynomial = prover.round_polynomial(claim).unwrap();
        assert!(polynomial.coefficients().len() <= 4);
        let r = F::from_u64(rng.gen());
        claim = polynomial.evaluate(r);
        prover.bind(r).unwrap();
        point.push(r);
    }

    let projected = norm_check.weights_at(&point).unwrap();
    let w_at = extension_at(&w, &point);
    let linear = extension_at(&linear_table, &point) + projected.linear;
    let quadratic = extension_at(&binary_table, &point) + projected.quadratic;
    assert_eq!(prover.final_w_eval().unwrap(), w_at);
    assert_eq!(
        claim,
        extension_at(&public_table, &point) + w_at * (linear + quadratic * (w_at + F::one())),
        "the last round meets the verifier's weights"
    );
    assert_eq!(prover.expected_final_claim().unwrap(), claim);
}

/// The prover's rounds end at the verifier's weights on levels of one part,
/// of two parts with a boundary at every plane and of two parts whose edges
/// fall inside layer-zero fibers, with the relation table reduced and
/// factored. A level whose witness ends a whole fill
/// window or more below its domain has round-0 windows with no live cell.
#[test]
fn stage2_rounds_end_at_the_verifier_weights() {
    let mut rng = StdRng::seed_from_u64(17);
    let levels = [
        level(4, 1),
        level(4, 2),
        plane_parts_level(16),
        odd_parts_level(4),
    ];
    assert!(levels
        .iter()
        .any(|level| level.witness_len + FILL_WINDOW <= 1 << level.shape.domain_vars()));
    for level in levels {
        prove_level(&level, Relation::Reduced, None, Trim::Full, &mut rng);
        prove_level(&level, Relation::Factored, None, Trim::Full, &mut rng);
    }
}

/// On a level whose response is shifted by a nonzero `T`, the rounds end at
/// the verifier's weights with the public weight `ω₀` at the bound point,
/// the relation table reduced and factored, and with trimmed tables.
#[test]
fn stage2_rounds_of_a_shifted_level_end_at_the_verifier_weights() {
    let mut rng = StdRng::seed_from_u64(23);
    let level = derive(ProjectedL2Fixture::with_form(
        4,
        2,
        ProjectedL2Fixture::stored_shifted_planes,
    ));
    assert!(level.shape.response_shift().is_some());
    prove_level(&level, Relation::Factored, Some(-37), Trim::Full, &mut rng);
    prove_level(&level, Relation::Reduced, Some(-37), Trim::Full, &mut rng);
    prove_level(
        &level,
        Relation::Factored,
        Some(-37),
        Trim::Sparse,
        &mut rng,
    );
}

/// With every weight short of the domain, the prover's tables stop at the
/// furthest term's extent padded to four cells, whether a sparse weight,
/// the relation lanes or the opening sets it, and the rounds still end at
/// the verifier's weights, the relation table reduced and factored.
#[test]
fn stage2_rounds_of_trimmed_tables_end_at_the_verifier_weights() {
    let mut rng = StdRng::seed_from_u64(29);
    for level in [level(4, 2), odd_parts_level(4)] {
        for trim in [Trim::Sparse, Trim::Relation, Trim::Opening] {
            prove_level(&level, Relation::Factored, None, trim, &mut rng);
            prove_level(&level, Relation::Reduced, None, trim, &mut rng);
        }
    }
}
