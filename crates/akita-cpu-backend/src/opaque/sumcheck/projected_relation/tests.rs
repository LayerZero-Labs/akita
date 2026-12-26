//! The projected-L2 Stage 2 prover against the verifier's weights.

#[path = "../../../../tests/projected_l2_kernels/levels.rs"]
mod levels;

use super::*;
use crate::opaque::relation_weights::RelationWeightFactorization;
use crate::opaque::sumcheck::relation_range_image::opening_trace_fixture;
use crate::projected_l2::project_segments;
use crate::sources::packed_digits::PackedSignedDigits;
use akita_algebra::offset_eq::OffsetEqWindow;
use akita_types::{ProjectedL2LevelShifts, ProjectedL2Terms};
use jolt_field::{One, Prime128Offset6A23801F as F, Zero};
use levels::{level, odd_parts_level, plane_parts_level, Level};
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

/// Run the prover over every round of `level` with an honest witness, a
/// random relation table in the form `relation`, evaluation-trace opening
/// terms, sparse linear weights and a compression check, and compare its last round with the verifier's
/// weights at the bound point.
fn prove_level(level: &Level, relation: Relation, rng: &mut StdRng) {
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
    let message = project_segments(&coeffs, shape, &projections, None)
        .unwrap()
        .expect("an honest image passes its plan");
    let lambda = random_field(rng, shape.image_challenges());
    let batching = random_field(rng, shape.stage2_batching_coefficients());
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

    let coefficients = 16;
    let alpha = random_field(rng, coefficients);
    let lanes = random_field(rng, domain_len / coefficients);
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
    let sparse: Vec<(usize, F)> = (0..9)
        .map(|_| (rng.gen_range(0..domain_len), F::from_u64(rng.gen())))
        .collect();
    let binary = NegativeBinaryTerm {
        intervals: vec![5..40, domain_len / 2 + 3..domain_len / 2 + 70],
        point: random_field(rng, shape.domain_vars()),
        batching: F::from_u64(rng.gen()),
    };
    let (opening, opening_table) =
        opening_trace_fixture::<F>(domain_len / coefficients, coefficients);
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
        .map(|x| w[x] * (linear_table[x] + binary_table[x] * (w[x] + F::one())))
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
        ProjectedL2Stage2 {
            shape,
            terms: &terms,
            projections: &projections,
        },
        input_claim,
    )
    .unwrap();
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
        w_at * (linear + quadratic * (w_at + F::one())),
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
        prove_level(&level, Relation::Reduced, &mut rng);
        prove_level(&level, Relation::Factored, &mut rng);
    }
}
