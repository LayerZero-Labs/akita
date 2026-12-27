//! Fixed-seed first-round baselines. Fixture preparation is outside timing.

use akita_algebra::eq_poly::EqPolynomial;
use akita_cpu_backend::benchmark_support::{
    DenseRelationWeights, LowBasisRangeCheckProver, PackedSignedDigits, PreparedProverLinearTerms,
    RelationRangeImageProver, RelationWeightOracle, WitnessCoeffs,
};
use akita_cpu_backend::standalone::{
    recursive_witness_first_bind, recursive_witness_from_i16_coeffs,
    recursive_witness_from_i8_digits,
};
use akita_params::DigitRangePlan;
use akita_sumcheck::{
    advance_eq_factored_claim, EqFactoredSumcheckInstanceProver, SumcheckInstanceProver,
};
use criterion::{criterion_group, criterion_main, BatchSize, Criterion, Throughput};
use jolt_field::{Field, One, Prime128Offset6A23801F as F, Ring, Zero};
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::hint::black_box;

const LANE_BITS: usize = 6;
const COEFFICIENT_BITS: usize = 6;
const NUM_VARS: usize = LANE_BITS + COEFFICIENT_BITS;
const BASIS: usize = 8;
const RELATION_BATCHING: u64 = 7;
/// Witness cells of the first-bind rows: a `ν = 22` recursive witness.
const FIRST_BIND_CELLS: usize = 1 << 22;

struct Fixture {
    digits: Vec<i8>,
    point: Vec<F>,
    common: Vec<F>,
    lanes: Vec<F>,
    range_claim: F,
    relation_claim: F,
}

impl Fixture {
    fn new() -> Self {
        let mut rng = StdRng::seed_from_u64(0xea0b);
        let digits: Vec<i8> = (0..1 << NUM_VARS).map(|_| rng.gen_range(-4..4)).collect();
        let point: Vec<F> = (0..NUM_VARS).map(|_| F::random(&mut rng)).collect();
        let common: Vec<F> = (0..1 << COEFFICIENT_BITS)
            .map(|_| F::random(&mut rng))
            .collect();
        let lanes: Vec<F> = (0..1 << LANE_BITS).map(|_| F::random(&mut rng)).collect();
        let eq = EqPolynomial::evals(&point).unwrap();
        let mut range_claim = F::zero();
        let mut relation_claim = F::zero();
        for (index, &digit) in digits.iter().enumerate() {
            let w = F::from_i64(i64::from(digit));
            range_claim += eq[index] * w * (w + F::one());
            relation_claim += w * common[index % common.len()] * lanes[index / common.len()];
        }
        Self {
            digits,
            point,
            common,
            lanes,
            range_claim,
            relation_claim,
        }
    }

    fn digit(&self) -> LowBasisRangeCheckProver<F> {
        LowBasisRangeCheckProver::new(
            PackedSignedDigits::from_i8_digits_auto(self.digits.clone()),
            &self.point,
            DigitRangePlan::new(BASIS).unwrap(),
            1 << LANE_BITS,
            LANE_BITS,
            COEFFICIENT_BITS,
        )
        .unwrap()
    }

    fn relation(&self) -> RelationRangeImageProver<F> {
        RelationRangeImageProver::new(
            F::from_u64(RELATION_BATCHING),
            WitnessCoeffs::Packed(PackedSignedDigits::from_i8_digits_auto(self.digits.clone())),
            &self.point,
            self.range_claim,
            BASIS,
            RelationWeightOracle::ReducedDense(
                DenseRelationWeights::new(
                    self.lanes
                        .iter()
                        .flat_map(|&lane| self.common.iter().map(move |&x| lane * x))
                        .collect(),
                    self.digits.len(),
                )
                .unwrap(),
            ),
            1 << LANE_BITS,
            LANE_BITS,
            COEFFICIENT_BITS,
            self.relation_claim,
            PreparedProverLinearTerms::zero(1 << LANE_BITS, 1 << COEFFICIENT_BITS),
            None,
        )
        .unwrap()
    }
}

fn rounds(c: &mut Criterion) {
    let fixture = Fixture::new();
    // Check each first-round identity at a non-Boolean point before timing the
    // arithmetic kernels.
    let r = F::from_u64(3);
    let fold = |lo, hi| lo + r * (hi - lo);
    let eq_suffix = EqPolynomial::evals(&fixture.point[1..]).unwrap();

    let mut digit = fixture.digit();
    let q = digit.compute_round_eq_factored(0, F::zero());
    assert_eq!(q.nonconstant_term_sum_at_one(), F::zero());
    let q_at_r = advance_eq_factored_claim(F::zero(), fixture.point[0], &q, r);
    // Fold each pair's range image w(w + 1) at r, then sum eq * Q(folded) over
    // the remaining Boolean coordinates.
    let range_image = |d: i8| {
        let w = F::from_i64(i64::from(d));
        w * (w + F::one())
    };
    let mut expected_digit = F::zero();
    for (pair, &eq) in fixture.digits.chunks_exact(2).zip(&eq_suffix) {
        let folded = fold(range_image(pair[0]), range_image(pair[1]));
        let poly_val = (0..BASIS / 2).fold(F::one(), |prod, k| {
            let k = k as i64;
            prod * (folded - F::from_i64(k * (k + 1)))
        });
        expected_digit += eq * poly_val;
    }
    assert_ne!(expected_digit, F::zero());
    assert_eq!(q_at_r, expected_digit);

    let mut relation = fixture.relation();
    let claim = relation.input_claim();
    let p = relation.compute_round_univariate(0, claim);
    // Fold the witness and linear weights at r, then sum the relation and
    // range terms over the remaining Boolean coordinates.
    let range_at_r =
        F::from_u64(RELATION_BATCHING) * fold(F::one() - fixture.point[0], fixture.point[0]);
    let mut expected_relation = F::zero();
    for (i, (pair, &eq)) in fixture.digits.chunks_exact(2).zip(&eq_suffix).enumerate() {
        let w = fold(
            F::from_i64(i64::from(pair[0])),
            F::from_i64(i64::from(pair[1])),
        );
        let lane_weight = fixture.lanes[2 * i / fixture.common.len()];
        let coeff = 2 * i % fixture.common.len();
        let linear = lane_weight * fold(fixture.common[coeff], fixture.common[coeff + 1]);
        expected_relation += w * linear + range_at_r * eq * w * (w + F::one());
    }
    assert_ne!(expected_relation, F::zero());
    assert_eq!(p.evaluate(r), expected_relation);

    let mut group = c.benchmark_group("range_sumcheck_rounds");
    group.bench_function("digit_range/direct_leaf_round_0", |b| {
        b.iter_batched(
            || fixture.digit(),
            |mut prover| {
                let poly = prover.compute_round_eq_factored(0, F::zero());
                (prover, black_box(poly))
            },
            BatchSize::SmallInput,
        );
    });
    group.bench_function("relation_range_image/round_0", |b| {
        b.iter_batched(
            || fixture.relation(),
            |mut prover| {
                let claim = prover.input_claim();
                let poly = prover.compute_round_univariate(0, claim);
                (prover, black_box(poly))
            },
            BatchSize::SmallInput,
        );
    });
    group.finish();
}

/// The Stage 2 first bind of a 3-bit witness, folded through the compact-pair
/// lookup table.
fn first_bind(c: &mut Criterion) {
    let mut rng = StdRng::seed_from_u64(0xf1b1);
    let packed = recursive_witness_from_i8_digits(
        (0..FIRST_BIND_CELLS)
            .map(|_| rng.gen_range(-4..4))
            .collect(),
    );
    let r = F::random(&mut rng);
    let mut group = c.benchmark_group("range_sumcheck_rounds");
    group.throughput(Throughput::Elements(FIRST_BIND_CELLS as u64));
    group.bench_function("relation_range_image/first_bind", |b| {
        b.iter(|| recursive_witness_first_bind(black_box(&packed), black_box(r)));
    });
    let wide = recursive_witness_from_i16_coeffs(
        (0..FIRST_BIND_CELLS)
            .map(|_| rng.gen_range(i16::MIN..=i16::MAX))
            .collect(),
    );
    group.bench_function("relation_range_image/first_bind_i16", |b| {
        b.iter(|| recursive_witness_first_bind(black_box(&wide), black_box(r)));
    });
    group.finish();
}

criterion_group!(benches, rounds, first_bind);
criterion_main!(benches);
