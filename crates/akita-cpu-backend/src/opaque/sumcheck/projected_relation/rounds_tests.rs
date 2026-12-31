//! The round kernels against the message of the dense tables.

use super::super::quadratic::QuadraticRuns;
use super::*;
use crate::sources::packed_digits::PackedSignedDigits;
use crate::sources::witness_coeffs::{CoeffKernel, WitnessCoeffs};
use jolt_field::{Prime128Offset6A23801F as F, Zero};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// `Σ_pairs L(t)·w(t) + ω₂(t)·w(t)²` at `t = 0, 1, 2, 3`.
fn message(w: &[F], l: &[F], q: &[F]) -> [F; 4] {
    std::array::from_fn(|t| {
        let t = F::from_u64(t as u64);
        let line = |table: &[F], pair: usize| {
            table[2 * pair] + t * (table[2 * pair + 1] - table[2 * pair])
        };
        (0..w.len() / 2)
            .map(|pair| {
                let w = line(w, pair);
                line(l, pair) * w + line(q, pair) * w * w
            })
            .sum()
    })
}

/// The message of `sums` at `t = 0, 1, 2, 3`, its linear coefficient from
/// the true sum at 0 and 1.
fn evaluate(sums: DenseSums<F>, claim: F) -> [F; 4] {
    let linear = claim - sums.constant - sums.constant - sums.quadratic - sums.cubic;
    std::array::from_fn(|t| {
        let t = F::from_u64(t as u64);
        sums.constant + t * (linear + t * (sums.quadratic + t * sums.cubic))
    })
}

struct Case {
    digits: Vec<i8>,
    linear: Vec<F>,
    runs: QuadraticRuns<F>,
    quadratic: Vec<F>,
}

fn case(rng: &mut StdRng, len: usize) -> Case {
    let uniform: Vec<(Range<usize>, F)> = (0..6)
        .map(|_| {
            let start = rng.gen_range(0..len);
            (start..rng.gen_range(start..=len), F::from_u64(rng.gen()))
        })
        .collect();
    let mut explicit: Vec<(usize, F)> = (0..9)
        .map(|_| (rng.gen_range(0..len), F::from_u64(rng.gen())))
        .collect();
    explicit.sort_unstable_by_key(|&(cell, _)| cell);
    let runs = QuadraticRuns::new(&uniform, &explicit);
    let mut quadratic = vec![F::zero(); len];
    for (run, value) in &uniform {
        for cell in run.clone() {
            quadratic[cell] += *value;
        }
    }
    for &(cell, value) in &explicit {
        quadratic[cell] += value;
    }
    Case {
        digits: (0..len).map(|_| rng.gen_range(-8..=8)).collect(),
        linear: (0..len).map(|_| F::from_u64(rng.gen())).collect(),
        runs,
        quadratic,
    }
}

fn field(digits: &[i8]) -> Vec<F> {
    digits.iter().map(|&d| F::from_i64(d.into())).collect()
}

fn fold(table: &[F], r: F) -> Vec<F> {
    table
        .chunks_exact(2)
        .map(|pair| pair[0] + r * (pair[1] - pair[0]))
        .collect()
}

/// The field and compact pair sums give the dense message on any range of
/// pairs.
#[test]
fn pair_sums_give_the_dense_message() {
    let mut rng = StdRng::seed_from_u64(3);
    let len = 1 << 10;
    for _ in 0..10 {
        let case = case(&mut rng, len);
        let pairs = case.runs.pairs();
        let w = field(&case.digits);
        let cells: Vec<i32> = case.digits.iter().map(|&d| d.into()).collect();
        let window = rng.gen_range(0..len / 2)..len / 2;
        let cells_of = 2 * window.start..len;
        let expected = message(
            &w[cells_of.clone()],
            &case.linear[cells_of.clone()],
            &case.quadratic[cells_of.clone()],
        );
        let claim = expected[0] + expected[1];
        let field_sums = field_pair_sums(
            &w[cells_of.clone()],
            &case.linear[cells_of.clone()],
            window.clone(),
            &pairs,
        );
        assert_eq!(evaluate(field_sums, claim), expected);
        let compact_sums = compact_pair_sums(
            &cells[cells_of.clone()],
            &case.linear[cells_of],
            window,
            &pairs,
        );
        assert_eq!(compact_sums, field_sums);
    }
}

/// A bind from the witness store and from a field table folds every table
/// and gathers the next round's dense message, with `ω₀`'s value at zero.
///
/// `L` folds in place over sixteen whole tasks in five waves, and over six
/// tasks, the last one partial, whose last wave is two tasks short.
#[test]
fn bind_and_sum_folds_and_gathers_the_next_round() {
    // A task writes `2 * BIND_TASK_PAIRS` cells of the next level, from twice
    // as many.
    let task = 2 * BIND_TASK_PAIRS;
    for len in [2 * 16 * task, 2 * (5 * task + 6)] {
        check_bind_and_sum(len);
    }
}

/// [`bind_and_sum_folds_and_gathers_the_next_round`] on tables of `len`
/// cells.
fn check_bind_and_sum(len: usize) {
    let mut rng = StdRng::seed_from_u64(11);
    // A witness shorter than the tables, so the fold reads zero past it.
    let witness_len = len - 300;
    let case = case(&mut rng, len);
    let public: Vec<F> = (0..len / 2).map(|_| F::from_u64(rng.gen())).collect();
    let mut digits = case.digits.clone();
    digits.truncate(witness_len);
    let mut w = field(&digits);
    w.resize(len, F::zero());
    let r = F::from_u64(rng.gen());
    let next_runs = case.runs.pairs().bind(r);
    let next_pairs = next_runs.pairs();
    let (w1, l1, p1, q1) = (
        fold(&w, r),
        fold(&case.linear, r),
        fold(&public, r),
        fold(&case.quadratic, r),
    );
    let expected = message(&w1, &l1, &q1);
    let public_at_zero: F = p1.iter().step_by(2).copied().sum();
    let claim = expected[0] + expected[1] + public_at_zero + public_at_zero;
    let check = |sums: DenseSums<F>, outputs: (&[F], &[F], &[F])| {
        assert_eq!(outputs, (&w1[..], &l1[..], &p1[..]));
        // `ω₀` adds its value at zero to every point but its slope.
        let mut sums = sums;
        sums.constant -= public_at_zero;
        assert_eq!(
            evaluate(sums, claim - public_at_zero - public_at_zero),
            expected
        );
    };
    let mut outputs = (vec![F::zero(); len / 2], vec![F::zero(); len / 4]);
    let mut linear = case.linear.clone();
    let store = WitnessCoeffs::Packed(PackedSignedDigits::from_i8_digits_auto(digits));
    struct Kernel<'a>(
        &'a mut [F],
        &'a [F],
        F,
        BindOutputs<'a, F>,
        &'a QuadraticPairs<F>,
    );
    impl CoeffKernel for Kernel<'_> {
        type Output = Result<DenseSums<F>, AkitaError>;
        fn run<S: CoeffView>(self, view: S) -> Self::Output {
            bind_and_sum(
                &CompactFold::new(view, self.2),
                self.0,
                Some(self.1),
                self.2,
                self.3,
                Some(self.4),
            )
        }
    }
    let sums = store
        .dispatch(Kernel(
            &mut linear,
            &public,
            r,
            BindOutputs {
                witness: Some(&mut outputs.0),
                linear: len / 2,
                public: Some(&mut outputs.1),
            },
            &next_pairs,
        ))
        .unwrap();
    check(sums, (&outputs.0, &linear[..len / 2], &outputs.1));
    let mut linear = case.linear.clone();
    let sums = bind_and_sum(
        &FieldFold {
            values: &w,
            fold: PairFold::new(r),
        },
        &mut linear,
        Some(&public),
        r,
        BindOutputs {
            witness: Some(&mut outputs.0),
            linear: len / 2,
            public: Some(&mut outputs.1),
        },
        Some(&next_pairs),
    )
    .unwrap();
    check(sums, (&outputs.0, &linear[..len / 2], &outputs.1));
}

/// A first bind without a witness table gathers the same sums, and the
/// store's second bind writes the twice-folded witness and its sums, for
/// cells few enough to fold through a lookup table and for 16-bit cells
/// that span more values than it holds.
#[test]
fn the_store_stands_for_the_first_bound_witness() {
    let mut rng = StdRng::seed_from_u64(29);
    let len = 1 << 12;
    let case = case(&mut rng, len);
    let narrow: Vec<i16> = case.digits[..len - 77].iter().map(|&d| d.into()).collect();
    let wide: Vec<i16> = (0..len - 77).map(|_| rng.gen_range(-300..=300)).collect();
    for cells in [narrow, wide] {
        let r = (F::from_u64(rng.gen()), F::from_u64(rng.gen()));
        check_store_binds(&case, cells, r);
    }
}

/// [`the_store_stands_for_the_first_bound_witness`] for one store of
/// `cells`, zero past them up to `case`'s length.
fn check_store_binds(case: &Case, cells: Vec<i16>, (r0, r1): (F, F)) {
    let len = case.linear.len();
    let mut w: Vec<F> = cells.iter().map(|&c| F::from_i64(c.into())).collect();
    w.resize(len, F::zero());
    let level1 = case.runs.pairs().bind(r0);
    let level2 = level1.pairs().bind(r1);
    let store = WitnessCoeffs::from_i16_coeffs(cells);
    struct Kernel<'a> {
        linear: &'a mut [F],
        first: F,
        second: Option<F>,
        outputs: BindOutputs<'a, F>,
        next: &'a QuadraticPairs<F>,
    }
    impl CoeffKernel for Kernel<'_> {
        type Output = Result<DenseSums<F>, AkitaError>;
        fn run<S: CoeffView>(self, view: S) -> Self::Output {
            let (fold, challenge) = match self.second {
                Some(second) => (CompactFold::second(view, self.first, second), second),
                None => (CompactFold::new(view, self.first), self.first),
            };
            bind_and_sum(
                &fold,
                self.linear,
                None,
                challenge,
                self.outputs,
                Some(self.next),
            )
        }
    }
    let (w1, l1) = (fold(&w, r0), fold(&case.linear, r0));
    let mut linear = case.linear.clone();
    let sums = store
        .dispatch(Kernel {
            linear: &mut linear,
            first: r0,
            second: None,
            outputs: BindOutputs {
                witness: None,
                linear: len / 2,
                public: None,
            },
            next: &level1.pairs(),
        })
        .unwrap();
    assert_eq!(linear[..len / 2], l1);
    let expected = message(&w1, &l1, &fold(&case.quadratic, r0));
    assert_eq!(evaluate(sums, expected[0] + expected[1]), expected);
    let (w2, l2) = (fold(&w1, r1), fold(&l1, r1));
    let mut witness_out = vec![F::zero(); len / 4];
    let mut linear = l1.clone();
    let sums = store
        .dispatch(Kernel {
            linear: &mut linear,
            first: r0,
            second: Some(r1),
            outputs: BindOutputs {
                witness: Some(&mut witness_out),
                linear: len / 4,
                public: None,
            },
            next: &level2.pairs(),
        })
        .unwrap();
    assert_eq!((&witness_out[..], &linear[..len / 4]), (&w2[..], &l2[..]));
    let expected = message(&w2, &l2, &fold(&fold(&case.quadratic, r0), r1));
    assert_eq!(evaluate(sums, expected[0] + expected[1]), expected);
}
