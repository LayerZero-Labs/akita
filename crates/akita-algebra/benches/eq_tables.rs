//! Benchmarks for Akita’s Jolt-backed equality tables.
//! Linux instruction count: valgrind --tool=callgrind --collect-atstart=no
//! --toggle-collect=akita_eq_vars_16_le <bench-executable> --instruction-count

use akita_algebra::{
    eq_evals, eq_evals_mapped, eq_evals_prefix, gruen_split_eq, tensor_eq_table, EQ_TABLE_BUDGET,
};
use criterion::{BatchSize, BenchmarkId, Criterion};
use jolt_field::{Field, FpExt4, Prime128Offset275, Prime128Offset6A23801F, Prime32Offset99, Ring};
use jolt_poly::{EqPolynomial, PointRef};
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;
use std::hint::black_box;

/// Akita's production 128-bit field (`proof_optimized::fp128::Field`).
type F = Prime128Offset6A23801F;

fn point<E: Field>(n: usize, seed: u64) -> Vec<E> {
    let mut rng = ChaCha20Rng::seed_from_u64(seed);
    (0..n).map(|_| E::random(&mut rng)).collect()
}

fn orders<E: Field>(c: &mut Criterion, field: &str) {
    let mut group = c.benchmark_group(format!("eq_orders/{field}"));
    for n in [12, 14, 16, 17, 20, 22] {
        let r = point::<E>(n, 300 + n as u64);
        group.bench_function(BenchmarkId::new("le", n), |b| {
            b.iter(|| eq_evals(black_box(&r)).unwrap());
        });
    }
    for n in [10, 14] {
        let mut r = point::<E>(n, 600 + n as u64);
        // Jolt passes this fixture MSB-first; Akita accepts LSB-first points.
        r.reverse();
        // Keep the cached MSB recurrence in the benchmark matrix.
        group.bench_function(BenchmarkId::new("cached_msb", n), |b| {
            b.iter(|| {
                EqPolynomial::<E>::evals_cached_msb_in(
                    &PointRef::low_to_high(black_box(&r)),
                    None,
                    EQ_TABLE_BUDGET,
                )
                .unwrap()
            });
        });
        group.bench_function(BenchmarkId::new("tensor", n), |b| {
            b.iter(|| tensor_eq_table(black_box(&r)).unwrap());
        });
    }
    group.finish();
}

fn builders<E: Field>(c: &mut Criterion, field: &str) {
    let mut group = c.benchmark_group(format!("eq_builders/{field}"));
    for n in 12..=18 {
        let r = point::<E>(n, 0xe12 + n as u64);
        group.bench_function(BenchmarkId::new("evals", n), |b| {
            b.iter(|| eq_evals(black_box(&r)).unwrap());
        });
        group.bench_function(BenchmarkId::new("mapped", n), |b| {
            b.iter(|| eq_evals_mapped(black_box(&r), |x| x * x).unwrap());
        });
        group.bench_function(BenchmarkId::new("evals_then_map", n), |b| {
            b.iter(|| {
                let mut table = eq_evals(black_box(&r)).unwrap();
                #[cfg(feature = "parallel")]
                {
                    use rayon::prelude::*;
                    table.par_iter_mut().for_each(|x| *x *= *x);
                }
                #[cfg(not(feature = "parallel"))]
                for x in &mut table {
                    *x *= *x;
                }
                table
            });
        });
        for len in [1, (1 << n) / 3, 1 << n] {
            group.bench_function(BenchmarkId::new(format!("prefix_{len}"), n), |b| {
                b.iter(|| eq_evals_prefix(black_box(&r), len).unwrap());
            });
        }
    }
    group.finish();
}

fn gruen(c: &mut Criterion) {
    let mut group = c.benchmark_group("gruen");
    for n in [16, 20] {
        let mut rng = ChaCha20Rng::seed_from_u64(0xe13 + n as u64);
        let mut r: Vec<F> = (0..n).map(|_| F::random(&mut rng)).collect();
        let challenges: Vec<F> = (0..n).map(|_| F::random(&mut rng)).collect();
        r.reverse();
        let label = format!("LowToHigh_{n}");
        group.bench_function(BenchmarkId::new("construct", &label), |b| {
            b.iter(|| gruen_split_eq(black_box(&r), None).unwrap());
        });
        // Build fresh state outside the timed sweep.
        group.bench_function(BenchmarkId::new("bind", &label), |b| {
            b.iter_batched(
                || gruen_split_eq(&r, None).unwrap(),
                |mut state| {
                    for &challenge in &challenges {
                        state.round_mut().unwrap().bind(black_box(challenge));
                    }
                    state
                },
                BatchSize::SmallInput,
            );
        });
        let split = gruen_split_eq(&r, None).unwrap();
        let round = split.round().unwrap();
        let (l0, l1) = round.linear_evals();
        let hint = l0 * F::from_u64(3) + l1 * F::from_u64(12);
        group.bench_function(BenchmarkId::new("degree_3", &label), |b| {
            b.iter(|| {
                round
                    .gruen_poly_deg_3(black_box(F::from_u64(3)), F::from_u64(2), hint, || {
                        F::from_u64(12)
                    })
                    .unwrap()
            });
        });
    }
    group.finish();
}

// Keep a stable symbol so Callgrind can exclude process startup and fixture creation.
#[no_mangle]
#[inline(never)]
pub fn akita_eq_vars_16_le(r: &[F]) -> Vec<F> {
    eq_evals(black_box(r)).unwrap()
}

fn main() {
    if std::env::args().any(|arg| arg == "--instruction-count") {
        if cfg!(feature = "parallel") {
            eprintln!("build the instruction case without the parallel feature");
            std::process::exit(2);
        }
        let r = point::<F>(16, 316);
        assert_eq!(akita_eq_vars_16_le(&r), eq_evals(&r).unwrap());
        return;
    }
    let mut c = Criterion::default().configure_from_args();
    orders::<F>(&mut c, "Prime128Offset6A23801F");
    orders::<FpExt4<Prime32Offset99>>(&mut c, "FpExt4");
    builders::<Prime128Offset275>(&mut c, "Prime128Offset275");
    builders::<FpExt4<Prime32Offset99>>(&mut c, "FpExt4");
    gruen(&mut c);
    c.final_summary();
}
