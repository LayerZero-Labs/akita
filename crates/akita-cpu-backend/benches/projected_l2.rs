//! Projected L2 norm check kernels at ring dimension 64 over Fp128.
//!
//! `nu17` projects 66,304 cells of a 117,056-cell next witness in a `2^17`
//! domain, the size of a first-slice dense fold at ring dimension 64;
//! `nu17_planes` projects the same cells with the response in two digit
//! planes; `nu20` projects 525,056 cells of 575,808 in `2^20`.
//!
//! ```bash
//! cargo bench -p akita-cpu-backend --bench projected_l2 --features parallel,projected-l2
//! ```

#[path = "../tests/projected_l2_kernels/levels.rs"]
mod levels;

use akita_cpu_backend::benchmark_support::PackedSignedDigits;
use akita_cpu_backend::projected_l2::{
    add_square_set_weights, fill_projection_transpose, project_segments,
};
use akita_projection::Projection;
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use jolt_field::{Prime128Offset6A23801F as F, Ring};
use std::hint::black_box;

const SEED: [u8; 32] = [0x5e; 32];

fn projected_l2(c: &mut Criterion) {
    let mut group = c.benchmark_group("projected_l2");
    group.sample_size(10);
    for (name, positions, fold_digits) in
        [("nu17", 512, 1), ("nu17_planes", 256, 2), ("nu20", 4096, 1)]
    {
        let level = levels::level(positions, fold_digits);
        let shape = &level.shape;
        let len = 1usize << shape.domain_vars();
        let digits = PackedSignedDigits::from_i8_digits_auto(
            (0..level.witness_len)
                .map(|i| (i.wrapping_mul(0x9e37_79b9) >> 7) as i8 % 5)
                .collect(),
        );
        let plan = shape.projection_plan(0).unwrap();
        let projections = vec![Projection::sample(plan, SEED)];

        group.bench_function(BenchmarkId::new("project_segments", name), |b| {
            b.iter(|| {
                black_box(
                    project_segments(&digits, shape, &projections)
                        .unwrap()
                        .unwrap(),
                )
            });
        });
        group.bench_function(BenchmarkId::new("sample_projection", name), |b| {
            b.iter(|| black_box(Projection::sample(plan, SEED)));
        });

        let coefficients: Vec<F> = (0..shape.square_sets().len())
            .map(|set| F::from_u64(3 + set as u64))
            .collect();
        let mut table = vec![F::from_u64(0); len];
        group.bench_function(BenchmarkId::new("square_set_weights", name), |b| {
            b.iter(|| {
                add_square_set_weights(shape, &coefficients, 0, &mut table).unwrap();
            });
        });

        let lambda: Vec<F> = (0..plan.num_outputs())
            .map(|i| F::from_u64(7 + 13 * i as u64))
            .collect();
        group.bench_function(BenchmarkId::new("projection_transpose", name), |b| {
            b.iter(|| {
                fill_projection_transpose(&projections[0], &lambda, 0, &mut table).unwrap();
            });
        });
    }
    group.finish();
}

criterion_group!(benches, projected_l2);
criterion_main!(benches);
