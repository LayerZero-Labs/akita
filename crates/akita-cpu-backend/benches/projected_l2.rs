//! Projected L2 norm check kernels at ring dimension 64 over Fp128.
//!
//! `nu17` projects 66,304 cells of a 117,056-cell next witness in a `2^17`
//! domain, the size of an `fp128_dense` recursive fold at ring dimension 64;
//! `nu17_planes` projects the same cells with the response in two digit
//! planes; `nu17_plane_parts` puts the low plane in a part of its own, whose
//! weights and boundary the projection benchmarks measure; `nu20` projects
//! 525,056 cells of 575,808 in `2^20`, and `nu22` the same shape in `2^22`.
//! `nu17_odd` and `nu20_odd` split the `nu17` and `nu20` witnesses into two
//! parts at odd opening and inner-image cells, so the boundary corrects
//! pairs from the first round on.
//!
//! `projection_weights` times `PreparedTranspose::new` with the fill, as the
//! prover runs both once per part and level, through one evaluator over
//! windows of the prover's fill window; `projection_boundary` times
//! the corrections over every round from an existing preparation;
//! `transpose_slab` times `PreparedTranspose::new` and one
//! `TransposeEvaluator::eval_slab` over the whole domain on the calling
//! thread, the slab evaluator without part restriction.
//!
//! ```bash
//! cargo bench -p akita-cpu-backend --bench projected_l2 --features parallel,projected-l2
//! ```

#[path = "../tests/projected_l2_kernels/levels.rs"]
mod levels;

use akita_cpu_backend::benchmark_support::{PackedSignedDigits, WitnessCoeffs};
use akita_cpu_backend::projected_l2::{
    add_projection_window, add_square_set_weights, project_parts, PartCells, ProjectionBoundary,
};
use akita_projection::transpose::PreparedTranspose;
use akita_projection::Projection;
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use jolt_field::{Prime128Offset6A23801F as F, Ring};
use std::hint::black_box;

const SEED: [u8; 32] = [0x5e; 32];

/// Cells per window of the prover's round-0 fill.
const PROJECTION_WINDOW: usize = 1 << 13;

fn projected_l2(c: &mut Criterion) {
    let mut group = c.benchmark_group("projected_l2");
    group.sample_size(10);
    for (name, level) in [
        ("nu17", levels::level(512, 1)),
        ("nu17_planes", levels::level(256, 2)),
        ("nu17_plane_parts", levels::plane_parts_level(256)),
        ("nu20", levels::level(4096, 1)),
        ("nu22", levels::level(16384, 1)),
        ("nu17_odd", levels::odd_parts_level(512)),
        ("nu20_odd", levels::odd_parts_level(4096)),
    ] {
        let shape = &level.shape;
        let len = 1usize << shape.domain_vars();
        let coeffs = WitnessCoeffs::Packed(PackedSignedDigits::from_i8_digits_auto(
            (0..level.witness_len)
                .map(|i| (i.wrapping_mul(0x9e37_79b9) >> 7) as i8 % 5)
                .collect(),
        ));
        let plan = shape.projection_plan(0).unwrap();
        let projections: Vec<_> = (0..shape.parts().len())
            .map(|part| Projection::sample(shape.projection_plan(part).unwrap(), SEED))
            .collect();

        group.bench_function(BenchmarkId::new("project_parts", name), |b| {
            b.iter(|| {
                black_box(
                    project_parts(&coeffs, shape, &projections, None)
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
        let part = PartCells::new(shape, 0).unwrap();
        group.bench_function(BenchmarkId::new("projection_weights", name), |b| {
            b.iter(|| {
                let prepared = PreparedTranspose::new(&projections[0], &lambda).unwrap();
                let mut evaluator = prepared.evaluator();
                for (window, cells) in table.chunks_mut(PROJECTION_WINDOW).enumerate() {
                    add_projection_window(&mut evaluator, &part, window * PROJECTION_WINDOW, cells)
                        .unwrap();
                }
            });
        });
        group.bench_function(BenchmarkId::new("transpose_slab", name), |b| {
            b.iter(|| {
                let prepared = PreparedTranspose::new(&projections[0], &lambda).unwrap();
                prepared.evaluator().eval_slab(0, &mut table).unwrap();
            });
        });
        group.bench_function(BenchmarkId::new("projection_boundary", name), |b| {
            let prepared = PreparedTranspose::new(&projections[0], &lambda).unwrap();
            b.iter(|| {
                let mut boundary = ProjectionBoundary::new(&prepared, &part).unwrap();
                for round in 0..shape.domain_vars() {
                    black_box(boundary.pairs());
                    boundary.bind(F::from_u64(5 + round as u64)).unwrap();
                }
                black_box(boundary.final_correction().unwrap())
            });
        });
    }
    group.finish();
}

criterion_group!(benches, projected_l2);
criterion_main!(benches);
