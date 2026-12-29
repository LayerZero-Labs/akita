//! The four-group and twelve-group projection layouts at modulus Q128, over
//! `2^ν` domains for `ν ∈ {16, 20, 24, 28, 30}`, at `H_z = 2^34`,
//! `z_abs_cap = 1024` and a `2^-64` honest abort.
//!
//! `transpose_point` times the verifier's `eval_transpose_at_point` from the
//! seed; `forward` times `Projection::project_input` from sampled cores over
//! the first `min(2^ν, 2^22)` cells, a full witness up to `ν = 22`.
//!
//! ```bash
//! cargo bench -p akita-projection --bench projection_layouts
//! cargo bench -p akita-projection --bench projection_layouts --features verifier-parallel
//! ```

use akita_error::AkitaError;
use akita_projection::{
    eval_transpose_at_point, Projection, ProjectionInput, ProjectionLayout, ProjectionPlan,
    Q128_MODULUS,
};
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use jolt_field::{Prime128Offset6A23801F as F, Ring};
use std::hint::black_box;
use std::ops::Range;

const SEED: [u8; 32] = [0x6c; 32];
const DOMAINS: [u32; 5] = [16, 20, 24, 28, 30];
const MAX_FORWARD_CELLS: usize = 1 << 22;

/// The first `cells.len()` cells of the domain.
struct Prefix<'a> {
    cells: &'a [i32],
}

impl ProjectionInput for Prefix<'_> {
    type Summary = u128;

    fn support(&self) -> Range<usize> {
        0..self.cells.len()
    }

    fn empty_summary(&self) -> u128 {
        0
    }

    fn read(&self, start: usize, out: &mut [i32], summary: &mut u128) -> Result<u32, AkitaError> {
        out.fill(0);
        let mut max_abs = 0;
        for (slot, &value) in out.iter_mut().zip(self.cells.get(start..).unwrap_or(&[])) {
            *slot = value;
            max_abs = max_abs.max(value.unsigned_abs());
            *summary += u128::from(value.unsigned_abs()).pow(2);
        }
        Ok(max_abs)
    }

    fn merge(&self, summary: &mut u128, other: u128) {
        *summary += other;
    }
}

fn projection_layouts(c: &mut Criterion) {
    let mut group = c.benchmark_group("projection_layouts");
    group.sample_size(10);
    for nu_z in DOMAINS {
        for (name, layout) in [
            ("four_group", ProjectionLayout::FourGroup),
            ("twelve_group", ProjectionLayout::TwelveGroup),
        ] {
            let plan =
                ProjectionPlan::select_with_layout(layout, Q128_MODULUS, nu_z, 1 << 34, 1024, 64)
                    .unwrap();
            let id = format!("{name}/nu{nu_z}");
            let lambda: Vec<F> = (0..plan.num_outputs() as u64)
                .map(|i| F::from_u64(7 + 13 * i))
                .collect();
            let point: Vec<F> = (0..u64::from(nu_z))
                .map(|i| F::from_u64(0x9e37_79b9 ^ (i * 31)))
                .collect();
            group.bench_function(BenchmarkId::new("transpose_point", &id), |b| {
                b.iter(|| {
                    black_box(eval_transpose_at_point(&plan, SEED, &lambda, &point).unwrap())
                });
            });

            let projection = Projection::sample(plan, SEED);
            let cells: Vec<i32> = (0..plan.domain_len().min(MAX_FORWARD_CELLS))
                .map(|i| ((i.wrapping_mul(0x9e37_79b9) >> 7) % 7) as i32 - 3)
                .collect();
            let input = Prefix { cells: &cells };
            group.bench_function(BenchmarkId::new("forward", &id), |b| {
                b.iter(|| black_box(projection.project_input(&input).unwrap()));
            });
        }
    }
    group.finish();
}

criterion_group!(benches, projection_layouts);
criterion_main!(benches);
