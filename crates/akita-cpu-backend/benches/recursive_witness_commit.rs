//! Inner commitment rows of a recursive witness through its store dispatch,
//! packed and 16-bit, at ring dimension 64 over the 128-bit field.

use akita_cpu_backend::standalone::{
    recursive_witness_from_i16_coeffs, recursive_witness_from_i8_digits,
    RecursiveWitnessCommitBenchmark,
};
use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use jolt_field::Prime128Offset6A23801F as F;
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::hint::black_box;

const D: usize = 64;
const N_A: usize = 4;
const POSITIONS_PER_BLOCK: usize = 512;
const CELLS: usize = 1 << 22;

fn commit(c: &mut Criterion) {
    let backend = RecursiveWitnessCommitBenchmark::<F>::new(N_A * POSITIONS_PER_BLOCK * D)
        .expect("benchmark setup");
    let mut rng = StdRng::seed_from_u64(0xc0de);
    let packed =
        recursive_witness_from_i8_digits((0..CELLS).map(|_| rng.gen_range(-4..4)).collect());
    let mut group = c.benchmark_group("recursive_witness_commit");
    group.sample_size(20);
    group.throughput(Throughput::Elements(CELLS as u64));
    group.bench_function("packed_b3/d64_r4", |b| {
        b.iter(|| {
            backend
                .commit::<D>(black_box(&packed), N_A, POSITIONS_PER_BLOCK, 3)
                .expect("packed commit")
        });
    });
    let wide = recursive_witness_from_i16_coeffs(
        (0..CELLS)
            .map(|_| rng.gen_range(i16::MIN..=i16::MAX))
            .collect(),
    );
    group.bench_function("i16_b16/d64_r4", |b| {
        b.iter(|| {
            backend
                .commit::<D>(black_box(&wide), N_A, POSITIONS_PER_BLOCK, 16)
                .expect("16-bit commit")
        });
    });
    group.finish();
}

criterion_group!(benches, commit);
criterion_main!(benches);
