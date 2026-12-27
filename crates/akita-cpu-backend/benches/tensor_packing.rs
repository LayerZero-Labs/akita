//! Tensor subfield projection of a recursive witness through its store
//! dispatch, packed and 16-bit, at ring dimension 64 over the 64-bit field.

use akita_config::proof_optimized::fp64;
use akita_cpu_backend::standalone::{
    recursive_witness_from_i16_coeffs, recursive_witness_from_i8_digits,
    recursive_witness_tensor_pack,
};
use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use std::hint::black_box;
use std::time::Duration;

const D: usize = 64;
const CELLS: usize = 1 << 22;

fn bench_tensor_packing(c: &mut Criterion) {
    type F = fp64::Field;
    type E = fp64::ExtensionField;

    let packed = recursive_witness_from_i8_digits(
        (0..CELLS)
            .map(|index| ((index * 11 + index / D * 3) % 7) as i8 - 3)
            .collect(),
    );
    let wide = recursive_witness_from_i16_coeffs(
        (0..CELLS)
            .map(|index| ((index.wrapping_mul(0x9e37) % 32_768) as i32 - 16_384) as i16)
            .collect(),
    );

    let mut group = c.benchmark_group("tensor_packing");
    group.sample_size(20);
    group.measurement_time(Duration::from_secs(5));
    group.throughput(Throughput::Elements(CELLS as u64));
    group.bench_function("fp64_d64", |b| {
        b.iter(|| recursive_witness_tensor_pack::<F, E, D>(black_box(&packed)).unwrap())
    });
    group.bench_function("fp64_d64_i16", |b| {
        b.iter(|| recursive_witness_tensor_pack::<F, E, D>(black_box(&wide)).unwrap())
    });
    group.finish();
}

criterion_group!(tensor_packing, bench_tensor_packing);
criterion_main!(tensor_packing);
