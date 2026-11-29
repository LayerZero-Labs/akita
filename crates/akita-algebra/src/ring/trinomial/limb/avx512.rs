//! AVX-512 limb product accumulation: the AVX2 kernels with eight `i64`
//! lanes per vector. Products and sums are the same signed integers in the
//! same coefficients; the caller splits at the existing 128-term
//! checkpoints, which bound every sum.

use super::{TrinomialLimbSlots, DEGREE};
use std::arch::x86_64::{
    __m512i, _mm256_loadu_si256, _mm512_add_epi64, _mm512_cvtepi32_epi64, _mm512_loadu_si512,
    _mm512_mul_epi32, _mm512_storeu_si512,
};

/// Eight coefficients from `offset`, widened to `i64` lanes.
///
/// # Safety
///
/// AVX-512F is available and `offset + 8 <= DEGREE`.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn widen(values: &[i32; DEGREE], offset: usize) -> __m512i {
    // SAFETY: the caller bounds the eight-lane load.
    unsafe { _mm512_cvtepi32_epi64(_mm256_loadu_si256(values.as_ptr().add(offset).cast())) }
}

/// Add `lhs * rhs` coefficient-wise.
///
/// # Safety
///
/// AVX-512F is available; the caller retains the 128-term checkpoint.
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn accumulate(
    sums: &mut [i64; DEGREE],
    lhs: &[i32; DEGREE],
    rhs: &[i32; DEGREE],
) {
    // DEGREE = 81 * 8: complete eight-lane chunks; every load and store is in
    // bounds and unaligned.
    for offset in (0..DEGREE).step_by(8) {
        // SAFETY: offset + 8 <= DEGREE; see above.
        unsafe {
            let ptr = sums.as_mut_ptr().add(offset).cast::<__m512i>();
            let product = _mm512_mul_epi32(widen(lhs, offset), widen(rhs, offset));
            _mm512_storeu_si512(ptr, _mm512_add_epi64(_mm512_loadu_si512(ptr), product));
        }
    }
}

/// Add `sum_t lhs[t] * rhs[t]` coefficient-wise over equal-length batches.
///
/// # Safety
///
/// AVX-512F is available; the caller splits at checkpoints.
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn accumulate_batch(
    sums: &mut [i64; DEGREE],
    lhs: &[TrinomialLimbSlots],
    rhs: &[TrinomialLimbSlots],
) {
    for offset in (0..DEGREE).step_by(8) {
        // SAFETY: offset + 8 <= DEGREE for every chunk of the 81 * 8
        // coefficients.
        unsafe {
            let ptr = sums.as_mut_ptr().add(offset).cast::<__m512i>();
            let mut sum = _mm512_loadu_si512(ptr);
            for (a, b) in lhs.iter().zip(rhs) {
                let product = _mm512_mul_epi32(widen(&a.values, offset), widen(&b.values, offset));
                sum = _mm512_add_epi64(sum, product);
            }
            _mm512_storeu_si512(ptr, sum);
        }
    }
}

/// Accumulate two matrix rows against two source columns, in row-major order
/// (`sums` are `[row 0 column 0, row 0 column 1, row 1 column 0, row 1
/// column 1]`).
///
/// # Safety
///
/// AVX-512F is available. The caller validates all slot tags and equal input
/// lengths, and bounds each intermediate sum by the checkpoint invariant.
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn accumulate_2x2(
    sums: [&mut [i64; DEGREE]; 4],
    matrix: [&[TrinomialLimbSlots]; 2],
    sources: [&[TrinomialLimbSlots]; 2],
) {
    let [s00, s01, s10, s11] = sums.map(|sum| sum.as_mut_ptr().cast::<__m512i>());
    let [matrix0, matrix1] = matrix;
    let [source0, source1] = sources;
    for offset in (0..DEGREE).step_by(8) {
        let block = offset / 8;
        // SAFETY: offset + 8 <= DEGREE, so every eight-lane load and store
        // stays within its fixed array; the caller bounds the sums.
        unsafe {
            let mut sum00 = _mm512_loadu_si512(s00.add(block));
            let mut sum01 = _mm512_loadu_si512(s01.add(block));
            let mut sum10 = _mm512_loadu_si512(s10.add(block));
            let mut sum11 = _mm512_loadu_si512(s11.add(block));
            for (((a, b), c), d) in matrix0.iter().zip(matrix1).zip(source0).zip(source1) {
                let (a, b) = (widen(&a.values, offset), widen(&b.values, offset));
                let (c, d) = (widen(&c.values, offset), widen(&d.values, offset));
                sum00 = _mm512_add_epi64(sum00, _mm512_mul_epi32(a, c));
                sum01 = _mm512_add_epi64(sum01, _mm512_mul_epi32(a, d));
                sum10 = _mm512_add_epi64(sum10, _mm512_mul_epi32(b, c));
                sum11 = _mm512_add_epi64(sum11, _mm512_mul_epi32(b, d));
            }
            _mm512_storeu_si512(s00.add(block), sum00);
            _mm512_storeu_si512(s01.add(block), sum01);
            _mm512_storeu_si512(s10.add(block), sum10);
            _mm512_storeu_si512(s11.add(block), sum11);
        }
    }
}
