//! x86-64 AVX-512 steps for `i32 -> i64` (layer 0) and `i64 -> i64`
//! (layers 1..L). The selector and norm kernels use the AVX2 code.

use core::arch::x86_64::*;

use super::{common_len, Dot};

/// The AVX-512 backend.
pub(super) struct Avx512;

/// Whether AVX-512F + AVX-512DQ + AVX-512VL are available on the current CPU.
#[inline]
pub(crate) fn available() -> bool {
    std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512dq")
        && std::arch::is_x86_feature_detected!("avx512vl")
}

#[target_feature(enable = "avx512f")]
#[inline]
fn hsum<const R: usize, const F: usize>(acc: [[__m512i; F]; R]) -> [[i64; F]; R] {
    let mut sums = [[0; F]; R];
    for (sums, acc) in sums.iter_mut().zip(acc) {
        for (sum, acc) in sums.iter_mut().zip(acc) {
            *sum = _mm512_reduce_add_epi64(acc);
        }
    }
    sums
}

/// `_mm512_mul_epi32` tiles over 16 `i32` lanes, as in the AVX2 step.
impl Dot<i32> for Avx512 {
    const STEP: usize = 16;

    /// # Safety
    ///
    /// The CPU must support AVX-512F.
    #[target_feature(enable = "avx512f")]
    unsafe fn dot<const R: usize, const F: usize>(c: [&[i8]; R], x: [&[i32]; F]) -> [[i64; F]; R] {
        let n = common_len(&c, &x);
        let mut acc = [[_mm512_setzero_si512(); F]; R];
        let mut p = 0;
        while p + 16 <= n {
            let mut cv = [(_mm512_setzero_si512(), _mm512_setzero_si512()); R];
            for (cv, c) in cv.iter_mut().zip(c) {
                // SAFETY: `p + 16 <= n` and every row holds `n` coefficients.
                let even =
                    _mm512_cvtepi8_epi32(unsafe { _mm_loadu_si128(c.as_ptr().add(p).cast()) });
                *cv = (even, _mm512_srli_epi64::<32>(even));
            }
            for (f, x) in x.iter().enumerate() {
                // SAFETY: `p + 16 <= n` and every fiber holds `n` values.
                let zv = unsafe { _mm512_loadu_si512(x.as_ptr().add(p).cast()) };
                let zv_odd = _mm512_srli_epi64::<32>(zv);
                for (acc, &(even, odd)) in acc.iter_mut().zip(&cv) {
                    acc[f] = _mm512_add_epi64(acc[f], _mm512_mul_epi32(even, zv));
                    acc[f] = _mm512_add_epi64(acc[f], _mm512_mul_epi32(odd, zv_odd));
                }
            }
            p += 16;
        }
        hsum(acc)
    }
}

/// Ternary multiply-accumulate with masked `_mm512_mask_add_epi64` /
/// `_mm512_mask_sub_epi64` over eight `i64` lanes.
impl Dot<i64> for Avx512 {
    const STEP: usize = 8;

    /// # Safety
    ///
    /// The CPU must support AVX-512F.
    #[target_feature(enable = "avx512f")]
    unsafe fn dot<const R: usize, const F: usize>(c: [&[i8]; R], x: [&[i64]; F]) -> [[i64; F]; R] {
        let n = common_len(&c, &x);
        let one = _mm512_set1_epi64(1);
        let neg_one = _mm512_set1_epi64(-1);
        let mut acc = [[_mm512_setzero_si512(); F]; R];
        let mut p = 0;
        while p + 8 <= n {
            let mut masks = [(0, 0); R];
            for (mask, c) in masks.iter_mut().zip(c) {
                // SAFETY: `p + 8 <= n` and every row holds `n` coefficients.
                let cv = _mm512_cvtepi8_epi64(unsafe { _mm_loadl_epi64(c.as_ptr().add(p).cast()) });
                *mask = (
                    _mm512_cmpeq_epi64_mask(cv, one),
                    _mm512_cmpeq_epi64_mask(cv, neg_one),
                );
            }
            for (f, x) in x.iter().enumerate() {
                // SAFETY: `p + 8 <= n` and every fiber holds `n` values.
                let xv = unsafe { _mm512_loadu_si512(x.as_ptr().add(p).cast()) };
                for (acc, &(plus, minus)) in acc.iter_mut().zip(&masks) {
                    acc[f] = _mm512_mask_add_epi64(acc[f], plus, acc[f], xv);
                    acc[f] = _mm512_mask_sub_epi64(acc[f], minus, acc[f], xv);
                }
            }
            p += 8;
        }
        hsum(acc)
    }
}
