//! x86-64 AVX2 steps for `i32 -> i64` (layer 0), `i64 -> i64` (layers 1..L)
//! and the selector limb sums.

use core::arch::x86_64::*;

use super::{common_len, Dot, SelectorLimbLut, SelectorRows};

/// The AVX2 backend.
pub(super) struct Avx2;

/// Whether AVX2 is available on the current CPU.
#[inline]
pub(crate) fn available() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
}

/// Compute `(sum_a z_a^2, max_a |z_a|)` using AVX2 `_mm256_mul_epu32`.
///
/// # Safety
///
/// The CPU must support AVX2.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn l2_sq_and_max_abs_i32(z: &[i32]) -> (u128, u32) {
    let (vectors, tail) = z.as_chunks::<8>();
    let mut sum = 0u128;
    let mut vmax = _mm256_setzero_si256();
    for v in vectors {
        // SAFETY: Each chunk holds eight `i32`s.
        let v = unsafe { _mm256_loadu_si256(v.as_ptr().cast()) };
        let abs = _mm256_abs_epi32(v);
        vmax = _mm256_max_epu32(vmax, abs);
        let abs_odd = _mm256_srli_epi64::<32>(abs);
        let sq_even = _mm256_mul_epu32(abs, abs);
        let sq_odd = _mm256_mul_epu32(abs_odd, abs_odd);
        for lane in lanes::<u64, 4>(_mm256_add_epi64(sq_even, sq_odd)) {
            sum += u128::from(lane);
        }
    }
    let max_abs = lanes::<u32, 8>(vmax).into_iter().max().unwrap_or(0);
    let (tail_sum, tail_max) = super::portable::l2_sq_and_max_abs_i32(tail);
    (sum + tail_sum, max_abs.max(tail_max))
}

/// Store the lanes of `v` as `N` values of type `T`.
#[target_feature(enable = "avx2")]
#[inline]
fn lanes<T: Copy + Default, const N: usize>(v: __m256i) -> [T; N] {
    assert_eq!(size_of::<[T; N]>(), size_of::<__m256i>());
    let mut lanes = [T::default(); N];
    // SAFETY: `lanes` holds 32 bytes, checked above.
    unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast(), v) };
    lanes
}

#[target_feature(enable = "avx2")]
#[inline]
fn hsum<const R: usize, const F: usize>(acc: [[__m256i; F]; R]) -> [[i64; F]; R] {
    let mut sums = [[0; F]; R];
    for (sums, acc) in sums.iter_mut().zip(acc) {
        for (sum, acc) in sums.iter_mut().zip(acc) {
            *sum = lanes::<i64, 4>(acc).into_iter().fold(0, i64::wrapping_add);
        }
    }
    sums
}

/// `_mm256_mul_epi32` tiles. Each multiply takes the even (or, after a shift,
/// the odd) `i32` lanes of the coefficients and the fiber values.
impl Dot<i32> for Avx2 {
    const STEP: usize = 8;

    /// # Safety
    ///
    /// The CPU must support AVX2.
    #[target_feature(enable = "avx2")]
    unsafe fn dot<const R: usize, const F: usize>(c: [&[i8]; R], x: [&[i32]; F]) -> [[i64; F]; R] {
        let n = common_len(&c, &x);
        let mut acc = [[_mm256_setzero_si256(); F]; R];
        let mut p = 0;
        while p + 8 <= n {
            let mut cv = [(_mm256_setzero_si256(), _mm256_setzero_si256()); R];
            for (cv, c) in cv.iter_mut().zip(c) {
                // SAFETY: `p + 8 <= n` and every row holds `n` coefficients.
                let even =
                    _mm256_cvtepi8_epi32(unsafe { _mm_loadl_epi64(c.as_ptr().add(p).cast()) });
                *cv = (even, _mm256_srli_epi64::<32>(even));
            }
            for (f, x) in x.iter().enumerate() {
                // SAFETY: `p + 8 <= n` and every fiber holds `n` values.
                let zv = unsafe { _mm256_loadu_si256(x.as_ptr().add(p).cast()) };
                let zv_odd = _mm256_srli_epi64::<32>(zv);
                for (acc, &(even, odd)) in acc.iter_mut().zip(&cv) {
                    acc[f] = _mm256_add_epi64(acc[f], _mm256_mul_epi32(even, zv));
                    acc[f] = _mm256_add_epi64(acc[f], _mm256_mul_epi32(odd, zv_odd));
                }
            }
            p += 8;
        }
        hsum(acc)
    }
}

/// Ternary multiply-accumulate with masked `_mm256_add_epi64` /
/// `_mm256_sub_epi64`: `(x & (c == 1)) - (x & (c == -1))`.
impl Dot<i64> for Avx2 {
    const STEP: usize = 4;

    /// # Safety
    ///
    /// The CPU must support AVX2.
    #[target_feature(enable = "avx2")]
    unsafe fn dot<const R: usize, const F: usize>(c: [&[i8]; R], x: [&[i64]; F]) -> [[i64; F]; R] {
        let n = common_len(&c, &x);
        let one = _mm256_set1_epi64x(1);
        let neg_one = _mm256_set1_epi64x(-1);
        let mut acc = [[_mm256_setzero_si256(); F]; R];
        let mut p = 0;
        while p + 4 <= n {
            let mut masks = [(_mm256_setzero_si256(), _mm256_setzero_si256()); R];
            for (mask, c) in masks.iter_mut().zip(c) {
                // SAFETY: `p + 4 <= n` and every row holds `n` coefficients.
                let four = unsafe { c.as_ptr().add(p).cast::<i32>().read_unaligned() };
                let cv = _mm256_cvtepi8_epi64(_mm_cvtsi32_si128(four));
                *mask = (_mm256_cmpeq_epi64(cv, one), _mm256_cmpeq_epi64(cv, neg_one));
            }
            for (f, x) in x.iter().enumerate() {
                // SAFETY: `p + 4 <= n` and every fiber holds `n` values.
                let xv = unsafe { _mm256_loadu_si256(x.as_ptr().add(p).cast()) };
                for (acc, &(plus, minus)) in acc.iter_mut().zip(&masks) {
                    acc[f] = _mm256_add_epi64(acc[f], _mm256_and_si256(xv, plus));
                    acc[f] = _mm256_sub_epi64(acc[f], _mm256_and_si256(xv, minus));
                }
            }
            p += 4;
        }
        hsum(acc)
    }
}

/// Widen and add `B` rows while holding four columns in YMM registers.
impl SelectorRows for Avx2 {
    /// # Safety
    ///
    /// The CPU must support AVX2.
    #[target_feature(enable = "avx2")]
    unsafe fn add_rows<const B: usize>(
        tiles: &mut [[[u64; 4]; 4]],
        rows: [&[[u8; 4]]; B],
        luts: &[SelectorLimbLut; B],
        first: bool,
    ) {
        assert!(rows.iter().all(|row| row.len() >= tiles.len()));
        for (tile, columns) in tiles.iter_mut().enumerate() {
            let mut sums = [_mm256_setzero_si256(); 4];
            if !first {
                for (sum, column) in sums.iter_mut().zip(&*columns) {
                    // SAFETY: Each column holds four `u64` limbs.
                    *sum = unsafe { _mm256_loadu_si256(column.as_ptr().cast()) };
                }
            }
            for (row, lut) in rows.iter().zip(luts) {
                for (sum, &selector) in sums.iter_mut().zip(&row[tile]) {
                    // SAFETY: Each LUT entry holds four `u32` limbs.
                    let entry =
                        unsafe { _mm_loadu_si128(lut[usize::from(selector)].as_ptr().cast()) };
                    *sum = _mm256_add_epi64(*sum, _mm256_cvtepu32_epi64(entry));
                }
            }
            for (column, sum) in columns.iter_mut().zip(sums) {
                // SAFETY: Each column holds four `u64` limbs.
                unsafe { _mm256_storeu_si256(column.as_mut_ptr().cast(), sum) };
            }
        }
    }
}
