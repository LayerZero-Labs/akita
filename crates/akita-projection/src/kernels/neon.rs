//! AArch64 NEON steps for `i32 -> i64` (layer 0), `i64 -> i64` (layers 1..L)
//! and the selector limb sums.

use core::arch::aarch64::*;

use super::{common_len, Dot, SelectorLimbLut, SelectorRows};

/// The NEON backend.
pub(super) struct Neon;

/// Compute `(sum_a z_a^2, max_a |z_a|)` using NEON `vabsq_s32` + `vmull_u32`.
///
/// Exact for every `i32`, including `i32::MIN` (`vabsq_s32(i32::MIN)` yields
/// `0x8000_0000`, whose `u32` interpretation is `2^31 = i32::MIN.unsigned_abs()`).
///
/// # Safety
///
/// The CPU must support NEON.
#[target_feature(enable = "neon")]
pub(super) unsafe fn l2_sq_and_max_abs_i32(z: &[i32]) -> (u128, u32) {
    let (vectors, tail) = z.as_chunks::<4>();
    let mut sum = 0u128;
    let mut vmax = vdupq_n_u32(0);
    for v in vectors {
        // SAFETY: Each chunk holds four `i32`s.
        let v = unsafe { vld1q_s32(v.as_ptr()) };
        let abs = vreinterpretq_u32_s32(vabsq_s32(v));
        vmax = vmaxq_u32(vmax, abs);
        let sq_lo = vmull_u32(vget_low_u32(abs), vget_low_u32(abs));
        let sq_hi = vmull_high_u32(abs, abs);
        // Each square is <= 2^62, so lane-wise sum <= 2^63 < u64::MAX (zero wrap).
        let pair = vaddq_u64(sq_lo, sq_hi);
        sum += u128::from(vgetq_lane_u64::<0>(pair)) + u128::from(vgetq_lane_u64::<1>(pair));
    }
    let (tail_sum, tail_max) = super::portable::l2_sq_and_max_abs_i32(tail);
    (sum + tail_sum, vmaxvq_u32(vmax).max(tail_max))
}

/// Widen a 16-byte `int8x16_t` into four `int32x4_t` vectors (lanes `0..4`, `4..8`, `8..12`, `12..16`).
#[target_feature(enable = "neon")]
#[inline]
fn widen_s8x16_to_s32x4(v: int8x16_t) -> [int32x4_t; 4] {
    let lo16 = vmovl_s8(vget_low_s8(v));
    let hi16 = vmovl_high_s8(v);
    [
        vmovl_s16(vget_low_s16(lo16)),
        vmovl_high_s16(lo16),
        vmovl_s16(vget_low_s16(hi16)),
        vmovl_high_s16(hi16),
    ]
}

/// Widen a 16-byte `int8x16_t` into eight `int64x2_t` vectors.
#[target_feature(enable = "neon")]
#[inline]
fn widen_s8x16_to_s64x2(v: int8x16_t) -> [int64x2_t; 8] {
    let [a, b, c, d] = widen_s8x16_to_s32x4(v);
    [
        vmovl_s32(vget_low_s32(a)),
        vmovl_high_s32(a),
        vmovl_s32(vget_low_s32(b)),
        vmovl_high_s32(b),
        vmovl_s32(vget_low_s32(c)),
        vmovl_high_s32(c),
        vmovl_s32(vget_low_s32(d)),
        vmovl_high_s32(d),
    ]
}

/// `vmlal_s32` (`i32 * i32 + i64 -> i64`) tiles. Each coefficient unpack is
/// shared across the `F` fibers and each fiber load across the `R` rows. A
/// 4 x 4 tile holds its 16 `int64x2_t` sums in registers.
impl Dot<i32> for Neon {
    const STEP: usize = 16;

    /// # Safety
    ///
    /// The CPU must support NEON.
    #[target_feature(enable = "neon")]
    unsafe fn dot<const R: usize, const F: usize>(c: [&[i8]; R], x: [&[i32]; F]) -> [[i64; F]; R] {
        let n = common_len(&c, &x);
        let mut acc = [[vdupq_n_s64(0); F]; R];
        let mut p = 0;
        while p + 16 <= n {
            let mut cv = [[vdupq_n_s32(0); 4]; R];
            for (cv, c) in cv.iter_mut().zip(c) {
                // SAFETY: `p + 16 <= n` and every row holds `n` coefficients.
                *cv = widen_s8x16_to_s32x4(unsafe { vld1q_s8(c.as_ptr().add(p)) });
            }
            for sub in 0..4 {
                for (f, x) in x.iter().enumerate() {
                    // SAFETY: `p + 4 * sub + 4 <= n` and every fiber holds `n` values.
                    let zv = unsafe { vld1q_s32(x.as_ptr().add(p + 4 * sub)) };
                    let zlo = vget_low_s32(zv);
                    for (acc, cv) in acc.iter_mut().zip(&cv) {
                        let t = vmlal_s32(acc[f], vget_low_s32(cv[sub]), zlo);
                        acc[f] = vmlal_high_s32(t, cv[sub], zv);
                    }
                }
            }
            p += 16;
        }
        let mut sums = [[0; F]; R];
        for (sums, acc) in sums.iter_mut().zip(acc) {
            for (sum, acc) in sums.iter_mut().zip(acc) {
                *sum = vaddvq_s64(acc);
            }
        }
        sums
    }
}

/// Ternary multiply-accumulate with branchless masked `vaddq_s64` / `vsubq_s64`:
/// `(x & (c == 1)) - (x & (c == -1))`.
impl Dot<i64> for Neon {
    const STEP: usize = 16;

    /// # Safety
    ///
    /// The CPU must support NEON.
    #[target_feature(enable = "neon")]
    unsafe fn dot<const R: usize, const F: usize>(c: [&[i8]; R], x: [&[i64]; F]) -> [[i64; F]; R] {
        let n = common_len(&c, &x);
        let one = vdupq_n_s64(1);
        let neg_one = vdupq_n_s64(-1);
        let mut acc = [[vdupq_n_s64(0); F]; R];
        let mut p = 0;
        while p + 16 <= n {
            let mut cv = [[vdupq_n_s64(0); 8]; R];
            for (cv, c) in cv.iter_mut().zip(c) {
                // SAFETY: `p + 16 <= n` and every row holds `n` coefficients.
                *cv = widen_s8x16_to_s64x2(unsafe { vld1q_s8(c.as_ptr().add(p)) });
            }
            for sub in 0..8 {
                let mut masks = [[vdupq_n_s64(0); 2]; R];
                for (mask, cv) in masks.iter_mut().zip(&cv) {
                    *mask = [
                        vreinterpretq_s64_u64(vceqq_s64(cv[sub], one)),
                        vreinterpretq_s64_u64(vceqq_s64(cv[sub], neg_one)),
                    ];
                }
                for (f, x) in x.iter().enumerate() {
                    // SAFETY: `p + 2 * sub + 2 <= n` and every fiber holds `n` values.
                    let xv = unsafe { vld1q_s64(x.as_ptr().add(p + 2 * sub)) };
                    for (acc, [plus, minus]) in acc.iter_mut().zip(masks) {
                        acc[f] = vaddq_s64(acc[f], vandq_s64(xv, plus));
                        acc[f] = vsubq_s64(acc[f], vandq_s64(xv, minus));
                    }
                }
            }
            p += 16;
        }
        let mut sums = [[0; F]; R];
        for (sums, acc) in sums.iter_mut().zip(acc) {
            for (sum, acc) in sums.iter_mut().zip(acc) {
                *sum = vaddvq_s64(acc);
            }
        }
        sums
    }
}

/// Widen and add `B` rows while holding four columns in eight NEON registers.
impl SelectorRows for Neon {
    /// # Safety
    ///
    /// The CPU must support NEON.
    #[target_feature(enable = "neon")]
    unsafe fn add_rows<const B: usize>(
        tiles: &mut [[[u64; 4]; 4]],
        rows: [&[[u8; 4]]; B],
        luts: &[SelectorLimbLut; B],
        first: bool,
    ) {
        assert!(rows.iter().all(|row| row.len() >= tiles.len()));
        for (tile, columns) in tiles.iter_mut().enumerate() {
            let mut sums = [(vdupq_n_u64(0), vdupq_n_u64(0)); 4];
            if !first {
                for (sum, column) in sums.iter_mut().zip(&*columns) {
                    // SAFETY: Each column holds four `u64` limbs.
                    *sum = unsafe { (vld1q_u64(column.as_ptr()), vld1q_u64(column[2..].as_ptr())) };
                }
            }
            for (row, lut) in rows.iter().zip(luts) {
                for ((lo, hi), &selector) in sums.iter_mut().zip(&row[tile]) {
                    // SAFETY: Each LUT entry holds four `u32` limbs.
                    let limbs = unsafe { vld1q_u32(lut[usize::from(selector)].as_ptr()) };
                    *lo = vaddw_u32(*lo, vget_low_u32(limbs));
                    *hi = vaddw_high_u32(*hi, limbs);
                }
            }
            for (column, (lo, hi)) in columns.iter_mut().zip(sums) {
                // SAFETY: Each column holds four `u64` limbs.
                unsafe {
                    vst1q_u64(column.as_mut_ptr(), lo);
                    vst1q_u64(column[2..].as_mut_ptr(), hi);
                }
            }
        }
    }
}
