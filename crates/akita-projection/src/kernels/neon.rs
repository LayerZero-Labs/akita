//! AArch64 NEON kernels for `i32 -> i64` (Layer 0) and `i64 -> i64` (Layers 1..L).
//!
//! The dispatcher checks NEON support before calling these kernels.

use core::arch::aarch64::*;

/// Compute `(sum_a z_a^2, max_a |z_a|)` using NEON `vabsq_s32` + `vmull_u32`.
///
/// Exact for every `i32`, including `i32::MIN` (`vabsq_s32(i32::MIN)` yields
/// `0x8000_0000`, whose `u32` interpretation is `2^31 = i32::MIN.unsigned_abs()`).
pub(crate) fn l2_sq_and_max_abs_i32(z: &[i32]) -> (u128, u32) {
    let n = z.len();
    let ptr = z.as_ptr();
    let mut i = 0usize;
    let mut sum = 0u128;

    // SAFETY: The dispatcher checked NEON support. `i + 4 <= n` keeps loads inside `z`.
    let mut max_abs = unsafe {
        let mut vmax = vdupq_n_u32(0);
        while i + 4 <= n {
            let v = vld1q_s32(ptr.add(i));
            let abs = vreinterpretq_u32_s32(vabsq_s32(v));
            vmax = vmaxq_u32(vmax, abs);
            let sq_lo = vmull_u32(vget_low_u32(abs), vget_low_u32(abs));
            let sq_hi = vmull_high_u32(abs, abs);
            // Each square is <= 2^62, so lane-wise sum <= 2^63 < u64::MAX (zero wrap).
            let pair = vaddq_u64(sq_lo, sq_hi);
            sum += u128::from(vgetq_lane_u64::<0>(pair)) + u128::from(vgetq_lane_u64::<1>(pair));
            i += 4;
        }
        vmaxvq_u32(vmax)
    };
    while i < n {
        let a = z[i].unsigned_abs();
        if a > max_abs {
            max_abs = a;
        }
        let a64 = u64::from(a);
        sum += u128::from(a64 * a64);
        i += 1;
    }
    (sum, max_abs)
}

/// Widen a 16-byte `int8x16_t` into four `int32x4_t` vectors (lanes `0..4`, `4..8`, `8..12`, `12..16`).
#[inline(always)]
unsafe fn widen_s8x16_to_s32x4(v: int8x16_t) -> [int32x4_t; 4] {
    let lo16 = vmovl_s8(vget_low_s8(v));
    let hi16 = vmovl_high_s8(v);
    [
        vmovl_s16(vget_low_s16(lo16)),
        vmovl_high_s16(lo16),
        vmovl_s16(vget_low_s16(hi16)),
        vmovl_high_s16(hi16),
    ]
}

/// 4-row × 4-fiber NEON `vmlal_s32` (`i32 * i32 + i64 -> i64`) layer-0 kernel.
///
/// Accumulates 16 `int64x2_t` vectors in registers (zero spills on AArch64's
/// 32 NEON registers) across `0..radix`, sharing each `i8` coefficient unpack
/// across 4 fibers and each `i32` fiber load across 4 output rows.
#[allow(clippy::too_many_arguments)]
pub(crate) fn first_layer_i32_tile4(
    coeffs_i8: &[i8],
    rows: usize,
    radix: usize,
    fibers: [&[i32]; 4],
    out: &mut [i64],
    out_stride: usize,
    col_off: usize,
) {
    debug_assert_eq!(coeffs_i8.len(), rows * radix);
    let zp = [
        fibers[0].as_ptr(),
        fibers[1].as_ptr(),
        fibers[2].as_ptr(),
        fibers[3].as_ptr(),
    ];
    let cp_base = coeffs_i8.as_ptr();

    let mut row = 0usize;
    while row + 4 <= rows {
        let cp = [
            cp_base.wrapping_add(row * radix),
            cp_base.wrapping_add((row + 1) * radix),
            cp_base.wrapping_add((row + 2) * radix),
            cp_base.wrapping_add((row + 3) * radix),
        ];
        // SAFETY: The dispatcher checked NEON support. `row + 4 <= rows`, every `cp[oi]`
        // addresses `radix` `i8`s, and every `zp[ri]` addresses `radix` `i32`s.
        let sums = unsafe {
            let mut acc = [[vdupq_n_s64(0); 4]; 4];
            let mut p = 0usize;
            while p + 16 <= radix {
                let c0 = widen_s8x16_to_s32x4(vld1q_s8(cp[0].add(p)));
                let c1 = widen_s8x16_to_s32x4(vld1q_s8(cp[1].add(p)));
                let c2 = widen_s8x16_to_s32x4(vld1q_s8(cp[2].add(p)));
                let c3 = widen_s8x16_to_s32x4(vld1q_s8(cp[3].add(p)));
                for sub in 0..4 {
                    let off = p + 4 * sub;
                    let z0 = vld1q_s32(zp[0].add(off));
                    let z1 = vld1q_s32(zp[1].add(off));
                    let z2 = vld1q_s32(zp[2].add(off));
                    let z3 = vld1q_s32(zp[3].add(off));
                    let zv = [z0, z1, z2, z3];
                    let zlo = [
                        vget_low_s32(z0),
                        vget_low_s32(z1),
                        vget_low_s32(z2),
                        vget_low_s32(z3),
                    ];
                    let cv = [c0[sub], c1[sub], c2[sub], c3[sub]];
                    for oi in 0..4 {
                        let clo = vget_low_s32(cv[oi]);
                        for ri in 0..4 {
                            let t = vmlal_s32(acc[oi][ri], clo, zlo[ri]);
                            acc[oi][ri] = vmlal_high_s32(t, cv[oi], zv[ri]);
                        }
                    }
                }
                p += 16;
            }
            let mut res = [[0i64; 4]; 4];
            for oi in 0..4 {
                for ri in 0..4 {
                    res[oi][ri] = vaddvq_s64(acc[oi][ri]);
                }
            }
            while p < radix {
                let z = [
                    i64::from(*zp[0].add(p)),
                    i64::from(*zp[1].add(p)),
                    i64::from(*zp[2].add(p)),
                    i64::from(*zp[3].add(p)),
                ];
                for oi in 0..4 {
                    let c = i64::from(*cp[oi].add(p));
                    for ri in 0..4 {
                        res[oi][ri] += c * z[ri];
                    }
                }
                p += 1;
            }
            res
        };
        for (oi, vals) in sums.iter().enumerate() {
            out[(row + oi) * out_stride + col_off..][..4].copy_from_slice(vals);
        }
        row += 4;
    }

    while row < rows {
        let cp = cp_base.wrapping_add(row * radix);
        // SAFETY: `row < rows`, `cp` addresses `radix` `i8`s, `zp[0..4]` address `radix` `i32`s.
        let sums = unsafe {
            let mut acc = [vdupq_n_s64(0); 4];
            let mut p = 0usize;
            while p + 16 <= radix {
                let c = widen_s8x16_to_s32x4(vld1q_s8(cp.add(p)));
                for (sub, &cv) in c.iter().enumerate() {
                    let off = p + 4 * sub;
                    let clo = vget_low_s32(cv);
                    for ri in 0..4 {
                        let zv = vld1q_s32(zp[ri].add(off));
                        let t = vmlal_s32(acc[ri], clo, vget_low_s32(zv));
                        acc[ri] = vmlal_high_s32(t, cv, zv);
                    }
                }
                p += 16;
            }
            let mut res = [
                vaddvq_s64(acc[0]),
                vaddvq_s64(acc[1]),
                vaddvq_s64(acc[2]),
                vaddvq_s64(acc[3]),
            ];
            while p < radix {
                let c = i64::from(*cp.add(p));
                for ri in 0..4 {
                    res[ri] += c * i64::from(*zp[ri].add(p));
                }
                p += 1;
            }
            res
        };
        out[row * out_stride + col_off..][..4].copy_from_slice(&sums);
        row += 1;
    }
}

/// Single-fiber NEON `vmlal_s32` layer-0 kernel (for tail fibers and partial boundary fiber).
#[allow(clippy::too_many_arguments)]
pub(crate) fn first_layer_i32_single(
    coeffs_i8: &[i8],
    rows: usize,
    radix: usize,
    fiber: &[i32],
    out: &mut [i64],
    out_stride: usize,
    col_off: usize,
) {
    debug_assert_eq!(coeffs_i8.len(), rows * radix);
    debug_assert_eq!(fiber.len(), radix);
    let zp = fiber.as_ptr();
    let cp_base = coeffs_i8.as_ptr();

    let mut row = 0usize;
    while row + 4 <= rows {
        let cp = [
            cp_base.wrapping_add(row * radix),
            cp_base.wrapping_add((row + 1) * radix),
            cp_base.wrapping_add((row + 2) * radix),
            cp_base.wrapping_add((row + 3) * radix),
        ];
        // SAFETY: `row + 4 <= rows`; all slices have length `radix`.
        let sums = unsafe {
            let mut acc = [vdupq_n_s64(0); 4];
            let mut p = 0usize;
            while p + 16 <= radix {
                let c0 = widen_s8x16_to_s32x4(vld1q_s8(cp[0].add(p)));
                let c1 = widen_s8x16_to_s32x4(vld1q_s8(cp[1].add(p)));
                let c2 = widen_s8x16_to_s32x4(vld1q_s8(cp[2].add(p)));
                let c3 = widen_s8x16_to_s32x4(vld1q_s8(cp[3].add(p)));
                for sub in 0..4 {
                    let zv = vld1q_s32(zp.add(p + 4 * sub));
                    let zlo = vget_low_s32(zv);
                    let cv = [c0[sub], c1[sub], c2[sub], c3[sub]];
                    for oi in 0..4 {
                        let t = vmlal_s32(acc[oi], vget_low_s32(cv[oi]), zlo);
                        acc[oi] = vmlal_high_s32(t, cv[oi], zv);
                    }
                }
                p += 16;
            }
            let mut res = [
                vaddvq_s64(acc[0]),
                vaddvq_s64(acc[1]),
                vaddvq_s64(acc[2]),
                vaddvq_s64(acc[3]),
            ];
            while p < radix {
                let z = i64::from(*zp.add(p));
                for oi in 0..4 {
                    res[oi] += i64::from(*cp[oi].add(p)) * z;
                }
                p += 1;
            }
            res
        };
        for (oi, &v) in sums.iter().enumerate() {
            out[(row + oi) * out_stride + col_off] = v;
        }
        row += 4;
    }
    while row < rows {
        let c = &coeffs_i8[row * radix..][..radix];
        let mut acc = 0i64;
        for (&ci, &zi) in c.iter().zip(fiber) {
            acc += i64::from(ci) * i64::from(zi);
        }
        out[row * out_stride + col_off] = acc;
        row += 1;
    }
}

/// Widen a 16-byte `int8x16_t` into eight `int64x2_t` vectors.
#[inline(always)]
unsafe fn widen_s8x16_to_s64x2(v: int8x16_t) -> [int64x2_t; 8] {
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

/// NEON `i64 -> i64` ternary multiply-accumulate for one group.
///
/// Uses branchless masked `vaddq_s64` / `vsubq_s64` (`(x & (c == 1)) - (x & (c == -1))`)
/// across 2-row × 4-fiber tiles (and 4-row × 1-fiber tiles for `next < 4`).
pub(crate) fn dense_layer_i64_group(
    c_in: usize,
    c_out: usize,
    radix: usize,
    remaining: usize,
    coeffs_group: &[i8],
    input_group: &[i64],
    out_group: &mut [i64],
) {
    let k = c_in * radix;
    let next = remaining / radix;
    debug_assert_eq!(coeffs_group.len(), c_out * k);
    debug_assert_eq!(input_group.len(), c_in * remaining);
    debug_assert_eq!(out_group.len(), c_out * next);

    let mut x_tile = vec![0i64; 4 * k];
    let mut rem = 0usize;
    while rem + 4 <= next {
        for i in 0..c_in {
            let base = i * remaining + rem * radix;
            for r in 0..4 {
                x_tile[r * k + i * radix..][..radix]
                    .copy_from_slice(&input_group[base + r * radix..][..radix]);
            }
        }
        let xp = [
            x_tile.as_ptr(),
            x_tile.as_ptr().wrapping_add(k),
            x_tile.as_ptr().wrapping_add(2 * k),
            x_tile.as_ptr().wrapping_add(3 * k),
        ];

        let mut o = 0usize;
        while o + 2 <= c_out {
            let cp0 = coeffs_group.as_ptr().wrapping_add(o * k);
            let cp1 = coeffs_group.as_ptr().wrapping_add((o + 1) * k);
            // SAFETY: The dispatcher checked NEON support. `o + 2 <= c_out`, all pointers cover `k` elements.
            let sums = unsafe {
                let one = vdupq_n_s64(1);
                let neg_one = vdupq_n_s64(-1);
                let mut a0 = [vdupq_n_s64(0); 4];
                let mut a1 = [vdupq_n_s64(0); 4];
                let mut p = 0usize;
                while p + 16 <= k {
                    let c0 = widen_s8x16_to_s64x2(vld1q_s8(cp0.add(p)));
                    let c1 = widen_s8x16_to_s64x2(vld1q_s8(cp1.add(p)));
                    for sub in 0..8 {
                        let off = p + 2 * sub;
                        let p0 = vreinterpretq_s64_u64(vceqq_s64(c0[sub], one));
                        let n0 = vreinterpretq_s64_u64(vceqq_s64(c0[sub], neg_one));
                        let p1 = vreinterpretq_s64_u64(vceqq_s64(c1[sub], one));
                        let n1 = vreinterpretq_s64_u64(vceqq_s64(c1[sub], neg_one));
                        for ri in 0..4 {
                            let xv = vld1q_s64(xp[ri].add(off));
                            a0[ri] = vaddq_s64(a0[ri], vandq_s64(xv, p0));
                            a0[ri] = vsubq_s64(a0[ri], vandq_s64(xv, n0));
                            a1[ri] = vaddq_s64(a1[ri], vandq_s64(xv, p1));
                            a1[ri] = vsubq_s64(a1[ri], vandq_s64(xv, n1));
                        }
                    }
                    p += 16;
                }
                let mut res = [
                    [
                        vaddvq_s64(a0[0]),
                        vaddvq_s64(a0[1]),
                        vaddvq_s64(a0[2]),
                        vaddvq_s64(a0[3]),
                    ],
                    [
                        vaddvq_s64(a1[0]),
                        vaddvq_s64(a1[1]),
                        vaddvq_s64(a1[2]),
                        vaddvq_s64(a1[3]),
                    ],
                ];
                while p < k {
                    let k0 = i64::from(*cp0.add(p));
                    let k1 = i64::from(*cp1.add(p));
                    for ri in 0..4 {
                        let x = *xp[ri].add(p);
                        res[0][ri] = res[0][ri].wrapping_add(k0.wrapping_mul(x));
                        res[1][ri] = res[1][ri].wrapping_add(k1.wrapping_mul(x));
                    }
                    p += 1;
                }
                res
            };
            out_group[o * next + rem..][..4].copy_from_slice(&sums[0]);
            out_group[(o + 1) * next + rem..][..4].copy_from_slice(&sums[1]);
            o += 2;
        }
        while o < c_out {
            let cp0 = coeffs_group.as_ptr().wrapping_add(o * k);
            // SAFETY: `o < c_out`; pointers cover `k` elements.
            let sums = unsafe {
                let one = vdupq_n_s64(1);
                let neg_one = vdupq_n_s64(-1);
                let mut a0 = [vdupq_n_s64(0); 4];
                let mut p = 0usize;
                while p + 16 <= k {
                    let c0 = widen_s8x16_to_s64x2(vld1q_s8(cp0.add(p)));
                    for (sub, &cv) in c0.iter().enumerate() {
                        let off = p + 2 * sub;
                        let p0 = vreinterpretq_s64_u64(vceqq_s64(cv, one));
                        let n0 = vreinterpretq_s64_u64(vceqq_s64(cv, neg_one));
                        for ri in 0..4 {
                            let xv = vld1q_s64(xp[ri].add(off));
                            a0[ri] = vaddq_s64(a0[ri], vandq_s64(xv, p0));
                            a0[ri] = vsubq_s64(a0[ri], vandq_s64(xv, n0));
                        }
                    }
                    p += 16;
                }
                let mut res = [
                    vaddvq_s64(a0[0]),
                    vaddvq_s64(a0[1]),
                    vaddvq_s64(a0[2]),
                    vaddvq_s64(a0[3]),
                ];
                while p < k {
                    let k0 = i64::from(*cp0.add(p));
                    for ri in 0..4 {
                        res[ri] = res[ri].wrapping_add(k0.wrapping_mul(*xp[ri].add(p)));
                    }
                    p += 1;
                }
                res
            };
            out_group[o * next + rem..][..4].copy_from_slice(&sums);
            o += 1;
        }
        rem += 4;
    }

    while rem < next {
        let x0 = &mut x_tile[..k];
        for i in 0..c_in {
            let src = &input_group[i * remaining + rem * radix..][..radix];
            x0[i * radix..][..radix].copy_from_slice(src);
        }
        let xp0 = x_tile.as_ptr();
        let mut o = 0usize;
        while o + 4 <= c_out {
            let cp = [
                coeffs_group.as_ptr().wrapping_add(o * k),
                coeffs_group.as_ptr().wrapping_add((o + 1) * k),
                coeffs_group.as_ptr().wrapping_add((o + 2) * k),
                coeffs_group.as_ptr().wrapping_add((o + 3) * k),
            ];
            // SAFETY: `o + 4 <= c_out`, all pointers cover `k` elements.
            let sums = unsafe {
                let one = vdupq_n_s64(1);
                let neg_one = vdupq_n_s64(-1);
                let mut acc = [vdupq_n_s64(0); 4];
                let mut p = 0usize;
                while p + 16 <= k {
                    let c0 = widen_s8x16_to_s64x2(vld1q_s8(cp[0].add(p)));
                    let c1 = widen_s8x16_to_s64x2(vld1q_s8(cp[1].add(p)));
                    let c2 = widen_s8x16_to_s64x2(vld1q_s8(cp[2].add(p)));
                    let c3 = widen_s8x16_to_s64x2(vld1q_s8(cp[3].add(p)));
                    for sub in 0..8 {
                        let xv = vld1q_s64(xp0.add(p + 2 * sub));
                        let cvs = [c0[sub], c1[sub], c2[sub], c3[sub]];
                        for oi in 0..4 {
                            let pm = vreinterpretq_s64_u64(vceqq_s64(cvs[oi], one));
                            let nm = vreinterpretq_s64_u64(vceqq_s64(cvs[oi], neg_one));
                            acc[oi] = vaddq_s64(acc[oi], vandq_s64(xv, pm));
                            acc[oi] = vsubq_s64(acc[oi], vandq_s64(xv, nm));
                        }
                    }
                    p += 16;
                }
                let mut res = [
                    vaddvq_s64(acc[0]),
                    vaddvq_s64(acc[1]),
                    vaddvq_s64(acc[2]),
                    vaddvq_s64(acc[3]),
                ];
                while p < k {
                    let x = *xp0.add(p);
                    for oi in 0..4 {
                        res[oi] = res[oi].wrapping_add(i64::from(*cp[oi].add(p)).wrapping_mul(x));
                    }
                    p += 1;
                }
                res
            };
            for (oi, &v) in sums.iter().enumerate() {
                out_group[(o + oi) * next + rem] = v;
            }
            o += 4;
        }
        while o < c_out {
            let c0 = &coeffs_group[o * k..][..k];
            let mut acc = 0i64;
            for (&ci, &xi) in c0.iter().zip(&x_tile[..k]) {
                acc = acc.wrapping_add(i64::from(ci).wrapping_mul(xi));
            }
            out_group[o * next + rem] = acc;
            o += 1;
        }
        rem += 1;
    }
}

pub(crate) fn accum_selector_limb_rows(
    acc: &mut [[u64; 4]],
    mut bytes: &[u8],
    stride: usize,
    start: usize,
    luts: &[super::SelectorLimbLut],
    mut first: bool,
) {
    let (batches, tail) = luts.as_chunks::<8>();
    for batch in batches {
        accum_selector_batch_neon(acc, bytes, stride, start, batch, first);
        bytes = &bytes[8 * stride..];
        first = false;
    }
    let (batches, tail) = tail.as_chunks::<4>();
    for batch in batches {
        accum_selector_batch_neon(acc, bytes, stride, start, batch, first);
        bytes = &bytes[4 * stride..];
        first = false;
    }
    super::portable::accum_selector_limb_rows(acc, bytes, stride, start, tail, first);
}

/// Widen and add eight or four rows while holding four columns in eight NEON registers.
fn accum_selector_batch_neon<const B: usize>(
    acc: &mut [[u64; 4]],
    bytes: &[u8],
    stride: usize,
    start: usize,
    luts: &[super::SelectorLimbLut; B],
    first: bool,
) {
    let width = acc.len();
    let rows: [*const u8; B] =
        core::array::from_fn(|j| bytes[j * stride + start..][..width].as_ptr());
    let (columns, tail) = acc.as_chunks_mut::<4>();
    for (tile, columns) in columns.iter_mut().enumerate() {
        // SAFETY: The dispatcher checked NEON support. Every row was sliced to
        // `width`, so the four selectors at `4 * tile` are in bounds.
        // Each selector indexes a full four-limb LUT entry. Each load or
        // store of two accumulator limbs fits within its four-limb column.
        unsafe {
            let mut sums = columns.each_ref().map(|column| {
                if first {
                    (vdupq_n_u64(0), vdupq_n_u64(0))
                } else {
                    let ptr = column.as_ptr();
                    (vld1q_u64(ptr), vld1q_u64(ptr.add(2)))
                }
            });
            for (row, lut) in rows.into_iter().zip(luts) {
                let selectors = row.add(4 * tile).cast::<[u8; 4]>().read_unaligned();
                for ((lo, hi), selector) in sums.iter_mut().zip(selectors) {
                    let limbs = vld1q_u32(lut[usize::from(selector)].as_ptr());
                    *lo = vaddw_u32(*lo, vget_low_u32(limbs));
                    *hi = vaddw_high_u32(*hi, limbs);
                }
            }
            for (column, (lo, hi)) in columns.iter_mut().zip(sums) {
                let ptr = column.as_mut_ptr();
                vst1q_u64(ptr, lo);
                vst1q_u64(ptr.add(2), hi);
            }
        }
    }
    if !tail.is_empty() {
        super::portable::accum_selector_limb_rows(
            tail,
            bytes,
            stride,
            start + 4 * columns.len(),
            luts,
            first,
        );
    }
}
