//! x86-64 AVX-512 kernels for `i32 -> i64` (Layer 0) and `i64 -> i64` (Layers 1..L).

use alloc::vec;
use core::arch::x86_64::*;

/// Whether AVX-512F + AVX-512DQ + AVX-512VL are available on the current CPU.
#[inline]
pub(crate) fn available() -> bool {
    #[cfg(feature = "std")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512dq")
            && std::arch::is_x86_feature_detected!("avx512vl")
    }
    #[cfg(not(feature = "std"))]
    {
        cfg!(all(
            target_feature = "avx512f",
            target_feature = "avx512dq",
            target_feature = "avx512vl"
        ))
    }
}

/// Compute `(sum_a z_a^2, max_a |z_a|)` using AVX-512 `_mm512_mul_epu32`.
pub(crate) fn l2_sq_and_max_abs_i32(z: &[i32]) -> (u128, u32) {
    // SAFETY: Caller checks `available()`.
    unsafe { l2_sq_and_max_abs_i32_inner(z) }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn l2_sq_and_max_abs_i32_inner(z: &[i32]) -> (u128, u32) {
    let n = z.len();
    let ptr = z.as_ptr();
    let mut i = 0usize;
    let mut sum = 0u128;
    let mut vmax = _mm512_setzero_si512();
    while i + 16 <= n {
        let v = _mm512_loadu_si512(ptr.add(i).cast());
        let abs = _mm512_abs_epi32(v);
        vmax = _mm512_max_epu32(vmax, abs);
        let abs_odd = _mm512_srli_epi64::<32>(abs);
        let sq_even = _mm512_mul_epu32(abs, abs);
        let sq_odd = _mm512_mul_epu32(abs_odd, abs_odd);
        let pair = _mm512_add_epi64(sq_even, sq_odd);
        let mut lanes = [0u64; 8];
        _mm512_storeu_si512(lanes.as_mut_ptr().cast(), pair);
        for lane in lanes {
            sum += u128::from(lane);
        }
        i += 16;
    }
    let mut max_lanes = [0u32; 16];
    _mm512_storeu_si512(max_lanes.as_mut_ptr().cast(), vmax);
    let mut max_abs = max_lanes.into_iter().max().unwrap_or(0);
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

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn hsum_s64x8(v: __m512i) -> i64 {
    let mut lanes = [0i64; 8];
    _mm512_storeu_si512(lanes.as_mut_ptr().cast(), v);
    lanes.into_iter().fold(0i64, i64::wrapping_add)
}

/// AVX-512 2-row × 4-fiber layer-0 kernel (`_mm512_mul_epi32`).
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
    // SAFETY: Caller checks `available()`.
    unsafe {
        first_layer_i32_tile4_inner(coeffs_i8, rows, radix, fibers, out, out_stride, col_off);
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments)]
unsafe fn first_layer_i32_tile4_inner(
    coeffs_i8: &[i8],
    rows: usize,
    radix: usize,
    fibers: [&[i32]; 4],
    out: &mut [i64],
    out_stride: usize,
    col_off: usize,
) {
    let zp = [
        fibers[0].as_ptr(),
        fibers[1].as_ptr(),
        fibers[2].as_ptr(),
        fibers[3].as_ptr(),
    ];
    let cp_base = coeffs_i8.as_ptr();
    let mut row = 0usize;
    while row + 2 <= rows {
        let cp0 = cp_base.add(row * radix);
        let cp1 = cp_base.add((row + 1) * radix);
        let mut a0 = [_mm512_setzero_si512(); 4];
        let mut a1 = [_mm512_setzero_si512(); 4];
        let mut p = 0usize;
        while p + 16 <= radix {
            let c0 = _mm512_cvtepi8_epi32(_mm_loadu_si128(cp0.add(p).cast()));
            let c1 = _mm512_cvtepi8_epi32(_mm_loadu_si128(cp1.add(p).cast()));
            let c0_odd = _mm512_srli_epi64::<32>(c0);
            let c1_odd = _mm512_srli_epi64::<32>(c1);
            for ri in 0..4 {
                let zv = _mm512_loadu_si512(zp[ri].add(p).cast());
                let zv_odd = _mm512_srli_epi64::<32>(zv);
                a0[ri] = _mm512_add_epi64(a0[ri], _mm512_mul_epi32(c0, zv));
                a0[ri] = _mm512_add_epi64(a0[ri], _mm512_mul_epi32(c0_odd, zv_odd));
                a1[ri] = _mm512_add_epi64(a1[ri], _mm512_mul_epi32(c1, zv));
                a1[ri] = _mm512_add_epi64(a1[ri], _mm512_mul_epi32(c1_odd, zv_odd));
            }
            p += 16;
        }
        let mut r0 = [
            hsum_s64x8(a0[0]),
            hsum_s64x8(a0[1]),
            hsum_s64x8(a0[2]),
            hsum_s64x8(a0[3]),
        ];
        let mut r1 = [
            hsum_s64x8(a1[0]),
            hsum_s64x8(a1[1]),
            hsum_s64x8(a1[2]),
            hsum_s64x8(a1[3]),
        ];
        while p < radix {
            let k0 = i64::from(*cp0.add(p));
            let k1 = i64::from(*cp1.add(p));
            for ri in 0..4 {
                let z = i64::from(*zp[ri].add(p));
                r0[ri] += k0 * z;
                r1[ri] += k1 * z;
            }
            p += 1;
        }
        out[row * out_stride + col_off..][..4].copy_from_slice(&r0);
        out[(row + 1) * out_stride + col_off..][..4].copy_from_slice(&r1);
        row += 2;
    }
    while row < rows {
        let cp0 = cp_base.add(row * radix);
        let mut a0 = [_mm512_setzero_si512(); 4];
        let mut p = 0usize;
        while p + 16 <= radix {
            let c0 = _mm512_cvtepi8_epi32(_mm_loadu_si128(cp0.add(p).cast()));
            let c0_odd = _mm512_srli_epi64::<32>(c0);
            for ri in 0..4 {
                let zv = _mm512_loadu_si512(zp[ri].add(p).cast());
                let zv_odd = _mm512_srli_epi64::<32>(zv);
                a0[ri] = _mm512_add_epi64(a0[ri], _mm512_mul_epi32(c0, zv));
                a0[ri] = _mm512_add_epi64(a0[ri], _mm512_mul_epi32(c0_odd, zv_odd));
            }
            p += 16;
        }
        let mut r0 = [
            hsum_s64x8(a0[0]),
            hsum_s64x8(a0[1]),
            hsum_s64x8(a0[2]),
            hsum_s64x8(a0[3]),
        ];
        while p < radix {
            let k0 = i64::from(*cp0.add(p));
            for ri in 0..4 {
                r0[ri] += k0 * i64::from(*zp[ri].add(p));
            }
            p += 1;
        }
        out[row * out_stride + col_off..][..4].copy_from_slice(&r0);
        row += 1;
    }
}

/// AVX-512 single-fiber layer-0 kernel.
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
    // SAFETY: Caller checks `available()`.
    unsafe {
        first_layer_i32_single_inner(coeffs_i8, rows, radix, fiber, out, out_stride, col_off);
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments)]
unsafe fn first_layer_i32_single_inner(
    coeffs_i8: &[i8],
    rows: usize,
    radix: usize,
    fiber: &[i32],
    out: &mut [i64],
    out_stride: usize,
    col_off: usize,
) {
    let zp = fiber.as_ptr();
    let cp_base = coeffs_i8.as_ptr();
    for row in 0..rows {
        let cp = cp_base.add(row * radix);
        let mut acc = _mm512_setzero_si512();
        let mut p = 0usize;
        while p + 16 <= radix {
            let cv = _mm512_cvtepi8_epi32(_mm_loadu_si128(cp.add(p).cast()));
            let zv = _mm512_loadu_si512(zp.add(p).cast());
            acc = _mm512_add_epi64(acc, _mm512_mul_epi32(cv, zv));
            acc = _mm512_add_epi64(
                acc,
                _mm512_mul_epi32(_mm512_srli_epi64::<32>(cv), _mm512_srli_epi64::<32>(zv)),
            );
            p += 16;
        }
        let mut sum = hsum_s64x8(acc);
        while p < radix {
            sum += i64::from(*cp.add(p)) * i64::from(*zp.add(p));
            p += 1;
        }
        out[row * out_stride + col_off] = sum;
    }
}

/// AVX-512 `i64 -> i64` dense ternary layer using opmask add/sub (`vpaddq`/`vpsubq`).
pub(crate) fn dense_layer_i64_group(
    c_in: usize,
    c_out: usize,
    radix: usize,
    remaining: usize,
    coeffs_group: &[i8],
    input_group: &[i64],
    out_group: &mut [i64],
) {
    // SAFETY: Caller checks `available()`.
    unsafe {
        dense_layer_i64_group_inner(
            c_in,
            c_out,
            radix,
            remaining,
            coeffs_group,
            input_group,
            out_group,
        );
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn dense_layer_i64_group_inner(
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
    let mut x_tile = vec![0i64; 4 * k];
    let one = _mm512_set1_epi64(1);
    let neg_one = _mm512_set1_epi64(-1);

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
            x_tile.as_ptr().add(k),
            x_tile.as_ptr().add(2 * k),
            x_tile.as_ptr().add(3 * k),
        ];
        for o in 0..c_out {
            let cp = coeffs_group.as_ptr().add(o * k);
            let mut acc = [_mm512_setzero_si512(); 4];
            let mut p = 0usize;
            while p + 8 <= k {
                let cv = _mm512_cvtepi8_epi64(_mm_loadl_epi64(cp.add(p).cast()));
                let pm = _mm512_cmpeq_epi64_mask(cv, one);
                let nm = _mm512_cmpeq_epi64_mask(cv, neg_one);
                for ri in 0..4 {
                    let xv = _mm512_loadu_si512(xp[ri].add(p).cast());
                    acc[ri] = _mm512_mask_add_epi64(acc[ri], pm, acc[ri], xv);
                    acc[ri] = _mm512_mask_sub_epi64(acc[ri], nm, acc[ri], xv);
                }
                p += 8;
            }
            let mut res = [
                hsum_s64x8(acc[0]),
                hsum_s64x8(acc[1]),
                hsum_s64x8(acc[2]),
                hsum_s64x8(acc[3]),
            ];
            while p < k {
                let c = i64::from(*cp.add(p));
                for ri in 0..4 {
                    res[ri] = res[ri].wrapping_add(c.wrapping_mul(*xp[ri].add(p)));
                }
                p += 1;
            }
            out_group[o * next + rem..][..4].copy_from_slice(&res);
        }
        rem += 4;
    }

    while rem < next {
        let x0 = &mut x_tile[..k];
        for i in 0..c_in {
            x0[i * radix..][..radix]
                .copy_from_slice(&input_group[i * remaining + rem * radix..][..radix]);
        }
        let xp0 = x_tile.as_ptr();
        for o in 0..c_out {
            let cp = coeffs_group.as_ptr().add(o * k);
            let mut acc = _mm512_setzero_si512();
            let mut p = 0usize;
            while p + 8 <= k {
                let cv = _mm512_cvtepi8_epi64(_mm_loadl_epi64(cp.add(p).cast()));
                let pm = _mm512_cmpeq_epi64_mask(cv, one);
                let nm = _mm512_cmpeq_epi64_mask(cv, neg_one);
                let xv = _mm512_loadu_si512(xp0.add(p).cast());
                acc = _mm512_mask_add_epi64(acc, pm, acc, xv);
                acc = _mm512_mask_sub_epi64(acc, nm, acc, xv);
                p += 8;
            }
            let mut sum = hsum_s64x8(acc);
            while p < k {
                sum = sum.wrapping_add(i64::from(*cp.add(p)).wrapping_mul(*xp0.add(p)));
                p += 1;
            }
            out_group[o * next + rem] = sum;
        }
        rem += 1;
    }
}
