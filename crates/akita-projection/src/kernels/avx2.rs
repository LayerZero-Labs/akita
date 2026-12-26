//! x86-64 AVX2 kernels for `i32 -> i64` (Layer 0) and `i64 -> i64` (Layers 1..L).

use core::arch::x86_64::*;

/// Whether AVX2 is available on the current CPU.
#[inline]
pub(crate) fn available() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
}

/// Compute `(sum_a z_a^2, max_a |z_a|)` using AVX2 `_mm256_mul_epu32`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn l2_sq_and_max_abs_i32(z: &[i32]) -> (u128, u32) {
    let n = z.len();
    let ptr = z.as_ptr();
    let mut i = 0usize;
    let mut sum = 0u128;
    let mut vmax = _mm256_setzero_si256();
    while i + 8 <= n {
        let v = _mm256_loadu_si256(ptr.add(i).cast());
        let abs = _mm256_abs_epi32(v);
        vmax = _mm256_max_epu32(vmax, abs);
        let abs_odd = _mm256_srli_epi64::<32>(abs);
        let sq_even = _mm256_mul_epu32(abs, abs);
        let sq_odd = _mm256_mul_epu32(abs_odd, abs_odd);
        let pair = _mm256_add_epi64(sq_even, sq_odd);
        let mut lanes = [0u64; 4];
        _mm256_storeu_si256(lanes.as_mut_ptr().cast(), pair);
        sum += u128::from(lanes[0])
            + u128::from(lanes[1])
            + u128::from(lanes[2])
            + u128::from(lanes[3]);
        i += 8;
    }
    let mut max_lanes = [0u32; 8];
    _mm256_storeu_si256(max_lanes.as_mut_ptr().cast(), vmax);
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

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_s64x4(v: __m256i) -> i64 {
    let mut lanes = [0i64; 4];
    _mm256_storeu_si256(lanes.as_mut_ptr().cast(), v);
    lanes[0]
        .wrapping_add(lanes[1])
        .wrapping_add(lanes[2])
        .wrapping_add(lanes[3])
}

/// AVX2 2-row × 4-fiber layer-0 kernel (`_mm256_mul_epi32`).
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn first_layer_i32_tile4(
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
        let mut a0 = [_mm256_setzero_si256(); 4];
        let mut a1 = [_mm256_setzero_si256(); 4];
        let mut p = 0usize;
        while p + 8 <= radix {
            let c0_lo = _mm_loadl_epi64(cp0.add(p).cast());
            let c1_lo = _mm_loadl_epi64(cp1.add(p).cast());
            let c0 = _mm256_cvtepi8_epi32(c0_lo);
            let c1 = _mm256_cvtepi8_epi32(c1_lo);
            let c0_odd = _mm256_srli_epi64::<32>(c0);
            let c1_odd = _mm256_srli_epi64::<32>(c1);
            for ri in 0..4 {
                let zv = _mm256_loadu_si256(zp[ri].add(p).cast());
                let zv_odd = _mm256_srli_epi64::<32>(zv);
                a0[ri] = _mm256_add_epi64(a0[ri], _mm256_mul_epi32(c0, zv));
                a0[ri] = _mm256_add_epi64(a0[ri], _mm256_mul_epi32(c0_odd, zv_odd));
                a1[ri] = _mm256_add_epi64(a1[ri], _mm256_mul_epi32(c1, zv));
                a1[ri] = _mm256_add_epi64(a1[ri], _mm256_mul_epi32(c1_odd, zv_odd));
            }
            p += 8;
        }
        let mut r0 = [
            hsum_s64x4(a0[0]),
            hsum_s64x4(a0[1]),
            hsum_s64x4(a0[2]),
            hsum_s64x4(a0[3]),
        ];
        let mut r1 = [
            hsum_s64x4(a1[0]),
            hsum_s64x4(a1[1]),
            hsum_s64x4(a1[2]),
            hsum_s64x4(a1[3]),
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
        let mut a0 = [_mm256_setzero_si256(); 4];
        let mut p = 0usize;
        while p + 8 <= radix {
            let c0 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(cp0.add(p).cast()));
            let c0_odd = _mm256_srli_epi64::<32>(c0);
            for ri in 0..4 {
                let zv = _mm256_loadu_si256(zp[ri].add(p).cast());
                let zv_odd = _mm256_srli_epi64::<32>(zv);
                a0[ri] = _mm256_add_epi64(a0[ri], _mm256_mul_epi32(c0, zv));
                a0[ri] = _mm256_add_epi64(a0[ri], _mm256_mul_epi32(c0_odd, zv_odd));
            }
            p += 8;
        }
        let mut r0 = [
            hsum_s64x4(a0[0]),
            hsum_s64x4(a0[1]),
            hsum_s64x4(a0[2]),
            hsum_s64x4(a0[3]),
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

/// AVX2 single-fiber layer-0 kernel.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn first_layer_i32_single(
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
        let mut acc = _mm256_setzero_si256();
        let mut p = 0usize;
        while p + 8 <= radix {
            let cv = _mm256_cvtepi8_epi32(_mm_loadl_epi64(cp.add(p).cast()));
            let zv = _mm256_loadu_si256(zp.add(p).cast());
            acc = _mm256_add_epi64(acc, _mm256_mul_epi32(cv, zv));
            acc = _mm256_add_epi64(
                acc,
                _mm256_mul_epi32(_mm256_srli_epi64::<32>(cv), _mm256_srli_epi64::<32>(zv)),
            );
            p += 8;
        }
        let mut sum = hsum_s64x4(acc);
        while p < radix {
            sum += i64::from(*cp.add(p)) * i64::from(*zp.add(p));
            p += 1;
        }
        out[row * out_stride + col_off] = sum;
    }
}

/// AVX2 `i64 -> i64` dense ternary layer for one group.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn dense_layer_i64_group(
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
    let one = _mm256_set1_epi64x(1);
    let neg_one = _mm256_set1_epi64x(-1);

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
            let mut acc = [_mm256_setzero_si256(); 4];
            let mut p = 0usize;
            while p + 4 <= k {
                let c_lo = _mm_cvtsi32_si128(core::ptr::read_unaligned(cp.add(p).cast::<i32>()));
                let cv = _mm256_cvtepi8_epi64(c_lo);
                let pm = _mm256_cmpeq_epi64(cv, one);
                let nm = _mm256_cmpeq_epi64(cv, neg_one);
                for ri in 0..4 {
                    let xv = _mm256_loadu_si256(xp[ri].add(p).cast());
                    acc[ri] = _mm256_add_epi64(acc[ri], _mm256_and_si256(xv, pm));
                    acc[ri] = _mm256_sub_epi64(acc[ri], _mm256_and_si256(xv, nm));
                }
                p += 4;
            }
            let mut res = [
                hsum_s64x4(acc[0]),
                hsum_s64x4(acc[1]),
                hsum_s64x4(acc[2]),
                hsum_s64x4(acc[3]),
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
            let mut acc = _mm256_setzero_si256();
            let mut p = 0usize;
            while p + 4 <= k {
                let c_lo = _mm_cvtsi32_si128(core::ptr::read_unaligned(cp.add(p).cast::<i32>()));
                let cv = _mm256_cvtepi8_epi64(c_lo);
                let pm = _mm256_cmpeq_epi64(cv, one);
                let nm = _mm256_cmpeq_epi64(cv, neg_one);
                let xv = _mm256_loadu_si256(xp0.add(p).cast());
                acc = _mm256_add_epi64(acc, _mm256_and_si256(xv, pm));
                acc = _mm256_sub_epi64(acc, _mm256_and_si256(xv, nm));
                p += 4;
            }
            let mut sum = hsum_s64x4(acc);
            while p < k {
                sum = sum.wrapping_add(i64::from(*cp.add(p)).wrapping_mul(*xp0.add(p)));
                p += 1;
            }
            out_group[o * next + rem] = sum;
        }
        rem += 1;
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn accum_selector_limb_rows(
    acc: &mut [[u64; 4]],
    mut bytes: &[u8],
    stride: usize,
    start: usize,
    luts: &[super::SelectorLimbLut],
    mut first: bool,
) {
    let (batches, tail) = luts.as_chunks::<4>();
    for batch in batches {
        accum_selector_batch4_inner(acc, bytes, stride, start, batch, first);
        bytes = &bytes[4 * stride..];
        first = false;
    }
    super::portable::accum_selector_limb_rows(acc, bytes, stride, start, tail, first);
}

/// Widen and add four rows while holding four columns in YMM registers.
#[target_feature(enable = "avx2")]
fn accum_selector_batch4_inner(
    acc: &mut [[u64; 4]],
    bytes: &[u8],
    stride: usize,
    start: usize,
    luts: &[super::SelectorLimbLut; 4],
    first: bool,
) {
    let width = acc.len();
    let rows: [*const u8; 4] =
        core::array::from_fn(|j| bytes[j * stride + start..][..width].as_ptr());
    let (columns, tail) = acc.as_chunks_mut::<4>();
    for (tile, columns) in columns.iter_mut().enumerate() {
        // SAFETY: Every row was sliced to `width`, so the four selectors at
        // `4 * tile` are in bounds. Each selector indexes a full four-limb
        // LUT entry. Each unaligned vector load or store fits its array.
        unsafe {
            let mut sums = columns.each_ref().map(|column| {
                if first {
                    _mm256_setzero_si256()
                } else {
                    _mm256_loadu_si256(column.as_ptr().cast())
                }
            });
            for (row, lut) in rows.into_iter().zip(luts) {
                let selectors = row.add(4 * tile).cast::<[u8; 4]>().read_unaligned();
                for (sum, selector) in sums.iter_mut().zip(selectors) {
                    let entry = _mm_loadu_si128(lut[usize::from(selector)].as_ptr().cast());
                    *sum = _mm256_add_epi64(*sum, _mm256_cvtepu32_epi64(entry));
                }
            }
            for (column, sum) in columns.iter_mut().zip(sums) {
                _mm256_storeu_si256(column.as_mut_ptr().cast(), sum);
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

/// `x >> 32` on each signed 64-bit lane.
#[target_feature(enable = "avx2")]
#[inline]
fn shift_right_signed_32(x: __m256i) -> __m256i {
    let high = _mm256_shuffle_epi32::<0xF5>(x);
    _mm256_blend_epi32::<0xAA>(high, _mm256_srai_epi32::<31>(high))
}

/// Add `carry` into the lowest of four radix-`2^32` limbs, one cell per
/// 64-bit lane, and leave every limb in `[0, 2^32)`; returns the carry out
/// of the top limb.
#[target_feature(enable = "avx2")]
#[inline]
fn propagate(limbs: &mut [__m256i; 4], mut carry: __m256i) -> __m256i {
    let mask = _mm256_set1_epi64x(0xffff_ffff);
    for limb in limbs {
        let sum = _mm256_add_epi64(*limb, carry);
        *limb = _mm256_and_si256(sum, mask);
        carry = shift_right_signed_32(sum);
    }
    carry
}

/// For four cells of eight `i32` lanes in `(−2^31, 2^31)`, the value in
/// `[0, 2^128)` congruent to `Σ_i lanes[i]·2^{16i}` modulo `2^128 − offset`,
/// for `0 < offset < 2^31`.
///
/// Pairs of lanes give signed limbs of radix `2^32` below `2^48` in
/// magnitude, so the first carry pass leaves a carry below `2^17` in
/// magnitude, worth `carry·offset`. Adding that, below `2^48`, carries at most
/// one unit out, and adding that unit's `±offset` carries none: a value that
/// overflowed is below `2^48`, and one that underflowed is at least
/// `2^128 − 2^48`.
#[target_feature(enable = "avx2")]
pub(crate) fn reduce_lanes_q128_x4(cells: &[[i32; 8]; 4], offset: i64) -> [u128; 4] {
    // SAFETY: `cells` is 128 readable bytes, four unaligned 32-byte loads.
    let [c0, c1, c2, c3] =
        core::array::from_fn(|i| unsafe { _mm256_loadu_si256(cells.as_ptr().add(i).cast()) });
    // Within each 128-bit half, transpose cells and lanes: `v_k` holds lane
    // `k` of every cell in its low half and lane `k + 4` in its high half.
    let (t0, t1) = (_mm256_unpacklo_epi32(c0, c1), _mm256_unpackhi_epi32(c0, c1));
    let (t2, t3) = (_mm256_unpacklo_epi32(c2, c3), _mm256_unpackhi_epi32(c2, c3));
    let v = [
        _mm256_unpacklo_epi64(t0, t2),
        _mm256_unpackhi_epi64(t0, t2),
        _mm256_unpacklo_epi64(t1, t3),
        _mm256_unpackhi_epi64(t1, t3),
    ];
    let low = v.map(|v| _mm256_cvtepi32_epi64(_mm256_castsi256_si128(v)));
    let high = v.map(|v| _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(v)));
    let limb = |even: __m256i, odd: __m256i| _mm256_add_epi64(even, _mm256_slli_epi64::<16>(odd));
    let mut limbs = [
        limb(low[0], low[1]),
        limb(low[2], low[3]),
        limb(high[0], high[1]),
        limb(high[2], high[3]),
    ];
    let offset = _mm256_set1_epi64x(offset);
    let mut carry = propagate(&mut limbs, _mm256_setzero_si256());
    for _ in 0..2 {
        carry = propagate(&mut limbs, _mm256_mul_epi32(carry, offset));
    }
    let words = [
        _mm256_or_si256(limbs[0], _mm256_slli_epi64::<32>(limbs[1])),
        _mm256_or_si256(limbs[2], _mm256_slli_epi64::<32>(limbs[3])),
    ];
    let [mut low, mut high] = [[0u64; 4]; 2];
    // SAFETY: each store writes 32 bytes into a `[u64; 4]`.
    unsafe {
        _mm256_storeu_si256(low.as_mut_ptr().cast(), words[0]);
        _mm256_storeu_si256(high.as_mut_ptr().cast(), words[1]);
    }
    core::array::from_fn(|cell| u128::from(low[cell]) | (u128::from(high[cell]) << 64))
}
