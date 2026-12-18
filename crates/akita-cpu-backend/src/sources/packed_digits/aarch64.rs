//! NEON signed-digit packing, extraction and byte-wise sign extension.

use core::arch::aarch64::*;

use super::{scalar, SignedDigitBounds, DIGITS_PER_BLOCK};

#[derive(Clone, Copy)]
struct BoundsVec {
    min: int8x16_t,
    max: int8x16_t,
}

/// Encodes `digits` into zeroed `output`, full 64-digit blocks in NEON and the
/// ragged tail through `scalar::encode_block`, and returns the exact unmasked
/// signed bounds from the same pass.
///
/// # Safety
///
/// `bit_width` must be in `2..=4`, and `output.len()` must equal
/// `(digits.len() * usize::from(bit_width)).div_ceil(8)`.
#[target_feature(enable = "neon")]
pub(super) unsafe fn encode_blocks_with_bounds(
    digits: &[i8],
    bit_width: u8,
    output: &mut [u8],
) -> SignedDigitBounds {
    debug_assert!((2..=4).contains(&bit_width));
    let block_bytes = usize::from(bit_width) * 8;
    let full_blocks = digits.len() / DIGITS_PER_BLOCK;
    let mut bounds = BoundsVec {
        min: vdupq_n_s8(0),
        max: vdupq_n_s8(0),
    };

    let src_ptr = digits.as_ptr();
    let dst_ptr = output.as_mut_ptr();
    for block in 0..full_blocks {
        // SAFETY: `block < full_blocks` guarantees 64 input bytes and
        // `block_bytes` output bytes lie inside the slices.
        unsafe {
            let src = src_ptr.add(block * DIGITS_PER_BLOCK);
            let dst = dst_ptr.add(block * block_bytes);
            match bit_width {
                2 => encode_block_w2(src, dst, &mut bounds),
                3 => encode_block_w3(src, dst, &mut bounds),
                4 => encode_block_w4(src, dst, &mut bounds),
                _ => unreachable!("validated bit_width in 2..=4"),
            }
        }
    }

    let mut min_val = vminvq_s8(bounds.min);
    let mut max_val = vmaxvq_s8(bounds.max);
    let tail_start = full_blocks * DIGITS_PER_BLOCK;
    if tail_start < digits.len() {
        let tail_digits = &digits[tail_start..];
        let tail_out = &mut output[full_blocks * block_bytes..];
        scalar::encode_block(tail_digits, bit_width, tail_out);
        for &digit in tail_digits {
            min_val = min_val.min(digit);
            max_val = max_val.max(digit);
        }
    }
    SignedDigitBounds {
        negative_abs_max: min_val.unsigned_abs(),
        positive_max: max_val as u8,
    }
}

/// # Safety
/// Requires aarch64 NEON.
#[inline(always)]
unsafe fn update_bounds4(q: uint8x16x4_t, bounds: &mut BoundsVec) {
    let s0 = vreinterpretq_s8_u8(q.0);
    let s1 = vreinterpretq_s8_u8(q.1);
    let s2 = vreinterpretq_s8_u8(q.2);
    let s3 = vreinterpretq_s8_u8(q.3);
    let mn = vminq_s8(vminq_s8(s0, s1), vminq_s8(s2, s3));
    let mx = vmaxq_s8(vmaxq_s8(s0, s1), vmaxq_s8(s2, s3));
    bounds.min = vminq_s8(bounds.min, mn);
    bounds.max = vmaxq_s8(bounds.max, mx);
}

/// # Safety
/// Requires NEON and `src` valid to read 64 bytes.
#[inline(always)]
unsafe fn load_octets_masked(src: *const i8, mask: u8, bounds: &mut BoundsVec) -> [uint8x8_t; 8] {
    // SAFETY: caller guarantees NEON and 64 readable bytes at `src`.
    let q = unsafe {
        let q = vld4q_u8(src.cast());
        update_bounds4(q, bounds);
        q
    };
    let m = vdupq_n_u8(mask);
    let a = vandq_u8(q.0, m);
    let b = vandq_u8(q.1, m);
    let c = vandq_u8(q.2, m);
    let d = vandq_u8(q.3, m);
    let ab_even = vuzp1q_u8(a, b);
    let ab_odd = vuzp2q_u8(a, b);
    let cd_even = vuzp1q_u8(c, d);
    let cd_odd = vuzp2q_u8(c, d);
    [
        vget_low_u8(ab_even),
        vget_high_u8(ab_even),
        vget_low_u8(cd_even),
        vget_high_u8(cd_even),
        vget_low_u8(ab_odd),
        vget_high_u8(ab_odd),
        vget_low_u8(cd_odd),
        vget_high_u8(cd_odd),
    ]
}

/// # Safety
/// Requires NEON, `src` readable for 64 bytes, and `dst` writable for 16 bytes.
#[inline(always)]
unsafe fn encode_block_w2(src: *const i8, dst: *mut u8, bounds: &mut BoundsVec) {
    // SAFETY: caller guarantees NEON and 64 readable bytes at `src`.
    let q = unsafe {
        let q = vld4q_u8(src.cast());
        update_bounds4(q, bounds);
        q
    };
    let m = vdupq_n_u8(0x03);
    let b01 = vorrq_u8(vandq_u8(q.0, m), vshlq_n_u8::<2>(vandq_u8(q.1, m)));
    let b23 = vorrq_u8(vshlq_n_u8::<4>(vandq_u8(q.2, m)), vshlq_n_u8::<6>(q.3));
    // SAFETY: caller guarantees 16 writable bytes at `dst`.
    unsafe { vst1q_u8(dst, vorrq_u8(b01, b23)) };
}

/// # Safety
/// Requires NEON, `src` readable for 64 bytes, and `dst` writable for 24 bytes.
#[inline(always)]
unsafe fn encode_block_w3(src: *const i8, dst: *mut u8, bounds: &mut BoundsVec) {
    // SAFETY: caller guarantees NEON and 64 readable bytes at `src`.
    let [c0, c1, c2, c3, c4, c5, c6, c7] = unsafe { load_octets_masked(src, 0x07, bounds) };
    let b0 = vorr_u8(vorr_u8(c0, vshl_n_u8::<3>(c1)), vshl_n_u8::<6>(c2));
    let b1 = vorr_u8(
        vorr_u8(vshr_n_u8::<2>(c2), vshl_n_u8::<1>(c3)),
        vorr_u8(vshl_n_u8::<4>(c4), vshl_n_u8::<7>(c5)),
    );
    let b2 = vorr_u8(
        vorr_u8(vshr_n_u8::<1>(c5), vshl_n_u8::<2>(c6)),
        vshl_n_u8::<5>(c7),
    );
    // SAFETY: caller guarantees 24 writable bytes at `dst`.
    unsafe { vst3_u8(dst, uint8x8x3_t(b0, b1, b2)) };
}

/// # Safety
/// Requires NEON, `src` readable for 64 bytes, and `dst` writable for 32 bytes.
#[inline(always)]
unsafe fn encode_block_w4(src: *const i8, dst: *mut u8, bounds: &mut BoundsVec) {
    let m = vdupq_n_u8(0x0f);
    for half in 0..2 {
        // SAFETY: caller guarantees 64 readable bytes at `src` (`half * 32 + 32 <= 64`).
        let pair = unsafe { vld2q_u8(src.add(half * 32).cast()) };
        let s0 = vreinterpretq_s8_u8(pair.0);
        let s1 = vreinterpretq_s8_u8(pair.1);
        bounds.min = vminq_s8(bounds.min, vminq_s8(s0, s1));
        bounds.max = vmaxq_s8(bounds.max, vmaxq_s8(s0, s1));
        let packed = vorrq_u8(vandq_u8(pair.0, m), vshlq_n_u8::<4>(pair.1));
        // SAFETY: caller guarantees 32 writable bytes at `dst` (`half * 16 + 16 <= 32`).
        unsafe { vst1q_u8(dst.add(half * 16), packed) };
    }
}

#[derive(Clone, Copy)]
struct GatherTable {
    low: [u8; 16],
    high: [u8; 16],
    right: [i8; 16],
    left: [i8; 16],
}

const fn gather_table(bit_width: u8) -> GatherTable {
    let mut low = [0u8; 16];
    let mut high = [0u8; 16];
    let mut right = [0i8; 16];
    let mut left = [0i8; 16];
    let mut lane = 0;
    while lane < 16 {
        let bit = lane * bit_width as usize;
        let shift = (bit % 8) as u8;
        low[lane] = (bit / 8) as u8;
        high[lane] = low[lane] + 1;
        right[lane] = -(shift as i8);
        left[lane] = (8 - shift) as i8;
        lane += 1;
    }
    GatherTable {
        low,
        high,
        right,
        left,
    }
}

const GATHER_TABLES: [GatherTable; 9] = [
    gather_table(0),
    gather_table(1),
    gather_table(2),
    gather_table(3),
    gather_table(4),
    gather_table(5),
    gather_table(6),
    gather_table(7),
    gather_table(8),
];

#[target_feature(enable = "neon")]
pub(super) unsafe fn decode_full_block(
    encoded: &[u8],
    bit_width: u8,
    output: &mut [i8; DIGITS_PER_BLOCK],
) {
    debug_assert!(encoded.len() >= usize::from(bit_width) * 8 + 16);
    match bit_width {
        2 => unsafe { decode_l2(encoded, output) },
        4 => unsafe { decode_l4(encoded, output) },
        8 => unsafe { decode_l8(encoded, output) },
        _ => unsafe { decode_gather(encoded, bit_width, output) },
    }
}

#[target_feature(enable = "neon")]
unsafe fn decode_l2(encoded: &[u8], output: &mut [i8; DIGITS_PER_BLOCK]) {
    let source = unsafe { vld1q_u8(encoded.as_ptr()) };
    let mask = vdupq_n_u8(3);
    let sign = vdupq_n_u8(2);
    let d0 = unsafe { sign_extend(vandq_u8(source, mask), sign) };
    let d1 = unsafe { sign_extend(vandq_u8(vshrq_n_u8::<2>(source), mask), sign) };
    let d2 = unsafe { sign_extend(vandq_u8(vshrq_n_u8::<4>(source), mask), sign) };
    let d3 = unsafe { sign_extend(vshrq_n_u8::<6>(source), sign) };
    unsafe {
        vst4q_u8(output.as_mut_ptr().cast(), uint8x16x4_t(d0, d1, d2, d3));
    }
}

#[target_feature(enable = "neon")]
unsafe fn decode_l4(encoded: &[u8], output: &mut [i8; DIGITS_PER_BLOCK]) {
    let mask = vdupq_n_u8(15);
    let sign = vdupq_n_u8(8);
    for half in 0..2 {
        let source = unsafe { vld1q_u8(encoded.as_ptr().add(half * 16)) };
        let low = unsafe { sign_extend(vandq_u8(source, mask), sign) };
        let high = unsafe { sign_extend(vshrq_n_u8::<4>(source), sign) };
        let first = vzip1q_u8(low, high);
        let second = vzip2q_u8(low, high);
        unsafe {
            vst1q_u8(output.as_mut_ptr().add(half * 32).cast(), first);
            vst1q_u8(output.as_mut_ptr().add(half * 32 + 16).cast(), second);
        }
    }
}

#[target_feature(enable = "neon")]
unsafe fn decode_l8(encoded: &[u8], output: &mut [i8; DIGITS_PER_BLOCK]) {
    for chunk in 0..4 {
        let source = unsafe { vld1q_u8(encoded.as_ptr().add(chunk * 16)) };
        unsafe { vst1q_u8(output.as_mut_ptr().add(chunk * 16).cast(), source) };
    }
}

#[target_feature(enable = "neon")]
unsafe fn decode_gather(encoded: &[u8], bit_width: u8, output: &mut [i8; DIGITS_PER_BLOCK]) {
    let table = &GATHER_TABLES[usize::from(bit_width)];
    let low_indices = unsafe { vld1q_u8(table.low.as_ptr()) };
    let high_indices = unsafe { vld1q_u8(table.high.as_ptr()) };
    let right = unsafe { vld1q_s8(table.right.as_ptr()) };
    let left = unsafe { vld1q_s8(table.left.as_ptr()) };
    let mask = vdupq_n_u8((1u8 << bit_width) - 1);
    let sign = vdupq_n_u8(1u8 << (bit_width - 1));
    let chunk_bytes = usize::from(bit_width) * 2;

    for chunk in 0..4 {
        let source = unsafe { vld1q_u8(encoded.as_ptr().add(chunk * chunk_bytes)) };
        let low = vqtbl1q_u8(source, low_indices);
        let high = vqtbl1q_u8(source, high_indices);
        let raw = vandq_u8(vorrq_u8(vshlq_u8(low, right), vshlq_u8(high, left)), mask);
        let signed = unsafe { sign_extend(raw, sign) };
        unsafe { vst1q_u8(output.as_mut_ptr().add(chunk * 16).cast(), signed) };
    }
}

#[target_feature(enable = "neon")]
unsafe fn sign_extend(raw: uint8x16_t, sign: uint8x16_t) -> uint8x16_t {
    vsubq_u8(veorq_u8(raw, sign), sign)
}
