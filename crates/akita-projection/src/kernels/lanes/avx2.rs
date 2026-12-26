//! The AVX2 decode of four cells of eight `i32` lanes into Q128.

use core::arch::x86_64::*;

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
