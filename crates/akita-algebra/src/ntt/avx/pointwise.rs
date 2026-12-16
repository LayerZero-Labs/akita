#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::lanes::mont_mul;
use super::montgomery::{
    mont_mul_16x_i16_avx2, reduce_range_16x_i16_avx2, reduce_range_16x_i32_avx512,
    reduce_range_8x_i32_avx2,
};
use crate::ntt::prime::{
    MontCoeff, NttPrime, I32_LAZY_DOT_BATCH, I32_SMALL_PRIME_LAZY_DOT_BATCH,
    I32_SMALL_PRIME_LAZY_DOT_MODULUS_BOUND,
};

#[inline(always)]
fn lazy_dot_count_valid(count: usize, p: i32) -> bool {
    count <= I32_LAZY_DOT_BATCH
        || (count <= I32_SMALL_PRIME_LAZY_DOT_BATCH && p < I32_SMALL_PRIME_LAZY_DOT_MODULUS_BOUND)
}

/// AVX2 pointwise dot-product accumulation for `i32` CRT entries.
///
/// Raw signed products are accumulated in `i64` lanes and Montgomery-reduced
/// once per batch (`R = 2^32`, `|lhs[k][i]|, |rhs[k][i]| <= p - 1`, signed
/// reduction multiplier `t in [-2^31, 2^31 - 1]`):
/// - General primes `p < 2^30`: `count <= 6` satisfies
///   `6 * (p - 1)^2 + 2^31 * p < 4 * 2^31 * p = 2^33 * p < 2^63`, keeping
///   `|(c - t * p) / 2^32| < 2p` for one `reduce_range` into `(-p, p)`.
/// - Small primes `p < 2^26 = 67_108_864`: `count <= 12` satisfies
///   `12 * (p - 1)^2 + 2^31 * p < (12 * 2^26 + 2^31) * p < 2^32 * p < 2^58 < 2^63`,
///   keeping `|(c - t * p) / 2^32| < p < 2p`.
///
/// # Safety
///
/// The caller must ensure AVX2 is available. `acc` must be valid for `d`
/// writable i32 elements. Each of the first `count` pointers in `lhs` and
/// `rhs` must be valid for `d` readable i32 elements. The pointed-to ranges
/// must obey Rust's aliasing rules with `acc`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn pointwise_dot_acc_i32(
    acc: *mut i32,
    lhs: *const *const i32,
    rhs: *const *const i32,
    count: usize,
    d: usize,
    p: i32,
    pinv: i32,
) {
    debug_assert!(lazy_dot_count_valid(count, p));
    macro_rules! dispatch_count {
        ($count:literal) => {{
            // SAFETY: inherited pointer contract and AVX2 target feature.
            unsafe { pointwise_dot_acc_i32_count::<$count>(acc, lhs, rhs, d, p, pinv) }
        }};
    }
    match count {
        0 => {}
        1 => dispatch_count!(1),
        2 => dispatch_count!(2),
        3 => dispatch_count!(3),
        4 => dispatch_count!(4),
        5 => dispatch_count!(5),
        6 => dispatch_count!(6),
        7 => dispatch_count!(7),
        8 => dispatch_count!(8),
        9 => dispatch_count!(9),
        10 => dispatch_count!(10),
        11 => dispatch_count!(11),
        12 => dispatch_count!(12),
        _ => unreachable!("pointwise dot exceeds lazy reduction bound"),
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn pointwise_dot_acc_i32_count<const COUNT: usize>(
    acc: *mut i32,
    lhs: *const *const i32,
    rhs: *const *const i32,
    d: usize,
    p: i32,
    pinv: i32,
) {
    debug_assert!(COUNT > 0 && lazy_dot_count_valid(COUNT, p));
    let p_v = _mm256_set1_epi32(p);
    let pinv_v = _mm256_set1_epi32(pinv);
    let mut i = 0;
    while i + 8 <= d {
        let mut even_sum = _mm256_setzero_si256();
        let mut odd_sum = _mm256_setzero_si256();
        for product in 0..COUNT {
            // SAFETY: guaranteed by this function's pointer contract and loop bounds.
            unsafe {
                let l = _mm256_loadu_si256((*lhs.add(product)).add(i).cast());
                let r = _mm256_loadu_si256((*rhs.add(product)).add(i).cast());
                even_sum = _mm256_add_epi64(even_sum, _mm256_mul_epi32(l, r));
                odd_sum = _mm256_add_epi64(
                    odd_sum,
                    _mm256_mul_epi32(_mm256_srli_epi64::<32>(l), _mm256_srli_epi64::<32>(r)),
                );
            }
        }
        // SAFETY: the lazy-reduction bound keeps both signed reductions exact.
        unsafe {
            let even = super::montgomery::mont_reduce_i32_products_avx2(even_sum, p_v, pinv_v);
            let odd = super::montgomery::mont_reduce_i32_products_avx2(odd_sum, p_v, pinv_v);
            let batch = _mm256_or_si256(even, _mm256_slli_epi64::<32>(odd));
            let batch = reduce_range_8x_i32_avx2(batch, p_v);
            let accumulator_pointer = acc.add(i);
            let accumulator = _mm256_loadu_si256(accumulator_pointer.cast());
            _mm256_storeu_si256(
                accumulator_pointer.cast(),
                reduce_range_8x_i32_avx2(_mm256_add_epi32(accumulator, batch), p_v),
            );
        }
        i += 8;
    }
    if i < d {
        let prime = NttPrime::compute(p);
        while i < d {
            let mut raw_sum = 0_i64;
            for product in 0..COUNT {
                // SAFETY: guaranteed by this function's pointer contract and tail bound.
                unsafe {
                    raw_sum += i64::from(*(*lhs.add(product)).add(i))
                        * i64::from(*(*rhs.add(product)).add(i));
                }
            }
            let correction = (raw_sum as i32).wrapping_mul(pinv);
            let reduced = ((raw_sum - i64::from(correction) * i64::from(p)) >> 32) as i32;
            let reduced = prime.reduce_range(MontCoeff::from_raw(reduced));
            // SAFETY: guaranteed by this function's pointer contract.
            unsafe {
                let sum = MontCoeff::from_raw((*acc.add(i)).wrapping_add(reduced.raw()));
                *acc.add(i) = prime.reduce_range(sum).raw();
            }
            i += 1;
        }
    }
}

/// AVX2 fused two-row pointwise dot-product accumulation sharing each `rhs`
/// load and odd-lane shift across two matrix rows.
///
/// Uses the same signed Montgomery batch bounds as [`pointwise_dot_acc_i32`]:
/// `count <= 6` for `p < 2^30` (`6 * (p - 1)^2 + 2^31 * p < 2^33 * p < 2^63`)
/// and `count <= 12` for `p < 2^26`
/// (`12 * (p - 1)^2 + 2^31 * p < (12 * 2^26 + 2^31) * p < 2^32 * p < 2^58 < 2^63`).
///
/// # Safety
///
/// The caller must ensure AVX2 is available. `acc0` and `acc1` must be valid,
/// non-overlapping slices of `d` writable `i32` elements. Each of the first
/// `count` pointers in `lhs0`, `lhs1`, and `rhs` must be valid for `d`
/// readable `i32` elements and must not alias `acc0` or `acc1`.
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn pointwise_dot_acc_i32_2rows(
    acc0: *mut i32,
    acc1: *mut i32,
    lhs0: *const *const i32,
    lhs1: *const *const i32,
    rhs: *const *const i32,
    count: usize,
    d: usize,
    p: i32,
    pinv: i32,
) {
    debug_assert!(lazy_dot_count_valid(count, p));
    macro_rules! dispatch_count {
        ($count:literal) => {{
            // SAFETY: inherited pointer contract and AVX2 target feature.
            unsafe {
                pointwise_dot_acc_i32_2rows_count::<$count>(acc0, acc1, lhs0, lhs1, rhs, d, p, pinv)
            }
        }};
    }
    match count {
        0 => {}
        1 => dispatch_count!(1),
        2 => dispatch_count!(2),
        3 => dispatch_count!(3),
        4 => dispatch_count!(4),
        5 => dispatch_count!(5),
        6 => dispatch_count!(6),
        7 => dispatch_count!(7),
        8 => dispatch_count!(8),
        9 => dispatch_count!(9),
        10 => dispatch_count!(10),
        11 => dispatch_count!(11),
        12 => dispatch_count!(12),
        _ => unreachable!("pointwise dot exceeds lazy reduction bound"),
    }
}

#[inline]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn pointwise_dot_acc_i32_2rows_count<const COUNT: usize>(
    acc0: *mut i32,
    acc1: *mut i32,
    lhs0: *const *const i32,
    lhs1: *const *const i32,
    rhs: *const *const i32,
    d: usize,
    p: i32,
    pinv: i32,
) {
    debug_assert!(COUNT > 0 && lazy_dot_count_valid(COUNT, p));
    let p_v = _mm256_set1_epi32(p);
    let pinv_v = _mm256_set1_epi32(pinv);
    let mut i = 0;
    while i + 8 <= d {
        let mut even0 = _mm256_setzero_si256();
        let mut odd0 = _mm256_setzero_si256();
        let mut even1 = _mm256_setzero_si256();
        let mut odd1 = _mm256_setzero_si256();
        for product in 0..COUNT {
            // SAFETY: guaranteed by this function's pointer contract and loop bounds.
            unsafe {
                let r = _mm256_loadu_si256((*rhs.add(product)).add(i).cast());
                let r_odd = _mm256_srli_epi64::<32>(r);
                let l0 = _mm256_loadu_si256((*lhs0.add(product)).add(i).cast());
                even0 = _mm256_add_epi64(even0, _mm256_mul_epi32(l0, r));
                odd0 = _mm256_add_epi64(odd0, _mm256_mul_epi32(_mm256_srli_epi64::<32>(l0), r_odd));
                let l1 = _mm256_loadu_si256((*lhs1.add(product)).add(i).cast());
                even1 = _mm256_add_epi64(even1, _mm256_mul_epi32(l1, r));
                odd1 = _mm256_add_epi64(odd1, _mm256_mul_epi32(_mm256_srli_epi64::<32>(l1), r_odd));
            }
        }
        // SAFETY: the lazy-reduction bound keeps all four signed reductions exact.
        unsafe {
            let e0 = super::montgomery::mont_reduce_i32_products_avx2(even0, p_v, pinv_v);
            let o0 = super::montgomery::mont_reduce_i32_products_avx2(odd0, p_v, pinv_v);
            let b0 =
                reduce_range_8x_i32_avx2(_mm256_or_si256(e0, _mm256_slli_epi64::<32>(o0)), p_v);
            let a0_ptr = acc0.add(i);
            let a0 = _mm256_loadu_si256(a0_ptr.cast());
            _mm256_storeu_si256(
                a0_ptr.cast(),
                reduce_range_8x_i32_avx2(_mm256_add_epi32(a0, b0), p_v),
            );

            let e1 = super::montgomery::mont_reduce_i32_products_avx2(even1, p_v, pinv_v);
            let o1 = super::montgomery::mont_reduce_i32_products_avx2(odd1, p_v, pinv_v);
            let b1 =
                reduce_range_8x_i32_avx2(_mm256_or_si256(e1, _mm256_slli_epi64::<32>(o1)), p_v);
            let a1_ptr = acc1.add(i);
            let a1 = _mm256_loadu_si256(a1_ptr.cast());
            _mm256_storeu_si256(
                a1_ptr.cast(),
                reduce_range_8x_i32_avx2(_mm256_add_epi32(a1, b1), p_v),
            );
        }
        i += 8;
    }
    if i < d {
        let prime = NttPrime::compute(p);
        while i < d {
            let mut raw0 = 0_i64;
            let mut raw1 = 0_i64;
            for product in 0..COUNT {
                // SAFETY: guaranteed by this function's pointer contract and tail bound.
                unsafe {
                    let r = i64::from(*(*rhs.add(product)).add(i));
                    raw0 += i64::from(*(*lhs0.add(product)).add(i)) * r;
                    raw1 += i64::from(*(*lhs1.add(product)).add(i)) * r;
                }
            }
            for (acc, raw) in [(acc0, raw0), (acc1, raw1)] {
                let correction = (raw as i32).wrapping_mul(pinv);
                let reduced = ((raw - i64::from(correction) * i64::from(p)) >> 32) as i32;
                let reduced = prime.reduce_range(MontCoeff::from_raw(reduced));
                // SAFETY: guaranteed by this function's pointer contract.
                unsafe {
                    let sum = MontCoeff::from_raw((*acc.add(i)).wrapping_add(reduced.raw()));
                    *acc.add(i) = prime.reduce_range(sum).raw();
                }
            }
            i += 1;
        }
    }
}

/// AVX-512 16-lane pointwise dot-product accumulation for `i32` CRT entries.
///
/// Uses the same signed Montgomery batch bounds as [`pointwise_dot_acc_i32`]:
/// `count <= 6` for `p < 2^30` (`6 * (p - 1)^2 + 2^31 * p < 2^33 * p < 2^63`)
/// and `count <= 12` for `p < 2^26`
/// (`12 * (p - 1)^2 + 2^31 * p < (12 * 2^26 + 2^31) * p < 2^32 * p < 2^58 < 2^63`).
///
/// # Safety
///
/// The caller must ensure AVX-512F/DQ/BW are available. `acc` must be valid
/// for `d` writable `i32` elements. Each of the first `count` pointers in
/// `lhs` and `rhs` must be valid for `d` readable `i32` elements and must not
/// alias `acc`.
#[target_feature(enable = "avx512f,avx512dq,avx512bw")]
pub(crate) unsafe fn pointwise_dot_acc_i32_avx512(
    acc: *mut i32,
    lhs: *const *const i32,
    rhs: *const *const i32,
    count: usize,
    d: usize,
    p: i32,
    pinv: i32,
) {
    debug_assert!(lazy_dot_count_valid(count, p));
    macro_rules! dispatch_count {
        ($count:literal) => {{
            // SAFETY: inherited pointer contract and AVX-512 target features.
            unsafe { pointwise_dot_acc_i32_avx512_count::<$count>(acc, lhs, rhs, d, p, pinv) }
        }};
    }
    match count {
        0 => {}
        1 => dispatch_count!(1),
        2 => dispatch_count!(2),
        3 => dispatch_count!(3),
        4 => dispatch_count!(4),
        5 => dispatch_count!(5),
        6 => dispatch_count!(6),
        7 => dispatch_count!(7),
        8 => dispatch_count!(8),
        9 => dispatch_count!(9),
        10 => dispatch_count!(10),
        11 => dispatch_count!(11),
        12 => dispatch_count!(12),
        _ => unreachable!("pointwise dot exceeds lazy reduction bound"),
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512bw")]
unsafe fn pointwise_dot_acc_i32_avx512_count<const COUNT: usize>(
    acc: *mut i32,
    lhs: *const *const i32,
    rhs: *const *const i32,
    d: usize,
    p: i32,
    pinv: i32,
) {
    debug_assert!(COUNT > 0 && lazy_dot_count_valid(COUNT, p));
    let p_v = _mm512_set1_epi32(p);
    let pinv_v = _mm512_set1_epi32(pinv);
    let mut i = 0;
    while i + 16 <= d {
        let mut even_sum = _mm512_setzero_si512();
        let mut odd_sum = _mm512_setzero_si512();
        for product in 0..COUNT {
            // SAFETY: guaranteed by this function's pointer contract and loop bounds.
            unsafe {
                let l = _mm512_loadu_si512((*lhs.add(product)).add(i).cast());
                let r = _mm512_loadu_si512((*rhs.add(product)).add(i).cast());
                even_sum = _mm512_add_epi64(even_sum, _mm512_mul_epi32(l, r));
                odd_sum = _mm512_add_epi64(
                    odd_sum,
                    _mm512_mul_epi32(_mm512_srli_epi64::<32>(l), _mm512_srli_epi64::<32>(r)),
                );
            }
        }
        // SAFETY: the lazy-reduction bound keeps both signed reductions exact.
        unsafe {
            let even = super::montgomery::mont_reduce_i32_products_avx512(even_sum, p_v, pinv_v);
            let odd = super::montgomery::mont_reduce_i32_products_avx512(odd_sum, p_v, pinv_v);
            let batch = _mm512_or_si512(even, _mm512_slli_epi64::<32>(odd));
            let batch = reduce_range_16x_i32_avx512(batch, p_v);
            let accumulator_pointer = acc.add(i);
            let accumulator = _mm512_loadu_si512(accumulator_pointer.cast());
            _mm512_storeu_si512(
                accumulator_pointer.cast(),
                reduce_range_16x_i32_avx512(_mm512_add_epi32(accumulator, batch), p_v),
            );
        }
        i += 16;
    }
    if i < d {
        let prime = NttPrime::compute(p);
        while i < d {
            let mut raw_sum = 0_i64;
            for product in 0..COUNT {
                // SAFETY: guaranteed by this function's pointer contract and tail bound.
                unsafe {
                    raw_sum += i64::from(*(*lhs.add(product)).add(i))
                        * i64::from(*(*rhs.add(product)).add(i));
                }
            }
            let correction = (raw_sum as i32).wrapping_mul(pinv);
            let reduced = ((raw_sum - i64::from(correction) * i64::from(p)) >> 32) as i32;
            let reduced = prime.reduce_range(MontCoeff::from_raw(reduced));
            // SAFETY: guaranteed by this function's pointer contract.
            unsafe {
                let sum = MontCoeff::from_raw((*acc.add(i)).wrapping_add(reduced.raw()));
                *acc.add(i) = prime.reduce_range(sum).raw();
            }
            i += 1;
        }
    }
}

/// AVX2 pointwise multiply-accumulate for one `i32` CRT limb.
///
/// Computes `acc[i] = reduce_range(acc[i] + mont_mul(lhs[i], rhs[i]))`.
///
/// # Safety
///
/// The caller must ensure AVX2 is available. `acc`, `lhs`, and `rhs` must be
/// valid for `d` `i32` elements. `acc` must be writable and must not alias in
/// a way that violates Rust's mutable-reference rules.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn pointwise_mul_acc_i32(
    acc: *mut i32,
    lhs: *const i32,
    rhs: *const i32,
    d: usize,
    p: i32,
    pinv: i32,
) {
    let p_v = _mm256_set1_epi32(p);
    let pinv_v = _mm256_set1_epi32(pinv);
    let mut i = 0;
    while i + 8 <= d {
        // SAFETY: guaranteed by this function's safety contract and loop bound.
        unsafe {
            let a = _mm256_loadu_si256(acc.add(i) as *const __m256i);
            let l = _mm256_loadu_si256(lhs.add(i) as *const __m256i);
            let r = _mm256_loadu_si256(rhs.add(i) as *const __m256i);
            let prod = mont_mul(l, r, p_v, pinv_v);
            let sum = _mm256_add_epi32(a, prod);
            _mm256_storeu_si256(
                acc.add(i) as *mut __m256i,
                reduce_range_8x_i32_avx2(sum, p_v),
            );
        }
        i += 8;
    }
    if i < d {
        let prime = NttPrime::compute(p);
        while i < d {
            // SAFETY: guaranteed by this function's safety contract and loop bound.
            unsafe {
                let prod = prime.mul(
                    MontCoeff::from_raw(*lhs.add(i)),
                    MontCoeff::from_raw(*rhs.add(i)),
                );
                let sum = MontCoeff::from_raw((*acc.add(i)).wrapping_add(prod.raw()));
                *acc.add(i) = prime.reduce_range(sum).raw();
            }
            i += 1;
        }
    }
}

/// AVX-512 pointwise multiply-accumulate for one `i32` CRT limb.
///
/// Computes `acc[i] = reduce_range(acc[i] + mont_mul(lhs[i], rhs[i]))`.
///
/// # Safety
///
/// The caller must ensure AVX-512F/DQ/BW are available. `acc`, `lhs`, and
/// `rhs` must be valid for `d` `i32` elements. `acc` must be writable and must
/// not alias in a way that violates Rust's mutable-reference rules.
#[target_feature(enable = "avx512f,avx512dq,avx512bw")]
pub(crate) unsafe fn pointwise_mul_acc_i32_avx512(
    acc: *mut i32,
    lhs: *const i32,
    rhs: *const i32,
    d: usize,
    p: i32,
    pinv: i32,
) {
    let p_v = _mm512_set1_epi32(p);
    let pinv_v = _mm512_set1_epi32(pinv);
    let mut i = 0;
    while i + 16 <= d {
        // SAFETY: guaranteed by this function's safety contract and loop bound.
        unsafe {
            let a = _mm512_loadu_si512(acc.add(i) as *const __m512i);
            let l = _mm512_loadu_si512(lhs.add(i) as *const __m512i);
            let r = _mm512_loadu_si512(rhs.add(i) as *const __m512i);
            let prod = mont_mul(l, r, p_v, pinv_v);
            let sum = _mm512_add_epi32(a, prod);
            _mm512_storeu_si512(
                acc.add(i) as *mut __m512i,
                reduce_range_16x_i32_avx512(sum, p_v),
            );
        }
        i += 16;
    }
    if i < d {
        let prime = NttPrime::compute(p);
        while i < d {
            // SAFETY: guaranteed by this function's safety contract and loop bound.
            unsafe {
                let prod = prime.mul(
                    MontCoeff::from_raw(*lhs.add(i)),
                    MontCoeff::from_raw(*rhs.add(i)),
                );
                let sum = MontCoeff::from_raw((*acc.add(i)).wrapping_add(prod.raw()));
                *acc.add(i) = prime.reduce_range(sum).raw();
            }
            i += 1;
        }
    }
}

/// AVX2 add-and-reduce for one `i32` CRT limb.
///
/// Computes `out[i] = reduce_range(lhs[i] + rhs[i])`.
///
/// # Safety
///
/// The caller must ensure AVX2 is available. All pointers must be valid for
/// `d` `i32` elements and `out` must be writable. `out` may equal `lhs`.
#[target_feature(enable = "avx2")]
pub unsafe fn add_reduce_i32(out: *mut i32, lhs: *const i32, rhs: *const i32, d: usize, p: i32) {
    let p_v = _mm256_set1_epi32(p);
    let mut i = 0;
    while i + 8 <= d {
        // SAFETY: guaranteed by this function's safety contract and loop bound.
        unsafe {
            let a = _mm256_loadu_si256(lhs.add(i) as *const __m256i);
            let b = _mm256_loadu_si256(rhs.add(i) as *const __m256i);
            _mm256_storeu_si256(
                out.add(i) as *mut __m256i,
                reduce_range_8x_i32_avx2(_mm256_add_epi32(a, b), p_v),
            );
        }
        i += 8;
    }
    if i < d {
        let prime = NttPrime::compute(p);
        while i < d {
            // SAFETY: guaranteed by this function's safety contract and loop bound.
            unsafe {
                let sum = MontCoeff::from_raw((*lhs.add(i)).wrapping_add(*rhs.add(i)));
                *out.add(i) = prime.reduce_range(sum).raw();
            }
            i += 1;
        }
    }
}

/// AVX-512 add-and-reduce for one `i32` CRT limb.
///
/// Computes `out[i] = reduce_range(lhs[i] + rhs[i])`.
///
/// # Safety
///
/// The caller must ensure AVX-512F/DQ/BW are available. All pointers must be
/// valid for `d` `i32` elements and `out` must be writable. `out` may equal
/// `lhs`.
#[target_feature(enable = "avx512f,avx512dq,avx512bw")]
pub unsafe fn add_reduce_i32_avx512(
    out: *mut i32,
    lhs: *const i32,
    rhs: *const i32,
    d: usize,
    p: i32,
) {
    let p_v = _mm512_set1_epi32(p);
    let mut i = 0;
    while i + 16 <= d {
        // SAFETY: guaranteed by this function's safety contract and loop bound.
        unsafe {
            let a = _mm512_loadu_si512(lhs.add(i) as *const __m512i);
            let b = _mm512_loadu_si512(rhs.add(i) as *const __m512i);
            _mm512_storeu_si512(
                out.add(i) as *mut __m512i,
                reduce_range_16x_i32_avx512(_mm512_add_epi32(a, b), p_v),
            );
        }
        i += 16;
    }
    if i < d {
        let prime = NttPrime::compute(p);
        while i < d {
            // SAFETY: guaranteed by this function's safety contract and loop bound.
            unsafe {
                let sum = MontCoeff::from_raw((*lhs.add(i)).wrapping_add(*rhs.add(i)));
                *out.add(i) = prime.reduce_range(sum).raw();
            }
            i += 1;
        }
    }
}

/// AVX2 pointwise multiply-accumulate for one `i16` CRT limb.
///
/// Computes `acc[i] = reduce_range(acc[i] + mont_mul(lhs[i], rhs[i]))`.
///
/// # Safety
///
/// The caller must ensure AVX2 is available. `acc`, `lhs`, and `rhs` must be
/// valid for `d` `i16` elements. `acc` must be writable and must not alias in
/// a way that violates Rust's mutable-reference rules.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn pointwise_mul_acc_i16(
    acc: *mut i16,
    lhs: *const i16,
    rhs: *const i16,
    d: usize,
    p: i16,
    pinv: i16,
) {
    let p_v = _mm256_set1_epi16(p);
    let pinv_v = _mm256_set1_epi16(pinv);
    let mut i = 0;
    while i + 16 <= d {
        // SAFETY: guaranteed by this function's safety contract and loop bound.
        unsafe {
            let a = _mm256_loadu_si256(acc.add(i) as *const __m256i);
            let l = _mm256_loadu_si256(lhs.add(i) as *const __m256i);
            let r = _mm256_loadu_si256(rhs.add(i) as *const __m256i);
            let prod = mont_mul_16x_i16_avx2(l, r, p_v, pinv_v);
            let sum = _mm256_add_epi16(a, prod);
            _mm256_storeu_si256(
                acc.add(i) as *mut __m256i,
                reduce_range_16x_i16_avx2(sum, p_v),
            );
        }
        i += 16;
    }
    if i < d {
        let prime = NttPrime::compute(p);
        while i < d {
            // SAFETY: guaranteed by this function's safety contract and loop bound.
            unsafe {
                let prod = prime.mul(
                    MontCoeff::from_raw(*lhs.add(i)),
                    MontCoeff::from_raw(*rhs.add(i)),
                );
                let sum = MontCoeff::from_raw((*acc.add(i)).wrapping_add(prod.raw()));
                *acc.add(i) = prime.reduce_range(sum).raw();
            }
            i += 1;
        }
    }
}

/// AVX2 add-and-reduce for one `i16` CRT limb.
///
/// Computes `acc[i] = reduce_range(acc[i] + other[i])`.
///
/// # Safety
///
/// The caller must ensure AVX2 is available. `acc` and `other` must be valid
/// for `d` `i16` elements. `acc` must be writable and must not alias in a way
/// that violates Rust's mutable-reference rules.
#[target_feature(enable = "avx2")]
pub unsafe fn add_reduce_i16(acc: *mut i16, other: *const i16, d: usize, p: i16) {
    let p_v = _mm256_set1_epi16(p);
    let mut i = 0;
    while i + 16 <= d {
        // SAFETY: guaranteed by this function's safety contract and loop bound.
        unsafe {
            let a = _mm256_loadu_si256(acc.add(i) as *const __m256i);
            let b = _mm256_loadu_si256(other.add(i) as *const __m256i);
            _mm256_storeu_si256(
                acc.add(i) as *mut __m256i,
                reduce_range_16x_i16_avx2(_mm256_add_epi16(a, b), p_v),
            );
        }
        i += 16;
    }
    if i < d {
        let prime = NttPrime::compute(p);
        while i < d {
            // SAFETY: guaranteed by this function's safety contract and loop bound.
            unsafe {
                let sum = MontCoeff::from_raw((*acc.add(i)).wrapping_add(*other.add(i)));
                *acc.add(i) = prime.reduce_range(sum).raw();
            }
            i += 1;
        }
    }
}

/// AVX2 register-resident fused four-row pointwise dot-product accumulation.
///
/// Shares each `rhs` load and odd-lane shift across four contiguous matrix rows
/// while keeping all eight 64-bit accumulators in YMM registers across the
/// entire batch of `count` columns, performing one signed Montgomery reduction
/// per batch directly into `accs`.
///
/// Overflow bound (`R = 2^32`, `|l_k|, |r_k| <= p - 1`, `t in [-2^31, 2^31 - 1]`):
/// - `p < 2^30`: `count <= 6` (`6 * (p - 1)^2 + 2^31 * p < 2^33 * p < 2^63`)
/// - `p < 2^26`: `count <= 12` (`12 * (p - 1)^2 + 2^31 * p < 2^32 * p < 2^58 < 2^63`)
/// - `p < 2^24`: `count <= 384` (`384 * (p - 1)^2 + 2^31 * p < 2^33 * p < 2^57 < 2^63`)
///
/// # Safety
///
/// The caller must ensure AVX2 is available, `count` satisfies the lazy batch
/// bound for `p`, `mat_cols` has `count` valid pointers to `[[i32; D]; 4]`,
/// and `rhs_ptrs` has `count` valid pointers to `D`-element `i32` slices not
/// aliasing `accs`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn pointwise_dot_acc_i32_4rows_avx2<const D: usize>(
    accs: &mut [[i32; D]; 4],
    mat_cols: *const *const [[i32; D]; 4],
    rhs_ptrs: *const *const i32,
    count: usize,
    p: i32,
    pinv: i32,
) {
    if count == 0 {
        return;
    }
    let p_v = _mm256_set1_epi32(p);
    let pinv_v = _mm256_set1_epi32(pinv);
    let a0 = accs[0].as_mut_ptr();
    let a1 = accs[1].as_mut_ptr();
    let a2 = accs[2].as_mut_ptr();
    let a3 = accs[3].as_mut_ptr();
    let mut i = 0;
    while i + 8 <= D {
        // SAFETY: `i + 8 <= D` keeps every 8-lane `i32` load/store in bounds.
        unsafe {
            let mut e0 = _mm256_setzero_si256();
            let mut o0 = _mm256_setzero_si256();
            let mut e1 = _mm256_setzero_si256();
            let mut o1 = _mm256_setzero_si256();
            let mut e2 = _mm256_setzero_si256();
            let mut o2 = _mm256_setzero_si256();
            let mut e3 = _mm256_setzero_si256();
            let mut o3 = _mm256_setzero_si256();

            for k in 0..count {
                let r = _mm256_loadu_si256((*rhs_ptrs.add(k)).add(i).cast());
                let r_odd = _mm256_srli_epi64::<32>(r);
                let col = *mat_cols.add(k);

                let l0 = _mm256_loadu_si256((*col)[0].as_ptr().add(i).cast());
                e0 = _mm256_add_epi64(e0, _mm256_mul_epi32(l0, r));
                o0 = _mm256_add_epi64(o0, _mm256_mul_epi32(_mm256_srli_epi64::<32>(l0), r_odd));

                let l1 = _mm256_loadu_si256((*col)[1].as_ptr().add(i).cast());
                e1 = _mm256_add_epi64(e1, _mm256_mul_epi32(l1, r));
                o1 = _mm256_add_epi64(o1, _mm256_mul_epi32(_mm256_srli_epi64::<32>(l1), r_odd));

                let l2 = _mm256_loadu_si256((*col)[2].as_ptr().add(i).cast());
                e2 = _mm256_add_epi64(e2, _mm256_mul_epi32(l2, r));
                o2 = _mm256_add_epi64(o2, _mm256_mul_epi32(_mm256_srli_epi64::<32>(l2), r_odd));

                let l3 = _mm256_loadu_si256((*col)[3].as_ptr().add(i).cast());
                e3 = _mm256_add_epi64(e3, _mm256_mul_epi32(l3, r));
                o3 = _mm256_add_epi64(o3, _mm256_mul_epi32(_mm256_srli_epi64::<32>(l3), r_odd));
            }

            macro_rules! reduce_store {
                ($dst:expr, $even:expr, $odd:expr) => {{
                    let e = super::montgomery::mont_reduce_i32_products_avx2($even, p_v, pinv_v);
                    let o = super::montgomery::mont_reduce_i32_products_avx2($odd, p_v, pinv_v);
                    let batch = reduce_range_8x_i32_avx2(
                        _mm256_or_si256(e, _mm256_slli_epi64::<32>(o)),
                        p_v,
                    );
                    let ptr = $dst.add(i);
                    let cur = _mm256_loadu_si256(ptr.cast());
                    _mm256_storeu_si256(
                        ptr.cast(),
                        reduce_range_8x_i32_avx2(_mm256_add_epi32(cur, batch), p_v),
                    );
                }};
            }
            reduce_store!(a0, e0, o0);
            reduce_store!(a1, e1, o1);
            reduce_store!(a2, e2, o2);
            reduce_store!(a3, e3, o3);
        }
        i += 8;
    }
    if i < D {
        let prime = NttPrime::compute(p);
        while i < D {
            // SAFETY: `i < D` and pointers satisfy the caller contract.
            unsafe {
                let mut raw = [0_i64; 4];
                for k in 0..count {
                    let r = i64::from(*(*rhs_ptrs.add(k)).add(i));
                    let col = *mat_cols.add(k);
                    raw[0] += i64::from((*col)[0][i]) * r;
                    raw[1] += i64::from((*col)[1][i]) * r;
                    raw[2] += i64::from((*col)[2][i]) * r;
                    raw[3] += i64::from((*col)[3][i]) * r;
                }
                for (row, &sum64) in raw.iter().enumerate() {
                    let correction = (sum64 as i32).wrapping_mul(pinv);
                    let reduced = ((sum64 - i64::from(correction) * i64::from(p)) >> 32) as i32;
                    let reduced = prime.reduce_range(MontCoeff::from_raw(reduced));
                    let total = MontCoeff::from_raw(accs[row][i].wrapping_add(reduced.raw()));
                    accs[row][i] = prime.reduce_range(total).raw();
                }
            }
            i += 1;
        }
    }
}

/// AVX-512 register-resident fused four-row pointwise dot-product accumulation.
///
/// Shares each 16-lane `rhs` load and odd-lane shift across four contiguous
/// matrix rows while keeping all eight 64-bit ZMM accumulators in registers
/// across `count` columns, using the same lazy batch overflow bounds as
/// [`pointwise_dot_acc_i32_4rows_avx2`].
///
/// # Safety
///
/// The caller must ensure AVX-512F/DQ/BW are available, `count` satisfies the
/// lazy batch bound for `p`, `mat_cols` has `count` valid pointers to
/// `[[i32; D]; 4]`, and `rhs_ptrs` has `count` valid pointers to `D`-element
/// `i32` slices not aliasing `accs`.
#[target_feature(enable = "avx512f,avx512dq,avx512bw")]
pub(crate) unsafe fn pointwise_dot_acc_i32_4rows_avx512<const D: usize>(
    accs: &mut [[i32; D]; 4],
    mat_cols: *const *const [[i32; D]; 4],
    rhs_ptrs: *const *const i32,
    count: usize,
    p: i32,
    pinv: i32,
) {
    if count == 0 {
        return;
    }
    let p_v = _mm512_set1_epi32(p);
    let pinv_v = _mm512_set1_epi32(pinv);
    let a0 = accs[0].as_mut_ptr();
    let a1 = accs[1].as_mut_ptr();
    let a2 = accs[2].as_mut_ptr();
    let a3 = accs[3].as_mut_ptr();
    let mut i = 0;
    while i + 16 <= D {
        // SAFETY: `i + 16 <= D` keeps every 16-lane `i32` load/store in bounds.
        unsafe {
            let mut e0 = _mm512_setzero_si512();
            let mut o0 = _mm512_setzero_si512();
            let mut e1 = _mm512_setzero_si512();
            let mut o1 = _mm512_setzero_si512();
            let mut e2 = _mm512_setzero_si512();
            let mut o2 = _mm512_setzero_si512();
            let mut e3 = _mm512_setzero_si512();
            let mut o3 = _mm512_setzero_si512();

            for k in 0..count {
                let r = _mm512_loadu_si512((*rhs_ptrs.add(k)).add(i).cast());
                let r_odd = _mm512_srli_epi64::<32>(r);
                let col = *mat_cols.add(k);

                let l0 = _mm512_loadu_si512((*col)[0].as_ptr().add(i).cast());
                e0 = _mm512_add_epi64(e0, _mm512_mul_epi32(l0, r));
                o0 = _mm512_add_epi64(o0, _mm512_mul_epi32(_mm512_srli_epi64::<32>(l0), r_odd));

                let l1 = _mm512_loadu_si512((*col)[1].as_ptr().add(i).cast());
                e1 = _mm512_add_epi64(e1, _mm512_mul_epi32(l1, r));
                o1 = _mm512_add_epi64(o1, _mm512_mul_epi32(_mm512_srli_epi64::<32>(l1), r_odd));

                let l2 = _mm512_loadu_si512((*col)[2].as_ptr().add(i).cast());
                e2 = _mm512_add_epi64(e2, _mm512_mul_epi32(l2, r));
                o2 = _mm512_add_epi64(o2, _mm512_mul_epi32(_mm512_srli_epi64::<32>(l2), r_odd));

                let l3 = _mm512_loadu_si512((*col)[3].as_ptr().add(i).cast());
                e3 = _mm512_add_epi64(e3, _mm512_mul_epi32(l3, r));
                o3 = _mm512_add_epi64(o3, _mm512_mul_epi32(_mm512_srli_epi64::<32>(l3), r_odd));
            }

            macro_rules! reduce_store {
                ($dst:expr, $even:expr, $odd:expr) => {{
                    let e = super::montgomery::mont_reduce_i32_products_avx512($even, p_v, pinv_v);
                    let o = super::montgomery::mont_reduce_i32_products_avx512($odd, p_v, pinv_v);
                    let batch = reduce_range_16x_i32_avx512(
                        _mm512_or_si512(e, _mm512_slli_epi64::<32>(o)),
                        p_v,
                    );
                    let ptr = $dst.add(i);
                    let cur = _mm512_loadu_si512(ptr.cast());
                    _mm512_storeu_si512(
                        ptr.cast(),
                        reduce_range_16x_i32_avx512(_mm512_add_epi32(cur, batch), p_v),
                    );
                }};
            }
            reduce_store!(a0, e0, o0);
            reduce_store!(a1, e1, o1);
            reduce_store!(a2, e2, o2);
            reduce_store!(a3, e3, o3);
        }
        i += 16;
    }
    if i < D {
        let prime = NttPrime::compute(p);
        while i < D {
            // SAFETY: `i < D` and pointers satisfy the caller contract.
            unsafe {
                let mut raw = [0_i64; 4];
                for k in 0..count {
                    let r = i64::from(*(*rhs_ptrs.add(k)).add(i));
                    let col = *mat_cols.add(k);
                    raw[0] += i64::from((*col)[0][i]) * r;
                    raw[1] += i64::from((*col)[1][i]) * r;
                    raw[2] += i64::from((*col)[2][i]) * r;
                    raw[3] += i64::from((*col)[3][i]) * r;
                }
                for (row, &sum64) in raw.iter().enumerate() {
                    let correction = (sum64 as i32).wrapping_mul(pinv);
                    let reduced = ((sum64 - i64::from(correction) * i64::from(p)) >> 32) as i32;
                    let reduced = prime.reduce_range(MontCoeff::from_raw(reduced));
                    let total = MontCoeff::from_raw(accs[row][i].wrapping_add(reduced.raw()));
                    accs[row][i] = prime.reduce_range(total).raw();
                }
            }
            i += 1;
        }
    }
}

/// AVX2 fused four-row, two-block pointwise dot-product accumulation.
///
/// Runs two 2-row passes per 8-lane chunk so each matrix column entry is read
/// from cache once across both blocks while keeping all 8 64-bit accumulators
/// in YMM registers with zero spills (15 of 16 YMM registers live).
///
/// # Safety
///
/// The caller must ensure AVX2 is available, `count` satisfies the lazy batch
/// bound for `p`, `mat_cols` has `count` valid pointers to `[[i32; D]; 4]`,
/// and `rhs_a` and `rhs_b` each have `count` valid pointers to `D`-element
/// `i32` slices not aliasing `accs_a` or `accs_b`.
#[target_feature(enable = "avx2")]
#[allow(
    clippy::too_many_arguments,
    reason = "one pointer per operand block of the fused two-block dot; a struct would only rename them"
)]
pub(crate) unsafe fn pointwise_dot_acc_i32_4rows_2blocks_avx2<const D: usize>(
    accs_a: &mut [[i32; D]; 4],
    accs_b: &mut [[i32; D]; 4],
    mat_cols: *const *const [[i32; D]; 4],
    rhs_a: *const *const i32,
    rhs_b: *const *const i32,
    count: usize,
    p: i32,
    pinv: i32,
) {
    if count == 0 {
        return;
    }
    let a_ptrs = [
        accs_a[0].as_mut_ptr(),
        accs_a[1].as_mut_ptr(),
        accs_a[2].as_mut_ptr(),
        accs_a[3].as_mut_ptr(),
    ];
    let b_ptrs = [
        accs_b[0].as_mut_ptr(),
        accs_b[1].as_mut_ptr(),
        accs_b[2].as_mut_ptr(),
        accs_b[3].as_mut_ptr(),
    ];
    let mut i = 0;
    while i + 8 <= D {
        // SAFETY: `i + 8 <= D` keeps every 8-lane `i32` load/store in bounds.
        unsafe {
            for row_base in [0usize, 2usize] {
                let mut ea0 = _mm256_setzero_si256();
                let mut oa0 = _mm256_setzero_si256();
                let mut ea1 = _mm256_setzero_si256();
                let mut oa1 = _mm256_setzero_si256();
                let mut eb0 = _mm256_setzero_si256();
                let mut ob0 = _mm256_setzero_si256();
                let mut eb1 = _mm256_setzero_si256();
                let mut ob1 = _mm256_setzero_si256();

                for k in 0..count {
                    let ra = _mm256_loadu_si256((*rhs_a.add(k)).add(i).cast());
                    let ra_odd = _mm256_srli_epi64::<32>(ra);
                    let rb = _mm256_loadu_si256((*rhs_b.add(k)).add(i).cast());
                    let rb_odd = _mm256_srli_epi64::<32>(rb);
                    let col = *mat_cols.add(k);

                    let l0 = _mm256_loadu_si256((*col)[row_base].as_ptr().add(i).cast());
                    let l0_odd = _mm256_srli_epi64::<32>(l0);
                    ea0 = _mm256_add_epi64(ea0, _mm256_mul_epi32(l0, ra));
                    oa0 = _mm256_add_epi64(oa0, _mm256_mul_epi32(l0_odd, ra_odd));
                    eb0 = _mm256_add_epi64(eb0, _mm256_mul_epi32(l0, rb));
                    ob0 = _mm256_add_epi64(ob0, _mm256_mul_epi32(l0_odd, rb_odd));

                    let l1 = _mm256_loadu_si256((*col)[row_base + 1].as_ptr().add(i).cast());
                    let l1_odd = _mm256_srli_epi64::<32>(l1);
                    ea1 = _mm256_add_epi64(ea1, _mm256_mul_epi32(l1, ra));
                    oa1 = _mm256_add_epi64(oa1, _mm256_mul_epi32(l1_odd, ra_odd));
                    eb1 = _mm256_add_epi64(eb1, _mm256_mul_epi32(l1, rb));
                    ob1 = _mm256_add_epi64(ob1, _mm256_mul_epi32(l1_odd, rb_odd));
                }

                let p_v = _mm256_set1_epi32(p);
                let pinv_v = _mm256_set1_epi32(pinv);
                macro_rules! reduce_store {
                    ($dst:expr, $even:expr, $odd:expr) => {{
                        let e =
                            super::montgomery::mont_reduce_i32_products_avx2($even, p_v, pinv_v);
                        let o = super::montgomery::mont_reduce_i32_products_avx2($odd, p_v, pinv_v);
                        let batch = reduce_range_8x_i32_avx2(
                            _mm256_or_si256(e, _mm256_slli_epi64::<32>(o)),
                            p_v,
                        );
                        let ptr = $dst.add(i);
                        let cur = _mm256_loadu_si256(ptr.cast());
                        _mm256_storeu_si256(
                            ptr.cast(),
                            reduce_range_8x_i32_avx2(_mm256_add_epi32(cur, batch), p_v),
                        );
                    }};
                }
                reduce_store!(a_ptrs[row_base], ea0, oa0);
                reduce_store!(a_ptrs[row_base + 1], ea1, oa1);
                reduce_store!(b_ptrs[row_base], eb0, ob0);
                reduce_store!(b_ptrs[row_base + 1], eb1, ob1);
            }
        }
        i += 8;
    }
    if i < D {
        let prime = NttPrime::compute(p);
        while i < D {
            // SAFETY: `i < D` and pointers satisfy the caller contract.
            unsafe {
                let mut raw_a = [0_i64; 4];
                let mut raw_b = [0_i64; 4];
                for k in 0..count {
                    let ra = i64::from(*(*rhs_a.add(k)).add(i));
                    let rb = i64::from(*(*rhs_b.add(k)).add(i));
                    let col = *mat_cols.add(k);
                    for row in 0..4 {
                        let m = i64::from((*col)[row][i]);
                        raw_a[row] += m * ra;
                        raw_b[row] += m * rb;
                    }
                }
                for row in 0..4 {
                    for (acc_slot, sum64) in [
                        (&mut accs_a[row][i], raw_a[row]),
                        (&mut accs_b[row][i], raw_b[row]),
                    ] {
                        let correction = (sum64 as i32).wrapping_mul(pinv);
                        let reduced = ((sum64 - i64::from(correction) * i64::from(p)) >> 32) as i32;
                        let reduced = prime.reduce_range(MontCoeff::from_raw(reduced));
                        let total = MontCoeff::from_raw((*acc_slot).wrapping_add(reduced.raw()));
                        *acc_slot = prime.reduce_range(total).raw();
                    }
                }
            }
            i += 1;
        }
    }
}

/// AVX-512 register-resident fused four-row, two-block pointwise dot-product
/// accumulation.
///
/// Keeps all 16 64-bit ZMM accumulators (4 rows x 2 blocks x even/odd) in
/// registers across `count` columns while sharing every matrix row load and
/// odd-lane shift between both blocks.
///
/// # Safety
///
/// The caller must ensure AVX-512F/DQ/BW are available, `count` satisfies the
/// lazy batch bound for `p`, `mat_cols` has `count` valid pointers to
/// `[[i32; D]; 4]`, and `rhs_a` and `rhs_b` each have `count` valid pointers
/// to `D`-element `i32` slices not aliasing `accs_a` or `accs_b`.
#[target_feature(enable = "avx512f,avx512dq,avx512bw")]
#[allow(
    clippy::too_many_arguments,
    reason = "one pointer per operand block of the fused two-block dot; a struct would only rename them"
)]
pub(crate) unsafe fn pointwise_dot_acc_i32_4rows_2blocks_avx512<const D: usize>(
    accs_a: &mut [[i32; D]; 4],
    accs_b: &mut [[i32; D]; 4],
    mat_cols: *const *const [[i32; D]; 4],
    rhs_a: *const *const i32,
    rhs_b: *const *const i32,
    count: usize,
    p: i32,
    pinv: i32,
) {
    if count == 0 {
        return;
    }
    let p_v = _mm512_set1_epi32(p);
    let pinv_v = _mm512_set1_epi32(pinv);
    let a0 = accs_a[0].as_mut_ptr();
    let a1 = accs_a[1].as_mut_ptr();
    let a2 = accs_a[2].as_mut_ptr();
    let a3 = accs_a[3].as_mut_ptr();
    let b0 = accs_b[0].as_mut_ptr();
    let b1 = accs_b[1].as_mut_ptr();
    let b2 = accs_b[2].as_mut_ptr();
    let b3 = accs_b[3].as_mut_ptr();
    let mut i = 0;
    while i + 16 <= D {
        // SAFETY: `i + 16 <= D` keeps every 16-lane `i32` load/store in bounds.
        unsafe {
            let mut ea0 = _mm512_setzero_si512();
            let mut oa0 = _mm512_setzero_si512();
            let mut ea1 = _mm512_setzero_si512();
            let mut oa1 = _mm512_setzero_si512();
            let mut ea2 = _mm512_setzero_si512();
            let mut oa2 = _mm512_setzero_si512();
            let mut ea3 = _mm512_setzero_si512();
            let mut oa3 = _mm512_setzero_si512();
            let mut eb0 = _mm512_setzero_si512();
            let mut ob0 = _mm512_setzero_si512();
            let mut eb1 = _mm512_setzero_si512();
            let mut ob1 = _mm512_setzero_si512();
            let mut eb2 = _mm512_setzero_si512();
            let mut ob2 = _mm512_setzero_si512();
            let mut eb3 = _mm512_setzero_si512();
            let mut ob3 = _mm512_setzero_si512();

            for k in 0..count {
                let ra = _mm512_loadu_si512((*rhs_a.add(k)).add(i).cast());
                let ra_odd = _mm512_srli_epi64::<32>(ra);
                let rb = _mm512_loadu_si512((*rhs_b.add(k)).add(i).cast());
                let rb_odd = _mm512_srli_epi64::<32>(rb);
                let col = *mat_cols.add(k);

                macro_rules! acc_row {
                    ($row:expr, $ea:ident, $oa:ident, $eb:ident, $ob:ident) => {{
                        let l = _mm512_loadu_si512((*col)[$row].as_ptr().add(i).cast());
                        let l_odd = _mm512_srli_epi64::<32>(l);
                        $ea = _mm512_add_epi64($ea, _mm512_mul_epi32(l, ra));
                        $oa = _mm512_add_epi64($oa, _mm512_mul_epi32(l_odd, ra_odd));
                        $eb = _mm512_add_epi64($eb, _mm512_mul_epi32(l, rb));
                        $ob = _mm512_add_epi64($ob, _mm512_mul_epi32(l_odd, rb_odd));
                    }};
                }
                acc_row!(0, ea0, oa0, eb0, ob0);
                acc_row!(1, ea1, oa1, eb1, ob1);
                acc_row!(2, ea2, oa2, eb2, ob2);
                acc_row!(3, ea3, oa3, eb3, ob3);
            }

            macro_rules! reduce_store {
                ($dst:expr, $even:expr, $odd:expr) => {{
                    let e = super::montgomery::mont_reduce_i32_products_avx512($even, p_v, pinv_v);
                    let o = super::montgomery::mont_reduce_i32_products_avx512($odd, p_v, pinv_v);
                    let batch = reduce_range_16x_i32_avx512(
                        _mm512_or_si512(e, _mm512_slli_epi64::<32>(o)),
                        p_v,
                    );
                    let ptr = $dst.add(i);
                    let cur = _mm512_loadu_si512(ptr.cast());
                    _mm512_storeu_si512(
                        ptr.cast(),
                        reduce_range_16x_i32_avx512(_mm512_add_epi32(cur, batch), p_v),
                    );
                }};
            }
            reduce_store!(a0, ea0, oa0);
            reduce_store!(a1, ea1, oa1);
            reduce_store!(a2, ea2, oa2);
            reduce_store!(a3, ea3, oa3);
            reduce_store!(b0, eb0, ob0);
            reduce_store!(b1, eb1, ob1);
            reduce_store!(b2, eb2, ob2);
            reduce_store!(b3, eb3, ob3);
        }
        i += 16;
    }
    if i < D {
        let prime = NttPrime::compute(p);
        while i < D {
            // SAFETY: `i < D` and pointers satisfy the caller contract.
            unsafe {
                let mut raw_a = [0_i64; 4];
                let mut raw_b = [0_i64; 4];
                for k in 0..count {
                    let ra = i64::from(*(*rhs_a.add(k)).add(i));
                    let rb = i64::from(*(*rhs_b.add(k)).add(i));
                    let col = *mat_cols.add(k);
                    for row in 0..4 {
                        let m = i64::from((*col)[row][i]);
                        raw_a[row] += m * ra;
                        raw_b[row] += m * rb;
                    }
                }
                for row in 0..4 {
                    for (acc_slot, sum64) in [
                        (&mut accs_a[row][i], raw_a[row]),
                        (&mut accs_b[row][i], raw_b[row]),
                    ] {
                        let correction = (sum64 as i32).wrapping_mul(pinv);
                        let reduced = ((sum64 - i64::from(correction) * i64::from(p)) >> 32) as i32;
                        let reduced = prime.reduce_range(MontCoeff::from_raw(reduced));
                        let total = MontCoeff::from_raw((*acc_slot).wrapping_add(reduced.raw()));
                        *acc_slot = prime.reduce_range(total).raw();
                    }
                }
            }
            i += 1;
        }
    }
}
