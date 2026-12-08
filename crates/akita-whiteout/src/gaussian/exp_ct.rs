use super::*;

/// `1.0` in Q64 fixed point (`2^64`).
pub(super) const ONE_Q64: u128 = 1u128 << 64;

/// High 64 bits of `ln(2) * 2^128` (`floor(ln(2) * 2^64)`).
const LN2_HI_Q64: u128 = 0xb172_17f7_d1cf_79ab;

/// Low 64 bits of `ln(2) * 2^128`.
const LN2_LO_Q64: u128 = 0xc9e3_b398_03f2_f6af;

/// `floor((1 / ln(2) - 1) * 2^64)` so `(x + mul_shr64(x, INV_LN2_FRAC_Q64)) >> 64 <= floor(x / ln(2))`.
const INV_LN2_FRAC_Q64: u64 = 0x7154_7652_b82f_e176;

/// Clamp threshold for `exp(-x)`: `128 * ln(2) ≈ 88.72` in Q64.
const MAX_EXP_NEG_X_Q64: u128 = 128 * LN2_HI_Q64;

/// Precomputed `round(2^64 / j)` for `j = 18` down to `2` for Horner evaluation of `exp(-r)`.
const INV_Q64_DESC: [u64; 17] = [
    0x0e38_e38e_38e3_8e39, // 1/18
    0x0f0f_0f0f_0f0f_0f0f, // 1/17
    0x1000_0000_0000_0000, // 1/16
    0x1111_1111_1111_1111, // 1/15
    0x1249_2492_4924_9249, // 1/14
    0x13b1_3b13_b13b_13b1, // 1/13
    0x1555_5555_5555_5555, // 1/12
    0x1745_d174_5d17_45d1, // 1/11
    0x1999_9999_9999_999a, // 1/10
    0x1c71_c71c_71c7_1c72, // 1/9
    0x2000_0000_0000_0000, // 1/8
    0x2492_4924_9249_2492, // 1/7
    0x2aaa_aaaa_aaaa_aaab, // 1/6
    0x3333_3333_3333_3333, // 1/5
    0x4000_0000_0000_0000, // 1/4
    0x5555_5555_5555_5555, // 1/3
    0x8000_0000_0000_0000, // 1/2
];
/// Branchless `a < b` on `u128`, returning `1` if `a < b` else `0`.
///
/// Uses `overflowing_sub` (`subs`/`sbcs`/`cset` on aarch64 under `FEAT_DIT`,
/// `sub`/`sbb`/`adc` on x86_64) for constant-time borrow extraction.
#[inline(always)]
pub(super) const fn ct_lt_u128(a: u128, b: u128) -> u32 {
    a.overflowing_sub(b).1 as u32
}

/// Branchless `a >= b` on `u128`, returning `1` if `a >= b` else `0`.
#[inline(always)]
pub(super) const fn ct_ge_u128(a: u128, b: u128) -> u32 {
    1 ^ ct_lt_u128(a, b)
}

/// Branchless `a <= b` on `u128`, returning `1` if `a <= b` else `0`.
#[inline(always)]
pub(super) const fn ct_le_u128(a: u128, b: u128) -> u32 {
    1 ^ ct_lt_u128(b, a)
}

/// Branchless `a <= b` on `u32`, returning `1` if `a <= b` else `0`.
#[inline(always)]
pub(super) const fn ct_le_u32(a: u32, b: u32) -> u32 {
    let diff = (b as i64) - (a as i64);
    1 ^ (((diff >> 63) & 1) as u32)
}

/// Branchless `max(a, b)` on `u32`.
#[inline(always)]
pub(super) const fn ct_max_u32(a: u32, b: u32) -> u32 {
    let lt = ct_le_u32(a, b);
    let mask = 0u32.wrapping_sub(lt);
    a ^ ((a ^ b) & mask)
}

/// Branchless `select(cond, when_true, when_false)` where `cond ∈ {0, 1}`.
#[inline(always)]
pub(super) const fn ct_select_u128(cond: u32, when_true: u128, when_false: u128) -> u128 {
    let mask = 0u128.wrapping_sub(cond as u128);
    when_false ^ ((when_false ^ when_true) & mask)
}

/// Branchless `select(cond, when_true, when_false)` on `u32` where `cond ∈ {0, 1}`.
#[inline(always)]
const fn ct_select_u32(cond: u32, when_true: u32, when_false: u32) -> u32 {
    let mask = 0u32.wrapping_sub(cond);
    when_false ^ ((when_false ^ when_true) & mask)
}

/// Exact `(a * b) >> 64` for `a: u128`, `b: u64` with zero overflow.
#[inline(always)]
pub(super) const fn mul_u128_u64_shr64(a: u128, b: u64) -> u128 {
    let a_lo = a as u64;
    let a_hi = (a >> 64) as u64;
    let b128 = b as u128;
    let lo_hi = ((a_lo as u128) * b128) >> 64;
    (a_hi as u128) * b128 + lo_hi
}

/// Constant-time check that `shift < 128` and the low `shift` bits of `word` are all zero.
///
/// Uses a 7-stage constant-time barrel shifter with zero secret-dependent shift counts.
#[inline(always)]
const fn ct_low_bits_zero_u128(word: u128, shift: u32) -> u32 {
    let in_range = ct_lt_u128(shift as u128, 128);
    let s = ct_select_u32(in_range, shift, 0);
    // Compute mask = (1u128 << s) - 1 via barrel-shifting `1u128` left by `s`.
    let mut pow2 = 1u128;
    pow2 = ct_select_u128((s >> 6) & 1, pow2 << 64, pow2);
    pow2 = ct_select_u128((s >> 5) & 1, pow2 << 32, pow2);
    pow2 = ct_select_u128((s >> 4) & 1, pow2 << 16, pow2);
    pow2 = ct_select_u128((s >> 3) & 1, pow2 << 8, pow2);
    pow2 = ct_select_u128((s >> 2) & 1, pow2 << 4, pow2);
    pow2 = ct_select_u128((s >> 1) & 1, pow2 << 2, pow2);
    pow2 = ct_select_u128(s & 1, pow2 << 1, pow2);
    let low_bits = word & pow2.wrapping_sub(1);
    let is_zero = ct_lt_u128(low_bits, 1);
    in_range & is_zero
}

/// Constant-time fixed-point evaluation of `exp(-x)` for `x = x_q64 / 2^64 >= 0`.
///
/// Returns `(mantissa_q64, shift)` representing `mantissa_q64 * 2^{-(64 + shift)}`
/// with `mantissa_q64 ∈ [2^63, 2^64]` for `x < 128 * ln(2)` (or `(0, 128)` when
/// `x >= 128 * ln(2)`). Relative error is below `2^-60` (`< 1e-18`) across the
/// full representable range, with zero secret-dependent branches or floats.
#[must_use]
pub fn exp_neg_mantissa_shift_ct(x_q64: u128) -> (u128, u32) {
    let overflow = ct_ge_u128(x_q64, MAX_EXP_NEG_X_Q64);
    let x = ct_select_u128(overflow, 0, x_q64);

    // Range reduction: x = k * ln(2) + r with r in [0, ln(2)).
    let mut k = (x + mul_u128_u64_shr64(x, INV_LN2_FRAC_Q64)) >> 64;
    let k_ln2 = k * LN2_HI_Q64 + ((k * LN2_LO_Q64) >> 64);
    let r0 = x.wrapping_sub(k_ln2);
    let adj = ct_ge_u128(r0, LN2_HI_Q64);
    k += u128::from(adj);
    let k_ln2_adj = k * LN2_HI_Q64 + ((k * LN2_LO_Q64) >> 64);
    // Guard against 1-ULP rounding overshoot when x is within 1 ULP of k * ln(2).
    let underflow = ct_lt_u128(x, k_ln2_adj);
    let r = ct_select_u128(underflow, 0, x.wrapping_sub(k_ln2_adj));

    // Alternating nested Horner evaluation of exp(-r) on r in [0, ln(2)]:
    //   a_18 = 1, a_{j-1} = 1 - (r / j) * a_j.
    // Every intermediate stays strictly in [0.3, 1.0] (Q64: [0.3 * 2^64, 2^64]).
    let mut acc = ONE_Q64;
    for &inv_j in &INV_Q64_DESC {
        let rj = (r * u128::from(inv_j)) >> 64;
        let prod = (rj * acc) >> 64;
        acc = ONE_Q64 - prod;
    }
    let prod1 = mul_u128_u64_shr64(acc, r as u64);
    let mantissa = ONE_Q64 - prod1;

    let out_mantissa = ct_select_u128(overflow, 0, mantissa);
    let out_shift = ct_select_u32(overflow, 128, k as u32);
    (out_mantissa, out_shift)
}

/// Convert the `(mantissa_q64, shift)` output of [`exp_neg_mantissa_shift_ct`]
/// into an `f64` value (intended for diagnostics and accuracy tests, not secret paths).
#[must_use]
pub fn exp_neg_ct_to_f64(x_q64: u128) -> f64 {
    let (mantissa, shift) = exp_neg_mantissa_shift_ct(x_q64);
    if mantissa == 0 {
        0.0
    } else {
        (mantissa as f64) * 2.0_f64.powi(-(64 + shift as i32))
    }
}

/// Constant-time Bernoulli sample with probability `exp(-x_q64 / 2^64)`.
///
/// Returns `1` on accept and `0` on reject.
#[inline]
pub(super) fn ber_exp_ct(x_q64: u128, rng: &mut impl RngCore) -> u32 {
    let (mantissa, shift) = exp_neg_mantissa_shift_ct(x_q64);
    let w0 = u128::from(rng.next_u64()) | (u128::from(rng.next_u64()) << 64);
    let w1 = rng.next_u64();
    let pow2_ok = ct_low_bits_zero_u128(w0, shift);
    let mant_ok = ct_lt_u128(u128::from(w1), mantissa);
    pow2_ok & mant_ok
}
