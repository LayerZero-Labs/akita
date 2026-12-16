//! Constant-time mod-5 two-step-size iterative transport sampler on $R_{64}$ (candidate C1).
//!
//! Security and precision standing (Fixes 6 and 10):
//! - Imported precision bounds match stock `gaussian/mod.rs:9-37`:
//!   `ExactInvTwoSigmaSq::scale_q192` error $\le 256\cdot 2^{-255} + 2^{-192}$
//!   (`gaussian/fixed.rs:102-147`), `exp_neg_mantissa_shift_ct` relative error
//!   $< 2^{-190}$ below cutoff and cutoff error $\le 2^{-256}$ (`gaussian/exp_ct.rs:36-45`),
//!   and private mask sampler per-coordinate TV $< 2^{-182}$ (`gaussian/mod.rs:25`).
//! - Coins are generated from `SecretRng` (ChaCha20, `gaussian/secret_rng.rs:13`);
//!   as in stock Whiteout, statistical zero knowledge is relative to that generator.
//! - All secret-dependent work runs inside `akita_constant_time::run_secret` with
//!   branchless fixed-point arithmetic, exact integer case comparisons (Fix 8),
//!   and a single declassified attempt-acceptance bit.

use akita_zk_common::pad_commit::CHALLENGE_RING_DIM;
use akita_zk_common::sigma::{
    TRANSPORT_HEAD_L1_CAP, TRANSPORT_HEAD_MAX, TRANSPORT_HEAD_MIN, TRANSPORT_M_INV_R14_Q192,
    TRANSPORT_M_INV_R23_Q192,
};
use zeroize::Zeroizing;

use super::exp_ct::exp_neg_mantissa_shift_ct;
use super::fixed::{ct_le_u32, ct_max_u32, mul, select, sub, ExactInvTwoSigmaSq, U192, U256};
use super::secret_rng::SecretRng;
use super::transport_tables::*;
use super::AkitaZkProverError;
use rand_core::RngCore;

#[inline(always)]
const fn ct_eq_u64(a: u64, b: u64) -> u64 {
    let diff = a ^ b;
    1 ^ ((diff | diff.wrapping_neg()) >> 63)
}

#[inline(always)]
fn ct_ge_i128(a: i128, b: i128) -> u64 {
    // Exact signed >= without overflow: compare (a ^ sign) >= (b ^ sign) as u128.
    let ua = (a as u128) ^ (1u128 << 127);
    let ub = (b as u128) ^ (1u128 << 127);
    1 ^ u64::from(ua.overflowing_sub(ub).1)
}

#[inline(always)]
fn ct_select_i128(bit: u64, yes: i128, no: i128) -> i128 {
    let mask = 0u128.wrapping_sub(u128::from(bit));
    let y = yes as u128;
    let n = no as u128;
    (n ^ ((n ^ y) & mask)) as i128
}

#[inline(always)]
const fn ct_select_u64(bit: u64, yes: u64, no: u64) -> u64 {
    let mask = 0u64.wrapping_sub(bit);
    no ^ ((no ^ yes) & mask)
}

#[inline(always)]
const fn ct_select_u8(bit: u64, yes: u8, no: u8) -> u8 {
    let mask = 0u8.wrapping_sub(bit as u8);
    no ^ ((no ^ yes) & mask)
}

#[inline(always)]
const fn ct_select_i8(bit: u64, yes: i8, no: i8) -> i8 {
    let mask = 0u8.wrapping_sub(bit as u8);
    let y = yes as u8;
    let n = no as u8;
    (n ^ ((n ^ y) & mask)) as i8
}

#[inline(always)]
fn add_u192(a: U192, b: U192) -> U192 {
    let mut out = [0u64; 3];
    let mut carry = 0u128;
    for i in 0..3 {
        let sum = u128::from(a[i]) + u128::from(b[i]) + carry;
        out[i] = sum as u64;
        carry = sum >> 64;
    }
    out
}

/// Constant-time variable right shift of a 192-bit integer by a secret `shift` (`0..=258`).
///
/// Fix 8: uses constant-time word selection followed by a 6-stage barrel shifter
/// with compile-time shift amounts (`1, 2, 4, 8, 16, 32`).
#[inline]
pub(crate) fn ct_shift_right_u192(mant: U192, shift: u32) -> U192 {
    let ge_192 = u64::from(1 ^ (shift.wrapping_sub(192) >> 31));
    let word_shift = u64::from((shift >> 6) & 3);
    let bit_shift = shift & 63;

    let mut w = select(ct_eq_u64(word_shift, 1), [mant[1], mant[2], 0], mant);
    w = select(ct_eq_u64(word_shift, 2), [mant[2], 0, 0], w);
    w = select(ge_192, [0, 0, 0], w);

    for k in 0..6u32 {
        let amt = 1u32 << k;
        let inv = 64 - amt;
        let bit = u64::from((bit_shift >> k) & 1);
        let shifted = [
            (w[0] >> amt) | (w[1] << inv),
            (w[1] >> amt) | (w[2] << inv),
            w[2] >> amt,
        ];
        w = select(bit, shifted, w);
    }
    w
}

/// Multiply Q2.190 `val` ($< 2$) by Q0.192 `m_inv` ($< 1$) and floor to Q0.192 (`>> 190`).
#[inline]
fn mul_q2_190_by_q0_192(val: U192, m_inv: U192) -> U192 {
    let p = mul::<3, 3, 6>(val, m_inv);
    [
        (p[2] >> 62) | (p[3] << 2),
        (p[3] >> 62) | (p[4] << 2),
        (p[4] >> 62) | (p[5] << 2),
    ]
}

/// Evaluate $w_{u'}(i) = \exp(-(2 i a' + i^2 b) / (2\sigma^2))$ in Q2.190 fixed point,
/// guaranteed $a' \ge -r' b$ so $N_i / (2\sigma^2) > -\ln 2$ and $w_{u'}(i) < 2$.
#[inline]
fn eval_w_q2_190_ct(a_signed: i128, b: i128, i: i128, inv: ExactInvTwoSigmaSq) -> U192 {
    let n_i = (2 * i) * a_signed + (i * i) * b;
    let is_neg = ((n_i >> 127) & 1) as u64;
    let neg_mask = 0u128.wrapping_sub(u128::from(is_neg));
    let abs_n = ((n_i as u128) ^ neg_mask).wrapping_sub(neg_mask);

    let y_q192: U256 = inv.scale_q192(abs_n);
    // When n_i < 0, y_q192 < 0.5844 < ln(2), so ln(2) - y_q192 > 0.108 > 0.
    let ln2_u256: U256 = [LN2_Q192[0], LN2_Q192[1], LN2_Q192[2], 0];
    let (ln2_minus_y, _) = sub(ln2_u256, y_q192);
    let x_q192 = select(is_neg, ln2_minus_y, y_q192);

    let (mant, shift) = exp_neg_mantissa_shift_ct(x_q192);
    // Real value = mant * 2^(-192 - shift) * (2 if is_neg else 1)
    // In Q2.190: floor(mant >> (shift + 2 - is_neg)).
    let total_shift = shift + 2 - (is_neg as u32);
    ct_shift_right_u192(mant, total_shift)
}

/// Evaluate truncated alternating series $G_K(a'/b; r')$ ($K = 14$ pairs) in Q2.190.
#[inline]
fn eval_g_q2_190_ct(a_signed: i128, b: i128, r_prime: i128, inv: ExactInvTwoSigmaSq) -> U192 {
    let mut acc = [0u64; 3];
    for ell in 0..TRANSPORT_SERIES_PAIRS {
        let i1 = 5 * (ell as i128) + r_prime;
        let i2 = 5 * ((ell as i128) + 1);
        let w1 = eval_w_q2_190_ct(a_signed, b, i1, inv);
        let w2 = eval_w_q2_190_ct(a_signed, b, i2, inv);
        let (diff, borrow) = sub(w1, w2);
        let pos_diff = select(borrow, [0, 0, 0], diff);
        acc = add_u192(acc, pos_diff);
    }
    acc
}

/// Evaluate exact Q0.192 probabilities `(p_plus, p_minus)` for a single active mod-5 step.
///
/// Exposed `pub(super)` for the toy-enumeration and chi-square unit tests
/// (`ExactInvTwoSigmaSq` is `pub(super)`, so a wider visibility trips `private_interfaces`).
pub(super) fn transport_step_probs_q192_ct(
    a_j: i128,
    b: i128,
    r: u8,
    inv: ExactInvTwoSigmaSq,
) -> (U192, U192) {
    let r_i128 = i128::from(r);
    let five_minus_r = 5 - r_i128;

    // Exact integer case tests (Review F4 item A, Fix 8):
    //   ge_neg_r   <=> u >= -r    <=> a_j >= -r * b
    //   ge_pos_5mr <=> u >= 5 - r <=> a_j >= (5 - r) * b
    let neg_rb = -r_i128 * b;
    let pos_5mrb = five_minus_r * b;
    let ge_neg_r = ct_ge_i128(a_j, neg_rb);
    let ge_pos_5mr = ct_ge_i128(a_j, pos_5mrb);

    // Branchlessly clamp both inputs into the valid domain u' >= -r' so every
    // exponential call stays strictly above -ln(2).
    let a1 = ct_select_i128(ge_neg_r, a_j, neg_rb);
    let a2 = ct_select_i128(1 ^ ge_pos_5mr, -a_j, -pos_5mrb);

    let g1 = eval_g_q2_190_ct(a1, b, r_i128, inv);
    let g2 = eval_g_q2_190_ct(a2, b, five_minus_r, inv);

    let (one_minus_g2, _) = sub(ONE_Q2_190, g2);
    let (one_minus_g1, _) = sub(ONE_Q2_190, g1);

    let g_hat = select(ge_neg_r, g1, one_minus_g2);
    let f_hat = select(ge_pos_5mr, one_minus_g1, g2);

    // Select M_inv for r in {1, 4} vs {2, 3} branchlessly.
    let is_r14 = ct_eq_u64(u64::from(r), 1) | ct_eq_u64(u64::from(r), 4);
    let m_inv = select(is_r14, TRANSPORT_M_INV_R14_Q192, TRANSPORT_M_INV_R23_Q192);

    let p_plus = mul_q2_190_by_q0_192(g_hat, m_inv);
    let p_minus = mul_q2_190_by_q0_192(f_hat, m_inv);
    (p_plus, p_minus)
}

/// Execute one constant-time active mod-5 transport step, returning `(delta, survived_bit)`.
#[inline]
fn transport_step_q2_190_ct(
    a_j: i128,
    b: i128,
    r: u8,
    inv: ExactInvTwoSigmaSq,
    coin: U192,
) -> (i8, u64) {
    let (p_plus, p_minus) = transport_step_probs_q192_ct(a_j, b, r, inv);
    let p_sum = add_u192(p_plus, p_minus);

    // Accept +r if coin < p_plus; accept -(5 - r) if p_plus <= coin < p_plus + p_minus; else reject.
    let take_plus = sub(coin, p_plus).1;
    let take_any = sub(coin, p_sum).1;
    let delta_plus = r as i8;
    let delta_minus = (r as i8) - 5;
    let delta = ct_select_i8(take_plus, delta_plus, delta_minus);
    (delta, take_any)
}

/// Sample the 64-coordinate initial head vector $y_u \leftarrow 5 \cdot D_{\mathbb{Z}, 0.9}^{64}$
/// with zero rejection and constant-time CDT scans ($|y_{u,j}| \le 70$, fits in `i8`).
pub(crate) fn sample_head_d09_ct(rng: &mut SecretRng) -> Zeroizing<[i8; CHALLENGE_RING_DIM]> {
    let table = D09_CDT.view();
    let mut y_u = Zeroizing::new([0i8; CHALLENGE_RING_DIM]);
    let mut raw = Zeroizing::new([0u8; CHALLENGE_RING_DIM * 25]);
    rng.fill_bytes(&mut *raw);
    for (j, chunk) in raw.chunks_exact(25).enumerate() {
        let coin: U192 = [
            u64::from_le_bytes(chunk[0..8].try_into().unwrap()),
            u64::from_le_bytes(chunk[8..16].try_into().unwrap()),
            u64::from_le_bytes(chunk[16..24].try_into().unwrap()),
        ];
        let sign_bit = u64::from(chunk[24] & 1);
        let mag = table.scalar(0, coin) as i8; // 0..=14
        let neg_mag = mag.wrapping_neg();
        let signed = ct_select_i8(sign_bit, neg_mag, mag);
        y_u[j] = signed.wrapping_mul(5); // -70..=70
    }
    y_u
}

// ============================================================================
// Direct parallel integer kernels for G[k] = <s, X^k s>, A_k = <y, X^k s>,
// and fused z = y + d * s with ||z||_2^2 and ||z||_inf.
// ============================================================================

// For one ring `s` of dimension `d` the buffer `s_ext = [-s, s]` has length `2 d`,
// and `s_ext[d - k * stride..][..d]` is `X^k s` with `X = Y^stride`: entry `t` is
// `s[t - k * stride]` for `t >= k * stride` and `-s[d + t - k * stride]` below it.
// All sums are exact integers: per ring `|sum| <= d * 128^2` (Gram, `i32` up to
// `d = 65536`) and `d * 2^31 * 128` (correlation, `i64` up to `d = 65536`), and
// totals are held in `i64` (Gram, at most `2^14 n`) and `i128` (correlation).
// Every loop bound and slice offset is a public dimension.

#[inline]
fn fill_s_ext_i16(s_ring: &[i8], s_ext: &mut [i16]) {
    let d = s_ring.len();
    let (neg, pos) = s_ext.split_at_mut(d);
    for ((n, p), &v) in neg.iter_mut().zip(pos.iter_mut()).zip(s_ring.iter()) {
        let vi = i16::from(v);
        *n = vi.wrapping_neg();
        *p = vi;
    }
}

#[inline]
fn fill_s_ext_i32(s_ring: &[i8], s_ext: &mut [i32]) {
    let d = s_ring.len();
    let (neg, pos) = s_ext.split_at_mut(d);
    for ((n, p), &v) in neg.iter_mut().zip(pos.iter_mut()).zip(s_ring.iter()) {
        let vi = i32::from(v);
        *n = vi.wrapping_neg();
        *p = vi;
    }
}

fn gram_row_chunk(seg: &[i8], ring_dim: usize) -> Zeroizing<[i64; CHALLENGE_RING_DIM / 2]> {
    let stride = ring_dim / CHALLENGE_RING_DIM;
    let mut s_ext = Zeroizing::new(vec![0i16; 2 * ring_dim]);
    let mut acc = Zeroizing::new([0i64; CHALLENGE_RING_DIM / 2]);
    let use_i32 = ring_dim <= 65_536;
    for s_ring in seg.chunks_exact(ring_dim) {
        fill_s_ext_i16(s_ring, s_ext.as_mut_slice());
        let s_cur = &s_ext[ring_dim..][..ring_dim];
        for g in 0..(CHALLENGE_RING_DIM / 8) {
            let k0 = g * 4;
            let sh0 = k0 * stride;
            let sh1 = (k0 + 1) * stride;
            let sh2 = (k0 + 2) * stride;
            let sh3 = (k0 + 3) * stride;
            let s0 = &s_ext[ring_dim - sh0..][..ring_dim];
            let s1 = &s_ext[ring_dim - sh1..][..ring_dim];
            let s2 = &s_ext[ring_dim - sh2..][..ring_dim];
            let s3 = &s_ext[ring_dim - sh3..][..ring_dim];
            if use_i32 {
                let mut a0 = 0i32;
                let mut a1 = 0i32;
                let mut a2 = 0i32;
                let mut a3 = 0i32;
                for t in 0..ring_dim {
                    let sc = i32::from(s_cur[t]);
                    a0 += sc * i32::from(s0[t]);
                    a1 += sc * i32::from(s1[t]);
                    a2 += sc * i32::from(s2[t]);
                    a3 += sc * i32::from(s3[t]);
                }
                acc[k0] += i64::from(a0);
                acc[k0 + 1] += i64::from(a1);
                acc[k0 + 2] += i64::from(a2);
                acc[k0 + 3] += i64::from(a3);
            } else {
                let mut a0 = 0i64;
                let mut a1 = 0i64;
                let mut a2 = 0i64;
                let mut a3 = 0i64;
                for t in 0..ring_dim {
                    let sc = i64::from(s_cur[t]);
                    a0 += sc * i64::from(s0[t]);
                    a1 += sc * i64::from(s1[t]);
                    a2 += sc * i64::from(s2[t]);
                    a3 += sc * i64::from(s3[t]);
                }
                acc[k0] += a0;
                acc[k0 + 1] += a1;
                acc[k0 + 2] += a2;
                acc[k0 + 3] += a3;
            }
        }
    }
    acc
}

fn gram_row_segment(seg: &[i8], ring_dim: usize) -> Zeroizing<[i64; CHALLENGE_RING_DIM / 2]> {
    if seg.is_empty() {
        return Zeroizing::new([0i64; CHALLENGE_RING_DIM / 2]);
    }
    #[cfg(feature = "parallel")]
    {
        let num_rings = seg.len() / ring_dim;
        if num_rings >= 32 && akita_constant_time::in_secret_pool() {
            use rayon::prelude::*;
            let jobs = (rayon::current_num_threads() * 4).max(1);
            let rings_per_chunk = num_rings.div_ceil(jobs).max(1);
            return seg
                .par_chunks(rings_per_chunk * ring_dim)
                .map(|chunk| gram_row_chunk(chunk, ring_dim))
                .reduce(
                    || Zeroizing::new([0i64; CHALLENGE_RING_DIM / 2]),
                    |mut lhs, rhs| {
                        for (dst, &src) in lhs.iter_mut().zip(rhs.iter()) {
                            *dst += src;
                        }
                        lhs
                    },
                );
        }
    }
    gram_row_chunk(seg, ring_dim)
}

fn correlate_chunk(
    y_seg: &[i32],
    s_seg: &[i8],
    ring_dim: usize,
) -> Zeroizing<[i128; CHALLENGE_RING_DIM]> {
    let stride = ring_dim / CHALLENGE_RING_DIM;
    let mut s_ext = Zeroizing::new(vec![0i32; 2 * ring_dim]);
    let mut acc = Zeroizing::new([0i128; CHALLENGE_RING_DIM]);
    let use_i64 = ring_dim <= 65_536;
    for (y_ring, s_ring) in y_seg
        .chunks_exact(ring_dim)
        .zip(s_seg.chunks_exact(ring_dim))
    {
        fill_s_ext_i32(s_ring, s_ext.as_mut_slice());
        for g in 0..(CHALLENGE_RING_DIM / 4) {
            let k0 = g * 4;
            let sh0 = k0 * stride;
            let sh1 = (k0 + 1) * stride;
            let sh2 = (k0 + 2) * stride;
            let sh3 = (k0 + 3) * stride;
            let s0 = &s_ext[ring_dim - sh0..][..ring_dim];
            let s1 = &s_ext[ring_dim - sh1..][..ring_dim];
            let s2 = &s_ext[ring_dim - sh2..][..ring_dim];
            let s3 = &s_ext[ring_dim - sh3..][..ring_dim];
            if use_i64 {
                let mut a0 = 0i64;
                let mut a1 = 0i64;
                let mut a2 = 0i64;
                let mut a3 = 0i64;
                for t in 0..ring_dim {
                    let y = i64::from(y_ring[t]);
                    a0 += y * i64::from(s0[t]);
                    a1 += y * i64::from(s1[t]);
                    a2 += y * i64::from(s2[t]);
                    a3 += y * i64::from(s3[t]);
                }
                acc[k0] += i128::from(a0);
                acc[k0 + 1] += i128::from(a1);
                acc[k0 + 2] += i128::from(a2);
                acc[k0 + 3] += i128::from(a3);
            } else {
                let mut a0 = 0i128;
                let mut a1 = 0i128;
                let mut a2 = 0i128;
                let mut a3 = 0i128;
                for t in 0..ring_dim {
                    let y = i128::from(y_ring[t]);
                    a0 += y * i128::from(s0[t]);
                    a1 += y * i128::from(s1[t]);
                    a2 += y * i128::from(s2[t]);
                    a3 += y * i128::from(s3[t]);
                }
                acc[k0] += a0;
                acc[k0 + 1] += a1;
                acc[k0 + 2] += a2;
                acc[k0 + 3] += a3;
            }
        }
    }
    acc
}

fn correlate_segment(
    y_seg: &[i32],
    s_seg: &[i8],
    ring_dim: usize,
) -> Zeroizing<[i128; CHALLENGE_RING_DIM]> {
    debug_assert_eq!(y_seg.len(), s_seg.len());
    if y_seg.is_empty() {
        return Zeroizing::new([0i128; CHALLENGE_RING_DIM]);
    }
    #[cfg(feature = "parallel")]
    {
        let num_rings = y_seg.len() / ring_dim;
        if num_rings >= 32 && akita_constant_time::in_secret_pool() {
            use rayon::prelude::*;
            let jobs = (rayon::current_num_threads() * 4).max(1);
            let rings_per_chunk = num_rings.div_ceil(jobs).max(1);
            let chunk_len = rings_per_chunk * ring_dim;
            return y_seg
                .par_chunks(chunk_len)
                .zip(s_seg.par_chunks(chunk_len))
                .map(|(yc, sc)| correlate_chunk(yc, sc, ring_dim))
                .reduce(
                    || Zeroizing::new([0i128; CHALLENGE_RING_DIM]),
                    |mut lhs, rhs| {
                        for (dst, &src) in lhs.iter_mut().zip(rhs.iter()) {
                            *dst += src;
                        }
                        lhs
                    },
                );
        }
    }
    correlate_chunk(y_seg, s_seg, ring_dim)
}

fn materialize_z_and_stats_chunk(
    y_seg: &[i32],
    s_seg: &[i8],
    deltas: &[i8; CHALLENGE_RING_DIM],
    ring_dim: usize,
    z_seg: &mut [i32],
) -> Zeroizing<[u128; 2]> {
    let stride = ring_dim / CHALLENGE_RING_DIM;
    let mut s_ext = Zeroizing::new(vec![0i32; 2 * ring_dim]);
    let mut norm_sq = 0u128;
    let mut max_abs = 0u32;
    for ((y_ring, s_ring), z_ring) in y_seg
        .chunks_exact(ring_dim)
        .zip(s_seg.chunks_exact(ring_dim))
        .zip(z_seg.chunks_exact_mut(ring_dim))
    {
        fill_s_ext_i32(s_ring, s_ext.as_mut_slice());
        z_ring.copy_from_slice(y_ring);
        for g in 0..(CHALLENGE_RING_DIM / 4) {
            let k0 = g * 4;
            let d0 = i32::from(deltas[k0]);
            let d1 = i32::from(deltas[k0 + 1]);
            let d2 = i32::from(deltas[k0 + 2]);
            let d3 = i32::from(deltas[k0 + 3]);
            let sh0 = k0 * stride;
            let sh1 = (k0 + 1) * stride;
            let sh2 = (k0 + 2) * stride;
            let sh3 = (k0 + 3) * stride;
            let s0 = &s_ext[ring_dim - sh0..][..ring_dim];
            let s1 = &s_ext[ring_dim - sh1..][..ring_dim];
            let s2 = &s_ext[ring_dim - sh2..][..ring_dim];
            let s3 = &s_ext[ring_dim - sh3..][..ring_dim];
            for t in 0..ring_dim {
                z_ring[t] += d0 * s0[t] + d1 * s1[t] + d2 * s2[t] + d3 * s3[t];
            }
        }
        for &v in z_ring.iter() {
            let v64 = i64::from(v);
            norm_sq += (v64 * v64) as u128;
            max_abs = ct_max_u32(max_abs, v.unsigned_abs());
        }
    }
    Zeroizing::new([norm_sq, u128::from(max_abs)])
}

fn materialize_z_and_stats_segment(
    y_seg: &[i32],
    s_seg: &[i8],
    deltas: &[i8; CHALLENGE_RING_DIM],
    ring_dim: usize,
    z_seg: &mut [i32],
) -> Zeroizing<[u128; 2]> {
    debug_assert_eq!(y_seg.len(), s_seg.len());
    debug_assert_eq!(y_seg.len(), z_seg.len());
    if y_seg.is_empty() {
        return Zeroizing::new([0u128; 2]);
    }
    #[cfg(feature = "parallel")]
    {
        let num_rings = y_seg.len() / ring_dim;
        if num_rings >= 32 && akita_constant_time::in_secret_pool() {
            use rayon::prelude::*;
            let jobs = (rayon::current_num_threads() * 4).max(1);
            let rings_per_chunk = num_rings.div_ceil(jobs).max(1);
            let chunk_len = rings_per_chunk * ring_dim;
            return y_seg
                .par_chunks(chunk_len)
                .zip(s_seg.par_chunks(chunk_len))
                .zip(z_seg.par_chunks_mut(chunk_len))
                .map(|((yc, sc), zc)| materialize_z_and_stats_chunk(yc, sc, deltas, ring_dim, zc))
                .reduce(
                    || Zeroizing::new([0u128; 2]),
                    |lhs, rhs| {
                        Zeroizing::new([
                            lhs[0] + rhs[0],
                            u128::from(ct_max_u32(lhs[1] as u32, rhs[1] as u32)),
                        ])
                    },
                );
        }
    }
    materialize_z_and_stats_chunk(y_seg, s_seg, deltas, ring_dim, z_seg)
}

/// Precomputed exact witness Gram row for candidate C1.
///
/// Built once per proof before the attempt loop; enforces Fix 1 (`||s||_2^2 <= S_priv`).
pub(crate) struct TransportWitnessPrecomp {
    residual_ring_dim: Option<usize>,
    pad_offset: usize,
    pad_ring_dim: usize,
    /// Exact Gram row `G[k] = <s, X^k s>` (`G[0] == ||s||_2^2`).
    pub(crate) gram_row: Zeroizing<[i64; CHALLENGE_RING_DIM]>,
    /// Exact squared Euclidean norm `||s||_2^2` (checked `<= s_priv_l2_sq_bound`).
    pub(crate) norm_s_sq: u128,
}

impl TransportWitnessPrecomp {
    /// Precompute $G[0..64]$ and $\|\mathbf{s}\|_2^2 = G[0]$ in one parallel integer
    /// pass, enforcing Fix 1 ($\|\mathbf{s}\|_2^2 \le S_{\mathsf{priv}}$) before any
    /// attempt runs.
    pub(crate) fn new(
        s_i8: &[i8],
        residual_ring_dim: Option<usize>,
        pad_offset: usize,
        pad_ring_dim: usize,
        s_priv_l2_sq_bound: u128,
    ) -> Result<Self, AkitaZkProverError> {
        if pad_offset > s_i8.len()
            || pad_ring_dim == 0
            || !pad_ring_dim.is_multiple_of(CHALLENGE_RING_DIM)
            || !(s_i8.len() - pad_offset).is_multiple_of(pad_ring_dim)
        {
            return Err(AkitaZkProverError::InvalidParameters(
                "transport witness pad segment alignment mismatch".into(),
            ));
        }
        if let Some(d_res) = residual_ring_dim {
            if d_res == 0
                || !d_res.is_multiple_of(CHALLENGE_RING_DIM)
                || !pad_offset.is_multiple_of(d_res)
            {
                return Err(AkitaZkProverError::InvalidParameters(
                    "transport witness residual segment alignment mismatch".into(),
                ));
            }
        } else if pad_offset != 0 {
            return Err(AkitaZkProverError::InvalidParameters(
                "non-zero pad_offset without residual ring dimension".into(),
            ));
        }

        let mut half = Zeroizing::new([0i64; CHALLENGE_RING_DIM / 2]);
        if let Some(d_res) = residual_ring_dim {
            let res_half = gram_row_segment(&s_i8[..pad_offset], d_res);
            for (dst, &src) in half.iter_mut().zip(res_half.iter()) {
                *dst += src;
            }
        }
        let pad_half = gram_row_segment(&s_i8[pad_offset..], pad_ring_dim);
        for (dst, &src) in half.iter_mut().zip(pad_half.iter()) {
            *dst += src;
        }

        let mut gram_row = Zeroizing::new([0i64; CHALLENGE_RING_DIM]);
        gram_row[0] = half[0];
        for k in 1..(CHALLENGE_RING_DIM / 2) {
            gram_row[k] = half[k];
            gram_row[CHALLENGE_RING_DIM - k] = -half[k];
        }
        // `gram_row[32] = <s, X^32 s> = 0` by skew-symmetry of X^32.
        let norm_s_sq = u128::try_from(gram_row[0]).map_err(|_| {
            AkitaZkProverError::InvalidParameters("transport witness squared norm underflow".into())
        })?;
        // Exact squared norm check (Fix 1): must hold with certainty before attempts begin.
        if norm_s_sq > s_priv_l2_sq_bound {
            return Err(AkitaZkProverError::InvalidParameters(format!(
                "Fix 1 violation: witness squared norm exceeds S_priv = {s_priv_l2_sq_bound}"
            )));
        }

        Ok(Self {
            residual_ring_dim,
            pad_offset,
            pad_ring_dim,
            gram_row,
            norm_s_sq,
        })
    }

    /// Compute exact correlations $A_k = \langle \mathbf{y}, X^k \mathbf{s} \rangle$ ($k = 0..63$)
    /// in one parallel integer pass over `(y_priv, s_i8)`.
    pub(crate) fn correlate_y(
        &self,
        y_priv: &[i32],
        s_i8: &[i8],
    ) -> Zeroizing<[i128; CHALLENGE_RING_DIM]> {
        assert_eq!(y_priv.len(), s_i8.len());
        assert!(self.pad_offset <= y_priv.len());
        let mut out = Zeroizing::new([0i128; CHALLENGE_RING_DIM]);
        if let Some(d_res) = self.residual_ring_dim {
            let res =
                correlate_segment(&y_priv[..self.pad_offset], &s_i8[..self.pad_offset], d_res);
            for (dst, &src) in out.iter_mut().zip(res.iter()) {
                *dst += src;
            }
        }
        let pad = correlate_segment(
            &y_priv[self.pad_offset..],
            &s_i8[self.pad_offset..],
            self.pad_ring_dim,
        );
        for (dst, &src) in out.iter_mut().zip(pad.iter()) {
            *dst += src;
        }
        out
    }
}

/// Result of one constant-time transport attempt (single declassified accept bit).
pub(crate) struct TransportAttemptOutcome {
    pub(crate) accepted: bool,
    pub(crate) z_u: Zeroizing<[i8; CHALLENGE_RING_DIM]>,
}

/// Run the full 64-position mod-5 transport loop using explicit `step_coins`,
/// materialize $z = y + d\cdot s$ into `z_out`, check all 5 acceptance predicates
/// unconditionally, and return a single merged acceptance bit. Must be called inside `run_secret`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn transport_attempt_decide_with_coins_ct(
    y_u: &[i8; CHALLENGE_RING_DIM],
    y_priv: &[i32],
    s_i8: &[i8],
    precomp: &TransportWitnessPrecomp,
    c_mod5: &[u8; CHALLENGE_RING_DIM],
    scale_k: u64,
    sigma: f64,
    h_priv: u128,
    l_box: u32,
    z_out: &mut [i32],
    step_coins: &[u8; CHALLENGE_RING_DIM * 24],
) -> Result<TransportAttemptOutcome, AkitaZkProverError> {
    let inv = ExactInvTwoSigmaSq::from_f64(sigma)?;
    let k_sq = u128::from(scale_k) * u128::from(scale_k);
    let b = (k_sq + precomp.norm_s_sq) as i128;

    let mut corr = precomp.correlate_y(y_priv, s_i8);
    let mut step_deltas = Zeroizing::new([0i8; CHALLENGE_RING_DIM]);
    let mut z_u = Zeroizing::new(*y_u);

    let mut survived = 1u64;
    for j in 0..CHALLENGE_RING_DIM {
        let a_j = (k_sq as i128) * i128::from(z_u[j]) + corr[j];
        let cj = c_mod5[j];
        let is_zero = ct_eq_u64(u64::from(cj), 0);
        let r_eff = ct_select_u8(is_zero, 1, cj);
        let a_eff = ct_select_i128(is_zero, 0, a_j);

        let base = j * 24;
        let coin: U192 = [
            u64::from_le_bytes(step_coins[base..base + 8].try_into().unwrap()),
            u64::from_le_bytes(step_coins[base + 8..base + 16].try_into().unwrap()),
            u64::from_le_bytes(step_coins[base + 16..base + 24].try_into().unwrap()),
        ];

        let (delta_active, ok_active) = transport_step_q2_190_ct(a_eff, b, r_eff, inv, coin);
        let delta_j = ct_select_i8(is_zero, 0, delta_active);
        let step_ok = ct_select_u64(is_zero, 1, ok_active);

        survived &= step_ok;
        step_deltas[j] = delta_j;
        z_u[j] = z_u[j].wrapping_add(delta_j);

        let d128 = i128::from(delta_j);
        for m in (j + 1)..CHALLENGE_RING_DIM {
            corr[m] = corr[m].wrapping_add(d128 * i128::from(precomp.gram_row[m - j]));
        }
    }

    // Fused parallel z = y + d * s, ||z||_2^2, and ||z||_inf across all 64 fixed positions.
    assert_eq!(y_priv.len(), s_i8.len());
    assert_eq!(z_out.len(), s_i8.len());
    let (res_y, pad_y) = y_priv.split_at(precomp.pad_offset);
    let (res_s, pad_s) = s_i8.split_at(precomp.pad_offset);
    let (res_z, pad_z) = z_out.split_at_mut(precomp.pad_offset);
    let mut stats = Zeroizing::new([0u128; 2]);
    if let Some(d_res) = precomp.residual_ring_dim {
        let res_stats = materialize_z_and_stats_segment(res_y, res_s, &step_deltas, d_res, res_z);
        stats[0] += res_stats[0];
        stats[1] = u128::from(ct_max_u32(stats[1] as u32, res_stats[1] as u32));
    }
    let pad_stats =
        materialize_z_and_stats_segment(pad_y, pad_s, &step_deltas, precomp.pad_ring_dim, pad_z);
    stats[0] += pad_stats[0];
    stats[1] = u128::from(ct_max_u32(stats[1] as u32, pad_stats[1] as u32));

    // Check head box z_u in [-22, 21]^64 and ||z_u||_1 <= 440 branchlessly.
    let mut head_box_ok = 1u64;
    let mut l1_zu = 0u32;
    for &v in z_u.iter() {
        let vi = i128::from(v);
        head_box_ok &= ct_ge_i128(vi, i128::from(TRANSPORT_HEAD_MIN));
        head_box_ok &= ct_ge_i128(i128::from(TRANSPORT_HEAD_MAX), vi);
        l1_zu += u32::from(v.unsigned_abs());
    }
    let head_l1_ok = u64::from(ct_le_u32(l1_zu, TRANSPORT_HEAD_L1_CAP));

    let norm_z_sq = stats[0];
    let max_abs_z = stats[1] as u32;
    let norm_ok = 1u64 ^ u64::from(h_priv.overflowing_sub(norm_z_sq).1);
    let box_ok = u64::from(ct_le_u32(max_abs_z, l_box));

    // Single merged declassified bit.
    let accepted = (survived & head_box_ok & head_l1_ok & norm_ok & box_ok) != 0;
    Ok(TransportAttemptOutcome { accepted, z_u })
}

/// Run the full 64-position mod-5 transport loop, materialize $z = y + d\cdot s$
/// into `z_out`, check all 5 acceptance predicates unconditionally, and return a
/// single merged acceptance bit. Must be called inside `run_secret`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn transport_attempt_decide_ct(
    y_u: &[i8; CHALLENGE_RING_DIM],
    y_priv: &[i32],
    s_i8: &[i8],
    precomp: &TransportWitnessPrecomp,
    c_mod5: &[u8; CHALLENGE_RING_DIM],
    scale_k: u64,
    sigma: f64,
    h_priv: u128,
    l_box: u32,
    z_out: &mut [i32],
    rng: &mut SecretRng,
) -> Result<TransportAttemptOutcome, AkitaZkProverError> {
    let mut step_coins = Zeroizing::new([0u8; CHALLENGE_RING_DIM * 24]);
    rng.fill_bytes(&mut *step_coins);
    transport_attempt_decide_with_coins_ct(
        y_u,
        y_priv,
        s_i8,
        precomp,
        c_mod5,
        scale_k,
        sigma,
        h_priv,
        l_box,
        z_out,
        &step_coins,
    )
}

/// Test-support wrapper exposing [`transport_step_probs_q192_ct`] for exact toy
/// enumeration in `akita-zk` integration tests without widening `fixed.rs`.
#[cfg(feature = "transport-test-support")]
#[doc(hidden)]
pub fn transport_step_probs_q192_for_sigma(
    a_j: i128,
    b: i128,
    r: u8,
    sigma: f64,
) -> Result<([u64; 3], [u64; 3]), AkitaZkProverError> {
    if !(1..=4).contains(&r) {
        return Err(AkitaZkProverError::InvalidParameters(
            "transport step residue r must lie in 1..=4".into(),
        ));
    }
    let inv = ExactInvTwoSigmaSq::from_f64(sigma)?;
    Ok(transport_step_probs_q192_ct(a_j, b, r, inv))
}

/// Test-support wrapper running the full [`transport_attempt_decide_with_coins_ct`]
/// pipeline (including `TransportWitnessPrecomp::new`, the exact integer
/// `correlate_y`, Gram update, and $z = y + d\cdot s$) on explicit
/// inputs inside `run_secret` so toy enumeration tests exercise the full path.
#[cfg(feature = "transport-test-support")]
#[doc(hidden)]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn transport_attempt_decide_with_coins_for_test(
    y_u: &[i8; CHALLENGE_RING_DIM],
    y_priv: &[i32],
    s_i8: &[i8],
    ring_dim: usize,
    s_priv_l2_sq_bound: u128,
    c_mod5: &[u8; CHALLENGE_RING_DIM],
    scale_k: u64,
    sigma: f64,
    h_priv: u128,
    l_box: u32,
    step_coins: &[u8; CHALLENGE_RING_DIM * 24],
) -> Result<(bool, [i8; CHALLENGE_RING_DIM], Vec<i32>), AkitaZkProverError> {
    let precomp = TransportWitnessPrecomp::new(s_i8, None, 0, ring_dim, s_priv_l2_sq_bound)?;
    akita_constant_time::run_secret(|| -> Result<_, AkitaZkProverError> {
        let mut z = vec![0i32; s_i8.len()];
        let out = transport_attempt_decide_with_coins_ct(
            y_u, y_priv, s_i8, &precomp, c_mod5, scale_k, sigma, h_priv, l_box, &mut z, step_coins,
        )?;
        Ok((out.accepted, *out.z_u, z))
    })
    .map_err(|err| AkitaZkProverError::SecretPool(err.to_string()))?
}

/// Test-support driver running `runs` independent single-attempt transport passes
/// on an explicit witness `s_i8` inside `run_secret` for witness-independence and
/// chi-square law tests in `akita-zk`.
#[cfg(feature = "transport-test-support")]
#[doc(hidden)]
pub fn transport_sample_attempts_for_witness(
    s_i8: &[i8],
    ring_dim: usize,
    s_priv_l2_sq_bound: u128,
    c_mod5: &[u8; CHALLENGE_RING_DIM],
    seed: [u8; 32],
    runs: usize,
) -> Result<(usize, Vec<[i8; CHALLENGE_RING_DIM]>), AkitaZkProverError> {
    let scale_k = akita_params::zk::transport_mod5_scale_k(s_priv_l2_sq_bound)?;
    let sigma = akita_params::zk::TRANSPORT_MOD5_SIGMA_U * (scale_k as f64);
    let precomp = TransportWitnessPrecomp::new(s_i8, None, 0, ring_dim, s_priv_l2_sq_bound)?;
    let sampler = super::SamplerPlan::for_sigma(sigma)?;
    akita_constant_time::run_secret(|| -> Result<_, AkitaZkProverError> {
        let mut rng = SecretRng::from_seed(&seed);
        let mut y = vec![0i32; s_i8.len()];
        let mut z = vec![0i32; s_i8.len()];
        let mut accepted = 0usize;
        let mut heads = Vec::with_capacity(runs);
        for _ in 0..runs {
            sampler.sample_into(&mut y, &mut rng)?;
            let y_u = sample_head_d09_ct(&mut rng);
            let out = transport_attempt_decide_ct(
                &y_u,
                &y,
                s_i8,
                &precomp,
                c_mod5,
                scale_k,
                sigma,
                u128::MAX,
                u32::MAX,
                &mut z,
                &mut rng,
            )?;
            if out.accepted {
                accepted += 1;
                heads.push(*out.z_u);
            }
        }
        Ok((accepted, heads))
    })
    .map_err(|err| AkitaZkProverError::SecretPool(err.to_string()))?
}

#[cfg(test)]
mod tests {
    use super::*;
    use akita_constant_time::run_secret;
    use akita_zk_common::sigma::sample_mod5_challenge_ct;

    fn u192_to_f64(v: U192) -> f64 {
        (v[2] as f64) * 2.0_f64.powi(-64)
            + (v[1] as f64) * 2.0_f64.powi(-128)
            + (v[0] as f64) * 2.0_f64.powi(-192)
    }

    #[test]
    fn d09_cdt_table_matches_high_precision_tail_and_tv_budget() {
        // Fix 7: verify strict monotonicity, exact Gaussian ratio against f64 reference,
        // and tail cutoff past 14 (< 2^-200).
        let sigma = 0.9_f64;
        let z0: f64 = 1.0
            + 2.0
                * (1..=30)
                    .map(|k| (-((k * k) as f64) / (2.0 * sigma * sigma)).exp())
                    .sum::<f64>();
        for k in 1..=14usize {
            let exact_tail: f64 = 2.0
                * (k..=30)
                    .map(|m| (-((m * m) as f64) / (2.0 * sigma * sigma)).exp())
                    .sum::<f64>()
                / z0;
            let table_val = u192_to_f64(D09_CDT_ROWS[k - 1]);
            let err = (table_val - exact_tail).abs();
            assert!(
                err <= 2.0_f64.powi(-51) * exact_tail.max(1e-16) + 1e-18,
                "CDT row {k} mismatch: table={table_val:e}, exact={exact_tail:e}, err={err:e}"
            );
            if k > 1 {
                // Strictly decreasing rows.
                assert_eq!(sub(D09_CDT_ROWS[k - 1], D09_CDT_ROWS[k - 2]).1, 1);
            }
        }
        // Tail past 14 is 2 * exp(-15^2 / 1.62) / z0 < 2^-200.
        let tail_15 = 2.0 * (-(15.0_f64 * 15.0) / (2.0 * sigma * sigma)).exp() / z0;
        assert!(tail_15 < 2.0_f64.powi(-200));

        // Exact Q192 check covering all 14 rows including k = 10..=14 (review F19):
        // x_k = k^2 / (2 * 0.9^2) = 50 * k^2 / 81 in Q64.192, evaluated via exp_neg_mantissa_shift_ct.
        let exact_x_q192 = |k: u64| -> U256 {
            let num = 50u128 * u128::from(k) * u128::from(k);
            let q3 = num / 81;
            let mut rem = num % 81;
            let mut limbs = [0u64; 4];
            limbs[3] = q3 as u64;
            for idx in (0..3).rev() {
                let wide = rem << 64;
                limbs[idx] = (wide / 81) as u64;
                rem = wide % 81;
            }
            limbs
        };
        let mut weights = [[0u64; 3]; 22];
        for (k, slot) in weights.iter_mut().enumerate().skip(1) {
            let (mant, shift) = exp_neg_mantissa_shift_ct(exact_x_q192(k as u64));
            // Shift into Q0.192 (k >= 1 implies w_k < 1).
            *slot = ct_shift_right_u192(mant, shift);
        }
        // Z_0.9 in Q2.190: 1 + 2 * sum_{k>=1} w_k.
        let mut z_q190 = ONE_Q2_190;
        for w in weights.iter().skip(1) {
            // 2 * w_k in Q2.190 = w_k >> 1.
            z_q190 = add_u192(z_q190, ct_shift_right_u192(*w, 1));
        }
        for k in 1..=14usize {
            // 2 * sum_{m >= k} w_m in Q2.190 = sum_{m >= k} (w_m >> 1).
            let mut tail_q190 = [0u64; 3];
            for w in weights.iter().skip(k) {
                tail_q190 = add_u192(tail_q190, ct_shift_right_u192(*w, 1));
            }
            // Compare D09_CDT_ROWS[k-1] * z_q190 against tail_q190 * 2^192 (both Q2.382).
            let lhs = mul::<3, 3, 6>(D09_CDT_ROWS[k - 1], z_q190);
            let rhs: [u64; 6] = [0, 0, 0, tail_q190[0], tail_q190[1], tail_q190[2]];
            let (diff, borrow) = sub(lhs, rhs);
            let abs_diff = if borrow != 0 { sub(rhs, lhs).0 } else { diff };
            // Relative tolerance <= 2^-180 on Z_0.9 (~2.256) allows at most ~16 ULPs in limb 3.
            assert_eq!(abs_diff[5], 0, "Q192 CDT row {k} high limb mismatch");
            assert_eq!(abs_diff[4], 0, "Q192 CDT row {k} limb 4 mismatch");
            assert!(
                abs_diff[3] <= 32,
                "Q192 CDT row {k} exceeded 32-ULP tolerance: diff_limb3={}",
                abs_diff[3]
            );
        }
    }

    #[test]
    fn toy_exact_enumeration_balance_and_ct_shift_match_reference() {
        // Verify constant-time barrel shift across edge shifts 0..=258.
        let sample: U192 = [
            0x1234_5678_9abc_def0,
            0xfedc_ba98_7654_3210,
            0x8000_0001_0002_0003,
        ];
        for s in [0u32, 1, 2, 63, 64, 65, 127, 128, 190, 191, 192, 255, 258] {
            let got = ct_shift_right_u192(sample, s);
            let expected = if s >= 192 {
                [0, 0, 0]
            } else {
                let mut tmp = sample;
                for _ in 0..s {
                    tmp = [
                        (tmp[0] >> 1) | (tmp[1] << 63),
                        (tmp[1] >> 1) | (tmp[2] << 63),
                        tmp[2] >> 1,
                    ];
                }
                tmp
            };
            assert_eq!(got, expected, "ct_shift_right_u192 mismatch at shift={s}");
        }

        // Exact toy 2D enumeration verifying Lemma C1.1(iii) balance for r = 1..=4:
        //   w(y1) * p_plus(y1) + w(y2) * p_minus(y2) == w(x) / M_r.
        let sigma_u = 4.5_f64;
        let k_toy = 5i128;
        let s_toy = 3i128;
        let sigma = sigma_u * (k_toy as f64);
        let b = k_toy * k_toy + s_toy * s_toy;
        let inv = ExactInvTwoSigmaSq::from_f64(sigma).unwrap();

        for r in 1u8..=4 {
            let m_inv = if r == 1 || r == 4 {
                TRANSPORT_M_INV_R14_Q192
            } else {
                TRANSPORT_M_INV_R23_Q192
            };
            let m_inv_f = u192_to_f64(m_inv);
            for xu_idx in -3..=3i128 {
                let x_u = 5 * xu_idx + i128::from(r);
                for x_s in (-40..=40i128).step_by(20) {
                    let y1_u = x_u - i128::from(r);
                    let y1_s = x_s - i128::from(r) * s_toy;
                    let y2_u = x_u + i128::from(5 - r);
                    let y2_s = x_s + i128::from(5 - r) * s_toy;
                    let a1 = k_toy * k_toy * y1_u + y1_s * s_toy;
                    let a2 = k_toy * k_toy * y2_u + y2_s * s_toy;

                    let (p1_y1, _) = transport_step_probs_q192_ct(a1, b, r, inv);
                    let (_, p2_y2) = transport_step_probs_q192_ct(a2, b, r, inv);
                    let w = |u: i128, s: i128| {
                        (-(u as f64).powi(2) / (2.0 * sigma_u * sigma_u)
                            - (s as f64).powi(2) / (2.0 * sigma * sigma))
                            .exp()
                    };
                    let lhs =
                        w(y1_u, y1_s) * u192_to_f64(p1_y1) + w(y2_u, y2_s) * u192_to_f64(p2_y2);
                    let rhs = w(x_u, x_s) * m_inv_f;
                    let rel = (lhs - rhs).abs() / rhs;
                    assert!(rel < 1e-13, "toy balance mismatch r={r}: rel={rel:e}");
                }
            }
        }
    }

    #[test]
    fn transport_law_chi_square_against_exact_coset_gaussian() {
        // Test marginal law of a single coordinate z_u[j] given c[j] = r on a small 128-coord witness
        // against exact D_{5Z + r, 4.5} using Pearson chi-square (df = 7, threshold p > 1e-4: chi2 < 30.0).
        let n_priv = 128usize;
        let s_i8: Vec<i8> = (0..n_priv).map(|i| ((i % 5) as i8) - 2).collect();
        let s_l2_sq: u128 = s_i8
            .iter()
            .map(|&v| (i64::from(v) * i64::from(v)) as u128)
            .sum();
        let scale_k = akita_params::zk::transport_mod5_scale_k(s_l2_sq).unwrap();
        let sigma = 4.5 * (scale_k as f64);
        let precomp = TransportWitnessPrecomp::new(&s_i8, None, 0, 128, s_l2_sq).unwrap();
        let sampler = crate::gaussian::SamplerPlan::for_sigma(sigma).unwrap();
        let c = sample_mod5_challenge_ct(&[0x77; 32]);
        let target_idx = c.iter().position(|&r| r == 2).unwrap();

        let trials = 4_000usize;
        // 8 bins for z_u[target_idx] = 5*m + 2: m <= -3, -2, -1, 0, 1, 2, >= 3 (7 bins, df = 6).
        let mut counts = [0usize; 7];
        let mut accepted_total = 0usize;
        run_secret(|| {
            let mut rng = SecretRng::from_seed(&[0x31; 32]);
            let mut y = vec![0i32; n_priv];
            let mut z = vec![0i32; n_priv];
            for _ in 0..trials {
                sampler.sample_into(&mut y, &mut rng).unwrap();
                let y_u = sample_head_d09_ct(&mut rng);
                let out = transport_attempt_decide_ct(
                    &y_u,
                    &y,
                    &s_i8,
                    &precomp,
                    &c,
                    scale_k,
                    sigma,
                    u128::MAX,
                    u32::MAX,
                    &mut z,
                    &mut rng,
                )
                .unwrap();
                if out.accepted {
                    accepted_total += 1;
                    let v = out.z_u[target_idx];
                    assert_eq!(v.rem_euclid(5), 2);
                    let m = (v - 2) / 5;
                    let bin = (m + 3).clamp(0, 6) as usize;
                    counts[bin] += 1;
                }
            }
        })
        .unwrap();

        // Exact reference probabilities on 5Z + 2 cut to [-22, 21].
        let mut probs = [0.0_f64; 7];
        let mut z_norm = 0.0_f64;
        for m in -4..=3i32 {
            let x = (5 * m + 2) as f64;
            let w = (-x * x / (2.0 * 4.5 * 4.5)).exp();
            z_norm += w;
            let bin = (m + 3).clamp(0, 6) as usize;
            probs[bin] += w;
        }
        let mut chi2 = 0.0_f64;
        for bin in 0..7 {
            let expected = (accepted_total as f64) * (probs[bin] / z_norm);
            let diff = (counts[bin] as f64) - expected;
            chi2 += diff * diff / expected;
        }
        assert!(
            chi2 < 28.0,
            "chi-square failed (df=6, p<1e-4 threshold 28.0): chi2={chi2:.2}, counts={counts:?}"
        );
    }

    #[test]
    fn attempt_statistics_and_witness_independence_zero_vs_maximal_shift() {
        // Check empirical acceptance rate over 10,000 runs lies within +/- 0.0029 of a_* = 0.990687
        // (equivalently mean attempts within +/- 0.003 of 1.0094) for BOTH extreme witnesses:
        // zero shift (||s||_2^2 = 0) and maximal shift (||s||_2^2 == S_priv).
        let n_priv = 128usize;
        let s_zero = vec![0i8; n_priv];
        let s_max = vec![8i8; n_priv];
        let s_priv_bound = (n_priv as u128) * 64;
        let scale_k = akita_params::zk::transport_mod5_scale_k(s_priv_bound).unwrap();
        let sigma = 4.5 * (scale_k as f64);
        let sampler = crate::gaussian::SamplerPlan::for_sigma(sigma).unwrap();
        let c = sample_mod5_challenge_ct(&[0x99; 32]);
        let runs = 10_000usize;

        let mut rates = [0.0_f64; 2];
        for (idx, witness) in [&s_zero, &s_max].iter().enumerate() {
            let precomp =
                TransportWitnessPrecomp::new(witness, None, 0, 128, s_priv_bound).unwrap();
            let accepted = run_secret(|| {
                let mut rng = SecretRng::from_seed(&[0x50 + idx as u8; 32]);
                let mut y = vec![0i32; n_priv];
                let mut z = vec![0i32; n_priv];
                let mut acc = 0usize;
                for _ in 0..runs {
                    sampler.sample_into(&mut y, &mut rng).unwrap();
                    let y_u = sample_head_d09_ct(&mut rng);
                    let out = transport_attempt_decide_ct(
                        &y_u,
                        &y,
                        witness,
                        &precomp,
                        &c,
                        scale_k,
                        sigma,
                        u128::MAX,
                        u32::MAX,
                        &mut z,
                        &mut rng,
                    )
                    .unwrap();
                    if out.accepted {
                        acc += 1;
                    }
                }
                acc
            })
            .unwrap();
            let rate = (accepted as f64) / (runs as f64);
            let mean_att = 1.0 / rate;
            assert!(
                (mean_att - 1.0094).abs() <= 0.0029,
                "witness idx={idx}: mean_att={mean_att:.5} outside 1.0094 +/- 0.0029 (rate={rate:.5})"
            );
            rates[idx] = rate;
        }
        // Witness independence: two extreme witnesses agree within 4 standard errors (~0.0055).
        assert!(
            (rates[0] - rates[1]).abs() < 0.006,
            "witness dependence detected: zero_rate={:.5}, max_rate={:.5}",
            rates[0],
            rates[1]
        );

        // Fix 1 check: witness exceeding S_priv is rejected before any attempt.
        assert!(TransportWitnessPrecomp::new(&s_max, None, 0, 128, s_priv_bound - 1).is_err());
    }

    /// Seeded transport-mode digest gate (review F22). Prints one `F22DIGEST`
    /// line per case. The lines must be byte-identical between two source
    /// trees that claim the same outputs for the same coins, and across
    /// `RAYON_NUM_THREADS` = 16, 1 and 4 (one process each; run with
    /// `--nocapture`). Covers pad-only and residual-plus-pad layouts, the
    /// parallel (at least 32 rings) and serial paths, digits -128 and 127, the
    /// accept bit under open and tight norm and box limits, the whole response
    /// (also on rejected attempts) and the coin position after each attempt.
    #[test]
    fn f22_seeded_transport_digest_pad_and_residual() {
        fn fnv(acc: &mut u64, bytes: &[u8]) {
            for &b in bytes {
                *acc ^= u64::from(b);
                *acc = acc.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        // (name, residual ring dimension, residual rings, pad ring dimension, pad rings)
        let cases = [
            ("pad256x48", None, 0usize, 256usize, 48usize),
            ("res128x40+pad256x40", Some(128usize), 40, 256, 40),
            ("res64x33+pad128x64", Some(64), 33, 128, 64),
            ("pad64x8", None, 0, 64, 8),
        ];
        for (case_idx, &(name, d_res, res_rings, d_pad, pad_rings)) in cases.iter().enumerate() {
            let pad_offset = d_res.map_or(0, |d| d * res_rings);
            let n = pad_offset + d_pad * pad_rings;
            let mut state = 0x9e37_79b9_7f4a_7c15_u64 ^ (case_idx as u64);
            let mut s_i8 = vec![0i8; n];
            for (i, slot) in s_i8.iter_mut().enumerate() {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let r = ((state >> 33) & 15) as i8;
                *slot = if i.is_multiple_of(97) {
                    -128
                } else if i.is_multiple_of(89) {
                    127
                } else {
                    r - 8
                };
            }
            let s_l2_sq: u128 = s_i8
                .iter()
                .map(|&v| (i64::from(v) * i64::from(v)) as u128)
                .sum();
            let scale_k = akita_params::zk::transport_mod5_scale_k(s_l2_sq).unwrap();
            let sigma = 4.5 * (scale_k as f64);
            let precomp =
                TransportWitnessPrecomp::new(&s_i8, d_res, pad_offset, d_pad, s_l2_sq).unwrap();
            let sampler = crate::gaussian::SamplerPlan::for_sigma(sigma).unwrap();
            let c = sample_mod5_challenge_ct(&[0x60 + case_idx as u8; 32]);
            // Tight limits near the typical response, so the norm and box bits take both values.
            let h_mid = ((n as f64) * sigma * sigma) as u128;
            let l_mid = (4.0 * sigma) as u32;

            let mut head = 0xcbf2_9ce4_8422_2325_u64;
            for &g in precomp.gram_row.iter() {
                fnv(&mut head, &g.to_le_bytes());
            }
            fnv(&mut head, &precomp.norm_s_sq.to_le_bytes());

            let attempts = 8usize;
            let (accepted, digest) = run_secret(|| {
                let mut rng = SecretRng::from_seed(&[0xa0 + case_idx as u8; 32]);
                let mut y = vec![0i32; n];
                let mut z = vec![0i32; n];
                let mut accepted = 0usize;
                let mut digest = head;
                for attempt in 0..attempts {
                    sampler.sample_into(&mut y, &mut rng).unwrap();
                    let y_u = sample_head_d09_ct(&mut rng);
                    let (h_priv, l_box) = if attempt.is_multiple_of(2) {
                        (u128::MAX, u32::MAX)
                    } else {
                        (h_mid, l_mid)
                    };
                    let out = transport_attempt_decide_ct(
                        &y_u, &y, &s_i8, &precomp, &c, scale_k, sigma, h_priv, l_box, &mut z,
                        &mut rng,
                    )
                    .unwrap();
                    accepted += usize::from(out.accepted);
                    fnv(&mut digest, &[u8::from(out.accepted)]);
                    for &v in out.z_u.iter() {
                        fnv(&mut digest, &v.to_le_bytes());
                    }
                    for &v in &z {
                        fnv(&mut digest, &v.to_le_bytes());
                    }
                    fnv(&mut digest, &rng.next_u64().to_le_bytes());
                }
                (accepted, digest)
            })
            .unwrap();
            println!(
                "F22DIGEST case={name} n={n} attempts={attempts} accepted={accepted} digest={digest:016x}"
            );
        }
    }

    #[test]
    fn direct_gram_correlate_and_fused_materialize_match_naive_across_segments() {
        fn naive_shift_x(v: &[i8], k: usize, ring_dim: usize) -> Vec<i32> {
            let stride = ring_dim / CHALLENGE_RING_DIM;
            let shift = k * stride;
            let mut out = vec![0i32; v.len()];
            for (src, dst) in v.chunks_exact(ring_dim).zip(out.chunks_exact_mut(ring_dim)) {
                for (j, &value) in src.iter().enumerate() {
                    let idx = j + shift;
                    if idx < ring_dim {
                        dst[idx] = i32::from(value);
                    } else {
                        dst[idx - ring_dim] = -i32::from(value);
                    }
                }
            }
            out
        }

        // Exercise both serial and parallel (>= 32 rings inside run_secret) paths,
        // two segments (residual d=128 + pad d=256), and i8::MIN (-128) edge digits.
        let d_res = 128usize;
        let d_pad = 256usize;
        let res_len = 40 * d_res;
        let pad_len = 40 * d_pad;
        let total_len = res_len + pad_len;
        let palette: [i8; 7] = [-128, -8, -1, 0, 1, 7, 127];
        let s_i8: Vec<i8> = (0..total_len).map(|i| palette[(i * 13 + 5) % 7]).collect();
        let y_priv: Vec<i32> = (0..total_len)
            .map(|i| ((i as i32).wrapping_mul(1103515245) >> 12) - 200_000)
            .collect();
        let deltas: [i8; CHALLENGE_RING_DIM] = core::array::from_fn(|k| ((k % 9) as i8) - 4);
        let s_bound = (total_len as u128) * 128 * 128;

        let serial_precomp =
            TransportWitnessPrecomp::new(&s_i8, Some(d_res), res_len, d_pad, s_bound).unwrap();
        let serial_corr = serial_precomp.correlate_y(&y_priv, &s_i8);
        let mut serial_z = vec![0i32; total_len];
        let s_res_st = materialize_z_and_stats_segment(
            &y_priv[..res_len],
            &s_i8[..res_len],
            &deltas,
            d_res,
            &mut serial_z[..res_len],
        );
        let s_pad_st = materialize_z_and_stats_segment(
            &y_priv[res_len..],
            &s_i8[res_len..],
            &deltas,
            d_pad,
            &mut serial_z[res_len..],
        );
        let serial_norm = s_res_st[0] + s_pad_st[0];
        let serial_max = ct_max_u32(s_res_st[1] as u32, s_pad_st[1] as u32);

        let (par_gram, par_norm_s, par_corr, par_z, par_norm, par_max) = run_secret(|| {
            let p =
                TransportWitnessPrecomp::new(&s_i8, Some(d_res), res_len, d_pad, s_bound).unwrap();
            let c = p.correlate_y(&y_priv, &s_i8);
            let mut z = vec![0i32; total_len];
            let r = materialize_z_and_stats_segment(
                &y_priv[..res_len],
                &s_i8[..res_len],
                &deltas,
                d_res,
                &mut z[..res_len],
            );
            let q = materialize_z_and_stats_segment(
                &y_priv[res_len..],
                &s_i8[res_len..],
                &deltas,
                d_pad,
                &mut z[res_len..],
            );
            (
                *p.gram_row,
                p.norm_s_sq,
                *c,
                z,
                r[0] + q[0],
                ct_max_u32(r[1] as u32, q[1] as u32),
            )
        })
        .unwrap();

        assert_eq!(par_gram, *serial_precomp.gram_row);
        assert_eq!(par_norm_s, serial_precomp.norm_s_sq);
        assert_eq!(par_corr, *serial_corr);
        assert_eq!(par_z, serial_z);
        assert_eq!(par_norm, serial_norm);
        assert_eq!(par_max, serial_max);

        for k in 0..CHALLENGE_RING_DIM {
            let xs_res = naive_shift_x(&s_i8[..res_len], k, d_res);
            let xs_pad = naive_shift_x(&s_i8[res_len..], k, d_pad);
            let mut g_exp = 0i64;
            let mut c_exp = 0i128;
            for (i, (&sv, &yv)) in s_i8[..res_len].iter().zip(&y_priv[..res_len]).enumerate() {
                g_exp += i64::from(sv) * i64::from(xs_res[i]);
                c_exp += i128::from(yv) * i128::from(xs_res[i]);
            }
            for (i, (&sv, &yv)) in s_i8[res_len..].iter().zip(&y_priv[res_len..]).enumerate() {
                g_exp += i64::from(sv) * i64::from(xs_pad[i]);
                c_exp += i128::from(yv) * i128::from(xs_pad[i]);
            }
            assert_eq!(par_gram[k], g_exp, "gram mismatch at k={k}");
            assert_eq!(par_corr[k], c_exp, "corr mismatch at k={k}");
        }

        let mut z_exp = y_priv.clone();
        let positions = core::array::from_fn::<_, CHALLENGE_RING_DIM, _>(|pos| pos as u8);
        crate::sigma::ring::mul_challenge_into::<false>(
            &positions,
            &deltas,
            d_res,
            &s_i8[..res_len],
            &mut z_exp[..res_len],
        );
        crate::sigma::ring::mul_challenge_into::<false>(
            &positions,
            &deltas,
            d_pad,
            &s_i8[res_len..],
            &mut z_exp[res_len..],
        );
        assert_eq!(par_z, z_exp);
        let exp_norm: u128 = z_exp
            .iter()
            .map(|&v| (i64::from(v) * i64::from(v)) as u128)
            .sum();
        let exp_max: u32 = z_exp.iter().map(|&v| v.unsigned_abs()).max().unwrap_or(0);
        assert_eq!(par_norm, exp_norm);
        assert_eq!(par_max, exp_max);
    }
}
