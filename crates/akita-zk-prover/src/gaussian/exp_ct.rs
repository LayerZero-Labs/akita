use super::exp_tables::{EXP_COARSE_Q256, EXP_FINE_Q256, REDUCTION_Q256, TAYLOR_Q256};
use super::fixed::{mul, select, sub, U192, U256};

// floor(256 * ln(2) * 2^256) = 2 * REDUCTION_Q256[0] up to one ulp.
const fn cutoff() -> [u64; 5] {
    let mut out = [0; 5];
    let mut carry = 0;
    let mut i = 0;
    while i < 5 {
        let word = REDUCTION_Q256[0][i];
        out[i] = (word << 1) | carry;
        carry = word >> 63;
        i += 1;
    }
    out
}

#[inline(always)]
fn mul_q256(a: U256, b: U256) -> U256 {
    let p = mul::<4, 4, 8>(a, b);
    [p[4], p[5], p[6], p[7]]
}

#[inline(always)]
fn select_exp(idx: u64, table: &[[u64; 4]; 16]) -> U256 {
    let mut factor = [0; 4];
    for (i, &entry) in table.iter().enumerate() {
        // Keep the selection opaque to the optimizer so the public scan
        // cannot become a load indexed by the secret grid digit.
        let hit = core::hint::black_box(sub([idx ^ i as u64], [1]).1);
        factor = select(hit, entry, factor);
    }
    factor
}

/// Approximate exp(-x) for unsigned Q64.192 input. The result is
/// mantissa * 2^(-192 - shift). At x = 0 the mantissa saturates by one ulp.
/// Above 256 ln(2), the absolute cutoff error is at most 2^-256.
///
/// Each range-reduction step loses less than 2^-256. The remaining argument
/// is bounded by ln(2)/256 plus 16 Q256 ulps. The degree-17 Taylor
/// remainder is below 2^-200 there. The two table factors and Horner
/// rounding contribute fewer than 2^6 Q256 ulps. Including reduction
/// and truncation to Q192, the relative error below the cutoff is less
/// than 2^-190.
#[must_use]
pub(crate) fn exp_neg_mantissa_shift_ct(x_q192: U256) -> (U192, u32) {
    let [x0, x1, x2, x3] = x_q192;
    let x = [0, x0, x1, x2, x3];
    let overflow = 1 ^ sub(x, cutoff()).1;
    let mut rem = select(overflow, [0; 5], x);
    let mut grid = 0;
    for &step in &REDUCTION_Q256 {
        let (diff, borrow) = sub(rem, step);
        rem = select(1 ^ borrow, diff, rem);
        grid = (grid << 1) | (1 ^ borrow);
    }
    let r = [rem[0], rem[1], rem[2], rem[3]];
    let coarse = select_exp((grid >> 4) & 15, &EXP_COARSE_Q256);
    let fine = select_exp(grid & 15, &EXP_FINE_Q256);
    let factor = mul_q256(coarse, fine);

    // Alternating Taylor coefficients decrease in magnitude. Horner's
    // recurrence c_j - r*acc stays nonnegative. The two unit coefficients
    // use a complement, which contributes one extra ulp each.
    let mut acc = TAYLOR_Q256[0];
    for &coeff in &TAYLOR_Q256[1..] {
        acc = sub(coeff, mul_q256(r, acc)).0;
    }
    acc = mul_q256(r, acc).map(|w| !w);
    acc = mul_q256(r, acc).map(|w| !w);
    let scaled = mul_q256(acc, factor);
    let mant = [scaled[1], scaled[2], scaled[3]];
    let shift = (grid >> 8) as u32;
    (
        select(overflow, [0; 3], mant),
        shift + (256 - shift) * overflow as u32,
    )
}

/// Evaluate exp(-x) for public test inputs in Q64.64.
#[cfg(test)]
#[must_use]
pub(crate) fn exp_neg_ct_to_f64(x_q64: u128) -> f64 {
    let (mantissa, shift) = exp_neg_mantissa_shift_ct([0, 0, x_q64 as u64, (x_q64 >> 64) as u64]);
    (mantissa[2] as f64) * 2.0_f64.powi(-(64 + shift as i32))
}

/// Four words for the shift coin and three words for the mantissa coin.
#[cfg(test)]
pub(super) const BER_EXP_COIN_BYTES: usize = 56;

#[inline(always)]
fn shift_right_ct(mut value: u64, shift: u64) -> u64 {
    for bit in 0..6 {
        let mask = 0u64.wrapping_sub((shift >> bit) & 1);
        value ^= (value ^ (value >> (1 << bit))) & mask;
    }
    value
}

#[inline]
#[cfg(test)]
pub(super) fn ber_exp_ct(x_q192: U256, coins: &[u8; BER_EXP_COIN_BYTES]) -> u64 {
    let (mant, shift) = exp_neg_mantissa_shift_ct(x_q192);
    let (shift_bytes, mantissa_bytes) = coins.split_at(32);
    let shift_words = shift_bytes.as_chunks::<8>().0;
    let mantissa_words = mantissa_bytes.as_chunks::<8>().0;
    let whole = u64::from(shift >> 6);
    let partial_mask = (!shift_right_ct(u64::MAX, u64::from(shift & 63))).reverse_bits();
    let mut low_bits = 0;
    for (i, word) in shift_words.iter().enumerate() {
        let i = i as u64;
        let full = i.wrapping_sub(whole) >> 63;
        let partial = sub([i ^ whole], [1]).1;
        let mask = 0u64.wrapping_sub(full) | (0u64.wrapping_sub(partial) & partial_mask);
        low_bits |= u64::from_le_bytes(*word) & mask;
    }
    let w_mant = core::array::from_fn(|i| u64::from_le_bytes(mantissa_words[i]));
    let pow2_ok = sub([low_bits], [1]).1;
    let mant_ok = sub(w_mant, mant).1;
    let zero = sub(x_q192, [1, 0, 0, 0]).1;
    (pow2_ok & mant_ok) | zero
}

/// Q64 approximation to exp(-x) with absolute error below 14 ulps (less than 2^-60).
///
/// Reduce with the Q64 floor of ln(2), leaving r in [0, ln(2)). The
/// discarded input bits and s copies of the rounded logarithm contribute
/// at most (1+s)/2^s <= 1 ulp to the scaled result. Round r/8 to nearest,
/// contributing at most 4 ulps after exponentiation. On [0, 0.087], the
/// degree-12 Taylor remainder is below 0.00005 ulp. Coefficient and product
/// rounding contribute at most 1/(1-0.087) ulps to the Horner tail.
/// Two more multiplications propagate that error by at most 0.087^2
/// and add at most 0.5*(1+0.087) ulps, for less than 0.56 ulp in
/// 1-exp(-r/8), including the Taylor remainder.
/// Three applications of q -> 2q-q^2 amplify that error by at most eight
/// and add at most 0.5*(4+2+1) ulps. Saturation at one and the final right
/// shift together cost at most one ulp. At the 64 ln(2) cutoff the absolute
/// error is below two ulps.
pub(super) fn exp_neg_q64(x_q192: U256) -> u64 {
    const LN_2: u128 = 12_786_308_645_202_655_659;
    // Nearest integers to 2^64/j!, ordered from j=12 down to j=2.
    const TAYLOR: [u64; 11] = [
        0x0000_0008_f76c_77fc,
        0x0000_006b_9915_9fd5,
        0x0000_049f_93ed_de28,
        0x0000_2e3b_c74a_ad8e,
        0x0001_a01a_01a0_1a02,
        0x000d_00d0_0d00_d00d,
        0x005b_05b0_5b05_b05b,
        0x0222_2222_2222_2222,
        0x0aaa_aaaa_aaaa_aaab,
        0x2aaa_aaaa_aaaa_aaab,
        0x8000_0000_0000_0000,
    ];
    let x = [x_q192[2], x_q192[3]];
    let cutoff = LN_2 << 6;
    let live = sub(x, [cutoff as u64, (cutoff >> 64) as u64]).1;
    let mut rem = select(live, x, [0; 2]);
    let mut shift = 0;
    for bit in (0..6).rev() {
        let step = LN_2 << bit;
        let (next, borrow) = sub(rem, [step as u64, (step >> 64) as u64]);
        let take = 1 ^ borrow;
        rem = select(take, next, rem);
        shift = (shift << 1) | take;
    }

    let mul = |a, b| ((u128::from(a) * u128::from(b) + (1 << 63)) >> 64) as u64;
    let r = rem[0].wrapping_add(4) >> 3;
    let series = TAYLOR[1..].iter().fold(TAYLOR[0], |acc, &coefficient| {
        coefficient.wrapping_sub(mul(r, acc))
    });
    let mut q = r.wrapping_sub(mul(r, mul(r, series)));
    for _ in 0..3 {
        q = (q << 1).wrapping_sub(mul(q, q));
    }
    let exp = q.wrapping_neg() | 0u64.wrapping_sub(sub([q], [1]).1);
    shift_right_ct(exp, shift) & 0u64.wrapping_sub(live)
}

/// Fast decision and ambiguity bit for a shared high word of the uniform coin.
#[inline]
pub(super) fn ber_exp_fast(x_q192: U256, coin_hi: u64) -> (u64, u64) {
    let approx = exp_neg_q64(x_q192);
    let (difference, accept) = sub([coin_hi], [approx]);
    let [distance] = select(accept, [difference[0].wrapping_neg()], difference);
    let ambiguous = sub([distance], [17]).1;
    (accept, ambiguous)
}

/// Equivalent to the reference Bernoulli on one uniform 448-bit integer.
/// Its threshold is the reference mantissa shifted left by 256 - shift.
pub(super) fn ber_exp_packed(x_q192: U256, coin_hi: u64, coin_lo: [u64; 6]) -> u64 {
    let (mant, shift) = exp_neg_mantissa_shift_ct(x_q192);
    let shift = u64::from(256 - shift);
    let whole = shift >> 6;
    let partial = shift & 63;
    let carry_mask = 0u64.wrapping_sub(1 ^ sub([partial], [1]).1);
    let mut threshold = [0; 7];
    for (j, word) in mant.into_iter().enumerate() {
        let lo = shift_right_ct(word.reverse_bits(), partial).reverse_bits();
        let hi = shift_right_ct(word, (64 - partial) & 63) & carry_mask;
        for (i, dst) in threshold.iter_mut().enumerate() {
            let rel = (i as u64).wrapping_sub(j as u64);
            let lo_lane = core::hint::black_box(sub([rel ^ whole], [1]).1);
            let hi_lane = core::hint::black_box(sub([rel ^ (whole + 1)], [1]).1);
            *dst |= lo & 0u64.wrapping_sub(lo_lane);
            *dst |= hi & 0u64.wrapping_sub(hi_lane);
        }
    }
    let [a, b, c, d, e, f] = coin_lo;
    let accept = sub([a, b, c, d, e, f, coin_hi], threshold).1;
    accept | sub(x_q192, [1, 0, 0, 0]).1
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand_chacha::ChaCha20Rng;
    use rand_core::{RngCore, SeedableRng};

    #[test]
    fn fast_tier_matches_reference_outside_the_band() {
        let mut rng = ChaCha20Rng::from_seed([0xb7; 32]);
        for _ in 0..1_000_000 {
            let x = [
                rng.next_u64(),
                rng.next_u64(),
                rng.next_u64(),
                rng.next_u64() % 64,
            ];
            let hi = rng.next_u64();
            let (mant, shift) = exp_neg_mantissa_shift_ct(x);
            let threshold_hi = mant[2].checked_shr(shift).unwrap_or(0);
            let approx = exp_neg_q64(x);
            assert!(approx.abs_diff(threshold_hi) <= 15);
            let (fast, band) = ber_exp_fast(x, hi);
            assert_eq!(band, u64::from(hi.abs_diff(approx) <= 16));
            if band == 0 {
                assert_ne!(hi, threshold_hi);
                assert_eq!(fast, u64::from(hi < threshold_hi));
            }
        }
    }

    #[test]
    fn packed_coin_matches_reference_at_ambiguity_and_shift_boundaries() {
        let mut rng = ChaCha20Rng::from_seed([0x99; 32]);
        let ln_2_q64 = 12_786_308_645_202_655_659u128;
        for s in 0..=256 {
            for offset in -3..=3 {
                let x = (s * ln_2_q64).saturating_add_signed(offset);
                let x = [0, 0, x as u64, (x >> 64) as u64];
                let approx = exp_neg_q64(x);
                let (mantissa, shift) = exp_neg_mantissa_shift_ct(x);
                for delta in -18..=18 {
                    let hi = approx.saturating_add_signed(delta);
                    let (fast, band) = ber_exp_fast(x, hi);
                    let lo: [u64; 6] = core::array::from_fn(|_| rng.next_u64());
                    let [a, b, c, d, e, f] = lo;
                    // The reference reads the first `shift` coin bits as a
                    // zero prefix, and the following 192 as the mantissa coin.
                    let packed = [a, b, c, d, e, f, hi];
                    let bit = |index: usize| (packed[6 - index / 64] >> (63 - index % 64)) & 1;
                    let mut reference_coins = [0u8; BER_EXP_COIN_BYTES];
                    for i in 0..shift as usize {
                        reference_coins[i / 8] |= (bit(i) as u8) << (i % 8);
                    }
                    for i in 0..192 {
                        let destination = 191 - i;
                        reference_coins[32 + destination / 8] |=
                            (bit(shift as usize + i) as u8) << (destination % 8);
                    }
                    let reference = ber_exp_ct(x, &reference_coins);
                    assert_eq!(ber_exp_packed(x, hi, lo), reference);
                    assert!(approx.abs_diff(mantissa[2].checked_shr(shift).unwrap_or(0)) <= 15);
                    if band == 0 {
                        assert_eq!(fast, reference);
                    }
                }
            }
        }
    }

    #[test]
    fn bernoulli_shift_coin_checks_each_limb_boundary() {
        for shift in [0, 1, 63, 64, 65, 127, 128, 129, 191, 192, 193, 255, 256] {
            let x = (f64::from(shift) + 0.25) * core::f64::consts::LN_2;
            let raw = (x * (1u128 << 64) as f64) as u128;
            let x_q192 = [0, 0, raw as u64, (raw >> 64) as u64];
            assert_eq!(exp_neg_mantissa_shift_ct(x_q192).1, shift);
            let mut coins = [0u8; BER_EXP_COIN_BYTES];
            assert_eq!(ber_exp_ct(x_q192, &coins), u64::from(shift < 256));
            for bit in 0..256 {
                coins[bit / 8] = 1 << (bit % 8);
                assert_eq!(ber_exp_ct(x_q192, &coins), u64::from(bit >= shift as usize));
                coins[bit / 8] = 0;
            }
        }
    }
}
