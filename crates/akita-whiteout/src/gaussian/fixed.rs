use super::WhiteoutProverError;

pub(super) type U192 = [u64; 3];
pub(super) type U256 = [u64; 4];

#[inline(always)]
pub(super) fn sub<const N: usize>(a: [u64; N], b: [u64; N]) -> ([u64; N], u64) {
    let mut out = [0; N];
    let mut borrow = 0;
    for i in 0..N {
        let (word, b1) = a[i].overflowing_sub(b[i]);
        let (word, b2) = word.overflowing_sub(borrow);
        out[i] = word;
        borrow = u64::from(b1 | b2);
    }
    (out, borrow)
}

#[inline(always)]
pub(super) fn add(a: U256, b: U256) -> U256 {
    let mut out = [0; 4];
    let mut carry = 0;
    for i in 0..4 {
        let sum = u128::from(a[i]) + u128::from(b[i]) + carry;
        out[i] = sum as u64;
        carry = sum >> 64;
    }
    out
}

#[inline(always)]
pub(super) fn select<const N: usize>(bit: u64, yes: [u64; N], no: [u64; N]) -> [u64; N] {
    let mask = 0u64.wrapping_sub(bit);
    core::array::from_fn(|i| no[i] ^ ((no[i] ^ yes[i]) & mask))
}

#[inline(always)]
pub(super) fn mul<const A: usize, const B: usize, const OUT: usize>(
    a: [u64; A],
    b: [u64; B],
) -> [u64; OUT] {
    let mut out = [0; OUT];
    for (i, a) in a.into_iter().enumerate() {
        let mut carry = 0;
        for (j, b) in b.into_iter().enumerate() {
            let word = u128::from(a) * u128::from(b) + u128::from(out[i + j]) + carry;
            out[i + j] = word as u64;
            carry = word >> 64;
        }
        out[i + B] = carry as u64;
    }
    out
}

#[inline(always)]
pub(super) const fn ct_le_u32(a: u32, b: u32) -> u32 {
    1 ^ ((((b as i64) - (a as i64)) >> 63) as u32 & 1)
}

#[inline(always)]
pub(super) fn ct_max_u32(a: u32, b: u32) -> u32 {
    let mask = 0u32.wrapping_sub(ct_le_u32(a, b));
    a ^ ((a ^ b) & mask)
}

#[derive(Clone, Copy)]
pub(super) struct Dyadic {
    pub mant: u64,
    pub exp: i32,
}

impl Dyadic {
    // This decoder and all divisions below operate on public parameters.
    pub(super) fn positive(val: f64) -> Result<Self, WhiteoutProverError> {
        let bits = val.to_bits();
        let exponent = (bits >> 52) as i32;
        if !(1..2047).contains(&exponent) {
            return Err(WhiteoutProverError::InvalidParameters(
                "expected a positive normal binary64 parameter".into(),
            ));
        }
        Ok(Self {
            mant: (1 << 52) | (bits & ((1 << 52) - 1)),
            exp: exponent - 1075,
        })
    }

    // Sampler widths lie in [1.55, 6.2) after removing the coset scale.
    pub(super) fn cmp_hundredths(self, num: u64) -> core::cmp::Ordering {
        (u128::from(self.mant) * 100).cmp(&(u128::from(num) << (-self.exp as u32)))
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ExactInvTwoSigmaSq {
    pub mant: U256,
    // Signed so the decoder also handles normal binary64 widths below 2^-128.
    pub shift: i32,
}

impl ExactInvTwoSigmaSq {
    pub(super) fn from_f64(sigma: f64) -> Result<Self, WhiteoutProverError> {
        let sigma = Dyadic::positive(sigma)?;
        let square = u128::from(sigma.mant).pow(2);
        let bits = u128::BITS - square.leading_zeros();
        let numerator_bit = bits - u32::from(square.is_power_of_two());
        let mant = divide_pow2(1, square, numerator_bit + 255).expect("normalized reciprocal");
        Ok(Self {
            mant,
            shift: numerator_bit as i32 + 256 + 2 * sigma.exp,
        })
    }

    // The sampler removes 2^m from sigma, then puts the result in Q0.256.
    pub(super) fn base_q256(self, m: u32) -> U256 {
        shift_right(self.mant, (self.shift - 256 - 2 * m as i32) as u32)
    }

    // floor(a / (2 sigma^2) * 2^192), saturating at 256 (beyond the exp cutoff).
    pub(super) fn scale_q192(self, a: u128) -> U256 {
        const CAP: U256 = [0, 0, 0, 256];
        let product = mul::<2, 4, 6>([a as u64, (a >> 64) as u64], self.mant);
        // For self.shift < 192 any nonzero product is at least 2^255.
        // Only a one-limb left shift is relevant before the cap is reached.
        let scaled = if self.shift >= 192 {
            shift_right(product, (self.shift - 192) as u32)
        } else {
            let nonzero = 1 ^ sub([a as u64, (a >> 64) as u64], [1, 0]).1;
            let left = (192 - self.shift) as u32;
            if left >= 9 {
                return select(nonzero, CAP, [0; 4]);
            }
            let high = 1 ^ sub([product[4], product[5]], [1, 0]).1;
            let out = core::array::from_fn(|i| {
                (product[i] << left)
                    | if i == 0 {
                        0
                    } else {
                        product[i - 1] >> (64 - left)
                    }
            });
            select(high, [0, 0, 0, 256, 0, 0], out)
        };
        let lo = [scaled[0], scaled[1], scaled[2], scaled[3]];
        let over = 1 ^ sub([scaled[3], scaled[4], scaled[5]], [256, 0, 0]).1;
        select(over, CAP, lo)
    }
}

// The shift depends only on public parameters.
fn shift_right<const N: usize>(words: [u64; N], shift: u32) -> [u64; N] {
    let word_shift = (shift / 64) as usize;
    let bits = shift % 64;
    core::array::from_fn(|i| {
        let low = words.get(i + word_shift).copied().unwrap_or(0) >> bits;
        if bits == 0 {
            low
        } else {
            low | (words.get(i + word_shift + 1).copied().unwrap_or(0) << (64 - bits))
        }
    })
}

// floor(numerator * 2^shift / denominator). Denominators here have at most
// 107 bits, so doubling the remainder fits in a u128.
pub(super) fn divide_pow2(numerator: u128, denominator: u128, shift: u32) -> Option<U256> {
    let quotient = numerator / denominator;
    let mut remainder = numerator % denominator;
    let mut out = [quotient as u64, (quotient >> 64) as u64, 0, 0];
    for _ in 0..shift {
        if out[3] >> 63 != 0 {
            return None;
        }
        remainder <<= 1;
        let bit = u64::from(remainder >= denominator);
        remainder -= u128::from(bit) * denominator;
        out = core::array::from_fn(|i| (out[i] << 1) | if i == 0 { bit } else { out[i - 1] >> 63 });
    }
    Some(out)
}

pub(super) fn ln_m_q192(alpha: f64, tau: f64) -> Result<U256, WhiteoutProverError> {
    let alpha_d = Dyadic::positive(alpha)?;
    let tau_d = Dyadic::positive(tau)?;
    let shift = 192 + tau_d.exp - alpha_d.exp;
    let ratio = if shift >= 0 {
        divide_pow2(
            u128::from(tau_d.mant),
            u128::from(alpha_d.mant),
            shift as u32,
        )
    } else {
        Some([0; 4])
    };
    let inv = ExactInvTwoSigmaSq::from_f64(alpha)?;
    // Use the exact rational here, including the low bits of the reciprocal.
    let inv_shift = 191 - 2 * alpha_d.exp;
    let inverse = if inv.shift <= 192 {
        None
    } else if inv_shift >= 0 {
        divide_pow2(1, u128::from(alpha_d.mant).pow(2), inv_shift as u32)
    } else {
        Some([0; 4])
    };
    if let (Some(ratio), Some(inverse)) = (ratio, inverse) {
        if ratio[3] < 64 && inverse[3] < 64 {
            let sum = add(ratio, inverse);
            if sum[3] < 64 {
                return Ok(sum);
            }
        }
    }
    Err(WhiteoutProverError::InvalidParameters(
        "Rej1 ln(M) must be below 64".into(),
    ))
}
