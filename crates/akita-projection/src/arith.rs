//! Exact unsigned 256-bit arithmetic helpers for certificate verification.
//!
//! All operations are `no_std`, deterministic, and overflow-checked so
//! [`crate::ProjectionPlan::select`] verifies every exact-rational lift and
//! comparison-chain inequality without floating-point rounding.

use core::cmp::Ordering;

/// Unsigned 256-bit integer represented as `(hi, lo)` in base `2^128`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct U256 {
    pub(crate) hi: u128,
    pub(crate) lo: u128,
}

impl U256 {
    /// Embed a `u128`.
    #[inline]
    pub(crate) const fn from_u128(lo: u128) -> Self {
        Self { hi: 0, lo }
    }

    /// Exact `128 × 128 -> 256`-bit product.
    #[inline]
    pub(crate) const fn mul_u128(a: u128, b: u128) -> Self {
        let a_lo = a as u64 as u128;
        let a_hi = a >> 64;
        let b_lo = b as u64 as u128;
        let b_hi = b >> 64;

        let p0 = a_lo * b_lo;
        let p1 = a_lo * b_hi;
        let p2 = a_hi * b_lo;
        let p3 = a_hi * b_hi;

        let mid = (p0 >> 64) + (p1 as u64 as u128) + (p2 as u64 as u128);
        let lo = (p0 as u64 as u128) | (mid << 64);
        let hi = p3 + (p1 >> 64) + (p2 >> 64) + (mid >> 64);
        Self { hi, lo }
    }

    /// Shift left by `bits` (`0..=127`), returning `None` on overflow past 256 bits.
    #[inline]
    pub(crate) const fn checked_shl_u128(a: u128, bits: u32) -> Option<Self> {
        if bits == 0 {
            return Some(Self { hi: 0, lo: a });
        }
        if bits < 128 {
            return Some(Self {
                hi: a >> (128 - bits),
                lo: a << bits,
            });
        }
        if bits < 256 {
            return Some(Self {
                hi: a << (bits - 128),
                lo: 0,
            });
        }
        None
    }

    /// Compare two `U256` values.
    #[inline]
    pub(crate) const fn cmp_const(self, other: Self) -> Ordering {
        if self.hi < other.hi {
            Ordering::Less
        } else if self.hi > other.hi {
            Ordering::Greater
        } else if self.lo < other.lo {
            Ordering::Less
        } else if self.lo > other.lo {
            Ordering::Greater
        } else {
            Ordering::Equal
        }
    }

    /// Exact quotient and remainder of `self / d` for `d > 0`, returning
    /// `(quotient, remainder)`.
    pub(crate) fn div_rem_u128(self, d: u128) -> (Self, u128) {
        debug_assert!(d > 0);
        if self.hi == 0 {
            return (Self::from_u128(self.lo / d), self.lo % d);
        }
        let q_hi = self.hi / d;
        let mut rem = self.hi % d;
        let mut q_lo = 0u128;
        // Classic bit-by-bit restoring division for the low 128 bits, using
        // 129-bit `(rem_hi, rem)` so shifting `rem` left by 1 never loses the MSB.
        for bit in (0..128).rev() {
            let rem_msb = rem >> 127;
            rem = (rem << 1) | ((self.lo >> bit) & 1);
            if rem_msb != 0 || rem >= d {
                rem = rem.wrapping_sub(d);
                q_lo |= 1u128 << bit;
            }
        }
        (Self { hi: q_hi, lo: q_lo }, rem)
    }

    /// Ceiling division `ceil(self / d)` as a `u128`, returning `None` if `d == 0`
    /// or the result exceeds `u128::MAX`.
    pub(crate) fn div_ceil_to_u128(self, d: u128) -> Option<u128> {
        if d == 0 {
            return None;
        }
        let (q, rem) = self.div_rem_u128(d);
        if q.hi != 0 {
            return None;
        }
        if rem == 0 {
            Some(q.lo)
        } else {
            q.lo.checked_add(1)
        }
    }

    /// Exact `ceil((a * b) / d)` returning `None` if `d == 0` or result overflows `u128`.
    pub(crate) fn mul_div_ceil_u128(a: u128, b: u128, d: u128) -> Option<u128> {
        Self::mul_u128(a, b).div_ceil_to_u128(d)
    }
}

impl Ord for U256 {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.cmp_const(*other)
    }
}

impl PartialOrd for U256 {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mul_and_div_rem_round_trip() {
        let cases = [
            (0u128, 0u128, 1u128),
            (1, 1, 1),
            (u128::MAX, 1, 1),
            (u128::MAX, 2, 2),
            (u128::MAX, u128::MAX, u128::MAX),
            ((1u128 << 100) + 12345, (1u128 << 80) + 6789, (1u128 << 64) + 7),
            (
                (1u128 << 127) + 999_999_999,
                (1u128 << 64) + 333,
                (1u128 << 65) + 17,
            ),
        ];
        for (a, b, d) in cases {
            let prod = U256::mul_u128(a, b);
            let (q, r) = prod.div_rem_u128(d);
            assert!(r < d);
            // Reconstruct q * d + r == prod when q.hi == 0.
            if q.hi == 0 {
                let mut recon = U256::mul_u128(q.lo, d);
                let (lo, carry) = recon.lo.overflowing_add(r);
                recon.lo = lo;
                recon.hi += u128::from(carry);
                assert_eq!(recon, prod);
            }
        }
        assert_eq!(
            U256::mul_div_ceil_u128(10, 3, 4),
            Some(8)
        );
        assert_eq!(
            U256::mul_div_ceil_u128(10, 4, 4),
            Some(10)
        );
        assert_eq!(
            U256::mul_div_ceil_u128(u128::MAX, 2, 1),
            None
        );
    }
}
