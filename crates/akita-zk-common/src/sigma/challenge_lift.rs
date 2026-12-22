//! The work bit, the uniform residue label and its transmitted lift in R₆₄.

use akita_algebra::{CyclotomicRing, Field};
use akita_params::zk::transport::{LIFT_COSINES, LIFT_MAX_COEFF, LIFT_OP_NORM_BOUND};
use jolt_transcript::ChallengeBytes;
use jolt_zk::masking::ZkError;

use crate::pad_commit::CHALLENGE_RING_DIM;

/// Four two-bit residues per byte, least significant first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Label(pub [u8; 16]);

impl Label {
    /// Residue of coefficient `j`, where `j < 64`.
    #[must_use]
    pub fn residue(&self, j: usize) -> u8 {
        (self.0[j >> 2] >> ((j & 3) * 2)) & 3
    }
}

/// One uniformly random work bit and 128 independent label bits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SigmaChallenge {
    /// A zero bit passes the work gate.
    pub pow_bit: bool,
    pub label: Label,
}

impl SigmaChallenge {
    /// The challenge codec and the nonce oracle both supply three raw words.
    #[must_use]
    pub fn from_challenge(c: &ChallengeBytes<24>) -> Self {
        let mut label = [0; 16];
        label.copy_from_slice(&c.0[8..]);
        Self {
            pow_bit: c.0[0] & 1 != 0,
            label: Label(label),
        }
    }
}

/// Dense lift of a residue label. The prover tests admissibility after all
/// transport steps. The verifier obtains an admissible lift through [Self::decode].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChallengeLift(pub [i8; CHALLENGE_RING_DIM]);

impl ChallengeLift {
    /// Encode the digits k + 8 for c = r + 4k, low nibble first.
    /// The lift must already be admissible.
    #[must_use]
    pub fn encode(&self) -> [u8; 32] {
        let digit = |c: i8| ((c >> 2) + 8) as u8;
        core::array::from_fn(|i| digit(self.0[2 * i]) | (digit(self.0[2 * i + 1]) << 4))
    }

    /// Reconstruct the coefficients from the transcript label, then check
    /// the coefficient and operator-norm bounds before using the lift.
    pub fn decode(label: &Label, bytes: &[u8; 32]) -> Result<Self, ZkError> {
        let lift = Self(core::array::from_fn(|j| {
            let digit = (bytes[j >> 1] >> (4 * (j & 1))) & 15;
            label.residue(j) as i8 + 4 * (digit as i8 - 8)
        }));
        if !lift.is_admissible() {
            return Err(ZkError::ChallengeRejected);
        }
        Ok(lift)
    }

    /// Check all 32 conjugate pairs even if a coefficient already exceeds
    /// the cap. A negative difference sets the sign bit of the accumulator.
    #[must_use]
    pub fn is_admissible(&self) -> bool {
        let mut checks = 0i128;
        for &c in &self.0 {
            checks |= i128::from(LIFT_MAX_COEFF) - i128::from(c.unsigned_abs());
        }

        // Aperiodic autocorrelations give |c(exp(iθ))|² =
        // a₀ + 2 Σ_{m>0} a_m cos(mθ). Even for arbitrary i8 inputs each
        // |a_m| ≤ 64·128² fits i32 and the scaled sum is at most 2^88.
        let mut a = [0i32; CHALLENGE_RING_DIM];
        for (m, slot) in a.iter_mut().enumerate() {
            for (&left, &right) in self.0.iter().zip(&self.0[m..]) {
                *slot += i32::from(left) * i32::from(right);
            }
        }

        // Within the coefficient cap, Σ_{m>0}|a_m| ≤ 2016·31² < 2^21.
        // Each Q62 cosine has error at most half a unit. Subtracting 2^23
        // therefore rules out accepting a norm above 192. The extra rejection
        // region is narrower than 2^-38 in squared norm.
        const LIMIT: i128 = ((LIFT_OP_NORM_BOUND as i128).pow(2) << 62) - (1 << 23);
        for root in (1..64).step_by(2) {
            let mut value = i128::from(a[0]) << 62;
            for (m, &correlation) in a.iter().enumerate().skip(1) {
                let cosine = LIFT_COSINES[(m * root) & 127];
                value += 2 * (i128::from(correlation) * i128::from(cosine));
            }
            checks |= LIMIT - value;
        }
        checks >= 0
    }

    /// Embed the accepted signed coefficients in the challenge ring.
    #[must_use]
    pub fn to_ring<F: Field>(&self) -> CyclotomicRing<F, CHALLENGE_RING_DIM> {
        CyclotomicRing::from_coefficients(self.0.map(|v| F::from_i64(i64::from(v))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn label_for(lift: &ChallengeLift) -> Label {
        let mut label = Label([0; 16]);
        for (j, &c) in lift.0.iter().enumerate() {
            label.0[j / 4] |= (c as u8 & 3) << (2 * (j % 4));
        }
        label
    }

    #[test]
    fn work_gate_and_label_use_disjoint_bits() {
        let mut bytes = ChallengeBytes([
            0xfe, 1, 2, 3, 4, 5, 6, 7, 0xe4, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
            0x3c,
        ]);
        let query = SigmaChallenge::from_challenge(&bytes);
        assert!(!query.pow_bit);
        assert_eq!(query.label.0, bytes.0[8..]);
        assert_eq!([0, 1, 2, 3].map(|j| query.label.residue(j)), [0, 1, 2, 3]);
        assert_eq!(
            [60, 61, 62, 63].map(|j| query.label.residue(j)),
            [0, 3, 3, 0]
        );
        bytes.0[0] |= 1;
        let other = SigmaChallenge::from_challenge(&bytes);
        assert!(other.pow_bit);
        assert_eq!(other.label, query.label);
    }

    #[test]
    fn lift_nibbles_and_coefficient_boundary() {
        let mut lift = ChallengeLift([0; 64]);
        lift.0[..4].copy_from_slice(&[-31, 31, 0, -1]);
        let mut label = Label([0; 16]);
        label.0[0] = 0xcd;
        let mut bytes = [0x88; 32];
        bytes[..2].copy_from_slice(&[0xf0, 0x78]);
        assert_eq!(lift.encode(), bytes);
        assert_eq!(ChallengeLift::decode(&label, &bytes).unwrap(), lift);
        label.0[0] &= !3; // First coefficient is now −32.
        assert!(ChallengeLift::decode(&label, &bytes).is_err());

        for c in -31..=31 {
            let mut lift = ChallengeLift([0; 64]);
            lift.0[63] = c;
            assert_eq!(
                ChallengeLift::decode(&label_for(&lift), &lift.encode()).unwrap(),
                lift
            );
        }
    }

    #[test]
    fn operator_norm_straddles_192_within_one_millionth() {
        // The antisymmetric pairs c_{64-i} = −c_i make all evaluations
        // real. Evaluate them directly, independently of the autocorrelations.
        let unit = 1i128 << 62;
        for (digits, passes) in [
            ([2i8, 20, 5, 28, 27, 0], true),
            ([17i8, 10, 2, 30, 12, 11], false),
        ] {
            let mut lift = ChallengeLift([0; 64]);
            lift.0[0] = 31;
            for (i, &x) in digits.iter().enumerate() {
                lift.0[i + 1] = x;
                lift.0[63 - i] = -x;
            }
            let mut peak = 0i128;
            for k in (1..64).step_by(2) {
                let mut value = 31 * unit;
                for (i, &x) in digits.iter().enumerate() {
                    value += 2 * i128::from(x) * i128::from(LIFT_COSINES[((i + 1) * k) & 127]);
                }
                peak = peak.max(value.abs());
            }
            let gap = peak - 192 * unit;
            let error = 6 * 31; // At most one unit per pair times its coefficient.
            assert!(gap.abs() > error && gap.abs() + error < unit / 1_000_000);
            assert_eq!(gap < 0, passes);

            // Substituting every odd power permutes the primitive roots.
            for power in (1..64).step_by(2) {
                let mut permuted = ChallengeLift([0; 64]);
                for (i, &x) in lift.0.iter().enumerate() {
                    let j = (i * power) & 127;
                    permuted.0[j & 63] = if j < 64 { x } else { -x };
                }
                assert_eq!(permuted.is_admissible(), passes);
                assert_eq!(
                    ChallengeLift::decode(&label_for(&permuted), &permuted.encode()).is_ok(),
                    passes
                );
            }
        }
    }
}
