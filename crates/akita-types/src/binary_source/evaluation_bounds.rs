//! Integer lift admission for the committed binary parity and value carries.
//! The selected profile supplies its base characteristic, including for
//! extension challenges: the extension cardinality is never a lift modulus.

use akita_challenges::FoldChallengeDistribution;
use akita_error::{checked, AkitaError};
use akita_params::sis::checked_balanced_digit_representable_bounds;

/// Parity carry depth of every geometry up to `m = 8192` ring rows at
/// `C = 256`: wherever nine digits hold the honest carry, nine are used, so
/// those geometries keep their committed layout and proof bytes.
pub const BINARY_PARITY_CARRY_DIGITS: usize = 9;
/// Parity carry depth of the wide-row geometries, `m = 16384..65536` ring
/// rows at any admitted `C` (`C = 256` up to `2^26` carriers, `C = 1024` at
/// `2^26..2^28` under `wide-c-v1`), whose honest parity carry exceeds the
/// nine-digit reach and fits the ten-digit reach 460,175,067.
pub const BINARY_WIDE_PARITY_CARRY_DIGITS: usize = 10;
/// Value carry depth of every geometry up to `C = 256` columns: wherever six
/// digits hold the honest value carry, six are used, so those geometries keep
/// their committed layout and proof bytes.
pub const BINARY_VALUE_CARRY_DIGITS: usize = 6;
/// Value carry depth of the wide-column geometries (`C = 512..1024`), whose
/// honest value carry `243 C` exceeds the six-digit reach `112,347`.
pub const BINARY_WIDE_VALUE_CARRY_DIGITS: usize = 7;
/// Deepest parity carry of the block rows, whose columns exceed one A block
/// of 65536 ring rows: eleven digits hold `2^29..2^31` carriers and twelve
/// hold `2^32` at `C = 1024` (`specs/binary-source-block-rows.md` (d)).
/// Columns of at most 65536 rows keep the nine- or ten-digit carry.
pub const BINARY_BLOCK_PARITY_CARRY_DIGITS: usize = 12;

/// Checked completeness and exact-lift bounds, using the full malicious U range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BinaryEvaluationBounds {
    /// Balanced base-eight digits of the committed parity carry: the least of
    /// nine and ten whose positive reach holds the honest carry, or for
    /// columns of more than 65536 ring rows the least depth up to
    /// [`BINARY_BLOCK_PARITY_CARRY_DIGITS`].
    pub parity_carry_digits: usize,
    /// Balanced base-eight digits of the committed value carry: the least of
    /// six and seven whose positive reach holds the honest carry.
    pub value_carry_digits: usize,
    pub parity_honest_carry: u128,
    pub value_honest_carry: u128,
    pub parity_carry_bound: u128,
    pub value_carry_bound: u128,
    pub parity_no_wrap_bound: u128,
    pub value_no_wrap_bound: u128,
    pub parity_margin: u128,
    pub value_margin: u128,
}

impl BinaryEvaluationBounds {
    /// Admit scalar rows M and columns C only when one of the two value depths
    /// and one of the admitted parity depths fit; each carry takes the
    /// smallest. Columns of at most 65536 ring rows (`M <= 2^18`) admit nine
    /// or ten parity digits, as before block rows; longer columns (the block
    /// rows above `2^28` carriers) admit up to
    /// [`BINARY_BLOCK_PARITY_CARRY_DIGITS`].
    ///
    /// `Hpar=162*M*4+C*w*4`; the reduced parity residual is bounded by
    /// `3*Hpar`. Value verification permits every U digit in [-4,3], even
    /// though honest U is bit-valued. Neither inequality assumes U booleanity.
    pub fn new(
        scalar_rows: usize,
        columns: usize,
        proof_modulus: u128,
    ) -> Result<Self, AkitaError> {
        Self::with_response_digit_bound(scalar_rows, columns, proof_modulus, 4)
    }
    /// Frozen radix16 source uses low digit[-8,7]; U/carries stay radix8.
    pub fn selected_q28(proof_modulus: u128) -> Result<Self, AkitaError> {
        Self::with_response_digit_bound(16_384, 256, proof_modulus, 8)
    }
    fn with_response_digit_bound(
        scalar_rows: usize,
        columns: usize,
        proof_modulus: u128,
        response_digit_bound: u128,
    ) -> Result<Self, AkitaError> {
        let bad = || AkitaError::InvalidSetup("binary evaluation lift admission failed".into());
        if !scalar_rows.is_power_of_two() || !columns.is_power_of_two() || scalar_rows < 4 {
            return Err(bad());
        }
        checked::product([scalar_rows, columns, 162]).ok_or_else(bad)?;
        let hpar = (scalar_rows as u128)
            .checked_mul(162 * response_digit_bound)
            .zip(
                (columns as u128)
                    .checked_mul(FoldChallengeDistribution::BinaryRoot.weight() as u128 * 4),
            )
            .and_then(|(a, b)| a.checked_add(b))
            .ok_or_else(bad)?;
        let parity_residual = hpar.checked_mul(3).ok_or_else(bad)?;
        let parity_honest_carry = parity_residual / 2;
        let value_honest_carry = (columns as u128)
            .checked_mul(3 * 162)
            .and_then(|x| x.checked_add(1))
            .ok_or_else(bad)?
            / 2;
        let deepest_parity = if scalar_rows <= 4 * super::BINARY_A_BLOCK_RING_ROWS {
            BINARY_WIDE_PARITY_CARRY_DIGITS
        } else {
            BINARY_BLOCK_PARITY_CARRY_DIGITS
        };
        let mut parity = None;
        for digits in BINARY_PARITY_CARRY_DIGITS..=deepest_parity {
            let (bound, positive) = checked_balanced_digit_representable_bounds(3, digits);
            if parity_honest_carry <= positive.ok_or_else(bad)? {
                parity = Some((digits, bound.ok_or_else(bad)?));
                break;
            }
        }
        let (parity_carry_digits, parity_carry_bound) = parity.ok_or_else(bad)?;
        let mut value = None;
        for digits in [BINARY_VALUE_CARRY_DIGITS, BINARY_WIDE_VALUE_CARRY_DIGITS] {
            let (bound, positive) = checked_balanced_digit_representable_bounds(3, digits);
            if value_honest_carry <= positive.ok_or_else(bad)? {
                value = Some((digits, bound.ok_or_else(bad)?));
                break;
            }
        }
        let (value_carry_digits, value_carry_bound) = value.ok_or_else(bad)?;
        let parity_no_wrap_bound = parity_carry_bound
            .checked_mul(2)
            .and_then(|x| x.checked_add(parity_residual))
            .ok_or_else(bad)?;
        let value_no_wrap_bound = (columns as u128)
            .checked_mul(3 * 162 * 4)
            .and_then(|x| x.checked_add(1))
            .zip(value_carry_bound.checked_mul(2))
            .and_then(|(a, b)| a.checked_add(b))
            .ok_or_else(bad)?;
        if parity_no_wrap_bound >= proof_modulus || value_no_wrap_bound >= proof_modulus {
            return Err(bad());
        }
        Ok(Self {
            parity_carry_digits,
            value_carry_digits,
            parity_honest_carry,
            value_honest_carry,
            parity_carry_bound,
            value_carry_bound,
            parity_no_wrap_bound,
            value_no_wrap_bound,
            parity_margin: proof_modulus - parity_no_wrap_bound,
            value_margin: proof_modulus - value_no_wrap_bound,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const P: u128 = u128::MAX - 274;

    fn expected_envelopes(rows: usize, columns: usize, digits: usize) -> BinaryEvaluationBounds {
        expected_envelopes_with_value(rows, columns, digits, BINARY_VALUE_CARRY_DIGITS)
    }

    fn expected_envelopes_with_value(
        rows: usize,
        columns: usize,
        digits: usize,
        value_digits: usize,
    ) -> BinaryEvaluationBounds {
        let reach = |digits, digit| (0..digits).map(|i| digit * 8u128.pow(i)).sum::<u128>();
        // Reduce each monomial modulo X^162 + X^81 + 1 and count the
        // unreduced coefficients that can contribute to any output coefficient.
        let mut fan_in = [0u128; 162];
        for power in 0..2 * 162 - 1 {
            if power < 162 {
                fan_in[power] += 1;
            } else if power < 243 {
                fan_in[power - 162] += 1;
                fan_in[power - 81] += 1;
            } else {
                fan_in[power - 243] += 1;
            }
        }
        let reduction = *fan_in.iter().max().unwrap();
        let weight = FoldChallengeDistribution::BinaryRoot.weight() as u128;
        let parity_residual = reduction * (162 * rows as u128 * 4 + columns as u128 * weight * 4);
        let honest_value_residual = reduction * 162 * columns as u128 + 1;
        // Soundness includes every malicious U digit in [-4,3], not just bits.
        let malicious_value_residual = reduction * 162 * columns as u128 * 4 + 1;
        let parity_carry_bound = reach(digits as u32, 4);
        let value_carry_bound = reach(value_digits as u32, 4);
        let parity_no_wrap_bound = parity_residual + 2 * parity_carry_bound;
        let value_no_wrap_bound = malicious_value_residual + 2 * value_carry_bound;
        BinaryEvaluationBounds {
            parity_carry_digits: digits,
            value_carry_digits: value_digits,
            parity_honest_carry: parity_residual / 2,
            value_honest_carry: honest_value_residual / 2,
            parity_carry_bound,
            value_carry_bound,
            parity_no_wrap_bound,
            value_no_wrap_bound,
            parity_margin: P - parity_no_wrap_bound,
            value_margin: P - value_no_wrap_bound,
        }
    }

    fn positive_reach(digits: usize) -> u128 {
        (0..digits).map(|i| 3 * 8u128.pow(i as u32)).sum()
    }

    #[test]
    fn full_malicious_digit_envelopes_match_integer_calculation() {
        // Scalar rows 4m at C = 256: m = 4096 and 8192 keep nine digits.
        for rows in [16_384, 32_768] {
            let expected = expected_envelopes(rows, 256, BINARY_PARITY_CARRY_DIGITS);
            assert_eq!(BinaryEvaluationBounds::new(rows, 256, P).unwrap(), expected);
            assert!(expected.parity_honest_carry <= positive_reach(BINARY_PARITY_CARRY_DIGITS));
        }
        // m = 16384, 32768 and 65536 exceed nine digits and fit ten.
        for rows in [65_536, 131_072, 262_144] {
            let nine = expected_envelopes(rows, 256, BINARY_PARITY_CARRY_DIGITS);
            assert!(nine.parity_honest_carry > positive_reach(BINARY_PARITY_CARRY_DIGITS));
            let expected = expected_envelopes(rows, 256, BINARY_WIDE_PARITY_CARRY_DIGITS);
            assert!(
                expected.parity_honest_carry <= positive_reach(BINARY_WIDE_PARITY_CARRY_DIGITS)
            );
            assert_eq!(BinaryEvaluationBounds::new(rows, 256, P).unwrap(), expected);
        }
        // m = 131072 exceeds ten digits as well and takes eleven.
        let beyond = expected_envelopes(524_288, 256, BINARY_WIDE_PARITY_CARRY_DIGITS);
        assert!(beyond.parity_honest_carry > positive_reach(BINARY_WIDE_PARITY_CARRY_DIGITS));
        let eleven = expected_envelopes(524_288, 256, 11);
        assert!(eleven.parity_honest_carry <= positive_reach(11));
        assert_eq!(
            BinaryEvaluationBounds::new(524_288, 256, P).unwrap(),
            eleven
        );
    }

    #[test]
    fn block_row_parity_carries_take_eleven_and_twelve_digits() {
        // C = 1024 above 2^28 carriers: M = N / 1024 scalar rows. Eleven
        // digits hold 2^29..2^31 and twelve hold 2^32 (the generator in
        // scripts/binary_source_checks.py, `block_rows`, prints the same).
        for (log, digits, no_wrap) in [
            (29, 11, 10_836_849_224u128),
            (30, 11, 11_856_065_096),
            (31, 11, 13_894_496_840),
            (32, 12, 86_690_837_064),
        ] {
            let rows = 1usize << (log - 10);
            let expected =
                expected_envelopes_with_value(rows, 1024, digits, BINARY_WIDE_VALUE_CARRY_DIGITS);
            assert!(expected.parity_honest_carry > positive_reach(digits - 1));
            assert!(expected.parity_honest_carry <= positive_reach(digits));
            assert_eq!(expected.parity_no_wrap_bound, no_wrap);
            assert_eq!(
                BinaryEvaluationBounds::new(rows, 1024, P).unwrap(),
                expected
            );
        }
        // The integer lift still bounds the admitted size: the parity residual
        // of 2^40 carriers alone exceeds a modulus of 2^40.
        assert!(BinaryEvaluationBounds::new(1 << 30, 1024, 1 << 40).is_err());
    }

    #[test]
    fn wide_column_value_carry_takes_seven_digits() {
        // C = 256 keeps six digits: honest value carry 62,208 <= 112,347.
        let legacy = BinaryEvaluationBounds::new(32_768, 256, P).unwrap();
        assert_eq!(legacy.value_carry_digits, BINARY_VALUE_CARRY_DIGITS);
        assert_eq!(legacy.value_honest_carry, 62_208);
        // The wide-column rows keep m = N / (4C) <= 16384 ring rows: C = 512
        // and 1024 at m = 8192, C = 1024 at m = 16384. Their honest value
        // carry 243 C exceeds the six-digit reach, so they take seven.
        for (rows, columns, parity) in [
            (32_768, 512, BINARY_PARITY_CARRY_DIGITS),
            (32_768, 1024, BINARY_PARITY_CARRY_DIGITS),
            (65_536, 1024, BINARY_WIDE_PARITY_CARRY_DIGITS),
            (16_384, 512, BINARY_PARITY_CARRY_DIGITS),
        ] {
            let expected = expected_envelopes_with_value(
                rows,
                columns,
                parity,
                BINARY_WIDE_VALUE_CARRY_DIGITS,
            );
            assert!(expected.value_honest_carry > positive_reach(BINARY_VALUE_CARRY_DIGITS));
            assert!(expected.value_honest_carry <= positive_reach(BINARY_WIDE_VALUE_CARRY_DIGITS));
            assert_eq!(expected.value_honest_carry, 243 * columns as u128);
            assert_eq!(
                BinaryEvaluationBounds::new(rows, columns, P).unwrap(),
                expected
            );
        }
        // Seven digits reach 898,779: C = 2048 (497,664) still fits, C = 4096
        // (995,328) is rejected before any allocation, at every row count.
        assert_eq!(
            BinaryEvaluationBounds::new(32_768, 2048, P)
                .unwrap()
                .value_carry_digits,
            BINARY_WIDE_VALUE_CARRY_DIGITS
        );
        for rows in [4, 32_768, 4 * 65_536, 1 << 20] {
            assert!(
                BinaryEvaluationBounds::new(rows, 4096, P).is_err(),
                "{rows}"
            );
        }
    }

    #[test]
    fn eleven_and_twelve_parity_digits_exist_only_for_block_rows() {
        // Every column of at most 65536 ring rows (M <= 2^18) whose value carry
        // fits seven digits (C <= 2048) fits nine or ten parity digits, as
        // before block rows.
        for row_log in 2..=18 {
            for columns in [1, 256, 1024, 2048] {
                let bounds = BinaryEvaluationBounds::new(1 << row_log, columns, P).unwrap();
                assert!(bounds.parity_carry_digits <= BINARY_WIDE_PARITY_CARRY_DIGITS);
            }
        }
        // Block-row columns take eleven from m = 131072 and stop at twelve:
        // M = 2^24 still fits twelve digits, M = 2^25 would need thirteen.
        assert_eq!(
            BinaryEvaluationBounds::new(1 << 19, 1024, P)
                .unwrap()
                .parity_carry_digits,
            11
        );
        assert_eq!(
            BinaryEvaluationBounds::new(1 << 24, 1024, P)
                .unwrap()
                .parity_carry_digits,
            BINARY_BLOCK_PARITY_CARRY_DIGITS
        );
        let beyond = expected_envelopes_with_value(
            1 << 25,
            1024,
            BINARY_BLOCK_PARITY_CARRY_DIGITS,
            BINARY_WIDE_VALUE_CARRY_DIGITS,
        );
        assert!(beyond.parity_honest_carry > positive_reach(BINARY_BLOCK_PARITY_CARRY_DIGITS));
        assert!(BinaryEvaluationBounds::new(1 << 25, 1024, P).is_err());
    }

    #[test]
    fn strict_thresholds_and_overflow_reject() {
        let expected = expected_envelopes(4, 2, BINARY_PARITY_CARRY_DIGITS);
        let bounds = BinaryEvaluationBounds::new(4, 2, P).unwrap();
        assert_eq!(bounds, expected);
        assert!(BinaryEvaluationBounds::new(4, 2, expected.parity_no_wrap_bound).is_err());
        assert_eq!(
            BinaryEvaluationBounds::new(4, 2, expected.parity_no_wrap_bound + 1)
                .unwrap()
                .parity_margin,
            1
        );
        for (rows, columns) in [(0, 2), (3, 2), (4, 0), (usize::MAX, 2), (4, usize::MAX)] {
            assert!(BinaryEvaluationBounds::new(rows, columns, P).is_err());
        }
    }
}
