use super::*;
use rand::{rngs::StdRng, Rng, SeedableRng};

/// Balanced digits of radix `2^log_basis` in `[−B/2, B/2)` below the top
/// digit, which takes the rest; `planes` digits per coefficient.
fn digits_of(value: i128, log_basis: u32, planes: usize) -> Vec<i128> {
    let radix = 1i128 << log_basis;
    let mut rest = value;
    let mut digits = Vec::with_capacity(planes);
    for _ in 1..planes {
        let digit = (rest + radix / 2).rem_euclid(radix) - radix / 2;
        digits.push(digit);
        rest = (rest - digit) / radix;
    }
    digits.push(rest);
    digits
}

/// Checks the greedy shift's guarantees on `z`: `G·d = z + T·1`, every lower
/// plane at most `N·u_B`, the top plane within its shifted cap at `Z_acc =
/// ‖z‖²`, and `|T| ≤ T_max`.
fn check_shift(z: &[i64], log_basis: u32, planes: usize) {
    let digits = GadgetDigits::new(log_basis, planes);
    let shift = choose_response_shift(z, digits).unwrap();
    let radix = 1i128 << log_basis;
    let cells = z.len() as u128;
    let norm: u128 = z.iter().map(|&c| (c as i128 * c as i128) as u128).sum();
    let mut energies = vec![0u128; planes];
    for &c in z {
        let digits = digits_of(i128::from(c) + shift, log_basis, planes);
        let recomposed = digits
            .iter()
            .rev()
            .fold(0i128, |sum, &digit| sum * radix + digit);
        assert_eq!(recomposed - shift, i128::from(c));
        for (energy, digit) in energies.iter_mut().zip(&digits) {
            *energy += (digit * digit) as u128;
        }
    }
    let (top, lower) = energies.split_last().unwrap();
    let twelve_u = (radix * radix + 2) as u128;
    for (plane, &energy) in lower.iter().enumerate() {
        assert!(
            12 * energy <= cells * twelve_u,
            "plane {plane}: {energy} above N·u_B"
        );
    }
    let top_cap = shifted_top_plane_cap(norm, digits, cells).unwrap();
    assert!(*top <= top_cap, "top plane {top} above {top_cap}");
    let bound = response_shift_bound(norm, digits, cells).unwrap();
    assert!(shift.unsigned_abs() <= bound, "|{shift}| above {bound}");
}

/// Residue histograms that defeat unshifted balanced digits: every cell at
/// `B/2` (a lower plane at `N·(B/2)²` unshifted), half-integers of the radix,
/// two clusters, a constant offset the recentering removes, and alternating
/// extremes.
#[test]
fn greedy_shifts_bound_every_plane_on_adversarial_histograms() {
    for (log_basis, planes) in [(3, 2), (3, 3), (4, 2), (2, 4), (8, 2)] {
        let radix = 1i64 << log_basis;
        let half = radix / 2;
        let cases: Vec<Vec<i64>> = vec![
            vec![half; 512],
            (0..512).map(|i| (2 * i + 1) * half).collect(),
            (0..512)
                .map(|i| if i % 2 == 0 { half - 1 } else { -half })
                .collect(),
            vec![radix.pow(planes as u32) * 3 + half; 256],
            (0..300)
                .map(|i| if i % 2 == 0 { 9_000 } else { -9_000 })
                .collect(),
            vec![0; 64],
        ];
        for z in cases {
            check_shift(&z, log_basis, planes);
        }
    }
}

#[test]
fn greedy_shifts_bound_every_plane_on_random_responses() {
    let mut rng = StdRng::seed_from_u64(0x5348_4946_5453);
    for (log_basis, planes) in [(3, 2), (4, 3), (8, 2)] {
        for spread in [1i64, 50, 5_000, 1 << 20] {
            let center = rng.gen_range(-spread..=spread);
            let z: Vec<i64> = (0..1024)
                .map(|_| center + rng.gen_range(-spread..=spread))
                .collect();
            check_shift(&z, log_basis, planes);
        }
    }
}

#[test]
fn choose_response_shift_refuses_what_it_cannot_shift() {
    assert!(choose_response_shift(&[1, 2], GadgetDigits::new(3, 1)).is_err());
    assert!(choose_response_shift::<i64>(&[], GadgetDigits::new(3, 2)).is_err());
    assert!(choose_response_shift(&[1], GadgetDigits::new(17, 2)).is_err());
    // At radix 4, `i128::MAX` has balanced residue `−1` under the greedy
    // digit `0`, and `i128::MIN` meets the digit `−1` that the residues
    // `0, 1, 1` select: each carry leaves `i128`.
    for z in [[i128::MAX, 0, 0], [i128::MIN, 1, 1]] {
        assert!(
            matches!(
                choose_response_shift(&z, GadgetDigits::new(2, 2)),
                Err(AkitaError::InvalidInput(_))
            ),
            "{z:?}"
        );
    }
}

// At two fold digits of radix 8 over `N = 512` cells and `Z_acc = 2^30`,
// `u_B = 66/12`, `M = 8`, `L = 1` and `Λ = √2,816`. The real-valued formulas,
// at 60 significant digits: `((√2^30 + Λ)/8)² + 128 = 16,831,727.58…` and
// `(√2^30 + 2Λ + 9/√512)² = 1,080,734,705.68…`. The integer evaluations
// (`specs/projected-l2-norm-check.md`, Protocol: shifts and flip bits):
// - top plane: `r = ⌈√(2^39·22)⌉ = 3,477,734` and
//   `⌈(12·2^30 + 512·66 + 12·r + 3·512·64)/768⌉ = 16,831,728`;
// - `cap_Z2`: `s = ⌈√2^39⌉ + ⌈√(22·512²)⌉ + 9 = 741,456 + 2,402 + 9` and
//   `⌈s²/512⌉ = 1,080,738,504`.
#[test]
fn shifted_caps_cover_their_formulas() {
    let digits = GadgetDigits::new(3, 2);
    let (cap, cells) = (1u128 << 30, 512u128);
    assert_eq!(shifted_lower_plane_cap(digits, cells), Some(2_816));
    assert_eq!(shifted_top_plane_cap(cap, digits, cells), Some(16_831_728));
    assert_eq!(
        shifted_response_norm_cap(cap, digits, cells),
        Some(1_080_738_504)
    );
    // `H_low = 4`, `s = ⌈√2,097,152⌉ = 1,449`, `⌊(1,449 + 8)/8 + 1/2⌋ = 182`.
    assert_eq!(response_shift_bound(cap, digits, cells), Some(4 + 8 * 182));
    assert_eq!(
        shifted_response_norm_cap(cap, GadgetDigits::new(3, 1), cells),
        None
    );
}

// Radix 8, two digits, `N = 7` and `Z_acc = 5,107`, where rounding any
// intermediate root or quotient down instead of up changes its cap:
// - lower plane: `⌈7·66/12⌉ = ⌈38.5⌉ = 39`;
// - top plane: `r = ⌈√786,478⌉ = ⌈886.8…⌉ = 887` and
//   `⌈(61,284 + 462 + 10,644 + 1,344)/768⌉ = ⌈96.007…⌉ = 97`;
// - `cap_Z2`: `s = ⌈√35,749⌉ + ⌈√1,078⌉ + 9 = 190 + 33 + 9 = 232` and
//   `⌈53,824/7⌉ = ⌈7,689.1…⌉ = 7,690`;
// - `T_max`: `s = ⌈√⌈5,107/7⌉⌉ = ⌈√730⌉ = 28` and `4 + 8·⌊(28 + 8)/8 + 1/2⌋ = 44`.
#[test]
fn shifted_caps_round_each_intermediate_up() {
    let digits = GadgetDigits::new(3, 2);
    let (cap, cells) = (5_107u128, 7u128);
    assert_eq!(shifted_lower_plane_cap(digits, cells), Some(39));
    assert_eq!(shifted_top_plane_cap(cap, digits, cells), Some(97));
    assert_eq!(shifted_response_norm_cap(cap, digits, cells), Some(7_690));
    assert_eq!(response_shift_bound(cap, digits, cells), Some(44));
}

#[test]
fn signed_values_take_the_least_two_complement_width() {
    for (abs, bytes) in [(0, 0), (1, 1), (127, 1), (128, 2), (32_767, 2), (32_768, 3)] {
        assert_eq!(signed_value_bytes(abs), bytes, "{abs}");
    }
}

/// At `q = 2^128 − 1,780,711,455` and radix 16, 32 digits span exactly 128
/// bits, so the decomposition centers at `7·(2^128 − 1)/15`, past the top
/// digit's positive reach `7·16^31`. With 33 digits it centers at `⌊q/2⌋`,
/// within `7·16^32` and `8·16^32`, which are past `u128`. At `q = 2^64 − 59`
/// the same holds for 16 and 17 digits, whose reaches fit `u128`.
#[test]
fn a_shifted_field_segment_stays_balanced_only_with_room_above_the_field() {
    for (modulus, field_digits) in [(Q128, 32), (Q64, 16)] {
        assert!(
            !field_segment_shift_stays_balanced(GadgetDigits::new(4, field_digits), modulus),
            "{modulus}"
        );
        assert!(
            field_segment_shift_stays_balanced(GadgetDigits::new(4, field_digits + 1), modulus),
            "{modulus}"
        );
    }
}

const Q128: u128 = 340_282_366_920_938_463_463_374_607_429_987_500_001;
const Q64: u128 = 18_446_744_073_709_551_557;

/// At `q = 2^128 − 1,780,711,455` and `q = 2^64 − 59`, a shifted field
/// segment of radix `b ≥ 4` may store one digit past its canonical depth
/// exactly where `log₂ b` divides `⌈log₂ q⌉`, its top plane there holding a
/// carry, beside the canonical depth with a widened top digit. Elsewhere it
/// stores the canonical depth alone. A binary segment, whose balanced digits
/// are `{−1, 0}`, has no stored depth.
#[test]
fn a_shifted_field_segment_stores_a_carry_plane_where_the_radix_divides_the_field_width() {
    for (modulus, field_bits, canonical) in [
        (
            Q128,
            128,
            [
                (2, 64),
                (3, 43),
                (4, 32),
                (5, 26),
                (6, 22),
                (7, 19),
                (8, 16),
            ],
        ),
        (
            Q64,
            64,
            [(2, 32), (3, 22), (4, 16), (5, 13), (6, 11), (7, 10), (8, 8)],
        ),
    ] {
        assert!(
            shifted_field_segment_depths(GadgetDigits::new(1, field_bits as usize), modulus)
                .is_empty()
        );
        for (log_basis, depth) in canonical {
            let canonical = GadgetDigits::new(log_basis, depth);
            let carry = GadgetDigits::new(log_basis, depth + 1);
            let expected = if field_bits % log_basis == 0 {
                vec![canonical, carry]
            } else {
                vec![canonical]
            };
            assert_eq!(
                shifted_field_segment_depths(canonical, modulus),
                expected,
                "{field_bits} bits, radix 2^{log_basis}"
            );
            if field_bits % log_basis == 0 {
                assert_eq!(
                    FieldSegmentShiftForm::of(carry, modulus),
                    FieldSegmentShiftForm::CarryPlane
                );
            }
        }
    }
}

/// A shifted segment's digits stay in `[−b/2, b/2)` where the shift keeps
/// them balanced, at the carry plane's depth too; a top-carry segment whose
/// top digit leaves that range by one stays in `[−b/2 − 2, b/2 + 2)`. At
/// `q = 2^64 − 59`: radix `2^4` at 16 digits widens, and at 17 stays
/// balanced; radix `2^5` at 13 stays balanced; radix `2^8` at 8 widens past
/// the 8-bit planes, `[−128, 128)`; a binary segment has no bound.
#[test]
fn a_top_carry_segment_widens_its_digit_bound_by_one_past_the_balanced_range() {
    for (log_basis, num_digits, bound) in [
        (4, 16, Some(10)),
        (4, 17, Some(8)),
        (5, 13, Some(16)),
        (8, 8, Some(130)),
        (8, 9, Some(128)),
        (1, 64, None),
    ] {
        assert_eq!(
            shifted_field_segment_digit_bound(GadgetDigits::new(log_basis, num_digits), Q64),
            bound,
            "radix 2^{log_basis}, {num_digits} digits"
        );
    }
}

/// A carry-plane segment of `n` scalars over `δ' + 1` digits is held at
/// `n·(δ'·(b² + 2)/12 + 1)` with cells within `b/2`; the top-carry envelope
/// of 32 radix-16 digits over a 128-bit field, whose unshifted top digit
/// reaches 8, charges `(b/2 + 1)²` for its top plane.
#[test]
fn a_carry_plane_charges_one_per_scalar_for_its_top_plane() {
    let digits = GadgetDigits::new(4, 33);
    assert_eq!(
        FieldSegmentShiftForm::of(GadgetDigits::new(4, 32), Q128),
        FieldSegmentShiftForm::TopCarry { top: 9 }
    );
    assert_eq!(
        FieldSegmentShiftForm::CarryPlane.segment_cap(digits, 3),
        Some(2_067)
    );
    assert_eq!(
        FieldSegmentShiftForm::TopCarry { top: 9 }.segment_cap(digits, 3),
        Some(2_307)
    );
    assert_eq!(FieldSegmentShiftForm::CarryPlane.digit_abs(4).unwrap(), 8);
    assert_eq!(
        FieldSegmentShiftForm::TopCarry { top: 9 }
            .digit_abs(4)
            .unwrap(),
        9
    );
}

/// Where the field fills only part of the top digit's reach, a top-carry
/// segment's top digit stays one past its unshifted reach `⌊(x + H)/M⌋` over
/// the centered values `x`: 26 radix-32 digits over a 128-bit field reach
/// `⌊(⌊q/2⌋ + H)/2^125⌋ = 4`, so the top plane costs `5²` per scalar, not
/// `17²`; 13 radix-32 digits over a 64-bit field reach `⌊(⌊q/2⌋ + H)/2^60⌋
/// = 8`, and cost `9²`.
#[test]
fn a_top_carry_segment_charges_its_top_digit_reach() {
    for (modulus, depth, top) in [(Q128, 26, 5), (Q64, 13, 9)] {
        let digits = GadgetDigits::new(5, depth);
        assert!(field_segment_shift_stays_balanced(digits, modulus));
        let form = FieldSegmentShiftForm::of(digits, modulus);
        assert_eq!(form, FieldSegmentShiftForm::TopCarry { top }, "{modulus}");
        // `n·((δ' − 1)·(32² + 2)/12 + top²)` at `n = 12`.
        let lower = (depth as u128 - 1) * 1_026;
        assert_eq!(form.segment_cap(digits, 12), Some(lower + 12 * top * top));
    }
}

/// Every top digit a greedy plane shift can write, for the extreme centered
/// values of a 64-bit field and every lower-plane shift `T` at its ends and
/// center, lies within the top-carry bound and the digit kernels' bound, at
/// every depth a shifted segment may store: the digits recompose `x + T` with
/// balanced lower digits, from the canonical top digit moved by at most one.
/// At a canonical depth whose shift leaves the balanced range, as radix `2^4`
/// at 16 digits, the top digit widens to `b/2 + 1` and no further.
#[test]
fn a_top_carry_bound_holds_at_the_extremes_of_the_field() {
    for log_basis in [2, 3, 4, 5, 6, 7] {
        let canonical = 64usize.div_ceil(log_basis as usize);
        for digits in shifted_field_segment_depths(GadgetDigits::new(log_basis, canonical), Q64) {
            check_top_carry_extremes(digits);
        }
    }
}

/// The checks of [`a_top_carry_bound_holds_at_the_extremes_of_the_field`] at
/// one stored depth `digits` of a top-carry segment.
fn check_top_carry_extremes(digits: GadgetDigits) {
    let log_basis = digits.log_basis;
    let bound = i128::from(shifted_field_segment_digit_bound(digits, Q64).unwrap());
    let FieldSegmentShiftForm::TopCarry { top } = FieldSegmentShiftForm::of(digits, Q64) else {
        return;
    };
    assert!(top <= balanced_digit_abs(log_basis).unwrap() + 1);
    let (negative, positive) = centered_reach(digits, Q64).unwrap();
    let weights = ResponsePlaneWeights::of(digits).unwrap();
    let low = weights.low_reach as i128;
    let high = (weights.top_weight - 1) as i128 - low;
    let (negative, positive) = (negative as i128, positive as i128);
    for x in [-negative, -negative + 1, -1, 0, 1, positive - 1, positive] {
        let canonical_top = *digits_of(x, log_basis, digits.num_digits).last().unwrap();
        assert!(
            canonical_top.unsigned_abs() < top,
            "radix 2^{log_basis}, x = {x}"
        );
        for shift in [-low, -low + 1, 0, high - 1, high] {
            let shifted_top = *digits_of(x + shift, log_basis, digits.num_digits)
                .last()
                .unwrap();
            assert!(
                shifted_top.unsigned_abs() <= top,
                "radix 2^{log_basis}, x = {x}, T = {shift}: top digit {shifted_top} past {top}"
            );
            assert!(
                (-bound..bound).contains(&shifted_top),
                "radix 2^{log_basis}, x = {x}, T = {shift}: top digit {shifted_top} past \
                 the kernel bound {bound}"
            );
        }
    }
}
