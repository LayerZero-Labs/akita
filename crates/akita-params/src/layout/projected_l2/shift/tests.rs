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

/// The greedy shift by brute force: each lower plane tries every shift digit
/// `t ∈ [−B/2, B/2)` on the carried values, keeps the first least square sum
/// of balanced digits and carries; the top plane recenters on its rounded
/// mean.
fn brute_force_shift(z: &[i64], log_basis: u32, planes: usize) -> i128 {
    let radix = 1i128 << log_basis;
    let half = radix / 2;
    let balanced = |value: i128| (value + half).rem_euclid(radix) - half;
    let mut values: Vec<i128> = z.iter().map(|&value| i128::from(value)).collect();
    let (mut shift, mut weight) = (0i128, 1i128);
    for _ in 1..planes {
        let energy = |digit: i128| -> i128 {
            values
                .iter()
                .map(|&value| balanced(value + digit).pow(2))
                .sum()
        };
        let digit = (-half..half)
            .min_by_key(|&digit| (energy(digit), digit))
            .unwrap();
        for value in &mut values {
            *value = (*value + digit - balanced(*value + digit)) / radix;
        }
        shift += weight * digit;
        weight *= radix;
    }
    let count = values.len() as i128;
    let sum: i128 = values.iter().sum();
    shift - weight * (2 * sum + count).div_euclid(2 * count)
}

/// The histogram shift matches the brute-force minimizer at every radix a
/// shipped response uses and past it, on adversarial residues (ties, every
/// cell on one residue, the extremes of `i64`) and random responses, over
/// more cells than one histogram task. Planes up to bit 64 read their
/// residues in `u64`, and the 72-, 80- and 66-bit shapes reach the `u128`
/// reads.
#[test]
fn choose_response_shift_matches_the_brute_force_minimizer() {
    let mut rng = StdRng::seed_from_u64(0x4f52_4143_4c45);
    for (log_basis, planes) in [
        (1, 2),
        (1, 9),
        (2, 3),
        (3, 2),
        (3, 3),
        (4, 2),
        (4, 3),
        (5, 2),
        (6, 2),
        (8, 2),
        (8, 3),
        (8, 9),
        (8, 10),
        (1, 66),
        (16, 2),
        (16, 3),
    ] {
        let radix = 1i64 << log_basis;
        let half = radix / 2;
        let mut cases: Vec<Vec<i64>> = vec![
            vec![half; 64],
            vec![-half; 64],
            (0..64).map(|i| i * radix + half).collect(),
            (0..64)
                .map(|i| if i % 2 == 0 { half - 1 } else { -half })
                .collect(),
            (0..64).map(|i| i % radix).collect(),
            vec![i64::MAX, i64::MIN, 0, -1, 1],
            vec![i64::MAX; 3],
            vec![i64::MIN; 3],
            vec![0],
        ];
        for spread in [1i64, 50, 70_000, 1 << 40] {
            let center = rng.gen_range(-spread..=spread);
            cases.push(
                (0..48)
                    .map(|_| center + rng.gen_range(-spread..=spread))
                    .collect(),
            );
        }
        let long: Vec<i64> = (0..(super::SHIFT_CHUNK as i64) * 2 + 77)
            .map(|_| rng.gen_range(-9_000..=9_000))
            .collect();
        if log_basis <= 8 && planes <= 3 {
            cases.push(long);
        }
        for z in cases {
            assert_eq!(
                choose_response_shift(&z, GadgetDigits::new(log_basis, planes)).unwrap(),
                brute_force_shift(&z, log_basis, planes),
                "radix 2^{log_basis}, {planes} planes, {} cells",
                z.len()
            );
        }
    }
}

#[test]
fn choose_response_shift_refuses_what_it_cannot_shift() {
    assert!(choose_response_shift(&[1, 2], GadgetDigits::new(3, 1)).is_err());
    assert!(choose_response_shift::<i64>(&[], GadgetDigits::new(3, 2)).is_err());
    assert!(choose_response_shift(&[1], GadgetDigits::new(17, 2)).is_err());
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
/// segment of radix `b ≥ 4` stores one digit past its canonical depth exactly
/// where `log₂ b` divides `⌈log₂ q⌉`, and its top plane there holds a carry.
/// A binary segment, whose balanced digits are `{−1, 0}`, has no stored depth.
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
        assert_eq!(
            shifted_field_segment_digits(GadgetDigits::new(1, field_bits as usize), modulus),
            None
        );
        for (log_basis, depth) in canonical {
            let carry = field_bits % log_basis == 0;
            let stored = GadgetDigits::new(log_basis, depth + usize::from(carry));
            assert_eq!(
                shifted_field_segment_digits(GadgetDigits::new(log_basis, depth), modulus),
                Some(stored),
                "{field_bits} bits, radix 2^{log_basis}"
            );
            if carry {
                assert_eq!(
                    FieldSegmentShiftForm::of(stored, modulus),
                    FieldSegmentShiftForm::CarryPlane
                );
            }
        }
    }
}

/// A carry-plane segment of `n` scalars over `δ' + 1` digits is held at
/// `n·(δ'·(b² + 2)/12 + 1)` with cells within `b/2`. Over 32 radix-16 digits
/// of a 128-bit field the decomposition centers at `7·(2^128 − 1)/15`, so the
/// negative values reach past `8·16^31` and a shifted top digit reaches
/// `⌈(q − 1 − θ)/16^31⌉ = 9`, one past the balanced range.
#[test]
fn a_carry_plane_charges_one_per_scalar_for_its_top_plane() {
    let digits = GadgetDigits::new(4, 33);
    assert_eq!(
        FieldSegmentShiftForm::of(GadgetDigits::new(4, 32), Q128),
        FieldSegmentShiftForm::TopCarry { top: 9 }
    );
    assert_eq!(
        FieldSegmentShiftForm::of(digits, Q128),
        FieldSegmentShiftForm::CarryPlane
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
/// segment's top digit is held at `⌈x/M⌉` over the centered values `x`: 26
/// radix-32 digits over a 128-bit field reach `⌈(q/2)/2^125⌉ = 4`, so the top
/// plane costs `4²` per scalar, not `17²`, and 13 radix-32 digits over a
/// 64-bit field reach `⌈(q/2)/2^60⌉ = 8` and cost `8²`.
#[test]
fn a_top_carry_segment_charges_its_top_digit_reach() {
    for (modulus, depth, top) in [(Q128, 26, 4), (Q64, 13, 8)] {
        let digits = GadgetDigits::new(5, depth);
        assert!(field_segment_shift_stays_balanced(digits, modulus));
        let form = FieldSegmentShiftForm::of(digits, modulus);
        assert_eq!(form, FieldSegmentShiftForm::TopCarry { top }, "{modulus}");
        // `n·((δ' − 1)·(32² + 2)/12 + top²)` at `n = 12`.
        let lower = (depth as u128 - 1) * 1_026;
        assert_eq!(form.segment_cap(digits, 12), Some(lower + 12 * top * top));
    }
}

/// The largest top digit of the balanced digits of `x + T` over the centered
/// values `x` and the shifts `T`, with balanced lower digits.
fn largest_shifted_top_digit(
    digits: GadgetDigits,
    values: impl Iterator<Item = i128> + Clone,
    shifts: impl Iterator<Item = i128> + Clone,
) -> u128 {
    values
        .flat_map(|x| shifts.clone().map(move |shift| x + shift))
        .map(|value| {
            digits_of(value, digits.log_basis, digits.num_digits)
                .last()
                .unwrap()
                .unsigned_abs()
        })
        .max()
        .unwrap()
}

/// The lower planes' reach `[−H, M − 1 − H]`, which every shift `T` spans.
fn shift_range(digits: GadgetDigits) -> std::ops::RangeInclusive<i128> {
    let weights = ResponsePlaneWeights::of(digits).unwrap();
    let low = weights.low_reach as i128;
    -low..=(weights.top_weight - 1) as i128 - low
}

/// Over small fields, the top digit of every shifted value `x + T`, every
/// centered `x` and every shift `T` the lower planes reach, attains the
/// segment's top-digit bound exactly: at depths where a shift stays
/// balanced, at the canonical depth where it does not, and at a carry-plane
/// depth.
#[test]
fn the_top_digit_bound_is_exact_over_small_fields() {
    for (modulus, log_basis, depth) in [
        (61, 3, 2),
        (61, 3, 3),
        (251, 2, 4),
        (251, 2, 5),
        (1_021, 1, 10),
        (4_093, 3, 4),
        (4_093, 2, 6),
    ] {
        let digits = GadgetDigits::new(log_basis, depth);
        let (negative, positive) = centered_reach(digits, modulus).unwrap();
        let largest = largest_shifted_top_digit(
            digits,
            -(negative as i128)..=positive as i128,
            shift_range(digits),
        );
        let bound = match FieldSegmentShiftForm::of(digits, modulus) {
            FieldSegmentShiftForm::TopCarry { top } => top,
            FieldSegmentShiftForm::CarryPlane => 1,
        };
        assert_eq!(
            largest, bound,
            "q = {modulus}, radix 2^{log_basis}, {depth} digits"
        );
    }
}

/// At the extreme centered values of a 64-bit field and every shift `T` at
/// its ends and center, a shifted top digit reaches the top-carry bound and
/// no further.
#[test]
fn a_top_carry_bound_holds_at_the_extremes_of_the_field() {
    for log_basis in [3, 4, 5, 6, 7] {
        let canonical = 64usize.div_ceil(log_basis as usize);
        let Some(digits) =
            shifted_field_segment_digits(GadgetDigits::new(log_basis, canonical), Q64)
        else {
            continue;
        };
        let FieldSegmentShiftForm::TopCarry { top } = FieldSegmentShiftForm::of(digits, Q64) else {
            continue;
        };
        let (negative, positive) = centered_reach(digits, Q64).unwrap();
        let (negative, positive) = (negative as i128, positive as i128);
        let shifts = shift_range(digits);
        let (low, high) = (*shifts.start(), *shifts.end());
        let largest = largest_shifted_top_digit(
            digits,
            [-negative, -negative + 1, -1, 0, 1, positive - 1, positive].into_iter(),
            [low, low + 1, 0, high - 1, high].into_iter(),
        );
        assert_eq!(largest, top, "radix 2^{log_basis}");
    }
}
