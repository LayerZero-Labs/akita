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
}

// At two fold digits of radix 8 over `N = 512` cells and `Z_acc = 2^30`,
// `u_B = 66/12`, `M = 8` and `Λ = √2,816`. Computed independently at 60
// significant digits: `((√2^30 + Λ)/8)² + 128 = 16,831,727.58…` and
// `(√2^30 + 2Λ + 9/√512)² = 1,080,734,705.68…`.
#[test]
fn shifted_caps_cover_their_formulas() {
    let digits = GadgetDigits::new(3, 2);
    let (cap, cells) = (1u128 << 30, 512u128);
    assert_eq!(shifted_lower_plane_cap(digits, cells), Some(2_816));
    assert_eq!(shifted_top_plane_cap(cap, digits, cells), Some(16_831_728));
    let cap_z2 = shifted_response_norm_cap(cap, digits, cells).unwrap();
    assert!(
        (1_080_734_706..1_080_734_706 + 4_000).contains(&cap_z2),
        "{cap_z2}"
    );
    // `H_low = 4`, `s = ⌈√2,097,152⌉ = 1,449`, `⌊(1,449 + 8)/8 + 1/2⌋ = 182`.
    assert_eq!(response_shift_bound(cap, digits, cells), Some(4 + 8 * 182));
    assert_eq!(response_weight_sum(GadgetDigits::new(3, 3)), Some(73));
    assert_eq!(
        shifted_response_norm_cap(cap, GadgetDigits::new(3, 1), cells),
        None
    );
}

#[test]
fn signed_values_take_the_least_two_complement_width() {
    for (abs, bytes) in [(0, 0), (1, 1), (127, 1), (128, 2), (32_767, 2), (32_768, 3)] {
        assert_eq!(signed_value_bytes(abs), bytes, "{abs}");
    }
}
