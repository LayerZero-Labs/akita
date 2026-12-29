//! Public constants and integer bounds for the four-residue Gaussian transport.

mod tables;
pub use tables::{DUMMY_TEST_M_NUM, DUMMY_THRESHOLDS, LIFT_COSINES, START_CDT, TRANSPORT_M_NUM};

/// Maximum absolute coefficient of an admissible lift.
pub const LIFT_MAX_COEFF: u8 = 31;
/// Maximum modulus at every odd 128th root of unity.
pub const LIFT_OP_NORM_BOUND: u64 = 192;
/// Weak-opening collision radius relative to the response radius.
pub const WEAK_OPENING_FACTOR: u64 = 8 * LIFT_OP_NORM_BOUND;
/// Maximum payload dimension covered by the precision budget.
pub const MAX_TRANSPORT_COORDINATES: usize = 1 << 27;
/// Smallest admissible width. [`gaussian_width`] returns at least this for
/// every positive squared witness bound, so every response has `σ ≥ 4`.
pub const MIN_TRANSPORT_SIGMA: u32 = 4;
/// Largest integral width covered by transport arithmetic.
pub const MAX_TRANSPORT_SIGMA: u32 = (1 << 20) - 1;
/// Maximum absolute witness coefficient in the signed rotation windows.
pub const MAX_WITNESS_COEFF: u32 = 127;
/// Number of transport attempts per run.
pub const DEFAULT_MAX_SIGMA_ATTEMPTS: usize = 32;
/// Number of nonce trials per attempt for the one-bit work gate.
pub const MAX_ATTEMPT_NONCE_TRIALS: usize = 256;

fn ceil_sqrt_u32(square: u128) -> Option<u32> {
    let floor = square.isqrt();
    u32::try_from(floor + u128::from(floor * floor != square)).ok()
}

/// Smallest positive integer σ ≥ 4B. Requires a positive squared witness
/// bound. This ensures κ = 1/16 + ‖s‖²/σ² ≤ 1/8 for the move envelope.
#[must_use]
pub fn gaussian_width(b_sq: u128) -> Option<u32> {
    ceil_sqrt_u32(b_sq.checked_mul(16)?).filter(|&sigma| sigma > 0)
}

/// Squared response radius H_z for the full payload, including public coordinates.
#[must_use]
pub fn z_l2_sq_bound(sigma: u32, n: usize) -> Option<u128> {
    if sigma == 0 || n == 0 {
        return None;
    }
    // With n at most 64 bits the entire parenthesis fits in 65 bits.
    let n = n as u128;
    u128::from(sigma)
        .pow(2)
        .checked_mul(n + 2 * (89 * n).isqrt() + 180)
}

/// Response coefficient cap β_∞ with tail probability at most 2^-40.
#[must_use]
pub fn z_linf_bound(sigma: u32, n: usize) -> Option<u32> {
    if sigma == 0 || n == 0 {
        return None;
    }
    // Compute ceil(log2(2n)) without doubling n. Since 355/256 > 2 ln 2,
    // the union bound over both signs of every coordinate gives the target.
    let log_2n = 1 + usize::BITS - (n - 1).leading_zeros();
    let numerator = u128::from(sigma).pow(2) * 355 * u128::from(40 + log_2n);
    ceil_sqrt_u32(numerator.div_ceil(256))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    #[test]
    fn transport_constants_match_certified_generator() {
        let script = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../scripts/transport_constants.py"
        );
        let output = match Command::new("python3").arg(script).output() {
            Ok(output) => output,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                eprintln!("skipping the transport table check: python3 is not on PATH");
                return;
            }
            Err(error) => panic!("cannot run python3: {error}"),
        };
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            String::from_utf8(output.stdout).unwrap(),
            include_str!("transport/tables.rs")
        );
    }

    #[test]
    fn coefficient_cap_changes_after_a_power_of_two() {
        let sigma = 256;
        let n = 1 << 16;
        let cap = z_linf_bound(sigma, n).unwrap();
        assert_eq!(z_linf_bound(sigma, n - 1), Some(cap));
        let next = z_linf_bound(sigma, n + 1).unwrap();
        assert!(next > cap);
        assert_eq!(z_linf_bound(sigma, 2 * n), Some(next));
    }

    #[test]
    fn integer_caps_round_outward() {
        assert_eq!(gaussian_width(1), Some(MIN_TRANSPORT_SIGMA));
        assert_eq!(gaussian_width(2), Some(6));
        assert_eq!(gaussian_width(0), None);
        assert_eq!(gaussian_width(u128::MAX), None);
        assert_eq!(gaussian_width(1 << 60), None);
        assert_eq!(z_l2_sq_bound(4, 1), Some(3184));
        assert_eq!(z_linf_bound(4, 1), Some(31));
        assert_eq!(z_linf_bound(24_172, 1 << 27), Some(234_727));
        assert_eq!(z_l2_sq_bound(24_172, 1 << 27), Some(78_549_306_576_273_664));
        assert_eq!(z_l2_sq_bound(1, 0), None);
        assert_eq!(z_linf_bound(1, 0), None);
        assert_eq!(z_linf_bound(u32::MAX, 1), None);
    }
}
