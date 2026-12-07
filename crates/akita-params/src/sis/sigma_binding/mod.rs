//! Exact-`q` certified Module-SIS binding tables for the zero-knowledge Σ protocol.
//!
//! Extension seam: zero knowledge (akita#120). Each table row is certified at the
//! exact `Q128Offset6A23801F` modulus under `Quantum169BitADPS16` (169-bit ADPS16
//! quantum LGSA) for the Σ-protocol collision radius `4 * Γ_Δ * B(D)`.

mod generated;

use super::ajtai_key::SisModulusProfileId;
use crate::zk::WhiteoutConfig;

pub use generated::{SIGMA_BINDING_TABLE_DIGEST_D7, SIGMA_BINDING_TABLE_DIGEST_D8};

/// Base-2 logarithm of the balanced radix-16 gadget used for Σ responses.
pub const SIGMA_RESPONSE_LOG_BASIS: u32 = 4;

/// Challenge ℓ₁-norm `κ₁ = 31 * 1 + 11 * 2 = 53` for the Σ protocol.
pub const SIGMA_CHALLENGE_L1_NORM: u128 = 53;

/// Exact Σ-protocol collision coefficient `L∞` radius `4 * Γ_Δ * B(D) = 8 * κ₁ * B(D)`
/// for a balanced radix-16 response with `response_digits` digits in `[-8, 7]`.
///
/// Here `B(D) = 8 * (16^D - 1) / 15` is the negative endpoint magnitude of a
/// `D`-digit balanced radix-16 integer, `κ₁ = 53`, and `Γ_Δ = 2 * κ₁ = 106`.
/// Returns `None` for `response_digits == 0` or arithmetic overflow.
#[must_use]
pub const fn sigma_binding_radius(response_digits: u32) -> Option<u128> {
    if response_digits == 0 {
        return None;
    }
    let Some(radix_pow) = 16u128.checked_pow(response_digits) else {
        return None;
    };
    // `16 ≡ 1 (mod 15)`, so `16^D - 1` is an exact multiple of 15.
    let geom_sum = (radix_pow - 1) / 15;
    let Some(endpoint_bound) = geom_sum.checked_mul(8) else {
        return None;
    };
    let Some(gamma_delta) = SIGMA_CHALLENGE_L1_NORM.checked_mul(2) else {
        return None;
    };
    let Some(four_gamma_delta) = gamma_delta.checked_mul(4) else {
        return None;
    };
    four_gamma_delta.checked_mul(endpoint_bound)
}

/// Minimum certified 1-based Module-SIS rank for a Σ-binding commitment matrix
/// of ring dimension `d` and module width `width` at `response_digits` (`7` or `8`).
///
/// Returns `None` when `width == 0`, the modulus profile or ring dimension or
/// digit depth has no certified table, or `width` exceeds the table's certified cap.
#[must_use]
pub fn sigma_binding_min_rank_for_digits(
    profile: SisModulusProfileId,
    d: usize,
    width: usize,
    response_digits: u32,
) -> Option<usize> {
    if width == 0 {
        return None;
    }
    let d_u32 = u32::try_from(d).ok()?;
    let width_u64 = u64::try_from(width).ok()?;
    let radius = sigma_binding_radius(response_digits)?;
    let (table_radius, widths) = match response_digits {
        7 => (
            generated::SIGMA_BINDING_RADIUS_D7,
            generated::sigma_binding_max_widths_d7(profile, d_u32)?,
        ),
        8 => (
            generated::SIGMA_BINDING_RADIUS_D8,
            generated::sigma_binding_max_widths_d8(profile, d_u32)?,
        ),
        _ => return None,
    };
    if radius != table_radius {
        return None;
    }
    widths
        .iter()
        .position(|&max_width| width_u64 <= max_width)
        .map(|rank_index| rank_index + 1)
}

/// Minimum certified 1-based Module-SIS rank for the default Whiteout response
/// digit depth ([`WhiteoutConfig::DEFAULT`]).
#[must_use]
pub fn sigma_binding_min_rank(
    profile: SisModulusProfileId,
    d: usize,
    width: usize,
) -> Option<usize> {
    sigma_binding_min_rank_for_digits(profile, d, width, WhiteoutConfig::DEFAULT.response_digits())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sis::balanced_digit_representable_bounds;
    use sha3::{Digest, Sha3_256};

    const PROFILE: SisModulusProfileId = SisModulusProfileId::Q128Offset6A23801F;
    const SUPPORTED_DIMS: [usize; 4] = [64, 128, 256, 512];

    #[test]
    fn csv_digests_match_embedded_constants() {
        let csv_d7 = include_bytes!(
            "../../../../akita-sis-estimator/data/sigma_binding_infinity_width_d7.csv"
        );
        let csv_d8 = include_bytes!(
            "../../../../akita-sis-estimator/data/sigma_binding_infinity_width_d8.csv"
        );
        let digest_d7: [u8; 32] = Sha3_256::digest(csv_d7).into();
        let digest_d8: [u8; 32] = Sha3_256::digest(csv_d8).into();
        assert_eq!(digest_d7, SIGMA_BINDING_TABLE_DIGEST_D7);
        assert_eq!(digest_d8, SIGMA_BINDING_TABLE_DIGEST_D8);
    }

    #[test]
    fn radius_formula_matches_certified_constants_and_balanced_bounds() {
        assert_eq!(sigma_binding_radius(0), None);
        assert_eq!(sigma_binding_radius(31), None);
        assert_eq!(sigma_binding_radius(32), None);
        assert_eq!(sigma_binding_radius(7), Some(60_702_204_224));
        assert_eq!(sigma_binding_radius(8), Some(971_235_270_976));
        assert_eq!(
            sigma_binding_radius(7),
            Some(generated::SIGMA_BINDING_RADIUS_D7)
        );
        assert_eq!(
            sigma_binding_radius(8),
            Some(generated::SIGMA_BINDING_RADIUS_D8)
        );
        for digits in 1u32..=8 {
            let (neg_endpoint, _) =
                balanced_digit_representable_bounds(SIGMA_RESPONSE_LOG_BASIS, digits as usize);
            assert_eq!(
                sigma_binding_radius(digits),
                Some(8 * SIGMA_CHALLENGE_L1_NORM * neg_endpoint)
            );
        }
    }

    #[test]
    fn rejects_zero_width_and_unsupported_axes() {
        for digits in [7u32, 8] {
            for d in SUPPORTED_DIMS {
                assert_eq!(
                    sigma_binding_min_rank_for_digits(PROFILE, d, 0, digits),
                    None
                );
                assert_eq!(
                    sigma_binding_min_rank_for_digits(
                        SisModulusProfileId::Q32Offset99,
                        d,
                        1,
                        digits
                    ),
                    None
                );
                assert_eq!(
                    sigma_binding_min_rank_for_digits(
                        SisModulusProfileId::Q64Offset59,
                        d,
                        1,
                        digits
                    ),
                    None
                );
            }
            for bad_d in [0usize, 32, 96, 1024] {
                assert_eq!(
                    sigma_binding_min_rank_for_digits(PROFILE, bad_d, 1, digits),
                    None
                );
            }
        }
        for bad_digits in [0u32, 1, 6, 9, 16] {
            assert_eq!(
                sigma_binding_min_rank_for_digits(PROFILE, 128, 1, bad_digits),
                None
            );
        }
        // Width strictly above the certified cap returns None.
        assert_eq!(
            sigma_binding_min_rank_for_digits(PROFILE, 64, 4_194_625_320, 7),
            None
        );
        assert_eq!(
            sigma_binding_min_rank_for_digits(PROFILE, 64, 11_625_583, 8),
            None
        );
    }

    #[test]
    fn min_rank_is_monotone_in_width_and_d7_never_exceeds_d8() {
        for d in SUPPORTED_DIMS {
            let w7 = generated::sigma_binding_max_widths_d7(PROFILE, d as u32).unwrap();
            let w8 = generated::sigma_binding_max_widths_d8(PROFILE, d as u32).unwrap();
            assert_eq!(w7.len(), w8.len());

            // Every rank supports at least as large a width at D=7 as at D=8,
            // and widths are non-decreasing in rank.
            for idx in 0..w7.len() {
                assert!(w7[idx] >= w8[idx], "d={d} rank={}: d7 < d8", idx + 1);
                if idx > 0 {
                    assert!(w7[idx] >= w7[idx - 1]);
                    assert!(w8[idx] >= w8[idx - 1]);
                }
            }

            // Collect boundary widths across both tables that fit in usize.
            let mut probe_widths: Vec<usize> = vec![1, 2, 3, 4, 10, 100, 10_000, 1_000_000];
            for &max_w in w7.iter().chain(w8.iter()) {
                if let Ok(w) = usize::try_from(max_w) {
                    probe_widths.push(w);
                    if let Some(next) = w.checked_add(1) {
                        probe_widths.push(next);
                    }
                }
            }
            probe_widths.sort_unstable();
            probe_widths.dedup();

            let mut prev_r7: Option<usize> = None;
            let mut prev_r8: Option<usize> = None;
            for width in probe_widths {
                let r7 = sigma_binding_min_rank_for_digits(PROFILE, d, width, 7);
                let r8 = sigma_binding_min_rank_for_digits(PROFILE, d, width, 8);
                assert_eq!(r7, sigma_binding_min_rank(PROFILE, d, width));

                if let (Some(p), Some(curr)) = (prev_r7, r7) {
                    assert!(curr >= p, "d={d} width={width}: d7 rank decreased");
                }
                if let (Some(p), Some(curr)) = (prev_r8, r8) {
                    assert!(curr >= p, "d={d} width={width}: d8 rank decreased");
                }
                if let Some(rank8) = r8 {
                    let rank7 = r7.expect("D=7 must cover every width covered by D=8");
                    assert!(
                        rank7 <= rank8,
                        "d={d} width={width}: d7 rank {rank7} > d8 rank {rank8}"
                    );
                }
                prev_r7 = r7;
                prev_r8 = r8;
            }
        }
    }
}
