//! Statistical-hiding randomness sizing for commitment images.

use crate::{CommittedGroupParams, GroupOpenPhaseParams, SisModulusProfileId};
use akita_error::{checked, AkitaError};

/// Statistical security parameter λ for the leftover hash lemma.
pub const HIDING_SECURITY_BITS: usize = 128;

/// Slack bits added on top of `2λ` when sizing hiding randomness.
const HIDING_SLACK_BITS: usize = 8;

/// Further outputs hidden by the same randomness as the commitment image.
///
/// Every caller must select a variant explicitly. There is no default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HiddenRows {
    /// Only the published commitment image is hidden.
    None,
    /// `count` additional rows on the randomness columns, each reduced to
    /// stride component zero with 64 base-field output coefficients (`1` for
    /// base-field claims, `2` for quadratic extensions).
    StrideZero(usize),
}

impl HiddenRows {
    /// Additional matrix rows that must be available in the public prefix.
    #[must_use]
    pub const fn rows(self) -> usize {
        match self {
            Self::None => 0,
            Self::StrideZero(count) => count,
        }
    }

    /// Additional output coefficients the randomness must hide.
    #[must_use]
    pub const fn coefficients(self) -> usize {
        match self {
            Self::None => 0,
            Self::StrideZero(count) => count.saturating_mul(64),
        }
    }
}

/// Published image and further outputs hidden by one randomness vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HiddenImage {
    /// Published image rank (output ring elements).
    pub rows: usize,
    /// Ring dimension of the image and of each randomness column.
    pub ring_dim: usize,
    /// Field modulus profile of the image coefficients.
    pub modulus: SisModulusProfileId,
    /// Further outputs the same randomness must hide.
    pub hidden: HiddenRows,
}

/// Uniform balanced alphabet `[-2^(log_basis-1), 2^(log_basis-1) - 1]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DigitAlphabet {
    /// Base-two logarithm of the digit base.
    pub log_basis: u32,
}

/// Fewest whole blinding ring columns whose entropy is at least
/// `(image.rows * image.ring_dim + image.hidden.coefficients()) * ceil(log₂ q)
/// + 2λ + 8` bits.
///
/// Each column contains `image.ring_dim` independent uniform digits from
/// `alphabet`. Each commitment slice draws its own randomness of this size.
///
/// Two-universality requires every nonzero digit-ring difference to be a
/// unit. For the profile's prime `q ≡ 2k + 1 (mod 4k)`, Lyubashevsky–Seiler
/// Corollary 1.2 applies when the ring dimension and `k > 1` are powers of
/// two, the dimension is at least `k`, and the largest coefficient difference
/// `2^log_basis - 1` is strictly below `q^(1/k) / sqrt(k)`.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidSetup`] when the dimension or digit alphabet
/// fails the short-difference prerequisite, [`HiddenRows::StrideZero`] is
/// paired with `ring_dim < 64`, `log_basis` is outside `1..=8`, or the size
/// overflows.
pub fn blinding_cols_for(image: HiddenImage, alphabet: DigitAlphabet) -> Result<usize, AkitaError> {
    if !(1..=8).contains(&alphabet.log_basis) {
        return Err(AkitaError::InvalidSetup(
            "hiding randomness needs log_basis in 1..=8".into(),
        ));
    }
    let q = image.modulus.modulus();
    // Q32 and Q64 are 5 mod 8 (k = 2). Q128Offset6A23801F is 33 mod 64 (k = 16).
    let k: u128 = match image.modulus {
        SisModulusProfileId::Q32Offset99 | SisModulusProfileId::Q64Offset59 => 2,
        SisModulusProfileId::Q128Offset6A23801F => 16,
    };
    if !image.ring_dim.is_power_of_two() || (image.ring_dim as u128) < k {
        return Err(AkitaError::InvalidSetup(format!(
            "LS18 hiding requires a power-of-two ring dimension at least {k} for {}",
            image.modulus.name(),
        )));
    }
    let max_difference = (1u128 << alphabet.log_basis) - 1;
    // Compare (sqrt(k) * max_difference)^k = (k * max_difference^2)^(k/2) with q
    // using checked u128 arithmetic. If the power overflows u128, it exceeds q.
    let short_difference = k
        .checked_mul(max_difference)
        .and_then(|v| v.checked_mul(max_difference))
        .and_then(|v| v.checked_pow((k / 2) as u32))
        .is_some_and(|power| power < q);
    if !short_difference {
        return Err(AkitaError::InvalidSetup(format!(
            "digit difference {max_difference} fails the strict LS18 short-unit bound for {}",
            image.modulus.name(),
        )));
    }
    if let HiddenRows::StrideZero(count) = image.hidden {
        if count == 0 {
            return Err(AkitaError::InvalidSetup(
                "StrideZero hiding requires at least one row".into(),
            ));
        }
        if image.ring_dim < 64 {
            return Err(AkitaError::InvalidSetup(format!(
                "StrideZero hiding requires ring dimension at least 64, got {}",
                image.ring_dim,
            )));
        }
    }
    let overflow = || AkitaError::InvalidSetup("hiding randomness size overflows usize".into());
    let coefficients = checked::mul_add(image.rows, image.ring_dim, image.hidden.coefficients())
        .ok_or_else(overflow)?;
    // Benchmark-only salt modes for the Whiteout paper's comparison of statistical and
    // computational hiding. They exist only in builds with `--cfg akita_bench_salt_modes`,
    // and the `none` mode is not hiding.
    #[cfg(akita_bench_salt_modes)]
    match std::env::var("AKITA_ZK_SALT").as_deref() {
        Ok("none") => return Ok(usize::from(matches!(image.hidden, HiddenRows::StrideZero(_)))),
        Ok("mlwe") => {
            return Ok(mlwe_salt_cols(
                coefficients,
                image.ring_dim,
                alphabet.log_basis,
                image.modulus.field_bits() as usize,
            ))
        }
        _ => {}
    }
    let needed = checked::mul_add(
        coefficients,
        image.modulus.field_bits() as usize,
        2 * HIDING_SECURITY_BITS + HIDING_SLACK_BITS,
    )
    .ok_or_else(overflow)?;
    let per_column =
        checked::product([image.ring_dim, alphabet.log_basis as usize]).ok_or_else(overflow)?;
    let cols = checked::div_ceil(needed, per_column).ok_or_else(overflow)?;
    #[cfg(akita_bench_salt_modes)]
    if std::env::var_os("AKITA_ZK_SALT_LOG").is_some() {
        let mlwe = mlwe_salt_cols(coefficients, image.ring_dim, alphabet.log_basis, image.modulus.field_bits() as usize);
        eprintln!("SALT rows={} d={} hidden={} b={} lhl={} mlwe={}", image.rows, image.ring_dim, image.hidden.coefficients(), alphabet.log_basis, cols, mlwe);
    }
    Ok(cols)
}

/// Hiding-randomness columns of every B slice of `group`'s commitment.
///
/// The randomness hides one slice image and is drawn from the open alphabet
/// of the opening that consumes the commitment, the alphabet that level's
/// range check proves.
///
/// # Errors
///
/// Returns the sizing errors of [`blinding_cols_for`].
pub fn outer_blinding_cols(group: &GroupOpenPhaseParams) -> Result<usize, AkitaError> {
    let outer = &group.profile.outer.matrix;
    blinding_cols_for(
        HiddenImage {
            rows: outer.output_rank(),
            ring_dim: outer.ring_dimension(),
            modulus: outer.sis_modulus_profile(),
            hidden: HiddenRows::None,
        },
        DigitAlphabet {
            log_basis: group.opening.log_basis_open,
        },
    )
}

/// Hiding-randomness columns of the D image `params`' level makes, drawn from
/// that level's open alphabet.
///
/// # Errors
///
/// Returns the sizing errors of [`blinding_cols_for`].
pub fn eval_blinding_cols(params: &CommittedGroupParams) -> Result<usize, AkitaError> {
    params.validate_group_topology()?;
    let open = params.open();
    blinding_cols_for(
        HiddenImage {
            rows: open.matrix.output_rank(),
            ring_dim: open.matrix.ring_dimension(),
            modulus: open.matrix.sis_modulus_profile(),
            hidden: HiddenRows::None,
        },
        DigitAlphabet {
            log_basis: open.digits.log_basis,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blinding_cols_match_the_headline_sizes() {
        // Pad commitment: rank 3 over R_256 plus the 64-coefficient row L.
        // Residual commitment: the same published image without row L.
        let pad = HiddenImage {
            rows: 3,
            ring_dim: 256,
            modulus: SisModulusProfileId::Q128Offset6A23801F,
            hidden: HiddenRows::StrideZero(1),
        };
        let residual = HiddenImage {
            hidden: HiddenRows::None,
            ..pad
        };
        let alphabet = DigitAlphabet { log_basis: 4 };
        assert_eq!(blinding_cols_for(pad, alphabet).unwrap(), 105);
        assert_eq!(blinding_cols_for(residual, alphabet).unwrap(), 97);

        // Residual commitment over R_512 at rank 2 (minimum residual rank):
        // (2 * 512 * 128 + 264) / (512 * 4) = ceil(131336 / 2048) = 65 columns.
        // With StrideZero (+64 coeffs): ceil(139528 / 2048) = 69 columns.
        let residual_512 = HiddenImage {
            rows: 2,
            ring_dim: 512,
            modulus: SisModulusProfileId::Q128Offset6A23801F,
            hidden: HiddenRows::None,
        };
        assert_eq!(blinding_cols_for(residual_512, alphabet).unwrap(), 65);
        assert_eq!(
            blinding_cols_for(
                HiddenImage {
                    hidden: HiddenRows::StrideZero(1),
                    ..residual_512
                },
                alphabet,
            )
            .unwrap(),
            69
        );
    }

    #[test]
    fn pad_sizing_includes_the_stride_zero_image() {
        let pad = HiddenImage {
            rows: 8,
            ring_dim: 128,
            modulus: SisModulusProfileId::Q128Offset6A23801F,
            hidden: HiddenRows::StrideZero(1),
        };
        let alphabet = DigitAlphabet { log_basis: 4 };
        assert_eq!(blinding_cols_for(pad, alphabet).unwrap(), 273);
        assert_eq!(
            blinding_cols_for(HiddenImage { rows: 9, ..pad }, alphabet).unwrap(),
            305
        );
        assert_eq!(
            blinding_cols_for(
                HiddenImage {
                    hidden: HiddenRows::None,
                    ..pad
                },
                alphabet,
            )
            .unwrap(),
            257
        );
    }

    #[test]
    fn headline_slice_needs_forty_five_columns() {
        let image = HiddenImage {
            rows: 1,
            ring_dim: 64,
            modulus: SisModulusProfileId::Q128Offset6A23801F,
            hidden: HiddenRows::None,
        };
        assert_eq!(
            blinding_cols_for(image, DigitAlphabet { log_basis: 3 }).unwrap(),
            45
        );
    }

    #[test]
    fn sizing_is_minimal_for_every_profile_and_alphabet() {
        for (modulus, max_log_basis) in [
            (SisModulusProfileId::Q32Offset99, 8),
            (SisModulusProfileId::Q64Offset59, 8),
            (SisModulusProfileId::Q128Offset6A23801F, 6),
        ] {
            for (hidden, extra) in [
                (HiddenRows::None, 0),
                (HiddenRows::StrideZero(1), 64),
                (HiddenRows::StrideZero(2), 128),
            ] {
                for ring_dim in [64, 128, 256, 512] {
                    for rows in [0, 1, 3, 8] {
                        for log_basis in 1..=max_log_basis {
                            let columns = blinding_cols_for(
                                HiddenImage {
                                    rows,
                                    ring_dim,
                                    modulus,
                                    hidden,
                                },
                                DigitAlphabet { log_basis },
                            )
                            .unwrap();
                            let field_bits = u128::BITS - (modulus.modulus() - 1).leading_zeros();
                            let need = (rows * ring_dim + extra) as u128 * u128::from(field_bits)
                                + 2 * 128
                                + 8;
                            let per_column = ring_dim as u128 * u128::from(log_basis);
                            assert!(columns as u128 * per_column >= need);
                            assert!((columns - 1) as u128 * per_column < need);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn q128_short_difference_bound_includes_radix_64() {
        let image = HiddenImage {
            rows: 1,
            ring_dim: 64,
            modulus: SisModulusProfileId::Q128Offset6A23801F,
            hidden: HiddenRows::None,
        };
        for log_basis in [3, 4, 6] {
            assert!(blinding_cols_for(image, DigitAlphabet { log_basis }).is_ok());
        }
        for log_basis in [7, 8] {
            assert!(matches!(
                blinding_cols_for(image, DigitAlphabet { log_basis }),
                Err(AkitaError::InvalidSetup(message)) if message.contains("LS18 short-unit bound")
            ));
        }
        for ring_dim in [8, 48] {
            assert!(matches!(
                blinding_cols_for(HiddenImage { ring_dim, ..image }, DigitAlphabet { log_basis: 4 }),
                Err(AkitaError::InvalidSetup(message)) if message.contains("power-of-two ring dimension")
            ));
        }
    }

    #[test]
    fn rejects_invalid_dimensions_alphabets_and_overflow() {
        let image = HiddenImage {
            rows: 1,
            ring_dim: 64,
            modulus: SisModulusProfileId::Q64Offset59,
            hidden: HiddenRows::None,
        };
        let alphabet = DigitAlphabet { log_basis: 4 };
        for log_basis in [0, 9, u32::MAX] {
            assert!(blinding_cols_for(image, DigitAlphabet { log_basis }).is_err());
        }
        assert!(blinding_cols_for(
            HiddenImage {
                ring_dim: 0,
                ..image
            },
            alphabet
        )
        .is_err());
        assert!(matches!(
            blinding_cols_for(
                HiddenImage {
                    rows: usize::MAX,
                    ..image
                },
                alphabet,
            ),
            Err(AkitaError::InvalidSetup(message)) if message.contains("overflows usize")
        ));
    }

    #[test]
    fn q64_ext2_stride_zero_two_hides_128_base_coefficients() {
        let image = HiddenImage {
            rows: 2,
            ring_dim: 256,
            modulus: SisModulusProfileId::Q64Offset59,
            hidden: HiddenRows::StrideZero(2),
        };
        let alphabet = DigitAlphabet { log_basis: 4 };
        // (2 * 256 + 128) * 64 + 264 = 41_224 bits; 41_224 / (256 * 4) = 40.26 -> 41 cols.
        assert_eq!(image.hidden.rows(), 2);
        assert_eq!(image.hidden.coefficients(), 128);
        assert_eq!(blinding_cols_for(image, alphabet).unwrap(), 41);

        assert!(blinding_cols_for(
            HiddenImage {
                hidden: HiddenRows::StrideZero(0),
                ..image
            },
            alphabet,
        )
        .is_err());
        assert!(blinding_cols_for(
            HiddenImage {
                ring_dim: 32,
                ..image
            },
            alphabet,
        )
        .is_err());
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod sizing_tests;

#[cfg(akita_bench_salt_modes)]
/// ADPS16 primal-uSVP estimate (quantum Core-SVP, 0.265 beta >= 128) for an MLWE salt
/// `r = (secret, error)` hiding `m` output coefficients: error of length `m`, secret of
/// the fewest whole ring columns that resists the primal attack. Coefficients are
/// uniform in the balanced `log_basis`-bit alphabet.
fn mlwe_salt_cols(m: usize, ring_dim: usize, log_basis: u32, logq: usize) -> usize {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<HashMap<(usize, usize, u32, usize), usize>>> = OnceLock::new();
    let key = (m, ring_dim, log_basis, logq);
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(&cols) = cache.lock().unwrap().get(&key) {
        return cols;
    }
    let k = (1u64 << log_basis) as f64;
    let sigma = ((k * k - 1.0) / 12.0).sqrt();
    let target = (128.0f64 / 0.265).ceil() as usize;
    let mut n = ring_dim;
    while mlwe_beta(n, m.max(1), logq as f64, sigma) < target {
        n += ring_dim;
    }
    let cols = (n + m).div_ceil(ring_dim);
    cache.lock().unwrap().insert(key, cols);
    cols
}

#[cfg(akita_bench_salt_modes)]
fn mlwe_delta(b: f64) -> f64 {
    use std::f64::consts::{E, PI};
    ((PI * b).powf(1.0 / b) * b / (2.0 * PI * E)).powf(1.0 / (2.0 * (b - 1.0)))
}

#[cfg(akita_bench_salt_modes)]
fn mlwe_beta(n: usize, m_max: usize, logq: f64, sigma: f64) -> usize {
    let mut best = usize::MAX;
    let step = (m_max / 256).max(1);
    let mut m = 1;
    while m <= m_max {
        let d = (n + m + 1) as f64;
        let logdet = m as f64 * logq;
        let mut b = 50usize;
        while (b as f64) < d && b < 2000 {
            let bf = b as f64;
            if (sigma * bf.sqrt()).log2() <= (2.0 * bf - d - 1.0) * mlwe_delta(bf).log2() + logdet / d {
                best = best.min(b);
                break;
            }
            b += 1;
        }
        m += step;
    }
    best
}
