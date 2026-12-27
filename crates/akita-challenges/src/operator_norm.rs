//! Certified operator-norm filters for signed-sparse fold challenges.
//!
//! A filter keeps the challenges of one fixed-weight shell whose negacyclic
//! operator norm is at most a threshold, so a collision argument may bound a
//! challenge by that threshold instead of its ℓ1 norm. The price is a smaller
//! challenge set. Each row of [`OPERATOR_NORM_CERTIFICATES`] pairs one filter
//! with the offline certificate under `scripts/operator_norm/` that
//! lower-bounds its accepted set, and with the rates that size its candidate
//! pool. Adding a filter is adding a row with its evidence.

use crate::SparseChallengeConfig;
use akita_error::AkitaError;

#[cfg(feature = "projected-l2")]
mod pool_exhaustion_table;
#[cfg(feature = "projected-l2")]
mod projected_l2;

/// D=64 exact shell used by the selective-L2 operator-norm route.
///
/// The raw family has about 130.15 bits of support. The independently checked
/// fixed-point certificate retains 128.062439 bits inside the strict runtime
/// threshold 18 predicate.
pub const D64_L2_OP_NORM_PM1_COUNT: usize = 31;
pub const D64_L2_OP_NORM_PM2_COUNT: usize = 11;

/// D=128 selective-L2 route reuses the production `(31, 0)` shell.
pub const D128_L2_OP_NORM_PM1_COUNT: usize = 31;
pub const D128_L2_OP_NORM_PM2_COUNT: usize = 0;

/// Exact challenge config paired with
/// [`OperatorNormRejection::D64_SELECTIVE_L2`].
pub const D64_SELECTIVE_L2_CHALLENGE_CONFIG: SparseChallengeConfig = SparseChallengeConfig {
    count_pm1: D64_L2_OP_NORM_PM1_COUNT,
    count_pm2: D64_L2_OP_NORM_PM2_COUNT,
};

/// Exact challenge config paired with
/// [`OperatorNormRejection::D128_SELECTIVE_L2`].
pub const D128_SELECTIVE_L2_CHALLENGE_CONFIG: SparseChallengeConfig = SparseChallengeConfig {
    count_pm1: D128_L2_OP_NORM_PM1_COUNT,
    count_pm2: D128_L2_OP_NORM_PM2_COUNT,
};

/// Verifier-enforced operator-norm rejection policy of one certified filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OperatorNormRejection {
    /// Strict certified predicate threshold used by prover and verifier.
    pub threshold: u32,
    /// Fractional bits used by the certified fixed-point predicate.
    pub fractional_bits: u32,
    /// Certified upper bound on each fixed-point root-coordinate error.
    pub root_coordinate_error_units: u32,
    /// Fixed-point distance below `threshold` of the certified true-norm subset.
    pub rounding_margin_units: u32,
}

impl OperatorNormRejection {
    /// D=64 selective-L2 policy. Its support certificate is
    /// `scripts/operator_norm/d64/cert_d64_a31_b11_gamma18.json`.
    pub const D64_SELECTIVE_L2: Self = Self {
        threshold: 18,
        fractional_bits: 48,
        root_coordinate_error_units: 4,
        rounding_margin_units: 600,
    };

    /// D=128 selective-L2 policy. Its support certificate is
    /// `scripts/operator_norm/d128/cert_d128_w31_gamma13.json`.
    pub const D128_SELECTIVE_L2: Self = Self {
        threshold: 13,
        fractional_bits: 48,
        root_coordinate_error_units: 4,
        rounding_margin_units: 351,
    };

    /// The certificate row covering exactly this policy and challenge family.
    pub(crate) fn certificate(
        self,
        ring_d: usize,
        config: &SparseChallengeConfig,
    ) -> Result<&'static OperatorNormCertificate, AkitaError> {
        OPERATOR_NORM_CERTIFICATES
            .iter()
            .find(|row| {
                row.rejection == self && row.ring_dimension == ring_d && row.config == *config
            })
            .ok_or_else(|| {
                AkitaError::InvalidSetup(
                    "unsupported operator-norm rejection policy or challenge family".into(),
                )
            })
    }
}

/// What selects a certified filter.
///
/// Extension seam: projected L2 norm check (#538). A certificate that only
/// the opt-in norm check may select appends a variant here, so the
/// selective-L2 route never draws under its row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OperatorNormSelection {
    /// Every fold on the selective-L2 route at the row's ring dimension.
    SelectiveL2,
    /// Only a family built with the row's rejection: the family a
    /// projected-L2 level draws under its challenge filter
    /// ([`crate::FoldChallengeDistribution::projected_l2_operator_norm_rejection`]).
    #[cfg(feature = "projected-l2")]
    ProjectedL2,
}

/// How a filter's fixed-point root table is built. A table entry decides
/// which challenges the filter accepts, so a row keeps the construction its
/// certificate was checked against.
///
/// Extension seam: projected L2 norm check (#538). A row added for the
/// opt-in norm check may name another construction; it appends a variant
/// here and builds its table through `OpNormTable::from_base_tables`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RootRounding {
    /// Round the interval enclosure of each signed root coordinate to its
    /// floor midpoint.
    SignedEnclosure,
    /// Take the `SignedEnclosure` entries of the first quadrant and obtain
    /// every other entry by reflecting one of them, so that the predicate is
    /// exactly invariant under `x -> x^j` for odd `j`.
    #[cfg(feature = "projected-l2")]
    Reflected,
}

/// Lower bounds used to size an operator-norm candidate pool.
///
/// `accept` is a rational `u / v` for the probability that one candidate is
/// accepted: the exact in-range rate times a sizing predicate rate below a
/// measured rate, both stated at each row. It is an estimate, not a proven
/// bound; the certificate proves only a lower combined rate. `fail_bits` is a
/// rational lower bound on `-log2(1 - u / v)`. A wrong rate changes only how
/// often an honest message exhausts its pool, never which challenges are
/// accepted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PoolRates {
    pub(crate) accept: (u128, u128),
    pub(crate) fail_bits: (u128, u128),
}

/// One certified operator-norm filter: the exact family it covers, the
/// runtime predicate, and what its certificate proves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct OperatorNormCertificate {
    pub(crate) ring_dimension: usize,
    pub(crate) config: SparseChallengeConfig,
    pub(crate) rejection: OperatorNormRejection,
    pub(crate) selection: OperatorNormSelection,
    pub(crate) root_rounding: RootRounding,
    pub(crate) pool: PoolRates,
    /// `floor(log2)` of the accepted-set size the certificate proves. Fold
    /// grinding prices each challenge as uniform on a set of this size.
    pub(crate) accepted_set_bits: u32,
    /// Exhaustion bounds of this row's pools at the certified rate.
    #[cfg(feature = "projected-l2")]
    pub(crate) pool_exhaustion: PoolExhaustionTable,
}

/// Upper bounds on the probability that one message exhausts its pool, at the
/// certified rate `p0·N_raw/2^K` of the row's certificate: entry `W - 1` is
/// `(B, ρ)` with `B` the pool the sampler sizes for `W` challenges and `ρ` a
/// bound on `P[Bin(B, p0·N_raw/2^K) < W]` in units of `2^-64`, rounded up. The
/// table ends at the largest `W` whose bound is within the projected L2 norm
/// check's margin `m(1)`; `scripts/operator_norm/pool_exhaustion_tables.py`
/// generates it from the certificate files with exact arithmetic.
#[cfg(feature = "projected-l2")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PoolExhaustionTable(pub(crate) &'static [(u32, u64)]);

#[cfg(feature = "projected-l2")]
impl PoolExhaustionTable {
    /// The bound for `count` challenges drawn from a pool of `pool`
    /// candidates.
    ///
    /// # Errors
    ///
    /// [`AkitaError::UnsupportedSchedule`] when `count` is past the table, and
    /// [`AkitaError::Internal`] when the table's pool is not `pool`.
    pub(crate) fn bound(self, count: usize, pool: usize) -> Result<u64, AkitaError> {
        let (table_pool, bound) = count
            .checked_sub(1)
            .and_then(|index| self.0.get(index))
            .copied()
            .ok_or_else(|| {
                AkitaError::UnsupportedSchedule(format!(
                    "a filtered draw of {count} challenges has no exhaustion bound within the \
                     completeness margin"
                ))
            })?;
        if usize::try_from(table_pool).ok() != Some(pool) {
            return Err(AkitaError::Internal(
                "the pool-exhaustion table's pool disagrees with the sampler's".into(),
            ));
        }
        Ok(bound)
    }
}

/// Every certified filter. The fold draw absorbs no payload, so the rows a
/// schedule can select are bound by `akita_transcript::PROTOCOL_VERSION`.
pub(crate) const OPERATOR_NORM_CERTIFICATES: &[OperatorNormCertificate] = &[
    // In-range rate 0.5557, sizing predicate rate 0.65 (about 3.7 standard
    // errors below the 0.6623 measured on 20,000 draws). The certificate
    // retains 2^128.062 accepted challenges, a combined rate of at least
    // 0.1305.
    OperatorNormCertificate {
        ring_dimension: 64,
        config: D64_SELECTIVE_L2_CHALLENGE_CONFIG,
        rejection: OperatorNormRejection::D64_SELECTIVE_L2,
        selection: OperatorNormSelection::SelectiveL2,
        root_rounding: RootRounding::SignedEnclosure,
        pool: PoolRates {
            accept: (3611, 10_000),
            fail_bits: (64, 100),
        },
        accepted_set_bits: 128,
        #[cfg(feature = "projected-l2")]
        pool_exhaustion: pool_exhaustion_table::D64,
    },
    // In-range rate 0.7692, sizing predicate rate 0.78 (about 3.8 standard
    // errors below the 0.7908 measured on 20,000 draws). The certificate
    // retains 2^128.563 accepted challenges, a combined rate of at least
    // 0.3694.
    OperatorNormCertificate {
        ring_dimension: 128,
        config: D128_SELECTIVE_L2_CHALLENGE_CONFIG,
        rejection: OperatorNormRejection::D128_SELECTIVE_L2,
        selection: OperatorNormSelection::SelectiveL2,
        root_rounding: RootRounding::SignedEnclosure,
        pool: PoolRates {
            accept: (5999, 10_000),
            fail_bits: (132, 100),
        },
        accepted_set_bits: 128,
        #[cfg(feature = "projected-l2")]
        pool_exhaustion: pool_exhaustion_table::D128,
    },
    #[cfg(feature = "projected-l2")]
    projected_l2::D256_CERTIFICATE,
    #[cfg(feature = "projected-l2")]
    projected_l2::D512_CERTIFICATE,
];

fn selective_l2_certificate(ring_d: usize) -> Option<&'static OperatorNormCertificate> {
    OPERATOR_NORM_CERTIFICATES.iter().find(|row| {
        row.selection == OperatorNormSelection::SelectiveL2 && row.ring_dimension == ring_d
    })
}

/// Challenge family selected by a certified selective-L2 route.
#[inline]
#[must_use]
pub fn selective_l2_challenge_config(ring_d: usize) -> Option<SparseChallengeConfig> {
    selective_l2_certificate(ring_d).map(|row| row.config)
}

/// Rejection policy selected by a certified selective-L2 schedule, if any.
#[inline]
#[must_use]
pub fn selective_l2_operator_norm_rejection(
    ring_d: usize,
    config: &SparseChallengeConfig,
) -> Option<OperatorNormRejection> {
    selective_l2_certificate(ring_d)
        .filter(|row| row.config == *config)
        .map(|row| row.rejection)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Certificate of each row, under `scripts/operator_norm/`.
    const CERTIFICATE_FILES: [&str; OPERATOR_NORM_CERTIFICATES.len()] = [
        "d64/cert_d64_a31_b11_gamma18.json",
        "d128/cert_d128_w31_gamma13.json",
        #[cfg(feature = "projected-l2")]
        "d256/cert_d256_w23_gamma11.json",
        #[cfg(feature = "projected-l2")]
        "d512/cert_d512_w19_gamma11.json",
    ];

    /// The exact checkers under `scripts/operator_norm/` prove each file's
    /// statement; this pins every row to the statement its file makes.
    #[test]
    fn certificate_rows_match_the_shipped_certificates() {
        // Lookups take the first matching row, by family or by route and
        // dimension, so neither key may repeat.
        for (index, row) in OPERATOR_NORM_CERTIFICATES.iter().enumerate() {
            for other in &OPERATOR_NORM_CERTIFICATES[index + 1..] {
                assert_ne!(
                    (other.ring_dimension, other.config),
                    (row.ring_dimension, row.config)
                );
                assert_ne!(
                    (other.selection, other.ring_dimension),
                    (row.selection, row.ring_dimension)
                );
            }
        }
        for (row, file) in OPERATOR_NORM_CERTIFICATES.iter().zip(CERTIFICATE_FILES) {
            let path = format!(
                "{}/../../scripts/operator_norm/{file}",
                env!("CARGO_MANIFEST_DIR")
            );
            let certificate: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(&path).expect(&path)).unwrap();
            let integer = |section: &str, key: &str| {
                certificate[section][key]
                    .as_u64()
                    .unwrap_or_else(|| panic!("{file}: {section}.{key}"))
            };
            assert_eq!(integer("params", "d"), row.ring_dimension as u64, "{file}");
            assert_eq!(
                integer("params", "a_mag1"),
                row.config.count_pm1 as u64,
                "{file}"
            );
            assert_eq!(
                integer("params", "b_mag2"),
                row.config.count_pm2 as u64,
                "{file}"
            );
            assert_eq!(
                integer("params", "lambda_bits"),
                u64::from(row.accepted_set_bits),
                "{file}"
            );
            let containment = "fixed_point_containment";
            assert_eq!(
                OperatorNormRejection {
                    threshold: integer(containment, "runtime_strict_threshold") as u32,
                    fractional_bits: integer(containment, "fractional_bits") as u32,
                    root_coordinate_error_units: integer(containment, "root_coordinate_error_units")
                        as u32,
                    rounding_margin_units: integer(containment, "rounding_margin_units") as u32,
                },
                row.rejection,
                "{file}"
            );
        }
    }

    /// Each exhaustion-table entry is at the pool the sampler sizes for its
    /// count, and a count past a row's table has no bound.
    #[cfg(feature = "projected-l2")]
    #[test]
    fn pool_exhaustion_tables_are_at_the_sampler_pools() {
        use crate::sampler::SparseChallengeShell;

        for row in OPERATOR_NORM_CERTIFICATES {
            let shell =
                SparseChallengeShell::new(row.ring_dimension, &row.config, Some(row.rejection))
                    .unwrap();
            for (index, &(pool, bound)) in row.pool_exhaustion.0.iter().enumerate() {
                let stream = shell.stream(index + 1).unwrap();
                assert_eq!(
                    stream.candidates(),
                    pool as usize,
                    "D{}",
                    row.ring_dimension
                );
                assert_eq!(stream.exhaustion_bound(), Ok(bound));
            }
            let past = shell.stream(row.pool_exhaustion.0.len() + 1).unwrap();
            assert!(matches!(
                past.exhaustion_bound(),
                Err(AkitaError::UnsupportedSchedule(_))
            ));
        }
    }

    #[cfg(feature = "projected-l2")]
    #[test]
    fn an_exhaustion_table_pool_other_than_the_samplers_is_internal() {
        assert_eq!(PoolExhaustionTable(&[(4, 1)]).bound(1, 4), Ok(1));
        assert!(matches!(
            PoolExhaustionTable(&[(4, 1)]).bound(1, 5),
            Err(AkitaError::Internal(_))
        ));
    }

    #[test]
    fn selective_l2_operator_norm_policies_are_dimension_and_family_typed() {
        let d64 = D64_SELECTIVE_L2_CHALLENGE_CONFIG;
        let d128 = D128_SELECTIVE_L2_CHALLENGE_CONFIG;
        assert_eq!(selective_l2_challenge_config(64), Some(d64));
        assert_eq!(selective_l2_challenge_config(128), Some(d128));
        assert_eq!(selective_l2_challenge_config(256), None);
        assert_eq!(
            selective_l2_operator_norm_rejection(64, &d64),
            Some(OperatorNormRejection::D64_SELECTIVE_L2)
        );
        assert_eq!(
            selective_l2_operator_norm_rejection(128, &d128),
            Some(OperatorNormRejection::D128_SELECTIVE_L2)
        );
        assert!(selective_l2_operator_norm_rejection(64, &d128).is_none());
        assert!(selective_l2_operator_norm_rejection(128, &d64).is_none());
        assert!(OperatorNormRejection::D128_SELECTIVE_L2
            .certificate(128, &SparseChallengeConfig::pm1_only(30))
            .is_err());
        assert!(OperatorNormRejection::D128_SELECTIVE_L2
            .certificate(64, &d64)
            .is_err());
    }
}
