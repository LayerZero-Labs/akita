//! Certified filters for the production shells at ring dimensions 256 and
//! 512, for the projected L2 norm check.
//!
//! No schedule selects these rows: a fold challenge family draws under one
//! only when it is built with the row's rejection, and the selective-L2 route
//! at these dimensions keeps the unfiltered shell. Both thresholds are 11,
//! against ℓ1 norms 23 and 19.

use super::{
    OperatorNormCertificate, OperatorNormRejection, OperatorNormSelection, PoolRates, RootRounding,
};
use crate::SparseChallengeConfig;

impl OperatorNormRejection {
    /// D=256 policy for the production `(23, 0)` shell. Its support
    /// certificate is `scripts/operator_norm/d256/cert_d256_w23_gamma11.json`.
    pub const D256_PROJECTED_L2: Self = Self {
        threshold: 11,
        fractional_bits: 48,
        root_coordinate_error_units: 4,
        rounding_margin_units: 261,
    };

    /// D=512 policy for the production `(19, 0)` shell. Its support
    /// certificate is `scripts/operator_norm/d512/cert_d512_w19_gamma11.json`.
    pub const D512_PROJECTED_L2: Self = Self {
        threshold: 11,
        fractional_bits: 48,
        root_coordinate_error_units: 4,
        rounding_margin_units: 215,
    };
}

/// In-range rate 0.5277, sizing predicate rate 0.56 (measured 0.5714 on 2^22
/// draws, standard error 0.0002). The certificate retains 2^129.08 of the
/// 2^131.08 shell elements, a combined rate of at least 0.1322.
pub(super) const D256_CERTIFICATE: OperatorNormCertificate = OperatorNormCertificate {
    ring_dimension: 256,
    config: SparseChallengeConfig::pm1_only(23),
    rejection: OperatorNormRejection::D256_PROJECTED_L2,
    selection: OperatorNormSelection::ProjectedL2,
    root_rounding: RootRounding::Reflected,
    pool: PoolRates {
        accept: (2955, 10_000),
        fail_bits: (50, 100),
    },
    accepted_set_bits: 129,
};

/// In-range rate 0.8449, sizing predicate rate 0.74 (measured 0.7548 on 2^22
/// draws, standard error 0.0002). The certificate retains 2^132.01 of the
/// 2^132.76 shell elements, a combined rate of at least 0.5035.
pub(super) const D512_CERTIFICATE: OperatorNormCertificate = OperatorNormCertificate {
    ring_dimension: 512,
    config: SparseChallengeConfig::pm1_only(19),
    rejection: OperatorNormRejection::D512_PROJECTED_L2,
    selection: OperatorNormSelection::ProjectedL2,
    root_rounding: RootRounding::Reflected,
    pool: PoolRates {
        accept: (6252, 10_000),
        fail_bits: (141, 100),
    },
    accepted_set_bits: 132,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{selective_l2_challenge_config, selective_l2_operator_norm_rejection};

    #[test]
    fn rows_cover_the_production_shells_and_no_dimension_selects_them() {
        for row in [D256_CERTIFICATE, D512_CERTIFICATE] {
            let ring_d = row.ring_dimension;
            let config = SparseChallengeConfig::production_for_ring_dim(ring_d).unwrap();
            assert_eq!(row.rejection.certificate(ring_d, &config), Ok(&row));
            assert_eq!(selective_l2_challenge_config(ring_d), None);
            assert_eq!(selective_l2_operator_norm_rejection(ring_d, &config), None);
        }
    }
}
