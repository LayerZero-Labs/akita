//! Sparse ring fold challenges decoded from one transcript message.
//!
//! After the prover's folded witness message `v` is absorbed, the protocol
//! samples sparse ring elements `c` used to fold the witness toward the next
//! commitment. Every [`SparseChallengeConfig`] is a fixed-weight signed shell:
//! `count_pm1` coefficients at ±1 and `count_pm2` at ±2. The decoder lives in
//! [`stream`]; this module holds the certified operator-norm predicates.

mod constant_time;
mod indexed;
mod op_norm;
mod op_norm_accumulate;
mod position_sample;
mod signed_sparse;
mod stream;
mod xof;

pub use constant_time::{sample_challenge_ct, sample_challenge_ct_counted};
pub use indexed::sample_indexed_challenges_from_seed;
pub(crate) use stream::SparseChallengeShell;
pub use stream::SparseChallengeStream;

use akita_error::AkitaError;
use std::sync::{Arc, OnceLock};

use crate::operator_norm::{OperatorNormCertificate, RootRounding, OPERATOR_NORM_CERTIFICATES};
use crate::{OperatorNormRejection, SparseChallengeConfig};

use op_norm::OpNormTable;

/// Maximum norm-filter candidates per indexed coordinate.
const MAX_OP_NORM_ATTEMPTS: usize = 4096;

/// Predicate table of one certificate row, built on first use and checked to
/// accept the row's whole certified true-norm subset.
fn op_norm_table(certificate: &OperatorNormCertificate) -> Result<Arc<OpNormTable>, AkitaError> {
    static TABLES: [OnceLock<Result<Arc<OpNormTable>, &'static str>>;
        OPERATOR_NORM_CERTIFICATES.len()] =
        [const { OnceLock::new() }; OPERATOR_NORM_CERTIFICATES.len()];
    let cell = OPERATOR_NORM_CERTIFICATES
        .iter()
        .zip(&TABLES)
        .find_map(|(row, cell)| (row == certificate).then_some(cell))
        .ok_or_else(|| {
            AkitaError::Internal("operator-norm certificate is not a table row".into())
        })?;
    cell.get_or_init(|| {
        let policy = certificate.rejection;
        let build = match certificate.root_rounding {
            RootRounding::SignedEnclosure => OpNormTable::new,
            #[cfg(feature = "projected-l2")]
            RootRounding::Reflected => OpNormTable::new_reflected,
        };
        let table = build(
            certificate.ring_dimension,
            policy.fractional_bits,
            certificate.config.l1_norm() as u64,
            u64::from(policy.threshold),
        )
        .map_err(|_| "failed to initialize a certified operator-norm table")?;
        if !table.strict_threshold_contains_shrunken_subset(
            policy.fractional_bits,
            policy.root_coordinate_error_units,
            u64::from(policy.threshold),
            policy.rounding_margin_units,
        ) {
            return Err("an operator-norm table does not contain its certified subset");
        }
        Ok(Arc::new(table))
    })
    .as_ref()
    .map(Arc::clone)
    .map_err(|message| AkitaError::InvalidSetup((*message).into()))
}

#[derive(Clone)]
enum ChallengePolicy {
    Unrestricted,
    OperatorNorm {
        threshold: u32,
        table: Arc<OpNormTable>,
    },
}

impl ChallengePolicy {
    fn new(
        ring_d: usize,
        cfg: &SparseChallengeConfig,
        rejection: Option<OperatorNormRejection>,
    ) -> Result<Self, AkitaError> {
        let Some(rejection) = rejection else {
            return Ok(Self::Unrestricted);
        };
        let certificate = rejection
            .certificate(ring_d, cfg)
            .map_err(|error| AkitaError::InvalidSetup(error.into()))?;
        let table = op_norm_table(certificate)?;
        Ok(Self::OperatorNorm {
            threshold: rejection.threshold,
            table,
        })
    }
}
