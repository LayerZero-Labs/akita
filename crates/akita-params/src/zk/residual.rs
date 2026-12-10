//! Residual commitment geometry at a zero-knowledge schedule's cut.

use super::{AdmittedZkSchedule, AkitaZkConfig};
use crate::{GadgetDigits, GroupCommitPhaseParams};
use akita_error::AkitaError;
use core::ops::Range;

/// The residual commitment at a zero-knowledge schedule's cut, as public data:
/// the single source of the Σ-protocol's residual segments, their alphabets,
/// and the opening rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidualGeometry {
    /// Validated Whiteout configuration bound by the admitted schedule.
    pub config: AkitaZkConfig,
    /// The last masked level (`config.cut_level()`).
    pub cut_level: u32,
    /// Base-two logarithm of `w_k`'s canonical balanced alphabet
    /// (`witness_log_basis` of the cut level).
    pub witness_log_basis: u32,
    /// The residual commitment to `w_k`: the cut successor's own group. Its
    /// inner digits `t_hat_res` are `profile.outer.digits`.
    pub profile: GroupCommitPhaseParams,
    /// Base-two logarithm of `r_res`'s alphabet: the cut successor's open basis
    /// ([`RESIDUAL_RANDOMNESS_LOG_BASIS`](super::RESIDUAL_RANDOMNESS_LOG_BASIS)
    /// after admission).
    pub randomness_log_basis: u32,
    /// Coefficient ranges of `w_k` that hold only public data, ascending and
    /// disjoint. Always empty under admitted Whiteout schedules because the cut
    /// level cannot consume a setup prefix.
    pub public_spans: Vec<Range<usize>>,
}

impl ResidualGeometry {
    /// Derive the residual geometry of an admitted schedule over a
    /// `field_bits`-bit base field.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] if the cut or successor fold is
    /// missing or malformed, if the cut consumes a setup prefix, or if the
    /// residual commitment's single inner digit plane does not cover the cut's
    /// outgoing witness alphabet.
    pub fn new(admitted: AdmittedZkSchedule<'_>, field_bits: u32) -> Result<Self, AkitaError> {
        let schedule = admitted.schedule();
        let zk = admitted.zk();
        let config = zk.config();
        let cut = zk.cut_level() as usize;
        let successor = schedule.recursive_folds.get(cut).ok_or_else(|| {
            AkitaError::InvalidSetup("the zero-knowledge cut has no successor level".into())
        })?;
        successor.params.validate_group_topology()?;
        let cut_params = match cut.checked_sub(1) {
            None => &schedule.root.params,
            Some(index) => {
                &schedule
                    .recursive_folds
                    .get(index)
                    .ok_or_else(|| {
                        AkitaError::InvalidSetup("the cut level is not scheduled".into())
                    })?
                    .params
            }
        };
        cut_params.validate_group_topology()?;
        if cut_params.setup_prefix().is_some() && !config.allows_setup_prefix_at(cut) {
            return Err(AkitaError::InvalidSetup(
                "the cut level cannot consume a setup prefix".into(),
            ));
        }
        let witness_log_basis = cut_params.witness_log_basis();
        let own = successor.params.own_group();
        own.profile.inner.digits.validate(field_bits)?;
        own.profile.outer.digits.validate(field_bits)?;
        GadgetDigits::new(own.opening.log_basis_open, own.opening.num_digits_open)
            .validate(field_bits)?;
        if own.profile.inner.digits.num_digits != 1
            || own.profile.inner.digits.log_basis < witness_log_basis
        {
            return Err(AkitaError::InvalidSetup(format!(
                "the residual commitment's inner digit plane (num_digits {}, log_basis {}) does not cover cut witness log_basis {witness_log_basis}",
                own.profile.inner.digits.num_digits, own.profile.inner.digits.log_basis
            )));
        }
        Ok(Self {
            config,
            cut_level: zk.cut_level(),
            witness_log_basis,
            profile: own.profile,
            randomness_log_basis: own.opening.log_basis_open,
            public_spans: Vec::new(),
        })
    }

    /// Coefficients of `u_res`, the residual commitment's outer image.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] if the image size overflows.
    pub fn commitment_len(&self) -> Result<usize, AkitaError> {
        self.profile
            .outer
            .matrix
            .raw_output_dimension()
            .ok_or_else(|| AkitaError::InvalidSetup("the residual commitment overflows".into()))
    }
}
