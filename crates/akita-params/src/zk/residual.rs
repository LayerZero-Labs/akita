//! Residual commitment geometry at a zero-knowledge schedule's cut.

use super::schedule::level_params;
use super::{AdmittedZkSchedule, AkitaZkConfig};
use crate::GroupCommitPhaseParams;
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
    /// ([`BLINDING_LOG_BASIS`](super::BLINDING_LOG_BASIS)
    /// after admission).
    pub randomness_log_basis: u32,
    /// Coefficient ranges of `w_k` that hold only public data, ascending and
    /// disjoint. Always empty under admitted Whiteout schedules because the cut
    /// level cannot consume a setup prefix.
    pub public_spans: Vec<Range<usize>>,
}

impl ResidualGeometry {
    /// Read the residual geometry of an admitted schedule.
    ///
    /// [`ZkOpeningSchedule::admit`](super::ZkOpeningSchedule::admit) already
    /// checked the cut successor's groups, digits and single inner plane, and
    /// that the cut consumes no setup prefix, so this only reads them.
    ///
    /// # Errors
    ///
    /// Returns an error if the cut level or its successor is missing. Admission
    /// rules both out; the lookups stay fallible so that no caller can panic.
    pub fn new(admitted: AdmittedZkSchedule<'_>) -> Result<Self, AkitaError> {
        let schedule = admitted.schedule();
        let zk = admitted.zk();
        let cut = zk.cut_level() as usize;
        let witness_log_basis = level_params(schedule, cut)?.witness_log_basis();
        let own = schedule
            .recursive_folds
            .get(cut)
            .ok_or_else(|| {
                AkitaError::InvalidSetup("the zero-knowledge cut has no successor level".into())
            })?
            .params
            .own_group();
        Ok(Self {
            config: zk.config(),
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
