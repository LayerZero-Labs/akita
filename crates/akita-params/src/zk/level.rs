//! The zero-knowledge rules of one fold level.
//!
//! [`ZkLevel`] says how a fold level sits relative to a zero-knowledge cut.
//! [`super::ZkOpeningSchedule::admit`] and the planner read the per-level
//! rules from it, so a rule changes in one place.

use super::{AkitaZkConfig, ZkOpeningSchedule, BLINDING_LOG_BASIS, MASKED_LOG_BASIS};
use crate::sis::{
    BalancedSignedDigitFoldPolicy, FoldFailureTarget, FoldWitnessNorms, HonestFoldPolicySpec,
};
use akita_error::AkitaError;

/// How one fold level sits relative to a zero-knowledge cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ZkLevel {
    /// A clear schedule's level, or a level after the cut's successor.
    Clear,
    /// A masked level (`0..=cut_level`). Its witness-carrying B slices and its
    /// D image carry hiding randomness, every group's fold response is
    /// one-shot and sized for `target`, and it uses the ℓ∞ route, the
    /// quotient relation, and base 8. A setup prefix it consumes (when
    /// [`AkitaZkConfig::allows_setup_prefix_at`] allows one) is public and
    /// carries no randomness.
    Masked {
        /// Failure target of each one-shot group response.
        target: FoldFailureTarget,
        /// Whether the level may consume a setup prefix.
        allows_setup_prefix: bool,
    },
    /// The clear level after the cut. It opens the residual commitment
    /// (`d_A = d_B = config.residual_ring_dimension()`, one outer slice, base
    /// 16, hidden by `r_res`, Σ-binding for `config.response_digits()`) and
    /// consumes no setup prefix, so the cut runs no Stage 3.
    AfterCut(AkitaZkConfig),
}

impl ZkLevel {
    /// The rules of fold `level` under `zk`, folding `witness_groups` groups
    /// that carry witness data (every group but a setup prefix).
    ///
    /// # Errors
    ///
    /// Returns the errors of [`ZkOpeningSchedule::fold_failure_target`] for a
    /// masked level.
    pub fn at(
        zk: Option<ZkOpeningSchedule>,
        level: usize,
        witness_groups: usize,
    ) -> Result<Self, AkitaError> {
        Ok(match zk {
            Some(zk) if zk.masks(level) => Self::Masked {
                target: zk.fold_failure_target(witness_groups)?,
                allows_setup_prefix: zk.config().allows_setup_prefix_at(level),
            },
            Some(zk) if level == zk.cut_level() as usize + 1 => Self::AfterCut(zk.config()),
            _ => Self::Clear,
        })
    }

    /// Whether the level is masked.
    #[must_use]
    pub const fn hiding(self) -> bool {
        matches!(self, Self::Masked { .. })
    }

    /// Whether the level may consume a setup prefix.
    #[must_use]
    pub const fn allows_setup_prefix(self) -> bool {
        match self {
            Self::Clear => true,
            Self::Masked {
                allows_setup_prefix,
                ..
            } => allows_setup_prefix,
            Self::AfterCut(_) => false,
        }
    }

    /// The configuration whose residual commitment this level opens, at the
    /// level after the cut.
    #[must_use]
    pub const fn residual_config(self) -> Option<AkitaZkConfig> {
        match self {
            Self::AfterCut(config) => Some(config),
            Self::Clear | Self::Masked { .. } => None,
        }
    }

    /// Whether this level opens the residual commitment.
    #[must_use]
    pub const fn opens_residual(self) -> bool {
        self.residual_config().is_some()
    }

    /// The open basis (as a base-two logarithm) every group of the level
    /// must use: base 8 at a masked level, and base 16 for the residual
    /// opening. `None` leaves the basis to the planner.
    #[must_use]
    pub const fn open_log_basis(self) -> Option<u32> {
        match self {
            Self::Clear => None,
            Self::Masked { .. } => Some(MASKED_LOG_BASIS),
            Self::AfterCut(_) => Some(BLINDING_LOG_BASIS),
        }
    }

    /// Whether a recursive level commits its predecessor's witness in one
    /// inner digit plane whose alphabet covers the predecessor's witness
    /// basis: every masked recursive level and the residual commitment.
    #[must_use]
    pub const fn commits_predecessor_in_one_plane(self) -> bool {
        !matches!(self, Self::Clear)
    }

    /// Whether the level may end the schedule. A masked level's witness and
    /// the residual commitment's opening must be folded, never sent.
    #[must_use]
    pub const fn allows_terminal(self) -> bool {
        matches!(self, Self::Clear)
    }

    /// Whether the commitment this level consumes carries B hiding
    /// randomness: every masked level's, and at the level after the cut the
    /// residual commitment's `r_res`, at the residual alphabet.
    #[must_use]
    pub const fn hides_outer(self) -> bool {
        matches!(self, Self::Masked { .. } | Self::AfterCut(_))
    }

    /// Failure target the level's fold responses must meet.
    #[must_use]
    pub const fn failure_target(self) -> FoldFailureTarget {
        match self {
            Self::Clear | Self::AfterCut(_) => FoldFailureTarget::PerAttempt,
            Self::Masked { target, .. } => target,
        }
    }
}

/// Fold policy and witness norms that size a masked group whose witness is
/// balanced digits of its own inner alphabet: every masked group but the
/// root's own group, which its source contract sizes.
///
/// Admission recomputes the fold digits from the row alone, so the planner
/// must size these groups the same way.
#[must_use]
pub fn masked_digit_fold_sizing(
    field_bits: u32,
    inner_log_basis: u32,
    ring_dimension: usize,
) -> (HonestFoldPolicySpec, FoldWitnessNorms) {
    (
        HonestFoldPolicySpec::BalancedSignedDigit(BalancedSignedDigitFoldPolicy::universal(
            field_bits,
        )),
        FoldWitnessNorms::bounded(inner_log_basis, ring_dimension),
    )
}
