//! Local error types for Whiteout prover operations.
//!
//! Prover-only failures stay local to `akita-zk-prover` so `akita-error` and
//! `akita-verifier` remain untouched and free of prover concepts.

use akita_error::AkitaError;
use alloc::{boxed::Box, string::String};
use jolt_zk::masking::ZkError;
use thiserror::Error;

/// Error returned by Whiteout prover-side operations.
#[derive(Debug, Error)]
pub enum AkitaZkProverError {
    /// The Σ-protocol exhausted its retry budget on attempt-dependent
    /// rejections; a fresh rerun of the whole proof with new coins may succeed.
    #[error("Akita ZK sigma protocol attempts exhausted after {attempts} attempts")]
    AttemptsExhausted {
        /// Number of attempts executed before exhausting the budget.
        attempts: usize,
    },

    /// A masked opening's one-shot fold response overflowed its digit range.
    #[error("Akita ZK one-shot fold response overflowed at masked level {level}")]
    FoldOverflow {
        /// Masked fold level at which overflow occurred.
        level: u32,
    },

    /// No nonce passed the work gate. Unlike sampler exhaustion this is fatal.
    #[error("Akita ZK sigma nonce search failed")]
    NonceSearchFailed,

    /// Invalid Gaussian or rejection-sampling parameters.
    #[error("invalid Akita ZK sampling parameters: {0}")]
    InvalidParameters(String),

    /// Failed to initialize the constant-time secret-work pool.
    #[error("secret-work pool initialization failed: {0}")]
    SecretPool(String),

    /// Underlying Akita error.
    #[error(transparent)]
    Akita(#[from] AkitaError),

    /// Underlying Jolt ZK masking error.
    #[error(transparent)]
    Zk(#[from] ZkError),
}

impl AkitaZkProverError {
    /// Whether restarting the entire proof with fresh randomness is permitted.
    #[must_use]
    pub const fn is_rerunnable(&self) -> bool {
        matches!(
            self,
            Self::AttemptsExhausted { .. } | Self::FoldOverflow { .. }
        )
    }

    /// Translate into [`ZkError`], preserving rerunnable error variants.
    #[must_use]
    pub fn into_zk_error(self) -> ZkError {
        match self {
            Self::AttemptsExhausted { .. } => ZkError::AttemptsExhausted,
            Self::FoldOverflow { level } => ZkError::FoldOverflow { level },
            Self::Zk(err) => err,
            other => ZkError::Whiteout(Box::new(other)),
        }
    }
}
