//! Prover-local errors for fold-response search.

use akita_error::AkitaError;
use std::fmt;

/// Error returned by fold-response paths that can execute a one-shot fold.
///
/// Kept local to `akita-prover` so [`AkitaError`] (shared with the clear
/// verifier on its hot RV64 path) never carries a prover-only variant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FoldResponseError {
    /// The one-shot fold response at `level` fell outside its digit range.
    ///
    /// Extension seam: zero knowledge (akita#120). Only a fold-response run
    /// with `nonce_bits = 0` probes its response once, and `main` schedules
    /// none. The event has probability at most the fold's one-shot failure
    /// target; a caller that resamples the prover's randomness may rerun the
    /// proof.
    FoldOverflow {
        /// Fold level of the rejected response.
        level: u32,
    },
    /// Underlying protocol or backend error.
    Akita(AkitaError),
}

impl FoldResponseError {
    /// Convert to [`AkitaError`] at a clear-prover boundary.
    ///
    /// Clear schedules never schedule a one-shot fold response
    /// (`nonce_bits = 0`), so reaching [`Self::FoldOverflow`] on a clear path
    /// reports a failed internal invariant.
    #[must_use]
    pub fn into_clear_akita_error(self) -> AkitaError {
        match self {
            Self::FoldOverflow { level } => AkitaError::Internal(format!(
                "unexpected one-shot fold overflow at level {level} on clear prover path"
            )),
            Self::Akita(error) => error,
        }
    }
}

impl From<AkitaError> for FoldResponseError {
    fn from(error: AkitaError) -> Self {
        Self::Akita(error)
    }
}

impl From<jolt_zk::masking::ZkError> for FoldResponseError {
    fn from(error: jolt_zk::masking::ZkError) -> Self {
        match error {
            jolt_zk::masking::ZkError::FoldOverflow { level } => Self::FoldOverflow { level },
            other => Self::Akita(akita_types::zk::zk_error(other)),
        }
    }
}

impl fmt::Display for FoldResponseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FoldOverflow { level } => {
                write!(
                    f,
                    "Fold response overflowed its digit range at level {level}"
                )
            }
            Self::Akita(error) => fmt::Display::fmt(error, f),
        }
    }
}

impl std::error::Error for FoldResponseError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::FoldOverflow { .. } => None,
            Self::Akita(error) => Some(error),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error;

    #[test]
    fn fold_response_error_display_source_and_clear_conversion() {
        let overflow = FoldResponseError::FoldOverflow { level: 2 };
        assert_eq!(
            overflow.to_string(),
            "Fold response overflowed its digit range at level 2"
        );
        assert!(overflow.source().is_none());
        assert_eq!(
            overflow.into_clear_akita_error(),
            AkitaError::Internal(
                "unexpected one-shot fold overflow at level 2 on clear prover path".into()
            )
        );

        let inner = AkitaError::InvalidInput("bad input".into());
        let wrapped = FoldResponseError::from(inner.clone());
        assert_eq!(wrapped.to_string(), inner.to_string());
        assert!(wrapped.source().is_some());
        assert_eq!(wrapped.into_clear_akita_error(), inner);
    }
}
