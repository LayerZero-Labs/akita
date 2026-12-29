//! Zero-knowledge support shared between the verifier and prover crates.
//!
//! Extension seam: zero knowledge (akita#120). The image compression traits
//! let a zero-knowledge opening send its cut image compressed; implementations
//! live in downstream crates. Behind the `prover` feature, `Secret` is the
//! one buffer that hiding commitments and secret openings use to wipe prover
//! values.

use akita_error::AkitaError;
use jolt_field::Field;
use jolt_zk::masking::ZkError;

#[cfg(feature = "prover")]
mod secret;
#[cfg(feature = "prover")]
pub(crate) use secret::wipe_in_place;
#[cfg(feature = "prover")]
pub use secret::{Secret, Wipe};

/// Compressed representation of a field vector emitted by [`ImageCompressor::compress`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompressedImage<F> {
    /// Compressed public payload verified by [`ImageCompression::check`].
    pub payload: Vec<F>,
    /// Short signed-digit witness used to reconstruct the original image.
    pub witness: Vec<i8>,
}

/// Object-safe verifier-side map for checking and linearly reconstructing a
/// compressed field image.
pub trait ImageCompression<F: Field>: Sync {
    /// Expected length of the compressed public payload for an image of length `image_len`.
    fn payload_len(&self, image_len: usize) -> Result<usize, AkitaError>;

    /// Expected length of the short signed witness for an image of length `image_len`.
    fn witness_len(&self, image_len: usize) -> Result<usize, AkitaError>;

    /// Reconstruct the length-`image_len` field image from its short witness.
    fn reconstruct(&self, image_len: usize, witness: &[i8]) -> Result<Vec<F>, AkitaError>;

    /// Apply the transpose of [`Self::reconstruct`] to length-`image_len` linear weights,
    /// producing a length-`witness_len(image_len)` vector over `F`.
    fn reconstruct_transpose(&self, image_len: usize, weights: &[F]) -> Result<Vec<F>, AkitaError>;

    /// Verify that `(payload, witness)` is a valid compressed encoding for `image_len`.
    fn check(&self, image_len: usize, payload: &[F], witness: &[i8]) -> Result<(), AkitaError>;
}

/// Object-safe prover-side extension of [`ImageCompression`] that compresses an image.
pub trait ImageCompressor<F: Field>: ImageCompression<F> {
    /// Compress `image` into a [`CompressedImage`] accepted by [`ImageCompression::check`].
    fn compress(&self, image: &[F]) -> Result<CompressedImage<F>, AkitaError>;
}

/// Classifies a masked-channel failure from `jolt-zk` for Akita's prover and
/// verifier code.
///
/// Transcript and tape failures reject the proof. Pad schedule and round
/// shape mismatches are setup errors. Prover-only retry signals and
/// relation, claim, sumcheck and back end failures are internal errors.
/// Callers that know a better meaning for a failure map it themselves.
#[must_use]
pub fn zk_error(error: ZkError) -> AkitaError {
    match error {
        ZkError::TranscriptRejected
        | ZkError::ChallengeRejected
        | ZkError::MaskedTapeExhausted
        | ZkError::MaskedTapeTrailing => AkitaError::InvalidProof,
        ZkError::PadsExhausted { .. }
        | ZkError::PadCountMismatch { .. }
        | ZkError::InvalidLayout { .. }
        | ZkError::OperandPadsMismatch
        | ZkError::RoundWidthMismatch { .. }
        | ZkError::RoundCountMismatch { .. } => AkitaError::InvalidSetup(error.to_string()),
        ZkError::FoldOverflow { .. }
        | ZkError::AttemptsExhausted
        | ZkError::InvalidRelation { .. }
        | ZkError::ClaimMismatch(_)
        | ZkError::Sumcheck(_)
        | ZkError::Whiteout(_) => AkitaError::Internal(error.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zk_error_classification_matches_protocol_boundaries() {
        for error in [
            ZkError::TranscriptRejected,
            ZkError::ChallengeRejected,
            ZkError::MaskedTapeExhausted,
            ZkError::MaskedTapeTrailing,
        ] {
            assert_eq!(zk_error(error), AkitaError::InvalidProof);
        }
        for error in [
            ZkError::PadsExhausted {
                requested: 4,
                remaining: 1,
            },
            ZkError::PadCountMismatch {
                scheduled: 8,
                used: 7,
            },
            ZkError::InvalidLayout { reason: "bad" },
            ZkError::OperandPadsMismatch,
            ZkError::RoundWidthMismatch {
                round: 0,
                expected: 3,
                got: 2,
            },
            ZkError::RoundCountMismatch {
                expected: 4,
                got: 3,
            },
        ] {
            assert!(matches!(zk_error(error), AkitaError::InvalidSetup(_)));
        }
        for error in [
            ZkError::InvalidRelation { reason: "bad" },
            ZkError::FoldOverflow { level: 2 },
            ZkError::AttemptsExhausted,
            ZkError::Whiteout(Box::new(AkitaError::InvalidProof)),
        ] {
            assert!(matches!(zk_error(error), AkitaError::Internal(_)));
        }
    }
}
