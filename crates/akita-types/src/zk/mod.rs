//! Zero-knowledge support shared between the verifier and prover crates.
//!
//! Extension seam: zero knowledge (akita#120). The image compression traits
//! let a zero-knowledge opening send its cut image compressed; implementations
//! live in downstream crates. Behind the `prover` feature, [`Secret`] is the
//! one buffer that hiding commitments and secret openings use to wipe prover
//! values.

use akita_error::AkitaError;
use jolt_field::Field;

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
