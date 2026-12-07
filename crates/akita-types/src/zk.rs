//! Thin zero-knowledge compression seam shared between verifier and prover crates.
//!
//! Extension seam: zero knowledge (akita#120). Implementations that sample masks
//! or run lattice compression live in downstream crates; this module defines only
//! the entropy-free wire carrier and object-safe linear map traits.

use akita_error::AkitaError;
use jolt_field::Field;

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

#[cfg(test)]
mod tests {
    use super::*;
    use jolt_field::{Prime128Offset6A23801F as F, Ring, Zero};

    /// Small linear stub representing a fixed `image_len × witness_len`
    /// reconstruction matrix `R` and a 1-row checksum `payload[0] = sum_j c_j * w_j`.
    struct LinearStub {
        image_len: usize,
        witness_len: usize,
        /// Row-major `image_len × witness_len` reconstruction matrix.
        reconstruct_rows: Vec<Vec<F>>,
        /// Compression checksum weights of length `witness_len`.
        payload_weights: Vec<F>,
    }

    impl LinearStub {
        fn new(reconstruct_rows: Vec<Vec<F>>, payload_weights: Vec<F>) -> Self {
            let image_len = reconstruct_rows.len();
            let witness_len = payload_weights.len();
            assert!(reconstruct_rows.iter().all(|row| row.len() == witness_len));
            Self {
                image_len,
                witness_len,
                reconstruct_rows,
                payload_weights,
            }
        }

        fn check_image_len(&self, image_len: usize) -> Result<(), AkitaError> {
            if image_len != self.image_len {
                return Err(AkitaError::InvalidSize {
                    expected: self.image_len,
                    actual: image_len,
                });
            }
            Ok(())
        }

        fn payload_for_witness(&self, witness: &[i8]) -> F {
            self.payload_weights
                .iter()
                .zip(witness.iter())
                .fold(F::zero(), |acc, (&weight, &digit)| {
                    acc + weight * F::from_i64(i64::from(digit))
                })
        }
    }

    impl ImageCompression<F> for LinearStub {
        fn payload_len(&self, image_len: usize) -> Result<usize, AkitaError> {
            self.check_image_len(image_len)?;
            Ok(1)
        }

        fn witness_len(&self, image_len: usize) -> Result<usize, AkitaError> {
            self.check_image_len(image_len)?;
            Ok(self.witness_len)
        }

        fn reconstruct(&self, image_len: usize, witness: &[i8]) -> Result<Vec<F>, AkitaError> {
            self.check_image_len(image_len)?;
            if witness.len() != self.witness_len {
                return Err(AkitaError::InvalidSize {
                    expected: self.witness_len,
                    actual: witness.len(),
                });
            }
            Ok(self
                .reconstruct_rows
                .iter()
                .map(|row| {
                    row.iter()
                        .zip(witness.iter())
                        .fold(F::zero(), |acc, (&entry, &digit)| {
                            acc + entry * F::from_i64(i64::from(digit))
                        })
                })
                .collect())
        }

        fn reconstruct_transpose(
            &self,
            image_len: usize,
            weights: &[F],
        ) -> Result<Vec<F>, AkitaError> {
            self.check_image_len(image_len)?;
            if weights.len() != self.image_len {
                return Err(AkitaError::InvalidSize {
                    expected: self.image_len,
                    actual: weights.len(),
                });
            }
            let mut out = vec![F::zero(); self.witness_len];
            for (row, &weight) in self.reconstruct_rows.iter().zip(weights.iter()) {
                for (dst, &entry) in out.iter_mut().zip(row.iter()) {
                    *dst += weight * entry;
                }
            }
            Ok(out)
        }

        fn check(&self, image_len: usize, payload: &[F], witness: &[i8]) -> Result<(), AkitaError> {
            self.check_image_len(image_len)?;
            if payload.len() != 1 || witness.len() != self.witness_len {
                return Err(AkitaError::InvalidProof);
            }
            if payload[0] != self.payload_for_witness(witness) {
                return Err(AkitaError::InvalidProof);
            }
            Ok(())
        }
    }

    impl ImageCompressor<F> for LinearStub {
        fn compress(&self, image: &[F]) -> Result<CompressedImage<F>, AkitaError> {
            self.check_image_len(image.len())?;
            // Deterministic test witness whose image is reconstructed via `reconstruct`.
            let witness: Vec<i8> = (0..self.witness_len)
                .map(|idx| if idx % 2 == 0 { 3 } else { -2 })
                .collect();
            let payload = vec![self.payload_for_witness(&witness)];
            Ok(CompressedImage { payload, witness })
        }
    }

    #[test]
    fn traits_are_object_safe_and_satisfy_adjoint_identity() {
        let stub = LinearStub::new(
            vec![
                vec![
                    F::from_u64(1),
                    F::from_u64(4),
                    F::from_u64(9),
                    F::from_u64(16),
                ],
                vec![
                    F::from_i64(-3),
                    F::from_u64(7),
                    F::from_i64(-11),
                    F::from_u64(5),
                ],
                vec![
                    F::from_u64(2),
                    F::from_i64(-6),
                    F::from_u64(13),
                    F::from_i64(-8),
                ],
            ],
            vec![
                F::from_u64(17),
                F::from_u64(19),
                F::from_u64(23),
                F::from_u64(29),
            ],
        );

        let compression: &dyn ImageCompression<F> = &stub;
        let compressor: &dyn ImageCompressor<F> = &stub;

        assert_eq!(compression.payload_len(3).unwrap(), 1);
        assert_eq!(compression.witness_len(3).unwrap(), 4);

        let witness = [-5i8, 7, -1, 4];
        let image = compression.reconstruct(3, &witness).unwrap();
        assert_eq!(image.len(), 3);

        let weights = [F::from_u64(101), F::from_i64(-37), F::from_u64(83)];
        let transpose = compression.reconstruct_transpose(3, &weights).unwrap();
        assert_eq!(transpose.len(), 4);

        let lhs = weights
            .iter()
            .zip(image.iter())
            .fold(F::zero(), |acc, (&w, &y)| acc + w * y);
        let rhs = transpose
            .iter()
            .zip(witness.iter())
            .fold(F::zero(), |acc, (&t, &d)| {
                acc + t * F::from_i64(i64::from(d))
            });
        assert_eq!(lhs, rhs);

        let compressed = compressor.compress(&image).unwrap();
        compression
            .check(3, &compressed.payload, &compressed.witness)
            .unwrap();

        let mut tampered_payload = compressed.payload.clone();
        tampered_payload[0] += F::from_u64(1);
        assert_eq!(
            compression.check(3, &tampered_payload, &compressed.witness),
            Err(AkitaError::InvalidProof)
        );
    }
}
