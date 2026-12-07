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

/// Heap buffer of secret `Copy` field values whose entire backing capacity is
/// overwritten with zero bytes on drop (and before freeing on growth).
///
/// `zeroize::Zeroizing<Vec<T>>` requires `T: Zeroize`, which generic
/// `jolt_field::Field` types do not implement. Clearing the `Vec` and zeroizing
/// `spare_capacity_mut()` wipes every byte of the allocation without that bound.
#[cfg(feature = "prover")]
pub struct SecretFieldVec<T: Copy> {
    values: Vec<T>,
}

#[cfg(feature = "prover")]
impl<T: Copy> SecretFieldVec<T> {
    /// Allocate an empty buffer with space for `capacity` elements.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            values: Vec::with_capacity(capacity),
        }
    }

    /// Wrap an existing `Vec<T>` so its backing storage wipes on drop.
    #[must_use]
    pub fn from_vec(values: Vec<T>) -> Self {
        Self { values }
    }

    /// Append one secret element, wiping any old buffer if growth reallocates.
    pub fn push(&mut self, value: T) {
        use zeroize::Zeroize;
        if self.values.len() == self.values.capacity() {
            let new_cap = self.values.capacity().saturating_mul(2).max(4);
            let mut next = Vec::with_capacity(new_cap);
            next.extend_from_slice(&self.values);
            let mut old = std::mem::replace(&mut self.values, next);
            old.clear();
            old.spare_capacity_mut().zeroize();
        }
        self.values.push(value);
    }

    /// Borrow the stored secret elements as a slice.
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        &self.values
    }

    /// Number of stored elements.
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether the buffer is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

#[cfg(feature = "prover")]
impl<T: Copy> std::ops::Deref for SecretFieldVec<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        &self.values
    }
}

#[cfg(feature = "prover")]
impl<T: Copy> AsRef<[T]> for SecretFieldVec<T> {
    fn as_ref(&self) -> &[T] {
        &self.values
    }
}

#[cfg(feature = "prover")]
impl<T: Copy> std::fmt::Debug for SecretFieldVec<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SecretFieldVec([REDACTED])")
    }
}

#[cfg(feature = "prover")]
impl<T: Copy> Drop for SecretFieldVec<T> {
    fn drop(&mut self) {
        use zeroize::Zeroize;
        self.values.clear();
        self.values.spare_capacity_mut().zeroize();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolt_field::{CanonicalEncoding, One, Prime128Offset6A23801F as F, Ring, Zero};

    /// Small linear stub whose `image_len × witness_len` reconstruction matrix
    /// is `R = L * G`, where `L` is unit lower-triangular over `Z` and
    /// `G = I_{image_len} ⊗ [1, 16, ..., 16^(digits_per_elem - 1)]`, paired with
    /// a 1-row checksum `payload[0] = sum_j c_j * w_j`.
    struct LinearStub {
        image_len: usize,
        digits_per_elem: usize,
        witness_len: usize,
        /// Unit lower-triangular `image_len × image_len` integer mixing matrix `L`.
        mix_lower: Vec<Vec<i64>>,
        /// Row-major `image_len × witness_len` reconstruction matrix `R = L * G`.
        reconstruct_rows: Vec<Vec<F>>,
        /// Compression checksum weights of length `witness_len`.
        payload_weights: Vec<F>,
    }

    impl LinearStub {
        fn new(mix_lower: Vec<Vec<i64>>, digits_per_elem: usize, payload_weights: Vec<F>) -> Self {
            let image_len = mix_lower.len();
            let witness_len = image_len * digits_per_elem;
            assert!(digits_per_elem > 0);
            assert_eq!(payload_weights.len(), witness_len);
            for (i, row) in mix_lower.iter().enumerate() {
                assert_eq!(row.len(), image_len);
                assert_eq!(row[i], 1);
                assert!(row[(i + 1)..].iter().all(|&entry| entry == 0));
            }
            let mut reconstruct_rows = Vec::with_capacity(image_len);
            for row in &mix_lower {
                let mut expanded = vec![F::zero(); witness_len];
                for (col_group, &mix) in row.iter().enumerate() {
                    let mut weight = mix;
                    for digit_idx in 0..digits_per_elem {
                        expanded[col_group * digits_per_elem + digit_idx] = F::from_i64(weight);
                        weight *= 16;
                    }
                }
                reconstruct_rows.push(expanded);
            }
            Self {
                image_len,
                digits_per_elem,
                witness_len,
                mix_lower,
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

        fn small_signed_field_to_i64(value: F) -> Result<i64, AkitaError> {
            let modulus = (-F::one())
                .to_u128_checked()
                .ok_or(AkitaError::InvalidProof)?
                + 1;
            let raw = value.to_u128_checked().ok_or(AkitaError::InvalidProof)?;
            if raw <= modulus / 2 {
                i64::try_from(raw).map_err(|_| AkitaError::InvalidProof)
            } else {
                let mag = i64::try_from(modulus - raw).map_err(|_| AkitaError::InvalidProof)?;
                Ok(-mag)
            }
        }

        fn balanced_radix16_digits(mut value: i64, digits: usize) -> Result<Vec<i8>, AkitaError> {
            let mut out = Vec::with_capacity(digits);
            for _ in 0..digits {
                let rem = value.rem_euclid(16);
                let (digit, next) = if rem >= 8 {
                    (rem - 16, (value - (rem - 16)) / 16)
                } else {
                    (rem, (value - rem) / 16)
                };
                out.push(digit as i8);
                value = next;
            }
            if value != 0 {
                return Err(AkitaError::InvalidProof);
            }
            Ok(out)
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
            let ys: Vec<i64> = image
                .iter()
                .map(|&entry| Self::small_signed_field_to_i64(entry))
                .collect::<Result<_, _>>()?;
            let mut pre_gadget = vec![0i64; self.image_len];
            for i in 0..self.image_len {
                let mut acc = ys[i];
                for (&coeff, &prev) in self.mix_lower[i][..i].iter().zip(pre_gadget[..i].iter()) {
                    let prod = coeff.checked_mul(prev).ok_or(AkitaError::InvalidProof)?;
                    acc = acc.checked_sub(prod).ok_or(AkitaError::InvalidProof)?;
                }
                pre_gadget[i] = acc;
            }
            let mut witness = Vec::with_capacity(self.witness_len);
            for value in pre_gadget {
                witness.extend(Self::balanced_radix16_digits(value, self.digits_per_elem)?);
            }
            let payload = vec![self.payload_for_witness(&witness)];
            Ok(CompressedImage { payload, witness })
        }
    }

    #[test]
    fn traits_are_object_safe_and_satisfy_adjoint_identity() {
        let stub = LinearStub::new(
            vec![vec![1, 0, 0], vec![-2, 1, 0], vec![3, -1, 1]],
            3,
            vec![
                F::from_u64(17),
                F::from_u64(19),
                F::from_u64(23),
                F::from_u64(29),
                F::from_u64(31),
                F::from_u64(37),
                F::from_u64(41),
                F::from_u64(43),
                F::from_u64(47),
            ],
        );

        let compression: &dyn ImageCompression<F> = &stub;
        let compressor: &dyn ImageCompressor<F> = &stub;

        assert_eq!(compression.payload_len(3).unwrap(), 1);
        assert_eq!(compression.witness_len(3).unwrap(), 9);

        let witness = [-5i8, 7, -1, 4, -6, 2, 3, -4, 1];
        let image = compression.reconstruct(3, &witness).unwrap();
        assert_eq!(image.len(), 3);

        let weights = [F::from_u64(101), F::from_i64(-37), F::from_u64(83)];
        let transpose = compression.reconstruct_transpose(3, &weights).unwrap();
        assert_eq!(transpose.len(), 9);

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
        let reconstructed = compression.reconstruct(3, &compressed.witness).unwrap();
        assert_eq!(reconstructed, image);

        let explicit_image = vec![F::from_i64(78), F::from_i64(95), F::from_i64(-97)];
        let compressed_explicit = compressor.compress(&explicit_image).unwrap();
        compression
            .check(
                3,
                &compressed_explicit.payload,
                &compressed_explicit.witness,
            )
            .unwrap();
        assert_eq!(
            compression
                .reconstruct(3, &compressed_explicit.witness)
                .unwrap(),
            explicit_image
        );
        assert_ne!(compressed_explicit.witness, compressed.witness);

        let mut tampered_payload = compressed.payload.clone();
        tampered_payload[0] += F::from_u64(1);
        assert_eq!(
            compression.check(3, &tampered_payload, &compressed.witness),
            Err(AkitaError::InvalidProof)
        );

        let mut tampered_witness = compressed.witness.clone();
        tampered_witness[0] = tampered_witness[0].wrapping_add(1);
        assert_eq!(
            compression.check(3, &compressed.payload, &tampered_witness),
            Err(AkitaError::InvalidProof)
        );
    }
}
