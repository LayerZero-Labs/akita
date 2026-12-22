use super::*;
use akita_types::zk::{ImageCompression, ImageCompressor};

/// Prover-side compressor using the shared prepared matrix prefix.
pub struct PreparedCompression<
    'a,
    F: Field + CanonicalEncoding,
    const D1: usize = COMPRESSION_D1,
    const D2: usize = COMPRESSION_D2,
    const N: usize = Q128_NUM_PRIMES,
>(pub &'a TwoLevelBinaryCompression<F, D1, D2, N>);

impl<F: Field + CanonicalEncoding, const D1: usize, const D2: usize, const N: usize>
    ImageCompression<F> for PreparedCompression<'_, F, D1, D2, N>
{
    fn payload_len(&self, image_len: usize) -> Result<usize, AkitaError> {
        self.0.payload_len(image_len)
    }
    fn witness_len(&self, image_len: usize) -> Result<usize, AkitaError> {
        self.0.witness_len(image_len)
    }
    fn reconstruct(&self, image_len: usize, witness: &[i8]) -> Result<Vec<F>, AkitaError> {
        self.0.reconstruct(image_len, witness)
    }
    fn reconstruct_transpose(&self, image_len: usize, weights: &[F]) -> Result<Vec<F>, AkitaError> {
        self.0.reconstruct_transpose(image_len, weights)
    }
    fn check(&self, image_len: usize, payload: &[F], witness: &[i8]) -> Result<(), AkitaError> {
        self.0.check(image_len, payload, witness)
    }
}

impl<F: Field + CanonicalEncoding, const D1: usize, const D2: usize, const N: usize>
    ImageCompressor<F> for PreparedCompression<'_, F, D1, D2, N>
{
    fn compress(&self, image: &[F]) -> Result<CompressedImage<F>, AkitaError> {
        self.0.check_image_len(image.len())?;
        let xi1 = crate::sigma::encode_negative_binary_bit_major(image)?;
        let xi1 = zeroize::Zeroizing::new(xi1);
        let j = self.apply_k1(&xi1)?;
        let j = crate::secret::SecretFields::new(j);
        let xi2 = crate::sigma::encode_negative_binary_bit_major(&j[..])?;
        let xi2 = zeroize::Zeroizing::new(xi2);
        let cm = self.apply_k2(&xi2)?;
        let mut witness = Vec::with_capacity(xi1.len() + xi2.len());
        witness.extend_from_slice(&xi1);
        witness.extend_from_slice(&xi2);
        Ok(CompressedImage {
            payload: cm.to_vec(),
            witness,
        })
    }
}

impl<F: Field + CanonicalEncoding, const D1: usize, const D2: usize, const N: usize>
    PreparedCompression<'_, F, D1, D2, N>
{
    /// Apply `K_1` to `xi_1` (length `128 * image_len`, entries in `{-1, 0}`),
    /// returning `j ∈ R_32` as 32 field elements.
    pub fn apply_k1(&self, xi1: &[i8]) -> Result<[F; D1], AkitaError> {
        let expected = self.0.map1().real_digit_count();
        if xi1.len() != expected {
            return Err(AkitaError::InvalidSize {
                expected,
                actual: xi1.len(),
            });
        }
        apply_binary_ntt(self.0.k1_ntt(), self.0.map1().input_width(), xi1)
    }

    /// Apply `K_2` to `xi_2` (length `4096`, entries in `{-1, 0}`).
    pub fn apply_k2(&self, xi2: &[i8]) -> Result<[F; D2], AkitaError> {
        let expected = self.0.map2().real_digit_count();
        if xi2.len() != expected {
            return Err(AkitaError::InvalidSize {
                expected,
                actual: xi2.len(),
            });
        }
        apply_binary_ntt(self.0.k2_ntt(), self.0.map2().input_width(), xi2)
    }
}

fn apply_binary_ntt<F: Field + CanonicalEncoding, const D: usize, const N: usize>(
    matrix: &PreparedMatrix<D, N>,
    cols: usize,
    digits: &[i8],
) -> Result<[F; D], AkitaError> {
    let out = crate::secret::SecretFields::new(apply_ring_matrix(
        &matrix.rings[..cols],
        1,
        cols,
        &matrix.params,
        digits,
    )?);
    <[F; D]>::try_from(&out[..])
        .map_err(|_| AkitaError::InvalidSetup("invalid compression output size".into()))
}
