use super::*;
use akita_params::CompressionMapPlan;

/// Compress `image` with the two-level binary compressor: `xi_1 = Bin(image)`,
/// `j = K_1 xi_1`, `xi_2 = Bin(j)` and payload `K_2 xi_2`. The witness is
/// `xi_1 || xi_2`.
pub fn compress_image<
    F: Field + CanonicalEncoding,
    const D1: usize,
    const D2: usize,
    const N: usize,
>(
    compression: &TwoLevelBinaryCompression<F, D1, D2, N>,
    image: &[F],
) -> Result<CompressedImage<F>, AkitaError> {
    compression.check_image_len(image.len())?;
    let xi1 = crate::sigma::encode_negative_binary_bit_major(image)?;
    let xi1 = zeroize::Zeroizing::new(xi1);
    let j = apply_binary_ntt::<F, D1, N>(compression.k1_ntt()?, compression.map1(), &xi1)?;
    let j = crate::secret::SecretFields::new(j);
    let xi2 = crate::sigma::encode_negative_binary_bit_major(&j[..])?;
    let xi2 = zeroize::Zeroizing::new(xi2);
    let cm = apply_binary_ntt::<F, D2, N>(compression.k2_ntt()?, compression.map2(), &xi2)?;
    let mut witness = Vec::with_capacity(xi1.len() + xi2.len());
    witness.extend_from_slice(&xi1);
    witness.extend_from_slice(&xi2);
    Ok(CompressedImage {
        payload: cm.to_vec(),
        witness,
    })
}

/// Apply one compression matrix to the `{-1, 0}` digits of its map input.
fn apply_binary_ntt<F: Field + CanonicalEncoding, const D: usize, const N: usize>(
    matrix: &PreparedMatrix<D, N>,
    map: CompressionMapPlan,
    digits: &[i8],
) -> Result<[F; D], AkitaError> {
    let expected = map.real_digit_count();
    if digits.len() != expected {
        return Err(AkitaError::InvalidSize {
            expected,
            actual: digits.len(),
        });
    }
    let cols = map.input_width();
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
