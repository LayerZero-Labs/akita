use super::*;

/// Domain tag for deterministic derivation of `K_1` and `K_2`.
const COMPRESSION_MATRIX_DOMAIN_TAG: &[u8] = b"akita.whiteout.bin_compress.v1";
/// Two-level negative-binary Ajtai compression chain for a `Q128Offset6A23801F`
/// image of length `image_len`:
///
/// 1. `xi_1 = Bin(t_p) ∈ {-1, 0}^{128 * image_len}` with `G_1 xi_1 = t_p`.
/// 2. `j = K_1 xi_1 ∈ R_32` (`32` field elements, rank-1 169-bit ADPS16 SIS).
/// 3. `xi_2 = Bin(j) ∈ {-1, 0}^{128 * 32}` with `G_1 xi_2 = j`.
/// 4. `cm(t_p) = K_2 xi_2 ∈ R_16` (`16` field elements = 256 bytes, rank-1 169-bit SIS).
pub struct TwoLevelBinaryCompression<F: Field + CanonicalEncoding> {
    image_len: usize,
    map1: CompressionMapPlan,
    map2: CompressionMapPlan,
    /// `K_1`: length `map1.input_width()` over `R_32`.
    k1_rings: Vec<CyclotomicRing<F, COMPRESSION_D1>>,
    /// Prepared CRT+NTT form of `K_1`.
    k1_ntt: Vec<CyclotomicCrtNtt<i32, Q128_NUM_PRIMES, COMPRESSION_D1>>,
    /// `K_2`: length `map2.input_width()` (`256`) over `R_16`.
    k2_rings: Vec<CyclotomicRing<F, COMPRESSION_D2>>,
    /// Prepared CRT+NTT form of `K_2`.
    k2_ntt: Vec<CyclotomicCrtNtt<i32, Q128_NUM_PRIMES, COMPRESSION_D2>>,
    params_d1: CrtNttParamSet<i32, Q128_NUM_PRIMES, COMPRESSION_D1>,
    params_d2: CrtNttParamSet<i32, Q128_NUM_PRIMES, COMPRESSION_D2>,
}

impl<F: Field + CanonicalEncoding> TwoLevelBinaryCompression<F> {
    /// Deterministically derive a certified 2-level binary Ajtai compressor for
    /// `image_len` field elements from `seed`.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] if `image_len` is zero, not a multiple
    /// of `32`, or exceeds the 169-bit ADPS16 compression width cap (`15,115` elements).
    pub fn new(seed: [u8; 32], image_len: usize) -> Result<Self, AkitaError> {
        if image_len == 0 || !image_len.is_multiple_of(COMPRESSION_D1) {
            return Err(AkitaError::InvalidSetup(format!(
                "2-level binary compression requires nonempty multiple of {COMPRESSION_D1}, got {image_len}"
            )));
        }
        let profile = SisModulusProfileId::Q128Offset6A23801F;
        let map1 = CompressionMapPlan::new(profile, image_len, COMPRESSION_D1, 1)?;
        let map2 = CompressionMapPlan::new(profile, COMPRESSION_D1, COMPRESSION_D2, 1)?;

        let mut hasher = Shake256::default();
        hasher.update(COMPRESSION_MATRIX_DOMAIN_TAG);
        hasher.update(&seed);
        hasher.update(&(image_len as u64).to_le_bytes());
        let mut reader = hasher.finalize_xof();

        let k1_flat =
            sample_uniform_fields_xof::<F>(&mut reader, map1.input_width() * COMPRESSION_D1)?;
        let k2_flat =
            sample_uniform_fields_xof::<F>(&mut reader, map2.input_width() * COMPRESSION_D2)?;

        let params_d1 = CrtNttParamSet::<i32, Q128_NUM_PRIMES, COMPRESSION_D1>::new(q128_primes());
        let params_d2 = CrtNttParamSet::<i32, Q128_NUM_PRIMES, COMPRESSION_D2>::new(q128_primes());

        let k1_rings: Vec<CyclotomicRing<F, COMPRESSION_D1>> = k1_flat
            .chunks_exact(COMPRESSION_D1)
            .map(CyclotomicRing::from_slice)
            .collect();
        let k1_ntt: Vec<_> = k1_rings
            .iter()
            .map(|r| CyclotomicCrtNtt::from_ring(r, &params_d1))
            .collect();

        let k2_rings: Vec<CyclotomicRing<F, COMPRESSION_D2>> = k2_flat
            .chunks_exact(COMPRESSION_D2)
            .map(CyclotomicRing::from_slice)
            .collect();
        let k2_ntt: Vec<_> = k2_rings
            .iter()
            .map(|r| CyclotomicCrtNtt::from_ring(r, &params_d2))
            .collect();

        Ok(Self {
            image_len,
            map1,
            map2,
            k1_rings,
            k1_ntt,
            k2_rings,
            k2_ntt,
            params_d1,
            params_d2,
        })
    }

    /// Level-1 compression map plan (`R_32`, rank 1).
    #[inline]
    #[must_use]
    pub const fn map1(&self) -> CompressionMapPlan {
        self.map1
    }

    /// Level-2 compression map plan (`R_16`, rank 1).
    #[inline]
    #[must_use]
    pub const fn map2(&self) -> CompressionMapPlan {
        self.map2
    }

    /// Level-1 Ajtai compression matrix `K_1` (`1 × w_1` over `R_32`).
    #[inline]
    #[must_use]
    pub fn k1_rings(&self) -> &[CyclotomicRing<F, COMPRESSION_D1>] {
        &self.k1_rings
    }

    /// Level-2 Ajtai compression matrix `K_2` (`1 × 256` over `R_16`).
    #[inline]
    #[must_use]
    pub fn k2_rings(&self) -> &[CyclotomicRing<F, COMPRESSION_D2>] {
        &self.k2_rings
    }

    /// Length of `xi_1` in `{-1, 0}` digits (`128 * image_len`).
    #[inline]
    #[must_use]
    pub fn xi1_len(&self) -> usize {
        self.map1.real_digit_count()
    }

    /// Length of `xi_2` in `{-1, 0}` digits (`128 * 32 = 4096`).
    #[inline]
    #[must_use]
    pub fn xi2_len(&self) -> usize {
        self.map2.real_digit_count()
    }

    /// Apply `K_1` to `xi_1` (length `128 * image_len`, entries in `{-1, 0}`),
    /// returning `j ∈ R_32` as 32 field elements.
    pub fn apply_k1(&self, xi1: &[i8]) -> Result<[F; COMPRESSION_D1], AkitaError> {
        let expected = self.map1.real_digit_count();
        if xi1.len() != expected {
            return Err(AkitaError::InvalidSize {
                expected,
                actual: xi1.len(),
            });
        }
        let mut acc = CyclotomicCrtNtt::<i32, Q128_NUM_PRIMES, COMPRESSION_D1>::zero();
        let mut col_ntt = CyclotomicCrtNtt::<i32, Q128_NUM_PRIMES, COMPRESSION_D1>::zero();
        for (col_idx, chunk) in xi1.chunks_exact(COMPRESSION_D1).enumerate() {
            let coeffs: [i32; COMPRESSION_D1] = core::array::from_fn(|i| i32::from(chunk[i]));
            col_ntt.assign_centered_i32_ct(&coeffs, &self.params_d1);
            acc.add_assign_pointwise_mul(&self.k1_ntt[col_idx], &col_ntt, &self.params_d1);
        }
        let out = acc.to_ring_ct::<F>(&self.params_d1);
        col_ntt.wipe();
        acc.wipe();
        Ok(*out.coefficients())
    }

    /// Apply `K_2` to `xi_2` (length `4096`, entries in `{-1, 0}`),
    /// returning `cm(t_p) ∈ R_16` as 16 field elements.
    pub fn apply_k2(&self, xi2: &[i8]) -> Result<[F; COMPRESSION_D2], AkitaError> {
        let expected = self.map2.real_digit_count();
        if xi2.len() != expected {
            return Err(AkitaError::InvalidSize {
                expected,
                actual: xi2.len(),
            });
        }
        let mut acc = CyclotomicCrtNtt::<i32, Q128_NUM_PRIMES, COMPRESSION_D2>::zero();
        let mut col_ntt = CyclotomicCrtNtt::<i32, Q128_NUM_PRIMES, COMPRESSION_D2>::zero();
        for (col_idx, chunk) in xi2.chunks_exact(COMPRESSION_D2).enumerate() {
            let coeffs: [i32; COMPRESSION_D2] = core::array::from_fn(|i| i32::from(chunk[i]));
            col_ntt.assign_centered_i32_ct(&coeffs, &self.params_d2);
            acc.add_assign_pointwise_mul(&self.k2_ntt[col_idx], &col_ntt, &self.params_d2);
        }
        let out = acc.to_ring_ct::<F>(&self.params_d2);
        col_ntt.wipe();
        acc.wipe();
        Ok(*out.coefficients())
    }

    /// Reconstruct `G_1 * digits` for a bit-major negative-binary slice of length
    /// `128 * output_len`.
    pub fn apply_g1(output_len: usize, digits: &[i8]) -> Result<Vec<F>, AkitaError> {
        let field_bits = usize::try_from(F::MODULUS_BITS)
            .map_err(|_| AkitaError::InvalidSetup("field bit width overflow".into()))?;
        let expected = output_len
            .checked_mul(field_bits)
            .ok_or_else(|| AkitaError::InvalidSetup("gadget length overflow".into()))?;
        if digits.len() != expected {
            return Err(AkitaError::InvalidSize {
                expected,
                actual: digits.len(),
            });
        }
        let mut out = vec![F::zero(); output_len];
        let mut power = F::one();
        for bit in 0..field_bits {
            let row = &digits[bit * output_len..(bit + 1) * output_len];
            for (dst, &d) in out.iter_mut().zip(row.iter()) {
                if d != 0 {
                    *dst += F::from_i64(i64::from(d)) * power;
                }
            }
            power += power;
        }
        Ok(out)
    }

    /// Apply the transpose of `G_1` to `weights` (length `output_len`), returning a
    /// length `128 * output_len` vector over `F`.
    pub fn apply_g1_transpose(weights: &[F]) -> Result<Vec<F>, AkitaError> {
        let field_bits = usize::try_from(F::MODULUS_BITS)
            .map_err(|_| AkitaError::InvalidSetup("field bit width overflow".into()))?;
        let out_len = weights
            .len()
            .checked_mul(field_bits)
            .ok_or_else(|| AkitaError::InvalidSetup("gadget transpose length overflow".into()))?;
        let mut out = Vec::with_capacity(out_len);
        let mut power = F::one();
        for _ in 0..field_bits {
            for &w in weights {
                out.push(w * power);
            }
            power += power;
        }
        Ok(out)
    }

    /// Apply the transpose of `K_1` (`1 × w_1` over `R_32`) to 32 field weights,
    /// returning length `xi1_len` weights over `F`.
    pub fn apply_k1_transpose(&self, weights: &[F; COMPRESSION_D1]) -> Vec<F> {
        eval_ring_mat_transpose_ntt(&self.k1_ntt, 1, self.k1_ntt.len(), &self.params_d1, weights)
    }

    /// Apply the transpose of `K_2` (`1 × 256` over `R_16`) to 16 field weights,
    /// returning length `xi2_len` weights over `F`.
    pub fn apply_k2_transpose(&self, weights: &[F; COMPRESSION_D2]) -> Vec<F> {
        eval_ring_mat_transpose_ntt(&self.k2_ntt, 1, self.k2_ntt.len(), &self.params_d2, weights)
    }

    /// Succinct verifier MLE evaluation of `K_1^T weights` placed at `offset`
    /// (`offset % 32 == 0`).
    pub(crate) fn eval_k1_transpose_mle_le(
        &self,
        weights: &[F; COMPRESSION_D1],
        offset: usize,
        r: &[F],
    ) -> F {
        eval_ring_mat_transpose_mle_le(&self.k1_rings, 1, self.k1_rings.len(), weights, offset, r)
    }

    /// Succinct verifier MLE evaluation of `K_2^T weights` placed at `offset`
    /// (`offset % 16 == 0`).
    pub(crate) fn eval_k2_transpose_mle_le(
        &self,
        weights: &[F; COMPRESSION_D2],
        offset: usize,
        r: &[F],
    ) -> F {
        eval_ring_mat_transpose_mle_le(&self.k2_rings, 1, self.k2_rings.len(), weights, offset, r)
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
}

impl<F: Field + CanonicalEncoding> ImageCompression<F> for TwoLevelBinaryCompression<F> {
    fn payload_len(&self, image_len: usize) -> Result<usize, AkitaError> {
        self.check_image_len(image_len)?;
        Ok(COMPRESSED_PAYLOAD_LEN)
    }

    fn witness_len(&self, image_len: usize) -> Result<usize, AkitaError> {
        self.check_image_len(image_len)?;
        Ok(self.xi1_len() + self.xi2_len())
    }

    fn reconstruct(&self, image_len: usize, witness: &[i8]) -> Result<Vec<F>, AkitaError> {
        self.check_image_len(image_len)?;
        let expected = self.xi1_len() + self.xi2_len();
        if witness.len() != expected {
            return Err(AkitaError::InvalidSize {
                expected,
                actual: witness.len(),
            });
        }
        Self::apply_g1(image_len, &witness[..self.xi1_len()])
    }

    fn reconstruct_transpose(&self, image_len: usize, weights: &[F]) -> Result<Vec<F>, AkitaError> {
        self.check_image_len(image_len)?;
        if weights.len() != image_len {
            return Err(AkitaError::InvalidSize {
                expected: image_len,
                actual: weights.len(),
            });
        }
        let mut out = Self::apply_g1_transpose(weights)?;
        out.resize(self.xi1_len() + self.xi2_len(), F::zero());
        Ok(out)
    }

    fn check(&self, image_len: usize, payload: &[F], witness: &[i8]) -> Result<(), AkitaError> {
        self.check_image_len(image_len)?;
        let xi1_len = self.xi1_len();
        let xi2_len = self.xi2_len();
        if payload.len() != COMPRESSED_PAYLOAD_LEN || witness.len() != xi1_len + xi2_len {
            return Err(AkitaError::InvalidProof);
        }
        if witness.iter().any(|&d| d != 0 && d != -1) {
            return Err(AkitaError::InvalidProof);
        }
        let (xi1, xi2) = witness.split_at(xi1_len);
        // Level 1: K_1 * xi_1 == G_1 * xi_2
        let j_k1 = self.apply_k1(xi1)?;
        let j_g1 = Self::apply_g1(COMPRESSION_D1, xi2)?;
        if j_k1.as_slice() != j_g1.as_slice() {
            return Err(AkitaError::InvalidProof);
        }
        // Level 2: K_2 * xi_2 == payload
        let cm_k2 = self.apply_k2(xi2)?;
        if cm_k2.as_slice() != payload {
            return Err(AkitaError::InvalidProof);
        }
        Ok(())
    }
}

impl<F: Field + CanonicalEncoding> ImageCompressor<F> for TwoLevelBinaryCompression<F> {
    fn compress(&self, image: &[F]) -> Result<CompressedImage<F>, AkitaError> {
        self.check_image_len(image.len())?;
        let packed1 = PackedNegativeBinary::from_coefficients(self.map1, image)?;
        let rows1 = packed1.expand_rows::<COMPRESSION_D1>()?;
        let mut xi1 = Vec::with_capacity(self.xi1_len());
        for row in &rows1 {
            xi1.extend_from_slice(row);
        }
        let j = self.apply_k1(&xi1)?;

        let packed2 = PackedNegativeBinary::from_coefficients(self.map2, &j)?;
        let rows2 = packed2.expand_rows::<COMPRESSION_D2>()?;
        let mut xi2 = Vec::with_capacity(self.xi2_len());
        for row in &rows2 {
            xi2.extend_from_slice(row);
        }
        let cm = self.apply_k2(&xi2)?;

        let mut witness = Vec::with_capacity(self.xi1_len() + self.xi2_len());
        witness.extend_from_slice(&xi1);
        witness.extend_from_slice(&xi2);
        Ok(CompressedImage {
            payload: cm.to_vec(),
            witness,
        })
    }
}
