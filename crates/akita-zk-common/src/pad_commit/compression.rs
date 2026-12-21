use super::*;

/// Two-level negative-binary Ajtai compression. The first matrix maps
/// the image's bit planes to `R_D1`. The second maps the resulting bit
/// planes to `R_D2`. Both profiles produce a 256-byte commitment.
pub struct TwoLevelBinaryCompression<
    F: Field + CanonicalEncoding,
    const D1: usize = COMPRESSION_D1,
    const D2: usize = COMPRESSION_D2,
    const N: usize = Q128_NUM_PRIMES,
> {
    image_len: usize,
    pub(crate) primes: [akita_algebra::ntt::NttPrime<i32>; N],
    map1: CompressionMapPlan,
    map2: CompressionMapPlan,
    expanded: Arc<AkitaExpandedSetup<F>>,
    k1_ntt: Arc<std::sync::OnceLock<PreparedMatrix<D1, N>>>,
    k1_prefix_width: usize,
    k2_ntt: Arc<std::sync::OnceLock<PreparedMatrix<D2, N>>>,
}

impl<F: Field + CanonicalEncoding, const D1: usize, const D2: usize, const N: usize>
    TwoLevelBinaryCompression<F, D1, D2, N>
{
    pub(crate) fn profile() -> Result<SisModulusProfileId, AkitaError> {
        use crate::{AkitaZkProfile, Q128Profile, Q64Ext2Profile};
        let modulus_minus_one = (-F::one()).to_u128_checked();
        for (profile, d1, d2, n) in [
            (
                Q128Profile::MODULUS_PROFILE,
                Q128Profile::COMPRESSION_D1,
                Q128Profile::COMPRESSION_D2,
                Q128Profile::CRT_NUM_PRIMES,
            ),
            (
                Q64Ext2Profile::MODULUS_PROFILE,
                Q64Ext2Profile::COMPRESSION_D1,
                Q64Ext2Profile::COMPRESSION_D2,
                Q64Ext2Profile::CRT_NUM_PRIMES,
            ),
        ] {
            if modulus_minus_one == Some(profile.modulus() - 1) && (D1, D2, N) == (d1, d2, n) {
                return Ok(profile);
            }
        }
        Err(AkitaError::InvalidSetup(
            "unsupported compression field or dimensions".into(),
        ))
    }

    /// Deterministically derive a certified 2-level binary Ajtai compressor for
    /// `image_len` field elements from `seed`.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] if `image_len` is zero, not a multiple
    /// of `32`, or exceeds the 169-bit ADPS16 compression width cap (`15,115` elements).
    pub fn new(seed: [u8; 32], image_len: usize) -> Result<Self, AkitaError> {
        let (map1, map2) = compression_maps(Self::profile()?, image_len, D1, D2)?;
        let required = map1.padded_digit_count().max(map2.padded_digit_count());
        let expanded =
            AkitaExpandedSetup::derive_stream(AkitaSetupSeed::shake256_paged_v1(seed), required)?;
        Self::from_expanded(Arc::new(expanded), image_len)
    }

    /// Borrow the certified compression matrices from the regular setup prefix.
    pub fn from_expanded(
        expanded: Arc<AkitaExpandedSetup<F>>,
        image_len: usize,
    ) -> Result<Self, AkitaError> {
        let profile = Self::profile()?;
        let (map1, map2) = compression_maps(profile, image_len, D1, D2)?;
        // The four-prime Q64 prover profile uses the same roots as the
        // Q128 profile through all admitted tail ring dimensions (D <= 512).
        let table = q128_primes();
        let primes = table
            .get(..N)
            .ok_or_else(|| {
                AkitaError::InvalidSetup("invalid CRT prime count for compression".into())
            })?
            .try_into()
            .map_err(|_| {
                AkitaError::InvalidSetup("invalid CRT prime count for compression".into())
            })?;
        // K_1 and K_2 each view the prefix at offset zero. Separate equations
        // apply them to disjoint digit segments, linked by G_1; no row allows
        // cancellation between two inputs to the same aliased matrix.
        expanded
            .shared_matrix()
            .ring_view::<D1>(1, map1.input_width())?;
        expanded
            .shared_matrix()
            .ring_view::<D2>(1, map2.input_width())?;
        Ok(Self {
            image_len,
            primes,
            map1,
            map2,
            expanded,
            k1_ntt: Arc::default(),
            k1_prefix_width: map1.input_width(),
            k2_ntt: Arc::default(),
        })
    }

    pub fn k1_ntt(&self) -> &PreparedMatrix<D1, N> {
        self.k1_ntt.get_or_init(|| {
            let prefix = self
                .expanded
                .shared_matrix()
                .ring_view::<D1>(1, self.k1_prefix_width)
                .expect("validated shared compression prefix");
            PreparedMatrix::new(prefix.as_slice(), self.primes)
        })
    }

    pub fn k2_ntt(&self) -> &PreparedMatrix<D2, N> {
        self.k2_ntt.get_or_init(|| {
            PreparedMatrix::new(
                self.k2_rings().expect("validated compression view"),
                self.primes,
            )
        })
    }

    /// The compression maps all view the same offset-zero coefficient stream.
    /// Share the longest prepared K1 prefix and the common K2 matrix.
    pub(crate) fn share_prepared_prefixes(compressors: &mut [&mut Self]) {
        let Some(widest) = compressors.iter().max_by_key(|c| c.k1_prefix_width) else {
            return;
        };
        let k1 = Arc::clone(&widest.k1_ntt);
        let k2 = Arc::clone(&widest.k2_ntt);
        let width = widest.k1_prefix_width;
        for c in compressors {
            c.k1_prefix_width = width;
            c.k1_ntt = Arc::clone(&k1);
            c.k2_ntt = Arc::clone(&k2);
        }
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
    pub fn k1_rings(&self) -> Result<&[CyclotomicRing<F, D1>], AkitaError> {
        self.expanded
            .shared_matrix()
            .ring_view::<D1>(1, self.map1.input_width())
            .map(|view| view.as_slice())
    }

    /// Level-2 Ajtai compression matrix `K_2` (`1 × 256` over `R_16`).
    #[inline]
    pub fn k2_rings(&self) -> Result<&[CyclotomicRing<F, D2>], AkitaError> {
        self.expanded
            .shared_matrix()
            .ring_view::<D2>(1, self.map2.input_width())
            .map(|view| view.as_slice())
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
                let digit = F::from_u64(u64::from((d as u8) ^ 128)) - F::from_u64(128);
                *dst = power.mul_add(digit, *dst);
            }
            power += power;
        }
        Ok(out)
    }

    /// Apply the transpose of `G_1` to `weights` (length `output_len`), returning a
    /// length `128 * output_len` vector over `F`.
    pub fn apply_g1_transpose<E: Field>(weights: &[E]) -> Result<Vec<E>, AkitaError> {
        let field_bits = usize::try_from(F::MODULUS_BITS)
            .map_err(|_| AkitaError::InvalidSetup("field bit width overflow".into()))?;
        let out_len = weights
            .len()
            .checked_mul(field_bits)
            .ok_or_else(|| AkitaError::InvalidSetup("gadget transpose length overflow".into()))?;
        #[cfg(feature = "parallel")]
        if out_len >= (1 << 15) {
            use rayon::prelude::*;
            const PANEL_BITS: usize = 8;
            let mut out = vec![E::zero(); out_len];
            let mut powers = Vec::with_capacity(field_bits.div_ceil(PANEL_BITS));
            let mut power = E::one();
            let panel_scale = E::from_u64(1 << PANEL_BITS);
            for _ in (0..field_bits).step_by(PANEL_BITS) {
                powers.push(power);
                power *= panel_scale;
            }
            out.par_chunks_mut(PANEL_BITS * weights.len())
                .zip(powers)
                .for_each(|(panel, scale)| {
                    let (first, rest) = panel.split_at_mut(weights.len());
                    for (dst, &weight) in first.iter_mut().zip(weights) {
                        *dst = weight * scale;
                    }
                    let mut prev = first;
                    for plane in rest.chunks_exact_mut(weights.len()) {
                        for (dst, &value) in plane.iter_mut().zip(prev.iter()) {
                            *dst = value + value;
                        }
                        prev = plane;
                    }
                });
            return Ok(out);
        }
        let mut out = Vec::with_capacity(out_len);
        if field_bits > 0 {
            out.extend_from_slice(weights);
        }
        for _ in 1..field_bits {
            let start = out.len() - weights.len();
            for i in start..out.len() {
                out.push(out[i] + out[i]);
            }
        }
        Ok(out)
    }

    /// Add the scaled transpose of `G_1` in bit-major order.
    pub fn add_g1_transpose<E: Field>(
        weights: &[E],
        scale: E,
        out: &mut [E],
    ) -> Result<(), AkitaError> {
        let field_bits = usize::try_from(F::MODULUS_BITS)
            .map_err(|_| AkitaError::InvalidSetup("field bit width overflow".into()))?;
        let width = weights.len();
        let expected = akita_error::checked::product([width, field_bits])
            .ok_or_else(|| AkitaError::InvalidSetup("gadget transpose length overflow".into()))?;
        if expected != out.len() {
            return Err(AkitaError::InvalidSize {
                expected,
                actual: out.len(),
            });
        }
        if out.is_empty() {
            return Ok(());
        }
        const PANEL_BITS: usize = 8;
        let panel_len = PANEL_BITS.min(field_bits) * width;
        let panel_radix = E::from_u64(1 << PANEL_BITS);
        let mut powers = Vec::with_capacity(field_bits.div_ceil(PANEL_BITS));
        let mut power = scale;
        for _ in (0..field_bits).step_by(PANEL_BITS) {
            powers.push(power);
            power *= panel_radix;
        }
        let add_panel = |(panel, power): (&mut [E], E)| {
            for (i, &weight) in weights.iter().enumerate() {
                let mut value = weight * power;
                for plane in panel.chunks_exact_mut(width) {
                    plane[i] += value;
                    value += value;
                }
            }
        };
        #[cfg(feature = "parallel")]
        if out.len() >= 1 << 15 {
            use rayon::prelude::*;
            out.par_chunks_mut(panel_len)
                .zip(powers)
                .for_each(add_panel);
            return Ok(());
        }
        out.chunks_mut(panel_len).zip(powers).for_each(add_panel);
        Ok(())
    }

    /// Apply the transpose of `K_1` (`1 × w_1` over `R_32`) to 32 field weights,
    /// returning length `xi1_len` weights over `F`.
    pub fn apply_k1_transpose(&self, weights: &[F; D1]) -> Result<Vec<F>, AkitaError> {
        eval_ring_mat_transpose_ntt(
            &self.k1_ntt().rings[..self.map1.input_width()],
            1,
            self.map1.input_width(),
            &self.k1_ntt().params,
            weights,
        )
    }

    /// Apply the transpose of `K_2` (`1 × 256` over `R_16`) to 16 field weights,
    /// returning length `xi2_len` weights over `F`.
    pub fn apply_k2_transpose(&self, weights: &[F; D2]) -> Result<Vec<F>, AkitaError> {
        eval_ring_mat_transpose_ntt(
            &self.k2_ntt().rings,
            1,
            self.map2.input_width(),
            &self.k2_ntt().params,
            weights,
        )
    }

    /// Succinct verifier MLE evaluation of `K_1^T weights` placed at `offset`
    /// (`offset % 32 == 0`).
    pub fn eval_k1_transpose_mle_le<W: crate::pad_commit::MatrixWeight<F>>(
        &self,
        weights: &[W; D1],
        offset: usize,
        r: &[W],
    ) -> Result<W, AkitaError> {
        eval_ring_mat_transpose_mle_le(
            self.k1_rings()?,
            1,
            self.map1.input_width(),
            weights,
            offset,
            r,
        )
    }

    /// Succinct verifier MLE evaluation of `K_2^T weights` placed at `offset`
    /// (`offset % 16 == 0`).
    pub fn eval_k2_transpose_mle_le<W: crate::pad_commit::MatrixWeight<F>>(
        &self,
        weights: &[W; D2],
        offset: usize,
        r: &[W],
    ) -> Result<W, AkitaError> {
        eval_ring_mat_transpose_mle_le(
            self.k2_rings()?,
            1,
            self.map2.input_width(),
            weights,
            offset,
            r,
        )
    }

    pub fn check_image_len(&self, image_len: usize) -> Result<(), AkitaError> {
        if image_len != self.image_len {
            return Err(AkitaError::InvalidSize {
                expected: self.image_len,
                actual: image_len,
            });
        }
        Ok(())
    }
}

impl<F: Field + CanonicalEncoding, const D1: usize, const D2: usize, const N: usize>
    ImageCompression<F> for TwoLevelBinaryCompression<F, D1, D2, N>
{
    fn payload_len(&self, image_len: usize) -> Result<usize, AkitaError> {
        self.check_image_len(image_len)?;
        Ok(D2)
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
        if payload.len() != D2 || witness.len() != xi1_len + xi2_len {
            return Err(AkitaError::InvalidProof);
        }
        if witness.iter().any(|&d| d != 0 && d != -1) {
            return Err(AkitaError::InvalidProof);
        }
        let (xi1, xi2) = witness.split_at(xi1_len);
        // Level 1: K_1 * xi_1 == G_1 * xi_2
        let j_k1 = apply_binary_public(self.k1_rings()?, xi1);
        let j_g1 = Self::apply_g1(D1, xi2)?;
        if j_k1.as_slice() != j_g1.as_slice() {
            return Err(AkitaError::InvalidProof);
        }
        // Level 2: K_2 * xi_2 == payload
        let cm_k2 = apply_binary_public(self.k2_rings()?, xi2);
        if cm_k2.as_slice() != payload {
            return Err(AkitaError::InvalidProof);
        }
        Ok(())
    }
}

fn compression_maps(
    profile: SisModulusProfileId,
    image_len: usize,
    d1: usize,
    d2: usize,
) -> Result<(CompressionMapPlan, CompressionMapPlan), AkitaError> {
    if image_len == 0 || !image_len.is_multiple_of(d1) {
        return Err(AkitaError::InvalidSetup(format!(
            "2-level binary compression requires nonempty multiple of {d1}, got {image_len}"
        )));
    }
    Ok((
        CompressionMapPlan::new(profile, image_len, d1, 1)?,
        CompressionMapPlan::new(profile, d1, d2, 1)?,
    ))
}

pub(crate) fn compression_matrix_elements(
    profile: SisModulusProfileId,
    image_len: usize,
) -> Result<usize, AkitaError> {
    let [d1, d2] = akita_params::compression::compression_ring_dimensions(profile);
    let (map1, map2) = compression_maps(profile, image_len, d1, d2)?;
    Ok(map1.padded_digit_count().max(map2.padded_digit_count()))
}

fn apply_binary_public<F: Field, const D: usize>(
    rings: &[CyclotomicRing<F, D>],
    digits: &[i8],
) -> [F; D] {
    let result = rings.iter().zip(digits.chunks_exact(D)).fold(
        CyclotomicRing::zero(),
        |acc, (ring, digits)| {
            let input = CyclotomicRing::from_coefficients(core::array::from_fn(|i| {
                F::from_i64(i64::from(digits[i]))
            }));
            acc + *ring * input
        },
    );
    *result.coefficients()
}
