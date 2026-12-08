//! Statistically hiding pad commitment (`A_p`), hidden cross-term row (`L`),
//! and 2-level negative-binary Ajtai compression (`ImageCompression` / `ImageCompressor`).
//!
//! Layout of the pad commitment witness vector `s_p = (dig(p) || dig(g) || r_p)`:
//! - `dig(p)`: balanced base-16 digits (`[-8, 7]`, 32 digits per `Fp128` scalar,
//!   stored contiguously per pad and zero-padded to whole `R_{d_p}` ring columns).
//! - `dig(g)`: balanced base-16 digits of the uniform zero-constant-term mask
//!   `g ∈ R_64` (`ct(g) = 0`, `64 * 32 = 2048` digits, exact multiple of `d_p ∈ {128, 256, 512}`).
//! - `r_p`: uniform balanced base-16 LHL hiding salt sized via
//!   [`akita_params::whiteout::hiding_randomness_columns`] with [`HiddenRows::StrideZero`]
//!   so `(A_p s_p, L r_p)` is jointly statistically hidden (`<= 2^-128`).

#[cfg(feature = "prover")]
use akita_algebra::ring::cyclotomic::BalancedDecomposePow2Params;
use akita_algebra::{
    tables::{q128_primes, Q128_NUM_PRIMES},
    CanonicalEncoding, CrtNttParamSet, CyclotomicCrtNtt, CyclotomicRing, Field,
};
#[cfg(feature = "prover")]
use akita_algebra::balanced_decompose_coefficients_pow2_i8_into_ct;
#[cfg(feature = "prover")]
use akita_constant_time::run_secret;
use akita_error::AkitaError;
use akita_params::whiteout::{
    hiding_randomness_columns, DigitAlphabet, HiddenImage, HiddenRows, WhiteoutL2Plan,
    MIN_RESIDUAL_SIGMA_BINDING_RANK, RESIDUAL_RANDOMNESS_LOG_BASIS,
};
use akita_params::{CompressionMapPlan, PackedNegativeBinary, SisModulusProfileId};
use akita_types::zk::{CompressedImage, ImageCompression, ImageCompressor};
use jolt_transcript::Transcript as JoltTranscript;
#[cfg(feature = "prover")]
use jolt_transcript::ProverTranscript;
use jolt_transcript::VerifierTranscript;
#[cfg(feature = "prover")]
use jolt_zk::masking::CommittedPads;
use jolt_zk::masking::{CommittedPadsView, PadLayout, PadPayload, ZkError};
#[cfg(feature = "prover")]
use rand_core::{CryptoRng, RngCore};
use serde::{Deserialize, Serialize};
use shake::digest::{ExtendableOutput, Update, XofReader};
use shake::Shake256;
use spongefish::Encoding;

/// Challenge ring dimension for the zero-constant-term mask `g ∈ R_64` and cross-term `L`.
pub const CHALLENGE_RING_DIM: usize = 64;

/// Balanced base-16 digits per 128-bit field element (`16^32 = 2^128 > q`).
pub const PAD_DIGITS_PER_SCALAR: usize = 32;

/// First-level binary compression ring dimension for `Q128Offset6A23801F`.
pub const COMPRESSION_D1: usize = 32;

/// Second-level (terminal) binary compression ring dimension for `Q128Offset6A23801F`.
pub const COMPRESSION_D2: usize = 16;

/// Terminal compressed commitment length in `Fp128` elements (`16 * 16 = 256` bytes).
pub const COMPRESSED_PAYLOAD_LEN: usize = COMPRESSION_D2;

/// Domain tag for deterministic derivation of `A_p` and `A_{p,extra}`.
const PAD_MATRIX_DOMAIN_TAG: &[u8] = b"akita.whiteout.pad_matrix.v1";

/// Domain tag for deterministic derivation of `K_1` and `K_2`.
const COMPRESSION_MATRIX_DOMAIN_TAG: &[u8] = b"akita.whiteout.bin_compress.v1";

/// Deterministically sample `count` uniform field elements from a SHAKE256 XOF
/// reader via unbiased rejection sampling.
fn sample_uniform_fields_xof<F: Field + CanonicalEncoding>(
    reader: &mut impl XofReader,
    count: usize,
) -> Result<Vec<F>, AkitaError> {
    let modulus = (-F::one())
        .to_u128_checked()
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| AkitaError::InvalidSetup("field modulus exceeds u128".into()))?;
    let mut out = Vec::with_capacity(count);
    let mut buf = [0u8; 16];
    while out.len() < count {
        reader.read(&mut buf);
        let raw = u128::from_le_bytes(buf);
        if raw < modulus {
            let elem = F::from_u128_reduced(raw);
            out.push(elem);
        }
    }
    Ok(out)
}

/// Sample a uniform field element from a cryptographic RNG via unbiased rejection sampling.
#[cfg(feature = "prover")]
fn sample_uniform_field_rng<F: Field + CanonicalEncoding, R: RngCore + CryptoRng>(
    rng: &mut R,
    modulus: u128,
) -> F {
    let mut buf = [0u8; 16];
    loop {
        rng.fill_bytes(&mut buf);
        let raw = u128::from_le_bytes(buf);
        if raw < modulus {
            return F::from_u128_reduced(raw);
        }
    }
}

/// Checked geometry of a statistically hiding pad commitment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PadCommitmentParams {
    /// Native ring dimension `d_p ∈ {128, 256, 512}`.
    pub ring_dim: usize,
    /// Output module rank `rank_p >= 2`.
    pub rank_p: usize,
    /// Number of scheduled one-time pads `P`.
    pub num_pads: usize,
    /// Number of `R_{d_p}` columns holding `dig(p)` (32 digits per pad, zero-padded).
    pub pad_ring_cols: usize,
    /// Number of `R_{d_p}` columns holding `dig(g)` (`64 * 32 = 2048` digits).
    pub mask_g_ring_cols: usize,
    /// Number of `R_{d_p}` columns holding the LHL hiding salt `r_p`.
    pub salt_ring_cols: usize,
    /// Total witness columns `w_p = pad_ring_cols + mask_g_ring_cols + salt_ring_cols`.
    pub total_cols: usize,
    /// Raw uncompressed image length `rank_p * d_p` in field elements.
    pub image_len: usize,
}

impl PadCommitmentParams {
    /// Construct and validate pad commitment geometry for `ring_dim ∈ {128, 256, 512}`,
    /// `rank_p >= 2`, and `layout`.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] if `ring_dim` is unsupported, `rank_p < 2`,
    /// or LHL sizing fails.
    pub fn new(ring_dim: usize, rank_p: usize, layout: &PadLayout) -> Result<Self, AkitaError> {
        if !matches!(ring_dim, 128 | 256 | 512) {
            return Err(AkitaError::InvalidSetup(format!(
                "pad commitment ring_dim {ring_dim} must be 128, 256, or 512"
            )));
        }
        if rank_p < MIN_RESIDUAL_SIGMA_BINDING_RANK {
            return Err(AkitaError::InvalidSetup(format!(
                "pad commitment rank_p {rank_p} must be at least {MIN_RESIDUAL_SIGMA_BINDING_RANK}"
            )));
        }
        let num_pads = layout.num_pads;
        let pad_digits = num_pads
            .checked_mul(PAD_DIGITS_PER_SCALAR)
            .ok_or_else(|| AkitaError::InvalidSetup("pad digit count overflow".into()))?;
        let pad_ring_cols = pad_digits.div_ceil(ring_dim);
        let mask_g_digits = CHALLENGE_RING_DIM * PAD_DIGITS_PER_SCALAR; // 2048
        debug_assert_eq!(mask_g_digits % ring_dim, 0);
        let mask_g_ring_cols = mask_g_digits / ring_dim;

        let salt_ring_cols = hiding_randomness_columns(
            HiddenImage {
                rows: rank_p,
                ring_dim,
                modulus: SisModulusProfileId::Q128Offset6A23801F,
                hidden: HiddenRows::StrideZero,
            },
            DigitAlphabet {
                log_basis: RESIDUAL_RANDOMNESS_LOG_BASIS,
            },
        )?;

        let total_cols = pad_ring_cols
            .checked_add(mask_g_ring_cols)
            .and_then(|v| v.checked_add(salt_ring_cols))
            .ok_or_else(|| AkitaError::InvalidSetup("pad witness column count overflow".into()))?;
        let image_len = rank_p
            .checked_mul(ring_dim)
            .ok_or_else(|| AkitaError::InvalidSetup("pad image length overflow".into()))?;

        Ok(Self {
            ring_dim,
            rank_p,
            num_pads,
            pad_ring_cols,
            mask_g_ring_cols,
            salt_ring_cols,
            total_cols,
            image_len,
        })
    }

    /// Derive pad commitment geometry directly from a planner-selected [`WhiteoutL2Plan`].
    pub fn from_l2_plan(plan: &WhiteoutL2Plan, layout: &PadLayout) -> Result<Self, AkitaError> {
        let params = Self::new(plan.ring_dimension, plan.rank_p, layout)?;
        debug_assert_eq!(params.salt_ring_cols, plan.pad_salt_columns);
        Ok(params)
    }

    /// Total scalar digit entries in `s_p` (`total_cols * ring_dim`).
    #[inline]
    #[must_use]
    pub const fn total_digits(&self) -> usize {
        self.total_cols * self.ring_dim
    }

    /// Scalar offset of `dig(g)` inside `s_p`.
    #[inline]
    #[must_use]
    pub const fn mask_g_digit_offset(&self) -> usize {
        self.pad_ring_cols * self.ring_dim
    }

    /// Scalar offset of `r_p` inside `s_p`.
    #[inline]
    #[must_use]
    pub const fn salt_digit_offset(&self) -> usize {
        (self.pad_ring_cols + self.mask_g_ring_cols) * self.ring_dim
    }

    /// Stride `d_p / 64` for projecting `R_{d_p}` onto its `R_64` stride-0 component.
    #[inline]
    #[must_use]
    pub const fn stride_to_r64(&self) -> usize {
        self.ring_dim / CHALLENGE_RING_DIM
    }
}

/// Wire-encoded pad commitment wrapping [`PadPayload<F>`] and implementing
/// [`spongefish::Encoding`] (256 canonical little-endian bytes for `Fp128`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WhiteoutPadCommitment<F> {
    /// Compressed 16-element terminal payload (`cm(t_p)`).
    pub payload: Vec<F>,
}

impl<F> WhiteoutPadCommitment<F> {
    /// Convert into [`PadPayload<F>`].
    #[must_use]
    pub fn into_pad_payload(self) -> PadPayload<F> {
        PadPayload {
            payload: self.payload,
        }
    }

    /// Construct from [`PadPayload<F>`].
    #[must_use]
    pub fn from_pad_payload(payload: PadPayload<F>) -> Self {
        Self {
            payload: payload.payload,
        }
    }

    /// View as a [`PadPayload<F>`] clone.
    #[must_use]
    pub fn to_pad_payload(&self) -> PadPayload<F>
    where
        F: Clone,
    {
        PadPayload {
            payload: self.payload.clone(),
        }
    }
}

impl<F: CanonicalEncoding + Encoding> Encoding for WhiteoutPadCommitment<F> {
    fn encode(&self) -> impl AsRef<[u8]> {
        let mut bytes = Vec::with_capacity(self.payload.len() * F::NUM_BYTES);
        for elem in &self.payload {
            bytes.extend_from_slice(elem.encode().as_ref());
        }
        bytes
    }
}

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
        let w_ring = CyclotomicRing::<F, COMPRESSION_D1>::from_coefficients(*weights);
        let mut out = Vec::with_capacity(self.xi1_len());
        for col in &self.k1_rings {
            let adj = col.sigma_m1() * w_ring;
            out.extend_from_slice(adj.coefficients());
        }
        out
    }

    /// Apply the transpose of `K_2` (`1 × 256` over `R_16`) to 16 field weights,
    /// returning length `xi2_len` weights over `F`.
    pub fn apply_k2_transpose(&self, weights: &[F; COMPRESSION_D2]) -> Vec<F> {
        let w_ring = CyclotomicRing::<F, COMPRESSION_D2>::from_coefficients(*weights);
        let mut out = Vec::with_capacity(self.xi2_len());
        for col in &self.k2_rings {
            let adj = col.sigma_m1() * w_ring;
            out.extend_from_slice(adj.coefficients());
        }
        out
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

/// Dimension-dispatched storage for `A_p` (`rank_p × total_cols`) and
/// `A_{p,extra}` (`1 × salt_ring_cols`) in both ring and prepared CRT+NTT form.
enum PadMatrixImpl<F: Field + CanonicalEncoding> {
    D128(PadMatrixFixed<F, 128>),
    D256(PadMatrixFixed<F, 256>),
    D512(PadMatrixFixed<F, 512>),
}

struct PadMatrixFixed<F: Field + CanonicalEncoding, const D: usize> {
    rank_p: usize,
    total_cols: usize,
    salt_cols: usize,
    /// Row-major `rank_p × total_cols` matrix `A_p` over `R_D`.
    a_p_rings: Vec<CyclotomicRing<F, D>>,
    /// Prepared CRT+NTT form of `A_p`.
    a_p_ntt: Vec<CyclotomicCrtNtt<i32, Q128_NUM_PRIMES, D>>,
    /// Extra independent row `A_{p,extra}` of length `salt_cols` over `R_D`.
    a_extra_rings: Vec<CyclotomicRing<F, D>>,
    /// Prepared CRT+NTT form of `A_{p,extra}`.
    a_extra_ntt: Vec<CyclotomicCrtNtt<i32, Q128_NUM_PRIMES, D>>,
    crt_params: CrtNttParamSet<i32, Q128_NUM_PRIMES, D>,
}

impl<F: Field + CanonicalEncoding, const D: usize> PadMatrixFixed<F, D> {
    fn from_reader(
        reader: &mut impl XofReader,
        rank_p: usize,
        total_cols: usize,
        salt_cols: usize,
    ) -> Result<Self, AkitaError> {
        let a_p_flat = sample_uniform_fields_xof::<F>(reader, rank_p * total_cols * D)?;
        let a_extra_flat = sample_uniform_fields_xof::<F>(reader, salt_cols * D)?;
        let crt_params = CrtNttParamSet::<i32, Q128_NUM_PRIMES, D>::new(q128_primes());

        let a_p_rings: Vec<CyclotomicRing<F, D>> = a_p_flat
            .chunks_exact(D)
            .map(CyclotomicRing::from_slice)
            .collect();
        let a_p_ntt: Vec<_> = a_p_rings
            .iter()
            .map(|r| CyclotomicCrtNtt::from_ring(r, &crt_params))
            .collect();

        let a_extra_rings: Vec<CyclotomicRing<F, D>> = a_extra_flat
            .chunks_exact(D)
            .map(CyclotomicRing::from_slice)
            .collect();
        let a_extra_ntt: Vec<_> = a_extra_rings
            .iter()
            .map(|r| CyclotomicCrtNtt::from_ring(r, &crt_params))
            .collect();

        Ok(Self {
            rank_p,
            total_cols,
            salt_cols,
            a_p_rings,
            a_p_ntt,
            a_extra_rings,
            a_extra_ntt,
            crt_params,
        })
    }

    fn apply_a_p_i8(&self, witness_digits: &[i8]) -> Result<Vec<F>, AkitaError> {
        let expected = self.total_cols * D;
        if witness_digits.len() != expected {
            return Err(AkitaError::InvalidSize {
                expected,
                actual: witness_digits.len(),
            });
        }
        let mut accumulators = vec![CyclotomicCrtNtt::<i32, Q128_NUM_PRIMES, D>::zero(); self.rank_p];
        let mut col_ntt = CyclotomicCrtNtt::<i32, Q128_NUM_PRIMES, D>::zero();
        for (col_idx, chunk) in witness_digits.chunks_exact(D).enumerate() {
            let coeffs: [i32; D] = core::array::from_fn(|i| i32::from(chunk[i]));
            col_ntt.assign_centered_i32_ct(&coeffs, &self.crt_params);
            for (row_idx, acc) in accumulators.iter_mut().enumerate() {
                acc.add_assign_pointwise_mul(
                    &self.a_p_ntt[row_idx * self.total_cols + col_idx],
                    &col_ntt,
                    &self.crt_params,
                );
            }
        }
        let mut out = Vec::with_capacity(self.rank_p * D);
        for acc in &mut accumulators {
            let ring = acc.to_ring_ct::<F>(&self.crt_params);
            out.extend_from_slice(ring.coefficients());
            acc.wipe();
        }
        col_ntt.wipe();
        Ok(out)
    }

    fn apply_l_i8(&self, salt_digits: &[i8]) -> Result<[F; CHALLENGE_RING_DIM], AkitaError> {
        let expected = self.salt_cols * D;
        if salt_digits.len() != expected {
            return Err(AkitaError::InvalidSize {
                expected,
                actual: salt_digits.len(),
            });
        }
        let mut acc = CyclotomicCrtNtt::<i32, Q128_NUM_PRIMES, D>::zero();
        let mut col_ntt = CyclotomicCrtNtt::<i32, Q128_NUM_PRIMES, D>::zero();
        for (col_idx, chunk) in salt_digits.chunks_exact(D).enumerate() {
            let coeffs: [i32; D] = core::array::from_fn(|i| i32::from(chunk[i]));
            col_ntt.assign_centered_i32_ct(&coeffs, &self.crt_params);
            acc.add_assign_pointwise_mul(&self.a_extra_ntt[col_idx], &col_ntt, &self.crt_params);
        }
        let full = acc.to_ring_ct::<F>(&self.crt_params);
        acc.wipe();
        col_ntt.wipe();
        let stride = D / CHALLENGE_RING_DIM;
        let coeffs = full.coefficients();
        Ok(core::array::from_fn(|t| coeffs[t * stride]))
    }

    fn eval_a_p_transpose(&self, row_weights: &[F]) -> Result<Vec<F>, AkitaError> {
        let expected = self.rank_p * D;
        if row_weights.len() != expected {
            return Err(AkitaError::InvalidSize {
                expected,
                actual: row_weights.len(),
            });
        }
        let weight_rings: Vec<CyclotomicRing<F, D>> = row_weights
            .chunks_exact(D)
            .map(CyclotomicRing::from_slice)
            .collect();
        let mut out = vec![F::zero(); self.total_cols * D];
        for col_idx in 0..self.total_cols {
            let mut sum = CyclotomicRing::<F, D>::zero();
            for (row_idx, w_ring) in weight_rings.iter().enumerate() {
                let entry = &self.a_p_rings[row_idx * self.total_cols + col_idx];
                sum += entry.sigma_m1() * *w_ring;
            }
            out[col_idx * D..(col_idx + 1) * D].copy_from_slice(sum.coefficients());
        }
        Ok(out)
    }

    fn eval_l_transpose(&self, r64_weights: &[F; CHALLENGE_RING_DIM]) -> Vec<F> {
        let stride = D / CHALLENGE_RING_DIM;
        let mut embedded = [F::zero(); D];
        for (t, &w) in r64_weights.iter().enumerate() {
            embedded[t * stride] = w;
        }
        let w_ring = CyclotomicRing::<F, D>::from_coefficients(embedded);
        let mut out = Vec::with_capacity(self.salt_cols * D);
        for entry in &self.a_extra_rings {
            let prod = entry.sigma_m1() * w_ring;
            out.extend_from_slice(prod.coefficients());
        }
        out
    }
}

/// Public setup for the statistically hiding pad commitment (`A_p`, `L`, and
/// 2-level binary Ajtai compressor).
pub struct PadCommitmentSetup<F: Field + CanonicalEncoding> {
    seed: [u8; 32],
    params: PadCommitmentParams,
    matrix: PadMatrixImpl<F>,
    compression: TwoLevelBinaryCompression<F>,
}

impl<F: Field + CanonicalEncoding> PadCommitmentSetup<F> {
    /// Deterministically derive the complete pad commitment setup from a public
    /// 32-byte `seed` and [`PadCommitmentParams`].
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] if the geometry or compression map
    /// parameters are invalid.
    pub fn new(seed: [u8; 32], params: PadCommitmentParams) -> Result<Self, AkitaError> {
        let mut hasher = Shake256::default();
        hasher.update(PAD_MATRIX_DOMAIN_TAG);
        hasher.update(&seed);
        hasher.update(&(params.ring_dim as u64).to_le_bytes());
        hasher.update(&(params.rank_p as u64).to_le_bytes());
        hasher.update(&(params.num_pads as u64).to_le_bytes());
        hasher.update(&(params.total_cols as u64).to_le_bytes());
        hasher.update(&(params.salt_ring_cols as u64).to_le_bytes());
        let mut reader = hasher.finalize_xof();

        let matrix = match params.ring_dim {
            128 => PadMatrixImpl::D128(PadMatrixFixed::<F, 128>::from_reader(
                &mut reader,
                params.rank_p,
                params.total_cols,
                params.salt_ring_cols,
            )?),
            256 => PadMatrixImpl::D256(PadMatrixFixed::<F, 256>::from_reader(
                &mut reader,
                params.rank_p,
                params.total_cols,
                params.salt_ring_cols,
            )?),
            512 => PadMatrixImpl::D512(PadMatrixFixed::<F, 512>::from_reader(
                &mut reader,
                params.rank_p,
                params.total_cols,
                params.salt_ring_cols,
            )?),
            other => {
                return Err(AkitaError::InvalidSetup(format!(
                    "unsupported pad ring dimension {other}"
                )));
            }
        };

        let compression = TwoLevelBinaryCompression::new(seed, params.image_len)?;
        Ok(Self {
            seed,
            params,
            matrix,
            compression,
        })
    }

    /// Convenience constructor directly from `seed`, [`WhiteoutL2Plan`], and [`PadLayout`].
    pub fn from_l2_plan(
        seed: [u8; 32],
        plan: &WhiteoutL2Plan,
        layout: &PadLayout,
    ) -> Result<Self, AkitaError> {
        let params = PadCommitmentParams::from_l2_plan(plan, layout)?;
        Self::new(seed, params)
    }

    /// Public seed used to derive this setup.
    #[inline]
    #[must_use]
    pub const fn seed(&self) -> [u8; 32] {
        self.seed
    }

    /// Checked geometry parameters.
    #[inline]
    #[must_use]
    pub const fn params(&self) -> PadCommitmentParams {
        self.params
    }

    /// Underlying 2-level binary Ajtai compression map.
    #[inline]
    #[must_use]
    pub fn compression(&self) -> &TwoLevelBinaryCompression<F> {
        &self.compression
    }

    /// Compute `t_p = A_p * witness_digits` (length `rank_p * d_p`) in constant time.
    pub fn apply_a_p_i8(&self, witness_digits: &[i8]) -> Result<Vec<F>, AkitaError> {
        match &self.matrix {
            PadMatrixImpl::D128(m) => m.apply_a_p_i8(witness_digits),
            PadMatrixImpl::D256(m) => m.apply_a_p_i8(witness_digits),
            PadMatrixImpl::D512(m) => m.apply_a_p_i8(witness_digits),
        }
    }

    /// Compute `L * r_p = stride_0(A_{p,extra} * r_p) ∈ R_64` in constant time.
    pub fn apply_l_i8(&self, salt_digits: &[i8]) -> Result<[F; CHALLENGE_RING_DIM], AkitaError> {
        match &self.matrix {
            PadMatrixImpl::D128(m) => m.apply_l_i8(salt_digits),
            PadMatrixImpl::D256(m) => m.apply_l_i8(salt_digits),
            PadMatrixImpl::D512(m) => m.apply_l_i8(salt_digits),
        }
    }

    /// Apply `A_p^T` to `row_weights` (length `rank_p * d_p`), returning length
    /// `total_cols * d_p` linear-constraint weights on `s_p`.
    pub fn eval_a_p_transpose(&self, row_weights: &[F]) -> Result<Vec<F>, AkitaError> {
        match &self.matrix {
            PadMatrixImpl::D128(m) => m.eval_a_p_transpose(row_weights),
            PadMatrixImpl::D256(m) => m.eval_a_p_transpose(row_weights),
            PadMatrixImpl::D512(m) => m.eval_a_p_transpose(row_weights),
        }
    }

    /// Apply `L^T` to 64 `R_64` weights, returning length `salt_ring_cols * d_p`
    /// linear-constraint weights on `r_p`.
    #[must_use]
    pub fn eval_l_transpose(&self, r64_weights: &[F; CHALLENGE_RING_DIM]) -> Vec<F> {
        match &self.matrix {
            PadMatrixImpl::D128(m) => m.eval_l_transpose(r64_weights),
            PadMatrixImpl::D256(m) => m.eval_l_transpose(r64_weights),
            PadMatrixImpl::D512(m) => m.eval_l_transpose(r64_weights),
        }
    }

    /// Linear-constraint bundle describing the pad opening and its 2-level binary
    /// compression equations for plugging into Phase 2B's residual relation.
    #[must_use]
    pub fn opening_constraints(&self) -> PadOpeningConstraints<'_, F> {
        PadOpeningConstraints { setup: self }
    }

    fn validate_layout(&self, layout: &PadLayout) -> Result<(), ZkError> {
        if layout.num_pads != self.params.num_pads {
            return Err(ZkError::InvalidLayout {
                reason: "pad layout count differs from pad commitment setup",
            });
        }
        Ok(())
    }
}

/// Linear-constraint view of a pad commitment (`A_p`, `L`, `G_1`, `K_1`, `K_2`)
/// for assembling the residual relation and fused sumcheck weights.
#[derive(Clone, Copy)]
pub struct PadOpeningConstraints<'a, F: Field + CanonicalEncoding> {
    setup: &'a PadCommitmentSetup<F>,
}

impl<'a, F: Field + CanonicalEncoding> PadOpeningConstraints<'a, F> {
    /// Checked pad commitment geometry.
    #[inline]
    #[must_use]
    pub const fn params(&self) -> PadCommitmentParams {
        self.setup.params
    }

    /// Combined adjoint of the pad opening constraint `A_p s_p - G_1 xi_1 = 0`:
    /// given `image_weights` of length `rank_p * d_p`, returns
    /// `(s_p_weights = A_p^T w, xi1_weights = -G_1^T w)`.
    pub fn opening_equation_transpose(
        &self,
        image_weights: &[F],
    ) -> Result<(Vec<F>, Vec<F>), AkitaError> {
        let s_p_weights = self.setup.eval_a_p_transpose(image_weights)?;
        let mut xi1_weights = TwoLevelBinaryCompression::<F>::apply_g1_transpose(image_weights)?;
        for w in &mut xi1_weights {
            *w = -*w;
        }
        Ok((s_p_weights, xi1_weights))
    }

    /// Adjoint of the hidden cross-term map `L r_p` over the `r_p` salt columns.
    #[must_use]
    pub fn cross_term_transpose(&self, r64_weights: &[F; CHALLENGE_RING_DIM]) -> Vec<F> {
        self.setup.eval_l_transpose(r64_weights)
    }

    /// Combined adjoint of the level-1 compression link `K_1 xi_1 - G_1 xi_2 = 0`:
    /// given `j_weights` of length 32, returns `(xi1_weights = K_1^T w, xi2_weights = -G_1^T w)`.
    pub fn compression_level1_transpose(
        &self,
        j_weights: &[F; COMPRESSION_D1],
    ) -> Result<(Vec<F>, Vec<F>), AkitaError> {
        let xi1_weights = self.setup.compression.apply_k1_transpose(j_weights);
        let mut xi2_weights = TwoLevelBinaryCompression::<F>::apply_g1_transpose(j_weights)?;
        for w in &mut xi2_weights {
            *w = -*w;
        }
        Ok((xi1_weights, xi2_weights))
    }

    /// Adjoint of the level-2 compression target `K_2 xi_2 = cm(t_p)`:
    /// given `cm_weights` of length 16, returns `xi2_weights = K_2^T w`.
    #[must_use]
    pub fn compression_level2_transpose(&self, cm_weights: &[F; COMPRESSION_D2]) -> Vec<F> {
        self.setup.compression.apply_k2_transpose(cm_weights)
    }

    /// Recompose a pad scalar from its 32 balanced base-16 digits (`sum d_j * 16^j`).
    #[must_use]
    pub fn recompose_pad_digits(digits: &[i8]) -> F {
        let mut acc = F::zero();
        let mut power = F::one();
        let radix = F::from_u64(16);
        for &d in digits {
            acc += F::from_i64(i64::from(d)) * power;
            power *= radix;
        }
        acc
    }

    /// Verify all opening and 2-level binary compression equations on concrete
    /// witness slices `(s_p, xi_1, xi_2, cm(t_p), L r_p)`.
    pub fn verify_concrete(
        &self,
        witness_digits: &[i8],
        compression_witness: &[i8],
        payload: &[F],
        expected_cross_term: &[F; CHALLENGE_RING_DIM],
    ) -> Result<(), AkitaError> {
        let t_p = self.setup.apply_a_p_i8(witness_digits)?;
        self.setup
            .compression
            .check(self.setup.params.image_len, payload, compression_witness)?;
        let reconstructed = self
            .setup
            .compression
            .reconstruct(self.setup.params.image_len, compression_witness)?;
        if reconstructed != t_p {
            return Err(AkitaError::InvalidProof);
        }
        let salt_slice = &witness_digits[self.setup.params.salt_digit_offset()..];
        let cross_term = self.setup.apply_l_i8(salt_slice)?;
        if &cross_term != expected_cross_term {
            return Err(AkitaError::InvalidProof);
        }
        Ok(())
    }
}

/// Prover-side secret opening data for a committed pad vector, wiped on drop.
#[cfg(feature = "prover")]
pub struct PadOpening<F: Field + CanonicalEncoding> {
    params: PadCommitmentParams,
    /// Uniform zero-constant-term mask `g ∈ R_64` (`mask_g[0] == 0`).
    mask_g: [F; CHALLENGE_RING_DIM],
    /// Concatenated balanced base-16 witness digits `s_p = (dig(p) || dig(g) || r_p)`.
    witness_digits: Vec<i8>,
    /// Uncompressed commitment image `t_p = A_p s_p`.
    raw_image: Vec<F>,
    /// Hidden cross-term image `L r_p ∈ R_64`.
    cross_term_image: [F; CHALLENGE_RING_DIM],
    /// 2-level negative-binary compressed image `(payload = cm(t_p), witness = [xi_1 || xi_2])`.
    compressed: CompressedImage<F>,
}

#[cfg(feature = "prover")]
impl<F: Field + CanonicalEncoding> PadOpening<F> {
    /// Pad commitment geometry.
    #[inline]
    #[must_use]
    pub const fn params(&self) -> PadCommitmentParams {
        self.params
    }

    /// Zero-constant-term mask `g ∈ R_64` (`g[0] == 0`).
    #[inline]
    #[must_use]
    pub const fn mask_g(&self) -> &[F; CHALLENGE_RING_DIM] {
        &self.mask_g
    }

    /// Full balanced base-16 witness digits `s_p = (dig(p) || dig(g) || r_p)`.
    #[inline]
    #[must_use]
    pub fn witness_digits(&self) -> &[i8] {
        &self.witness_digits
    }

    /// Slice of `dig(p)` digits (`pad_ring_cols * ring_dim`).
    #[inline]
    #[must_use]
    pub fn pad_digits(&self) -> &[i8] {
        &self.witness_digits[..self.params.mask_g_digit_offset()]
    }

    /// Slice of `dig(g)` digits (`mask_g_ring_cols * ring_dim`).
    #[inline]
    #[must_use]
    pub fn mask_g_digits(&self) -> &[i8] {
        &self.witness_digits[self.params.mask_g_digit_offset()..self.params.salt_digit_offset()]
    }

    /// Slice of `r_p` hiding salt digits (`salt_ring_cols * ring_dim`).
    #[inline]
    #[must_use]
    pub fn salt_digits(&self) -> &[i8] {
        &self.witness_digits[self.params.salt_digit_offset()..]
    }

    /// Uncompressed commitment image `t_p = A_p s_p`.
    #[inline]
    #[must_use]
    pub fn raw_image(&self) -> &[F] {
        &self.raw_image
    }

    /// Hidden cross-term image `L r_p ∈ R_64`.
    #[inline]
    #[must_use]
    pub const fn cross_term_image(&self) -> &[F; CHALLENGE_RING_DIM] {
        &self.cross_term_image
    }

    /// 2-level binary compressed image (`payload = cm(t_p)`, `witness = [xi_1 || xi_2]`).
    #[inline]
    #[must_use]
    pub fn compressed(&self) -> &CompressedImage<F> {
        &self.compressed
    }
}

#[cfg(feature = "prover")]
impl<F: Field + CanonicalEncoding> Drop for PadOpening<F> {
    fn drop(&mut self) {
        use zeroize::Zeroize;
        self.witness_digits.zeroize();
        self.compressed.witness.zeroize();
        // Overwrite secret field buffers via volatile writes without requiring `F: Zeroize`.
        for elem in &mut self.mask_g {
            *elem = F::zero();
        }
        for elem in &mut self.raw_image {
            *elem = F::zero();
        }
        for elem in &mut self.cross_term_image {
            *elem = F::zero();
        }
    }
}

/// Decompose `scalars` into contiguous element-major balanced base-16 digits
/// (`32` digits per scalar) in constant time.
#[cfg(feature = "prover")]
fn decompose_balanced_b16_element_major_ct<F: Field + CanonicalEncoding>(
    scalars: &[F],
    out: &mut [i8],
) -> Result<(), AkitaError> {
    if scalars.is_empty() {
        return Ok(());
    }
    let expected = scalars.len() * PAD_DIGITS_PER_SCALAR;
    if out.len() < expected {
        return Err(AkitaError::InvalidSize {
            expected,
            actual: out.len(),
        });
    }
    let params = BalancedDecomposePow2Params::<F>::new(PAD_DIGITS_PER_SCALAR, 4);
    let mut digit_major = vec![0i8; expected];
    balanced_decompose_coefficients_pow2_i8_into_ct(scalars, &mut digit_major, &params)?;
    // Transpose digit-major [level][idx] -> element-major [idx][level] (public indices).
    let n = scalars.len();
    for level in 0..PAD_DIGITS_PER_SCALAR {
        for idx in 0..n {
            out[idx * PAD_DIGITS_PER_SCALAR + level] = digit_major[level * n + idx];
        }
    }
    use zeroize::Zeroize;
    digit_major.zeroize();
    Ok(())
}

/// Output of [`commit_pads`]: committed pads paired with their wire commitment.
#[cfg(feature = "prover")]
pub type CommittedPadOutput<F> = (CommittedPads<F, PadOpening<F>>, WhiteoutPadCommitment<F>);

/// Output of [`commit_pad_payload`]: committed pads paired with their NARG [`PadPayload`].
#[cfg(feature = "prover")]
pub type CommittedPadPayloadOutput<F> = (CommittedPads<F, PadOpening<F>>, PadPayload<F>);

#[cfg(feature = "prover")]
type RawPadCommitResult<F> = (Vec<F>, PadOpening<F>, PadPayload<F>);

/// Core constant-time pad sampling, commitment, and 2-level binary compression.
#[cfg(feature = "prover")]
fn sample_and_commit_pads_inner<F, R>(
    setup: &PadCommitmentSetup<F>,
    layout: &PadLayout,
    rng: &mut R,
) -> Result<RawPadCommitResult<F>, ZkError>
where
    F: Field + CanonicalEncoding,
    R: RngCore + CryptoRng,
{
    setup.validate_layout(layout)?;
    let params = setup.params();
    let modulus = (-F::one())
        .to_u128_checked()
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| ZkError::Whiteout(Box::new(AkitaError::InvalidSetup("modulus > u128".into()))))?;

    let mut seed = [0u8; 32];
    rng.fill_bytes(&mut seed);

    // Run secret sampling, balanced decomposition, Ajtai commitment, and compression
    // inside the constant-time secret-work pool.
    run_secret(move || -> Result<RawPadCommitResult<F>, ZkError> {
        use rand_chacha::ChaCha20Rng;
        use rand_core::SeedableRng;
        let mut local_rng = ChaCha20Rng::from_seed(seed);

        // 1. Sample uniform one-time pads p ∈ F^P.
        let mut pads = Vec::with_capacity(params.num_pads);
        for _ in 0..params.num_pads {
            pads.push(sample_uniform_field_rng::<F, _>(&mut local_rng, modulus));
        }

        // 2. Sample uniform zero-constant-term mask g ∈ R_64 with ct(g) = 0.
        let mut mask_g = [F::zero(); CHALLENGE_RING_DIM];
        for slot in mask_g.iter_mut().skip(1) {
            *slot = sample_uniform_field_rng::<F, _>(&mut local_rng, modulus);
        }

        // 3. Build witness vector s_p = (dig(p) || dig(g) || r_p) in [-8, 7].
        let mut witness_digits = vec![0i8; params.total_digits()];
        decompose_balanced_b16_element_major_ct(
            &pads,
            &mut witness_digits[..params.mask_g_digit_offset()],
        )
        .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
        decompose_balanced_b16_element_major_ct(
            &mask_g,
            &mut witness_digits[params.mask_g_digit_offset()..params.salt_digit_offset()],
        )
        .map_err(|e| ZkError::Whiteout(Box::new(e)))?;

        // Uniform balanced base-16 LHL salt digits in [-8, 7]: two digits per byte.
        let salt_slice = &mut witness_digits[params.salt_digit_offset()..];
        let mut salt_bytes = vec![0u8; salt_slice.len().div_ceil(2)];
        local_rng.fill_bytes(&mut salt_bytes);
        for (i, dst) in salt_slice.iter_mut().enumerate() {
            let byte = salt_bytes[i / 2];
            let nibble = if i % 2 == 0 { byte & 0x0f } else { byte >> 4 };
            *dst = (nibble as i8) - 8;
        }
        {
            use zeroize::Zeroize;
            salt_bytes.zeroize();
        }

        // 4. Compute t_p = A_p s_p and hidden cross-term L r_p = stride_0(A_{p,extra} r_p).
        let raw_image = setup
            .apply_a_p_i8(&witness_digits)
            .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
        let cross_term_image = setup
            .apply_l_i8(&witness_digits[params.salt_digit_offset()..])
            .map_err(|e| ZkError::Whiteout(Box::new(e)))?;

        // 5. Compress t_p through the 2-level binary Ajtai chain -> 16-element PadPayload.
        let compressed = setup
            .compression()
            .compress(&raw_image)
            .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
        let payload = PadPayload {
            payload: compressed.payload.clone(),
        };
        let opening = PadOpening {
            params,
            mask_g,
            witness_digits,
            raw_image,
            cross_term_image,
            compressed,
        };
        Ok((pads, opening, payload))
    })
    .map_err(|err| ZkError::Whiteout(Box::new(err)))?
}

/// Sample and commit one-time pads under `setup`, absorbing the compressed
/// commitment via [`CommittedPads::commit`] (matching [`jolt_zk::masking::ZkBackendProver::commit_pads`]).
///
/// # Errors
///
/// Returns [`ZkError::InvalidLayout`] if `layout` disagrees with `setup`.
#[cfg(feature = "prover")]
pub fn commit_pads<F, T, R>(
    setup: &PadCommitmentSetup<F>,
    layout: &PadLayout,
    transcript: &mut T,
    rng: &mut R,
) -> Result<CommittedPadOutput<F>, ZkError>
where
    F: Field + CanonicalEncoding + Encoding,
    T: JoltTranscript,
    R: RngCore + CryptoRng,
{
    let (pads, opening, payload) = sample_and_commit_pads_inner(setup, layout, rng)?;
    let commitment = WhiteoutPadCommitment::from_pad_payload(payload);
    let committed = CommittedPads::commit(layout.clone(), pads, opening, &commitment, transcript)?;
    Ok((committed, commitment))
}

/// Verify shape and absorb a compressed pad commitment via [`CommittedPadsView::receive`]
/// (matching [`jolt_zk::masking::ZkBackend::receive_pad_commitment`]).
///
/// # Errors
///
/// Returns [`ZkError::InvalidLayout`] if `layout` disagrees with `setup` or if
/// `commitment.payload.len() != COMPRESSED_PAYLOAD_LEN`.
pub fn receive_pad_commitment<F, T>(
    setup: &PadCommitmentSetup<F>,
    layout: &PadLayout,
    commitment: WhiteoutPadCommitment<F>,
    transcript: &mut T,
) -> Result<CommittedPadsView<WhiteoutPadCommitment<F>>, ZkError>
where
    F: Field + CanonicalEncoding + Encoding,
    T: JoltTranscript,
{
    setup.validate_layout(layout)?;
    if commitment.payload.len() != COMPRESSED_PAYLOAD_LEN {
        return Err(ZkError::InvalidLayout {
            reason: "compressed pad commitment payload length mismatch",
        });
    }
    Ok(CommittedPadsView::receive(
        layout.clone(),
        commitment,
        transcript,
    ))
}

/// Sample, commit, and write the 16-element [`PadPayload<F>`] to a NARG
/// [`ProverTranscript`] via [`CommittedPads::commit_payload`] (matching
/// [`jolt_zk::masking::MaskedGroupOpening`]).
#[cfg(feature = "prover")]
pub fn commit_pad_payload<F, T, R>(
    setup: &PadCommitmentSetup<F>,
    layout: &PadLayout,
    transcript: &mut T,
    rng: &mut R,
) -> Result<CommittedPadPayloadOutput<F>, ZkError>
where
    F: Field + CanonicalEncoding,
    T: ProverTranscript + ?Sized,
    R: RngCore + CryptoRng,
{
    let (pads, opening, payload) = sample_and_commit_pads_inner(setup, layout, rng)?;
    CommittedPads::commit_payload(layout.clone(), pads, transcript, |_| Ok((payload, opening)))
}

/// Read and absorb the 16-element [`PadPayload<F>`] from a NARG [`VerifierTranscript`]
/// via [`CommittedPadsView::receive_payload`] (matching [`jolt_zk::masking::MaskedGroupOpening`]).
pub fn receive_pad_payload<F, T>(
    setup: &PadCommitmentSetup<F>,
    layout: &PadLayout,
    transcript: &mut T,
) -> Result<CommittedPadsView<PadPayload<F>>, ZkError>
where
    F: Field + CanonicalEncoding,
    T: VerifierTranscript,
{
    setup.validate_layout(layout)?;
    CommittedPadsView::receive_payload(layout.clone(), COMPRESSED_PAYLOAD_LEN, transcript)
}

#[cfg(test)]
mod tests {
    use super::*;
    use akita_transcript::{new_prover_channel, new_verifier_channel};
    use jolt_field::{One, Prime128Offset6A23801F as F, Ring, Zero};
    use jolt_transcript::FieldTranscript;
    use rand_chacha::ChaCha20Rng;
    use rand_core::SeedableRng;

    #[test]
    fn pad_commit_roundtrip_d256_and_d512_and_exact_equations() {
        for (ring_dim, rank_p, num_pads) in [(256usize, 3usize, 137usize), (512, 2, 211)] {
            let layout = PadLayout::new(num_pads - 20, 20).unwrap();
            let params = PadCommitmentParams::new(ring_dim, rank_p, &layout).unwrap();
            let setup = PadCommitmentSetup::<F>::new([0x5au8; 32], params).unwrap();

            let mut rng = ChaCha20Rng::from_seed([0x77u8; 32]);
            let mut p_tr = new_prover_channel(b"whiteout-pad-commit-test");
            let (committed, commitment) =
                commit_pads(&setup, &layout, &mut p_tr, &mut rng).unwrap();
            assert_eq!(commitment.payload.len(), COMPRESSED_PAYLOAD_LEN);

            // Mirror on verifier transcript and check identical post-commit challenge.
            let narg = p_tr.narg_string().to_vec();
            let mut v_tr = new_verifier_channel(b"whiteout-pad-commit-test", &narg);
            let view =
                receive_pad_commitment(&setup, &layout, commitment.clone(), &mut v_tr).unwrap();
            assert_eq!(view.commitment(), &commitment);
            let p_chal: F = p_tr.challenge().unwrap();
            let v_chal: F = v_tr.challenge().unwrap();
            assert_eq!(p_chal, v_chal);

            // Check ct(g) == 0 and g[1..] non-degenerate.
            let opening = committed.opening();
            assert_eq!(opening.mask_g()[0], F::zero());
            assert!(opening.mask_g()[1..].iter().any(|&c| !c.is_zero()));

            // Check every pad and mask_g recomposes exactly from its 32 balanced base-16 digits.
            for (i, &pad) in committed.pads().iter().enumerate() {
                let digits = &opening.pad_digits()[i * 32..(i + 1) * 32];
                assert!(digits.iter().all(|&d| (-8..8).contains(&d)));
                assert_eq!(PadOpeningConstraints::<F>::recompose_pad_digits(digits), pad);
            }
            for (i, &g_coeff) in opening.mask_g().iter().enumerate() {
                let digits = &opening.mask_g_digits()[i * 32..(i + 1) * 32];
                assert!(digits.iter().all(|&d| (-8..8).contains(&d)));
                assert_eq!(
                    PadOpeningConstraints::<F>::recompose_pad_digits(digits),
                    g_coeff
                );
            }
            assert!(opening.salt_digits().iter().all(|&d| (-8..8).contains(&d)));

            // Check exact opening equation A_p s_p == t_p and 2-level binary chain:
            //   G_1 xi_1 == t_p, K_1 xi_1 == G_1 xi_2, K_2 xi_2 == cm(t_p), L r_p == cross_term.
            let constraints = setup.opening_constraints();
            constraints
                .verify_concrete(
                    opening.witness_digits(),
                    &opening.compressed().witness,
                    &commitment.payload,
                    opening.cross_term_image(),
                )
                .unwrap();

            // Verify adjoint identities for A_p^T, L^T, G_1^T, K_1^T, K_2^T!
            let img_w: Vec<F> = (0..params.image_len)
                .map(|i| F::from_u64((i as u64) * 37 + 13))
                .collect();
            let (sp_w, xi1_neg_w) = constraints.opening_equation_transpose(&img_w).unwrap();
            let lhs_ap: F = img_w
                .iter()
                .zip(opening.raw_image())
                .fold(F::zero(), |a, (&w, &y)| a + w * y);
            let rhs_ap: F = sp_w
                .iter()
                .zip(opening.witness_digits())
                .fold(F::zero(), |a, (&w, &d)| a + w * F::from_i64(i64::from(d)));
            assert_eq!(lhs_ap, rhs_ap, "A_p adjoint mismatch at d={ring_dim}");

            let xi1 = &opening.compressed().witness[..setup.compression().xi1_len()];
            let xi2 = &opening.compressed().witness[setup.compression().xi1_len()..];
            let lhs_open_zero: F = rhs_ap
                + xi1_neg_w
                    .iter()
                    .zip(xi1)
                    .fold(F::zero(), |a, (&w, &d)| a + w * F::from_i64(i64::from(d)));
            assert_eq!(lhs_open_zero, F::zero(), "A_p s_p - G_1 xi_1 != 0");

            let r64_w: [F; 64] = core::array::from_fn(|i| F::from_u64((i as u64) * 19 + 7));
            let l_t_w = constraints.cross_term_transpose(&r64_w);
            let lhs_l: F = r64_w
                .iter()
                .zip(opening.cross_term_image())
                .fold(F::zero(), |a, (&w, &y)| a + w * y);
            let rhs_l: F = l_t_w
                .iter()
                .zip(opening.salt_digits())
                .fold(F::zero(), |a, (&w, &d)| a + w * F::from_i64(i64::from(d)));
            assert_eq!(lhs_l, rhs_l, "L adjoint mismatch at d={ring_dim}");

            let j_w: [F; 32] = core::array::from_fn(|i| F::from_u64((i as u64) * 23 + 5));
            let (k1_t, g1_neg_t) = constraints.compression_level1_transpose(&j_w).unwrap();
            let link_zero: F = k1_t
                .iter()
                .zip(xi1)
                .fold(F::zero(), |a, (&w, &d)| a + w * F::from_i64(i64::from(d)))
                + g1_neg_t
                    .iter()
                    .zip(xi2)
                    .fold(F::zero(), |a, (&w, &d)| a + w * F::from_i64(i64::from(d)));
            assert_eq!(link_zero, F::zero(), "K_1 xi_1 - G_1 xi_2 != 0");

            let cm_w: [F; 16] = core::array::from_fn(|i| F::from_u64((i as u64) * 29 + 11));
            let k2_t = constraints.compression_level2_transpose(&cm_w);
            let lhs_cm: F = cm_w
                .iter()
                .zip(&commitment.payload)
                .fold(F::zero(), |a, (&w, &y)| a + w * y);
            let rhs_cm: F = k2_t
                .iter()
                .zip(xi2)
                .fold(F::zero(), |a, (&w, &d)| a + w * F::from_i64(i64::from(d)));
            assert_eq!(lhs_cm, rhs_cm, "K_2 xi_2 != cm(t_p)");

            // Also verify NARG payload commit/receive path reaches exact same challenge.
            let mut p_narg = new_prover_channel(b"whiteout-pad-narg-test");
            let (_, payload) = commit_pad_payload(&setup, &layout, &mut p_narg, &mut rng).unwrap();
            let narg2 = p_narg.narg_string().to_vec();
            let mut v_narg = new_verifier_channel(b"whiteout-pad-narg-test", &narg2);
            let v_view = receive_pad_payload(&setup, &layout, &mut v_narg).unwrap();
            assert_eq!(v_view.commitment(), &payload);
            let p_c2: F = p_narg.challenge().unwrap();
            let v_c2: F = v_narg.challenge().unwrap();
            assert_eq!(p_c2, v_c2);
            v_narg.check_eof().unwrap();
        }
    }

    #[test]
    fn pad_commit_l_row_is_r64_linear() {
        // Verify stride_0(A_{p,extra} * (c(Y^s) * r_p)) == c(X) * stride_0(A_{p,extra} * r_p) in R_64.
        for ring_dim in [128usize, 256, 512] {
            let layout = PadLayout::new(16, 4).unwrap();
            let params = PadCommitmentParams::new(ring_dim, 2, &layout).unwrap();
            let setup = PadCommitmentSetup::<F>::new([0x33u8; 32], params).unwrap();

            // Small challenge c in R_64 with entries in {-1, 0, 1} and small salt r_p in {-1, 0, 1}
            // so c * r_p fits in i8.
            let mut c_coeffs = [0i8; 64];
            c_coeffs[0] = 1;
            c_coeffs[7] = -1;
            c_coeffs[31] = 1;
            let c_ring = CyclotomicRing::<F, 64>::from_coefficients(
                c_coeffs.map(|v| F::from_i64(i64::from(v))),
            );

            let mut r_p = vec![0i8; params.salt_ring_cols * ring_dim];
            for (i, slot) in r_p.iter_mut().enumerate() {
                *slot = ((i % 3) as i8) - 1;
            }
            let lr = setup.apply_l_i8(&r_p).unwrap();
            let expected = (c_ring * CyclotomicRing::<F, 64>::from_coefficients(lr))
                .coefficients()
                .to_owned();

            // Multiply each R_{ring_dim} column of r_p by c(Y^stride) in Z[Y]/(Y^{ring_dim} + 1).
            let stride = ring_dim / 64;
            let mut c_times_rp = vec![0i8; r_p.len()];
            for col in 0..params.salt_ring_cols {
                let src = &r_p[col * ring_dim..(col + 1) * ring_dim];
                let dst = &mut c_times_rp[col * ring_dim..(col + 1) * ring_dim];
                for (k, &ck) in c_coeffs.iter().enumerate() {
                    if ck == 0 {
                        continue;
                    }
                    let shift = k * stride;
                    for (j, &s_val) in src.iter().enumerate() {
                        let idx = j + shift;
                        if idx < ring_dim {
                            dst[idx] += ck * s_val;
                        } else {
                            dst[idx - ring_dim] -= ck * s_val;
                        }
                    }
                }
            }
            let actual = setup.apply_l_i8(&c_times_rp).unwrap();
            assert_eq!(actual, expected, "L failed R_64 linearity at d={ring_dim}");
        }
    }

    #[test]
    fn pad_commit_rejects_shape_mismatch_and_tampering() {
        let layout = PadLayout::new(32, 8).unwrap();
        let params = PadCommitmentParams::new(256, 3, &layout).unwrap();
        let setup = PadCommitmentSetup::<F>::new([0x22u8; 32], params).unwrap();

        let mut rng = ChaCha20Rng::from_seed([0x88u8; 32]);
        let mut p_tr = new_prover_channel(b"whiteout-pad-reject-test");
        let (committed, commitment) = commit_pads(&setup, &layout, &mut p_tr, &mut rng).unwrap();

        // Wrong pad layout count:
        let bad_layout = PadLayout::new(33, 8).unwrap();
        let mut v_tr = new_verifier_channel(b"whiteout-pad-reject-test", p_tr.narg_string());
        assert!(matches!(
            receive_pad_commitment(&setup, &bad_layout, commitment.clone(), &mut v_tr),
            Err(ZkError::InvalidLayout { .. })
        ));

        // Wrong payload length:
        let mut short_cm = commitment.clone();
        short_cm.payload.pop();
        let mut v_tr2 = new_verifier_channel(b"whiteout-pad-reject-test", p_tr.narg_string());
        assert!(matches!(
            receive_pad_commitment(&setup, &layout, short_cm, &mut v_tr2),
            Err(ZkError::InvalidLayout { .. })
        ));

        // Tampered compression payload or witness must fail check():
        let opening = committed.opening();
        let mut bad_payload = commitment.payload.clone();
        bad_payload[0] += F::one();
        assert_eq!(
            setup.compression().check(
                params.image_len,
                &bad_payload,
                &opening.compressed().witness
            ),
            Err(AkitaError::InvalidProof)
        );

        let mut bad_witness = opening.compressed().witness.clone();
        bad_witness[0] = 1; // outside {-1, 0}!
        assert_eq!(
            setup
                .compression()
                .check(params.image_len, &commitment.payload, &bad_witness),
            Err(AkitaError::InvalidProof)
        );
    }
}
