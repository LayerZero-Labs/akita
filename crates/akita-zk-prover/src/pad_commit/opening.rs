use super::*;
use crate::secret::{wipe_fields, SecretFields};
use akita_types::zk::{ImageCompressor, Secret};
use jolt_field::ExtField;
use zeroize::{Zeroize, Zeroizing};

/// Sample a uniform field element from a cryptographic RNG via unbiased rejection sampling.
fn sample_uniform_field_rng<F: Field + CanonicalEncoding, R: RngCore + CryptoRng>(
    rng: &mut R,
    modulus: u128,
) -> F {
    // The accepted draw is a secret mask coefficient.
    let mut buf = Secret::new([0u8; 16], true);
    let bits = u128::BITS - (modulus - 1).leading_zeros();
    let mask = u128::MAX >> (u128::BITS - bits);
    loop {
        rng.fill_bytes(&mut buf[..bits.div_ceil(8) as usize]);
        let raw = u128::from_le_bytes(*buf) & mask;
        if raw < modulus {
            return F::from_u128_reduced(raw);
        }
    }
}

/// Prover-side secret opening data for a committed pad vector, wiped on drop.
pub struct PadOpening<F: Field + CanonicalEncoding, E: Field = F> {
    params: PadCommitmentParams,
    /// Uniform zero-constant-term mask `g ∈ R_64` (`mask_g[0] == 0`).
    mask_g: [E; CHALLENGE_RING_DIM],
    /// Concatenated balanced base-16 witness digits in the pad segment of `s`.
    witness_digits: Vec<i8>,
    /// Uncompressed image `t_p` of the pad segment of `s` under `A_p`.
    raw_image: Vec<F>,
    /// Hidden cross-term image `L r_p ∈ R_64`.
    cross_term_image: [E; CHALLENGE_RING_DIM],
    /// 2-level negative-binary compressed image `(payload = cm(t_p), witness = [xi_1 || xi_2])`.
    compressed: CompressedImage<F>,
}

impl<F: Field + CanonicalEncoding, E: Field> PadOpening<F, E> {
    /// Pad commitment geometry.
    #[inline]
    #[must_use]
    pub const fn params(&self) -> PadCommitmentParams {
        self.params
    }

    /// Zero-constant-term mask `g ∈ R_64` (`g[0] == 0`).
    #[inline]
    #[must_use]
    pub const fn mask_g(&self) -> &[E; CHALLENGE_RING_DIM] {
        &self.mask_g
    }

    /// Full balanced base-16 witness digits in the pad segment of `s`.
    #[inline]
    #[must_use]
    pub fn witness_digits(&self) -> &[i8] {
        &self.witness_digits
    }

    /// Slice of `dig(p_reg)` digits (`pad_ring_cols * ring_dim`).
    #[inline]
    #[must_use]
    pub fn pad_digits(&self) -> &[i8] {
        &self.witness_digits[..self.params.const_op_digit_offset()]
    }

    /// Slice of `const_ops` digits (`operand_pad_cols * ring_dim`).
    #[inline]
    #[must_use]
    pub fn const_op_digits(&self) -> &[i8] {
        &self.witness_digits[self.params.const_op_digit_offset()..self.params.mask_g_digit_offset()]
    }

    /// Slice of `dig(g)` digits (`g_mask_cols * ring_dim`).
    #[inline]
    #[must_use]
    pub fn mask_g_digits(&self) -> &[i8] {
        &self.witness_digits[self.params.mask_g_digit_offset()..self.params.blinding_digit_offset()]
    }

    /// Slice of `r_p` hiding blinding digits (`blinding_cols * ring_dim`).
    #[inline]
    #[must_use]
    pub fn blinding_digits(&self) -> &[i8] {
        &self.witness_digits[self.params.blinding_digit_offset()..]
    }

    /// Uncompressed image `t_p` of the pad segment of `s` under `A_p`.
    #[inline]
    #[must_use]
    pub fn raw_image(&self) -> &[F] {
        &self.raw_image
    }

    /// Hidden cross-term image `L r_p ∈ R_64`.
    #[inline]
    #[must_use]
    pub const fn cross_term_image(&self) -> &[E; CHALLENGE_RING_DIM] {
        &self.cross_term_image
    }

    /// 2-level binary compressed image (`payload = cm(t_p)`, `witness = [xi_1 || xi_2]`).
    #[inline]
    #[must_use]
    pub fn compressed(&self) -> &CompressedImage<F> {
        &self.compressed
    }
}

impl<F: Field + CanonicalEncoding, E: Field> Drop for PadOpening<F, E> {
    fn drop(&mut self) {
        self.witness_digits.zeroize();
        self.compressed.witness.zeroize();
        wipe_fields(&mut self.mask_g);
        wipe_fields(&mut self.raw_image);
        wipe_fields(&mut self.cross_term_image);
    }
}

/// Decompose `scalars` into contiguous element-major balanced base-16 digits
/// in constant time, with one digit per four base-field bits.
fn decompose_balanced_b16_element_major_ct<F: Field + CanonicalEncoding, E: ExtField<F>>(
    scalars: &[E],
    out: &mut [i8],
) -> Result<(), AkitaError> {
    if scalars.is_empty() {
        return Ok(());
    }
    let digits_per_base = (F::MODULUS_BITS as usize).div_ceil(4);
    let base = SecretFields::new(
        scalars
            .iter()
            .flat_map(|s| (0..E::DEGREE).map(|i| s.base_coefficient(i)))
            .collect::<Vec<F>>(),
    );
    let expected = base.len() * digits_per_base;
    if out.len() < expected {
        return Err(AkitaError::InvalidSize {
            expected,
            actual: out.len(),
        });
    }
    let params = BalancedDecomposePow2Params::<F>::new(digits_per_base, 4);
    let mut digit_major = Zeroizing::new(vec![0i8; expected]);
    balanced_decompose_coefficients_pow2_i8_into_ct(&base, &mut digit_major, &params)?;
    // Transpose digit-major [level][idx] -> element-major [idx][level] (public indices).
    let n = base.len();
    for level in 0..digits_per_base {
        for idx in 0..n {
            out[idx * digits_per_base + level] = digit_major[level * n + idx];
        }
    }
    Ok(())
}

/// Output of [`commit_pads`]: committed pads paired with their wire commitment.
pub type CommittedPadOutput<F, E = F> =
    (CommittedPads<E, PadOpening<F, E>>, AkitaZkPadCommitment<F>);

/// Output of [`commit_pad_payload`]: committed pads paired with their NARG [`PadPayload`].
pub type CommittedPadPayloadOutput<F> = (CommittedPads<F, PadOpening<F>>, PadPayload<F>);

type RawPadCommitResult<F, E> = (Vec<E>, PadOpening<F, E>, PadPayload<F>);

/// Core constant-time pad sampling, commitment, and 2-level binary compression.
fn sample_and_commit_pads_inner<
    F,
    E: ExtField<F>,
    R,
    const D1: usize,
    const D2: usize,
    const N: usize,
>(
    setup: &PadCommitmentSetup<F, E, D1, D2, N>,
    layout: &PadLayout,
    rng: &mut R,
) -> Result<RawPadCommitResult<F, E>, ZkError>
where
    F: Field + CanonicalEncoding,
    R: RngCore + CryptoRng,
{
    setup.validate_layout(layout)?;
    let params = setup.params();
    if E::DEGREE != params.claim_extension_degree() {
        return Err(ZkError::InvalidLayout {
            reason: "pad field degree differs from the configured profile",
        });
    }
    let modulus = (-F::one())
        .to_u128_checked()
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| {
            ZkError::Whiteout(Box::new(AkitaError::InvalidSetup("modulus > u128".into())))
        })?;

    let mut seed = Zeroizing::new([0u8; 32]);
    rng.fill_bytes(&mut *seed);

    // Run secret sampling, balanced decomposition, Ajtai commitment, and compression
    // inside the constant-time secret-work pool.
    run_secret(move || -> Result<RawPadCommitResult<F, E>, ZkError> {
        let mut local_rng = crate::gaussian::SecretRng::from_seed(&seed);

        // 1. Sample uniform one-time pads p ∈ F^P.
        let mut pads = SecretFields::new(Vec::with_capacity(params.num_pads));
        for _ in 0..params.num_pads {
            pads.push(E::from_base_fn(|_| {
                sample_uniform_field_rng::<F, _>(&mut local_rng, modulus)
            }));
        }

        // 2. Sample uniform zero-constant-term mask g ∈ R_64 with ct(g) = 0.
        let mut mask_g = SecretFields::new([E::zero(); CHALLENGE_RING_DIM]);
        for slot in mask_g.iter_mut().skip(1) {
            *slot = E::from_base_fn(|_| sample_uniform_field_rng::<F, _>(&mut local_rng, modulus));
        }

        // 3. Fill the pad segment of s with balanced digits in [-8, 7].
        let mut witness_digits = Zeroizing::new(vec![0i8; params.total_digits()]);

        // Decompose all pads once in constant time, then scatter into dig(p_reg) and const_ops
        // using public layout indices only.
        let mut all_pad_digits =
            Zeroizing::new(vec![0i8; params.num_pads * PAD_DIGITS_PER_FIELD_ELEMENT]);
        decompose_balanced_b16_element_major_ct::<F, E>(&pads, &mut all_pad_digits)
            .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
        for (pad_idx, loc) in setup.pad_locations().iter().enumerate() {
            let src = &all_pad_digits[pad_idx * PAD_DIGITS_PER_FIELD_ELEMENT
                ..(pad_idx + 1) * PAD_DIGITS_PER_FIELD_ELEMENT];
            match *loc {
                PadSlotLocation::Regular { regular_slot } => {
                    let dst_start = regular_slot * PAD_DIGITS_PER_FIELD_ELEMENT;
                    witness_digits[dst_start..dst_start + PAD_DIGITS_PER_FIELD_ELEMENT]
                        .copy_from_slice(src);
                }
                PadSlotLocation::ConstOp { op_index } => {
                    for (digit_h, &digit) in src.iter().enumerate() {
                        let dst = params.const_op_scalar_offset(op_index, digit_h, 0);
                        witness_digits[dst] = digit;
                    }
                }
            }
        }
        drop(all_pad_digits);

        // Decompose mask g ∈ R_64 into 32 stride-aligned R_64 digit planes so that
        // Evaluation by g on the pad segment of s commutes with multiplication by c in R_64.
        let mut mask_g_elem_major =
            Zeroizing::new(vec![0i8; CHALLENGE_RING_DIM * PAD_DIGITS_PER_FIELD_ELEMENT]);
        decompose_balanced_b16_element_major_ct::<F, E>(&mask_g[..], &mut mask_g_elem_major)
            .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
        for coeff_t in 0..CHALLENGE_RING_DIM {
            for digit_h in 0..PAD_DIGITS_PER_FIELD_ELEMENT {
                let dst = params.mask_g_scalar_offset(digit_h, coeff_t);
                witness_digits[dst] =
                    mask_g_elem_major[coeff_t * PAD_DIGITS_PER_FIELD_ELEMENT + digit_h];
            }
        }
        drop(mask_g_elem_major);

        // Uniform balanced base-16 LHL blinding digits in [-8, 7]: two digits per byte.
        let blinding_slice = &mut witness_digits[params.blinding_digit_offset()..];
        let mut blinding_bytes = Zeroizing::new(vec![0u8; blinding_slice.len().div_ceil(2)]);
        local_rng.fill_bytes(&mut blinding_bytes);
        for (i, dst) in blinding_slice.iter_mut().enumerate() {
            let byte = blinding_bytes[i / 2];
            let nibble = if i % 2 == 0 { byte & 0x0f } else { byte >> 4 };
            *dst = (nibble as i8) - 8;
        }
        drop(blinding_bytes);

        // 4. Compute the pad commitment image and the cross-term L r_p = stride_0(A_{p,extra} r_p).
        let mut raw_image = SecretFields::new(
            setup
                .apply_a_p_i8(&witness_digits)
                .map_err(|e| ZkError::Whiteout(Box::new(e)))?,
        );
        let cross_term_image = SecretFields::new(
            setup
                .apply_l_i8(&witness_digits[params.blinding_digit_offset()..])
                .map_err(|e| ZkError::Whiteout(Box::new(e)))?,
        );

        // 5. Compress the image into D2 field elements before transferring ownership.
        let compressed = PreparedCompression(setup.compression())
            .compress(&raw_image)
            .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
        let payload = PadPayload {
            payload: compressed.payload.clone(),
        };
        let opening = PadOpening {
            params,
            mask_g: *mask_g,
            witness_digits: core::mem::take(&mut *witness_digits),
            raw_image: core::mem::take(&mut *raw_image),
            cross_term_image: *cross_term_image,
            compressed,
        };
        Ok((core::mem::take(&mut *pads), opening, payload))
    })
    .map_err(|err| ZkError::Whiteout(Box::new(err)))?
}

/// Sample and commit one-time pads under `setup`, absorbing the compressed
/// commitment via [`CommittedPads::commit`] (matching [`jolt_zk::masking::ZkBackendProver::commit_pads`]).
///
/// # Errors
///
/// Returns [`ZkError::InvalidLayout`] if `layout` disagrees with `setup`.
pub fn commit_pads<F, E: ExtField<F>, T, R, const D1: usize, const D2: usize, const N: usize>(
    setup: &PadCommitmentSetup<F, E, D1, D2, N>,
    layout: &PadLayout,
    transcript: &mut T,
    rng: &mut R,
) -> Result<CommittedPadOutput<F, E>, ZkError>
where
    F: Field + CanonicalEncoding + Encoding,
    T: JoltTranscript,
    R: RngCore + CryptoRng,
{
    let mut run_salt = [0; 32];
    rng.fill_bytes(&mut run_salt);
    let (pads, opening, payload) = sample_and_commit_pads_inner(setup, layout, rng)?;
    let commitment = AkitaZkPadCommitment::from_pad_payload(run_salt, payload);
    let committed = CommittedPads::commit(layout.clone(), pads, opening, &commitment, transcript)?;
    Ok((committed, commitment))
}

/// Send the 32-byte run salt and the 16-element [`PadPayload<F>`] to a NARG
/// [`ProverTranscript`] via [`CommittedPads::commit_payload`] (matching
/// [`jolt_zk::masking::MaskedGroupOpening`]).
pub fn commit_pad_payload<F, T, R>(
    setup: &PadCommitmentSetup<F>,
    layout: &PadLayout,
    transcript: &mut T,
    rng: &mut R,
) -> Result<CommittedPadPayloadOutput<F>, ZkError>
where
    F: Field + CanonicalEncoding + ExtField<F>,
    T: ProverTranscript + ?Sized,
    R: RngCore + CryptoRng,
{
    let mut run_salt = [0; 32];
    rng.fill_bytes(&mut run_salt);
    let (pads, opening, payload) = sample_and_commit_pads_inner(setup, layout, rng)?;
    transcript.send(&run_salt);
    CommittedPads::commit_payload(layout.clone(), pads, transcript, |_| Ok((payload, opening)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolt_field::Prime64Offset59;
    use rand_chacha::ChaCha20Rng;
    use rand_core::SeedableRng;

    #[test]
    fn q64_sampler_consumes_one_word_per_candidate() {
        let q = akita_projection::Q64_MODULUS;
        let mut rng = ChaCha20Rng::from_seed([7; 32]);
        let mut reference = rng.clone();
        for _ in 0..64 {
            let value = loop {
                let x = u128::from(reference.next_u64());
                if x < q {
                    break x;
                }
            };
            let sampled = sample_uniform_field_rng::<Prime64Offset59, _>(&mut rng, q);
            assert_eq!(sampled.to_u128_checked(), Some(value));
        }
    }
}
