use super::*;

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

    /// Slice of `dig(p_reg)` digits (`pad_ring_cols * ring_dim`).
    #[inline]
    #[must_use]
    pub fn pad_digits(&self) -> &[i8] {
        &self.witness_digits[..self.params.const_op_digit_offset()]
    }

    /// Slice of `const_ops` digits (`const_op_ring_cols * ring_dim`).
    #[inline]
    #[must_use]
    pub fn const_op_digits(&self) -> &[i8] {
        &self.witness_digits[self.params.const_op_digit_offset()..self.params.mask_g_digit_offset()]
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
        .ok_or_else(|| {
            ZkError::Whiteout(Box::new(AkitaError::InvalidSetup("modulus > u128".into())))
        })?;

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

        // 3. Build witness vector s_p = (dig(p_reg) || const_ops || dig(g) || r_p) in [-8, 7].
        let mut witness_digits = vec![0i8; params.total_digits()];

        // Decompose all pads once in constant time, then scatter into dig(p_reg) and const_ops
        // using public layout indices only.
        let mut all_pad_digits = vec![0i8; params.num_pads * PAD_DIGITS_PER_SCALAR];
        decompose_balanced_b16_element_major_ct(&pads, &mut all_pad_digits)
            .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
        for (pad_idx, loc) in setup.pad_locations.iter().enumerate() {
            let src = &all_pad_digits
                [pad_idx * PAD_DIGITS_PER_SCALAR..(pad_idx + 1) * PAD_DIGITS_PER_SCALAR];
            match *loc {
                PadSlotLocation::Regular { regular_slot } => {
                    let dst_start = regular_slot * PAD_DIGITS_PER_SCALAR;
                    witness_digits[dst_start..dst_start + PAD_DIGITS_PER_SCALAR]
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
        {
            use zeroize::Zeroize;
            all_pad_digits.zeroize();
        }

        // Decompose mask g ∈ R_64 into 32 stride-aligned R_64 digit planes so that
        // g(c(Y^s) · s_p) = c(X) · g(s_p) identically in R_64.
        let mut mask_g_elem_major = vec![0i8; CHALLENGE_RING_DIM * PAD_DIGITS_PER_SCALAR];
        decompose_balanced_b16_element_major_ct(&mask_g, &mut mask_g_elem_major)
            .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
        for coeff_t in 0..CHALLENGE_RING_DIM {
            for digit_h in 0..PAD_DIGITS_PER_SCALAR {
                let dst = params.mask_g_scalar_offset(digit_h, coeff_t);
                witness_digits[dst] = mask_g_elem_major[coeff_t * PAD_DIGITS_PER_SCALAR + digit_h];
            }
        }
        {
            use zeroize::Zeroize;
            mask_g_elem_major.zeroize();
        }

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
