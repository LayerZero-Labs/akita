use super::*;

/// Location of a scheduled pad inside the pad witness `s_p`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PadSlotLocation {
    /// Regular pad stored contiguously at `regular_slot * 32 .. (regular_slot + 1) * 32`
    /// in the packed `dig(p_reg)` prefix of `s_p`.
    Regular {
        /// Compact index `0..num_regular_pads` in `dig(p_reg)`.
        regular_slot: usize,
    },
    /// Scalar product operand pad stored as 32 stride-aligned `R_64` constant
    /// polynomials in the `const_ops` region of `s_p`.
    ConstOp {
        /// Index `0..num_operand_pads` in `layout.operand_pads`.
        op_index: usize,
    },
}

/// Checked geometry of a statistically hiding pad commitment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PadCommitmentParams {
    /// Native ring dimension `d_p ∈ {128, 256, 512}`.
    pub ring_dim: usize,
    /// Output module rank `rank_p >= 2`.
    pub rank_p: usize,
    /// Total number of scheduled one-time pads `P`.
    pub num_pads: usize,
    /// Number of scalar product operand pads stored as `R_64` constant polynomials.
    pub num_operand_pads: usize,
    /// Number of `R_{d_p}` columns holding packed `dig(p_reg)` (32 digits per regular pad).
    pub pad_ring_cols: usize,
    /// Number of `R_{d_p}` columns holding `const_ops` (`num_operand_pads * 2048 / ring_dim`).
    pub const_op_ring_cols: usize,
    /// Number of `R_{d_p}` columns holding `dig(g)` (`64 * 32 = 2048` digits).
    pub mask_g_ring_cols: usize,
    /// Number of `R_{d_p}` columns holding the LHL hiding salt `r_p`.
    pub salt_ring_cols: usize,
    /// Total witness columns `w_p = pad_ring_cols + const_op_ring_cols + mask_g_ring_cols + salt_ring_cols`.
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
    /// `layout.operand_pads` has out-of-range or duplicate entries, or LHL sizing fails.
    pub fn new(ring_dim: usize, rank_p: usize, layout: &PadLayout) -> Result<Self, AkitaError> {
        let num_pads = layout.num_pads;
        let mut seen = vec![false; num_pads];
        for &PadIndex(idx) in &layout.operand_pads {
            if idx >= num_pads {
                return Err(AkitaError::InvalidSetup(format!(
                    "operand pad index {idx} out of range for num_pads={num_pads}"
                )));
            }
            if seen[idx] {
                return Err(AkitaError::InvalidSetup(format!(
                    "duplicate operand pad index {idx}"
                )));
            }
            seen[idx] = true;
        }
        let num_operand_pads = layout.operand_pads.len();
        Self::from_counts(ring_dim, rank_p, num_pads, num_operand_pads)
    }

    fn from_counts(
        ring_dim: usize,
        rank_p: usize,
        num_pads: usize,
        num_operand_pads: usize,
    ) -> Result<Self, AkitaError> {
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
        let num_regular_pads = num_pads
            .checked_sub(num_operand_pads)
            .ok_or_else(|| AkitaError::InvalidSetup("operand pad count exceeds all pads".into()))?;
        let pad_digits = num_regular_pads
            .checked_mul(PAD_DIGITS_PER_SCALAR)
            .ok_or_else(|| AkitaError::InvalidSetup("pad digit count overflow".into()))?;
        let pad_ring_cols = pad_digits.div_ceil(ring_dim);
        let mask_g_digits = CHALLENGE_RING_DIM * PAD_DIGITS_PER_SCALAR; // 2048
        debug_assert_eq!(mask_g_digits % ring_dim, 0);
        let mask_g_ring_cols = mask_g_digits / ring_dim;
        let const_op_ring_cols = num_operand_pads
            .checked_mul(mask_g_ring_cols)
            .ok_or_else(|| AkitaError::InvalidSetup("const_op column count overflow".into()))?;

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
            .checked_add(const_op_ring_cols)
            .and_then(|v| v.checked_add(mask_g_ring_cols))
            .and_then(|v| v.checked_add(salt_ring_cols))
            .ok_or_else(|| AkitaError::InvalidSetup("pad witness column count overflow".into()))?;
        let image_len = rank_p
            .checked_mul(ring_dim)
            .ok_or_else(|| AkitaError::InvalidSetup("pad image length overflow".into()))?;

        Ok(Self {
            ring_dim,
            rank_p,
            num_pads,
            num_operand_pads,
            pad_ring_cols,
            const_op_ring_cols,
            mask_g_ring_cols,
            salt_ring_cols,
            total_cols,
            image_len,
        })
    }

    /// Derive pad commitment geometry directly from a planner-selected [`WhiteoutL2Plan`].
    pub fn from_l2_plan(plan: &WhiteoutL2Plan, layout: &PadLayout) -> Result<Self, AkitaError> {
        let params = Self::new(plan.ring_dimension, plan.rank_p, layout)?;
        if params.salt_ring_cols != plan.pad_salt_columns {
            return Err(AkitaError::InvalidSetup(
                "pad salt geometry differs from the Whiteout L2 plan".into(),
            ));
        }
        Ok(params)
    }

    pub(crate) fn required_matrix_elements(&self) -> Result<usize, AkitaError> {
        let rows = self
            .rank_p
            .checked_add(1)
            .ok_or_else(|| AkitaError::InvalidSetup("pad rank overflow".into()))?;
        let elements = akita_error::checked::product([rows, self.total_cols, self.ring_dim])
            .ok_or_else(|| AkitaError::InvalidSetup("pad matrix footprint overflow".into()))?;
        Ok(elements.max(compression_matrix_elements(self.image_len)?))
    }

    /// Total scalar digit entries in `s_p` (`total_cols * ring_dim`).
    #[inline]
    #[must_use]
    pub const fn total_digits(&self) -> usize {
        self.total_cols * self.ring_dim
    }

    /// Number of regular (packed) pads (`num_pads - num_operand_pads`).
    #[inline]
    #[must_use]
    pub const fn num_regular_pads(&self) -> usize {
        self.num_pads - self.num_operand_pads
    }

    /// Scalar offset of `const_ops` inside `s_p`.
    #[inline]
    #[must_use]
    pub const fn const_op_digit_offset(&self) -> usize {
        self.pad_ring_cols * self.ring_dim
    }

    /// Scalar offset of `dig(g)` inside `s_p`.
    #[inline]
    #[must_use]
    pub const fn mask_g_digit_offset(&self) -> usize {
        (self.pad_ring_cols + self.const_op_ring_cols) * self.ring_dim
    }

    /// Scalar offset of `r_p` inside `s_p`.
    #[inline]
    #[must_use]
    pub const fn salt_digit_offset(&self) -> usize {
        (self.pad_ring_cols + self.const_op_ring_cols + self.mask_g_ring_cols) * self.ring_dim
    }

    /// Stride `d_p / 64` for projecting `R_{d_p}` onto its `R_64` stride-0 component.
    #[inline]
    #[must_use]
    pub const fn stride_to_r64(&self) -> usize {
        self.ring_dim / CHALLENGE_RING_DIM
    }

    /// Scalar index inside `s_p` for digit plane `digit_h ∈ 0..32`, `R_64`
    /// coefficient `coeff_t ∈ 0..64` of scalar product operand `op_index`.
    #[inline]
    #[must_use]
    pub const fn const_op_scalar_offset(
        &self,
        op_index: usize,
        digit_h: usize,
        coeff_t: usize,
    ) -> usize {
        let s = self.stride_to_r64();
        let block = CHALLENGE_RING_DIM * PAD_DIGITS_PER_SCALAR;
        let base = self.const_op_digit_offset() + op_index * block;
        let col = digit_h / s;
        let rem = digit_h % s;
        base + col * self.ring_dim + coeff_t * s + rem
    }

    /// Scalar index inside `s_p` for digit plane `digit_h ∈ 0..32`, `R_64`
    /// coefficient `coeff_t ∈ 0..64` of zero-constant-term mask `g ∈ R_64`.
    #[inline]
    #[must_use]
    pub const fn mask_g_scalar_offset(&self, digit_h: usize, coeff_t: usize) -> usize {
        let s = self.stride_to_r64();
        let base = self.mask_g_digit_offset();
        let col = digit_h / s;
        let rem = digit_h % s;
        base + col * self.ring_dim + coeff_t * s + rem
    }
}
/// Public setup for the statistically hiding pad commitment (`A_p`, `L`, and
/// 2-level binary Ajtai compressor).
pub struct PadCommitmentSetup<F: Field + CanonicalEncoding> {
    expanded: Arc<AkitaExpandedSetup<F>>,
    params: PadCommitmentParams,
    operand_pads: Vec<PadIndex>,
    pub(super) pad_locations: Vec<PadSlotLocation>,
    matrix: PadMatrixImpl<F>,
    pub(crate) compression: TwoLevelBinaryCompression<F>,
}

fn build_pad_locations(
    num_pads: usize,
    operand_pads: &[PadIndex],
) -> Result<Vec<PadSlotLocation>, AkitaError> {
    let mut op_map = vec![None; num_pads];
    for (op_index, &PadIndex(idx)) in operand_pads.iter().enumerate() {
        if idx >= num_pads {
            return Err(AkitaError::InvalidSetup(format!(
                "operand pad index {idx} out of range for num_pads={num_pads}"
            )));
        }
        if op_map[idx].is_some() {
            return Err(AkitaError::InvalidSetup(format!(
                "duplicate operand pad index {idx}"
            )));
        }
        op_map[idx] = Some(op_index);
    }
    let mut locations = Vec::with_capacity(num_pads);
    let mut next_reg = 0usize;
    for slot in op_map {
        if let Some(op_index) = slot {
            locations.push(PadSlotLocation::ConstOp { op_index });
        } else {
            locations.push(PadSlotLocation::Regular {
                regular_slot: next_reg,
            });
            next_reg += 1;
        }
    }
    Ok(locations)
}

impl<F: Field + CanonicalEncoding> PadCommitmentSetup<F> {
    /// Deterministically derive the complete pad commitment setup from a public
    /// 32-byte `seed` and [`PadCommitmentParams`] (requires `params.num_operand_pads == 0`;
    /// use [`Self::for_layout`] or [`Self::from_l2_plan`] when `layout.operand_pads` is nonempty).
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] if the geometry or compression map
    /// parameters are invalid, or if `params.num_operand_pads > 0`.
    pub fn new(seed: [u8; 32], params: PadCommitmentParams) -> Result<Self, AkitaError> {
        if params.num_operand_pads != 0 {
            return Err(AkitaError::InvalidSetup(
                "use PadCommitmentSetup::for_layout when operand_pads is nonempty".into(),
            ));
        }
        Self::new_with_operand_pads(seed, params, Vec::new())
    }

    /// Deterministically derive a pad commitment setup directly from `seed`,
    /// `ring_dim`, `rank_p`, and `layout` (including `layout.operand_pads`).
    pub fn for_layout(
        seed: [u8; 32],
        ring_dim: usize,
        rank_p: usize,
        layout: &PadLayout,
    ) -> Result<Self, AkitaError> {
        let params = PadCommitmentParams::new(ring_dim, rank_p, layout)?;
        Self::new_with_operand_pads(seed, params, layout.operand_pads.clone())
    }

    pub(super) fn new_with_operand_pads(
        seed: [u8; 32],
        params: PadCommitmentParams,
        operand_pads: Vec<PadIndex>,
    ) -> Result<Self, AkitaError> {
        let required = params.required_matrix_elements()?;
        let expanded =
            AkitaExpandedSetup::derive_stream(AkitaSetupSeed::shake256_paged_v1(seed), required)?;
        Self::from_expanded(Arc::new(expanded), params, operand_pads)
    }

    /// Borrow the pad commitment and compression matrices from the regular setup.
    pub fn from_expanded(
        expanded: Arc<AkitaExpandedSetup<F>>,
        params: PadCommitmentParams,
        operand_pads: Vec<PadIndex>,
    ) -> Result<Self, AkitaError> {
        if operand_pads.len() != params.num_operand_pads {
            return Err(AkitaError::InvalidSetup(
                "operand_pads length disagrees with PadCommitmentParams".into(),
            ));
        }
        if PadCommitmentParams::from_counts(
            params.ring_dim,
            params.rank_p,
            params.num_pads,
            operand_pads.len(),
        )? != params
        {
            return Err(AkitaError::InvalidSetup(
                "inconsistent pad matrix geometry".into(),
            ));
        }
        let required = params.required_matrix_elements()?;
        if expanded.shared_matrix().num_field_elements() < required {
            return Err(AkitaError::InvalidSetup(
                "undersized pad matrix prefix".into(),
            ));
        }
        let pad_locations = build_pad_locations(params.num_pads, &operand_pads)?;
        let matrix = match params.ring_dim {
            128 => PadMatrixImpl::D128(PadMatrixFixed::<F, 128>::from_expanded(
                Arc::clone(&expanded),
                params.rank_p,
                params.total_cols,
                params.salt_ring_cols,
            )?),
            256 => PadMatrixImpl::D256(PadMatrixFixed::<F, 256>::from_expanded(
                Arc::clone(&expanded),
                params.rank_p,
                params.total_cols,
                params.salt_ring_cols,
            )?),
            512 => PadMatrixImpl::D512(PadMatrixFixed::<F, 512>::from_expanded(
                Arc::clone(&expanded),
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

        let compression =
            TwoLevelBinaryCompression::from_expanded(Arc::clone(&expanded), params.image_len)?;
        Ok(Self {
            expanded,
            params,
            operand_pads,
            pad_locations,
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
        Self::new_with_operand_pads(seed, params, layout.operand_pads.clone())
    }

    /// Borrow the regular setup using the pad geometry in a certified L2 plan.
    pub fn from_l2_plan_expanded(
        expanded: Arc<AkitaExpandedSetup<F>>,
        plan: &WhiteoutL2Plan,
        layout: &PadLayout,
    ) -> Result<Self, AkitaError> {
        Self::from_expanded(
            expanded,
            PadCommitmentParams::from_l2_plan(plan, layout)?,
            layout.operand_pads.clone(),
        )
    }

    /// Shared public setup backing this commitment and its compressor.
    #[must_use]
    pub fn expanded(&self) -> &Arc<AkitaExpandedSetup<F>> {
        &self.expanded
    }

    /// Prepare pad and compression matrices for the prover.
    #[cfg(feature = "prover")]
    pub fn prepare_prover(&self) {
        match &self.matrix {
            PadMatrixImpl::D128(matrix) => matrix.prepare_prover(),
            PadMatrixImpl::D256(matrix) => matrix.prepare_prover(),
            PadMatrixImpl::D512(matrix) => matrix.prepare_prover(),
        }
        self.compression.prepare_prover();
    }

    /// Public seed used to derive this setup.
    #[inline]
    #[must_use]
    pub fn seed(&self) -> [u8; 32] {
        self.expanded.descriptor().setup_seed.seed
    }

    /// Checked geometry parameters.
    #[inline]
    #[must_use]
    pub const fn params(&self) -> PadCommitmentParams {
        self.params
    }

    /// Scalar product operand pads stored as `R_64` constant polynomials.
    #[inline]
    #[must_use]
    pub fn operand_pads(&self) -> &[PadIndex] {
        &self.operand_pads
    }

    /// Look up the storage location of pad `pad` inside `s_p`.
    #[inline]
    #[must_use]
    pub fn pad_location(&self, pad: PadIndex) -> Option<PadSlotLocation> {
        self.pad_locations.get(pad.0).copied()
    }

    /// Underlying 2-level binary Ajtai compression map.
    #[inline]
    #[must_use]
    pub fn compression(&self) -> &TwoLevelBinaryCompression<F> {
        &self.compression
    }

    /// Compute `t_p = A_p * witness_digits` (length `rank_p * d_p`) in constant time.
    #[cfg(feature = "prover")]
    pub fn apply_a_p_i8(&self, witness_digits: &[i8]) -> Result<Vec<F>, AkitaError> {
        match &self.matrix {
            PadMatrixImpl::D128(m) => m.apply_a_p_i8(witness_digits),
            PadMatrixImpl::D256(m) => m.apply_a_p_i8(witness_digits),
            PadMatrixImpl::D512(m) => m.apply_a_p_i8(witness_digits),
        }
    }

    /// Compute `A_p * witness_coords` (length `rank_p * d_p`) for signed `i32` coordinates.
    #[cfg(feature = "prover")]
    pub fn apply_a_p_i32(&self, witness_coords: &[i32]) -> Result<Vec<F>, AkitaError> {
        match &self.matrix {
            PadMatrixImpl::D128(m) => m.apply_a_p_i32(witness_coords),
            PadMatrixImpl::D256(m) => m.apply_a_p_i32(witness_coords),
            PadMatrixImpl::D512(m) => m.apply_a_p_i32(witness_coords),
        }
    }

    /// Compute `L * r_p = stride_0(A_{p,extra} * r_p) ∈ R_64` in constant time.
    #[cfg(feature = "prover")]
    pub fn apply_l_i8(&self, salt_digits: &[i8]) -> Result<[F; CHALLENGE_RING_DIM], AkitaError> {
        match &self.matrix {
            PadMatrixImpl::D128(m) => m.apply_l_i8(salt_digits),
            PadMatrixImpl::D256(m) => m.apply_l_i8(salt_digits),
            PadMatrixImpl::D512(m) => m.apply_l_i8(salt_digits),
        }
    }

    /// Compute `L * y_salt = stride_0(A_{p,extra} * y_salt) ∈ R_64` for signed `i32` coordinates.
    #[cfg(feature = "prover")]
    pub fn apply_l_i32(&self, salt_coords: &[i32]) -> Result<[F; CHALLENGE_RING_DIM], AkitaError> {
        match &self.matrix {
            PadMatrixImpl::D128(m) => m.apply_l_i32(salt_coords),
            PadMatrixImpl::D256(m) => m.apply_l_i32(salt_coords),
            PadMatrixImpl::D512(m) => m.apply_l_i32(salt_coords),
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

    /// Succinct verifier MLE evaluation of `A_p^T row_weights` placed at `offset`.
    pub(crate) fn eval_a_p_transpose_mle_le(
        &self,
        row_weights: &[F],
        offset: usize,
        r: &[F],
    ) -> Result<F, AkitaError> {
        match &self.matrix {
            PadMatrixImpl::D128(m) => m.eval_a_p_transpose_mle_le(row_weights, offset, r),
            PadMatrixImpl::D256(m) => m.eval_a_p_transpose_mle_le(row_weights, offset, r),
            PadMatrixImpl::D512(m) => m.eval_a_p_transpose_mle_le(row_weights, offset, r),
        }
    }

    /// Apply `L^T` to 64 `R_64` weights, returning length `salt_ring_cols * d_p`
    /// linear-constraint weights on `r_p`.
    pub fn eval_l_transpose(
        &self,
        r64_weights: &[F; CHALLENGE_RING_DIM],
    ) -> Result<Vec<F>, AkitaError> {
        match &self.matrix {
            PadMatrixImpl::D128(m) => m.eval_l_transpose(r64_weights),
            PadMatrixImpl::D256(m) => m.eval_l_transpose(r64_weights),
            PadMatrixImpl::D512(m) => m.eval_l_transpose(r64_weights),
        }
    }

    /// Succinct verifier MLE evaluation of `L^T r64_weights` placed at `offset`.
    pub(crate) fn eval_l_transpose_mle_le(
        &self,
        r64_weights: &[F; CHALLENGE_RING_DIM],
        offset: usize,
        r: &[F],
    ) -> Result<F, AkitaError> {
        match &self.matrix {
            PadMatrixImpl::D128(m) => m.eval_l_transpose_mle_le(r64_weights, offset, r),
            PadMatrixImpl::D256(m) => m.eval_l_transpose_mle_le(r64_weights, offset, r),
            PadMatrixImpl::D512(m) => m.eval_l_transpose_mle_le(r64_weights, offset, r),
        }
    }

    pub(super) fn validate_layout(&self, layout: &PadLayout) -> Result<(), ZkError> {
        if layout.num_pads != self.params.num_pads {
            return Err(ZkError::InvalidLayout {
                reason: "pad layout count differs from pad commitment setup",
            });
        }
        if layout.operand_pads != self.operand_pads {
            return Err(ZkError::OperandPadsMismatch);
        }
        Ok(())
    }
}
