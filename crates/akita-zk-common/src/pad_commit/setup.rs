use super::*;
use alloc::collections::BTreeMap;

/// Location of a scheduled pad inside the pad segment of `s`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PadSlotLocation {
    /// Regular pad stored contiguously at `regular_slot * 32 .. (regular_slot + 1) * 32`
    /// in the packed `dig(p_reg)` prefix of the pad segment of `s`.
    Regular {
        /// Compact index `0..num_regular_pads` in `dig(p_reg)`.
        regular_slot: usize,
    },
    /// Scalar product operand pad stored as 32 stride-aligned `R_64` constant
    /// polynomials in the `const_ops` region of the pad segment of `s`.
    ConstOp {
        /// Index `0..num_operand_pads` in `layout.operand_pads`.
        op_index: usize,
    },
}

/// Checked geometry of a statistically hiding pad commitment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PadCommitmentParams {
    /// Base-field modulus used for hiding and compression.
    pub modulus_profile: SisModulusProfileId,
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
    pub operand_pad_cols: usize,
    /// Number of `R_{d_p}` columns holding `dig(g)` (`64 * 32 = 2048` digits).
    pub g_mask_cols: usize,
    /// Number of `R_{d_p}` columns holding the LHL hiding blinding `r_p`.
    pub blinding_cols: usize,
    /// Total witness columns `w_p = pad_ring_cols + operand_pad_cols + g_mask_cols + blinding_cols`.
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
    pub fn new(
        modulus_profile: SisModulusProfileId,
        ring_dim: usize,
        rank_p: usize,
        layout: &PadLayout,
    ) -> Result<Self, AkitaError> {
        let params = Self::from_counts(
            modulus_profile,
            ring_dim,
            rank_p,
            layout.num_pads,
            layout.operand_pads.len(),
        )?;
        operand_indices(layout.num_pads, &layout.operand_pads)?;
        Ok(params)
    }

    fn from_counts(
        modulus_profile: SisModulusProfileId,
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
            .checked_mul(PAD_DIGITS_PER_FIELD_ELEMENT)
            .ok_or_else(|| AkitaError::InvalidSetup("pad digit count overflow".into()))?;
        let pad_ring_cols = pad_digits.div_ceil(ring_dim);
        let mask_g_digits = CHALLENGE_RING_DIM * PAD_DIGITS_PER_FIELD_ELEMENT; // 2048
        debug_assert_eq!(mask_g_digits % ring_dim, 0);
        let g_mask_cols = mask_g_digits / ring_dim;
        let operand_pad_cols = num_operand_pads
            .checked_mul(g_mask_cols)
            .ok_or_else(|| AkitaError::InvalidSetup("const_op column count overflow".into()))?;

        let hidden_rows = match modulus_profile {
            SisModulusProfileId::Q64Offset59 => 2,
            SisModulusProfileId::Q128Offset6A23801F => 1,
            SisModulusProfileId::Q32Offset99 => {
                return Err(AkitaError::InvalidSetup(
                    "unsupported Whiteout pad field".into(),
                ))
            }
        };
        let blinding_cols = blinding_cols_for(
            HiddenImage {
                rows: rank_p,
                ring_dim,
                modulus: modulus_profile,
                hidden: HiddenRows::StrideZero(hidden_rows),
            },
            DigitAlphabet {
                log_basis: BLINDING_LOG_BASIS,
            },
        )?;

        let total_cols = pad_ring_cols
            .checked_add(operand_pad_cols)
            .and_then(|v| v.checked_add(g_mask_cols))
            .and_then(|v| v.checked_add(blinding_cols))
            .ok_or_else(|| AkitaError::InvalidSetup("pad witness column count overflow".into()))?;
        total_cols
            .checked_mul(ring_dim)
            .ok_or_else(|| AkitaError::InvalidSetup("pad digit span overflow".into()))?;
        let image_len = rank_p
            .checked_mul(ring_dim)
            .ok_or_else(|| AkitaError::InvalidSetup("pad image length overflow".into()))?;

        Ok(Self {
            modulus_profile,
            ring_dim,
            rank_p,
            num_pads,
            num_operand_pads,
            pad_ring_cols,
            operand_pad_cols,
            g_mask_cols,
            blinding_cols,
            total_cols,
            image_len,
        })
    }

    /// Select the response and pad commitment for an admitted residual.
    /// `witness_len` is the cut output before the final block is zero-padded.
    pub fn plan_for_residual(
        geometry: &akita_params::zk::ResidualGeometry,
        witness_len: usize,
        layout: &PadLayout,
    ) -> Result<(AkitaZkL2Plan, Self), AkitaError> {
        use akita_params::zk::{AkitaZkL2Input, DEFAULT_PROJECTION_HONEST_ABORT_BITS};
        let p = &geometry.profile;
        let modulus = p.inner.matrix.sis_modulus_profile();
        let d = p.inner.matrix.ring_dimension();
        let shape = Self::new(modulus, d, MIN_RESIDUAL_SIGMA_BINDING_RANK, layout)?;
        let invalid = || AkitaError::InvalidSetup("invalid residual dimensions".into());
        let block = p
            .inner
            .matrix
            .input_width()
            .checked_mul(d)
            .ok_or_else(invalid)?;
        let half = |bits: u32| {
            bits.checked_sub(1)
                .and_then(|b| 1u64.checked_shl(b))
                .ok_or_else(invalid)
        };
        let input = AkitaZkL2Input {
            modulus,
            claim_extension_degree: shape.claim_extension_degree(),
            ring_dimension: Some(d),
            residual_witness_len: p
                .blocks
                .live_blocks
                .checked_mul(block)
                .ok_or_else(invalid)?,
            residual_witness_abs_bound: half(geometry.witness_log_basis)?,
            residual_block_count: p.blocks.live_blocks,
            residual_block_cells: block,
            min_inner_rows: p
                .inner
                .matrix
                .output_rank()
                .checked_mul(d)
                .ok_or_else(invalid)?,
            outer_slices: 1,
            outer_digits: p.outer.digits.num_digits,
            outer_digit_abs_bound: half(p.outer.digits.log_basis)?,
            pad_cells: (shape.pad_ring_cols + shape.g_mask_cols) * d,
            operand_pad_cells: shape.operand_pad_cols * d,
            projection_honest_abort_bits: DEFAULT_PROJECTION_HONEST_ABORT_BITS,
        };
        let plan = AkitaZkL2Plan::select_for_residual(
            &input,
            witness_len,
            shape.nonzero_digit_bound() - shape.blinding_cols * d,
            p.outer.matrix.output_rank(),
        )?;
        if plan.residual_blinding_cols != p.blinding_cols {
            return Err(invalid());
        }
        Ok((plan, Self::from_l2_plan(&plan, layout)?))
    }

    /// Derive pad commitment geometry directly from a planner-selected [`AkitaZkL2Plan`].
    pub fn from_l2_plan(plan: &AkitaZkL2Plan, layout: &PadLayout) -> Result<Self, AkitaError> {
        let params = Self::new(
            plan.sis_l2_key.modulus_profile,
            plan.ring_dimension,
            plan.rank_p,
            layout,
        )?;
        if params.blinding_cols != plan.pad_blinding_cols {
            return Err(AkitaError::InvalidSetup(
                "pad blinding geometry differs from the Akita ZK L2 plan".into(),
            ));
        }
        Ok(params)
    }

    /// Number of base coordinates per claim for the admitted field pair.
    pub const fn claim_extension_degree(&self) -> usize {
        128usize.div_ceil(self.modulus_profile.field_bits() as usize)
    }

    /// Recheck public dimensions before allocating or borrowing the setup stream.
    pub fn required_matrix_elements(&self) -> Result<usize, AkitaError> {
        if PadCommitmentParams::from_counts(
            self.modulus_profile,
            self.ring_dim,
            self.rank_p,
            self.num_pads,
            self.num_operand_pads,
        )? != *self
        {
            return Err(AkitaError::InvalidSetup(
                "inconsistent pad matrix geometry".into(),
            ));
        }
        let rows = self
            .rank_p
            .checked_add(self.claim_extension_degree())
            .ok_or_else(|| AkitaError::InvalidSetup("pad rank overflow".into()))?;
        let elements = akita_error::checked::product([rows, self.total_cols, self.ring_dim])
            .ok_or_else(|| AkitaError::InvalidSetup("pad matrix footprint overflow".into()))?;
        Ok(elements.max(compression_matrix_elements(
            self.modulus_profile,
            self.image_len,
        )?))
    }

    /// Total scalar digit entries in the pad segment of `s` (`total_cols * ring_dim`).
    #[inline]
    #[must_use]
    pub const fn total_digits(&self) -> usize {
        self.total_cols * self.ring_dim
    }

    /// Maximum number of nonzero digits of the honest pad witness. Each
    /// operand uses only constant terms, `g[0]` and alignment padding are zero,
    /// and all blinding digits count. Gaussian starts still cover total_digits().
    #[must_use]
    pub const fn nonzero_digit_bound(&self) -> usize {
        (self.num_pads + CHALLENGE_RING_DIM - 1) * PAD_DIGITS_PER_FIELD_ELEMENT
            + self.blinding_cols * self.ring_dim
    }

    /// Number of regular (packed) pads (`num_pads - num_operand_pads`).
    #[inline]
    #[must_use]
    pub const fn num_regular_pads(&self) -> usize {
        self.num_pads - self.num_operand_pads
    }

    /// Scalar offset of `const_ops` inside the pad segment of `s`.
    #[inline]
    #[must_use]
    pub const fn const_op_digit_offset(&self) -> usize {
        self.pad_ring_cols * self.ring_dim
    }

    /// Scalar offset of `dig(g)` inside the pad segment of `s`.
    #[inline]
    #[must_use]
    pub const fn mask_g_digit_offset(&self) -> usize {
        (self.pad_ring_cols + self.operand_pad_cols) * self.ring_dim
    }

    /// Scalar offset of `r_p` inside the pad segment of `s`.
    #[inline]
    #[must_use]
    pub const fn blinding_digit_offset(&self) -> usize {
        (self.pad_ring_cols + self.operand_pad_cols + self.g_mask_cols) * self.ring_dim
    }

    /// Stride `d_p / 64` for projecting `R_{d_p}` onto its `R_64` stride-0 component.
    #[inline]
    #[must_use]
    pub const fn stride_to_r64(&self) -> usize {
        self.ring_dim / CHALLENGE_RING_DIM
    }

    /// Scalar index inside the pad segment of `s` for digit plane `digit_h ∈ 0..32`, `R_64`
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
        let block = CHALLENGE_RING_DIM * PAD_DIGITS_PER_FIELD_ELEMENT;
        let base = self.const_op_digit_offset() + op_index * block;
        let col = digit_h / s;
        let rem = digit_h % s;
        base + col * self.ring_dim + coeff_t * s + rem
    }

    /// Scalar index inside the pad segment of `s` for digit plane `digit_h ∈ 0..32`, `R_64`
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
pub struct PadCommitmentSetup<
    F: Field + CanonicalEncoding,
    E = F,
    const D1: usize = 32,
    const D2: usize = 16,
    const N: usize = 6,
> {
    claim: core::marker::PhantomData<E>,
    expanded: Arc<AkitaExpandedSetup<F>>,
    params: PadCommitmentParams,
    operand_pads: Vec<PadIndex>,
    pub(super) pad_locations: Vec<PadSlotLocation>,
    matrix: PadMatrixImpl<F, N>,
    pub(crate) compression: TwoLevelBinaryCompression<F, D1, D2, N>,
}

// A layout may declare many regular pads and very few operands. Only the
// supplied indices need storage before the matrix capacity has been checked.
fn operand_indices(
    num_pads: usize,
    operand_pads: &[PadIndex],
) -> Result<BTreeMap<usize, usize>, AkitaError> {
    let mut op_map = BTreeMap::new();
    for (op_index, &PadIndex(idx)) in operand_pads.iter().enumerate() {
        if idx >= num_pads {
            return Err(AkitaError::InvalidSetup(format!(
                "operand pad index {idx} out of range for num_pads={num_pads}"
            )));
        }
        if op_map.insert(idx, op_index).is_some() {
            return Err(AkitaError::InvalidSetup(format!(
                "duplicate operand pad index {idx}"
            )));
        }
    }
    Ok(op_map)
}

fn build_pad_locations(
    num_pads: usize,
    operand_pads: &[PadIndex],
) -> Result<Vec<PadSlotLocation>, AkitaError> {
    let mut operands = operand_indices(num_pads, operand_pads)?
        .into_iter()
        .peekable();
    let mut locations = Vec::with_capacity(num_pads);
    let mut next_reg = 0usize;
    for index in 0..num_pads {
        if let Some((_, op_index)) = operands.next_if(|&(pad, _)| pad == index) {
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

impl<
        F: Field + CanonicalEncoding,
        E: jolt_field::ExtField<F>,
        const D1: usize,
        const D2: usize,
        const N: usize,
    > PadCommitmentSetup<F, E, D1, D2, N>
{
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
        let params = PadCommitmentParams::new(
            TwoLevelBinaryCompression::<F, D1, D2, N>::profile()?,
            ring_dim,
            rank_p,
            layout,
        )?;
        Self::new_with_operand_pads(seed, params, layout.operand_pads.clone())
    }

    pub fn new_with_operand_pads(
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
        if E::DEGREE != params.claim_extension_degree()
            || (-F::one()).to_u128_checked() != Some(params.modulus_profile.modulus() - 1)
        {
            return Err(AkitaError::InvalidSetup(
                "pad field differs from certified geometry".into(),
            ));
        }
        if operand_pads.len() != params.num_operand_pads {
            return Err(AkitaError::InvalidSetup(
                "operand_pads length disagrees with PadCommitmentParams".into(),
            ));
        }
        let required = params.required_matrix_elements()?;
        if expanded.shared_matrix().num_field_elements() < required {
            return Err(AkitaError::InvalidSetup(
                "undersized pad matrix prefix".into(),
            ));
        }
        let pad_locations = build_pad_locations(params.num_pads, &operand_pads)?;
        let compression = TwoLevelBinaryCompression::<F, D1, D2, N>::from_expanded(
            Arc::clone(&expanded),
            params.image_len,
        )?;
        let matrix = match params.ring_dim {
            128 => PadMatrixImpl::D128(PadMatrixFixed::<F, 128, N>::from_expanded(
                Arc::clone(&expanded),
                params.rank_p,
                params.total_cols,
                params.blinding_cols,
                params.claim_extension_degree(),
                compression.primes,
            )?),
            256 => PadMatrixImpl::D256(PadMatrixFixed::<F, 256, N>::from_expanded(
                Arc::clone(&expanded),
                params.rank_p,
                params.total_cols,
                params.blinding_cols,
                params.claim_extension_degree(),
                compression.primes,
            )?),
            512 => PadMatrixImpl::D512(PadMatrixFixed::<F, 512, N>::from_expanded(
                Arc::clone(&expanded),
                params.rank_p,
                params.total_cols,
                params.blinding_cols,
                params.claim_extension_degree(),
                compression.primes,
            )?),
            other => {
                return Err(AkitaError::InvalidSetup(format!(
                    "unsupported pad ring dimension {other}"
                )));
            }
        };

        Ok(Self {
            claim: core::marker::PhantomData,
            expanded,
            params,
            operand_pads,
            pad_locations,
            matrix,
            compression,
        })
    }

    /// Convenience constructor directly from `seed`, [`AkitaZkL2Plan`], and [`PadLayout`].
    pub fn from_l2_plan(
        seed: [u8; 32],
        plan: &AkitaZkL2Plan,
        layout: &PadLayout,
    ) -> Result<Self, AkitaError> {
        let params = PadCommitmentParams::from_l2_plan(plan, layout)?;
        Self::new_with_operand_pads(seed, params, layout.operand_pads.clone())
    }

    /// Borrow the regular setup using the pad geometry in a certified L2 plan.
    pub fn from_l2_plan_expanded(
        expanded: Arc<AkitaExpandedSetup<F>>,
        plan: &AkitaZkL2Plan,
        layout: &PadLayout,
    ) -> Result<Self, AkitaError> {
        Self::from_expanded(
            expanded,
            PadCommitmentParams::from_l2_plan(plan, layout)?,
            layout.operand_pads.clone(),
        )
    }
}

impl<F: Field + CanonicalEncoding, E, const D1: usize, const D2: usize, const N: usize>
    PadCommitmentSetup<F, E, D1, D2, N>
{
    /// Shared public setup backing this commitment and its compressor.
    #[must_use]
    pub fn expanded(&self) -> &Arc<AkitaExpandedSetup<F>> {
        &self.expanded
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

    /// Look up the storage location of pad `pad` inside the pad segment of `s`.
    #[inline]
    #[must_use]
    pub fn pad_location(&self, pad: PadIndex) -> Option<PadSlotLocation> {
        self.pad_locations.get(pad.0).copied()
    }

    /// Underlying 2-level binary Ajtai compression map.
    #[inline]
    #[must_use]
    pub fn compression(&self) -> &TwoLevelBinaryCompression<F, D1, D2, N> {
        &self.compression
    }

    /// Extension weights of the 32 balanced digits in one pad.
    pub fn radix_weights(&self) -> [E; PAD_DIGITS_PER_FIELD_ELEMENT]
    where
        E: jolt_field::ExtField<F>,
    {
        let digits = PAD_DIGITS_PER_FIELD_ELEMENT / E::DEGREE;
        core::array::from_fn(|h| {
            E::from_base_fn(|k| {
                if k == h / digits {
                    F::from_u128_reduced(1u128 << (4 * (h % digits)))
                } else {
                    F::zero()
                }
            })
        })
    }

    /// Pad locations in cursor order.
    pub fn pad_locations(&self) -> &[PadSlotLocation] {
        &self.pad_locations
    }

    /// Dimension-dispatched public matrix and its lazy preparation cache.
    #[doc(hidden)]
    pub fn matrix(&self) -> &PadMatrixImpl<F, N> {
        &self.matrix
    }

    pub(crate) fn matrix_mut(&mut self) -> &mut PadMatrixImpl<F, N> {
        &mut self.matrix
    }

    /// `total_cols * d_p` linear-constraint weights on the pad segment of `s`.
    pub fn eval_a_p_transpose(&self, row_weights: &[F]) -> Result<Vec<F>, AkitaError> {
        match &self.matrix {
            PadMatrixImpl::D128(m) => m.eval_a_p_transpose(row_weights),
            PadMatrixImpl::D256(m) => m.eval_a_p_transpose(row_weights),
            PadMatrixImpl::D512(m) => m.eval_a_p_transpose(row_weights),
        }
    }

    /// Succinct verifier MLE evaluation of `A_p^T row_weights` placed at `offset`.
    pub fn eval_a_p_transpose_mle_le<W: crate::pad_commit::MatrixWeight<F>>(
        &self,
        row_weights: &[W],
        offset: usize,
        r: &[W],
    ) -> Result<W, AkitaError> {
        match &self.matrix {
            PadMatrixImpl::D128(m) => m.eval_a_p_transpose_mle_le(row_weights, offset, r),
            PadMatrixImpl::D256(m) => m.eval_a_p_transpose_mle_le(row_weights, offset, r),
            PadMatrixImpl::D512(m) => m.eval_a_p_transpose_mle_le(row_weights, offset, r),
        }
    }

    /// Apply `L^T` to 64 `R_64` weights, returning length `blinding_cols * d_p`
    /// linear-constraint weights on `r_p`.
    pub fn eval_l_transpose(
        &self,
        component: usize,
        r64_weights: &[F; CHALLENGE_RING_DIM],
    ) -> Result<Vec<F>, AkitaError> {
        match &self.matrix {
            PadMatrixImpl::D128(m) => m.eval_l_transpose(component, r64_weights),
            PadMatrixImpl::D256(m) => m.eval_l_transpose(component, r64_weights),
            PadMatrixImpl::D512(m) => m.eval_l_transpose(component, r64_weights),
        }
    }

    /// Succinct verifier MLE evaluation of `L^T r64_weights` placed at `offset`.
    pub fn eval_l_transpose_mle_le<W: crate::pad_commit::MatrixWeight<F>>(
        &self,
        component: usize,
        r64_weights: &[W; CHALLENGE_RING_DIM],
        offset: usize,
        r: &[W],
    ) -> Result<W, AkitaError> {
        match &self.matrix {
            PadMatrixImpl::D128(m) => m.eval_l_transpose_mle_le(component, r64_weights, offset, r),
            PadMatrixImpl::D256(m) => m.eval_l_transpose_mle_le(component, r64_weights, offset, r),
            PadMatrixImpl::D512(m) => m.eval_l_transpose_mle_le(component, r64_weights, offset, r),
        }
    }

    pub fn validate_layout(&self, layout: &PadLayout) -> Result<(), ZkError> {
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
