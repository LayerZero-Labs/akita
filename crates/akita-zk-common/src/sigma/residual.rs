use super::*;
use akita_error::checked::{pow2, product, range, sum};

pub mod matrix;
use matrix::{ResidualMatrixFixed, ResidualMatrixImpl};

macro_rules! dispatch_residual_matrix {
    ($matrix:expr, $method:ident($($arg:expr),*)) => {
        match $matrix {
            ResidualMatrixImpl::D128(matrix) => matrix.$method($($arg),*),
            ResidualMatrixImpl::D256(matrix) => matrix.$method($($arg),*),
            ResidualMatrixImpl::D512(matrix) => matrix.$method($($arg),*),
        }
    };
}

/// Scalar spans shared by response sizing, matrix construction and completion.
/// Public geometry can change after schedule admission.
pub(crate) struct ResidualDimensions {
    pub(crate) block_cells: usize,
    pub(crate) inner_rows: usize,
    pub(crate) w_k_padded: usize,
    pub(crate) t_hat: usize,
    pub(crate) blinding: usize,
    pub(crate) total: usize,
    pub(crate) matrix_elements: usize,
}

impl ResidualDimensions {
    pub(crate) fn new(
        geometry: &ResidualGeometry,
        modulus: SisModulusProfileId,
    ) -> Result<Self, AkitaError> {
        let profile = &geometry.profile;
        let inner = &profile.inner.matrix;
        let outer = &profile.outer.matrix;
        let d = inner.ring_dimension();
        let blocks = profile.blocks.live_blocks;
        if inner.sis_modulus_profile() != modulus || outer.sis_modulus_profile() != modulus {
            return Err(AkitaError::InvalidSetup(
                "residual matrix and field profiles disagree".into(),
            ));
        }
        profile.inner.digits.validate(modulus.field_bits())?;
        profile.outer.digits.validate(modulus.field_bits())?;
        if profile.inner.digits.num_digits != 1
            || profile.inner.digits.log_basis < geometry.witness_log_basis
        {
            return Err(AkitaError::InvalidSetup(
                "residual witness must fit in one inner digit plane".into(),
            ));
        }
        if !matches!(d, 128 | 256 | 512)
            || outer.ring_dimension() != d
            || blocks == 0
            || inner.input_width() == 0
            || inner.output_rank() == 0
            || outer.output_rank() == 0
            || profile.outer_slice_count != akita_params::CommitmentSliceCount::ONE
        {
            return Err(AkitaError::InvalidSetup(
                "invalid residual matrix dimensions".into(),
            ));
        }
        let overflow = || AkitaError::InvalidSetup("residual dimensions overflow".into());
        let block_cells = inner.raw_input_dimension().ok_or_else(overflow)?;
        let inner_rows = inner.raw_output_dimension().ok_or_else(overflow)?;
        let w_k_padded = blocks.checked_mul(block_cells).ok_or_else(overflow)?;
        let digit_cols = product([blocks, inner.output_rank(), profile.outer.digits.num_digits])
            .ok_or_else(overflow)?;
        if digit_cols.checked_add(profile.blinding_cols) != Some(outer.input_width()) {
            return Err(AkitaError::InvalidSetup(
                "residual outer width disagrees with digit and blinding columns".into(),
            ));
        }
        let t_hat = digit_cols.checked_mul(d).ok_or_else(overflow)?;
        let blinding = profile.blinding_cols.checked_mul(d).ok_or_else(overflow)?;
        let total = sum([w_k_padded, t_hat, blinding]).ok_or_else(overflow)?;
        let a = inner
            .output_rank()
            .checked_mul(block_cells)
            .ok_or_else(overflow)?;
        let b = product([outer.output_rank(), outer.input_width(), d]).ok_or_else(overflow)?;
        let compression =
            crate::pad_commit::compression_matrix_elements(modulus, geometry.commitment_len()?)?;
        Ok(Self {
            block_cells,
            inner_rows,
            w_k_padded,
            t_hat,
            blinding,
            total,
            matrix_elements: a.max(b).max(compression),
        })
    }

    pub(crate) fn validate_witness(&self, w_k_len: usize) -> Result<(), AkitaError> {
        if !(1..=self.w_k_padded).contains(&w_k_len) {
            return Err(AkitaError::InvalidSetup(format!(
                "residual w_k_len {w_k_len} out of range 1..={}",
                self.w_k_padded
            )));
        }
        Ok(())
    }
}

/// Public setup for an Akita cut-level residual commitment (`A_res`,
/// `[B_res | B'_res]`, and `u_res` 2-level binary compression).
pub struct ResidualCommitmentSetup<
    F: Field + CanonicalEncoding,
    const D1: usize = 32,
    const D2: usize = 16,
    const N: usize = 6,
> {
    geometry: ResidualGeometry,
    dimensions: ResidualDimensions,
    ring_dim: usize,
    inner_rank: usize,
    block_width: usize,
    live_blocks: usize,
    outer_rank: usize,
    outer_digits: usize,
    outer_log_basis: u32,
    blinding_cols: usize,
    /// Actual logical coefficient length of `w_k` (`<= live_blocks * block_width * ring_dim`).
    w_k_len: usize,
    expanded: Arc<AkitaExpandedSetup<F>>,
    matrix: ResidualMatrixImpl<F, N>,
    pub(crate) u_res_compression: TwoLevelBinaryCompression<F, D1, D2, N>,
}

impl<F: Field + CanonicalEncoding, const D1: usize, const D2: usize, const N: usize>
    ResidualCommitmentSetup<F, D1, D2, N>
{
    /// Construct the residual commitment setup from an admitted [`ResidualGeometry`],
    /// Akita's expanded setup matrix and the logical length `w_k_len` of `w_k`.
    pub fn new(
        geometry: ResidualGeometry,
        expanded: Arc<AkitaExpandedSetup<F>>,
        w_k_len: usize,
    ) -> Result<Self, AkitaError> {
        let modulus = TwoLevelBinaryCompression::<F, D1, D2, N>::profile()?;
        let dimensions = ResidualDimensions::new(&geometry, modulus)?;
        dimensions.validate_witness(w_k_len)?;
        let profile = &geometry.profile;
        let ring_dim = profile.inner.matrix.ring_dimension();
        let inner_rank = profile.inner.matrix.output_rank();
        let block_width = profile.inner.matrix.input_width();
        let live_blocks = profile.blocks.live_blocks;
        let outer_rank = profile.outer.matrix.output_rank();
        let outer_digits = profile.outer.digits.num_digits;
        let outer_log_basis = profile.outer.digits.log_basis;
        let blinding_cols = profile.blinding_cols;
        let a_shape = (inner_rank, block_width);
        let b_shape = (outer_rank, profile.outer.matrix.input_width());

        // The inner block equations apply A_A to w_k, and the outer equation
        // applies B_A to (t_hat_res, r_res). They link through the outer gadget;
        // no equation sums both offset-zero maps on independent inputs.
        let u_res_len = geometry.commitment_len()?;
        let u_res_compression = TwoLevelBinaryCompression::<F, D1, D2, N>::from_expanded(
            Arc::clone(&expanded),
            u_res_len,
        )?;
        let matrix = match ring_dim {
            128 => ResidualMatrixImpl::D128(ResidualMatrixFixed::<F, 128, N>::from_expanded(
                Arc::clone(&expanded),
                u_res_compression.primes,
                a_shape,
                b_shape,
            )?),
            256 => ResidualMatrixImpl::D256(ResidualMatrixFixed::<F, 256, N>::from_expanded(
                Arc::clone(&expanded),
                u_res_compression.primes,
                a_shape,
                b_shape,
            )?),
            512 => ResidualMatrixImpl::D512(ResidualMatrixFixed::<F, 512, N>::from_expanded(
                Arc::clone(&expanded),
                u_res_compression.primes,
                a_shape,
                b_shape,
            )?),
            other => {
                return Err(AkitaError::InvalidSetup(format!(
                    "residual commitment ring dimension {other} must be 128, 256, or 512"
                )));
            }
        };
        Ok(Self {
            geometry,
            dimensions,
            ring_dim,
            inner_rank,
            block_width,
            live_blocks,
            outer_rank,
            outer_digits,
            outer_log_basis,
            blinding_cols,
            w_k_len,
            expanded,
            matrix,
            u_res_compression,
        })
    }

    /// Shared public setup backing the residual and its compressor.
    #[must_use]
    pub fn expanded(&self) -> &Arc<AkitaExpandedSetup<F>> {
        &self.expanded
    }

    /// Underlying [`ResidualGeometry`].
    #[inline]
    #[must_use]
    pub fn geometry(&self) -> &ResidualGeometry {
        &self.geometry
    }

    /// Residual ring dimension `d_a ∈ {128, 256, 512}`.
    #[inline]
    #[must_use]
    pub const fn ring_dim(&self) -> usize {
        self.ring_dim
    }

    /// Inner matrix output rank `inner_rank`.
    #[inline]
    #[must_use]
    pub const fn inner_rank(&self) -> usize {
        self.inner_rank
    }

    /// Inner matrix column count `block_width` per block.
    #[inline]
    #[must_use]
    pub const fn block_width(&self) -> usize {
        self.block_width
    }

    /// Number of live blocks committed by `A_res`.
    #[inline]
    #[must_use]
    pub const fn live_blocks(&self) -> usize {
        self.live_blocks
    }

    /// Outer matrix output rank `outer_rank`.
    #[inline]
    #[must_use]
    pub const fn outer_rank(&self) -> usize {
        self.outer_rank
    }

    /// Number of outer gadget digit planes per inner commitment ring.
    #[inline]
    #[must_use]
    pub const fn outer_digits(&self) -> usize {
        self.outer_digits
    }

    /// Log2 radix of the outer gadget (`4` for balanced base-16).
    #[inline]
    #[must_use]
    pub const fn outer_log_basis(&self) -> u32 {
        self.outer_log_basis
    }

    /// Number of outer hiding randomness columns (`r_res`).
    #[inline]
    #[must_use]
    pub const fn blinding_cols(&self) -> usize {
        self.blinding_cols
    }

    /// Logical length of `w_k` (before zero-padding to `w_k_padded_len`).
    #[inline]
    #[must_use]
    pub const fn w_k_len(&self) -> usize {
        self.w_k_len
    }

    /// Padded length of `w_k` across all `live_blocks` (`live_blocks * block_width * ring_dim`).
    #[inline]
    #[must_use]
    pub const fn w_k_padded_len(&self) -> usize {
        self.dimensions.w_k_padded
    }

    /// Scalar length of `t_hat_res` (`live_blocks * inner_rank * outer_digits * ring_dim`).
    #[inline]
    #[must_use]
    pub const fn t_hat_res_len(&self) -> usize {
        self.dimensions.t_hat
    }

    /// Scalar length of `r_res` (`blinding_cols * ring_dim`).
    #[inline]
    #[must_use]
    pub const fn r_res_len(&self) -> usize {
        self.dimensions.blinding
    }

    pub(crate) const fn dimensions(&self) -> &ResidualDimensions {
        &self.dimensions
    }

    /// Total scalar length of the residual segment `(w_k || t_hat_res || r_res)`.
    #[inline]
    #[must_use]
    pub const fn total_residual_len(&self) -> usize {
        self.dimensions.total
    }

    /// Total scalar length of inner `A_res` equations (`live_blocks * inner_rank * ring_dim`).
    #[inline]
    #[must_use]
    pub const fn inner_image_len(&self) -> usize {
        self.live_blocks * self.dimensions.inner_rows
    }

    /// Total scalar length of outer `u_res` image (`outer_rank * ring_dim`).
    #[inline]
    #[must_use]
    pub const fn outer_image_len(&self) -> usize {
        self.outer_rank * self.ring_dim
    }

    /// The 2-level binary compressor for `u_res -> cm(u_res)`.
    #[inline]
    #[must_use]
    pub fn u_res_compression(&self) -> &TwoLevelBinaryCompression<F, D1, D2, N> {
        &self.u_res_compression
    }

    #[doc(hidden)]
    pub fn matrix(&self) -> &ResidualMatrixImpl<F, N> {
        &self.matrix
    }

    pub(crate) fn matrix_mut(&mut self) -> &mut ResidualMatrixImpl<F, N> {
        &mut self.matrix
    }

    /// Apply `A_res^T` to `row_weights` (`inner_rank * ring_dim`), returning `block_width * ring_dim` weights.
    pub fn eval_a_a_transpose(&self, row_weights: &[F]) -> Result<Vec<F>, AkitaError> {
        dispatch_residual_matrix!(&self.matrix, transpose(false, row_weights))
    }

    /// Apply each transposed inner residual row to the same ring of weights.
    pub fn eval_a_a_row_bases(&self, weights: &[F]) -> Result<Vec<F>, AkitaError> {
        dispatch_residual_matrix!(&self.matrix, transpose_inner_row_bases(weights))
    }

    /// Succinct verifier MLE evaluation of `A_res^T row_weights` placed at `offset`.
    pub fn eval_a_a_transpose_mle_le<E: crate::pad_commit::MatrixWeight<F>>(
        &self,
        row_weights: &[E],
        offset: usize,
        r: &[E],
    ) -> Result<E, AkitaError> {
        dispatch_residual_matrix!(&self.matrix, transpose_mle(false, row_weights, offset, r))
    }

    /// Apply `G_outer^T` to `row_weights` (`inner_rank * ring_dim`), returning `inner_rank * outer_digits * ring_dim`.
    pub fn eval_g_outer_transpose<E: Field>(
        &self,
        row_weights: &[E],
    ) -> Result<Vec<E>, AkitaError> {
        let mut out = vec![E::zero(); self.dimensions.inner_rows * self.outer_digits];
        self.eval_g_outer_transpose_into(row_weights, &mut out)?;
        Ok(out)
    }

    pub fn eval_g_outer_transpose_into<E: Field>(
        &self,
        row_weights: &[E],
        out: &mut [E],
    ) -> Result<(), AkitaError> {
        let expected = self.dimensions.inner_rows;
        if row_weights.len() != expected {
            return Err(AkitaError::InvalidSize {
                expected,
                actual: row_weights.len(),
            });
        }
        if out.len() != expected * self.outer_digits {
            return Err(AkitaError::InvalidSize {
                expected: expected * self.outer_digits,
                actual: out.len(),
            });
        }
        let basis = E::from_u64(1u64 << self.outer_log_basis);
        for (row, dest) in row_weights
            .chunks_exact(self.ring_dim)
            .zip(out.chunks_exact_mut(self.outer_digits * self.ring_dim))
        {
            let mut power = E::one();
            for plane in dest.chunks_exact_mut(self.ring_dim) {
                for (dst, &w) in plane.iter_mut().zip(row) {
                    *dst = w * power;
                }
                power *= basis;
            }
        }
        Ok(())
    }

    /// Evaluate the gadget adjoint for a block of the batched equality tensor.
    pub fn eval_g_outer_transpose_mle_le<E: jolt_field::ExtField<F>>(
        &self,
        eta: &[E],
        eta_scale: E,
        row_offset: usize,
        col_offset: usize,
        point: &[E],
    ) -> Result<E, AkitaError> {
        use crate::completion::eq_eval_le_index;

        let invalid = || AkitaError::InvalidInput("invalid outer adjoint geometry".into());
        let log_d = self.ring_dim.trailing_zeros() as usize;
        let (eta_lo, eta_hi) = eta.split_at_checked(log_d).ok_or_else(invalid)?;
        let (point_lo, point_hi) = point.split_at_checked(log_d).ok_or_else(invalid)?;
        // Check both ends in scalar coordinates before eq_eval_le_index
        // discards bits above the corresponding domain.
        let rows = self.dimensions.inner_rows;
        let cols = rows.checked_mul(self.outer_digits).ok_or_else(invalid)?;
        if !row_offset.is_multiple_of(self.ring_dim)
            || !col_offset.is_multiple_of(self.ring_dim)
            || range(row_offset, rows).ok_or_else(invalid)?.end
                > pow2(eta.len()).ok_or_else(invalid)?
            || range(col_offset, cols).ok_or_else(invalid)?.end
                > pow2(point.len()).ok_or_else(invalid)?
        {
            return Err(invalid());
        }
        let row_base = row_offset / self.ring_dim;
        let col_base = col_offset / self.ring_dim;
        let basis = F::from_u64(1u64 << self.outer_log_basis);
        let mut high = E::zero();
        for row in 0..self.inner_rank {
            let start = col_base + row * self.outer_digits;
            let radix_eval = (start..start + self.outer_digits)
                .rev()
                .fold(E::zero(), |acc, col| {
                    acc.mul_base(basis) + eq_eval_le_index(point_hi, col)
                });
            high = radix_eval.mul_add(eq_eval_le_index(eta_hi, row_base + row), high);
        }
        Ok(crate::sumcheck::eq_eval_le(eta_lo, point_lo) * eta_scale * high)
    }

    /// Apply `[B_res | B'_res]^T` to `row_weights` (`outer_rank * ring_dim`), returning `t_hat_res_len + r_res_len`.
    pub fn eval_b_a_transpose(&self, row_weights: &[F]) -> Result<Vec<F>, AkitaError> {
        dispatch_residual_matrix!(&self.matrix, transpose(true, row_weights))
    }

    /// Succinct verifier MLE evaluation of `[B_res | B'_res]^T row_weights` placed at `offset`.
    pub fn eval_b_a_transpose_mle_le<E: crate::pad_commit::MatrixWeight<F>>(
        &self,
        row_weights: &[E],
        offset: usize,
        r: &[E],
    ) -> Result<E, AkitaError> {
        dispatch_residual_matrix!(&self.matrix, transpose_mle(true, row_weights, offset, r))
    }
}

/// Public cut-level residual claim (`cm(u_res)` and `w_k` evaluation point).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidualCommitment<F, E = F> {
    /// Two-level compressed residual commitment `cm(u_res)`.
    pub cm_u_res: Vec<F>,
    /// Evaluation point `r_2` of `w_k` in `HIGH_TO_LOW` order (matching `ResidualClaim::point`).
    pub eval_point_htl: Vec<E>,
}
