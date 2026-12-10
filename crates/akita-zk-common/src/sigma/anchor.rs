use super::*;
use akita_error::checked::{mul_add, product};

pub mod matrix;
use matrix::{AnchorMatrixFixed, AnchorMatrixImpl};

macro_rules! dispatch_anchor_matrix {
    ($matrix:expr, $method:ident($($arg:expr),*)) => {
        match $matrix {
            AnchorMatrixImpl::D128(matrix) => matrix.$method($($arg),*),
            AnchorMatrixImpl::D256(matrix) => matrix.$method($($arg),*),
            AnchorMatrixImpl::D512(matrix) => matrix.$method($($arg),*),
        }
    };
}

fn anchor_outer_width(geometry: &ResidualGeometry) -> Result<usize, AkitaError> {
    let profile = &geometry.profile;
    let columns_per_block = product([
        profile.inner.matrix.output_rank(),
        profile.outer.digits.num_digits,
    ]);
    columns_per_block
        .and_then(|columns| {
            mul_add(
                profile.blocks.live_blocks,
                columns,
                profile.randomness_columns,
            )
        })
        .ok_or_else(|| AkitaError::InvalidSetup("residual B column count overflow".into()))
}

pub(crate) fn anchor_matrix_elements(geometry: &ResidualGeometry) -> Result<usize, AkitaError> {
    let profile = &geometry.profile;
    let inner = &profile.inner.matrix;
    let outer = &profile.outer.matrix;
    let dims = [
        product([
            inner.output_rank(),
            inner.input_width(),
            inner.ring_dimension(),
        ]),
        product([
            outer.output_rank(),
            anchor_outer_width(geometry)?,
            outer.ring_dimension(),
        ]),
    ];
    let [Some(a), Some(b)] = dims else {
        return Err(AkitaError::InvalidSetup(
            "anchor matrix footprint overflow".into(),
        ));
    };
    Ok(a.max(b).max(crate::pad_commit::compression_matrix_elements(
        outer.sis_modulus_profile(),
        geometry.commitment_len()?,
    )?))
}

/// Public setup for an Akita cut-level residual commitment anchor (`A_a`,
/// `[B_a | B'_a]`, and `u_a` 2-level binary compression).
pub struct ResidualAnchorSetup<
    F: Field + CanonicalEncoding,
    const D1: usize = 32,
    const D2: usize = 16,
    const N: usize = 6,
> {
    geometry: ResidualGeometry,
    ring_dim: usize,
    n_a: usize,
    cols_a: usize,
    live_blocks: usize,
    n_b: usize,
    outer_digits: usize,
    outer_log_basis: u32,
    randomness_columns: usize,
    /// Actual logical coefficient length of `w_k` (`<= live_blocks * cols_a * ring_dim`).
    w_k_len: usize,
    expanded: Arc<AkitaExpandedSetup<F>>,
    matrix: AnchorMatrixImpl<F, N>,
    pub(crate) u_a_compression: TwoLevelBinaryCompression<F, D1, D2, N>,
}

impl<F: Field + CanonicalEncoding, const D1: usize, const D2: usize, const N: usize>
    ResidualAnchorSetup<F, D1, D2, N>
{
    /// Construct the residual anchor setup from an admitted [`ResidualGeometry`],
    /// Akita's expanded setup matrix and the logical length `w_k_len` of `w_k`.
    pub fn new(
        geometry: ResidualGeometry,
        expanded: Arc<AkitaExpandedSetup<F>>,
        w_k_len: usize,
    ) -> Result<Self, AkitaError> {
        let profile = &geometry.profile;
        let ring_dim = profile.inner.matrix.ring_dimension();
        if profile.outer.matrix.ring_dimension() != ring_dim {
            return Err(AkitaError::InvalidSetup(
                "residual anchor requires d_A == d_B".into(),
            ));
        }
        let n_a = profile.inner.matrix.output_rank();
        let cols_a = profile.inner.matrix.input_width();
        let live_blocks = profile.blocks.live_blocks;
        let n_b = profile.outer.matrix.output_rank();
        let outer_digits = profile.outer.digits.num_digits;
        let outer_log_basis = profile.outer.digits.log_basis;
        let randomness_columns = profile.randomness_columns;
        let cols_b = anchor_outer_width(&geometry)?;
        let a_shape = (n_a, cols_a);
        let b_shape = (n_b, cols_b);
        let w_k_padded = live_blocks
            .checked_mul(cols_a)
            .and_then(|v| v.checked_mul(ring_dim))
            .ok_or_else(|| AkitaError::InvalidSetup("residual w_k length overflow".into()))?;
        if w_k_len == 0 || w_k_len > w_k_padded {
            return Err(AkitaError::InvalidSetup(format!(
                "residual w_k_len {w_k_len} out of range 1..={w_k_padded}"
            )));
        }

        // The inner block equations apply A_A to w_k, and the outer equation
        // applies B_A to (t_hat_a, r_a). They link through the outer gadget;
        // no equation sums both offset-zero maps on independent inputs.
        let modulus = TwoLevelBinaryCompression::<F, D1, D2, N>::profile()?;
        if profile.outer.matrix.sis_modulus_profile() != modulus
            || profile.inner.matrix.sis_modulus_profile() != modulus
        {
            return Err(AkitaError::InvalidSetup(
                "residual matrix and field profiles disagree".into(),
            ));
        }
        let u_a_len = geometry.commitment_len()?;
        let u_a_compression = TwoLevelBinaryCompression::<F, D1, D2, N>::from_expanded(
            Arc::clone(&expanded),
            u_a_len,
        )?;
        let matrix = match ring_dim {
            128 => AnchorMatrixImpl::D128(AnchorMatrixFixed::<F, 128, N>::from_expanded(
                Arc::clone(&expanded),
                u_a_compression.primes,
                a_shape,
                b_shape,
            )?),
            256 => AnchorMatrixImpl::D256(AnchorMatrixFixed::<F, 256, N>::from_expanded(
                Arc::clone(&expanded),
                u_a_compression.primes,
                a_shape,
                b_shape,
            )?),
            512 => AnchorMatrixImpl::D512(AnchorMatrixFixed::<F, 512, N>::from_expanded(
                Arc::clone(&expanded),
                u_a_compression.primes,
                a_shape,
                b_shape,
            )?),
            other => {
                return Err(AkitaError::InvalidSetup(format!(
                    "residual anchor ring dimension {other} must be 128, 256, or 512"
                )));
            }
        };
        Ok(Self {
            geometry,
            ring_dim,
            n_a,
            cols_a,
            live_blocks,
            n_b,
            outer_digits,
            outer_log_basis,
            randomness_columns,
            w_k_len,
            expanded,
            matrix,
            u_a_compression,
        })
    }

    /// Shared public setup backing the anchor and its compressor.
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

    /// Inner matrix output rank `n_a`.
    #[inline]
    #[must_use]
    pub const fn n_a(&self) -> usize {
        self.n_a
    }

    /// Inner matrix column count `cols_a` per block.
    #[inline]
    #[must_use]
    pub const fn cols_a(&self) -> usize {
        self.cols_a
    }

    /// Number of live blocks committed by `A_a`.
    #[inline]
    #[must_use]
    pub const fn live_blocks(&self) -> usize {
        self.live_blocks
    }

    /// Outer matrix output rank `n_b`.
    #[inline]
    #[must_use]
    pub const fn n_b(&self) -> usize {
        self.n_b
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

    /// Number of outer hiding randomness columns (`r_a`).
    #[inline]
    #[must_use]
    pub const fn randomness_columns(&self) -> usize {
        self.randomness_columns
    }

    /// Logical length of `w_k` (before zero-padding to `w_k_padded_len`).
    #[inline]
    #[must_use]
    pub const fn w_k_len(&self) -> usize {
        self.w_k_len
    }

    /// Padded length of `w_k` across all `live_blocks` (`live_blocks * cols_a * ring_dim`).
    #[inline]
    #[must_use]
    pub const fn w_k_padded_len(&self) -> usize {
        self.live_blocks * self.cols_a * self.ring_dim
    }

    /// Scalar length of `t_hat_a` (`live_blocks * n_a * outer_digits * ring_dim`).
    #[inline]
    #[must_use]
    pub const fn t_hat_a_len(&self) -> usize {
        self.live_blocks * self.n_a * self.outer_digits * self.ring_dim
    }

    /// Scalar length of `r_a` (`randomness_columns * ring_dim`).
    #[inline]
    #[must_use]
    pub const fn r_a_len(&self) -> usize {
        self.randomness_columns * self.ring_dim
    }

    /// Total scalar length of the anchor segment `(w_k || t_hat_a || r_a)`.
    #[inline]
    #[must_use]
    pub const fn total_anchor_len(&self) -> usize {
        self.w_k_padded_len() + self.t_hat_a_len() + self.r_a_len()
    }

    /// Total scalar length of inner `A_a` equations (`live_blocks * n_a * ring_dim`).
    #[inline]
    #[must_use]
    pub const fn inner_image_len(&self) -> usize {
        self.live_blocks * self.n_a * self.ring_dim
    }

    /// Total scalar length of outer `u_a` image (`n_b * ring_dim`).
    #[inline]
    #[must_use]
    pub const fn outer_image_len(&self) -> usize {
        self.n_b * self.ring_dim
    }

    /// The 2-level binary compressor for `u_a -> cm(u_a)`.
    #[inline]
    #[must_use]
    pub fn u_a_compression(&self) -> &TwoLevelBinaryCompression<F, D1, D2, N> {
        &self.u_a_compression
    }

    #[doc(hidden)]
    pub fn matrix(&self) -> &AnchorMatrixImpl<F, N> {
        &self.matrix
    }

    pub(crate) fn matrix_mut(&mut self) -> &mut AnchorMatrixImpl<F, N> {
        &mut self.matrix
    }

    /// Apply `A_a^T` to `row_weights` (`n_a * ring_dim`), returning `cols_a * ring_dim` weights.
    pub fn eval_a_a_transpose(&self, row_weights: &[F]) -> Result<Vec<F>, AkitaError> {
        dispatch_anchor_matrix!(&self.matrix, transpose(false, row_weights))
    }

    /// Apply each transposed inner anchor row to the same ring of weights.
    pub fn eval_a_a_row_bases(&self, weights: &[F]) -> Result<Vec<F>, AkitaError> {
        dispatch_anchor_matrix!(&self.matrix, transpose_inner_row_bases(weights))
    }

    /// Succinct verifier MLE evaluation of `A_a^T row_weights` placed at `offset`.
    pub fn eval_a_a_transpose_mle_le<E: crate::pad_commit::MatrixWeight<F>>(
        &self,
        row_weights: &[E],
        offset: usize,
        r: &[E],
    ) -> Result<E, AkitaError> {
        dispatch_anchor_matrix!(&self.matrix, transpose_mle(false, row_weights, offset, r))
    }

    /// Apply `G_outer^T` to `row_weights` (`n_a * ring_dim`), returning `n_a * outer_digits * ring_dim`.
    pub fn eval_g_outer_transpose<E: Field>(
        &self,
        row_weights: &[E],
    ) -> Result<Vec<E>, AkitaError> {
        let mut out = vec![E::zero(); self.n_a * self.outer_digits * self.ring_dim];
        self.eval_g_outer_transpose_into(row_weights, &mut out)?;
        Ok(out)
    }

    pub fn eval_g_outer_transpose_into<E: Field>(
        &self,
        row_weights: &[E],
        out: &mut [E],
    ) -> Result<(), AkitaError> {
        let expected = self.n_a * self.ring_dim;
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

        let log_d = self.ring_dim.trailing_zeros() as usize;
        if eta.len() < log_d
            || point.len() < log_d
            || !row_offset.is_multiple_of(self.ring_dim)
            || !col_offset.is_multiple_of(self.ring_dim)
        {
            return Err(AkitaError::InvalidInput(
                "invalid outer adjoint geometry".into(),
            ));
        }
        let (eta_lo, eta_hi) = eta.split_at(log_d);
        let (point_lo, point_hi) = point.split_at(log_d);
        let row_base = row_offset / self.ring_dim;
        let col_base = col_offset / self.ring_dim;
        let basis = F::from_u64(1u64 << self.outer_log_basis);
        let mut high = E::zero();
        for row in 0..self.n_a {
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

    /// Apply `[B_a | B'_a]^T` to `row_weights` (`n_b * ring_dim`), returning `t_hat_a_len + r_a_len`.
    pub fn eval_b_a_transpose(&self, row_weights: &[F]) -> Result<Vec<F>, AkitaError> {
        dispatch_anchor_matrix!(&self.matrix, transpose(true, row_weights))
    }

    /// Succinct verifier MLE evaluation of `[B_a | B'_a]^T row_weights` placed at `offset`.
    pub fn eval_b_a_transpose_mle_le<E: crate::pad_commit::MatrixWeight<F>>(
        &self,
        row_weights: &[E],
        offset: usize,
        r: &[E],
    ) -> Result<E, AkitaError> {
        dispatch_anchor_matrix!(&self.matrix, transpose_mle(true, row_weights, offset, r))
    }
}

/// Public cut-level anchor claim (`cm(u_a)` and `w_k` evaluation point).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidualAnchorCommitment<F, E = F> {
    /// 16-element 2-level compressed residual commitment `cm(u_a)`.
    pub cm_u_a: Vec<F>,
    /// Evaluation point `r_2` of `w_k` in `HIGH_TO_LOW` order (matching `ResidualClaim::point`).
    pub eval_point_htl: Vec<E>,
}
