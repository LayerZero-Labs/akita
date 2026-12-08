use super::*;
#[cfg(feature = "prover")]
use crate::pad_commit::apply_ring_matrix;

mod matrix;
use matrix::{AnchorMatrixFixed, AnchorMatrixImpl};

/// Public setup for an Akita cut-level residual commitment anchor (`A_a`,
/// `[B_a | B'_a]`, and `u_a` 2-level binary compression).
pub struct ResidualAnchorSetup<F: Field + CanonicalEncoding> {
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
    matrix: AnchorMatrixImpl<F>,
    u_a_compression: TwoLevelBinaryCompression<F>,
}

impl<F: Field + CanonicalEncoding> ResidualAnchorSetup<F> {
    /// Construct the residual anchor setup from an admitted [`ResidualGeometry`],
    /// Akita's expanded setup matrix, the logical length `w_k_len` of `w_k`, and
    /// the 2-level binary compressor seed used for `cm(u_a)`.
    pub fn new(
        geometry: ResidualGeometry,
        expanded: &AkitaExpandedSetup<F>,
        w_k_len: usize,
        u_a_compress_seed: [u8; 32],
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
        let cols_b = live_blocks
            .checked_mul(n_a)
            .and_then(|v| v.checked_mul(outer_digits))
            .and_then(|v| v.checked_add(randomness_columns))
            .ok_or_else(|| AkitaError::InvalidSetup("residual B column count overflow".into()))?;
        let w_k_padded = live_blocks
            .checked_mul(cols_a)
            .and_then(|v| v.checked_mul(ring_dim))
            .ok_or_else(|| AkitaError::InvalidSetup("residual w_k length overflow".into()))?;
        if w_k_len == 0 || w_k_len > w_k_padded {
            return Err(AkitaError::InvalidSetup(format!(
                "residual w_k_len {w_k_len} out of range 1..={w_k_padded}"
            )));
        }

        let matrix = match ring_dim {
            128 => AnchorMatrixImpl::D128(AnchorMatrixFixed::<F, 128>::from_expanded(
                expanded, n_a, cols_a, n_b, cols_b,
            )?),
            256 => AnchorMatrixImpl::D256(AnchorMatrixFixed::<F, 256>::from_expanded(
                expanded, n_a, cols_a, n_b, cols_b,
            )?),
            512 => AnchorMatrixImpl::D512(AnchorMatrixFixed::<F, 512>::from_expanded(
                expanded, n_a, cols_a, n_b, cols_b,
            )?),
            other => {
                return Err(AkitaError::InvalidSetup(format!(
                    "residual anchor ring dimension {other} must be 128, 256, or 512"
                )));
            }
        };
        let u_a_len = geometry.commitment_len()?;
        let u_a_compression = TwoLevelBinaryCompression::new(u_a_compress_seed, u_a_len)?;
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
            matrix,
            u_a_compression,
        })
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
    pub fn u_a_compression(&self) -> &TwoLevelBinaryCompression<F> {
        &self.u_a_compression
    }

    /// Apply `A_a` to one block (`cols_a * ring_dim` signed `i32` entries), returning `n_a * ring_dim`.
    #[cfg(feature = "prover")]
    pub fn apply_a_a_block_i32(&self, block: &[i32]) -> Result<Vec<F>, AkitaError> {
        match &self.matrix {
            AnchorMatrixImpl::D128(m) => {
                apply_ring_matrix(&m.a_ntt, m.n_a, m.cols_a, &m.crt_params, block)
            }
            AnchorMatrixImpl::D256(m) => {
                apply_ring_matrix(&m.a_ntt, m.n_a, m.cols_a, &m.crt_params, block)
            }
            AnchorMatrixImpl::D512(m) => {
                apply_ring_matrix(&m.a_ntt, m.n_a, m.cols_a, &m.crt_params, block)
            }
        }
    }

    /// Apply outer gadget `G_outer` to one block of `t_hat_a` (`n_a * outer_digits * ring_dim`),
    /// returning `n_a * ring_dim` field elements.
    #[cfg(feature = "prover")]
    pub fn apply_g_outer_block_i32(&self, t_hat_block: &[i32]) -> Result<Vec<F>, AkitaError> {
        let expected = self.n_a * self.outer_digits * self.ring_dim;
        if t_hat_block.len() != expected {
            return Err(AkitaError::InvalidSize {
                expected,
                actual: t_hat_block.len(),
            });
        }
        let basis = F::from_u64(1u64 << self.outer_log_basis);
        let mut out = vec![F::zero(); self.n_a * self.ring_dim];
        for row in 0..self.n_a {
            let row_src = &t_hat_block[row * self.outer_digits * self.ring_dim
                ..(row + 1) * self.outer_digits * self.ring_dim];
            let row_dst = &mut out[row * self.ring_dim..(row + 1) * self.ring_dim];
            let mut power = F::one();
            for h in 0..self.outer_digits {
                let plane = &row_src[h * self.ring_dim..(h + 1) * self.ring_dim];
                for (dst, &val) in row_dst.iter_mut().zip(plane.iter()) {
                    *dst += super::ring::field_from_i32_ct::<F>(val) * power;
                }
                power *= basis;
            }
        }
        Ok(out)
    }

    /// Apply `[B_a | B'_a]` to `(t_hat_a || r_a)` (`t_hat_a_len + r_a_len` signed `i32` entries),
    /// returning `n_b * ring_dim` field elements.
    #[cfg(feature = "prover")]
    pub fn apply_b_a_i32(&self, t_hat_and_r_a: &[i32]) -> Result<Vec<F>, AkitaError> {
        match &self.matrix {
            AnchorMatrixImpl::D128(m) => {
                apply_ring_matrix(&m.b_ntt, m.n_b, m.cols_b, &m.crt_params, t_hat_and_r_a)
            }
            AnchorMatrixImpl::D256(m) => {
                apply_ring_matrix(&m.b_ntt, m.n_b, m.cols_b, &m.crt_params, t_hat_and_r_a)
            }
            AnchorMatrixImpl::D512(m) => {
                apply_ring_matrix(&m.b_ntt, m.n_b, m.cols_b, &m.crt_params, t_hat_and_r_a)
            }
        }
    }

    /// Apply `A_a^T` to `row_weights` (`n_a * ring_dim`), returning `cols_a * ring_dim` weights.
    pub fn eval_a_a_transpose(&self, row_weights: &[F]) -> Result<Vec<F>, AkitaError> {
        #[cfg(feature = "prover")]
        {
            match &self.matrix {
                AnchorMatrixImpl::D128(m) => AnchorMatrixFixed::eval_mat_transpose_ntt(
                    &m.a_ntt,
                    m.n_a,
                    m.cols_a,
                    &m.crt_params,
                    row_weights,
                ),
                AnchorMatrixImpl::D256(m) => AnchorMatrixFixed::eval_mat_transpose_ntt(
                    &m.a_ntt,
                    m.n_a,
                    m.cols_a,
                    &m.crt_params,
                    row_weights,
                ),
                AnchorMatrixImpl::D512(m) => AnchorMatrixFixed::eval_mat_transpose_ntt(
                    &m.a_ntt,
                    m.n_a,
                    m.cols_a,
                    &m.crt_params,
                    row_weights,
                ),
            }
        }
        #[cfg(not(feature = "prover"))]
        {
            match &self.matrix {
                AnchorMatrixImpl::D128(m) => {
                    AnchorMatrixFixed::eval_mat_transpose(&m.a_rings, m.n_a, m.cols_a, row_weights)
                }
                AnchorMatrixImpl::D256(m) => {
                    AnchorMatrixFixed::eval_mat_transpose(&m.a_rings, m.n_a, m.cols_a, row_weights)
                }
                AnchorMatrixImpl::D512(m) => {
                    AnchorMatrixFixed::eval_mat_transpose(&m.a_rings, m.n_a, m.cols_a, row_weights)
                }
            }
        }
    }

    /// Succinct verifier MLE evaluation of `A_a^T row_weights` placed at `offset`.
    pub(crate) fn eval_a_a_transpose_mle_le(
        &self,
        row_weights: &[F],
        offset: usize,
        r: &[F],
    ) -> Result<F, AkitaError> {
        match &self.matrix {
            AnchorMatrixImpl::D128(m) => AnchorMatrixFixed::eval_mat_transpose_mle_le(
                &m.a_rings,
                m.n_a,
                m.cols_a,
                row_weights,
                offset,
                r,
            ),
            AnchorMatrixImpl::D256(m) => AnchorMatrixFixed::eval_mat_transpose_mle_le(
                &m.a_rings,
                m.n_a,
                m.cols_a,
                row_weights,
                offset,
                r,
            ),
            AnchorMatrixImpl::D512(m) => AnchorMatrixFixed::eval_mat_transpose_mle_le(
                &m.a_rings,
                m.n_a,
                m.cols_a,
                row_weights,
                offset,
                r,
            ),
        }
    }

    /// Apply `G_outer^T` to `row_weights` (`n_a * ring_dim`), returning `n_a * outer_digits * ring_dim`.
    pub fn eval_g_outer_transpose(&self, row_weights: &[F]) -> Result<Vec<F>, AkitaError> {
        let expected = self.n_a * self.ring_dim;
        if row_weights.len() != expected {
            return Err(AkitaError::InvalidSize {
                expected,
                actual: row_weights.len(),
            });
        }
        let basis = F::from_u64(1u64 << self.outer_log_basis);
        let mut out = Vec::with_capacity(self.n_a * self.outer_digits * self.ring_dim);
        for row in 0..self.n_a {
            let row_w = &row_weights[row * self.ring_dim..(row + 1) * self.ring_dim];
            let mut power = F::one();
            for _ in 0..self.outer_digits {
                for &w in row_w {
                    out.push(w * power);
                }
                power *= basis;
            }
        }
        Ok(out)
    }

    /// Apply `[B_a | B'_a]^T` to `row_weights` (`n_b * ring_dim`), returning `t_hat_a_len + r_a_len`.
    pub fn eval_b_a_transpose(&self, row_weights: &[F]) -> Result<Vec<F>, AkitaError> {
        #[cfg(feature = "prover")]
        {
            match &self.matrix {
                AnchorMatrixImpl::D128(m) => AnchorMatrixFixed::eval_mat_transpose_ntt(
                    &m.b_ntt,
                    m.n_b,
                    m.cols_b,
                    &m.crt_params,
                    row_weights,
                ),
                AnchorMatrixImpl::D256(m) => AnchorMatrixFixed::eval_mat_transpose_ntt(
                    &m.b_ntt,
                    m.n_b,
                    m.cols_b,
                    &m.crt_params,
                    row_weights,
                ),
                AnchorMatrixImpl::D512(m) => AnchorMatrixFixed::eval_mat_transpose_ntt(
                    &m.b_ntt,
                    m.n_b,
                    m.cols_b,
                    &m.crt_params,
                    row_weights,
                ),
            }
        }
        #[cfg(not(feature = "prover"))]
        {
            match &self.matrix {
                AnchorMatrixImpl::D128(m) => {
                    AnchorMatrixFixed::eval_mat_transpose(&m.b_rings, m.n_b, m.cols_b, row_weights)
                }
                AnchorMatrixImpl::D256(m) => {
                    AnchorMatrixFixed::eval_mat_transpose(&m.b_rings, m.n_b, m.cols_b, row_weights)
                }
                AnchorMatrixImpl::D512(m) => {
                    AnchorMatrixFixed::eval_mat_transpose(&m.b_rings, m.n_b, m.cols_b, row_weights)
                }
            }
        }
    }

    /// Succinct verifier MLE evaluation of `[B_a | B'_a]^T row_weights` placed at `offset`.
    pub(crate) fn eval_b_a_transpose_mle_le(
        &self,
        row_weights: &[F],
        offset: usize,
        r: &[F],
    ) -> Result<F, AkitaError> {
        match &self.matrix {
            AnchorMatrixImpl::D128(m) => AnchorMatrixFixed::eval_mat_transpose_mle_le(
                &m.b_rings,
                m.n_b,
                m.cols_b,
                row_weights,
                offset,
                r,
            ),
            AnchorMatrixImpl::D256(m) => AnchorMatrixFixed::eval_mat_transpose_mle_le(
                &m.b_rings,
                m.n_b,
                m.cols_b,
                row_weights,
                offset,
                r,
            ),
            AnchorMatrixImpl::D512(m) => AnchorMatrixFixed::eval_mat_transpose_mle_le(
                &m.b_rings,
                m.n_b,
                m.cols_b,
                row_weights,
                offset,
                r,
            ),
        }
    }
}

/// Public cut-level anchor claim (`cm(u_a)` and `w_k` evaluation point).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidualAnchorCommitment<F> {
    /// 16-element 2-level compressed residual commitment `cm(u_a)`.
    pub cm_u_a: Vec<F>,
    /// Evaluation point `r_2` of `w_k` in `HIGH_TO_LOW` order (matching [`akita_verifier::ResidualClaim::point`]).
    pub eval_point_htl: Vec<F>,
}

/// Prover-side secret witness data for the Akita cut-level residual anchor.
#[cfg(feature = "prover")]
pub struct ResidualAnchorWitness<F: Field> {
    /// Cut-level witness `w_k` digits.
    pub w_k: Zeroizing<Vec<i8>>,
    /// Inner commitment digits `t_hat_a`.
    pub t_hat_a: Zeroizing<Vec<i8>>,
    /// Outer hiding randomness `r_a`.
    pub r_a: Zeroizing<Vec<i8>>,
    /// Uncompressed outer image `u_a`.
    pub u_a_raw: Vec<F>,
    /// 2-level binary compression witness `xi_a = [xi_{a,1} || xi_{a,2}]` for `cm(u_a)`.
    pub u_a_compression_witness: Zeroizing<Vec<i8>>,
}

#[cfg(feature = "prover")]
impl<F: Field + CanonicalEncoding> ResidualAnchorWitness<F> {
    /// Build directly from an [`akita_prover::ResidualOpening`].
    #[must_use]
    pub fn from_residual_opening(opening: akita_prover::ResidualOpening<F, F>) -> Self {
        Self {
            w_k: opening.w_k,
            t_hat_a: opening.t_hat_a,
            r_a: opening.r_a,
            u_a_raw: opening.residual_commitment,
            u_a_compression_witness: opening.u_a_compression_witness,
        }
    }
}

#[cfg(feature = "prover")]
impl<F: Field> Drop for ResidualAnchorWitness<F> {
    fn drop(&mut self) {
        crate::secret::wipe_fields(&mut self.u_a_raw);
    }
}
