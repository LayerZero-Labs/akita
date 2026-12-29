use super::*;

/// Prover-side secret witness data for the Akita cut-level residual commitment.
pub struct ResidualWitness<F: Field> {
    /// Cut-level witness `w_k` digits.
    pub w_k: Zeroizing<Vec<i8>>,
    /// Inner commitment digits `t_hat_res`.
    pub t_hat_res: Zeroizing<Vec<i8>>,
    /// Outer hiding randomness `r_res`.
    pub r_res: Zeroizing<Vec<i8>>,
    /// Uncompressed outer image `u_res`.
    pub u_res_raw: Vec<F>,
    /// 2-level binary compression witness `xi_res = [xi_{res,1} || xi_{res,2}]` for `cm(u_res)`.
    pub u_res_compression_witness: Zeroizing<Vec<i8>>,
}

impl<F: Field + CanonicalEncoding> ResidualWitness<F> {
    /// Build directly from an [`akita_prover::ResidualOpening`].
    #[must_use]
    pub fn from_residual_opening<E: Field>(opening: akita_prover::ResidualOpening<F, E>) -> Self {
        Self {
            w_k: opening.w_k,
            t_hat_res: opening.t_hat_res,
            r_res: opening.r_res,
            u_res_raw: opening.residual_commitment,
            u_res_compression_witness: opening.u_res_compression_witness,
        }
    }
}

impl<F: Field> Drop for ResidualWitness<F> {
    fn drop(&mut self) {
        crate::secret::wipe_fields(&mut self.u_res_raw);
    }
}

pub trait ProverResidual<F: Field> {
    fn apply_a_res_block_i32(&self, block: &[i32]) -> Result<Vec<F>, AkitaError>;
    fn apply_g_outer_block_i32(&self, t_hat_block: &[i32]) -> Result<Vec<F>, AkitaError>;
    fn apply_b_res_i32(&self, coords: &[i32]) -> Result<Vec<F>, AkitaError>;
}

impl<F: Field + CanonicalEncoding, const D1: usize, const D2: usize, const N: usize>
    ProverResidual<F> for ResidualCommitmentSetup<F, D1, D2, N>
{
    fn apply_a_res_block_i32(&self, block: &[i32]) -> Result<Vec<F>, AkitaError> {
        apply_residual(self.matrix(), false, block)
    }

    /// Apply outer gadget `G_outer` to one block of `t_hat_res` (`inner_rank * outer_digits * ring_dim`),
    /// returning `inner_rank * ring_dim` field elements.
    fn apply_g_outer_block_i32(&self, t_hat_block: &[i32]) -> Result<Vec<F>, AkitaError> {
        let expected = self.inner_rank() * self.outer_digits() * self.ring_dim();
        if t_hat_block.len() != expected {
            return Err(AkitaError::InvalidSize {
                expected,
                actual: t_hat_block.len(),
            });
        }
        // A group of g planes has magnitude < 2^(32 + log_basis*(g-1)).
        // Keep each group within i128, then combine the groups in the field.
        let log_basis = self.outer_log_basis();
        if !(1..64).contains(&log_basis) {
            return Err(AkitaError::InvalidSetup(
                "invalid outer gadget radix".into(),
            ));
        }
        let group_planes = 1 + 94 / log_basis as usize;
        let radix = 1i128 << log_basis;
        let field_basis = F::from_u64(1u64 << log_basis);
        let limb_basis = F::from_u128_reduced(1u128 << 64);
        let group_basis = (0..group_planes).fold(F::one(), |acc, _| acc * field_basis);
        let mut out = vec![F::zero(); self.inner_rank() * self.ring_dim()];
        let mut wide = zeroize::Zeroizing::new([0i128; 512]);
        for (row_src, row_dst) in t_hat_block
            .chunks_exact(self.outer_digits() * self.ring_dim())
            .zip(out.chunks_exact_mut(self.ring_dim()))
        {
            for group in row_src.chunks(group_planes * self.ring_dim()).rev() {
                wide.fill(0);
                for plane in group.chunks_exact(self.ring_dim()).rev() {
                    for (acc, &v) in wide.iter_mut().zip(plane) {
                        *acc = acc.wrapping_mul(radix).wrapping_add(i128::from(v));
                    }
                }
                for (dst, &v) in row_dst.iter_mut().zip(wide.iter()) {
                    let lo = F::from_u64(v as u64);
                    let hi = crate::secret::field_from_i64_ct::<F>((v >> 64) as i64);
                    *dst = group_basis.mul_add(*dst, limb_basis.mul_add(hi, lo));
                }
            }
        }
        Ok(out)
    }

    fn apply_b_res_i32(&self, coords: &[i32]) -> Result<Vec<F>, AkitaError> {
        apply_residual(self.matrix(), true, coords)
    }
}

fn apply_residual<F: Field + CanonicalEncoding, const N: usize>(
    matrix: &ResidualMatrixImpl<F, N>,
    outer: bool,
    coords: &[i32],
) -> Result<Vec<F>, AkitaError> {
    fn apply<F: Field + CanonicalEncoding, const D: usize, const N: usize>(
        matrix: &ResidualMatrixFixed<F, D, N>,
        outer: bool,
        coords: &[i32],
    ) -> Result<Vec<F>, AkitaError> {
        let (rows, cols) = matrix.shape(outer);
        let ntt = matrix.prepared()?;
        apply_ring_matrix(&ntt.rings[..rows * cols], rows, cols, &ntt.params, coords)
    }

    match matrix {
        ResidualMatrixImpl::D128(matrix) => apply(matrix, outer, coords),
        ResidualMatrixImpl::D256(matrix) => apply(matrix, outer, coords),
        ResidualMatrixImpl::D512(matrix) => apply(matrix, outer, coords),
    }
}
