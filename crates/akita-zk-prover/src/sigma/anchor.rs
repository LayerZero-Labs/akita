use super::*;

/// Prover-side secret witness data for the Akita cut-level residual anchor.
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

impl<F: Field + CanonicalEncoding> ResidualAnchorWitness<F> {
    /// Build directly from an [`akita_prover::ResidualOpening`].
    #[must_use]
    pub fn from_residual_opening<E: Field>(opening: akita_prover::ResidualOpening<F, E>) -> Self {
        Self {
            w_k: opening.w_k,
            t_hat_a: opening.t_hat_a,
            r_a: opening.r_a,
            u_a_raw: opening.residual_commitment,
            u_a_compression_witness: opening.u_a_compression_witness,
        }
    }
}

impl<F: Field> Drop for ResidualAnchorWitness<F> {
    fn drop(&mut self) {
        crate::secret::wipe_fields(&mut self.u_a_raw);
    }
}

pub trait ProverAnchor<F: Field> {
    fn apply_a_a_block_i32(&self, block: &[i32]) -> Result<Vec<F>, AkitaError>;
    fn apply_g_outer_block_i32(&self, t_hat_block: &[i32]) -> Result<Vec<F>, AkitaError>;
    fn apply_b_a_i32(&self, coords: &[i32]) -> Result<Vec<F>, AkitaError>;
}

impl<F: Field + CanonicalEncoding, const D1: usize, const D2: usize, const N: usize> ProverAnchor<F>
    for ResidualAnchorSetup<F, D1, D2, N>
{
    fn apply_a_a_block_i32(&self, block: &[i32]) -> Result<Vec<F>, AkitaError> {
        apply_anchor(self.matrix(), false, block)
    }

    /// Apply outer gadget `G_outer` to one block of `t_hat_a` (`n_a * outer_digits * ring_dim`),
    /// returning `n_a * ring_dim` field elements.
    fn apply_g_outer_block_i32(&self, t_hat_block: &[i32]) -> Result<Vec<F>, AkitaError> {
        let expected = self.n_a() * self.outer_digits() * self.ring_dim();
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
        let mut out = vec![F::zero(); self.n_a() * self.ring_dim()];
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

    fn apply_b_a_i32(&self, coords: &[i32]) -> Result<Vec<F>, AkitaError> {
        apply_anchor(self.matrix(), true, coords)
    }
}

fn apply_anchor<F: Field + CanonicalEncoding, const N: usize>(
    matrix: &AnchorMatrixImpl<F, N>,
    outer: bool,
    coords: &[i32],
) -> Result<Vec<F>, AkitaError> {
    fn apply<F: Field + CanonicalEncoding, const D: usize, const N: usize>(
        matrix: &AnchorMatrixFixed<F, D, N>,
        outer: bool,
        coords: &[i32],
    ) -> Result<Vec<F>, AkitaError> {
        let (rows, cols) = matrix.shape(outer);
        let ntt = matrix.prepared();
        apply_ring_matrix(&ntt.rings[..rows * cols], rows, cols, &ntt.params, coords)
    }

    match matrix {
        AnchorMatrixImpl::D128(matrix) => apply(matrix, outer, coords),
        AnchorMatrixImpl::D256(matrix) => apply(matrix, outer, coords),
        AnchorMatrixImpl::D512(matrix) => apply(matrix, outer, coords),
    }
}
