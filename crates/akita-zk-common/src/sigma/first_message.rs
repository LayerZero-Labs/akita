use super::*;
use akita_params::sis::{
    min_secure_rank, sis_table_key_for_linf_bound, SisMatrixRole, SisModulusProfileId,
    SisTableDigest, DEFAULT_SIS_SECURITY_POLICY,
};

const MAX_FIRST_MSG_V_LEN: usize = 1 << 16;

/// Binding commitment matrix `A_D` (`2 × w_D` over `R_D`) and its 2-level
/// negative-binary Ajtai compressor for `V = (f, E_0, E_1, h)`.
pub struct FirstMessageCommitSetup<
    F: Field + CanonicalEncoding,
    const D: usize = FIRST_MSG_RING_DIM,
    const D1: usize = 32,
    const D2: usize = 16,
    const N: usize = 6,
> {
    /// Number of field elements in `V = (f, E_0, E_1, h)`.
    v_len: usize,
    expanded: Arc<AkitaExpandedSetup<F>>,
    a_d_ntt: std::sync::OnceLock<PreparedMatrix<D, N>>,
    /// 2-level binary compression chain compressing the image of `A_D` to `D2` base-field elements.
    pub(crate) compression: TwoLevelBinaryCompression<F, D1, D2, N>,
}

impl<
        F: Field + CanonicalEncoding,
        const D: usize,
        const D1: usize,
        const D2: usize,
        const N: usize,
    > FirstMessageCommitSetup<F, D, D1, D2, N>
{
    /// Deterministically derive `A_D` and its 2-level binary compressor from
    /// `seed` and `v_len`.
    pub fn new(seed: [u8; 32], v_len: usize) -> Result<Self, AkitaError> {
        let required = first_message_matrix_elements(
            TwoLevelBinaryCompression::<F, D1, D2, N>::profile()?,
            v_len,
        )?;
        let expanded =
            AkitaExpandedSetup::derive_stream(AkitaSetupSeed::shake256_paged_v1(seed), required)?;
        Self::from_expanded(Arc::new(expanded), v_len)
    }

    /// Borrow the first-message commitment and compression matrices from the regular setup.
    pub fn from_expanded(
        expanded: Arc<AkitaExpandedSetup<F>>,
        v_len: usize,
    ) -> Result<Self, AkitaError> {
        let profile = TwoLevelBinaryCompression::<F, D1, D2, N>::profile()?;
        if D != profile.field_bits() as usize {
            return Err(AkitaError::InvalidSetup(
                "incorrect first-message ring dimension".into(),
            ));
        }
        first_message_matrix_elements(profile, v_len)?;
        expanded
            .shared_matrix()
            .ring_view::<D>(FIRST_MSG_RANK, v_len)?;
        // A_D acts on Bin(V). The compression equations act on their own
        // digit segments, linked to the output of A_D through G_1.
        let compression =
            TwoLevelBinaryCompression::from_expanded(Arc::clone(&expanded), FIRST_MSG_RANK * D)?;
        Ok(Self {
            v_len,
            expanded,
            a_d_ntt: std::sync::OnceLock::new(),
            compression,
        })
    }

    pub fn expanded(&self) -> &Arc<AkitaExpandedSetup<F>> {
        &self.expanded
    }

    fn rings(&self) -> Result<&[CyclotomicRing<F, D>], AkitaError> {
        Ok(self
            .expanded
            .shared_matrix()
            .ring_view::<D>(FIRST_MSG_RANK, self.v_len)?
            .as_slice())
    }

    pub fn a_d_ntt(&self) -> &PreparedMatrix<D, N> {
        self.a_d_ntt.get_or_init(|| {
            PreparedMatrix::new(
                self.rings().expect("validated first-message view"),
                self.compression.primes,
            )
        })
    }

    /// Number of field elements in `V`.
    #[inline]
    #[must_use]
    pub const fn v_len(&self) -> usize {
        self.v_len
    }

    /// Length of `Bin(V)` in `{-1, 0}` digits (`D * v_len`).
    #[inline]
    #[must_use]
    pub const fn bin_v_len(&self) -> usize {
        self.v_len * D
    }

    /// Compress the `FIRST_MSG_RANK * D` coefficients of `t_D` to `D2` base-field elements.
    #[inline]
    #[must_use]
    pub fn compression(&self) -> &TwoLevelBinaryCompression<F, D1, D2, N> {
        &self.compression
    }

    /// Apply `A_D^T` to `FIRST_MSG_RANK * D` row weights, returning `D * v_len` weights.
    pub fn eval_a_d_transpose(&self, row_weights: &[F]) -> Result<Vec<F>, AkitaError> {
        if row_weights.len() != (FIRST_MSG_RANK * D) {
            return Err(AkitaError::InvalidSize {
                expected: FIRST_MSG_RANK * D,
                actual: row_weights.len(),
            });
        }
        {
            eval_ring_mat_transpose_ntt(
                &self.a_d_ntt().rings,
                FIRST_MSG_RANK,
                self.v_len,
                &self.a_d_ntt().params,
                row_weights,
            )
        }
    }

    /// Succinct verifier MLE evaluation of `A_D^T row_weights` placed at `offset`
    /// (`offset % D == 0`).
    pub fn eval_a_d_transpose_mle_le<W: crate::pad_commit::MatrixWeight<F>>(
        &self,
        row_weights: &[W],
        offset: usize,
        r: &[W],
    ) -> Result<W, AkitaError> {
        if row_weights.len() != (FIRST_MSG_RANK * D) {
            return Err(AkitaError::InvalidSize {
                expected: FIRST_MSG_RANK * D,
                actual: row_weights.len(),
            });
        }
        eval_ring_mat_transpose_mle_le(
            self.rings()?,
            FIRST_MSG_RANK,
            self.v_len,
            row_weights,
            offset,
            r,
        )
    }
}

pub(crate) fn first_message_matrix_elements(
    profile: SisModulusProfileId,
    v_len: usize,
) -> Result<usize, AkitaError> {
    let d = profile.field_bits() as usize;
    let key = sis_table_key_for_linf_bound(
        DEFAULT_SIS_SECURITY_POLICY,
        SisTableDigest::CURRENT,
        profile,
        SisMatrixRole::Open,
        d as u32,
        2,
    );
    if !(1..=MAX_FIRST_MSG_V_LEN).contains(&v_len)
        || !key
            .and_then(|key| min_secure_rank(key, v_len as u64))
            .is_some_and(|rank| rank <= FIRST_MSG_RANK)
    {
        return Err(AkitaError::InvalidSetup(
            "first-message matrix dimensions fail the SIS certificate".into(),
        ));
    }
    let compression = crate::pad_commit::compression_matrix_elements(profile, FIRST_MSG_RANK * d)?;
    Ok((FIRST_MSG_RANK * v_len * d).max(compression))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q64_first_message_uses_certified_open_rank() {
        use jolt_field::Prime64Offset59 as F;
        type Setup = FirstMessageCommitSetup<F, 64, 64, 32, 4>;
        let profile = SisModulusProfileId::Q64Offset59;
        let key = sis_table_key_for_linf_bound(
            DEFAULT_SIS_SECURITY_POLICY,
            SisTableDigest::CURRENT,
            profile,
            SisMatrixRole::Open,
            64,
            2,
        )
        .unwrap();
        assert_eq!(min_secure_rank(key, 2391), Some(2));
        assert!(first_message_matrix_elements(profile, MAX_FIRST_MSG_V_LEN).is_ok());
        let setup = Setup::new([37; 32], 12).unwrap();
        assert_eq!(setup.bin_v_len(), 12 * 64);
        assert_eq!(setup.a_d_ntt().rings.len(), 2 * 12);
    }
}
