use super::*;
use akita_params::sis::{
    min_secure_rank, sis_table_key_for_linf_bound, SisMatrixRole, SisModulusProfileId,
    SisTableDigest, DEFAULT_SIS_SECURITY_POLICY,
};

const MAX_FIRST_MSG_V_LEN: usize = 1 << 16;

/// Binding commitment matrix `A_D` (`2 × w_D` over `R_128`) and its 2-level
/// negative-binary Ajtai compressor for `V = (f, E_0, E_1, h)`.
pub struct FirstMessageCommitSetup<F: Field + CanonicalEncoding> {
    /// Number of field elements in `V = (f, E_0, E_1, h)`.
    v_len: usize,
    expanded: Arc<AkitaExpandedSetup<F>>,
    #[cfg(feature = "prover")]
    a_d_ntt: std::sync::OnceLock<PreparedMatrix<FIRST_MSG_RING_DIM>>,
    /// 2-level binary compression chain compressing `t_D ∈ F^{256}` to 16 field elements.
    pub(crate) compression: TwoLevelBinaryCompression<F>,
}

impl<F: Field + CanonicalEncoding> FirstMessageCommitSetup<F> {
    /// Deterministically derive `A_D` and its 2-level binary compressor from
    /// `seed` and `v_len`.
    pub fn new(seed: [u8; 32], v_len: usize) -> Result<Self, AkitaError> {
        let required = first_message_matrix_elements(v_len)?;
        let expanded =
            AkitaExpandedSetup::derive_stream(AkitaSetupSeed::shake256_paged_v1(seed), required)?;
        Self::from_expanded(Arc::new(expanded), v_len)
    }

    /// Borrow the first-message commitment and compression matrices from the regular setup.
    pub fn from_expanded(
        expanded: Arc<AkitaExpandedSetup<F>>,
        v_len: usize,
    ) -> Result<Self, AkitaError> {
        if (-F::one()).to_u128_checked() != Some(akita_projection::Q128_MODULUS - 1) {
            return Err(AkitaError::InvalidSetup(
                "unsupported first-message field modulus".into(),
            ));
        }
        first_message_matrix_elements(v_len)?;
        expanded
            .shared_matrix()
            .ring_view::<FIRST_MSG_RING_DIM>(FIRST_MSG_RANK, v_len)?;
        // A_D acts on Bin(V). The compression equations act on their own
        // digit segments, linked to the output of A_D through G_1.
        let compression =
            TwoLevelBinaryCompression::from_expanded(Arc::clone(&expanded), FIRST_MSG_IMAGE_LEN)?;
        Ok(Self {
            v_len,
            expanded,
            #[cfg(feature = "prover")]
            a_d_ntt: std::sync::OnceLock::new(),
            compression,
        })
    }

    pub(crate) fn expanded(&self) -> &Arc<AkitaExpandedSetup<F>> {
        &self.expanded
    }

    fn rings(&self) -> Result<&[CyclotomicRing<F, FIRST_MSG_RING_DIM>], AkitaError> {
        Ok(self
            .expanded
            .shared_matrix()
            .ring_view::<FIRST_MSG_RING_DIM>(FIRST_MSG_RANK, self.v_len)?
            .as_slice())
    }

    #[cfg(feature = "prover")]
    fn a_d_ntt(&self) -> &PreparedMatrix<FIRST_MSG_RING_DIM> {
        self.a_d_ntt.get_or_init(|| {
            PreparedMatrix::new(self.rings().expect("validated first-message view"))
        })
    }

    /// Prepare the first-message and compression matrices for the prover.
    #[cfg(feature = "prover")]
    pub fn prepare_prover(&self) {
        self.a_d_ntt();
        self.compression.prepare_prover();
    }

    /// Number of field elements in `V`.
    #[inline]
    #[must_use]
    pub const fn v_len(&self) -> usize {
        self.v_len
    }

    /// Length of `Bin(V)` in `{-1, 0}` digits (`128 * v_len`).
    #[inline]
    #[must_use]
    pub const fn bin_v_len(&self) -> usize {
        self.v_len * FIRST_MSG_RING_DIM
    }

    /// Underlying 2-level binary compressor for `t_D` (`256` field elements -> `16`).
    #[inline]
    #[must_use]
    pub fn compression(&self) -> &TwoLevelBinaryCompression<F> {
        &self.compression
    }

    /// Compute `t_D = A_D * bin_v` (length `256`) on `bin_v ∈ {-1, 0}^{128 * v_len}`.
    #[cfg(feature = "prover")]
    pub fn apply_a_d_i8(&self, bin_v: &[i8]) -> Result<Vec<F>, AkitaError> {
        crate::pad_commit::apply_ring_matrix(
            &self.a_d_ntt().rings,
            FIRST_MSG_RANK,
            self.v_len,
            &self.a_d_ntt().params,
            bin_v,
        )
    }

    /// Apply `A_D^T` to `row_weights` (length `256`), returning length `128 * v_len` weights.
    pub fn eval_a_d_transpose(&self, row_weights: &[F]) -> Result<Vec<F>, AkitaError> {
        if row_weights.len() != FIRST_MSG_IMAGE_LEN {
            return Err(AkitaError::InvalidSize {
                expected: FIRST_MSG_IMAGE_LEN,
                actual: row_weights.len(),
            });
        }
        #[cfg(feature = "prover")]
        {
            eval_ring_mat_transpose_ntt(
                &self.a_d_ntt().rings,
                FIRST_MSG_RANK,
                self.v_len,
                &self.a_d_ntt().params,
                row_weights,
            )
        }
        #[cfg(not(feature = "prover"))]
        {
            Ok(eval_ring_mat_transpose(
                self.rings()?,
                self.v_len,
                row_weights,
            ))
        }
    }

    /// Succinct verifier MLE evaluation of `A_D^T row_weights` placed at `offset`
    /// (`offset % 128 == 0`).
    pub(crate) fn eval_a_d_transpose_mle_le(
        &self,
        row_weights: &[F],
        offset: usize,
        r: &[F],
    ) -> Result<F, AkitaError> {
        if row_weights.len() != FIRST_MSG_IMAGE_LEN {
            return Err(AkitaError::InvalidSize {
                expected: FIRST_MSG_IMAGE_LEN,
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

pub(crate) fn first_message_matrix_elements(v_len: usize) -> Result<usize, AkitaError> {
    let profile = SisModulusProfileId::Q128Offset6A23801F;
    let key = sis_table_key_for_linf_bound(
        DEFAULT_SIS_SECURITY_POLICY,
        SisTableDigest::CURRENT,
        profile,
        SisMatrixRole::Open,
        FIRST_MSG_RING_DIM as u32,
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
    let compression = crate::pad_commit::compression_matrix_elements(FIRST_MSG_IMAGE_LEN)?;
    Ok((FIRST_MSG_RANK * v_len * FIRST_MSG_RING_DIM).max(compression))
}
