use super::*;
use akita_error::checked::{pow2, range};
use akita_params::sis::{
    min_secure_rank, sis_table_key_for_linf_bound, SisMatrixRole, SisTableDigest,
    DEFAULT_SIS_SECURITY_POLICY,
};
use alloc::borrow::Cow;

use crate::sumcheck::eq_table_le;

const MAX_FIRST_MSG_V_LEN: usize = 1 << 16;

/// Binding commitment matrix `A_fm'` shared by `S` strided slices of `Bin(first_msg)`,
/// and the 2-level negative-binary Ajtai compressor for their concatenated image.
pub struct FirstMessageCommitSetup<
    F: Field + CanonicalEncoding,
    const D: usize = { <crate::Q128Profile as crate::AkitaZkProfile>::FIRST_MSG_RING_DIM },
    const D1: usize = 32,
    const D2: usize = 16,
    const N: usize = 6,
    const S: usize = 1,
> {
    /// Number of field elements in `first_msg = (f, e0, e1, e2)`.
    first_msg_len: usize,
    expanded: Arc<AkitaExpandedSetup<F>>,
    a_fm_ntt: std::sync::OnceLock<PreparedMatrix<D, N>>,
    /// 2-level binary compression chain compressing the image of `A_fm` to `D2` base-field elements.
    pub(crate) compression: TwoLevelBinaryCompression<F, D1, D2, N>,
}

/// Factors of the first-message adjoint evaluated at a little-endian MLE point.
pub struct FirstMessageAdjoint<'a, W: Field> {
    pub row_weights: Cow<'a, [W]>,
    pub low_point: &'a [W],
    pub high_point: &'a [W],
    pub columns: Range<usize>,
}

impl<
        F: Field + CanonicalEncoding,
        const D: usize,
        const D1: usize,
        const D2: usize,
        const N: usize,
        const S: usize,
    > FirstMessageCommitSetup<F, D, D1, D2, N, S>
{
    /// Deterministically derive `A_fm` and its 2-level binary compressor from
    /// `seed` and `first_msg_len`.
    pub fn new(seed: [u8; 32], first_msg_len: usize) -> Result<Self, AkitaError> {
        let required = first_message_matrix_elements(
            TwoLevelBinaryCompression::<F, D1, D2, N>::profile()?,
            first_msg_len,
            S,
        )?;
        let expanded =
            AkitaExpandedSetup::derive_stream(AkitaSetupSeed::shake256_paged_v1(seed), required)?;
        Self::from_expanded(Arc::new(expanded), first_msg_len)
    }

    /// Borrow the first-message commitment and compression matrices from the regular setup.
    pub fn from_expanded(
        expanded: Arc<AkitaExpandedSetup<F>>,
        first_msg_len: usize,
    ) -> Result<Self, AkitaError> {
        let profile = TwoLevelBinaryCompression::<F, D1, D2, N>::profile()?;
        if D != profile.field_bits() as usize {
            return Err(AkitaError::InvalidSetup(
                "incorrect first-message ring dimension".into(),
            ));
        }
        first_message_matrix_elements(profile, first_msg_len, S)?;
        expanded
            .shared_matrix()
            .ring_view::<D>(FIRST_MSG_RANK, first_msg_len / S)?;
        let compression =
            TwoLevelBinaryCompression::from_expanded(Arc::clone(&expanded), Self::IMAGE_LEN)?;
        Ok(Self {
            first_msg_len,
            expanded,
            a_fm_ntt: std::sync::OnceLock::new(),
            compression,
        })
    }

    pub fn expanded(&self) -> &Arc<AkitaExpandedSetup<F>> {
        &self.expanded
    }

    /// Number of uncompressed coefficients across all first-message slices.
    pub const IMAGE_LEN: usize = S * FIRST_MSG_RANK * D;

    /// Number of ring columns in the matrix shared by all slices.
    pub const fn slice_cols(&self) -> usize {
        self.first_msg_len / S
    }

    fn rings(&self) -> Result<&[CyclotomicRing<F, D>], AkitaError> {
        Ok(self
            .expanded
            .shared_matrix()
            .ring_view::<D>(FIRST_MSG_RANK, self.slice_cols())?
            .as_slice())
    }

    pub fn a_fm_ntt(&self) -> &PreparedMatrix<D, N> {
        self.a_fm_ntt.get_or_init(|| {
            PreparedMatrix::new(
                self.rings().expect("validated first-message view"),
                self.compression.primes,
            )
        })
    }

    /// Number of field elements in `first_msg`.
    #[inline]
    #[must_use]
    pub const fn first_msg_len(&self) -> usize {
        self.first_msg_len
    }

    /// Length of `Bin(first_msg)` in `{-1, 0}` digits (`D * first_msg_len`).
    #[inline]
    #[must_use]
    pub const fn bin_first_msg_len(&self) -> usize {
        self.first_msg_len * D
    }

    /// Compress the concatenated `t_fm` to `D2` base-field elements.
    #[inline]
    #[must_use]
    pub fn compression(&self) -> &TwoLevelBinaryCompression<F, D1, D2, N> {
        &self.compression
    }

    /// Apply the sliced adjoint to the concatenated row weights, returning
    /// `D * first_msg_len` weights in the original `Bin(first_msg)` column order.
    pub fn eval_a_fm_transpose(&self, row_weights: &[F]) -> Result<Vec<F>, AkitaError> {
        if row_weights.len() != Self::IMAGE_LEN {
            return Err(AkitaError::InvalidSize {
                expected: Self::IMAGE_LEN,
                actual: row_weights.len(),
            });
        }
        let len = akita_error::checked::product([D, self.first_msg_len()]).ok_or_else(|| {
            AkitaError::InvalidSetup("first-message adjoint size overflow".into())
        })?;
        let mut out = vec![F::zero(); len];
        let matrix = self.a_fm_ntt();
        matrix.add_transpose_with(
            0..matrix.rings.len(),
            self.slice_cols(),
            S,
            1,
            row_weights,
            &mut out,
            |&value, _| value,
            |planes, column| planes[0][column],
        )?;
        Ok(out)
    }

    /// Add the sliced adjoint to the original `Bin(first_msg)` column order.
    pub fn eval_a_fm_transpose_into<E: jolt_field::ExtField<F>>(
        &self,
        row_weights: &[E],
        out: &mut [E],
    ) -> Result<(), AkitaError> {
        let matrix = self.a_fm_ntt();
        matrix.add_transpose::<F, E>(
            0..matrix.rings.len(),
            self.slice_cols(),
            S,
            row_weights,
            out,
        )
    }

    /// Fold slice weights using the bits immediately above the ring coefficient
    /// bits. With an aligned offset, those bits select the slice at every column.
    #[doc(hidden)]
    pub fn adjoint_factors<'a, W: Field>(
        &self,
        row_weights: &'a [W],
        offset: usize,
        point: &'a [W],
    ) -> Result<FirstMessageAdjoint<'a, W>, AkitaError> {
        if row_weights.len() != Self::IMAGE_LEN {
            return Err(AkitaError::InvalidSize {
                expected: Self::IMAGE_LEN,
                actual: row_weights.len(),
            });
        }
        let invalid_geometry =
            || AkitaError::InvalidInput("invalid first-message adjoint geometry".into());
        let log_d = D.trailing_zeros() as usize;
        let log_s = S.trailing_zeros() as usize;
        if !offset.is_multiple_of(D * S)
            || point.len() < log_d + log_s
            || offset.checked_add(self.bin_first_msg_len()).is_none()
        {
            return Err(invalid_geometry());
        }
        let (low_point, tail) = point.split_at(log_d);
        let (slice_point, high_point) = tail.split_at(log_s);
        let columns = range(offset / (D * S), self.slice_cols()).ok_or_else(invalid_geometry)?;
        if columns.end > pow2(high_point.len()).ok_or_else(invalid_geometry)? {
            return Err(invalid_geometry());
        }
        let row_weights = if S == 1 {
            Cow::Borrowed(row_weights)
        } else {
            let mut combined = vec![W::zero(); FIRST_MSG_RANK * D];
            for (scale, weights) in eq_table_le(slice_point)
                .into_iter()
                .zip(row_weights.chunks_exact(FIRST_MSG_RANK * D))
            {
                for (dest, &weight) in combined.iter_mut().zip(weights) {
                    *dest = scale.mul_add(weight, *dest);
                }
            }
            Cow::Owned(combined)
        };
        Ok(FirstMessageAdjoint {
            row_weights,
            low_point,
            high_point,
            columns,
        })
    }

    /// Succinct verifier MLE of the sliced adjoint placed at an offset aligned to `S * D`.
    pub fn eval_a_fm_transpose_mle_le<W: crate::pad_commit::MatrixWeight<F>>(
        &self,
        row_weights: &[W],
        offset: usize,
        r: &[W],
    ) -> Result<W, AkitaError> {
        let factors = self.adjoint_factors(row_weights, offset, r)?;
        let reduced_point;
        let point = if S == 1 {
            r
        } else {
            reduced_point = [factors.low_point, factors.high_point].concat();
            &reduced_point
        };
        eval_ring_mat_transpose_mle_le(
            self.rings()?,
            FIRST_MSG_RANK,
            self.slice_cols(),
            &factors.row_weights,
            offset / S,
            point,
        )
    }
}

pub(crate) fn first_message_matrix_elements(
    profile: SisModulusProfileId,
    first_msg_len: usize,
    slices: usize,
) -> Result<usize, AkitaError> {
    if !slices.is_power_of_two() || !first_msg_len.is_multiple_of(slices) {
        return Err(AkitaError::InvalidSetup(
            "first-message slice count must be a power of two dividing first_msg_len".into(),
        ));
    }
    let slice_cols = first_msg_len / slices;
    let d = profile.field_bits() as usize;
    let key = sis_table_key_for_linf_bound(
        DEFAULT_SIS_SECURITY_POLICY,
        SisTableDigest::CURRENT,
        profile,
        SisMatrixRole::Open,
        d as u32,
        2,
    );
    if !(1..=MAX_FIRST_MSG_V_LEN).contains(&first_msg_len)
        || !key
            .and_then(|key| min_secure_rank(key, slice_cols as u64))
            .is_some_and(|rank| rank <= FIRST_MSG_RANK)
    {
        return Err(AkitaError::InvalidSetup(
            "first-message matrix dimensions fail the SIS certificate".into(),
        ));
    }
    let compression =
        crate::pad_commit::compression_matrix_elements(profile, slices * FIRST_MSG_RANK * d)?;
    Ok((FIRST_MSG_RANK * slice_cols * d).max(compression))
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
        let aerie_slice_cols = 15_616 / 8;
        assert!(min_secure_rank(key, aerie_slice_cols).is_some_and(|rank| rank <= FIRST_MSG_RANK));
        assert!(first_message_matrix_elements(profile, 15_616, 8).is_ok());
        assert!(first_message_matrix_elements(profile, MAX_FIRST_MSG_V_LEN, 1).is_ok());
        let setup = Setup::new([37; 32], 12).unwrap();
        assert_eq!(setup.bin_first_msg_len(), 12 * 64);
        assert_eq!(setup.a_fm_ntt().rings.len(), 2 * 12);
    }

    #[test]
    fn q64_aerie_sliced_first_message_fits_auxiliary_domain() {
        use crate::{AkitaZkProfile, Q64Ext2Profile};
        use jolt_field::Prime64Offset59 as F;
        type Setup =
            FirstMessageCommitSetup<F, 64, 64, 32, 4, { Q64Ext2Profile::FIRST_MSG_SLICES }>;

        // The Aerie shape's pad and residual compression witnesses total 196,608 digits.
        let pad_and_residual_len = 196_608;
        let setup = Setup::new([38; 32], 15_616).unwrap();
        assert_eq!(setup.slice_cols(), 1_952);
        let theta_len =
            QUOTIENT_THETA_LEN * Q64Ext2Profile::EXT_DEGREE * Q64Ext2Profile::FIRST_MSG_RING_DIM;
        let aux_len = setup.bin_first_msg_len()
            + theta_len
            + pad_and_residual_len
            + setup.compression().xi1_len()
            + setup.compression().xi2_len();
        assert_eq!(aux_len, 1_273_728);
        assert!(aux_len > 1 << 20);
        assert!(aux_len < 1 << 21);
    }

    #[test]
    fn q128_first_message_checks_slice_geometry_and_compression_width() {
        use jolt_field::Prime128Offset6A23801F as F;
        type Setup = FirstMessageCommitSetup<F, 128, 32, 16, 6, 8>;
        let profile = SisModulusProfileId::Q128Offset6A23801F;
        for (first_msg_len, slices) in [(64, 0), (64, 3), (63, 8), (0, 8)] {
            assert!(first_message_matrix_elements(profile, first_msg_len, slices).is_err());
        }
        let first_msg_len = 8192;
        let setup = Setup::new([39; 32], first_msg_len).unwrap();
        assert_eq!(
            setup.rings().unwrap().len(),
            FIRST_MSG_RANK * (first_msg_len / 8)
        );
        assert_eq!(setup.compression().xi1_len(), Setup::IMAGE_LEN * 128);
        assert_eq!(
            first_message_matrix_elements(profile, first_msg_len, 8).unwrap(),
            FIRST_MSG_RANK * (first_msg_len / 8) * 128,
        );
        assert!(Setup::from_expanded(Arc::clone(setup.expanded()), first_msg_len - 1).is_err());
    }
}
