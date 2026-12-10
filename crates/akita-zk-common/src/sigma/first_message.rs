use super::*;
use akita_error::checked::{pow2, range};
use akita_params::sis::{
    min_secure_rank, sis_table_key_for_linf_bound, SisMatrixRole, SisTableDigest,
    DEFAULT_SIS_SECURITY_POLICY,
};
use alloc::borrow::Cow;

use crate::sumcheck::eq_table_le;

const MAX_FIRST_MSG_V_LEN: usize = 1 << 16;

/// Binding commitment matrix `A_D'` shared by `S` strided slices of `Bin(V)`,
/// and the 2-level negative-binary Ajtai compressor for their concatenated image.
pub struct FirstMessageCommitSetup<
    F: Field + CanonicalEncoding,
    const D: usize = FIRST_MSG_RING_DIM,
    const D1: usize = 32,
    const D2: usize = 16,
    const N: usize = 6,
    const S: usize = 1,
> {
    /// Number of field elements in `V = (f, E_0, E_1, h)`.
    v_len: usize,
    expanded: Arc<AkitaExpandedSetup<F>>,
    a_d_ntt: std::sync::OnceLock<PreparedMatrix<D, N>>,
    /// 2-level binary compression chain compressing the image of `A_D` to `D2` base-field elements.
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
    /// Deterministically derive `A_D` and its 2-level binary compressor from
    /// `seed` and `v_len`.
    pub fn new(seed: [u8; 32], v_len: usize) -> Result<Self, AkitaError> {
        let required = first_message_matrix_elements(
            TwoLevelBinaryCompression::<F, D1, D2, N>::profile()?,
            v_len,
            S,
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
        first_message_matrix_elements(profile, v_len, S)?;
        expanded
            .shared_matrix()
            .ring_view::<D>(FIRST_MSG_RANK, v_len / S)?;
        let compression =
            TwoLevelBinaryCompression::from_expanded(Arc::clone(&expanded), Self::IMAGE_LEN)?;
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

    /// Number of uncompressed coefficients across all first-message slices.
    pub const IMAGE_LEN: usize = S * FIRST_MSG_RANK * D;

    /// Number of ring columns in the matrix shared by all slices.
    pub const fn slice_cols(&self) -> usize {
        self.v_len / S
    }

    fn rings(&self) -> Result<&[CyclotomicRing<F, D>], AkitaError> {
        Ok(self
            .expanded
            .shared_matrix()
            .ring_view::<D>(FIRST_MSG_RANK, self.slice_cols())?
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

    /// Compress the concatenated `t_D` to `D2` base-field elements.
    #[inline]
    #[must_use]
    pub fn compression(&self) -> &TwoLevelBinaryCompression<F, D1, D2, N> {
        &self.compression
    }

    /// Apply the sliced adjoint to the concatenated row weights, returning
    /// `D * v_len` weights in the original `Bin(V)` column order.
    pub fn eval_a_d_transpose(&self, row_weights: &[F]) -> Result<Vec<F>, AkitaError> {
        if row_weights.len() != Self::IMAGE_LEN {
            return Err(AkitaError::InvalidSize {
                expected: Self::IMAGE_LEN,
                actual: row_weights.len(),
            });
        }
        let matrix = self.a_d_ntt();
        let eval_slice = |weights: &[F]| {
            eval_ring_mat_transpose_ntt(
                &matrix.rings,
                FIRST_MSG_RANK,
                self.slice_cols(),
                &matrix.params,
                weights,
            )
        };
        if S == 1 {
            return eval_slice(row_weights);
        }
        let mut out = vec![F::zero(); self.bin_v_len()];
        for (s, weights) in row_weights.chunks_exact(FIRST_MSG_RANK * D).enumerate() {
            let image = eval_slice(weights)?;
            for (dest, src) in out
                .chunks_exact_mut(D)
                .skip(s)
                .step_by(S)
                .zip(image.chunks_exact(D))
            {
                dest.copy_from_slice(src);
            }
        }
        Ok(out)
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
            || offset.checked_add(self.bin_v_len()).is_none()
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
    pub fn eval_a_d_transpose_mle_le<W: crate::pad_commit::MatrixWeight<F>>(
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
    v_len: usize,
    slices: usize,
) -> Result<usize, AkitaError> {
    if !slices.is_power_of_two() || !v_len.is_multiple_of(slices) {
        return Err(AkitaError::InvalidSetup(
            "first-message slice count must be a power of two dividing v_len".into(),
        ));
    }
    let slice_cols = v_len / slices;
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
        assert!(first_message_matrix_elements(profile, MAX_FIRST_MSG_V_LEN, 1).is_ok());
        let setup = Setup::new([37; 32], 12).unwrap();
        assert_eq!(setup.bin_v_len(), 12 * 64);
        assert_eq!(setup.a_d_ntt().rings.len(), 2 * 12);
    }

    #[test]
    fn q128_first_message_checks_slice_geometry_and_compression_width() {
        use jolt_field::Prime128Offset6A23801F as F;
        type Setup = FirstMessageCommitSetup<F, 128, 32, 16, 6, 8>;
        let profile = SisModulusProfileId::Q128Offset6A23801F;
        for (v_len, slices) in [(64, 0), (64, 3), (63, 8), (0, 8)] {
            assert!(first_message_matrix_elements(profile, v_len, slices).is_err());
        }
        let v_len = 8192;
        let setup = Setup::new([39; 32], v_len).unwrap();
        assert_eq!(setup.rings().unwrap().len(), FIRST_MSG_RANK * (v_len / 8));
        assert_eq!(setup.compression().xi1_len(), Setup::IMAGE_LEN * 128);
        assert_eq!(
            first_message_matrix_elements(profile, v_len, 8).unwrap(),
            FIRST_MSG_RANK * (v_len / 8) * 128,
        );
        assert!(Setup::from_expanded(Arc::clone(setup.expanded()), v_len - 1).is_err());
    }
}
