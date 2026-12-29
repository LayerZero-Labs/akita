use super::prepared::validate_digit_row_request;
use super::CpuBackend;
use crate::kernels::linear::mat_vec_mul_ntt_digits_i8;
use crate::opaque::DigitRowsComputeBackend;
use akita_algebra::CyclotomicRing;
use akita_error::AkitaError;
use akita_params::balanced_signed_digit_abs_bound;
use akita_types::{NttCacheKey, NttTransformDomain};
use jolt_field::{CanonicalEncoding, Field};

impl<F, E> DigitRowsComputeBackend<F> for CpuBackend<F, E>
where
    F: Field + CanonicalEncoding,
{
    fn digit_rows<const D: usize>(
        &self,
        prepared: &Self::PreparedSetup,
        row_len: usize,
        digit_vectors: &[&[[i8; D]]],
        digit_bound: u64,
    ) -> Result<Vec<Vec<CyclotomicRing<F, D>>>, AkitaError> {
        let row_width = digit_vectors
            .first()
            .ok_or_else(|| AkitaError::InvalidInput("digit row batch must be nonempty".into()))?
            .len();
        if digit_vectors.iter().any(|digits| digits.len() != row_width) {
            return Err(AkitaError::InvalidInput(
                "digit row batch inputs must have equal widths".into(),
            ));
        }
        validate_digit_row_request(
            row_len,
            row_width,
            prepared.expanded.shared_matrix.num_field_elements() / D,
        )?;
        prepared.with_shared_ntt::<D, _>(
            NttCacheKey::from_matrix_shape(D, row_len, row_width, NttTransformDomain::Negacyclic)?,
            |ntt| mat_vec_mul_ntt_digits_i8(ntt, row_len, row_width, digit_vectors, digit_bound),
        )
    }

    fn digit_rows_i16<const D: usize>(
        &self,
        prepared: &Self::PreparedSetup,
        row_len: usize,
        digits: &[[i16; D]],
        log_basis: u32,
    ) -> Result<Vec<CyclotomicRing<F, D>>, AkitaError> {
        let width = digits.len();
        validate_digit_row_request(
            row_len,
            width,
            prepared.expanded.shared_matrix.num_field_elements() / D,
        )?;
        let rhs_abs_bound = balanced_signed_digit_abs_bound(log_basis)
            .ok_or_else(|| AkitaError::InvalidSetup("invalid signed digit basis".into()))?;
        prepared.with_shared_ntt::<D, _>(
            NttCacheKey::from_matrix_shape(
                D,
                row_len,
                width,
                NttTransformDomain::ExactNegacyclicI16 {
                    width,
                    rhs_abs_bound,
                },
            )?,
            |ntt| ntt.mat_vec_i16::<F>(log_basis, row_len, digits),
        )
    }
}
