use super::*;

/// Signed-coordinate operations for the prepared pad matrix.
pub trait ProverPad<F: Field, E = F> {
    fn apply_a_p_i8(&self, witness: &[i8]) -> Result<Vec<F>, AkitaError>;
    fn apply_a_p_i32(&self, witness: &[i32]) -> Result<Vec<F>, AkitaError>;
    fn apply_l_i8(&self, blinding: &[i8]) -> Result<[E; CHALLENGE_RING_DIM], AkitaError>;
    fn apply_l_i32(&self, blinding: &[i32]) -> Result<[E; CHALLENGE_RING_DIM], AkitaError>;
}
macro_rules! dispatch_pad_matrix {
    ($matrix:expr, $apply:ident, $coords:expr) => {
        match $matrix {
            PadMatrixImpl::D128(matrix) => $apply(matrix, $coords),
            PadMatrixImpl::D256(matrix) => $apply(matrix, $coords),
            PadMatrixImpl::D512(matrix) => $apply(matrix, $coords),
        }
    };
}
impl<
        F: Field + CanonicalEncoding,
        E: jolt_field::ExtField<F>,
        const D1: usize,
        const D2: usize,
        const N: usize,
    > ProverPad<F, E> for PadCommitmentSetup<F, E, D1, D2, N>
{
    fn apply_a_p_i8(&self, witness: &[i8]) -> Result<Vec<F>, AkitaError> {
        dispatch_pad_matrix!(self.matrix(), apply_a_p, witness)
    }

    fn apply_a_p_i32(&self, witness: &[i32]) -> Result<Vec<F>, AkitaError> {
        dispatch_pad_matrix!(self.matrix(), apply_a_p, witness)
    }

    fn apply_l_i8(&self, blinding: &[i8]) -> Result<[E; CHALLENGE_RING_DIM], AkitaError> {
        dispatch_pad_matrix!(self.matrix(), apply_l, blinding)
    }

    fn apply_l_i32(&self, blinding: &[i32]) -> Result<[E; CHALLENGE_RING_DIM], AkitaError> {
        dispatch_pad_matrix!(self.matrix(), apply_l, blinding)
    }
}
fn apply_a_p<
    F: Field + CanonicalEncoding,
    T: ntt::CrtNttCoordinates,
    const D: usize,
    const N: usize,
>(
    matrix: &PadMatrixFixed<F, D, N>,
    witness: &[T],
) -> Result<Vec<F>, AkitaError> {
    let ntt = matrix.a_p_ntt()?;
    apply_ring_matrix(
        &ntt.rings[..matrix.rank_p * matrix.total_cols],
        matrix.rank_p,
        matrix.total_cols,
        &ntt.params,
        witness,
    )
}
fn apply_l<
    F: Field + CanonicalEncoding,
    E: jolt_field::ExtField<F>,
    T: ntt::CrtNttCoordinates,
    const D: usize,
    const N: usize,
>(
    matrix: &PadMatrixFixed<F, D, N>,
    blinding: &[T],
) -> Result<[E; CHALLENGE_RING_DIM], AkitaError> {
    if matrix.extra_rows != E::DEGREE {
        return Err(AkitaError::InvalidSetup(
            "blinding row count differs from extension degree".into(),
        ));
    }
    let ntt = matrix.a_extra_ntt()?;
    let full = crate::secret::SecretFields::new(apply_ring_matrix(
        &ntt.rings,
        matrix.extra_rows,
        matrix.blinding_cols,
        &ntt.params,
        blinding,
    )?);
    let stride = D / CHALLENGE_RING_DIM;
    Ok(core::array::from_fn(|i| {
        E::from_base_fn(|k| full[k * D + i * stride])
    }))
}
