use super::*;

macro_rules! dispatch_pad_matrix {
    ($matrix:expr, $apply:ident, $coords:expr) => {
        match $matrix {
            PadMatrixImpl::D128(matrix) => $apply(matrix, $coords),
            PadMatrixImpl::D256(matrix) => $apply(matrix, $coords),
            PadMatrixImpl::D512(matrix) => $apply(matrix, $coords),
        }
    };
}

/// `A_p` times signed pad-witness coordinates: `i8` digits for the
/// commitment, `i32` for Sigma masks and responses.
pub fn apply_a_p<
    F: Field + CanonicalEncoding,
    E: jolt_field::ExtField<F>,
    T: CrtNttCoordinates,
    const D1: usize,
    const D2: usize,
    const N: usize,
>(
    setup: &PadCommitmentSetup<F, E, D1, D2, N>,
    witness: &[T],
) -> Result<Vec<F>, AkitaError> {
    dispatch_pad_matrix!(setup.matrix(), apply_a_p_fixed, witness)
}

/// The cross term `L r = stride_0(A_{p,extra} r)` of signed blinding
/// coordinates, as `CHALLENGE_RING_DIM` extension-field values.
pub fn apply_l<
    F: Field + CanonicalEncoding,
    E: jolt_field::ExtField<F>,
    T: CrtNttCoordinates,
    const D1: usize,
    const D2: usize,
    const N: usize,
>(
    setup: &PadCommitmentSetup<F, E, D1, D2, N>,
    blinding: &[T],
) -> Result<[E; CHALLENGE_RING_DIM], AkitaError> {
    dispatch_pad_matrix!(setup.matrix(), apply_l_fixed, blinding)
}

fn apply_a_p_fixed<
    F: Field + CanonicalEncoding,
    T: CrtNttCoordinates,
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

fn apply_l_fixed<
    F: Field + CanonicalEncoding,
    E: jolt_field::ExtField<F>,
    T: CrtNttCoordinates,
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
