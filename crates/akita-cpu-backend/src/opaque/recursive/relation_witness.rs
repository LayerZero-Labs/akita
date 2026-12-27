use akita_error::AkitaError;

use crate::sources::witness_coeffs::{CoeffKernel, CoeffView, WitnessCoeffs};

/// Produce the compact eval table of `w` for the fused prover, in a store of
/// the same kind as `w`.
///
/// The compact witness stays in the raw `build_w_coeffs` order:
/// `w[x * y_len + y]`, with x outer and y inner. Only exact live columns are
/// returned; the Boolean-domain suffix is represented implicitly by the
/// Stage 1 and Stage 2 prefix kernels.
///
/// # Errors
///
/// Returns an error if the witness length is not divisible by the ring
/// dimension.
pub(crate) fn build_w_evals_compact(
    w: &WitnessCoeffs,
    d: usize,
    extension_degree: usize,
    opening_source_len: usize,
) -> Result<(WitnessCoeffs, usize, usize), AkitaError> {
    if d == 0 || !w.len().is_multiple_of(d) {
        return Err(AkitaError::InvalidSize {
            expected: d,
            actual: w.len(),
        });
    }
    let live_physical_cols = w.len() / d;
    if live_physical_cols > opening_source_len {
        return Err(AkitaError::InvalidSize {
            expected: opening_source_len,
            actual: live_physical_cols,
        });
    }
    let opening_x_cols = akita_params::opening_domain_len(opening_source_len)?;
    let col_bits = opening_x_cols.trailing_zeros() as usize;
    if extension_degree == 1 {
        let ring_bits = d.trailing_zeros() as usize;
        return Ok((w.clone(), col_bits, ring_bits));
    }
    let packed_len = d / extension_degree;
    if packed_len == 0 || !packed_len.is_power_of_two() {
        return Err(AkitaError::InvalidInput(
            "packed recursive witness has invalid slot count".to_string(),
        ));
    }
    let compact = w.dispatch(CompactRelationWitness {
        d,
        half: d / (2 * extension_degree),
        packed_len,
        live_physical_cols,
        opening_source_len,
    })?;
    Ok((compact, col_bits, packed_len.trailing_zeros() as usize))
}

/// The `packed_len` slots of every live physical column of `d` coefficients,
/// its first `half` coefficients and the `packed_len - half` from `d / 2`,
/// placed at the column's opening-source index.
struct CompactRelationWitness {
    d: usize,
    half: usize,
    packed_len: usize,
    live_physical_cols: usize,
    opening_source_len: usize,
}

impl CoeffKernel for CompactRelationWitness {
    type Output = Result<WitnessCoeffs, AkitaError>;

    fn run<S: CoeffView>(self, view: S) -> Self::Output {
        let Self {
            d,
            half,
            packed_len,
            live_physical_cols,
            opening_source_len,
        } = self;
        let mut compact = vec![S::Coeff::default(); live_physical_cols * packed_len];
        let mut ring = vec![S::Coeff::default(); d];
        for physical_index in 0..live_physical_cols {
            view.read_range(physical_index * d, &mut ring)?;
            let opening_index =
                akita_params::checked_opening_source_index(opening_source_len, physical_index)?;
            let dst = &mut compact[opening_index * packed_len..(opening_index + 1) * packed_len];
            dst[..half].copy_from_slice(&ring[..half]);
            for (slot, low) in (half..packed_len).enumerate() {
                dst[half + slot] = ring[d / 2 + low - half];
            }
        }
        Ok(S::store(compact))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sources::packed_digits::PackedSignedDigits;

    #[test]
    fn compact_witness_keeps_exact_live_prefix() {
        let witness = (0..(5 * 8)).map(|value| value as i8).collect::<Vec<_>>();
        let (compact, col_bits, ring_bits) = build_w_evals_compact(
            &WitnessCoeffs::Packed(PackedSignedDigits::from_i8_digits_auto(witness.clone())),
            8,
            1,
            7,
        )
        .expect("valid compact witness");

        assert_eq!(compact.packed().unwrap().decode(), witness);
        assert_eq!(col_bits, 3);
        assert_eq!(ring_bits, 3);
    }

    #[test]
    fn packed_compact_witness_keeps_exact_live_prefix() {
        let witness = (0..(5 * 8)).map(|value| value as i8).collect::<Vec<_>>();
        let (compact, col_bits, ring_bits) = build_w_evals_compact(
            &WitnessCoeffs::Packed(PackedSignedDigits::from_i8_digits_auto(witness)),
            8,
            2,
            7,
        )
        .expect("valid packed witness");

        assert_eq!(compact.len(), 5 * 4);
        assert_eq!(col_bits, 3);
        assert_eq!(ring_bits, 2);
    }
}
