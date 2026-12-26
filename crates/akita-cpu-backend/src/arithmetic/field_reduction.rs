use crate::opaque::RecursiveWitnessFlat;
use crate::sources::packed_digits::PackedSignedDigits;
use akita_error::{checked, AkitaError};
use akita_types::pack_tensor_base_lift_i8_digits;
use jolt_field::{ExtField, Field};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Avoid Rayon scheduling for the short witnesses of the deep fold levels,
/// where one serial pass is cheaper.
#[cfg(feature = "parallel")]
const PARALLEL_TENSOR_PACK_THRESHOLD: usize = 1 << 16;
/// Output rings packed by one parallel task of [`tensor_pack_digits`].
#[cfg(feature = "parallel")]
const TENSOR_PACK_RINGS_PER_TASK: usize = 64;

fn tensor_extension_split<F, E>(context: &'static str) -> Result<(usize, usize), AkitaError>
where
    F: Field,
    E: ExtField<F>,
{
    let split_bits = E::DEGREE.trailing_zeros() as usize;
    let width = checked::pow2(split_bits)
        .ok_or_else(|| AkitaError::InvalidInput("tensor extension width overflow".to_string()))?;
    if width != E::DEGREE || !E::DEGREE.is_power_of_two() {
        return Err(AkitaError::InvalidInput(format!(
            "tensor extension {context} requires power-of-two extension degree"
        )));
    }
    Ok((split_bits, width))
}

/// Pack a logical recursive digit witness into the canonical tensor extension
/// ring-subfield layout.
pub(crate) fn tensor_pack_recursive_witness<F, E, const D: usize>(
    logical_w: &RecursiveWitnessFlat,
) -> Result<RecursiveWitnessFlat, AkitaError>
where
    F: Field,
    E: ExtField<F>,
{
    let (_split_bits, width) = tensor_extension_split::<F, E>("packing")?;
    let digits = logical_w.coeffs().packed()?;
    let packed = if D == 64
        && E::DEGREE == 2
        && width == 2
        && digits.len().is_multiple_of(2)
        && digits.bounds().fits_balanced_log_basis(7)
    {
        digits.map_blocks_with_one_extra_bit(quadratic_64_ring)?
    } else {
        PackedSignedDigits::from_i8_digits_auto(tensor_pack_digits::<D>(
            logical_w,
            E::DEGREE,
            width,
        )?)
    };
    RecursiveWitnessFlat::from_tensor_packed_digits(packed, logical_w.live_coeff_len())?
        .align_for_commitment_ring_dim(D)
}

/// [`pack_tensor_base_lift_i8_digits`] over the digits of `logical_w`, by
/// independent runs of whole output rings when the table is long.
///
/// At full width one output ring reads exactly `D` consecutive digits and no
/// other ring reads them, so packing a run of whole rings by itself gives the
/// same coefficients as packing the whole table. Only the last run may end in
/// a partial ring, which is zero-filled exactly as in the single pass.
fn tensor_pack_digits<const D: usize>(
    logical_w: &RecursiveWitnessFlat,
    extension_degree: usize,
    width: usize,
) -> Result<Vec<i8>, AkitaError> {
    #[cfg(feature = "parallel")]
    {
        let digits = logical_w.coeffs().packed()?.view();
        let len = digits.len();
        let task_digits = D.saturating_mul(TENSOR_PACK_RINGS_PER_TASK);
        if extension_degree > 1
            && width == extension_degree
            && D != 0
            && D.is_multiple_of(2 * extension_degree)
            && len.is_multiple_of(width)
            && len >= PARALLEL_TENSOR_PACK_THRESHOLD
            && len > task_digits
        {
            let output_len = checked::product([len.div_ceil(D), D]).ok_or_else(|| {
                AkitaError::InvalidInput("tensor packed witness length overflow".to_string())
            })?;
            let mut packed = vec![0i8; output_len];
            packed
                .par_chunks_mut(task_digits)
                .enumerate()
                .try_for_each(|(task, output)| -> Result<(), AkitaError> {
                    let start = task * task_digits;
                    let end = (start + task_digits).min(len);
                    let run = pack_tensor_base_lift_i8_digits::<D>(
                        digits.slice(start..end)?.iter(),
                        extension_degree,
                        width,
                    )?;
                    if run.len() != output.len() {
                        return Err(AkitaError::Internal(
                            "tensor pack run differs from its output rings".into(),
                        ));
                    }
                    output.copy_from_slice(&run);
                    Ok(())
                })?;
            return Ok(packed);
        }
    }
    pack_tensor_base_lift_i8_digits::<D>(
        logical_w.coeffs().packed()?.iter(),
        extension_degree,
        width,
    )
}

// For a fixed quarter-lane j, let (a,b) and (c,d) be the two head
// pairs separated by half a ring. The four physical quarters of psi are
// (a, b+d, c, d-b). Inputs in [-64,63] make the sum and difference exact
// signed bytes, including -128. The iterator path handles wider inputs.
fn quadratic_64_ring(source: &[i8; 64]) -> [i8; 64] {
    let mut ring = [0; 64];
    let (low, high) = source.split_at(32);
    for (j, (x, y)) in low.chunks_exact(2).zip(high.chunks_exact(2)).enumerate() {
        ring[j] = x[0];
        ring[j + 16] = x[1] + y[1];
        ring[j + 32] = y[0];
        ring[j + 48] = y[1] - x[1];
    }
    ring
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolt_field::{FpExt4, Prime32Offset99};

    #[test]
    fn recursive_tensor_pack_rejects_non_divisible_digit_count() {
        type F = Prime32Offset99;
        type E = FpExt4<F>;
        const D: usize = 32;
        let witness = RecursiveWitnessFlat::from_i8_digits(vec![1, 2, 3]);

        let err = tensor_pack_recursive_witness::<F, E, D>(&witness).unwrap_err();
        assert!(matches!(
            err,
            AkitaError::InvalidSize {
                expected: 4,
                actual: 3
            }
        ));
    }

    #[test]
    fn recursive_tensor_pack_preserves_logical_live_length() {
        type F = Prime32Offset99;
        type E = FpExt4<F>;
        const D: usize = 128;
        let logical_len = D + <E as ExtField<F>>::DEGREE;
        let witness = RecursiveWitnessFlat::from_i8_digits(vec![1; logical_len]);

        let packed = tensor_pack_recursive_witness::<F, E, D>(&witness).unwrap();

        assert_eq!(packed.live_coeff_len(), logical_len);
        assert_eq!(packed.to_i8_digits().len(), 2 * D);
        assert_eq!(packed.committed_coeff_len().unwrap(), 2 * D);
    }

    #[test]
    fn tensor_packed_extrema_in_physical_tail_are_admitted() {
        type F = Prime32Offset99;
        type E = FpExt4<F>;
        const D: usize = 128;
        let logical_len = D + <E as ExtField<F>>::DEGREE;
        let mut digits = vec![0; logical_len];
        digits[D + 1] = 3;
        let witness = RecursiveWitnessFlat::from_i8_digits(digits);
        let packed = tensor_pack_recursive_witness::<F, E, D>(&witness).unwrap();
        let stored = packed.to_i8_digits();
        assert!(stored[logical_len..].contains(&3));
        let digits = packed.coeffs().packed().unwrap();
        let bounds = digits.bounds();

        crate::sources::packed_digits::PackedSignedDigitView::from_encoded(
            digits.encoded_bytes(),
            packed.live_coeff_len(),
            stored.len(),
            packed.committed_coeff_len().unwrap(),
            digits.bit_width(),
            bounds.negative_abs_max(),
            bounds.positive_max(),
        )
        .unwrap();
    }

    #[test]
    fn quadratic_64_tensor_pack_matches_canonical_embedding() {
        use jolt_field::{Ext2, Prime64Offset59 as F};
        type E = Ext2<F>;
        use rand::{rngs::StdRng, Rng, SeedableRng};
        let mut rng = StdRng::seed_from_u64(0xac72);
        for len in [0, 2, 32, 62, 64, 66, 8194, 65538] {
            let mut digits: Vec<i8> = (0..len).map(|_| rng.gen_range(-64..=63)).collect();
            if len >= 64 {
                digits[1] = -64;
                digits[33] = -64;
                digits[3] = -64;
                digits[35] = 63;
            }
            let witness = RecursiveWitnessFlat::from_i8_digits(digits.clone());
            let reference =
                pack_tensor_base_lift_i8_digits::<64>(digits.into_iter(), 2, 2).unwrap();
            let reference = PackedSignedDigits::from_i8_digits_auto(reference);
            let result = tensor_pack_recursive_witness::<F, E, 64>(&witness);
            if len == 0 {
                assert!(result.is_err());
                continue;
            }
            let result = result.unwrap();
            let got = result.coeffs().packed().unwrap();
            assert_eq!(got.encoded_bytes(), reference.encoded_bytes());
            assert_eq!(got.bit_width(), reference.bit_width());
            assert_eq!(got.bounds(), reference.bounds());
        }
        let mut sparse = vec![0i8; 65536];
        sparse[0] = -4;
        let source = RecursiveWitnessFlat::from_i8_digits(sparse);
        let narrow = tensor_pack_recursive_witness::<F, E, 64>(&source).unwrap();
        assert_eq!(narrow.coeffs().packed().unwrap().bit_width(), 3);
        assert_eq!(
            narrow.coeffs().packed().unwrap().encoded_bytes(),
            source.coeffs().packed().unwrap().encoded_bytes()
        );
        let mut invalid = vec![0i8; 64];
        invalid[1] = 100;
        invalid[33] = 100;
        assert!(
            tensor_pack_recursive_witness::<F, E, 64>(&RecursiveWitnessFlat::from_i8_digits(
                invalid
            ))
            .is_err()
        );
    }

    /// The full-width layout written one ring at a time from its definition.
    fn tensor_pack_reference<const D: usize>(digits: &[i8], degree: usize) -> Vec<i8> {
        let step = D / (2 * degree);
        let mut packed = vec![0i8; digits.len().div_ceil(D) * D];
        for (ring, source) in packed.chunks_mut(D).zip(digits.chunks(D)) {
            for (slot, coordinates) in source.chunks(degree).enumerate() {
                let lower = slot < step;
                let shift = if lower { slot } else { slot - step + D / 2 };
                ring[shift] += coordinates[0];
                for (j, &coordinate) in coordinates.iter().enumerate().skip(1) {
                    ring[shift + j * step] += coordinate;
                    if lower {
                        ring[shift + D - j * step] -= coordinate;
                    } else {
                        ring[shift - j * step] += coordinate;
                    }
                }
            }
        }
        packed
    }

    const PACK_D: usize = 64;
    const PACK_GUARD: usize = 1 << 16;
    const PACK_TASK: usize = 64 * PACK_D;

    #[test]
    fn tensor_pack_runs_match_ring_by_ring_reference() {
        #[cfg(feature = "parallel")]
        {
            assert_eq!(PACK_GUARD, PARALLEL_TENSOR_PACK_THRESHOLD);
            assert_eq!(PACK_TASK, PACK_D * TENSOR_PACK_RINGS_PER_TASK);
        }
        for degree in [2usize, 4, 8] {
            let lengths = [
                0,
                degree,
                PACK_D,
                PACK_D + degree,
                PACK_TASK,
                PACK_TASK + degree,
                PACK_GUARD - PACK_D,
                PACK_GUARD - degree,
                PACK_GUARD,
                PACK_GUARD + degree,
                PACK_GUARD + PACK_D,
                PACK_GUARD + 3 * PACK_TASK + 5 * PACK_D + degree,
            ];
            for len in lengths {
                let digits: Vec<i8> = (0..len)
                    .map(|index| ((index * 7 + index / 5) % 7) as i8 - 3)
                    .collect();
                let witness = RecursiveWitnessFlat::from_i8_digits(digits.clone());

                let packed = tensor_pack_digits::<PACK_D>(&witness, degree, degree).unwrap();

                assert_eq!(
                    packed,
                    tensor_pack_reference::<PACK_D>(&digits, degree),
                    "degree {degree}, {len} digits"
                );
                assert_eq!(
                    packed,
                    pack_tensor_base_lift_i8_digits::<PACK_D>(
                        digits.iter().copied(),
                        degree,
                        degree,
                    )
                    .unwrap(),
                    "degree {degree}, {len} digits"
                );
            }
        }
    }

    #[test]
    fn tensor_pack_runs_report_single_pass_errors() {
        let len = PACK_GUARD + 3 * PACK_TASK;
        let mut overflowing = vec![0i8; len];
        overflowing[len - PACK_D..].fill(i8::MAX);
        let ragged = vec![1i8; len + 1];
        for digits in [overflowing, ragged] {
            let witness = RecursiveWitnessFlat::from_i8_digits(digits.clone());

            let packed = tensor_pack_digits::<PACK_D>(&witness, 4, 4);

            assert!(packed.is_err());
            assert_eq!(
                packed,
                pack_tensor_base_lift_i8_digits::<PACK_D>(digits.iter().copied(), 4, 4)
            );
        }
    }
}
