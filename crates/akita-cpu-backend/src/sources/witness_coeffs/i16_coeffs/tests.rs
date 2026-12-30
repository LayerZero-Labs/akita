use super::*;
use jolt_field::{Prime128Offset6A23801F as F, Ring, Zero};
use rand::{rngs::StdRng, Rng, SeedableRng};

#[test]
fn le_bytes_round_trip_the_i16_extremes() {
    let WitnessCoeffs::I16(cells) =
        WitnessCoeffs::from_i16_coeffs(vec![i16::MIN, i16::MAX, -1, 0, 1])
    else {
        panic!("cells beyond a signed byte store 16-bit");
    };
    let bytes = cells.to_le_bytes();
    assert_eq!(
        bytes,
        [0x00, 0x80, 0xff, 0x7f, 0xff, 0xff, 0x00, 0x00, 0x01, 0x00]
    );
    assert_eq!(I16Coeffs::from_le_bytes(5, &bytes).unwrap(), cells);
    assert_eq!(
        cells.extrema(),
        CoeffExtrema {
            negative_abs_max: 32_768,
            positive_max: 32_767,
        }
    );
}

#[test]
fn the_16_bit_decoder_rejects_a_wrong_length_and_signed_byte_cells() {
    for (len, bytes) in [
        (2, &[0x80, 0x00, 0x00][..]),
        (1, &[0x80, 0x00, 0x00, 0x00][..]),
        (2, &[0x7f, 0x00, 0x80, 0xff][..]),
    ] {
        assert!(matches!(
            I16Coeffs::from_le_bytes(len, bytes),
            Err(AkitaError::InvalidInput(_))
        ));
    }
    for wide in [128i16, -129] {
        assert!(I16Coeffs::from_le_bytes(1, &wide.to_le_bytes()).is_ok());
    }
}

#[test]
fn cells_store_packed_until_one_leaves_a_signed_byte() {
    let packed = WitnessCoeffs::from_i16_coeffs(vec![127, -128, 0]);
    assert_eq!(packed.packed().unwrap().decode(), [127, -128, 0]);
    for wide in [128, -129, 32_767, -32_767, i16::MIN] {
        let coeffs = WitnessCoeffs::from_i16_coeffs(vec![127, wide, -128]);
        let WitnessCoeffs::I16(cells) = &coeffs else {
            panic!("{wide} leaves a signed byte");
        };
        assert_eq!(cells.view().iter().collect::<Vec<_>>(), [127, wide, -128]);
    }
}

#[test]
fn the_16_bit_first_bind_folds_the_lifted_cells() {
    let mut rng = StdRng::seed_from_u64(0x16b1);
    let mut cells: Vec<i16> = (0..1001).map(|_| rng.gen()).collect();
    cells[..4].copy_from_slice(&[i16::MIN, i16::MAX, i16::MAX, i16::MIN]);
    let coeffs = WitnessCoeffs::from_i16_coeffs(cells.clone());
    assert!(matches!(coeffs, WitnessCoeffs::I16(_)));
    let r = F::from_u64(0x1234_5678_9abc_def0);
    let lift = |cell: i16| F::from_i64(i64::from(cell));
    let expected: Vec<F> = cells
        .chunks(2)
        .map(|pair| {
            let left = lift(pair[0]);
            let right = pair.get(1).copied().map_or(F::zero(), lift);
            left + r * (right - left)
        })
        .collect();
    assert_eq!(coeffs.first_bind(r), expected);
}
