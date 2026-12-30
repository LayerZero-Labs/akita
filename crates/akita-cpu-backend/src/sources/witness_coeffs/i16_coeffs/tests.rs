use super::*;
use crate::arithmetic::RecursiveWitnessCommitRows;
use crate::opaque::{CommitInnerPlan, ComputeBackendSetup, CpuBackend, CpuPreparedSetup};
use crate::sources::block_digits::evaluate::evaluate_and_fold_base;
use crate::sources::block_digits::DigitShape;
use crate::sources::poly_helpers::element_partitioned_decompose_fold;
use crate::sources::witness_coeffs::CoeffKernel;
use crate::AkitaProverSetup;
use akita_algebra::CyclotomicRing;
use akita_challenges::SparseChallenge;
use akita_params::{InnerCommitModulus, SetupMatrixCapacity};
use jolt_field::{Prime128Offset6A23801F as F, Ring, Zero};
use rand::{rngs::StdRng, Rng, SeedableRng};

const D: usize = 64;
const POSITIONS_PER_BLOCK: usize = 4;
const BLOCKS: usize = 2;
const N_A: usize = 2;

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

type Readings = (
    Vec<F>,
    (CyclotomicRing<F, D>, Vec<CyclotomicRing<F, D>>),
    Vec<crate::opaque::DecomposeFoldWitness>,
    Vec<Vec<CyclotomicRing<F, D>>>,
    Vec<Vec<CyclotomicRing<F, D>>>,
);

/// What each consumer reads from `view`: the Stage-2 first bind, an opening
/// evaluation and fold, the witness fold, and the commitment rows at one
/// 16-bit inner digit and at two 5-bit digits.
fn consumer_readings<S: CoeffView>(
    view: S,
    backend: &CpuBackend<F, F>,
    prepared: &CpuPreparedSetup<F>,
) -> Readings {
    let num_rings = view.len().div_ceil(D);
    let challenges = [
        SparseChallenge {
            positions: vec![0, 7].into(),
            coeffs: vec![1, -1].into(),
        },
        SparseChallenge {
            positions: vec![3].into(),
            coeffs: vec![2].into(),
        },
    ];
    let position_weights: Vec<F> = (2..2 + POSITIONS_PER_BLOCK as u64)
        .map(F::from_u64)
        .collect();
    let commit = |num_digits_inner, log_basis_inner| {
        RecursiveWitnessCommitRows::<F, F, D> {
            backend,
            prepared,
            physical_len: BLOCKS * POSITIONS_PER_BLOCK * D,
            plan: CommitInnerPlan {
                ring_dimension: D,
                num_live_blocks: BLOCKS,
                n_a: N_A,
                num_positions_per_block: POSITIONS_PER_BLOCK,
                num_digits_inner,
                log_basis_inner,
                inner_modulus: InnerCommitModulus::Field,
            },
        }
        .run(view)
        .unwrap()
    };
    (
        view.first_bind(F::from_u64(11)),
        evaluate_and_fold_base::<F, _, D>(
            &view.rings::<F, D>(num_rings).unwrap(),
            &[F::from_u64(7), F::from_u64(9)],
            &position_weights,
            POSITIONS_PER_BLOCK,
            BLOCKS,
        )
        .unwrap(),
        element_partitioned_decompose_fold::<_, D>(
            &view.block_digits::<D>(num_rings).unwrap(),
            &challenges,
            std::slice::from_ref(&(0..BLOCKS)),
            POSITIONS_PER_BLOCK,
            DigitShape {
                num_digits: 1,
                log_basis: 1,
            },
        )
        .unwrap(),
        commit(1, 16),
        commit(2, 5),
    )
}

#[test]
fn a_16_bit_view_reads_as_the_packed_view_on_cells_that_fit() {
    let setup = AkitaProverSetup::generate_with_capacity(
        9,
        1,
        SetupMatrixCapacity {
            num_field_elements: N_A * POSITIONS_PER_BLOCK * D * 2,
        },
    )
    .unwrap();
    let backend = CpuBackend::<F, F>::for_arithmetic_tests();
    let prepared = backend.prepare_setup(&setup).unwrap();
    let cells: Vec<i16> = (0..6 * D - 5)
        .map(|index| ((index * 37 + 11) % 256) as i16 - 128)
        .collect();
    let narrow =
        PackedSignedDigits::from_i8_digits_auto(cells.iter().map(|&cell| cell as i8).collect());
    let wide = I16CoeffView {
        cells: &cells,
        extrema: coeff_extrema(&cells),
    };
    assert_eq!(
        consumer_readings(wide, &backend, &prepared),
        consumer_readings(narrow.view(), &backend, &prepared)
    );
}
