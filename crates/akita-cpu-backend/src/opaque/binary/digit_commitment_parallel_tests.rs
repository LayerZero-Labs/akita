//! Piece-parallel digit commitments against an independent schoolbook
//! negacyclic P128 oracle.
//!
//! Injected-reader tests drive the shared piece dispatcher directly. They check
//! arithmetic, block/piece seams, reader scheduling and error order only; they
//! do not replace the full native proof/vector gate.

use super::{column_pieces_commitment, BLOCK_COLUMNS, DEGREE, PIECE_COLUMNS};
use akita_error::AkitaError;
use jolt_field::{Prime128Offset275 as P, Ring, Zero};
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// The P128 modulus `2^128 - 275`.
const MODULUS: u128 = u128::MAX - 274;
/// Every residue's signed limbs are zero: only the offset term remains.
const MID_LIMBS: u128 = 0x8000_8000_8000_8000_8000_8000_8000_8000;

type Entries = [[u128; DEGREE]; 2];

fn digit_error() -> AkitaError {
    AkitaError::InvalidInput("binary commitment needs nonempty balanced digits".into())
}

fn injected_error(column: usize) -> AkitaError {
    AkitaError::InvalidSetup(format!("injected column {column} failure"))
}

/// Independent schoolbook payload `sum_c A[row][c] * d_c` in
/// `F_p[X]/(X^64 + 1)`, with one field product per coefficient pair and
/// `X^64 = -1`. Column `c`'s digit polynomial has `X^s` coefficient
/// `digits[64 c + s]`; a short final column is zero-extended. Columns without
/// a nonzero digit are never read.
fn schoolbook(digits: &[i8], entry: impl Fn(usize, usize) -> [u128; DEGREE]) -> Vec<P> {
    let mut payload = vec![P::zero(); 2 * DEGREE];
    for (column, chunk) in digits.chunks(DEGREE).enumerate() {
        if chunk.iter().all(|&digit| digit == 0) {
            continue;
        }
        for (row, output) in payload.chunks_exact_mut(DEGREE).enumerate() {
            let coefficients = entry(row, column);
            for (s, &digit) in chunk.iter().enumerate() {
                if digit == 0 {
                    continue;
                }
                let digit = P::from_i64(i64::from(digit));
                for (t, &coefficient) in coefficients.iter().enumerate() {
                    let product = P::from_u128(coefficient) * digit;
                    if s + t < DEGREE {
                        output[s + t] += product;
                    } else {
                        output[s + t - DEGREE] -= product;
                    }
                }
            }
        }
    }
    payload
}

fn mix(mut state: u64) -> u64 {
    state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    state = (state ^ (state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    state = (state ^ (state >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    state ^ (state >> 31)
}

/// Canonical synthetic residues keyed by `(row, column, t)`, mixing the signed
/// limb extremes `-2^15` (residue 0) and nearly `2^15` (`p - 1`) with
/// pseudo-random residues.
fn synthetic_entry(row: usize, column: usize) -> [u128; DEGREE] {
    core::array::from_fn(|t| {
        let key = ((column as u64) << 16) ^ ((row as u64) << 8) ^ (t as u64);
        let word = mix(key);
        match word % 8 {
            0 => 0,
            1 => MODULUS - 1,
            2 => MID_LIMBS,
            3 => 1,
            _ => {
                let value = (u128::from(mix(word)) << 64) | u128::from(mix(!word));
                if value >= MODULUS {
                    value - MODULUS
                } else {
                    value
                }
            }
        }
    })
}

fn synthetic(column: usize) -> Result<Entries, AkitaError> {
    Ok([synthetic_entry(0, column), synthetic_entry(1, column)])
}

#[derive(Clone, Copy, Debug)]
enum Pattern {
    Zero,
    Sparse,
    Dense,
    Min,
    Max,
    Alternating,
}

/// `columns` full columns plus `tail` digits of a short final column.
fn digits(columns: usize, tail: usize, pattern: Pattern, seed: u64) -> Vec<i8> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..columns * DEGREE + tail)
        .map(|index| match pattern {
            Pattern::Zero => 0,
            // About half of all columns stay entirely zero.
            Pattern::Sparse if rng.gen_ratio(1, 97) => rng.gen_range(-4..=3),
            Pattern::Sparse => 0,
            Pattern::Dense => rng.gen_range(-4..=3),
            Pattern::Min => -4,
            Pattern::Max => 3,
            Pattern::Alternating if (index / DEGREE + index).is_multiple_of(2) => -4,
            Pattern::Alternating => 3,
        })
        .collect()
}

/// Column counts around every block (128) and piece (256) seam, the RootD
/// width 648 with its 136-column final piece, and short final columns.
const SHAPES: [(usize, usize); 10] = [
    (0, 17),
    (1, 0),
    (BLOCK_COLUMNS - 1, 0),
    (BLOCK_COLUMNS, 0),
    (BLOCK_COLUMNS + 1, 0),
    (PIECE_COLUMNS, 0),
    (PIECE_COLUMNS + 1, 0),
    (PIECE_COLUMNS + BLOCK_COLUMNS - 1, 0),
    (648, 0),
    (300, 17),
];

#[test]
fn injected_pieces_match_schoolbook_oracle_across_block_and_piece_seams() {
    for (case, &(columns, tail)) in SHAPES.iter().enumerate() {
        for pattern in [Pattern::Zero, Pattern::Sparse, Pattern::Dense] {
            let digits = digits(columns, tail, pattern, case as u64);
            let expected = schoolbook(&digits, synthetic_entry);
            for skip_zeros in [true, false] {
                let actual =
                    column_pieces_commitment::<P>(2, &digits, skip_zeros, synthetic).unwrap();
                assert_eq!(
                    actual, expected,
                    "columns {columns} tail {tail} {pattern:?} skip {skip_zeros}"
                );
            }
        }
    }
}

#[test]
fn signed_digit_and_limb_extremes_fill_whole_blocks_exactly() {
    // Constant -4 digits against residue 0 (every signed limb -2^15) reach
    // the 2^30 block bound at coefficient 63; 385 columns cross both piece
    // and block seams and end in a 129-column final piece.
    let columns = 3 * BLOCK_COLUMNS + 1;
    let all = |value: u128| move |_: usize| Ok::<Entries, AkitaError>([[value; DEGREE]; 2]);
    let alternating = |column: usize| {
        let value = if column.is_multiple_of(2) {
            0
        } else {
            MODULUS - 1
        };
        Ok::<Entries, AkitaError>([[value; DEGREE], [MODULUS - 1 - value; DEGREE]])
    };
    for (pattern, value) in [
        (Pattern::Min, 0),
        (Pattern::Max, 0),
        (Pattern::Min, MODULUS - 1),
        (Pattern::Max, MODULUS - 1),
    ] {
        let digits = digits(columns, 0, pattern, 0);
        let expected = schoolbook(&digits, |_, _| [value; DEGREE]);
        let actual = column_pieces_commitment::<P>(2, &digits, true, all(value)).unwrap();
        assert_eq!(actual, expected, "{pattern:?} residue {value:#x}");
    }
    let digits = digits(columns, 0, Pattern::Alternating, 0);
    let expected = schoolbook(&digits, |row, column| {
        let value = if column.is_multiple_of(2) {
            0
        } else {
            MODULUS - 1
        };
        [if row == 0 { value } else { MODULUS - 1 - value }; DEGREE]
    });
    let actual = column_pieces_commitment::<P>(2, &digits, false, alternating).unwrap();
    assert_eq!(actual, expected);
}

#[test]
fn zero_columns_are_skipped_and_every_other_column_is_read_once() {
    let columns = 600;
    let nonzero: [usize; 9] = [0, 127, 128, 255, 256, 257, 511, 512, 599];
    let mut digits = vec![0i8; columns * DEGREE];
    for &column in &nonzero {
        let value = if column.is_multiple_of(2) { 3 } else { -4 };
        digits[column * DEGREE + column % DEGREE] = value;
    }
    let expected = schoolbook(&digits, synthetic_entry);
    for skip_zeros in [true, false] {
        let reads = Mutex::new(Vec::new());
        let actual = column_pieces_commitment::<P>(2, &digits, skip_zeros, |column| {
            reads.lock().unwrap().push(column);
            synthetic(column)
        })
        .unwrap();
        assert_eq!(actual, expected, "skip {skip_zeros}");
        let mut reads = reads.into_inner().unwrap();
        reads.sort_unstable();
        if skip_zeros {
            assert_eq!(reads, nonzero);
        } else {
            assert_eq!(reads, (0..columns).collect::<Vec<_>>());
        }
    }
    // An all-zero selected-style table reads no column and commits to zero.
    let reads = AtomicUsize::new(0);
    let zero = column_pieces_commitment::<P>(2, &vec![0; columns * DEGREE], true, |column| {
        reads.fetch_add(1, Ordering::SeqCst);
        synthetic(column)
    })
    .unwrap();
    assert_eq!(zero, vec![P::zero(); 2 * DEGREE]);
    assert_eq!(reads.load(Ordering::SeqCst), 0);
}

#[test]
fn malformed_digit_tables_fail_before_any_column_read() {
    let reads = AtomicUsize::new(0);
    let count = |column: usize| {
        reads.fetch_add(1, Ordering::SeqCst);
        synthetic(column)
    };
    for skip_zeros in [true, false] {
        assert_eq!(
            column_pieces_commitment::<P>(2, &[], skip_zeros, count),
            Err(digit_error())
        );
    }
    let valid = digits(PIECE_COLUMNS * 2 + 3, 0, Pattern::Dense, 9);
    for bad in [4i8, -5, i8::MAX, i8::MIN] {
        for position in [0, PIECE_COLUMNS * DEGREE + 3, valid.len() - 1] {
            let mut digits = valid.clone();
            digits[position] = bad;
            for skip_zeros in [true, false] {
                assert_eq!(
                    column_pieces_commitment::<P>(2, &digits, skip_zeros, count),
                    Err(digit_error()),
                    "digit {bad} at {position}"
                );
            }
        }
    }
    assert_eq!(reads.load(Ordering::SeqCst), 0);
}

/// 700 dense columns, with `cleared` zeroed, under a reader that fails at
/// every `failing` column.
fn failing_commitment(
    failing: &[usize],
    cleared: Option<usize>,
    skip_zeros: bool,
) -> Result<Vec<P>, AkitaError> {
    let mut digits = digits(700, 0, Pattern::Dense, 3);
    if let Some(column) = cleared {
        digits[column * DEGREE..][..DEGREE].fill(0);
    }
    column_pieces_commitment::<P>(2, &digits, skip_zeros, |column| {
        if failing.contains(&column) {
            Err(injected_error(column))
        } else {
            synthetic(column)
        }
    })
}

#[test]
fn reader_failures_return_the_first_failing_column_in_column_order() {
    for (failing, first) in [
        (&[5][..], 5),
        (&[300][..], 300),
        (&[130, 140][..], 130),
        (&[600, 5, 300][..], 5),
        (&[699][..], 699),
    ] {
        for skip_zeros in [true, false] {
            assert_eq!(
                failing_commitment(failing, None, skip_zeros),
                Err(injected_error(first)),
                "{failing:?} skip {skip_zeros}"
            );
        }
    }
    // A skipped all-zero column is never read, so its failure is unobserved.
    let digits_without = {
        let mut digits = digits(700, 0, Pattern::Dense, 3);
        digits[400 * DEGREE..][..DEGREE].fill(0);
        digits
    };
    assert_eq!(
        failing_commitment(&[400], Some(400), true).unwrap(),
        schoolbook(&digits_without, synthetic_entry)
    );
    assert_eq!(
        failing_commitment(&[400], Some(400), false),
        Err(injected_error(400))
    );
}

#[cfg(feature = "parallel")]
fn worker_pools() -> Vec<rayon::ThreadPool> {
    let max = std::thread::available_parallelism().map_or(1, usize::from);
    [1, 2, max]
        .into_iter()
        .map(|threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
        })
        .collect()
}

#[test]
#[cfg(feature = "parallel")]
fn outputs_and_errors_are_identical_in_local_pools_of_one_two_and_max_workers() {
    use akita_params::binary_setup::{
        SetupStreamLabel, SetupStreamModulus, SetupStreamRing, SetupStreamRole,
    };
    use akita_types::binary::binary_public_digit_commitment;
    let label = SetupStreamLabel {
        role: SetupStreamRole::WitnessCommitment,
        group: 3,
        level: 0,
        rank: 2,
        row: 0,
        column: 0,
        ring: SetupStreamRing::Negacyclic,
        degree: DEGREE as u32,
        modulus: SetupStreamModulus::Prime128Offset275,
    };
    let seed = [29u8; 32];
    let cases = [
        digits(648, 0, Pattern::Dense, 1),
        digits(PIECE_COLUMNS + BLOCK_COLUMNS - 1, 0, Pattern::Sparse, 2),
        digits(300, 17, Pattern::Alternating, 0),
    ];
    let expected: Vec<Vec<P>> = cases
        .iter()
        .map(|digits| schoolbook(digits, synthetic_entry))
        .collect();
    let generic = digits(2 * PIECE_COLUMNS + 3, 5, Pattern::Dense, 4);
    let reference = binary_public_digit_commitment::<P>(&seed, label, 0, &generic).unwrap();
    for pool in worker_pools() {
        let threads = pool.current_num_threads();
        pool.install(|| {
            for (digits, expected) in cases.iter().zip(&expected) {
                for skip_zeros in [true, false] {
                    assert_eq!(
                        &column_pieces_commitment::<P>(2, digits, skip_zeros, synthetic).unwrap(),
                        expected,
                        "workers {threads} skip {skip_zeros}"
                    );
                }
            }
            assert_eq!(
                failing_commitment(&[600, 5, 300], None, true),
                Err(injected_error(5)),
                "workers {threads}"
            );
            assert_eq!(
                super::digit_commitment::<P>(&seed, label, &generic).unwrap(),
                reference,
                "generic route, workers {threads}"
            );
        });
    }
}
