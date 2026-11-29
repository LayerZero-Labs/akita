//! Parallel limb preparation against serial transforms, exact inverses and
//! direct products.
//!
//! Every prepared entry is compared with a serial forward transform of the
//! same centered coefficients and inverted back to them. Commitment images
//! from the prepared matrix are compared with a direct integer convolution
//! that uses neither the source packer nor the transform tables. Under the
//! `parallel` feature
//! every check runs in local pools of one, two and sixteen workers.

#![allow(
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::panic_in_result_fn,
    clippy::unwrap_used
)]

use super::*;
use akita_algebra::binary::BinaryField128;
/// The q28 commitment prime `2^28 - 2103`.
const Q28: u32 = 268_433_353;
use rand::{rngs::StdRng, RngCore, SeedableRng};

/// Run `check` in local pools of one, two and sixteen workers, or once serially.
fn in_worker_pools(check: impl Fn(usize) + Sync) {
    #[cfg(feature = "parallel")]
    for threads in [1, 2, 16] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| check(threads));
    }
    #[cfg(not(feature = "parallel"))]
    check(1);
}

/// Centered representative in `[-(p-1)/2, (p-1)/2]`, for odd `p`.
fn centered(value: u32, prime: u32) -> i32 {
    let (value, prime) = (i64::from(value), i64::from(prime));
    (if 2 * value > prime {
        value - prime
    } else {
        value
    }) as i32
}

/// Reduced residues with 0, 1, (p-1)/2, (p+1)/2 and p-1 planted at a fixed
/// stride, so every entry crosses both centering boundaries.
fn reduced_matrix(prime: u32, entries: usize, seed: u64) -> Vec<u32> {
    let mut rng = StdRng::seed_from_u64(seed);
    let half = prime / 2;
    (0..entries * DEGREE)
        .map(|index| match index % 13 {
            0 => 0,
            1 => 1,
            2 => half,
            3 => half + 1,
            4 => prime - 1,
            _ => (rng.next_u64() % u64::from(prime)) as u32,
        })
        .collect()
}

/// Column 0 has every source bit set; other words hold sparse random bits
/// including the first and last scalar coordinates.
fn source_words(columns: usize, width: usize, seed: u64) -> Vec<u128> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..columns * width * K)
        .map(|index| {
            if index < width * K {
                u128::MAX
            } else {
                let mut word: u128 = 1 | (1 << 127);
                for _ in 0..6 {
                    word |= 1u128 << (rng.next_u64() % 128);
                }
                word
            }
        })
        .collect()
}

/// Serial reference: one forward transform per entry, in row-major order.
fn serial_slots(domain: &TrinomialLimbDomain, matrix: &[u32]) -> Vec<TrinomialLimbSlots> {
    matrix
        .chunks_exact(DEGREE)
        .map(|entry| {
            let coefficients: Vec<i32> = entry
                .iter()
                .map(|&value| centered(value, domain.prime()))
                .collect();
            let mut slots = domain.zero_slots();
            domain.forward_centered(&coefficients, &mut slots).unwrap();
            slots
        })
        .collect()
}

/// Every prepared entry equals the serial transform, slot for slot, and
/// inverts to its centered coefficients. Byte accounting and the signed-bit
/// table initialization are unchanged.
fn check_entries(prepared: &PreparedLimbCommitMatrix, matrix: &[u32], context: &str) {
    let domain = prepared.domain();
    let prime = domain.prime();
    assert_eq!(
        prepared.matrix_ntt().len() * DEGREE,
        matrix.len(),
        "{context}"
    );
    let reference = serial_slots(domain, matrix);
    let mut inverse = [0i32; DEGREE];
    for (index, ((slots, expected), entry)) in prepared
        .matrix_ntt()
        .iter()
        .zip(&reference)
        .zip(matrix.chunks_exact(DEGREE))
        .enumerate()
    {
        // The slots carry no equality; their lazy representatives are
        // deterministic, so identical transforms format identically.
        assert_eq!(
            format!("{slots:?}"),
            format!("{expected:?}"),
            "{context} entry {index}"
        );
        domain.inverse_centered(slots, &mut inverse).unwrap();
        let expected: Vec<i32> = entry.iter().map(|&value| centered(value, prime)).collect();
        assert_eq!(
            inverse.as_slice(),
            expected.as_slice(),
            "{context} entry {index}"
        );
    }
    assert_eq!(
        prepared.matrix_bytes(),
        core::mem::size_of_val(prepared.matrix_ntt()),
        "{context}"
    );
    assert!(domain.table_storage_bytes() > 0, "{context}: bit tables");
    assert_eq!(
        prepared.prepared_bytes(),
        prepared.matrix_bytes() + domain.table_storage_bytes(),
        "{context}"
    );
}

/// The defining signed interleaving, decoded bit by bit, and the integer
/// convolution reduced by `Y^648 = Y^324 - 1`, then modulo the prime.
/// Output is ordered by column, row, then coefficient.
fn direct_images(
    prime: u32,
    matrix: &[u32],
    rank: usize,
    width: usize,
    columns: usize,
    source: &[u128],
) -> Vec<u32> {
    let mut output = Vec::with_capacity(columns * rank * DEGREE);
    for column in 0..columns {
        for row in 0..rank {
            let mut convolution = [0i128; 2 * DEGREE - 1];
            for element in 0..width {
                let words = &source[(column * width + element) * K..][..K];
                let coefficients = &matrix[(row * width + element) * DEGREE..][..DEGREE];
                for (component, &word) in words.iter().enumerate() {
                    for scalar in (0..128).filter(|scalar| (word >> scalar) & 1 == 1) {
                        let sign = if scalar % 2 == 0 { 1 } else { -1 };
                        for (i, &coefficient) in coefficients.iter().enumerate() {
                            convolution[i + scalar * K + component] +=
                                sign * i128::from(coefficient);
                        }
                    }
                }
            }
            for degree in (DEGREE..convolution.len()).rev() {
                let value = convolution[degree];
                convolution[degree - DEGREE / 2] += value;
                convolution[degree - DEGREE] -= value;
            }
            output.extend(
                convolution[..DEGREE]
                    .iter()
                    .map(|value| value.rem_euclid(i128::from(prime)) as u32),
            );
        }
    }
    output
}

#[test]
fn parallel_preparation_matches_serial_transforms_inverses_and_direct_products() {
    // Rank three uses a two-row tile and the odd-row fallback; width nine
    // spans two eight-element batches; five columns leave a ragged block.
    let mut cases = vec![(Q28, 3, 9, 5), (Q28, 1, 1, 1)];
    cases.extend(
        TrinomialLimbDomain::ADMITTED_PRIMES
            .into_iter()
            .map(|prime| (prime, 2, 3, 2)),
    );
    for (case, (prime, rank, width, columns)) in cases.into_iter().enumerate() {
        let matrix = reduced_matrix(prime, rank * width, 0x9a7a_11e1 ^ case as u64);
        let source = source_words(columns, width, 0x50c0_0de5 ^ case as u64);
        let expected = direct_images(prime, &matrix, rank, width, columns, &source);
        in_worker_pools(|threads| {
            let context = format!("prime {prime} rank {rank} width {width} workers {threads}");
            let prepared =
                PreparedLimbCommitMatrix::prepare(prime, DEGREE, rank, width, &matrix).unwrap();
            check_entries(&prepared, &matrix, &context);
            assert_eq!(
                commit_binary_clear_limb_prepared::<BinaryField128>(&prepared, columns, &source)
                    .unwrap(),
                expected,
                "{context}"
            );
        });
    }
}

#[test]
fn malformed_preparations_are_rejected_in_every_pool() {
    in_worker_pools(|threads| {
        let error = |prime, degree, rank, width, coefficients: &[u32]| {
            PreparedLimbCommitMatrix::prepare(prime, degree, rank, width, coefficients).unwrap_err()
        };
        let zeros = vec![0u32; 2 * DEGREE];
        assert!(matches!(
            error(Q28, 324, 1, 1, &zeros[..DEGREE]),
            AkitaError::InvalidSetup(_)
        ));
        assert!(matches!(
            error(Q28, DEGREE, 0, 1, &[]),
            AkitaError::InvalidSetup(_)
        ));
        assert!(matches!(
            error(Q28, DEGREE, 1, 0, &[]),
            AkitaError::InvalidSetup(_)
        ));
        for prime in [0, 2, 268_435_399, Q28 + 2, u32::MAX] {
            assert!(
                matches!(
                    error(prime, DEGREE, 1, 1, &zeros[..DEGREE]),
                    AkitaError::InvalidSetup(_)
                ),
                "prime {prime}, workers {threads}"
            );
        }
        assert!(matches!(
            error(Q28, DEGREE, usize::MAX, 2, &[]),
            AkitaError::InvalidSetup(_)
        ));
        assert_eq!(
            error(Q28, DEGREE, 1, 2, &zeros[1..]),
            AkitaError::InvalidSize {
                expected: 2 * DEGREE,
                actual: 2 * DEGREE - 1
            }
        );
        assert_eq!(
            error(Q28, DEGREE, 1, 1, &zeros),
            AkitaError::InvalidSize {
                expected: DEGREE,
                actual: 2 * DEGREE
            }
        );
        // p - 1 is accepted; one unreduced residue anywhere is rejected.
        for prime in TrinomialLimbDomain::ADMITTED_PRIMES {
            let mut matrix = vec![prime - 1; 2 * DEGREE];
            let prepared = PreparedLimbCommitMatrix::prepare(prime, DEGREE, 2, 1, &matrix).unwrap();
            check_entries(
                &prepared,
                &matrix,
                &format!("p-1 {prime}, workers {threads}"),
            );
            for position in [0, DEGREE - 1, DEGREE, 2 * DEGREE - 1] {
                for unreduced in [prime, u32::MAX] {
                    matrix[position] = unreduced;
                    assert!(
                        matches!(
                            error(prime, DEGREE, 2, 1, &matrix),
                            AkitaError::InvalidInput(_)
                        ),
                        "prime {prime} position {position}, workers {threads}"
                    );
                    matrix[position] = prime - 1;
                }
            }
        }
    });
}
