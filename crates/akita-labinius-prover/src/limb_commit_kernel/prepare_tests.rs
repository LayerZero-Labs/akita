//! Parallel limb preparation against serial transforms, exact inverses and
//! direct products.
//!
//! Every prepared entry is compared with a serial forward transform of the
//! same centered coefficients and inverted back to them. Commitment images
//! from the prepared matrix are compared with a direct integer convolution
//! that uses neither the source packer nor the transform tables, and for q28
//! also with `Q28Polynomial::schoolbook_mul`. Under the `parallel` feature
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
use akita_algebra::ring::trinomial::q28::{Q28Polynomial, MODULUS as Q28};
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

/// Direct q28 multiplication of one column: `sum_e A[row][e] * s_e` with the
/// existing q28 schoolbook product and canonical residue addition.
fn q28_column_images(matrix: &[u32], rank: usize, width: usize, words: &[u128]) -> Vec<u32> {
    let mut output = Vec::with_capacity(rank * DEGREE);
    for row in 0..rank {
        let mut sum = [0u64; DEGREE];
        for element in 0..width {
            let a = Q28Polynomial::from_residues(
                matrix[(row * width + element) * DEGREE..][..DEGREE]
                    .try_into()
                    .unwrap(),
            )
            .unwrap();
            let mut signed = [0i32; DEGREE];
            for (component, &word) in words[element * K..][..K].iter().enumerate() {
                for scalar in (0..128).filter(|scalar| (word >> scalar) & 1 == 1) {
                    signed[4 * scalar + component] = if scalar % 2 == 0 { 1 } else { -1 };
                }
            }
            let product = a
                .schoolbook_mul(&Q28Polynomial::from_centered(signed).unwrap())
                .unwrap();
            for (total, residue) in sum.iter_mut().zip(product.residues()) {
                *total = (*total + u64::from(residue)) % u64::from(Q28);
            }
        }
        output.extend(sum.map(|value| value as u32));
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
        if prime == Q28 {
            assert_eq!(
                q28_column_images(&matrix, rank, width, &source[..width * K]),
                expected[..rank * DEGREE],
                "q28 schoolbook, case {case}"
            );
        }
        in_worker_pools(|threads| {
            let context = format!("prime {prime} rank {rank} width {width} workers {threads}");
            let prepared =
                PreparedLimbCommitMatrix::prepare(prime, DEGREE, rank, width, &matrix).unwrap();
            assert!(prepared.setup_digest.is_none(), "{context}");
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
fn repeated_and_setup_bound_preparations_agree_and_reject_foreign_setups() {
    use akita_algebra::MinusTrinomial;
    use akita_challenges::{BinaryChallengeProfile, BinaryScalarRing};
    use akita_labinius_verifier::BinaryClearSetup;
    use akita_params::sis::labinius::{LabiniusCommitmentModulus, LabiniusRingDegree};
    let modulus = LabiniusCommitmentModulus::Q25Plus14561;
    let prime = modulus.modulus();
    let setup_with = |matrix: Vec<u32>| {
        BinaryClearSetup::<DEGREE, MinusTrinomial>::new(
            matrix,
            2,
            2,
            4,
            -1024,
            1024,
            128,
            BinaryChallengeProfile::fixed_weight(BinaryScalarRing::Cyclotomic243, 47).unwrap(),
            LabiniusRingDegree::D648,
            modulus,
        )
        .unwrap()
    };
    let matrix = reduced_matrix(prime, 4, 0x5e7_0b1d);
    let setup = setup_with(matrix.clone());
    let mut changed = matrix.clone();
    changed[3 * DEGREE + 7] = (changed[3 * DEGREE + 7] + 1) % prime;
    let foreign = setup_with(changed);
    let source = source_words(4, 2, 0x5e7_50c);
    assert_eq!(source.len(), setup.source_len());
    let expected = direct_images(prime, &matrix, 2, 2, 4, &source);
    in_worker_pools(|threads| {
        let first = PreparedLimbCommitMatrix::prepare(prime, DEGREE, 2, 2, &matrix).unwrap();
        let second = PreparedLimbCommitMatrix::prepare(prime, DEGREE, 2, 2, &matrix).unwrap();
        check_entries(&first, &matrix, &format!("first, workers {threads}"));
        for (index, (a, b)) in first
            .matrix_ntt()
            .iter()
            .zip(second.matrix_ntt())
            .enumerate()
        {
            assert_eq!(
                format!("{a:?}"),
                format!("{b:?}"),
                "repeat entry {index}, workers {threads}"
            );
        }
        assert_eq!(
            (
                first.matrix_bytes(),
                first.prepared_bytes(),
                first.workspace_bytes()
            ),
            (
                second.matrix_bytes(),
                second.prepared_bytes(),
                second.workspace_bytes()
            )
        );
        let bound = PreparedLimbCommitMatrix::prepare_for_setup(&setup).unwrap();
        let again = PreparedLimbCommitMatrix::prepare_for_setup(&setup).unwrap();
        assert_eq!(bound.setup_digest, Some(*setup.matrix_view_digest()));
        assert_eq!(again.setup_digest, bound.setup_digest);
        check_entries(&bound, &matrix, &format!("bound, workers {threads}"));
        let commit = |prepared, setup| {
            commit_binary_clear_prepared::<BinaryField128>(prepared, setup, &source)
        };
        assert_eq!(commit(&bound, &setup).unwrap().images, expected);
        assert_eq!(commit(&again, &setup).unwrap().images, expected);
        assert_eq!(
            commit_binary_clear_limb_prepared::<BinaryField128>(&first, 4, &source).unwrap(),
            expected
        );
        // An unbound preparation and a binding to another matrix are refused.
        assert!(matches!(
            commit(&first, &setup),
            Err(AkitaError::InvalidSetup(_))
        ));
        assert!(matches!(
            commit(&bound, &foreign),
            Err(AkitaError::InvalidSetup(_))
        ));
    });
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
