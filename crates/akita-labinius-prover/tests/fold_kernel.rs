#![cfg(feature = "labinius")]

mod common;

use akita_algebra::binary::{BinaryField128 as F128, BinaryField192 as F192};
use akita_challenges::{
    BinaryChallenge, BinaryChallengeProfile, BinaryChallengeSampler, BinaryScalarRing,
};
use akita_error::AkitaError;
use akita_labinius_prover::fold_kernel::fold_integer as kernel;
use akita_labinius_verifier::endpoint::fold_integer as reference;
use akita_params::sis::labinius::LabiniusRootProfile;
use common::{FixedDraw, TestHost};
use rand::{rngs::StdRng, SeedableRng};

fn root_profile() -> BinaryChallengeProfile {
    LabiniusRootProfile::D648Q25BoundedW46
        .challenge_profile()
        .unwrap()
}

fn challenges(profile: &BinaryChallengeProfile, columns: usize) -> Vec<BinaryChallenge> {
    BinaryChallengeSampler::new(profile.clone())
        .sample_challenges(&mut FixedDraw, columns)
        .unwrap()
}

fn random_cases<H: TestHost>() {
    let profiles = [
        root_profile(),
        BinaryChallengeProfile::fixed_weight(BinaryScalarRing::Cyclotomic243, 0).unwrap(),
        BinaryChallengeProfile::fixed_weight(BinaryScalarRing::Cyclotomic243, 1).unwrap(),
        BinaryChallengeProfile::fixed_weight(BinaryScalarRing::Cyclotomic243, 162).unwrap(),
    ];
    for seed in [0x1234, 0x4321, 0xcafe] {
        let mut rng = StdRng::seed_from_u64(seed);
        for (rows, columns) in [(1, 1), (1, 8), (8, 1), (2, 4), (8, 2), (16, 8), (4, 32)] {
            let source = (0..rows * columns)
                .map(|_| H::random_source(&mut rng))
                .collect::<Vec<_>>();
            for profile in &profiles {
                let fold = challenges(profile, columns);
                assert_eq!(
                    kernel::<H>(&source, rows, columns, &fold, profile),
                    reference::<H>(&source, rows, columns, &fold, profile),
                    "seed={seed}, rows={rows}, columns={columns}, cap={}",
                    profile.weight_cap()
                );
            }
        }
    }
}

#[test]
fn random_both_switch_fields_match_reference() {
    random_cases::<F128>();
    random_cases::<F192>();
}

/// Scattered zero words and zero trailing rows in every column.
#[test]
fn sparse_zero_words_and_zero_tail_rows_match_reference() {
    let profile = root_profile();
    let (rows, columns) = (32, 16);
    let fold = challenges(&profile, columns);
    let mut rng = StdRng::seed_from_u64(0x2e40);
    let mut source = (0..rows * columns)
        .map(|_| F128::random_source(&mut rng))
        .collect::<Vec<_>>();
    // Address `column * rows + row`: rows 29..32 of every column are zero.
    for (index, word) in source.iter_mut().enumerate() {
        if index % 3 == 0 || index % rows >= 29 {
            *word = 0;
        }
    }
    assert_eq!(
        kernel::<F128>(&source, rows, columns, &fold, &profile),
        reference::<F128>(&source, rows, columns, &fold, &profile)
    );
}

/// The root's 256 columns of weight 46: the deepest counters of both row
/// kernels, with pairs where only one row is zero.
#[test]
fn root_width_rows_and_half_zero_pairs_match_reference() {
    let profile = root_profile();
    let columns = 256;
    let fold = challenges(&profile, columns);
    let mut rng = StdRng::seed_from_u64(0x2e41);
    for rows in [1, 2, 8] {
        let mut source = (0..rows * columns)
            .map(|_| F128::random_source(&mut rng))
            .collect::<Vec<_>>();
        for (index, word) in source.iter_mut().enumerate() {
            if (index / rows) % 5 == 0 && index % 2 == 1 {
                *word = 0;
            }
        }
        assert_eq!(
            kernel::<F128>(&source, rows, columns, &fold, &profile),
            reference::<F128>(&source, rows, columns, &fold, &profile),
            "rows={rows}"
        );
    }
}

#[test]
fn zero_and_all_ones_source_words_match_reference() {
    let profile = root_profile();
    let fold = challenges(&profile, 256);
    for word in [0, u128::MAX] {
        let source = vec![word; 4 * 256];
        assert_eq!(
            kernel::<F128>(&source, 4, 256, &fold, &profile),
            reference::<F128>(&source, 4, 256, &fold, &profile)
        );
    }
    for word in [0, u64::MAX] {
        let source = vec![word; 4 * 256];
        assert_eq!(
            kernel::<F192>(&source, 4, 256, &fold, &profile),
            reference::<F192>(&source, 4, 256, &fold, &profile)
        );
    }
}

#[test]
fn first_profile_reduced_rows_match_reference() {
    let profile = root_profile();
    let fold = challenges(&profile, 256);
    assert_eq!(profile.weight_cap(), 46);
    let mut rng = StdRng::seed_from_u64(0x64_256);
    let source = (0..64 * 256)
        .map(|_| F128::random_source(&mut rng))
        .collect::<Vec<_>>();
    assert_eq!(
        kernel::<F128>(&source, 64, 256, &fold, &profile),
        reference::<F128>(&source, 64, 256, &fold, &profile)
    );
}

fn maximal_coefficient_case(columns: usize) {
    let profile = root_profile();
    let challenge = challenges(&profile, 512)
        .into_iter()
        .find(|c| c.weight() == 46)
        .unwrap();
    let fold = [challenge.clone()];
    // For a fixed challenge, every source bit contributes independently over Z.
    // Pick the coefficient and sign with largest possible magnitude, then set
    // exactly the source bits whose contribution has that sign. This maximises
    // that coefficient over every u128 source word, rather than just samples.
    let basis = (0..128)
        .map(|bit| reference::<F128>(&[1u128 << bit], 1, 1, &fold, &profile).unwrap()[0])
        .collect::<Vec<_>>();
    let (target, sign, _) = (0..162)
        .flat_map(|target| [-1i64, 1].map(move |sign| (target, sign)))
        .map(|(target, sign)| {
            (
                target,
                sign,
                basis
                    .iter()
                    .map(|row| (sign * row[target]).max(0))
                    .sum::<i64>(),
            )
        })
        .max_by_key(|&(_, _, magnitude)| magnitude)
        .unwrap();
    let word = basis.iter().enumerate().fold(0u128, |word, (bit, row)| {
        word | if sign * row[target] > 0 {
            1u128 << bit
        } else {
            0
        }
    });
    assert_eq!(challenge.weight(), 46);
    assert!(columns.is_power_of_two());
    let weight_sum = challenge.weight() * columns;
    if columns == 512 {
        assert!(weight_sum <= i16::MAX as usize);
        assert!(weight_sum * 2 > i16::MAX as usize);
    } else {
        assert!(weight_sum > i16::MAX as usize);
    }
    let fold = vec![challenge; columns];
    for word in [word, u128::MAX] {
        let source = vec![word; columns];
        let expected = reference::<F128>(&source, 1, columns, &fold, &profile).unwrap();
        assert_eq!(
            kernel::<F128>(&source, 1, columns, &fold, &profile),
            Ok(expected)
        );
    }
    let expected = reference::<F128>(&[word], 1, 1, &fold[..1], &profile).unwrap();
    if weight_sum > i16::MAX as usize {
        assert!(expected[0][target].unsigned_abs() * columns as u64 > i16::MAX as u64);
    }
}

#[test]
fn maximal_coefficient_and_maximum_weight_exercise_wide_lane_bound() {
    // 512 is the largest power-of-two column count admitted for W46 lanes.
    maximal_coefficient_case(512);
}

#[test]
fn maximal_coefficient_and_maximum_weight_exercise_reference_fallback() {
    maximal_coefficient_case(2048);
}

#[test]
fn maximum_weight_one_sign_challenges_exceed_i16() {
    // Terms are private and deterministic sign replay is enforced. A cap-one
    // profile admits constructible maximum-weight challenges of one sign;
    // fabricating one-sign W46 challenges is unavailable through the public API.
    let profile = BinaryChallengeProfile::fixed_weight(BinaryScalarRing::Cyclotomic243, 1).unwrap();
    let challenge = challenges(&profile, 1).remove(0);
    assert_eq!(challenge.weight(), 1);
    let columns = 65_536;
    let fold = vec![challenge; columns];
    let source = vec![1u128; columns];
    let expected = reference::<F128>(&source, 1, columns, &fold, &profile).unwrap();
    assert_eq!(
        expected[0].iter().map(|x| x.unsigned_abs()).max(),
        Some(columns as u64)
    );
    assert_eq!(
        kernel::<F128>(&source, 1, columns, &fold, &profile),
        Ok(expected)
    );
}

#[test]
fn exact_i16_accumulation_boundary_matches_reference() {
    let profile =
        BinaryChallengeProfile::bounded_weight(BinaryScalarRing::Cyclotomic243, 1).unwrap();
    let sampled = challenges(&profile, 4096);
    let empty = sampled.iter().find(|c| c.weight() == 0).unwrap();
    let challenge = sampled.iter().find(|c| c.weight() == 1).unwrap();
    let columns = 32_768;
    let source = vec![1u128; columns];
    let mut fold = vec![challenge.clone(); columns];
    fold[columns - 1] = empty.clone();
    for magnitude in [32_767, 32_768] {
        let expected = reference::<F128>(&source, 1, columns, &fold, &profile).unwrap();
        assert_eq!(
            expected[0].iter().map(|x| x.unsigned_abs()).max(),
            Some(magnitude)
        );
        assert_eq!(
            kernel::<F128>(&source, 1, columns, &fold, &profile),
            Ok(expected)
        );
        fold[columns - 1] = challenge.clone();
    }
}

#[test]
fn every_geometry_rejection_matches_reference_and_precedes_challenges() {
    let profile = root_profile();
    let valid = challenges(&profile, 3);
    let invalid_profile =
        BinaryChallengeProfile::fixed_weight(BinaryScalarRing::Cyclotomic243, 162).unwrap();
    let invalid = challenges(&invalid_profile, 3);
    for fold in [&valid, &invalid] {
        for (rows, columns, source_len, challenge_len) in [
            (0, 2, 0, 2),
            (2, 0, 0, 0),
            (0, 0, 0, 0),
            (3, 2, 6, 2),
            (2, 3, 6, 3),
            (2, 2, 3, 2),
            (2, 2, 5, 2),
            (2, 2, 4, 1),
            (1, 1, 1, 2),
            (usize::MAX, 2, 0, 2),
            (1usize << (usize::BITS - 1), 2, 0, 2),
        ] {
            let source = vec![0u128; source_len];
            let fold = &fold[..challenge_len];
            let expected = reference::<F128>(&source, rows, columns, fold, &profile);
            assert!(matches!(expected, Err(AkitaError::InvalidInput(_))));
            assert_eq!(
                kernel::<F128>(&source, rows, columns, fold, &profile),
                expected
            );
        }
    }
}

#[test]
fn wrong_challenge_profiles_and_validation_order_match_reference() {
    let profile = root_profile();
    let valid = challenges(&profile, 2);
    let wrong_weight = challenges(
        &BinaryChallengeProfile::fixed_weight(BinaryScalarRing::Cyclotomic243, 162).unwrap(),
        1,
    )
    .remove(0);
    let wrong_signs = challenges(
        &BinaryChallengeProfile::fixed_weight(BinaryScalarRing::Cyclotomic243, 46).unwrap(),
        1,
    )
    .remove(0);
    let sign_error = reference::<F128>(&[0], 1, 1, std::slice::from_ref(&wrong_signs), &profile)
        .expect_err("different profile identity changes deterministic signs");
    assert!(
        matches!(&sign_error, AkitaError::InvalidInput(message) if message == "binary challenge signs do not match the profile rule")
    );
    let weight_error = reference::<F128>(&[0], 1, 1, std::slice::from_ref(&wrong_weight), &profile)
        .expect_err("maximum degree weight exceeds the admitted cap");
    assert_ne!(weight_error, sign_error);
    for (fold, first_error) in [
        (
            vec![wrong_weight.clone(), wrong_signs.clone()],
            weight_error,
        ),
        (vec![wrong_signs, wrong_weight.clone()], sign_error),
    ] {
        assert_eq!(
            reference::<F128>(&[0; 2], 1, 2, &fold, &profile),
            Err(first_error.clone())
        );
        assert_eq!(
            kernel::<F128>(&[0; 2], 1, 2, &fold, &profile),
            Err(first_error)
        );
    }
    for fold in [
        vec![wrong_weight.clone(), valid[1].clone()],
        vec![valid[0].clone(), wrong_weight],
    ] {
        let expected = reference::<F128>(&[0; 2], 1, 2, &fold, &profile);
        assert!(expected.is_err());
        assert_eq!(kernel::<F128>(&[0; 2], 1, 2, &fold, &profile), expected);
    }
    for wrong_profile in [
        BinaryChallengeProfile::bounded_weight(BinaryScalarRing::Cyclotomic243, 0).unwrap(),
        BinaryChallengeProfile::fixed_weight(BinaryScalarRing::Cyclotomic243, 46).unwrap(),
        BinaryChallengeProfile::bounded_weight(BinaryScalarRing::Cyclotomic729, 46).unwrap(),
    ] {
        let expected = reference::<F128>(&[0; 2], 1, 2, &valid, &wrong_profile);
        assert!(expected.is_err());
        assert_eq!(
            kernel::<F128>(&[0; 2], 1, 2, &valid, &wrong_profile),
            expected
        );
    }
    // BinaryChallenge exposes only immutable terms and sampler construction, so
    // duplicate positions, bad signs and out-of-range positions are not public
    // input constructors. Wrong-profile challenges exercise its public errors.
}

/// Source for eight row pairs at `columns` columns, address
/// `column * rows + row`, one zero class per pair: dense; zero; 60% zero column
/// pairs; exactly half; half plus one; first row zero with a dense second row;
/// a single nonzero column pair; every word all ones. A row pair is zero, takes
/// the portable kernel (more than half its column pairs zero) or the scheduled
/// one on AArch64; every class must give the reference's responses.
fn zero_class_source<S: Copy>(
    columns: usize,
    zero: S,
    ones: S,
    mut random: impl FnMut() -> S,
) -> Vec<S> {
    let rows = 16;
    let mut source = vec![zero; rows * columns];
    for column in 0..columns {
        for row in 0..rows {
            let zero_pair = match row / 2 {
                0 | 5 | 7 => false,
                1 => true,
                2 => column % 5 < 3,
                3 => column < columns / 2,
                4 => column <= columns / 2,
                _ => column != columns / 3,
            };
            source[column * rows + row] = match row / 2 {
                _ if zero_pair => zero,
                5 if row.is_multiple_of(2) => zero,
                7 => ones,
                _ => random(),
            };
        }
    }
    source
}

#[test]
fn row_pairs_of_every_zero_class_match_reference() {
    let profile = root_profile();
    let mut rng = StdRng::seed_from_u64(0x2e42);
    for columns in [64, 256] {
        let fold = challenges(&profile, columns);
        let source = zero_class_source(columns, 0u128, u128::MAX, || F128::random_source(&mut rng));
        assert_eq!(
            kernel::<F128>(&source, 16, columns, &fold, &profile),
            reference::<F128>(&source, 16, columns, &fold, &profile),
            "F128 columns={columns}"
        );
        let source = zero_class_source(columns, 0u64, u64::MAX, || F192::random_source(&mut rng));
        assert_eq!(
            kernel::<F192>(&source, 16, columns, &fold, &profile),
            reference::<F192>(&source, 16, columns, &fold, &profile),
            "F192 columns={columns}"
        );
    }
}

/// The i16 boundary for row pairs: `32,767` one-sign inputs per row stay on
/// the narrow kernel, one more moves to the wide one. Each row's response is
/// the count at the term's position, with its sign.
#[test]
fn exact_i16_accumulation_boundary_holds_for_row_pairs() {
    let profile =
        BinaryChallengeProfile::bounded_weight(BinaryScalarRing::Cyclotomic243, 1).unwrap();
    let sampled = challenges(&profile, 4096);
    let empty = sampled.iter().find(|c| c.weight() == 0).unwrap();
    let challenge = sampled.iter().find(|c| c.weight() == 1).unwrap();
    let term = challenge.terms()[0];
    let columns = 32_768;
    let source = vec![1u128; 2 * columns];
    let mut fold = vec![challenge.clone(); columns];
    fold[columns - 1] = empty.clone();
    for magnitude in [32_767i64, 32_768] {
        let mut row = [0i64; 162];
        row[usize::from(term.position)] = i64::from(term.coefficient) * magnitude;
        assert_eq!(
            kernel::<F128>(&source, 2, columns, &fold, &profile),
            Ok(vec![row; 2])
        );
        fold[columns - 1] = challenge.clone();
    }
}

/// Source for eight row octets at `columns` columns, address
/// `column * rows + row`, one zero class per octet: dense; zero; 60% zero
/// columns; exactly half; half plus one; one dense row among zero rows; a
/// single nonzero column; every word all ones. An octet is zero, takes the
/// portable pair kernel (more than half its columns zero) or the scheduled
/// one on x86-64; every class must give the reference's responses.
fn octet_class_source<S: Copy>(
    columns: usize,
    zero: S,
    ones: S,
    mut random: impl FnMut() -> S,
) -> Vec<S> {
    let rows = 64;
    let mut source = vec![zero; rows * columns];
    for column in 0..columns {
        for row in 0..rows {
            let octet = row / 8;
            let zero_column = match octet {
                0 | 5 | 7 => false,
                1 => true,
                2 => column % 5 < 3,
                3 => column < columns / 2,
                4 => column <= columns / 2,
                _ => column != columns / 3,
            };
            source[column * rows + row] = match octet {
                _ if zero_column => zero,
                5 if row % 8 != 3 => zero,
                7 => ones,
                _ => random(),
            };
        }
    }
    source
}

#[test]
fn row_octets_of_every_zero_class_match_reference() {
    let profile = root_profile();
    let mut rng = StdRng::seed_from_u64(0x2e44);
    // 1,024 weight-46 columns exceed i16::MAX: the wide twenty-plane counter.
    for columns in [16, 64, 256, 1024] {
        let fold = challenges(&profile, columns);
        let source =
            octet_class_source(columns, 0u128, u128::MAX, || F128::random_source(&mut rng));
        assert_eq!(
            kernel::<F128>(&source, 64, columns, &fold, &profile),
            reference::<F128>(&source, 64, columns, &fold, &profile),
            "F128 columns={columns}"
        );
        let source = octet_class_source(columns, 0u64, u64::MAX, || F192::random_source(&mut rng));
        assert_eq!(
            kernel::<F192>(&source, 64, columns, &fold, &profile),
            reference::<F192>(&source, 64, columns, &fold, &profile),
            "F192 columns={columns}"
        );
    }
}
