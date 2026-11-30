use super::common::{FixedDraw, TestHost};
use akita_algebra::binary::{BinaryField128 as F128, BinaryField192 as F192};
use akita_challenges::{
    BinaryChallenge, BinaryChallengeProfile, BinaryChallengeSampler, BinaryScalarRing,
};
use akita_cpu_backend::kernels::binary::fold::{
    fold_integer as kernel, fold_integer_wide as reference,
};
use akita_cpu_backend::kernels::binary::fold_wide::{
    fold_integer_wide_counted as wide, WIDE_FOLD_WEIGHT_BOUND,
};
use rand::{rngs::StdRng, SeedableRng};

fn root_profile() -> BinaryChallengeProfile {
    BinaryChallengeProfile::bounded_weight(BinaryScalarRing::Cyclotomic243, 46).unwrap()
}

fn challenges(profile: &BinaryChallengeProfile, columns: usize) -> Vec<BinaryChallenge> {
    BinaryChallengeSampler::new(profile.clone())
        .sample_challenges(&mut FixedDraw, columns)
        .unwrap()
}

fn weight_sum(fold: &[BinaryChallenge]) -> usize {
    fold.iter().map(BinaryChallenge::weight).sum()
}

fn random_wide_cases<H: TestHost>() {
    let profile = root_profile();
    for (seed, rows, columns) in [(0x1024, 4, 1024), (0x2048, 2, 2048), (0x0512, 4, 512)] {
        let fold = challenges(&profile, columns);
        let mut rng = StdRng::seed_from_u64(seed);
        let source = (0..rows * columns)
            .map(|_| H::random_source(&mut rng))
            .collect::<Vec<_>>();
        let expected = reference::<H>(&source, rows, columns, &fold, &profile);
        assert!(expected.is_ok());
        assert_eq!(wide::<H>(&source, rows, columns, &fold, &profile), expected);
        // The narrow entry point dispatches C = 1024 and 2048 to the wide counter.
        assert_eq!(
            kernel::<H>(&source, rows, columns, &fold, &profile),
            expected
        );
        if columns >= 1024 {
            assert!(weight_sum(&fold) > i16::MAX as usize);
        }
    }
}

#[test]
fn random_wide_columns_match_reference_for_both_switch_fields() {
    random_wide_cases::<F128>();
    random_wide_cases::<F192>();
}

#[test]
fn zero_all_ones_and_sparse_words_at_one_thousand_columns_match_reference() {
    let profile = root_profile();
    let (rows, columns) = (8, 1024);
    let fold = challenges(&profile, columns);
    for word in [0, u128::MAX] {
        let source = vec![word; rows * columns];
        assert_eq!(
            wide::<F128>(&source, rows, columns, &fold, &profile),
            reference::<F128>(&source, rows, columns, &fold, &profile)
        );
    }
    let mut rng = StdRng::seed_from_u64(0x5a7e);
    let mut source = (0..rows * columns)
        .map(|_| F128::random_source(&mut rng))
        .collect::<Vec<_>>();
    for (index, word) in source.iter_mut().enumerate() {
        if index % 5 == 0 || index % rows >= 6 {
            *word = 0;
        }
    }
    assert_eq!(
        kernel::<F128>(&source, rows, columns, &fold, &profile),
        reference::<F128>(&source, rows, columns, &fold, &profile)
    );
}

/// Repeat one maximal-weight challenge and the source word that maximizes one
/// output coefficient over every u128 word (the narrow kernel's extremal case).
#[test]
fn maximal_coefficient_at_one_and_two_thousand_columns_matches_reference() {
    let profile = root_profile();
    let challenge = challenges(&profile, 512)
        .into_iter()
        .find(|c| c.weight() == 46)
        .unwrap();
    let basis = (0..128)
        .map(|bit| {
            reference::<F128>(
                &[1u128 << bit],
                1,
                1,
                std::slice::from_ref(&challenge),
                &profile,
            )
            .unwrap()[0]
        })
        .collect::<Vec<_>>();
    let (target, sign) = (0..162)
        .flat_map(|target| [-1i64, 1].map(move |sign| (target, sign)))
        .max_by_key(|&(target, sign)| {
            basis
                .iter()
                .map(|row| (sign * row[target]).max(0))
                .sum::<i64>()
        })
        .unwrap();
    let word = basis.iter().enumerate().fold(0u128, |word, (bit, row)| {
        word | if sign * row[target] > 0 {
            1u128 << bit
        } else {
            0
        }
    });
    for columns in [1024, 2048, 16_384] {
        let fold = vec![challenge.clone(); columns];
        assert!(weight_sum(&fold) > i16::MAX as usize);
        assert!(weight_sum(&fold) <= WIDE_FOLD_WEIGHT_BOUND);
        for word in [word, u128::MAX] {
            let source = vec![word; columns];
            let expected = reference::<F128>(&source, 1, columns, &fold, &profile).unwrap();
            assert_eq!(
                wide::<F128>(&source, 1, columns, &fold, &profile),
                Ok(expected.clone())
            );
            assert_eq!(
                kernel::<F128>(&source, 1, columns, &fold, &profile),
                Ok(expected)
            );
        }
    }
}

/// The counter holds exactly `2^20 - 1` one-sign inputs; one more defers to
/// the reference. Both give the reference's result.
#[test]
fn exact_twenty_bit_accumulation_boundary_matches_reference() {
    let profile =
        BinaryChallengeProfile::bounded_weight(BinaryScalarRing::Cyclotomic243, 1).unwrap();
    let sampled = challenges(&profile, 4096);
    let empty = sampled.iter().find(|c| c.weight() == 0).unwrap();
    let challenge = sampled.iter().find(|c| c.weight() == 1).unwrap();
    let columns = 1 << 20;
    let source = vec![1u128; columns];
    let mut fold = vec![challenge.clone(); columns];
    fold[columns - 1] = empty.clone();
    for magnitude in [WIDE_FOLD_WEIGHT_BOUND, WIDE_FOLD_WEIGHT_BOUND + 1] {
        assert_eq!(weight_sum(&fold), magnitude);
        let expected = reference::<F128>(&source, 1, columns, &fold, &profile).unwrap();
        assert_eq!(
            expected[0].iter().map(|x| x.unsigned_abs()).max(),
            Some(magnitude as u64)
        );
        assert_eq!(
            wide::<F128>(&source, 1, columns, &fold, &profile),
            Ok(expected)
        );
        fold[columns - 1] = challenge.clone();
    }
}

#[test]
fn geometry_and_profile_rejections_match_reference() {
    let profile = root_profile();
    let valid = challenges(&profile, 2);
    for (rows, columns, source_len, challenge_len) in
        [(0, 2, 0, 2), (3, 2, 6, 2), (2, 2, 3, 2), (2, 2, 4, 1)]
    {
        let source = vec![0u128; source_len];
        let fold = &valid[..challenge_len];
        let expected = reference::<F128>(&source, rows, columns, fold, &profile);
        assert!(expected.is_err());
        assert_eq!(
            wide::<F128>(&source, rows, columns, fold, &profile),
            expected
        );
    }
    let wrong = BinaryChallengeProfile::fixed_weight(BinaryScalarRing::Cyclotomic243, 46).unwrap();
    let expected = reference::<F128>(&[0; 2], 1, 2, &valid, &wrong);
    assert!(expected.is_err());
    assert_eq!(wide::<F128>(&[0; 2], 1, 2, &valid, &wrong), expected);
}

/// The twenty-bit boundary for row pairs: `2^20 - 1` one-sign inputs per row,
/// the most the wide kernel accepts, in one counter. Each row's response is
/// the count at the term's position, with its sign.
#[test]
fn exact_twenty_bit_accumulation_boundary_holds_for_row_pairs() {
    let profile =
        BinaryChallengeProfile::bounded_weight(BinaryScalarRing::Cyclotomic243, 1).unwrap();
    let sampled = challenges(&profile, 4096);
    let empty = sampled.iter().find(|c| c.weight() == 0).unwrap();
    let challenge = sampled.iter().find(|c| c.weight() == 1).unwrap();
    let term = challenge.terms()[0];
    let columns = 1 << 20;
    let source = vec![1u128; 2 * columns];
    let mut fold = vec![challenge.clone(); columns];
    fold[columns - 1] = empty.clone();
    assert_eq!(weight_sum(&fold), WIDE_FOLD_WEIGHT_BOUND);
    let mut row = [0i64; 162];
    row[usize::from(term.position)] = i64::from(term.coefficient) * WIDE_FOLD_WEIGHT_BOUND as i64;
    assert_eq!(
        wide::<F128>(&source, 2, columns, &fold, &profile),
        Ok(vec![row; 2])
    );
}

/// Wide-geometry row pairs (1,024 columns, weight-46 challenges): dense,
/// zero, mostly zero, and dense with scattered zero column pairs, in one fold.
#[test]
fn wide_row_pairs_of_every_zero_class_match_reference() {
    let profile = root_profile();
    let (rows, columns) = (8, 1024);
    let fold = challenges(&profile, columns);
    let mut rng = StdRng::seed_from_u64(0x2e43);
    let mut source = (0..rows * columns)
        .map(|_| F128::random_source(&mut rng))
        .collect::<Vec<_>>();
    for (index, word) in source.iter_mut().enumerate() {
        let (column, pair) = (index / rows, index % rows / 2);
        let zero = match pair {
            1 => true,
            2 => !column.is_multiple_of(4),
            3 => column.is_multiple_of(7),
            _ => false,
        };
        if zero {
            *word = 0;
        }
    }
    assert_eq!(
        kernel::<F128>(&source, rows, columns, &fold, &profile),
        reference::<F128>(&source, rows, columns, &fold, &profile)
    );
}

/// The twenty-bit boundary for row octets: `2^20 - 1` one-sign inputs per row
/// in one counter, eight rows, the most the wide kernel accepts.
#[test]
fn exact_twenty_bit_accumulation_boundary_holds_for_row_octets() {
    let profile =
        BinaryChallengeProfile::bounded_weight(BinaryScalarRing::Cyclotomic243, 1).unwrap();
    let sampled = challenges(&profile, 4096);
    let empty = sampled.iter().find(|c| c.weight() == 0).unwrap();
    let challenge = sampled.iter().find(|c| c.weight() == 1).unwrap();
    let term = challenge.terms()[0];
    let columns = 1 << 20;
    let source = vec![1u128; 8 * columns];
    let mut fold = vec![challenge.clone(); columns];
    fold[columns - 1] = empty.clone();
    assert_eq!(weight_sum(&fold), WIDE_FOLD_WEIGHT_BOUND);
    let mut row = [0i64; 162];
    row[usize::from(term.position)] = i64::from(term.coefficient) * WIDE_FOLD_WEIGHT_BOUND as i64;
    assert_eq!(
        wide::<F128>(&source, 8, columns, &fold, &profile),
        Ok(vec![row; 8])
    );
}
