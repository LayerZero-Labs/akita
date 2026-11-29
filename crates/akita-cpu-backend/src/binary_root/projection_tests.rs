use super::*;

#[test]
fn projection_successor_contains_only_response_and_image_segments() {
    let input = fixture();
    let relation = build(&input).unwrap();
    let (plan, digits) =
        BinaryRootRelation::successor_table(&relation.response, &relation.images, 256).unwrap();
    assert_eq!(plan.segments().len(), 2);
    assert_eq!(plan.segments()[0].elements, relation.response.len());
    assert_eq!(plan.segments()[0].digits, 4);
    assert_eq!(plan.segments()[1].elements, relation.images.len());
    assert_eq!(plan.segments()[1].digits, 8);
    let table = digits
        .iter()
        .map(|&digit| Prime128Offset275::from_i64(i64::from(digit)))
        .collect::<Vec<_>>();
    plan.validate_digit_table(&table).unwrap();
    assert!(
        BinaryRootRelation::successor_table(&relation.response, &relation.images, 648).is_err()
    );
    // Every residual remains an integer construction witness. Its coefficients
    // are neither another successor segment nor an unauthenticated P-zero row.
    assert!(relation
        .rows
        .iter()
        .any(|row| row.remainder.iter().any(|&x| x != 0)));
}

#[test]
fn projection_replay_rejects_malformed_challenges_and_nondivisible_images() {
    let mut input = fixture();
    let original = build(&input).unwrap();
    let replay = |input: &Fixture, challenges: &Challenges| {
        BinaryRootRelation::from_response(
            &input.descriptor,
            &input.matrix,
            original.response.clone(),
            &input.images,
            challenges,
            FoldChallengeDistribution::BinaryRoot,
        )
    };
    for coefficient in [0, D / 2, D - 1] {
        let original = input.images[0][coefficient];
        input.images[0][coefficient] = Q24Image::from_centered(original.centered() + 1).unwrap();
        assert!(replay(&input, &input.challenges).is_err());
        input.images[0][coefficient] = original;
    }
    let mut sparse = input.challenges.as_slice().to_vec();
    sparse[0].coeffs[0] = 2;
    let malformed = Challenges::from_sparse(sparse, 2, 2).unwrap();
    assert!(replay(&input, &malformed).is_err());
    let mut sparse = input.challenges.as_slice().to_vec();
    sparse[0].positions[0] = 162;
    let malformed = Challenges::from_sparse(sparse, 2, 2).unwrap();
    assert!(replay(&input, &malformed).is_err());
    let wrong_geometry =
        Challenges::from_sparse(input.challenges.as_slice().to_vec(), 4, 1).unwrap();
    assert!(replay(&input, &wrong_geometry).is_err());
    let replayed = replay(&input, &input.challenges).unwrap();
    for (left, right) in original.rows.iter().zip(replayed.rows) {
        assert_eq!(left.remainder, right.remainder);
        assert_eq!(left.quotient, right.quotient);
    }
}

#[test]
fn limb_remainders_equal_transform_remainders_and_reject_like_them() {
    // The full-window fixture carries a non-canonical q24 image coefficient.
    for input in [fixture(), full_window_fixture()] {
        let relation = build(&input).unwrap();
        let actual = BinaryRootRelation::remainders(
            &input.descriptor,
            &input.matrix,
            &relation.response,
            &input.images,
            &input.challenges,
            FoldChallengeDistribution::BinaryRoot,
        )
        .unwrap();
        assert!(actual
            .iter()
            .eq(relation.rows.iter().map(|row| &row.remainder)));
    }
    let mut input = fixture();
    let relation = build(&input).unwrap();
    let remainders = |input: &Fixture, challenges: &Challenges| {
        BinaryRootRelation::remainders(
            &input.descriptor,
            &input.matrix,
            &relation.response,
            &input.images,
            challenges,
            FoldChallengeDistribution::BinaryRoot,
        )
    };
    for coefficient in [0, D / 2, D - 1] {
        let original = input.images[0][coefficient];
        input.images[0][coefficient] = Q24Image::from_centered(original.centered() + 1).unwrap();
        assert!(remainders(&input, &input.challenges).is_err());
        input.images[0][coefficient] = original;
    }
    let mut sparse = input.challenges.as_slice().to_vec();
    sparse[0].coeffs[0] = 2;
    let malformed = Challenges::from_sparse(sparse, 2, 2).unwrap();
    assert!(remainders(&input, &malformed).is_err());
    let mut response = relation.response.clone();
    response[0][0] = i128::from(BINARY_RESPONSE_INTERVAL.1) + 1;
    assert!(BinaryRootRelation::remainders(
        &input.descriptor,
        &input.matrix,
        &response,
        &input.images,
        &input.challenges,
        FoldChallengeDistribution::BinaryRoot,
    )
    .is_err());
}

/// Remainders read from prepared A transforms equal the transform-free ones
/// and the reference rows: for every prepared domain set (all three primes,
/// q24 only, none), for transforms built here from the centered matrix and
/// for those the backend keeps (the commitment's q24 matrix and the
/// adjoint's limb domains). A transform table of the wrong length rejects.
#[test]
fn limb_remainders_read_prepared_matrix_transforms() {
    use akita_algebra::{TrinomialLimbDomain, TrinomialLimbSlots};
    const P1: u32 = 268_433_353;
    const P2: u32 = 134_217_649;
    for input in [fixture(), full_window_fixture()] {
        let relation = build(&input).unwrap();
        let expected = relation
            .rows
            .iter()
            .map(|row| row.remainder)
            .collect::<Vec<_>>();
        // Row-major transforms of every matrix entry in one limb domain.
        let transform = |prime: u32| {
            let domain = TrinomialLimbDomain::new(prime).unwrap();
            input
                .matrix
                .iter()
                .flatten()
                .map(|element| {
                    let centered = element.map(|value| i32::try_from(value).unwrap());
                    let mut slots = domain.zero_slots();
                    domain.forward_centered(&centered, &mut slots).unwrap();
                    slots
                })
                .collect::<Vec<_>>()
        };
        let (q24, p1, p2) = (transform(Q24), transform(P1), transform(P2));
        let all = |prime: u32| match prime {
            Q24 => Some(q24.as_slice()),
            P1 => Some(p1.as_slice()),
            P2 => Some(p2.as_slice()),
            _ => None,
        };
        let only_q24 = |prime: u32| (prime == Q24).then_some(q24.as_slice());
        let none = |_: u32| None;
        // The backend's own tables: q24 from the commitment's prepared
        // matrix, the other domains from the adjoint.
        let rows = input.matrix[0].len();
        let residues = input
            .matrix
            .iter()
            .flatten()
            .flat_map(|element| element.map(|value| value.rem_euclid(i128::from(Q24)) as u32))
            .collect::<Vec<_>>();
        let commit = crate::kernels::binary::limb_commit::PreparedLimbCommitMatrix::prepare(
            Q24,
            D,
            input.matrix.len(),
            rows,
            &residues,
        )
        .unwrap();
        let adjoint = akita_types::binary::PreparedBinaryA::new(std::sync::Arc::new(
            input.matrix.clone(),
        ))
        .unwrap();
        assert!(adjoint.transforms(P1).is_some() && adjoint.transforms(P2).is_some());
        let backend = |prime: u32| {
            if prime == commit.domain().prime() {
                Some(commit.matrix_ntt())
            } else {
                adjoint.transforms(prime)
            }
        };
        type Lookup<'a> = &'a dyn Fn(u32) -> Option<&'a [TrinomialLimbSlots]>;
        let lookups: [Lookup<'_>; 4] = [&all, &only_q24, &none, &backend];
        for lookup in lookups {
            let actual = BinaryRootRelation::remainders_with(
                &input.descriptor,
                &input.matrix,
                lookup,
                &relation.response,
                &input.images,
                &input.challenges,
                FoldChallengeDistribution::BinaryRoot,
            )
            .unwrap();
            assert_eq!(actual, expected);
        }
        let short = |prime: u32| (prime == P1).then_some(&p1[1..]);
        assert!(BinaryRootRelation::remainders_with(
            &input.descriptor,
            &input.matrix,
            &short,
            &relation.response,
            &input.images,
            &input.challenges,
            FoldChallengeDistribution::BinaryRoot,
        )
        .is_err());
    }
}
