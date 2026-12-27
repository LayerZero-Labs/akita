use super::*;
use crate::sis::sis_l2_table_key_for_collision_sq;
use crate::test_fixtures::committed_params;
use crate::{
    InnerCommitMatrixParams, PhysicalL2NormProofShape, SisL2TableDigest, SisModulusProfileId,
    DEFAULT_SIS_SECURITY_POLICY,
};
use akita_challenges::FoldChallengeDistribution;

#[test]
fn accepts_group_local_packing_subring_dimensions() {
    let packing_group = |s| {
        let mut params = committed_params(128);
        params.own_group_mut().opening.opening_method =
            crate::OpeningMethod::SubringCoefficientPacking {
                challenge_subring_dimension: s,
            };
        params.own_group_mut().opening.fold_challenge_config =
            FoldChallengeDistribution::production_for_ring_dim(s).unwrap();
        params.source_encoding = crate::CommittedSourceEncoding::CanonicalCoefficientTable;
        params
    };
    let s64 = packing_group(64);
    let s128 = packing_group(128);
    let groups = [
        OpeningExecutionGroup {
            opening_method: s64.opening_method(),
            inner_commit_matrix: &s64.inner().matrix,
            fold_challenge_config: s64.fold_challenge_config(),
            source_encoding: s64.source_encoding,
            expected_source_encoding: None,
            projected_l2: false,
        },
        OpeningExecutionGroup {
            opening_method: s128.opening_method(),
            inner_commit_matrix: &s128.inner().matrix,
            fold_challenge_config: s128.fold_challenge_config(),
            source_encoding: s128.source_encoding,
            expected_source_encoding: None,
            projected_l2: false,
        },
    ];
    validate_level_opening_execution(0, 2, 1, &groups)
        .expect("each root group owns its challenge subring dimension");
    validate_level_opening_execution(2, 8, 1, &groups)
        .expect("the third multi-chunk fold must admit subring packing");
    for level in [0, 1, 2, 3] {
        validate_level_opening_execution(level, 1, 1, &groups)
            .expect("single-chunk folds also admit subring packing");
    }
}

#[test]
fn rejects_evaluation_trace_at_the_third_multi_chunk_fold() {
    let params = committed_params(128);
    assert_eq!(params.opening_method(), OpeningMethod::EvaluationTrace);
    let groups = [OpeningExecutionGroup {
        opening_method: params.opening_method(),
        inner_commit_matrix: &params.inner().matrix,
        fold_challenge_config: params.fold_challenge_config(),
        source_encoding: params.source_encoding,
        expected_source_encoding: None,
        projected_l2: false,
    }];
    for level in [0, 1] {
        validate_level_opening_execution(level, 1, 1, &groups)
            .expect_err("the first two folds require packing even without chunking");
    }
    validate_level_opening_execution(2, 1, 1, &groups)
        .expect("the single-chunk suffix uses evaluation trace");
    let error = validate_level_opening_execution(0, 1, 4, &groups)
        .expect_err("canonical extension-field roots require packing");
    assert!(error
        .to_string()
        .contains("requires subring coefficient packing"));
    let error = validate_level_opening_execution(2, 8, 1, &groups)
        .expect_err("multi-chunk evaluation trace must be rejected");
    assert!(error
        .to_string()
        .contains("requires subring coefficient packing"));
    validate_level_opening_execution(3, 1, 1, &groups)
        .expect("the suffix after three multi-chunk folds uses evaluation trace");
}

#[test]
fn packing_admits_an_l2_a_route_only_on_a_projected_l2_level() {
    let mut params = committed_params(128);
    let width = params.inner().matrix.input_width();
    let key = sis_l2_table_key_for_collision_sq(
        DEFAULT_SIS_SECURITY_POLICY,
        SisL2TableDigest::CURRENT,
        SisModulusProfileId::Q128Offset6A23801F,
        128,
        1u128 << 50,
    )
    .unwrap();
    let group = params.own_group_mut();
    group.profile.inner.matrix = InnerCommitMatrixParams::try_new_l2_with_min_rank(
        key,
        width,
        1u128 << 30,
        PhysicalL2NormProofShape::Direct {
            physical_response_len: width * 128,
        },
    )
    .unwrap();
    group.opening.opening_method = OpeningMethod::SubringCoefficientPacking {
        challenge_subring_dimension: 128,
    };
    group.opening.fold_challenge_config =
        FoldChallengeDistribution::production_for_ring_dim(128).unwrap();
    let group = |projected_l2| OpeningExecutionGroup {
        opening_method: params.opening_method(),
        inner_commit_matrix: &params.inner().matrix,
        fold_challenge_config: params.fold_challenge_config(),
        source_encoding: params.source_encoding,
        expected_source_encoding: None,
        projected_l2,
    };
    for (level, num_chunks) in [(0, 1), (1, 1), (2, 2)] {
        let error = validate_level_opening_execution(level, num_chunks, 1, &[group(false)])
            .expect_err("a packed L2 A route off a projected-L2 level");
        assert!(
            matches!(&error, AkitaError::InvalidSetup(message)
                if message.contains("coefficient packing requires the L-infinity A security route")),
            "{error:?}"
        );
        let projected = validate_level_opening_execution(level, num_chunks, 1, &[group(true)]);
        if cfg!(feature = "projected-l2") {
            projected.expect("the opening validator admits a projected-L2 packing level");
        } else {
            let error = projected.expect_err("a build without projected L2");
            assert!(
                matches!(&error, AkitaError::UnsupportedSchedule(message)
                    if message.contains("requires the projected-l2 feature")),
                "{error:?}"
            );
        }
    }
}

#[test]
fn packing_requirement_covers_the_first_two_folds_and_all_multi_chunk_folds() {
    for level in 0..5 {
        assert_eq!(fold_requires_coefficient_packing(1, level), level < 2);
        assert!(fold_requires_coefficient_packing(8, level));
    }
}

#[test]
fn split_last_block_requires_exactly_one_omitted_block() {
    let segment = [0u8, 1, 2, 3, 4, 5];
    assert_eq!(
        split_last_block("e", &segment, 4, 2),
        Ok((&segment[..4], &segment[4..]))
    );
    for (len, sent, block) in [(6, 4, 3), (6, 3, 2), (6, 7, 2), (4, 4, 2)] {
        assert!(matches!(
            split_last_block("e", &segment[..len], sent, block),
            Err(AkitaError::Internal(_))
        ));
    }
}
