use akita_challenges::FoldChallengeDistribution;
#[cfg(feature = "projected-l2")]
use akita_challenges::{FoldChallengeSymmetry, OperatorNormRejection};

use crate::sis::sis_l2_table_key_for_collision_sq;
use crate::test_fixtures::committed_params;
#[cfg(feature = "projected-l2")]
use crate::ChallengeFilter;
use crate::{
    FoldChallengeRule, GroupOpenPhaseParams, InnerCommitMatrixParams, OpeningMethod,
    PhysicalL2NormProofShape, SisL2TableDigest, SisModulusProfileId, DEFAULT_SIS_SECURITY_POLICY,
};

const A_RING_DIMENSION: usize = 256;

/// An L2 A of ring dimension `ring_d` and input width `width`.
fn l2_inner_matrix(ring_d: usize, width: usize) -> InnerCommitMatrixParams {
    let table_key = sis_l2_table_key_for_collision_sq(
        DEFAULT_SIS_SECURITY_POLICY,
        SisL2TableDigest::CURRENT,
        SisModulusProfileId::Q128Offset6A23801F,
        ring_d as u32,
        1u128 << 50,
    )
    .expect("generated L2 key");
    InnerCommitMatrixParams::try_new_l2_with_min_rank(
        table_key,
        width,
        1u128 << 30,
        PhysicalL2NormProofShape::Direct {
            physical_response_len: width * ring_d,
        },
    )
    .expect("audited L2 matrix")
}

/// A group with A of ring dimension `ring_d`, on an L-infinity or an L2 A
/// route.
fn group(ring_d: usize, l2_route: bool) -> GroupOpenPhaseParams {
    let mut lp = committed_params(ring_d);
    let group = lp.own_group_mut();
    if l2_route {
        let width = group.profile.inner.matrix.input_width();
        group.profile.inner.matrix = l2_inner_matrix(ring_d, width);
    }
    *group
}

/// A group packed over the production family of a subring of dimension
/// `subring`, with an L-infinity or an L2 A route.
fn packed_group(subring: usize, l2_route: bool) -> GroupOpenPhaseParams {
    let mut group = group(A_RING_DIMENSION, l2_route);
    group.opening.opening_method = OpeningMethod::SubringCoefficientPacking {
        challenge_subring_dimension: subring,
    };
    group.opening.fold_challenge_config =
        FoldChallengeDistribution::production_for_ring_dim(subring).expect("production family");
    group
}

#[cfg(not(feature = "projected-l2"))]
#[test]
fn packed_group_refuses_an_l2_route_without_the_norm_check() {
    assert!(matches!(
        packed_group(128, true).fold_challenge_family(FoldChallengeRule::SelectiveL2),
        Err(akita_error::AkitaError::InvalidSetup(_))
    ));
    // A projected-L2 level's packed group needs the feature, not another
    // A route.
    assert!(matches!(
        packed_group(128, true).fold_challenge_family(FoldChallengeRule::ProjectedL2(
            crate::ChallengeFilter::Unfiltered
        )),
        Err(akita_error::AkitaError::UnsupportedSchedule(message))
            if message.contains("requires the projected-l2 feature")
    ));
}

#[cfg(feature = "projected-l2")]
#[test]
fn packed_group_on_an_l2_route_draws_under_its_subring_filter() {
    let filtered = packed_group(128, true)
        .fold_challenge_family(FoldChallengeRule::SelectiveL2)
        .unwrap();
    assert_eq!(
        filtered.rejection(),
        Some(OperatorNormRejection::D128_SELECTIVE_L2)
    );
    assert_eq!(filtered.collision_operator_bound(), 13);
    assert_eq!(filtered.set_bits(), 128);
    assert_eq!(
        filtered.symmetry(),
        FoldChallengeSymmetry::SignedAutomorphism
    );

    let unfiltered = packed_group(128, false)
        .fold_challenge_family(FoldChallengeRule::SelectiveL2)
        .unwrap();
    assert_eq!(unfiltered.rejection(), None);
    assert_eq!(unfiltered.collision_operator_bound(), 31);
    assert_eq!(unfiltered.set_bits(), 129);
    assert_eq!(unfiltered.symmetry(), FoldChallengeSymmetry::Identity);

    // The D64 filter certifies the (31, 11) shell, not the (31, 10) packing
    // family, so a packed D64 group on an L2 route draws unfiltered.
    let d64 = packed_group(64, true)
        .fold_challenge_family(FoldChallengeRule::SelectiveL2)
        .unwrap();
    assert_eq!(d64.rejection(), None);
    assert_eq!(d64.collision_operator_bound(), 51);
    assert_eq!(d64.symmetry(), FoldChallengeSymmetry::Identity);
}

#[cfg(feature = "projected-l2")]
#[test]
fn packed_group_on_a_projected_level_draws_under_its_filter() {
    let filtered = packed_group(128, true)
        .fold_challenge_family(FoldChallengeRule::ProjectedL2(ChallengeFilter::Certified))
        .unwrap();
    assert_eq!(
        filtered.rejection(),
        Some(OperatorNormRejection::D128_SELECTIVE_L2)
    );
    assert_eq!(
        filtered.symmetry(),
        FoldChallengeSymmetry::SignedAutomorphism
    );

    // A certificate row alone does not filter: the schedule chooses.
    let unfiltered = packed_group(128, true)
        .fold_challenge_family(FoldChallengeRule::ProjectedL2(ChallengeFilter::Unfiltered))
        .unwrap();
    assert_eq!(unfiltered.rejection(), None);
    assert_eq!(unfiltered.set_bits(), 129);
    assert_eq!(unfiltered.symmetry(), FoldChallengeSymmetry::Identity);

    assert!(matches!(
        packed_group(64, true)
            .fold_challenge_family(FoldChallengeRule::ProjectedL2(ChallengeFilter::Certified)),
        Err(akita_error::AkitaError::InvalidSetup(_))
    ));
    // A packed group on an L-infinity A route draws unfiltered; a certified
    // choice there is an error, not ignored.
    assert!(matches!(
        packed_group(128, false)
            .fold_challenge_family(FoldChallengeRule::ProjectedL2(ChallengeFilter::Certified)),
        Err(akita_error::AkitaError::InvalidSetup(message)) if message.contains("L-infinity")
    ));
}

#[cfg(feature = "projected-l2")]
#[test]
fn evaluation_trace_group_on_a_projected_level_draws_under_its_filter() {
    use akita_challenges::D64_SELECTIVE_L2_CHALLENGE_CONFIG;

    // At 128 the certified family is the production one. A digit-range
    // level's selective-L2 draw is not symmetrized; a projected-L2 level's
    // certified draw is.
    let d128 = group(128, true);
    let selective = d128
        .fold_challenge_family(FoldChallengeRule::SelectiveL2)
        .unwrap();
    assert_eq!(
        selective.rejection(),
        Some(OperatorNormRejection::D128_SELECTIVE_L2)
    );
    assert_eq!(selective.symmetry(), FoldChallengeSymmetry::Identity);
    let unfiltered = d128
        .fold_challenge_family(FoldChallengeRule::ProjectedL2(ChallengeFilter::Unfiltered))
        .unwrap();
    assert_eq!(unfiltered.rejection(), None);
    assert_eq!(unfiltered.symmetry(), FoldChallengeSymmetry::Identity);
    let certified = d128
        .fold_challenge_family(FoldChallengeRule::ProjectedL2(ChallengeFilter::Certified))
        .unwrap();
    assert_eq!(
        certified.rejection(),
        Some(OperatorNormRejection::D128_SELECTIVE_L2)
    );
    assert_eq!(
        certified.symmetry(),
        FoldChallengeSymmetry::SignedAutomorphism
    );

    // At 64 only the (31, 11) shell has a certificate row.
    let mut d64 = group(64, true);
    assert!(matches!(
        d64.fold_challenge_family(FoldChallengeRule::ProjectedL2(ChallengeFilter::Certified)),
        Err(akita_error::AkitaError::InvalidSetup(_))
    ));
    d64.opening.fold_challenge_config =
        FoldChallengeDistribution::SignedSparse(D64_SELECTIVE_L2_CHALLENGE_CONFIG);
    let certified = d64
        .fold_challenge_family(FoldChallengeRule::ProjectedL2(ChallengeFilter::Certified))
        .unwrap();
    assert_eq!(
        certified.rejection(),
        Some(OperatorNormRejection::D64_SELECTIVE_L2)
    );
    assert_eq!(certified.collision_operator_bound(), 18);
    assert_eq!(
        certified.symmetry(),
        FoldChallengeSymmetry::SignedAutomorphism
    );

    // At 256 and 512 the certified family is the production shell under its
    // projected-L2 certificate row. The 512 group takes the 256 group's
    // geometry with A and the family at 512.
    for (ring_d, rejection) in [
        (256, OperatorNormRejection::D256_PROJECTED_L2),
        (512, OperatorNormRejection::D512_PROJECTED_L2),
    ] {
        let mut group = group(256, true);
        let width = group.profile.inner.matrix.input_width();
        group.profile.inner.matrix = l2_inner_matrix(ring_d, width);
        group.opening.fold_challenge_config =
            FoldChallengeDistribution::production_for_ring_dim(ring_d).unwrap();
        let certified = group
            .fold_challenge_family(FoldChallengeRule::ProjectedL2(ChallengeFilter::Certified))
            .unwrap();
        assert_eq!(certified.rejection(), Some(rejection));
        assert_eq!(certified.collision_operator_bound(), 11);
        assert_eq!(
            certified.symmetry(),
            FoldChallengeSymmetry::SignedAutomorphism
        );
    }
}
