use akita_challenges::FoldChallengeDistribution;
#[cfg(feature = "projected-l2")]
use akita_challenges::OperatorNormRejection;

use crate::sis::sis_l2_table_key_for_collision_sq;
use crate::test_fixtures::committed_params;
use crate::{
    ChallengeFilter, GroupOpenPhaseParams, InnerCommitMatrixParams, OpeningMethod,
    PhysicalL2NormProofShape, SisL2TableDigest, SisModulusProfileId, DEFAULT_SIS_SECURITY_POLICY,
};

const A_RING_DIMENSION: usize = 256;

/// A group packed over the production family of a subring of dimension
/// `subring`, with an L-infinity or an L2 A route.
fn packed_group(subring: usize, l2_route: bool) -> GroupOpenPhaseParams {
    let mut lp = committed_params(A_RING_DIMENSION);
    let group = lp.own_group_mut();
    group.opening.opening_method = OpeningMethod::SubringCoefficientPacking {
        challenge_subring_dimension: subring,
    };
    group.opening.fold_challenge_config =
        FoldChallengeDistribution::production_for_ring_dim(subring).expect("production family");
    if l2_route {
        let width = group.profile.inner.matrix.input_width();
        let table_key = sis_l2_table_key_for_collision_sq(
            DEFAULT_SIS_SECURITY_POLICY,
            SisL2TableDigest::CURRENT,
            SisModulusProfileId::Q128Offset6A23801F,
            A_RING_DIMENSION as u32,
            1u128 << 50,
        )
        .expect("generated L2 key");
        group.profile.inner.matrix = InnerCommitMatrixParams::try_new_l2_with_min_rank(
            table_key,
            width,
            1u128 << 30,
            PhysicalL2NormProofShape::Direct {
                physical_response_len: width * A_RING_DIMENSION,
            },
        )
        .expect("audited L2 matrix");
    }
    *group
}

#[cfg(not(feature = "projected-l2"))]
#[test]
fn packed_group_refuses_an_l2_route_without_the_norm_check() {
    assert!(matches!(
        packed_group(128, true).fold_challenge_family(ChallengeFilter::Unfiltered),
        Err(akita_error::AkitaError::InvalidSetup(_))
    ));
}

#[cfg(feature = "projected-l2")]
#[test]
fn packed_group_on_an_l2_route_draws_under_the_scheduled_filter() {
    let filtered = packed_group(128, true)
        .fold_challenge_family(ChallengeFilter::Certified)
        .unwrap();
    assert_eq!(
        filtered.rejection(),
        Some(OperatorNormRejection::D128_SELECTIVE_L2)
    );
    assert_eq!(filtered.collision_operator_bound(), 13);
    assert_eq!(filtered.set_bits(), 128);

    // A certificate row alone does not filter: the schedule chooses.
    let unfiltered = packed_group(128, true)
        .fold_challenge_family(ChallengeFilter::Unfiltered)
        .unwrap();
    assert_eq!(unfiltered.rejection(), None);
    assert_eq!(unfiltered.collision_operator_bound(), 31);
    assert_eq!(unfiltered.set_bits(), 129);

    // An L-infinity route never filters.
    let linf = packed_group(128, false)
        .fold_challenge_family(ChallengeFilter::Certified)
        .unwrap();
    assert_eq!(linf.rejection(), None);

    // The D64 filter certifies the (31, 11) shell, not the (31, 10) packing
    // family, so a packed D64 group cannot be certified.
    assert!(matches!(
        packed_group(64, true).fold_challenge_family(ChallengeFilter::Certified),
        Err(akita_error::AkitaError::InvalidSetup(_))
    ));
    let d64 = packed_group(64, true)
        .fold_challenge_family(ChallengeFilter::Unfiltered)
        .unwrap();
    assert_eq!(d64.collision_operator_bound(), 51);
}
