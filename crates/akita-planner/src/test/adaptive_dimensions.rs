use super::*;

#[test]
fn candidates_enumerate_exact_role_cartesian_product() {
    use akita_config::{policy_of, proof_optimized::fp128::OneHot};

    let policy = policy_of::<OneHot>(akita_params::ChunkedWitnessCfg::default_non_chunked());
    let candidates = dimension_candidates(
        &policy,
        0,
        CommitmentRingDims {
            inner: 128,
            outer: 128,
            opening: 128,
        },
    )
    .expect("adaptive dimension candidates");
    assert_eq!(
        candidates,
        vec![
            CommitmentRingDims::uniform(64),
            CommitmentRingDims {
                inner: 128,
                outer: 64,
                opening: 64,
            },
            CommitmentRingDims {
                inner: 128,
                outer: 64,
                opening: 128,
            },
            CommitmentRingDims {
                inner: 128,
                outer: 128,
                opening: 64,
            },
            CommitmentRingDims::uniform(128),
        ]
    );
}

#[test]
fn fp32_suffix_candidates_use_equal_roles_and_monotone_dimensions() {
    use akita_config::{policy_of, proof_optimized::fp32::OneHot};

    let policy = policy_of::<OneHot>(akita_params::ChunkedWitnessCfg::default_non_chunked());
    let candidates = dimension_candidates(
        &policy,
        akita_schedules::ADAPTIVE_SEARCH_LEVELS,
        CommitmentRingDims::uniform(256),
    )
    .expect("fp32 suffix candidates");
    assert_eq!(
        candidates,
        vec![
            CommitmentRingDims::uniform(64),
            CommitmentRingDims::uniform(128)
        ]
    );
    let after_drop = dimension_candidates(
        &policy,
        akita_schedules::ADAPTIVE_SEARCH_LEVELS + 1,
        CommitmentRingDims::uniform(64),
    )
    .expect("fp32 suffix candidates after D64 transition");
    assert_eq!(after_drop, vec![CommitmentRingDims::uniform(64)]);
}

#[test]
fn suffix_candidates_pair_each_suffix_dimension_with_narrow_outer_and_opening_dimensions() {
    use crate::RingDimensionSchedule;
    use akita_config::{policy_of, proof_optimized::fp128::Dense};

    const A_DIMENSIONS: &[usize] = &[64, 128];
    const B_D_DIMENSIONS: &[usize] = &[32, 64, 128];
    let dims = |inner, outer, opening| CommitmentRingDims {
        inner,
        outer,
        opening,
    };
    let policy = PlannerPolicy {
        ring_dimension_schedule: RingDimensionSchedule {
            num_search_levels: akita_schedules::ADAPTIVE_SEARCH_LEVELS,
            suffix_dimensions: A_DIMENSIONS,
            potential_a_dimensions: A_DIMENSIONS,
            potential_b_dimensions: B_D_DIMENSIONS,
            potential_d_dimensions: B_D_DIMENSIONS,
        },
        ..policy_of::<Dense>(akita_params::ChunkedWitnessCfg::default_non_chunked())
    };
    let suffix_level = akita_schedules::ADAPTIVE_SEARCH_LEVELS;
    assert_eq!(
        dimension_candidates(&policy, suffix_level, CommitmentRingDims::uniform(128)).unwrap(),
        vec![
            dims(64, 32, 32),
            dims(64, 32, 64),
            dims(64, 64, 32),
            CommitmentRingDims::uniform(64),
            dims(128, 32, 32),
            dims(128, 32, 128),
            dims(128, 128, 32),
            CommitmentRingDims::uniform(128),
        ]
    );
    // A narrow B ceiling bounds only B: A and D still reach D128.
    assert_eq!(
        dimension_candidates(&policy, suffix_level, dims(128, 32, 128)).unwrap(),
        vec![
            dims(64, 32, 32),
            dims(64, 32, 64),
            dims(128, 32, 32),
            dims(128, 32, 128),
        ]
    );
    let memo_ceiling = |ceiling| suffix_ceiling(A_DIMENSIONS, ceiling).unwrap();
    assert_eq!(memo_ceiling(dims(128, 32, 128)), dims(128, 32, 128));
    assert_eq!(
        memo_ceiling(dims(128, 64, 128)),
        CommitmentRingDims::uniform(64)
    );
    assert_eq!(
        memo_ceiling(dims(128, 128, 64)),
        CommitmentRingDims::uniform(64)
    );
}
