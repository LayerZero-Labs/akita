use super::*;
use akita_config::{policy_of, proof_optimized::fp128::Dense, CommitmentConfig};
use akita_params::{
    ChunkedWitnessCfg, CommittedGroupBatchProfile, ProjectedL2Placement, PROVER_CAPACITY,
};
use akita_schedules::ResolvedScheduleRow;

#[test]
fn a_placed_projected_level_is_admitted_and_fits_the_prover() {
    let mut policy = policy_of::<Dense>(ChunkedWitnessCfg::default_non_chunked());
    let placement = ProjectedL2Placement {
        fold_level: 2,
        response_fold_digits: 2,
        response_log_basis: 8,
        outer_opening_ring_dims: &[32, 64, 128, 256],
    };
    policy.projected_l2 = Some(placement);
    let planned = find_schedule(
        &ScheduleLookupKey::single(PolynomialGroupLayout::singleton(16)),
        Dense::committed_source_contract().unwrap(),
        &[],
        &policy,
        Dense::ring_challenge_config,
    );
    if placement.validate(policy.sis_modulus_profile).is_err() {
        assert!(matches!(planned, Err(AkitaError::InvalidSetup(_))));
        return;
    }
    let schedule = planned.unwrap().schedule;
    let levels: Vec<_> = std::iter::once(&schedule.root)
        .chain(&schedule.recursive_folds)
        .map(|fold| fold.params.projected_l2.is_some())
        .collect();
    assert_eq!(
        levels.iter().position(|&projected| projected),
        Some(2),
        "{levels:?}"
    );
    assert_eq!(levels.iter().filter(|&&projected| projected).count(), 1);
    schedule
        .validate_fold_response_capacity(policy.claim_ext_degree, &PROVER_CAPACITY)
        .unwrap();
    let profiles = CommittedGroupBatchProfile {
        final_group: schedule.root.params.own_group().profile,
        precommitteds: vec![],
    };
    ResolvedScheduleRow::try_new(profiles, schedule, &policy).unwrap();
}
