use super::*;
use akita_config::{policy_of, proof_optimized::fp128::Dense, CommitmentConfig};
use akita_params::{
    ChunkedWitnessCfg, CommittedGroupBatchProfile, TerminalCoeffWidth, TerminalResponsePolicyId,
};
use akita_schedules::ResolvedScheduleRow;

#[test]
fn opted_in_plan_carries_the_terminal_width_its_audit_requires() {
    let mut policy = policy_of::<Dense>(ChunkedWitnessCfg::default_non_chunked());
    policy.terminal_response_policy = TerminalResponsePolicyId::I32CellsSearchedRiceV1;
    let planned = find_schedule(
        &ScheduleLookupKey::single(PolynomialGroupLayout::singleton(16)),
        Dense::committed_source_contract().unwrap(),
        &[],
        &policy,
        Dense::ring_challenge_config,
    );
    if policy.terminal_response_policy.validate().is_err() {
        assert!(matches!(planned, Err(AkitaError::UnsupportedSchedule(_))));
        return;
    }
    let schedule = planned.unwrap().schedule;
    let terminal = &schedule.terminal;
    let cap = terminal.response_l2_sq_cap().expect("an L2-route terminal");
    let producer = &schedule.recursive_folds.last().unwrap().params;
    // Hölder: each coefficient of `z = Σ_b c_b·s_b` is at most
    // `Σ_b ‖c_b‖₁·‖s_b‖∞`, and fp128 commits its source unprojected.
    let honest_bound = terminal.blocks.live_blocks as u128
        * terminal.fold_challenge_config.l1_norm() as u128
        * (1u128 << (producer.witness_log_basis() - 1));
    assert!(honest_bound <= i16::MAX as u128 && cap.isqrt() > i16::MAX as u128);
    let group = &terminal.response_shape.layout.groups[0];
    assert_eq!(group.coeff_width, TerminalCoeffWidth::I16);
    let profiles = CommittedGroupBatchProfile {
        final_group: schedule.root.params.own_group().profile,
        precommitteds: vec![],
    };
    ResolvedScheduleRow::try_new(profiles.clone(), schedule.clone(), &policy)
        .expect("the audit admits the width the planner fixed");

    let mut cap_root_cells = schedule;
    cap_root_cells.terminal.response_shape.layout.groups[0].coeff_width = TerminalCoeffWidth::I32 {
        x_term: cap.isqrt(),
    };
    cap_root_cells
        .terminal
        .validate_terminal_coeff_width()
        .expect("the per-proof check admits cells up to the cap root");
    assert!(matches!(
        ResolvedScheduleRow::try_new(profiles, cap_root_cells, &policy),
        Err(AkitaError::InvalidSetup(_))
    ));
}
