//! Manual runs of the every-level projected-L2 search on the projected-L2
//! schedule set's rows, beside the rows its replay tables plan and the
//! catalog's rows planned without a placement. Each prints the objective
//! and, per level, the rings, ranks, radices, split, opening, payload,
//! relation mode, norm check and setup field elements, the verifier's direct
//! reads among them.
use super::*;
use akita_config::proof_optimized::projected_l2::{
    Fp128DenseProjectedL2, Fp128OneHotProjectedL2, Fp64DenseProjectedL2,
};
use akita_config::{policy_of, CommitmentConfig};
use akita_params::ChunkedWitnessCfg;
use std::time::Instant;

/// Print `planned`'s objective and its levels.
fn report(
    label: &str,
    key: &ScheduleLookupKey,
    planned: &PlannedFoldSchedule,
    objective: Option<crate::SelectedObjective>,
    policy: &PlannerPolicy,
    source: akita_params::sis::CommittedSourceContract,
) {
    let schedule = &planned.schedule;
    eprintln!("=== {label}");
    let folds: Vec<_> = std::iter::once(&schedule.root)
        .chain(&schedule.recursive_folds)
        .collect();
    let commit = crate::schedule_params::root_commit_work_elements(
        policy,
        &schedule.root.params,
        Some(source),
        schedule.root.input_witness_len,
    )
    .unwrap();
    let norm_checks: usize = folds
        .iter()
        .enumerate()
        .map(|(level, fold)| {
            let params = &fold.params;
            let output = folds
                .get(level + 1)
                .map_or(schedule.terminal.input_witness_len, |next| {
                    next.input_witness_len
                });
            let layout = if level == 0 {
                key.opening_layout().unwrap()
            } else {
                params
                    .opening_layout_for_final_group(params.group())
                    .unwrap()
            };
            let geometry = params
                .relation_address_geometry(&layout, policy.claim_ext_degree, 1, output)
                .unwrap();
            crate::schedule_params::norm_check_work_elements(policy, params, geometry, output)
                .unwrap()
        })
        .sum();
    eprintln!("modelled prover work: root commit {commit}, norm checks {norm_checks}");
    if let Some(objective) = objective {
        let work = objective.exact_score
            - (objective.proof_bytes as u128)
                * crate::schedule_params::WORK_ELEMENTS_PER_OBJECTIVE_BYTE;
        let outputs: usize = schedule
            .recursive_folds
            .iter()
            .map(|fold| fold.input_witness_len)
            .chain(std::iter::once(schedule.terminal.input_witness_len))
            .sum();
        eprintln!(
            "setup={} first_direct={} proof_bytes={} work={} (witness cells {} + setup scan and norm checks {}) score={}",
            objective.setup_field_elements,
            objective.first_direct_setup_capacity,
            objective.proof_bytes,
            work,
            outputs,
            work - outputs as u128,
            objective.exact_score
        );
    }
    eprintln!(
        "estimate: setup={} first_direct={:?} payload={}",
        planned.estimate.estimated_num_setup_field_elements,
        planned.estimate.first_direct_setup_field_len,
        planned.estimate.estimated_proof_payload_bytes().unwrap()
    );
    let root_layout = key.opening_layout().unwrap();
    for (level, fold) in std::iter::once(&schedule.root)
        .chain(&schedule.recursive_folds)
        .enumerate()
    {
        let params = &fold.params;
        let layout = if level == 0 {
            root_layout.clone()
        } else {
            params
                .opening_layout_for_final_group(params.group())
                .unwrap()
        };
        let norm = match &params.projected_l2 {
            Some(stored) => format!(
                "projected-L2 digits={}x2^{} filter={:?}",
                params.num_digits_fold(),
                stored.response_log_basis,
                stored.challenge_filter
            ),
            None => format!(
                "digit-range fold_digits={} A_l2={}",
                params.num_digits_fold(),
                matches!(
                    params.inner().matrix.security_route(),
                    akita_params::InnerCommitSecurityRoute::L2 { .. }
                )
            ),
        };
        eprintln!(
            "L{level}: dims={}/{}/{} rows A={} B={} D={} lb_inner={} lb_open={} positions={} opening={:?} payload={:?} rel={:?} prefix={} {norm} level_setup={} direct_setup={} in={}",
            params.role_dims().d_a(),
            params.role_dims().d_b(),
            params.role_dims().d_d(),
            params.inner().matrix.output_rank(),
            params.outer().matrix.output_rank(),
            params.open().matrix.output_rank(),
            params.inner().digits.log_basis,
            params.open().digits.log_basis,
            params.blocks().positions_per_block,
            params.opening_method(),
            params.payload_mode,
            params.ring_relation_mode,
            params.setup_prefix().is_some(),
            crate::schedule_params::level_setup_field_elements(params).unwrap(),
            akita_params::active_setup_field_len(params, &layout).unwrap(),
            fold.input_witness_len,
        );
    }
    let terminal = &schedule.terminal;
    eprintln!(
        "T: d_A={} rows A={} positions={} in={} setup={}",
        terminal.d_a(),
        terminal.inner.matrix.output_rank(),
        terminal.blocks.positions_per_block,
        terminal.input_witness_len,
        crate::schedule_params::terminal_setup_field_elements(terminal).unwrap()
    );
}

fn search_row<Cfg: CommitmentConfig>(num_vars: usize) {
    let policy = policy_of::<Cfg>(ChunkedWitnessCfg::default_non_chunked());
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(num_vars));
    let started = Instant::now();
    let (planned, diag) = crate::diagnostics::capture(true, || {
        find_schedule(
            &key,
            Cfg::committed_source_contract().unwrap(),
            &[],
            &policy,
            Cfg::ring_challenge_config,
        )
    });
    let elapsed = started.elapsed();
    let diag = diag.unwrap();
    eprintln!("search {elapsed:.1?}: {diag}");
    report(
        "search",
        &key,
        &planned.unwrap(),
        diag.selected_objective_coordinates(),
        &policy,
        Cfg::committed_source_contract().unwrap(),
    );
}

fn replay_row<Cfg: CommitmentConfig>(num_vars: usize, replay: &crate::ProjectedL2Replay<'_>) {
    let policy = policy_of::<Cfg>(ChunkedWitnessCfg::default_non_chunked());
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(num_vars));
    let (planned, objective) = find_schedule_replaying(
        &key,
        Cfg::committed_source_contract().unwrap(),
        &policy,
        Cfg::ring_challenge_config,
        replay,
    )
    .unwrap();
    report(
        "replayed",
        &key,
        &planned,
        Some(objective),
        &policy,
        Cfg::committed_source_contract().unwrap(),
    );
}

#[test]
#[ignore = "manual every-level search of one row"]
fn search_fp128_dense_26() {
    search_row::<Fp128DenseProjectedL2>(26);
}

#[test]
#[ignore = "manual every-level search of one row"]
fn search_fp128_onehot_30() {
    search_row::<Fp128OneHotProjectedL2>(30);
}

#[test]
#[ignore = "manual every-level search of one row"]
fn search_fp64_dense_26() {
    search_row::<Fp64DenseProjectedL2>(26);
}

#[test]
#[ignore = "manual replay of the shipped rows"]
fn replay_rows() {
    use crate::generated_families::projected_l2::{DENSE_REPLAY, ONE_HOT_REPLAY};
    replay_row::<Fp128DenseProjectedL2>(26, &DENSE_REPLAY);
    replay_row::<Fp128OneHotProjectedL2>(30, &ONE_HOT_REPLAY);
}

fn linf_row<Cfg: CommitmentConfig, Projected: CommitmentConfig>(num_vars: usize) {
    let policy = PlannerPolicy {
        projected_l2: None,
        ..policy_of::<Cfg>(ChunkedWitnessCfg::default_non_chunked())
    };
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(num_vars));
    let (planned, diag) = crate::diagnostics::capture(true, || {
        find_schedule(
            &key,
            Cfg::committed_source_contract().unwrap(),
            &[],
            &policy,
            Cfg::ring_challenge_config,
        )
    });
    // Priced, for comparison, under the work terms of the projected-L2
    // family's policy.
    report(
        "linf",
        &key,
        &planned.unwrap(),
        diag.unwrap().selected_objective_coordinates(),
        &policy_of::<Projected>(ChunkedWitnessCfg::default_non_chunked()),
        Cfg::committed_source_contract().unwrap(),
    );
}

#[test]
#[ignore = "manual report of the rows planned without a placement"]
fn linf_rows() {
    use akita_config::proof_optimized::{fp128, fp64};
    linf_row::<fp128::Dense, Fp128DenseProjectedL2>(26);
    linf_row::<fp128::OneHot, Fp128OneHotProjectedL2>(30);
    linf_row::<fp64::Dense, Fp64DenseProjectedL2>(26);
}
