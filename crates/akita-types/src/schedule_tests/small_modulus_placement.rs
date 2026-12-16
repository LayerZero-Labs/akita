use super::*;
use akita_params::sis::{
    sis_table_key_for_linf_bound, InnerCommitMatrixParams, SisMatrixRole, SisTableDigest,
    SmallCommitPrime, DEFAULT_SIS_SECURITY_POLICY,
};

/// An inner matrix of an admitted small-modulus cell: degree 512, width
/// 4,096, rank 4.
fn small_modulus_inner_matrix() -> InnerCommitMatrixParams {
    let key = sis_table_key_for_linf_bound(
        DEFAULT_SIS_SECURITY_POLICY,
        SisTableDigest::CURRENT,
        SisModulusProfileId::Q64Offset59,
        SisMatrixRole::Inner,
        512,
        835_380,
    )
    .expect("table key");
    let prime = SmallCommitPrime::try_new(8_404_993).expect("prime");
    InnerCommitMatrixParams::try_new_small_modulus(key, 4_096, prime, 4).expect("admitted cell")
}

fn refusal(schedule: &FoldSchedule) -> String {
    match schedule.validate_structure() {
        Err(AkitaError::InvalidSetup(message)) => message,
        other => panic!("expected a structural refusal, got {other:?}"),
    }
}

#[test]
fn a_recursive_fold_cannot_use_a_small_modulus_inner_matrix() {
    let mut schedule = recursive_schedule(64, 64, false);
    schedule.validate_structure().expect("field schedule");
    schedule.recursive_folds[0]
        .params
        .own_group_mut()
        .profile
        .inner
        .matrix = small_modulus_inner_matrix();
    assert_eq!(
        refusal(&schedule),
        "recursive fold 0 cannot use a small-modulus inner matrix"
    );
}

#[test]
fn the_terminal_fold_cannot_use_a_small_modulus_inner_matrix() {
    let mut schedule = recursive_schedule(64, 64, false);
    schedule.terminal.inner.matrix = small_modulus_inner_matrix();
    assert_eq!(
        refusal(&schedule),
        "terminal fold cannot use a small-modulus inner matrix"
    );
}
