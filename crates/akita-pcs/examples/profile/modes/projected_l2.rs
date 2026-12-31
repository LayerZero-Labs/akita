//! Profile modes of the projected-L2 schedule set
//! (`artifacts/schedules-projected-l2/`), the projected L2 norm check (#538):
//! each reads its family's checked-in row, as every other mode reads its
//! shipped row. The set holds one row per family, so each mode runs at that
//! row's shape alone.

use super::{fp128_prime_label, resolve_layout, F};
use crate::report::print_layout;
use crate::workload::{onehot_k_for_num_vars, run_dense_for, run_onehot};
use akita_config::proof_optimized::fp64;
use akita_config::proof_optimized::projected_l2::{
    Fp128DenseProjectedL2, Fp128OneHotProjectedL2, Fp64DenseProjectedL2,
};
use akita_config::CommitmentConfig;
use akita_params::{
    ChunkedWitnessCfg, PolynomialGroupLayout, ScheduleLookupKey, PROJECTED_L2_SCHEDULE_ARTIFACT_SET,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_serialization::{AkitaDeserialize, AkitaSerialize, Valid};
use akita_types::FpExtEncoding;
use jolt_field::{
    CanonicalBytes, CanonicalEncoding, ExtField, Field, Fold, PseudoMersenne, Ring, Unreduced,
    WithCommitAccumulator,
};

/// `Cfg`'s scheme over its checked-in projected-L2 set row.
fn set_scheme<Cfg>() -> AkitaCommitmentScheme<Cfg>
where
    Cfg: CommitmentConfig,
    Cfg::Field: Field + CanonicalEncoding + Unreduced + PseudoMersenne + Valid + AkitaSerialize,
    Cfg::ExtField: FpExtEncoding<Cfg::Field>,
    Cfg::ExtField: ExtField<Cfg::Field> + Ring + Unreduced + Fold + AkitaSerialize,
{
    AkitaCommitmentScheme::new(
        akita_config::test_support::workspace_set_schedule_catalog::<Cfg>(
            PROJECTED_L2_SCHEDULE_ARTIFACT_SET,
            ChunkedWitnessCfg::default_non_chunked(),
        )
        .expect("projected-L2 set artifact"),
    )
}

/// Profiles one dense polynomial of `nv` variables on `scheme`'s singleton
/// row.
fn run_set_dense<FF, const D: usize, Cfg: CommitmentConfig<Field = FF>>(
    scheme: &AkitaCommitmentScheme<Cfg>,
    label: &str,
    title: &str,
    nv: usize,
) where
    FF: CanonicalEncoding
        + CanonicalBytes
        + Field
        + Ring
        + PseudoMersenne
        + Unreduced
        + WithCommitAccumulator
        + Valid
        + AkitaDeserialize<Context = ()>
        + AkitaSerialize
        + 'static,
    Cfg::ExtField: ExtField<FF> + FpExtEncoding<FF> + Unreduced + Fold + AkitaSerialize + Valid,
{
    let group = PolynomialGroupLayout::singleton(nv);
    let plan = scheme
        .schedules()
        .resolve_key(&ScheduleLookupKey::single(group))
        .expect("projected-L2 dense row")
        .schedule()
        .clone();
    let layout = plan.root.params.clone();
    tracing::info!("{}", title);
    print_layout(&layout, 1, Cfg::decomposition().field_bits()).expect("profile B geometry");
    run_dense_for::<FF, D, Cfg>(scheme, label, nv, &layout, Some(&plan), true);
}

pub(super) fn run_profile_dense_fp128_projected_l2(nv: usize, num_polys: usize) {
    type Cfg = Fp128DenseProjectedL2;
    let label = "dense_fp128_projected_l2";
    crate::contract::attest::<Cfg>(label, nv, num_polys);
    let scheme = set_scheme::<Cfg>();
    let title = format!(
        "=== {label} (fp128, {}, projected-L2 schedule set) ===",
        fp128_prime_label()
    );
    match resolve_layout(scheme.schedules(), PolynomialGroupLayout::singleton(nv)).d_a() {
        256 => run_set_dense::<F, 256, Cfg>(&scheme, label, &title, nv),
        512 => run_set_dense::<F, 512, Cfg>(&scheme, label, &title, nv),
        1024 => run_set_dense::<F, 1024, Cfg>(&scheme, label, &title, nv),
        dimension => panic!("{label} profile does not compile ring dimension D={dimension}"),
    }
}

pub(super) fn run_profile_onehot_fp128_projected_l2(nv: usize, num_polys: usize) {
    type Cfg = Fp128OneHotProjectedL2;
    let label = "onehot_fp128_projected_l2";
    crate::contract::attest::<Cfg>(label, nv, num_polys);
    let scheme = set_scheme::<Cfg>();
    let schedule = scheme
        .schedules()
        .resolve_key(&ScheduleLookupKey::single(
            PolynomialGroupLayout::singleton(nv),
        ))
        .expect("projected-L2 one-hot row")
        .schedule()
        .clone();
    let layout = schedule.root.params.clone();
    tracing::info!(
        "=== {label} (fp128, {}, projected-L2 schedule set, 1-of-{}) ===",
        fp128_prime_label(),
        onehot_k_for_num_vars::<Cfg>(nv),
    );
    print_layout(&layout, 1, Cfg::decomposition().field_bits()).expect("profile B geometry");
    run_onehot::<F, 256, Cfg>(&scheme, label, nv, &layout, Some(&schedule), false);
}

pub(super) fn run_profile_dense_fp64_projected_l2(nv: usize, num_polys: usize) {
    type Cfg = Fp64DenseProjectedL2;
    let label = "dense_fp64_projected_l2";
    crate::contract::attest::<Cfg>(label, nv, num_polys);
    let scheme = set_scheme::<Cfg>();
    let title =
        format!("=== {label} (fp64, adaptive ring dimensions, projected-L2 schedule set) ===");
    run_set_dense::<fp64::Field, 256, Cfg>(&scheme, label, &title, nv);
}
