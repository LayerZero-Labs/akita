//! The projected-L2 schedule set (`artifacts/schedules-projected-l2/`): it
//! holds an artifact of each of its families and no other, and each binds as
//! trusted to its family's config in canonical bytes and is rejected by
//! policy under the shipped config its family mirrors, which places no
//! projected-L2 level. The audit refuses a set row edited below a level's
//! honest acceptance cap or off the stored depth of a shifted segment.

use akita_config::proof_optimized::projected_l2::{
    Fp128DenseProjectedL2, Fp128OneHotProjectedL2, Fp64DenseProjectedL2,
};
use akita_config::proof_optimized::{fp128, fp64};
use akita_config::test_support::workspace_set_artifact_path;
use akita_config::{policy_of, CommitmentConfig, TrustedScheduleCatalog, ValidatedScheduleCatalog};
use akita_params::{
    ChunkedWitnessCfg, CommittedGroupBatchProfile, CommittedSourceEncoding, FoldSchedule,
    GadgetDigits, InnerCommitMatrixParams, InnerCommitSecurityRoute, OpeningMethod,
    ProjectedL2Levels, ProjectedL2Params, PROJECTED_L2_SCHEDULE_ARTIFACT_SET, PROVER_CAPACITY,
};
use std::path::PathBuf;

const CHUNKING: ChunkedWitnessCfg = ChunkedWitnessCfg::default_non_chunked();

/// The set's directory, which holds every family's artifact.
fn set_directory() -> PathBuf {
    let path =
        workspace_set_artifact_path::<Fp128DenseProjectedL2>(PROJECTED_L2_SCHEDULE_ARTIFACT_SET);
    path.parent()
        .expect("an artifact's directory")
        .to_path_buf()
}

/// The family names of the set's configs, in the planner's table order.
fn family_names() -> [&'static str; 3] {
    [
        Fp128DenseProjectedL2::schedule_family_name(),
        Fp128OneHotProjectedL2::schedule_family_name(),
        Fp64DenseProjectedL2::schedule_family_name(),
    ]
}

/// Checks `Cfg`'s artifact against `Cfg` and against `Base`, the shipped
/// config it mirrors.
fn check_family<Cfg: CommitmentConfig, Base: CommitmentConfig>() {
    let policy = policy_of::<Cfg>(CHUNKING);
    let placement = policy
        .projected_l2
        .expect("a projected-L2 family places projected-L2 levels");
    assert_eq!(placement.levels, ProjectedL2Levels::Every);
    let base_policy = policy_of::<Base>(CHUNKING);
    assert_eq!(base_policy.projected_l2, None);
    assert_eq!(policy.selection_policy, base_policy.selection_policy);
    assert_ne!(
        akita_schedules::policy_digest(&policy),
        akita_schedules::policy_digest(&base_policy),
        "the placement enters the policy digest"
    );

    let path = workspace_set_artifact_path::<Cfg>(PROJECTED_L2_SCHEDULE_ARTIFACT_SET);
    let bytes = std::fs::read(&path)
        .unwrap_or_else(|error| panic!("the set holds {}: {error}", path.display()));
    let catalog = TrustedScheduleCatalog::<Cfg>::from_artifact_bytes(&bytes, CHUNKING)
        .unwrap_or_else(|error| panic!("{} binds as trusted: {error}", path.display()));
    assert!(
        catalog.rows().next().is_some(),
        "{} has rows",
        path.display()
    );
    assert_eq!(
        catalog.to_artifact_bytes().expect("encode the artifact"),
        bytes,
        "{} is in canonical bytes",
        path.display()
    );

    let error = ValidatedScheduleCatalog::from_artifact_bytes(
        &bytes,
        Cfg::schedule_family_name(),
        &base_policy,
        Base::ring_challenge_config,
    )
    .expect_err("the mirrored shipped policy rejects a projected-L2 artifact");
    assert!(
        error.to_string().contains("policy does not match"),
        "{} must be rejected by policy, got {error}",
        path.display()
    );
    TrustedScheduleCatalog::<Base>::from_artifact_bytes(&bytes, CHUNKING)
        .expect_err("the mirrored shipped config rejects a projected-L2 artifact");
}

#[test]
fn every_projected_l2_set_artifact_binds_to_its_family_alone() {
    check_family::<Fp128DenseProjectedL2, fp128::Dense>();
    check_family::<Fp128OneHotProjectedL2, fp128::OneHot>();
    check_family::<Fp64DenseProjectedL2, fp64::Dense>();

    let names = family_names();
    for entry in std::fs::read_dir(set_directory()).expect("read the projected-L2 set") {
        let path = entry.expect("set entry").path();
        let stem = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .expect("an artifact name");
        assert_eq!(path.extension().and_then(|ext| ext.to_str()), Some("aks"));
        assert!(
            names.contains(&stem),
            "{} is not a family of the projected-L2 set",
            path.display()
        );
    }
}

/// The one row of `Cfg`'s artifact in the set.
fn set_row<Cfg: CommitmentConfig>() -> (CommittedGroupBatchProfile, FoldSchedule) {
    let catalog = akita_config::test_support::workspace_set_schedule_catalog::<Cfg>(
        PROJECTED_L2_SCHEDULE_ARTIFACT_SET,
        CHUNKING,
    )
    .expect("a set artifact binds as trusted");
    let row = catalog.rows().next().expect("a set row");
    (row.profiles().clone(), row.schedule().clone())
}

/// The audit's refusal of `row` under `Cfg`'s policy.
fn refusal<Cfg: CommitmentConfig>(row: (CommittedGroupBatchProfile, FoldSchedule)) -> String {
    ValidatedScheduleCatalog::try_new(
        Cfg::schedule_family_name(),
        [row],
        &policy_of::<Cfg>(CHUNKING),
        Cfg::ring_challenge_config,
    )
    .expect_err("an edited set row")
    .to_string()
}

/// The fixture's path: an `fp64_dense_projected_l2` artifact whose one row
/// has a digit-range root followed by an unshifted projected-L2 fold 2,
/// which no set row has and which an edit can store again at another
/// acceptance cap. The fixture is frozen: no planner path regenerates it.
/// This command restores its bytes:
///
/// ```text
/// git show c616d778f16116790ca908bd3b7a8e25da11ca5a:artifacts/schedules-projected-l2/fp64_dense_projected_l2.aks \
///     > crates/akita-config/tests/trusted_schedule_artifact/fixtures/fp64_dense_projected_l2_digit_range_root.aks
/// ```
///
/// A change to the family's policy digest, or a bump of
/// `AKITA_INSTANCE_DESCRIPTOR_VERSION`, unbinds it. Then the two audit cases
/// that read it move to a live row with an unshifted projected fold, or the
/// fixture is rebuilt by replaying that shape after an L∞ root:
/// `find_schedule_replaying` with `ReplayRoot::Linf`, which
/// `projected_l2_replay --linf-root` runs.
fn fixture_path() -> PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "tests/trusted_schedule_artifact/fixtures/fp64_dense_projected_l2_digit_range_root.aks",
    )
}

/// The fixture's one row.
fn fixture_row() -> (CommittedGroupBatchProfile, FoldSchedule) {
    let path = fixture_path();
    let bytes = std::fs::read(&path)
        .unwrap_or_else(|error| panic!("the fixture {} reads: {error}", path.display()));
    let catalog =
        TrustedScheduleCatalog::<Fp64DenseProjectedL2>::from_artifact_bytes(&bytes, CHUNKING)
            .expect("the fixture binds as trusted");
    let row = catalog.rows().next().expect("a fixture row");
    (row.profiles().clone(), row.schedule().clone())
}

/// The fixture row's fold 2, unshifted, stores its form at an acceptance cap
/// raised by a thousandth, with A's response cap at the `cap_Z2` it derives.
/// Its square-set caps grow, and with them the honest energy of the witness
/// fold 3 reads: fold 3, consistent at its own cap, is refused as below the
/// honest prover's.
#[test]
fn the_audit_refuses_a_projected_fold_below_its_honest_acceptance_cap() {
    type Cfg = Fp64DenseProjectedL2;
    let (profiles, mut schedule) = fixture_row();
    let lp = &mut schedule.recursive_folds[1].params;
    let stored = lp.projected_l2.clone().expect("a projected fold 2");
    assert!(stored.shifts.is_none());
    let opening = lp.opening_layout_for_final_group(lp.group()).unwrap();
    lp.projected_l2 = ProjectedL2Params::whole_segments(
        lp,
        &opening,
        policy_of::<Cfg>(CHUNKING).claim_ext_degree,
        stored.response_acceptance_cap + stored.response_acceptance_cap / 1000,
        stored.response_log_basis,
        stored.challenge_filter,
        stored.parts[0].honest_abort_bits,
    )
    .unwrap();
    let a = lp.inner().matrix;
    let InnerCommitSecurityRoute::L2 {
        table_key,
        norm_proof_shape,
        ..
    } = a.security_route()
    else {
        panic!("a projected-L2 level on an L2 A route");
    };
    let cap_z2 = lp.projected_response_cap().unwrap().unwrap();
    lp.own_group_mut().profile.inner.matrix = InnerCommitMatrixParams::try_new_l2_with_min_rank(
        table_key,
        a.input_width(),
        cap_z2,
        norm_proof_shape,
    )
    .unwrap();
    let error = refusal::<Cfg>((profiles, schedule));
    assert!(
        error.contains("recursive fold 2 final group")
            && error.contains("falls below the honest prover's"),
        "{error}"
    );
}

/// The audit admits a carry plane only on a shifted segment whose canonical
/// depth needs one. The fp128 dense set row's fold 4 stores `ê` and `t̂` at 33
/// digits of radix `2^4`, one past the field decomposition, and shifts both;
/// with its `ê` shift dropped, `ê` lies outside the field decomposition. The
/// fixture row's fold 2 stores `ê` at its canonical 16 digits of radix `2^4`;
/// shifted there, `ê` holds one digit too few.
#[test]
fn the_audit_admits_a_carry_plane_only_where_a_shift_needs_it() {
    let (profiles, mut schedule) = set_row::<Fp128DenseProjectedL2>();
    let fold_four = &mut schedule.recursive_folds[3].params;
    let carry = GadgetDigits::new(4, 33);
    assert_eq!(
        (fold_four.open().digits, fold_four.outer().digits),
        (carry, carry)
    );
    let stored = fold_four.projected_l2.as_mut().unwrap();
    assert!(stored.shifts.opening && stored.shifts.inner_image);
    stored.shifts.opening = false;
    let unshifted = refusal::<Fp128DenseProjectedL2>((profiles, schedule));
    assert!(
        unshifted.ends_with(
            "recursive fold 3 final group: opening log_basis 4 with digit depth 33 is outside \
             the field decomposition"
        ),
        "{unshifted}"
    );

    let (profiles, mut schedule) = fixture_row();
    let fold_two = &mut schedule.recursive_folds[1].params;
    assert_eq!(fold_two.open().digits, GadgetDigits::new(4, 16));
    fold_two.projected_l2.as_mut().unwrap().shifts.opening = true;
    let shallow = refusal::<Fp64DenseProjectedL2>((profiles, schedule));
    assert!(
        shallow.ends_with("recursive fold 1 final group: digit depths are missing or noncanonical"),
        "{shallow}"
    );
}

/// The fp64 set row's levels that open by evaluation trace commit their
/// source by the tensor subfield projection of the extension's coordinates,
/// each reading a projected-L2 witness past the packed cells but within the
/// prover's `I16` cells.
#[test]
fn the_fp64_set_rows_tensor_levels_read_wide_i16_witnesses() {
    let (_, schedule) = set_row::<Fp64DenseProjectedL2>();
    let tensor = CommittedSourceEncoding::TensorSubfieldProjection {
        extension_degree: <Fp64DenseProjectedL2 as CommitmentConfig>::EXT_DEGREE,
    };
    let readers: Vec<usize> = (0..schedule.recursive_folds.len())
        .filter(|&fold| schedule.recursive_folds[fold].params.source_encoding == tensor)
        .collect();
    let traced: Vec<usize> = (0..schedule.recursive_folds.len())
        .filter(|&fold| {
            schedule.recursive_folds[fold].params.opening_method() == OpeningMethod::EvaluationTrace
        })
        .collect();
    assert!(!readers.is_empty());
    assert_eq!(readers, traced);
    for fold in readers {
        let lp = &schedule.recursive_folds[fold].params;
        assert_eq!(lp.opening_method(), OpeningMethod::EvaluationTrace);
        assert!(
            fold == 0
                || schedule.recursive_folds[fold - 1]
                    .params
                    .projected_l2
                    .is_some()
        );
        let witness = schedule.witness_coeff_abs(fold).unwrap();
        assert!(!witness.fits_packed(), "fold {fold}: {witness:?}");
        assert!(
            witness.fits_cells(PROVER_CAPACITY.cell_abs),
            "fold {fold}: {witness:?}"
        );
    }
}
