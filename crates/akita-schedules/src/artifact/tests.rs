use super::*;
use akita_params::sis::{CommitMatrix, MatrixRole, SisTableKey};

#[derive(Serialize)]
struct TestArtifactRow<'a> {
    schedule: &'a str,
}

#[derive(Serialize)]
struct TestArtifact<'a> {
    rows: &'a [TestArtifactRow<'a>],
}

#[derive(Deserialize)]
struct TestRawArtifact<'a> {
    #[serde(borrow)]
    rows: Vec<&'a RawValue>,
}

#[test]
fn signed_sparse_selector_preserves_legacy_json_and_postcard_bytes() {
    for sparse in [
        akita_challenges::SparseChallengeConfig::pm1_only(0),
        akita_challenges::SparseChallengeConfig::pm1_only(3),
        akita_challenges::D64_SELECTIVE_L2_CHALLENGE_CONFIG,
        akita_challenges::SparseChallengeConfig::production_for_ring_dim(128).unwrap(),
    ] {
        let family = FoldChallengeDistribution::SignedSparse(sparse);
        let old_json = serde_json::to_vec(&sparse).unwrap();
        assert_eq!(serde_json::to_vec(&family).unwrap(), old_json);
        assert_eq!(
            serde_json::from_slice::<FoldChallengeDistribution>(&old_json).unwrap(),
            family,
        );
        let old_postcard = postcard::to_allocvec(&sparse).unwrap();
        assert_eq!(postcard::to_allocvec(&family).unwrap(), old_postcard);
        assert_eq!(
            postcard::from_bytes::<FoldChallengeDistribution>(&old_postcard).unwrap(),
            family,
        );
    }
}

/// `CommitMatrix` as it was stored before its key became a `SisKey`.
#[derive(Serialize)]
struct LegacyCommitMatrix<R> {
    output_rank: usize,
    input_width: usize,
    sis_table_key: SisTableKey,
    role: PhantomData<R>,
}

fn assert_legacy_commit_matrix_bytes<R>(matrix: CommitMatrix<R>)
where
    R: MatrixRole + PartialEq + Serialize + for<'de> Deserialize<'de> + fmt::Debug,
{
    let key = matrix.sis_table_key().unwrap();
    assert_eq!(key.role, R::ROLE);
    let legacy = LegacyCommitMatrix::<R> {
        output_rank: matrix.output_rank(),
        input_width: matrix.input_width(),
        sis_table_key: key,
        role: PhantomData,
    };
    let json = serde_json::to_vec(&legacy).unwrap();
    assert_eq!(serde_json::to_vec(&matrix).unwrap(), json);
    assert_eq!(
        serde_json::from_slice::<CommitMatrix<R>>(&json).unwrap(),
        matrix
    );
    let bytes = postcard::to_allocvec(&legacy).unwrap();
    assert_eq!(postcard::to_allocvec(&matrix).unwrap(), bytes);
    assert_eq!(
        postcard::from_bytes::<CommitMatrix<R>>(&bytes).unwrap(),
        matrix
    );
}

#[test]
fn commit_matrix_key_preserves_legacy_json_and_postcard_bytes() {
    use akita_params::sis::{
        OpenCommitMatrixParams, OuterCommitMatrixParams, SisModulusProfileId, SisTableDigest,
        DEFAULT_SIS_SECURITY_POLICY,
    };
    for profile in [
        SisModulusProfileId::Q32Offset99,
        SisModulusProfileId::Q64Offset59,
        SisModulusProfileId::Q128Offset6A23801F,
        SisModulusProfileId::Q128Offset275,
    ] {
        for digest in [SisTableDigest::CURRENT, SisTableDigest([0xa5; 32])] {
            for (rank, width, bound, ring_dimension) in [
                (0, 0, 0, 0),
                (2, 300, 7, 64),
                (9, 1 << 20, 835_380, 1024),
                (usize::MAX, usize::MAX, u128::MAX, u32::MAX as usize),
            ] {
                assert_legacy_commit_matrix_bytes(OuterCommitMatrixParams::new_unchecked(
                    DEFAULT_SIS_SECURITY_POLICY,
                    digest,
                    profile,
                    rank,
                    width,
                    bound,
                    ring_dimension,
                ));
                assert_legacy_commit_matrix_bytes(OpenCommitMatrixParams::new_unchecked(
                    DEFAULT_SIS_SECURITY_POLICY,
                    digest,
                    profile,
                    rank,
                    width,
                    bound,
                    ring_dimension,
                ));
            }
        }
    }
}

#[test]
fn euclidean_keys_and_projected_l2_forms_have_frozen_text_and_binary_forms() {
    use akita_params::sis::{
        sis_l2_table_key_for_collision_sq, OuterCommitMatrixParams, SisL2TableDigest,
        SisModulusProfileId, SisTableDigest, DEFAULT_SIS_SECURITY_POLICY,
    };
    use akita_params::{
        ChallengeFilter, CommittedGroupParams, ProjectedCells, ProjectedL2Params, ProjectedPart,
        ProjectedPiece, ProjectedShifts,
    };
    let hex = |bytes: &[u8]| {
        bytes
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    };
    let key = sis_l2_table_key_for_collision_sq(
        DEFAULT_SIS_SECURITY_POLICY,
        SisL2TableDigest::CURRENT,
        SisModulusProfileId::Q128Offset6A23801F,
        64,
        1 << 14,
    )
    .unwrap();
    let matrix = OuterCommitMatrixParams::try_new_l2_with_min_rank(key, 300).unwrap();
    let digest = SisL2TableDigest::CURRENT.0;
    let json = serde_json::to_string(&matrix).unwrap();
    assert_eq!(
        json,
        format!(
            "{{\"output_rank\":1,\"input_width\":300,\"sis_table_key\":{{\"L2\":{{\
             \"policy\":\"Quantum169BitADPS16\",\"table_digest\":{digest:?},\
             \"modulus_profile\":\"Q128Offset6A23801F\",\"ring_dimension\":64,\
             \"collision_l2_sq\":16384}}}},\"role\":null}}"
        )
        .replace(", ", ",")
    );
    assert_eq!(
        serde_json::from_str::<OuterCommitMatrixParams>(&json).unwrap(),
        matrix
    );
    // Rank, width, then the bare Euclidean key, its digest second.
    let binary = postcard::to_allocvec(&matrix).unwrap();
    assert_eq!(hex(&binary), format!("01ac0200{}0240808001", hex(&digest)));
    assert_eq!(
        postcard::from_bytes::<OuterCommitMatrixParams>(&binary).unwrap(),
        matrix
    );
    // A coefficient-L∞ key under the Euclidean table's digest would read
    // back as a Euclidean key, so it has no binary form.
    let collided = OuterCommitMatrixParams::new_unchecked(
        DEFAULT_SIS_SECURITY_POLICY,
        SisTableDigest(digest),
        SisModulusProfileId::Q128Offset6A23801F,
        2,
        300,
        7,
        64,
    );
    assert!(postcard::to_allocvec(&collided).is_err());
    // Nor does a Euclidean key under another table's digest.
    let compact = |digest: [u8; 32]| format!("{digest:?}").replace(", ", ",");
    let stale: OuterCommitMatrixParams =
        serde_json::from_str(&json.replace(&compact(digest), &compact([7; 32]))).unwrap();
    assert!(postcard::to_allocvec(&stale).is_err());

    let mut params = CommittedGroupParams::params_only(
        SisModulusProfileId::Q128Offset6A23801F,
        64,
        3,
        2,
        2,
        2,
        FoldChallengeDistribution::production_for_ring_dim(64).unwrap(),
    )
    .with_decomp(4, 4, 2, 2, 2)
    .unwrap();
    let plain_json = serde_json::to_string(&params).unwrap();
    assert!(!plain_json.contains("projected_l2"));
    // The level's binary form with no projected-L2 form, its three keys
    // under the coefficient-L∞ table, and the last two bytes the absent
    // `successor_block_len` slot and the empty `witness_chunk_ends`.
    let plain_binary = postcard::to_allocvec(&params).unwrap();
    let linf = hex(&SisTableDigest::CURRENT.0);
    assert_eq!(
        hex(&plain_binary),
        format!(
            "0104000104040101030202080000{linf}020040000302020400{linf}\
             02014000001f0a03020100020200{linf}0202400000000001000000"
        )
    );
    assert_eq!(
        postcard::from_bytes::<CommittedGroupParams>(&plain_binary).unwrap(),
        params
    );
    let slot = plain_binary.len() - 2;
    // A successor block width without a form is the `Some` tag and the
    // width.
    params.successor_block_len = Some(5);
    let binary = postcard::to_allocvec(&params).unwrap();
    assert_eq!(binary[..slot], plain_binary[..slot]);
    assert_eq!(binary[slot..], [1, 5, 0]);
    assert_eq!(
        postcard::from_bytes::<CommittedGroupParams>(&binary).unwrap(),
        params
    );
    params.successor_block_len = None;
    let piece = |cells, start, end, cap| ProjectedPiece {
        cells,
        start,
        end,
        part: 0,
        cap,
    };
    let form = ProjectedL2Params {
        response_acceptance_cap: 1 << 30,
        response_log_basis: 6,
        parts: vec![ProjectedPart {
            honest_abort_bits: 40,
        }],
        pieces: vec![
            piece(ProjectedCells::Response, 0, 64, 1 << 30),
            piece(ProjectedCells::ResponsePlane { plane: 1 }, 0, 128, 1 << 20),
            piece(ProjectedCells::Opening, 0, 32, 5),
            piece(ProjectedCells::InnerImage, 8, 16, 7),
        ],
        challenge_filter: ChallengeFilter::Certified,
        shifts: ProjectedShifts::default(),
        root_source_coeff_abs: None,
    };
    assert_eq!(
        serde_json::to_string(&form).unwrap(),
        "{\"response_acceptance_cap\":1073741824,\"response_log_basis\":6,\
         \"parts\":[{\"honest_abort_bits\":40}],\"pieces\":[\
         {\"cells\":\"Response\",\"start\":0,\"end\":64,\"part\":0,\"cap\":1073741824},\
         {\"cells\":{\"ResponsePlane\":{\"plane\":1}},\"start\":0,\"end\":128,\"part\":0,\
         \"cap\":1048576},\
         {\"cells\":\"Opening\",\"start\":0,\"end\":32,\"part\":0,\"cap\":5},\
         {\"cells\":\"InnerImage\",\"start\":8,\"end\":16,\"part\":0,\"cap\":7}],\
         \"challenge_filter\":\"Certified\"}"
    );
    // `Z_acc`, the response radix, one part, then four pieces, each its
    // cell tag (and plane), span, part and cap, then the filter.
    assert_eq!(
        hex(&postcard::to_allocvec(&form).unwrap()),
        "808080800406012804\
         000040008080808004\
         010100800100808040\
         0200200005\
         0308100007\
         01"
    );
    params.projected_l2 = Some(form.clone());
    let json = serde_json::to_string(&params).unwrap();
    assert_eq!(
        serde_json::from_str::<CommittedGroupParams>(&json).unwrap(),
        params
    );
    // The form takes the third state of the `successor_block_len` slot,
    // whose absent state is the `None` tag, and every other byte stays.
    let binary = postcard::to_allocvec(&params).unwrap();
    assert_eq!(binary[..slot], plain_binary[..slot]);
    let mut tail = vec![2, 0];
    tail.extend(postcard::to_allocvec(&form).unwrap());
    tail.push(0);
    assert_eq!(binary[slot..], tail);
    assert_eq!(
        postcard::from_bytes::<CommittedGroupParams>(&binary).unwrap(),
        params
    );
    params.successor_block_len = Some(5);
    let binary = postcard::to_allocvec(&params).unwrap();
    assert_eq!(binary[slot..slot + 4], [2, 1, 5, 0x80]);
    assert_eq!(
        postcard::from_bytes::<CommittedGroupParams>(&binary).unwrap(),
        params
    );
    // An unfiltered level omits its filter in text and reads back
    // unfiltered; the binary form always carries it.
    params.projected_l2.as_mut().unwrap().challenge_filter = ChallengeFilter::Unfiltered;
    let json = serde_json::to_string(&params).unwrap();
    assert!(!json.contains("challenge_filter"), "{json}");
    assert_eq!(
        serde_json::from_str::<CommittedGroupParams>(&json).unwrap(),
        params
    );
    let binary = postcard::to_allocvec(&params).unwrap();
    assert_eq!(
        postcard::from_bytes::<CommittedGroupParams>(&binary).unwrap(),
        params
    );
}

/// A root, one recursive fold and a terminal, each the same Q128 level of
/// ring dimension 64 on its production challenge family.
fn one_recursive_fold_schedule() -> FoldSchedule {
    use akita_params::sis::SisModulusProfileId;
    use akita_params::{CommittedGroupParams, FoldParams, TerminalFoldParams};
    let production = FoldChallengeDistribution::production_for_ring_dim(64).unwrap();
    let level = CommittedGroupParams::params_only(
        SisModulusProfileId::Q128Offset6A23801F,
        64,
        3,
        2,
        2,
        2,
        production,
    )
    .with_decomp(4, 4, 2, 2, 2)
    .unwrap();
    let fold = |params: &CommittedGroupParams| FoldParams {
        params: params.clone(),
        input_witness_len: 64,
        output_witness_len: 64,
    };
    FoldSchedule {
        root_accumulated_setup_prefix_len: 0,
        root: fold(&level),
        recursive_folds: vec![fold(&level)],
        terminal: TerminalFoldParams::from_expanded_group(level.clone()),
    }
}

#[test]
fn a_view_takes_version_3_for_either_third_slot_state() {
    use akita_params::{
        ChallengeFilter, ProjectedL2Params, ProjectedShifts, TailSegmentGroupLayout,
        TerminalCoeffWidth,
    };
    let mut schedule = one_recursive_fold_schedule();
    let mut group = TailSegmentGroupLayout {
        z_coords: 64,
        e_field_elems: 1,
        t_field_elems: 1,
        z_linf_cap: None,
        z_rice_low_bits: 4,
        z_payload_bytes: 64,
        coeff_width: TerminalCoeffWidth::I16,
        challenge_filter: ChallengeFilter::Unfiltered,
    };
    schedule.terminal.response_shape.layout.groups = vec![group];
    assert!(!verifier_view::needs_version_3(&schedule));
    group.coeff_width = TerminalCoeffWidth::I32 { x_term: 1 << 20 };
    schedule.terminal.response_shape.layout.groups = vec![group];
    assert!(verifier_view::needs_version_3(&schedule));
    group.coeff_width = TerminalCoeffWidth::I16;
    schedule.terminal.response_shape.layout.groups = vec![group];
    schedule.recursive_folds[0].params.projected_l2 = Some(ProjectedL2Params {
        response_acceptance_cap: 1 << 30,
        response_log_basis: 3,
        parts: Vec::new(),
        pieces: Vec::new(),
        challenge_filter: ChallengeFilter::Unfiltered,
        shifts: ProjectedShifts::default(),
        root_source_coeff_abs: None,
    });
    assert!(verifier_view::needs_version_3(&schedule));
}

/// A terminal reading a projected-L2 witness bounds its response by an L2
/// route; the structure check refuses one on an L-infinity route.
#[test]
fn a_terminal_reading_a_projected_l2_witness_on_an_linf_route_is_invalid() {
    use akita_params::{ChallengeFilter, ProjectedL2Params, ProjectedShifts};
    let mut schedule = one_recursive_fold_schedule();
    schedule.recursive_folds[0].params.projected_l2 = Some(ProjectedL2Params {
        response_acceptance_cap: 1 << 30,
        response_log_basis: 3,
        parts: Vec::new(),
        pieces: Vec::new(),
        challenge_filter: ChallengeFilter::Unfiltered,
        shifts: ProjectedShifts::default(),
        root_source_coeff_abs: None,
    });
    assert!(matches!(
        schedule.validate_structure(),
        Err(AkitaError::InvalidSetup(message))
            if message.starts_with("a terminal reading a projected-L2 witness without an L2 route")
    ));
}

/// The terminal draws by the witness it reads, on an L2 A route. After a
/// projected-L2 fold it draws under its stored filter choice: the production
/// (31, 10) family at 64 unfiltered, priced at `κ₁ = 51` and `κ₂² = 71`, or
/// certified, the (31, 11) shell under its `Γ = 18` rejection, symmetrized.
/// After a digit-range fold it draws that shell under the selective-L2 rule,
/// `κ₁ = 53` and `κ₂² = 75` (`specs/projected-l2-norm-check.md`, Notation),
/// and stores no certified choice. Each draw is refused, by the trusted hook
/// and by the family the prover and verifier derive, where it does not
/// belong.
#[test]
fn the_terminal_draws_by_the_witness_it_reads() {
    use akita_challenges::D64_SELECTIVE_L2_CHALLENGE_CONFIG;
    use akita_params::sis::{
        sis_l2_table_key_for_collision_sq, SisL2TableDigest, SisModulusProfileId,
        DEFAULT_SIS_SECURITY_POLICY,
    };
    use akita_params::{
        ChallengeFilter, InnerCommitMatrixParams, PhysicalL2NormProofShape, ProjectedL2Params,
        ProjectedShifts, TerminalResponsePolicyId, TerminalResponseShape,
    };
    let hook = |d: usize| {
        FoldChallengeDistribution::production_for_ring_dim(d)
            .ok_or_else(|| AkitaError::InvalidSetup(format!("no production family at {d}")))
    };
    let production = FoldChallengeDistribution::production_for_ring_dim(64).unwrap();
    let shell = FoldChallengeDistribution::SignedSparse(D64_SELECTIVE_L2_CHALLENGE_CONFIG);
    let schedule = |projected: bool, config: FoldChallengeDistribution, filter| {
        let mut schedule = one_recursive_fold_schedule();
        if projected {
            schedule.recursive_folds[0].params.projected_l2 = Some(ProjectedL2Params {
                response_acceptance_cap: 1 << 30,
                response_log_basis: 3,
                parts: Vec::new(),
                pieces: Vec::new(),
                challenge_filter: ChallengeFilter::Unfiltered,
                shifts: ProjectedShifts::default(),
                root_source_coeff_abs: None,
            });
        }
        let terminal = &mut schedule.terminal;
        let width = terminal.inner.matrix.input_width();
        let key = sis_l2_table_key_for_collision_sq(
            DEFAULT_SIS_SECURITY_POLICY,
            SisL2TableDigest::CURRENT,
            SisModulusProfileId::Q128Offset6A23801F,
            64,
            1 << 50,
        )
        .unwrap();
        terminal.inner.matrix = InnerCommitMatrixParams::try_new_l2_with_min_rank(
            key,
            width,
            1 << 30,
            PhysicalL2NormProofShape::Direct {
                physical_response_len: width * 64,
            },
        )
        .unwrap();
        terminal.fold_challenge_config = config;
        terminal.response_shape = TerminalResponseShape::derive(
            terminal,
            1 << 10,
            TerminalResponsePolicyId::I16CellsScaleRiceV1,
        )
        .unwrap()
        .with_challenge_filter(filter)
        .unwrap();
        schedule
    };
    let family = |schedule: &FoldSchedule| {
        schedule
            .terminal
            .fold_challenge_family(schedule.terminal_fold_challenge_rule())
    };

    let after_projected = schedule(true, production, ChallengeFilter::Unfiltered);
    validate_schedule_challenge_hooks(&after_projected, &hook).unwrap();
    let unfiltered = family(&after_projected).unwrap();
    assert_eq!(unfiltered.rejection(), None);
    assert_eq!(unfiltered.collision_operator_bound(), 51);
    assert_eq!(unfiltered.distribution().challenge_l2_sq_max(), 71);
    let selective_after_projected = schedule(true, shell, ChallengeFilter::Unfiltered);
    assert!(validate_schedule_challenge_hooks(&selective_after_projected, &hook).is_err());
    assert!(family(&selective_after_projected).is_err());
    // The production (31, 10) family at 64 has no certificate row; a build
    // without the projected-l2 feature refuses any certified draw.
    let certified_production = schedule(true, production, ChallengeFilter::Certified);
    assert!(validate_schedule_challenge_hooks(&certified_production, &hook).is_err());
    assert!(family(&certified_production).is_err());
    let certified_after_projected = schedule(true, shell, ChallengeFilter::Certified);
    // akita-params refuses certified draws and i32 terminal cells alike
    // without its projected-l2 feature.
    if TerminalResponsePolicyId::I32CellsSearchedRiceV1
        .validate()
        .is_ok()
    {
        let certified = family(&certified_after_projected).unwrap();
        validate_schedule_challenge_hooks(&certified_after_projected, &hook).unwrap();
        assert!(certified.rejection().is_some());
        assert_eq!(certified.collision_operator_bound(), 18);
        assert_ne!(
            certified.symmetry(),
            akita_challenges::FoldChallengeSymmetry::Identity
        );
    } else {
        assert!(matches!(
            family(&certified_after_projected),
            Err(AkitaError::UnsupportedSchedule(_))
        ));
    }

    let after_digits = schedule(false, shell, ChallengeFilter::Unfiltered);
    validate_schedule_challenge_hooks(&after_digits, &hook).unwrap();
    let selective = family(&after_digits).unwrap();
    assert_eq!(selective.collision_operator_bound(), 18);
    assert_eq!(selective.distribution().l1_norm(), 53);
    assert_eq!(selective.distribution().challenge_l2_sq_max(), 75);
    let unfiltered_after_digits = schedule(false, production, ChallengeFilter::Unfiltered);
    assert!(validate_schedule_challenge_hooks(&unfiltered_after_digits, &hook).is_err());
    assert!(family(&unfiltered_after_digits).is_err());
    assert!(matches!(
        schedule(false, shell, ChallengeFilter::Certified).validate_structure(),
        Err(AkitaError::InvalidSetup(message)) if message.contains("certified challenge filter")
    ));
}

#[test]
fn a_projected_level_draws_the_shell_its_filter_selects() {
    use akita_challenges::D64_SELECTIVE_L2_CHALLENGE_CONFIG;
    use akita_params::sis::{
        sis_l2_table_key_for_collision_sq, SisL2TableDigest, SisModulusProfileId,
        DEFAULT_SIS_SECURITY_POLICY,
    };
    use akita_params::{
        ChallengeFilter, InnerCommitMatrixParams, PhysicalL2NormProofShape, ProjectedL2Params,
        ProjectedShifts,
    };
    let mut schedule = one_recursive_fold_schedule();
    let hook = |d: usize| {
        FoldChallengeDistribution::production_for_ring_dim(d)
            .ok_or_else(|| AkitaError::InvalidSetup(format!("no production family at {d}")))
    };
    validate_schedule_challenge_hooks(&schedule, &hook).unwrap();

    // Off a projected level an L2 A route draws the selective-L2 shell.
    let params = &mut schedule.recursive_folds[0].params;
    let width = params.inner().matrix.input_width();
    let key = sis_l2_table_key_for_collision_sq(
        DEFAULT_SIS_SECURITY_POLICY,
        SisL2TableDigest::CURRENT,
        SisModulusProfileId::Q128Offset6A23801F,
        64,
        1 << 50,
    )
    .unwrap();
    params.own_group_mut().profile.inner.matrix =
        InnerCommitMatrixParams::try_new_l2_with_min_rank(
            key,
            width,
            1 << 30,
            PhysicalL2NormProofShape::Direct {
                physical_response_len: width * 64,
            },
        )
        .unwrap();
    assert!(validate_schedule_challenge_hooks(&schedule, &hook).is_err());

    // On a projected level the stored filter selects the shell.
    let set_filter = |schedule: &mut FoldSchedule, challenge_filter| {
        schedule.recursive_folds[0].params.projected_l2 = Some(ProjectedL2Params {
            response_acceptance_cap: 1 << 30,
            response_log_basis: 3,
            parts: Vec::new(),
            pieces: Vec::new(),
            challenge_filter,
            shifts: ProjectedShifts::default(),
            root_source_coeff_abs: None,
        });
    };
    set_filter(&mut schedule, ChallengeFilter::Unfiltered);
    validate_schedule_challenge_hooks(&schedule, &hook).unwrap();
    // The production (31, 10) family at 64 has no certificate row; a
    // build without the projected-l2 feature refuses any certified filter.
    set_filter(&mut schedule, ChallengeFilter::Certified);
    let error = validate_schedule_challenge_hooks(&schedule, &hook)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("recursive") || error.contains("projected-l2 feature"),
        "{error}"
    );
    set_filter(&mut schedule, ChallengeFilter::Unfiltered);
    schedule.recursive_folds[0]
        .params
        .own_group_mut()
        .opening
        .fold_challenge_config =
        FoldChallengeDistribution::SignedSparse(D64_SELECTIVE_L2_CHALLENGE_CONFIG);
    let error = validate_schedule_challenge_hooks(&schedule, &hook).unwrap_err();
    assert!(
        error.to_string().contains("not the production family"),
        "{error}"
    );
}

#[test]
fn artifact_encoder_stops_at_the_writer_limit() {
    let error = encode_artifact_with_limit(&vec![0u8; 32], 8)
        .expect_err("encoding must stop at the configured byte limit");
    assert!(error.to_string().contains("exceeds 8 bytes"));
}

#[test]
fn family_names_are_filesystem_safe_ascii_identifiers() {
    for family_name in [
        "fp128_dense",
        "fp128_dense_bounded",
        "fp128_dense_multi_chunk",
        "fp128_onehot",
        "fp128_onehot_multi_chunk",
        "fp128_onehot_multi_chunk_w2r2",
        "fp128_onehot_multi_chunk_w4r2",
        "fp128_onehot_recursive",
        "fp128_onehot_recursive_multi_chunk_w8r2",
        "fp32_dense",
        "fp32_onehot",
        "fp64_dense",
        "fp64_onehot",
        "A0",
        "family-name.v1",
    ] {
        validate_family_name(family_name).expect("shipped-style family name must be valid");
        let token = serde_json::to_string(family_name).expect("family name is serializable");
        assert_eq!(token.len(), family_name.len() + 2);
        assert_eq!(
            serde_json::from_str::<String>(&token).expect("family token must decode"),
            family_name
        );
    }

    for family_name in [
        "",
        "_leading",
        ".",
        "../family",
        "family/name",
        "family\\name",
        "family name",
        "family\"name",
        "family\nname",
        "fämily",
    ] {
        assert!(
            validate_family_name(family_name).is_err(),
            "unsafe family name {family_name:?} must be rejected"
        );
    }
    assert!(validate_family_name(&"a".repeat(MAX_FAMILY_NAME_BYTES)).is_ok());
    assert!(validate_family_name(&"a".repeat(MAX_FAMILY_NAME_BYTES + 1)).is_err());
}

#[test]
fn row_encoder_enforces_the_exact_raw_token_boundary() {
    let row = TestArtifactRow { schedule: "abc" };
    let encoded = encoded_row_token_with_limit(&row, usize::MAX)
        .expect("test row must encode without a practical limit");
    let raw: &RawValue =
        serde_json::from_slice(&encoded).expect("encoded row must be a raw JSON token");
    assert_eq!(raw.get().as_bytes(), encoded);
    let rows = [TestArtifactRow { schedule: "abc" }];
    let artifact = encode_artifact(&TestArtifact { rows: &rows })
        .expect("test artifact must encode within the production limit");
    let decoded: TestRawArtifact =
        serde_json::from_slice(&artifact).expect("test artifact must decode");
    assert_eq!(decoded.rows[0].get().as_bytes(), encoded);

    assert_eq!(
        encoded_row_token_with_limit(&row, encoded.len())
            .expect("the exact row limit is inclusive"),
        encoded
    );
    let error = encoded_row_token_with_limit(&row, encoded.len() - 1)
        .expect_err("one byte below the encoded row length must fail");
    assert!(error
        .to_string()
        .contains("encoded trusted schedule row exceeds"));
}
