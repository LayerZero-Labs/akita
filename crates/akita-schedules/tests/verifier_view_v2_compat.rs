use akita_challenges::SparseChallengeConfig;
use akita_error::AkitaError;
use akita_params::{
    BlockGeometry, ChunkedWitnessCfg, CommitmentPayloadMode, CommitmentSliceCount,
    CommittedSourceEncoding, DecompositionParams, FoldParams, FoldSchedule, GroupOpeningPlan,
    InnerRoleParams, OpenCommitMatrixParams, OuterRoleParams, PolynomialGroupLayout,
    RingRelationMode, SisL2TableDigest, SisModulusProfileId, SisTableDigest, TerminalFoldParams,
    AKITA_INSTANCE_DESCRIPTOR_VERSION, DEFAULT_SIS_SECURITY_POLICY,
};
use akita_schedules::{
    policy_digest, PlannerCostModelId, PlannerPolicy, RecursiveSetupSearchPolicy,
    RecursiveSplitSearchPolicy, RingDimensionSchedule, SelectionPolicyId,
    SelectiveL2ResponseModelId, ValidatedScheduleCatalog, ADAPTIVE_SEARCH_LEVELS,
};
use serde::Serialize;

/// Independent mirror of the base `c19feed12` `AKSCVFY2` wire layout.
#[derive(Serialize)]
struct BaseV2Catalog<'a> {
    magic: [u8; 8],
    protocol_epoch: u32,
    policy_digest: [u8; 32],
    family_name: &'a str,
    #[serde(with = "serde_bytes")]
    row_digests: &'a [u8],
    rows: Vec<BaseV2Row<'a>>,
}

#[derive(Serialize)]
struct BaseV2Row<'a> {
    schedule: BaseV2FoldSchedule<'a>,
}

#[derive(Serialize)]
struct BaseV2FoldSchedule<'a> {
    root_accumulated_setup_prefix_len: usize,
    root: BaseV2FoldParams<'a>,
    recursive_folds: Vec<BaseV2FoldParams<'a>>,
    terminal: &'a TerminalFoldParams,
}

#[derive(Serialize)]
struct BaseV2FoldParams<'a> {
    params: BaseV2CommittedGroupParams<'a>,
    input_witness_len: usize,
    output_witness_len: usize,
}

#[derive(Serialize)]
struct BaseV2CommittedGroupParams<'a> {
    groups: BaseV2FoldGroups,
    open_matrix: OpenCommitMatrixParams,
    payload_mode: CommitmentPayloadMode,
    ring_relation_mode: RingRelationMode,
    source_encoding: CommittedSourceEncoding,
    witness_chunk: ChunkedWitnessCfg,
    successor_block_len: Option<usize>,
    witness_chunk_ends: &'a [usize],
}

#[derive(Serialize)]
struct BaseV2FoldGroups {
    entries: Vec<BaseV2GroupOpenPhaseParams>,
}

#[derive(Serialize)]
struct BaseV2GroupOpenPhaseParams {
    profile: BaseV2GroupCommitPhaseParams,
    opening: GroupOpeningPlan,
    setup_natural_len: Option<usize>,
}

#[derive(Serialize)]
struct BaseV2GroupCommitPhaseParams {
    version: u8,
    group: PolynomialGroupLayout,
    blocks: BlockGeometry,
    outer_slice_count: CommitmentSliceCount,
    inner: InnerRoleParams,
    outer: OuterRoleParams,
}

#[derive(Serialize)]
struct FullStructCatalog<'a> {
    magic: [u8; 8],
    protocol_epoch: u32,
    policy_digest: [u8; 32],
    family_name: &'a str,
    #[serde(with = "serde_bytes")]
    row_digests: &'a [u8],
    rows: Vec<FullStructRow<'a>>,
}

#[derive(Serialize)]
struct FullStructRow<'a> {
    schedule: &'a FoldSchedule,
}

fn base_v2_fold(fold: &FoldParams) -> BaseV2FoldParams<'_> {
    let params = &fold.params;
    BaseV2FoldParams {
        params: BaseV2CommittedGroupParams {
            groups: BaseV2FoldGroups {
                entries: params
                    .groups()
                    .iter()
                    .map(|group| BaseV2GroupOpenPhaseParams {
                        profile: BaseV2GroupCommitPhaseParams {
                            version: group.profile.version,
                            group: group.profile.group,
                            blocks: group.profile.blocks,
                            outer_slice_count: group.profile.outer_slice_count,
                            inner: group.profile.inner,
                            outer: group.profile.outer,
                        },
                        opening: group.opening,
                        setup_natural_len: group.setup_natural_len,
                    })
                    .collect(),
            },
            open_matrix: params.open_matrix,
            payload_mode: params.payload_mode,
            ring_relation_mode: params.ring_relation_mode,
            source_encoding: params.source_encoding,
            witness_chunk: params.witness_chunk,
            successor_block_len: params.successor_block_len,
            witness_chunk_ends: &params.witness_chunk_ends,
        },
        input_witness_len: fold.input_witness_len,
        output_witness_len: fold.output_witness_len,
    }
}

fn fp128_onehot_policy() -> PlannerPolicy {
    const A_DIMS: [usize; 4] = [64, 128, 256, 512];
    const B_DIMS: [usize; 2] = [64, 128];
    const D_DIMS: [usize; 2] = [64, 128];
    PlannerPolicy {
        cost_model: PlannerCostModelId::NoncePayloadAndSetupEnvelopeV2,
        selective_l2_response_model: SelectiveL2ResponseModelId::TypedProtocolMomentsV1,
        selection_policy: SelectionPolicyId::MinFirstDirectSetupThenExactProofAndWorkV5,
        recursive_split_search_policy: RecursiveSplitSearchPolicy::BoundedBalancedExtremesV1,
        recursive_setup_search_policy: RecursiveSetupSearchPolicy::Exhaustive,
        setup_field_budget: None,
        min_offloaded_witness_contraction: 3,
        ring_dimension_schedule: RingDimensionSchedule {
            num_search_levels: ADAPTIVE_SEARCH_LEVELS,
            suffix_dimensions: &[64],
            potential_a_dimensions: &A_DIMS,
            potential_b_dimensions: &B_DIMS,
            potential_d_dimensions: &D_DIMS,
        },
        decomposition: DecompositionParams {
            log_basis: 3,
            log_commit_bound: 1,
            log_open_bound: Some(128),
        },
        sis_modulus_profile: SisModulusProfileId::Q128Offset6A23801F,
        sis_security_policy: DEFAULT_SIS_SECURITY_POLICY,
        sis_table_digest: SisTableDigest::CURRENT,
        sis_l2_table_digest: SisL2TableDigest::CURRENT,
        claim_ext_degree: 1,
        chal_ext_degree: 1,
        inner_basis_range: (3, 16),
        opening_basis_range: (3, 6),
        witness_chunk: ChunkedWitnessCfg::default_non_chunked(),
        recursive_setup_planning: false,
    }
}

fn production_challenge_config(d: usize) -> Result<SparseChallengeConfig, AkitaError> {
    let cfg = SparseChallengeConfig::production_for_ring_dim(d)
        .ok_or_else(|| AkitaError::InvalidSetup(format!("unsupported ring dim {d}")))?;
    cfg.validate_for_ring_dim(d)
        .map_err(|msg| AkitaError::InvalidSetup(msg.to_string()))?;
    Ok(cfg)
}

#[test]
fn clear_verifier_view_preserves_base_v2_wire_bytes_and_reencodes_identically() {
    let artifact_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../artifacts/schedules/fp128_onehot.aks");
    let artifact_bytes = std::fs::read(&artifact_path)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", artifact_path.display()));
    let policy = fp128_onehot_policy();
    let full = ValidatedScheduleCatalog::from_artifact_bytes(
        &artifact_bytes,
        "fp128_onehot",
        &policy,
        production_challenge_config,
    )
    .expect("load checked-in fp128_onehot catalog");

    let selected = full.rows().next().expect("nonempty catalog");
    let schedule = selected.schedule();
    let single_row_catalog = ValidatedScheduleCatalog::try_new(
        "fp128_onehot",
        [(selected.profiles().clone(), schedule.clone())],
        &policy,
        production_challenge_config,
    )
    .expect("single-row clear catalog");
    let row_digest = *selected.selection().row_digest.as_bytes();

    let base_v2_bytes = postcard::to_allocvec(&BaseV2Catalog {
        magic: *b"AKSCVFY2",
        protocol_epoch: AKITA_INSTANCE_DESCRIPTOR_VERSION,
        policy_digest: policy_digest(&policy),
        family_name: "fp128_onehot",
        row_digests: &row_digest,
        rows: vec![BaseV2Row {
            schedule: BaseV2FoldSchedule {
                root_accumulated_setup_prefix_len: schedule.root_accumulated_setup_prefix_len,
                root: base_v2_fold(&schedule.root),
                recursive_folds: schedule.recursive_folds.iter().map(base_v2_fold).collect(),
                terminal: &schedule.terminal,
            },
        }],
    })
    .expect("encode base c19feed12 AKSCVFY2 view");

    let decoded = ValidatedScheduleCatalog::from_verifier_view(
        &base_v2_bytes,
        "fp128_onehot",
        &policy,
        production_challenge_config,
    )
    .expect("base c19feed12 AKSCVFY2 view must decode cleanly");
    assert_eq!(
        decoded.catalog_digest(),
        single_row_catalog.catalog_digest()
    );
    assert_eq!(
        decoded
            .resolve_selection(selected.selection())
            .unwrap()
            .schedule(),
        schedule
    );

    let reencoded = decoded
        .to_verifier_view(&[selected.selection()])
        .expect("reencode clear AKSCVFY2 view");
    assert_eq!(
        reencoded, base_v2_bytes,
        "clear AKSCVFY2 bytes must remain byte-for-byte identical to base c19feed12"
    );
    assert_eq!(
        single_row_catalog
            .to_verifier_view(&[selected.selection()])
            .expect("encode clear AKSCVFY2 view"),
        base_v2_bytes
    );

    // Confirm the clear v2 encoding omits `zk`, `open_randomness_columns`,
    // and every group's `randomness_columns` compared to encoding `FoldSchedule` directly.
    let full_struct_bytes = postcard::to_allocvec(&FullStructCatalog {
        magic: *b"AKSCVFY3",
        protocol_epoch: AKITA_INSTANCE_DESCRIPTOR_VERSION,
        policy_digest: policy_digest(&policy),
        family_name: "fp128_onehot",
        row_digests: &row_digest,
        rows: vec![FullStructRow { schedule }],
    })
    .expect("encode full-struct view");
    let nonterminal_folds = 1 + schedule.recursive_folds.len();
    let total_groups: usize = std::iter::once(&schedule.root.params)
        .chain(schedule.recursive_folds.iter().map(|fold| &fold.params))
        .map(|params| params.groups().len())
        .sum();
    assert_eq!(
        full_struct_bytes.len() - base_v2_bytes.len(),
        1 + nonterminal_folds + total_groups
    );
}
