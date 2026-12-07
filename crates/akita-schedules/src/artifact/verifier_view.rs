//! Selected-row verifier catalog views.
//!
//! A view carries the complete catalog's row identities but the parameters of
//! only the rows a verifier needs, in a postcard encoding a guest decodes
//! without JSON parsing. Loading it repeats the JSON catalog's semantic audit
//! for every carried row and reproduces the complete catalog's digest from the
//! carried identity list. The view does not authenticate that list: a consumer
//! that pins the view bytes or binds the catalog digest into its transcript
//! gets the same identity as the full catalog; Akita itself binds only the
//! selected row.

use super::{
    catalog_digest, policy_digest, AkitaError, CatalogCoverage, PlannerPolicy, ScheduleAdmission,
    ScheduleCatalogArtifactRowV1, SparseChallengeConfig, ValidatedScheduleCatalog,
    AKITA_INSTANCE_DESCRIPTOR_VERSION, MAX_TRUSTED_CATALOG_ROWS,
    MAX_TRUSTED_SCHEDULE_ARTIFACT_ROW_BYTES,
};
use akita_params::sis::CommittedSourceContract;
use akita_params::{
    BlockGeometry, ChunkedWitnessCfg, CommitmentPayloadMode, CommitmentSliceCount,
    CommittedGroupParams, CommittedSourceEncoding, FoldParams, FoldSchedule,
    GroupCommitPhaseParams, GroupOpenPhaseParams, GroupOpeningPlan, InnerRoleParams,
    OpenCommitMatrixParams, OpeningScheduleSelection, OuterRoleParams, PolynomialGroupLayout,
    RingRelationMode, ScheduleRowDigest, TerminalFoldParams,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Format magic for clear verifier views. Version 2 (`AKSCVFY2`) added
/// `FoldSchedule::root_accumulated_setup_prefix_len` to every carried row and
/// omits all zero-knowledge fields so clear views stay byte-identical across
/// zero-knowledge extensions.
const VERIFIER_MAGIC_CLEAR: [u8; 8] = *b"AKSCVFY2";

/// Format magic for zero-knowledge verifier views, whose carried rows serialize
/// the full [`FoldSchedule`] including `zk` and hiding-randomness column counts.
const VERIFIER_MAGIC_ZK: [u8; 8] = *b"AKSCVFY3";

const fn verifier_magic_for_admission(admission: ScheduleAdmission) -> [u8; 8] {
    match admission {
        ScheduleAdmission::Clear => VERIFIER_MAGIC_CLEAR,
        ScheduleAdmission::ZeroKnowledge(_) => VERIFIER_MAGIC_ZK,
    }
}

/// Byte bound for a view: the full identity list plus one JSON row's budget
/// for the carried rows. It bounds decoding before any count check runs.
const MAX_VERIFIER_VIEW_BYTES: usize =
    MAX_TRUSTED_CATALOG_ROWS * 32 + MAX_TRUSTED_SCHEDULE_ARTIFACT_ROW_BYTES;

/// The leading fields of [`BinaryVerifierCatalog`], decoded alone so a view in
/// another format or epoch is rejected before its rows are decoded.
#[derive(Deserialize)]
struct BinaryVerifierCatalogHeader {
    magic: [u8; 8],
    protocol_epoch: u32,
}

#[derive(Serialize, Deserialize)]
struct BinaryVerifierCatalog<R> {
    magic: [u8; 8],
    protocol_epoch: u32,
    policy_digest: [u8; 32],
    family_name: String,
    /// The ordered row digests, concatenated. A byte string encodes as a
    /// length and the raw bytes, so a guest copies it instead of decoding
    /// every byte as its own element.
    #[serde(with = "serde_bytes")]
    row_digests: Vec<u8>,
    rows: Vec<R>,
}

/// Wire layout of `AKSCVFY3` zero-knowledge verifier views, binding the
/// canonical root producer contract alongside the full [`FoldSchedule`] rows.
#[derive(Serialize, Deserialize)]
struct BinaryZkVerifierCatalog {
    magic: [u8; 8],
    protocol_epoch: u32,
    policy_digest: [u8; 32],
    family_name: String,
    zk_root_source: CommittedSourceContract,
    #[serde(with = "serde_bytes")]
    row_digests: Vec<u8>,
    rows: Vec<ScheduleCatalogArtifactRowV1>,
}

/// Wire layout of [`GroupCommitPhaseParams`] in `AKSCVFY2` clear verifier views.
#[derive(Serialize, Deserialize)]
struct ClearGroupCommitPhaseParamsV2 {
    version: u8,
    group: PolynomialGroupLayout,
    blocks: BlockGeometry,
    outer_slice_count: CommitmentSliceCount,
    inner: InnerRoleParams,
    outer: OuterRoleParams,
}

impl TryFrom<&GroupCommitPhaseParams> for ClearGroupCommitPhaseParamsV2 {
    type Error = AkitaError;

    fn try_from(profile: &GroupCommitPhaseParams) -> Result<Self, Self::Error> {
        if profile.randomness_columns != 0 {
            return Err(AkitaError::InvalidSetup(
                "clear verifier view cannot encode nonzero B hiding randomness".into(),
            ));
        }
        Ok(Self {
            version: profile.version,
            group: profile.group,
            blocks: profile.blocks,
            outer_slice_count: profile.outer_slice_count,
            inner: profile.inner,
            outer: profile.outer,
        })
    }
}

impl From<ClearGroupCommitPhaseParamsV2> for GroupCommitPhaseParams {
    fn from(wire: ClearGroupCommitPhaseParamsV2) -> Self {
        Self {
            version: wire.version,
            group: wire.group,
            blocks: wire.blocks,
            outer_slice_count: wire.outer_slice_count,
            inner: wire.inner,
            outer: wire.outer,
            randomness_columns: 0,
        }
    }
}

/// Wire layout of [`GroupOpenPhaseParams`] in `AKSCVFY2` clear verifier views.
#[derive(Serialize, Deserialize)]
struct ClearGroupOpenPhaseParamsV2 {
    profile: ClearGroupCommitPhaseParamsV2,
    opening: GroupOpeningPlan,
    setup_natural_len: Option<usize>,
}

impl TryFrom<&GroupOpenPhaseParams> for ClearGroupOpenPhaseParamsV2 {
    type Error = AkitaError;

    fn try_from(group: &GroupOpenPhaseParams) -> Result<Self, Self::Error> {
        Ok(Self {
            profile: ClearGroupCommitPhaseParamsV2::try_from(&group.profile)?,
            opening: group.opening,
            setup_natural_len: group.setup_natural_len,
        })
    }
}

impl From<ClearGroupOpenPhaseParamsV2> for GroupOpenPhaseParams {
    fn from(wire: ClearGroupOpenPhaseParamsV2) -> Self {
        Self {
            profile: wire.profile.into(),
            opening: wire.opening,
            setup_natural_len: wire.setup_natural_len,
        }
    }
}

/// Wire layout of `FoldGroups` in `AKSCVFY2` clear verifier views.
#[derive(Serialize, Deserialize)]
struct ClearFoldGroupsV2 {
    entries: Vec<ClearGroupOpenPhaseParamsV2>,
}

/// Wire layout of [`CommittedGroupParams`] in `AKSCVFY2` clear verifier views.
#[derive(Serialize, Deserialize)]
struct ClearCommittedGroupParamsV2 {
    groups: ClearFoldGroupsV2,
    open_matrix: OpenCommitMatrixParams,
    payload_mode: CommitmentPayloadMode,
    ring_relation_mode: RingRelationMode,
    source_encoding: CommittedSourceEncoding,
    witness_chunk: ChunkedWitnessCfg,
    successor_block_len: Option<usize>,
    witness_chunk_ends: Vec<usize>,
}

impl TryFrom<&CommittedGroupParams> for ClearCommittedGroupParamsV2 {
    type Error = AkitaError;

    fn try_from(params: &CommittedGroupParams) -> Result<Self, Self::Error> {
        if params.open_randomness_columns != 0 {
            return Err(AkitaError::InvalidSetup(
                "clear verifier view cannot encode nonzero D hiding randomness".into(),
            ));
        }
        let entries = params
            .groups()
            .iter()
            .map(ClearGroupOpenPhaseParamsV2::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            groups: ClearFoldGroupsV2 { entries },
            open_matrix: params.open_matrix,
            payload_mode: params.payload_mode,
            ring_relation_mode: params.ring_relation_mode,
            source_encoding: params.source_encoding,
            witness_chunk: params.witness_chunk,
            successor_block_len: params.successor_block_len,
            witness_chunk_ends: params.witness_chunk_ends.clone(),
        })
    }
}

impl TryFrom<ClearCommittedGroupParamsV2> for CommittedGroupParams {
    type Error = AkitaError;

    fn try_from(wire: ClearCommittedGroupParamsV2) -> Result<Self, Self::Error> {
        let groups = wire
            .groups
            .entries
            .into_iter()
            .map(GroupOpenPhaseParams::from)
            .collect();
        let mut params = Self::try_new(
            groups,
            wire.open_matrix,
            wire.payload_mode,
            wire.ring_relation_mode,
            wire.source_encoding,
            wire.witness_chunk,
        )?;
        params.successor_block_len = wire.successor_block_len;
        params.witness_chunk_ends = wire.witness_chunk_ends;
        Ok(params)
    }
}

/// Wire layout of [`FoldParams`] in `AKSCVFY2` clear verifier views.
#[derive(Serialize, Deserialize)]
struct ClearFoldParamsV2 {
    params: ClearCommittedGroupParamsV2,
    input_witness_len: usize,
    output_witness_len: usize,
}

impl TryFrom<&FoldParams> for ClearFoldParamsV2 {
    type Error = AkitaError;

    fn try_from(fold: &FoldParams) -> Result<Self, Self::Error> {
        Ok(Self {
            params: ClearCommittedGroupParamsV2::try_from(&fold.params)?,
            input_witness_len: fold.input_witness_len,
            output_witness_len: fold.output_witness_len,
        })
    }
}

impl TryFrom<ClearFoldParamsV2> for FoldParams {
    type Error = AkitaError;

    fn try_from(wire: ClearFoldParamsV2) -> Result<Self, Self::Error> {
        Ok(Self {
            params: CommittedGroupParams::try_from(wire.params)?,
            input_witness_len: wire.input_witness_len,
            output_witness_len: wire.output_witness_len,
        })
    }
}

/// Wire layout of [`FoldSchedule`] in `AKSCVFY2` clear verifier views.
#[derive(Serialize, Deserialize)]
struct ClearFoldScheduleV2 {
    root_accumulated_setup_prefix_len: usize,
    root: ClearFoldParamsV2,
    recursive_folds: Vec<ClearFoldParamsV2>,
    terminal: TerminalFoldParams,
}

impl TryFrom<&FoldSchedule> for ClearFoldScheduleV2 {
    type Error = AkitaError;

    fn try_from(schedule: &FoldSchedule) -> Result<Self, Self::Error> {
        if schedule.zk.is_some() {
            return Err(AkitaError::InvalidSetup(
                "clear verifier view cannot encode a zero-knowledge schedule".into(),
            ));
        }
        let recursive_folds = schedule
            .recursive_folds
            .iter()
            .map(ClearFoldParamsV2::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            root_accumulated_setup_prefix_len: schedule.root_accumulated_setup_prefix_len,
            root: ClearFoldParamsV2::try_from(&schedule.root)?,
            recursive_folds,
            terminal: schedule.terminal.clone(),
        })
    }
}

impl TryFrom<ClearFoldScheduleV2> for FoldSchedule {
    type Error = AkitaError;

    fn try_from(wire: ClearFoldScheduleV2) -> Result<Self, Self::Error> {
        let recursive_folds = wire
            .recursive_folds
            .into_iter()
            .map(FoldParams::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            root_accumulated_setup_prefix_len: wire.root_accumulated_setup_prefix_len,
            root: FoldParams::try_from(wire.root)?,
            recursive_folds,
            terminal: wire.terminal,
            zk: None,
        })
    }
}

#[derive(Serialize, Deserialize)]
struct ClearScheduleCatalogArtifactRowV2 {
    schedule: ClearFoldScheduleV2,
}

struct DecodedVerifierViewPayload {
    family_name: String,
    policy_digest: [u8; 32],
    admission: ScheduleAdmission,
    row_digests: Vec<u8>,
    rows: Vec<FoldSchedule>,
}

fn decode_verifier_view_payload(
    bytes: &[u8],
    admission: ScheduleAdmission,
) -> Result<DecodedVerifierViewPayload, AkitaError> {
    match admission {
        ScheduleAdmission::Clear => {
            let (artifact, rest): (
                BinaryVerifierCatalog<ClearScheduleCatalogArtifactRowV2>,
                &[u8],
            ) = postcard::take_from_bytes(bytes).map_err(|error| {
                AkitaError::InvalidSetup(format!("invalid verifier catalog: {error}"))
            })?;
            if !rest.is_empty() {
                return Err(AkitaError::InvalidSetup(
                    "verifier catalog has trailing bytes".into(),
                ));
            }
            let rows = artifact
                .rows
                .into_iter()
                .map(|row| FoldSchedule::try_from(row.schedule))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(DecodedVerifierViewPayload {
                family_name: artifact.family_name,
                policy_digest: artifact.policy_digest,
                admission: ScheduleAdmission::Clear,
                row_digests: artifact.row_digests,
                rows,
            })
        }
        ScheduleAdmission::ZeroKnowledge(_) => {
            let (artifact, rest): (BinaryZkVerifierCatalog, &[u8]) =
                postcard::take_from_bytes(bytes).map_err(|error| {
                    AkitaError::InvalidSetup(format!("invalid verifier catalog: {error}"))
                })?;
            if !rest.is_empty() {
                return Err(AkitaError::InvalidSetup(
                    "verifier catalog has trailing bytes".into(),
                ));
            }
            let rows = artifact.rows.into_iter().map(|row| row.schedule).collect();
            Ok(DecodedVerifierViewPayload {
                family_name: artifact.family_name,
                policy_digest: artifact.policy_digest,
                admission: ScheduleAdmission::ZeroKnowledge(artifact.zk_root_source),
                row_digests: artifact.row_digests,
                rows,
            })
        }
    }
}

impl ValidatedScheduleCatalog {
    /// Encode a verifier view retaining only the requested rows while
    /// preserving the complete catalog's transcript identity. Omitted rows
    /// remain opaque digest commitments. The view serves verification with an
    /// existing setup; it cannot size a new setup or be exported as a complete
    /// JSON catalog.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] for an empty, oversized, or
    /// unresolvable selection, or an oversized encoding.
    pub fn to_verifier_view(
        &self,
        selections: &[OpeningScheduleSelection],
    ) -> Result<Vec<u8>, AkitaError> {
        if selections.is_empty() || selections.len() > MAX_TRUSTED_CATALOG_ROWS {
            return Err(AkitaError::InvalidSetup(
                "verifier catalog selection is outside row limits".into(),
            ));
        }
        let selected = selections
            .iter()
            .map(|selection| selection.row_digest)
            .collect::<BTreeSet<_>>();
        let row_digests = match &self.coverage {
            CatalogCoverage::Complete => self
                .rows()
                .map(|row| *row.selection().row_digest.as_bytes())
                .collect::<Vec<_>>()
                .concat(),
            CatalogCoverage::Selected { row_digests } => row_digests.concat(),
        };
        let bytes = match self.admission {
            ScheduleAdmission::Clear => {
                let rows = selected
                    .into_iter()
                    .map(|row_digest| {
                        let row =
                            self.resolve_selection(OpeningScheduleSelection { row_digest })?;
                        Ok(ClearScheduleCatalogArtifactRowV2 {
                            schedule: ClearFoldScheduleV2::try_from(row.schedule())?,
                        })
                    })
                    .collect::<Result<Vec<_>, AkitaError>>()?;
                let artifact = BinaryVerifierCatalog {
                    magic: VERIFIER_MAGIC_CLEAR,
                    protocol_epoch: AKITA_INSTANCE_DESCRIPTOR_VERSION,
                    policy_digest: self.policy_digest,
                    family_name: self.family_name.clone(),
                    row_digests,
                    rows,
                };
                postcard::to_allocvec(&artifact)
            }
            ScheduleAdmission::ZeroKnowledge(zk_root_source) => {
                let rows = selected
                    .into_iter()
                    .map(|row_digest| {
                        self.resolve_selection(OpeningScheduleSelection { row_digest })
                            .map(|row| ScheduleCatalogArtifactRowV1 {
                                schedule: row.schedule().clone(),
                            })
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let artifact = BinaryZkVerifierCatalog {
                    magic: VERIFIER_MAGIC_ZK,
                    protocol_epoch: AKITA_INSTANCE_DESCRIPTOR_VERSION,
                    policy_digest: self.policy_digest,
                    family_name: self.family_name.clone(),
                    zk_root_source,
                    row_digests,
                    rows,
                };
                postcard::to_allocvec(&artifact)
            }
        }
        .map_err(|error| {
            AkitaError::InvalidSetup(format!("cannot encode verifier catalog: {error}"))
        })?;
        if bytes.len() > MAX_VERIFIER_VIEW_BYTES {
            return Err(AkitaError::InvalidSetup(
                "verifier catalog exceeds byte limit".into(),
            ));
        }
        Ok(bytes)
    }

    /// Load a verifier view supplied by the application's trusted setup path.
    ///
    /// Checks format, canonical encoding, configuration binding, every carried
    /// row's semantic invariants, and that each carried row is in the carried
    /// identity list. Omitted identities do not resolve to parameters. The
    /// identity list is as trusted as the bytes: the caller owns provenance.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] for a malformed view, a
    /// configuration mismatch, or a carried row outside the commitment.
    pub fn from_verifier_view(
        bytes: &[u8],
        expected_family_name: &str,
        policy: &PlannerPolicy,
        ring_challenge_config: impl Fn(usize) -> Result<SparseChallengeConfig, AkitaError>,
    ) -> Result<Self, AkitaError> {
        Self::from_verifier_view_admitting(
            bytes,
            expected_family_name,
            policy,
            ring_challenge_config,
            ScheduleAdmission::Clear,
        )
    }

    /// Load a verifier view whose carried rows `admission` accepts.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] for a malformed view, a
    /// configuration mismatch, a row refused by `admission`, or a carried row
    /// outside the commitment.
    pub fn from_verifier_view_admitting(
        bytes: &[u8],
        expected_family_name: &str,
        policy: &PlannerPolicy,
        ring_challenge_config: impl Fn(usize) -> Result<SparseChallengeConfig, AkitaError>,
        admission: ScheduleAdmission,
    ) -> Result<Self, AkitaError> {
        if bytes.len() > MAX_VERIFIER_VIEW_BYTES {
            return Err(AkitaError::InvalidSetup(
                "verifier catalog exceeds byte limit".into(),
            ));
        }
        let (header, _): (BinaryVerifierCatalogHeader, &[u8]) = postcard::take_from_bytes(bytes)
            .map_err(|error| {
                AkitaError::InvalidSetup(format!("invalid verifier catalog header: {error}"))
            })?;
        let expected_magic = verifier_magic_for_admission(admission);
        if header.magic != expected_magic
            || header.protocol_epoch != AKITA_INSTANCE_DESCRIPTOR_VERSION
        {
            return Err(AkitaError::InvalidSetup(
                "unsupported verifier catalog format version or protocol epoch; regenerate the view"
                    .into(),
            ));
        }
        let artifact = decode_verifier_view_payload(bytes, admission)?;
        if artifact.admission != admission {
            return Err(AkitaError::InvalidSetup(format!(
                "verifier catalog admission {:?} does not match expected admission {:?}",
                artifact.admission, admission
            )));
        }
        if artifact.family_name != expected_family_name
            || artifact.policy_digest != policy_digest(policy)
        {
            return Err(AkitaError::InvalidSetup(
                "verifier catalog does not match runtime config".into(),
            ));
        }
        if !artifact.row_digests.len().is_multiple_of(32) {
            return Err(AkitaError::InvalidSetup(
                "verifier catalog identities are not whole digests".into(),
            ));
        }
        let row_digests = artifact
            .row_digests
            .chunks_exact(32)
            // `chunks_exact(32)` yields 32-byte slices, so the conversion holds.
            .map(|digest| <[u8; 32]>::try_from(digest).unwrap_or_default())
            .collect::<Vec<_>>();
        if row_digests.is_empty()
            || row_digests.len() > MAX_TRUSTED_CATALOG_ROWS
            || artifact.rows.is_empty()
            || artifact.rows.len() > row_digests.len()
            || row_digests.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(AkitaError::InvalidSetup(
                "verifier catalog identities are not a bounded canonical list".into(),
            ));
        }
        let rows = artifact
            .rows
            .into_iter()
            .map(|schedule| ScheduleCatalogArtifactRowV1 { schedule }.into_profile_and_schedule())
            .collect::<Result<Vec<_>, _>>()?;
        // The JSON catalog's semantic audit owns the carried rows. No supplied
        // identity can replace the digest computed from a row's validated contents.
        let mut catalog = Self::try_new_admitting(
            artifact.family_name,
            rows,
            policy,
            ring_challenge_config,
            admission,
        )?;
        for row in catalog.rows() {
            if row_digests
                .binary_search(row.selection().row_digest.as_bytes())
                .is_err()
            {
                return Err(AkitaError::InvalidSetup(
                    "selected row is absent from the catalog commitment".into(),
                ));
            }
        }
        catalog.catalog_digest = catalog_digest(
            &catalog.family_name,
            catalog.policy_digest,
            admission,
            row_digests
                .iter()
                .copied()
                .map(ScheduleRowDigest::from_bytes),
        );
        catalog.coverage = CatalogCoverage::Selected { row_digests };
        // Like the JSON artifact, a view has one encoding: re-encoding rejects
        // overlong varints and carried rows out of digest order.
        let selections = catalog
            .rows()
            .map(|row| row.selection())
            .collect::<Vec<_>>();
        if catalog.to_verifier_view(&selections)? != bytes {
            return Err(AkitaError::InvalidSetup(
                "verifier catalog is not canonically encoded".into(),
            ));
        }
        Ok(catalog)
    }
}
