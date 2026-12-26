//! Versioned trusted schedule catalog artifacts.

mod verifier_view;

use akita_challenges::FoldChallengeDistribution;
use akita_error::AkitaError;
use akita_params::{
    digest_descriptor_bytes, CommittedGroupBatchProfile, FoldChallengeRule, FoldSchedule,
    OpeningScheduleSelection, ScheduleRowDigest, AKITA_INSTANCE_DESCRIPTOR_VERSION,
};
use akita_params::{ScheduleLookupKey, ScheduleLookupOrderKey};
use serde::de::{self, DeserializeSeed, SeqAccess, Visitor};
use serde::ser::{SerializeSeq, SerializeStruct};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::ser::Formatter;
use serde_json::value::RawValue;
use std::convert::Infallible;
use std::fmt;
use std::io::{self, Write};
use std::marker::PhantomData;

use crate::policy_digest::policy_digest;
use crate::resolve::ResolvedScheduleRow;
use crate::traversal::{visit_schedule_groups, ScheduleGroup, ScheduleGroupPosition};
use crate::PlannerPolicy;

const ARTIFACT_MAGIC: [u8; 8] = *b"AKSCHD01";
const ARTIFACT_VERSION: u32 = 1;
/// Maximum encoded bytes accepted for one trusted schedule artifact.
pub const MAX_TRUSTED_SCHEDULE_ARTIFACT_BYTES: usize = 64 * 1024 * 1024;
/// Maximum encoded bytes accepted for one row before typed schedule decoding.
pub const MAX_TRUSTED_SCHEDULE_ARTIFACT_ROW_BYTES: usize = 1024 * 1024;
const MAX_FAMILY_NAME_BYTES: usize = 128;
pub(crate) const MAX_TRUSTED_CATALOG_ROWS: usize = 1 << 14;

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ScheduleCatalogArtifactRowV1 {
    schedule: FoldSchedule,
}

impl ScheduleCatalogArtifactRowV1 {
    fn into_profile_and_schedule(
        self,
    ) -> Result<(CommittedGroupBatchProfile, FoldSchedule), AkitaError> {
        // Root topology must be checked before accessing its own group.
        self.schedule.root.params.validate_group_topology()?;
        let profiles = CommittedGroupBatchProfile {
            final_group: self.schedule.root.params.own_group().profile,
            precommitteds: self
                .schedule
                .root
                .params
                .precommitted_groups()
                .iter()
                .map(|group| group.profile)
                .collect(),
        };
        Ok((profiles, self.schedule))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ScheduleCatalogArtifactEnvelopeV1<'a> {
    magic: [u8; 8],
    version: u32,
    protocol_epoch: u32,
    policy_digest: [u8; 32],
    #[serde(borrow)]
    family_name: &'a RawValue,
    #[serde(borrow)]
    rows: BoundedRawRows<'a>,
}

struct BoundedRawRows<'a>(Vec<&'a RawValue>);

impl<'de: 'a, 'a> Deserialize<'de> for BoundedRawRows<'a> {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_seq(BoundedRawRowsVisitor(PhantomData))
    }
}

struct BoundedRawRowsVisitor<'a>(PhantomData<&'a RawValue>);

impl<'de: 'a, 'a> Visitor<'de> for BoundedRawRowsVisitor<'a> {
    type Value = BoundedRawRows<'a>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "a trusted schedule row array containing 1..={MAX_TRUSTED_CATALOG_ROWS} rows"
        )
    }

    fn visit_seq<A>(self, mut rows: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let mut raw_rows: Vec<&'a RawValue> = Vec::new();
        while raw_rows.len() < MAX_TRUSTED_CATALOG_ROWS {
            match rows.next_element::<&'de RawValue>()? {
                None if raw_rows.is_empty() => {
                    return Err(de::Error::custom(
                        "trusted schedule catalog row count 0 is outside 1..=16384",
                    ));
                }
                None => return Ok(BoundedRawRows(raw_rows)),
                Some(row) if row.get().len() > MAX_TRUSTED_SCHEDULE_ARTIFACT_ROW_BYTES => {
                    return Err(de::Error::custom(format!(
                        "trusted schedule row {} byte length {} exceeds {MAX_TRUSTED_SCHEDULE_ARTIFACT_ROW_BYTES}",
                        raw_rows.len(),
                        row.get().len(),
                    )));
                }
                Some(row) => raw_rows.push(row),
            }
        }

        match rows.next_element_seed(RejectExtraScheduleRow) {
            Ok(None) => Ok(BoundedRawRows(raw_rows)),
            Ok(Some(never)) => match never {},
            Err(error) => Err(error),
        }
    }
}

struct RejectExtraScheduleRow;

impl<'de> DeserializeSeed<'de> for RejectExtraScheduleRow {
    type Value = Infallible;

    fn deserialize<D>(self, _deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        Err(de::Error::custom(format!(
            "trusted schedule catalog row count exceeds {MAX_TRUSTED_CATALOG_ROWS}"
        )))
    }
}

#[derive(Clone, Debug)]
enum CatalogCoverage {
    Complete,
    Selected { row_digests: Vec<[u8; 32]> },
}

/// An owned schedule catalog whose rows have passed semantic validation.
///
/// Proofs carry only an [`OpeningScheduleSelection`]. Both the honest prover
/// lookup and verifier digest lookup resolve through this same object.
#[derive(Clone, Debug)]
pub struct ValidatedScheduleCatalog {
    policy: PlannerPolicy,
    family_name: String,
    policy_digest: [u8; 32],
    catalog_digest: [u8; 32],
    coverage: CatalogCoverage,
    rows_by_digest: Vec<ResolvedScheduleRow>,
    rows_by_key: Vec<(ScheduleLookupOrderKey, usize)>,
}

impl ValidatedScheduleCatalog {
    /// Build a catalog from expanded rows and validate every verifier consumed field.
    pub fn try_new(
        family_name: impl Into<String>,
        rows: impl IntoIterator<Item = (CommittedGroupBatchProfile, FoldSchedule)>,
        policy: &PlannerPolicy,
        ring_challenge_config: impl Fn(usize) -> Result<FoldChallengeDistribution, AkitaError>,
    ) -> Result<Self, AkitaError> {
        let family_name = family_name.into();
        validate_family_name(&family_name)?;
        let rows = rows
            .into_iter()
            .take(MAX_TRUSTED_CATALOG_ROWS + 1)
            .collect::<Vec<_>>();
        if rows.is_empty() || rows.len() > MAX_TRUSTED_CATALOG_ROWS {
            return Err(AkitaError::InvalidSetup(format!(
                "trusted schedule catalog row count {} is outside 1..={MAX_TRUSTED_CATALOG_ROWS}",
                rows.len()
            )));
        }

        let mut resolved = Vec::with_capacity(rows.len());
        for (profiles, schedule) in rows {
            let row = ResolvedScheduleRow::try_new(profiles, schedule, policy)?;
            validate_schedule_challenge_hooks(row.schedule(), &ring_challenge_config)?;
            resolved.push(row);
        }
        Self::from_resolved_rows(family_name, resolved, policy)
    }

    /// Extension seam: assemble explicitly audited rows without changing the
    /// ordinary artifact decoder; <https://github.com/LayerZero-Labs/akita/issues/285>.
    pub(crate) fn from_resolved_rows(
        family_name: String,
        mut resolved: Vec<ResolvedScheduleRow>,
        policy: &PlannerPolicy,
    ) -> Result<Self, AkitaError> {
        validate_family_name(&family_name)?;
        if resolved.is_empty() || resolved.len() > MAX_TRUSTED_CATALOG_ROWS {
            return Err(AkitaError::InvalidSetup(
                "trusted catalog row count is outside limits".into(),
            ));
        }
        resolved.sort_by_key(|row| row.selection().row_digest);
        let mut rows_by_key = resolved
            .iter()
            .enumerate()
            .map(|(index, row)| {
                (
                    key_for_profiles(
                        row.profiles(),
                        row.schedule().root_accumulated_setup_prefix_len,
                    )
                    .canonical_order_key(),
                    index,
                )
            })
            .collect::<Vec<_>>();
        rows_by_key.sort_by(|(left_key, left_index), (right_key, right_index)| {
            left_key.cmp(right_key).then_with(|| {
                resolved[*left_index]
                    .selection()
                    .row_digest
                    .cmp(&resolved[*right_index].selection().row_digest)
            })
        });
        let has_duplicate_lookup_key = rows_by_key.windows(2).any(|pair| pair[0].0 == pair[1].0);
        if has_duplicate_lookup_key {
            return Err(AkitaError::InvalidSetup(
                "trusted schedule catalog contains a duplicate prover lookup key".to_string(),
            ));
        }
        if resolved
            .windows(2)
            .any(|pair| pair[0].selection() == pair[1].selection())
        {
            return Err(AkitaError::InvalidSetup(
                "trusted schedule catalog contains duplicate row identities".to_string(),
            ));
        }

        let policy_digest = policy_digest(policy);
        let catalog_digest = catalog_digest(
            &family_name,
            policy_digest,
            resolved.iter().map(|row| row.selection().row_digest),
        );
        Ok(Self {
            policy: *policy,
            family_name,
            policy_digest,
            catalog_digest,
            coverage: CatalogCoverage::Complete,
            rows_by_digest: resolved,
            rows_by_key,
        })
    }

    /// Decode and validate one complete trusted catalog artifact.
    pub fn from_artifact_bytes(
        bytes: &[u8],
        expected_family_name: &str,
        policy: &PlannerPolicy,
        ring_challenge_config: impl Fn(usize) -> Result<FoldChallengeDistribution, AkitaError>,
    ) -> Result<Self, AkitaError> {
        if bytes.is_empty() || bytes.len() > MAX_TRUSTED_SCHEDULE_ARTIFACT_BYTES {
            return Err(AkitaError::InvalidSetup(format!(
                "schedule artifact byte length {} is outside 1..={MAX_TRUSTED_SCHEDULE_ARTIFACT_BYTES}",
                bytes.len()
            )));
        }
        validate_family_name(expected_family_name)?;
        let expected_family_json =
            serde_json::to_string(expected_family_name).map_err(|error| {
                AkitaError::InvalidSetup(format!(
                    "failed to encode trusted schedule family name: {error}"
                ))
            })?;
        let envelope: ScheduleCatalogArtifactEnvelopeV1 =
            serde_json::from_slice(bytes).map_err(|error| {
                AkitaError::InvalidSetup(format!("invalid schedule artifact envelope: {error}"))
            })?;
        if envelope.magic != ARTIFACT_MAGIC || envelope.version != ARTIFACT_VERSION {
            return Err(AkitaError::InvalidSetup(
                "unsupported schedule artifact format".to_string(),
            ));
        }
        if envelope.protocol_epoch != AKITA_INSTANCE_DESCRIPTOR_VERSION {
            return Err(AkitaError::InvalidSetup(format!(
                "schedule artifact protocol epoch {} does not match runtime epoch {}",
                envelope.protocol_epoch, AKITA_INSTANCE_DESCRIPTOR_VERSION
            )));
        }
        if envelope.family_name.get().len() > MAX_FAMILY_NAME_BYTES + 2 {
            return Err(AkitaError::InvalidSetup(format!(
                "schedule artifact family name length {} in its encoded token exceeds {} bytes",
                envelope.family_name.get().len(),
                MAX_FAMILY_NAME_BYTES + 2,
            )));
        }
        if envelope.family_name.get() != expected_family_json {
            return Err(AkitaError::InvalidSetup(format!(
                "schedule artifact family token does not match trusted family {expected_family_name:?}"
            )));
        }
        if envelope.policy_digest != policy_digest(policy) {
            return Err(AkitaError::InvalidSetup(
                "schedule artifact policy does not match the runtime config".to_string(),
            ));
        }
        let rows = envelope
            .rows
            .0
            .into_iter()
            .enumerate()
            .map(|(index, raw_row)| {
                let row: ScheduleCatalogArtifactRowV1 = serde_json::from_str(raw_row.get())
                    .map_err(|error| {
                        AkitaError::InvalidSetup(format!(
                            "invalid schedule artifact row {index}: {error}"
                        ))
                    })?;
                row.into_profile_and_schedule()
            })
            .collect::<Result<Vec<_>, AkitaError>>()?;
        let catalog = Self::try_new(expected_family_name, rows, policy, ring_challenge_config)?;
        if catalog.to_artifact_bytes()? != bytes {
            return Err(AkitaError::InvalidSetup(
                "schedule artifact is not in canonical JSON form or rows are not in canonical digest order"
                    .to_string(),
            ));
        }
        Ok(catalog)
    }

    /// Encode this validated catalog as the canonical versioned artifact.
    pub fn to_artifact_bytes(&self) -> Result<Vec<u8>, AkitaError> {
        self.validate_complete()?;
        for row in &self.rows_by_digest {
            row.require_ordinary_artifact()?;
        }
        let artifact = ScheduleCatalogArtifactRefV1 {
            magic: ARTIFACT_MAGIC,
            version: ARTIFACT_VERSION,
            protocol_epoch: AKITA_INSTANCE_DESCRIPTOR_VERSION,
            policy_digest: self.policy_digest,
            family_name: &self.family_name,
            rows: ScheduleCatalogArtifactRowsRef {
                rows: &self.rows_by_digest,
                row_byte_limit: MAX_TRUSTED_SCHEDULE_ARTIFACT_ROW_BYTES,
            },
        };
        encode_artifact(&artifact)
    }

    /// Reject a selected-row verifier view where a complete catalog is required.
    pub fn validate_complete(&self) -> Result<(), AkitaError> {
        match self.coverage {
            CatalogCoverage::Complete => Ok(()),
            CatalogCoverage::Selected { .. } => Err(AkitaError::InvalidSetup(
                "selected-row verifier catalog cannot serve as a complete catalog".into(),
            )),
        }
    }

    /// The complete policy against which every row was audited.
    pub fn policy(&self) -> &PlannerPolicy {
        &self.policy
    }

    /// Stable family label carried by the trusted artifact.
    pub fn family_name(&self) -> &str {
        &self.family_name
    }

    /// Digest of the validated policy and ordered semantic row identities.
    pub const fn catalog_digest(&self) -> [u8; 32] {
        self.catalog_digest
    }

    /// Check that this catalog belongs to the expected family and runtime policy.
    pub fn validate_binding(
        &self,
        expected_family_name: &str,
        policy: &PlannerPolicy,
        ring_challenge_config: impl Fn(usize) -> Result<FoldChallengeDistribution, AkitaError>,
    ) -> Result<(), AkitaError> {
        if self.family_name != expected_family_name {
            return Err(AkitaError::InvalidSetup(format!(
                "trusted schedule family {:?} does not match expected family {:?}",
                self.family_name, expected_family_name
            )));
        }
        if self.policy_digest != policy_digest(policy) {
            return Err(AkitaError::InvalidSetup(
                "trusted schedule policy does not match the runtime config".to_string(),
            ));
        }
        for row in &self.rows_by_digest {
            validate_schedule_challenge_hooks(row.schedule(), &ring_challenge_config)?;
        }
        Ok(())
    }

    /// Available audited rows in canonical row-digest order. A verifier view
    /// omits rows whose identities are retained only in its catalog commitment.
    pub fn rows(&self) -> impl ExactSizeIterator<Item = &ResolvedScheduleRow> {
        self.rows_by_digest.iter()
    }

    /// Number of admitted rows.
    pub fn len(&self) -> usize {
        self.rows_by_digest.len()
    }

    /// Whether the catalog contains no rows. Valid catalogs are never empty.
    pub fn is_empty(&self) -> bool {
        self.rows_by_digest.is_empty()
    }

    /// Resolve the proof supplied row digest. No key search or planner search runs here.
    pub fn resolve_selection(
        &self,
        selection: OpeningScheduleSelection,
    ) -> Result<&ResolvedScheduleRow, AkitaError> {
        let index = self
            .rows_by_digest
            .binary_search_by_key(&selection.row_digest, |row| row.selection().row_digest)
            .map_err(|_| {
                AkitaError::UnsupportedSchedule(
                    "selected schedule row is not present in the trusted catalog".to_string(),
                )
            })?;
        self.rows_by_digest.get(index).ok_or_else(|| {
            AkitaError::InvalidSetup("trusted schedule row index is out of bounds".to_string())
        })
    }

    /// Resolve the canonical honest prover row for a runtime key.
    pub fn resolve_key(&self, key: &ScheduleLookupKey) -> Result<&ResolvedScheduleRow, AkitaError> {
        self.resolve_key_matching(key, None)
    }

    /// Resolve the canonical honest prover row for exact committed profiles and
    /// the inherited setup-prefix domain its root accumulates (zero for none).
    pub fn resolve_profiles(
        &self,
        profiles: &CommittedGroupBatchProfile,
        root_accumulated_setup_prefix_len: usize,
    ) -> Result<&ResolvedScheduleRow, AkitaError> {
        self.resolve_key_matching(
            &key_for_profiles(profiles, root_accumulated_setup_prefix_len),
            Some(profiles),
        )
    }

    fn resolve_key_matching(
        &self,
        key: &ScheduleLookupKey,
        exact_profiles: Option<&CommittedGroupBatchProfile>,
    ) -> Result<&ResolvedScheduleRow, AkitaError> {
        let order_key = key.canonical_order_key();
        let row_for_index = |row_index: usize| {
            self.rows_by_digest.get(row_index).ok_or_else(|| {
                AkitaError::InvalidSetup("trusted schedule key index is out of bounds".to_string())
            })
        };
        let start = self
            .rows_by_key
            .partition_point(|(row_key, _)| row_key < &order_key);
        let (row_key, row_index) = self
            .rows_by_key
            .get(start)
            .ok_or_else(|| unsupported_schedule_lookup(key, exact_profiles.is_some()))?;
        let row = row_for_index(*row_index)?;
        if row_key != &order_key
            || exact_profiles.is_some_and(|profiles| row.profiles() != profiles)
        {
            return Err(unsupported_schedule_lookup(key, exact_profiles.is_some()));
        }
        Ok(row)
    }
}

#[derive(Serialize)]
struct ScheduleCatalogArtifactRefV1<'a> {
    magic: [u8; 8],
    version: u32,
    protocol_epoch: u32,
    policy_digest: [u8; 32],
    family_name: &'a str,
    rows: ScheduleCatalogArtifactRowsRef<'a>,
}

struct ScheduleCatalogArtifactRowsRef<'a> {
    rows: &'a [ResolvedScheduleRow],
    row_byte_limit: usize,
}

impl Serialize for ScheduleCatalogArtifactRowsRef<'_> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut rows = serializer.serialize_seq(Some(self.rows.len()))?;
        for (index, row) in self.rows.iter().enumerate() {
            let artifact_row = ScheduleCatalogArtifactRowRefV1 {
                schedule: row.schedule(),
            };
            encoded_row_token_with_limit(&artifact_row, self.row_byte_limit).map_err(|error| {
                <S::Error as serde::ser::Error>::custom(format!(
                    "trusted schedule row {index} cannot be encoded: {error}"
                ))
            })?;
            rows.serialize_element(&artifact_row)?;
        }
        rows.end()
    }
}

#[derive(Serialize)]
struct ScheduleCatalogArtifactRowRefV1<'a> {
    #[serde(serialize_with = "serialize_artifact_schedule")]
    schedule: &'a FoldSchedule,
}

// Omit the empty demand only in JSON artifacts; binary verifier views encode every field.
fn serialize_artifact_schedule<S: Serializer>(
    schedule: &FoldSchedule,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    let accumulated = schedule.root_accumulated_setup_prefix_len;
    let mut fields =
        serializer.serialize_struct("FoldSchedule", 3 + usize::from(accumulated != 0))?;
    if accumulated != 0 {
        fields.serialize_field("root_accumulated_setup_prefix_len", &accumulated)?;
    }
    fields.serialize_field("root", &schedule.root)?;
    fields.serialize_field("recursive_folds", &schedule.recursive_folds)?;
    fields.serialize_field("terminal", &schedule.terminal)?;
    fields.end()
}

fn encode_artifact(artifact: &impl Serialize) -> Result<Vec<u8>, AkitaError> {
    encode_artifact_with_limit(artifact, MAX_TRUSTED_SCHEDULE_ARTIFACT_BYTES)
}

fn encode_artifact_with_limit(
    artifact: &impl Serialize,
    limit: usize,
) -> Result<Vec<u8>, AkitaError> {
    let mut writer = CappedArtifactWriter::new(limit);
    let result = {
        let mut serializer = serde_json::Serializer::with_formatter(
            &mut writer,
            ReadableArtifactFormatter::default(),
        );
        artifact.serialize(&mut serializer)
    };
    if writer.limit_exceeded {
        return Err(AkitaError::InvalidSetup(format!(
            "encoded schedule artifact exceeds {limit} bytes"
        )));
    }
    result.map_err(|error| {
        AkitaError::InvalidSetup(format!("failed to encode schedule artifact: {error}"))
    })?;
    Ok(writer.bytes)
}

/// Encode a row exactly as it appears as a `RawValue` token in the artifact.
///
/// The two placeholder containers reproduce the catalog-object and rows-array
/// depth used by `ReadableArtifactFormatter`. This is a borrowed preflight: it
/// bounds the exact bytes accepted by the decoder without cloning a schedule.
fn encoded_row_token_with_limit(row: &impl Serialize, limit: usize) -> Result<Vec<u8>, AkitaError> {
    let mut writer = CappedArtifactWriter::new(limit);
    let result = {
        let mut serializer = serde_json::Serializer::with_formatter(
            &mut writer,
            ReadableArtifactFormatter::at_depth(2),
        );
        row.serialize(&mut serializer)
    };
    if writer.limit_exceeded {
        return Err(AkitaError::InvalidSetup(format!(
            "encoded trusted schedule row exceeds {limit} bytes"
        )));
    }
    result.map_err(|error| {
        AkitaError::InvalidSetup(format!("failed to encode trusted schedule row: {error}"))
    })?;
    Ok(writer.bytes)
}

struct CappedArtifactWriter {
    bytes: Vec<u8>,
    limit: usize,
    limit_exceeded: bool,
}

impl CappedArtifactWriter {
    fn new(limit: usize) -> Self {
        Self {
            bytes: Vec::new(),
            limit,
            limit_exceeded: false,
        }
    }
}

impl Write for CappedArtifactWriter {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        let Some(next_len) = self.bytes.len().checked_add(buffer.len()) else {
            self.limit_exceeded = true;
            return Err(io::Error::other("schedule artifact byte length overflow"));
        };
        if next_len > self.limit {
            self.limit_exceeded = true;
            return Err(io::Error::other("schedule artifact byte limit exceeded"));
        }
        self.bytes.extend_from_slice(buffer);
        Ok(buffer.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[derive(Default)]
struct ReadableArtifactFormatter {
    containers: Vec<ArtifactContainer>,
}

struct ArtifactContainer {
    pretty: bool,
    has_value: bool,
}

impl ReadableArtifactFormatter {
    fn at_depth(depth: usize) -> Self {
        Self {
            containers: (0..depth)
                .map(|_| ArtifactContainer {
                    pretty: false,
                    has_value: true,
                })
                .collect(),
        }
    }

    fn begin_container<W: Write + ?Sized>(
        &mut self,
        writer: &mut W,
        delimiter: u8,
        pretty: bool,
    ) -> io::Result<()> {
        self.containers.push(ArtifactContainer {
            pretty,
            has_value: false,
        });
        writer.write_all(&[delimiter])
    }

    fn end_container<W: Write + ?Sized>(
        &mut self,
        writer: &mut W,
        delimiter: u8,
    ) -> io::Result<()> {
        let container = self.containers.pop().ok_or_else(|| {
            io::Error::other("JSON serializer emitted an unbalanced container callback")
        })?;
        if container.pretty && container.has_value {
            writer.write_all(b"\n")?;
            write_indent(writer, self.containers.len())?;
        }
        writer.write_all(&[delimiter])
    }

    fn begin_value<W: Write + ?Sized>(&self, writer: &mut W, first: bool) -> io::Result<()> {
        let container = self.containers.last().ok_or_else(|| {
            io::Error::other("JSON serializer emitted a value outside a container")
        })?;
        if container.pretty {
            writer.write_all(if first { b"\n" } else { b",\n" })?;
            write_indent(writer, self.containers.len())
        } else if first {
            Ok(())
        } else {
            writer.write_all(b",")
        }
    }

    fn finish_value(&mut self) -> io::Result<()> {
        self.containers
            .last_mut()
            .ok_or_else(|| {
                io::Error::other("JSON serializer finished a value outside a container")
            })?
            .has_value = true;
        Ok(())
    }
}

impl Formatter for ReadableArtifactFormatter {
    fn begin_array<W: Write + ?Sized>(&mut self, writer: &mut W) -> io::Result<()> {
        // Break top-level arrays and row-owned lists (precommitments and
        // recursive folds). Keep arrays inside profiles and folds compact.
        let pretty = matches!(self.containers.len(), 1 | 4);
        self.begin_container(writer, b'[', pretty)
    }

    fn end_array<W: Write + ?Sized>(&mut self, writer: &mut W) -> io::Result<()> {
        self.end_container(writer, b']')
    }

    fn begin_array_value<W: Write + ?Sized>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        self.begin_value(writer, first)
    }

    fn end_array_value<W: Write + ?Sized>(&mut self, _writer: &mut W) -> io::Result<()> {
        self.finish_value()
    }

    fn begin_object<W: Write + ?Sized>(&mut self, writer: &mut W) -> io::Result<()> {
        // Break the catalog, each row, and the row's profile/schedule pair.
        // Nested protocol records stay compact on their structural line.
        let depth = self.containers.len();
        let pretty = matches!(depth, 0 | 2 | 3);
        self.begin_container(writer, b'{', pretty)
    }

    fn end_object<W: Write + ?Sized>(&mut self, writer: &mut W) -> io::Result<()> {
        self.end_container(writer, b'}')
    }

    fn begin_object_key<W: Write + ?Sized>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        self.begin_value(writer, first)
    }

    fn begin_object_value<W: Write + ?Sized>(&mut self, writer: &mut W) -> io::Result<()> {
        let separator = if self
            .containers
            .last()
            .ok_or_else(|| {
                io::Error::other("JSON serializer emitted an object value outside an object")
            })?
            .pretty
        {
            b": " as &[u8]
        } else {
            b":"
        };
        writer.write_all(separator)
    }

    fn end_object_value<W: Write + ?Sized>(&mut self, _writer: &mut W) -> io::Result<()> {
        self.finish_value()
    }
}

fn write_indent<W: Write + ?Sized>(writer: &mut W, depth: usize) -> io::Result<()> {
    for _ in 0..depth {
        writer.write_all(b"  ")?;
    }
    Ok(())
}

fn unsupported_schedule_lookup(key: &ScheduleLookupKey, exact_profiles: bool) -> AkitaError {
    AkitaError::UnsupportedSchedule(if exact_profiles {
        "no trusted schedule row matches the exact committed profiles".to_string()
    } else {
        format!("no trusted schedule row for request {key:?}")
    })
}

fn validate_family_name(family_name: &str) -> Result<(), AkitaError> {
    if family_name.is_empty() || family_name.len() > MAX_FAMILY_NAME_BYTES {
        return Err(AkitaError::InvalidSetup(format!(
            "schedule family name length {} is outside 1..={MAX_FAMILY_NAME_BYTES}",
            family_name.len()
        )));
    }
    let mut bytes = family_name.bytes();
    let Some(first) = bytes.next() else {
        return Err(AkitaError::InvalidSetup(
            "schedule family name must start with an ASCII alphanumeric character".to_string(),
        ));
    };
    if !first.is_ascii_alphanumeric()
        || !bytes.all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.'))
    {
        return Err(AkitaError::InvalidSetup(
            "schedule family name must be a filesystem-safe ASCII identifier containing only alphanumeric characters, '_', '-', or '.'"
                .to_string(),
        ));
    }
    Ok(())
}

fn key_for_profiles(
    profiles: &CommittedGroupBatchProfile,
    root_accumulated_setup_prefix_len: usize,
) -> ScheduleLookupKey {
    ScheduleLookupKey {
        root_accumulated_setup_prefix_len,
        final_group: profiles.final_group.group,
        precommitteds: profiles.precommitteds.clone(),
    }
}

fn catalog_digest(
    family_name: &str,
    policy_digest: [u8; 32],
    rows: impl ExactSizeIterator<Item = ScheduleRowDigest>,
) -> [u8; 32] {
    let mut bytes = Vec::with_capacity(32 + family_name.len() + rows.len() * 32 + 32);
    bytes.extend_from_slice(b"AKITA-TRUSTED-SCHEDULE-CATALOG-V1");
    bytes.extend_from_slice(&(family_name.len() as u64).to_le_bytes());
    bytes.extend_from_slice(family_name.as_bytes());
    bytes.extend_from_slice(&policy_digest);
    bytes.extend_from_slice(&(rows.len() as u64).to_le_bytes());
    for row in rows {
        bytes.extend_from_slice(row.as_bytes());
    }
    digest_descriptor_bytes(&bytes)
}

pub(crate) fn validate_schedule_challenge_hooks(
    schedule: &FoldSchedule,
    ring_challenge_config: &impl Fn(usize) -> Result<FoldChallengeDistribution, AkitaError>,
) -> Result<(), AkitaError> {
    let validate = |actual: FoldChallengeDistribution,
                    method: akita_params::OpeningMethod,
                    ring_dimension: usize,
                    uses_l2: bool,
                    position: ScheduleGroupPosition| {
        let expected = match method {
            akita_params::OpeningMethod::SubringCoefficientPacking {
                challenge_subring_dimension,
            } => FoldChallengeDistribution::production_for_ring_dim(challenge_subring_dimension)
                .ok_or_else(|| {
                    AkitaError::InvalidSetup(format!(
                        "{position} uses unsupported challenge subring D={challenge_subring_dimension}"
                    ))
                })?,
            akita_params::OpeningMethod::EvaluationTrace if uses_l2 => {
                akita_challenges::selective_l2_challenge_config(ring_dimension).map(akita_challenges::FoldChallengeDistribution::SignedSparse).ok_or_else(|| {
                    AkitaError::InvalidSetup(format!(
                        "{position} has no selective L2 challenge config for D={ring_dimension}"
                    ))
                })?
            }
            akita_params::OpeningMethod::EvaluationTrace => {
                ring_challenge_config(ring_dimension)?
            }
        };
        if actual != expected {
            return Err(AkitaError::InvalidSetup(format!(
                "{position} challenge config does not match the trusted runtime hook for D={ring_dimension}"
            )));
        }
        Ok(())
    };

    visit_schedule_groups(schedule, |group| match group {
        ScheduleGroup::Frozen {
            position, params, ..
        } => validate(
            params.fold_challenge_config(),
            params.opening_method(),
            params.inner_commit_matrix_params().ring_dimension(),
            matches!(
                params.inner_commit_matrix_params().security_route(),
                akita_params::InnerCommitSecurityRoute::L2 { .. }
            ),
            position,
        ),
        // A projected-L2 level draws the shell its stored filter selects.
        ScheduleGroup::Final {
            position, params, ..
        } => match params.fold_challenge_rule() {
            FoldChallengeRule::ProjectedL2(filter) => filter
                .check_config(params.own_group())
                .map_err(|error| match error {
                    AkitaError::InvalidSetup(message) => {
                        AkitaError::InvalidSetup(format!("{position}: {message}"))
                    }
                    error => error,
                }),
            FoldChallengeRule::SelectiveL2 => validate(
                params.fold_challenge_config(),
                params.opening_method(),
                params.d_a(),
                matches!(
                    params.inner().matrix.security_route(),
                    akita_params::InnerCommitSecurityRoute::L2 { .. }
                ),
                position,
            ),
        },
        ScheduleGroup::Terminal {
            position, params, ..
        } => validate(
            params.fold_challenge_config,
            akita_params::OpeningMethod::EvaluationTrace,
            params.d_a(),
            // A terminal reading a projected-L2 witness draws the production
            // family of its ring dimension unfiltered.
            match schedule.terminal_fold_challenge_rule() {
                FoldChallengeRule::ProjectedL2(_) => false,
                FoldChallengeRule::SelectiveL2 => matches!(
                    params.inner.matrix.security_route(),
                    akita_params::InnerCommitSecurityRoute::L2 { .. }
                ),
            },
            position,
        ),
    })
}

#[cfg(test)]
mod tests {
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
            ChallengeFilter, CommittedGroupParams, ProjectedCells, ProjectedL2Params,
            ProjectedPart, ProjectedPiece,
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
            ChallengeFilter, ProjectedL2Params, TailSegmentGroupLayout, TerminalCoeffWidth,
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
        });
        assert!(verifier_view::needs_version_3(&schedule));
    }

    /// The terminal draws by the witness it reads, on an L2 A route. After a
    /// projected-L2 fold it draws the production (31, 10) family at 64
    /// unfiltered, priced at `κ₁ = 51` and `κ₂² = 71`; after a digit-range
    /// fold, the selective-L2 (31, 11) shell, `κ₁ = 53` and `κ₂² = 75`, under
    /// its `Γ = 18` rejection (`specs/projected-l2-norm-check.md`, Notation).
    /// Each draw is refused, by the trusted hook and by the family the
    /// prover and verifier derive, after the other fold.
    #[test]
    fn the_terminal_draws_by_the_witness_it_reads() {
        use akita_challenges::D64_SELECTIVE_L2_CHALLENGE_CONFIG;
        use akita_params::sis::{
            sis_l2_table_key_for_collision_sq, SisL2TableDigest, SisModulusProfileId,
            DEFAULT_SIS_SECURITY_POLICY,
        };
        use akita_params::{
            ChallengeFilter, InnerCommitMatrixParams, PhysicalL2NormProofShape, ProjectedL2Params,
        };
        let hook = |d: usize| {
            FoldChallengeDistribution::production_for_ring_dim(d)
                .ok_or_else(|| AkitaError::InvalidSetup(format!("no production family at {d}")))
        };
        let production = FoldChallengeDistribution::production_for_ring_dim(64).unwrap();
        let shell = FoldChallengeDistribution::SignedSparse(D64_SELECTIVE_L2_CHALLENGE_CONFIG);
        let schedule = |projected: bool, config: FoldChallengeDistribution| {
            let mut schedule = one_recursive_fold_schedule();
            if projected {
                schedule.recursive_folds[0].params.projected_l2 = Some(ProjectedL2Params {
                    response_acceptance_cap: 1 << 30,
                    response_log_basis: 3,
                    parts: Vec::new(),
                    pieces: Vec::new(),
                    challenge_filter: ChallengeFilter::Unfiltered,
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
            schedule
        };
        let family = |schedule: &FoldSchedule| {
            schedule
                .terminal
                .fold_challenge_family(schedule.terminal_fold_challenge_rule())
        };

        let after_projected = schedule(true, production);
        validate_schedule_challenge_hooks(&after_projected, &hook).unwrap();
        let unfiltered = family(&after_projected).unwrap();
        assert_eq!(unfiltered.rejection(), None);
        assert_eq!(unfiltered.collision_operator_bound(), 51);
        assert_eq!(unfiltered.distribution().challenge_l2_sq_max(), 71);
        let selective_after_projected = schedule(true, shell);
        assert!(validate_schedule_challenge_hooks(&selective_after_projected, &hook).is_err());
        assert!(family(&selective_after_projected).is_err());

        let after_digits = schedule(false, shell);
        validate_schedule_challenge_hooks(&after_digits, &hook).unwrap();
        let selective = family(&after_digits).unwrap();
        assert_eq!(selective.collision_operator_bound(), 18);
        assert_eq!(selective.distribution().l1_norm(), 53);
        assert_eq!(selective.distribution().challenge_l2_sq_max(), 75);
        let unfiltered_after_digits = schedule(false, production);
        assert!(validate_schedule_challenge_hooks(&unfiltered_after_digits, &hook).is_err());
        assert!(family(&unfiltered_after_digits).is_err());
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
}
