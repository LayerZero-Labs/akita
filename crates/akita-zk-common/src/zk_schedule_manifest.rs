//! Canonical `AKZKMD02` artifacts for Akita ZK schedule tails.
//!
//! The binary envelope uses little-endian integers, length-prefixed ASCII
//! catalog keys, and fixed-width tail entries. Its version fixes the entire
//! field layout and tail wire protocol. Decoding requires the expected public
//! setup and policy.

mod tail_digest;

pub use tail_digest::compute_zk_tail_digest;

use akita_error::AkitaError;
use akita_params::zk::{AkitaZkConfig, SigmaSamplerMode};
use akita_params::{ScheduleRowDigest, SisModulusProfileId, AKITA_INSTANCE_DESCRIPTOR_VERSION};
use akita_types::{setup_seed_digest, AkitaSetupSeed};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use crate::sumcheck::MAX_FUSED_SUMCHECK_VARS;

const MAGIC_V2: [u8; 8] = *b"AKZKMD02";
const VERSION_V2: u32 = 2;
const MAGIC_V3: [u8; 8] = *b"AKZKMD03";
const VERSION_V3: u32 = 3;
const MATRIX_MAP_VERSION: u32 = 1;
const MAX_KEY_BYTES: usize = 128;
const TAIL_BYTES: usize = 120;
const MIN_CATALOG_ENTRY_BYTES: usize = 2 + 1 + 32;

/// Maximum encoded size of an Akita ZK schedule manifest.
pub const MAX_ZK_MANIFEST_BYTES: usize = 4 * 1024 * 1024;

/// Schedule and layout identity for one admitted Akita ZK tail.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ZkTailManifestEntry {
    /// Canonical opening schedule row digest.
    #[serde(with = "row_digest")]
    pub opening_row_digest: ScheduleRowDigest,
    /// Digest of the pad layout including operand-pad order.
    pub pad_layout_digest: [u8; 32],
    /// Log-size of the response evaluation domain.
    pub nu_z: usize,
    /// Log-size of the auxiliary evaluation domain.
    pub nu_aux: usize,
    /// Exact shared public stream prefix in field elements.
    pub required_stream_len: usize,
    /// Digest of the plan, commitment and response parameters.
    pub tail_digest: [u8; 32],
}

impl ZkTailManifestEntry {
    /// Canonical key consisting of the opening row and pad layout identities.
    #[must_use]
    pub fn tail_key(&self) -> (ScheduleRowDigest, [u8; 32]) {
        (self.opening_row_digest, self.pad_layout_digest)
    }
}

/// Canonical catalog bindings and admitted Akita ZK tail metadata.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AkitaZkScheduleManifest {
    /// Artifact magic identifying the Akita ZK format.
    pub magic: [u8; 8],
    /// Artifact schema version.
    pub version: u32,
    /// Akita transcript descriptor version.
    pub protocol_epoch: u32,
    /// Planner and SIS policy digest.
    pub policy_digest: [u8; 32],
    /// Public matrix stream identity from `akita_types::setup_seed_digest`.
    pub setup_seed_digest: [u8; 32],
    /// Version of the single-stream, offset-zero matrix map.
    pub matrix_map_version: u32,
    /// Field modulus profile certified by the tail.
    pub modulus_profile: SisModulusProfileId,
    /// Zero-knowledge configuration for the opening family. Its cut level is
    /// the bundle's default; the opening catalogs may also hold rows at other
    /// cut levels with the same response digits, `α` and residual ring
    /// dimension.
    pub zk_config: AkitaZkConfig,
    /// Family keys mapped to validated opening catalog digests.
    pub opening_catalogs: BTreeMap<String, [u8; 32]>,
    /// Validated response completion catalog digest.
    pub completion_z31_digest: [u8; 32],
    /// Validated auxiliary completion catalog digest.
    pub completion_aux2_digest: [u8; 32],
    /// Admitted tails in strictly increasing key order.
    pub tails: Vec<ZkTailManifestEntry>,
}

impl AkitaZkScheduleManifest {
    /// Populate the envelope and canonicalize the supplied tails.
    pub fn new<P: crate::AkitaZkProfile>(
        policy_digest: [u8; 32],
        setup_seed: &AkitaSetupSeed,
        zk_config: AkitaZkConfig,
        opening_catalogs: BTreeMap<String, [u8; 32]>,
        completion_z31_digest: [u8; 32],
        completion_aux2_digest: [u8; 32],
        tails: Vec<ZkTailManifestEntry>,
    ) -> Result<Self, AkitaError> {
        let (magic, version) = envelope_for(zk_config.sampler_mode());
        let mut manifest = Self {
            magic,
            version,
            protocol_epoch: AKITA_INSTANCE_DESCRIPTOR_VERSION,
            policy_digest,
            setup_seed_digest: seed_digest(setup_seed)?,
            matrix_map_version: MATRIX_MAP_VERSION,
            modulus_profile: P::MODULUS_PROFILE,
            zk_config,
            opening_catalogs,
            completion_z31_digest,
            completion_aux2_digest,
            tails,
        };
        manifest.canonicalize()?;
        Ok(manifest)
    }

    /// Sort tails by their canonical keys and validate the resulting manifest.
    pub fn canonicalize(&mut self) -> Result<(), AkitaError> {
        self.tails
            .sort_unstable_by_key(ZkTailManifestEntry::tail_key);
        self.validate()
    }

    fn validate(&self) -> Result<(), AkitaError> {
        let (expected_magic, expected_version) = envelope_for(self.zk_config.sampler_mode());
        if self.magic != expected_magic
            || self.version != expected_version
            || self.protocol_epoch != AKITA_INSTANCE_DESCRIPTOR_VERSION
            || self.matrix_map_version != MATRIX_MAP_VERSION
            || !matches!(
                self.modulus_profile,
                SisModulusProfileId::Q128Offset6A23801F | SisModulusProfileId::Q64Offset59
            )
        {
            return Err(invalid("unsupported envelope"));
        }
        if self.opening_catalogs.is_empty() || self.tails.is_empty() {
            return Err(invalid("missing opening catalogs or tails"));
        }
        if self.opening_catalogs.keys().any(|key| {
            key.is_empty()
                || key.len() > MAX_KEY_BYTES
                || !key
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
                || matches!(key.as_str(), "." | "..")
        }) {
            return Err(invalid("invalid catalog key"));
        }
        if self
            .tails
            .windows(2)
            .any(|pair| pair[0].tail_key() >= pair[1].tail_key())
        {
            return Err(invalid("tail keys must be sorted and unique"));
        }
        if self.tails.iter().any(|tail| {
            !(akita_projection::MIN_NU_Z as usize..=akita_projection::MAX_NU_Z as usize)
                .contains(&tail.nu_z)
                || !(10..=MAX_FUSED_SUMCHECK_VARS).contains(&tail.nu_aux)
                || tail.required_stream_len == 0
        }) {
            return Err(invalid("invalid tail dimensions"));
        }
        Ok(())
    }

    /// Encode this manifest with a fixed field order and no trailing data.
    pub fn to_artifact_bytes(&self) -> Result<Vec<u8>, AkitaError> {
        self.validate()?;
        const HEADER_BYTES_V2: usize = 8 + 4 * 3 + 32 * 4 + 1 + 4 * 4 + 4 * 2;
        let header_bytes = HEADER_BYTES_V2 + usize::from(!self.zk_config.sampler_mode().is_rej1());
        let catalog_bytes =
            akita_error::checked::sum(self.opening_catalogs.keys().map(|key| 34 + key.len()));
        let size = catalog_bytes
            .and_then(|catalog_bytes| {
                akita_error::checked::mul_add(
                    self.tails.len(),
                    TAIL_BYTES,
                    header_bytes + catalog_bytes,
                )
            })
            .filter(|&size| size <= MAX_ZK_MANIFEST_BYTES)
            .ok_or_else(|| invalid("artifact exceeds its byte limit"))?;
        let mut bytes = Vec::with_capacity(size);
        bytes.extend(self.magic);
        bytes.extend(self.version.to_le_bytes());
        bytes.extend(self.protocol_epoch.to_le_bytes());
        bytes.extend(self.policy_digest);
        bytes.extend(self.setup_seed_digest);
        bytes.extend(self.matrix_map_version.to_le_bytes());
        bytes.push(self.modulus_profile.tag());
        bytes.extend(self.zk_config.cut_level().to_le_bytes());
        bytes.extend(self.zk_config.response_digits().to_le_bytes());
        bytes.extend(self.zk_config.rej1_alpha().to_le_bytes());
        bytes.extend((self.zk_config.residual_ring_dimension() as u32).to_le_bytes());
        if !self.zk_config.sampler_mode().is_rej1() {
            bytes.push(self.zk_config.sampler_mode().tag());
        }
        bytes.extend(self.completion_z31_digest);
        bytes.extend(self.completion_aux2_digest);
        bytes.extend((self.opening_catalogs.len() as u32).to_le_bytes());
        for (key, digest) in &self.opening_catalogs {
            bytes.extend((key.len() as u16).to_le_bytes());
            bytes.extend(key.as_bytes());
            bytes.extend(digest);
        }
        bytes.extend((self.tails.len() as u32).to_le_bytes());
        for tail in &self.tails {
            bytes.extend(tail.opening_row_digest.as_bytes());
            bytes.extend(tail.pad_layout_digest);
            bytes.extend((tail.nu_z as u64).to_le_bytes());
            bytes.extend((tail.nu_aux as u64).to_le_bytes());
            bytes.extend((tail.required_stream_len as u64).to_le_bytes());
            bytes.extend(tail.tail_digest);
        }
        Ok(bytes)
    }

    /// Decode a canonical artifact bound to the supplied setup, policy and ZK
    /// configuration. The configurations must agree in every parameter except
    /// the cut level, which the caller chooses among the cut levels of the
    /// catalog rows.
    pub fn from_artifact_bytes<P: crate::AkitaZkProfile>(
        bytes: &[u8],
        expected_seed: &AkitaSetupSeed,
        expected_policy_digest: [u8; 32],
        expected_zk_config: AkitaZkConfig,
    ) -> Result<Self, AkitaError> {
        if bytes.len() > MAX_ZK_MANIFEST_BYTES {
            return Err(invalid("artifact exceeds its byte limit"));
        }
        let mut reader = Reader(bytes);
        let magic = reader.array()?;
        let version = reader.u32()?;
        let protocol_epoch = reader.u32()?;
        let policy_digest = reader.array()?;
        let setup_seed_digest = reader.array()?;
        let matrix_map_version = reader.u32()?;
        let modulus_profile = SisModulusProfileId::from_tag(reader.array::<1>()?[0])
            .ok_or_else(|| invalid("unknown modulus profile"))?;
        let is_v3 = if magic == MAGIC_V2 && version == VERSION_V2 {
            false
        } else if magic == MAGIC_V3 && version == VERSION_V3 {
            true
        } else {
            return Err(invalid("unsupported envelope"));
        };
        if protocol_epoch != AKITA_INSTANCE_DESCRIPTOR_VERSION
            || matrix_map_version != MATRIX_MAP_VERSION
            || modulus_profile != P::MODULUS_PROFILE
        {
            return Err(invalid("unsupported envelope"));
        }
        let cut_level = reader.u32()?;
        let response_digits = reader.u32()?;
        let rej1_alpha = reader.u32()?;
        let residual_ring_dimension = reader.u32()? as usize;
        let sampler_mode = if is_v3 {
            SigmaSamplerMode::from_tag(reader.array::<1>()?[0])
                .ok_or_else(|| invalid("unknown sampler mode"))?
        } else {
            SigmaSamplerMode::Rej1
        };
        let zk_config = AkitaZkConfig::new_with_sampler(
            cut_level,
            response_digits,
            rej1_alpha,
            residual_ring_dimension,
            sampler_mode,
        )?;
        if setup_seed_digest != seed_digest(expected_seed)?
            || policy_digest != expected_policy_digest
            || !same_parameters_except_cut(zk_config, expected_zk_config)
        {
            return Err(invalid("artifact setup, policy or configuration mismatch"));
        }
        let completion_z31_digest = reader.array()?;
        let completion_aux2_digest = reader.array()?;
        let catalog_count = reader.count(MIN_CATALOG_ENTRY_BYTES)?;
        let mut opening_catalogs = BTreeMap::new();
        for _ in 0..catalog_count {
            let len = usize::from(u16::from_le_bytes(reader.array()?));
            if !(1..=MAX_KEY_BYTES).contains(&len) {
                return Err(invalid("invalid catalog key length"));
            }
            let key = core::str::from_utf8(reader.take(len)?)
                .map_err(|_| invalid("invalid catalog key"))?;
            let digest = reader.array()?;
            if opening_catalogs
                .last_key_value()
                .is_some_and(|(prev, _): (&String, _)| prev.as_str() >= key)
            {
                return Err(invalid("catalog keys must be sorted and unique"));
            }
            opening_catalogs.insert(key.to_owned(), digest);
        }
        let tail_count = reader.count(TAIL_BYTES)?;
        if tail_count * TAIL_BYTES != reader.0.len() {
            return Err(invalid("unknown fields or trailing bytes"));
        }
        let tails = (0..tail_count)
            .map(|_| {
                Ok(ZkTailManifestEntry {
                    opening_row_digest: ScheduleRowDigest::from_bytes(reader.array()?),
                    pad_layout_digest: reader.array()?,
                    nu_z: reader.usize()?,
                    nu_aux: reader.usize()?,
                    required_stream_len: reader.usize()?,
                    tail_digest: reader.array()?,
                })
            })
            .collect::<Result<Vec<_>, AkitaError>>()?;
        let decoded = Self {
            magic,
            version,
            protocol_epoch,
            policy_digest,
            setup_seed_digest,
            matrix_map_version,
            modulus_profile,
            zk_config,
            opening_catalogs,
            completion_z31_digest,
            completion_aux2_digest,
            tails,
        };
        if decoded.to_artifact_bytes()? != bytes {
            return Err(invalid("non-canonical artifact"));
        }
        Ok(decoded)
    }
}

fn same_parameters_except_cut(left: AkitaZkConfig, right: AkitaZkConfig) -> bool {
    left.response_digits() == right.response_digits()
        && left.rej1_alpha() == right.rej1_alpha()
        && left.residual_ring_dimension() == right.residual_ring_dimension()
        && left.sampler_mode() == right.sampler_mode()
}

/// Envelope identity per sampler mode: Rej1 keeps the v2 bytes unchanged.
const fn envelope_for(mode: SigmaSamplerMode) -> ([u8; 8], u32) {
    match mode {
        SigmaSamplerMode::Rej1 => (MAGIC_V2, VERSION_V2),
        SigmaSamplerMode::TransportMod5 => (MAGIC_V3, VERSION_V3),
    }
}

fn invalid(reason: &str) -> AkitaError {
    AkitaError::InvalidSetup(format!("invalid Akita ZK schedule manifest: {reason}"))
}

fn seed_digest(seed: &AkitaSetupSeed) -> Result<[u8; 32], AkitaError> {
    setup_seed_digest(seed).map_err(|error| AkitaError::InvalidSetup(error.to_string()))
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, len: usize) -> Result<&'a [u8], AkitaError> {
        let (head, remainder) = self
            .0
            .split_at_checked(len)
            .ok_or_else(|| invalid("truncated artifact"))?;
        self.0 = remainder;
        Ok(head)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], AkitaError> {
        self.take(N)?
            .try_into()
            .map_err(|_| invalid("truncated field"))
    }

    fn u32(&mut self) -> Result<u32, AkitaError> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn count(&mut self, min_entry_bytes: usize) -> Result<usize, AkitaError> {
        let count = self.u32()? as usize;
        if count > self.0.len() / min_entry_bytes {
            return Err(invalid("entry count exceeds remaining bytes"));
        }
        Ok(count)
    }

    fn usize(&mut self) -> Result<usize, AkitaError> {
        usize::try_from(u64::from_le_bytes(self.array()?)).map_err(|_| invalid("integer overflow"))
    }
}

mod row_digest {
    use super::*;
    use serde::{Deserializer, Serializer};

    pub(super) fn serialize<S: Serializer>(
        digest: &ScheduleRowDigest,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        digest.as_bytes().serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<ScheduleRowDigest, D::Error> {
        <[u8; 32]>::deserialize(deserializer).map(ScheduleRowDigest::from_bytes)
    }
}

#[cfg(test)]
mod tests;
