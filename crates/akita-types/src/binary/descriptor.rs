use super::BinaryIndexMap;
pub use crate::root_repacking::RootLaneLayout;
use akita_error::AkitaError;
use akita_serialization::SerializationError;
use std::io::{Cursor, Read};

/// Selected small commitment modulus. This constant is not SIS admission.
pub const BINARY_SOURCE_Q: u32 = 14_253_409;
/// Honest centered image representatives, inclusive.
pub const CANONICAL_IMAGE_WINDOW: (i32, i32) = (-7_126_704, 7_126_704);
/// Full malicious eight-balanced-digit interval, inclusive.
pub const ENFORCED_IMAGE_WINDOW: (i32, i32) = (-9_586_980, 7_190_235);
/// Four balanced base-eight response digits, inclusive.
pub const BINARY_RESPONSE_INTERVAL: (i32, i32) = (-2340, 1755);
/// Bounded wire manifest size; schedule admission may impose a smaller limit.
pub const MAX_BINARY_POLYNOMIALS: usize = 4096;

/// Commitment profile identities are canonical schedule/profile digests, not certificates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BinaryCommitmentProfiles {
    pub a: [u8; 32],
    pub b: [u8; 32],
}

/// Immutable v1 source descriptor. Its fixed tags identify binary polynomial-basis
/// words, Phi243/Psi1944, signed interleaving, the explicit column transpose,
/// indexed bounded-weight-46 challenges with `Shake256V1` deterministic signs, and the conditional
/// signed-bit/zero-padding agreement contract. None of these tags admits a schedule.
///
/// The descriptor also fixes the public lane layout of the binary root's
/// outgoing digit table ([`RootLaneLayout`]). The padded-stride layout keeps
/// the v1 encoding; interleaved lane runs encode as v2 (one layout byte after
/// the six tags), so the two layouts never share a transcript identity.
/// A source of more than one A block ([`BinaryIndexMap::a_blocks`]) encodes
/// as v3: one layout byte for either layout, then the A block width as a
/// little-endian `u64`. Single-block sources keep their v1/v2 bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BinarySourceDescriptor {
    index: BinaryIndexMap,
    polynomials: Vec<[u8; 32]>,
    profiles: BinaryCommitmentProfiles,
    root_lanes: RootLaneLayout,
}

/// Descriptor version that adds an explicit root lane layout byte.
const ROOT_LANES_VERSION: u8 = 2;
/// Layout byte of [`RootLaneLayout::InterleavedRuns`] in a v2 or v3 descriptor.
const INTERLEAVED_RUNS_TAG: u8 = 2;
/// Layout byte of [`RootLaneLayout::PaddedStride`] in a v3 descriptor.
const PADDED_STRIDE_TAG: u8 = 1;
/// Descriptor version of a source with more than one A block.
const A_BLOCKS_VERSION: u8 = 3;
impl BinarySourceDescriptor {
    /// Polynomial identities are ordered, unique, and nonempty. The source's
    /// A blocks must be admitted ([`BinaryIndexMap::admit_a_blocks`]), so no
    /// descriptor of an unevidenced block width exists.
    pub fn new(
        index: BinaryIndexMap,
        polynomials: Vec<[u8; 32]>,
        profiles: BinaryCommitmentProfiles,
    ) -> Result<Self, AkitaError> {
        index.admit_a_blocks()?;
        if polynomials.is_empty() || polynomials.len() > MAX_BINARY_POLYNOMIALS {
            return Err(AkitaError::InvalidSize {
                expected: MAX_BINARY_POLYNOMIALS,
                actual: polynomials.len(),
            });
        }
        akita_error::checked::product([polynomials.len(), index.padded_carriers(), 256])
            .ok_or_else(|| AkitaError::InvalidInput("binary group MLE size overflow".into()))?;
        for (i, id) in polynomials.iter().enumerate() {
            if polynomials.iter().take(i).any(|previous| previous == id) {
                return Err(AkitaError::InvalidInput(
                    "duplicate binary polynomial identity".into(),
                ));
            }
        }
        Ok(Self {
            index,
            polynomials,
            profiles,
            root_lanes: RootLaneLayout::PaddedStride,
        })
    }

    /// The same source with the binary root's digit lanes in `layout`.
    #[must_use]
    pub fn with_root_lane_layout(mut self, layout: RootLaneLayout) -> Self {
        self.root_lanes = layout;
        self
    }

    /// Public lane layout of the binary root's outgoing digit table.
    pub fn root_lane_layout(&self) -> RootLaneLayout {
        self.root_lanes
    }
    pub fn index_map(&self) -> &BinaryIndexMap {
        &self.index
    }
    pub fn polynomials(&self) -> &[[u8; 32]] {
        &self.polynomials
    }
    pub fn profiles(&self) -> &BinaryCommitmentProfiles {
        &self.profiles
    }

    /// Owners of the A identity: every polynomial's column is split into
    /// [`BinaryIndexMap::a_blocks`] blocks, in polynomial-major order, and
    /// block `g` of polynomial `p` is A owner `p * blocks + g`. Every A-side
    /// table (images, residual rows, the projection batching) runs over these
    /// owners; the word claim, U and the carries stay per polynomial.
    pub fn a_owners(&self) -> usize {
        self.polynomials.len() * self.index.a_blocks()
    }

    /// Sole transcript encoding: fixed domain/version/tags, LE integers, then
    /// ordered polynomial identities. Consumers absorb these bytes directly.
    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut out = b"AkitaBinarySource".to_vec();
        let blocks = self.index.a_blocks() > 1;
        out.push(match (blocks, self.root_lanes) {
            (true, _) => A_BLOCKS_VERSION,
            (false, RootLaneLayout::PaddedStride) => 1,
            (false, RootLaneLayout::InterleavedRuns) => ROOT_LANES_VERSION,
        });
        // source, basis, Psi, packing/permutation, challenge, agreement identities.
        out.extend_from_slice(&[1, 1, 1, 1, 1, 1]);
        if blocks {
            out.push(match self.root_lanes {
                RootLaneLayout::PaddedStride => PADDED_STRIDE_TAG,
                RootLaneLayout::InterleavedRuns => INTERLEAVED_RUNS_TAG,
            });
            out.extend_from_slice(&(self.index.a_block_rows() as u64).to_le_bytes());
        } else if self.root_lanes == RootLaneLayout::InterleavedRuns {
            out.push(INTERLEAVED_RUNS_TAG);
        }
        for value in [
            self.index.word_width(),
            self.index.logical_len(),
            self.index.padded_carriers(),
            self.index.columns(),
            self.polynomials.len(),
        ] {
            out.extend_from_slice(&(value as u64).to_le_bytes());
        }
        out.extend_from_slice(&BINARY_SOURCE_Q.to_le_bytes());
        for value in [
            CANONICAL_IMAGE_WINDOW.0,
            CANONICAL_IMAGE_WINDOW.1,
            ENFORCED_IMAGE_WINDOW.0,
            ENFORCED_IMAGE_WINDOW.1,
            BINARY_RESPONSE_INTERVAL.0,
            BINARY_RESPONSE_INTERVAL.1,
        ] {
            out.extend_from_slice(&value.to_le_bytes());
        }
        // Reserved v1 byte. Retained so word-only statements keep their bytes.
        out.push(5);
        out.extend_from_slice(&self.profiles.a);
        out.extend_from_slice(&self.profiles.b);
        for id in &self.polynomials {
            out.extend_from_slice(id);
        }
        out
    }

    /// Decode a whole descriptor, rejecting unknown tags, counts, noncanonical
    /// constants and trailing bytes before returning any protocol value.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, SerializationError> {
        let bad =
            || SerializationError::InvalidData("noncanonical binary source descriptor".into());
        let mut reader = Cursor::new(bytes);
        let mut header = [0u8; 24];
        reader.read_exact(&mut header)?;
        // v1 is the padded-stride layout. v2 carries one layout byte, and
        // only interleaved runs use it, so each layout has one encoding.
        let (name, tags) = header.split_at(17);
        if name != b"AkitaBinarySource" || tags.get(1..) != Some(&[1u8; 6][..]) {
            return Err(bad());
        }
        let (root_lanes, a_block_rows) = match tags.first() {
            Some(1) => (RootLaneLayout::PaddedStride, None),
            Some(&ROOT_LANES_VERSION) => {
                let mut layout = [0];
                reader.read_exact(&mut layout)?;
                if layout != [INTERLEAVED_RUNS_TAG] {
                    return Err(bad());
                }
                (RootLaneLayout::InterleavedRuns, None)
            }
            Some(&A_BLOCKS_VERSION) => {
                let mut layout = [0];
                reader.read_exact(&mut layout)?;
                let lanes = match layout {
                    [PADDED_STRIDE_TAG] => RootLaneLayout::PaddedStride,
                    [INTERLEAVED_RUNS_TAG] => RootLaneLayout::InterleavedRuns,
                    _ => return Err(bad()),
                };
                let mut rows = [0; 8];
                reader.read_exact(&mut rows)?;
                let rows = usize::try_from(u64::from_le_bytes(rows)).map_err(|_| bad())?;
                (lanes, Some(rows))
            }
            _ => return Err(bad()),
        };
        let mut dimensions = [0usize; 5];
        for value in &mut dimensions {
            let mut buf = [0; 8];
            reader.read_exact(&mut buf)?;
            *value = usize::try_from(u64::from_le_bytes(buf)).map_err(|_| bad())?;
        }
        let [ell, logical, padded, columns, count] = dimensions;
        if count == 0 || count > MAX_BINARY_POLYNOMIALS {
            return Err(bad());
        }
        let mut q = [0; 4];
        reader.read_exact(&mut q)?;
        if u32::from_le_bytes(q) != BINARY_SOURCE_Q {
            return Err(bad());
        }
        for expected in [
            CANONICAL_IMAGE_WINDOW.0,
            CANONICAL_IMAGE_WINDOW.1,
            ENFORCED_IMAGE_WINDOW.0,
            ENFORCED_IMAGE_WINDOW.1,
            BINARY_RESPONSE_INTERVAL.0,
            BINARY_RESPONSE_INTERVAL.1,
        ] {
            let mut buf = [0; 4];
            reader.read_exact(&mut buf)?;
            if i32::from_le_bytes(buf) != expected {
                return Err(bad());
            }
        }
        let mut reserved = [0];
        reader.read_exact(&mut reserved)?;
        if reserved != [5] {
            return Err(bad());
        }
        let mut profiles = BinaryCommitmentProfiles {
            a: [0; 32],
            b: [0; 32],
        };
        reader.read_exact(&mut profiles.a)?;
        reader.read_exact(&mut profiles.b)?;
        let remaining = bytes
            .len()
            .checked_sub(reader.position() as usize)
            .ok_or_else(bad)?;
        if akita_error::checked::product([count, 32]) != Some(remaining) {
            return Err(bad());
        }
        let mut index = BinaryIndexMap::new(ell, logical, padded, columns).map_err(|_| bad())?;
        // One encoding per geometry: v3 exactly when the source has several
        // A blocks, at an admitted block width.
        match a_block_rows {
            Some(rows) => {
                index = index.with_a_block_rows(rows).map_err(|_| bad())?;
                if index.a_blocks() < 2 {
                    return Err(bad());
                }
            }
            None if index.a_blocks() > 1 => return Err(bad()),
            None => {}
        }
        let mut polynomials = Vec::with_capacity(count);
        for _ in 0..count {
            let mut id = [0; 32];
            reader.read_exact(&mut id)?;
            polynomials.push(id);
        }
        Self::new(index, polynomials, profiles)
            .map(|descriptor| descriptor.with_root_lane_layout(root_lanes))
            .map_err(|_| bad())
    }
}
