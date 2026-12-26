//! Stored form of [`CommittedGroupParams`].
//!
//! Text formats name every field and omit the unset multi-chunk fields and an
//! absent projected-L2 form, so single-chunk JSON catalog rows keep their
//! bytes. Binary formats such as postcard are positional and always carry the
//! multi-chunk fields. They carry the projected-L2 form in the
//! `successor_block_len` slot, whose first two states encode exactly as the
//! `Option<usize>` stored there before ([`SuccessorSlot`]), so a level
//! without the form keeps its bytes and a decoder that knows only those two
//! states rejects one with it.

use serde::de::Deserializer;
use serde::ser::{SerializeStruct, Serializer};
use serde::{Deserialize, Serialize};

use super::groups::FoldGroups;
use super::CommittedGroupParams;
use crate::layout::projected_l2::ProjectedL2Params;
use crate::sis::OpenCommitMatrixParams;
use crate::witness::ChunkedWitnessCfg;
use crate::{CommitmentPayloadMode, CommittedSourceEncoding, RingRelationMode};

const NAME: &str = "CommittedGroupParams";

/// The binary `successor_block_len` slot. [`Self::Absent`] and
/// [`Self::Present`] are the tags and contents of `Option<usize>`; the third
/// state adds a level's projected-L2 form.
///
/// Variants are append-only.
#[derive(Default, Serialize, Deserialize)]
enum SuccessorSlot<F> {
    #[default]
    Absent,
    Present(usize),
    ProjectedL2 {
        successor_block_len: Option<usize>,
        form: F,
    },
}

impl<F> SuccessorSlot<F> {
    fn new(successor_block_len: Option<usize>, form: Option<F>) -> Self {
        match (successor_block_len, form) {
            (None, None) => Self::Absent,
            (Some(len), None) => Self::Present(len),
            (successor_block_len, Some(form)) => Self::ProjectedL2 {
                successor_block_len,
                form,
            },
        }
    }

    fn split(self) -> (Option<usize>, Option<F>) {
        match self {
            Self::Absent => (None, None),
            Self::Present(len) => (Some(len), None),
            Self::ProjectedL2 {
                successor_block_len,
                form,
            } => (successor_block_len, Some(form)),
        }
    }
}

impl Serialize for CommittedGroupParams {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let text = serializer.is_human_readable();
        let mut state = serializer.serialize_struct(NAME, 9)?;
        state.serialize_field("groups", &self.groups)?;
        state.serialize_field("open_matrix", &self.open_matrix)?;
        state.serialize_field("payload_mode", &self.payload_mode)?;
        state.serialize_field("ring_relation_mode", &self.ring_relation_mode)?;
        state.serialize_field("source_encoding", &self.source_encoding)?;
        state.serialize_field("witness_chunk", &self.witness_chunk)?;
        if !text {
            state.serialize_field(
                "successor_block_len",
                &SuccessorSlot::new(self.successor_block_len, self.projected_l2.as_ref()),
            )?;
            state.serialize_field("witness_chunk_ends", &self.witness_chunk_ends)?;
            state.skip_field("projected_l2")?;
            return state.end();
        }
        match self.successor_block_len {
            None => state.skip_field("successor_block_len")?,
            Some(len) => state.serialize_field("successor_block_len", &Some(len))?,
        }
        if self.witness_chunk_ends.is_empty() {
            state.skip_field("witness_chunk_ends")?;
        } else {
            state.serialize_field("witness_chunk_ends", &self.witness_chunk_ends)?;
        }
        match &self.projected_l2 {
            None => state.skip_field("projected_l2")?,
            Some(form) => state.serialize_field("projected_l2", form)?,
        }
        state.end()
    }
}

/// The stored fields, with `Slot` read in the `successor_block_len` position
/// and `Tail` in the `projected_l2` position.
#[derive(Deserialize)]
#[serde(rename = "CommittedGroupParams")]
struct StoredParams<Slot, Tail> {
    groups: FoldGroups,
    open_matrix: OpenCommitMatrixParams,
    payload_mode: CommitmentPayloadMode,
    ring_relation_mode: RingRelationMode,
    source_encoding: CommittedSourceEncoding,
    witness_chunk: ChunkedWitnessCfg,
    #[serde(default)]
    successor_block_len: Slot,
    #[serde(default)]
    witness_chunk_ends: Vec<usize>,
    #[serde(default)]
    projected_l2: Tail,
}

/// The binary form's empty `projected_l2` position, which reads no bytes.
#[derive(Default, Deserialize)]
struct NoBinarySlot;

impl<Slot, Tail> StoredParams<Slot, Tail> {
    fn into_params(
        self,
        successor_block_len: Option<usize>,
        projected_l2: Option<ProjectedL2Params>,
    ) -> CommittedGroupParams {
        CommittedGroupParams {
            groups: self.groups,
            open_matrix: self.open_matrix,
            payload_mode: self.payload_mode,
            ring_relation_mode: self.ring_relation_mode,
            source_encoding: self.source_encoding,
            witness_chunk: self.witness_chunk,
            successor_block_len,
            witness_chunk_ends: self.witness_chunk_ends,
            projected_l2,
            eval_blinding_cols: 0,
        }
    }
}

impl<'de> Deserialize<'de> for CommittedGroupParams {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        if deserializer.is_human_readable() {
            let mut stored = StoredParams::<Option<usize>, Option<ProjectedL2Params>>::deserialize(
                deserializer,
            )?;
            let (successor_block_len, projected_l2) =
                (stored.successor_block_len, stored.projected_l2.take());
            Ok(stored.into_params(successor_block_len, projected_l2))
        } else {
            let mut stored =
                StoredParams::<SuccessorSlot<ProjectedL2Params>, NoBinarySlot>::deserialize(
                    deserializer,
                )?;
            let (successor_block_len, projected_l2) =
                std::mem::take(&mut stored.successor_block_len).split();
            Ok(stored.into_params(successor_block_len, projected_l2))
        }
    }
}
