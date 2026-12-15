//! Verifier operations for Akita ZK sigma.

use akita_algebra::{CanonicalEncoding, Field};
use akita_challenges::{
    sample_indexed_challenges_from_seed, OperatorNormRejection, SparseChallenge,
    D64_SELECTIVE_L2_CHALLENGE_CONFIG,
};
use akita_zk_common::pad_commit::{PadCommitmentSetup, CHALLENGE_RING_DIM};
use akita_zk_common::sigma::*;
use alloc::boxed::Box;
use jolt_transcript::{CheckedTranscript, FieldTranscript};
use jolt_zk::masking::{ResidualRelation, ZkError};
use spongefish::Encoding;
mod verifier;
pub use verifier::{
    verify_sigma_transcript, verify_sigma_transport_transcript, SigmaVerifierState,
    TransportSigmaVerifierState,
};
