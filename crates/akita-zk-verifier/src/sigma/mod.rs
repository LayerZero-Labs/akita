//! Verifier operations for Akita ZK sigma.

use akita_algebra::{CanonicalEncoding, Field};
use akita_zk_common::pad_commit::PadCommitmentSetup;
use akita_zk_common::sigma::*;
use akita_zk_common::{absorb_sigma_statement, ResidualCommitment};
use jolt_transcript::ChallengeBytes;
use jolt_transcript::{CheckedTranscript, FieldTranscript};
use jolt_zk::masking::{ResidualRelation, ZkError};
use spongefish::Encoding;
mod verifier;
pub use verifier::{verify_sigma_transcript, SigmaVerifierState};
