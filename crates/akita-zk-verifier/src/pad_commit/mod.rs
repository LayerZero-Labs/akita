//! Verifier operations for Akita ZK pad commit.

use akita_algebra::{CanonicalEncoding, Field};
use akita_zk_common::pad_commit::*;
use jolt_transcript::Transcript as JoltTranscript;
use jolt_transcript::VerifierTranscript;
use jolt_zk::masking::{CommittedPadsView, PadLayout, PadPayload, ZkError};
use spongefish::Encoding;
mod opening;
pub use opening::*;
