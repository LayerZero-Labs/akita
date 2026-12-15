//! Prover operations for Akita ZK completion.

use crate::sigma::{SigmaProverOutput, TransportSigmaProverOutput};
use crate::sumcheck::prove_product_sumcheck;
use akita_algebra::{CanonicalEncoding, Field};
use akita_challenges::SparseChallenge;
use akita_config::CommitmentConfig;
use akita_error::AkitaError;
use akita_params::BasisMode;
use akita_projection::ProjectionResponse;
use akita_serialization::{AkitaDeserialize, AkitaSerialize, Valid};
use akita_types::{CommittedGroup, FpExtEncoding, OpeningClaims, PolynomialGroupClaims};
use akita_zk_common::completion::adjoint::*;
use akita_zk_common::completion::weights::*;
use akita_zk_common::completion::*;
use akita_zk_common::pad_commit::{
    PadCommitmentSetup, TwoLevelBinaryCompression, CHALLENGE_RING_DIM,
};
use akita_zk_common::sigma::*;
use akita_zk_common::sumcheck::*;
use alloc::{format, vec, vec::Vec};
use core::fmt::Debug;
use jolt_field::{ExtField, PseudoMersenne, Ring};
use jolt_transcript::ProverTranscript;
use jolt_transcript::{FieldTranscript, Transcript};
use spongefish::Encoding;
mod prover;
pub use prover::{
    build_prover_linear_weights, build_prover_linear_weights_dense, prove_completion,
    prove_completion_transport, CompletionTimingsNs,
};
mod pcs;
pub use pcs::{
    AkitaCompletionHint, AkitaCompletionProver, CompletionPcsProver, SharedCompletionCoordinates,
};
