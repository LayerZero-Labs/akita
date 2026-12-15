//! Verifier operations for Akita ZK completion.

use crate::sumcheck::{verify_fused_sumcheck, verify_product_sumcheck};
use akita_algebra::{CanonicalEncoding, Field};
use akita_challenges::SparseChallenge;
use akita_config::CommitmentConfig;
use akita_error::AkitaError;
use akita_params::{BasisMode, CommittedGroupBatchProfile};
use akita_projection::ProjectionResponse;
use akita_serialization::{AkitaDeserialize, AkitaSerialize, Valid};
use akita_types::{
    CommittedGroup, FpExtEncoding, GroupBatchStatement, OpeningClaims, PolynomialGroupClaims,
};
use akita_verifier::{AkitaVerifier, SetupPolicy};
use akita_zk_common::completion::adjoint::*;
use akita_zk_common::completion::weights::*;
use akita_zk_common::completion::*;
use akita_zk_common::pad_commit::{MatrixWeight, PadCommitmentSetup, TwoLevelBinaryCompression};
use akita_zk_common::sigma::*;
use akita_zk_common::sumcheck::*;
use alloc::{sync::Arc, vec, vec::Vec};
use jolt_field::{ExtField, PseudoMersenne, Ring};
use jolt_transcript::{CheckedTranscript, FieldTranscript, Transcript};
use spongefish::Encoding;
mod pcs;
pub use pcs::AkitaCompletionVerifier;
mod matrix_scan;
mod verifier;
#[doc(hidden)]
pub use matrix_scan::eval_tail_matrix_terms;
#[doc(hidden)]
pub use verifier::{eval_verifier_linear_weights, eval_verifier_linear_weights_dense};
pub use verifier::{verify_completion, verify_completion_transport};
