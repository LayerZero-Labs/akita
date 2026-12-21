//! Backend-neutral protocol sequencing, transcript handling, and proof assembly.
//!
//! Arithmetic implementations own their source storage and mutable proof state.
//! This crate exchanges opaque handles and scheduled public messages with them.
//!
//! Protocol sequencing reports clear-prover failures as `AkitaError`, while
//! one-shot fold-response paths use `FoldResponseError` so `AkitaError` stays
//! free of prover-only variants. Outside tests the crate has no explicit panic,
//! and the lints below keep it that way.

#![cfg_attr(
    not(test),
    deny(
        clippy::expect_used,
        clippy::unwrap_used,
        clippy::panic,
        clippy::unreachable,
        clippy::todo,
        clippy::unimplemented
    )
)]

pub mod backend;
mod error;

pub use error::FoldResponseError;
pub use execution::{BackendId, BackendRegistry, FixedFoldRoute, FoldExecutionPolicy};

pub use protocol::execution;
mod opening;
pub mod protocol;
mod setup;

pub use akita_types::SecretFieldVec;
pub use backend::{
    AcceptedFoldHandle, CommitmentHandleMetadata, CommitmentMaterialMetadata,
    CommitmentRelationMaterial, NextWitnessBindingMessage, OpaqueEorKernel, OpaqueOpeningKernel,
    OpaqueProverConsumer, OpaqueRecursiveWitnessBuildKernel, OpaqueRelationWitnessKernel,
    OpaqueResourceReleaseKernel, OpaqueStage1Kernel, OpaqueStage2Kernel, OpaqueStage3Kernel,
    OpaqueTerminalFoldKernel, OpaqueWitnessCommitKernel, OpaqueWitnessOpeningKernel, OpeningSource,
    OperationCtx, PreparedGroupOpening, PreparedRelationHandle, ProofAdmission, ProofContext,
    ProofScope, ProofScopeConsumer, ProofScopeId, ProverBackend, ProverHandleFamily,
    RecursiveWitnessBuildStart, RecursiveWitnessFoldInput, RecursiveWitnessHandle,
    RecursiveWitnessManifest, RelationWitnessMetadata, ResidualExportKernel, ResidualWitness,
    SourceMetadata, TerminalCommitmentMaterialKernel, TerminalTFieldsMessage,
    WitnessCommitmentOutput,
};
pub use opening::{ProverOpeningData, SelectedProverOpeningData};
pub use protocol::{
    batched_prove, batched_prove_embedded, prove_masked_prefix, ProveLevelOutput, ResidualOpening,
    RingRelationInstance, RingRelationProver, RingSwitchOutput, SuffixProverState,
};
pub use setup::{PreparedSetupPrefix, SetupPrefixProverRegistry};

mod setup_batch;
pub mod sumcheck;
pub use setup_batch::prove_setup_batch;
