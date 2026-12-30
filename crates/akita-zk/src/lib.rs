//! Akita's statistical zero-knowledge polynomial commitments based on Whiteout.
//!
//! [`prove_standalone_zk_opening`] proves one polynomial opening and
//! [`verify_standalone_zk_opening`] checks it. Inside a Jolt masking session,
//! the prover calls [`commit_pads`] and [`prove`], and the verifier calls
//! [`receive_pad_commitment`] and [`AkitaZkVerifierBackend::verify`].
//!
//! Both proofs end with a clear two-group opening through a
//! [`CompletionPcsProver`] and its [`CompletionPcsVerifier`].
//! [`AkitaCompletionProver`] and [`AkitaCompletionVerifier`] implement them
//! with clear Akita over one of the `Completion*` presets.

#[cfg(feature = "prover")]
mod prover;
#[cfg(feature = "prover")]
pub use prover::prove_standalone_zk_opening;

pub use akita_zk_common::{
    completion_fp64_z_width, completion_z_width, required_zk_shared_matrix_elements,
    AkitaCompletionCommitment, AkitaCompletionProof, AkitaZkPadCommitment, AkitaZkProfile,
    AkitaZkProof, AkitaZkSetup, CompletionAux2, CompletionFp64Aux2, CompletionFp64Z18,
    CompletionFp64Z19, CompletionFp64Z20, CompletionFp64Z26, CompletionPcsVerifier, CompletionZ19,
    CompletionZ20, CompletionZ24, CompletionZ25, CompletionZ26, CompletionZ27, CompletionZ28,
    CompletionZ29, CompletionZ30, CompletionZ31, CompletionZWidth, PadCommitmentParams,
    PadCommitmentSetup, ProfileSetup, Q128Profile, Q64Ext2Profile, ResidualCommitment,
    ResidualCommitmentSetup, StandaloneZkOpeningProof,
};
#[cfg(feature = "prover")]
pub use akita_zk_prover::{
    commit_pads, prove, residual_commitment_from_opening, AkitaCompletionHint,
    AkitaCompletionProver, CommittedPadOutput, CompletionPcsProver, PadOpening, ResidualWitness,
    SharedCompletionCoordinates,
};
pub use akita_zk_verifier::{
    receive_pad_commitment, residual_commitment_from_claim, verify_standalone_zk_opening,
    AkitaCompletionVerifier, AkitaZkVerifierBackend,
};
