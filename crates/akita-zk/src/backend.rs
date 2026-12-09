//! Akita ZK's Jolt masking backend and standalone opening entry points.

pub use akita_zk_common::backend::{
    required_zk_shared_matrix_elements, AkitaZkField, AkitaZkProof, AkitaZkResidualCommitment,
    AkitaZkSetup, StandaloneZkOpeningProof,
};
#[cfg(feature = "prover")]
pub use akita_zk_prover::{
    prepare_prover, AkitaZkProveTimingsNs, AkitaZkResidualWitness, StandaloneZkOpeningTimingsNs,
};
pub use akita_zk_verifier::{
    measure_verification, verify_standalone_zk_opening, AkitaZkVerifierBackend,
    AkitaZkVerifyTimingsNs,
};

use crate::{AkitaZkPadCommitment, CompletionPcsVerifier};
use core::marker::PhantomData;
use jolt_transcript::{CheckedTranscript, FieldTranscript, Transcript};
use jolt_zk::masking::{
    CommittedPadsView, FinishedMaskedSession, PadLayout, ResidualRelation, ZkBackend, ZkError,
};

/// Jolt masking backend for Akita's zero-knowledge polynomial commitments.
pub struct AkitaZkBackend<Pcs>(PhantomData<fn() -> Pcs>);

impl<Pcs: CompletionPcsVerifier<AkitaZkField>> AkitaZkBackend<Pcs> {
    /// Verify a proof against committed pads and a lowered residual relation.
    pub fn verify_residual_inner<T: FieldTranscript<AkitaZkField> + CheckedTranscript>(
        setup: &AkitaZkSetup<AkitaZkField, Pcs>,
        relation: &ResidualRelation<AkitaZkField>,
        pad_layout: &PadLayout,
        pad_commitment: &AkitaZkPadCommitment<AkitaZkField>,
        residual: &AkitaZkResidualCommitment<AkitaZkField>,
        proof: &AkitaZkProof<AkitaZkField, Pcs::Commitment, Pcs::OpeningProof>,
        transcript: &mut T,
    ) -> Result<(), ZkError> {
        AkitaZkVerifierBackend::verify_residual_inner(
            setup,
            relation,
            pad_layout,
            pad_commitment,
            residual,
            proof,
            transcript,
        )
    }
}
impl<Pcs> ZkBackend<AkitaZkField> for AkitaZkBackend<Pcs>
where
    Pcs: CompletionPcsVerifier<AkitaZkField>,
{
    type Setup = AkitaZkSetup<AkitaZkField, Pcs>;
    type PadCommitment = AkitaZkPadCommitment<AkitaZkField>;
    type ResidualCommitment = AkitaZkResidualCommitment<AkitaZkField>;
    type Proof = AkitaZkProof<AkitaZkField, Pcs::Commitment, Pcs::OpeningProof>;

    fn receive_pad_commitment<T: Transcript>(
        setup: &Self::Setup,
        layout: &PadLayout,
        commitment: Self::PadCommitment,
        transcript: &mut T,
    ) -> Result<CommittedPadsView<Self::PadCommitment>, ZkError> {
        AkitaZkVerifierBackend::<Pcs>::receive_pad_commitment(setup, layout, commitment, transcript)
    }

    fn verify_residual<T: FieldTranscript<AkitaZkField> + CheckedTranscript>(
        setup: &Self::Setup,
        relation: &ResidualRelation<AkitaZkField>,
        session: &FinishedMaskedSession<Self::PadCommitment>,
        residual: &Self::ResidualCommitment,
        proof: &Self::Proof,
        transcript: &mut T,
    ) -> Result<(), ZkError> {
        AkitaZkVerifierBackend::<Pcs>::verify_residual(
            setup, relation, session, residual, proof, transcript,
        )
    }
}
#[cfg(feature = "prover")]
mod prover;
#[cfg(feature = "prover")]
pub use prover::prove_standalone_zk_opening;
