//! Akita ZK's Jolt masking backend and standalone opening entry points.

pub use akita_zk_common::backend::{
    required_zk_shared_matrix_elements, AkitaZkField, AkitaZkProof, AkitaZkSetup,
    AkitaZkTransportProof, ProfileSetup, StandaloneZkOpeningProof,
    StandaloneZkTransportOpeningProof,
};
pub use akita_zk_common::ResidualCommitment;
#[cfg(feature = "prover")]
pub use akita_zk_prover::{
    prepare_prover, prove_transport_with_timings, prove_with_timings,
    residual_commitment_from_opening, AkitaZkProveTimingsNs, ResidualWitness,
    StandaloneZkOpeningTimingsNs,
};
pub use akita_zk_verifier::{
    measure_verification, verify_standalone_zk_opening, verify_standalone_zk_transport_opening,
    AkitaZkVerifierBackend, AkitaZkVerifyTimingsNs,
};

use crate::{AkitaZkPadCommitment, CompletionPcsVerifier};
use core::marker::PhantomData;
use jolt_transcript::{CheckedTranscript, FieldTranscript, Transcript};
use jolt_zk::masking::{
    CommittedPadsView, FinishedMaskedSession, PadLayout, ResidualRelation, ZkBackend, ZkError,
};

/// Jolt masking backend for Akita's zero-knowledge polynomial commitments.
pub type AkitaZkBackend<P, Pcs> = AkitaZkBackendImpl<AkitaZkSetup<P, Pcs>>;
pub struct AkitaZkBackendImpl<S>(PhantomData<fn() -> S>);

impl<
        F,
        E,
        Pcs,
        const D: usize,
        const D1: usize,
        const D2: usize,
        const N: usize,
        const S: usize,
    > AkitaZkBackendImpl<ProfileSetup<F, E, Pcs, D, D1, D2, N, S>>
where
    F: jolt_field::Field + jolt_field::CanonicalEncoding + spongefish::Encoding,
    E: jolt_field::ExtField<F>
        + akita_zk_common::pad_commit::MatrixWeight<F>
        + spongefish::Encoding
        + 'static,
    Pcs: CompletionPcsVerifier<F, E>,
{
    /// Verify a proof against committed pads and a lowered residual relation.
    pub fn verify_residual_inner<T: FieldTranscript<E> + CheckedTranscript>(
        setup: &ProfileSetup<F, E, Pcs, D, D1, D2, N, S>,
        relation: &ResidualRelation<E>,
        pad_layout: &PadLayout,
        pad_commitment: &AkitaZkPadCommitment<F>,
        residual: Option<&ResidualCommitment<F, E>>,
        proof: &AkitaZkProof<F, Pcs::Commitment, Pcs::OpeningProof, E>,
        transcript: &mut T,
    ) -> Result<(), ZkError> {
        akita_zk_verifier::backend::VerifierBackend::verify_residual_inner(
            setup,
            relation,
            pad_layout,
            pad_commitment,
            residual,
            proof,
            transcript,
        )
    }

    /// Verify a candidate C1 (`SigmaSamplerMode::TransportMod5`) residual proof.
    pub fn verify_transport_residual_inner<T: FieldTranscript<E> + CheckedTranscript>(
        setup: &ProfileSetup<F, E, Pcs, D, D1, D2, N, S>,
        relation: &ResidualRelation<E>,
        pad_layout: &PadLayout,
        pad_commitment: &AkitaZkPadCommitment<F>,
        residual: Option<&ResidualCommitment<F, E>>,
        proof: &AkitaZkTransportProof<F, Pcs::Commitment, Pcs::OpeningProof, E>,
        transcript: &mut T,
    ) -> Result<(), ZkError> {
        akita_zk_verifier::backend::VerifierBackend::verify_transport_residual_inner(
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
impl<
        F,
        E,
        Pcs,
        const D: usize,
        const D1: usize,
        const D2: usize,
        const N: usize,
        const S: usize,
    > ZkBackend<E> for AkitaZkBackendImpl<ProfileSetup<F, E, Pcs, D, D1, D2, N, S>>
where
    F: jolt_field::Field + jolt_field::CanonicalEncoding + spongefish::Encoding,
    E: jolt_field::ExtField<F>
        + akita_zk_common::pad_commit::MatrixWeight<F>
        + spongefish::Encoding
        + 'static,
    Pcs: CompletionPcsVerifier<F, E>,
{
    type Setup = ProfileSetup<F, E, Pcs, D, D1, D2, N, S>;
    type PadCommitment = AkitaZkPadCommitment<F>;
    type ResidualCommitment = Option<ResidualCommitment<F, E>>;
    type Proof = AkitaZkProof<F, Pcs::Commitment, Pcs::OpeningProof, E>;

    fn receive_pad_commitment<T: Transcript>(
        setup: &Self::Setup,
        layout: &PadLayout,
        commitment: Self::PadCommitment,
        transcript: &mut T,
    ) -> Result<CommittedPadsView<Self::PadCommitment>, ZkError> {
        akita_zk_verifier::backend::VerifierBackend::<ProfileSetup<F,E,Pcs,D,D1,D2,N, S>>::receive_pad_commitment(setup, layout, commitment, transcript)
    }

    fn verify_residual<T: FieldTranscript<E> + CheckedTranscript>(
        setup: &Self::Setup,
        relation: &ResidualRelation<E>,
        session: &FinishedMaskedSession<Self::PadCommitment>,
        residual: &Self::ResidualCommitment,
        proof: &Self::Proof,
        transcript: &mut T,
    ) -> Result<(), ZkError> {
        akita_zk_verifier::backend::VerifierBackend::<ProfileSetup<F,E,Pcs,D,D1,D2,N, S>>::verify_residual(
            setup, relation, session, residual, proof, transcript,
        )
    }
}
#[cfg(feature = "prover")]
mod prover;
#[cfg(feature = "prover")]
pub use prover::{prove_standalone_zk_opening, prove_standalone_zk_transport_opening};
