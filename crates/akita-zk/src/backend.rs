//! Akita ZK's Jolt masking backend and standalone opening entry points.

pub use akita_zk_common::backend::{
    required_zk_shared_matrix_elements, AkitaZkField, AkitaZkProof, AkitaZkSetup, ProfileSetup,
    StandaloneZkOpeningProof,
};
pub use akita_zk_common::ResidualCommitment;
#[cfg(feature = "prover")]
pub use akita_zk_prover::{
    prepare_prover, residual_commitment_from_opening, AkitaZkProveTimingsNs, ResidualWitness,
    StandaloneZkOpeningTimingsNs,
};
pub use akita_zk_verifier::{
    measure_verification, verify_standalone_zk_opening, AkitaZkVerifierBackend,
    AkitaZkVerifyTimingsNs,
};

use crate::{AkitaZkPadCommitment, CompletionPcsVerifier};
use core::marker::PhantomData;
use jolt_transcript::{ChallengeBytes, CheckedTranscript, FieldTranscript, Transcript};
use jolt_zk::masking::{
    CommittedPadsView, FinishedMaskedSession, MaskedSession, PadLayout, ResidualRelation, ZkError,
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
    /// Absorb a standalone commitment before processing the masked tape.
    pub fn receive_pad_commitment<T: Transcript>(
        setup: &ProfileSetup<F, E, Pcs, D, D1, D2, N, S>,
        layout: &PadLayout,
        commitment: AkitaZkPadCommitment<F>,
        transcript: &mut T,
    ) -> Result<CommittedPadsView<AkitaZkPadCommitment<F>>, ZkError> {
        akita_zk_verifier::receive_pad_commitment(setup.pad_setup(), layout, commitment, transcript)
    }

    /// Finish both cursors and check the residual relation.
    pub fn verify<T: FieldTranscript<E> + FieldTranscript<ChallengeBytes<24>> + CheckedTranscript>(
        setup: &ProfileSetup<F, E, Pcs, D, D1, D2, N, S>,
        relation: &ResidualRelation<E>,
        session: MaskedSession<'_, E, AkitaZkPadCommitment<F>>,
        residual: &Option<ResidualCommitment<F, E>>,
        proof: &AkitaZkProof<F, Pcs::Commitment, Pcs::OpeningProof, E>,
        transcript: &mut T,
    ) -> Result<(), ZkError>
    where
        E: akita_types::FpExtEncoding<F>,
    {
        akita_zk_verifier::backend::VerifierBackend::verify(
            setup, relation, session, residual, proof, transcript,
        )
    }

    /// Verify a residual proof after the caller has finished both cursors.
    pub fn verify_residual<
        T: FieldTranscript<E> + FieldTranscript<ChallengeBytes<24>> + CheckedTranscript,
    >(
        setup: &ProfileSetup<F, E, Pcs, D, D1, D2, N, S>,
        relation: &ResidualRelation<E>,
        session: &FinishedMaskedSession<AkitaZkPadCommitment<F>>,
        residual: &Option<ResidualCommitment<F, E>>,
        proof: &AkitaZkProof<F, Pcs::Commitment, Pcs::OpeningProof, E>,
        transcript: &mut T,
    ) -> Result<(), ZkError>
    where
        E: akita_types::FpExtEncoding<F>,
    {
        akita_zk_verifier::backend::VerifierBackend::verify_residual(
            setup, relation, session, residual, proof, transcript,
        )
    }
}
#[cfg(feature = "prover")]
mod prover;
#[cfg(feature = "prover")]
pub use prover::prove_standalone_zk_opening;
