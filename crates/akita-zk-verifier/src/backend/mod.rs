//! Verifier backend for the Whiteout residual proof and standalone Akita ZK.

use crate::{
    receive_pad_commitment, verify_completion, verify_completion_transport,
    verify_sigma_transcript, verify_sigma_transport_transcript,
};
use akita_algebra::Field;
use akita_verifier::ResidualClaim;
use akita_zk_common::{AkitaZkPadCommitment, CompletionPcsVerifier, ResidualCommitment};
use core::marker::PhantomData;
use jolt_transcript::CheckedTranscript;
use jolt_zk::masking::{CommittedPadsView, FinishedMaskedSession, ZkBackend};

use akita_zk_common::backend::*;
use alloc::boxed::Box;
use jolt_transcript::{FieldTranscript, Transcript};
use jolt_zk::masking::{PadLayout, ResidualRelation, ZkError};

pub(crate) mod telemetry;
pub use telemetry::{measure_verification, AkitaZkVerifyTimingsNs};
mod standalone;
pub use standalone::{
    lower_proved_standalone_prefix, replay_standalone_prefix, verify_standalone_zk_opening,
    verify_standalone_zk_transport_opening,
};

/// Convert the checked claim at the masked cut into the tail statement.
pub fn residual_commitment_from_claim<F: Field, E: Field>(
    claim: &ResidualClaim<E, F>,
) -> ResidualCommitment<F, E> {
    ResidualCommitment {
        cm_u_res: claim.commitment().to_vec(),
        eval_point_htl: claim.point().as_slice().to_vec(),
    }
}

/// Verifies the Sigma-protocol and completion proof using the profile
/// field and the clear completion PCS `Pcs`.
///
/// Compile-time enforcement that `AkitaZkVerifierBackend::verify` and
/// `AkitaZkVerifierBackend::verify_residual` reject [`jolt_transcript::ShapeTranscript`]:
///
/// ```compile_fail,E0277
/// use akita_zk_verifier::AkitaZkVerifierBackend;
/// use akita_zk_common::{AkitaZkProof, ResidualCommitment, AkitaZkSetup};
/// use akita_zk_common::{AkitaCompletionCommitment, AkitaCompletionProof, CompletionAux2};
/// use akita_zk_verifier::AkitaCompletionVerifier;
/// use jolt_field::Prime128Offset6A23801F as F;
/// use jolt_transcript::{Keccak, ShapeTranscript};
/// use jolt_zk::masking::{MaskedSession, ResidualRelation, ZkBackend};
///
/// type B = AkitaZkVerifierBackend<akita_zk_common::Q128Profile,AkitaCompletionVerifier<CompletionAux2>>;
///
/// fn reject_shape(
///     setup: &AkitaZkSetup<akita_zk_common::Q128Profile, AkitaCompletionVerifier<CompletionAux2>>,
///     relation: &ResidualRelation<F>,
///     session: MaskedSession<'_, F, <B as ZkBackend<F>>::PadCommitment>,
///     residual: &Option<ResidualCommitment<F>>,
///     proof: &AkitaZkProof<F, AkitaCompletionCommitment, AkitaCompletionProof>,
///     tr: &mut ShapeTranscript<Keccak>,
/// ) {
///     let _ = B::verify(setup, relation, session, residual, proof, tr);
/// }
/// ```
pub type AkitaZkVerifierBackend<P, Pcs> = VerifierBackend<AkitaZkSetup<P, Pcs>>;
pub struct VerifierBackend<S>(PhantomData<fn() -> S>);

impl<
        F,
        E,
        Pcs,
        const D: usize,
        const D1: usize,
        const D2: usize,
        const N: usize,
        const S: usize,
    > VerifierBackend<ProfileSetup<F, E, Pcs, D, D1, D2, N, S>>
where
    F: jolt_field::Field + jolt_field::CanonicalEncoding + spongefish::Encoding,
    E: jolt_field::ExtField<F>
        + akita_zk_common::pad_commit::MatrixWeight<F>
        + spongefish::Encoding
        + 'static,
    Pcs: CompletionPcsVerifier<F, E>,
{
    /// Core verification entry point used by [`ZkBackend::verify_residual`].
    pub fn verify_residual_inner<T>(
        setup: &ProfileSetup<F, E, Pcs, D, D1, D2, N, S>,
        relation: &ResidualRelation<E>,
        pad_layout: &PadLayout,
        pad_commitment: &AkitaZkPadCommitment<F>,
        residual_commitment: Option<&ResidualCommitment<F, E>>,
        proof: &AkitaZkProof<F, Pcs::Commitment, Pcs::OpeningProof, E>,
        transcript: &mut T,
    ) -> Result<(), ZkError>
    where
        T: FieldTranscript<E> + CheckedTranscript,
    {
        if relation.layout != *pad_layout {
            return Err(ZkError::InvalidLayout {
                reason: "relation pad layout differs from committed pad layout",
            });
        }
        if pad_commitment.payload.len() != D2 {
            return Err(ZkError::InvalidLayout {
                reason: "compressed pad commitment length mismatch",
            });
        }
        let has_residual = setup.residual_setup().is_some();
        if residual_commitment.is_some() != has_residual {
            return Err(ZkError::InvalidRelation {
                reason: "residual commitment presence disagrees with setup",
            });
        }
        if let Some(residual_cm) = residual_commitment {
            if residual_cm.cm_u_res.len() != D2 {
                return Err(ZkError::InvalidRelation {
                    reason: "compressed residual commitment length mismatch",
                });
            }
        }

        absorb_sigma_statement(
            transcript,
            &setup.pad_setup().seed(),
            setup.sigma_params().alpha,
            &pad_commitment.payload,
            residual_commitment,
        );
        let sigma_timer = telemetry::VerifyTimer::start(|t| &mut t.sigma_verify);
        let v_sigma = verify_sigma_transcript(
            relation,
            setup.pad_setup(),
            has_residual,
            &proof.sigma,
            transcript,
        )?;
        drop(sigma_timer);

        verify_completion(
            &v_sigma.quadratic,
            &v_sigma.challenge,
            &proof.sigma.cm_t_fm,
            setup.pad_setup(),
            &pad_commitment.payload,
            setup.residual_setup(),
            residual_commitment,
            setup.first_msg_setup(),
            setup.layout(),
            setup.sigma_params(),
            setup.completion_pcs(),
            &proof.completion,
            transcript,
        )
        .map_err(|e| ZkError::Whiteout(Box::new(e)))
    }

    /// Verification entry point for candidate C1 (`SigmaSamplerMode::TransportMod5`).
    pub fn verify_transport_residual_inner<T>(
        setup: &ProfileSetup<F, E, Pcs, D, D1, D2, N, S>,
        relation: &ResidualRelation<E>,
        pad_layout: &PadLayout,
        pad_commitment: &AkitaZkPadCommitment<F>,
        residual_commitment: Option<&ResidualCommitment<F, E>>,
        proof: &AkitaZkTransportProof<F, Pcs::Commitment, Pcs::OpeningProof, E>,
        transcript: &mut T,
    ) -> Result<(), ZkError>
    where
        T: FieldTranscript<E> + CheckedTranscript,
    {
        if relation.layout != *pad_layout {
            return Err(ZkError::InvalidLayout {
                reason: "relation pad layout differs from committed pad layout",
            });
        }
        if pad_commitment.payload.len() != D2 {
            return Err(ZkError::InvalidLayout {
                reason: "compressed pad commitment length mismatch",
            });
        }
        let transport = setup
            .sigma_params()
            .transport_params()
            .ok_or(ZkError::InvalidLayout {
                reason: "setup is not configured for TransportMod5",
            })?;
        let has_residual = setup.residual_setup().is_some();
        if residual_commitment.is_some() != has_residual {
            return Err(ZkError::InvalidRelation {
                reason: "residual commitment presence disagrees with setup",
            });
        }
        if let Some(residual_cm) = residual_commitment {
            if residual_cm.cm_u_res.len() != D2 {
                return Err(ZkError::InvalidRelation {
                    reason: "compressed residual commitment length mismatch",
                });
            }
        }

        absorb_transport_sigma_statement(
            transcript,
            &setup.pad_setup().seed(),
            transport,
            &pad_commitment.payload,
            residual_commitment,
        );
        let sigma_timer = telemetry::VerifyTimer::start(|t| &mut t.sigma_verify);
        let v_sigma = verify_sigma_transport_transcript(
            relation,
            setup.pad_setup(),
            has_residual,
            &proof.sigma,
            transcript,
        )?;
        drop(sigma_timer);

        verify_completion_transport(
            &v_sigma.quadratic,
            &v_sigma.z_u,
            &proof.sigma.cm_t_fm,
            setup.pad_setup(),
            &pad_commitment.payload,
            setup.residual_setup(),
            residual_commitment,
            setup.first_msg_setup(),
            setup.layout(),
            setup.sigma_params(),
            setup.completion_pcs(),
            &proof.completion,
            transcript,
        )
        .map_err(|e| ZkError::Whiteout(Box::new(e)))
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
    > ZkBackend<E> for VerifierBackend<ProfileSetup<F, E, Pcs, D, D1, D2, N, S>>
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
        receive_pad_commitment(setup.pad_setup(), layout, commitment, transcript)
    }

    fn verify_residual<T: FieldTranscript<E> + CheckedTranscript>(
        setup: &Self::Setup,
        relation: &ResidualRelation<E>,
        session: &FinishedMaskedSession<Self::PadCommitment>,
        residual: &Self::ResidualCommitment,
        proof: &Self::Proof,
        transcript: &mut T,
    ) -> Result<(), ZkError> {
        Self::verify_residual_inner(
            setup,
            relation,
            session.pads().layout(),
            session.pads().commitment(),
            residual.as_ref(),
            proof,
            transcript,
        )
    }
}
