//! Verifier backend for the Whiteout residual proof and standalone Akita ZK.

use crate::{receive_pad_commitment, verify_completion, verify_sigma_transcript};
use akita_algebra::Field;
use akita_verifier::ResidualClaim;
use akita_zk_common::{AkitaZkPadCommitment, CompletionPcsVerifier, ResidualAnchorCommitment};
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
};

/// Convert the checked claim at the masked cut into the tail statement.
pub fn residual_commitment_from_claim<F: Field, E: Field>(
    claim: &ResidualClaim<E, F>,
) -> AkitaZkResidualCommitment<F, E> {
    AkitaZkResidualCommitment::with_anchor(ResidualAnchorCommitment {
        cm_u_a: claim.commitment().to_vec(),
        eval_point_htl: claim.point().as_slice().to_vec(),
    })
}

/// Zero-sized Whiteout Option A ZK backend implementing [`ZkBackend`] over [`AkitaZkField`], parameterized by the
/// clear completion PCS `Pcs`.
///
/// Compile-time enforcement that `AkitaZkVerifierBackend::verify` and
/// `AkitaZkVerifierBackend::verify_residual` reject [`jolt_transcript::ShapeTranscript`]:
///
/// ```compile_fail,E0277
/// use akita_zk_verifier::AkitaZkVerifierBackend;
/// use akita_zk_common::{AkitaZkProof, AkitaZkResidualCommitment, AkitaZkSetup};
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
///     residual: &AkitaZkResidualCommitment<F>,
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
        residual: &AkitaZkResidualCommitment<F, E>,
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
        let has_anchor = setup.anchor_setup().is_some();
        if residual.anchor.is_some() != has_anchor {
            return Err(ZkError::InvalidRelation {
                reason: "residual commitment anchor presence disagrees with setup",
            });
        }
        if let Some(anchor_cm) = &residual.anchor {
            if anchor_cm.cm_u_a.len() != D2 {
                return Err(ZkError::InvalidRelation {
                    reason: "compressed residual anchor commitment length mismatch",
                });
            }
        }

        absorb_sigma_statement(
            transcript,
            &setup.pad_setup().seed(),
            setup.sigma_params().alpha,
            &pad_commitment.payload,
            residual.anchor.as_ref(),
        );
        let sigma_timer = telemetry::VerifyTimer::start(|t| &mut t.sigma_verify);
        let v_sigma = verify_sigma_transcript(
            relation,
            setup.pad_setup(),
            has_anchor,
            &proof.sigma,
            transcript,
        )?;
        drop(sigma_timer);

        verify_completion(
            &v_sigma.quadratic,
            &v_sigma.challenge,
            &proof.sigma.cm_t_d,
            setup.pad_setup(),
            &pad_commitment.payload,
            setup.anchor_setup(),
            residual.anchor.as_ref(),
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
    type ResidualCommitment = AkitaZkResidualCommitment<F, E>;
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
            residual,
            proof,
            transcript,
        )
    }
}
