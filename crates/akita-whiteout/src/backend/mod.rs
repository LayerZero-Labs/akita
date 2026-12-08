//! [`jolt_zk::masking::ZkBackend`] / [`jolt_zk::masking::ZkBackendProver`]
//! implementation for Whiteout Option A, plus standalone Akita ZK PCS opening
//! drivers connecting `prove_masked_prefix` / `verify_masked_prefix` with
//! [`WhiteoutBackend`].

use akita_algebra::{CanonicalEncoding, Field};
use akita_config::CommitmentConfig;
use akita_error::AkitaError;
use akita_params::BasisMode;
#[cfg(feature = "prover")]
use akita_prover::{
    prove_masked_prefix, CommitmentHandleMetadata, FoldResponseError, ProverBackend,
    ResidualExportKernel, ResidualOpening, SelectedProverOpeningData, SetupPrefixProverRegistry,
};
#[cfg(feature = "prover")]
use akita_serialization::AkitaSerialize;
#[cfg(feature = "prover")]
use akita_transcript::new_prover_channel;
use akita_transcript::{new_verifier_channel, ProtocolSiteId};
#[cfg(feature = "prover")]
use akita_types::AkitaSetupDescriptor;
use akita_types::{GroupBatchStatement, MaskedOpeningClaims};
use akita_verifier::{AkitaVerifier, ResidualClaim};
use core::marker::PhantomData;
use jolt_field::Prime128Offset6A23801F;
#[cfg(feature = "prover")]
use jolt_field::{
    AdditiveGroup, ExtField, Fold, MulBaseUnreduced, PseudoMersenne, Ring, Unreduced,
};
#[cfg(feature = "prover")]
use jolt_transcript::ProverTranscript;
use jolt_transcript::{CheckedTranscript, FieldTranscript, Transcript};
use jolt_zk::masking::{
    AffineRow, CommittedPadsView, FinishedMaskedSession, PadIndex, PadLayout, ResidualRelation,
    ResidualRows, ZkBackend, ZkError,
};
#[cfg(feature = "prover")]
use jolt_zk::masking::{CommittedPads, CommittedPadsWith, ZkBackendProver};
#[cfg(feature = "prover")]
use rand_core::{CryptoRng, RngCore};
use serde::{Deserialize, Serialize};

#[cfg(feature = "prover")]
use crate::completion::{prove_completion, CompletionPcsProver, CompletionTimingsNs};
use crate::completion::{verify_completion, CompletionPcsVerifier, CompletionProof};
#[cfg(feature = "prover")]
use crate::error::WhiteoutProverError;
#[cfg(feature = "prover")]
use crate::pad_commit::{commit_pads, PadOpening};
use crate::pad_commit::{
    receive_pad_commitment, PadCommitmentSetup, WhiteoutPadCommitment, COMPRESSED_PAYLOAD_LEN,
};
#[cfg(feature = "prover")]
use crate::sigma::{prove_sigma, ResidualAnchorWitness};
use crate::sigma::{
    verify_sigma_transcript, FirstMessageCommitSetup, ResidualAnchorCommitment,
    ResidualAnchorSetup, SigmaParams, SigmaProofMessage, SigmaWitnessLayout,
};

/// Production 128-bit field targeted by [`WhiteoutBackend`].
pub type WhiteoutField = Prime128Offset6A23801F;

/// Complete public setup for [`WhiteoutBackend<Pcs>`].
pub struct WhiteoutSetup<F: Field + CanonicalEncoding, Pcs> {
    pad_setup: PadCommitmentSetup<F>,
    anchor_setup: Option<ResidualAnchorSetup<F>>,
    first_msg_setup: FirstMessageCommitSetup<F>,
    layout: SigmaWitnessLayout,
    sigma_params: SigmaParams,
    completion_pcs: Pcs,
}

impl<F: Field + CanonicalEncoding, Pcs> WhiteoutSetup<F, Pcs> {
    /// Construct and validate a complete [`WhiteoutSetup`] from its components.
    ///
    /// Deterministically derives `A_D` ([`FirstMessageCommitSetup`]) and the
    /// exact Group 0 / Group 1 [`SigmaWitnessLayout`], checking that `N_z <= 2^{nu_z}`.
    pub fn new(
        pad_setup: PadCommitmentSetup<F>,
        anchor_setup: Option<ResidualAnchorSetup<F>>,
        sigma_params: SigmaParams,
        completion_pcs: Pcs,
    ) -> Result<Self, AkitaError> {
        let v_len = SigmaWitnessLayout::compute_v_len(anchor_setup.as_ref(), &pad_setup);
        let first_msg_setup = FirstMessageCommitSetup::new(sigma_params.first_msg_seed, v_len)?;
        let layout =
            SigmaWitnessLayout::compute(anchor_setup.as_ref(), &pad_setup, &first_msg_setup)?;
        let dom_z = 1usize << sigma_params.projection_plan.nu_z();
        if layout.n_z > dom_z {
            return Err(AkitaError::InvalidSetup(format!(
                "active witness length N_z={} exceeds projection domain 2^{}={dom_z}",
                layout.n_z,
                sigma_params.projection_plan.nu_z()
            )));
        }
        Ok(Self {
            pad_setup,
            anchor_setup,
            first_msg_setup,
            layout,
            sigma_params,
            completion_pcs,
        })
    }

    /// Pad commitment setup (`A_p`, `L`, 2-level binary compression).
    #[inline]
    #[must_use]
    pub fn pad_setup(&self) -> &PadCommitmentSetup<F> {
        &self.pad_setup
    }

    /// Optional Akita cut-level residual anchor setup (`A_a`, `[B_a | B'_a]`, `u_a` compression).
    #[inline]
    #[must_use]
    pub fn anchor_setup(&self) -> Option<&ResidualAnchorSetup<F>> {
        self.anchor_setup.as_ref()
    }

    /// Binding first-message commitment setup (`A_D`, 2-level binary compression).
    #[inline]
    #[must_use]
    pub fn first_msg_setup(&self) -> &FirstMessageCommitSetup<F> {
        &self.first_msg_setup
    }

    /// Deterministic Group 0 / Group 1 witness offset layout.
    #[inline]
    #[must_use]
    pub fn layout(&self) -> &SigmaWitnessLayout {
        &self.layout
    }

    /// Checked Σ-protocol and structured projection parameters.
    #[inline]
    #[must_use]
    pub fn sigma_params(&self) -> &SigmaParams {
        &self.sigma_params
    }

    /// Underlying clear completion PCS verifier/prover.
    #[inline]
    #[must_use]
    pub fn completion_pcs(&self) -> &Pcs {
        &self.completion_pcs
    }
}

/// Public residual commitment handed into [`WhiteoutBackend::prove`] / [`WhiteoutBackend::verify`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WhiteoutResidualCommitment<F> {
    /// Optional Akita cut-level anchor claim (`None` for pad-only residual relations).
    pub anchor: Option<ResidualAnchorCommitment<F>>,
}

impl<F> WhiteoutResidualCommitment<F> {
    /// Pad-only residual statement (no Akita cut-level anchor, `relation.num_witness == 0`).
    #[must_use]
    pub const fn pad_only() -> Self {
        Self { anchor: None }
    }

    /// Residual statement carrying an Akita cut-level anchor claim.
    #[must_use]
    pub fn with_anchor(anchor: ResidualAnchorCommitment<F>) -> Self {
        Self {
            anchor: Some(anchor),
        }
    }

    /// Construct directly from [`akita_verifier::ResidualClaim`].
    #[must_use]
    pub fn from_residual_claim(claim: &ResidualClaim<F, F>) -> Self
    where
        F: Field,
    {
        Self {
            anchor: Some(ResidualAnchorCommitment {
                cm_u_a: claim.commitment().to_vec(),
                eval_point_htl: claim.point().as_slice().to_vec(),
            }),
        }
    }
}

/// Prover-side residual witness handed into [`WhiteoutBackend::prove`].
#[cfg(feature = "prover")]
pub struct WhiteoutResidualWitness<F> {
    /// Optional Akita cut-level anchor witness (`None` for pad-only residual relations).
    pub anchor: Option<ResidualAnchorWitness<F>>,
}

#[cfg(feature = "prover")]
impl<F: Field + CanonicalEncoding> WhiteoutResidualWitness<F> {
    /// Pad-only residual witness (no Akita cut-level anchor).
    #[must_use]
    pub const fn pad_only() -> Self {
        Self { anchor: None }
    }

    /// Construct directly from [`akita_prover::ResidualOpening`].
    #[must_use]
    pub fn from_residual_opening(opening: ResidualOpening<F, F>) -> Self {
        Self {
            anchor: Some(ResidualAnchorWitness::from_residual_opening(opening)),
        }
    }
}

/// Complete serialized Whiteout residual proof (`\Sigma`-protocol + two-group clear completion).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WhiteoutProof<F, C, P> {
    /// $\Sigma$-protocol wire message (`rho_pow_nonce`, `cm(t_D)`, `attempt_nonce`).
    pub sigma: SigmaProofMessage<F>,
    /// Unexpanded two-group clear completion proof.
    pub completion: CompletionProof<F, C, P>,
}

/// Detailed per-stage prover timing breakdown (nanoseconds) for benchmarking.
#[cfg(feature = "prover")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WhiteoutProveTimingsNs {
    /// Total Σ-protocol time (aggregation + Gaussian/Rej1 attempt loop + quotient + `[aux]` pack).
    pub sigma_ns: u64,
    /// Number of Σ-protocol attempts executed before acceptance.
    pub sigma_attempts: usize,
    /// Per-stage breakdown of the two-group clear completion.
    pub completion: CompletionTimingsNs,
}

/// Zero-sized Whiteout Option A ZK backend implementing [`ZkBackend`] and
/// [`ZkBackendProver`] over [`Prime128Offset6A23801F`], parameterized by the
/// clear completion PCS `Pcs`.
///
/// Compile-time enforcement that `WhiteoutBackend::verify` and
/// `WhiteoutBackend::verify_residual` reject [`jolt_transcript::ShapeTranscript`]:
///
/// ```compile_fail,E0277
/// use akita_whiteout::backend::{WhiteoutBackend, WhiteoutProof, WhiteoutResidualCommitment, WhiteoutSetup};
/// use akita_whiteout::completion::{AkitaCompletionCommitment, AkitaCompletionProof, AkitaCompletionVerifier, CompletionI16};
/// use jolt_field::Prime128Offset6A23801F as F;
/// use jolt_transcript::{Keccak, ShapeTranscript};
/// use jolt_zk::masking::{MaskedSession, ResidualRelation, ZkBackend};
///
/// type B = WhiteoutBackend<AkitaCompletionVerifier<CompletionI16>>;
///
/// fn reject_shape(
///     setup: &WhiteoutSetup<F, AkitaCompletionVerifier<CompletionI16>>,
///     relation: &ResidualRelation<F>,
///     session: MaskedSession<'_, F, <B as ZkBackend<F>>::PadCommitment>,
///     residual: &WhiteoutResidualCommitment<F>,
///     proof: &WhiteoutProof<F, AkitaCompletionCommitment, AkitaCompletionProof>,
///     tr: &mut ShapeTranscript<Keccak>,
/// ) {
///     let _ = B::verify(setup, relation, session, residual, proof, tr);
/// }
/// ```
pub struct WhiteoutBackend<Pcs>(PhantomData<fn() -> Pcs>);

impl<Pcs> WhiteoutBackend<Pcs>
where
    Pcs: CompletionPcsVerifier<WhiteoutField>,
{
    /// Core verification entry point used by [`ZkBackend::verify_residual`].
    pub fn verify_residual_inner<T>(
        setup: &WhiteoutSetup<WhiteoutField, Pcs>,
        relation: &ResidualRelation<WhiteoutField>,
        pad_layout: &PadLayout,
        pad_commitment: &WhiteoutPadCommitment<WhiteoutField>,
        residual: &WhiteoutResidualCommitment<WhiteoutField>,
        proof: &WhiteoutProof<WhiteoutField, Pcs::Commitment, Pcs::OpeningProof>,
        transcript: &mut T,
    ) -> Result<(), ZkError>
    where
        T: FieldTranscript<WhiteoutField> + CheckedTranscript,
    {
        if relation.layout != *pad_layout {
            return Err(ZkError::InvalidLayout {
                reason: "relation pad layout differs from committed pad layout",
            });
        }
        if pad_commitment.payload.len() != COMPRESSED_PAYLOAD_LEN {
            return Err(ZkError::InvalidLayout {
                reason: "compressed pad commitment length mismatch",
            });
        }
        let has_anchor = setup.anchor_setup.is_some();
        if residual.anchor.is_some() != has_anchor {
            return Err(ZkError::InvalidRelation {
                reason: "residual commitment anchor presence disagrees with setup",
            });
        }
        if let Some(anchor_cm) = &residual.anchor {
            if anchor_cm.cm_u_a.len() != COMPRESSED_PAYLOAD_LEN {
                return Err(ZkError::InvalidRelation {
                    reason: "compressed residual anchor commitment length mismatch",
                });
            }
        }

        let v_sigma = verify_sigma_transcript(
            relation,
            &setup.pad_setup,
            has_anchor,
            &proof.sigma,
            transcript,
        )?;

        verify_completion(
            &v_sigma.quadratic,
            &v_sigma.challenge,
            &proof.sigma.cm_t_d,
            &setup.pad_setup,
            &pad_commitment.payload,
            setup.anchor_setup.as_ref(),
            residual.anchor.as_ref(),
            &setup.first_msg_setup,
            &setup.layout,
            &setup.sigma_params,
            &setup.completion_pcs,
            &proof.completion,
            transcript,
        )
        .map_err(|e| ZkError::Whiteout(Box::new(e)))
    }
}

#[cfg(feature = "prover")]
impl<Pcs> WhiteoutBackend<Pcs>
where
    Pcs: CompletionPcsProver<WhiteoutField>,
{
    /// Prove the residual relation and return both the [`WhiteoutProof`] and
    /// detailed per-stage timing telemetry.
    #[allow(clippy::type_complexity)]
    pub fn prove_with_timings<T, R>(
        setup: &WhiteoutSetup<WhiteoutField, Pcs>,
        relation: &ResidualRelation<WhiteoutField>,
        pads: CommittedPads<WhiteoutField, PadOpening<WhiteoutField>>,
        residual: &WhiteoutResidualCommitment<WhiteoutField>,
        witness: &WhiteoutResidualWitness<WhiteoutField>,
        transcript: &mut T,
        rng: &mut R,
    ) -> Result<
        (
            WhiteoutProof<WhiteoutField, Pcs::Commitment, Pcs::OpeningProof>,
            WhiteoutProveTimingsNs,
        ),
        ZkError,
    >
    where
        T: FieldTranscript<WhiteoutField> + ProverTranscript,
        R: RngCore + CryptoRng,
    {
        use std::time::Instant;
        if relation.layout != *pads.layout() {
            return Err(ZkError::InvalidLayout {
                reason: "relation pad layout differs from committed pads",
            });
        }
        pads.finish()?;

        let has_anchor = setup.anchor_setup.is_some();
        if residual.anchor.is_some() != has_anchor || witness.anchor.is_some() != has_anchor {
            return Err(ZkError::InvalidRelation {
                reason: "residual commitment or witness anchor presence disagrees with setup",
            });
        }

        let t_sigma = Instant::now();
        let sigma_out = prove_sigma(
            relation,
            &setup.pad_setup,
            pads.opening(),
            setup.anchor_setup.as_ref(),
            residual.anchor.as_ref(),
            witness.anchor.as_ref(),
            &setup.first_msg_setup,
            &setup.layout,
            &setup.sigma_params,
            transcript,
            rng,
        )
        .map_err(WhiteoutProverError::into_zk_error)?;
        let sigma_ns = t_sigma.elapsed().as_nanos() as u64;

        let pad_cm_payload = &pads.opening().compressed().payload;
        let (completion, comp_timings) = prove_completion(
            &sigma_out,
            &setup.pad_setup,
            pad_cm_payload,
            setup.anchor_setup.as_ref(),
            residual.anchor.as_ref(),
            &setup.first_msg_setup,
            &setup.layout,
            &setup.sigma_params,
            &setup.completion_pcs,
            transcript,
        )
        .map_err(|e| ZkError::Whiteout(Box::new(e)))?;

        let timings = WhiteoutProveTimingsNs {
            sigma_ns,
            sigma_attempts: sigma_out.attempts_used,
            completion: comp_timings,
        };
        Ok((
            WhiteoutProof {
                sigma: sigma_out.message,
                completion,
            },
            timings,
        ))
    }
}

impl<Pcs> ZkBackend<WhiteoutField> for WhiteoutBackend<Pcs>
where
    Pcs: CompletionPcsVerifier<WhiteoutField>,
{
    type Setup = WhiteoutSetup<WhiteoutField, Pcs>;
    type PadCommitment = WhiteoutPadCommitment<WhiteoutField>;
    type ResidualCommitment = WhiteoutResidualCommitment<WhiteoutField>;
    type Proof = WhiteoutProof<WhiteoutField, Pcs::Commitment, Pcs::OpeningProof>;

    fn receive_pad_commitment<T: Transcript>(
        setup: &Self::Setup,
        layout: &PadLayout,
        commitment: Self::PadCommitment,
        transcript: &mut T,
    ) -> Result<CommittedPadsView<Self::PadCommitment>, ZkError> {
        receive_pad_commitment(&setup.pad_setup, layout, commitment, transcript)
    }

    fn verify_residual<T: FieldTranscript<WhiteoutField> + CheckedTranscript>(
        setup: &Self::Setup,
        relation: &ResidualRelation<WhiteoutField>,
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

#[cfg(feature = "prover")]
impl<Pcs> ZkBackendProver<WhiteoutField> for WhiteoutBackend<Pcs>
where
    Pcs: CompletionPcsProver<WhiteoutField>,
{
    type PadOpening = PadOpening<WhiteoutField>;
    type Witness = WhiteoutResidualWitness<WhiteoutField>;

    fn commit_pads<T: Transcript, R: RngCore + CryptoRng>(
        setup: &Self::Setup,
        layout: &PadLayout,
        transcript: &mut T,
        rng: &mut R,
    ) -> Result<CommittedPadsWith<WhiteoutField, Self>, ZkError>
    where
        Self: Sized,
    {
        commit_pads(&setup.pad_setup, layout, transcript, rng)
    }

    fn prove<T: FieldTranscript<WhiteoutField> + ProverTranscript, R: RngCore + CryptoRng>(
        setup: &Self::Setup,
        relation: &ResidualRelation<WhiteoutField>,
        pads: CommittedPads<WhiteoutField, Self::PadOpening>,
        residual: &Self::ResidualCommitment,
        witness: &Self::Witness,
        transcript: &mut T,
        rng: &mut R,
    ) -> Result<Self::Proof, ZkError> {
        Self::prove_with_timings(setup, relation, pads, residual, witness, transcript, rng)
            .map(|(proof, _)| proof)
    }
}

mod standalone;
#[cfg(feature = "prover")]
pub use standalone::{prove_standalone_zk_opening, StandaloneZkOpeningTimingsNs};
pub use standalone::{verify_standalone_zk_opening, StandaloneZkOpeningProof};
