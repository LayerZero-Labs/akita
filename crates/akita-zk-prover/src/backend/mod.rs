//! Prover backend for the Whiteout residual proof and standalone Akita ZK.

use crate::{
    prove_completion, prove_sigma, AkitaZkProverError, CompletionPcsProver, CompletionTimingsNs,
    PadOpening, ResidualAnchorWitness,
};
use akita_algebra::{CanonicalEncoding, Field};
use akita_prover::ResidualOpening;
use jolt_transcript::ProverTranscript;
use jolt_zk::masking::CommittedPads;
use rand_core::{CryptoRng, RngCore};

use akita_zk_common::backend::*;
use alloc::boxed::Box;
use jolt_transcript::FieldTranscript;
use jolt_zk::masking::{PadLayout, ResidualRelation, ZkError};

mod setup;
pub use setup::prepare_prover;
mod standalone;
pub use standalone::{prove_standalone_zk_opening, StandaloneZkOpeningTimingsNs};

/// Build the tail commitment from the masked prefix prover's cut payload.
#[must_use]
pub fn residual_commitment_from_opening<F: Field, E: Field>(
    opening: &ResidualOpening<F, E>,
) -> AkitaZkResidualCommitment<F, E> {
    AkitaZkResidualCommitment::with_anchor(akita_zk_common::ResidualAnchorCommitment {
        cm_u_a: opening.residual_payload.clone(),
        eval_point_htl: opening.point.as_slice().to_vec(),
    })
}

/// Prover-side residual witness handed into the Akita ZK prover.
pub struct AkitaZkResidualWitness<F: Field> {
    /// Optional Akita cut-level anchor witness (`None` for pad-only residual relations).
    pub anchor: Option<ResidualAnchorWitness<F>>,
}

impl<F: Field + CanonicalEncoding> AkitaZkResidualWitness<F> {
    /// Pad-only residual witness (no Akita cut-level anchor).
    #[must_use]
    pub const fn pad_only() -> Self {
        Self { anchor: None }
    }

    /// Construct directly from [`akita_prover::ResidualOpening`].
    #[must_use]
    pub fn from_residual_opening<E: Field>(opening: ResidualOpening<F, E>) -> Self {
        Self {
            anchor: Some(ResidualAnchorWitness::from_residual_opening(opening)),
        }
    }
}

/// Detailed per-stage prover timing breakdown (nanoseconds) for benchmarking.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AkitaZkProveTimingsNs {
    /// Total Σ-protocol time (aggregation + Gaussian/Rej1 attempt loop + quotient + `[aux]` pack).
    pub sigma_ns: u64,
    /// Number of Σ-protocol attempts executed before acceptance.
    pub sigma_attempts: usize,
    /// Sigma subphase timings across all attempts.
    pub sigma: crate::sigma::SigmaTimings,
    /// Per-stage breakdown of the two-group clear completion.
    pub completion: CompletionTimingsNs,
}

/// Prove the residual relation and return both the [`AkitaZkProof`] and
/// detailed per-stage timing telemetry.
#[allow(clippy::type_complexity)]
pub fn prove_with_timings<
    T,
    R,
    F,
    E,
    Pcs,
    const D: usize,
    const D1: usize,
    const D2: usize,
    const N: usize,
    const S: usize,
>(
    setup: &ProfileSetup<F, E, Pcs, D, D1, D2, N, S>,
    relation: &ResidualRelation<E>,
    pads: CommittedPads<E, PadOpening<F, E>>,
    residual: &AkitaZkResidualCommitment<F, E>,
    witness: &AkitaZkResidualWitness<F>,
    transcript: &mut T,
    rng: &mut R,
) -> Result<
    (
        AkitaZkProof<F, Pcs::Commitment, Pcs::OpeningProof, E>,
        AkitaZkProveTimingsNs,
    ),
    ZkError,
>
where
    F: jolt_field::Field + jolt_field::CanonicalEncoding + spongefish::Encoding,
    E: jolt_field::ExtField<F>
        + jolt_field::Unreduced
        + jolt_field::Fold
        + spongefish::Encoding
        + jolt_transcript::ChallengeCodec
        + 'static,
    T: FieldTranscript<E> + ProverTranscript,
    R: RngCore + CryptoRng,
    Pcs: CompletionPcsProver<F, E>,
{
    use std::time::Instant;
    if relation.layout != *pads.layout() {
        return Err(ZkError::InvalidLayout {
            reason: "relation pad layout differs from committed pads",
        });
    }
    pads.finish()?;

    let has_anchor = setup.anchor_setup().is_some();
    if residual.anchor.is_some() != has_anchor || witness.anchor.is_some() != has_anchor {
        return Err(ZkError::InvalidRelation {
            reason: "residual commitment or witness anchor presence disagrees with setup",
        });
    }

    prepare_prover(setup);
    let pad_cm_payload = &pads.opening().compressed().payload;
    absorb_sigma_statement(
        transcript,
        &setup.pad_setup().seed(),
        setup.sigma_params().alpha,
        pad_cm_payload,
        residual.anchor.as_ref(),
    );
    let t_sigma = Instant::now();
    let sigma_out = prove_sigma(
        relation,
        setup.pad_setup(),
        pads.opening(),
        setup.anchor_setup(),
        residual.anchor.as_ref(),
        witness.anchor.as_ref(),
        setup.first_msg_setup(),
        setup.layout(),
        setup.sigma_params(),
        transcript,
        rng,
    )
    .map_err(AkitaZkProverError::into_zk_error)?;
    let sigma_ns = t_sigma.elapsed().as_nanos() as u64;

    let (completion, comp_timings) = prove_completion(
        &sigma_out,
        setup.pad_setup(),
        pad_cm_payload,
        setup.anchor_setup(),
        residual.anchor.as_ref(),
        setup.first_msg_setup(),
        setup.layout(),
        setup.sigma_params(),
        setup.completion_pcs(),
        transcript,
    )
    .map_err(|e| ZkError::Whiteout(Box::new(e)))?;

    let timings = AkitaZkProveTimingsNs {
        sigma_ns,
        sigma_attempts: sigma_out.attempts_used,
        sigma: sigma_out.timings,
        completion: comp_timings,
    };
    Ok((
        AkitaZkProof {
            sigma: sigma_out.message.clone(),
            completion,
        },
        timings,
    ))
}
