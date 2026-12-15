//! Prover backend for the Whiteout residual proof and standalone Akita ZK.

use crate::{
    prove_completion, prove_completion_transport, prove_sigma, prove_sigma_transport,
    AkitaZkProverError, CompletionPcsProver, CompletionTimingsNs, PadOpening, ResidualWitness,
};
use akita_algebra::{CanonicalEncoding, Field};
use akita_prover::ResidualOpening;
use jolt_transcript::ProverTranscript;
use jolt_zk::masking::CommittedPads;
use rand_core::{CryptoRng, RngCore};

use akita_zk_common::{backend::*, ResidualCommitment};
use alloc::boxed::Box;
use jolt_transcript::FieldTranscript;
use jolt_zk::masking::{PadLayout, ResidualRelation, ZkError};

mod setup;
pub use setup::prepare_prover;
mod standalone;
pub use standalone::{
    prove_standalone_zk_opening, prove_standalone_zk_transport_opening,
    StandaloneZkOpeningTimingsNs,
};

/// Build the tail commitment from the masked prefix prover's cut payload.
#[must_use]
pub fn residual_commitment_from_opening<F: Field, E: Field>(
    opening: &ResidualOpening<F, E>,
) -> ResidualCommitment<F, E> {
    akita_zk_common::ResidualCommitment {
        cm_u_res: opening.residual_payload.clone(),
        eval_point_htl: opening.point.as_slice().to_vec(),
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
    residual_commitment: Option<&ResidualCommitment<F, E>>,
    residual_witness: Option<&ResidualWitness<F>>,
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

    let has_residual = setup.residual_setup().is_some();
    if residual_commitment.is_some() != has_residual || residual_witness.is_some() != has_residual {
        return Err(ZkError::InvalidRelation {
            reason: "residual commitment or witness presence disagrees with setup",
        });
    }

    prepare_prover(setup);
    let pad_cm_payload = &pads.opening().compressed().payload;
    absorb_sigma_statement(
        transcript,
        &setup.pad_setup().seed(),
        setup.sigma_params().alpha,
        pad_cm_payload,
        residual_commitment,
    );
    let t_sigma = Instant::now();
    let sigma_out = prove_sigma(
        relation,
        setup.pad_setup(),
        pads.opening(),
        setup.residual_setup(),
        residual_commitment,
        residual_witness,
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
        setup.residual_setup(),
        residual_commitment,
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

/// Prove the residual relation under candidate C1 (`SigmaSamplerMode::TransportMod5`),
/// returning an [`AkitaZkTransportProof`] and detailed timing telemetry.
#[allow(clippy::type_complexity)]
pub fn prove_transport_with_timings<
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
    residual_commitment: Option<&ResidualCommitment<F, E>>,
    residual_witness: Option<&ResidualWitness<F>>,
    transcript: &mut T,
    rng: &mut R,
) -> Result<
    (
        AkitaZkTransportProof<F, Pcs::Commitment, Pcs::OpeningProof, E>,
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

    let transport = setup
        .sigma_params()
        .transport_params()
        .ok_or(ZkError::InvalidLayout {
            reason: "setup is not configured for TransportMod5",
        })?;
    let has_residual = setup.residual_setup().is_some();
    if residual_commitment.is_some() != has_residual || residual_witness.is_some() != has_residual {
        return Err(ZkError::InvalidRelation {
            reason: "residual commitment or witness presence disagrees with setup",
        });
    }

    prepare_prover(setup);
    let pad_cm_payload = &pads.opening().compressed().payload;
    absorb_transport_sigma_statement(
        transcript,
        &setup.pad_setup().seed(),
        transport,
        pad_cm_payload,
        residual_commitment,
    );
    let t_sigma = Instant::now();
    let sigma_out = prove_sigma_transport(
        relation,
        setup.pad_setup(),
        pads.opening(),
        setup.residual_setup(),
        residual_commitment,
        residual_witness,
        setup.first_msg_setup(),
        setup.layout(),
        setup.sigma_params(),
        transcript,
        rng,
    )
    .map_err(AkitaZkProverError::into_zk_error)?;
    let sigma_ns = t_sigma.elapsed().as_nanos() as u64;

    let (completion, comp_timings) = prove_completion_transport(
        &sigma_out,
        setup.pad_setup(),
        pad_cm_payload,
        setup.residual_setup(),
        residual_commitment,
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
        AkitaZkTransportProof {
            sigma: sigma_out.message.clone(),
            completion,
        },
        timings,
    ))
}
