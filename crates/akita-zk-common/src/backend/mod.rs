//! Public Akita ZK statement, proof, and setup types.

use crate::{
    AkitaZkPadCommitment, CompletionProof, ResidualCommitment, SigmaProofMessage,
    TransportMod5Params, TransportSigmaProofMessage,
};
use akita_algebra::{CanonicalEncoding, Field};
use jolt_field::Prime128Offset6A23801F;
use jolt_transcript::FieldTranscript;
use serde::{Deserialize, Serialize};

mod setup;
pub use setup::{required_zk_shared_matrix_elements, AkitaZkSetup, ProfileSetup};

/// Production 128-bit field for Akita ZK.
pub type AkitaZkField = Prime128Offset6A23801F;

/// Complete serialized Whiteout residual proof (`\Sigma`-protocol + two-group clear completion).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AkitaZkProof<F, C, P, E = F> {
    /// $\Sigma$-protocol wire message (`rho_pow_nonce`, `cm(t_fm)`, `attempt_nonce`).
    pub sigma: SigmaProofMessage<F>,
    /// Unexpanded two-group clear completion proof.
    pub completion: CompletionProof<E, C, P>,
}

/// Complete serialized Whiteout residual proof for `SigmaSamplerMode::TransportMod5`.
///
/// Separate type so [`AkitaZkProof`] and default-off proof bytes stay untouched.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AkitaZkTransportProof<F, C, P, E = F> {
    /// Transport $\Sigma$-protocol wire message including 48-byte clear `z_u_packed`.
    pub sigma: TransportSigmaProofMessage<F>,
    /// Unexpanded two-group clear completion proof.
    pub completion: CompletionProof<E, C, P>,
}

/// Bind the pad payload and optional cut-level residual to the Σ transcript.
pub fn absorb_sigma_statement<
    F: Field + CanonicalEncoding + spongefish::Encoding,
    E: spongefish::Encoding,
>(
    transcript: &mut impl FieldTranscript<E>,
    setup_seed: &[u8; 32],
    alpha: f64,
    pad_payload: &[F],
    residual: Option<&ResidualCommitment<F, E>>,
) {
    transcript.append(setup_seed);
    transcript.append(&alpha.to_bits().to_le_bytes());
    transcript.append_values(pad_payload);
    if let Some(residual) = residual {
        transcript.append_values(&residual.cm_u_res);
        transcript.append_values(&residual.eval_point_htl);
    }
}

/// Bind the transport statement (including `scale_k` and `s_priv_l2_sq_bound`)
/// to the $\Sigma$ transcript when `SigmaSamplerMode::TransportMod5` is active.
pub fn absorb_transport_sigma_statement<
    F: Field + CanonicalEncoding + spongefish::Encoding,
    E: spongefish::Encoding,
>(
    transcript: &mut impl FieldTranscript<E>,
    setup_seed: &[u8; 32],
    transport: &TransportMod5Params,
    pad_payload: &[F],
    residual: Option<&ResidualCommitment<F, E>>,
) {
    transcript.append(setup_seed);
    transcript.append(&transport.scale_k.to_le_bytes());
    transcript.append(&transport.s_priv_l2_sq_bound.to_le_bytes());
    transcript.append_values(pad_payload);
    if let Some(residual) = residual {
        transcript.append_values(&residual.cm_u_res);
        transcript.append_values(&residual.eval_point_htl);
    }
}

/// Complete serialized proof for a standalone Akita ZK polynomial opening
/// (`commit_pads` -> `prove_masked_prefix` -> `AkitaZkBackend::prove`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StandaloneZkOpeningProof<F, C, P, E = F> {
    /// 256-byte compressed hiding pad commitment `cm(t_p)`.
    pub pad_commitment: AkitaZkPadCommitment<F>,
    /// Masked polynomial evaluation claims `m_hat = evals + p[0..num_polys]`.
    pub masked_evals: Vec<E>,
    /// Raw Spongefish NARG bytes emitted by `prove_masked_prefix`.
    pub masked_prefix_narg: Vec<u8>,
    /// Masked auxiliary stage-check values `aux_hat = aux + p[aux_slots]`.
    pub masked_auxiliary: Vec<E>,
    /// Whiteout Σ-protocol + two-group completion proof.
    pub akita_zk_proof: AkitaZkProof<F, C, P, E>,
}

/// Borrowed input and proof bytes for masked clear prefix replay.
pub struct StandaloneZkPrefix<'a, F, E = F> {
    /// Compressed pad commitment.
    pub pad_commitment: &'a AkitaZkPadCommitment<F>,
    /// Masked evaluations in claim order.
    pub masked_evals: &'a [E],
    /// Raw Spongefish proof bytes for the masked prefix.
    pub masked_prefix_narg: &'a [u8],
    /// Masked auxiliary stage checks.
    pub masked_auxiliary: &'a [E],
}

impl<F, C, P, E> StandaloneZkOpeningProof<F, C, P, E> {
    /// Borrow the fields needed to replay the masked prefix.
    pub fn prefix(&self) -> StandaloneZkPrefix<'_, F, E> {
        StandaloneZkPrefix {
            pad_commitment: &self.pad_commitment,
            masked_evals: &self.masked_evals,
            masked_prefix_narg: &self.masked_prefix_narg,
            masked_auxiliary: &self.masked_auxiliary,
        }
    }
}

/// Complete serialized proof for a standalone Akita ZK polynomial opening under
/// `SigmaSamplerMode::TransportMod5`.
///
/// Kept separate from [`StandaloneZkOpeningProof`] so default-off proof bytes stay untouched.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StandaloneZkTransportOpeningProof<F, C, P, E = F> {
    /// 256-byte compressed hiding pad commitment `cm(t_p)`.
    pub pad_commitment: AkitaZkPadCommitment<F>,
    /// Masked polynomial evaluation claims `m_hat = evals + p[0..num_polys]`.
    pub masked_evals: Vec<E>,
    /// Raw Spongefish NARG bytes emitted by `prove_masked_prefix`.
    pub masked_prefix_narg: Vec<u8>,
    /// Masked auxiliary stage-check values `aux_hat = aux + p[aux_slots]`.
    pub masked_auxiliary: Vec<E>,
    /// Whiteout transport Σ-protocol + two-group completion proof (`+48` B clear `z_u`).
    pub akita_zk_proof: AkitaZkTransportProof<F, C, P, E>,
}

impl<F, C, P, E> StandaloneZkTransportOpeningProof<F, C, P, E> {
    /// Borrow the fields needed to replay the masked prefix.
    pub fn prefix(&self) -> StandaloneZkPrefix<'_, F, E> {
        StandaloneZkPrefix {
            pad_commitment: &self.pad_commitment,
            masked_evals: &self.masked_evals,
            masked_prefix_narg: &self.masked_prefix_narg,
            masked_auxiliary: &self.masked_auxiliary,
        }
    }
}
