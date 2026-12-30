//! Public Akita ZK statement, proof, and setup types.

use crate::{AkitaZkPadCommitment, CompletionProof, ResidualCommitment, SigmaProofMessage};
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

/// Bind the Σ statement (setup seed, σ, pad payload and optional cut-level
/// residual), then the Σ domain label, to the transcript.
///
/// `prove_sigma` and `verify_sigma_transcript` call this on entry with the
/// statement they check, so callers must not absorb it themselves.
pub fn absorb_sigma_statement<
    F: Field + CanonicalEncoding + spongefish::Encoding,
    E: spongefish::Encoding,
>(
    transcript: &mut impl FieldTranscript<E>,
    setup_seed: &[u8; 32],
    sigma: u32,
    pad_payload: &[F],
    residual: Option<&ResidualCommitment<F, E>>,
) {
    transcript.append(setup_seed);
    transcript.append(&u64::from(sigma).to_le_bytes());
    transcript.append_values(pad_payload);
    if let Some(residual) = residual {
        transcript.append_values(&residual.cm_u_res);
        transcript.append_values(&residual.eval_point_htl);
    }
    transcript.append_bytes(crate::sigma::SIGMA_TRANSCRIPT_DOMAIN);
}

/// Complete serialized proof for a standalone Akita ZK polynomial opening
/// (`commit_pads` -> `prove_masked_prefix` -> `akita_zk_prover::prove`).
///
/// Serde is for trusted storage. For untrusted input, the caller must bound the
/// byte stream and each collection length from the public schedule and layout
/// before allocation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StandaloneZkOpeningProof<F, C, P, E = F> {
    /// Run salt and compressed hiding pad commitment `cm(t_p)`.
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
