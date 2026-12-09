//! Unexpanded two-group clear completion with structured ternary projection and
//! unified clear Akita multi-group opening.
//!
//! This module implements Section 4.3 (`wo:sec:response-proof`) of the Whiteout
//! specification with the exact Fiat-Shamir transcript order required by
//! Theorem `wo:thm:aerie-proj` and Lemma `wo:lem:response-reduction`:
//!
//! 1. **Pre-seed commitment fixation**: commit Group 0 `Z` (`2^{nu_z}`)
//!    and Group 1 `Aux ∈ {-1, 0}` (`2^{nu_aux}`), and absorb both root
//!    commitments before drawing `seed_Pi`.
//! 2. **Structured ternary projection & exact squared norm**: draw 32-byte
//!    `seed_Pi` (0 PoW bits), evaluate `(y_Pi, B_z) = project_and_l2_sq_i32`,
//!    pack canonically, absorb into transcript, and verify immediately via
//!    [`akita_projection::ProjectionResponse::decode_packed`] (failing fast if `B_z > H_z` or any
//!    group norm `> C_z`).
//! 3. **Ring-product lift & degree-2 product sumcheck**: draw `alpha_eval`
//!    (7-bit PoW), send `t_prod`, and run `prove_product_sumcheck` /
//!    `verify_product_sumcheck` (2-bit PoW/round) when `n_prod > 0`.
//! 4. **Single fused degree-3 sumcheck**: draw `lambda` (1-bit PoW),
//!    `(eta, tau_grp, tau_pad)` (6-bit PoW), `tau_aux` (5-bit PoW),
//!    `(gamma_lin, zeta)` (2-bit PoW), and run `prove_fused_sumcheck` /
//!    `verify_fused_sumcheck` (2-bit PoW/round), where the verifier evaluates
//!    `(A_z_lin(r_z), A_aux_lin(r_aux))` succinctly via structured matrix
//!    adjoints without materializing `O(2^nu)` tables.
//! 5. **Unified clear Akita opening**: derive a transcript-bound session tag
//!    after absorbing the fused sumcheck evaluations, then open
//!    `(Z(r_z) = v_z, Aux(r_aux) = v_aux)`.

use crate::pad_commit::{
    PadCommitmentSetup, PadSlotLocation, CHALLENGE_RING_DIM, COMPRESSION_D1, COMPRESSION_D2,
    PAD_DIGITS_PER_SCALAR,
};
use crate::sigma::{
    alpha_powers_r64, eval_poly_at, mul_r64_challenge_transpose_on_rd_field,
    r64_eval_adjoint_weights, sparse_challenge_to_dense_r64, sparse_challenge_to_ring,
    CompiledResidualQuadratic, ResidualAnchorCommitment, ResidualAnchorSetup, SigmaWitnessLayout,
    FIRST_MSG_IMAGE_LEN, QUOTIENT_THETA_LEN,
};
use crate::sumcheck::{
    eq_eval_le, eq_table_le, eval_suffix_eq_mle, FusedSumcheckProof, FusedSumcheckVerification,
    ProductSumcheckProof,
};
use akita_algebra::{CanonicalEncoding, CyclotomicRing, Field};
use akita_challenges::SparseChallenge;
use akita_config::CommitmentConfig;
use akita_error::AkitaError;
use akita_serialization::{AkitaDeserialize, AkitaSerialize, Compress, Valid, Validate};
use akita_types::CommittedGroup;
use alloc::{format, vec, vec::Vec};
use core::fmt::Debug;
use jolt_transcript::{FieldTranscript, Transcript};
use jolt_zk::masking::PadIndex;
use serde::{Deserialize, Serialize};
use spongefish::Encoding;

/// Local 128-bit work-policy PoW bits for `alpha_eval` (`126 / q`).
pub const ALPHA_EVAL_POW_BITS: u32 = 7;

/// Local 128-bit work-policy PoW bits for `lambda` (`1 / q`).
pub const LAMBDA_POW_BITS: u32 = 1;

/// Local 128-bit work-policy PoW bits for `(eta, tau_grp, tau_pad)` (`(b_row + nu + 1) / q`).
pub const ETA_TAU_PAD_POW_BITS: u32 = 6;

/// Local 128-bit work-policy PoW bits for `tau_aux` (`nu_aux / q`).
pub const TAU_AUX_POW_BITS: u32 = 5;

/// Local 128-bit work-policy PoW bits for `(gamma_lin, zeta)` (`2 / q`).
pub const GAMMA_ZETA_POW_BITS: u32 = 2;

/// Maximum admitted `b_row = ceil(log2(num_rows))` for the batched affine system.
pub const MAX_AFFINE_ROW_BITS: usize = 27;
/// Derive a 32-byte deterministic seed/tag from `transcript` by drawing 2 field challenges.
pub fn derive_32_byte_seed<F, T>(transcript: &mut T) -> Result<[u8; 32], AkitaError>
where
    F: Field + CanonicalEncoding + Encoding,
    T: FieldTranscript<F>,
{
    let elems = transcript
        .challenge_vector(2)
        .map_err(|_| AkitaError::InvalidProof)?;
    let mut out = [0u8; 32];
    out[..16].copy_from_slice(elems[0].encode().as_ref());
    out[16..].copy_from_slice(elems[1].encode().as_ref());
    Ok(out)
}
/// Serialized proof of the unexpanded two-group clear completion stage.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompletionProof<F, C, P> {
    /// Pre-seed completion root commitments `(cm_z, cm_aux)`.
    pub root_commitment: C,
    /// Canonically packed clear structured projection response `(y_Pi, B_z)`.
    pub packed_projection: Vec<u8>,
    /// PoW nonce protecting `alpha_eval` (7 bits).
    pub alpha_eval_nonce: Option<u64>,
    /// Claimed product sumcheck value `t_prod` and proof (`None` when `n_prod == 0`).
    pub product_sumcheck: Option<(F, ProductSumcheckProof<F>)>,
    /// PoW nonce protecting `lambda` (1 bit).
    pub lambda_nonce: Option<u64>,
    /// PoW nonce protecting `(eta, tau_grp, tau_pad)` (6 bits).
    pub eta_tau_pad_nonce: Option<u64>,
    /// PoW nonce protecting `tau_aux` (5 bits).
    pub tau_aux_nonce: Option<u64>,
    /// PoW nonce protecting `(gamma_lin, zeta)` (2 bits).
    pub gamma_zeta_nonce: Option<u64>,
    /// Single fused `nu`-round degree-3 sumcheck proof.
    pub fused_sumcheck: FusedSumcheckProof<F>,
    /// Unified clear Akita multi-group opening proof for `(Z, Aux)`.
    pub opening_proof: P,
}

#[doc(hidden)]
pub mod adjoint;
mod mle;
#[doc(hidden)]
pub mod weights;
pub use mle::{eq_eval_le_index, eval_segment_mle_le};
mod pcs;
pub use pcs::{
    AkitaCompletionCommitment, AkitaCompletionProof, CompletionAux2, CompletionPcsVerifier,
    CompletionZ30, CompletionZ31,
};
