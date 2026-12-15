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
//!    (7-bit PoW), send `v_prod`, and run `prove_product_sumcheck` /
//!    `verify_product_sumcheck` (2-bit PoW/round) when `n_prod > 0`.
//! 4. **Single fused degree-3 sumcheck**: draw `lambda` (1-bit PoW),
//!    `(eta, tau_grp, tau_pad)` (6-bit PoW), `tau_aux` (5-bit PoW),
//!    `(gamma_lin, zeta)` (2-bit PoW), and run `prove_fused_sumcheck` /
//!    `verify_fused_sumcheck` (2-bit PoW/round), where the verifier evaluates
//!    `(A_z_lin(r_z), A_resux_lin(r_aux))` succinctly via structured matrix
//!    adjoints without materializing `O(2^nu)` tables.
//! 5. **Unified clear Akita opening**: derive a transcript-bound session tag
//!    after absorbing the fused sumcheck evaluations, then open
//!    `(Z(r_z) = v_z, Aux(r_aux) = v_aux)`.

use crate::pad_commit::{
    PadCommitmentSetup, PadSlotLocation, CHALLENGE_RING_DIM, PAD_DIGITS_PER_FIELD_ELEMENT,
};
use crate::sigma::{
    alpha_powers_r64, dense_r64_to_ring, eval_poly_at, mul_r64_challenge_transpose_on_rd_field,
    r64_eval_adjoint_weights, sparse_challenge_to_dense_r64, CompiledResidualQuadratic,
    ResidualCommitment, ResidualCommitmentSetup, SigmaWitnessLayout, QUOTIENT_THETA_LEN,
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

// For either profile, |E| >= (2^64 - 59)^2 > (127/128) * 2^128.
// At each site the maximum loss k satisfies 128*k < 127*2^g:
// alpha 126/128, lambda 1/2, eta 55/64 (27+27+1), tau 27/32,
// gamma 2/4, and degree-two/three sumcheck rounds at most 3/4.
// Thus k/(2^g |E|) < 2^-128 at each site.
const _: () =
    assert!(akita_projection::Q64_MODULUS * akita_projection::Q64_MODULUS > 127u128 << 121);

/// Local 128-bit work-policy PoW bits for `alpha_eval` (`126 / |E|`).
pub const ALPHA_EVAL_POW_BITS: u32 = 7;

/// Local 128-bit work-policy PoW bits for `lambda` (`1 / |E|`).
pub const LAMBDA_POW_BITS: u32 = 1;

/// Local 128-bit work-policy PoW bits for `(eta, tau_grp, tau_pad)` (`(b_row + nu + 1) / |E|`).
pub const ETA_TAU_PAD_POW_BITS: u32 = 6;

/// Local 128-bit work-policy PoW bits for `tau_aux` (`nu_aux / |E|`).
pub const TAU_AUX_POW_BITS: u32 = 5;

/// Local 128-bit work-policy PoW bits for `(gamma_lin, zeta)` (`2 / |E|`).
pub const GAMMA_ZETA_POW_BITS: u32 = 2;

/// Maximum admitted `b_row = ceil(log2(num_rows))` for the batched affine system.
pub const MAX_AFFINE_ROW_BITS: usize = 27;
/// Derive a 32-byte deterministic seed/tag from `transcript` by drawing 2 field challenges.
pub fn derive_32_byte_seed<E, T>(transcript: &mut T) -> Result<[u8; 32], AkitaError>
where
    E: Encoding,
    T: FieldTranscript<E>,
{
    let elems = transcript
        .challenge_vector(2)
        .map_err(|_| AkitaError::InvalidProof)?;
    let [left, right] = elems.as_slice() else {
        return Err(AkitaError::InvalidProof);
    };
    seed_from_challenge_pair(left, right)
}

/// Encode a pair of 128-bit claim-field elements in transcript order.
pub fn seed_from_challenge_pair<E: Encoding>(left: &E, right: &E) -> Result<[u8; 32], AkitaError> {
    let mut out = [0u8; 32];
    for (dst, challenge) in out.chunks_exact_mut(16).zip([left, right]) {
        let bytes = challenge.encode();
        let encoded: &[u8; 16] = bytes
            .as_ref()
            .try_into()
            .map_err(|_| AkitaError::InvalidProof)?;
        dst.copy_from_slice(encoded);
    }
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
    /// Claimed product sumcheck value `v_prod` and proof (`None` when `n_prod == 0`).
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
    check_transport_z_schedule_binding, completion_z_width, transport_completion_z_width,
    transport_max_certified_response_box, AkitaCompletionCommitment, AkitaCompletionProof,
    CompletionAux2, CompletionFp64Aux2, CompletionFp64Z26, CompletionPcsVerifier,
    CompletionZ20Transport, CompletionZ21Transport, CompletionZ23Transport, CompletionZ24,
    CompletionZ25, CompletionZ26, CompletionZ27, CompletionZ28, CompletionZ29, CompletionZ30,
    CompletionZ31,
};

mod matrix;
#[doc(hidden)]
pub use matrix::{visit_blinding_rows, visit_response_rectangles};
pub use matrix::{TailMatrixMode, TailSetupQueries};
