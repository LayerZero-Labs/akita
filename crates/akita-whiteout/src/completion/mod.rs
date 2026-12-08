//! Unexpanded two-group clear completion with structured ternary projection and
//! unified clear Akita multi-group opening.
//!
//! This module implements Section 4.3 (`wo:sec:response-proof`) of the Whiteout
//! specification with the exact Fiat-Shamir transcript order required by
//! Theorem `wo:thm:aerie-proj` and Lemma `wo:lem:response-reduction`:
//!
//! 1. **Pre-seed commitment fixation**: split raw `z: &[i32]` losslessly into
//!    balanced `i16` limbs `(Z_lo, Z_hi)` (`z = Z_lo + 2^16 * Z_hi`), commit
//!    Group 0 `(Z_lo, Z_hi)` (`2^{nu_z}`) and Group 1 `Aux ∈ {-1, 0}` (`2^{nu_aux}`),
//!    and absorb both root commitments **before** drawing `seed_Pi`.
//! 2. **Structured ternary projection & exact squared norm**: draw 32-byte
//!    `seed_Pi` (0 PoW bits), evaluate `(y_Pi, B_z) = project_and_l2_sq_i32`,
//!    pack canonically, absorb into transcript, and verify immediately via
//!    [`ProjectionResponse::decode_packed`] (failing fast if `B_z > H_z` or any
//!    group norm `> C_z`).
//! 3. **Ring-product lift & degree-2 product sumcheck**: draw `alpha_eval`
//!    (7-bit PoW), send `t_prod`, and run [`prove_product_sumcheck`] /
//!    [`verify_product_sumcheck`] (2-bit PoW/round) when `n_prod > 0`.
//! 4. **Single fused degree-3 sumcheck**: draw `lambda` (1-bit PoW),
//!    `(eta, tau_grp, tau_pad)` (6-bit PoW), `tau_aux` (5-bit PoW),
//!    `(gamma_lin, zeta)` (2-bit PoW), and run [`prove_fused_sumcheck`] /
//!    [`verify_fused_sumcheck`] (2-bit PoW/round), where the verifier evaluates
//!    `(A_z_lin(r_z), A_aux_lin(r_aux))` succinctly via structured matrix
//!    adjoints without materializing `O(2^nu)` tables.
//! 5. **Limb recombination & unified clear Akita opening**: send `(v_z_lo, v_z_hi)`,
//!    check `v_z == v_z_lo + 2^16 * v_z_hi`, derive a transcript-bound 32-byte
//!    session tag, and prove/verify ONE unified clear Akita multi-group opening
//!    for `(Z_lo(r_z) = v_z_lo, Z_hi(r_z) = v_z_hi, Aux(r_aux) = v_aux)`.

use akita_algebra::{CanonicalEncoding, CyclotomicRing, Field};
use akita_config::CommitmentConfig;
use akita_error::AkitaError;
use akita_params::{BasisMode, CommittedGroupBatchProfile};
#[cfg(feature = "prover")]
use akita_projection::project_and_l2_sq_i32;
use akita_projection::ProjectionResponse;
use akita_serialization::{AkitaDeserialize, AkitaSerialize, Compress, Valid, Validate};
use akita_types::{
    CommittedGroup, FpExtEncoding, GroupBatchStatement, OpeningClaims, PolynomialGroupClaims,
};
use akita_verifier::{AkitaVerifier, SetupPolicy};
use alloc::{format, sync::Arc, vec, vec::Vec};
use core::fmt::Debug;
use jolt_field::{ExtField, PseudoMersenne, Ring};
#[cfg(feature = "prover")]
use jolt_transcript::ProverTranscript;
use jolt_transcript::{CheckedTranscript, FieldTranscript, Transcript};
use serde::{Deserialize, Serialize};
use spongefish::Encoding;

use crate::pad_commit::{
    PadCommitmentSetup, PadSlotLocation, TwoLevelBinaryCompression, CHALLENGE_RING_DIM,
    COMPRESSION_D1, COMPRESSION_D2, PAD_DIGITS_PER_SCALAR,
};
use crate::sigma::{
    alpha_powers_r64, eval_poly_at, mul_r64_challenge_transpose_on_rd_field,
    r64_eval_adjoint_weights, sparse_challenge_to_dense_r64, sparse_challenge_to_ring,
    CompiledResidualQuadratic, FirstMessageCommitSetup, ResidualAnchorCommitment,
    ResidualAnchorSetup, SigmaParams, SigmaWitnessLayout, FIRST_MSG_IMAGE_LEN, QUOTIENT_THETA_LEN,
};
#[cfg(feature = "prover")]
use crate::sigma::{eval_anchor_mle_r64_i32, eval_pair_xy_r64, SigmaProverOutput};
use crate::sumcheck::{
    eq_eval_le, eq_table_le, eval_suffix_eq_mle, verify_fused_sumcheck, verify_product_sumcheck,
    FusedSumcheckInstance, FusedSumcheckProof, ProductSumcheckProof, FUSED_SUMCHECK_POW_BITS,
    MAX_PRODUCT_SUMCHECK_VARS, PRODUCT_SUMCHECK_POW_BITS,
};
#[cfg(feature = "prover")]
use crate::sumcheck::{prove_fused_sumcheck, prove_product_sumcheck};
use akita_challenges::SparseChallenge;
use jolt_zk::masking::PadIndex;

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
fn derive_32_byte_seed<F, T>(transcript: &mut T) -> Result<[u8; 32], AkitaError>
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
    /// Low `i16` limb evaluation `v_z_lo = Z_lo(r_z)`.
    pub v_z_lo: F,
    /// High `i16` limb evaluation `v_z_hi = Z_hi(r_z)`.
    pub v_z_hi: F,
    /// Unified clear Akita multi-group opening proof for `(Z_lo, Z_hi, Aux)`.
    pub opening_proof: P,
}

mod limbs;
pub(crate) use limbs::eq_eval_le_index;
#[cfg(feature = "prover")]
pub use limbs::{eval_i16_mle_le, split_z_to_i16_limbs};
pub use limbs::{eval_segment_mle_le, split_i32_to_i16_limbs, LIMB_RADIX_U64};
mod pcs;
pub use pcs::{
    AkitaCompletionCommitment, AkitaCompletionProof, AkitaCompletionVerifier, CompletionI16,
    CompletionPcsVerifier,
};
#[cfg(feature = "prover")]
pub use pcs::{AkitaCompletionHint, AkitaCompletionProver, CompletionPcsProver};
mod weights;
#[cfg(feature = "prover")]
use weights::add_pad_terms_adjoint_into;
use weights::{
    compute_affine_batch_weights, eval_pad_terms_adjoint_mle_le, AffineBatchWeights,
    AffineRowLayout, ProdTerminalClaims,
};
mod adjoint;
#[cfg(feature = "prover")]
use adjoint::add_anchor_mle_adjoint_into;
use adjoint::{eval_anchor_mle_adjoint_at_r_z, eval_g1_transpose_mle_le};
#[cfg(feature = "prover")]
mod prover;
#[cfg(feature = "prover")]
pub use prover::{prove_completion, CompletionTimingsNs};
mod verifier;
pub use verifier::verify_completion;
#[cfg(all(test, feature = "prover"))]
mod tests;
