//! Whiteout Option A statistical zero-knowledge engine for Akita and Jolt:
//!
//! - [`gaussian`] (`feature = "prover"`): constant-time discrete Gaussian
//!   sampling (`σ >= 1.55`) and constant-time one-sided joint `Rej1`.
//! - [`pad_commit`]: statistically hiding pad commitment (`A_p`), hidden
//!   `R_64` cross-term row (`L`, [`akita_params::whiteout::HiddenRows::StrideZero`]),
//!   constant-operand pad storage, and 2-level negative-binary Ajtai compression
//!   implementing [`akita_types::zk::ImageCompression`] /
//!   [`akita_types::zk::ImageCompressor`].
//! - [`sumcheck`]: small degree-2 product sumcheck and single fused `nu`-round
//!   degree-3 sumcheck proving exact `ℓ_2` norm, structured ternary projection,
//!   affine linear claims, canonical zero-padding, and binary `[aux] ∈ {-1, 0}`
//!   in Akita's little-endian bit order.
//! - [`sigma`]: residual relation aggregation (`\rho \in \mathbb{F}_q^\ell`)
//!   and single-challenge $\ell_2$ $\Sigma$-protocol with staged `Rej1` and
//!   binding first-message commitment `cm(t_D)`.
//! - [`completion`]: unexpanded two-group clear completion with pre-seed fixation, fail-fast structured ternary projection,
//!   succinct verifier linear weight evaluation, and unified clear Akita
//!   multi-group opening.
//! - [`backend`]: [`WhiteoutBackend`] implementing
//!   [`jolt_zk::masking::ZkBackend`] and [`jolt_zk::masking::ZkBackendProver`],
//!   plus standalone Akita ZK polynomial opening drivers.

#![cfg_attr(not(feature = "std"), no_std)]
#![warn(missing_docs)]
#![warn(unreachable_pub)]

extern crate alloc;

#[cfg(feature = "prover")]
mod secret;

pub mod backend;
pub mod completion;
pub mod error;
#[cfg(feature = "prover")]
pub mod gaussian;
pub mod pad_commit;
pub mod sigma;
pub mod sumcheck;
#[cfg(feature = "std")]
pub mod zk_schedule_manifest;

#[cfg(feature = "std")]
pub use zk_schedule_manifest::{
    compute_zk_tail_digest, AkitaZkScheduleManifest, ZkTailManifestEntry,
};

#[cfg(feature = "prover")]
pub use backend::{
    prove_standalone_zk_opening, StandaloneZkOpeningTimingsNs, WhiteoutProveTimingsNs,
    WhiteoutResidualWitness,
};
pub use backend::{
    required_zk_shared_matrix_elements, verify_standalone_zk_opening, StandaloneZkOpeningProof,
    WhiteoutBackend, WhiteoutField, WhiteoutProof, WhiteoutResidualCommitment, WhiteoutSetup,
};
pub use completion::{
    eval_segment_mle_le, verify_completion, AkitaCompletionCommitment, AkitaCompletionProof,
    AkitaCompletionVerifier, CompletionAux2, CompletionPcsVerifier, CompletionProof, CompletionZ31,
    ALPHA_EVAL_POW_BITS, ETA_TAU_PAD_POW_BITS, GAMMA_ZETA_POW_BITS, LAMBDA_POW_BITS,
    MAX_AFFINE_ROW_BITS, TAU_AUX_POW_BITS,
};
#[cfg(feature = "prover")]
pub use completion::{
    prove_completion, AkitaCompletionHint, AkitaCompletionProver, CompletionPcsProver,
    CompletionTimingsNs,
};
pub use error::WhiteoutProverError;
#[cfg(feature = "prover")]
pub use gaussian::{
    exp_neg_ct_to_f64, exp_neg_mantissa_shift_ct, rej1_decide_ct, rej1_decide_with_stats_ct,
    sample_gaussian_i32_vec, Rej1Outcome, BASE_SIGMA_155, MAX_GAUSSIAN_SIGMA, MIN_GAUSSIAN_SIGMA,
};
#[cfg(feature = "prover")]
pub use pad_commit::{
    commit_pad_payload, commit_pads, CommittedPadOutput, CommittedPadPayloadOutput, PadOpening,
};
pub use pad_commit::{
    receive_pad_commitment, receive_pad_payload, PadCommitmentParams, PadCommitmentSetup,
    PadSlotLocation, TwoLevelBinaryCompression, WhiteoutPadCommitment, CHALLENGE_RING_DIM,
    COMPRESSED_PAYLOAD_LEN, COMPRESSION_D1, COMPRESSION_D2, PAD_DIGITS_PER_SCALAR,
};
pub use sigma::{
    aggregation_rho_pow_bits, alpha_powers_r64, compute_aggregation_ell,
    encode_negative_binary_bit_major, eval_poly_at, mul_r64_challenge_on_rd_field,
    mul_r64_challenge_transpose_on_rd_field, r64_eval_adjoint_weights,
    sparse_challenge_to_dense_r64, sparse_challenge_to_ring, verify_sigma_transcript,
    CompiledAffineForm, CompiledProductPair, CompiledResidualQuadratic, FirstMessageCommitSetup,
    ResidualAnchorCommitment, ResidualAnchorSetup, SigmaParams, SigmaProofMessage,
    SigmaVerifierState, SigmaWitnessLayout, DEFAULT_MAX_SIGMA_ATTEMPTS, DEFAULT_REJ1_TAU,
    FIRST_MSG_IMAGE_LEN, FIRST_MSG_RANK, FIRST_MSG_RING_DIM, MAX_ATTEMPT_NONCE_TRIALS,
    QUOTIENT_THETA_LEN,
};
#[cfg(feature = "prover")]
pub use sigma::{
    mul_r64_challenge_on_rd_i8, prove_sigma, ResidualAnchorWitness, SigmaProverOutput,
};
pub use sumcheck::{
    eq_eval_le, eq_table_le, eval_suffix_eq_mle, verify_fused_sumcheck, verify_product_sumcheck,
    FusedSumcheckInstance, FusedSumcheckProof, FusedSumcheckVerification, ProductSumcheckProof,
    ProductSumcheckVerification, FUSED_SUMCHECK_POW_BITS, MAX_FUSED_SUMCHECK_VARS,
    MAX_PRODUCT_SUMCHECK_VARS, PRODUCT_SUMCHECK_POW_BITS,
};
#[cfg(feature = "prover")]
pub use sumcheck::{prove_fused_sumcheck, prove_product_sumcheck};
