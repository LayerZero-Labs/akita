//! Whiteout Option A foundational engines:
//!
//! - [`gaussian`] (`feature = "prover"`): constant-time discrete Gaussian
//!   sampling (`σ >= 1.55`) and constant-time one-sided joint `Rej1`.
//! - [`pad_commit`]: statistically hiding pad commitment (`A_p`), hidden
//!   `R_64` cross-term row (`L`, [`akita_params::whiteout::HiddenRows::StrideZero`]),
//!   and 2-level negative-binary Ajtai compression implementing
//!   [`akita_types::zk::ImageCompression`] / [`akita_types::zk::ImageCompressor`].
//! - [`sumcheck`]: small degree-2 product sumcheck and single fused `nu`-round
//!   degree-3 sumcheck proving exact `ℓ_2` norm, structured ternary projection,
//!   affine linear claims, canonical zero-padding, and binary `[aux] ∈ {-1, 0}`
//!   in Akita's little-endian bit order.

#![warn(missing_docs)]
#![warn(unreachable_pub)]

pub mod error;
#[cfg(feature = "prover")]
pub mod gaussian;
pub mod pad_commit;
pub mod sumcheck;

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
    PadOpeningConstraints, TwoLevelBinaryCompression, WhiteoutPadCommitment, CHALLENGE_RING_DIM,
    COMPRESSED_PAYLOAD_LEN, COMPRESSION_D1, COMPRESSION_D2, PAD_DIGITS_PER_SCALAR,
};
#[cfg(feature = "prover")]
pub use sumcheck::{prove_fused_sumcheck, prove_product_sumcheck};
pub use sumcheck::{
    eq_eval_le, eq_table_le, eval_suffix_eq_mle, verify_fused_sumcheck, verify_product_sumcheck,
    FusedSumcheckInstance, FusedSumcheckProof, FusedSumcheckVerification, ProductSumcheckProof,
    ProductSumcheckVerification, FUSED_SUMCHECK_POW_BITS, MAX_FUSED_SUMCHECK_VARS,
    MAX_PRODUCT_SUMCHECK_VARS, PRODUCT_SUMCHECK_POW_BITS,
};
