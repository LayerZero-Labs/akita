//! Residual relation aggregation and single-challenge $\ell_2$ $\Sigma$-protocol
//! with pure statistical-ZK one-sided `Rej1`.
//!
//! This module implements Protocol 4.2 (`wo:prot:sigma`) of the Whiteout
//! specification:
//!
//! 1. **Combine (`\rho \in \mathbb{F}_q^\ell`)**: assigns distinct nonzero
//!    binary labels to every `ProductRow`, `AffineRow`, and scalarity row
//!    `\ct(X^{-r} P_x) = 0` (`1 <= r < 64`), reserving `0^\ell` for `\ct(g)`,
//!    draws `\rho` under Whiteout's local 128-bit PoW policy, and forms the
//!    homogeneous `R_64`-quadratic `Q_\mu(u, s)`.
//! 2. **Commit + Challenge + Staged `Rej1` Attempt Loop**: samples private
//!    Gaussian mask `y_priv ← D_\sigma^{N_priv}` (`y_pub = 0`), computes
//!    `f = N y`, `E_0 = L y + Q_\mu(0, y)`, `E_1 = L s + B_\mu((1, s), (0, y))`,
//!    binds `V = (f, E_0, E_1, h)` via `t_D = A_D Bin(V)` and its 2-level
//!    binary compression `cm(t_D)`, queries the 1-bit work-gated `R_64`
//!    `(31, 11)` challenge `c` (`\Gamma_op <= 18`) via a non-mutating trial
//!    oracle, and evaluates constant-time `Rej1` on `z_priv = y_priv + c s_priv`
//!    before forming `z_pub = c s_pub`, the exact polynomial quotient `\theta`,
//!    and Group 1 (`[aux]`).

use akita_algebra::{CanonicalEncoding, CyclotomicRing, Field};
#[cfg(feature = "prover")]
use akita_challenges::sample_challenge_ct;
use akita_challenges::{
    sample_indexed_challenges_from_seed, OperatorNormRejection, SparseChallenge,
    D64_SELECTIVE_L2_CHALLENGE_CONFIG,
};
use akita_error::AkitaError;
use akita_params::whiteout::{ResidualGeometry, WhiteoutL2Plan};
use akita_projection::ProjectionPlan;
#[cfg(feature = "prover")]
use akita_types::zk::ImageCompressor;
use akita_types::{AkitaExpandedSetup, AkitaSetupSeed};
use alloc::sync::Arc;
use alloc::{boxed::Box, format, vec, vec::Vec};
use core::ops::Range;
#[cfg(feature = "prover")]
use jolt_transcript::{ChallengeCodec, ProverTranscript};
use jolt_transcript::{CheckedTranscript, FieldTranscript};
#[cfg(feature = "prover")]
use rand_core::{CryptoRng, RngCore};
use serde::{Deserialize, Serialize};
use spongefish::Encoding;
#[cfg(feature = "prover")]
use zeroize::Zeroizing;

#[cfg(feature = "prover")]
use crate::error::WhiteoutProverError;
#[cfg(feature = "prover")]
use crate::gaussian::{rej1_decide_with_stats_ct, sample_gaussian_i32_vec};
#[cfg(not(feature = "prover"))]
use crate::pad_commit::eval_ring_mat_transpose;
use crate::pad_commit::{
    eval_ring_mat_transpose_mle_le, PadCommitmentSetup, PadSlotLocation, TwoLevelBinaryCompression,
    CHALLENGE_RING_DIM, COMPRESSED_PAYLOAD_LEN,
};
#[cfg(feature = "prover")]
use crate::pad_commit::{
    eval_ring_mat_transpose_ntt, PadOpening, PreparedMatrix, PAD_DIGITS_PER_SCALAR,
};
use crate::sumcheck::{MAX_FUSED_SUMCHECK_VARS, MAX_PRODUCT_SUMCHECK_VARS};
use jolt_zk::masking::{
    AffineRow, PadIndex, ProductOperand, ResidualRelation, ResidualVar, ZkError,
};

/// Native ring dimension for the binding first-message matrix `A_D`.
pub const FIRST_MSG_RING_DIM: usize = 128;

/// Module-SIS output rank for `A_D` (`2 × R_128` -> 256 field elements, 169-bit ADPS16 SIS
/// for `{-1, 0, 1}` differences).
pub const FIRST_MSG_RANK: usize = 2;

/// Uncompressed output length of `t_D = A_D Bin(V)` (`2 * 128 = 256` field elements).
pub const FIRST_MSG_IMAGE_LEN: usize = FIRST_MSG_RANK * FIRST_MSG_RING_DIM;

/// Degree-62 polynomial quotient `\theta` coefficient count (`d - 1 = 63`).
pub const QUOTIENT_THETA_LEN: usize = CHALLENGE_RING_DIM - 1;

/// Maximum nonce trials per Σ-protocol attempt (`N_try = 256`, 1-bit work gate).
pub const MAX_ATTEMPT_NONCE_TRIALS: usize = 256;

/// Default maximum Σ-protocol attempts (`T_att = 66`).
pub const DEFAULT_MAX_SIGMA_ATTEMPTS: usize = 66;

/// Default Rej1 tail parameter `\tau_rej` (`sqrt(2 * 137 * ln 2) ≈ 13.78`, giving `\epsilon <= 2^-137`).
pub const DEFAULT_REJ1_TAU: f64 = 13.8;

mod anchor;
#[cfg(feature = "prover")]
pub use anchor::ResidualAnchorWitness;
pub use anchor::{ResidualAnchorCommitment, ResidualAnchorSetup};
mod first_message;
pub(crate) use anchor::anchor_matrix_elements;
pub(crate) use first_message::first_message_matrix_elements;
pub use first_message::FirstMessageCommitSetup;
mod ring;
#[cfg(feature = "prover")]
use ring::add_unreduced_r64_poly_mul;
#[cfg(feature = "prover")]
pub use ring::mul_r64_challenge_on_rd_i8;
pub use ring::{
    alpha_powers_r64, encode_negative_binary_bit_major, eval_poly_at,
    mul_r64_challenge_on_rd_field, mul_r64_challenge_transpose_on_rd_field,
    r64_eval_adjoint_weights, sparse_challenge_to_dense_r64, sparse_challenge_to_ring,
};
mod layout;
pub use layout::{SigmaParams, SigmaProofMessage, SigmaWitnessLayout};
mod quadratic;
#[cfg(feature = "prover")]
use quadratic::eval_lambda_tot_r64;
pub use quadratic::{
    aggregation_rho_pow_bits, compute_aggregation_ell, CompiledAffineForm, CompiledProductPair,
    CompiledResidualQuadratic,
};
#[cfg(feature = "prover")]
pub(crate) use quadratic::{eval_anchor_mle_r64_i32, eval_pair_xy_r64, PadRingValues};
#[cfg(feature = "prover")]
mod prover;
#[cfg(feature = "prover")]
pub use prover::{prove_sigma, SigmaProverOutput};
mod verifier;
pub use verifier::{verify_sigma_transcript, SigmaVerifierState};
#[cfg(all(test, feature = "prover"))]
mod tests;
