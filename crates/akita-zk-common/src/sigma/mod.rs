//! Residual relation aggregation and single-challenge $\ell_2$ $\Sigma$-protocol
//! with pure statistical-ZK one-sided `Rej1`.
//!
//! This module implements Protocol 4.2 (`wo:prot:sigma`) of the Whiteout
//! specification:
//!
//! 1. **Combine (`\rho \in \mathbb{F}_q^\ell`)**: assigns distinct nonzero
//!    binary labels `id_i` to each `ProductRow`, `AffineRow`, and scalarity row
//!    `\ct(X^{-r} P_x) = 0` (`1 <= r < 64`), reserving `0^\ell` for `\ct(g)`,
//!    draws `\rho` under Whiteout's local 128-bit PoW policy, and forms the
//!    homogeneous `R_64`-quadratic `Q_\mu(u, s)`.
//! 2. **Commit + Challenge + Staged `Rej1` Attempt Loop**: samples private
//!    Gaussian mask `y_priv ← D_\sigma^{N_priv}` (`y_pub = 0`), computes
//!    `f = opening_matrix * y`, `e0 = L y + Q_\mu(0, y)`, `e1 = L s + P_\mu((1, s), (0, y))`,
//!    binds `first_msg = (f, e0, e1, e2)` by applying the same matrix `A_fm'` to
//!    each strided slice of `Bin(first_msg)` and compressing the concatenated image
//!    to `cm(t_fm)`, queries the 1-bit work-gated `R_64`
//!    `(31, 11)` challenge `c` (`\Gamma_op <= 18`) via a non-mutating trial
//!    oracle, and evaluates constant-time `Rej1` on `z_priv = y_priv + c s_priv`
//!    before forming `z_pub = c s_pub`, the exact polynomial quotient `\theta`,
//!    and Group 1 (`[aux]`).

use akita_algebra::{CanonicalEncoding, CyclotomicRing, Field};
use akita_challenges::SparseChallenge;
use akita_error::AkitaError;
use akita_params::zk::{AkitaZkL2Plan, ResidualGeometry};
use akita_params::SisModulusProfileId;
use akita_projection::ProjectionPlan;
use akita_types::{AkitaExpandedSetup, AkitaSetupSeed};
use alloc::sync::Arc;
use alloc::{format, vec, vec::Vec};
use core::ops::Range;
use jolt_zk::masking::{
    AffineRow, PadIndex, ProductOperand, ResidualRelation, ResidualVar, ZkError,
};
use serde::{Deserialize, Serialize};

use crate::pad_commit::{
    eval_ring_mat_transpose_mle_le, eval_ring_mat_transpose_ntt, PadCommitmentSetup,
    PadSlotLocation, PreparedMatrix, TwoLevelBinaryCompression, CHALLENGE_RING_DIM,
};
use crate::sumcheck::{MAX_FUSED_SUMCHECK_VARS, MAX_PRODUCT_SUMCHECK_VARS};

/// Native ring dimension for the binding first-message matrix `A_fm`.
pub const FIRST_MSG_RING_DIM: usize = 128;

/// Module-SIS output rank for `A_fm` (`2 × R_128` -> 256 field elements, 169-bit ADPS16 SIS
/// for `{-1, 0, 1}` differences).
pub const FIRST_MSG_RANK: usize = 2;

/// Number of first-message slices for the default Q128 profile.
pub const FIRST_MSG_SLICES: usize = <crate::Q128Profile as crate::AkitaZkProfile>::FIRST_MSG_SLICES;

/// Uncompressed first-message image length for Q128.
pub const FIRST_MSG_IMAGE_LEN: usize = FIRST_MSG_SLICES * FIRST_MSG_RANK * FIRST_MSG_RING_DIM;

pub(crate) const fn slices_for_profile(profile: SisModulusProfileId) -> usize {
    match profile {
        SisModulusProfileId::Q128Offset6A23801F => FIRST_MSG_SLICES,
        SisModulusProfileId::Q64Offset59 => {
            <crate::Q64Ext2Profile as crate::AkitaZkProfile>::FIRST_MSG_SLICES
        }
        SisModulusProfileId::Q32Offset99 => 1,
    }
}

/// Transcript domain for the sliced Sigma first message and its challenges.
#[doc(hidden)]
pub const SIGMA_TRANSCRIPT_DOMAIN: &[u8] = b"akita/zk-sigma/v3";

/// Degree-62 polynomial quotient `\theta` coefficient count (`d - 1 = 63`).
pub const QUOTIENT_THETA_LEN: usize = CHALLENGE_RING_DIM - 1;

/// Maximum nonce trials per Σ-protocol attempt (`N_try = 256`, 1-bit work gate).
pub const MAX_ATTEMPT_NONCE_TRIALS: usize = 256;

/// Default maximum Σ-protocol attempts (`T_att = 66`).
pub const DEFAULT_MAX_SIGMA_ATTEMPTS: usize = 66;

/// Default Rej1 tail parameter `\tau_rej` (`sqrt(2 * 137 * ln 2) ≈ 13.78`, giving `\epsilon <= 2^-137`).
pub const DEFAULT_REJ1_TAU: f64 = 13.8;

#[doc(hidden)]
pub mod residual;
pub(crate) use residual::residual_matrix_elements;
pub use residual::{ResidualCommitment, ResidualCommitmentSetup};
mod first_message;
pub(crate) use first_message::first_message_matrix_elements;
#[doc(hidden)]
pub use first_message::FirstMessageAdjoint;
pub use first_message::FirstMessageCommitSetup;
mod challenge_lift;
pub use challenge_lift::{ChallengeLift, Label, SigmaChallenge};
mod layout;
pub use layout::{RingLayout, SigmaParams, SigmaProofMessage, SigmaWitnessLayout};
mod quadratic;
pub use quadratic::{
    aggregation_rho_pow_bits, compute_aggregation_ell, CompiledAffineForm, CompiledProductPair,
    CompiledResidualQuadratic,
};
mod ring;
pub use ring::*;
