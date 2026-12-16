//! The Whiteout Σ-protocol aggregates residual rows into an R₆₄ quadratic.
//! The prover commits to a first message computed from the invariant mask
//! y = z₀ − c₀s. A work-gated uniform label determines the residue of each
//! lift coefficient. Transport preserves y while moving (c₀, z₀) to (c, z).
//! The verifier checks the lift and binds it before the completion challenges.

use akita_algebra::{CanonicalEncoding, CyclotomicRing, Field};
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
pub const SIGMA_TRANSCRIPT_DOMAIN: &[u8] = b"akita/zk-sigma/v4";

/// Degree-62 polynomial quotient `\theta` coefficient count (`d - 1 = 63`).
pub const QUOTIENT_THETA_LEN: usize = CHALLENGE_RING_DIM - 1;

pub use akita_params::zk::transport::{DEFAULT_MAX_SIGMA_ATTEMPTS, MAX_ATTEMPT_NONCE_TRIALS};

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
