//! Public statements, proofs, and utilities for the Akita ZK sumchecks.

use akita_error::AkitaError;
use akita_projection::ProjectionPlan;
use alloc::{format, vec, vec::Vec};
use jolt_field::Field;
use serde::{Deserialize, Serialize};

/// Default local 128-bit work policy PoW bits per degree-2 product sumcheck round.
pub const PRODUCT_SUMCHECK_POW_BITS: u32 = 2;

/// Default local 128-bit work policy PoW bits per degree-3 fused sumcheck round.
pub const FUSED_SUMCHECK_POW_BITS: u32 = 2;

/// Maximum admitted product sumcheck variable count (`n_prod <= 1024`).
pub const MAX_PRODUCT_SUMCHECK_VARS: usize = 10;

/// Maximum admitted fused sumcheck variable count (`nu <= 27`).
pub const MAX_FUSED_SUMCHECK_VARS: usize = 27;

mod eq;
pub(crate) use eq::eq_table_le_prefix_scaled;
pub use eq::{eq_eval_le, eq_table_le, eq_table_le_scaled, eval_suffix_eq_mle, SplitEqLe};
mod fused;
pub use fused::{
    eval_deg3_compressed, FusedSumcheckInstance, FusedSumcheckProof, FusedSumcheckVerification,
};
mod product;
pub use product::{eval_deg2_compressed, ProductSumcheckProof, ProductSumcheckVerification};
