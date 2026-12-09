//! Product sumcheck and single fused `nu`-round degree-3 sumcheck for Whiteout Option A.
//!
//! ## Bit-Order Convention (Akita Little-Endian)
//!
//! Consistent with [`akita_projection::eval_transpose_at_point`] and
//! [`akita_algebra::EqPolynomial`], all multilinear evaluation points
//! `r = [r_0, r_1, ..., r_{nu - 1}]` use **little-endian** bit order:
//! `r[0]` binds bit `0` (LSB) and `r[nu - 1]` binds bit `nu - 1` (MSB).
//!
//! ## Compile-Time Verifier Transcript Discipline
//!
//! Both [`verify_product_sumcheck`] and [`verify_fused_sumcheck`] require
//! `T: FieldTranscript<F> + CheckedTranscript`, rejecting
//! [`jolt_transcript::ShapeTranscript`] at compile time.

use akita_error::AkitaError;
use akita_projection::{eval_transpose_at_point, ProjectionPlan};
#[cfg(feature = "prover")]
use akita_projection::{Projection, TransposeEvaluator};
use alloc::{format, vec, vec::Vec};
use jolt_field::{CanonicalEncoding, Field};
#[cfg(feature = "prover")]
use jolt_transcript::ProverTranscript;
use jolt_transcript::{CheckedTranscript, FieldTranscript};
#[cfg(all(feature = "prover", feature = "parallel"))]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use spongefish::Encoding;

/// Default local 128-bit work policy PoW bits per degree-2 product sumcheck round.
pub const PRODUCT_SUMCHECK_POW_BITS: u32 = 2;

/// Default local 128-bit work policy PoW bits per degree-3 fused sumcheck round.
pub const FUSED_SUMCHECK_POW_BITS: u32 = 2;

/// Maximum admitted product sumcheck variable count (`n_prod <= 1024`).
pub const MAX_PRODUCT_SUMCHECK_VARS: usize = 10;

/// Maximum admitted fused sumcheck variable count (`nu <= 27`).
pub const MAX_FUSED_SUMCHECK_VARS: usize = 27;

/// Cache-sized round-zero slab of 16,384 pairs (32,768 entries).
#[cfg(feature = "prover")]
const SLAB_PAIRS: usize = 1 << 14;

/// Parallelism cutoff for folded rounds `1..nu`.
#[cfg(all(feature = "prover", feature = "parallel"))]
const PARALLEL_PAIR_THRESHOLD: usize = 4096;

mod eq;
pub use eq::{eq_eval_le, eq_table_le, eval_suffix_eq_mle};
pub(crate) use eq::{eq_table_le_scaled, SplitEqLe};
mod product;
#[cfg(feature = "prover")]
pub use product::prove_product_sumcheck;
pub use product::{verify_product_sumcheck, ProductSumcheckProof, ProductSumcheckVerification};
mod fused;
#[cfg(feature = "prover")]
pub use fused::prove_fused_sumcheck;
#[cfg(feature = "prover")]
pub(crate) use fused::prove_fused_sumcheck_with_weights;
pub use fused::{
    verify_fused_sumcheck, FusedSumcheckInstance, FusedSumcheckProof, FusedSumcheckVerification,
};
#[cfg(all(test, feature = "prover"))]
mod tests;
