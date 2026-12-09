//! Prover operations for Akita ZK sumcheck.

use akita_error::AkitaError;
use akita_projection::{Projection, TransposeEvaluator};
use akita_zk_common::sumcheck::*;
use alloc::{format, vec, vec::Vec};
use jolt_field::{CanonicalEncoding, Field};
use jolt_transcript::FieldTranscript;
use jolt_transcript::ProverTranscript;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use spongefish::Encoding;
mod fused;
mod product;
/// Cache-sized round-zero slab of 16,384 pairs (32,768 entries).
const SLAB_PAIRS: usize = 1 << 14;

/// Parallelism cutoff for folded rounds `1..nu`.
#[cfg(feature = "parallel")]
const PARALLEL_PAIR_THRESHOLD: usize = 4096;

pub use fused::prove_fused_sumcheck;
#[doc(hidden)]
pub use fused::prove_fused_sumcheck_with_weights;
pub use product::prove_product_sumcheck;
