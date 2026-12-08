//! Structured ternary integer projections, exact-rational certificates, and
//! transpose evaluators for Whiteout Option A.
//!
//! This crate provides the complete projection stack over Akita's 128-bit
//! production prime `Q128Offset6A23801F`:
//!
//! - [`ProjectionPlan`]: O(1) pre-certified exact-rational topology planner
//!   supporting arbitrary power-of-two domains `nu_z ∈ 10..=26` (`FB 4g × (43, 43, 40)`
//!   for `nu_z >= 14` and `FB 4g × (43, 40)` for `nu_z ∈ 10..=13`) with
//!   136-bit integer-lift soundness and deterministic layer-by-layer `i64`
//!   non-overflow certification.
//! - [`project_and_l2_sq_i32`]: SIMD-accelerated (`NEON`, `AVX2`, `AVX-512`,
//!   plus portable `no_std` fallback) and optionally Rayon-parallel forward
//!   pass directly on raw `&[i32]` inputs fused with exact `B_z = sum z_a^2`.
//! - [`TransposeEvaluator`], [`eval_transpose_slab`], and
//!   [`eval_transpose_at_point`]: zero-`O(2^nu_z)` streaming transpose evaluator
//!   for fused sumchecks and sub-millisecond verifier tensor evaluation in
//!   Akita's little-endian multilinear bit order.
//! - [`ProjectionResponse`]: canonical minimal-width packed `(y_Pi, B_z)` codec
//!   with fail-fast integer bound checks.
//!
//! With `default-features = false`, the crate compiles under `#![no_std]` + `alloc`.

#![cfg_attr(not(feature = "std"), no_std)]
#![warn(missing_docs)]
#![warn(unreachable_pub)]

extern crate alloc;

mod arith;
pub mod codec;
pub mod core;
pub mod forward;
pub mod kernels;
pub mod plan;
pub mod transpose;

pub use codec::ProjectionResponse;
pub use core::{selector_coefficient, Projection, TernaryCore, CORE_DOMAIN_TAG};
pub use forward::project_and_l2_sq_i32;
pub use kernels::Backend;
pub use plan::{
    CertifiedTopology, HonestCapTier, ProjectionPlan, CAP_MULT_SHIFT, CERTIFIED_SOUNDNESS_BITS,
    HALF_Q128, MAX_HONEST_ABORT_BITS, MAX_LAYERS, MAX_NU_Z, MIN_NU_Z, Q128_MODULUS, RHO_LB_SHIFT,
    THREE_LAYER_MIN_NU_Z, TOPOLOGY_2L_4X_43_40, TOPOLOGY_3L_4X_43_43_40,
};
pub use transpose::{eval_transpose_at_point, eval_transpose_slab, TransposeEvaluator};
