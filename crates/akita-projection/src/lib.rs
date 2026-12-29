//! Akita's structured ternary integer projection stack.
//!
//! This crate provides projections over Akita's Q64 and Q128 production primes.
//!
//! - [`ProjectionPlan`]: O(1) pre-certified exact-rational topology planner
//!   supporting power-of-two domains with `nu_z ∈ 10..=30` (to `34` at
//!   modulus `Q128` through a 4-layer topology), in a four-group or a
//!   twelve-group [`ProjectionLayout`], with 136-bit
//!   integer-lift soundness and deterministic layer-by-layer `i64` bounds.
//! - [`project_and_l2_sq_i32`]: forward pass directly on raw `&[i32]` inputs
//!   fused with exact `B_z = sum z_a^2`.
//! - [`TransposeEvaluator`], [`eval_transpose_slab`], and
//!   [`eval_transpose_at_point`]: streaming transpose evaluation for fused
//!   sumchecks and verifier point evaluation in Akita's little-endian
//!   multilinear bit order. The verifier avoids allocating a full-domain vector.
//! - [`ProjectionInput`] and [`Projection::project_input`]: the forward pass
//!   over a reader that supplies runs of whole fibers and its own summary of
//!   them; [`transpose::TransposeFolds`]: `MLE(Pi^T lambda)` on aligned blocks
//!   as a sumcheck binds the low variables.
//! - [`ProjectionResponse`]: canonical minimal-width packed `(y_Pi, B_z)` codec
//!   with fail-fast integer bound checks, and [`ProjectionImage`], the same
//!   codec for the image `y_Pi` alone.
//!
//! The projection construction, `fastbool-params` exact-rational certifier,
//! and streaming SIMD selector contraction come from Quang Dao's
//! [FastBool: Efficient Booleanity Checking via Structured Modular Projections].
//! [Projection Certificates] formalizes projection soundness and completeness in Lean.
//!
//! SHAKE128 derives a key for each layer from the projection seed and layer
//! parameters. ChaCha12 expands that key into selector bytes, and projection
//! soundness assumes ChaCha12 is a secure pseudorandom generator for those bytes.
//!
//! The crate uses the Rust standard library. The default `simd` feature enables
//! NEON, AVX2, and AVX-512 kernels on supported CPUs. The portable backend is
//! always available. The optional `parallel` feature enables SIMD and Rayon
//! parallelism for core sampling, selector expansion, and the prover's forward
//! and transpose passes. [`eval_transpose_at_point`], the verifier's
//! evaluator, runs the portable kernels in every build, across Rayon workers
//! only with `verifier-parallel`, which `akita-types`' `parallel` turns on.
//!
//! [FastBool: Efficient Booleanity Checking via Structured Modular Projections]: https://github.com/quangvdao/fast-bool
//! [Projection Certificates]: https://github.com/quangvdao/projection-certificates

#![warn(missing_docs)]
#![warn(unreachable_pub)]

mod arith;
pub mod codec;
pub mod core;
pub mod forward;
pub mod kernels;
pub mod plan;
pub mod transpose;

pub use codec::{ProjectionImage, ProjectionResponse};
pub use core::{
    selector_coefficient, Projection, TernaryCore, CORE_DOMAIN_TAG, PROJECTION_CHACHA_ROUNDS,
};
pub use forward::{project_and_l2_sq_i32, ProjectionInput};
pub use kernels::Backend;
pub use plan::{
    CertifiedTopology, HonestCapTier, ProjectionLayout, ProjectionPlan, CAP_MULT_SHIFT,
    CERTIFIED_SOUNDNESS_BITS, FOUR_LAYER_MAX_NU_Z, FOUR_LAYER_MIN_NU_Z, HALF_Q128,
    MAX_HONEST_ABORT_BITS, MAX_LAYERS, MAX_NU_Z, MIN_NU_Z, Q128_MODULUS, Q64_MODULUS, RHO_LB_SHIFT,
    THREE_LAYER_MIN_NU_Z, TOPOLOGY_2L_12X_15_14, TOPOLOGY_2L_4X_43_40, TOPOLOGY_3L_12X_15_16_14,
    TOPOLOGY_3L_4X_43_43_40, TOPOLOGY_4L_12X_15_18_18_14, TOPOLOGY_4L_12X_15_22_22_14,
    TOPOLOGY_4L_4X_43_43_43_40, TOPOLOGY_5L_12X_15_18_18_18_14, TOPOLOGY_6L_12X_15_22_22_22_22_14,
};
pub use transpose::{eval_transpose_at_point, eval_transpose_slab, TransposeEvaluator};
