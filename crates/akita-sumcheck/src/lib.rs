//! Generic sumcheck proof types, traits, and transcript drivers.
//!
//! This crate owns only protocol-independent sumcheck machinery. Akita-specific
//! stage provers, verifier instances, and two-round-prefix skip proofs stay in
//! the PCS protocol crate until their role-specific APIs are split.

mod accum;
mod compact_fold;
mod proof_stream;
mod single;
mod traits;
mod types;

pub use akita_algebra::poly::{fold_evals_in_place, multilinear_eval};

pub use accum::reduce_signed_accum;
pub use compact_fold::CompactPairFoldLut;
pub use proof_stream::{
    prove_eq_factored_sumcheck, prove_eq_factored_sumcheck_core, prove_sumcheck,
    prove_sumcheck_core, verify_eq_factored_sumcheck, verify_eq_factored_sumcheck_rounds,
    verify_eq_factored_sumcheck_rounds_core, verify_sumcheck, verify_sumcheck_rounds,
    verify_sumcheck_rounds_core, SumcheckProverChannel, SumcheckRole, SumcheckRoundResult,
    SumcheckShape, SumcheckTransport, SumcheckVerifierChannel,
};
pub use single::advance_eq_factored_claim;
pub use traits::{
    EqFactoredSumcheckInstanceProver, EqFactoredSumcheckKernel, InfallibleEqFactoredSumcheck,
    InfallibleSumcheck, SumcheckInstanceProver, SumcheckInstanceVerifier, SumcheckKernel,
};
pub use types::{
    uniform_sumcheck_shape, EqFactoredSumcheckProof, EqFactoredSumcheckProofShape, SumcheckProof,
    SumcheckProofShape,
};
