//! Transcript-grinding replay.

#[path = "transcript_grinding/masked.rs"]
mod masked;
#[path = "transcript_grinding/replay.rs"]
mod replay;
#[cfg(feature = "prover")]
pub use masked::MaskedProverChannel;
pub use masked::MaskedVerifierChannel;
pub use replay::{
    grinding_sumcheck_body_site, CountingGrinding, FoldResponseReplay, GrindingReplay,
    GrindingSumcheckVerifier, PendingEof, ProofAcceptance, VerifierGrinding,
    VerifierGrindingChannel,
};
#[cfg(feature = "prover")]
pub use replay::{GrindingSumcheckProver, ProverGrinding, ProverGrindingChannel};
