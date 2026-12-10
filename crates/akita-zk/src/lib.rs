//! Akita's statistical zero-knowledge polynomial commitments based on Whiteout.

pub mod backend;
pub use akita_zk_common::{AkitaZkProfile, Q128Profile, Q64Ext2Profile};

pub mod completion {
    //! Clear completion proof and engines.
    pub use akita_zk_common::completion::*;
    #[cfg(feature = "prover")]
    pub use akita_zk_prover::completion::*;
    pub use akita_zk_verifier::completion::*;
}

pub mod pad_commit {
    //! Hiding pad commitment types and engines.
    pub use akita_zk_common::pad_commit::*;
    #[cfg(feature = "prover")]
    pub use akita_zk_prover::pad_commit::*;
    pub use akita_zk_verifier::pad_commit::*;
}

pub mod sigma {
    //! Whiteout Σ-protocol types and engines.
    pub use akita_zk_common::sigma::*;
    #[cfg(feature = "prover")]
    pub use akita_zk_prover::sigma::*;
    pub use akita_zk_verifier::sigma::*;
}

pub mod sumcheck {
    //! Product and fused sumcheck types and engines.
    pub use akita_zk_common::sumcheck::*;
    #[cfg(feature = "prover")]
    pub use akita_zk_prover::sumcheck::*;
    pub use akita_zk_verifier::sumcheck::*;
}

#[cfg(feature = "std")]
pub use akita_zk_common::zk_schedule_manifest;
#[cfg(feature = "std")]
pub use akita_zk_common::{compute_zk_tail_digest, AkitaZkScheduleManifest, ZkTailManifestEntry};
#[cfg(feature = "prover")]
pub use akita_zk_prover::{error, gaussian, AkitaZkProverError};
#[cfg(feature = "prover")]
pub use gaussian::*;

pub use backend::*;
pub use completion::*;
pub use pad_commit::*;
pub use sigma::*;
pub use sumcheck::*;
