//! Public data and deterministic arithmetic shared by the Akita ZK engines.
//!
//! The tail is everything after the cut in the masked opening. It consists of
//! the Sigma-protocol and the completion proof.

extern crate alloc;

pub mod backend;
pub mod completion;
pub mod pad_commit;
mod profile;
pub use profile::{AkitaZkProfile, Q128Profile, Q64Ext2Profile};
pub mod sigma;
pub mod sumcheck;
#[cfg(feature = "std")]
pub mod zk_schedule_manifest;

pub use backend::*;
pub use completion::*;
pub use pad_commit::*;
pub use sigma::*;
pub use sumcheck::*;
#[cfg(feature = "std")]
pub use zk_schedule_manifest::{
    compute_zk_tail_digest, AkitaZkScheduleManifest, ZkTailManifestEntry,
};
