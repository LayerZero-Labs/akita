//! Akita's statistical zero-knowledge prover based on Whiteout.

extern crate alloc;

pub mod backend;
pub mod completion;
pub mod error;
pub mod gaussian;
pub mod pad_commit;
mod secret;
pub mod sigma;
pub mod sumcheck;
#[doc(hidden)]
pub use secret::field_from_i64_ct;

pub use backend::*;
pub use completion::*;
pub use error::AkitaZkProverError;
pub use gaussian::*;
pub use pad_commit::*;
pub use sigma::*;
pub use sumcheck::*;
