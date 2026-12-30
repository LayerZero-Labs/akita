//! Pad commitment and Sigma challenge replay for Whiteout.
//!
//! Replay checks the challenge and its lift. Verifying an opening also
//! requires a completion proof that checks the response.

extern crate alloc;

pub mod pad_commit;
pub mod sigma;

pub use pad_commit::*;
pub use sigma::*;
