//! Exact q28 arithmetic identity; selected occurrence admission lives in selected_magnetar.
/// Frozen coefficient prime, not a new selectable security profile.
pub const MODULUS: u32 = 268_433_353;
/// Full 1944th-root identity used by the selected degree-648 NTT.
pub const PRIMITIVE_ROOT_1944: u32 = 213_096_841;
/// Exclusive rejection threshold floor(2^32/q)*q; the rejected tail has 33648 words.
pub const U32_REJECTION_THRESHOLD: u64 = 4_294_933_648;
/// Exact rejection budget per coefficient.
pub const REJECTION_ATTEMPTS: usize = 256;
#[cfg(feature = "labinius-trinomial")]
pub use akita_algebra::ring::trinomial::q28::{Q28Coefficient, Q28Polynomial};
