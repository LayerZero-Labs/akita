//! Constant-time discrete Gaussian sampling and pure statistical-ZK `Rej1`.
//!
//! All secret-dependent sampling and rejection decisions execute inside
//! [`akita_constant_time::run_secret`] (enabling Arm `FEAT_DIT` on supported
//! hardware) using full-table constant-time CDT scans, branchless fixed-point
//! range reduction and polynomial evaluation for `exp(-x)`, and zero
//! secret-indexed memory accesses or secret-dependent floating-point branches.

use akita_constant_time::run_secret;
use rand_chacha::ChaCha20Rng;
use rand_core::{CryptoRng, RngCore, SeedableRng};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::error::WhiteoutProverError;

mod exp_ct;
use exp_ct::{
    ber_exp_ct, ct_ge_u128, ct_le_u128, ct_le_u32, ct_lt_u128, ct_max_u32, ct_select_u128,
    mul_u128_u64_shr64, ONE_Q64,
};
pub use exp_ct::{exp_neg_ct_to_f64, exp_neg_mantissa_shift_ct};
mod sampler;
pub use sampler::{
    sample_gaussian_i32_vec, BASE_SIGMA_155, MAX_GAUSSIAN_SIGMA, MIN_GAUSSIAN_SIGMA,
};
mod rej1;
pub use rej1::{rej1_decide_ct, rej1_decide_with_stats_ct, Rej1Outcome};
#[cfg(test)]
mod tests;
