//! Constant-time discrete Gaussian sampling and pure statistical-ZK `Rej1`.
//!
//! All secret-dependent sampling and rejection decisions execute inside
//! [`akita_constant_time::run_secret`] (enabling Arm `FEAT_DIT` on supported
//! hardware) using full-table constant-time CDT scans, branchless fixed-point
//! range reduction and polynomial evaluation for `exp(-x)`, and zero
//! secret-indexed memory accesses or secret-dependent floating-point branches.

// Precision budget for an admitted Sigma proof (66 attempts, N_priv <= 2^26).
// Each CDT has at most 100 entries. Rounding its survival probabilities,
// including the first omitted tail, costs at most 101 * 2^-193 in TV.
// Write Z_s = sum over Z of exp(-x^2/(2*s^2)). Up to 3.10 the signed
// magnitude proposal of width p accepts with probability Z_sigma / Z_p.
// Otherwise the sampler draws a uniform coset modulo S=2^m. Its two
// branches have combined normalizer S*(Z_p+1), giving acceptance
// Z_sigma / (S*(Z_p+1)). In either case the accepted mass at x is
// proportional to exp(-x^2/(2*sigma^2)). By Poisson summation Z_s is
// sqrt(2*pi)*s times a factor in [1, 1+2^-67] for s >= 1.55.
// The generator checks the lower endpoints of all proposal intervals.
// Acceptance exceeds 0.85, well above the 1/4 used for conditioning
// below. Cutting the i32 tail at 32 sigma adds less than 2^-700 to
// the target distance.
// The two Q192 exponent truncations and the Bernoulli approximation add
// less than 2^-189 per trial. Conditioning multiplies the sum by at most
// 8, giving < 2^-182 TV per returned coordinate. Rej1 adds < 2^-189 per
// attempt, including its two ln(M) divisions and the reciprocal scaling.
//
// The fast Bernoulli decision agrees with the reference outside 16 Q64
// ulps of its approximation. Conditional on every exponent, its independent
// uniform high word puts at most 33 values in that band, so p <= 33/2^64
// (< 2^-58.9). Four slots resolve the first four band lanes exactly, with
// independent low words. Masked rejection of any excess can change the
// coupled output only with probability C(2^14, 5) * p^5 < 2^-231 per batch.
// Stop the coupling at its first overflow. Under the reference process a
// batch consumes at least one trial and fewer than 4*N_priv trials occur in
// expectation, so the union bound adds less than 66 * 4 * 2^26 * 2^-231.
// In total, 66*(2^26*2^-182 + 2^-189 + 4*2^26*2^-231) < 2^-148.

use akita_constant_time::run_secret;
use rand_core::{CryptoRng, RngCore};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::error::AkitaZkProverError;

mod cdt;
mod cdt_tables;
mod exp_ct;
mod exp_tables;
#[cfg(test)]
mod exp_vectors;
mod fixed;
mod secret_rng;
use exp_ct::ber_exp_ct;
pub use exp_ct::{exp_neg_ct_to_f64, exp_neg_mantissa_shift_ct};
pub(crate) use secret_rng::SecretRng;
mod sampler;
pub(crate) use sampler::SamplerPlan;
pub use sampler::{
    sample_gaussian_i32_vec, BASE_SIGMA_155, MAX_GAUSSIAN_SIGMA, MIN_GAUSSIAN_SIGMA,
};
mod rej1;
pub use rej1::{rej1_decide_ct, rej1_decide_with_stats_ct, Rej1Outcome};
mod transport;
mod transport_tables;
pub(crate) use transport::{
    sample_head_d09_ct, transport_attempt_decide_ct, TransportWitnessPrecomp,
};
#[cfg(feature = "transport-test-support")]
#[doc(hidden)]
pub use transport::{
    transport_attempt_decide_with_coins_for_test, transport_sample_attempts_for_witness,
    transport_step_probs_q192_for_sigma,
};
#[cfg(test)]
mod bench;
#[cfg(test)]
mod tests;
