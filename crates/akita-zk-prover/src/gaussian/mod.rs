//! Constant-time discrete Gaussian sampling and four-residue transport.
//!
//! Each attempt draws a start on 4ℤ and an independent Gaussian payload.
//! Moving by t along a witness rotation adds t to the corresponding lift
//! coefficient and t times that rotation to the payload. This preserves
//! the mask used in the first message. The final response covers every
//! coordinate, including zeros and public digits.
//!
//! The prover runs the sampler inside [`akita_constant_time::run_secret`].
//! All four residue classes use the same scans and the same number of coins.
//! Only the joint acceptance decision controls whether to try again.

// Precision per run of 32 attempts at N <= 2^27, in total variation.
//
// Payload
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
// 8. Charge 8*(101+16)*2^-193 + 2^-700 per returned coordinate.
//
// The fast Bernoulli decision agrees with the reference outside 16 Q64
// ulps of its approximation. Conditional on every exponent, its independent
// uniform high word puts at most 33 values in that band, so p <= 33/2^64
// (< 2^-58.9). Four slots resolve the first four band lanes exactly, with
// independent low words. Masked rejection of any excess can change the
// coupled output only with probability C(2^14, 5) * p^5 < 2^-231 per batch.
// Stop the coupling at its first overflow. Under the reference process a
// batch consumes at least one trial and fewer than 4*N trials occur in
// expectation. Including overflow, the payload contributes less than
// 32*2^27*(8*(101+16)*2^-193 + 2^-700 + 4*2^-231) < 2^-150.
//
// Start
// For m = c/4 the normalizer is above 2.5 (use just |m| <= 4).
// At |m| = 16 the first missing weight is exp(-128), and subsequent
// ratios are below exp(-16). Rounding 30 cumulative thresholds adds
// at most 30*2^-193. Across the run the error is bounded by
// 32*64*(2*exp(-128)/(2.5*(1-exp(-16))) + 30*2^-193) < 2^-170.
//
// Transport
// Each initial exponential has absolute error below η = 2^-189.
// Argument truncation costs < 2 Q192 ulps, the exponential < 4 and
// the final shift < 1. Products on [0,1] add at most the input errors
// plus one ulp. After j updates the ratio error is <= (1+2j)η and the
// weight error is <= (1+j+j²)η. Full sums use 43 terms, j <= 21.
// The first omitted distance is >= 86 for full sums and >= 88 on
// one-sided tails. Since h >= σ², the omitted mass is less than
// 4 exp(-(86²-1/4)/32), allowing for peak scaling. Thus each sum
// has absolute error < 43*463η + 4 exp(-(86²-1/4)/32) < 2^-174.
//
// Each sum is < 50. Taking the difference of two products and comparing
// with a scaled uniform coin incurs less than 2^-164 absolute error,
// including the Q192 products and the coin's discretization. The slope
// M*A is above 1/2 because the nearest class-zero site is within 2 of
// the peak and h <= 2σ². Either boundary can change its decision only
// on an interval of length < 2^-162. Clipping a negative threshold at
// zero cannot increase the error. The dummy coin costs at most 2^-193.
// Across 32*64 moves this gives < 2^-144, including both comparisons.
//
// Charging both prover and simulator the same bounds gives joint error
// < 2*(2^-150 + 2^-170 + 2^-144) < 2^-140 per run.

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
#[cfg(test)]
pub(crate) use exp_ct::exp_neg_ct_to_f64;
pub(crate) use exp_ct::exp_neg_mantissa_shift_ct;
pub(crate) use secret_rng::SecretRng;
mod sampler;
pub(crate) use sampler::SamplerPlan;
pub use sampler::{
    sample_gaussian_i32_vec, BASE_SIGMA_155, MAX_GAUSSIAN_SIGMA, MIN_GAUSSIAN_SIGMA,
};
#[cfg(test)]
mod tests;
pub(crate) mod transport;
