//! Constant-time discrete Gaussian sampling and four-residue transport.
//! The prover runs the sampler inside [`akita_constant_time::run_secret`].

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
pub use exp_ct::{exp_neg_ct_to_f64, exp_neg_mantissa_shift_ct};
pub(crate) use secret_rng::SecretRng;
mod sampler;
pub(crate) use sampler::SamplerPlan;
pub use sampler::{
    sample_gaussian_i32_vec, BASE_SIGMA_155, MAX_GAUSSIAN_SIGMA, MIN_GAUSSIAN_SIGMA,
};
#[cfg(test)]
mod bench;
#[cfg(test)]
mod tests;
pub(crate) mod transport;
