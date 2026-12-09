use super::cdt_tables::{CDF_155, CDF_310, CDF_440, CDF_620};
use super::exp_ct::BER_EXP_COIN_BYTES;
use super::fixed::{divide_pow2, mul, select, sub, Dyadic, ExactInvTwoSigmaSq, U192, U256};
use super::*;
use zeroize::Zeroizing;

/// Smallest supported Gaussian standard deviation.
pub const BASE_SIGMA_155: f64 = 1.55;

/// Minimum supported standard deviation for [`sample_gaussian_i32_vec`].
pub const MIN_GAUSSIAN_SIGMA: f64 = BASE_SIGMA_155;

pub use akita_params::whiteout::l2_plan::MAX_GAUSSIAN_SIGMA;

const SAMPLE_CHUNK_LEN: usize = 1 << 14;

#[inline]
fn sample_cdt_ct(table: &[U192], u: U192) -> u32 {
    table.iter().map(|&entry| sub(u, entry).1 as u32).sum()
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct SamplerPlan {
    pub shift_m: u32,
    table: &'static [U192],
    pub inv_base: U256,
    pub inv_prop: U256,
}

impl SamplerPlan {
    pub(crate) fn for_sigma(sigma: f64) -> Result<Self, WhiteoutProverError> {
        if !(MIN_GAUSSIAN_SIGMA..=MAX_GAUSSIAN_SIGMA).contains(&sigma) {
            return Err(WhiteoutProverError::InvalidParameters(format!(
                "gaussian sigma {sigma} must be in [{MIN_GAUSSIAN_SIGMA}, {MAX_GAUSSIAN_SIGMA}]"
            )));
        }
        let mut base = Dyadic::positive(sigma)?;
        let mut shift_m = 0;
        while !base.cmp_hundredths(620).is_lt() {
            base.exp -= 1;
            shift_m += 1;
        }
        let inv_base = ExactInvTwoSigmaSq::from_f64(sigma)?.base_q256(shift_m);
        let (table, inv_prop) = if sigma.to_bits() == BASE_SIGMA_155.to_bits() {
            (&CDF_155[..], inv_base)
        } else {
            let (width, table) = if !base.cmp_hundredths(310).is_gt() {
                (310u128, &CDF_310[..])
            } else if !base.cmp_hundredths(440).is_gt() {
                (440, &CDF_440[..])
            } else {
                (620, &CDF_620[..])
            };
            (
                table,
                divide_pow2(10000, 2 * width * width, 256).expect("proposal reciprocal fits Q256"),
            )
        };
        debug_assert_eq!(sub(inv_base, inv_prop).1, 0);
        Ok(Self {
            shift_m,
            table,
            inv_base,
            inv_prop,
        })
    }

    #[inline]
    fn sample_one(&self, rng: &mut SecretRng, coins: &mut [u8; 28 + BER_EXP_COIN_BYTES]) -> i32 {
        let m = self.shift_m;
        loop {
            // Draw a fresh joint proposal (coset, sign, magnitude) for every
            // trial. In an IID rejection sampler the disclosed retry count
            // is independent of the returned sample, even for rounded coins.
            rng.fill_bytes(coins);
            let (proposal, ber_coins) = coins.split_at(28);
            let bits = u32::from_le_bytes(proposal[..4].try_into().expect("proposal word"));
            let cdt_words = proposal[4..].as_chunks::<8>().0;
            let cdt_coin = core::array::from_fn(|i| u64::from_le_bytes(cdt_words[i]));
            let u = (bits >> 1) & ((1u32 << m) - 1);
            let b = bits & 1;
            let c_q32 = u64::from(u) << (32 - m);
            let k = sample_cdt_ct(self.table, cdt_coin);
            let k_out = ((0i32.wrapping_sub(b as i32)) & (2 * k as i32)) - k as i32 + b as i32;

            let b_mask = 0u64.wrapping_sub(u64::from(b));
            let one_minus_c = (1u64 << 32) - c_q32;
            let frac_q32 = c_q32 ^ ((c_q32 ^ one_minus_c) & b_mask);
            let dist_q32 = (u64::from(k) << 32) + frac_q32;
            let dist_sq = u128::from(dist_q32) * u128::from(dist_q32);

            // The two Q256 reciprocals have absolute error below 2^-256.
            // Keep Q192 after squaring the exact Q32 distance.
            let t = mul::<2, 4, 6>([dist_sq as u64, (dist_sq >> 64) as u64], self.inv_base);
            let p = mul::<1, 4, 5>([u64::from(k).pow(2)], self.inv_prop);
            let (x, under) = sub([t[2], t[3], t[4], t[5]], [p[1], p[2], p[3], p[4]]);
            let ok = ber_exp_ct(
                select(under, [0; 4], x),
                ber_coins.try_into().expect("Bernoulli coins"),
            );
            let val = (i64::from(k_out) << m) - i64::from(u);
            let fits = ((val >> 31) ^ (val >> 63)) as u64;
            // Declassify only joint rejection, including the output range.
            if ok & sub([fits], [1]).1 == 1 {
                return val as i32;
            }
        }
    }

    pub(crate) fn sample_into<R: RngCore + CryptoRng>(
        &self,
        out: &mut [i32],
        rng: &mut R,
    ) -> Result<(), WhiteoutProverError> {
        let mut chunk_seeds = Zeroizing::new(vec![[0; 32]; out.len().div_ceil(SAMPLE_CHUNK_LEN)]);
        for seed in chunk_seeds.iter_mut() {
            rng.fill_bytes(seed);
        }
        run_secret(|| {
            let sample_chunk = |(chunk, seed): (&mut [i32], &[u8; 32])| {
                let mut local_rng = SecretRng::from_seed(seed);
                let mut coins = Zeroizing::new([0; 28 + BER_EXP_COIN_BYTES]);
                for slot in chunk {
                    *slot = self.sample_one(&mut local_rng, &mut coins);
                }
            };
            #[cfg(feature = "parallel")]
            out.par_chunks_mut(SAMPLE_CHUNK_LEN)
                .zip(chunk_seeds.par_iter())
                .for_each(sample_chunk);
            #[cfg(not(feature = "parallel"))]
            out.chunks_mut(SAMPLE_CHUNK_LEN)
                .zip(chunk_seeds.iter())
                .for_each(sample_chunk);
        })
        .map_err(|err| WhiteoutProverError::SecretPool(err.to_string()))
    }
}

/// Sample independent coordinates from the centered discrete Gaussian.
/// All proposal and rejection arithmetic runs in the secret-work pool.
///
/// # Errors
///
/// Returns an error for an unsupported width or an unavailable secret-work pool.
pub fn sample_gaussian_i32_vec<R: RngCore + CryptoRng>(
    len: usize,
    sigma: f64,
    rng: &mut R,
) -> Result<Vec<i32>, WhiteoutProverError> {
    let plan = SamplerPlan::for_sigma(sigma)?;
    let mut out = Zeroizing::new(vec![0i32; len]);
    plan.sample_into(&mut out, rng)?;
    Ok(core::mem::take(&mut *out))
}
