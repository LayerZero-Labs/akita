use super::cdt_tables::{CDF_155, CDF_310, CDF_440, CDF_620};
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
fn sample_cdt_ct(table: &[U192], rng: &mut impl RngCore) -> u32 {
    let u = core::array::from_fn(|_| rng.next_u64());
    table.iter().map(|&entry| sub(u, entry).1 as u32).sum()
}

#[derive(Clone, Copy, Debug)]
pub(super) struct SamplerPlan {
    pub shift_m: u32,
    table: &'static [U192],
    pub inv_base: U256,
    pub inv_prop: U256,
}

impl SamplerPlan {
    pub(super) fn for_sigma(sigma: f64) -> Result<Self, WhiteoutProverError> {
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
    fn sample_one(&self, rng: &mut impl RngCore) -> i32 {
        let m = self.shift_m;
        loop {
            // Draw a fresh joint proposal (coset, sign, magnitude) for every
            // trial. In an IID rejection sampler the disclosed retry count
            // is independent of the returned sample, even for rounded coins.
            let coins = rng.next_u32();
            let u = (coins >> 1) & ((1u32 << m) - 1);
            let b = coins & 1;
            let c_q32 = u64::from(u) << (32 - m);
            let k = sample_cdt_ct(self.table, rng);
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
            let ok = ber_exp_ct(select(under, [0; 4], x), rng);
            let val = (i64::from(k_out) << m) - i64::from(u);
            let fits = ((val >> 31) ^ (val >> 63)) as u64;
            // Declassify only joint rejection, including the output range.
            if ok & sub([fits], [1]).1 == 1 {
                return val as i32;
            }
        }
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
    if len == 0 {
        return Ok(Vec::new());
    }

    let mut chunk_seeds = Zeroizing::new(vec![[0; 32]; len.div_ceil(SAMPLE_CHUNK_LEN)]);
    for seed in chunk_seeds.iter_mut() {
        rng.fill_bytes(seed);
    }

    run_secret(move || {
        let mut out = Zeroizing::new(vec![0i32; len]);
        let sample_chunk = |(chunk, seed): (&mut [i32], &[u8; 32])| {
            let mut local_rng = SecretRng::from_seed(seed);
            for slot in chunk {
                *slot = plan.sample_one(&mut local_rng);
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
        core::mem::take(&mut *out)
    })
    .map_err(|err| WhiteoutProverError::SecretPool(err.to_string()))
}
