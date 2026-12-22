use super::cdt::{CdtKernel, CdtView};
use super::cdt_tables::PROPOSALS;
use super::exp_ct::{ber_exp_fast, ber_exp_packed};
use super::fixed::{divide_pow2, mul, select, sub, Dyadic, ExactInvTwoSigmaSq, U256};
use super::*;
use std::time::Instant;
use zeroize::Zeroizing;

/// Smallest supported Gaussian standard deviation.
pub const BASE_SIGMA_155: f64 = 1.55;

/// Minimum supported standard deviation for [`sample_gaussian_i32_vec`].
pub const MIN_GAUSSIAN_SIGMA: f64 = BASE_SIGMA_155;

/// Maximum width of the standalone payload sampler.
pub const MAX_GAUSSIAN_SIGMA: f64 = (1u64 << 26) as f64;

const SAMPLE_CHUNK_LEN: usize = 1 << 14;
const FAST_COIN_BYTES: usize = 36;
const FALLBACK_SLOTS: usize = 4;
const RESERVE_BYTES: usize = FALLBACK_SLOTS * 48;

struct SamplerScratch {
    coins: Zeroizing<Vec<u8>>,
    magnitudes: Zeroizing<Vec<u32>>,
    lanes: Zeroizing<Vec<[u64; 3]>>,
}

impl SamplerScratch {
    fn new(len: usize) -> Self {
        Self {
            coins: Zeroizing::new(vec![0; len * FAST_COIN_BYTES + RESERVE_BYTES]),
            magnitudes: Zeroizing::new(vec![0; len]),
            lanes: Zeroizing::new(vec![[0; 3]; len]),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SamplerTimings {
    pub coins_ns: u64,
    pub cdt_ns: u64,
    pub exp_ns: u64,
    #[cfg(test)]
    pub trials: usize,
}

impl SamplerTimings {
    pub(crate) fn merge(self, next: Self) -> Self {
        Self {
            coins_ns: self.coins_ns + next.coins_ns,
            cdt_ns: self.cdt_ns + next.cdt_ns,
            exp_ns: self.exp_ns + next.exp_ns,
            #[cfg(test)]
            trials: self.trials + next.trials,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct SamplerPlan {
    pub shift_m: u32,
    table: CdtView,
    cdt: CdtKernel,
    positive_offset: u32,
    pub inv_base: U256,
    pub inv_prop: U256,
}

impl SamplerPlan {
    pub(crate) fn for_sigma(sigma: f64) -> Result<Self, AkitaZkProverError> {
        if !(MIN_GAUSSIAN_SIGMA..=MAX_GAUSSIAN_SIGMA).contains(&sigma) {
            return Err(AkitaZkProverError::InvalidParameters(format!(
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
        // Public exact comparisons keep the proposal at least as wide as
        // the target, even for a binary64 just above a decimal boundary.
        let &(width, table) = PROPOSALS
            .iter()
            .find(|&&(width, _)| sigma == BASE_SIGMA_155 || !base.cmp_hundredths(width).is_gt())
            .expect("proposal grid covers the reduced width");
        let inv_prop = if width == 155 {
            inv_base
        } else {
            divide_pow2(10000, 2 * u128::from(width).pow(2), 256)
                .expect("proposal reciprocal fits Q256")
        };
        let positive_offset = u32::from(width > 310);
        debug_assert!(positive_offset == 1 || shift_m == 0);
        debug_assert_eq!(sub(inv_base, inv_prop).1, 0);
        Ok(Self {
            shift_m,
            table,
            cdt: CdtKernel::detect(),
            positive_offset,
            inv_base,
            inv_prop,
        })
    }

    #[inline]
    fn proposal(&self, bits: u32, k: u32) -> (i32, u64, U256) {
        let m = self.shift_m;
        let u = (bits >> 1) & ((1u32 << m) - 1);
        let b = bits & 1;
        let c_q32 = u64::from(u) << (32 - m);
        // At small widths the CDT samples |D_prop|. Both signs of zero
        // map to zero and the target distance is k for either sign.
        // With cosets the two branches cover -k*S-u and (k+1)*S-u
        // exactly once each, for S=2^m and u in 0..S.
        let k_out = ((0i32.wrapping_sub(b as i32)) & (2 * k as i32)) - k as i32
            + (b & self.positive_offset) as i32;

        let b_mask = 0u64.wrapping_sub(u64::from(b));
        let positive_frac = (u64::from(self.positive_offset) << 32) - c_q32;
        let frac_q32 = c_q32 ^ ((c_q32 ^ positive_frac) & b_mask);
        let dist_q32 = (u64::from(k) << 32) + frac_q32;
        let dist_sq = u128::from(dist_q32) * u128::from(dist_q32);

        // The two Q256 reciprocals have absolute error below 2^-256.
        // Keep Q192 after squaring the exact Q32 distance.
        let t = mul::<2, 4, 6>([dist_sq as u64, (dist_sq >> 64) as u64], self.inv_base);
        let p = mul::<1, 4, 5>([u64::from(k).pow(2)], self.inv_prop);
        let (x, under) = sub([t[2], t[3], t[4], t[5]], [p[1], p[2], p[3], p[4]]);
        let val = (i64::from(k_out) << m) - i64::from(u);
        let fits = ((val >> 31) ^ (val >> 63)) as u64;
        (val as i32, sub([fits], [1]).1, select(under, [0; 4], x))
    }

    fn sample_chunk(
        &self,
        scratch: &mut SamplerScratch,
        mut chunk: &mut [i32],
        seed: &[u8; 32],
    ) -> SamplerTimings {
        let mut rng = SecretRng::from_seed(seed);
        let mut timings = SamplerTimings::default();
        while !chunk.is_empty() {
            let n = chunk.len();
            #[cfg(test)]
            {
                timings.trials += n;
            }
            let start = Instant::now();
            let coins = &mut scratch.coins[..n * FAST_COIN_BYTES + RESERVE_BYTES];
            rng.fill_bytes(coins);
            timings.coins_ns += start.elapsed().as_nanos() as u64;
            let (coins, reserve) = coins.split_at(n * FAST_COIN_BYTES);
            let coins = coins.as_chunks::<FAST_COIN_BYTES>().0;
            let start = Instant::now();
            let magnitudes = &mut scratch.magnitudes[..n];
            self.cdt.sample_many(self.table, coins, magnitudes);
            timings.cdt_ns += start.elapsed().as_nanos() as u64;

            let start = Instant::now();
            let mut fallback = FallbackBatch::default();
            let fallback_slots = FALLBACK_SLOTS.min(n);
            let lanes = &mut scratch.lanes[..n];
            for ((lane, coin), &magnitude) in lanes.iter_mut().zip(coins).zip(magnitudes.iter()) {
                let bits = u32::from_le_bytes(coin[..4].try_into().expect("proposal word"));
                let hi = u64::from_le_bytes(coin[28..].try_into().expect("fast Bernoulli word"));
                let (value, fits, x) = self.proposal(bits, magnitude);
                let (accept, band) = ber_exp_fast(x, hi);
                let rank = fallback.gather(fallback_slots, band, bits, magnitude, hi);
                *lane = [value as u64, (fits << 2) | (band << 1) | accept, rank];
            }
            let decisions =
                fallback.decisions(self, &reserve.as_chunks::<48>().0[..fallback_slots]);
            for [_, flags, rank] in lanes.iter_mut() {
                let fit = *flags >> 2;
                let band = (*flags >> 1) & 1;
                let fast = *flags & 1;
                *flags = fit & fallback_decision(fast, band, *rank, &decisions);
            }
            timings.exp_ns += start.elapsed().as_nanos() as u64;

            // As in the scalar rejection sampler, declassify only the joint
            // acceptance decision. The overflow bit is never disclosed.
            let mut accepted = 0;
            for &[value, accept, _] in lanes.iter() {
                if accept == 1 {
                    chunk[accepted] = value as i32;
                    accepted += 1;
                }
            }
            chunk = &mut chunk[accepted..];
        }
        timings
    }

    pub(crate) fn sample_into<R: RngCore + CryptoRng>(
        &self,
        out: &mut [i32],
        rng: &mut R,
    ) -> Result<SamplerTimings, AkitaZkProverError> {
        let mut chunk_seeds = Zeroizing::new(vec![[0; 32]; out.len().div_ceil(SAMPLE_CHUNK_LEN)]);
        for seed in chunk_seeds.iter_mut() {
            rng.fill_bytes(seed);
        }
        run_secret(|| {
            let scratch_len = out.len().min(SAMPLE_CHUNK_LEN);
            #[cfg(feature = "parallel")]
            {
                // Rayon initializes scratch per job. Bound splitting so each
                // job can reuse its buffers across multiple seeded chunks.
                let jobs = rayon::current_num_threads().next_power_of_two();
                let chunks_per_job = (chunk_seeds.len() / jobs).max(1);
                out.par_chunks_mut(SAMPLE_CHUNK_LEN)
                    .zip(chunk_seeds.par_iter())
                    .with_min_len(chunks_per_job)
                    .map_init(
                        || SamplerScratch::new(scratch_len),
                        |scratch, (chunk, seed)| self.sample_chunk(scratch, chunk, seed),
                    )
                    .reduce(SamplerTimings::default, SamplerTimings::merge)
            }
            #[cfg(not(feature = "parallel"))]
            {
                let mut scratch = SamplerScratch::new(scratch_len);
                out.chunks_mut(SAMPLE_CHUNK_LEN)
                    .zip(chunk_seeds.iter())
                    .map(|(chunk, seed)| self.sample_chunk(&mut scratch, chunk, seed))
                    .fold(SamplerTimings::default(), SamplerTimings::merge)
            }
        })
        .map_err(|err| AkitaZkProverError::SecretPool(err.to_string()))
    }
}

#[derive(Default)]
struct FallbackBatch {
    count: u64,
    // First word packs the two 32-bit proposal inputs, second stores the coin.
    candidates: Zeroizing<[[u64; 2]; FALLBACK_SLOTS]>,
}

impl FallbackBatch {
    #[inline]
    fn gather(&mut self, slots: usize, band: u64, bits: u32, magnitude: u32, hi: u64) -> u64 {
        let rank = self.count;
        let packed = u64::from(bits) | (u64::from(magnitude) << 32);
        for (i, slot) in self.candidates[..slots].iter_mut().enumerate() {
            let hit = band & core::hint::black_box(sub([rank ^ i as u64], [1]).1);
            *slot = select(hit, [packed, hi], *slot);
        }
        self.count = self.count.wrapping_add(band);
        rank
    }

    fn decisions(
        &self,
        plan: &SamplerPlan,
        reserve: &[[u8; 48]],
    ) -> Zeroizing<[u64; FALLBACK_SLOTS]> {
        let mut decisions = Zeroizing::new([0; FALLBACK_SLOTS]);
        for ((decision, &[packed, hi]), coin) in decisions
            .iter_mut()
            .zip(self.candidates.iter())
            .zip(reserve)
        {
            let (_, _, x) = plan.proposal(packed as u32, (packed >> 32) as u32);
            let words = coin.as_chunks::<8>().0;
            let low = Zeroizing::new(core::array::from_fn(|j| u64::from_le_bytes(words[j])));
            *decision = ber_exp_packed(x, hi, *low);
        }
        decisions
    }
}

#[inline]
fn fallback_decision(fast: u64, band: u64, rank: u64, decisions: &[u64; FALLBACK_SLOTS]) -> u64 {
    let mut accept = fast & (1 ^ band);
    for (i, &decision) in decisions.iter().enumerate() {
        let hit = band & core::hint::black_box(sub([rank ^ i as u64], [1]).1);
        accept |= decision & hit;
    }
    accept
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
) -> Result<Vec<i32>, AkitaZkProverError> {
    let plan = SamplerPlan::for_sigma(sigma)?;
    let mut out = Zeroizing::new(vec![0i32; len]);
    plan.sample_into(&mut out, rng)?;
    Ok(core::mem::take(&mut *out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand_chacha::ChaCha20Rng;
    use rand_core::SeedableRng;

    #[test]
    fn seeded_vectors_match_scalar_across_chunks() {
        let widths = std::iter::once(BASE_SIGMA_155).chain(
            PROPOSALS
                .windows(2)
                .map(|w| (w[0].0 + w[1].0) as f64 / 200.0),
        );
        for sigma in widths {
            let mut plan = SamplerPlan::for_sigma(sigma).unwrap();
            let mut actual = vec![0; SAMPLE_CHUNK_LEN + 7];
            let mut expected = vec![0; actual.len()];
            let mut rng = ChaCha20Rng::from_seed([0x17; 32]);
            plan.sample_into(&mut actual, &mut rng.clone()).unwrap();
            plan.cdt = CdtKernel::Scalar;
            plan.sample_into(&mut expected, &mut rng).unwrap();
            assert_eq!(actual, expected, "sigma={sigma}");
        }
    }

    #[test]
    fn sampled_gaussians_match_scalar_cdt_and_q256_reference() {
        fn reference_chunk(plan: &SamplerPlan, seed: &[u8; 32], len: usize) -> Vec<i32> {
            let mut proposals = SecretRng::from_seed(seed);
            let mut low_coins = ChaCha20Rng::from_seed(seed.map(|b| b ^ 0x51));
            let mut coins = vec![0u8; len * FAST_COIN_BYTES + RESERVE_BYTES];
            let mut out = Vec::with_capacity(len);
            while out.len() < len {
                let n = len - out.len();
                let coins = &mut coins[..n * FAST_COIN_BYTES + RESERVE_BYTES];
                proposals.fill_bytes(coins);
                let (trials, reserve) = coins.split_at(n * FAST_COIN_BYTES);
                let mut rank = 0;
                for trial in trials.as_chunks::<FAST_COIN_BYTES>().0 {
                    let bits = u32::from_le_bytes(trial[..4].try_into().unwrap());
                    let cdt_coin = core::array::from_fn(|i| {
                        let start = 4 + i * 8;
                        u64::from_le_bytes(trial[start..start + 8].try_into().unwrap())
                    });
                    let hi = u64::from_le_bytes(trial[28..].try_into().unwrap());
                    let k = plan.table.scalar(0, cdt_coin);
                    let (value, fits, exponent) = plan.proposal(bits, k);
                    let (_, band) = ber_exp_fast(exponent, hi);
                    let mut low = core::array::from_fn(|_| low_coins.next_u64());
                    if band != 0 {
                        // Couple the low coins on the four shared lanes.
                        // The separate overflow test covers excess lanes.
                        assert!(rank < FALLBACK_SLOTS);
                        let slot = reserve.as_chunks::<48>().0[rank].as_chunks::<8>().0;
                        low = core::array::from_fn(|i| u64::from_le_bytes(slot[i]));
                        rank += 1;
                    }
                    if fits & ber_exp_packed(exponent, hi, low) != 0 {
                        out.push(value);
                    }
                }
            }
            out
        }

        let mut seeds = ChaCha20Rng::from_seed([0x5c; 32]);
        // Keep the original 64 seeded chunks and cover every new table.
        let sigmas = [BASE_SIGMA_155, 2.25, 4.0, 5.5, MAX_GAUSSIAN_SIGMA];
        let midpoints = PROPOSALS
            .windows(2)
            .map(|w| (w[0].0 + w[1].0) as f64 / 200.0);
        let mut scratch = SamplerScratch::new(SAMPLE_CHUNK_LEN);
        for sigma in sigmas.into_iter().cycle().take(64).chain(midpoints) {
            let plan = SamplerPlan::for_sigma(sigma).unwrap();
            let mut seed = [0; 32];
            seeds.fill_bytes(&mut seed);
            let mut sampled = vec![0; SAMPLE_CHUNK_LEN];
            run_secret(|| plan.sample_chunk(&mut scratch, &mut sampled, &seed)).unwrap();
            assert_eq!(sampled, reference_chunk(&plan, &seed, SAMPLE_CHUNK_LEN));
        }

        // Reuse the same scratch for a partial chunk with fewer fallback slots.
        let plan = SamplerPlan::for_sigma(MAX_GAUSSIAN_SIGMA).unwrap();
        let mut seed = [0; 32];
        seeds.fill_bytes(&mut seed);
        let mut sampled = [0; FALLBACK_SLOTS - 1];
        run_secret(|| plan.sample_chunk(&mut scratch, &mut sampled, &seed)).unwrap();
        assert_eq!(
            sampled.as_slice(),
            reference_chunk(&plan, &seed, sampled.len())
        );
    }

    #[test]
    fn fallback_masks_only_ambiguous_lanes_past_capacity() {
        let mut fallback = FallbackBatch::default();
        let sizes = [0, 1, 1, 0, 1, 1, 0, 1, 1, 0];
        let ranks = sizes.map(|band| fallback.gather(FALLBACK_SLOTS, band, 0, 0, u64::MAX));
        let decisions = fallback.decisions(
            &SamplerPlan::for_sigma(BASE_SIGMA_155).unwrap(),
            &[[0; 48]; FALLBACK_SLOTS],
        );
        assert_eq!(*decisions, [1, 1, 1, 1]);
        let accepted = core::array::from_fn::<_, 10, _>(|i| {
            fallback_decision(1, sizes[i], ranks[i], &decisions)
        });
        assert_eq!(accepted, [1, 1, 1, 1, 1, 1, 1, 0, 0, 1]);
        assert_eq!(fallback_decision(0, 0, ranks[9], &decisions), 0);
    }

    #[test]
    fn gaussian_precision_budget_covers_oblivious_overflow() {
        let n = SAMPLE_CHUNK_LEN as u128;
        let combinations = n * (n - 1) * (n - 2) * (n - 3) * (n - 4) / 120;
        // p <= 33/2^64. The denominator is 2^320, so 2^-231 has
        // numerator 2^89. Bound the exact integer numerator.
        assert!(combinations * 33u128.pow(5) < (1 << 89));
        // At most 32 attempts of 2^27 coordinates. Each coordinate costs
        // 8*(101+16)*2^-193 plus a tail below 2^-700 and at most four
        // fallback batches. Round the tail up to 2^-231.
        let attempt_cap = akita_zk_common::sigma::DEFAULT_MAX_SIGMA_ATTEMPTS as u128;
        let coordinates = akita_params::zk::transport::MAX_TRANSPORT_COORDINATES as u128;
        let precision_numerator = attempt_cap * coordinates * (((8 * (101 + 16)) << 38) + 1 + 4);
        assert!(precision_numerator < (1 << 81));
    }
}
