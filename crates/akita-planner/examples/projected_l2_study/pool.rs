//! Sampler-pool run-out of a filtered fold-challenge draw.
//!
//! A filtered draw squeezes a fixed pool of `B` candidates and takes the first `W` the
//! predicate accepts; it runs out when fewer than `W` are accepted. Each candidate is
//! accepted with probability at least the certificate's combined rate, so the run-out
//! probability of one attempt is at most `P[Bin(B, rate) < W]`
//! (`specs/sparse-challenge-stream.md`, "Pool size").

use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};

use akita_challenges::{
    selective_l2_challenge_config, selective_l2_operator_norm_rejection, FoldChallengeDrawDomain,
    FoldChallengeFamily,
};

/// A certified filter's pool rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum PoolFamily {
    D64,
    D128,
    D256,
    D512,
}

/// How a filtered draw's pool is sized.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum PoolSizing {
    /// The code's `pool_len`, sized at the measured rate.
    Code,
    /// The code's pool, grown where needed to the least pool whose run-out at the
    /// certified rate is at most half the attempt's slack; chosen per draw by the schedule
    /// (a sampler change only: more candidates squeezed).
    Sized,
}

/// One filtered draw: its count, pool and run-out probability per attempt.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Draw {
    pub(crate) family: PoolFamily,
    pub(crate) count: usize,
    pub(crate) sizing: PoolSizing,
    pub(crate) candidates: usize,
    pub(crate) run_out: f64,
    pub(crate) log2_run_out: f64,
    /// The code's pool for the same count, and the `log2` of its run-out.
    pub(crate) code_candidates: Option<usize>,
    pub(crate) code_log2_run_out: f64,
}

impl Draw {
    /// Expected candidates the draw reads, `W / rate`, at most: the stream stops at the
    /// `W`-th accepted candidate.
    pub(crate) fn expected_candidates(&self) -> f64 {
        self.count as f64 / self.family.certified_rate()
    }

    /// Expected operator-norm evaluations, `W / p0`, at most: only in-range candidates
    /// reach the predicate.
    pub(crate) fn expected_operator_norm_checks(&self) -> f64 {
        self.count as f64 / self.family.certified_p0()
    }

    /// Transcript bits the signed Galois symmetrization squeezes: one sign and one
    /// automorphism of the order-`d` Galois group per challenge, `log2 d + 1` bits. The
    /// verifier re-derives them, so they cost no proof bytes.
    pub(crate) fn symmetrization_bits(&self) -> usize {
        self.count * (self.family.ring().ilog2() as usize + 1)
    }
}

/// `224 >= 2 * 161 * ln 2`, the code's Chernoff constant.
const POOL_CHERNOFF_SCALE: u128 = 224;
/// The code's pool failure target at the sizing rate, in bits.
const POOL_FAILURE_BITS: u128 = 161;
/// Largest pool the code's sizing search considers.
const MAX_POOL_CANDIDATES: u128 = 1 << 32;

impl PoolFamily {
    pub(crate) fn of(ring: usize) -> Option<Self> {
        match ring {
            64 => Some(Self::D64),
            128 => Some(Self::D128),
            256 => Some(Self::D256),
            512 => Some(Self::D512),
            _ => None,
        }
    }

    fn ring(self) -> usize {
        match self {
            Self::D64 => 64,
            Self::D128 => 128,
            Self::D256 => 256,
            Self::D512 => 512,
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::D64 => "D64",
            Self::D128 => "D128",
            Self::D256 => "D256",
            Self::D512 => "D512",
        }
    }

    /// Certified lower bound `p0` on the operator-norm predicate's rate over the in-range
    /// shell, the certificate's `claimed.p0` rounded down to an `f64`.
    fn certified_p0(self) -> f64 {
        match self {
            Self::D64 => 0.234_910_654_315_486_72,
            Self::D128 => 0.480_273_907_309_067_16,
            Self::D256 => 0.250_515_082_539_902_46,
            Self::D512 => 0.595_893_689_810_471_7,
        }
    }

    /// Certified combined acceptance rate `p0 * N_raw / 2^K`, from the `claimed.p0` of each
    /// certificate in dev's `scripts/operator_norm/` (`N_raw` the in-range shell size, `K`
    /// the candidate bits), rounded down to an `f64`.
    fn certified_rate(self) -> f64 {
        match self {
            Self::D64 => 0.130_528_671_711_380_55,
            Self::D128 => 0.369_415_711_399_391_67,
            Self::D256 => 0.132_198_469_231_938_95,
            Self::D512 => 0.503_450_893_588_171_5,
        }
    }

    /// The code's pool length for `count` challenges. D64 and D128 come from
    /// `akita-challenges` itself. This branch predates the D256 and D512 rows
    /// (`operator_norm/projected_l2.rs` on dev, behind `projected-l2`), so `code_pool_len`
    /// replays dev's `pool_len` on their sizing rates; `pool-check` pins it to dev's tests.
    pub(crate) fn code_pool_len(self, count: usize) -> Option<usize> {
        match self {
            Self::D64 | Self::D128 => {
                let ring = if self == Self::D64 { 64 } else { 128 };
                let config = selective_l2_challenge_config(ring)?;
                let rejection = selective_l2_operator_norm_rejection(ring, &config)?;
                FoldChallengeFamily::new(
                    FoldChallengeDrawDomain::EvaluationTrace,
                    ring,
                    config,
                    Some(rejection),
                )
                .and_then(|family| family.stream(count))
                .map(|stream| stream.candidates())
                .ok()
            }
            Self::D256 => dev_pool_len(count, (2796, 10_000), (47, 100)),
            Self::D512 => dev_pool_len(count, (6252, 10_000), (141, 100)),
        }
    }

    /// `log2 P[Bin(candidates, certified rate) < count]`.
    pub(crate) fn log2_run_out(self, candidates: usize, count: usize) -> f64 {
        binomial_lower_tail_ln(candidates, count, self.certified_rate()) / std::f64::consts::LN_2
    }

    pub(crate) fn run_out(self, candidates: usize, count: usize) -> f64 {
        self.log2_run_out(candidates, count).exp2()
    }

    /// The least pool whose run-out is at most `target`.
    fn sized_pool_len(self, count: usize, target: f64) -> usize {
        let mut high = count.max(1);
        while self.run_out(high, count) > target {
            high *= 2;
        }
        let mut low = count;
        while low < high {
            let mid = low + (high - low) / 2;
            if self.run_out(mid, count) <= target {
                high = mid;
            } else {
                low = mid + 1;
            }
        }
        low
    }

    /// The draw of `count` challenges under `sizing`; memoized, since the search asks
    /// for the same few counts at every state.
    pub(crate) fn draw(self, count: usize, sizing: PoolSizing, slack: f64) -> Draw {
        type Key = (PoolFamily, usize, PoolSizing, u64);
        static CACHE: OnceLock<RwLock<HashMap<Key, Draw>>> = OnceLock::new();
        let cache = CACHE.get_or_init(Default::default);
        let key = (self, count, sizing, slack.to_bits());
        if let Some(draw) = cache
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
        {
            return *draw;
        }
        let code_candidates = self.code_pool_len(count);
        let code_log2_run_out = code_candidates.map_or(0.0, |pool| self.log2_run_out(pool, count));
        let (candidates, log2_run_out) = match sizing {
            PoolSizing::Code => (code_candidates.unwrap_or(count), code_log2_run_out),
            PoolSizing::Sized => {
                let pool = self
                    .sized_pool_len(count, slack / 2.0)
                    .max(code_candidates.unwrap_or(0));
                (pool, self.log2_run_out(pool, count))
            }
        };
        let draw = Draw {
            family: self,
            count,
            sizing,
            candidates,
            run_out: log2_run_out.exp2(),
            log2_run_out,
            code_candidates,
            code_log2_run_out,
        };
        cache
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(key, draw);
        draw
    }
}

/// `ln P[X < count]` for `X ~ Bin(candidates, p)`, summed in log space.
fn binomial_lower_tail_ln(candidates: usize, count: usize, p: f64) -> f64 {
    if count == 0 {
        return f64::NEG_INFINITY;
    }
    if candidates < count {
        return 0.0;
    }
    let n = candidates as f64;
    let ratio = (p / (1.0 - p)).ln();
    let mut log_pmf = n * (1.0 - p).ln();
    let mut log_sum = log_pmf;
    for k in 0..count - 1 {
        let k = k as f64;
        log_pmf += (n - k).ln() - (k + 1.0).ln() + ratio;
        let (high, low) = if log_pmf > log_sum {
            (log_pmf, log_sum)
        } else {
            (log_sum, log_pmf)
        };
        log_sum = high + (low - high).exp().ln_1p();
    }
    log_sum.min(0.0)
}

/// Dev's `pool_len` (`akita-challenges/src/sampler/stream.rs`): the least pool passing
/// the Chernoff or the union-bound test at the sizing rate `u/v`, with `r_num/r_den` a
/// lower bound on `-log2(1 - u/v)`.
fn dev_pool_len(count: usize, (u, v): (u128, u128), (r_num, r_den): (u128, u128)) -> Option<usize> {
    let w = u128::try_from(count).ok()?;
    let chernoff = |b: u128| -> Option<bool> {
        let bu = b.checked_mul(u)?;
        let wv = w.checked_mul(v)?;
        if bu <= wv {
            return Some(false);
        }
        let gap = bu - wv;
        Some(
            gap.checked_mul(gap)?
                >= POOL_CHERNOFF_SCALE
                    .checked_mul(b)?
                    .checked_mul(u)?
                    .checked_mul(v)?,
        )
    };
    let half_scale = POOL_CHERNOFF_SCALE / 2;
    let root = w
        .checked_mul(2)?
        .checked_add(half_scale)?
        .checked_mul(half_scale)?
        .isqrt();
    let root = w
        .checked_add(half_scale)?
        .checked_add(root)?
        .checked_mul(v)?
        / u;
    let mut least = root.max(w);
    while least > w && chernoff(least - 1)? {
        least -= 1;
    }
    while !chernoff(least)? {
        least = least.checked_add(1)?;
    }
    let mut doubled = w.max(1);
    while doubled < least {
        doubled = doubled
            .checked_mul(2)
            .filter(|&b| b <= MAX_POOL_CANDIDATES)?;
    }
    let pool = if w == 0 {
        least
    } else {
        let bit_len = |b: u128| u128::BITS - b.leading_zeros();
        let mut pool = least;
        for len in bit_len(w)..=bit_len(least - 1) {
            let class_low = w.max(1 << (len - 1));
            let class_high = ((1u128 << len) - 1).min(least - 1);
            let tail = (w - 1)
                .checked_mul(u128::from(len))?
                .checked_add(POOL_FAILURE_BITS)?
                .checked_mul(r_den)?
                .checked_add(r_num.checked_sub(1)?)?
                / r_num;
            let first = (w - 1).checked_add(tail)?.max(class_low);
            if first <= class_high {
                pool = first;
                break;
            }
        }
        pool
    };
    usize::try_from(pool).ok()
}

/// `pool-check`: the code's pools against the pins of `specs/sparse-challenge-stream.md`
/// and dev's tests, and the largest count each family's code pool keeps within `slack`.
pub(crate) fn check(slack: f64) -> String {
    let pins = [
        (
            PoolFamily::D64,
            [(4, 297), (6, 327), (8, 357), (64, 942)].as_slice(),
        ),
        (PoolFamily::D128, &[(8, 172), (64, 567)]),
        (PoolFamily::D256, &[(8, 484), (64, 1216)]),
        (PoolFamily::D512, &[(8, 161), (64, 544)]),
    ];
    let mut out = String::new();
    for (family, pins) in pins {
        for &(count, pool) in pins {
            let got = family.code_pool_len(count);
            out += &format!(
                "{} W={count}: pool {got:?} (pinned {pool}) {}\n",
                family.label(),
                if got == Some(pool) { "ok" } else { "MISMATCH" }
            );
        }
        let largest = (1..=8192)
            .take_while(|&count| {
                family
                    .code_pool_len(count)
                    .is_some_and(|pool| family.run_out(pool, count) <= slack)
            })
            .last()
            .unwrap_or(0);
        out += &format!(
            "{}: code pools keep run-out <= {slack:.6} up to W = {largest}\n",
            family.label()
        );
        for count in [64, 128, 130, 131, 200, 256, 512, 678, 1024] {
            if let Some(pool) = family.code_pool_len(count) {
                let sized = family.draw(count, PoolSizing::Sized, slack);
                out += &format!(
                    "  W={count}: code pool {pool}, run-out 2^{:.2}; sized pool {} (run-out 2^{:.2})\n",
                    family.log2_run_out(pool, count),
                    sized.candidates,
                    sized.log2_run_out
                );
            }
        }
    }
    out
}
