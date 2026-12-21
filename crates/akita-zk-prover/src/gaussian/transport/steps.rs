//! Integer inner products and two threshold comparisons per transport move.
//! All 64 moves run even after failure. The caller discards the shifts unless
//! the final survival bit and both response checks pass.

use akita_params::zk::transport::{DUMMY_THRESHOLDS, TRANSPORT_M_NUM};
use akita_zk_common::sigma::Label;
use rand_core::RngCore;
use zeroize::{Zeroize, Zeroizing};

use crate::gaussian::exp_neg_mantissa_shift_ct;
use crate::gaussian::fixed::{add, divide_pow2, mul, select, sub, U192, U256};

// A Q64.192 value has three fractional words, least significant word first.
const M: U256 = [0, 0, TRANSPORT_M_NUM << 24, TRANSPORT_M_NUM >> 40];

#[inline]
fn product(a: U256, b: U256) -> U256 {
    let p = mul::<4, 4, 8>(a, b);
    [p[3], p[4], p[5], p[6]]
}

pub(super) struct Steps {
    gram: [i64; 64],
    sq: i128,
    h: i128,
    reciprocal: i128,
    shift: u32,
    inv_denominator: U256,
    decay: U192,
}

impl Drop for Steps {
    fn drop(&mut self) {
        self.decay.zeroize();
        self.gram.zeroize();
        self.h.zeroize();
        self.reciprocal.zeroize();
    }
}

impl Steps {
    pub(super) fn new(sigma: u32, gram: [i64; 64]) -> Self {
        let sq = i128::from(sigma).pow(2);
        let h = sq + 16 * i128::from(gram[0]);
        debug_assert!((sq..=2 * sq).contains(&h));
        // Public k normalizes H = h / 2^k into [1,4). Newton iteration
        // for y = 1/H in Q60, rounding H*y up and y down. The relative
        // error e = 1-H*y stays nonnegative and e' <= e^2 + 5*2^-60.
        // After eight iterations e <= (3/4)^256 + 255*5*2^-60 < 2^-49.
        let k = sq.ilog2();
        let mut y = 1i128 << 58;
        for _ in 0..8 {
            let hy = (h * y + (1 << k) - 1) >> k;
            y = (y * ((2 << 60) - hy)) >> 60;
        }
        let mut plan = Self {
            decay: [0; 3],
            gram,
            sq,
            h,
            reciprocal: y,
            shift: k + 60,
            inv_denominator: divide_pow2(1, (32 * sq) as u128, 256)
                .expect("public Gaussian width is positive"),
        };
        plan.decay = plan.weight(32 * h);
        plan
    }

    fn numerator(&self, c: i8, d: i64, previous: &[i8]) -> i128 {
        // Cauchy gives |G[m]| <= G[0] <= sigma^2/16. Thus |dot| <=
        // 2^44.5 * sigma/4 + 192 * sigma^2/16, even for i32 payloads.
        // Compute in i128 since multiplying by 16 can exceed i64.
        let mut dot = i128::from(d);
        for (i, &t) in previous.iter().enumerate() {
            dot += i128::from(t) * i128::from(self.gram[previous.len() - i]);
        }
        let n = i128::from(c) * self.sq + 16 * dot;
        debug_assert!(n.abs() < 1 << 67);
        n
    }

    // Nearest integer to -n/h, breaking ties upwards. Since sigma < 2^20,
    // |n| <= 252 sigma^2 + 2^46.5 sigma < 2^67 and |n/h| < 2^47.
    // The product fits i128 and the quotient error is below 1/4.
    // Its floor is either the nearest integer or one less.
    fn peak(&self, n: i128) -> i128 {
        let floor = (-n * self.reciprocal) >> self.shift;
        floor + i128::from(2 * (floor * self.h + n) <= -self.h)
    }

    fn weight(&self, numerator: i128) -> U192 {
        // Clip at exponent 256, beyond the exponential's cutoff. The
        // clipped numerator is < 2^53, so scaling by the public Q256
        // reciprocal and truncating to Q192 loses < 2 Q192 ulps.
        debug_assert!(numerator >= 0);
        let cap = 8192 * self.sq;
        let a = cap + ((numerator - cap) & ((numerator - cap) >> 127));
        let p = mul::<1, 4, 5>([a as u64], self.inv_denominator);
        let (m, shift) = exp_neg_mantissa_shift_ct([p[1], p[2], p[3], p[4]]);
        let mut v = [m[0], m[1], m[2]];
        for bit in 0..6 {
            let s = 1 << bit;
            let lo = v[0] >> s | v[1] << (64 - s);
            let mid = v[1] >> s | v[2] << (64 - s);
            v = select(u64::from(shift >> bit & 1), [lo, mid, v[2] >> s], v);
        }
        v = select(u64::from(shift >> 6 & 1), [v[1], v[2], 0], v);
        v = select(u64::from(shift >> 7 & 1), [v[2], 0, 0], v);
        // The exponential itself returns zero on overflow (shift = 256).
        v
    }

    fn thresholds(&self, n: i128, r: u8) -> Thresholds {
        let h = self.h;
        let peak = self.peak(n);
        // Rescale both full sums by the weight at the same integer peak.
        // The closest site in each class is within 2 of -n/h. Full and
        // one-sided weights are <= 1. All exponent numerators fit i128:
        // |t-peak| <= 87 for full sums and |t| <= 88 for one-sided sums.
        // Along either ray, each ratio of successive weights is the
        // previous ratio times exp(-h/sigma^2). The first ratio is <= 1
        // since both rays point away from the peak.
        let ray = |start: i128, step: i128, mut w: U192| {
            let times = |x, y| {
                let p = mul::<3, 3, 6>(x, y);
                [p[3], p[4], p[5]]
            };
            let mut ratio = self.weight(step * ((2 * start + step) * h + 2 * n));
            let mut sum = [0; 4];
            for _ in 0..21 {
                w = times(w, ratio);
                sum = add(sum, [w[0], w[1], w[2], 0]);
                ratio = times(ratio, self.decay);
            }
            sum
        };
        let full = |offset: i128| {
            let above = peak + ((offset - peak) & 3);
            let base = above - 4 * i128::from(above * h + n > 2 * h);
            let w = self.weight((base - peak) * ((base + peak) * h + 2 * n));
            add(
                [w[0], w[1], w[2], 0],
                add(ray(base, -4, w), ray(base, 4, w)),
            )
        };
        // If n > 0, use the nonnegative tails and reverse the subtraction.
        // This complementary formula avoids subtracting two huge negative-side
        // sums. For n <= 0, use the original negative-side tails.
        let positive = (-n >> 127) & 1;
        let tail = |offset: i128| {
            let start = offset - 4 * (1 - positive);
            let step = 8 * positive - 4;
            let w = self.weight(start * (start * h + 2 * n));
            add([w[0], w[1], w[2], 0], ray(start, step, w))
        };
        let a = full(0);
        let b = full(i128::from(r));
        let x = product(tail(i128::from(r)), a);
        let y = product(tail(0), b);
        let (minus, borrow) = sub(select(positive as u64, y, x), select(positive as u64, x, y));
        // At r=0, b=a and x=y, giving the same stay probability 1/M
        // without any special case. Scan all four dummy thresholds.
        let mut dummy = [0; 3];
        for (i, threshold) in DUMMY_THRESHOLDS.iter().enumerate() {
            let hit = core::hint::black_box(u64::from(i == usize::from(r)));
            dummy = select(hit, *threshold, dummy);
        }
        Thresholds {
            scale: product(M, a),
            minus: select(borrow, [0; 4], minus),
            keep: b,
            dummy,
        }
    }

    pub(super) fn run(
        &self,
        c0: &[i8; 64],
        d: &[i64; 64],
        label: &Label,
        rng: &mut impl RngCore,
    ) -> (Zeroizing<[i8; 64]>, u64) {
        let mut shifts = Zeroizing::new([0; 64]);
        let mut ok = 1;
        for j in 0..64 {
            let n = self.numerator(c0[j], d[j], &shifts[..j]);
            let r = label.residue(j);
            let thresholds = self.thresholds(n, r);
            let coins = Zeroizing::new(core::array::from_fn::<_, 6, _>(|_| rng.next_u64()));
            let u = product([coins[0], coins[1], coins[2], 0], thresholds.scale);
            let minus = sub(u, thresholds.minus).1;
            shifts[j] = r as i8 - 4 * minus as i8;
            ok &= sub(u, thresholds.keep).1;
            ok &= sub([coins[3], coins[4], coins[5]], thresholds.dummy).1;
        }
        (shifts, ok)
    }
}

struct Thresholds {
    scale: U256,
    minus: U256,
    keep: U256,
    dummy: U192,
}

#[cfg(test)]
mod tests;
