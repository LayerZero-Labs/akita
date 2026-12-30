use super::*;
use crate::gaussian::SecretRng;

fn parse(hex: &str) -> U256 {
    core::array::from_fn(|i| u64::from_str_radix(&hex[48 - 16 * i..64 - 16 * i], 16).unwrap())
}

// Divide only the test vectors, retaining 192 fractional bits. The
// production comparisons clear the denominator instead.
fn probability(mut num: U256, scale: U256) -> U256 {
    let mut out = [0; 4];
    for _ in 0..192 {
        out = add(out, out);
        num = add(num, num);
        let (rem, borrow) = sub(num, scale);
        if borrow == 0 {
            out[0] |= 1;
            num = rem;
        }
    }
    out
}

fn close(x: U256, y: U256, bits: u32) {
    let (diff, borrow) = sub(x, y);
    let gap = if borrow == 0 { diff } else { sub(y, x).0 };
    assert!(
        gap[1..] == [0; 3] && gap[0] < 1 << (192 - bits),
        "{x:x?} vs {y:x?}"
    );
}

#[test]
fn move_probabilities_and_line_balance_match_mpmath() {
    for line in include_str!("vectors.txt").lines() {
        let mut values = line.split_whitespace();
        let sigma: u32 = values.next().unwrap().parse().unwrap();
        let h: i128 = values.next().unwrap().parse().unwrap();
        let n: i128 = values.next().unwrap().parse().unwrap();
        let r = values.next().unwrap().parse().unwrap();
        let mut gram = [0; 64];
        gram[0] = ((h - i128::from(sigma).pow(2)) >> 4) as i64;
        let sampler = Steps::new(sigma, gram);
        assert_eq!(sampler.h, h);
        assert_eq!(sampler.peak(n), (h - 2 * n).div_euclid(2 * h));
        let [minus, plus, keep, dummy, p0, p4, target] =
            core::array::from_fn(|_| parse(values.next().unwrap()));
        let t = sampler.thresholds(n, r);
        let p_minus = probability(t.minus, t.scale);
        let p_keep = probability(t.keep, t.scale);
        let p_plus = sub(p_keep, p_minus).0;
        close(p_minus, minus, 170);
        close(p_plus, plus, 170);
        close(p_keep, keep, 170);
        close([t.dummy[0], t.dummy[1], t.dummy[2], 0], dummy, 170);
        // Sites 0 and 4 are the only possible predecessors of site r.
        let next = sampler.thresholds(n + 4 * h, r);
        let incoming = add(
            product(p0, p_plus),
            product(p4, probability(next.minus, next.scale)),
        );
        close(incoming, target, 150);
    }
}

#[test]
fn triangular_recurrence_matches_weighted_inner_products() {
    let mut rng = SecretRng::from_seed(&[0xad; 32]);
    for _ in 0..8 {
        let s: [i64; 256] = core::array::from_fn(|_| (rng.next_u32() & 15) as i64 - 8);
        let mut z: [i64; 256] = core::array::from_fn(|_| i64::from(rng.next_u32() as i32));
        let rot = |j: usize, k: usize| {
            if k >= 4 * j {
                s[k - 4 * j]
            } else {
                -s[k + 256 - 4 * j]
            }
        };
        let dot = |v: &[i64; 256], j| {
            v.iter()
                .enumerate()
                .map(|(k, &x)| x * rot(j, k))
                .sum::<i64>()
        };
        let gram = core::array::from_fn(|j| dot(&s, j));
        let d: [i64; 64] = core::array::from_fn(|j| dot(&z, j));
        let steps = Steps::new(512, gram);
        let mut shifts = [0; 64];
        for j in 0..64 {
            let c = ((rng.next_u32() % 31) as i8 - 15) * 4;
            let n = steps.numerator(c, d[j], &shifts[..j]);
            assert_eq!(n, i128::from(c) * 512 * 512 + 16 * i128::from(dot(&z, j)));
            shifts[j] = (rng.next_u32() % 7) as i8 - 3;
            for (k, x) in z.iter_mut().enumerate() {
                *x += i64::from(shifts[j]) * rot(j, k);
            }
        }
    }
}
