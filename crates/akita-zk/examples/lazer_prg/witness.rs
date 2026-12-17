//! LaZer's PRG expansion and its witness, laid out as Akita polynomials.
//!
//! One expansion step maps a binary seed `(x, y)` in `R = Z[X]/(X^512 + 1)`
//! to `H = a0 x + a1 y` and writes `H mod 256` as eight binary planes
//! `s_0..s_7` with `H = s_0 - 2 s_1 + sum_{j>=2} 2^j s_j + 256 l`. Planes 2..5
//! are four output polynomials; planes 6 and 7 are the next seed. This is
//! `LEFT_LIST_BINARY_EXPANSION` and `expand_internal` in LaZer's
//! `python/succinct_zkp/hash.py`.
//!
//! The witness has `T` steps. Polynomial index `u * 512 + k` holds coefficient
//! `k` of step `u`. The committed group has twenty binary polynomials: the
//! eight planes, the eleven bits of `l + 1024`, and the seed (step 0 holds
//! `x`, step 1 holds `y`, the rest is zero).

use super::matrix::{A0, A1};

pub const RING_DEGREE: usize = 512;
pub const LOG_RING_DEGREE: usize = 9;
pub const NUM_PLANES: usize = 8;
pub const LIFT_BITS: usize = 11;
pub const LIFT_OFFSET: i32 = 1024;
pub const NUM_POLYS: usize = NUM_PLANES + LIFT_BITS + 1;
pub const SEED_POLY: usize = NUM_POLYS - 1;
pub const NEXT_X_PLANE: usize = 6;
pub const NEXT_Y_PLANE: usize = 7;

/// Coefficient of each committed polynomial in `s_0 - 2 s_1 + sum 2^j s_j +
/// 256 (l + 1024)`. The seed has coefficient zero.
pub fn decomposition_coefficients() -> [i64; NUM_POLYS] {
    let mut c = [0i64; NUM_POLYS];
    c[0] = 1;
    c[1] = -2;
    for (j, slot) in c.iter_mut().enumerate().take(NUM_PLANES).skip(2) {
        *slot = 1 << j;
    }
    for i in 0..LIFT_BITS {
        c[NUM_PLANES + i] = 256 << i;
    }
    c
}

/// `256 * 1024`: the constant that `l + 1024` adds to the decomposition.
pub const DECOMPOSITION_OFFSET: i64 = 256 * LIFT_OFFSET as i64;

/// Expansion steps for `outputs` output polynomials, as in LaZer:
/// `max(1, ceil((outputs - 2) / 4))`.
pub fn iterations(outputs: usize) -> usize {
    outputs.saturating_sub(2).div_ceil(4).max(1)
}

pub type Ring = [i32; RING_DEGREE];
pub type Bits = [u8; RING_DEGREE];

/// The planes and lift of every step.
pub struct Expansion {
    pub seed: [Bits; 2],
    pub planes: Vec<[Bits; NUM_PLANES]>,
    pub lifts: Vec<Ring>,
}

/// `acc += a * x` in `Z[X]/(X^512 + 1)` for binary `x`.
fn negacyclic_add(acc: &mut Ring, a: &[i8; RING_DEGREE], x: &Bits) {
    for (i, &bit) in x.iter().enumerate() {
        if bit == 0 {
            continue;
        }
        let (low, high) = acc.split_at_mut(i);
        for (slot, &coeff) in high.iter_mut().zip(a.iter()) {
            *slot += coeff as i32;
        }
        for (slot, &coeff) in low.iter_mut().zip(a[RING_DEGREE - i..].iter()) {
            *slot -= coeff as i32;
        }
    }
}

/// `H = a0 x + a1 y` over the integers.
pub fn image(x: &Bits, y: &Bits) -> Ring {
    let mut h = [0i32; RING_DEGREE];
    negacyclic_add(&mut h, &A0, x);
    negacyclic_add(&mut h, &A1, y);
    h
}

/// The unique planes of `h mod 256` and the lift `l`.
fn decompose(h: &Ring) -> ([Bits; NUM_PLANES], Ring) {
    let mut planes = [[0u8; RING_DEGREE]; NUM_PLANES];
    let mut lift = [0i32; RING_DEGREE];
    for k in 0..RING_DEGREE {
        let v = h[k].rem_euclid(256);
        let s0 = v & 1;
        let s1 = (v >> 1) & 1;
        let high = (v - s0 + 2 * s1).rem_euclid(256);
        debug_assert_eq!(high % 4, 0);
        planes[0][k] = s0 as u8;
        planes[1][k] = s1 as u8;
        for (j, plane) in planes.iter_mut().enumerate().skip(2) {
            plane[k] = ((high >> j) & 1) as u8;
        }
        let d = s0 - 2 * s1 + high;
        debug_assert_eq!((h[k] - d) % 256, 0);
        lift[k] = (h[k] - d) / 256;
    }
    (planes, lift)
}

/// Run `steps` expansion steps from `seed`.
pub fn expand(seed: [Bits; 2], steps: usize) -> Expansion {
    let mut planes = Vec::with_capacity(steps);
    let mut lifts = Vec::with_capacity(steps);
    let (mut x, mut y) = (seed[0], seed[1]);
    for _ in 0..steps {
        let (p, l) = decompose(&image(&x, &y));
        x = p[NEXT_X_PLANE];
        y = p[NEXT_Y_PLANE];
        planes.push(p);
        lifts.push(l);
    }
    Expansion {
        seed,
        planes,
        lifts,
    }
}

impl Expansion {
    pub fn steps(&self) -> usize {
        self.planes.len()
    }

    /// The value of committed polynomial `f` at index `u * 512 + k`.
    pub fn bit(&self, f: usize, u: usize, k: usize) -> u8 {
        match f {
            f if f < NUM_PLANES => self.planes[u][f][k],
            f if f < NUM_PLANES + LIFT_BITS => {
                let shifted = self.lifts[u][k] + LIFT_OFFSET;
                debug_assert!((0..1 << LIFT_BITS).contains(&shifted));
                ((shifted >> (f - NUM_PLANES)) & 1) as u8
            }
            _ => {
                if u < 2 {
                    self.seed[u][k]
                } else {
                    0
                }
            }
        }
    }

    /// Each committed polynomial as a bit vector: bit `u * 512 + k` of
    /// polynomial `f` is word `(u * 512 + k) / 64`, bit `(u * 512 + k) % 64`.
    pub fn bit_vectors(&self) -> Vec<Vec<u64>> {
        let words_per_step = RING_DEGREE / 64;
        (0..NUM_POLYS)
            .map(|f| {
                let mut words = vec![0u64; self.steps() * words_per_step];
                for u in 0..self.steps() {
                    for k in 0..RING_DEGREE {
                        let bit = self.bit(f, u, k) as u64;
                        words[u * words_per_step + k / 64] |= bit << (k % 64);
                    }
                }
                words
            })
            .collect()
    }

    /// Each committed polynomial as signed bytes for Akita.
    pub fn signed_bytes(&self) -> Vec<Vec<i8>> {
        (0..NUM_POLYS)
            .map(|f| {
                let mut values = Vec::with_capacity(self.steps() * RING_DEGREE);
                for u in 0..self.steps() {
                    for k in 0..RING_DEGREE {
                        values.push(self.bit(f, u, k) as i8);
                    }
                }
                values
            })
            .collect()
    }

    /// Check every step against `H = a0 x + a1 y` with the decomposition.
    pub fn check(&self) -> bool {
        let coefficients = decomposition_coefficients();
        let (mut x, mut y) = (self.seed[0], self.seed[1]);
        for u in 0..self.steps() {
            let h = image(&x, &y);
            for (k, &hk) in h.iter().enumerate() {
                let d: i64 = (0..NUM_POLYS)
                    .map(|f| coefficients[f] * self.bit(f, u, k) as i64)
                    .sum::<i64>()
                    - DECOMPOSITION_OFFSET;
                if d != hk as i64 {
                    return false;
                }
            }
            x = self.planes[u][NEXT_X_PLANE];
            y = self.planes[u][NEXT_Y_PLANE];
        }
        true
    }
}

/// Compare with a trace that LaZer's `expand_internal` wrote: the step count,
/// the seed, then eight planes and the lift for each step, as whitespace
/// separated integers.
pub fn matches_lazer_trace(text: &str) -> Result<(), String> {
    let mut numbers = text.split_whitespace().map(|word| {
        word.parse::<i64>()
            .map_err(|error| format!("bad number {word}: {error}"))
    });
    let mut next = || numbers.next().unwrap_or_else(|| Err("trace ends early".into()));
    let steps = next()? as usize;
    let mut seed = [[0u8; RING_DEGREE]; 2];
    for plane in seed.iter_mut() {
        for slot in plane.iter_mut() {
            *slot = next()? as u8;
        }
    }
    let ours = expand(seed, steps);
    for u in 0..steps {
        for j in 0..NUM_PLANES {
            for k in 0..RING_DEGREE {
                if next()? != ours.planes[u][j][k] as i64 {
                    return Err(format!("plane {j} differs at step {u}, coefficient {k}"));
                }
            }
        }
        for k in 0..RING_DEGREE {
            if next()? != ours.lifts[u][k] as i64 {
                return Err(format!("lift differs at step {u}, coefficient {k}"));
            }
        }
    }
    if !ours.check() {
        return Err("our expansion fails its own relation".into());
    }
    Ok(())
}
