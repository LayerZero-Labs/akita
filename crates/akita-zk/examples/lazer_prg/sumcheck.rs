//! The sumcheck that reduces LaZer's expansion relation to one Akita opening.
//!
//! Write `x = (k, u)` for index `u * 512 + k` and let `r = (r_k, r_u)` be a
//! random point. With `E = eq(r, .)`, `Nx(u) = eq(r_u, u + 1)` for `u < T - 1`
//! (and zero at `T - 1`), `w_a(i) = sum_k eq(r_k, k) M_a[k, i]` for the
//! negacyclic matrix `M_a` of `a`, and `sigma_0`, `sigma_1` equal to
//! `eq(r_u, 0)` at `u = 0` and `u = 1`, the prover shows
//!
//!   sum_x E(x) [ sum_f gamma_f (f^2 - f) - sum_f c_f f ]
//!     + Nx(u) (w_0(k) P_6 + w_1(k) P_7) + (sigma_0(u) w_0(k) + sigma_1(u) w_1(k)) S
//!   = -256 * 1024,
//!
//! where `c_f` are the decomposition coefficients and `gamma_f = rho_f^2` for
//! random `rho_f`. The middle terms sum to `sum_x E(x) H(x)` with `H = a0 x_u +
//! a1 y_u` and the step-`u` seed `(x_u, y_u)`, which is `(P_6, P_7)` of step
//! `u - 1`, or the committed seed at step 0. Each round binds the lowest free
//! variable, so the final point is in Akita's low-to-high order.

use akita_error::AkitaError;
use akita_transcript::{
    exchange_extension_group, ext_challenge, ext_challenges, ProofChannel, ProtocolSiteId,
};
use jolt_field::{ExtField, Field, One, Ring, Zero};

use super::matrix::{A0, A1};
use super::witness::{
    decomposition_coefficients, DECOMPOSITION_OFFSET, LOG_RING_DEGREE, NEXT_X_PLANE, NEXT_Y_PLANE,
    NUM_POLYS, RING_DEGREE, SEED_POLY,
};
use super::{B, E};

/// Site family for this example's messages ("LZPG").
pub const SITE_FAMILY: u32 = 0x4c5a_5047;
pub const STAGE_DIGEST: u32 = 0;
pub const STAGE_POINT: u32 = 1;
pub const STAGE_BATCH: u32 = 2;
pub const STAGE_ROUND: u32 = 3;
pub const STAGE_ROUND_CHALLENGE: u32 = 4;
pub const STAGE_EVALS: u32 = 5;

pub fn site(stage: u32, round: u32) -> ProtocolSiteId {
    ProtocolSiteId {
        family: SITE_FAMILY,
        stage,
        round,
        ..Default::default()
    }
}

/// Rounds in phase A, which reads the witness bits through lookup tables.
const BIT_ROUNDS: usize = 3;

/// The channel operations of the sumcheck.
pub trait Transcript {
    fn challenges(&mut self, stage: u32, count: usize) -> Result<Vec<E>, AkitaError>;
    /// The prover sends `values`; the verifier reads them into `values`.
    fn round(&mut self, round: u32, values: &mut [E; 3]) -> Result<(), AkitaError>;
    fn round_challenge(&mut self, round: u32) -> Result<E, AkitaError>;
}

/// A clear transcript on any Akita channel.
pub struct Clear<'a, S>(pub &'a mut S);

impl<S: ProofChannel> Transcript for Clear<'_, S> {
    fn challenges(&mut self, stage: u32, count: usize) -> Result<Vec<E>, AkitaError> {
        ext_challenges::<E, S>(self.0, site(stage, 0), count)
    }

    fn round(&mut self, round: u32, values: &mut [E; 3]) -> Result<(), AkitaError> {
        exchange_extension_group::<B, E, S>(self.0, site(STAGE_ROUND, round), values)
    }

    fn round_challenge(&mut self, round: u32) -> Result<E, AkitaError> {
        ext_challenge::<E, S>(self.0, site(STAGE_ROUND_CHALLENGE, round))
    }
}

fn e(v: i64) -> E {
    E::from_i64(v)
}

fn dbl(x: E) -> E {
    x + x
}

fn eq1(a: E, b: E) -> E {
    a * b + (E::one() - a) * (E::one() - b)
}

/// `eq(r, x)` for every `x`, with bit `i` of `x` paired with `r[i]`.
pub fn eq_table(r: &[E]) -> Vec<E> {
    let mut table = vec![E::one()];
    for &ri in r {
        let len = table.len();
        table.resize(2 * len, E::zero());
        for x in 0..len {
            let v = table[x];
            table[x + len] = v * ri;
            table[x] = v - table[x + len];
        }
    }
    table
}

/// `eq(r, x)` at one point.
fn eq_point(r: &[E], x: &[E]) -> E {
    r.iter().zip(x).map(|(&a, &b)| eq1(a, b)).product()
}

/// `next(x, y) = 1` exactly when `y = x + 1` as integers, extended
/// multilinearly; bit 0 is the lowest.
pub fn next_mle(x: &[E], y: &[E]) -> E {
    let m = x.len();
    let mut suffix = vec![E::one(); m + 1];
    for i in (0..m).rev() {
        suffix[i] = suffix[i + 1] * eq1(x[i], y[i]);
    }
    let mut prefix = E::one();
    let mut total = E::zero();
    for k in 0..m {
        total += prefix * (E::one() - x[k]) * y[k] * suffix[k + 1];
        prefix *= x[k] * (E::one() - y[k]);
    }
    total
}

/// `w[i] = sum_k ek[k] M_a[k, i]`, where `(a x)[k] = sum_i M_a[k, i] x[i]` in
/// `Z[X]/(X^512 + 1)`.
pub fn row_weights(ek: &[E], a: &[i8; RING_DEGREE]) -> Vec<E> {
    let mut w = vec![E::zero(); RING_DEGREE];
    for (j, &aj) in a.iter().enumerate() {
        if aj == 0 {
            continue;
        }
        let aj = B::from_i64(aj as i64);
        // Coefficient k = i + j of a x picks up a[j] x[i], negated past 512.
        for i in 0..RING_DEGREE - j {
            w[i] += ek[i + j].mul_base(aj);
        }
        for i in RING_DEGREE - j..RING_DEGREE {
            w[i] -= ek[i + j - RING_DEGREE].mul_base(aj);
        }
    }
    w
}

/// The verifier's random point and batching coefficients.
pub struct Challenges {
    pub r_k: Vec<E>,
    pub r_u: Vec<E>,
    pub rho: Vec<E>,
    pub gamma: Vec<E>,
    /// `gamma_f + c_f`, the coefficient of `f` in the `E` term.
    pub gc: Vec<E>,
}

impl Challenges {
    pub fn draw<T: Transcript>(tr: &mut T, log_steps: usize) -> Result<Self, AkitaError> {
        let r = tr.challenges(STAGE_POINT, LOG_RING_DEGREE + log_steps)?;
        let rho = tr.challenges(STAGE_BATCH, NUM_POLYS)?;
        let gamma: Vec<E> = rho.iter().map(|r| r.square()).collect();
        let c = decomposition_coefficients();
        let gc = gamma.iter().zip(c).map(|(&g, c)| g + e(c)).collect();
        Ok(Self {
            r_k: r[..LOG_RING_DEGREE].to_vec(),
            r_u: r[LOG_RING_DEGREE..].to_vec(),
            rho,
            gamma,
            gc,
        })
    }
}

/// The public tables, folded as rounds bind variables.
struct Tables {
    ek: Vec<E>,
    w0: Vec<E>,
    w1: Vec<E>,
    eu: Vec<E>,
    nx: Vec<E>,
    sig0: Vec<E>,
    sig1: Vec<E>,
}

fn fold(table: &mut Vec<E>, x: E) {
    let half = table.len() / 2;
    for p in 0..half {
        let (a, b) = (table[2 * p], table[2 * p + 1]);
        table[p] = a + x * (b - a);
    }
    table.truncate(half);
}

impl Tables {
    fn new(ch: &Challenges, steps: usize) -> Self {
        let ek = eq_table(&ch.r_k);
        let eu = eq_table(&ch.r_u);
        let mut nx = vec![E::zero(); steps];
        nx[..steps - 1].copy_from_slice(&eu[1..]);
        let mut sig0 = vec![E::zero(); steps];
        let mut sig1 = vec![E::zero(); steps];
        sig0[0] = eu[0];
        sig1[1] = eu[0];
        Self {
            w0: row_weights(&ek, &A0),
            w1: row_weights(&ek, &A1),
            ek,
            eu,
            nx,
            sig0,
            sig1,
        }
    }

    fn fold_k(&mut self, x: E) {
        fold(&mut self.ek, x);
        fold(&mut self.w0, x);
        fold(&mut self.w1, x);
    }

    fn fold_u(&mut self, x: E) {
        for table in [
            &mut self.eu,
            &mut self.nx,
            &mut self.sig0,
            &mut self.sig1,
        ] {
            fold(table, x);
        }
    }

    /// The `K` table at pair `kr` as `(value at 0, slope)`.
    fn pair(table: &[E], kr: usize) -> [E; 2] {
        let a = table[2 * kr];
        [a, table[2 * kr + 1] - a]
    }
}

/// `p * q` for coefficient vectors.
fn mul_poly<const P: usize, const Q: usize, const R: usize>(p: &[E; P], q: &[E; Q]) -> [E; R] {
    let mut out = [E::zero(); R];
    for (i, &a) in p.iter().enumerate() {
        for (j, &b) in q.iter().enumerate() {
            out[i + j] += a * b;
        }
    }
    out
}

fn add_into<const N: usize, const M: usize>(acc: &mut [E; N], p: &[E; M]) {
    for (a, &b) in acc.iter_mut().zip(p) {
        *a += b;
    }
}

fn scale<const N: usize>(p: &[E; N], s: E) -> [E; N] {
    p.map(|v| v * s)
}

fn eval_cubic(c: &[E; 4], x: E) -> E {
    ((c[3] * x + c[2]) * x + c[1]) * x + c[0]
}

/// Per-`kr` sums over `u` for one round with free `k` variables.
struct KAccumulators {
    /// `sum_u eu[u] A(t)` for the `E` term, a quadratic.
    e_term: Vec<[E; 3]>,
    /// `sum_u nx[u] P_6(t)`, `sum_u nx[u] P_7(t)`, and `S(t)` at steps 0 and 1.
    p6: Vec<[E; 2]>,
    p7: Vec<[E; 2]>,
    s0: Vec<[E; 2]>,
    s1: Vec<[E; 2]>,
}

impl KAccumulators {
    fn new(pairs: usize) -> Self {
        Self {
            e_term: vec![[E::zero(); 3]; pairs],
            p6: vec![[E::zero(); 2]; pairs],
            p7: vec![[E::zero(); 2]; pairs],
            s0: vec![[E::zero(); 2]; pairs],
            s1: vec![[E::zero(); 2]; pairs],
        }
    }

    /// Multiply by the `K` tables and sum; `inv` rescales the linear terms.
    fn finish(&self, tables: &Tables, inv: [E; 3]) -> [E; 4] {
        let mut g = [E::zero(); 4];
        for kr in 0..self.e_term.len() {
            let ek = Tables::pair(&tables.ek, kr);
            let w0 = Tables::pair(&tables.w0, kr);
            let w1 = Tables::pair(&tables.w1, kr);
            add_into(&mut g, &mul_poly::<2, 3, 4>(&ek, &self.e_term[kr]));
            let lin6: [E; 3] = mul_poly(&w0, &scale(&self.p6[kr], inv[0]));
            let lin7: [E; 3] = mul_poly(&w1, &scale(&self.p7[kr], inv[1]));
            let s0: [E; 3] = mul_poly(&w0, &scale(&self.s0[kr], inv[2]));
            let s1: [E; 3] = mul_poly(&w1, &scale(&self.s1[kr], inv[2]));
            for term in [lin6, lin7, s0, s1] {
                add_into(&mut g, &term);
            }
        }
        g
    }
}

/// Phase A round `i` (1-based), with `point` holding the earlier challenges.
fn bit_round(
    i: usize,
    point: &[E],
    bits: &[Vec<u64>],
    tables: &Tables,
    ch: &Challenges,
    steps: usize,
) -> [E; 4] {
    let half = 1usize << (i - 1);
    let width = 1usize << i;
    let patterns = 1usize << width;
    let mask = (patterns - 1) as u64;
    let eqp = eq_table(point);

    // Value of a polynomial at (point, t) as (value at 0, slope) per pattern.
    let values: Vec<[E; 2]> = (0..patterns)
        .map(|p| {
            let mut v0 = E::zero();
            let mut v1 = E::zero();
            for b in 0..half {
                if (p >> b) & 1 == 1 {
                    v0 += eqp[b];
                }
                if (p >> (b + half)) & 1 == 1 {
                    v1 += eqp[b];
                }
            }
            [v0, v1 - v0]
        })
        .collect();
    // gamma_f v^2 - gc_f v as a quadratic in t, per polynomial and pattern.
    let quad = |f: usize, p: usize| -> [E; 3] {
        let [v0, vd] = values[p];
        let (g, gc) = (ch.gamma[f], ch.gc[f]);
        [
            g * v0.square() - gc * v0,
            dbl(g * v0 * vd) - gc * vd,
            g * vd.square(),
        ]
    };
    // Groups of polynomials whose patterns fill one byte.
    let group = 8 / width;
    let groups = NUM_POLYS / group;
    let group_tables: Vec<Vec<[E; 3]>> = (0..groups)
        .map(|g| {
            (0..256usize)
                .map(|idx| {
                    let mut acc = [E::zero(); 3];
                    for q in 0..group {
                        add_into(&mut acc, &quad(g * group + q, (idx >> (q * width)) & (patterns - 1)));
                    }
                    acc
                })
                .collect()
        })
        .collect();

    let kpairs = RING_DEGREE >> i;
    let words_per_step = RING_DEGREE / 64;
    let mut acc = KAccumulators::new(kpairs);
    for u in 0..steps {
        let (eu, nx) = (tables.eu[u], tables.nx[u]);
        let base = u * words_per_step;
        for kr in 0..kpairs {
            let pos = kr * width;
            let word = base + pos / 64;
            let shift = pos % 64;
            let pattern = |f: usize| ((bits[f][word] >> shift) & mask) as usize;
            let mut a = [E::zero(); 3];
            for (g, table) in group_tables.iter().enumerate() {
                let mut idx = 0usize;
                for q in 0..group {
                    idx |= pattern(g * group + q) << (q * width);
                }
                add_into(&mut a, &table[idx]);
            }
            add_into(&mut acc.e_term[kr], &scale(&a, eu));
            add_into(&mut acc.p6[kr], &scale(&values[pattern(NEXT_X_PLANE)], nx));
            add_into(&mut acc.p7[kr], &scale(&values[pattern(NEXT_Y_PLANE)], nx));
            if u < 2 {
                let s = scale(&values[pattern(SEED_POLY)], tables.eu[0]);
                add_into(if u == 0 { &mut acc.s0[kr] } else { &mut acc.s1[kr] }, &s);
            }
        }
    }
    acc.finish(tables, [E::one(); 3])
}

/// Phase B state: `rho_f f` per polynomial and `L = sum_f gc_f f`.
struct Dense {
    h: Vec<Vec<E>>,
    l: Vec<E>,
}

impl Dense {
    /// Bind the first `BIT_ROUNDS` variables of the bit vectors at `point`.
    fn from_bits(bits: &[Vec<u64>], point: &[E], ch: &Challenges, len: usize) -> Self {
        let eqp = eq_table(point);
        let block = 1usize << point.len();
        let values: Vec<E> = (0..1usize << block)
            .map(|p| {
                (0..block)
                    .filter(|b| (p >> b) & 1 == 1)
                    .map(|b| eqp[b])
                    .sum()
            })
            .collect();
        let scaled = |c: E| values.iter().map(|&v| v * c).collect::<Vec<_>>();
        let h_tables: Vec<Vec<E>> = ch.rho.iter().map(|&c| scaled(c)).collect();
        let l_tables: Vec<Vec<E>> = ch.gc.iter().map(|&c| scaled(c)).collect();
        let mask = (1u64 << block) - 1;
        let per_word = 64 / block;
        let pattern = |f: usize, x: usize| {
            ((bits[f][x / per_word] >> ((x % per_word) * block)) & mask) as usize
        };
        let h = (0..NUM_POLYS)
            .map(|f| (0..len).map(|x| h_tables[f][pattern(f, x)]).collect())
            .collect();
        let l = (0..len)
            .map(|x| (0..NUM_POLYS).map(|f| l_tables[f][pattern(f, x)]).sum())
            .collect();
        Self { h, l }
    }

    /// `sum_f h_f(t)^2 - L(t)` at pair `x`, as a quadratic in `t`.
    fn quad(&self, x: usize) -> [E; 3] {
        let (mut q0, mut q1, mut q2) = (E::zero(), E::zero(), E::zero());
        for h in &self.h {
            let (h0, h1) = (h[x], h[x + 1]);
            let hd = h1 - h0;
            q0 += h0.square();
            q1 += h0 * hd;
            q2 += hd.square();
        }
        let (l0, l1) = (self.l[x], self.l[x + 1]);
        [q0 - l0, dbl(q1) - (l1 - l0), q2]
    }

    fn line(&self, f: usize, x: usize) -> [E; 2] {
        let a = self.h[f][x];
        [a, self.h[f][x + 1] - a]
    }

    fn round(&self, k_free: usize, tables: &Tables, inv: [E; 3]) -> [E; 4] {
        let len = self.l.len();
        if k_free > 0 {
            let kpairs = 1usize << (k_free - 1);
            let rows = len >> k_free;
            let mut acc = KAccumulators::new(kpairs);
            for u in 0..rows {
                let (eu, nx) = (tables.eu[u], tables.nx[u]);
                for kr in 0..kpairs {
                    let x = (u << k_free) + 2 * kr;
                    add_into(&mut acc.e_term[kr], &scale(&self.quad(x), eu));
                    add_into(&mut acc.p6[kr], &scale(&self.line(NEXT_X_PLANE, x), nx));
                    add_into(&mut acc.p7[kr], &scale(&self.line(NEXT_Y_PLANE, x), nx));
                    if u < 2 {
                        let s = scale(&self.line(SEED_POLY, x), tables.eu[0]);
                        add_into(if u == 0 { &mut acc.s0[kr] } else { &mut acc.s1[kr] }, &s);
                    }
                }
            }
            acc.finish(tables, inv)
        } else {
            let (ek, w0, w1) = (tables.ek[0], tables.w0[0], tables.w1[0]);
            let mut g = [E::zero(); 4];
            for p in 0..len / 2 {
                let x = 2 * p;
                let eu = Tables::pair(&tables.eu, p);
                let nx = Tables::pair(&tables.nx, p);
                let s0 = Tables::pair(&tables.sig0, p);
                let s1 = Tables::pair(&tables.sig1, p);
                add_into(&mut g, &mul_poly::<2, 3, 4>(&scale(&eu, ek), &self.quad(x)));
                let lin = [
                    w0 * inv[0] * self.h[NEXT_X_PLANE][x] + w1 * inv[1] * self.h[NEXT_Y_PLANE][x],
                    w0 * inv[0] * (self.h[NEXT_X_PLANE][x + 1] - self.h[NEXT_X_PLANE][x])
                        + w1 * inv[1] * (self.h[NEXT_Y_PLANE][x + 1] - self.h[NEXT_Y_PLANE][x]),
                ];
                add_into(&mut g, &mul_poly::<2, 2, 3>(&nx, &lin));
                let seed_weight = [
                    s0[0] * w0 + s1[0] * w1,
                    s0[1] * w0 + s1[1] * w1,
                ];
                let seed: [E; 3] =
                    mul_poly(&seed_weight, &scale(&self.line(SEED_POLY, x), inv[2]));
                add_into(&mut g, &seed);
            }
            g
        }
    }

    fn fold(&mut self, x: E) {
        for h in &mut self.h {
            fold(h, x);
        }
        fold(&mut self.l, x);
    }
}

/// Run the prover. Returns the opening point and the evaluations of the
/// twenty committed polynomials there.
pub fn prove<T: Transcript>(
    tr: &mut T,
    bits: &[Vec<u64>],
    steps: usize,
) -> Result<(Vec<E>, Vec<E>), AkitaError> {
    assert!(steps.is_power_of_two() && steps >= 2);
    let log_steps = steps.trailing_zeros() as usize;
    let n = LOG_RING_DEGREE + log_steps;
    let ch = Challenges::draw(tr, log_steps)?;
    let mut tables = Tables::new(&ch, steps);
    let inv = [
        ch.rho[NEXT_X_PLANE].inverse(),
        ch.rho[NEXT_Y_PLANE].inverse(),
        ch.rho[SEED_POLY].inverse(),
    ];
    let inv = match inv {
        [Some(a), Some(b), Some(c)] => [a, b, c],
        _ => return Err(AkitaError::InvalidProof),
    };
    let mut claim = e(-DECOMPOSITION_OFFSET);
    let mut point = Vec::with_capacity(n);
    let mut dense: Option<Dense> = None;
    for i in 1..=n {
        let k_free = (LOG_RING_DEGREE + 1).saturating_sub(i);
        let g = if i <= BIT_ROUNDS {
            bit_round(i, &point, bits, &tables, &ch, steps)
        } else {
            let state = dense.get_or_insert_with(|| {
                Dense::from_bits(bits, &point, &ch, 1usize << (n - BIT_ROUNDS))
            });
            state.round(k_free, &tables, inv)
        };
        debug_assert_eq!(dbl(g[0]) + g[1] + g[2] + g[3], claim, "round {i}");
        let mut message = [g[0], g[2], g[3]];
        tr.round(i as u32 - 1, &mut message)?;
        let x = tr.round_challenge(i as u32 - 1)?;
        claim = eval_cubic(&g, x);
        point.push(x);
        if k_free > 0 {
            tables.fold_k(x);
        } else {
            tables.fold_u(x);
        }
        if let Some(state) = dense.as_mut() {
            state.fold(x);
        }
    }
    let state = dense.expect("more rounds than bit rounds");
    let evals = (0..NUM_POLYS)
        .map(|f| state.h[f][0] * ch.rho[f].inverse().expect("rho is nonzero"))
        .collect();
    Ok((point, evals))
}

/// The final check as `sum_f lin_f f + sum_f quad_f f^2`.
pub struct FinalWeights {
    pub lin: Vec<E>,
    pub quad: Vec<E>,
}

impl FinalWeights {
    pub fn new(ch: &Challenges, point: &[E]) -> Self {
        let (pk, pu) = point.split_at(LOG_RING_DEGREE);
        let ek = eq_table(&ch.r_k);
        let eki = eq_table(pk);
        let dot = |w: Vec<E>| -> E { w.iter().zip(&eki).map(|(&a, &b)| a * b).sum() };
        let w0 = dot(row_weights(&ek, &A0));
        let w1 = dot(row_weights(&ek, &A1));
        let e_all = eq_point(&ch.r_k, pk) * eq_point(&ch.r_u, pu);
        let nx = next_mle(pu, &ch.r_u);
        let zero_u: Vec<E> = vec![E::zero(); pu.len()];
        let mut one_u = zero_u.clone();
        one_u[0] = E::one();
        let eu0 = eq_point(&ch.r_u, &zero_u);
        let sig0 = eu0 * eq_point(pu, &zero_u);
        let sig1 = eu0 * eq_point(pu, &one_u);
        let mut lin: Vec<E> = ch.gc.iter().map(|&gc| -(e_all * gc)).collect();
        lin[NEXT_X_PLANE] += nx * w0;
        lin[NEXT_Y_PLANE] += nx * w1;
        lin[SEED_POLY] += sig0 * w0 + sig1 * w1;
        let quad = ch.gamma.iter().map(|&g| e_all * g).collect();
        Self { lin, quad }
    }

    pub fn evaluate(&self, evals: &[E]) -> E {
        evals
            .iter()
            .zip(self.lin.iter().zip(&self.quad))
            .map(|(&v, (&l, &q))| l * v + q * v.square())
            .sum()
    }
}

/// Replay the rounds. Returns the challenges, the point and the final claim.
pub fn verify<T: Transcript>(
    tr: &mut T,
    steps: usize,
) -> Result<(Challenges, Vec<E>, E), AkitaError> {
    if !steps.is_power_of_two() || steps < 2 {
        return Err(AkitaError::InvalidProof);
    }
    let log_steps = steps.trailing_zeros() as usize;
    let n = LOG_RING_DEGREE + log_steps;
    let ch = Challenges::draw(tr, log_steps)?;
    let mut claim = e(-DECOMPOSITION_OFFSET);
    let mut point = Vec::with_capacity(n);
    for round in 0..n as u32 {
        let mut message = [E::zero(); 3];
        tr.round(round, &mut message)?;
        let [c0, c2, c3] = message;
        let c1 = claim - dbl(c0) - c2 - c3;
        let x = tr.round_challenge(round)?;
        claim = eval_cubic(&[c0, c1, c2, c3], x);
        point.push(x);
    }
    Ok((ch, point, claim))
}
