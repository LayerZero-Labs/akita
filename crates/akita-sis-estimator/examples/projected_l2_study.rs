//! Offline parameter study for the projected-L2 shortness mode
//! (`specs/projected-l2-shortness.md`).
//!
//! This is a coarse model, not the planner. A level has no digit-range proof:
//! the fold response `z` is either left whole or split into two or three
//! digits, the inner images and opening values are split at any basis, and
//! every Ajtai role is priced from the Euclidean estimator at the production
//! security target with these squared collision bounds: `64 * gamma^2 * S_Z`
//! for the inner matrix and `4 * len * (b/2)^2` for the outer and opening
//! matrices. The witness must fit one 160-output projection
//! (`H * 2^14.82 < q`, at most `2^26` cells).
//!
//! The model does not price commitment time, verifier time, setup size,
//! chunking, packing, quotient rows or grinding. Byte counts follow the
//! proof-size layout (compressed 256-byte commitment images, three field
//! elements per degree-3 round) and should be read to about 15%. A beam
//! search picks the level shapes, so results are upper bounds on what the
//! planner could find.
//!
//! ```text
//! cargo run --release -p akita-sis-estimator --example projected_l2_study -- <case> [root-basis-bits]
//! ```
//!
//! Cases: `fp128-dense-26`, `fp128-onehot-30`, `fp64-dense-26`. The optional
//! second argument pins the inner digit basis of a dense root; the catalog
//! uses 16.

use akita_sis_estimator::{
    akita::{scalar_sis_from_ring_euclidean, AkitaModulusProfileId},
    estimate,
    euclidean_width_table::DEFAULT_EUCLIDEAN_TARGET_BITS,
    CostValue, EstimateConfig, EstimatorError,
};
use std::{cell::RefCell, collections::HashMap, env};

const MAX_RANK: u32 = 48;
const BEAM: usize = 24;
const MAX_LEVELS: usize = 9;
/// Projection slack `log2(Q/H)` for the three-layer shape at the 2^-129 tier.
const LIFT_SLACK_BITS: f64 = 14.82;
/// Bytes per level outside the sumchecks: two compressed commitment images of
/// 256 bytes each, the next-witness evaluation, and a nonce.
const LEVEL_MISC_BYTES: f64 = 2.0 * 256.0 + 16.0 + 50.0;
/// Next-witness cells per bit of a compressed commitment image.
const COMPRESSION_CELLS_PER_BIT: f64 = 1.5;

#[derive(Clone, Copy)]
struct Family {
    profile: AkitaModulusProfileId,
    log_q: f64,
    /// Bytes of one base-field element (commitments, terminal elements).
    base_bytes: f64,
    /// Bytes of one challenge-field element (sumcheck rounds).
    ext_bytes: f64,
}

/// Fold challenge shape at ring dimension `d`: squared norm and the
/// operator-norm bound the verifier can enforce.
fn challenge(d: u32) -> (f64, f64) {
    match d {
        64 => (75.0, 18.0),
        128 => (31.0, 13.0),
        256 => (23.0, 23.0),
        512 => (19.0, 19.0),
        1024 => (16.0, 16.0),
        _ => (14.0, 14.0),
    }
}

/// Cache key: field bits, ring dimension, log2 width bucket, half-bits of the bound.
type RankKey = (u8, u32, u32, u32);

thread_local! {
    static RANKS: RefCell<HashMap<RankKey, Option<u32>>> = RefCell::new(HashMap::new());
}

/// Smallest secure rank for a squared collision bound of `2^log_c2` (rounded
/// up to a half bit), or `None` above `MAX_RANK` or when the bound reaches q.
fn min_rank(f: &Family, d: u32, width: f64, log_c2: f64) -> Option<u32> {
    let half_bits = (log_c2 * 2.0).ceil().max(2.0) as u32;
    if f64::from(half_bits) / 4.0 >= f.log_q - 1.0 {
        return None;
    }
    // Euclidean pricing uses the attack's best sub-dimension, so width only
    // matters when it is tiny. Bucket it to keep the cache small.
    let width_bucket = (width.max(1.0).log2().ceil() as u32).min(12);
    let key = (f.log_q as u8, d, width_bucket, half_bits);
    if let Some(hit) = RANKS.with(|r| r.borrow().get(&key).copied()) {
        return hit;
    }
    let collision = 2f64.powf(f64::from(half_bits) / 2.0).ceil() as u128;
    let config = EstimateConfig::akita_euclidean_table();
    let secure = |rank: u32| -> bool {
        let Ok(params) =
            scalar_sis_from_ring_euclidean(f.profile, d, rank, 1u64 << width_bucket, collision)
        else {
            return false;
        };
        match estimate(&params, &config) {
            Ok(cost) => match cost.rop {
                CostValue::Infinity => true,
                CostValue::ProvenAboveTarget(c) | CostValue::Finite(c) => {
                    c.log2 >= DEFAULT_EUCLIDEAN_TARGET_BITS
                }
            },
            Err(EstimatorError::InvalidParameter { .. }) => false,
            Err(e) => panic!("estimator failed: {e}"),
        }
    };
    let (mut lo, mut hi) = (1u32, MAX_RANK);
    let out = if secure(hi) {
        while lo < hi {
            let mid = (lo + hi) / 2;
            if secure(mid) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        Some(lo)
    } else {
        None
    };
    RANKS.with(|r| r.borrow_mut().insert(key, out));
    out
}

/// Cheapest (rank, dimension) for an outer or opening commitment.
fn best_outer(f: &Family, len: f64, log_c2: f64) -> Option<(u32, u32)> {
    [64u32, 128, 256, 512]
        .into_iter()
        .filter_map(|d| min_rank(f, d, len / f64::from(d), log_c2).map(|r| (r, d)))
        .min_by_key(|&(r, d)| r * d)
}

#[derive(Clone, Debug)]
struct Level {
    log_in: u32,
    d_a: u32,
    blocks: f64,
    n_a: u32,
    z_digits: u32,
    z_log_basis: u32,
    te_log_basis: u32,
    outer: (u32, u32),
    open: (u32, u32),
    log_s_z: f64,
    len_z: f64,
    len_t: f64,
    len_e: f64,
    projections: u32,
    bytes: f64,
}

#[derive(Clone)]
struct State {
    /// Witness length in integer coefficients.
    n: f64,
    /// Honest squared norm of the witness.
    e_hon: f64,
    /// Largest honest coordinate magnitude.
    w_inf: f64,
    bytes: f64,
    work: f64,
    verifier_proj: u32,
    levels: Vec<Level>,
}

struct Model {
    f: Family,
    /// Completeness margin on the response cap: `S_Z = margin * E||z||^2`.
    margin: f64,
    bytes_weight: f64,
    /// Inner digit bases a dense root may be committed in.
    root_bases: Vec<u32>,
}

impl Model {
    fn projection_bytes(&self, log_h: f64) -> f64 {
        160.0 * (0.5 * (log_h + LIFT_SLACK_BITS) + 2.0) / 8.0 + 16.0
    }

    fn score(&self, s: &State) -> f64 {
        s.bytes * self.bytes_weight + s.work
    }

    /// Clear terminal: `z` Rice-coded, `e` and `t` as field elements.
    fn terminal(&self, s: &State) -> Option<(f64, [f64; 7])> {
        let mut best: Option<(f64, [f64; 7])> = None;
        for d_a in [64u32, 128, 256] {
            let (kappa2, gamma) = challenge(d_a);
            for blocks in [
                2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 16.0, 24.0, 32.0,
            ] {
                let len_z = (s.n / blocks / f64::from(d_a)).ceil() * f64::from(d_a);
                let s_z = self.margin * kappa2 * s.e_hon;
                let log_c2 = (64.0 * gamma * gamma * s_z).log2();
                let Some(n_a) = min_rank(&self.f, d_a, len_z / f64::from(d_a), log_c2) else {
                    continue;
                };
                let sigma = (kappa2 * s.e_hon / len_z).sqrt();
                let z_bytes = len_z * (sigma.log2().max(0.0) + 3.7) / 8.0;
                let te_bytes = (blocks - 1.0) * (64.0 + f64::from(n_a * d_a)) * self.f.base_bytes;
                let bytes = z_bytes + te_bytes + LEVEL_MISC_BYTES;
                if best.as_ref().is_none_or(|b| bytes < b.0) {
                    best = Some((
                        bytes,
                        [
                            f64::from(d_a),
                            blocks,
                            f64::from(n_a),
                            len_z,
                            sigma.log2(),
                            z_bytes,
                            te_bytes,
                        ],
                    ));
                }
            }
        }
        best
    }

    fn expand(&self, s: &State, root_digits: Option<(u32, f64)>, out: &mut Vec<State>) {
        let f = &self.f;
        let dims: &[u32] = if s.levels.is_empty() {
            &[256, 512, 1024, 2048]
        } else {
            &[64, 128, 256, 512]
        };
        // A dense root is committed in `delta_c` balanced digits of `log_in` bits.
        let roots: Vec<(f64, f64, f64, u32)> = match root_digits {
            Some((bits, n_field)) if s.levels.is_empty() => self
                .root_bases
                .iter()
                .copied()
                .map(|log_in| {
                    let delta_c = (f64::from(bits) / f64::from(log_in)).ceil();
                    let n = n_field * delta_c;
                    let per = 4f64.powi(log_in as i32) / 12.0;
                    (n, n * per, 2f64.powi(log_in as i32 - 1), log_in)
                })
                .collect(),
            _ => vec![(s.n, s.e_hon, s.w_inf, 0)],
        };
        for (n_src, e_src, src_inf, log_in) in roots {
            for &d_a in dims {
                let (kappa2, gamma) = challenge(d_a);
                let ring_elems = (n_src / f64::from(d_a)).ceil();
                for log_b in 1..=13 {
                    for half in [false, true] {
                        let blocks = f64::from(1u32 << log_b) * if half { 1.5 } else { 1.0 };
                        if blocks * 2.0 > ring_elems {
                            continue;
                        }
                        let m = (ring_elems / blocks).ceil();
                        let len_z = m * f64::from(d_a);
                        let e_z = kappa2 * e_src;
                        let s_z = self.margin * e_z;
                        let log_c2 = (64.0 * gamma * gamma * s_z).log2();
                        let Some(n_a) = min_rank(f, d_a, m, log_c2) else {
                            continue;
                        };
                        let sigma = (e_z / len_z).sqrt();
                        // One coordinate of z sums `blocks * nonzeros` terms; cap it
                        // at ten standard deviations and at the trivial bound.
                        let z_inf = (10.0 * sigma).min(blocks * kappa2 * src_inf).max(1.0);
                        for z_digits in 1..=3u32 {
                            let z_log_basis = if z_digits == 1 {
                                z_inf.log2().ceil() as u32 + 1
                            } else {
                                ((z_inf.log2() + 1.0) / f64::from(z_digits)).ceil() as u32
                            };
                            if z_digits == 1 && z_inf.log2() > 25.0 {
                                continue;
                            }
                            let (zw_len, zw_e, zw_inf) = if z_digits == 1 {
                                (len_z, e_z, z_inf)
                            } else {
                                // Lower digits are uniform; the top digit keeps the
                                // remaining energy.
                                let per = 4f64.powi(z_log_basis as i32) / 12.0;
                                let top =
                                    e_z / len_z / 4f64.powi((z_log_basis * (z_digits - 1)) as i32);
                                (
                                    len_z * f64::from(z_digits),
                                    len_z * (f64::from(z_digits - 1) * per + top),
                                    2f64.powi(z_log_basis as i32 - 1),
                                )
                            };
                            // The exact response norm lifts to the integers when
                            // its own projection bound is below q.
                            if z_digits > 1 && s_z.log2() + LIFT_SLACK_BITS >= f.log_q - 1.0 {
                                continue;
                            }
                            for te_log_basis in [3u32, 4, 6, 8, 10, 12, 16, 20, 24] {
                                let delta = (f.log_q / f64::from(te_log_basis)).ceil();
                                let len_t = blocks * f64::from(n_a * d_a) * delta;
                                let len_e = blocks * 64.0 * delta;
                                let digit_cap = 4f64.powi(te_log_basis as i32 - 1);
                                let digit_hon = 4f64.powi(te_log_basis as i32) / 12.0;
                                let Some(outer) =
                                    best_outer(f, len_t, (4.0 * len_t * digit_cap).log2())
                                else {
                                    continue;
                                };
                                let Some(open) =
                                    best_outer(f, len_e, (4.0 * len_e * digit_cap).log2())
                                else {
                                    continue;
                                };
                                let len_c = COMPRESSION_CELLS_PER_BIT
                                    * f.log_q
                                    * f64::from(outer.0 * outer.1 + open.0 * open.1);
                                let n_next = (zw_len + len_t + len_e + len_c) * 1.01;
                                let e_next = zw_e + (len_t + len_e) * digit_hon;
                                // Projection cap for the whole table: exact caps of
                                // the three segments.
                                let h_w = if z_digits == 1 { s_z } else { zw_e * 3.0 }
                                    + (len_t + len_e) * digit_cap;
                                let log_h = h_w.log2();
                                if log_h + LIFT_SLACK_BITS >= f.log_q - 1.0 {
                                    continue;
                                }
                                let nu = n_next.log2().ceil();
                                if nu > 26.0 {
                                    continue;
                                }
                                let mut bytes = LEVEL_MISC_BYTES
                                    + 3.0 * f.ext_bytes * nu
                                    + self.projection_bytes(log_h)
                                    + 3.0 * 16.0;
                                let mut projections = 1;
                                if z_digits > 1 {
                                    bytes += 2.0 * f.ext_bytes * len_z.log2().ceil()
                                        + self.projection_bytes(s_z.log2());
                                    projections = 2;
                                }
                                let level = Level {
                                    log_in,
                                    d_a,
                                    blocks,
                                    n_a,
                                    z_digits,
                                    z_log_basis,
                                    te_log_basis,
                                    outer,
                                    open,
                                    log_s_z: s_z.log2(),
                                    len_z: zw_len,
                                    len_t,
                                    len_e,
                                    projections,
                                    bytes,
                                };
                                let mut levels = s.levels.clone();
                                levels.push(level);
                                out.push(State {
                                    n: n_next,
                                    e_hon: e_next,
                                    w_inf: zw_inf.max(2f64.powi(te_log_basis as i32 - 1)),
                                    bytes: s.bytes + bytes,
                                    work: s.work + n_next,
                                    verifier_proj: s.verifier_proj + projections,
                                    levels,
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    fn run(&self, start: State, root_digits: Option<(u32, f64)>) {
        let mut beam = vec![start];
        let mut best: Option<(f64, State, [f64; 7], f64)> = None;
        for depth in 0..MAX_LEVELS {
            let mut next = Vec::new();
            for s in &beam {
                if depth > 0 {
                    if let Some((t_bytes, desc)) = self.terminal(s) {
                        let total = (s.bytes + t_bytes) * self.bytes_weight + s.work;
                        if best.as_ref().is_none_or(|b| total < b.0) {
                            best = Some((total, s.clone(), desc, s.bytes + t_bytes));
                        }
                    }
                }
                self.expand(s, root_digits, &mut next);
            }
            // Rank partial schedules by spent cost plus the cheapest terminal
            // they could stop at, and keep distinct witness sizes.
            let mut keyed: Vec<(f64, State)> = next
                .into_iter()
                .map(|s| {
                    let key = self.score(&s)
                        + self.terminal(&s).map_or(f64::INFINITY, |t| t.0) * self.bytes_weight;
                    (key, s)
                })
                .filter(|(key, _)| key.is_finite())
                .collect();
            keyed.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut kept: Vec<State> = Vec::new();
            for (_, s) in keyed {
                let bucket = (s.n.log2() * 4.0).round();
                let energy = (s.e_hon.log2() / 2.0).round();
                if kept
                    .iter()
                    .filter(|k| {
                        (k.n.log2() * 4.0).round() == bucket
                            && (k.e_hon.log2() / 2.0).round() == energy
                    })
                    .count()
                    < 2
                {
                    kept.push(s);
                }
                if kept.len() == BEAM {
                    break;
                }
            }
            beam = kept;
            if beam.is_empty() {
                break;
            }
        }
        let Some((_, s, terminal, total_bytes)) = best else {
            println!("  no admissible schedule");
            return;
        };
        println!(
            "  total ≈ {:.0} B, {} fold levels, Σ witness = {:.3e}, projections = {}",
            total_bytes,
            s.levels.len(),
            s.work,
            s.verifier_proj
        );
        for (i, l) in s.levels.iter().enumerate() {
            println!(
                "  L{i} in=2^{} d_A={} B={} n_A={} z:{}x2^{} te:2^{} B=({}x{}) D=({}x{}) S_Z=2^{:.1} Z/T/E={:.2e}/{:.2e}/{:.2e} proj={} bytes={:.0}",
                l.log_in, l.d_a, l.blocks, l.n_a, l.z_digits, l.z_log_basis, l.te_log_basis,
                l.outer.0, l.outer.1, l.open.0, l.open.1, l.log_s_z,
                l.len_z, l.len_t, l.len_e,
                l.projections, l.bytes
            );
        }
        let [d_a, blocks, n_a, len_z, log_sigma, z_bytes, te_bytes] = terminal;
        println!(
            "  T  d_A={d_a} B={blocks} n_A={n_a} |z|={len_z} sigma=2^{log_sigma:.1} z_bytes={z_bytes:.0} t/e_bytes={te_bytes:.0}"
        );
    }
}

fn main() {
    let which = env::args()
        .nth(1)
        .unwrap_or_else(|| "fp128-dense-26".into());
    let q128 = Family {
        profile: AkitaModulusProfileId::Q128Offset6A23801F,
        log_q: 128.0,
        base_bytes: 16.0,
        ext_bytes: 16.0,
    };
    let q64 = Family {
        profile: AkitaModulusProfileId::Q64Offset59,
        log_q: 64.0,
        base_bytes: 8.0,
        ext_bytes: 16.0,
    };
    let (f, start, root): (Family, State, Option<(u32, f64)>) = match which.as_str() {
        "fp128-dense-26" => (q128, state(0.0, 0.0, 0.0), Some((128, 2f64.powi(26)))),
        "fp64-dense-26" => (q64, state(0.0, 0.0, 0.0), Some((64, 2f64.powi(26)))),
        // One-hot with 2^30 cells: unit entries, one per 256-cell chunk.
        "fp128-onehot-30" => (q128, state(2f64.powi(30), 2f64.powi(22), 1.0), None),
        other => panic!("unknown case {other}"),
    };
    let root_bases: Vec<u32> = env::args().nth(2).map_or_else(
        || vec![4, 8, 12, 16],
        |b| vec![b.parse().expect("root basis")],
    );
    for margin in [1.07, 2.0] {
        for (label, bytes_weight) in [("bytes-first", 262_144.0), ("balanced", 256.0)] {
            println!("== {which}  root bases {root_bases:?}  margin={margin}  objective={label}");
            Model {
                f,
                margin,
                bytes_weight,
                root_bases: root_bases.clone(),
            }
            .run(start.clone(), root);
        }
    }
}

fn state(n: f64, e_hon: f64, w_inf: f64) -> State {
    State {
        n,
        e_hon,
        w_inf,
        bytes: 0.0,
        work: 0.0,
        verifier_proj: 0,
        levels: Vec::new(),
    }
}
