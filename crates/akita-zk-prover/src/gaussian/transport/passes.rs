use super::super::fixed::ct_max_u32;
use akita_zk_common::sigma::RingLayout;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use zeroize::Zeroizing;

pub(super) type Row = Zeroizing<[i64; 64]>;

/// Each consecutive pair (-s, s) represents all 64 signed rotations of
/// one polynomial. No rotation crosses a polynomial or segment boundary.
pub(crate) struct Windows {
    rings: Zeroizing<Vec<i8>>,
    layout: RingLayout,
}

fn combine(mut a: Row, b: Row) -> Row {
    for (x, y) in a.iter_mut().zip(b.iter()) {
        *x += y;
    }
    a
}

fn chunk_len(d: usize) -> usize {
    ((1 << 14) / d).max(1) * d
}

impl Windows {
    pub(super) fn new(s: &[i8], layout: RingLayout) -> Self {
        let mut rings = Zeroizing::new(vec![0; 2 * s.len()]);
        for (range, d) in &layout.0 {
            let src = &s[range.clone()];
            let dst = &mut rings[2 * range.start..2 * range.end];
            for (p, pair) in src.chunks_exact(*d).zip(dst.chunks_exact_mut(2 * d)) {
                let (neg, pos) = pair.split_at_mut(*d);
                pos.copy_from_slice(p);
                for (out, &x) in neg.iter_mut().zip(p) {
                    *out = x.wrapping_neg();
                }
            }
        }
        Self { rings, layout }
    }

    pub(super) fn gram(&self) -> Row {
        let mut g = Zeroizing::new([0; 64]);
        for (range, d) in &self.layout.0 {
            let d = *d;
            let pairs = &self.rings[2 * range.start..2 * range.end];
            let row = |chunk: &[i8]| {
                let mut out = Zeroizing::new([0; 64]);
                for pair in chunk.chunks_exact(2 * d) {
                    for (j, dot) in out[..32].iter_mut().enumerate() {
                        let offset = d - j * (d / 64);
                        let rot = &pair[offset..offset + d];
                        // Even 2^16 products of two i8 values fit in i32.
                        for (x, y) in pair[d..].chunks(1 << 16).zip(rot.chunks(1 << 16)) {
                            let partial = x
                                .iter()
                                .zip(y)
                                .map(|(&a, &b)| i32::from(a) * i32::from(b))
                                .sum::<i32>();
                            *dot += i64::from(partial);
                        }
                    }
                }
                out
            };
            #[cfg(feature = "parallel")]
            let partial = pairs
                .par_chunks(2 * chunk_len(d))
                .map(row)
                .reduce(|| Zeroizing::new([0; 64]), combine);
            #[cfg(not(feature = "parallel"))]
            let partial = row(pairs);
            g = combine(g, partial);
        }
        // For the negacyclic rotation R, R^64 = -I and R^T = R^-1.
        // Hence G[64-j] = -G[j], including G[32] = 0.
        for j in 1..32 {
            g[64 - j] = -g[j];
        }
        debug_assert!(g.iter().all(|x| x.unsigned_abs() < 1 << 41));
        g
    }

    pub(crate) fn mask_and_correlations(&self, z: &[i32], c0: &[i8; 64], y: &mut [i32]) -> Row {
        let mut dots = Zeroizing::new([0; 64]);
        for (range, d) in &self.layout.0 {
            let d = *d;
            let pairs = &self.rings[2 * range.start..2 * range.end];
            let src = &z[range.clone()];
            let dst = &mut y[range.clone()];
            let pass = |(idx, out): (usize, &mut [i32])| {
                let mut row = Zeroizing::new([0; 64]);
                let start = idx * chunk_len(d);
                for (k, mask) in out.chunks_exact_mut(d).enumerate() {
                    let i = start + k * d;
                    let pair = &pairs[2 * i..2 * (i + d)];
                    let z0 = &src[i..i + d];
                    mask.copy_from_slice(z0);
                    for (j, (&coeff, dot)) in c0.iter().zip(row.iter_mut()).enumerate() {
                        let offset = d - j * (d / 64);
                        let rot = &pair[offset..offset + d];
                        // The payload proposal has k <= 100 and shift <= 18:
                        // |z0| < 2^25. Widen before multiplying by |s| <= 127.
                        // Each dot is below 2^(27+25+7) = 2^59.
                        let mut sum = 0i64;
                        for l in 0..d {
                            let v = i32::from(rot[l]);
                            sum += i64::from(z0[l]) * i64::from(v);
                            // 64 * 60 * 127 < 2^19 in every partial sum.
                            mask[l] -= i32::from(coeff) * v;
                        }
                        *dot += sum;
                    }
                    debug_assert!(mask.iter().zip(z0).all(|(m, z)| m.abs_diff(*z) < 1 << 19));
                }
                row
            };
            #[cfg(feature = "parallel")]
            let partial = dst
                .par_chunks_mut(chunk_len(d))
                .enumerate()
                .map(pass)
                .reduce(|| Zeroizing::new([0; 64]), combine);
            #[cfg(not(feature = "parallel"))]
            let partial = pass((0, dst));
            dots = combine(dots, partial);
        }
        debug_assert!(dots.iter().all(|x| x.unsigned_abs() < 1 << 59));
        dots
    }

    pub(crate) fn response_and_norms(&self, z: &mut [i32], t: &[i8; 64]) -> (u128, u32) {
        let mut norms = (0, 0);
        let merge = |(a, b), (c, d)| (a + c, ct_max_u32(b, d));
        for (range, d) in &self.layout.0 {
            let d = *d;
            let pairs = &self.rings[2 * range.start..2 * range.end];
            let dst = &mut z[range.clone()];
            let pass = |(idx, chunk): (usize, &mut [i32])| {
                let mut sq = 0u128;
                let mut max = 0;
                for (k, poly) in chunk.chunks_exact_mut(d).enumerate() {
                    let i = idx * chunk_len(d) + k * d;
                    let pair = &pairs[2 * i..2 * (i + d)];
                    // Even 64 * 3 * 127 < 2^15. Add directly into z0 to
                    // avoid a separate buffer for the correction.
                    for (j, &shift) in t.iter().enumerate() {
                        let offset = d - j * (d / 64);
                        for (x, &v) in poly.iter_mut().zip(&pair[offset..offset + d]) {
                            *x += i32::from(shift) * i32::from(v);
                        }
                    }
                    for block in poly.chunks(1 << 11) {
                        let mut block_sq = 0u64;
                        for &x in block {
                            let abs = x.unsigned_abs();
                            debug_assert!(abs < 1 << 26);
                            max = ct_max_u32(max, abs);
                            block_sq += u64::from(abs).pow(2);
                        }
                        // |z| < 2^26 gives squares below 2^52 and sums of
                        // at most 2^11 squares below 2^63. Widen once per block.
                        debug_assert!(block_sq < 1 << 63);
                        sq += u128::from(block_sq);
                    }
                }
                (sq, max)
            };
            #[cfg(feature = "parallel")]
            let partial = dst
                .par_chunks_mut(chunk_len(d))
                .enumerate()
                .map(pass)
                .reduce(|| (0, 0), merge);
            #[cfg(not(feature = "parallel"))]
            let partial = pass((0, dst));
            norms = merge(norms, partial);
        }
        // N * (2^25 + 2^15)^2 < 2^79.
        debug_assert!(norms.0 < 1 << 79);
        norms
    }
}
