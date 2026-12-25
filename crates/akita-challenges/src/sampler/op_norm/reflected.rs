//! Root tables whose entries outside the first quadrant are reflections.
//!
//! [`super::build_tables`] rounds the enclosure of each signed root
//! coordinate, so the entries of two angles related by a reflection can
//! differ by one unit. Here the entries for `t in 0..=d/2` are those of
//! [`super::build_tables`], and every other entry is one of them with the sign
//! of the reflection applied to the integer, so
//!
//! ```text
//! C[t + d] = -C[t],   S[t + d] = -S[t],   C[2d - t] = C[t],   S[2d - t] = -S[t]
//! ```
//!
//! hold exactly. A reflection maps a true coordinate to plus or minus another
//! true coordinate, so every entry keeps the error of the entry it copies and
//! `eps_root` stays a sound bound. For odd `j` the accumulators of `c(x^j)`
//! are those of `c` with the frequencies permuted and some imaginary parts
//! negated, and the predicate reads only `|R_k|` and `|I_k|`: it accepts
//! `c(x^j)` exactly when it accepts `c`. A shift `x^s c` rotates each
//! accumulator by an angle that is in general not a multiple of `pi / 2`, so
//! the predicate is not shift invariant.

use akita_error::AkitaError;

use super::{build_tables as signed_enclosure_tables, octant_reduce, OpNormTable, RootTables};

impl OpNormTable {
    /// [`OpNormTable::new`] over the reflected root tables, for a certificate
    /// row whose `RootRounding` is `Reflected`.
    pub(crate) fn new_reflected(
        d: usize,
        q: u32,
        max_l1: u64,
        max_t: u64,
    ) -> Result<Self, AkitaError> {
        Self::from_base_tables(d, q, max_l1, max_t, build_tables)
    }
}

fn build_tables(d: usize, q: u32) -> RootTables {
    let (cos, sin, eps_root) = signed_enclosure_tables(d, q);
    let (cos, sin) = (0..2 * d)
        .map(|t| {
            // The angle `pi t / d` reflects to `pi u / d` with `u in 0..=d/2`:
            // `cos(pi t / d) = cos_sign cos(pi u / d)`, likewise for sin.
            let (r, swap, cos_sign, sin_sign) = octant_reduce(t, d);
            let u = if swap { d / 2 - r } else { r };
            (cos_sign * cos[u], sin_sign * sin[u])
        })
        .unzip();
    (cos, sin, eps_root)
}

#[cfg(test)]
mod tests {
    use super::super::op_norm_accumulate;
    use super::*;
    use std::f64::consts::PI;

    const Q: u32 = 48;

    #[test]
    fn reflection_identities_hold_exactly_within_the_certified_error() {
        for d in [4usize, 64, 256, 512] {
            let (cos, sin, eps_root) = build_tables(d, Q);
            assert!(eps_root <= 4, "d={d}: eps_root={eps_root}");
            let (signed_cos, signed_sin, _) = signed_enclosure_tables(d, Q);
            assert_eq!(cos[..=d / 2], signed_cos[..=d / 2], "d={d}");
            assert_eq!(sin[..=d / 2], signed_sin[..=d / 2], "d={d}");
            for t in 0..2 * d {
                let angle = PI * t as f64 / d as f64;
                let scale = (1i128 << Q) as f64;
                assert!((cos[t] - (angle.cos() * scale).round() as i128).abs() <= eps_root + 1);
                assert!((sin[t] - (angle.sin() * scale).round() as i128).abs() <= eps_root + 1);
                assert_eq!(cos[(t + d) % (2 * d)], -cos[t], "d={d} t={t}");
                assert_eq!(sin[(t + d) % (2 * d)], -sin[t], "d={d} t={t}");
                assert_eq!(cos[(2 * d - t) % (2 * d)], cos[t], "d={d} t={t}");
                assert_eq!(sin[(2 * d - t) % (2 * d)], -sin[t], "d={d} t={t}");
            }
        }
    }

    /// `|R_k|, |I_k|` over the scanned frequencies, sorted.
    fn accumulator_magnitudes(
        table: &OpNormTable,
        positions: &[u32],
        coeffs: &[i8],
    ) -> Vec<(u64, u64)> {
        let num_freqs = table.d / 2;
        let mut magnitudes = Vec::with_capacity(num_freqs);
        for start in (0..num_freqs).step_by(op_norm_accumulate::FUSED_CHUNK_FREQS) {
            let len = (num_freqs - start).min(op_norm_accumulate::FUSED_CHUNK_FREQS);
            let (re, im) = op_norm_accumulate::accumulate_transposed_chunk(
                table, positions, coeffs, start, len, num_freqs,
            );
            magnitudes
                .extend((0..len).map(|lane| (re[lane].unsigned_abs(), im[lane].unsigned_abs())));
        }
        magnitudes.sort_unstable();
        magnitudes
    }

    /// The predicate is a function of the accumulator magnitudes, and an
    /// automorphism only permutes them.
    #[test]
    fn automorphisms_permute_the_accumulator_magnitudes() {
        let d = 256usize;
        let table = OpNormTable::new_reflected(d, Q, 23, 11).unwrap();
        let mut state = 0x0256_cafe_beef_0001u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..64 {
            let mut positions: Vec<u32> = Vec::new();
            while positions.len() < 23 {
                let position = (next() % d as u64) as u32;
                if !positions.contains(&position) {
                    positions.push(position);
                }
            }
            let coeffs: Vec<i8> = (0..23)
                .map(|_| if next() & 1 == 0 { 1 } else { -1 })
                .collect();
            let j = (next() % d as u64) as usize * 2 + 1;
            // c(x^j): x^p maps to x^(j p), and x^d = -1.
            let (mapped_positions, mapped_coeffs): (Vec<u32>, Vec<i8>) = positions
                .iter()
                .zip(&coeffs)
                .map(|(&position, &coeff)| {
                    let exponent = j * position as usize % (2 * d);
                    if exponent < d {
                        (exponent as u32, coeff)
                    } else {
                        ((exponent - d) as u32, -coeff)
                    }
                })
                .unzip();
            assert_eq!(
                accumulator_magnitudes(&table, &positions, &coeffs),
                accumulator_magnitudes(&table, &mapped_positions, &mapped_coeffs),
                "j={j}"
            );
        }
    }
}
