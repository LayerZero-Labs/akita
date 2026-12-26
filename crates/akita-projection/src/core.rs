//! Deterministic ternary core sampling and selector decoding.
//!
//! Each core layer of a [`Projection`] takes its ChaCha12 key from the first
//! 32 bytes of SHAKE128 over:
//!
//! ```text
//! "akita.projection.core.v2"
//!   || seed (32 bytes)
//!   || u64le(layer)
//!   || u64le(groups)
//!   || u64le(c_out)
//!   || u64le(c_in)
//!   || u64le(radix)
//! ```
//!
//! The stream uses a zero nonce and a 64-bit block counter starting at zero.
//! Selector bytes are laid out `[group][block][input][address]` with
//! `blocks = ceil(c_out / 4)` bytes per `(group, input, address)`. A uniform
//! selector byte encodes four independent balanced ternary coefficients via
//! `coeff(j) = bit(2j) - bit(2j + 1) ∈ {-1, 0, +1}` (`P(+1) = P(-1) = 1/4`,
//! `P(0) = 1/2`). Unused lanes in the final partial block are ignored.

use crate::kernels::{
    chacha::{fill_at, ChaChaScratch},
    Backend,
};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use shake::digest::{ExtendableOutput, Update, XofReader};
use shake::Shake128;

use crate::plan::ProjectionPlan;

/// Domain-separation prefix for deterministic ternary core expansion.
pub const CORE_DOMAIN_TAG: &[u8] = b"akita.projection.core.v2";

/// Number of ChaCha rounds used to expand a projection layer key.
pub const PROJECTION_CHACHA_ROUNDS: usize = 12;

/// Decode ternary coefficient `j ∈ 0..4` from a selector byte:
/// `bit(2j) - bit(2j + 1) ∈ {-1, 0, +1}`.
#[inline(always)]
#[must_use]
pub const fn selector_coefficient(byte: u8, j: usize) -> i8 {
    (((byte >> (2 * j)) & 1) as i8) - (((byte >> (2 * j + 1)) & 1) as i8)
}

/// Precomputed base-3 index for every selector byte `b ∈ 0..256`:
/// maps the four ternary digits `(c_0, c_1, c_2, c_3) ∈ {-1, 0, +1}^4` to
/// `sum_{j=0}^3 (c_j + 1) * 3^j ∈ 0..81`.
pub(crate) const SELECTOR_BASE3_INDEX: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut byte = 0usize;
    while byte < 256 {
        let mut idx = 0u8;
        let mut step = 0usize;
        while step < 4 {
            let j = 3 - step;
            let c = selector_coefficient(byte as u8, j);
            idx = idx * 3 + (c + 1) as u8;
            step += 1;
        }
        table[byte] = idx;
        byte += 1;
    }
    table
};

/// The four signed coefficients of every selector byte.
pub(crate) const SELECTOR_SIGNS: [[i32; 4]; 256] = {
    let mut table = [[0; 4]; 256];
    let mut byte = 0;
    while byte < 256 {
        let mut j = 0;
        while j < 4 {
            table[byte][j] = selector_coefficient(byte as u8, j) as i32;
            j += 1;
        }
        byte += 1;
    }
    table
};

/// One layer's sampled ternary core stored compactly as selector bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TernaryCore {
    /// Number of independent groups `g`.
    pub groups: usize,
    /// Output channels per group `c_out`.
    pub c_out: usize,
    /// Input channels per group `c_in` (`1` for layer 0).
    pub c_in: usize,
    /// Address radix `d_l` (a power of two).
    pub radix: usize,
    /// Selector bytes laid out `[group][block][input][address]` with
    /// `blocks = c_out.div_ceil(4)`.
    pub bytes: Vec<u8>,
}

impl TernaryCore {
    /// Sample core `layer` deterministically from its SHAKE128-derived key.
    ///
    /// This low-level constructor expects trusted dimensions. For untrusted
    /// plan inputs, validate them with [`ProjectionPlan::select_for_modulus`]
    /// and use [`Projection::sample`].
    #[must_use]
    pub fn sample(
        seed: &[u8; 32],
        layer: usize,
        groups: usize,
        c_out: usize,
        c_in: usize,
        radix: usize,
    ) -> Self {
        let blocks = c_out.div_ceil(4);
        let len = groups * blocks * c_in * radix;
        let mut bytes = vec![0u8; len];
        let key = Self::layer_key(seed, layer, groups, c_out, c_in, radix);
        let backend = Backend::best_available();
        #[cfg(feature = "parallel")]
        {
            const CHUNK_BYTES: usize = 64 * 1024;
            bytes
                .par_chunks_mut(CHUNK_BYTES)
                .enumerate()
                .for_each(|(i, dst)| {
                    fill_at::<PROJECTION_CHACHA_ROUNDS>(
                        backend,
                        &key,
                        (i * CHUNK_BYTES) as u64,
                        dst,
                        &mut ChaChaScratch::default(),
                    );
                });
        }
        #[cfg(not(feature = "parallel"))]
        fill_at::<PROJECTION_CHACHA_ROUNDS>(
            backend,
            &key,
            0,
            &mut bytes,
            &mut ChaChaScratch::default(),
        );
        Self {
            groups,
            c_out,
            c_in,
            radix,
            bytes,
        }
    }

    /// Derive the layer-specific ChaCha key from the seed and core dimensions.
    #[must_use]
    pub fn layer_key(
        seed: &[u8; 32],
        layer: usize,
        groups: usize,
        c_out: usize,
        c_in: usize,
        radix: usize,
    ) -> [u8; 32] {
        let mut hasher = Shake128::default();
        hasher.update(CORE_DOMAIN_TAG);
        hasher.update(seed);
        for field in [layer, groups, c_out, c_in, radix] {
            hasher.update(&(field as u64).to_le_bytes());
        }
        let mut key = [0; 32];
        hasher.finalize_xof().read(&mut key);
        key
    }

    /// Number of 4-output selector blocks per group.
    #[inline]
    #[must_use]
    pub const fn output_blocks(&self) -> usize {
        self.c_out.div_ceil(4)
    }

    /// Ternary coefficient at `(g, o, i, a) ∈ {-1, 0, +1}`.
    #[inline]
    #[must_use]
    pub fn at(&self, g: usize, o: usize, i: usize, a: usize) -> i8 {
        let blocks = self.output_blocks();
        let byte = self.bytes[((g * blocks + o / 4) * self.c_in + i) * self.radix + a];
        selector_coefficient(byte, o % 4)
    }

    /// Expand selector bytes into dense `i8` coefficients laid out
    /// `[group][output][input][address]` (`groups * c_out * c_in * radix`).
    #[must_use]
    pub fn expand_coeffs(&self) -> Vec<i8> {
        let blocks = self.output_blocks();
        let row_len = self.c_in * self.radix;
        let mut coeffs = vec![0i8; self.groups * self.c_out * row_len];
        if coeffs.is_empty() {
            return coeffs;
        }
        #[cfg(feature = "parallel")]
        let rows = coeffs.par_chunks_mut(row_len);
        #[cfg(not(feature = "parallel"))]
        let rows = coeffs.chunks_mut(row_len);
        rows.enumerate().for_each(|(row, dst)| {
            let g = row / self.c_out;
            let o = row % self.c_out;
            let src = &self.bytes[(g * blocks + o / 4) * row_len..][..row_len];
            for (d, &b) in dst.iter_mut().zip(src) {
                *d = selector_coefficient(b, o % 4);
            }
        });
        coeffs
    }
}

/// Complete sampled structured ternary projection `Pi` for a [`ProjectionPlan`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Projection {
    plan: ProjectionPlan,
    cores: Vec<TernaryCore>,
}

impl Projection {
    /// Deterministically expand `seed` into all layer cores for `plan`.
    #[must_use]
    pub fn sample(plan: ProjectionPlan, seed: [u8; 32]) -> Self {
        let mut c_in = 1usize;
        let mut cores = Vec::with_capacity(plan.num_layers());
        for (layer, (&c_out, &radix)) in plan.widths().iter().zip(plan.radices().iter()).enumerate()
        {
            cores.push(TernaryCore::sample(
                &seed,
                layer,
                plan.groups(),
                c_out,
                c_in,
                radix,
            ));
            c_in = c_out;
        }
        Self { plan, cores }
    }

    /// Validated [`ProjectionPlan`] backing this projection.
    #[inline]
    #[must_use]
    pub const fn plan(&self) -> ProjectionPlan {
        self.plan
    }

    /// Layer cores from layer `0` (fastest address digits) to layer `L - 1`.
    #[inline]
    #[must_use]
    pub fn cores(&self) -> &[TernaryCore] {
        &self.cores
    }

    /// Dense column `Pi e_index` (length `plan.num_outputs()`), used in tests
    /// and reference verification.
    #[must_use]
    #[cfg(test)]
    pub(crate) fn column_i128(&self, index: usize) -> Vec<i128> {
        assert!(index < self.plan.domain_len());
        let mut values = vec![1i128; self.plan.groups()];
        let mut rem = index;
        for core in &self.cores {
            let a = rem % core.radix;
            rem /= core.radix;
            let mut next = vec![0i128; core.groups * core.c_out];
            for g in 0..core.groups {
                for o in 0..core.c_out {
                    let mut sum = 0i128;
                    for i in 0..core.c_in {
                        sum += i128::from(core.at(g, o, i, a)) * values[g * core.c_in + i];
                    }
                    next[g * core.c_out + o] = sum;
                }
            }
            values = next;
        }
        values
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sought_stream_matches_sampled_core_and_v2_fixture() {
        let seed = [0x53; 32];
        let key = TernaryCore::layer_key(&seed, 1, 4, 43, 43, 64);
        let mut bytes = vec![0; 4 * 11 * 43 * 64];
        let mut scratch = ChaChaScratch::default();
        // Seek backwards with the same scratch buffer. Each unaligned
        // chunk must match the corresponding bytes from a sequential fill.
        for (i, chunk) in bytes.chunks_mut(173).enumerate().rev() {
            fill_at::<PROJECTION_CHACHA_ROUNDS>(
                Backend::Portable,
                &key,
                i as u64 * 173,
                chunk,
                &mut scratch,
            );
        }
        assert_eq!(
            bytes[..32],
            [
                0x05, 0xd1, 0x75, 0x57, 0x7c, 0x6a, 0xe0, 0xa9, 0x5d, 0x18, 0x7b, 0x22, 0xc3, 0x02,
                0x2d, 0x10, 0x2a, 0xd8, 0x1d, 0x33, 0x3b, 0xc2, 0x63, 0x38, 0xae, 0x7d, 0xe4, 0x90,
                0xa4, 0xb0, 0x48, 0x21
            ]
        );
        assert_eq!(bytes, TernaryCore::sample(&seed, 1, 4, 43, 43, 64).bytes);
    }

    #[test]
    fn sampled_core_is_balanced_ternary_and_seed_sensitive() {
        let plan = ProjectionPlan::select(14, 1u128 << 50, 1_000_000, 40).unwrap();
        let p1 = Projection::sample(plan, [0x11; 32]);
        let p2 = Projection::sample(plan, [0x22; 32]);
        assert_ne!(p1, p2);
        assert_eq!(p1, Projection::sample(plan, [0x11; 32]));

        let coeffs = p1.cores()[1].expand_coeffs();
        let total = coeffs.len() as f64;
        let zeros = coeffs.iter().filter(|&&c| c == 0).count() as f64 / total;
        let plus = coeffs.iter().filter(|&&c| c == 1).count() as f64 / total;
        let minus = coeffs.iter().filter(|&&c| c == -1).count() as f64 / total;
        assert!((zeros - 0.50).abs() < 0.01, "zeros={zeros}");
        assert!((plus - 0.25).abs() < 0.01, "plus={plus}");
        assert!((minus - 0.25).abs() < 0.01, "minus={minus}");
    }

    #[test]
    fn expand_coeffs_matches_at_for_partial_output_blocks() {
        let core = TernaryCore::sample(&[0xAB; 32], 0, 4, 43, 1, 16);
        let coeffs = core.expand_coeffs();
        for g in 0..core.groups {
            for o in 0..core.c_out {
                for a in 0..core.radix {
                    assert_eq!(
                        core.at(g, o, 0, a),
                        coeffs[(g * core.c_out + o) * core.radix + a]
                    );
                }
            }
        }
    }
}
