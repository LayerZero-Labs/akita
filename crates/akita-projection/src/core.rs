//! Deterministic ternary core sampling and selector decoding.
//!
//! Each core `layer` of a [`Projection`] is deterministically expanded from a
//! 32-byte seed using SHAKE128 with explicit domain separation:
//!
//! ```text
//! "akita.projection.core.v1"
//!   || seed (32 bytes)
//!   || u64le(layer)
//!   || u64le(groups)
//!   || u64le(c_out)
//!   || u64le(c_in)
//!   || u64le(radix)
//! ```
//!
//! The resulting selector bytes are laid out `[group][block][input][address]`
//! with `blocks = ceil(c_out / 4)` bytes per `(group, input, address)`. Each
//! selector byte encodes four i.i.d. balanced ternary coefficients via
//! `coeff(j) = bit(2j) - bit(2j + 1) ∈ {-1, 0, +1}` (`P(+1) = P(-1) = 1/4`,
//! `P(0) = 1/2`). Unused lanes in the final partial block are ignored.

use shake::digest::{ExtendableOutput, Update, XofReader};
use shake::{Shake128, Shake128Reader};

use crate::plan::ProjectionPlan;

/// Domain-separation prefix for deterministic ternary core expansion.
pub const CORE_DOMAIN_TAG: &[u8] = b"akita.projection.core.v1";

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
    /// Sample core `layer` deterministically from `seed` via SHAKE128.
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
        Self::xof(seed, layer, groups, c_out, c_in, radix).read(&mut bytes);
        Self {
            groups,
            c_out,
            c_in,
            radix,
            bytes,
        }
    }

    /// Start the SHAKE128 stream of selector bytes in
    /// `[group][block][input][address]` order for the given core dimensions.
    pub fn xof(
        seed: &[u8; 32],
        layer: usize,
        groups: usize,
        c_out: usize,
        c_in: usize,
        radix: usize,
    ) -> Shake128Reader {
        let mut hasher = Shake128::default();
        hasher.update(CORE_DOMAIN_TAG);
        hasher.update(seed);
        for field in [layer, groups, c_out, c_in, radix] {
            hasher.update(&(field as u64).to_le_bytes());
        }
        hasher.finalize_xof()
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
        for g in 0..self.groups {
            for o in 0..self.c_out {
                let (block, lane) = (o / 4, o % 4);
                let src = &self.bytes[(g * blocks + block) * row_len..][..row_len];
                let dst = &mut coeffs[(g * self.c_out + o) * row_len..][..row_len];
                for (d, &b) in dst.iter_mut().zip(src) {
                    *d = selector_coefficient(b, lane);
                }
            }
        }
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
    pub fn column_i128(&self, index: usize) -> Vec<i128> {
        debug_assert!(index < self.plan.domain_len());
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
    fn xof_matches_the_sampled_core_and_shake128_fixture() {
        let seed = [0x53; 32];
        let mut xof = TernaryCore::xof(&seed, 1, 4, 43, 43, 64);
        let mut bytes = vec![0; 4 * 11 * 43 * 64];
        for chunk in bytes.chunks_mut(173) {
            xof.read(chunk);
        }
        // SHAKE128 of the domain tag, seed, and five little-endian u64 values.
        assert_eq!(
            bytes[..32],
            [
                0x65, 0x13, 0xd1, 0x99, 0x24, 0x22, 0x9d, 0x13, 0xed, 0x22, 0x13, 0xf5, 0x18, 0xad,
                0x1c, 0x82, 0xcc, 0x23, 0x07, 0xb6, 0x9f, 0x70, 0xd2, 0x79, 0xe0, 0x34, 0x39, 0x09,
                0x72, 0x9f, 0x35, 0x0e,
            ],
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
