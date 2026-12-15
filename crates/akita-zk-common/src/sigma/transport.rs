//! Wire types, constants, and constant-time mod-5 $R_{64}$ challenge sampler
//! for candidate C1 (`SigmaSamplerMode::TransportMod5`).

use akita_algebra::{CyclotomicRing, Field};
use akita_error::AkitaError;
use akita_params::{
    digest_descriptor_bytes,
    zk::{TRANSPORT_MOD5_SIGMA_U, TRANSPORT_MOD5_WEAK_OPENING_FACTOR},
};
use alloc::vec::Vec;
use serde::{de, ser::SerializeTuple, Deserialize, Deserializer, Serialize, Serializer};

use crate::pad_commit::CHALLENGE_RING_DIM;

/// Minimum allowed coordinate of the clear head response $z_u \in [-22, 21]^{64}$.
pub const TRANSPORT_HEAD_MIN: i8 = -22;
/// Maximum allowed coordinate of the clear head response $z_u \in [-22, 21]^{64}$.
pub const TRANSPORT_HEAD_MAX: i8 = 21;
/// Maximum allowed $\ell_1$ norm of the clear head response $\|z_u\|_1 \le 440$.
pub const TRANSPORT_HEAD_L1_CAP: u32 = 440;
/// Witness-independent attempt budget $T_{\mathsf{att}} = 19$ ($(1 - a_*)^{19} = 2^{-128.18}$).
pub const TRANSPORT_MAX_ATTEMPTS: usize = 19;
/// Canonical packed byte size of $z_u$: $64 \times 6 = 384$ bits $= 48$ bytes.
pub const TRANSPORT_HEAD_PACKED_BYTES: usize = 48;
/// Fixed residue counts $(12, 13, 13, 13, 13)$ for $c \in \mathcal{C}_{\mathsf{mod5}}$.
pub const TRANSPORT_MOD5_COUNTS: [usize; 5] = [12, 13, 13, 13, 13];
/// Domain separator for expanding the 32-byte challenge seed into 63 full 256-bit words (Fix 5).
pub const TRANSPORT_CHALLENGE_DOMAIN: &[u8; 31] = b"akita/zk-transport-mod5-chal/v1";
/// Transcript domain separator for the transport $\Sigma$-protocol.
pub const TRANSPORT_SIGMA_TRANSCRIPT_DOMAIN: &[u8] = b"akita/zk-sigma-transport-mod5/v1";
/// Public dyadic reciprocal $\tilde{M}_{5,1}^{-1} = \lfloor 2^{192}/(\overline{M}_{5,1}(t_{\max}) + 2^{-60})\rfloor$
/// for residues $r \in \{1, 4\}$ (little-endian 64-bit limbs).
pub const TRANSPORT_M_INV_R14_Q192: [u64; 3] = [
    0x9244_3957_20b8_6061,
    0x10fe_0df5_afa8_079d,
    0xfff5_a150_8bd0_e2fa,
];
/// Public dyadic reciprocal $\tilde{M}_{5,2}^{-1} = \lfloor 2^{192}/(\overline{M}_{5,2}(t_{\max}) + 2^{-60})\rfloor$
/// for residues $r \in \{2, 3\}$ (little-endian 64-bit limbs).
pub const TRANSPORT_M_INV_R23_Q192: [u64; 3] = [
    0xd6df_3d86_a8e4_2add,
    0x4741_53d7_8d87_8b6e,
    0xfff3_01d7_49d0_ec69,
];

/// Validated public parameters specific to [`akita_params::zk::SigmaSamplerMode::TransportMod5`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransportMod5Params {
    /// Exact integer scale $k = \lceil \frac{13}{9}\sqrt{S_{\mathsf{priv}}}\rceil$, giving $\sigma = 4.5 k$.
    pub scale_k: u64,
    /// Deterministic upper bound $S_{\mathsf{priv}}$ enforced on $\|\mathbf{s}\|_2^2$ before the attempt loop (Fix 1).
    pub s_priv_l2_sq_bound: u128,
}

impl TransportMod5Params {
    /// Exact Gaussian standard deviation $\sigma = 4.5 k$.
    #[inline]
    #[must_use]
    pub fn sigma(self) -> f64 {
        TRANSPORT_MOD5_SIGMA_U * (self.scale_k as f64)
    }

    /// Weak-opening collision factor `3520`.
    #[inline]
    #[must_use]
    pub const fn weak_opening_factor(self) -> u64 {
        TRANSPORT_MOD5_WEAK_OPENING_FACTOR
    }
}

/// Canonically packed 48-byte encoding of $z_u \in [-22, 21]^{64}$ (6 bits per coordinate).
///
/// Serializes as a fixed 48-byte tuple (zero length prefix in bincode/postcard).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PackedTransportHead(pub [u8; TRANSPORT_HEAD_PACKED_BYTES]);

impl PackedTransportHead {
    /// Raw 48-byte representation for transcript absorption (Fix 4).
    #[inline]
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; TRANSPORT_HEAD_PACKED_BYTES] {
        &self.0
    }

    /// Pack $z_u \in [-22, 21]^{64}$ with $\|z_u\|_1 \le 440$ into 48 bytes.
    pub fn pack(z_u: &[i8; CHALLENGE_RING_DIM]) -> Result<Self, AkitaError> {
        let mut l1: u32 = 0;
        let mut codes = [0u8; CHALLENGE_RING_DIM];
        for (dst, &v) in codes.iter_mut().zip(z_u.iter()) {
            if !(TRANSPORT_HEAD_MIN..=TRANSPORT_HEAD_MAX).contains(&v) {
                return Err(AkitaError::InvalidProof);
            }
            l1 += u32::from(v.unsigned_abs());
            *dst = (v - TRANSPORT_HEAD_MIN) as u8; // 0..=43
        }
        if l1 > TRANSPORT_HEAD_L1_CAP {
            return Err(AkitaError::InvalidProof);
        }
        let mut out = [0u8; TRANSPORT_HEAD_PACKED_BYTES];
        for g in 0..16 {
            let u0 = codes[4 * g];
            let u1 = codes[4 * g + 1];
            let u2 = codes[4 * g + 2];
            let u3 = codes[4 * g + 3];
            out[3 * g] = u0 | ((u1 & 0x03) << 6);
            out[3 * g + 1] = (u1 >> 2) | ((u2 & 0x0f) << 4);
            out[3 * g + 2] = (u2 >> 4) | (u3 << 2);
        }
        Ok(Self(out))
    }

    /// Unpack $z_u$ and enforce all three verifier checks (Fix 9):
    /// 1. Every coordinate lies in $[-22, 21]$ (canonical 6-bit code $\le 43$).
    /// 2. $\|z_u\|_1 \le 440$.
    /// 3. $z_{u,j} \equiv c_j \pmod 5$ for every $j \in \{0, \dots, 63\}$.
    pub fn unpack_and_verify(
        &self,
        c_mod5: &[u8; CHALLENGE_RING_DIM],
    ) -> Result<[i8; CHALLENGE_RING_DIM], AkitaError> {
        let mut z_u = [0i8; CHALLENGE_RING_DIM];
        let mut l1: u32 = 0;
        for g in 0..16 {
            let b0 = self.0[3 * g];
            let b1 = self.0[3 * g + 1];
            let b2 = self.0[3 * g + 2];
            let codes = [
                b0 & 0x3f,
                (b0 >> 6) | ((b1 & 0x0f) << 2),
                (b1 >> 4) | ((b2 & 0x03) << 4),
                b2 >> 2,
            ];
            for (k, &code) in codes.iter().enumerate() {
                if code > (TRANSPORT_HEAD_MAX - TRANSPORT_HEAD_MIN) as u8 {
                    return Err(AkitaError::InvalidProof);
                }
                let val = (code as i8) + TRANSPORT_HEAD_MIN;
                let idx = 4 * g + k;
                if val.rem_euclid(5) as u8 != c_mod5[idx] {
                    return Err(AkitaError::InvalidProof);
                }
                l1 += u32::from(val.unsigned_abs());
                z_u[idx] = val;
            }
        }
        if l1 > TRANSPORT_HEAD_L1_CAP {
            return Err(AkitaError::InvalidProof);
        }
        Ok(z_u)
    }
}

impl Serialize for PackedTransportHead {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut tup = serializer.serialize_tuple(TRANSPORT_HEAD_PACKED_BYTES)?;
        for &byte in &self.0 {
            tup.serialize_element(&byte)?;
        }
        tup.end()
    }
}

impl<'de> Deserialize<'de> for PackedTransportHead {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct HeadVisitor;
        impl<'de> de::Visitor<'de> for HeadVisitor {
            type Value = PackedTransportHead;

            fn expecting(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                write!(f, "48 packed transport head bytes")
            }

            fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut out = [0u8; TRANSPORT_HEAD_PACKED_BYTES];
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = seq
                        .next_element()?
                        .ok_or_else(|| de::Error::invalid_length(i, &self))?;
                }
                Ok(PackedTransportHead(out))
            }
        }
        deserializer.deserialize_tuple(TRANSPORT_HEAD_PACKED_BYTES, HeadVisitor)
    }
}

/// Separate wire proof fragment for `SigmaSamplerMode::TransportMod5`.
///
/// Leaves [`crate::SigmaProofMessage`] completely untouched (zero byte change when default off).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransportSigmaProofMessage<F> {
    /// Optional PoW nonce protecting `\rho`.
    pub rho_pow_nonce: Option<u64>,
    /// Compressed first-message commitment `cm(t_fm)` (`D2` field elements).
    pub cm_t_fm: Vec<F>,
    /// 32-byte accepted attempt nonce `n` passing the 1-bit work gate `W = 0`.
    pub attempt_nonce: [u8; 32],
    /// Clear 48-byte packed leading coordinate $z_u \in [-22, 21]^{64}$ (`+48` B).
    pub z_u_packed: PackedTransportHead,
}

/// Lift dense `[i8; 64]` coefficients (such as verified $z_u$) into `CyclotomicRing<F, 64>`.
#[must_use]
pub fn dense_r64_to_ring<F: Field>(
    c_dense: &[i8; CHALLENGE_RING_DIM],
) -> CyclotomicRing<F, CHALLENGE_RING_DIM> {
    CyclotomicRing::from_coefficients(c_dense.map(|v| F::from_i64(i64::from(v))))
}

/// Constant-time reduction of a 256-bit little-endian word modulo a small public
/// divisor `modulus` in `2..=64` via Barrett multiplication (no division on secret words).
#[inline]
fn rem_u256_mod_public_small(word: &[u8; 32], modulus: u64) -> usize {
    debug_assert!((2..=64).contains(&modulus));
    let recip = (1u128 << 64) / u128::from(modulus);
    let mut rem: u64 = 0;
    // Process eight 32-bit limbs from most-significant to least-significant.
    for limb_idx in (0..8).rev() {
        let base = limb_idx * 4;
        let limb = u32::from_le_bytes([word[base], word[base + 1], word[base + 2], word[base + 3]]);
        // rem < 64 => val < 64 * 2^32 = 2^38, so error of floor(val * recip / 2^64) < 1.
        let val = (rem << 32) | u64::from(limb);
        let q = ((u128::from(val) * recip) >> 64) as u64;
        let mut r = val - q * modulus;
        let ge = 1u64 ^ (r.wrapping_sub(modulus) >> 63);
        r -= modulus & 0u64.wrapping_sub(ge);
        rem = r;
    }
    rem as usize
}

/// Deterministically sample $c \in \mathcal{C}_{\mathsf{mod5}} \subset \{0,1,2,3,4\}^{64}$
/// with fixed residue composition $(12, 13, 13, 13, 13)$ from a 32-byte seed.
///
/// Fix 5: expands `c_seed` into 63 independent 256-bit words using
/// `digest_descriptor_bytes(TRANSPORT_CHALLENGE_DOMAIN || step || c_seed)`
/// (Fisher-Yates bias $\le 2079 / 2^{256} < 2^{-244.98}$).
/// Constant-time: zero secret-indexed array accesses or branches.
#[must_use]
pub fn sample_mod5_challenge_ct(c_seed: &[u8; 32]) -> [u8; CHALLENGE_RING_DIM] {
    let mut arr = [0u8; CHALLENGE_RING_DIM];
    let mut pos = 0usize;
    for (residue, &count) in TRANSPORT_MOD5_COUNTS.iter().enumerate() {
        for _ in 0..count {
            arr[pos] = residue as u8;
            pos += 1;
        }
    }
    debug_assert_eq!(pos, CHALLENGE_RING_DIM);

    let mut preimage = [0u8; 31 + 1 + 32];
    preimage[..31].copy_from_slice(TRANSPORT_CHALLENGE_DOMAIN);
    preimage[32..].copy_from_slice(c_seed);

    for step in 0u8..63u8 {
        let i = CHALLENGE_RING_DIM - usize::from(step); // 64 down to 2 (public)
        preimage[31] = step;
        let word = digest_descriptor_bytes(&preimage);
        let j = rem_u256_mod_public_small(&word, i as u64); // 0..i

        // Constant-time swap of arr[i - 1] and arr[j] by scanning k in 0..i.
        let top = arr[i - 1];
        let mut picked = 0u8;
        for (k, slot) in arr[..i].iter_mut().enumerate() {
            let diff = (k ^ j) as u64;
            let eq = core::hint::black_box(1u64 ^ ((diff | diff.wrapping_neg()) >> 63));
            let mask = 0u8.wrapping_sub(eq as u8);
            picked |= *slot & mask;
            *slot = (*slot & !mask) | (top & mask);
        }
        arr[i - 1] = picked;
    }
    arr
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_head_roundtrip_and_tamper_rejects() {
        let mut z_u = [0i8; CHALLENGE_RING_DIM];
        let mut c = [0u8; CHALLENGE_RING_DIM];
        for i in 0..CHALLENGE_RING_DIM {
            // Mix positive and negative values within [-22, 21] and ||z_u||_1 <= 440.
            let v = match i % 5 {
                0 => 0i8,
                1 => 6,
                2 => -8,
                3 => 3,
                _ => -1,
            };
            z_u[i] = v;
            c[i] = v.rem_euclid(5) as u8;
        }
        let packed = PackedTransportHead::pack(&z_u).unwrap();
        assert_eq!(packed.unpack_and_verify(&c).unwrap(), z_u);

        // Serde round-trip via bincode-style JSON / tuple check.
        let json = serde_json::to_string(&packed).unwrap();
        let decoded: PackedTransportHead = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, packed);

        // Tamper 1: out-of-range 6-bit code (44..=63).
        let mut bad_range = packed;
        bad_range.0[0] = (bad_range.0[0] & 0xc0) | 44;
        assert!(bad_range.unpack_and_verify(&c).is_err());

        // Tamper 2: congruence mod 5 mismatch.
        let mut bad_c = c;
        bad_c[0] = (bad_c[0] + 1) % 5;
        assert!(packed.unpack_and_verify(&bad_c).is_err());

        // Tamper 3: L1 norm > 440 (64 * 10 = 640 > 440), encoded directly.
        let mut high_l1 = [10i8; CHALLENGE_RING_DIM];
        assert!(PackedTransportHead::pack(&high_l1).is_err());
        // Construct raw bytes for all +10 (code = 32) and verify unpack rejects L1 > 440.
        let mut raw = [0u8; TRANSPORT_HEAD_PACKED_BYTES];
        for g in 0..16 {
            let u = 32u8;
            raw[3 * g] = u | ((u & 0x03) << 6);
            raw[3 * g + 1] = (u >> 2) | ((u & 0x0f) << 4);
            raw[3 * g + 2] = (u >> 4) | (u << 2);
        }
        let zero_c = [0u8; CHALLENGE_RING_DIM];
        assert!(PackedTransportHead(raw).unpack_and_verify(&zero_c).is_err());
        high_l1[0] = 22;
        assert!(PackedTransportHead::pack(&high_l1).is_err());
    }

    #[test]
    fn mod5_challenge_has_exact_composition_and_barrett_matches_exact() {
        for seed_byte in 0u8..16 {
            let c = sample_mod5_challenge_ct(&[seed_byte; 32]);
            let mut counts = [0usize; 5];
            for &r in &c {
                assert!(r < 5);
                counts[usize::from(r)] += 1;
            }
            assert_eq!(counts, TRANSPORT_MOD5_COUNTS);
        }
        // Check Barrett reduction against u128 modular arithmetic across all divisors 2..=64.
        let word: [u8; 32] = core::array::from_fn(|i| (i as u8).wrapping_mul(37).wrapping_add(11));
        for m in 2u64..=64 {
            let mut exact = 0u128;
            for &b in word.iter().rev() {
                exact = ((exact << 8) | u128::from(b)) % u128::from(m);
            }
            assert_eq!(rem_u256_mod_public_small(&word, m), exact as usize);
        }
    }
}
