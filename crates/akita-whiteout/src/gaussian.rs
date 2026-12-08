//! Constant-time discrete Gaussian sampling and pure statistical-ZK `Rej1`.
//!
//! All secret-dependent sampling and rejection decisions execute inside
//! [`akita_constant_time::run_secret`] (enabling Arm `FEAT_DIT` on supported
//! hardware) using full-table constant-time CDT scans, branchless fixed-point
//! range reduction and polynomial evaluation for `exp(-x)`, and zero
//! secret-indexed memory accesses or secret-dependent floating-point branches.

use akita_constant_time::run_secret;
use rand_chacha::ChaCha20Rng;
use rand_core::{CryptoRng, RngCore, SeedableRng};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::error::WhiteoutProverError;

/// Falcon base standard deviation `σ_0 = 1.55`.
pub const BASE_SIGMA_155: f64 = 1.55;

/// Minimum supported standard deviation for [`sample_gaussian_i32_vec`].
pub const MIN_GAUSSIAN_SIGMA: f64 = BASE_SIGMA_155;

/// Maximum supported standard deviation for `i32` Gaussian samples (`2^28`).
pub const MAX_GAUSSIAN_SIGMA: f64 = (1u64 << 28) as f64;

/// Default Rayon chunk size for parallel Gaussian sampling (`16,384` samples).
const SAMPLE_CHUNK_LEN: usize = 1 << 14;

/// Default Rayon chunk size for parallel `Rej1` inner-product/norm pass.
const REJ1_CHUNK_LEN: usize = 1 << 15;

/// `1.0` in Q64 fixed point (`2^64`).
const ONE_Q64: u128 = 1u128 << 64;

/// High 64 bits of `ln(2) * 2^128` (`floor(ln(2) * 2^64)`).
const LN2_HI_Q64: u128 = 0xb172_17f7_d1cf_79ab;

/// Low 64 bits of `ln(2) * 2^128`.
const LN2_LO_Q64: u128 = 0xc9e3_b398_03f2_f6af;

/// `floor((1 / ln(2) - 1) * 2^64)` so `(x + mul_shr64(x, INV_LN2_FRAC_Q64)) >> 64 <= floor(x / ln(2))`.
const INV_LN2_FRAC_Q64: u64 = 0x7154_7652_b82f_e176;

/// Clamp threshold for `exp(-x)`: `128 * ln(2) ≈ 88.72` in Q64.
const MAX_EXP_NEG_X_Q64: u128 = 128 * LN2_HI_Q64;

/// Precomputed `round(2^64 / j)` for `j = 18` down to `2` for Horner evaluation of `exp(-r)`.
const INV_Q64_DESC: [u64; 17] = [
    0x0e38_e38e_38e3_8e39, // 1/18
    0x0f0f_0f0f_0f0f_0f0f, // 1/17
    0x1000_0000_0000_0000, // 1/16
    0x1111_1111_1111_1111, // 1/15
    0x1249_2492_4924_9249, // 1/14
    0x13b1_3b13_b13b_13b1, // 1/13
    0x1555_5555_5555_5555, // 1/12
    0x1745_d174_5d17_45d1, // 1/11
    0x1999_9999_9999_999a, // 1/10
    0x1c71_c71c_71c7_1c72, // 1/9
    0x2000_0000_0000_0000, // 1/8
    0x2492_4924_9249_2492, // 1/7
    0x2aaa_aaaa_aaaa_aaab, // 1/6
    0x3333_3333_3333_3333, // 1/5
    0x4000_0000_0000_0000, // 1/4
    0x5555_5555_5555_5555, // 1/3
    0x8000_0000_0000_0000, // 1/2
];

/// 128-bit CDT for the half-Gaussian `D^+_{1.55}` (`CDF[z] = round(2^128 * Pr[X > z])`).
const CDF_155: [u128; 20] = [
    0x9731fa96ce33beaa95f28503ccbda2bd,
    0x4214fc88358f5c62562d6660c3b9627a,
    0x147e977a5722be70c3cb084413c6ee77,
    0x04640a0062b029f1f7674972e3a73e45,
    0x00a394528f410338ff27d65380a14596,
    0x0010001e4da95f7f3594a26e72c04c13,
    0x00010b80b7d8b376c18e52feafb788e6,
    0x00000b9d275b606fc6c1975553efed8f,
    0x0000005593dd7d688ec1eaed32a05634,
    0x00000001a14ef4311fbfda53c04cc460,
    0x0000000005411dc0f7a28b70dbd116df,
    0x00000000000b2fbfa8f5ea4ddcbbfb6d,
    0x0000000000000fb8fabc64e100b39745,
    0x000000000000000e9561792db7c6525f,
    0x000000000000000008ecd7725eb87a20,
    0x000000000000000000039a7e0798ac30,
    0x0000000000000000000000f5afb9e664,
    0x0000000000000000000000002b29083d,
    0x00000000000000000000000000050040,
    0x00000000000000000000000000000062,
];

/// 128-bit CDT for the half-Gaussian `D^+_{3.10}` (272-bit coset smoothing).
const CDF_310: [u128; 41] = [
    0xc59f6fed948999df80343392656c2459,
    0x8e348bb4d9b05d96915fa7c04a45af4d,
    0x5ecbe1984caf69deeee5cdd0e4217f49,
    0x3a3f4000b22eac3dba82366eac165ee7,
    0x20dabc3d086ee5ae7d52aa9913d9c57e,
    0x10f4d51b1b0dbdcf13ce293b1cd56d05,
    0x07fc88996effc570b5cdeab746ad3d65,
    0x036cf81d9b2bce2ad06c20e6f9b8e34e,
    0x0155fc0a2edb4e0e1c437068c32d06b2,
    0x007913cadb93b50fc24072a24642e417,
    0x0026dfe11cabb544421814904209cd8f,
    0x000b4f0638db463d0b8bf871057e08a1,
    0x0002fa7377858b49966738c2407ee91c,
    0x0000b5ae22e0137ec2660f1b9bc5be8e,
    0x00002725d59c2a5b4fab1125d28f3328,
    0x0000079fe38084a36a33bac86cf3ebb7,
    0x000001577b9ad947c8ae440f768e1fd6,
    0x00000036986825be190c3f629c3aabdd,
    0x00000007d5f941614274c443cefdc2c4,
    0x0000000103e9f7450fcd30bdc249aecf,
    0x000000001e6568222b50fc1f494f2be0,
    0x00000000033534f22e76ba754fff049f,
    0x00000000004e322c769567a37726a6e3,
    0x000000000006b7a076556de7e0137046,
    0x00000000000085402d05e83e1f18e1fd,
    0x000000000000095019398ba1e1d1c611,
    0x000000000000009645a0b0840de29aee,
    0x00000000000000088aa1041e2bd3c214,
    0x00000000000000007012e124d38a30cd,
    0x0000000000000000052deabf0228b648,
    0x000000000000000000373f32532601bb,
    0x00000000000000000002134b788924c8,
    0x0000000000000000000011fe2d2fa6d5,
    0x00000000000000000000008ca0372281,
    0x000000000000000000000003dec58634,
    0x000000000000000000000000189455e1,
    0x000000000000000000000000008cb5fc,
    0x0000000000000000000000000002d617,
    0x00000000000000000000000000000d31,
    0x00000000000000000000000000000037,
    0x00000000000000000000000000000001,
];

/// 128-bit CDT for the half-Gaussian `D^+_{4.40}`.
const CDF_440: [u128; 58] = [
    0xd56fd0a82395f84713ab1c5f18ba7f7d,
    0xabf56fe1fcf80a95206c0ead6f84f425,
    0x8592b335702b4d4166fb94301e65eda0,
    0x63d665671333dd60138f42273dc1fa35,
    0x47ae68faf49a71cd50a436bf0c3f6edf,
    0x315d5e535215bdfa15d066cea3aa9665,
    0x20912c17640182de9af6a7b4fc36dbb6,
    0x148f5d80b55f3dc5c8e4767a4f268850,
    0x0c68cc55ef3b5e022d1c3781665a40d0,
    0x0727b1f936666d726dd988ac304db646,
    0x03f03a71773383d7d6b3b6289121595a,
    0x02117bbc257d5ba4636ac19fea6dee7b,
    0x010929ddaf69c5a212dee50216da5d16,
    0x007e9395664469ad63211036a0502a0d,
    0x003992348e8620eaa6012a7a7e0a8403,
    0x0018f10beeceedfa458fa4d335fbb389,
    0x000a4a0e624d7a0e1e72142a1a526d81,
    0x00040a776854ac60d788240e2b18ebd3,
    0x000182ab7670906e3e2c2d398aa00163,
    0x00008988af3e83f28eb01eb094f34304,
    0x00002e8ad74e67df9fba753d4adc3b8b,
    0x00000efb8b6777d2ea7aa124c553fcfd,
    0x000004965eb3b9a1c91b6564d6cdfb29,
    0x00000155f419f1492ea34b260707c690,
    0x0000005eae69c7e6ff6a9913029da966,
    0x00000018ed0be05c2c40d92400341b8d,
    0x000000063d17b0fab56c68aab2960656,
    0x000000017bffbb341ae4f9b47b587bc0,
    0x0000000055f1adf147178020c83361d8,
    0x000000001279c654a455969d26829904,
    0x0000000003c661d0f32d3d4b3e78cdb1,
    0x0000000000bba73b71e60dd75a8879b6,
    0x000000000022a1025ed93c9068e008f0,
    0x000000000006129851016ede346f65e7,
    0x000000000001030ded9fd8b7e9d969e0,
    0x0000000000002904ce03d3ab377ad991,
    0x000000000000062bd98602dc7107c7f9,
    0x00000000000000e1d650b31162193fdd,
    0x000000000000001eac218a6cbae058b9,
    0x0000000000000003f535a4b952279c48,
    0x00000000000000007c35e90db9102879,
    0x00000000000000000e7758dbb5ddbe59,
    0x00000000000000000199bf63365217b5,
    0x0000000000000000002b116a5d562ef3,
    0x000000000000000000044ce20b5dc9d3,
    0x00000000000000000000686bb3a8cba4,
    0x0000000000000000000009689810f696,
    0x0000000000000000000000ce26954925,
    0x000000000000000000000010c2a77dc8,
    0x0000000000000000000000014b5ad845,
    0x000000000000000000000000184e8c84,
    0x00000000000000000000000001b192de,
    0x000000000000000000000000001cb204,
    0x0000000000000000000000000001cdcc,
    0x00000000000000000000000000001b93,
    0x00000000000000000000000000000190,
    0x00000000000000000000000000000016,
    0x00000000000000000000000000000001,
];

/// 128-bit CDT for the half-Gaussian `D^+_{6.20}`.
const CDF_620: [u128; 81] = [
    0xe10bfa6a6c0ad54ed29db208f6383170,
    0xc27e5be3a0e2ea6852f776c7db36c69b,
    0xa51c1351da8b902be3153e85b30c4493,
    0x899371f190187e21e3e6ac3608d07bb5,
    0x70703fb4baffdf600d9341067a52730e,
    0x5a13f805c2b9eeb6af73d26e48013991,
    0x46b2d2c87cca887c0c24f5b3985d906c,
    0x36557d1330c3c2a26e76c9c32bafffd0,
    0x28debc3e479b2b44c93ca6c37daf1746,
    0x1e13c2068207f2ebe782b9e54339b394,
    0x15a5c851c7ec9ab8c939d76296bb85de,
    0x0f3b9d3b7e12d09dcb52c997a95ccfb8,
    0x0a7a0d861acedd9aa7a8ac3aaaa0fa0e,
    0x070a7ddb09f1a6f57bf1a47c4854052d,
    0x049f6aa5b3d067bcf0193e95aade496f,
    0x02f6df6d7e7830c3fb308b9348b09cc5,
    0x01db35843b2232e5744d7f84c12cbe9a,
    0x01228b01f0d6aa602c6523aea7f56f8b,
    0x00ad696fe0c4673c41601e543c773f23,
    0x006506677d55b0e9e57b24383059c7da,
    0x0039705673549529eb3796f03710a9e9,
    0x001fde45e89292fbbf79d05f0c79cade,
    0x001140886259967193fa8cc915d21d49,
    0x00091caba2747b92a9cc19c4bccb4e58,
    0x0004b1ebc2864fc24e1e46254ae2724e,
    0x00025c1b783d3ca6c23ebb8d09f486d5,
    0x0001282a9fbfb0069b765792af22e843,
    0x00008d9dac067dac2f85b30cd67e013a,
    0x0000420a8fdfa6495aaf0d97b0ae79e0,
    0x00001e08d73828733ead97cf20f9d2be,
    0x00000d51ee7bd36bc8342565b307de33,
    0x000005c2a5ef90a664025f4f63f2bea5,
    0x0000026dd3a7f9462bed39f13ae58b92,
    0x000000ffaa1b3f12ea07e7b99fabac9e,
    0x000000667d0232a7f579d24b8bd3472c,
    0x000000280e498d543f2ff510f821a630,
    0x0000000f433b45c11aa0135e2bae8780,
    0x00000005ab6a3ca8296243e362ba2be5,
    0x000000020d9b0dc3f3ba96ae531f05b8,
    0x00000000b98cf861824c10c80eb78977,
    0x000000003fda9cc802a566cf21fce7f2,
    0x00000000156b9852a7313df6d48ba2f9,
    0x0000000007011a98997b5bb88ad6cc27,
    0x00000000023b87966c8ef22ab022d835,
    0x0000000000b1908f0f52642ec08ab77a,
    0x000000000035c575c9ae88be7554f1cc,
    0x00000000000fdf10186684fd29f6efa9,
    0x00000000000490e6a579838cf5d8011f,
    0x00000000000147c2a513c2455253fccb,
    0x000000000000599300b2b9622af5c2df,
    0x00000000000017dbe5564ffb6328ab1f,
    0x00000000000006319c12f73f7567e130,
    0x00000000000001912c3ff543a89c4f07,
    0x0000000000000062ebfd677297bc7b8d,
    0x0000000000000017c5bcbee8e67c52b1,
    0x0000000000000005914fefa13e8649d6,
    0x0000000000000001455354efb44668ee,
    0x0000000000000000485da42ff78c32c8,
    0x00000000000000000faffaa1217f6682,
    0x000000000000000003506a78f2ef5270,
    0x000000000000000000aeabde2dd530ce,
    0x000000000000000000230b882812d87f,
    0x00000000000000000006da1fb71f877a,
    0x000000000000000000014e39b4b554d0,
    0x000000000000000000003e0ef91be70b,
    0x000000000000000000000b3aa238960e,
    0x0000000000000000000001fadff41a91,
    0x0000000000000000000000571850c12e,
    0x00000000000000000000000e955647f6,
    0x0000000000000000000000026128a9e3,
    0x00000000000000000000000060db61d2,
    0x0000000000000000000000000f01cf2d,
    0x00000000000000000000000002440c19,
    0x000000000000000000000000005556fb,
    0x000000000000000000000000000c3c1e,
    0x0000000000000000000000000001b590,
    0x00000000000000000000000000003b91,
    0x000000000000000000000000000007e7,
    0x00000000000000000000000000000105,
    0x00000000000000000000000000000021,
    0x00000000000000000000000000000004,
];

/// Branchless `a < b` on `u128`, returning `1` if `a < b` else `0`.
///
/// Uses `overflowing_sub` (`subs`/`sbcs`/`cset` on aarch64 under `FEAT_DIT`,
/// `sub`/`sbb`/`adc` on x86_64) for constant-time borrow extraction.
#[inline(always)]
const fn ct_lt_u128(a: u128, b: u128) -> u32 {
    a.overflowing_sub(b).1 as u32
}

/// Branchless `a >= b` on `u128`, returning `1` if `a >= b` else `0`.
#[inline(always)]
const fn ct_ge_u128(a: u128, b: u128) -> u32 {
    1 ^ ct_lt_u128(a, b)
}

/// Branchless `a <= b` on `u128`, returning `1` if `a <= b` else `0`.
#[inline(always)]
const fn ct_le_u128(a: u128, b: u128) -> u32 {
    1 ^ ct_lt_u128(b, a)
}

/// Branchless `a <= b` on `u32`, returning `1` if `a <= b` else `0`.
#[inline(always)]
const fn ct_le_u32(a: u32, b: u32) -> u32 {
    let diff = (b as i64) - (a as i64);
    1 ^ (((diff >> 63) & 1) as u32)
}

/// Branchless `max(a, b)` on `u32`.
#[inline(always)]
const fn ct_max_u32(a: u32, b: u32) -> u32 {
    let lt = ct_le_u32(a, b);
    let mask = 0u32.wrapping_sub(lt);
    a ^ ((a ^ b) & mask)
}

/// Branchless `select(cond, when_true, when_false)` where `cond ∈ {0, 1}`.
#[inline(always)]
const fn ct_select_u128(cond: u32, when_true: u128, when_false: u128) -> u128 {
    let mask = 0u128.wrapping_sub(cond as u128);
    when_false ^ ((when_false ^ when_true) & mask)
}

/// Branchless `select(cond, when_true, when_false)` on `u32` where `cond ∈ {0, 1}`.
#[inline(always)]
const fn ct_select_u32(cond: u32, when_true: u32, when_false: u32) -> u32 {
    let mask = 0u32.wrapping_sub(cond);
    when_false ^ ((when_false ^ when_true) & mask)
}

/// Exact `(a * b) >> 64` for `a: u128`, `b: u64` with zero overflow.
#[inline(always)]
const fn mul_u128_u64_shr64(a: u128, b: u64) -> u128 {
    let a_lo = a as u64;
    let a_hi = (a >> 64) as u64;
    let b128 = b as u128;
    let lo_hi = ((a_lo as u128) * b128) >> 64;
    (a_hi as u128) * b128 + lo_hi
}

/// Constant-time check that `shift < 128` and the low `shift` bits of `word` are all zero.
///
/// Uses a 7-stage constant-time barrel shifter with zero secret-dependent shift counts.
#[inline(always)]
const fn ct_low_bits_zero_u128(word: u128, shift: u32) -> u32 {
    let in_range = ct_lt_u128(shift as u128, 128);
    let s = ct_select_u32(in_range, shift, 0);
    // Compute mask = (1u128 << s) - 1 via barrel-shifting `1u128` left by `s`.
    let mut pow2 = 1u128;
    pow2 = ct_select_u128((s >> 6) & 1, pow2 << 64, pow2);
    pow2 = ct_select_u128((s >> 5) & 1, pow2 << 32, pow2);
    pow2 = ct_select_u128((s >> 4) & 1, pow2 << 16, pow2);
    pow2 = ct_select_u128((s >> 3) & 1, pow2 << 8, pow2);
    pow2 = ct_select_u128((s >> 2) & 1, pow2 << 4, pow2);
    pow2 = ct_select_u128((s >> 1) & 1, pow2 << 2, pow2);
    pow2 = ct_select_u128(s & 1, pow2 << 1, pow2);
    let low_bits = word & pow2.wrapping_sub(1);
    let is_zero = ct_lt_u128(low_bits, 1);
    in_range & is_zero
}

/// Constant-time fixed-point evaluation of `exp(-x)` for `x = x_q64 / 2^64 >= 0`.
///
/// Returns `(mantissa_q64, shift)` representing `mantissa_q64 * 2^{-(64 + shift)}`
/// with `mantissa_q64 ∈ [2^63, 2^64]` for `x < 128 * ln(2)` (or `(0, 128)` when
/// `x >= 128 * ln(2)`). Relative error is below `2^-60` (`< 1e-18`) across the
/// full representable range, with zero secret-dependent branches or floats.
#[must_use]
pub fn exp_neg_mantissa_shift_ct(x_q64: u128) -> (u128, u32) {
    let overflow = ct_ge_u128(x_q64, MAX_EXP_NEG_X_Q64);
    let x = ct_select_u128(overflow, 0, x_q64);

    // Range reduction: x = k * ln(2) + r with r in [0, ln(2)).
    let mut k = (x + mul_u128_u64_shr64(x, INV_LN2_FRAC_Q64)) >> 64;
    let k_ln2 = k * LN2_HI_Q64 + ((k * LN2_LO_Q64) >> 64);
    let r0 = x.wrapping_sub(k_ln2);
    let adj = ct_ge_u128(r0, LN2_HI_Q64);
    k += u128::from(adj);
    let k_ln2_adj = k * LN2_HI_Q64 + ((k * LN2_LO_Q64) >> 64);
    // Guard against 1-ULP rounding overshoot when x is within 1 ULP of k * ln(2).
    let underflow = ct_lt_u128(x, k_ln2_adj);
    let r = ct_select_u128(underflow, 0, x.wrapping_sub(k_ln2_adj));

    // Alternating nested Horner evaluation of exp(-r) on r in [0, ln(2)]:
    //   a_18 = 1, a_{j-1} = 1 - (r / j) * a_j.
    // Every intermediate stays strictly in [0.3, 1.0] (Q64: [0.3 * 2^64, 2^64]).
    let mut acc = ONE_Q64;
    for &inv_j in &INV_Q64_DESC {
        let rj = (r * u128::from(inv_j)) >> 64;
        let prod = (rj * acc) >> 64;
        acc = ONE_Q64 - prod;
    }
    let prod1 = mul_u128_u64_shr64(acc, r as u64);
    let mantissa = ONE_Q64 - prod1;

    let out_mantissa = ct_select_u128(overflow, 0, mantissa);
    let out_shift = ct_select_u32(overflow, 128, k as u32);
    (out_mantissa, out_shift)
}

/// Convert the `(mantissa_q64, shift)` output of [`exp_neg_mantissa_shift_ct`]
/// into an `f64` value (intended for diagnostics and accuracy tests, not secret paths).
#[must_use]
pub fn exp_neg_ct_to_f64(x_q64: u128) -> f64 {
    let (mantissa, shift) = exp_neg_mantissa_shift_ct(x_q64);
    if mantissa == 0 {
        0.0
    } else {
        (mantissa as f64) * 2.0_f64.powi(-(64 + shift as i32))
    }
}

/// Constant-time Bernoulli sample with probability `exp(-x_q64 / 2^64)`.
///
/// Returns `1` on accept and `0` on reject.
#[inline]
fn ber_exp_ct(x_q64: u128, rng: &mut impl RngCore) -> u32 {
    let (mantissa, shift) = exp_neg_mantissa_shift_ct(x_q64);
    let w0 = u128::from(rng.next_u64()) | (u128::from(rng.next_u64()) << 64);
    let w1 = rng.next_u64();
    let pow2_ok = ct_low_bits_zero_u128(w0, shift);
    let mant_ok = ct_lt_u128(u128::from(w1), mantissa);
    pow2_ok & mant_ok
}

/// Constant-time full-table scan over a 128-bit CDT.
#[inline]
fn sample_cdt_ct(table: &[u128], rng: &mut impl RngCore) -> u32 {
    let u = u128::from(rng.next_u64()) | (u128::from(rng.next_u64()) << 64);
    let mut z = 0u32;
    for &entry in table {
        z += ct_lt_u128(u, entry);
    }
    z
}

/// Precomputed public sampler parameters for a target `sigma >= 1.55`.
#[derive(Clone, Copy, Debug)]
struct SamplerPlan {
    /// Power-of-two coset shift `m >= 0` (`S = 2^m`).
    shift_m: u32,
    /// Proposal CDT table (`CDF_155`, `CDF_310`, `CDF_440`, or `CDF_620`).
    table: &'static [u128],
    /// `ceil(2^64 / (2 * sigma_base^2))` in Q64 (always `< 2^62`).
    inv_2sigma_base_sq_q64: u64,
    /// `floor(2^64 / (2 * sigma_prop^2))` in Q64 (always `< 2^62`).
    inv_2sigma_prop_sq_q64: u64,
}

impl SamplerPlan {
    fn for_sigma(sigma: f64) -> Result<Self, WhiteoutProverError> {
        if !sigma.is_finite() || sigma < MIN_GAUSSIAN_SIGMA || sigma > MAX_GAUSSIAN_SIGMA {
            return Err(WhiteoutProverError::InvalidParameters(format!(
                "gaussian sigma {sigma} must be finite and in [{MIN_GAUSSIAN_SIGMA}, {MAX_GAUSSIAN_SIGMA}]"
            )));
        }

        // For sigma < 3.10: no coset shift (m = 0, exact centered discrete Gaussian).
        // For sigma >= 3.10: pick m = floor(log2(sigma / 3.10)) so sigma_base = sigma / 2^m
        // lies in [3.10, 6.20), guaranteeing >= 272 bits of coset smoothing.
        let (shift_m, sigma_base, sigma_prop, table): (u32, f64, f64, &'static [u128]) =
            if sigma < 3.10 {
                if (sigma - 1.55).abs() <= 1e-12 {
                    (0, 1.55, 1.55, &CDF_155)
                } else {
                    (0, sigma, 3.10, &CDF_310)
                }
            } else {
                let ratio = sigma / 3.10;
                let mut m = ratio.log2().floor().max(0.0) as u32;
                let mut base = sigma / (1u64 << m) as f64;
                // Handle floating-point boundary rounding around powers of two.
                while base >= 6.20 {
                    m += 1;
                    base = sigma / (1u64 << m) as f64;
                }
                while m > 0 && base < 3.10 - 1e-12 {
                    m -= 1;
                    base = sigma / (1u64 << m) as f64;
                }
                if base <= 3.10 + 1e-12 {
                    (m, base.min(3.10), 3.10, &CDF_310)
                } else if base <= 4.40 {
                    (m, base, 4.40, &CDF_440)
                } else {
                    (m, base, 6.20, &CDF_620)
                }
            };

        let scale64 = (1u128 << 64) as f64;
        let inv_base = (scale64 / (2.0 * sigma_base * sigma_base)).ceil() as u64;
        let inv_prop = (scale64 / (2.0 * sigma_prop * sigma_prop)).floor() as u64;
        debug_assert!(inv_base >= inv_prop);

        Ok(Self {
            shift_m,
            table,
            inv_2sigma_base_sq_q64: inv_base,
            inv_2sigma_prop_sq_q64: inv_prop,
        })
    }

    /// Sample one `i32` from `D_sigma` in constant time per rejection trial.
    #[inline]
    fn sample_one(&self, rng: &mut impl RngCore, bit_buf: &mut u64, bit_pos: &mut u32) -> i32 {
        let m = self.shift_m;
        let u: u32 = if m == 0 {
            0
        } else {
            let mask = (1u32 << m) - 1;
            rng.next_u32() & mask
        };
        // Exact representation of c = u / 2^m in Q32 (m <= 28 < 32).
        let c_q32: u64 = if m == 0 {
            0
        } else {
            u64::from(u) << (32 - m)
        };

        loop {
            if *bit_pos >= 64 {
                *bit_buf = rng.next_u64();
                *bit_pos = 0;
            }
            let b = (*bit_buf & 1) as u32;
            *bit_buf >>= 1;
            *bit_pos += 1;

            let k_raw = sample_cdt_ct(self.table, rng);
            // Branchless bimodal fold:
            //   b = 0 => k_out = -k_raw (<= 0), |k_out - c| = k_raw + c
            //   b = 1 => k_out = k_raw + 1 (>= 1), |k_out - c| = k_raw + (1 - c)
            let b_mask_i32 = 0i32.wrapping_sub(b as i32);
            let k_out = (b_mask_i32 & (2 * k_raw as i32)) - (k_raw as i32) + (b as i32);

            let b_mask_u64 = 0u64.wrapping_sub(u64::from(b));
            let one_minus_c = (1u64 << 32) - c_q32;
            let frac_q32 = c_q32 ^ ((c_q32 ^ one_minus_c) & b_mask_u64);
            let dist_q32 = (u64::from(k_raw) << 32) + frac_q32;
            let dist_sq_q64 = u128::from(dist_q32) * u128::from(dist_q32);

            let term1 = mul_u128_u64_shr64(dist_sq_q64, self.inv_2sigma_base_sq_q64);
            let term2 = u128::from(k_raw)
                * u128::from(k_raw)
                * u128::from(self.inv_2sigma_prop_sq_q64);
            let under = ct_lt_u128(term1, term2);
            let x_q64 = ct_select_u128(under, 0, term1.wrapping_sub(term2));

            if ber_exp_ct(x_q64, rng) == 1 {
                let val = (i64::from(k_out) << m) - i64::from(u);
                if val >= i64::from(i32::MIN) && val <= i64::from(i32::MAX) {
                    return val as i32;
                }
            }
        }
    }
}

/// Sample `len` independent coordinates from the centered discrete Gaussian `D_sigma`
/// over `Z`, returning `Vec<i32>`.
///
/// Supports any `sigma` in `[1.55, 2^28]`, including exact power-of-two multiples
/// `1.55 * 2^k` (for `k >= 1`, `sigma / 2^{k-1} = 3.10` hits the 41-entry L1-resident
/// `CDF_310` table with 88.6% acceptance and >272 bits of coset smoothing).
///
/// Independent 32-byte per-chunk seeds are drawn sequentially from `rng` first,
/// and all chunk sampling runs in parallel inside [`akita_constant_time::run_secret`].
///
/// # Errors
///
/// Returns [`WhiteoutProverError::InvalidParameters`] if `sigma` is out of range, or
/// [`WhiteoutProverError::SecretPool`] if the constant-time worker pool fails to start.
pub fn sample_gaussian_i32_vec<R: RngCore + CryptoRng>(
    len: usize,
    sigma: f64,
    rng: &mut R,
) -> Result<Vec<i32>, WhiteoutProverError> {
    let plan = SamplerPlan::for_sigma(sigma)?;
    if len == 0 {
        return Ok(Vec::new());
    }

    let num_chunks = len.div_ceil(SAMPLE_CHUNK_LEN);
    let mut chunk_seeds = Vec::with_capacity(num_chunks);
    for _ in 0..num_chunks {
        let mut seed = [0u8; 32];
        rng.fill_bytes(&mut seed);
        chunk_seeds.push(seed);
    }

    run_secret(move || {
        let mut out = vec![0i32; len];
        #[cfg(feature = "parallel")]
        {
            out.par_chunks_mut(SAMPLE_CHUNK_LEN)
                .zip(chunk_seeds.par_iter())
                .for_each(|(chunk, seed)| {
                    let mut local_rng = ChaCha20Rng::from_seed(*seed);
                    let mut bit_buf = 0u64;
                    let mut bit_pos = 64u32;
                    for slot in chunk.iter_mut() {
                        *slot = plan.sample_one(&mut local_rng, &mut bit_buf, &mut bit_pos);
                    }
                });
        }
        #[cfg(not(feature = "parallel"))]
        {
            for (chunk, seed) in out.chunks_mut(SAMPLE_CHUNK_LEN).zip(chunk_seeds.iter()) {
                let mut local_rng = ChaCha20Rng::from_seed(*seed);
                let mut bit_buf = 0u64;
                let mut bit_pos = 64u32;
                for slot in chunk.iter_mut() {
                    *slot = plan.sample_one(&mut local_rng, &mut bit_buf, &mut bit_pos);
                }
            }
        }
        out
    })
    .map_err(|err| WhiteoutProverError::SecretPool(err.to_string()))
}

/// Public parameters and outcome statistics from [`rej1_decide_with_stats_ct`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rej1Outcome {
    /// Whether the candidate response was accepted by `Rej1` and the public region `B`.
    pub accepted: bool,
    /// Exact squared Euclidean norm `||z_priv||_2^2`.
    pub norm_z_sq: u128,
    /// Exact infinity norm `max_i |z_priv[i]|`.
    pub max_abs_z: u32,
}

/// Normalize a positive public `f64` value `val` into `(mantissa: u64, shift: u32)`
/// such that `val ≈ mantissa * 2^{-shift}` with `mantissa ∈ [2^63, 2^64)` (full 53-bit
/// `f64` precision with zero underflow even for `sigma ~ 2^28`).
fn normalize_public_f64(val: f64) -> Result<(u64, u32), WhiteoutProverError> {
    if !val.is_finite() || val <= 0.0 {
        return Err(WhiteoutProverError::InvalidParameters(format!(
            "expected positive finite value, got {val}"
        )));
    }
    let bits = val.to_bits();
    let exp_biased = ((bits >> 52) & 0x7ff) as i32;
    if exp_biased == 0 {
        return Err(WhiteoutProverError::InvalidParameters(
            "subnormal positive value in Rej1".into(),
        ));
    }
    let exp = exp_biased - 1023; // val = (1 + frac) * 2^exp
    let sig53 = (1u64 << 52) | (bits & ((1u64 << 52) - 1));
    // Shift left by 11 so sig64 is in [2^63, 2^64): val = sig64 * 2^{exp - 63}.
    let sig64 = sig53 << 11;
    let shift_signed = 63 - exp;
    if !(0..=180).contains(&shift_signed) {
        return Err(WhiteoutProverError::InvalidParameters(format!(
            "public scale exponent out of range: shift={shift_signed}"
        )));
    }
    Ok((sig64, shift_signed as u32))
}

/// Exact 128×64 -> Q64 scaled product: computes `floor(a * mant * 2^{64 - shift})`,
/// clamping at `128 * 2^64` (well above `MAX_EXP_NEG_X_Q64`) in constant time.
///
/// `shift` is a **public** parameter derived solely from `sigma`.
#[inline]
const fn scale_u128_to_q64_public_shift(a: u128, mant: u64, shift: u32) -> u128 {
    let a_lo = a as u64;
    let a_hi = (a >> 64) as u64;
    let m = mant as u128;
    let p_lo = (a_lo as u128) * m;
    let p_hi = (a_hi as u128) * m + (p_lo >> 64);
    // Exact 192-bit value is (p_hi << 64) | (p_lo & u64::MAX).
    // We want (value << 64) >> shift = value >> (shift - 64) when shift >= 64,
    // or value << (64 - shift) when shift < 64.
    let cap = 128u128 << 64;
    if shift >= 64 {
        let rshift = shift - 64;
        if rshift == 0 {
            let too_big = ct_ge_u128(p_hi, 1u128 << 64);
            let combined = (p_hi << 64) | (p_lo & (u64::MAX as u128));
            let over_cap = too_big | ct_ge_u128(combined, cap);
            ct_select_u128(over_cap, cap, combined)
        } else if rshift < 64 {
            let hi_overflow = ct_ge_u128(p_hi >> rshift, 1u128 << 64);
            let upper = (p_hi >> rshift) << 64;
            let mid = (p_hi & ((1u128 << rshift) - 1)) << (64 - rshift);
            let lower = (p_lo & (u64::MAX as u128)) >> rshift;
            let combined = upper | mid | lower;
            let over_cap = hi_overflow | ct_ge_u128(combined, cap);
            ct_select_u128(over_cap, cap, combined)
        } else if rshift < 192 {
            let s = rshift - 64;
            let combined = if s < 128 { p_hi >> s } else { 0 };
            let over_cap = ct_ge_u128(combined, cap);
            ct_select_u128(over_cap, cap, combined)
        } else {
            0
        }
    } else {
        let lshift = 64 - shift;
        let combined_base = (p_hi << 64) | (p_lo & (u64::MAX as u128));
        let hi_overflow = ct_ge_u128(p_hi, 1u128 << (64 - lshift));
        let shifted = combined_base << lshift;
        let over_cap = hi_overflow | ct_ge_u128(shifted, cap);
        ct_select_u128(over_cap, cap, shifted)
    }
}

/// Constant-time one-sided joint `Rej1` decision returning [`Rej1Outcome`].
///
/// Computes `dot_zv = <z_priv, shift_v>`, `norm_v_sq = ||shift_v||_2^2`,
/// `norm_z_sq = ||z_priv||_2^2`, and `max_abs_z = ||z_priv||_inf` in a single
/// parallel pass inside [`akita_constant_time::run_secret`], checks
/// `norm_z_sq <= h_priv` and `max_abs_z <= l_box`, and evaluates the exact
/// `Rej1` Bernoulli predicate:
///
/// ```text
/// u * M <= exp((-2 <z_priv, shift_v> + ||shift_v||_2^2) / (2 * sigma^2))
/// ```
///
/// where `M = exp(tau_rej / alpha + 1 / (2 * alpha^2))`, using constant-time
/// fixed-point arithmetic with zero secret branches.
///
/// # Errors
///
/// Returns [`WhiteoutProverError::InvalidParameters`] on length mismatch or
/// invalid public parameters (`sigma`, `alpha`, `tau_rej`), or
/// [`WhiteoutProverError::SecretPool`] if the secret-work pool fails to start.
#[allow(clippy::too_many_arguments)]
pub fn rej1_decide_with_stats_ct<R: RngCore + CryptoRng>(
    z_priv: &[i32],
    shift_v: &[i32],
    sigma: f64,
    alpha: f64,
    tau_rej: f64,
    h_priv: u128,
    l_box: u32,
    rng: &mut R,
) -> Result<Rej1Outcome, WhiteoutProverError> {
    if z_priv.len() != shift_v.len() {
        return Err(WhiteoutProverError::InvalidParameters(format!(
            "rej1 length mismatch: z_priv has {}, shift_v has {}",
            z_priv.len(),
            shift_v.len()
        )));
    }
    if !sigma.is_finite() || sigma <= 0.0 {
        return Err(WhiteoutProverError::InvalidParameters(format!(
            "rej1 sigma must be positive and finite, got {sigma}"
        )));
    }
    if !alpha.is_finite() || alpha <= 0.0 {
        return Err(WhiteoutProverError::InvalidParameters(format!(
            "rej1 alpha must be positive and finite, got {alpha}"
        )));
    }
    if !tau_rej.is_finite() || tau_rej <= 0.0 {
        return Err(WhiteoutProverError::InvalidParameters(format!(
            "rej1 tau_rej must be positive and finite, got {tau_rej}"
        )));
    }

    // Public fixed-point parameters computed solely from (sigma, alpha, tau_rej).
    let (inv_mant, inv_shift) = normalize_public_f64(1.0 / (2.0 * sigma * sigma))?;
    let ln_m = tau_rej / alpha + 1.0 / (2.0 * alpha * alpha);
    if !ln_m.is_finite() || ln_m < 0.0 || ln_m >= 64.0 {
        return Err(WhiteoutProverError::InvalidParameters(format!(
            "rej1 ln(M)={ln_m} out of supported range [0, 64)"
        )));
    }
    let ln_m_q64 = (ln_m * (ONE_Q64 as f64)).round() as i128;

    let mut seed = [0u8; 32];
    rng.fill_bytes(&mut seed);

    run_secret(move || {
        // Single parallel pass computing (dot_zv, norm_v_sq, norm_z_sq, max_abs_z).
        let fold_chunk = |(zs, vs): (&[i32], &[i32])| -> (i128, u128, u128, u32) {
            let mut dot = 0i128;
            let mut nv = 0u128;
            let mut nz = 0u128;
            let mut max_abs = 0u32;
            for (&z, &v) in zs.iter().zip(vs.iter()) {
                let z64 = i64::from(z);
                let v64 = i64::from(v);
                dot += i128::from(z64 * v64);
                nv += (v64 * v64) as u128;
                nz += (z64 * z64) as u128;
                max_abs = ct_max_u32(max_abs, z.unsigned_abs());
            }
            (dot, nv, nz, max_abs)
        };

        #[cfg(feature = "parallel")]
        let (dot_zv, norm_v_sq, norm_z_sq, max_abs_z) = z_priv
            .par_chunks(REJ1_CHUNK_LEN)
            .zip(shift_v.par_chunks(REJ1_CHUNK_LEN))
            .map(fold_chunk)
            .reduce(
                || (0i128, 0u128, 0u128, 0u32),
                |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2, ct_max_u32(a.3, b.3)),
            );

        #[cfg(not(feature = "parallel"))]
        let (dot_zv, norm_v_sq, norm_z_sq, max_abs_z) = fold_chunk((z_priv, shift_v));

        // Exponent negation: x = ln(M) + (2 <z, v> - ||v||_2^2) / (2 * sigma^2).
        // Accept with prob min(1, exp(-x)), i.e. 1 when x <= 0 else exp(-x).
        let num: i128 = (dot_zv << 1).wrapping_sub(norm_v_sq as i128);
        let num_neg = ((num >> 127) & 1) as u32;
        let num_abs = num.unsigned_abs();

        let ratio_abs_q64 = scale_u128_to_q64_public_shift(num_abs, inv_mant, inv_shift);
        // Signed ratio in Q64 (clamped in [-128*2^64, +128*2^64], safely inside i128).
        let ratio_pos = ratio_abs_q64 as i128;
        let ratio_signed = ct_select_u128(
            num_neg,
            ratio_pos.wrapping_neg() as u128,
            ratio_pos as u128,
        ) as i128;
        let x_signed_q64 = ln_m_q64.wrapping_add(ratio_signed);
        let x_is_neg = ((x_signed_q64 >> 127) & 1) as u32;
        let x_pos_q64 = ct_select_u128(x_is_neg, 0, x_signed_q64 as u128);

        let mut local_rng = ChaCha20Rng::from_seed(seed);
        let ber_ok = ber_exp_ct(x_pos_q64, &mut local_rng);
        let norm_ok = ct_le_u128(norm_z_sq, h_priv);
        let box_ok = ct_le_u32(max_abs_z, l_box);
        let accepted = (ber_ok & norm_ok & box_ok) != 0;

        Rej1Outcome {
            accepted,
            norm_z_sq,
            max_abs_z,
        }
    })
    .map_err(|err| WhiteoutProverError::SecretPool(err.to_string()))
}

/// Constant-time one-sided joint `Rej1` decision.
///
/// Convenience wrapper around [`rej1_decide_with_stats_ct`] returning only the
/// acceptance bit.
#[allow(clippy::too_many_arguments)]
pub fn rej1_decide_ct<R: RngCore + CryptoRng>(
    z_priv: &[i32],
    shift_v: &[i32],
    sigma: f64,
    alpha: f64,
    tau_rej: f64,
    h_priv: u128,
    l_box: u32,
    rng: &mut R,
) -> Result<bool, WhiteoutProverError> {
    rej1_decide_with_stats_ct(z_priv, shift_v, sigma, alpha, tau_rej, h_priv, l_box, rng)
        .map(|outcome| outcome.accepted)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand_chacha::ChaCha20Rng;

    #[test]
    fn exp_neg_ct_matches_f64_across_0_to_44() {
        let mut max_rel_err = 0.0_f64;
        // Dense grid across [0, 44], including exact multiples of ln(2) and tiny values.
        for step in 0..=4400 {
            let x = (step as f64) * 0.01;
            let x_q64 = (x * (ONE_Q64 as f64)).round() as u128;
            let exact = (-x).exp();
            let got = exp_neg_ct_to_f64(x_q64);
            let rel_err = (got - exact).abs() / exact;
            if rel_err > max_rel_err {
                max_rel_err = rel_err;
            }
            assert!(
                rel_err < 1e-15,
                "exp(-{x}) rel_err={rel_err:.3e} >= 1e-15 (got={got:.17e}, exact={exact:.17e})"
            );
        }
        // Boundary points near multiples of ln(2).
        for k in 0..=63 {
            for delta in [-1e-12_f64, 0.0, 1e-12] {
                let x = (k as f64) * core::f64::consts::LN_2 + delta;
                if x < 0.0 || x > 44.0 {
                    continue;
                }
                let x_q64 = (x * (ONE_Q64 as f64)).round() as u128;
                let exact = (-x).exp();
                let got = exp_neg_ct_to_f64(x_q64);
                let rel_err = (got - exact).abs() / exact;
                assert!(
                    rel_err < 1e-15,
                    "boundary k={k} x={x}: rel_err={rel_err:.3e}"
                );
            }
        }
        assert!(max_rel_err < 1e-15);
    }

    #[test]
    fn gaussian_moments_and_chi_square_across_scales() {
        let mut rng = ChaCha20Rng::from_seed([0x42u8; 32]);
        let n = 100_000usize;
        let sigmas = [
            1.55,
            1.55 * 16.0,          // 1.55 * 2^4
            1.55 * 4096.0,        // 1.55 * 2^12
            1.55 * 1_048_576.0,   // 1.55 * 2^20
            50_000.0,             // arbitrary non-power-of-two sigma
        ];

        for &sigma in &sigmas {
            let samples = sample_gaussian_i32_vec(n, sigma, &mut rng).unwrap();
            assert_eq!(samples.len(), n);

            let mean = samples.iter().map(|&x| f64::from(x)).sum::<f64>() / (n as f64);
            let var = samples
                .iter()
                .map(|&x| {
                    let d = f64::from(x) - mean;
                    d * d
                })
                .sum::<f64>()
                / (n as f64);
            let m4 = samples
                .iter()
                .map(|&x| {
                    let d = f64::from(x) - mean;
                    d * d * d * d
                })
                .sum::<f64>()
                / (n as f64);
            let kurtosis = m4 / (var * var);

            // Standard error of mean is sigma / sqrt(n); allow 4.5 sigma.
            let se_mean = sigma / (n as f64).sqrt();
            assert!(
                mean.abs() < 4.5 * se_mean,
                "sigma={sigma}: mean={mean} exceeds 4.5*SE ({})",
                4.5 * se_mean
            );

            // Relative standard error of sample variance is sqrt(2/n) ~ 0.0045; allow 3%.
            let rel_var_err = (var - sigma * sigma).abs() / (sigma * sigma);
            assert!(
                rel_var_err < 0.03,
                "sigma={sigma}: var={var} differs from sigma^2={} by {:.3}%",
                sigma * sigma,
                rel_var_err * 100.0
            );

            // Kurtosis of Gaussian is 3.0; allow +-0.12 at N = 100k.
            assert!(
                (kurtosis - 3.0).abs() < 0.12,
                "sigma={sigma}: kurtosis={kurtosis} far from 3.0"
            );

            // 8-bin chi-square goodness-of-fit test on z / sigma.
            // Use half-integer boundaries or exact discrete bin probabilities when sigma is small
            // so the discrete mass at z = 0 is accounted for exactly.
            let bounds = [-1.5_f64, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5];
            let mut counts = [0usize; 8];
            for &x in &samples {
                let t = f64::from(x) / sigma;
                let bin = bounds.iter().filter(|&&b| t >= b).count();
                counts[bin] += 1;
            }
            let probs: [f64; 8] = if sigma <= 1000.0 {
                // Exact discrete Gaussian bin probabilities over Z.
                let r_max = (12.0 * sigma).ceil() as i32;
                let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
                let mut bin_w = [0.0_f64; 8];
                let mut total_w = 0.0_f64;
                for z in -r_max..=r_max {
                    let w = (-(f64::from(z) * f64::from(z)) * inv_2s2).exp();
                    let t = f64::from(z) / sigma;
                    let bin = bounds.iter().filter(|&&b| t >= b).count();
                    bin_w[bin] += w;
                    total_w += w;
                }
                bin_w.map(|w| w / total_w)
            } else {
                let cdfs = [
                    0.06680720126885807,
                    0.15865525393145707,
                    0.3085375387259869,
                    0.5,
                    0.6914624612740131,
                    0.8413447460685429,
                    0.9331927987311419,
                ];
                let mut p = [0.0_f64; 8];
                p[0] = cdfs[0];
                for i in 1..7 {
                    p[i] = cdfs[i] - cdfs[i - 1];
                }
                p[7] = 1.0 - cdfs[6];
                p
            };
            let chi2: f64 = counts
                .iter()
                .zip(probs.iter())
                .map(|(&c, &p)| {
                    if p == 0.0 {
                        assert_eq!(c, 0, "sigma={sigma}: unexpected sample in zero-prob bin");
                        0.0
                    } else {
                        let exp = (n as f64) * p;
                        let diff = (c as f64) - exp;
                        (diff * diff) / exp
                    }
                })
                .sum();
            // 7 degrees of freedom: p = 1e-4 threshold is 29.9.
            assert!(
                chi2 < 30.0,
                "sigma={sigma}: chi2={chi2:.2} too large (counts={counts:?})"
            );
        }
    }

    #[test]
    fn rej1_statistical_independence_and_acceptance_rate() {
        let mut rng = ChaCha20Rng::from_seed([0x99u8; 32]);
        let dim = 256usize;
        let alpha = 16.0_f64;
        let tau_rej = 12.0_f64;
        // Construct a fixed secret shift v with known ||v||_2.
        let shift_v: Vec<i32> = (0..dim)
            .map(|i| if i % 2 == 0 { 100 } else { -100 })
            .collect();
        let norm_v = (shift_v.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>()).sqrt();
        // Common width sigma = alpha * ||v||_2 so ||v|| / sigma = 1 / alpha.
        let sigma = alpha * norm_v;
        let expected_m = (tau_rej / alpha + 1.0 / (2.0 * alpha * alpha)).exp();
        let expected_rate = 1.0 / expected_m;

        // Generous public region B so p_B ≈ 1.
        let h_priv = ((sigma * sigma) * ((dim as f64) * 3.0)) as u128;
        let l_box = (12.0 * sigma) as u32;

        let trials = 4_000usize;
        let mut accepted_count = 0usize;
        let mut sum_z_coord0 = 0.0_f64;
        let mut sum_z_dot_v = 0.0_f64;
        let mut sum_z_sq = 0.0_f64;

        for _ in 0..trials {
            let y = sample_gaussian_i32_vec(dim, sigma, &mut rng).unwrap();
            let z: Vec<i32> = y.iter().zip(&shift_v).map(|(&yi, &vi)| yi + vi).collect();
            let outcome = rej1_decide_with_stats_ct(
                &z, &shift_v, sigma, alpha, tau_rej, h_priv, l_box, &mut rng,
            )
            .unwrap();
            if outcome.accepted {
                accepted_count += 1;
                sum_z_coord0 += f64::from(z[0]);
                let dot: f64 = z
                    .iter()
                    .zip(&shift_v)
                    .map(|(&zi, &vi)| f64::from(zi) * f64::from(vi))
                    .sum();
                sum_z_dot_v += dot;
                sum_z_sq += outcome.norm_z_sq as f64;
            }
        }

        let emp_rate = (accepted_count as f64) / (trials as f64);
        let rate_se = (expected_rate * (1.0 - expected_rate) / (trials as f64)).sqrt();
        assert!(
            (emp_rate - expected_rate).abs() < 4.5 * rate_se,
            "empirical rate {emp_rate:.4} far from 1/M = {expected_rate:.4} (SE={rate_se:.4})"
        );

        // Accepted z must be centered around 0 (NOT around shift_v!):
        // Under unrejected z = y + v, E[<z, v>] = ||v||_2^2 = 2.56e6.
        // Under Rej1-accepted z ~ D_sigma^dim, E[<z, v>] = 0 with SE = sigma * ||v|| / sqrt(accepted).
        let acc_f = accepted_count as f64;
        let mean_dot = sum_z_dot_v / acc_f;
        let se_dot = sigma * norm_v / acc_f.sqrt();
        assert!(
            mean_dot.abs() < 4.5 * se_dot,
            "Rej1 bias detected: E[<z, v>]={mean_dot:.1} (SE={se_dot:.1}, unrejected shift={:.1})",
            norm_v * norm_v
        );

        let mean_c0 = sum_z_coord0 / acc_f;
        let se_c0 = sigma / acc_f.sqrt();
        assert!(
            mean_c0.abs() < 4.5 * se_c0,
            "Rej1 coord0 mean={mean_c0:.1} exceeds 4.5*SE ({:.1})",
            4.5 * se_c0
        );

        // Average per-coordinate variance matches sigma^2.
        let emp_var = sum_z_sq / (acc_f * (dim as f64));
        let rel_var_err = (emp_var - sigma * sigma).abs() / (sigma * sigma);
        assert!(
            rel_var_err < 0.03,
            "accepted variance {emp_var:.1} differs from sigma^2 {:.1} by {:.2}%",
            sigma * sigma,
            rel_var_err * 100.0
        );
    }

    #[test]
    fn rej1_rejects_norm_and_box_violations() {
        let mut rng = ChaCha20Rng::from_seed([0x11u8; 32]);
        let z = vec![10i32, -20, 30, -40];
        let v = vec![0i32; 4];
        let sigma = 100.0;
        let norm_sq: u128 = 100 + 400 + 900 + 1600;
        // Norm cap violated:
        assert!(
            !rej1_decide_ct(&z, &v, sigma, 32.0, 12.0, norm_sq - 1, 100, &mut rng).unwrap()
        );
        // Box cap violated:
        assert!(
            !rej1_decide_ct(&z, &v, sigma, 32.0, 12.0, norm_sq, 39, &mut rng).unwrap()
        );
    }
}
