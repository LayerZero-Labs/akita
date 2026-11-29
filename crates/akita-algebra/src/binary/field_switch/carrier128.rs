//! Pass-fused prover kernels for the F128/F128 switch of 128-bit carriers.
//!
//! The reference prover materializes the host equality table, the batched F162
//! coefficients and the embedded source, then runs every sumcheck round over
//! full tables. These kernels produce the same field elements with fewer passes
//! over the carriers:
//!
//! 1. [`CarrierColumns::new`] computes the column sums `E(x)`, `O(x)` of the
//!    even and odd carriers against the equality weights of point coordinates
//!    `1..` (cache-resident subset tables for the low variables, one product per
//!    block and column for the high ones). The partial rows are the bit
//!    transpose of `(1 + r_0) E + r_0 O`, and the first round message follows
//!    from `(1 + r_0) E` and `E + O` without touching the carriers again.
//! 2. [`bind_first`] binds the first variable while reading each carrier pair
//!    once, writes half-length tables, and returns the second round message.
//! 3. [`fold_round`] binds one more variable and returns the next message in
//!    one pass between two buffers.
//!
//! Every message equals the reference `PackedBinary162` message: the sums
//! are the same field elements, only computed in another order.
//!
//! The kernels run on AArch64 with PMULL and on x86-64 with PCLMUL, AVX-512BW,
//! AVX-512 VBMI and GFNI ([`available`]); elsewhere the prover uses the
//! reference. On x86-64 the entry points refuse to run without those features.

use std::mem::MaybeUninit;

use akita_error::{checked, AkitaError};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::super::host::reduce128;
use super::{row_weights, SwitchField, SwitchPartials, F};
use crate::binary::{product, BinaryField128 as H};

/// Low equality variables resolved by subset tables (`2^LO_VARS / 8` tables of 4 KiB).
const LO_VARS: usize = 8;
/// Output pairs per parallel task in the binding passes.
#[cfg(feature = "parallel")]
const BIND_CHUNK: usize = 1 << 12;
/// Output pairs per task of a kernel-order first binding: its 2048 carriers
/// (32 KiB) are gathered into a task buffer before the arithmetic.
#[cfg(feature = "parallel")]
const KERNEL_BIND_CHUNK: usize = 1 << 10;

/// Whether the pass-fused kernels run on this host with carryless multiply.
pub fn available() -> bool {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        std::arch::is_aarch64_feature_detected!("aes")
            && std::arch::is_aarch64_feature_detected!("pmull")
    }
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("pclmulqdq")
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vbmi")
            && std::arch::is_x86_feature_detected!("gfni")
    }
    #[cfg(not(any(
        all(target_arch = "aarch64", target_endian = "little"),
        target_arch = "x86_64"
    )))]
    {
        false
    }
}

/// On x86-64 the kernels are compiled for features that not every host has:
/// refuse to run them there instead of executing unsupported instructions.
fn ensure_available() -> Result<(), AkitaError> {
    #[cfg(target_arch = "x86_64")]
    if !available() {
        return Err(AkitaError::InvalidInput(
            "carrier kernels need PCLMUL, AVX-512 VBMI and GFNI".into(),
        ));
    }
    Ok(())
}

#[inline(always)]
fn clmul(a: u64, b: u64) -> u128 {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        // SAFETY: every caller is a kernel compiled with the `aes` target
        // feature and reached only after `available()` detected PMULL, or a
        // test on a host that has it.
        unsafe { std::arch::aarch64::vmull_p64(a, b) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{__m128i, _mm_clmulepi64_si128, _mm_cvtsi64_si128};
        // SAFETY: every caller is a kernel compiled with the `pclmulqdq`
        // target feature and reached only after `available()` detected it, or
        // a test on a host that has it. The transmute keeps all 128 bits.
        unsafe {
            std::mem::transmute::<__m128i, u128>(_mm_clmulepi64_si128::<0>(
                _mm_cvtsi64_si128(a as i64),
                _mm_cvtsi64_si128(b as i64),
            ))
        }
    }
    #[cfg(not(any(
        all(target_arch = "aarch64", target_endian = "little"),
        target_arch = "x86_64"
    )))]
    {
        product::portable_clmul(a, b)
    }
}

#[inline(always)]
fn mul128(a: H, b: H) -> H {
    let [a0, a1] = a.to_words();
    let [b0, b1] = b.to_words();
    let d0 = clmul(a0, b0);
    let d1 = clmul(a1, b1);
    let cross = clmul(a0 ^ a1, b0 ^ b1) ^ d0 ^ d1;
    reduce128([
        d0 as u64,
        (d0 >> 64) as u64 ^ cross as u64,
        d1 as u64 ^ (cross >> 64) as u64,
        (d1 >> 64) as u64,
    ])
}

/// Unreduced Karatsuba terms of one F162 product.
#[inline(always)]
fn terms(a: F, b: F) -> [u128; 6] {
    let [a0, a1, a2] = a.0;
    let [b0, b1, b2] = b.0;
    [
        clmul(a0, b0),
        clmul(a1, b1),
        clmul(a2, b2),
        clmul(a0 ^ a1, b0 ^ b1),
        clmul(a0 ^ a2, b0 ^ b2),
        clmul(a1 ^ a2, b1 ^ b2),
    ]
}

#[inline(always)]
fn accumulate(sums: &mut [u128; 6], a: F, b: F) {
    for (sum, term) in sums.iter_mut().zip(terms(a, b)) {
        *sum ^= term;
    }
}

#[inline(always)]
fn finish(sums: [u128; 6]) -> F {
    let [d0, d1, d2, m01, m02, m12] = sums;
    product::reduce(product::karatsuba_product(d0, d1, d2, m01, m02, m12))
}

#[inline(always)]
fn mul162(a: F, b: F) -> F {
    finish(terms(a, b))
}

#[inline(always)]
fn embed(value: u128) -> F {
    F([value as u64, (value >> 64) as u64, 0])
}

#[inline(always)]
fn add_h(a: H, b: H) -> H {
    a + b
}

/// For 8 words, byte `x` of the result holds bit `x` of word `b` at bit `b`.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline(always)]
fn column_bytes8(w: &[u128; 8]) -> [u8; 128] {
    use std::arch::aarch64::*;
    let mut out = [0u8; 128];
    // SAFETY: NEON is part of the AArch64 baseline. The loads read the eight
    // 16-byte words of `w` and the stores write the 128 bytes of `out`.
    unsafe {
        let p = w.as_ptr() as *const u8;
        let v: [uint8x16_t; 8] = std::array::from_fn(|b| vld1q_u8(p.add(16 * b)));
        macro_rules! zip {
            ($a:expr, $b:expr, $z1:ident, $z2:ident, $out:ident) => {
                ($out($z1($a, $b)), $out($z2($a, $b)))
            };
        }
        // u16 lane q: byte q of a word pair.
        let (a0, a1) = zip!(v[0], v[1], vzip1q_u8, vzip2q_u8, vreinterpretq_u16_u8);
        let (a2, a3) = zip!(v[2], v[3], vzip1q_u8, vzip2q_u8, vreinterpretq_u16_u8);
        let (a4, a5) = zip!(v[4], v[5], vzip1q_u8, vzip2q_u8, vreinterpretq_u16_u8);
        let (a6, a7) = zip!(v[6], v[7], vzip1q_u8, vzip2q_u8, vreinterpretq_u16_u8);
        // u32 lane: byte q of four words.
        let (b0, b1) = zip!(a0, a2, vzip1q_u16, vzip2q_u16, vreinterpretq_u32_u16);
        let (b2, b3) = zip!(a1, a3, vzip1q_u16, vzip2q_u16, vreinterpretq_u32_u16);
        let (b4, b5) = zip!(a4, a6, vzip1q_u16, vzip2q_u16, vreinterpretq_u32_u16);
        let (b6, b7) = zip!(a5, a7, vzip1q_u16, vzip2q_u16, vreinterpretq_u32_u16);
        // u64 lane q: byte b is byte q of word b; c_i holds q = 2i, 2i + 1.
        let (c0, c1) = zip!(b0, b4, vzip1q_u32, vzip2q_u32, vreinterpretq_u64_u32);
        let (c2, c3) = zip!(b1, b5, vzip1q_u32, vzip2q_u32, vreinterpretq_u64_u32);
        let (c4, c5) = zip!(b2, b6, vzip1q_u32, vzip2q_u32, vreinterpretq_u64_u32);
        let (c6, c7) = zip!(b3, b7, vzip1q_u32, vzip2q_u32, vreinterpretq_u64_u32);
        let o = out.as_mut_ptr();
        for (i, mut x) in [c0, c1, c2, c3, c4, c5, c6, c7].into_iter().enumerate() {
            // Transpose the 8 x 8 bit matrix in each 64-bit lane.
            macro_rules! stage {
                ($j:literal, $m:expr) => {{
                    let t = vandq_u64(veorq_u64(x, vshrq_n_u64::<$j>(x)), vdupq_n_u64($m));
                    x = veorq_u64(x, veorq_u64(t, vshlq_n_u64::<$j>(t)));
                }};
            }
            stage!(7, 0x00AA_00AA_00AA_00AA);
            stage!(14, 0x0000_CCCC_0000_CCCC);
            stage!(28, 0x0000_0000_F0F0_F0F0);
            vst1q_u8(o.add(16 * i), vreinterpretq_u8_u64(x));
        }
    }
    out
}

/// Byte permutation of [`column_bytes8`] on x86-64: output byte
/// `8 q + 7 - b` (lane `q % 8` of vector `q / 8`) takes byte `q` of word `b`,
/// input byte `16 b + q` of the two loaded vectors.
#[cfg(target_arch = "x86_64")]
const COLUMN_GATHER: [[u8; 64]; 2] = {
    let mut table = [[0u8; 64]; 2];
    let mut q = 0;
    while q < 16 {
        let mut b = 0;
        while b < 8 {
            table[q / 8][8 * (q % 8) + 7 - b] = (16 * b + q) as u8;
            b += 1;
        }
        q += 1;
    }
    table
};

/// For 8 words, byte `x` of the result holds bit `x` of word `b` at bit `b`.
///
/// One VBMI byte permutation per output vector gathers byte `q` of the eight
/// words into lane `q`, word `b` at byte `7 - b`; GFNI then transposes the
/// 8 x 8 bit matrix of each lane: with the identity bytes `1 << j` as the
/// operand, result byte `j` bit `i` is bit `j` of matrix byte `7 - i`, that
/// is bit `8 q + j` of word `i`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn column_bytes8(w: &[u128; 8]) -> [u8; 128] {
    use std::arch::x86_64::{
        _mm512_gf2p8affine_epi64_epi8, _mm512_loadu_si512, _mm512_permutex2var_epi8,
        _mm512_set1_epi64, _mm512_storeu_si512,
    };
    let mut out = [0u8; 128];
    // SAFETY: every caller is a kernel compiled with AVX-512BW, VBMI and GFNI
    // and reached only after `available()` detected them, or a test on such a
    // host. The loads read the 128 bytes of `w`, the stores write the 128
    // bytes of `out`; both are unaligned.
    unsafe {
        let words = w.as_ptr().cast::<u8>();
        let low = _mm512_loadu_si512(words.cast());
        let high = _mm512_loadu_si512(words.add(64).cast());
        let identity = _mm512_set1_epi64(0x8040_2010_0804_0201_u64 as i64);
        for (half, gather) in COLUMN_GATHER.iter().enumerate() {
            let lanes =
                _mm512_permutex2var_epi8(low, _mm512_loadu_si512(gather.as_ptr().cast()), high);
            let bytes = _mm512_gf2p8affine_epi64_epi8::<0>(identity, lanes);
            _mm512_storeu_si512(out.as_mut_ptr().add(64 * half).cast(), bytes);
        }
    }
    out
}

#[cfg(not(any(
    all(target_arch = "aarch64", target_endian = "little"),
    target_arch = "x86_64"
)))]
#[inline(always)]
fn column_bytes8(w: &[u128; 8]) -> [u8; 128] {
    let mut out = [0u8; 128];
    for (b, &word) in w.iter().enumerate() {
        for (x, byte) in out.iter_mut().enumerate() {
            *byte |= (((word >> x) & 1) as u8) << b;
        }
    }
    out
}

/// Subset sums of `weights` in groups of eight: entry `m` of table `g` is the
/// sum of `weights[8g + b]` over the set bits `b` of `m`.
fn subset_tables(weights: &[H]) -> Vec<[H; 256]> {
    weights
        .chunks(8)
        .map(|group| {
            let mut table = [H::ZERO; 256];
            for (bit, &weight) in group.iter().enumerate() {
                let step = 1usize << bit;
                for mask in 0..step {
                    table[mask + step] = table[mask] + weight;
                }
            }
            table
        })
        .collect()
}

fn equality(point: &[H]) -> Result<Vec<H>, AkitaError> {
    let len = checked::pow2(point.len())
        .ok_or_else(|| AkitaError::InvalidInput("field-switch domain size overflow".into()))?;
    let mut output = vec![H::ZERO; len];
    H::equality_weights(point, &mut output);
    Ok(output)
}

/// Bit transpose: bit `x` of row `k` is coordinate bit `k` of `columns[x]`.
fn transpose(columns: &[H; 128]) -> [u128; 128] {
    let mut rows = [0u128; 128];
    for (x, column) in columns.iter().enumerate() {
        let [lo, hi] = column.to_words();
        let value = u128::from(lo) | (u128::from(hi) << 64);
        let mut bits = value;
        while bits != 0 {
            let k = bits.trailing_zeros() as usize;
            rows[k] |= 1u128 << x;
            bits &= bits - 1;
        }
    }
    rows
}

/// Column sums of 128-bit carriers against the point's equality weights,
/// split by carrier parity.
#[derive(Clone, Debug)]
pub struct CarrierColumns {
    r0: H,
    even: [H; 128],
    odd: [H; 128],
}

type ColumnAccumulator = (Vec<H>, Vec<H>);

/// One block of `2 << lo_vars` carriers: add `high * sum_lo` per column and parity.
///
/// # Safety
///
/// The caller must have checked `available()`.
#[cfg_attr(
    all(target_arch = "aarch64", target_endian = "little"),
    target_feature(enable = "aes")
)]
#[cfg_attr(
    target_arch = "x86_64",
    target_feature(enable = "pclmulqdq,avx512f,avx512bw,avx512vbmi,gfni")
)]
unsafe fn column_block(
    words: &[u128],
    tables: &[[H; 256]],
    high: H,
    accumulator: &mut [H],
    inner: &mut [H],
) {
    let mut live = false;
    inner.fill(H::ZERO);
    for (chunk, pairs) in words.chunks(16).enumerate() {
        if pairs.iter().all(|&word| word == 0) {
            continue;
        }
        live = true;
        let (mut even, mut odd) = ([0u128; 8], [0u128; 8]);
        for (k, pair) in pairs.chunks_exact(2).enumerate() {
            (even[k], odd[k]) = (pair[0], pair[1]);
        }
        let (even_bytes, odd_bytes) = (column_bytes8(&even), column_bytes8(&odd));
        let table = &tables[chunk];
        let (inner_even, inner_odd) = inner.split_at_mut(128);
        for x in 0..128 {
            inner_even[x] = add_h(inner_even[x], table[even_bytes[x] as usize]);
            inner_odd[x] = add_h(inner_odd[x], table[odd_bytes[x] as usize]);
        }
    }
    if live {
        for (sum, &value) in accumulator.iter_mut().zip(inner.iter()) {
            *sum = add_h(*sum, mul128(high, value));
        }
    }
}

/// One block of rows of one kernel column: add `weight * sum_lo` per column bit.
///
/// # Safety
///
/// The caller must have checked `available()`.
#[cfg_attr(
    all(target_arch = "aarch64", target_endian = "little"),
    target_feature(enable = "aes")
)]
#[cfg_attr(
    target_arch = "x86_64",
    target_feature(enable = "pclmulqdq,avx512f,avx512bw,avx512vbmi,gfni")
)]
unsafe fn kernel_block(
    words: &[u128],
    tables: &[[H; 256]],
    weight: H,
    accumulator: &mut [H],
    inner: &mut [H],
) {
    let mut live = false;
    inner.fill(H::ZERO);
    for (chunk, eight) in words.chunks(8).enumerate() {
        if eight.iter().all(|&word| word == 0) {
            continue;
        }
        live = true;
        let mut padded = [0u128; 8];
        padded[..eight.len()].copy_from_slice(eight);
        let bytes = column_bytes8(&padded);
        let table = &tables[chunk];
        for (sum, &byte) in inner.iter_mut().zip(&bytes) {
            *sum = add_h(*sum, table[byte as usize]);
        }
    }
    if live {
        for (sum, &value) in accumulator.iter_mut().zip(inner.iter()) {
            *sum = add_h(*sum, mul128(weight, value));
        }
    }
}

impl CarrierColumns {
    /// Read every carrier once. `source` holds `2^point.len()` carriers and
    /// point coordinate zero controls the carrier index's low bit.
    pub fn new(source: &[u128], point: &[H]) -> Result<Self, AkitaError> {
        ensure_available()?;
        let (&r0, tail) = point.split_first().ok_or_else(|| {
            AkitaError::InvalidInput("field switch needs a nonempty point".into())
        })?;
        let expected = checked::pow2(point.len())
            .ok_or_else(|| AkitaError::InvalidInput("field-switch domain size overflow".into()))?;
        if source.len() != expected {
            return Err(AkitaError::InvalidSize {
                expected,
                actual: source.len(),
            });
        }
        let lo_vars = tail.len().min(LO_VARS);
        let tables = subset_tables(&equality(&tail[..lo_vars])?);
        let high = equality(&tail[lo_vars..])?;
        let block = 2usize << lo_vars;
        let init = || -> ColumnAccumulator { (vec![H::ZERO; 256], vec![H::ZERO; 256]) };
        let step = |(mut accumulator, mut inner): ColumnAccumulator,
                    (index, words): (usize, &[u128])| {
            // SAFETY: `new` runs after `available()` (enforced above on
            // x86-64); the block shapes match the subset tables.
            unsafe { column_block(words, &tables, high[index], &mut accumulator, &mut inner) };
            (accumulator, inner)
        };
        #[cfg(feature = "parallel")]
        let (sums, _) = source
            .par_chunks(block)
            .enumerate()
            .with_min_len(8)
            .fold(init, step)
            .reduce(init, |(mut sum, inner), (other, _)| {
                for (x, y) in sum.iter_mut().zip(other) {
                    *x += y;
                }
                (sum, inner)
            });
        #[cfg(not(feature = "parallel"))]
        let (sums, _) = source.chunks(block).enumerate().fold(init(), step);
        Ok(Self {
            r0,
            even: std::array::from_fn(|x| sums[x]),
            odd: std::array::from_fn(|x| sums[128 + x]),
        })
    }

    /// The same sums read from kernel order without a logical copy: kernel
    /// column `c` is the run of logical carriers `r * columns + c`. Point
    /// coordinates below `log2(columns)` select the column and coordinate 0
    /// its parity; the rest select the row.
    pub fn new_kernel(kernel: &[u128], columns: usize, point: &[H]) -> Result<Self, AkitaError> {
        ensure_available()?;
        let expected = checked::pow2(point.len())
            .ok_or_else(|| AkitaError::InvalidInput("field-switch domain size overflow".into()))?;
        if kernel.len() != expected {
            return Err(AkitaError::InvalidSize {
                expected,
                actual: kernel.len(),
            });
        }
        if !columns.is_power_of_two() || columns < 2 || columns > kernel.len() {
            return Err(AkitaError::InvalidInput(
                "kernel order needs a power-of-two column count of at least two".into(),
            ));
        }
        let column_bits = columns.trailing_zeros() as usize;
        let r0 = point[0];
        let column_weights = equality(&point[1..column_bits])?;
        let row_point = &point[column_bits..];
        let lo_vars = row_point.len().min(LO_VARS);
        let tables = subset_tables(&equality(&row_point[..lo_vars])?);
        let high = equality(&row_point[lo_vars..])?;
        let block = 1usize << lo_vars;
        let blocks_per_column = high.len();
        let init = || -> ColumnAccumulator { (vec![H::ZERO; 256], vec![H::ZERO; 128]) };
        let step = |(mut accumulator, mut inner): ColumnAccumulator,
                    (task, words): (usize, &[u128])| {
            let column = task / blocks_per_column;
            let weight = column_weights[column >> 1] * high[task % blocks_per_column];
            let parity = column & 1;
            // SAFETY: `new_kernel` runs after `available()` (enforced above
            // on x86-64); every block of rows matches the subset tables.
            unsafe {
                kernel_block(
                    words,
                    &tables,
                    weight,
                    &mut accumulator[128 * parity..128 * (parity + 1)],
                    &mut inner,
                )
            };
            (accumulator, inner)
        };
        #[cfg(feature = "parallel")]
        let (sums, _) = kernel
            .par_chunks(block)
            .enumerate()
            .with_min_len(8)
            .fold(init, step)
            .reduce(init, |(mut sum, inner), (other, _)| {
                for (x, y) in sum.iter_mut().zip(other) {
                    *x += y;
                }
                (sum, inner)
            });
        #[cfg(not(feature = "parallel"))]
        let (sums, _) = kernel.chunks(block).enumerate().fold(init(), step);
        Ok(Self {
            r0,
            even: std::array::from_fn(|x| sums[x]),
            odd: std::array::from_fn(|x| sums[128 + x]),
        })
    }

    /// The partial rows of the reference `partial_evaluations`.
    pub fn partials(&self) -> SwitchPartials<H> {
        let r0 = self.r0;
        let low = r0 + H::ONE;
        let all: [H; 128] = std::array::from_fn(|x| low * self.even[x] + r0 * self.odd[x]);
        SwitchPartials {
            values: transpose(&all).to_vec(),
        }
    }

    /// The first round's constant and quadratic coefficients for the
    /// row-batching point, as `PackedBinary162::round_product` returns them.
    pub fn first_message(&self, batch_point: &[F]) -> Result<[F; 2], AkitaError> {
        let rows = row_weights::<H>(batch_point)?;
        let low = self.r0 + H::ONE;
        let even = transpose(&self.even.map(|value| low * value));
        let pairs = transpose(&std::array::from_fn(|x| self.even[x] + self.odd[x]));
        let dot = |values: &[u128; 128]| {
            values
                .iter()
                .zip(&rows)
                .fold(F::ZERO, |sum, (&value, &row)| sum + row * embed(value))
        };
        Ok([dot(&even), dot(&pairs)])
    }
}

/// Byte tables of an F2-linear map from 128 bits to F162.
struct ByteMap {
    tables: Box<[[F; 256]; 16]>,
}

impl ByteMap {
    fn new(images: &[F; 128]) -> Self {
        let mut tables = Box::new([[F::ZERO; 256]; 16]);
        for (table, images) in tables.iter_mut().zip(images.chunks_exact(8)) {
            for (bit, &image) in images.iter().enumerate() {
                let step = 1usize << bit;
                for mask in 0..step {
                    table[mask + step] = table[mask] + image;
                }
            }
        }
        Self { tables }
    }

    #[inline(always)]
    fn apply(&self, value: H) -> F {
        let [lo, hi] = value.to_words();
        let mut sum = [0u64; 3];
        for (byte, table) in self.tables[..8].iter().enumerate() {
            let image = table[((lo >> (8 * byte)) & 0xff) as usize].0;
            sum = [sum[0] ^ image[0], sum[1] ^ image[1], sum[2] ^ image[2]];
        }
        for (byte, table) in self.tables[8..].iter().enumerate() {
            let image = table[((hi >> (8 * byte)) & 0xff) as usize].0;
            sum = [sum[0] ^ image[0], sum[1] ^ image[1], sum[2] ^ image[2]];
        }
        F(sum)
    }
}

/// Public inputs of the first binding: equality factors of the remaining
/// variables, the byte tables of the batched-weight map, and the challenge.
struct BindTables<'a> {
    low: &'a [H],
    high: &'a [H],
    map: &'a ByteMap,
    r: F,
}

/// Half-length bound source and batched-weight tables, and the next round's
/// constant and quadratic coefficients.
pub type BoundTables = (Vec<F>, Vec<F>, [F; 2]);

/// Write one chunk of the bound tables and return its pair sums.
///
/// # Safety
///
/// The caller must have checked `available()`. `out_a` and `out_b` have
/// the same even length; `carriers` holds the chunk's carriers in logical
/// order, twice that length.
#[cfg_attr(
    all(target_arch = "aarch64", target_endian = "little"),
    target_feature(enable = "aes")
)]
#[cfg_attr(
    target_arch = "x86_64",
    target_feature(enable = "pclmulqdq,avx512f,avx512bw,avx512vbmi,gfni")
)]
unsafe fn bind_chunk(
    carriers: &[u128],
    start: usize,
    tables: &BindTables<'_>,
    out_a: &mut [MaybeUninit<F>],
    out_b: &mut [MaybeUninit<F>],
) -> [[u128; 6]; 2] {
    let BindTables { low, high, map, r } = *tables;
    let mask = low.len() - 1;
    let shift = low.len().trailing_zeros();
    let mut sums = [[0u128; 6]; 2];
    let mut previous = (F::ZERO, F::ZERO);
    for (offset, ((a, b), pair)) in out_a
        .iter_mut()
        .zip(out_b.iter_mut())
        .zip(carriers.chunks_exact(2))
        .enumerate()
    {
        let j = start + offset;
        let weight = mul128(low[j & mask], high[j >> shift]);
        let bound_b = map.apply(weight);
        let (even, odd) = (pair[0], pair[1]);
        let difference = even ^ odd;
        let mut bound_a = embed(even);
        if difference != 0 {
            bound_a += mul162(r, embed(difference));
        }
        a.write(bound_a);
        b.write(bound_b);
        if offset % 2 == 0 {
            previous = (bound_a, bound_b);
        } else {
            accumulate(&mut sums[0], previous.0, previous.1);
            accumulate(&mut sums[1], previous.0 + bound_a, previous.1 + bound_b);
        }
    }
    sums
}

/// Where the first binding reads its carriers.
#[derive(Clone, Copy)]
enum Source<'a> {
    /// The descriptor's logical (low-column-bit) order.
    Logical(&'a [u128]),
    /// Kernel order: `columns` contiguous runs of `rows` carriers.
    Kernel {
        kernel: &'a [u128],
        columns: usize,
        rows: usize,
    },
}

impl Source<'_> {
    fn len(&self) -> usize {
        match *self {
            Self::Logical(source) => source.len(),
            Self::Kernel { kernel, .. } => kernel.len(),
        }
    }

    /// Logical carriers `first..first + out.len()` of a kernel-order source.
    /// Whole rows read one short run per column into the chunk buffer.
    fn gather(&self, first: usize, out: &mut [u128]) {
        let Self::Kernel {
            kernel,
            columns,
            rows,
        } = *self
        else {
            return;
        };
        if first.is_multiple_of(columns) && out.len().is_multiple_of(columns) {
            let row = first / columns;
            let count = out.len() / columns;
            for (column, run) in kernel.chunks_exact(rows).enumerate() {
                for (offset, &value) in run[row..row + count].iter().enumerate() {
                    out[offset * columns + column] = value;
                }
            }
        } else {
            for (index, slot) in out.iter_mut().enumerate() {
                let carrier = first + index;
                *slot = kernel[(carrier % columns) * rows + carrier / columns];
            }
        }
    }
}

#[cfg(feature = "parallel")]
fn merge_sums(mut left: [[u128; 6]; 2], right: [[u128; 6]; 2]) -> [[u128; 6]; 2] {
    for (left, right) in left.iter_mut().zip(right) {
        for (x, y) in left.iter_mut().zip(right) {
            *x ^= y;
        }
    }
    left
}

/// Bind the first variable at `r` (after [`CarrierColumns::first_message`]).
///
/// Returns the half-length bound source and batched-weight tables and the
/// second round's constant and quadratic coefficients. `point` needs at least
/// two coordinates.
pub fn bind_first(
    source: &[u128],
    point: &[H],
    batch_point: &[F],
    r: F,
) -> Result<BoundTables, AkitaError> {
    bind_with(Source::Logical(source), point, batch_point, r)
}

/// [`bind_first`] reading kernel order (see [`CarrierColumns::new_kernel`]).
///
/// Logical pair `j = r * columns / 2 + c` reads kernel columns `2c` and
/// `2c + 1` at row `r`; each task's outputs span a few rows of every column.
pub fn bind_first_kernel(
    kernel: &[u128],
    columns: usize,
    point: &[H],
    batch_point: &[F],
    r: F,
) -> Result<BoundTables, AkitaError> {
    if !columns.is_power_of_two() || columns < 2 || columns > kernel.len() {
        return Err(AkitaError::InvalidInput(
            "kernel order needs a power-of-two column count of at least two".into(),
        ));
    }
    let source = Source::Kernel {
        kernel,
        columns,
        rows: kernel.len() / columns,
    };
    bind_with(source, point, batch_point, r)
}

fn bind_with(
    source: Source<'_>,
    point: &[H],
    batch_point: &[F],
    r: F,
) -> Result<BoundTables, AkitaError> {
    ensure_available()?;
    let len = source.len();
    if point.len() < 2 {
        return Err(AkitaError::InvalidPointDimension {
            expected: 2,
            actual: point.len(),
        });
    }
    let expected = checked::pow2(point.len())
        .ok_or_else(|| AkitaError::InvalidInput("field-switch domain size overflow".into()))?;
    if len != expected {
        return Err(AkitaError::InvalidSize {
            expected,
            actual: len,
        });
    }
    let rows = row_weights::<H>(batch_point)?;
    // b'(j) = L((1 + r_0) e'(j)) + r L(e'(j)) with L(v) = sum_k rows_k bit_k(v):
    // an F2-linear map of e'(j), tabulated from its basis images.
    let scaled = (point[0] + H::ONE).basis_products();
    let images: [F; 128] = std::array::from_fn(|m| {
        let [lo, hi] = scaled[m].to_words();
        let bits = u128::from(lo) | (u128::from(hi) << 64);
        let mut value = r * rows[m];
        let mut rest = bits;
        while rest != 0 {
            value += rows[rest.trailing_zeros() as usize];
            rest &= rest - 1;
        }
        value
    });
    let map = ByteMap::new(&images);
    let tail = &point[1..];
    let lo_vars = tail.len().min(LO_VARS);
    let low = equality(&tail[..lo_vars])?;
    let high = equality(&tail[lo_vars..])?;
    let half = len / 2;
    let mut a = Vec::with_capacity(half);
    let mut b = Vec::with_capacity(half);
    let tables = BindTables {
        low: &low,
        high: &high,
        map: &map,
        r,
    };
    #[cfg(feature = "parallel")]
    let sums = {
        // Kernel-order tasks first copy their rows into an L1-sized buffer.
        let chunk = match source {
            Source::Logical(_) => BIND_CHUNK,
            Source::Kernel { .. } => KERNEL_BIND_CHUNK,
        }
        .min(half);
        a.spare_capacity_mut()[..half]
            .par_chunks_mut(chunk)
            .zip(b.spare_capacity_mut()[..half].par_chunks_mut(chunk))
            .enumerate()
            .map_init(Vec::new, |local, (index, (out_a, out_b))| {
                let start = index * chunk;
                let carriers = match source {
                    Source::Logical(source) => &source[2 * start..2 * (start + out_a.len())],
                    Source::Kernel { .. } => {
                        local.resize(2 * out_a.len(), 0u128);
                        source.gather(2 * start, local);
                        &local[..]
                    }
                };
                // SAFETY: binding runs after `available()` (enforced above on
                // x86-64); chunks are even and `carriers` covers their pairs.
                unsafe { bind_chunk(carriers, start, &tables, out_a, out_b) }
            })
            .reduce(|| [[0u128; 6]; 2], merge_sums)
    };
    #[cfg(not(feature = "parallel"))]
    let sums = {
        let mut local = Vec::new();
        let carriers = match source {
            Source::Logical(source) => source,
            Source::Kernel { .. } => {
                local.resize(len, 0u128);
                source.gather(0, &mut local);
                &local[..]
            }
        };
        // SAFETY: as above, with one even chunk covering every output.
        unsafe {
            bind_chunk(
                carriers,
                0,
                &tables,
                &mut a.spare_capacity_mut()[..half],
                &mut b.spare_capacity_mut()[..half],
            )
        }
    };
    // SAFETY: the chunks partition the first `half` slots of both buffers
    // and `bind_chunk` wrote every slot of its chunk.
    unsafe {
        a.set_len(half);
        b.set_len(half);
    }
    Ok((a, b, sums.map(finish)))
}

/// # Safety
///
/// The caller must have checked `available()`. Inputs have twice the
/// (even) output length.
#[cfg_attr(
    all(target_arch = "aarch64", target_endian = "little"),
    target_feature(enable = "aes")
)]
#[cfg_attr(
    target_arch = "x86_64",
    target_feature(enable = "pclmulqdq,avx512f,avx512bw,avx512vbmi,gfni")
)]
unsafe fn fold_chunk(
    a: &[F],
    b: &[F],
    r: F,
    out_a: &mut [MaybeUninit<F>],
    out_b: &mut [MaybeUninit<F>],
) -> [[u128; 6]; 2] {
    let mut sums = [[0u128; 6]; 2];
    for i in (0..out_a.len()).step_by(2) {
        let j = 2 * i;
        let a0 = a[j] + mul162(r, a[j] + a[j + 1]);
        let a1 = a[j + 2] + mul162(r, a[j + 2] + a[j + 3]);
        let b0 = b[j] + mul162(r, b[j] + b[j + 1]);
        let b1 = b[j + 2] + mul162(r, b[j + 2] + b[j + 3]);
        out_a[i].write(a0);
        out_a[i + 1].write(a1);
        out_b[i].write(b0);
        out_b[i + 1].write(b1);
        accumulate(&mut sums[0], a0, b0);
        accumulate(&mut sums[1], a0 + a1, b0 + b1);
    }
    sums
}

/// Bind the low variable of `a` and `b` at `r` into `out_a` and `out_b` and
/// return the next round's constant and quadratic coefficients.
///
/// `a` and `b` have the same power-of-two length of at least four. The output
/// buffers are cleared and refilled, keeping their allocations.
pub fn fold_round(
    a: &[F],
    b: &[F],
    r: F,
    out_a: &mut Vec<F>,
    out_b: &mut Vec<F>,
) -> Result<[F; 2], AkitaError> {
    ensure_available()?;
    if a.len() != b.len() || a.len() < 4 || !a.len().is_power_of_two() {
        return Err(AkitaError::InvalidInput(
            "field-switch round tables need equal power-of-two lengths >= 4".into(),
        ));
    }
    let half = a.len() / 2;
    out_a.clear();
    out_b.clear();
    out_a.reserve(half);
    out_b.reserve(half);
    #[cfg(feature = "parallel")]
    let sums = {
        let chunk = BIND_CHUNK.min(half);
        out_a.spare_capacity_mut()[..half]
            .par_chunks_mut(chunk)
            .zip(out_b.spare_capacity_mut()[..half].par_chunks_mut(chunk))
            .zip(a.par_chunks(2 * chunk).zip(b.par_chunks(2 * chunk)))
            .map(|((oa, ob), (a, b))| {
                // SAFETY: folding runs after `available()` (enforced above on
                // x86-64); every chunk is even with inputs of twice its length.
                unsafe { fold_chunk(a, b, r, oa, ob) }
            })
            .reduce(|| [[0u128; 6]; 2], merge_sums)
    };
    #[cfg(not(feature = "parallel"))]
    // SAFETY: as above, with a single even chunk.
    let sums = unsafe {
        fold_chunk(
            a,
            b,
            r,
            &mut out_a.spare_capacity_mut()[..half],
            &mut out_b.spare_capacity_mut()[..half],
        )
    };
    // SAFETY: the chunks partition the first `half` slots of both buffers
    // and `fold_chunk` wrote every slot of its chunk.
    unsafe {
        out_a.set_len(half);
        out_b.set_len(half);
    }
    Ok(sums.map(finish))
}

mod implicit;
pub use implicit::{
    bind_first_implicit, bind_first_kernel_implicit, fold_round_implicit, ImplicitWeights,
};

#[cfg(test)]
mod tests;
