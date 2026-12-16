//! Batched multi-lane SHAKE for public setup matrix derivation.
//!
//! Computes 8 independent SHAKE streams in lockstep on x86-64 AVX-512F,
//! 4 independent streams on x86-64 AVX2, and 3 independent streams (2 ARMv8.2
//! SHA3 NEON lanes plus 1 scalar GPR lane) on AArch64 with `sha3`, producing
//! byte-for-byte identical output to the scalar XOF. Targets without
//! those extensions fall back to the scalar per-page implementation.

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub(super) mod paired;

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use super::small_modulus::ResidueSampler;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use rand_core::{CryptoRng, RngCore};

use super::PublicMatrixDerivation;

/// FIPS 202 SHAKE domain-separation byte.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const SHAKE_SUFFIX: u8 = 0x1f;
/// FIPS 202 multi-rate padding closing bit at the last byte of the rate.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const PAD_END: u8 = 0x80;

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const RC: [u64; 24] = [
    0x0000_0000_0000_0001,
    0x0000_0000_0000_8082,
    0x8000_0000_0000_808a,
    0x8000_0000_8000_8000,
    0x0000_0000_0000_808b,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8009,
    0x0000_0000_0000_008a,
    0x0000_0000_0000_0088,
    0x0000_0000_8000_8009,
    0x0000_0000_8000_000a,
    0x0000_0000_8000_808b,
    0x8000_0000_0000_008b,
    0x8000_0000_0000_8089,
    0x8000_0000_0000_8003,
    0x8000_0000_0000_8002,
    0x8000_0000_0000_0080,
    0x0000_0000_0000_800a,
    0x8000_0000_8000_000a,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8080,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8008,
];

/// Scalar Keccak-f1600 permutation used for common prefix absorption and tail fallback.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline]
fn keccak_f1600_scalar(a: &mut [u64; 25]) {
    for &rc in &RC {
        let mut c = [0u64; 5];
        for x in 0..5 {
            c[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
        }
        for x in 0..5 {
            let d = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
            a[x] ^= d;
            a[x + 5] ^= d;
            a[x + 10] ^= d;
            a[x + 15] ^= d;
            a[x + 20] ^= d;
        }
        let mut b = [0u64; 25];
        b[0] = a[0];
        b[10] = a[1].rotate_left(1);
        b[7] = a[10].rotate_left(3);
        b[11] = a[7].rotate_left(6);
        b[17] = a[11].rotate_left(10);
        b[18] = a[17].rotate_left(15);
        b[3] = a[18].rotate_left(21);
        b[5] = a[3].rotate_left(28);
        b[16] = a[5].rotate_left(36);
        b[8] = a[16].rotate_left(45);
        b[21] = a[8].rotate_left(55);
        b[24] = a[21].rotate_left(2);
        b[4] = a[24].rotate_left(14);
        b[15] = a[4].rotate_left(27);
        b[23] = a[15].rotate_left(41);
        b[19] = a[23].rotate_left(56);
        b[13] = a[19].rotate_left(8);
        b[12] = a[13].rotate_left(25);
        b[2] = a[12].rotate_left(43);
        b[20] = a[2].rotate_left(62);
        b[14] = a[20].rotate_left(18);
        b[22] = a[14].rotate_left(39);
        b[9] = a[22].rotate_left(61);
        b[6] = a[9].rotate_left(20);
        b[1] = a[6].rotate_left(44);

        for y in 0..5 {
            let r = 5 * y;
            let b0 = b[r];
            let b1 = b[r + 1];
            let b2 = b[r + 2];
            let b3 = b[r + 3];
            let b4 = b[r + 4];
            a[r] = b0 ^ (!b1 & b2);
            a[r + 1] = b1 ^ (!b2 & b3);
            a[r + 2] = b2 ^ (!b3 & b4);
            a[r + 3] = b3 ^ (!b4 & b0);
            a[r + 4] = b4 ^ (!b0 & b1);
        }
        a[0] ^= rc;
    }
}

/// Absorb all full blocks of `prefix` into a scalar Keccak state and
/// return `(state, remainder_bytes)`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn absorb_common_prefix(prefix: &[u8], rate_words: usize) -> ([u64; 25], &[u8]) {
    let mut state = [0u64; 25];
    let mut chunks = prefix.chunks_exact(rate_words * 8);
    for block in &mut chunks {
        for (w, bytes) in state[..rate_words].iter_mut().zip(block.chunks_exact(8)) {
            *w ^= u64::from_le_bytes(bytes.try_into().expect("8 bytes"));
        }
        keccak_f1600_scalar(&mut state);
    }
    (state, chunks.remainder())
}

/// Prepare one lane's post-padding state by absorbing `tail` + `page_index.to_le_bytes()`
/// and SHAKE padding on top of `base_state` (ready for the first squeeze permutation).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn finalize_lane_before_squeeze(
    rate_words: usize,
    base_state: &[u64; 25],
    tail: &[u8],
    page_index: u64,
) -> [u64; 25] {
    let mut state = *base_state;
    let mut buf = [0u8; 168];
    let mut pos = tail.len();
    buf[..pos].copy_from_slice(tail);

    let page_bytes = page_index.to_le_bytes();
    let mut src = &page_bytes[..];
    while !src.is_empty() {
        let take = (rate_words * 8 - pos).min(src.len());
        buf[pos..pos + take].copy_from_slice(&src[..take]);
        pos += take;
        src = &src[take..];
        if pos == rate_words * 8 {
            for (w, bytes) in state[..rate_words].iter_mut().zip(buf.chunks_exact(8)) {
                *w ^= u64::from_le_bytes(bytes.try_into().expect("8 bytes"));
            }
            keccak_f1600_scalar(&mut state);
            buf = [0u8; 168];
            pos = 0;
        }
    }
    buf[pos] ^= SHAKE_SUFFIX;
    buf[rate_words * 8 - 1] ^= PAD_END;
    for (w, bytes) in state[..rate_words].iter_mut().zip(buf.chunks_exact(8)) {
        *w ^= u64::from_le_bytes(bytes.try_into().expect("8 bytes"));
    }
    state
}

/// Append a length-prefixed `(label, data)` pair into a byte buffer.
pub(super) fn push_len_prefixed(out: &mut Vec<u8>, label: &[u8], data: &[u8]) {
    out.extend_from_slice(&(label.len() as u64).to_le_bytes());
    out.extend_from_slice(label);
    out.extend_from_slice(&(data.len() as u64).to_le_bytes());
    out.extend_from_slice(data);
}

/// Append the `"page"` label and 8-byte payload length prefix before the 8-byte page index.
pub(super) fn push_page_prefix(out: &mut Vec<u8>) {
    out.extend_from_slice(&(4u64).to_le_bytes());
    out.extend_from_slice(b"page");
    out.extend_from_slice(&(8u64).to_le_bytes());
}

/// Pre-squeezed byte stream for one page, falling back seamlessly to scalar
/// Keccak-f1600 if field rejection sampling ever consumes more bytes than pre-squeezed.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
struct PreSqueezedPageRng<'a, const RATE_WORDS: usize> {
    buf: &'a [u8],
    pos: usize,
    state: [u64; 25],
    extra: [u8; 168],
    extra_pos: usize,
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl<'a, const RATE_WORDS: usize> PreSqueezedPageRng<'a, RATE_WORDS> {
    fn new(buf: &'a [u8], state: [u64; 25]) -> Self {
        Self {
            buf,
            pos: 0,
            state,
            extra: [0u8; 168],
            extra_pos: RATE_WORDS * 8,
        }
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl<const RATE_WORDS: usize> RngCore for PreSqueezedPageRng<'_, RATE_WORDS> {
    #[inline]
    fn next_u32(&mut self) -> u32 {
        let mut b = [0u8; 4];
        self.fill_bytes(&mut b);
        u32::from_le_bytes(b)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        if self.pos + 8 <= self.buf.len() {
            let p = self.pos;
            self.pos += 8;
            return u64::from_le_bytes(self.buf[p..p + 8].try_into().expect("8 bytes"));
        }
        let mut b = [0u8; 8];
        self.fill_bytes(&mut b);
        u64::from_le_bytes(b)
    }

    fn fill_bytes(&mut self, mut dest: &mut [u8]) {
        if self.pos < self.buf.len() {
            let take = (self.buf.len() - self.pos).min(dest.len());
            dest[..take].copy_from_slice(&self.buf[self.pos..self.pos + take]);
            self.pos += take;
            dest = &mut dest[take..];
        }
        while !dest.is_empty() {
            if self.extra_pos == RATE_WORDS * 8 {
                keccak_f1600_scalar(&mut self.state);
                for (dst, &word) in self
                    .extra
                    .chunks_exact_mut(8)
                    .zip(&self.state[..RATE_WORDS])
                {
                    dst.copy_from_slice(&word.to_le_bytes());
                }
                self.extra_pos = 0;
            }
            let take = (RATE_WORDS * 8 - self.extra_pos).min(dest.len());
            dest[..take].copy_from_slice(&self.extra[self.extra_pos..self.extra_pos + take]);
            self.extra_pos += take;
            dest = &mut dest[take..];
        }
    }

    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), rand_core::Error> {
        self.fill_bytes(dest);
        Ok(())
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl<const RATE_WORDS: usize> CryptoRng for PreSqueezedPageRng<'_, RATE_WORDS> {}

/// Preferred page-batch width on the current CPU (`8` for AVX-512F, `4` for AVX2,
/// `3` for AArch64 `sha3`, `1` otherwise).
#[must_use]
pub(super) fn simd_batch_width() -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return 8;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return 4;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("sha3") {
            return 3;
        }
    }
    1
}

// Specialize each batch at the SHAKE rate of the seed, in 64-bit words.
pub(super) fn try_fill_field_pages<F: jolt_field::Field>(
    derivation: PublicMatrixDerivation,
    prefix: &[u8],
    page_size: usize,
    canonical_bytes: usize,
    start_page: usize,
    out: &mut [F],
) -> bool {
    match derivation {
        PublicMatrixDerivation::Shake256PagedV1 => {
            fill_field::<17, _>(prefix, page_size, canonical_bytes, start_page, out)
        }
        PublicMatrixDerivation::Shake128PagedV1 => {
            fill_field::<21, _>(prefix, page_size, canonical_bytes, start_page, out)
        }
    }
}

pub(super) fn try_fill_residue_pages(
    derivation: PublicMatrixDerivation,
    prefix: &[u8],
    page_size: usize,
    modulus: u64,
    start_page: usize,
    out: &mut [i32],
) -> bool {
    match derivation {
        PublicMatrixDerivation::Shake256PagedV1 => {
            fill_centered::<17>(prefix, page_size, modulus, start_page, out)
        }
        PublicMatrixDerivation::Shake128PagedV1 => {
            fill_centered::<21>(prefix, page_size, modulus, start_page, out)
        }
    }
}

pub(super) fn try_fill_residue_field_pages<F: jolt_field::Field>(
    derivation: PublicMatrixDerivation,
    prefix: &[u8],
    page_size: usize,
    modulus: u64,
    start_page: usize,
    out: &mut [F],
) -> bool {
    match derivation {
        PublicMatrixDerivation::Shake256PagedV1 => {
            fill_lifted::<17, _>(prefix, page_size, modulus, start_page, out)
        }
        PublicMatrixDerivation::Shake128PagedV1 => {
            fill_lifted::<21, _>(prefix, page_size, modulus, start_page, out)
        }
    }
}

/// Fill up to `simd_batch_width()` consecutive field-element pages starting at `start_page`.
///
/// Returns `true` if handled by a SIMD backend, or `false` if the caller should
/// use the scalar per-page path.
#[cfg(target_arch = "x86_64")]
fn fill_field<const RATE_WORDS: usize, F: jolt_field::Field>(
    prefix: &[u8],
    page_size: usize,
    canonical_bytes: usize,
    start_page: usize,
    out: &mut [F],
) -> bool {
    let num_lanes = out.len().div_ceil(page_size);
    if num_lanes < 2 {
        return false;
    }
    if std::arch::is_x86_feature_detected!("avx512f") && num_lanes <= 8 {
        unsafe {
            x86_avx512::fill_field_pages_x8::<RATE_WORDS, _>(
                prefix,
                page_size,
                canonical_bytes,
                start_page,
                out,
                num_lanes,
            );
        }
        return true;
    }
    if std::arch::is_x86_feature_detected!("avx2") && num_lanes <= 4 {
        unsafe {
            x86_avx2::fill_field_pages_x4::<RATE_WORDS, _>(
                prefix,
                page_size,
                canonical_bytes,
                start_page,
                out,
                num_lanes,
            );
        }
        return true;
    }
    false
}

#[cfg(target_arch = "aarch64")]
fn fill_field<const RATE_WORDS: usize, F: jolt_field::Field>(
    prefix: &[u8],
    page_size: usize,
    canonical_bytes: usize,
    start_page: usize,
    out: &mut [F],
) -> bool {
    let num_lanes = out.len().div_ceil(page_size);
    if !(2..=3).contains(&num_lanes) {
        return false;
    }
    if std::arch::is_aarch64_feature_detected!("sha3") {
        // SAFETY: `sha3` feature is verified above and `2 <= num_lanes <= 3`.
        unsafe {
            aarch64_sha3::fill_field_pages_x3::<RATE_WORDS, _>(
                prefix,
                page_size,
                canonical_bytes,
                start_page,
                out,
                num_lanes,
            );
        }
        return true;
    }
    false
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn fill_field<const RATE_WORDS: usize, F: jolt_field::Field>(
    _prefix: &[u8],
    _page_size: usize,
    _canonical_bytes: usize,
    _start_page: usize,
    _out: &mut [F],
) -> bool {
    false
}

/// Fill up to `simd_batch_width()` consecutive small-modulus residue pages starting at `start_page`.
///
/// Returns `true` if handled by a SIMD backend, or `false` if the caller should
/// use the scalar per-page path.
#[cfg(target_arch = "x86_64")]
fn fill_centered<const RATE_WORDS: usize>(
    prefix: &[u8],
    page_size: usize,
    modulus: u64,
    start_page: usize,
    out: &mut [i32],
) -> bool {
    let num_lanes = out.len().div_ceil(page_size);
    if num_lanes < 2 {
        return false;
    }
    if std::arch::is_x86_feature_detected!("avx512f") && num_lanes <= 8 {
        unsafe {
            x86_avx512::fill_residue_pages_x8::<RATE_WORDS>(
                prefix, page_size, modulus, start_page, out, num_lanes,
            );
        }
        return true;
    }
    if std::arch::is_x86_feature_detected!("avx2") && num_lanes <= 4 {
        unsafe {
            x86_avx2::fill_residue_pages_x4::<RATE_WORDS>(
                prefix, page_size, modulus, start_page, out, num_lanes,
            );
        }
        return true;
    }
    false
}

#[cfg(target_arch = "aarch64")]
fn fill_centered<const RATE_WORDS: usize>(
    prefix: &[u8],
    page_size: usize,
    modulus: u64,
    start_page: usize,
    out: &mut [i32],
) -> bool {
    let num_lanes = out.len().div_ceil(page_size);
    if !(2..=3).contains(&num_lanes) {
        return false;
    }
    if std::arch::is_aarch64_feature_detected!("sha3") {
        // SAFETY: `sha3` feature is verified above and `2 <= num_lanes <= 3`.
        unsafe {
            aarch64_sha3::fill_residue_pages_x3::<RATE_WORDS, _>(
                prefix,
                page_size,
                modulus,
                start_page,
                out,
                num_lanes,
                write_centered_i32,
            );
        }
        return true;
    }
    false
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn fill_centered<const RATE_WORDS: usize>(
    _prefix: &[u8],
    _page_size: usize,
    _modulus: u64,
    _start_page: usize,
    _out: &mut [i32],
) -> bool {
    false
}

/// Fill up to `simd_batch_width()` consecutive small-modulus residue pages directly
/// as field elements, omitting the intermediate `Vec<i32>` buffer.
///
/// Returns `true` if handled by a SIMD backend, or `false` if the caller should
/// use the scalar per-page path.
#[cfg(target_arch = "x86_64")]
fn fill_lifted<const RATE_WORDS: usize, F: jolt_field::Field>(
    prefix: &[u8],
    page_size: usize,
    modulus: u64,
    start_page: usize,
    out: &mut [F],
) -> bool {
    let num_lanes = out.len().div_ceil(page_size);
    let supported = num_lanes >= 2
        && ((std::arch::is_x86_feature_detected!("avx512f") && num_lanes <= 8)
            || (std::arch::is_x86_feature_detected!("avx2") && num_lanes <= 4));
    if !supported {
        return false;
    }
    let mut centered = vec![0i32; out.len()];
    if !fill_centered::<RATE_WORDS>(prefix, page_size, modulus, start_page, &mut centered) {
        return false;
    }
    write_centered_field(out, &centered);
    true
}

#[cfg(target_arch = "aarch64")]
fn fill_lifted<const RATE_WORDS: usize, F: jolt_field::Field>(
    prefix: &[u8],
    page_size: usize,
    modulus: u64,
    start_page: usize,
    out: &mut [F],
) -> bool {
    let num_lanes = out.len().div_ceil(page_size);
    if !(2..=3).contains(&num_lanes) {
        return false;
    }
    if std::arch::is_aarch64_feature_detected!("sha3") {
        // SAFETY: `sha3` feature is verified above and `2 <= num_lanes <= 3`.
        unsafe {
            aarch64_sha3::fill_residue_pages_x3::<RATE_WORDS, _>(
                prefix,
                page_size,
                modulus,
                start_page,
                out,
                num_lanes,
                write_centered_field::<F>,
            );
        }
        return true;
    }
    false
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn fill_lifted<const RATE_WORDS: usize, F: jolt_field::Field>(
    _prefix: &[u8],
    _page_size: usize,
    _modulus: u64,
    _start_page: usize,
    _out: &mut [F],
) -> bool {
    false
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn write_centered_i32(dst: &mut [i32], src: &[i32]) {
    dst.copy_from_slice(src);
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline]
fn write_centered_field<F: jolt_field::Field>(dst: &mut [F], src: &[i32]) {
    for (slot, &entry) in dst.iter_mut().zip(src) {
        *slot = F::from_i64(i64::from(entry));
    }
}

/// 16-entry `vqtbl1q_u8` shuffle table packing accepted `u32` lanes to the front
/// in lane order for every 4-bit acceptance mask `0..16`.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
const COMPACTION_SHUFFLES_U32: [[u8; 16]; 16] = {
    let mut table = [[0xffu8; 16]; 16];
    let mut mask = 0usize;
    while mask < 16 {
        let mut dst = 0usize;
        let mut lane = 0usize;
        while lane < 4 {
            if (mask & (1 << lane)) != 0 {
                let base = (lane * 4) as u8;
                table[mask][dst] = base;
                table[mask][dst + 1] = base + 1;
                table[mask][dst + 2] = base + 2;
                table[mask][dst + 3] = base + 3;
                dst += 4;
            }
            lane += 1;
        }
        mask += 1;
    }
    table
};

/// Compact all accepted centered residues of one SHAKE rate block
/// into `out[..count]` using AArch64 NEON `vqtbl1q_u8` 4-wide compaction,
/// preserving exact candidate order without data-dependent branches.
///
/// # Safety
///
/// Caller must ensure NEON is enabled. Both rates have an odd word count.
/// Each iteration reads two words and stores four candidates at an offset
/// at most four times the iteration index. The final word is scalar.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
unsafe fn compact_residue_block_neon<const RATE_WORDS: usize>(
    words: &[u64; RATE_WORDS],
    sampler: ResidueSampler,
    out: &mut [i32; 2 * 21 + 4],
) -> usize {
    use std::arch::aarch64::{
        vaddvq_u32, vandq_u32, vcgtq_u32, vcltq_u32, vdupq_n_u32, vld1q_u32, vld1q_u8, vqtbl1q_u8,
        vreinterpretq_s32_u8, vreinterpretq_u8_u32, vst1q_s32, vsubq_u32,
    };
    const WEIGHTS: [u32; 4] = [0x101, 0x102, 0x104, 0x108];

    let vmask = vdupq_n_u32(sampler.mask);
    let (vk, limit) = (vdupq_n_u32(sampler.k), vdupq_n_u32(sampler.limit));
    let vmod = vdupq_n_u32(sampler.modulus);
    let vhalf = vdupq_n_u32(sampler.half);
    let vweights = vld1q_u32(WEIGHTS.as_ptr());

    // The final odd word is handled separately. Each vector stores at most
    // four values and the scratch space includes a full spare vector.
    assert!(RATE_WORDS == 17 || RATE_WORDS == 21);
    let src = words.as_ptr().cast::<u32>();
    let dst = out.as_mut_ptr();
    let mut count = 0usize;

    for vec_idx in 0..RATE_WORDS / 2 {
        let raw = vld1q_u32(src.add(vec_idx * 4));
        let (c, acc) = if !sampler.wide {
            let c = vandq_u32(raw, vmask);
            (c, vcltq_u32(c, vmod))
        } else {
            use std::arch::aarch64::{
                vcgeq_u32, vget_low_u32, vmlsq_u32, vmull_high_u32, vmull_u32,
                vreinterpretq_u32_u64, vuzp2q_u32,
            };
            // Odd halves are the four high words in order on little endian.
            // Same single correction as ResidueSampler::sample.
            let lo = vmull_u32(vget_low_u32(raw), vget_low_u32(vk));
            let hi = vmull_high_u32(raw, vk);
            let quotient = vuzp2q_u32(vreinterpretq_u32_u64(lo), vreinterpretq_u32_u64(hi));
            let r = vmlsq_u32(raw, quotient, vmod);
            let reduced = vsubq_u32(r, vandq_u32(vcgeq_u32(r, vmod), vmod));
            (reduced, vcltq_u32(raw, limit))
        };
        let gt_half = vcgtq_u32(c, vhalf);
        let centered = vsubq_u32(c, vandq_u32(gt_half, vmod));
        let packed = vaddvq_u32(vandq_u32(acc, vweights));
        let mask4 = (packed & 0xf) as usize;
        let accepted = (packed >> 8) as usize;
        let shuffle = vld1q_u8(COMPACTION_SHUFFLES_U32[mask4].as_ptr());
        let compacted = vqtbl1q_u8(vreinterpretq_u8_u32(centered), shuffle);
        vst1q_s32(dst.add(count), vreinterpretq_s32_u8(compacted));
        count += accepted;
    }

    let last = words[RATE_WORDS - 1];
    for x in [last as u32, (last >> 32) as u32] {
        let (entry, accept) = sampler.sample(x);
        out[count] = entry;
        count += usize::from(accept);
    }

    count
}

/// Portable branchless compaction of all little-endian `u32` candidates from
/// one SHAKE rate block into `out[..count]`.
#[cfg(any(target_arch = "aarch64", all(test, target_arch = "x86_64")))]
#[cfg_attr(
    all(target_arch = "aarch64", target_endian = "little"),
    allow(dead_code)
)]
#[inline]
fn compact_residue_block_branchless<const RATE_WORDS: usize>(
    words: &[u64; RATE_WORDS],
    sampler: ResidueSampler,
    out: &mut [i32; 2 * 21 + 4],
) -> usize {
    let mut count = 0usize;
    for &w in words {
        for x in [w as u32, (w >> 32) as u32] {
            let (entry, accept) = sampler.sample(x);
            out[count] = entry;
            count += usize::from(accept);
        }
    }
    count
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn compact_residue_block<const RATE_WORDS: usize>(
    words: &[u64; RATE_WORDS],
    sampler: ResidueSampler,
    out: &mut [i32; 2 * 21 + 4],
) -> usize {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        // SAFETY: NEON is mandatory on all AArch64 targets.
        unsafe { compact_residue_block_neon(words, sampler, out) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    {
        compact_residue_block_branchless(words, sampler, out)
    }
}

/// Consume little-endian `u32` candidates from one SHAKE rate block
/// into `page[filled..]`, returning the updated `filled` count.
#[cfg(target_arch = "x86_64")]
#[inline]
fn consume_residue_block<const RATE_WORDS: usize>(
    words: &[u64; RATE_WORDS],
    sampler: ResidueSampler,
    page: &mut [i32],
    mut filled: usize,
) -> usize {
    let len = page.len();
    for &w in words {
        for x in [w as u32, (w >> 32) as u32] {
            if filled == len {
                return filled;
            }
            let (entry, accept) = sampler.sample(x);
            if accept {
                page[filled] = entry;
                filled += 1;
            }
        }
    }
    filled
}

/// Consume little-endian `u32` candidates from one SHAKE rate block
/// into `page[filled..]`, returning the updated `filled` count.
#[cfg(target_arch = "aarch64")]
#[inline]
fn consume_residue_block_aarch64<const RATE_WORDS: usize, T>(
    words: &[u64; RATE_WORDS],
    sampler: ResidueSampler,
    page: &mut [T],
    filled: usize,
    write: fn(&mut [T], &[i32]),
) -> usize {
    let mut buf = [0i32; 2 * 21 + 4];
    let count = compact_residue_block(words, sampler, &mut buf);
    let take = count.min(page.len() - filled);
    write(&mut page[filled..filled + take], &buf[..take]);
    filled + take
}

#[cfg(target_arch = "x86_64")]
mod x86_avx512;

#[cfg(target_arch = "x86_64")]
mod x86_avx2;

#[cfg(target_arch = "aarch64")]
mod aarch64_sha3;

#[cfg(test)]
mod tests;
