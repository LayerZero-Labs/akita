//! Seekable ChaCha keystream with a 64-bit block counter and a zero nonce.

use super::Backend;

/// Caller-owned buffer for a partially consumed block.
///
/// Call [Self::wipe] when the buffered keystream is secret and no longer needed.
pub struct ChaChaScratch {
    block: [u8; 64],
}

impl Default for ChaChaScratch {
    fn default() -> Self {
        Self { block: [0; 64] }
    }
}

impl ChaChaScratch {
    /// Erase the keystream retained in this buffer.
    pub fn wipe(&mut self) {
        for byte in &mut self.block {
            // SAFETY: byte points to one live, exclusively borrowed byte.
            unsafe { core::ptr::write_volatile(byte, 0) };
        }
    }
}

fn initial(key: &[u8; 32], counter: u64) -> [u32; 16] {
    let mut state = [0; 16];
    state[..4].copy_from_slice(&[0x61707865, 0x3320646e, 0x79622d32, 0x6b206574]);
    for (word, bytes) in state[4..12].iter_mut().zip(key.as_chunks::<4>().0) {
        *word = u32::from_le_bytes(*bytes);
    }
    state[12] = counter as u32;
    state[13] = (counter >> 32) as u32;
    state
}

// The scalar and vector permutations share the same quarter-round schedule.
// Vector lanes carry independent blocks, including their own counter carry.
macro_rules! permute {
    ($x:ident, $rounds:ident, $add:ident, $xor:ident, $rot:ident) => {{
        macro_rules! quarter {
            ($a:literal, $b:literal, $c:literal, $d:literal) => {{
                $x[$a] = $add($x[$a], $x[$b]);
                $x[$d] = $rot!($xor($x[$d], $x[$a]), 16);
                $x[$c] = $add($x[$c], $x[$d]);
                $x[$b] = $rot!($xor($x[$b], $x[$c]), 12);
                $x[$a] = $add($x[$a], $x[$b]);
                $x[$d] = $rot!($xor($x[$d], $x[$a]), 8);
                $x[$c] = $add($x[$c], $x[$d]);
                $x[$b] = $rot!($xor($x[$b], $x[$c]), 7);
            }};
        }
        for _ in 0..$rounds / 2 {
            quarter!(0, 4, 8, 12);
            quarter!(1, 5, 9, 13);
            quarter!(2, 6, 10, 14);
            quarter!(3, 7, 11, 15);
            quarter!(0, 5, 10, 15);
            quarter!(1, 6, 11, 12);
            quarter!(2, 7, 8, 13);
            quarter!(3, 4, 9, 14);
        }
    }};
}

fn scalar<const ROUNDS: usize>(state: [u32; 16], out: &mut [u8; 64]) {
    use core::ops::BitXor;
    let add = u32::wrapping_add;
    let xor = u32::bitxor;
    macro_rules! rotate {
        ($v:expr, $n:literal) => {
            $v.rotate_left($n)
        };
    }
    let mut x = state;
    permute!(x, ROUNDS, add, xor, rotate);
    for ((word, base), dst) in x.into_iter().zip(state).zip(out.as_chunks_mut::<4>().0) {
        *dst = word.wrapping_add(base).to_le_bytes();
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
fn neon<const ROUNDS: usize>(key: &[u8; 32], mut counter: u64, batches: &mut [[u8; 256]]) {
    use core::arch::aarch64::*;
    // Each lane belongs to a different block, so rotations stay within the lane.
    macro_rules! rotate {
        ($v:expr, 16) => {
            vreinterpretq_u32_u16(vrev32q_u16(vreinterpretq_u16_u32($v)))
        };
        ($v:expr, 8) => {{
            let v = $v;
            vsliq_n_u32::<8>(vshrq_n_u32::<24>(v), v)
        }};
        ($v:expr, $n:literal) => {{
            let v = $v;
            vorrq_u32(vshlq_n_u32::<$n>(v), vshrq_n_u32::<{ 32 - $n }>(v))
        }};
    }
    let mut state = initial(key, counter).map(|word| vdupq_n_u32(word));
    for batch in batches {
        let counters: [u64; 4] = core::array::from_fn(|i| counter + i as u64);
        // SAFETY: the temporary arrays each contain four initialized u32 lanes.
        unsafe {
            state[12] = vld1q_u32(counters.map(|v| v as u32).as_ptr());
            state[13] = vld1q_u32(counters.map(|v| (v >> 32) as u32).as_ptr());
        }
        let mut x = state;
        permute!(x, ROUNDS, vaddq_u32, veorq_u32, rotate);
        for (word, base) in x.iter_mut().zip(state) {
            *word = vaddq_u32(*word, base);
        }
        for (i, words) in x.as_chunks::<4>().0.iter().enumerate() {
            let [a, b, c, d] = *words;
            let ab0 = vzip1q_u32(a, b);
            let ab1 = vzip2q_u32(a, b);
            let cd0 = vzip1q_u32(c, d);
            let cd1 = vzip2q_u32(c, d);
            let rows = [
                vcombine_u32(vget_low_u32(ab0), vget_low_u32(cd0)),
                vcombine_u32(vget_high_u32(ab0), vget_high_u32(cd0)),
                vcombine_u32(vget_low_u32(ab1), vget_low_u32(cd1)),
                vcombine_u32(vget_high_u32(ab1), vget_high_u32(cd1)),
            ];
            for (words, block) in rows.into_iter().zip(batch.as_chunks_mut::<64>().0) {
                let bytes = vreinterpretq_u8_u32(words);
                #[cfg(target_endian = "big")]
                let bytes = vrev32q_u8(bytes);
                // SAFETY: this 16-byte store starts at 0, 16, 32 or 48 in the block.
                unsafe { vst1q_u8(block[i * 16..].as_mut_ptr(), bytes) };
            }
        }
        counter += 4;
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
fn avx2<const ROUNDS: usize>(key: &[u8; 32], mut counter: u64, batches: &mut [[u8; 512]]) {
    use core::arch::x86_64::*;
    let rotate16 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13,
    ));
    let rotate8 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14,
    ));
    macro_rules! rotate {
        ($v:expr, 16) => {
            _mm256_shuffle_epi8($v, rotate16)
        };
        ($v:expr, 8) => {
            _mm256_shuffle_epi8($v, rotate8)
        };
        ($v:expr, $n:literal) => {{
            let v = $v;
            _mm256_or_si256(
                _mm256_slli_epi32::<$n>(v),
                _mm256_srli_epi32::<{ 32 - $n }>(v),
            )
        }};
    }
    let mut state = initial(key, counter).map(|v| _mm256_set1_epi32(v as i32));
    for batch in batches {
        let counters: [u64; 8] = core::array::from_fn(|i| counter + i as u64);
        let lo = counters.map(|v| v as u32);
        let hi = counters.map(|v| (v >> 32) as u32);
        // SAFETY: each array contains exactly one unaligned 256-bit vector.
        unsafe {
            state[12] = _mm256_loadu_si256(lo.as_ptr().cast());
            state[13] = _mm256_loadu_si256(hi.as_ptr().cast());
        }
        let mut x = state;
        permute!(x, ROUNDS, _mm256_add_epi32, _mm256_xor_si256, rotate);
        for (word, base) in x.iter_mut().zip(state) {
            *word = _mm256_add_epi32(*word, base);
        }
        let (blocks_lo, blocks_hi) = batch.as_chunks_mut::<64>().0.split_at_mut(4);
        for (i, &[a, b, c, d]) in x.as_chunks::<4>().0.iter().enumerate() {
            let ab_lo = _mm256_unpacklo_epi32(a, b);
            let ab_hi = _mm256_unpackhi_epi32(a, b);
            let cd_lo = _mm256_unpacklo_epi32(c, d);
            let cd_hi = _mm256_unpackhi_epi32(c, d);
            // Each 128-bit half transposes four blocks independently.
            let pairs = [
                _mm256_unpacklo_epi64(ab_lo, cd_lo),
                _mm256_unpackhi_epi64(ab_lo, cd_lo),
                _mm256_unpacklo_epi64(ab_hi, cd_hi),
                _mm256_unpackhi_epi64(ab_hi, cd_hi),
            ];
            for ((lo, hi), pair) in blocks_lo.iter_mut().zip(&mut *blocks_hi).zip(pairs) {
                // SAFETY: i is 0..4, so each 16-byte store fits its block.
                unsafe {
                    _mm_storeu_si128(
                        lo[i * 16..].as_mut_ptr().cast(),
                        _mm256_castsi256_si128(pair),
                    );
                    _mm_storeu_si128(
                        hi[i * 16..].as_mut_ptr().cast(),
                        _mm256_extracti128_si256::<1>(pair),
                    );
                }
            }
        }
        counter += 8;
    }
}

/// Fill consecutive bytes starting at an arbitrary byte position in the stream.
///
/// The round count must be positive and even. Each block uses a zero nonce and
/// the 64-bit counter corresponding to its stream position. Both x86 SIMD
/// variants use AVX2 when available. Partial batches and targets without
/// the selected SIMD instructions use scalar blocks.
pub fn fill_at<const ROUNDS: usize>(
    backend: Backend,
    key: &[u8; 32],
    byte_offset: u64,
    mut out: &mut [u8],
    scratch: &mut ChaChaScratch,
) {
    const { assert!(ROUNDS > 0 && ROUNDS.is_multiple_of(2)) };
    let mut counter = byte_offset / 64;
    let skip = (byte_offset % 64) as usize;
    if skip != 0 && !out.is_empty() {
        scalar::<ROUNDS>(initial(key, counter), &mut scratch.block);
        let len = (64 - skip).min(out.len());
        out[..len].copy_from_slice(&scratch.block[skip..skip + len]);
        out = &mut out[len..];
        counter += 1;
    }
    #[cfg(not(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64"))))]
    let _ = backend;
    #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
    match backend {
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        Backend::Neon if out.len() >= 256 && std::arch::is_aarch64_feature_detected!("neon") => {
            let (batches, tail) = out.as_chunks_mut::<256>();
            // SAFETY: NEON support was checked above.
            unsafe { neon::<ROUNDS>(key, counter, batches) };
            counter += batches.len() as u64 * 4;
            out = tail;
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        Backend::Avx2 | Backend::Avx512
            if out.len() >= 512 && std::is_x86_feature_detected!("avx2") =>
        {
            let (batches, tail) = out.as_chunks_mut::<512>();
            // SAFETY: AVX2 support was checked above.
            unsafe { avx2::<ROUNDS>(key, counter, batches) };
            counter += batches.len() as u64 * 8;
            out = tail;
        }
        _ => (),
    }
    let (blocks, tail) = out.as_chunks_mut::<64>();
    for block in blocks {
        scalar::<ROUNDS>(initial(key, counter), block);
        counter += 1;
    }
    if !tail.is_empty() {
        scalar::<ROUNDS>(initial(key, counter), &mut scratch.block);
        tail.copy_from_slice(&scratch.block[..tail.len()]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand_chacha::{
        rand_core::{RngCore, SeedableRng},
        ChaCha12Rng, ChaCha20Rng,
    };

    #[test]
    fn rfc8439_section_2_3_2() {
        // The RFC uses a 96-bit nonce. Inject its nonzero words into the
        // initial state, then run the production block function.
        let mut state = initial(&core::array::from_fn(|i| i as u8), 1);
        state[13] = 0x09000000;
        state[14] = 0x4a000000;
        let mut block = [0; 64];
        scalar::<20>(state, &mut block);
        let expected: [u32; 16] = [
            0xe4e7f110, 0x15593bd1, 0x1fdd0f50, 0xc47120a3, 0xc7f4d1c7, 0x0368c033, 0x9aaa2204,
            0x4e6cd4c3, 0x466482d2, 0x09aa9f07, 0x05d7c214, 0xa2028bd9, 0xd19c12b5, 0xb94e16de,
            0xe883d0cb, 0x4e3c50a2,
        ];
        assert_eq!(&block, expected.map(u32::to_le_bytes).as_flattened());
    }

    #[test]
    fn seek_matches_rand_chacha_across_backends() {
        let key = core::array::from_fn(|i| (i * 7) as u8);
        let mut rng = ChaCha12Rng::from_seed(key);
        rng.set_stream(0);
        let mut scratch = ChaChaScratch::default();
        for offset in [
            0,
            1,
            63,
            64,
            65,
            255,
            257,
            (1 << 32) + 3,
            (1 << 38) - 128,
            (1 << 38) + 5,
            u64::MAX,
        ] {
            for len in [0, 1, 17, 64, 191, 256, 513, 4096] {
                let skip = (offset % 4) as usize;
                rng.set_word_pos(u128::from(offset / 4));
                let mut reference = vec![0; skip + len];
                rng.fill_bytes(&mut reference);
                let mut portable = vec![0; len];
                fill_at::<12>(Backend::Portable, &key, offset, &mut portable, &mut scratch);
                assert_eq!(portable, reference[skip..]);
                // Explicitly requested unsupported backends must also fall back safely.
                for backend in [Backend::Neon, Backend::Avx2, Backend::Avx512] {
                    let mut dst = vec![0xaa; len + 2];
                    fill_at::<12>(backend, &key, offset, &mut dst[1..1 + len], &mut scratch);
                    assert_eq!(dst[1..1 + len], portable, "{backend:?}, {offset}, {len}");
                    assert_eq!((dst[0], dst[len + 1]), (0xaa, 0xaa));
                }
            }
        }
        scratch.wipe();
        assert_eq!(scratch.block, [0; 64]);
    }

    #[test]
    fn chacha20_seek_matches_rand_chacha() {
        let key = [0x53; 32];
        let offset = (1 << 38) - 129;
        let mut rng = ChaCha20Rng::from_seed(key);
        rng.set_word_pos(u128::from(offset / 4));
        let mut expected = [0; 1027];
        rng.fill_bytes(&mut expected);
        for backend in [Backend::Portable, Backend::best_available()] {
            let mut actual = [0; 1024];
            fill_at::<20>(
                backend,
                &key,
                offset,
                &mut actual,
                &mut ChaChaScratch::default(),
            );
            assert_eq!(actual, expected[3..]);
        }
    }

    #[test]
    #[ignore = "single-thread release throughput measurement"]
    fn stream_throughput() {
        let mut out = vec![0; 6 << 20];
        let mut scratch = ChaChaScratch::default();
        for backend in [Backend::Portable, Backend::Neon, Backend::Avx2] {
            if !backend.is_available() {
                continue;
            }
            let start = std::time::Instant::now();
            for i in 0..64 {
                fill_at::<12>(
                    backend,
                    &[0x53; 32],
                    i * out.len() as u64,
                    &mut out,
                    &mut scratch,
                );
                std::hint::black_box(&out);
            }
            println!(
                "{backend:?} {:.3} GB/s",
                (64 * out.len()) as f64 / start.elapsed().as_secs_f64() / 1e9
            );
        }
    }
}
