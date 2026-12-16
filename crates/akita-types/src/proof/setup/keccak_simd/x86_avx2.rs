use super::*;
use std::arch::x86_64::*;

macro_rules! rol256 {
    ($x:expr, $r:literal) => {{
        let v = $x;
        _mm256_or_si256(
            _mm256_slli_epi64::<$r>(v),
            _mm256_srli_epi64::<{ 64 - $r }>(v),
        )
    }};
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn keccak_f1600_x4(a: &mut [__m256i; 25]) {
    for &rc in &RC {
        let mut c = [_mm256_setzero_si256(); 5];
        for x in 0..5 {
            c[x] = _mm256_xor_si256(
                _mm256_xor_si256(_mm256_xor_si256(a[x], a[x + 5]), a[x + 10]),
                _mm256_xor_si256(a[x + 15], a[x + 20]),
            );
        }
        let d0 = _mm256_xor_si256(c[4], rol256!(c[1], 1));
        let d1 = _mm256_xor_si256(c[0], rol256!(c[2], 1));
        let d2 = _mm256_xor_si256(c[1], rol256!(c[3], 1));
        let d3 = _mm256_xor_si256(c[2], rol256!(c[4], 1));
        let d4 = _mm256_xor_si256(c[3], rol256!(c[0], 1));

        a[0] = _mm256_xor_si256(a[0], d0);
        let t = rol256!(_mm256_xor_si256(a[1], d1), 1);
        a[1] = rol256!(_mm256_xor_si256(a[6], d1), 44);
        a[6] = rol256!(_mm256_xor_si256(a[9], d4), 20);
        a[9] = rol256!(_mm256_xor_si256(a[22], d2), 61);
        a[22] = rol256!(_mm256_xor_si256(a[14], d4), 39);
        a[14] = rol256!(_mm256_xor_si256(a[20], d0), 18);
        a[20] = rol256!(_mm256_xor_si256(a[2], d2), 62);
        a[2] = rol256!(_mm256_xor_si256(a[12], d2), 43);
        a[12] = rol256!(_mm256_xor_si256(a[13], d3), 25);
        a[13] = rol256!(_mm256_xor_si256(a[19], d4), 8);
        a[19] = rol256!(_mm256_xor_si256(a[23], d3), 56);
        a[23] = rol256!(_mm256_xor_si256(a[15], d0), 41);
        a[15] = rol256!(_mm256_xor_si256(a[4], d4), 27);
        a[4] = rol256!(_mm256_xor_si256(a[24], d4), 14);
        a[24] = rol256!(_mm256_xor_si256(a[21], d1), 2);
        a[21] = rol256!(_mm256_xor_si256(a[8], d3), 55);
        a[8] = rol256!(_mm256_xor_si256(a[16], d1), 45);
        a[16] = rol256!(_mm256_xor_si256(a[5], d0), 36);
        a[5] = rol256!(_mm256_xor_si256(a[3], d3), 28);
        a[3] = rol256!(_mm256_xor_si256(a[18], d3), 21);
        a[18] = rol256!(_mm256_xor_si256(a[17], d2), 15);
        a[17] = rol256!(_mm256_xor_si256(a[11], d1), 10);
        a[11] = rol256!(_mm256_xor_si256(a[7], d2), 6);
        a[7] = rol256!(_mm256_xor_si256(a[10], d0), 3);
        a[10] = t;

        for y in 0..5 {
            let r = 5 * y;
            let b0 = a[r];
            let b1 = a[r + 1];
            let b2 = a[r + 2];
            let b3 = a[r + 3];
            let b4 = a[r + 4];
            a[r] = _mm256_xor_si256(b0, _mm256_andnot_si256(b1, b2));
            a[r + 1] = _mm256_xor_si256(b1, _mm256_andnot_si256(b2, b3));
            a[r + 2] = _mm256_xor_si256(b2, _mm256_andnot_si256(b3, b4));
            a[r + 3] = _mm256_xor_si256(b3, _mm256_andnot_si256(b4, b0));
            a[r + 4] = _mm256_xor_si256(b4, _mm256_andnot_si256(b0, b1));
        }
        a[0] = _mm256_xor_si256(a[0], _mm256_set1_epi64x(rc as i64));
    }
}

#[target_feature(enable = "avx2")]
unsafe fn pack_states_x4(lanes: &[[u64; 25]; 4]) -> [__m256i; 25] {
    let mut s = [_mm256_setzero_si256(); 25];
    for w in 0..25 {
        let tmp = [lanes[0][w], lanes[1][w], lanes[2][w], lanes[3][w]];
        s[w] = _mm256_loadu_si256(tmp.as_ptr().cast());
    }
    s
}

#[target_feature(enable = "avx2")]
unsafe fn unpack_states_x4(s: &[__m256i; 25]) -> [[u64; 25]; 4] {
    let mut lanes = [[0u64; 25]; 4];
    let mut tmp = [0u64; 4];
    for w in 0..25 {
        _mm256_storeu_si256(tmp.as_mut_ptr().cast(), s[w]);
        for l in 0..4 {
            lanes[l][w] = tmp[l];
        }
    }
    lanes
}

#[target_feature(enable = "avx2")]
unsafe fn unpack_rate_x4<const RATE_WORDS: usize>(
    s: &[__m256i; 25],
    rate: &mut [[u64; RATE_WORDS]; 4],
) {
    let mut tmp = [0u64; 4];
    for w in 0..RATE_WORDS {
        _mm256_storeu_si256(tmp.as_mut_ptr().cast(), s[w]);
        for l in 0..4 {
            rate[l][w] = tmp[l];
        }
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn fill_field_pages_x4<const RATE_WORDS: usize, F: jolt_field::Field>(
    prefix: &[u8],
    page_size: usize,
    canonical_bytes: usize,
    start_page: usize,
    out: &mut [F],
    num_lanes: usize,
) {
    let (base_state, tail) = absorb_common_prefix(prefix, RATE_WORDS);
    let mut lane_states = [[0u64; 25]; 4];
    for (l, slot) in lane_states.iter_mut().enumerate() {
        let page_idx = (start_page + l.min(num_lanes - 1)) as u64;
        *slot = finalize_lane_before_squeeze(RATE_WORDS, &base_state, tail, page_idx);
    }
    let mut state = pack_states_x4(&lane_states);
    let init_blocks = (page_size * canonical_bytes).div_ceil(RATE_WORDS * 8);
    let stride = init_blocks * RATE_WORDS * 8;
    let mut bufs = vec![0u8; num_lanes * stride];
    let mut rate = [[0u64; RATE_WORDS]; 4];
    for blk in 0..init_blocks {
        keccak_f1600_x4(&mut state);
        unpack_rate_x4(&state, &mut rate);
        let off = blk * RATE_WORDS * 8;
        for l in 0..num_lanes {
            let dst = &mut bufs[l * stride + off..l * stride + off + RATE_WORDS * 8];
            for (chunk, &w) in dst.chunks_exact_mut(8).zip(&rate[l]) {
                chunk.copy_from_slice(&w.to_le_bytes());
            }
        }
    }
    let post_states = unpack_states_x4(&state);
    for (l, coeffs) in out.chunks_mut(page_size).enumerate() {
        let mut rng = PreSqueezedPageRng::<RATE_WORDS>::new(
            &bufs[l * stride..(l + 1) * stride],
            post_states[l],
        );
        for value in coeffs {
            *value = F::random(&mut rng);
        }
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn fill_residue_pages_x4<const RATE_WORDS: usize>(
    prefix: &[u8],
    page_size: usize,
    modulus: u64,
    start_page: usize,
    out: &mut [i32],
    num_lanes: usize,
) {
    let (base_state, tail) = absorb_common_prefix(prefix, RATE_WORDS);
    let mut lane_states = [[0u64; 25]; 4];
    for (l, slot) in lane_states.iter_mut().enumerate() {
        let page_idx = (start_page + l.min(num_lanes - 1)) as u64;
        *slot = finalize_lane_before_squeeze(RATE_WORDS, &base_state, tail, page_idx);
    }
    let mut state = pack_states_x4(&lane_states);
    let sampler = ResidueSampler::new(modulus, RATE_WORDS == 21);

    let mut pages: Vec<&mut [i32]> = out.chunks_mut(page_size).collect();
    let mut filled = [0usize; 4];
    let mut active = num_lanes;
    let mut rate = [[0u64; RATE_WORDS]; 4];

    while active >= 2 {
        keccak_f1600_x4(&mut state);
        unpack_rate_x4(&state, &mut rate);
        for l in 0..num_lanes {
            if filled[l] < pages[l].len() {
                filled[l] = consume_residue_block(&rate[l], sampler, pages[l], filled[l]);
                if filled[l] == pages[l].len() {
                    active -= 1;
                }
            }
        }
    }
    if active == 1 {
        let post = unpack_states_x4(&state);
        for l in 0..num_lanes {
            if filled[l] < pages[l].len() {
                let mut st = post[l];
                let mut r = [0u64; RATE_WORDS];
                while filled[l] < pages[l].len() {
                    keccak_f1600_scalar(&mut st);
                    r.copy_from_slice(&st[..RATE_WORDS]);
                    filled[l] = consume_residue_block(&r, sampler, pages[l], filled[l]);
                }
            }
        }
    }
}
