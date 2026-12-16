use super::*;
use std::arch::x86_64::*;

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn keccak_f1600_x8(a: &mut [__m512i; 25]) {
    for &rc in &RC {
        let c0 = _mm512_ternarylogic_epi64::<0x96>(
            a[0],
            a[5],
            _mm512_ternarylogic_epi64::<0x96>(a[10], a[15], a[20]),
        );
        let c1 = _mm512_ternarylogic_epi64::<0x96>(
            a[1],
            a[6],
            _mm512_ternarylogic_epi64::<0x96>(a[11], a[16], a[21]),
        );
        let c2 = _mm512_ternarylogic_epi64::<0x96>(
            a[2],
            a[7],
            _mm512_ternarylogic_epi64::<0x96>(a[12], a[17], a[22]),
        );
        let c3 = _mm512_ternarylogic_epi64::<0x96>(
            a[3],
            a[8],
            _mm512_ternarylogic_epi64::<0x96>(a[13], a[18], a[23]),
        );
        let c4 = _mm512_ternarylogic_epi64::<0x96>(
            a[4],
            a[9],
            _mm512_ternarylogic_epi64::<0x96>(a[14], a[19], a[24]),
        );

        let d0 = _mm512_xor_si512(c4, _mm512_rol_epi64::<1>(c1));
        let d1 = _mm512_xor_si512(c0, _mm512_rol_epi64::<1>(c2));
        let d2 = _mm512_xor_si512(c1, _mm512_rol_epi64::<1>(c3));
        let d3 = _mm512_xor_si512(c2, _mm512_rol_epi64::<1>(c4));
        let d4 = _mm512_xor_si512(c3, _mm512_rol_epi64::<1>(c0));

        a[0] = _mm512_xor_si512(a[0], d0);
        let t = _mm512_rol_epi64::<1>(_mm512_xor_si512(a[1], d1));
        a[1] = _mm512_rol_epi64::<44>(_mm512_xor_si512(a[6], d1));
        a[6] = _mm512_rol_epi64::<20>(_mm512_xor_si512(a[9], d4));
        a[9] = _mm512_rol_epi64::<61>(_mm512_xor_si512(a[22], d2));
        a[22] = _mm512_rol_epi64::<39>(_mm512_xor_si512(a[14], d4));
        a[14] = _mm512_rol_epi64::<18>(_mm512_xor_si512(a[20], d0));
        a[20] = _mm512_rol_epi64::<62>(_mm512_xor_si512(a[2], d2));
        a[2] = _mm512_rol_epi64::<43>(_mm512_xor_si512(a[12], d2));
        a[12] = _mm512_rol_epi64::<25>(_mm512_xor_si512(a[13], d3));
        a[13] = _mm512_rol_epi64::<8>(_mm512_xor_si512(a[19], d4));
        a[19] = _mm512_rol_epi64::<56>(_mm512_xor_si512(a[23], d3));
        a[23] = _mm512_rol_epi64::<41>(_mm512_xor_si512(a[15], d0));
        a[15] = _mm512_rol_epi64::<27>(_mm512_xor_si512(a[4], d4));
        a[4] = _mm512_rol_epi64::<14>(_mm512_xor_si512(a[24], d4));
        a[24] = _mm512_rol_epi64::<2>(_mm512_xor_si512(a[21], d1));
        a[21] = _mm512_rol_epi64::<55>(_mm512_xor_si512(a[8], d3));
        a[8] = _mm512_rol_epi64::<45>(_mm512_xor_si512(a[16], d1));
        a[16] = _mm512_rol_epi64::<36>(_mm512_xor_si512(a[5], d0));
        a[5] = _mm512_rol_epi64::<28>(_mm512_xor_si512(a[3], d3));
        a[3] = _mm512_rol_epi64::<21>(_mm512_xor_si512(a[18], d3));
        a[18] = _mm512_rol_epi64::<15>(_mm512_xor_si512(a[17], d2));
        a[17] = _mm512_rol_epi64::<10>(_mm512_xor_si512(a[11], d1));
        a[11] = _mm512_rol_epi64::<6>(_mm512_xor_si512(a[7], d2));
        a[7] = _mm512_rol_epi64::<3>(_mm512_xor_si512(a[10], d0));
        a[10] = t;

        for y in 0..5 {
            let r = 5 * y;
            let b0 = a[r];
            let b1 = a[r + 1];
            let b2 = a[r + 2];
            let b3 = a[r + 3];
            let b4 = a[r + 4];
            a[r] = _mm512_ternarylogic_epi64::<0xD2>(b0, b1, b2);
            a[r + 1] = _mm512_ternarylogic_epi64::<0xD2>(b1, b2, b3);
            a[r + 2] = _mm512_ternarylogic_epi64::<0xD2>(b2, b3, b4);
            a[r + 3] = _mm512_ternarylogic_epi64::<0xD2>(b3, b4, b0);
            a[r + 4] = _mm512_ternarylogic_epi64::<0xD2>(b4, b0, b1);
        }
        a[0] = _mm512_xor_si512(a[0], _mm512_set1_epi64(rc as i64));
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn pack_states_x8(lanes: &[[u64; 25]; 8]) -> [__m512i; 25] {
    let mut s = [_mm512_setzero_si512(); 25];
    for w in 0..25 {
        let tmp = [
            lanes[0][w],
            lanes[1][w],
            lanes[2][w],
            lanes[3][w],
            lanes[4][w],
            lanes[5][w],
            lanes[6][w],
            lanes[7][w],
        ];
        s[w] = _mm512_loadu_si512(tmp.as_ptr().cast());
    }
    s
}

#[target_feature(enable = "avx512f")]
unsafe fn unpack_states_x8(s: &[__m512i; 25]) -> [[u64; 25]; 8] {
    let mut lanes = [[0u64; 25]; 8];
    let mut tmp = [0u64; 8];
    for w in 0..25 {
        _mm512_storeu_si512(tmp.as_mut_ptr().cast(), s[w]);
        for l in 0..8 {
            lanes[l][w] = tmp[l];
        }
    }
    lanes
}

#[target_feature(enable = "avx512f")]
unsafe fn unpack_rate_x8<const RATE_WORDS: usize>(
    s: &[__m512i; 25],
    rate: &mut [[u64; RATE_WORDS]; 8],
) {
    let mut tmp = [0u64; 8];
    for w in 0..RATE_WORDS {
        _mm512_storeu_si512(tmp.as_mut_ptr().cast(), s[w]);
        for l in 0..8 {
            rate[l][w] = tmp[l];
        }
    }
}

#[target_feature(enable = "avx512f")]
pub(super) unsafe fn fill_field_pages_x8<const RATE_WORDS: usize, F: jolt_field::Field>(
    prefix: &[u8],
    page_size: usize,
    canonical_bytes: usize,
    start_page: usize,
    out: &mut [F],
    num_lanes: usize,
) {
    let (base_state, tail) = absorb_common_prefix(prefix, RATE_WORDS);
    let mut lane_states = [[0u64; 25]; 8];
    for (l, slot) in lane_states.iter_mut().enumerate() {
        let page_idx = (start_page + l.min(num_lanes - 1)) as u64;
        *slot = finalize_lane_before_squeeze(RATE_WORDS, &base_state, tail, page_idx);
    }
    let mut state = pack_states_x8(&lane_states);
    let init_blocks = (page_size * canonical_bytes).div_ceil(RATE_WORDS * 8);
    let stride = init_blocks * RATE_WORDS * 8;
    let mut bufs = vec![0u8; num_lanes * stride];
    let mut rate = [[0u64; RATE_WORDS]; 8];
    for blk in 0..init_blocks {
        keccak_f1600_x8(&mut state);
        unpack_rate_x8(&state, &mut rate);
        let off = blk * RATE_WORDS * 8;
        for l in 0..num_lanes {
            let dst = &mut bufs[l * stride + off..l * stride + off + RATE_WORDS * 8];
            for (chunk, &w) in dst.chunks_exact_mut(8).zip(&rate[l]) {
                chunk.copy_from_slice(&w.to_le_bytes());
            }
        }
    }
    let post_states = unpack_states_x8(&state);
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

#[target_feature(enable = "avx512f")]
pub(super) unsafe fn fill_residue_pages_x8<const RATE_WORDS: usize>(
    prefix: &[u8],
    page_size: usize,
    modulus: u64,
    start_page: usize,
    out: &mut [i32],
    num_lanes: usize,
) {
    let (base_state, tail) = absorb_common_prefix(prefix, RATE_WORDS);
    let mut lane_states = [[0u64; 25]; 8];
    for (l, slot) in lane_states.iter_mut().enumerate() {
        let page_idx = (start_page + l.min(num_lanes - 1)) as u64;
        *slot = finalize_lane_before_squeeze(RATE_WORDS, &base_state, tail, page_idx);
    }
    let mut state = pack_states_x8(&lane_states);
    let sampler = ResidueSampler::new(modulus, RATE_WORDS == 21);

    let mut pages: Vec<&mut [i32]> = out.chunks_mut(page_size).collect();
    let mut filled = [0usize; 8];
    let mut active = num_lanes;
    let mut rate = [[0u64; RATE_WORDS]; 8];

    while active >= 2 {
        keccak_f1600_x8(&mut state);
        unpack_rate_x8(&state, &mut rate);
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
        let post = unpack_states_x8(&state);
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
