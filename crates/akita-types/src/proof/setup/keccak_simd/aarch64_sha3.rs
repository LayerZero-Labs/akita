use super::*;
use std::arch::aarch64::{
    uint64x2_t, vbcaxq_u64, vcombine_u64, vcreate_u64, vdupq_n_u64, veor3q_u64, veorq_u64,
    vgetq_lane_u64, vrax1q_u64, vxarq_u64,
};

/// Rotation of lane `x + 5 y`.
const RHO: [u32; 25] = [
    0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14,
];

/// `SOURCE[j]` is the lane that rho-pi moves to position `j`.
const SOURCE: [usize; 25] = {
    let mut source = [0; 25];
    let mut lane = 0;
    while lane < 25 {
        let (x, y) = (lane % 5, lane / 5);
        source[y + 5 * ((2 * x + 3 * y) % 5)] = lane;
        lane += 1;
    }
    source
};

/// One scalar Keccak-f1600 round, row by row so few rotated lanes stay live.
#[inline(always)]
fn scalar_round(a: &mut [u64; 25], rc: u64) {
    let c = [
        a[0] ^ a[5] ^ a[10] ^ a[15] ^ a[20],
        a[1] ^ a[6] ^ a[11] ^ a[16] ^ a[21],
        a[2] ^ a[7] ^ a[12] ^ a[17] ^ a[22],
        a[3] ^ a[8] ^ a[13] ^ a[18] ^ a[23],
        a[4] ^ a[9] ^ a[14] ^ a[19] ^ a[24],
    ];
    let d = [
        c[4] ^ c[1].rotate_left(1),
        c[0] ^ c[2].rotate_left(1),
        c[1] ^ c[3].rotate_left(1),
        c[2] ^ c[4].rotate_left(1),
        c[3] ^ c[0].rotate_left(1),
    ];
    let lanes = *a;
    for row in (0..25).step_by(5) {
        let b0 = {
            let lane = SOURCE[row];
            (lanes[lane] ^ d[lane % 5]).rotate_left(RHO[lane])
        };
        let b1 = {
            let lane = SOURCE[row + 1];
            (lanes[lane] ^ d[lane % 5]).rotate_left(RHO[lane])
        };
        let b2 = {
            let lane = SOURCE[row + 2];
            (lanes[lane] ^ d[lane % 5]).rotate_left(RHO[lane])
        };
        let b3 = {
            let lane = SOURCE[row + 3];
            (lanes[lane] ^ d[lane % 5]).rotate_left(RHO[lane])
        };
        let b4 = {
            let lane = SOURCE[row + 4];
            (lanes[lane] ^ d[lane % 5]).rotate_left(RHO[lane])
        };
        a[row] = b0 ^ (!b1 & b2);
        a[row + 1] = b1 ^ (!b2 & b3);
        a[row + 2] = b2 ^ (!b3 & b4);
        a[row + 3] = b3 ^ (!b4 & b0);
        a[row + 4] = b4 ^ (!b0 & b1);
    }
    a[0] ^= rc;
}

// SAFETY: requires AArch64 `sha3` target feature; operates solely on register values.
#[target_feature(enable = "sha3")]
#[inline]
pub(super) unsafe fn keccak_f1600_x2(v: &mut [uint64x2_t; 25]) {
    for &rc in &RC {
        let p0 = veor3q_u64(v[0], v[5], veor3q_u64(v[10], v[15], v[20]));
        let p1 = veor3q_u64(v[1], v[6], veor3q_u64(v[11], v[16], v[21]));
        let p2 = veor3q_u64(v[2], v[7], veor3q_u64(v[12], v[17], v[22]));
        let p3 = veor3q_u64(v[3], v[8], veor3q_u64(v[13], v[18], v[23]));
        let p4 = veor3q_u64(v[4], v[9], veor3q_u64(v[14], v[19], v[24]));

        let t0 = vrax1q_u64(p4, p1);
        let t1 = vrax1q_u64(p0, p2);
        let t2 = vrax1q_u64(p1, p3);
        let t3 = vrax1q_u64(p2, p4);
        let t4 = vrax1q_u64(p3, p0);

        let rotated: [uint64x2_t; 25] = [
            vxarq_u64::<0>(v[0], t0),
            vxarq_u64::<20>(v[6], t1),
            vxarq_u64::<21>(v[12], t2),
            vxarq_u64::<43>(v[18], t3),
            vxarq_u64::<50>(v[24], t4),
            vxarq_u64::<36>(v[3], t3),
            vxarq_u64::<44>(v[9], t4),
            vxarq_u64::<61>(v[10], t0),
            vxarq_u64::<19>(v[16], t1),
            vxarq_u64::<3>(v[22], t2),
            vxarq_u64::<63>(v[1], t1),
            vxarq_u64::<58>(v[7], t2),
            vxarq_u64::<39>(v[13], t3),
            vxarq_u64::<56>(v[19], t4),
            vxarq_u64::<46>(v[20], t0),
            vxarq_u64::<37>(v[4], t4),
            vxarq_u64::<28>(v[5], t0),
            vxarq_u64::<54>(v[11], t1),
            vxarq_u64::<49>(v[17], t2),
            vxarq_u64::<8>(v[23], t3),
            vxarq_u64::<2>(v[2], t2),
            vxarq_u64::<9>(v[8], t3),
            vxarq_u64::<25>(v[14], t4),
            vxarq_u64::<23>(v[15], t0),
            vxarq_u64::<62>(v[21], t1),
        ];

        for y in 0..5 {
            let r = 5 * y;
            let b0 = rotated[r];
            let b1 = rotated[r + 1];
            let b2 = rotated[r + 2];
            let b3 = rotated[r + 3];
            let b4 = rotated[r + 4];
            v[r] = vbcaxq_u64(b0, b2, b1);
            v[r + 1] = vbcaxq_u64(b1, b3, b2);
            v[r + 2] = vbcaxq_u64(b2, b4, b3);
            v[r + 3] = vbcaxq_u64(b3, b0, b4);
            v[r + 4] = vbcaxq_u64(b4, b1, b0);
        }
        v[0] = veorq_u64(v[0], vdupq_n_u64(rc));
    }
}

// SAFETY: requires AArch64 `sha3` target feature; operates solely on register values.
#[target_feature(enable = "sha3")]
#[inline]
pub(super) unsafe fn keccak_f1600_x3(v: &mut [uint64x2_t; 25], scalar: &mut [u64; 25]) {
    for &rc in &RC {
        let p0 = veor3q_u64(v[0], v[5], veor3q_u64(v[10], v[15], v[20]));
        let p1 = veor3q_u64(v[1], v[6], veor3q_u64(v[11], v[16], v[21]));
        let p2 = veor3q_u64(v[2], v[7], veor3q_u64(v[12], v[17], v[22]));
        let p3 = veor3q_u64(v[3], v[8], veor3q_u64(v[13], v[18], v[23]));
        let p4 = veor3q_u64(v[4], v[9], veor3q_u64(v[14], v[19], v[24]));

        let t0 = vrax1q_u64(p4, p1);
        let t1 = vrax1q_u64(p0, p2);
        let t2 = vrax1q_u64(p1, p3);
        let t3 = vrax1q_u64(p2, p4);
        let t4 = vrax1q_u64(p3, p0);

        let rotated: [uint64x2_t; 25] = [
            vxarq_u64::<0>(v[0], t0),
            vxarq_u64::<20>(v[6], t1),
            vxarq_u64::<21>(v[12], t2),
            vxarq_u64::<43>(v[18], t3),
            vxarq_u64::<50>(v[24], t4),
            vxarq_u64::<36>(v[3], t3),
            vxarq_u64::<44>(v[9], t4),
            vxarq_u64::<61>(v[10], t0),
            vxarq_u64::<19>(v[16], t1),
            vxarq_u64::<3>(v[22], t2),
            vxarq_u64::<63>(v[1], t1),
            vxarq_u64::<58>(v[7], t2),
            vxarq_u64::<39>(v[13], t3),
            vxarq_u64::<56>(v[19], t4),
            vxarq_u64::<46>(v[20], t0),
            vxarq_u64::<37>(v[4], t4),
            vxarq_u64::<28>(v[5], t0),
            vxarq_u64::<54>(v[11], t1),
            vxarq_u64::<49>(v[17], t2),
            vxarq_u64::<8>(v[23], t3),
            vxarq_u64::<2>(v[2], t2),
            vxarq_u64::<9>(v[8], t3),
            vxarq_u64::<25>(v[14], t4),
            vxarq_u64::<23>(v[15], t0),
            vxarq_u64::<62>(v[21], t1),
        ];

        // The scalar round has no data dependence on the vector lanes, so the
        // core issues integer and vector rounds in the same window.
        scalar_round(scalar, rc);

        for y in 0..5 {
            let r = 5 * y;
            let b0 = rotated[r];
            let b1 = rotated[r + 1];
            let b2 = rotated[r + 2];
            let b3 = rotated[r + 3];
            let b4 = rotated[r + 4];
            v[r] = vbcaxq_u64(b0, b2, b1);
            v[r + 1] = vbcaxq_u64(b1, b3, b2);
            v[r + 2] = vbcaxq_u64(b2, b4, b3);
            v[r + 3] = vbcaxq_u64(b3, b0, b4);
            v[r + 4] = vbcaxq_u64(b4, b1, b0);
        }
        v[0] = veorq_u64(v[0], vdupq_n_u64(rc));
    }
}

// SAFETY: requires AArch64 `sha3` target feature; operates solely on stack arrays.
#[target_feature(enable = "sha3")]
#[inline]
pub(super) unsafe fn pack_pair(first: &[u64; 25], second: &[u64; 25]) -> [uint64x2_t; 25] {
    let zero = vdupq_n_u64(0);
    let mut s = [zero; 25];
    for ((dst, &a), &b) in s.iter_mut().zip(first).zip(second) {
        *dst = vcombine_u64(vcreate_u64(a), vcreate_u64(b));
    }
    s
}

// SAFETY: requires AArch64 `sha3` target feature; operates solely on stack arrays.
#[target_feature(enable = "sha3")]
#[inline]
pub(super) unsafe fn unpack_pair(s: &[uint64x2_t; 25]) -> ([u64; 25], [u64; 25]) {
    let mut first = [0u64; 25];
    let mut second = [0u64; 25];
    for ((&lane, a), b) in s.iter().zip(&mut first).zip(&mut second) {
        *a = vgetq_lane_u64::<0>(lane);
        *b = vgetq_lane_u64::<1>(lane);
    }
    (first, second)
}

// SAFETY: requires AArch64 `sha3` target feature; operates solely on stack arrays.
#[target_feature(enable = "sha3")]
#[inline]
unsafe fn unpack_rate_pair<const RATE_WORDS: usize>(
    s: &[uint64x2_t; 25],
    first: &mut [u64; RATE_WORDS],
    second: &mut [u64; RATE_WORDS],
) {
    for ((&lane, a), b) in s.iter().zip(first.iter_mut()).zip(second.iter_mut()) {
        *a = vgetq_lane_u64::<0>(lane);
        *b = vgetq_lane_u64::<1>(lane);
    }
}

#[inline]
fn write_rate_le<const RATE_WORDS: usize>(dst: &mut [u8], words: &[u64; RATE_WORDS]) {
    for (chunk, &w) in dst.chunks_exact_mut(8).zip(words) {
        chunk.copy_from_slice(&w.to_le_bytes());
    }
}

// SAFETY: requires AArch64 `sha3` target feature and `2 <= num_lanes <= 3`.
#[target_feature(enable = "sha3")]
pub(super) unsafe fn fill_field_pages_x3<const RATE_WORDS: usize, F: jolt_field::Field>(
    prefix: &[u8],
    page_size: usize,
    canonical_bytes: usize,
    start_page: usize,
    out: &mut [F],
    num_lanes: usize,
) {
    debug_assert!((2..=3).contains(&num_lanes));
    let (base_state, tail) = absorb_common_prefix(prefix, RATE_WORDS);
    let mut lane_states = [[0u64; 25]; 3];
    for (l, slot) in lane_states.iter_mut().take(num_lanes).enumerate() {
        let page_idx = (start_page + l) as u64;
        *slot = finalize_lane_before_squeeze(RATE_WORDS, &base_state, tail, page_idx);
    }
    let mut vec_state = pack_pair(&lane_states[0], &lane_states[1]);
    let mut scalar_state = lane_states[2];

    let init_blocks = (page_size * canonical_bytes).div_ceil(RATE_WORDS * 8);
    let stride = init_blocks * RATE_WORDS * 8;
    let mut bufs = vec![0u8; num_lanes * stride];
    let mut rate0 = [0u64; RATE_WORDS];
    let mut rate1 = [0u64; RATE_WORDS];

    if num_lanes == 3 {
        for blk in 0..init_blocks {
            keccak_f1600_x3(&mut vec_state, &mut scalar_state);
            unpack_rate_pair(&vec_state, &mut rate0, &mut rate1);
            let off = blk * RATE_WORDS * 8;
            write_rate_le(&mut bufs[off..off + RATE_WORDS * 8], &rate0);
            write_rate_le(
                &mut bufs[stride + off..stride + off + RATE_WORDS * 8],
                &rate1,
            );
            let mut rate2 = [0u64; RATE_WORDS];
            rate2.copy_from_slice(&scalar_state[..RATE_WORDS]);
            write_rate_le(
                &mut bufs[2 * stride + off..2 * stride + off + RATE_WORDS * 8],
                &rate2,
            );
        }
    } else {
        for blk in 0..init_blocks {
            keccak_f1600_x2(&mut vec_state);
            unpack_rate_pair(&vec_state, &mut rate0, &mut rate1);
            let off = blk * RATE_WORDS * 8;
            write_rate_le(&mut bufs[off..off + RATE_WORDS * 8], &rate0);
            write_rate_le(
                &mut bufs[stride + off..stride + off + RATE_WORDS * 8],
                &rate1,
            );
        }
    }

    let (post0, post1) = unpack_pair(&vec_state);
    let post_states = [post0, post1, scalar_state];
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

// SAFETY: requires AArch64 `sha3` target feature and `2 <= num_lanes <= 3`.
#[target_feature(enable = "sha3")]
pub(super) unsafe fn fill_residue_pages_x3<const RATE_WORDS: usize, T>(
    prefix: &[u8],
    page_size: usize,
    modulus: u64,
    start_page: usize,
    out: &mut [T],
    num_lanes: usize,
    write: fn(&mut [T], &[i32]),
) {
    debug_assert!((2..=3).contains(&num_lanes));
    let (base_state, tail) = absorb_common_prefix(prefix, RATE_WORDS);
    let mut lane_states = [[0u64; 25]; 3];
    for (l, slot) in lane_states.iter_mut().take(num_lanes).enumerate() {
        let page_idx = (start_page + l) as u64;
        *slot = finalize_lane_before_squeeze(RATE_WORDS, &base_state, tail, page_idx);
    }
    let sampler = ResidueSampler::new(modulus, RATE_WORDS == 21);

    let mut pages: Vec<&mut [T]> = out.chunks_mut(page_size).collect();
    let mut filled = [0usize; 3];
    let mut active = pages.iter().filter(|p| !p.is_empty()).count();
    let mut rate0 = [0u64; RATE_WORDS];
    let mut rate1 = [0u64; RATE_WORDS];
    let mut rate2 = [0u64; RATE_WORDS];

    if active == 3 {
        let mut vec_state = pack_pair(&lane_states[0], &lane_states[1]);
        let mut scalar_state = lane_states[2];
        while active == 3 {
            keccak_f1600_x3(&mut vec_state, &mut scalar_state);
            unpack_rate_pair(&vec_state, &mut rate0, &mut rate1);
            rate2.copy_from_slice(&scalar_state[..RATE_WORDS]);
            let rates = [&rate0, &rate1, &rate2];
            for (l, rate) in rates.iter().enumerate() {
                filled[l] =
                    consume_residue_block_aarch64(rate, sampler, pages[l], filled[l], write);
                if filled[l] == pages[l].len() {
                    active -= 1;
                }
            }
        }
        let (s0, s1) = unpack_pair(&vec_state);
        lane_states[0] = s0;
        lane_states[1] = s1;
        lane_states[2] = scalar_state;
    }

    if active == 2 {
        let mut pair = [0usize; 2];
        let mut idx = 0usize;
        for l in 0..num_lanes {
            if filled[l] < pages[l].len() {
                pair[idx] = l;
                idx += 1;
            }
        }
        debug_assert_eq!(idx, 2);
        let (l0, l1) = (pair[0], pair[1]);
        let mut vec_state = pack_pair(&lane_states[l0], &lane_states[l1]);
        while active == 2 {
            keccak_f1600_x2(&mut vec_state);
            unpack_rate_pair(&vec_state, &mut rate0, &mut rate1);
            filled[l0] =
                consume_residue_block_aarch64(&rate0, sampler, pages[l0], filled[l0], write);
            if filled[l0] == pages[l0].len() {
                active -= 1;
            }
            filled[l1] =
                consume_residue_block_aarch64(&rate1, sampler, pages[l1], filled[l1], write);
            if filled[l1] == pages[l1].len() {
                active -= 1;
            }
        }
        let (s0, s1) = unpack_pair(&vec_state);
        lane_states[l0] = s0;
        lane_states[l1] = s1;
    }

    if active == 1 {
        for l in 0..num_lanes {
            if filled[l] < pages[l].len() {
                let mut st = lane_states[l];
                let mut r = [0u64; RATE_WORDS];
                while filled[l] < pages[l].len() {
                    keccak_f1600_scalar(&mut st);
                    r.copy_from_slice(&st[..RATE_WORDS]);
                    filled[l] =
                        consume_residue_block_aarch64(&r, sampler, pages[l], filled[l], write);
                }
            }
        }
    }
}

// SAFETY: requires AArch64 `sha3` target feature and `2 <= num_lanes <= 3`.
#[cfg(test)]
#[target_feature(enable = "sha3")]
pub(super) unsafe fn squeeze_pages_x3<const RATE_WORDS: usize>(
    prefix: &[u8],
    start_page: usize,
    num_lanes: usize,
    num_blocks: usize,
) -> Vec<Vec<u8>> {
    debug_assert!((2..=3).contains(&num_lanes));
    let (base_state, tail) = absorb_common_prefix(prefix, RATE_WORDS);
    let mut lane_states = [[0u64; 25]; 3];
    for (l, slot) in lane_states.iter_mut().take(num_lanes).enumerate() {
        let page_idx = (start_page + l) as u64;
        *slot = finalize_lane_before_squeeze(RATE_WORDS, &base_state, tail, page_idx);
    }
    let mut vec_state = pack_pair(&lane_states[0], &lane_states[1]);
    let mut scalar_state = lane_states[2];
    let mut out = vec![vec![0u8; num_blocks * RATE_WORDS * 8]; num_lanes];
    let mut rate0 = [0u64; RATE_WORDS];
    let mut rate1 = [0u64; RATE_WORDS];
    let mut rate2 = [0u64; RATE_WORDS];

    for blk in 0..num_blocks {
        let off = blk * RATE_WORDS * 8;
        if num_lanes == 3 {
            keccak_f1600_x3(&mut vec_state, &mut scalar_state);
            unpack_rate_pair(&vec_state, &mut rate0, &mut rate1);
            rate2.copy_from_slice(&scalar_state[..RATE_WORDS]);
            write_rate_le(&mut out[0][off..off + RATE_WORDS * 8], &rate0);
            write_rate_le(&mut out[1][off..off + RATE_WORDS * 8], &rate1);
            write_rate_le(&mut out[2][off..off + RATE_WORDS * 8], &rate2);
        } else {
            keccak_f1600_x2(&mut vec_state);
            unpack_rate_pair(&vec_state, &mut rate0, &mut rate1);
            write_rate_le(&mut out[0][off..off + RATE_WORDS * 8], &rate0);
            write_rate_le(&mut out[1][off..off + RATE_WORDS * 8], &rate1);
        }
    }
    out
}
