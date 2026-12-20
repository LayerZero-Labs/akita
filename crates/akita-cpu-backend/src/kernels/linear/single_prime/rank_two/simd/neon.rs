use super::{Acc, Limb, MontCoeff, NttPrime, Panel, Tables, N, Q};
use std::arch::aarch64::*;

pub(super) use std::arch::aarch64::{
    vaddq_s32 as add, vandq_s32 as and, vld1q_s32 as load, vst1q_s32 as store, vsubq_s32 as sub,
};
pub(super) type V = int32x4_t;
pub(super) const W: usize = 4;

pub(super) fn constant(prime: NttPrime<i32>, w: MontCoeff<i32>) -> (i32, i32) {
    let value = prime.center(prime.to_canonical(w));
    let q = i64::from(Q);
    let quotient = ((i64::from(value) << 32) + q).div_euclid(2 * q);
    (value, quotient as i32)
}

#[inline]
#[target_feature(enable = "neon")]
pub(super) unsafe fn mask<const PACKED: bool>(src: *const u64, i: usize) -> V {
    // SAFETY: NEON and four bits from a complete word or four readable
    // bytes at i. Byte input needs no alignment.
    unsafe {
        if PACKED {
            let bits = (*src.add(i / 64) >> (i % 64)) as i32;
            let weights = load([1, 2, 4, 8].as_ptr());
            vreinterpretq_s32_u32(vtstq_s32(vdupq_n_s32(bits), weights))
        } else {
            let bytes = src.cast::<u8>().add(i).cast::<[u8; 4]>().read();
            let v = vcreate_u8(u64::from(u32::from_le_bytes(bytes)));
            vnegq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(vmovl_u8(v)))))
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
pub(super) fn mul(x: V, (w, c): (V, V)) -> V {
    // Rounded Barrett quotient error is at most 1/2 + |x|/2^32 < 1.
    // Neither high multiply nor result saturates.
    vmlsq_s32(vmulq_s32(x, w), vqrdmulhq_s32(x, c), vdupq_n_s32(Q))
}

#[inline]
#[target_feature(enable = "neon")]
pub(super) unsafe fn tail(t: &Tables, a: *mut i32) {
    // SAFETY: caller enables NEON. Each group holds all 16 inputs and
    // outputs. Factors read indices 3 through 15 of the stage tables.
    unsafe {
        let w8 = t.factor(8);
        let w12 = t.factor(12);
        let w4 = t.factor(4);
        let w2 = (vdupq_n_s32(t.value[3]), vdupq_n_s32(t.quotient[3]));
        for i in (0..N).step_by(16) {
            let p = a.add(i);
            let u = load(p);
            let v = load(p.add(4));
            let x = load(p.add(8));
            let y = load(p.add(12));
            let s = add(u, x);
            let r = add(v, y);
            let d = mul(sub(u, x), w8);
            let e = mul(sub(v, y), w12);
            // |z| < 128q. Subtracting floor(z/2^23) copies of q leaves
            // less than 2^23 + 129*16385 < 2q in magnitude.
            let z = add(s, r);
            let a0 = vmlsq_s32(z, vshrq_n_s32::<23>(z), vdupq_n_s32(Q));
            let a1 = mul(sub(s, r), w4);
            let a2 = add(d, e);
            let a3 = mul(sub(d, e), w4);
            let l = vtrn1q_s32(a0, a1);
            let h = vtrn2q_s32(a0, a1);
            let m = vtrn1q_s32(a2, a3);
            let n = vtrn2q_s32(a2, a3);
            let b0 = vcombine_s32(vget_low_s32(l), vget_low_s32(m));
            let b1 = vcombine_s32(vget_low_s32(h), vget_low_s32(n));
            let b2 = vcombine_s32(vget_high_s32(l), vget_high_s32(m));
            let b3 = vcombine_s32(vget_high_s32(h), vget_high_s32(n));
            let s0 = add(b0, b2);
            let s1 = add(b1, b3);
            let d0 = sub(b0, b2);
            let d1 = mul(sub(b1, b3), w2);
            // Keep the four outputs in vector order through the dot.
            store(p, add(s0, s1));
            store(p.add(4), sub(s0, s1));
            store(p.add(8), add(d0, d1));
            store(p.add(12), sub(d0, d1));
        }
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn accumulate(pair: &mut [Acc], panels: &[Panel], rhs: &[Vec<Limb>; 2]) {
    // SAFETY: caller enables NEON and supplies BATCH limbs per RHS.
    // Each step visits four lanes inside a 16-lane panel, including
    // the two pairs of i64 accumulators at the same offsets.
    unsafe {
        for (panel_idx, panel) in panels.iter().enumerate() {
            for offset in (0..16).step_by(4) {
                let i = panel_idx * 16 + offset;
                let mut sums = [[vdupq_n_s64(0); 2]; 4];
                for ((col, a), b) in panel.0.iter().zip(&rhs[0]).zip(&rhs[1]) {
                    let x = load(a.data.as_ptr().add(i));
                    let y = load(b.data.as_ptr().add(i));
                    for (row, values) in col.iter().enumerate() {
                        let m = load(values.as_ptr().add(offset));
                        for (b, v) in [x, y].into_iter().enumerate() {
                            let s = &mut sums[2 * b + row];
                            s[0] = vmlal_s32(s[0], vget_low_s32(m), vget_low_s32(v));
                            s[1] = vmlal_high_s32(s[1], m, v);
                        }
                    }
                }
                for (acc, rows) in pair.iter_mut().zip(sums.chunks_exact(2)) {
                    for (dst, &[lo, hi]) in acc.iter_mut().zip(rows) {
                        let p = dst.as_mut_ptr().add(i);
                        vst1q_s64(p, vaddq_s64(vld1q_s64(p), lo));
                        vst1q_s64(p.add(2), vaddq_s64(vld1q_s64(p.add(2)), hi));
                    }
                }
            }
        }
    }
}
