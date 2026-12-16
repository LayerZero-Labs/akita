use super::{Acc, Limb, MontCoeff, NttPrime, Panel, Tables, N, Q};
use std::arch::x86_64::*;

pub(super) use std::arch::x86_64::{
    _mm256_add_epi32 as add, _mm256_and_si256 as and, _mm256_sub_epi32 as sub,
};
pub(super) type V = __m256i;
pub(super) const W: usize = 8;

pub(super) fn constant(prime: NttPrime<i32>, w: MontCoeff<i32>) -> (i32, i32) {
    (w.raw(), w.raw().wrapping_mul(prime.pinv))
}

#[inline]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn load(p: *const i32) -> V {
    // SAFETY: caller enables AVX2 and provides eight readable lanes.
    unsafe { _mm256_loadu_si256(p.cast()) }
}

#[inline]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn store(p: *mut i32, v: V) {
    // SAFETY: caller enables AVX2 and provides eight writable lanes.
    unsafe { _mm256_storeu_si256(p.cast(), v) }
}

#[inline]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn mask<const PACKED: bool>(src: *const u64, i: usize) -> V {
    // SAFETY: AVX2, i is a multiple of eight below N. Only packed
    // input is dereferenced as a u64, with i/64 in bounds.
    unsafe {
        let bits = if PACKED {
            (*src.add(i / 64) >> (i % 64)) as i32
        } else {
            let x = _mm_loadl_epi64(src.cast::<i8>().add(i).cast());
            return sub(_mm256_setzero_si256(), _mm256_cvtepi8_epi32(x));
        };
        let weights = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
        _mm256_cmpeq_epi32(and(_mm256_set1_epi32(bits), weights), weights)
    }
}

// Signed Montgomery multiplication by a known twiddle. The low halves
// cancel, so we need only the high halves of the two differences.
#[inline]
#[target_feature(enable = "avx2")]
fn product(x: V, w: V, c: V) -> V {
    let t = _mm256_mul_epu32(x, c);
    sub(
        _mm256_mul_epi32(x, w),
        _mm256_mul_epi32(t, _mm256_set1_epi32(Q)),
    )
}

#[inline]
#[target_feature(enable = "avx2")]
fn odd(x: V) -> V {
    _mm256_shuffle_epi32::<0xf5>(x)
}

#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn mul(x: V, (w, c): (V, V)) -> V {
    // |w| < q and |x| < 2^31.
    _mm256_blend_epi32::<0xaa>(odd(product(x, w, c)), product(odd(x), odd(w), odd(c)))
}

// Transpose within each 128-bit half.
#[inline]
#[target_feature(enable = "avx2")]
fn transpose([a, b, c, d]: [V; 4]) -> [V; 4] {
    let x = _mm256_unpacklo_epi32(a, b);
    let y = _mm256_unpacklo_epi32(c, d);
    let z = _mm256_unpackhi_epi32(a, b);
    let t = _mm256_unpackhi_epi32(c, d);
    [
        _mm256_unpacklo_epi64(x, y),
        _mm256_unpackhi_epi64(x, y),
        _mm256_unpacklo_epi64(z, t),
        _mm256_unpackhi_epi64(z, t),
    ]
}

#[inline]
#[target_feature(enable = "avx2")]
fn repeat(table: &[i32; 256]) -> V {
    // SAFETY: AVX2 is enabled and the unaligned load reads entries 4..8.
    unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(table.as_ptr().add(4).cast())) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn lo(x: V, y: V) -> V {
    _mm256_permute2x128_si256::<0x20>(x, y)
}

#[inline]
#[target_feature(enable = "avx2")]
fn hi(x: V, y: V) -> V {
    _mm256_permute2x128_si256::<0x31>(x, y)
}

#[inline]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn tail(t: &Tables, a: *mut i32) {
    // SAFETY: caller enables AVX2 and a holds N coefficients. Each step
    // covers two complete 16-point groups. Table reads end at index 15.
    unsafe {
        let w8 = t.factor(8);
        let w4 = (repeat(&t.value), repeat(&t.quotient));
        let w2 = (
            _mm256_set1_epi32(t.value[3]),
            _mm256_set1_epi32(t.quotient[3]),
        );
        for i in (0..N).step_by(32) {
            let p = a.add(i);
            let u = load(p);
            let v = load(p.add(8));
            let x = load(p.add(16));
            let y = load(p.add(24));
            let s = add(u, v);
            let d = mul(sub(u, v), w8);
            let r = add(x, y);
            let e = mul(sub(x, y), w8);
            let (a0, a1) = (lo(s, r), hi(s, r));
            let (a2, a3) = (lo(d, e), hi(d, e));
            // Only the all-sum branch can exceed 2q at length four.
            // For |z| < 128q and k = floor(z/2^23), |k| <= 129.
            // z-kq = (z mod 2^23) - k*16385 has magnitude below 2q.
            let z = add(a0, a1);
            let k = _mm256_srai_epi32::<23>(z);
            let reduced = sub(z, _mm256_mullo_epi32(k, _mm256_set1_epi32(Q)));
            let [b0, b1, b2, b3] = transpose([
                reduced,
                mul(sub(a0, a1), w4),
                add(a2, a3),
                mul(sub(a2, a3), w4),
            ]);
            let s0 = add(b0, b2);
            let s1 = add(b1, b3);
            let d0 = sub(b0, b2);
            let d1 = mul(sub(b1, b3), w2);
            let [o0, o1, o2, o3] = transpose([add(s0, s1), sub(s0, s1), add(d0, d1), sub(d0, d1)]);
            store(p, lo(o0, o1));
            store(p.add(8), lo(o2, o3));
            store(p.add(16), hi(o0, o1));
            store(p.add(24), hi(o2, o3));
        }
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn accumulate(pair: &mut [Acc], panels: &[Panel], rhs: &[Vec<Limb>; 2]) {
    // SAFETY: caller guarantees AVX2 and BATCH limbs per RHS. Each panel
    // spans 16 lanes. Both 8-lane loads and the two 4-lane i64 stores
    // for each result stay inside that panel's range in 0..N.
    unsafe {
        for (panel_idx, panel) in panels.iter().enumerate() {
            for offset in [0, 8] {
                let i = panel_idx * 16 + offset;
                let mut sums = [[_mm256_setzero_si256(); 2]; 4];
                for ((col, a), b) in panel.0.iter().zip(&rhs[0]).zip(&rhs[1]) {
                    let x = load(a.data.as_ptr().add(i));
                    let y = load(b.data.as_ptr().add(i));
                    for (row, values) in col.iter().enumerate() {
                        let m = load(values.as_ptr().add(offset));
                        let m_odd = _mm256_srli_epi64::<32>(m);
                        for (b, v) in [x, y].into_iter().enumerate() {
                            let s = &mut sums[2 * b + row];
                            s[0] = _mm256_add_epi64(s[0], _mm256_mul_epi32(m, v));
                            let v_odd = _mm256_srli_epi64::<32>(v);
                            s[1] = _mm256_add_epi64(s[1], _mm256_mul_epi32(m_odd, v_odd));
                        }
                    }
                }
                for (acc, rows) in pair.iter_mut().zip(sums.chunks_exact(2)) {
                    for (dst, &[even, odd]) in acc.iter_mut().zip(rows) {
                        let l = _mm256_unpacklo_epi64(even, odd);
                        let h = _mm256_unpackhi_epi64(even, odd);
                        let a = _mm256_permute2x128_si256::<0x20>(l, h);
                        let b = _mm256_permute2x128_si256::<0x31>(l, h);
                        for (off, value) in [(0, a), (4, b)] {
                            let p = dst.as_mut_ptr().add(i + off).cast();
                            let sum = _mm256_add_epi64(_mm256_loadu_si256(p), value);
                            _mm256_storeu_si256(p, sum);
                        }
                    }
                }
            }
        }
    }
}
