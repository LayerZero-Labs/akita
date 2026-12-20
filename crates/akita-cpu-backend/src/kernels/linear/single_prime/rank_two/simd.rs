//! Bit-only DIF with signed, noncanonical output for the wide dot.
//! The existing inverse consumes ordinary bit-reversed Montgomery residues.

use super::{
    from_fn, Acc, AkitaError, CrtNttParamSet, Limb, MontCoeff, NttPrime, Panel, BATCH, N, Q,
};

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "aarch64")]
mod neon;

#[cfg(target_arch = "x86_64")]
use avx2 as lanes;
#[cfg(target_arch = "aarch64")]
use neon as lanes;

use lanes::{accumulate, add, and, constant, load, mask, mul, store, sub, tail, V, W};

pub(super) const LANES: usize = W;

pub(super) fn available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("neon")
    }
}

#[repr(C, align(64))]
pub(super) struct Tables {
    head: [[i32; N]; 4],
    value: [i32; 256],
    quotient: [i32; 256],
}

impl Tables {
    pub(super) fn new<const D: usize>(params: &CrtNttParamSet<i32, 1, D>) -> Self {
        assert!(available() && D == N && params.primes[0].p == Q);
        let prime = params.primes[0];
        let [fwd, _, psi, _] = params.twiddles[0].negacyclic_tables();
        // After two DIF stages quarter r fixes the low two frequency
        // bits to reverse_bits(r). The input twist contributes the +1.
        // Fold the signs (psi^N = -1) into centered Montgomery constants.
        let head = [1usize, 5, 3, 7].map(|power| {
            from_fn(|j| {
                let e = power * j;
                let x = prime.center(psi[e % N].raw());
                if e & N == 0 {
                    x
                } else {
                    -x
                }
            })
        });
        let mut value = [0; 256];
        let mut quotient = [0; 256];
        for i in 1..256 {
            (value[i], quotient[i]) = constant(prime, fwd[i - 1]);
        }
        Self {
            head,
            value,
            quotient,
        }
    }

    pub(super) fn bytes<const D: usize>(
        &self,
        src: &[i8; D],
        dst: &mut [i32; N],
    ) -> Result<(), AkitaError> {
        assert_eq!(D, N);
        // Only bit zero may be set, including in directly decoded planes.
        if src.iter().fold(0u8, |acc, &x| acc | x as u8) > 1 {
            return Err(AkitaError::InvalidInput(
                "bit plane contains coefficient outside {0, 1}".into(),
            ));
        }
        // SAFETY: construction checked SIMD support. src has N bit bytes,
        // dst is a disjoint N-lane array, and PACKED is false.
        unsafe { self.transform::<false>(src.as_ptr().cast(), dst) }
        Ok(())
    }

    pub(super) fn packed(&self, src: &[u64; N / 64], dst: &mut [i32; N]) {
        // SAFETY: construction checked SIMD support. src holds N packed
        // bits in aligned u64 words and dst is a disjoint N-lane array.
        unsafe { self.transform::<true>(src.as_ptr(), dst) }
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    unsafe fn transform<const PACKED: bool>(&self, src: *const u64, dst: &mut [i32; N]) {
        let a = dst.as_mut_ptr();
        // SAFETY: caller supplies the SIMD feature and N bits in the
        // selected representation. W divides 16, so each load and store
        // stays in its quarter, stage or 32-coefficient tail group.
        unsafe {
            for j in (0..256).step_by(W) {
                let masks = [
                    mask::<PACKED>(src, j),
                    mask::<PACKED>(src, j + 256),
                    mask::<PACKED>(src, j + 512),
                    mask::<PACKED>(src, j + 768),
                ];
                for (r, table) in self.head.iter().enumerate() {
                    let t = table.as_ptr().add(j);
                    let x = add(and(load(t), masks[0]), and(load(t.add(256)), masks[1]));
                    let y = add(
                        and(load(t.add(512)), masks[2]),
                        and(load(t.add(768)), masks[3]),
                    );
                    store(a.add(j + r * 256), add(x, y));
                }
            }

            // Head magnitudes are below 2q. Differences and sums at
            // lengths 128,64,32,16,8,4 stay below 128q < 2^31. Every
            // twiddle product returns to (-q,q). No sum folds here.
            for len in [128, 32] {
                let h = len / 2;
                for j in (0..h).step_by(W) {
                    let w0 = self.factor(len + j);
                    let w1 = self.factor(len + h + j);
                    let w2 = self.factor(h + j);
                    for base in (0..N).step_by(2 * len) {
                        let p = a.add(base + j);
                        let u = load(p);
                        let v = load(p.add(h));
                        let x = load(p.add(len));
                        let y = load(p.add(len + h));
                        let l = add(u, x);
                        let r = add(v, y);
                        let d = mul(sub(u, x), w0);
                        let e = mul(sub(v, y), w1);
                        store(p, add(l, r));
                        store(p.add(h), mul(sub(l, r), w2));
                        store(p.add(len), add(d, e));
                        store(p.add(len + h), mul(sub(d, e), w2));
                    }
                }
            }
            tail(self, a);
        }
    }

    #[inline]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    unsafe fn factor(&self, i: usize) -> (V, V) {
        // SAFETY: caller enables SIMD and i..i+W is within 1..256.
        unsafe {
            (
                load(self.value.as_ptr().add(i)),
                load(self.quotient.as_ptr().add(i)),
            )
        }
    }

    pub(super) fn dot(&self, pair: &mut [Acc], panels: &[Panel], rhs: &[Vec<Limb>; 2]) {
        assert_eq!(panels.len(), N / 16);
        assert!(rhs.iter().all(|v| v.len() == BATCH));
        // SAFETY: construction checked SIMD, both RHS buffers and the
        // complete panel span are checked above, and outputs are exclusive.
        unsafe { accumulate(pair, panels, rhs) }
    }
}
