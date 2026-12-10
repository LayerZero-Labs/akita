use super::fixed::{sub, U192};

#[derive(Clone, Copy, Debug)]
pub(super) struct CdtView {
    words: [&'static [u64]; 3],
    #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
    last_mid: usize,
    #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
    last_high: usize,
}

pub(super) struct CdtTable<const N: usize> {
    words: [[u64; N]; 3],
    #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
    last_mid: usize,
    #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
    last_high: usize,
}

impl<const N: usize> CdtTable<N> {
    pub(super) const fn new(rows: [U192; N]) -> Self {
        let mut words = [[0; N]; 3];
        #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
        let (mut last_mid, mut last_high) = (0, 0);
        let mut i = 0;
        while i < N {
            let [lo, mid, hi] = rows[i];
            words[0][i] = lo;
            words[1][i] = mid;
            words[2][i] = hi;
            #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
            {
                if mid != 0 {
                    last_mid = i + 1;
                }
                if hi != 0 {
                    last_high = i + 1;
                }
            }
            i += 1;
        }
        Self {
            words,
            #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
            last_mid,
            #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
            last_high,
        }
    }

    pub(super) const fn view(&'static self) -> CdtView {
        CdtView {
            words: [&self.words[0], &self.words[1], &self.words[2]],
            #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
            last_mid: self.last_mid,
            #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
            last_high: self.last_high,
        }
    }
}

impl CdtView {
    #[inline]
    fn scalar(self, start: usize, coin: U192) -> u32 {
        let [lo, mid, high] = self.words;
        (start..lo.len())
            .map(|i| sub(coin, [lo[i], mid[i], high[i]]).1 as u32)
            .sum()
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum CdtKernel {
    Scalar,
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    Neon,
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    Avx2,
}

impl CdtKernel {
    pub(super) fn detect() -> Self {
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        if std::arch::is_aarch64_feature_detected!("neon") {
            return Self::Neon;
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if std::arch::is_x86_feature_detected!("avx2") {
            return Self::Avx2;
        }
        Self::Scalar
    }

    #[inline]
    pub(super) fn sample(self, table: CdtView, coin: U192) -> u32 {
        match self {
            Self::Scalar => table.scalar(0, coin),
            #[cfg(all(feature = "simd", target_arch = "aarch64"))]
            // SAFETY: detect checks for the NEON target feature.
            Self::Neon => unsafe { neon(table, coin) },
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            // SAFETY: detect checks for the AVX2 target feature.
            Self::Avx2 => unsafe { avx2(table, coin) },
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn neon(table: CdtView, coin: U192) -> u32 {
    use core::arch::aarch64::*;

    let [u0, u1, u2] = coin.map(|word| vdupq_n_u64(word));
    let mut sum = vdupq_n_u64(0);
    let [lo, mid, high] = table.words;
    let end = lo.len() / 2 * 2;
    for i in (0..end).step_by(2) {
        // SAFETY: i is a two-word block start within each word slice.
        let a0 = unsafe { vld1q_u64(lo[i..].as_ptr()) };
        let low = vcgtq_u64(a0, u0);
        let middle = if i < table.last_mid {
            let a1 = unsafe { vld1q_u64(mid[i..].as_ptr()) };
            vorrq_u64(vcgtq_u64(a1, u1), vandq_u64(vceqq_u64(a1, u1), low))
        } else {
            vandq_u64(vceqq_u64(vdupq_n_u64(0), u1), low)
        };
        let upper = if i < table.last_high {
            let a2 = unsafe { vld1q_u64(high[i..].as_ptr()) };
            vorrq_u64(vcgtq_u64(a2, u2), vandq_u64(vceqq_u64(a2, u2), middle))
        } else {
            vandq_u64(vceqq_u64(vdupq_n_u64(0), u2), middle)
        };
        sum = vsubq_u64(sum, upper);
    }
    vaddvq_u64(sum) as u32 + table.scalar(end, coin)
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn avx2(table: CdtView, coin: U192) -> u32 {
    use core::arch::x86_64::*;

    // Bias the unsigned operands to use AVX2's signed comparisons.
    let bias = 1u64 << 63;
    let [u0, u1, u2] = coin.map(|u| _mm256_set1_epi64x((u ^ bias) as i64));
    let mut sum = _mm256_setzero_si256();
    let [lo, mid, high] = table.words;
    let biased_zero = _mm256_set1_epi64x(bias as i64);
    let end = lo.len() / 4 * 4;
    for i in (0..end).step_by(4) {
        let word = |words: &[u64]| {
            // SAFETY: i is a four-word block start in each word slice.
            let value = unsafe { _mm256_loadu_si256(words[i..].as_ptr().cast()) };
            _mm256_xor_si256(value, biased_zero)
        };
        let low = _mm256_cmpgt_epi64(word(lo), u0);
        let upper_word = |a, u, borrow| {
            _mm256_or_si256(
                _mm256_cmpgt_epi64(a, u),
                _mm256_and_si256(_mm256_cmpeq_epi64(a, u), borrow),
            )
        };
        let middle = if i < table.last_mid {
            upper_word(word(mid), u1, low)
        } else {
            _mm256_and_si256(_mm256_cmpeq_epi64(biased_zero, u1), low)
        };
        let upper = if i < table.last_high {
            upper_word(word(high), u2, middle)
        } else {
            _mm256_and_si256(_mm256_cmpeq_epi64(biased_zero, u2), middle)
        };
        sum = _mm256_sub_epi64(sum, upper);
    }
    let mut out = [0u64; 4];
    // SAFETY: out is writable for a full, unaligned 256-bit store.
    unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), sum) };
    out.iter().sum::<u64>() as u32 + table.scalar(end, coin)
}
