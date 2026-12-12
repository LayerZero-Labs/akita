use super::fixed::{sub, U192};

#[derive(Clone, Copy, Debug)]
pub(super) struct CdtView {
    words: [&'static [u64]; 3],
}

pub(super) struct CdtTable<const N: usize> {
    words: [[u64; N]; 3],
}

impl<const N: usize> CdtTable<N> {
    pub(super) const fn new(rows: [U192; N]) -> Self {
        let mut words = [[0; N]; 3];
        let mut i = 0;
        while i < N {
            let [lo, mid, hi] = rows[i];
            words[0][i] = lo;
            words[1][i] = mid;
            words[2][i] = hi;
            i += 1;
        }
        Self { words }
    }

    pub(super) const fn view(&'static self) -> CdtView {
        CdtView {
            words: [&self.words[0], &self.words[1], &self.words[2]],
        }
    }
}

impl CdtView {
    #[inline]
    pub(super) fn scalar(self, start: usize, coin: U192) -> u32 {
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

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
const BATCH: usize = 4;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
const BATCH: usize = 8;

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

    pub(super) fn sample_many(self, table: CdtView, coins: &[[u8; 36]], out: &mut [u32]) {
        assert_eq!(coins.len(), out.len());
        let uniform = |coin: &[u8; 36]| {
            let words = coin[4..28].as_chunks::<8>().0;
            core::array::from_fn(|i| u64::from_le_bytes(words[i]))
        };
        #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
        let (coins, out) = if !matches!(self, Self::Scalar) {
            let (blocks, tail) = coins.as_chunks::<BATCH>();
            let (dst, rest) = out.as_chunks_mut::<BATCH>();
            for (block, result) in blocks.iter().zip(dst) {
                // SAFETY: detect checked the architecture's target feature.
                *result = unsafe { scan_batch(table, block.each_ref().map(uniform)) };
            }
            (tail, rest)
        } else {
            (coins, out)
        };
        for (coin, result) in coins.iter().zip(out) {
            *result = table.scalar(0, uniform(coin));
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn scan_batch(table: CdtView, coins: [U192; 4]) -> [u32; 4] {
    use core::arch::aarch64::*;

    // Each vector compares one coin to two consecutive thresholds.
    let u = coins.map(|words| words.map(|word| vdupq_n_u64(word)));
    let [lo, mid, high] = table.words;
    let end = lo.len() / 2 * 2;
    let mut sums = [vdupq_n_u64(0); 4];
    for i in (0..end).step_by(2) {
        // SAFETY: the three equal-length word planes have at least two entries at i.
        let a = unsafe { [lo, mid, high].map(|w| vld1q_u64(w[i..].as_ptr())) };
        for j in 0..4 {
            let [x, y, z] = u[j];
            let low = vcgtq_u64(a[0], x);
            let middle = vorrq_u64(vcgtq_u64(a[1], y), vandq_u64(vceqq_u64(a[1], y), low));
            let upper = vorrq_u64(vcgtq_u64(a[2], z), vandq_u64(vceqq_u64(a[2], z), middle));
            sums[j] = vsubq_u64(sums[j], upper);
        }
    }
    core::array::from_fn(|i| vaddvq_u64(sums[i]) as u32 + table.scalar(end, coins[i]))
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn scan_batch(table: CdtView, coins: [U192; 8]) -> [u32; 8] {
    use core::arch::x86_64::*;

    // Two independent vectors of four coins share each threshold. Flip
    // the sign bit on both sides for AVX2's signed 64-bit comparisons.
    let bias = _mm256_set1_epi64x(i64::MIN);
    let u = [0, 4].map(|base| {
        [0, 1, 2].map(|i| {
            let words = _mm256_setr_epi64x(
                coins[base][i] as i64,
                coins[base + 1][i] as i64,
                coins[base + 2][i] as i64,
                coins[base + 3][i] as i64,
            );
            _mm256_xor_si256(words, bias)
        })
    });
    let mut sums = [_mm256_setzero_si256(); 2];
    for i in 0..table.words[0].len() {
        let [lo, mid, high] = table
            .words
            .map(|w| _mm256_set1_epi64x(w[i] as i64 ^ i64::MIN));
        let upper = |a, b, borrow| {
            _mm256_or_si256(
                _mm256_cmpgt_epi64(a, b),
                _mm256_and_si256(_mm256_cmpeq_epi64(a, b), borrow),
            )
        };
        for j in 0..2 {
            let [x, y, z] = u[j];
            let low = _mm256_cmpgt_epi64(lo, x);
            let middle = upper(mid, y, low);
            sums[j] = _mm256_sub_epi64(sums[j], upper(high, z, middle));
        }
    }
    let mut out = [0u64; 8];
    for (dst, sum) in out.as_chunks_mut::<4>().0.iter_mut().zip(sums) {
        // SAFETY: each chunk holds one unaligned 256-bit store.
        unsafe { _mm256_storeu_si256(dst.as_mut_ptr().cast(), sum) };
    }
    out.map(|x| x as u32)
}
