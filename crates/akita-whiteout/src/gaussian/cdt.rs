use super::fixed::{sub, U192};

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
    pub(super) fn sample(self, table: &[U192], coin: U192) -> u32 {
        match self {
            Self::Scalar => scalar(table, coin),
            #[cfg(all(feature = "simd", target_arch = "aarch64"))]
            // SAFETY: detect checks for the NEON target feature.
            Self::Neon => unsafe { neon(table, coin) },
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            // SAFETY: detect checks for the AVX2 target feature.
            Self::Avx2 => unsafe { avx2(table, coin) },
        }
    }
}

#[inline]
fn scalar(table: &[U192], coin: U192) -> u32 {
    table.iter().map(|&entry| sub(coin, entry).1 as u32).sum()
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn neon(table: &[U192], coin: U192) -> u32 {
    use core::arch::aarch64::*;

    let [u0, u1, u2] = coin.map(|word| vdupq_n_u64(word));
    let mut sum = vdupq_n_u64(0);
    let (pairs, tail) = table.as_chunks::<2>();
    for pair in pairs {
        // SAFETY: each pair is six consecutive u64 values.
        let uint64x2x3_t(a0, a1, a2) = unsafe { vld3q_u64(pair.as_ptr().cast()) };
        let low = vcgtq_u64(a0, u0);
        let mid = vorrq_u64(vcgtq_u64(a1, u1), vandq_u64(vceqq_u64(a1, u1), low));
        let high = vorrq_u64(vcgtq_u64(a2, u2), vandq_u64(vceqq_u64(a2, u2), mid));
        sum = vsubq_u64(sum, high);
    }
    vaddvq_u64(sum) as u32 + scalar(tail, coin)
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn avx2(table: &[U192], coin: U192) -> u32 {
    use core::arch::x86_64::*;

    // Bias the unsigned operands to use AVX2's signed comparisons.
    let bias = 1u64 << 63;
    let [u0, u1, u2] = coin.map(|u| _mm256_set1_epi64x((u ^ bias) as i64));
    let mut sum = _mm256_setzero_si256();
    let (quads, tail) = table.as_chunks::<4>();
    for rows in quads {
        let word = |i| {
            let [a, b, c, d] = rows.map(|row| (row[i] ^ bias) as i64);
            _mm256_setr_epi64x(a, b, c, d)
        };
        let [a0, a1, a2] = [word(0), word(1), word(2)];
        let low = _mm256_cmpgt_epi64(a0, u0);
        let mid = _mm256_or_si256(
            _mm256_cmpgt_epi64(a1, u1),
            _mm256_and_si256(_mm256_cmpeq_epi64(a1, u1), low),
        );
        let high = _mm256_or_si256(
            _mm256_cmpgt_epi64(a2, u2),
            _mm256_and_si256(_mm256_cmpeq_epi64(a2, u2), mid),
        );
        sum = _mm256_sub_epi64(sum, high);
    }
    let mut out = [0u64; 4];
    // SAFETY: out is writable for a full, unaligned 256-bit store.
    unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), sum) };
    out.iter().sum::<u64>() as u32 + scalar(tail, coin)
}
