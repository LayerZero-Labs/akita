//! x86-64 AVX-512 feature detection.

/// Whether AVX-512F + AVX-512DQ + AVX-512VL are available on the current CPU.
#[inline]
pub(crate) fn available() -> bool {
    std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512dq")
        && std::arch::is_x86_feature_detected!("avx512vl")
}
