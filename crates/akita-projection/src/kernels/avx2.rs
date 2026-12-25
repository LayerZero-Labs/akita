//! x86-64 AVX2 feature detection.

/// Whether AVX2 is available on the current CPU.
#[inline]
pub(crate) fn available() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
}
