//! Seekable ChaCha keystream and projection backend detection.

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) mod avx2;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) mod avx512;
pub mod chacha;

/// Kernel execution backend for integer projection layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Backend {
    /// Portable tiled Rust implementation (always available).
    Portable,
    /// AArch64 NEON SIMD kernels (`vmlal_s32` / `vaddq_s64`).
    Neon,
    /// x86-64 AVX2 SIMD kernels.
    Avx2,
    /// x86-64 AVX-512 SIMD kernels.
    Avx512,
}

impl Backend {
    /// Return the fastest backend supported on the current compilation target
    /// and CPU.
    #[must_use]
    pub fn best_available() -> Self {
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        {
            Self::Neon
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        {
            if avx512::available() {
                return Self::Avx512;
            }
            if avx2::available() {
                return Self::Avx2;
            }
            Self::Portable
        }
        #[cfg(not(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64"))))]
        {
            Self::Portable
        }
    }

    /// Whether this backend is available at runtime on the current target.
    #[must_use]
    pub fn is_available(self) -> bool {
        match self {
            Self::Portable => true,
            Self::Neon => cfg!(all(feature = "simd", target_arch = "aarch64")),
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            Self::Avx2 => avx2::available(),
            #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
            Self::Avx2 => false,
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            Self::Avx512 => avx512::available(),
            #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
            Self::Avx512 => false,
        }
    }
}
