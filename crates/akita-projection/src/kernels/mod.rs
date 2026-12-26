//! Integer projection kernels and SIMD backend dispatch.
//!
//! All kernels compute exact `i64` results with zero overflow whenever inputs
//! satisfy [`crate::ProjectionPlan::z_abs_cap`]. The portable backend is always
//! available. NEON, AVX2, and AVX-512 accelerate the hot loops on supported
//! CPUs when the `simd` feature is enabled.

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) mod avx2;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod avx512;
pub mod chacha;
pub(crate) mod lanes;
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
mod neon;
pub(crate) mod portable;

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
        [Self::Avx512, Self::Avx2, Self::Neon]
            .into_iter()
            .find(|backend| backend.is_available())
            .unwrap_or(Self::Portable)
    }

    /// Whether this backend is available at runtime on the current target.
    #[must_use]
    pub fn is_available(self) -> bool {
        match self {
            Self::Portable => true,
            #[cfg(all(feature = "simd", target_arch = "aarch64"))]
            Self::Neon => std::arch::is_aarch64_feature_detected!("neon"),
            #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
            Self::Neon => false,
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

/// Compute `(sum_a z_a^2, max_a |z_a|)` over an `i32` slice.
#[inline]
pub(crate) fn l2_sq_and_max_abs_i32(backend: Backend, z: &[i32]) -> (u128, u32) {
    match backend {
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        Backend::Neon if backend.is_available() => neon::l2_sq_and_max_abs_i32(z),
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        Backend::Avx512 if avx512::available() => {
            // SAFETY: The guard checks the target features. Each load fits in z.
            unsafe { avx512::l2_sq_and_max_abs_i32(z) }
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        Backend::Avx2 if avx2::available() => {
            // SAFETY: The guard checks the target features. Each load fits in z.
            unsafe { avx2::l2_sq_and_max_abs_i32(z) }
        }
        _ => portable::l2_sq_and_max_abs_i32(z),
    }
}

/// Evaluate layer 0 on 4 fibers of `radix` `i32` values into a local buffer
/// laid out `[row][col_stride]` at columns `col_off..col_off + 4`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn first_layer_i32_tile4(
    backend: Backend,
    coeffs_i8: &[i8],
    rows: usize,
    radix: usize,
    fibers: [&[i32]; 4],
    out: &mut [i64],
    out_stride: usize,
    col_off: usize,
) {
    assert_eq!(
        akita_error::checked::product([rows, radix]),
        Some(coeffs_i8.len())
    );
    assert!(fibers.iter().all(|fiber| fiber.len() == radix));
    match backend {
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        Backend::Neon if backend.is_available() => {
            neon::first_layer_i32_tile4(coeffs_i8, rows, radix, fibers, out, out_stride, col_off);
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        Backend::Avx512 if avx512::available() => {
            // SAFETY: The guard checks the target features and
            // all four fibers cover each coefficient row.
            unsafe {
                avx512::first_layer_i32_tile4(
                    coeffs_i8, rows, radix, fibers, out, out_stride, col_off,
                );
            }
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        Backend::Avx2 if avx2::available() => {
            // SAFETY: The guard checks the target features and
            // all four fibers cover each coefficient row.
            unsafe {
                avx2::first_layer_i32_tile4(
                    coeffs_i8, rows, radix, fibers, out, out_stride, col_off,
                );
            }
        }
        _ => {
            portable::first_layer_i32_tile4(
                coeffs_i8, rows, radix, fibers, out, out_stride, col_off,
            );
        }
    }
}

/// Evaluate layer 0 on 1 fiber of `radix` `i32` values into a local buffer
/// laid out `[row][col_stride]` at column `col_off`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn first_layer_i32_single(
    backend: Backend,
    coeffs_i8: &[i8],
    rows: usize,
    radix: usize,
    fiber: &[i32],
    out: &mut [i64],
    out_stride: usize,
    col_off: usize,
) {
    assert_eq!(
        akita_error::checked::product([rows, radix]),
        Some(coeffs_i8.len())
    );
    assert_eq!(fiber.len(), radix);
    match backend {
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        Backend::Neon if backend.is_available() => {
            neon::first_layer_i32_single(coeffs_i8, rows, radix, fiber, out, out_stride, col_off);
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        Backend::Avx512 if avx512::available() => {
            // SAFETY: The guard checks the target features and
            // the fiber covers each coefficient row.
            unsafe {
                avx512::first_layer_i32_single(
                    coeffs_i8, rows, radix, fiber, out, out_stride, col_off,
                );
            }
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        Backend::Avx2 if avx2::available() => {
            // SAFETY: The guard checks the target features and
            // the fiber covers each coefficient row.
            unsafe {
                avx2::first_layer_i32_single(
                    coeffs_i8, rows, radix, fiber, out, out_stride, col_off,
                );
            }
        }
        _ => {
            portable::first_layer_i32_single(
                coeffs_i8, rows, radix, fiber, out, out_stride, col_off,
            );
        }
    }
}

/// Evaluate one group of a dense `i64 -> i64` ternary layer:
/// `out_group[o * next + rem] = sum_{i, a} coeffs_group[o * k + i * radix + a] * input_group[i * remaining + rem * radix + a]`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn dense_layer_i64_group(
    backend: Backend,
    c_in: usize,
    c_out: usize,
    radix: usize,
    remaining: usize,
    coeffs_group: &[i8],
    input_group: &[i64],
    out_group: &mut [i64],
) {
    // Only the prover calls these dense kernels. They read coefficients
    // through raw pointers and pack up to four input fibers into one tile.
    assert_eq!(
        akita_error::checked::product([c_in, radix, c_out]),
        Some(coeffs_group.len())
    );
    assert!(akita_error::checked::product([c_in, radix, 4]).is_some());
    match backend {
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        Backend::Neon if backend.is_available() => {
            neon::dense_layer_i64_group(
                c_in,
                c_out,
                radix,
                remaining,
                coeffs_group,
                input_group,
                out_group,
            );
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        Backend::Avx512 if avx512::available() => {
            // SAFETY: The guard checks the target features and
            // each coefficient row covers the packed tile width.
            unsafe {
                avx512::dense_layer_i64_group(
                    c_in,
                    c_out,
                    radix,
                    remaining,
                    coeffs_group,
                    input_group,
                    out_group,
                );
            }
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        Backend::Avx2 if avx2::available() => {
            // SAFETY: The guard checks the target features and
            // each coefficient row covers the packed tile width.
            unsafe {
                avx2::dense_layer_i64_group(
                    c_in,
                    c_out,
                    radix,
                    remaining,
                    coeffs_group,
                    input_group,
                    out_group,
                );
            }
        }
        _ => {
            portable::dense_layer_i64_group(
                c_in,
                c_out,
                radix,
                remaining,
                coeffs_group,
                input_group,
                out_group,
            );
        }
    }
}

pub(crate) type SelectorLimbLut = [[u32; 4]; 256];

/// Accumulate one selector row per LUT, reading columns `start..start + acc.len()`.
/// With `first`, start each sum at zero. The caller bounds the total number
/// of rows across all calls so the four limb sums fit in `u64`.
pub(crate) fn accum_selector_limb_rows(
    backend: Backend,
    acc: &mut [[u64; 4]],
    bytes: &[u8],
    stride: usize,
    start: usize,
    luts: &[SelectorLimbLut],
    first: bool,
) {
    match backend {
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        Backend::Neon if backend.is_available() => {
            neon::accum_selector_limb_rows(acc, bytes, stride, start, luts, first)
        }
        // Both x86 backends use the AVX2 selector kernel.
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        Backend::Avx2 | Backend::Avx512 if avx2::available() => {
            // SAFETY: AVX2 support was checked above.
            unsafe {
                avx2::accum_selector_limb_rows(acc, bytes, stride, start, luts, first);
            }
        }
        _ => portable::accum_selector_limb_rows(acc, bytes, stride, start, luts, first),
    }
}
