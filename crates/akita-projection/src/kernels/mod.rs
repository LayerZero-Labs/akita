//! Integer projection kernels and SIMD backend dispatch.
//!
//! The functions here run the row, fiber and tail loops once for every
//! backend. Each instruction set supplies only the inner multiply-accumulate
//! steps. Under [`crate::ProjectionPlan::z_abs_cap`] no partial sum overflows
//! `i64`, so every backend returns the same exact sums. SIMD lanes would wrap
//! on overflow, while the portable code uses plain arithmetic: a build with
//! overflow checks panics if a cap or certificate is wrong.
//!
//! The portable backend is always available. NEON, AVX2 and AVX-512 accelerate
//! the hot loops on supported CPUs when the `simd` feature is enabled. CPUs
//! with AVX-512 run the AVX2 selector and norm kernels.

#![deny(unsafe_op_in_unsafe_fn)]

use core::ops::Range;

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod avx2;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod avx512;
pub mod chacha;
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
mod neon;
pub(crate) mod portable;
#[cfg(test)]
mod tests;

use portable::Portable;

/// Kernel execution backend for integer projection layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Backend {
    /// Portable tiled Rust implementation (always available).
    Portable,
    /// AArch64 NEON SIMD kernels (`vmlal_s32` / `vaddq_s64`).
    Neon,
    /// x86-64 AVX2 SIMD kernels.
    Avx2,
    /// x86-64 AVX-512 SIMD kernels for the projection layers. The selector,
    /// norm and ChaCha kernels run their AVX2 code on these CPUs.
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

/// One instruction set's exact dot products of ternary `i8` coefficient rows
/// with `i32` or `i64` vectors.
pub(crate) trait Dot<T> {
    /// Elements consumed per SIMD step.
    const STEP: usize;

    /// Return `sums[r][f] = sum_p c[r][p] * x[f][p]` over the first
    /// `n - n % STEP` elements, where `n` is the common length of all slices.
    /// Panics if the lengths differ.
    ///
    /// # Safety
    ///
    /// The CPU must support the instructions of the implementing backend.
    unsafe fn dot<const R: usize, const F: usize>(c: [&[i8]; R], x: [&[T]; F]) -> [[i64; F]; R];
}

/// One instruction set's selector step: for each full four-column tile and
/// each row `j`, add `luts[j][rows[j][tile][c]]` to the four limbs of column
/// `c`. With `first`, each tile starts at zero.
#[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
pub(crate) trait SelectorRows {
    /// # Safety
    ///
    /// The CPU must support the instructions of the implementing backend.
    unsafe fn add_rows<const B: usize>(
        tiles: &mut [[[u64; 4]; 4]],
        rows: [&[[u8; 4]]; B],
        luts: &[SelectorLimbLut; B],
        first: bool,
    );
}

/// Common length of the slices passed to `Dot::dot`.
fn common_len<T, const R: usize, const F: usize>(c: &[&[i8]; R], x: &[&[T]; F]) -> usize {
    let n = x.first().map_or(0, |x| x.len());
    assert!(
        c.iter().all(|c| c.len() == n) && x.iter().all(|x| x.len() == n),
        "dot product inputs differ in length"
    );
    n
}

/// Compute `(sum_a z_a^2, max_a |z_a|)` over an `i32` slice.
#[inline]
pub(crate) fn l2_sq_and_max_abs_i32(backend: Backend, z: &[i32]) -> (u128, u32) {
    match backend {
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        // SAFETY: The guard checks NEON support.
        Backend::Neon if backend.is_available() => unsafe { neon::l2_sq_and_max_abs_i32(z) },
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        // SAFETY: The guard checks AVX2 support.
        Backend::Avx2 | Backend::Avx512 if avx2::available() => unsafe {
            avx2::l2_sq_and_max_abs_i32(z)
        },
        _ => portable::l2_sq_and_max_abs_i32(z),
    }
}

/// Evaluate layer 0 on fibers `fibers` of `z`, zero-padding a partial last
/// fiber: `out[row * stride + j] = sum_p coeffs[row * radix + p] * z[(fibers.start + j) * radix + p]`.
pub(crate) fn first_layer_i32(
    backend: Backend,
    coeffs: &[i8],
    radix: usize,
    z: &[i32],
    fibers: Range<usize>,
    out: &mut [i64],
    stride: usize,
) {
    // SAFETY: Each arm runs a backend only after checking that the CPU has it.
    unsafe {
        match backend {
            #[cfg(all(feature = "simd", target_arch = "aarch64"))]
            Backend::Neon if backend.is_available() => {
                first_layer::<neon::Neon, 4, 4>(coeffs, radix, z, fibers, out, stride);
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            Backend::Avx512 if avx512::available() => {
                first_layer::<avx512::Avx512, 2, 1>(coeffs, radix, z, fibers, out, stride);
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            Backend::Avx2 | Backend::Avx512 if avx2::available() => {
                first_layer::<avx2::Avx2, 2, 1>(coeffs, radix, z, fibers, out, stride);
            }
            _ => first_layer::<Portable, 2, 1>(coeffs, radix, z, fibers, out, stride),
        }
    }
}

/// Evaluate one group of a dense `i64 -> i64` ternary layer:
/// `out[o * next + rem] = sum_{i, a} coeffs[o * k + i * radix + a] * input[i * remaining + rem * radix + a]`,
/// where `k = c_in * radix` and `next = remaining / radix`.
pub(crate) fn dense_layer_i64_group(
    backend: Backend,
    c_in: usize,
    radix: usize,
    remaining: usize,
    coeffs: &[i8],
    input: &[i64],
    out: &mut [i64],
) {
    // SAFETY: Each arm runs a backend only after checking that the CPU has it.
    unsafe {
        match backend {
            #[cfg(all(feature = "simd", target_arch = "aarch64"))]
            Backend::Neon if backend.is_available() => {
                dense_layer::<neon::Neon, 2, 4>(c_in, radix, remaining, coeffs, input, out);
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            Backend::Avx512 if avx512::available() => {
                dense_layer::<avx512::Avx512, 1, 1>(c_in, radix, remaining, coeffs, input, out);
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            Backend::Avx2 | Backend::Avx512 if avx2::available() => {
                dense_layer::<avx2::Avx2, 1, 1>(c_in, radix, remaining, coeffs, input, out);
            }
            _ => dense_layer::<Portable, 2, 1>(c_in, radix, remaining, coeffs, input, out),
        }
    }
}

pub(crate) type SelectorLimbLut = [[u32; 4]; 256];

/// Accumulate one selector row per LUT, reading columns `start..start + acc.len()`
/// of rows `stride` bytes apart. With `first`, start each sum at zero. The
/// caller bounds the total number of rows across all calls so the four limb
/// sums fit in `u64`. `bytes` needs no data past the last row's columns.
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
        // SAFETY: The guard checks NEON support.
        Backend::Neon if backend.is_available() => unsafe {
            accum_selectors::<neon::Neon, 8>(acc, bytes, stride, start, luts, first);
        },
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        // SAFETY: The guard checks AVX2 support.
        Backend::Avx2 | Backend::Avx512 if avx2::available() => unsafe {
            accum_selectors::<avx2::Avx2, 4>(acc, bytes, stride, start, luts, first);
        },
        _ => portable::accum_selector_limb_rows(acc, bytes, stride, start, luts, first),
    }
}

/// Run layer 0 over `fibers`, four fibers at a time in tiles of `R4` rows,
/// then one fiber at a time in tiles of `R1` rows.
///
/// # Safety
///
/// The CPU must support the instructions `K` uses.
unsafe fn first_layer<K: Dot<i32>, const R4: usize, const R1: usize>(
    coeffs: &[i8],
    radix: usize,
    z: &[i32],
    fibers: Range<usize>,
    out: &mut [i64],
    stride: usize,
) {
    let mut fiber = fibers.start;
    while fiber + 4 <= fibers.end && (fiber + 4) * radix <= z.len() {
        let tile = core::array::from_fn(|i| &z[(fiber + i) * radix..][..radix]);
        let out = &mut out[fiber - fibers.start..];
        // SAFETY: The caller checked the CPU.
        unsafe { eval_rows::<K, i32, R4, 4>(coeffs, tile, out, stride) };
        fiber += 4;
    }
    for fiber in fiber..fibers.end {
        let begin = fiber * radix;
        let mut padded;
        let input = match z.get(begin..begin + radix) {
            Some(input) => input,
            None => {
                padded = z.get(begin..).unwrap_or_default().to_vec();
                padded.resize(radix, 0);
                &padded
            }
        };
        let out = &mut out[fiber - fibers.start..];
        // SAFETY: The caller checked the CPU.
        unsafe { eval_rows::<K, i32, R1, 1>(coeffs, [input], out, stride) };
    }
}

/// Run one dense group: pack four fibers of `c_in * radix` inputs at a time
/// for tiles of `R4` rows, then one fiber at a time for tiles of `R1` rows.
///
/// # Safety
///
/// The CPU must support the instructions `K` uses.
unsafe fn dense_layer<K: Dot<i64>, const R4: usize, const R1: usize>(
    c_in: usize,
    radix: usize,
    remaining: usize,
    coeffs: &[i8],
    input: &[i64],
    out: &mut [i64],
) {
    assert!(akita_error::checked::product([c_in, radix, 4]).is_some_and(|k4| k4 > 0));
    let k = c_in * radix;
    let next = remaining / radix;
    let c_out = coeffs.len() / k;
    assert_eq!(coeffs.len(), c_out * k);
    assert_eq!(input.len(), c_in * remaining);
    assert_eq!(out.len(), c_out * next);
    let mut x_tile = vec![0i64; 4 * k];
    let mut rem = 0;
    while rem < next {
        let count = if rem + 4 <= next { 4 } else { 1 };
        for i in 0..c_in {
            for r in 0..count {
                x_tile[r * k + i * radix..][..radix]
                    .copy_from_slice(&input[i * remaining + (rem + r) * radix..][..radix]);
            }
        }
        let out = &mut out[rem..];
        // SAFETY: The caller checked the CPU.
        unsafe {
            if count == 4 {
                let tile = core::array::from_fn(|r| &x_tile[r * k..][..k]);
                eval_rows::<K, i64, R4, 4>(coeffs, tile, out, next);
            } else {
                eval_rows::<K, i64, R1, 1>(coeffs, [&x_tile[..k]], out, next);
            }
        }
        rem += count;
    }
}

/// Write `out[row * stride + f] = sum_p coeffs[row * n + p] * fibers[f][p]` for
/// every row, where `n` is the common fiber length. `K` evaluates `R` rows at
/// a time and then single rows. The portable kernel adds each dot product's
/// last `n % K::STEP` terms.
///
/// # Safety
///
/// The CPU must support the instructions `K` uses.
unsafe fn eval_rows<K: Dot<T>, T: Copy + Into<i64>, const R: usize, const F: usize>(
    coeffs: &[i8],
    fibers: [&[T]; F],
    out: &mut [i64],
    stride: usize,
) {
    let n = fibers[0].len();
    assert!(n > 0 && coeffs.len().is_multiple_of(n));
    let body = n - n % K::STEP;
    let mut blocks = coeffs.chunks_exact(R * n);
    let mut row = 0;
    for block in blocks.by_ref() {
        // SAFETY: The caller checked the CPU.
        unsafe { eval_tile::<K, T, R, F>(block, fibers, body, &mut out[row * stride..], stride) };
        row += R;
    }
    for single in blocks.remainder().chunks_exact(n) {
        // SAFETY: The caller checked the CPU.
        unsafe { eval_tile::<K, T, 1, F>(single, fibers, body, &mut out[row * stride..], stride) };
        row += 1;
    }
}

/// Evaluate `R` consecutive coefficient rows against `F` fibers.
///
/// # Safety
///
/// The CPU must support the instructions `K` uses.
unsafe fn eval_tile<K: Dot<T>, T: Copy + Into<i64>, const R: usize, const F: usize>(
    rows: &[i8],
    fibers: [&[T]; F],
    body: usize,
    out: &mut [i64],
    stride: usize,
) {
    let n = fibers[0].len();
    let c: [&[i8]; R] = core::array::from_fn(|r| &rows[r * n..][..n]);
    // SAFETY: The caller checked the CPU.
    let mut sums = unsafe { K::dot(c.map(|c| &c[..body]), fibers.map(|x| &x[..body])) };
    if body < n {
        // SAFETY: The portable kernel uses no special instructions.
        let tail =
            unsafe { <Portable as Dot<T>>::dot(c.map(|c| &c[body..]), fibers.map(|x| &x[body..])) };
        for (sum, tail) in sums.as_flattened_mut().iter_mut().zip(tail.as_flattened()) {
            *sum += tail;
        }
    }
    for (r, sums) in sums.iter().enumerate() {
        out[r * stride..][..F].copy_from_slice(sums);
    }
}

/// Add rows in batches of `B` and then of four with `K`, using whole
/// four-column tiles. The portable kernel adds the remaining rows and columns.
///
/// # Safety
///
/// The CPU must support the instructions `K` uses.
#[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
unsafe fn accum_selectors<K: SelectorRows, const B: usize>(
    acc: &mut [[u64; 4]],
    bytes: &[u8],
    stride: usize,
    start: usize,
    luts: &[SelectorLimbLut],
    first: bool,
) {
    let (tiles, column_tail) = acc.as_chunks_mut::<4>();
    let full = 4 * tiles.len();
    let tile_rows = |row: usize| &bytes[row * stride + start..][..full];
    let (batches, rest) = luts.as_chunks::<B>();
    let (quads, row_tail) = rest.as_chunks::<4>();
    let mut row = 0;
    for batch in batches {
        let rows = core::array::from_fn(|j| tile_rows(row + j).as_chunks().0);
        // SAFETY: The caller checked the CPU.
        unsafe { K::add_rows(tiles, rows, batch, first && row == 0) };
        row += B;
    }
    for quad in quads {
        let rows = core::array::from_fn(|j| tile_rows(row + j).as_chunks().0);
        // SAFETY: The caller checked the CPU.
        unsafe { K::add_rows(tiles, rows, quad, first && row == 0) };
        row += 4;
    }
    let tail_first = first && row == 0;
    let row_start = start + row * stride;
    portable::accum_selector_limb_rows(
        tiles.as_flattened_mut(),
        bytes,
        stride,
        row_start,
        row_tail,
        tail_first,
    );
    portable::accum_selector_limb_rows(column_tail, bytes, stride, start + full, luts, first);
}
