//! Register-blocked `i32` accumulation for sparse `±1`/`±2` challenges.
//!
//! Multiplying a plane `x` by `X^p` in `Z[X]/(X^D + 1)` sends output
//! coefficient `k` to `x[k - p]` when `k >= p`, else `-x[k - p + D]`. Both
//! cases read `ext[D - p + k]` from the extended plane `ext = (-x, x, -x)`,
//! and a negated term reads `ext[2 * D - p + k]`.
//!
//! On `x86_64`, the extended plane is widened once to `i32` so each challenge
//! term accumulates with fused memory-operand vector adds (`vpaddd` on AVX2
//! and AVX-512F; `paddd` on SSE2) and `-i16::MIN` needs no correction. On
//! other targets (including AArch64 NEON), the extended plane stays in `i16`
//! so loads are half as wide and widen while adding (`saddw`/`saddw2`); when
//! `i16::MIN` can occur, the negated copies store `!x = -x - 1` and the
//! per-coefficient correction is added once per ring before updating the
//! accumulator.

use akita_challenges::SparseChallenge;

/// Upper bound on ring degree for stack-allocated extended planes (`3 * D`
/// entries).
const MAX_STACK_DEGREE: usize = 2048;

/// Precomputed `ext` base offsets for one sparse `±1`/`±2` challenge.
///
/// Every offset lies in `1..=2 * D`, so `ext[offset + k]` for `k in 0..D`
/// stays inside the `3 * D`-element extended plane without trailing padding.
pub(crate) struct WideShiftedChallenge {
    once_offsets: Vec<u16>,
    twice_offsets: Vec<u16>,
    /// Per-output-coefficient correction when an `i16` extended plane stores
    /// `!x` instead of `-x`. `None` when `digit_abs_bound <= i16::MAX`.
    #[cfg_attr(target_arch = "x86_64", allow(dead_code))]
    correction: Option<Vec<i32>>,
    degree: usize,
}

impl WideShiftedChallenge {
    /// Build offset lists for a degree-`D` challenge with coefficients in
    /// `{-2, -1, 0, 1, 2}`, or `None` if unsupported.
    pub(super) fn new<const D: usize>(
        challenge: &SparseChallenge,
        digit_abs_bound: u64,
    ) -> Option<Self> {
        if D < 8
            || !D.is_multiple_of(8)
            || D > MAX_STACK_DEGREE
            || 2 * D > usize::from(u16::MAX)
            || digit_abs_bound > u64::from(i16::MIN.unsigned_abs())
            || challenge.positions.len() != challenge.coeffs.len()
        {
            return None;
        }
        let negates_i16 = digit_abs_bound <= i16::MAX as u64;
        let mut once_offsets = Vec::new();
        let mut twice_offsets = Vec::new();
        let mut total_mass = 0u64;
        let mut correction = (!negates_i16).then(|| vec![0i32; D]);

        for (&position, &coeff) in challenge.positions.iter().zip(&challenge.coeffs) {
            let pos = position as usize;
            if pos >= D {
                return None;
            }
            let mag = coeff.unsigned_abs();
            match mag {
                0 => continue,
                1 => {
                    let offset = (D - pos + if coeff < 0 { D } else { 0 }) as u16;
                    once_offsets.push(offset);
                }
                2 => {
                    let offset = (D - pos + if coeff < 0 { D } else { 0 }) as u16;
                    twice_offsets.push(offset);
                }
                _ => return None,
            }
            total_mass = total_mass.checked_add(u64::from(mag))?;
            if let Some(corr) = correction.as_mut() {
                let add = i32::from(mag);
                if coeff > 0 {
                    for slot in &mut corr[..pos] {
                        *slot += add;
                    }
                } else {
                    for slot in &mut corr[pos..] {
                        *slot += add;
                    }
                }
            }
        }
        if digit_abs_bound
            .checked_mul(total_mass)
            .is_none_or(|bound| bound > i32::MAX as u64)
        {
            return None;
        }
        Some(Self {
            once_offsets,
            twice_offsets,
            correction,
            degree: D,
        })
    }

    pub(super) fn is_empty(&self) -> bool {
        self.once_offsets.is_empty() && self.twice_offsets.is_empty()
    }
}

/// Add `challenge * plane` to `acc` in `i32`.
///
/// The caller's `FoldAccumulatorRanges` certificate guarantees that every
/// partial sum and the resulting accumulator fit `i32`.
#[inline]
pub(super) fn wide_shifted_mul_acc<T: Copy + Into<i16> + Into<i32>, const D: usize>(
    plane: &[T; D],
    challenge: &WideShiftedChallenge,
    acc: &mut [i32; D],
) {
    debug_assert_eq!(challenge.degree, D);
    if challenge.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    x86::accumulate(plane, challenge, acc);
    #[cfg(not(target_arch = "x86_64"))]
    portable_i16::accumulate(plane, challenge, acc);
}

#[cfg(not(target_arch = "x86_64"))]
mod portable_i16 {
    use super::WideShiftedChallenge;

    #[inline(always)]
    fn fill_extended<T: Copy + Into<i16>, const COMPLEMENT: bool, const D: usize>(
        plane: &[T; D],
        ext: &mut [[i16; D]; 3],
    ) {
        let [low, mid, high] = ext;
        for (((l, m), h), &value) in low.iter_mut().zip(mid).zip(high).zip(plane) {
            let v: i16 = value.into();
            let alt = if COMPLEMENT { !v } else { v.wrapping_neg() };
            *l = alt;
            *m = v;
            *h = alt;
        }
    }

    #[inline(always)]
    fn accumulate_strip<const STRIP: usize>(
        ext: &[i16],
        once: &[u16],
        twice: &[u16],
        correction: Option<&[i32]>,
        strip_base: usize,
        acc: &mut [i32; STRIP],
    ) {
        let ext = &ext[strip_base..];
        let mut sum = [0i32; STRIP];
        if !twice.is_empty() {
            for &offset in twice {
                let start = usize::from(offset);
                let src: &[i16; STRIP] = ext[start..start + STRIP]
                    .try_into()
                    .expect("offset is within 3 * D extended plane");
                for (slot, &value) in sum.iter_mut().zip(src) {
                    *slot = slot.wrapping_add(i32::from(value));
                }
            }
            for slot in &mut sum {
                *slot = slot.wrapping_shl(1);
            }
        }
        for &offset in once {
            let start = usize::from(offset);
            let src: &[i16; STRIP] = ext[start..start + STRIP]
                .try_into()
                .expect("offset is within 3 * D extended plane");
            for (slot, &value) in sum.iter_mut().zip(src) {
                *slot = slot.wrapping_add(i32::from(value));
            }
        }
        if let Some(corr) = correction {
            let corr: &[i32; STRIP] = corr[strip_base..strip_base + STRIP]
                .try_into()
                .expect("correction has length D");
            for (slot, &c) in sum.iter_mut().zip(corr) {
                *slot = slot.wrapping_add(c);
            }
        }
        for (dst, value) in acc.iter_mut().zip(sum) {
            *dst = dst.wrapping_add(value);
        }
    }

    fn accumulate_strips<const D: usize>(
        ext: &[i16],
        once: &[u16],
        twice: &[u16],
        correction: Option<&[i32]>,
        acc: &mut [i32; D],
    ) {
        let mut base = 0;
        while base + 64 <= D {
            let slice: &mut [i32; 64] = (&mut acc[base..base + 64])
                .try_into()
                .expect("64-element strip");
            accumulate_strip::<64>(ext, once, twice, correction, base, slice);
            base += 64;
        }
        while base + 32 <= D {
            let slice: &mut [i32; 32] = (&mut acc[base..base + 32])
                .try_into()
                .expect("32-element strip");
            accumulate_strip::<32>(ext, once, twice, correction, base, slice);
            base += 32;
        }
        while base + 16 <= D {
            let slice: &mut [i32; 16] = (&mut acc[base..base + 16])
                .try_into()
                .expect("16-element strip");
            accumulate_strip::<16>(ext, once, twice, correction, base, slice);
            base += 16;
        }
        while base + 8 <= D {
            let slice: &mut [i32; 8] = (&mut acc[base..base + 8])
                .try_into()
                .expect("8-element strip");
            accumulate_strip::<8>(ext, once, twice, correction, base, slice);
            base += 8;
        }
    }

    #[inline(always)]
    pub(super) fn accumulate<T: Copy + Into<i16>, const D: usize>(
        plane: &[T; D],
        challenge: &WideShiftedChallenge,
        acc: &mut [i32; D],
    ) {
        let mut ext = [[0i16; D]; 3];
        if challenge.correction.is_some() {
            fill_extended::<T, true, D>(plane, &mut ext);
        } else {
            fill_extended::<T, false, D>(plane, &mut ext);
        }
        accumulate_strips(
            ext.as_flattened(),
            &challenge.once_offsets,
            &challenge.twice_offsets,
            challenge.correction.as_deref(),
            acc,
        );
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::WideShiftedChallenge;

    #[inline(always)]
    fn fill_extended<T: Copy + Into<i32>, const D: usize>(plane: &[T; D], ext: &mut [[i32; D]; 3]) {
        let [low, mid, high] = ext;
        for (((l, m), h), &value) in low.iter_mut().zip(mid).zip(high).zip(plane) {
            let v: i32 = value.into();
            let neg = -v;
            *l = neg;
            *m = v;
            *h = neg;
        }
    }

    #[inline(always)]
    fn accumulate_strip<const STRIP: usize>(
        ext: &[i32],
        once: &[u16],
        twice: &[u16],
        strip_base: usize,
        acc: &mut [i32; STRIP],
    ) {
        let ext = &ext[strip_base..];
        let mut sum = [0i32; STRIP];
        if !twice.is_empty() {
            for &offset in twice {
                let start = usize::from(offset);
                let src: &[i32; STRIP] = ext[start..start + STRIP]
                    .try_into()
                    .expect("offset is within 3 * D extended plane");
                for (slot, &value) in sum.iter_mut().zip(src) {
                    *slot = slot.wrapping_add(value);
                }
            }
            for slot in &mut sum {
                *slot = slot.wrapping_shl(1);
            }
        }
        for &offset in once {
            let start = usize::from(offset);
            let src: &[i32; STRIP] = ext[start..start + STRIP]
                .try_into()
                .expect("offset is within 3 * D extended plane");
            for (slot, &value) in sum.iter_mut().zip(src) {
                *slot = slot.wrapping_add(value);
            }
        }
        for (dst, value) in acc.iter_mut().zip(sum) {
            *dst = dst.wrapping_add(value);
        }
    }

    /// Accumulate all strips of `acc` up to `MAX_STRIP` wide (`64` on AVX2 /
    /// AVX-512F where 8 `ymm` or 4 `zmm` accumulators fit in registers, `32`
    /// on baseline SSE2 where 8 `xmm` accumulators fit without spilling).
    #[inline(always)]
    fn accumulate_body<T: Copy + Into<i32>, const MAX_STRIP: usize, const D: usize>(
        plane: &[T; D],
        once: &[u16],
        twice: &[u16],
        acc: &mut [i32; D],
    ) {
        let mut ext = [[0i32; D]; 3];
        fill_extended(plane, &mut ext);
        let ext = ext.as_flattened();
        let mut base = 0;
        if MAX_STRIP >= 64 {
            while base + 64 <= D {
                let slice: &mut [i32; 64] = (&mut acc[base..base + 64])
                    .try_into()
                    .expect("64-element strip");
                accumulate_strip::<64>(ext, once, twice, base, slice);
                base += 64;
            }
        }
        if MAX_STRIP >= 32 {
            while base + 32 <= D {
                let slice: &mut [i32; 32] = (&mut acc[base..base + 32])
                    .try_into()
                    .expect("32-element strip");
                accumulate_strip::<32>(ext, once, twice, base, slice);
                base += 32;
            }
        }
        while base + 16 <= D {
            let slice: &mut [i32; 16] = (&mut acc[base..base + 16])
                .try_into()
                .expect("16-element strip");
            accumulate_strip::<16>(ext, once, twice, base, slice);
            base += 16;
        }
        while base + 8 <= D {
            let slice: &mut [i32; 8] = (&mut acc[base..base + 8])
                .try_into()
                .expect("8-element strip");
            accumulate_strip::<8>(ext, once, twice, base, slice);
            base += 8;
        }
    }

    #[cfg(not(target_feature = "avx2"))]
    #[target_feature(enable = "avx2")]
    unsafe fn accumulate_avx2<T: Copy + Into<i32>, const D: usize>(
        plane: &[T; D],
        once: &[u16],
        twice: &[u16],
        acc: &mut [i32; D],
    ) {
        accumulate_body::<T, 64, D>(plane, once, twice, acc);
    }

    #[cfg(not(target_feature = "avx2"))]
    #[target_feature(enable = "avx2,avx512f")]
    unsafe fn accumulate_avx512<T: Copy + Into<i32>, const D: usize>(
        plane: &[T; D],
        once: &[u16],
        twice: &[u16],
        acc: &mut [i32; D],
    ) {
        accumulate_body::<T, 64, D>(plane, once, twice, acc);
    }

    #[cfg(not(target_feature = "avx2"))]
    fn accumulate_sse2<T: Copy + Into<i32>, const D: usize>(
        plane: &[T; D],
        once: &[u16],
        twice: &[u16],
        acc: &mut [i32; D],
    ) {
        accumulate_body::<T, 32, D>(plane, once, twice, acc);
    }

    #[inline(always)]
    pub(super) fn accumulate<T: Copy + Into<i32>, const D: usize>(
        plane: &[T; D],
        challenge: &WideShiftedChallenge,
        acc: &mut [i32; D],
    ) {
        let once = &challenge.once_offsets;
        let twice = &challenge.twice_offsets;
        #[cfg(not(target_feature = "avx2"))]
        {
            if let Some(mode) = super::super::fold_x86::vector_mode() {
                // SAFETY: `fold_x86::vector_mode()` only returns `Some(mode)`
                // after detecting AVX2 (and AVX-512F/BW when `mode.wide()`).
                unsafe {
                    if mode.wide() {
                        accumulate_avx512(plane, once, twice, acc);
                    } else {
                        accumulate_avx2(plane, once, twice, acc);
                    }
                }
                return;
            }
            accumulate_sse2(plane, once, twice, acc);
        }
        #[cfg(target_feature = "avx2")]
        accumulate_body::<T, 64, D>(plane, once, twice, acc);
    }
}
