//! Register-blocked `i32` accumulation for sparse `±1`/`±2` challenges.
//!
//! Multiplying a plane `x` by `X^p` in `Z[X]/(X^D + 1)` sends output
//! coefficient `k` to `x[k - p]` when `k >= p`, else `-x[k - p + D]`. Both
//! cases read `ext[D - p + k]` from the extended plane `ext = (-x, x, -x)`,
//! and a negated term reads `ext[2 * D - p + k]`.
//!
//! On `x86_64`, the extended plane is widened once to `i32` so each challenge
//! term accumulates with fused memory-operand vector adds (`vpaddd` on AVX2
//! and AVX-512F) and `-i16::MIN` needs no correction. On other targets
//! (including AArch64 NEON), the extended plane stays in `i16` so loads are
//! half as wide and widen while adding (`saddw`/`saddw2`); when `i16::MIN`
//! can occur, the negated copies store `!x = -x - 1` and the per-coefficient
//! correction is added once per ring before updating the accumulator.

use super::shifted_accum::extended_offset;
use akita_challenges::SparseChallenge;

/// Upper bound on ring degree for stack-allocated extended planes (`3 * D`
/// entries).
const MAX_STACK_DEGREE: usize = 2048;

// Offsets reach `2 * D` and are stored as `u16`.
const _: () = assert!(2 * MAX_STACK_DEGREE <= u16::MAX as usize);

/// Precomputed `ext` base offsets for one sparse `±1`/`±2` challenge.
///
/// Every offset lies in `1..=2 * D`, so `ext[offset + k]` for `k in 0..D`
/// stays inside the `3 * D`-element extended plane without trailing padding.
pub(crate) struct WideShiftedChallenge {
    once_offsets: Vec<u16>,
    twice_offsets: Vec<u16>,
    /// Per-output-coefficient correction for an `i16` extended plane whose
    /// negated copies store `!x` instead of `-x`. `None` when
    /// `digit_abs_bound <= i16::MAX`, where they store `-x`.
    #[cfg(not(target_arch = "x86_64"))]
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
            || digit_abs_bound > u64::from(i16::MIN.unsigned_abs())
            || challenge.positions.len() != challenge.coeffs.len()
        {
            return None;
        }
        let mut once_offsets = Vec::new();
        let mut twice_offsets = Vec::new();
        let mut total_mass = 0u64;

        for (&position, &coeff) in challenge.positions.iter().zip(&challenge.coeffs) {
            let pos = position as usize;
            if pos >= D {
                return None;
            }
            let mag = coeff.unsigned_abs();
            let offsets = match mag {
                0 => continue,
                1 => &mut once_offsets,
                2 => &mut twice_offsets,
                _ => return None,
            };
            offsets.push(extended_offset::<D>(pos, coeff < 0) as u16);
            total_mass = total_mass.checked_add(u64::from(mag))?;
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
            #[cfg(not(target_arch = "x86_64"))]
            correction: (digit_abs_bound > i16::MAX as u64)
                .then(|| complement_correction::<D>(challenge)),
            degree: D,
        })
    }

    pub(super) fn is_empty(&self) -> bool {
        self.once_offsets.is_empty() && self.twice_offsets.is_empty()
    }
}

/// `corr[k]`: the sum of `|c_j|` over the terms whose read for output
/// coefficient `k` lands on a negated copy, which reads `-x - 1` when it
/// stores `!x`. Those are the low copy for `k < p` under `+X^p` and the high
/// copy for `k >= p` under `-X^p`, so `0 <= corr[k] <= ‖c‖₁`.
#[cfg(not(target_arch = "x86_64"))]
fn complement_correction<const D: usize>(challenge: &SparseChallenge) -> Vec<i32> {
    let mut correction = vec![0i32; D];
    for (&position, &coeff) in challenge.positions.iter().zip(&challenge.coeffs) {
        let pos = position as usize;
        let negated_reads = if coeff > 0 {
            &mut correction[..pos]
        } else {
            &mut correction[pos..]
        };
        for slot in negated_reads {
            *slot += i32::from(coeff.unsigned_abs());
        }
    }
    correction
}

/// Add `challenge * plane` to `acc` in `i32`, with wrapping adds.
///
/// [`WideShiftedChallenge::new`] bounds every strip sum: its check
/// `digit_abs_bound · ‖c‖₁ <= i32::MAX` covers every partial sum of the
/// terms and the correction, for planes whose digits `digit_abs_bound`
/// bounds. The prover admission bounds the accumulator cells: it refuses a
/// schedule whose worst-case fold response can leave `i32`
/// (`akita_params::FoldSchedule::validate_fold_response_capacity`).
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

/// Accumulate one `STRIP`-wide output strip from the extended plane `ext`:
/// sum the `±2` terms, double, add the `±1` terms and the correction, then
/// update `acc` once.
#[inline(always)]
fn accumulate_strip<E: Copy + Into<i32>, const STRIP: usize>(
    ext: &[E],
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
            let src: &[E; STRIP] = ext[start..start + STRIP]
                .try_into()
                .expect("offset is within 3 * D extended plane");
            for (slot, &value) in sum.iter_mut().zip(src) {
                *slot = slot.wrapping_add(value.into());
            }
        }
        for slot in &mut sum {
            *slot = slot.wrapping_shl(1);
        }
    }
    for &offset in once {
        let start = usize::from(offset);
        let src: &[E; STRIP] = ext[start..start + STRIP]
            .try_into()
            .expect("offset is within 3 * D extended plane");
        for (slot, &value) in sum.iter_mut().zip(src) {
            *slot = slot.wrapping_add(value.into());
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

/// Accumulate every strip of `acc`, widest first: 64 coefficients fill 8
/// `ymm` or 4 `zmm` sums on x86-64 and 16 `q` registers on NEON.
///
/// The x86-64 entries compile it for their target features, so it must
/// inline into them. Elsewhere the inliner may keep one copy per degree for
/// the `i8` and `i16` planes.
#[cfg_attr(target_arch = "x86_64", inline(always))]
fn accumulate_strips<E: Copy + Into<i32>, const D: usize>(
    ext: &[E],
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
        accumulate_strip::<E, 64>(ext, once, twice, correction, base, slice);
        base += 64;
    }
    while base + 32 <= D {
        let slice: &mut [i32; 32] = (&mut acc[base..base + 32])
            .try_into()
            .expect("32-element strip");
        accumulate_strip::<E, 32>(ext, once, twice, correction, base, slice);
        base += 32;
    }
    while base + 16 <= D {
        let slice: &mut [i32; 16] = (&mut acc[base..base + 16])
            .try_into()
            .expect("16-element strip");
        accumulate_strip::<E, 16>(ext, once, twice, correction, base, slice);
        base += 16;
    }
    while base + 8 <= D {
        let slice: &mut [i32; 8] = (&mut acc[base..base + 8])
            .try_into()
            .expect("8-element strip");
        accumulate_strip::<E, 8>(ext, once, twice, correction, base, slice);
        base += 8;
    }
}

#[cfg(not(target_arch = "x86_64"))]
mod portable_i16 {
    use super::{accumulate_strips, WideShiftedChallenge};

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
    use super::{accumulate_strips, WideShiftedChallenge};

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
    fn accumulate_body<T: Copy + Into<i32>, const D: usize>(
        plane: &[T; D],
        once: &[u16],
        twice: &[u16],
        acc: &mut [i32; D],
    ) {
        let mut ext = [[0i32; D]; 3];
        fill_extended(plane, &mut ext);
        accumulate_strips(ext.as_flattened(), once, twice, None, acc);
    }

    /// # Safety
    ///
    /// The CPU must support AVX2.
    #[cfg(not(target_feature = "avx2"))]
    #[target_feature(enable = "avx2")]
    unsafe fn accumulate_avx2<T: Copy + Into<i32>, const D: usize>(
        plane: &[T; D],
        once: &[u16],
        twice: &[u16],
        acc: &mut [i32; D],
    ) {
        accumulate_body(plane, once, twice, acc);
    }

    /// # Safety
    ///
    /// The CPU must support AVX2 and AVX-512F.
    #[cfg(not(target_feature = "avx2"))]
    #[target_feature(enable = "avx2,avx512f")]
    unsafe fn accumulate_avx512<T: Copy + Into<i32>, const D: usize>(
        plane: &[T; D],
        once: &[u16],
        twice: &[u16],
        acc: &mut [i32; D],
    ) {
        accumulate_body(plane, once, twice, acc);
    }

    /// The baseline (SSE2) body of the `portable` level. The fold plans this
    /// kernel only at a vector level (`shifts_windows`), so only direct calls
    /// reach it, and it stays out of the fold's loop.
    #[cfg(not(target_feature = "avx2"))]
    #[inline(never)]
    fn accumulate_sse2<T: Copy + Into<i32>, const D: usize>(
        plane: &[T; D],
        once: &[u16],
        twice: &[u16],
        acc: &mut [i32; D],
    ) {
        accumulate_body(plane, once, twice, acc);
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
        accumulate_body(plane, once, twice, acc);
    }
}
