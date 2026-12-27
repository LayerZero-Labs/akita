//! Register-blocked i16 accumulation for sparse challenges at any positions.
//!
//! Multiplying a digit plane `x` by `X^p` in `Z[X]/(X^D + 1)` sends output
//! coefficient `i` the value `x[i - p]` when `i >= p`, else `-x[i - p + D]`.
//! Both cases read `ext[i - p + D]` from the extended plane
//! `ext = (-x, x, -x, 0)`, and the negated term reads `ext[i - p + 2D]`. So
//! every output slice of [`GATHER`] coefficients is a sum of contiguous
//! windows of `ext`, one per challenge term, which stays in registers while
//! every term is added, instead of loading and storing the accumulator once
//! per term. Unlike the subring gather in `windowed_accum`, the windows need
//! not be aligned, so any challenge positions qualify.
//!
//! The tables use the word layout of `windowed_accum`. On aarch64 the sums run
//! through its NEON gather, and on x86_64 with AVX2 (or AVX-512BW) they run
//! through its widened `i16` gather. Every output coefficient receives the same
//! integer sum as the per-term kernels in `narrow_accum`, so the result is
//! bit-identical.

#[cfg(target_arch = "aarch64")]
use super::windowed_accum::WINDOW;
use super::windowed_accum::{GATHER, WORD_OFFSETS};
use akita_challenges::SparseChallenge;

/// Per-window source lists for one challenge.
///
/// Every output slice of [`GATHER`] coefficients owns `words_per_window` table
/// words: first `once_words` words listing the terms with coefficient magnitude
/// one, then the words listing the terms with magnitude two. Each word packs
/// [`WORD_OFFSETS`] offsets into the extended plane; unused slots point at
/// its zeros.
pub(crate) struct ShiftedChallenge {
    #[cfg(target_arch = "aarch64")]
    byte_fold: Option<ByteFold31>,
    words: Vec<u64>,
    once_words: usize,
    words_per_window: usize,
    /// Whether every `i8` digit has an `i8` negation, so `i8` planes extend
    /// in `i8`; otherwise they extend widened to `i16`.
    #[cfg_attr(all(target_arch = "x86_64", target_feature = "avx2"), allow(dead_code))]
    negates_i8: bool,
}

impl ShiftedChallenge {
    /// Build the window tables, or `None` when the ring degree is not a
    /// multiple of [`GATHER`], the extended plane outgrows the `u16` offsets,
    /// or a coefficient is not `±1` or `±2`. `digit_abs_bound` must bound
    /// every digit the tables are used with.
    pub(super) fn new<const D: usize>(
        challenge: &SparseChallenge,
        digit_abs_bound: u64,
    ) -> Option<Self> {
        let num_terms = challenge.positions.len();
        if !D.is_multiple_of(GATHER)
            || extended_len::<D>() > usize::from(u16::MAX)
            || num_terms == 0
            || num_terms != challenge.coeffs.len()
            || challenge
                .positions
                .iter()
                .any(|&position| position as usize >= D)
            || challenge
                .coeffs
                .iter()
                .any(|coefficient| !matches!(coefficient.unsigned_abs(), 1 | 2))
        {
            return None;
        }
        let num_once = challenge
            .coeffs
            .iter()
            .filter(|coefficient| coefficient.unsigned_abs() == 1)
            .count();
        let once_words = num_once.div_ceil(WORD_OFFSETS);
        let words_per_window = once_words + (num_terms - num_once).div_ceil(WORD_OFFSETS);
        // Positions and signs are the same in every output window. Pack
        // their starting addresses once, then translate only the live lanes.
        // Every translated address fits u16 by the extended-length check.
        let zeros = (3 * D) as u64;
        let mut starts = vec![(0u64, 0u64); words_per_window];
        let mut next = [0, once_words * WORD_OFFSETS];
        for (&position, &coefficient) in challenge.positions.iter().zip(&challenge.coeffs) {
            let index = &mut next[usize::from(coefficient.unsigned_abs() == 2)];
            let slot = *index % WORD_OFFSETS;
            let (start, live) = &mut starts[*index / WORD_OFFSETS];
            let offset = extended_offset::<D>(position as usize, coefficient < 0);
            *start |= (offset as u64) << (16 * slot);
            *live |= 1u64 << (16 * slot);
            *index += 1;
        }
        for (start, live) in &mut starts {
            // One in each unused 16-bit lane. Multiplication cannot carry:
            // each lane receives either zero or the same u16 offset.
            *start |= (0x0001_0001_0001_0001 ^ *live) * zeros;
        }
        let mut words = Vec::with_capacity(D / GATHER * words_per_window);
        for out in (0..D).step_by(GATHER) {
            words.extend(
                starts
                    .iter()
                    .map(|&(start, live)| start + live * out as u64),
            );
        }
        Some(Self {
            #[cfg(target_arch = "aarch64")]
            byte_fold: ByteFold31::new::<D>(challenge, digit_abs_bound),
            words,
            once_words,
            words_per_window,
            negates_i8: digit_abs_bound <= i8::MAX as u64,
        })
    }

    #[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
    fn windows(&self) -> impl Iterator<Item = (&[u64], &[u64])> {
        self.words
            .chunks_exact(self.words_per_window)
            .map(|words| words.split_at(self.once_words))
    }
}

/// The root's 31 signed unit shifts. One list addresses all 64-byte strips
/// of the extended plane of the degree it was built for, 512 or 1024. With
/// digits of magnitude at most [`BYTE_FOLD_DIGIT_BOUND`] the sum of any subset
/// fits a signed byte.
#[cfg(target_arch = "aarch64")]
struct ByteFold31 {
    offsets: [u16; 31],
    /// The ring degree the offsets address. Every offset is in
    /// `1..=2 * degree`.
    degree: usize,
}

/// The largest digit magnitude the byte fold serves: 31 terms of magnitude
/// four sum to at most 124.
#[cfg(target_arch = "aarch64")]
const BYTE_FOLD_DIGIT_BOUND: u64 = 4;

#[cfg(target_arch = "aarch64")]
impl ByteFold31 {
    fn new<const D: usize>(challenge: &SparseChallenge, bound: u64) -> Option<Self> {
        if !matches!(D, 512 | 1024)
            || bound > BYTE_FOLD_DIGIT_BOUND
            || challenge.positions.len() != 31
            || challenge.coeffs.len() != 31
            || !std::arch::is_aarch64_feature_detected!("neon")
        {
            return None;
        }
        let mut offsets = [0; 31];
        for ((offset, &pos), &sign) in offsets
            .iter_mut()
            .zip(&challenge.positions)
            .zip(&challenge.coeffs)
        {
            if pos as usize >= D || !matches!(sign, -1 | 1) {
                return None;
            }
            *offset = extended_offset::<D>(pos as usize, sign < 0) as u16;
        }
        Some(Self { offsets, degree: D })
    }

    /// Add the fold of the extended plane `extended` to `acc`.
    ///
    /// # Panics
    ///
    /// Panics, before any load, unless `acc` holds the degree this list was
    /// built for and `extended` holds at least three times as many bytes.
    #[inline]
    fn accumulate(&self, extended: &[i8], acc: &mut [i16]) {
        assert_eq!(
            acc.len(),
            self.degree,
            "byte fold used at another ring degree"
        );
        assert!(extended.len() >= 3 * self.degree);
        // SAFETY: `new` detected NEON. `acc` has `degree` lanes and `extended`
        // at least `3 * degree` bytes, both checked above.
        unsafe { self.accumulate_neon(extended, acc) }
    }

    /// # Safety
    ///
    /// The CPU must have NEON, `acc.len()` must be `self.degree`, and
    /// `extended` must hold at least `3 * self.degree` bytes.
    #[target_feature(enable = "neon")]
    unsafe fn accumulate_neon(&self, extended: &[i8], acc: &mut [i16]) {
        use std::arch::aarch64::*;

        for (strip, output) in acc.chunks_exact_mut(64).enumerate() {
            // Every offset is in 1..=2 * degree and strip * 64 + 64 <= degree,
            // so the four loads end at or before 3 * degree, inside the
            // extended plane. Each pair of eight-lane updates fits this
            // output strip.
            let mut sums = [vdupq_n_s8(0); 4];
            for &offset in &self.offsets {
                let src = extended.as_ptr().add(usize::from(offset) + strip * 64);
                for (i, sum) in sums.iter_mut().enumerate() {
                    *sum = vaddq_s8(*sum, vld1q_s8(src.add(i * 16)));
                }
            }
            for (i, sum) in sums.into_iter().enumerate() {
                let lo = output.as_mut_ptr().add(i * 16);
                let hi = lo.add(8);
                vst1q_s16(lo, vaddw_s8(vld1q_s16(lo), vget_low_s8(sum)));
                vst1q_s16(hi, vaddw_high_s8(vld1q_s16(hi), sum));
            }
        }
    }
}

/// The routes the shifted kernel took, counted per thread for the tests.
#[cfg(test)]
pub(crate) mod routes {
    use std::cell::Cell;

    /// Calls of the shifted kernel on one thread, or on the workers of one
    /// pool.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) struct Routes {
        /// Rings offered to the fused kernel.
        pub(crate) fused: usize,
        /// Rings the fused kernel folded with the byte fold.
        pub(crate) fused_byte_folds: usize,
        /// Rings the fused kernel folded with the window gather of a build
        /// without AVX2.
        pub(crate) fused_gathers: usize,
        /// Digit planes folded by the unfused kernel.
        pub(crate) unfused: usize,
        /// Of those, the planes folded with the byte fold.
        pub(crate) unfused_byte_folds: usize,
    }

    const NONE: Routes = Routes {
        fused: 0,
        fused_byte_folds: 0,
        fused_gathers: 0,
        unfused: 0,
        unfused_byte_folds: 0,
    };

    thread_local! {
        static ROUTES: Cell<Routes> = const { Cell::new(NONE) };
    }

    pub(super) fn note(update: impl FnOnce(&mut Routes)) {
        ROUTES.with(|cell| {
            let mut routes = cell.get();
            update(&mut routes);
            cell.set(routes);
        });
    }

    /// The routes counted on this thread since they were last taken.
    pub(crate) fn take() -> Routes {
        ROUTES.with(Cell::take)
    }

    /// Runs `run` and returns its result with the routes it took and no
    /// others. With the crate's pool, `run` has a pool of `threads` workers
    /// of its own and the routes are those of its workers; without, it runs
    /// on the calling thread.
    pub(crate) fn recorded<R: Send>(threads: usize, run: impl FnOnce() -> R + Send) -> (R, Routes) {
        #[cfg(feature = "parallel")]
        {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
            let pool = pool.build().expect("a pool for one test");
            let result = pool.install(run);
            let mut routes = NONE;
            for worker in pool.broadcast(|_| take()) {
                routes.fused += worker.fused;
                routes.fused_byte_folds += worker.fused_byte_folds;
                routes.fused_gathers += worker.fused_gathers;
                routes.unfused += worker.unfused;
                routes.unfused_byte_folds += worker.unfused_byte_folds;
            }
            (result, routes)
        }
        #[cfg(not(feature = "parallel"))]
        {
            let _ = threads;
            take();
            let result = run();
            (result, take())
        }
    }
}

/// Whether the register-blocked shifted kernels run here: this module's
/// narrow kernel and the wide `i32` kernel of `wide_shifted_accum`.
///
/// NEON on aarch64 and AVX2 or AVX-512 on x86_64 register-block every output
/// slice across all challenge terms. Other targets keep the per-term kernels,
/// and so do `AKITA_SCALAR_NTT=1` and the `portable` fold level (`fold_x86`).
pub(super) fn shifts_windows() -> bool {
    #[cfg(any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", target_feature = "sse2")
    ))]
    {
        super::use_simd_decompose_fold()
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", target_feature = "sse2")
    )))]
    {
        false
    }
}

/// `(-x, x, -x)` followed by one [`GATHER`] slice of zeros.
const fn extended_len<const D: usize>() -> usize {
    3 * D + GATHER
}

/// Offset of the term `±X^position` in the extended plane `(-x, x, -x)`:
/// output coefficient `k` of the term reads `offset + k`. Requires
/// `position < D`.
pub(super) const fn extended_offset<const D: usize>(position: usize, negative: bool) -> usize {
    D - position + if negative { D } else { 0 }
}

/// Reusable storage for the extended plane of one digit plane.
pub(crate) struct ShiftScratch<const D: usize> {
    i8_plane: Vec<i8>,
    i16_plane: Vec<i16>,
}

impl<const D: usize> ShiftScratch<D> {
    pub(crate) fn new() -> Self {
        Self {
            i8_plane: Vec::new(),
            i16_plane: Vec::new(),
        }
    }

    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    #[inline]
    fn ensure_i8_extended(&mut self) -> &mut [i8] {
        let len = extended_len::<D>();
        if self.i8_plane.len() != len {
            self.i8_plane.resize(len, 0);
            self.i8_plane[3 * D..].fill(0);
        }
        &mut self.i8_plane
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
#[inline]
fn extend_negated_bits_from_low<const D: usize>(
    low: &[i8; D],
    middle: &mut [i8; D],
    high: &mut [i8; D],
) {
    high.copy_from_slice(low);
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let mut i = 0usize;
        // SAFETY: NEON is baseline on aarch64; `low` and `middle` are disjoint `D`-byte arrays.
        unsafe {
            while i + 16 <= D {
                let v = vld1q_s8(low.as_ptr().add(i));
                vst1q_s8(middle.as_mut_ptr().add(i), vnegq_s8(v));
                i += 16;
            }
        }
        while i < D {
            middle[i] = low[i].wrapping_neg();
            i += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for (m, &l) in middle.iter_mut().zip(low.iter()) {
            *m = l.wrapping_neg();
        }
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
#[inline]
fn extend_from_middle_and_check_fit<const D: usize>(
    low: &mut [i8; D],
    middle: &[i8; D],
    high: &mut [i8; D],
    half: i64,
) -> (bool, bool) {
    #[cfg(target_arch = "aarch64")]
    let (mut min_val, mut max_val, mut i) = {
        use std::arch::aarch64::*;
        // SAFETY: NEON is baseline on aarch64; `low`, `middle`, `high` are disjoint `D`-byte arrays.
        unsafe {
            let mut min_v = vdupq_n_s8(0);
            let mut max_v = vdupq_n_s8(0);
            let mut idx = 0usize;
            while idx + 16 <= D {
                let m = vld1q_s8(middle.as_ptr().add(idx));
                min_v = vminq_s8(min_v, m);
                max_v = vmaxq_s8(max_v, m);
                let neg = vnegq_s8(m);
                vst1q_s8(low.as_mut_ptr().add(idx), neg);
                vst1q_s8(high.as_mut_ptr().add(idx), neg);
                idx += 16;
            }
            (vminvq_s8(min_v), vmaxvq_s8(max_v), idx)
        }
    };
    #[cfg(not(target_arch = "aarch64"))]
    let (mut min_val, mut max_val, mut i) = (0i8, 0i8, 0usize);

    while i < D {
        let m = middle[i];
        min_val = min_val.min(m);
        max_val = max_val.max(m);
        let neg = m.wrapping_neg();
        low[i] = neg;
        high[i] = neg;
        i += 1;
    }
    let all_zero = min_val == 0 && max_val == 0;
    let fits = i64::from(min_val) >= -half && i64::from(max_val) < half;
    (all_zero, fits)
}

/// Fused decode-into-extended-plane path for single-digit `i8` sources under a
/// [`ShiftedChallenge`].
///
/// Tries `fill_neg_bits` first (for direct `{0, 1}` negated-bit decoding where
/// `-x` lies in `{0, 1}` and always fits `[-half, half)`), falling back to
/// `fill_raw` directly into the extended plane's middle slice with a single
/// range-and-negate pass. Returns `false` if the source cannot be handled
/// directly (for example, values outside `[-half, half)` or `!negates_i8`), in
/// which case the caller falls back to `digit_planes` + [`shifted_mul_acc`].
pub(crate) fn shifted_mul_acc_fused_i8<const D: usize>(
    challenge: &ShiftedChallenge,
    scratch: &mut ShiftScratch<D>,
    acc: &mut [i16; D],
    half: i64,
    fill_neg_bits: impl FnOnce(&mut [i8; D]) -> Option<bool>,
    fill_raw: impl FnOnce(&mut [i8; D]) -> bool,
) -> bool {
    #[cfg(test)]
    routes::note(|routes| routes.fused += 1);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        let ShiftScratch {
            i8_plane,
            i16_plane,
        } = scratch;
        if i8_plane.len() < D {
            i8_plane.resize(D, 0);
        }
        let tmp: &mut [i8; D] = (&mut i8_plane[..D])
            .try_into()
            .expect("exact D-element i8 plane");
        let len = extended_len::<D>();
        if i16_plane.len() != len {
            i16_plane.resize(len, 0);
            i16_plane[3 * D..].fill(0);
        }
        let (low_rest, _) = i16_plane.split_at_mut(3 * D);
        let (low, rest) = low_rest.split_at_mut(D);
        let (middle, high) = rest.split_at_mut(D);

        if let Some(all_zero) = fill_neg_bits(tmp) {
            if all_zero {
                return true;
            }
            for (((l, m), h), &pos) in low.iter_mut().zip(middle).zip(high).zip(tmp.iter()) {
                let p = i16::from(pos);
                *l = p;
                *m = -p;
                *h = p;
            }
        } else {
            if !fill_raw(tmp) {
                return false;
            }
            let mut min_val = 0i8;
            let mut max_val = 0i8;
            for (((l, m), h), &v) in low.iter_mut().zip(middle).zip(high).zip(tmp.iter()) {
                min_val = min_val.min(v);
                max_val = max_val.max(v);
                let x = i16::from(v);
                *l = -x;
                *m = x;
                *h = -x;
            }
            if min_val == 0 && max_val == 0 {
                return true;
            }
            if i64::from(min_val) < -half || i64::from(max_val) >= half {
                return false;
            }
        }
        assert_eq!(
            challenge.words.len(),
            D / GATHER * challenge.words_per_window
        );
        unsafe {
            super::windowed_accum::x86::gather_wide_slice(
                i16_plane.as_ptr(),
                &challenge.words,
                challenge.once_words,
                challenge.words_per_window,
                acc,
            );
        }
        true
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    x86_rt::return_if_vector_fused!(challenge, scratch, acc, half, fill_neg_bits, fill_raw);
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        if !challenge.negates_i8 {
            return false;
        }
        let ext = scratch.ensure_i8_extended();
        let (copies, _) = ext.split_at_mut(3 * D);
        let (low_s, rest) = copies.split_at_mut(D);
        let (middle_s, high_s) = rest.split_at_mut(D);
        let low: &mut [i8; D] = low_s.try_into().expect("exact D-element slice");
        let middle: &mut [i8; D] = middle_s.try_into().expect("exact D-element slice");
        let high: &mut [i8; D] = high_s.try_into().expect("exact D-element slice");

        if let Some(all_zero) = fill_neg_bits(low) {
            if all_zero {
                return true;
            }
            extend_negated_bits_from_low(low, middle, high);
        } else {
            if !fill_raw(middle) {
                return false;
            }
            let (all_zero, fits) = extend_from_middle_and_check_fit(low, middle, high, half);
            if all_zero {
                return true;
            }
            if !fits {
                return false;
            }
        }
        // Negated bits are 0 or 1, and a raw plane that fits lies in
        // `[-half, half)`, so with `half` at most the byte fold's digit bound
        // every digit is one it serves.
        #[cfg(target_arch = "aarch64")]
        if let Some(kernel) = challenge
            .byte_fold
            .as_ref()
            .filter(|_| half.unsigned_abs() <= BYTE_FOLD_DIGIT_BOUND)
        {
            #[cfg(test)]
            routes::note(|routes| routes.fused_byte_folds += 1);
            kernel.accumulate(&scratch.i8_plane, acc);
            return true;
        }
        #[cfg(test)]
        routes::note(|routes| routes.fused_gathers += 1);
        assert_eq!(
            challenge.words.len(),
            D / GATHER * challenge.words_per_window
        );
        #[cfg(target_arch = "aarch64")]
        for (acc_window, (once, twice)) in acc.chunks_exact_mut(WINDOW).zip(challenge.windows()) {
            // SAFETY: `scratch.i8_plane` has length `extended_len::<D>()` with trailing
            // zeros, and the length assertion ties `challenge` to `D`; NEON is baseline.
            unsafe {
                super::windowed_accum::neon::gather_window::<false>(
                    scratch.i8_plane.as_ptr(),
                    once,
                    twice,
                    0,
                    acc_window.as_mut_ptr(),
                );
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        accumulate_portable(&scratch.i8_plane, challenge, acc);
        true
    }
}

/// Write `(-plane, plane, -plane, 0)` into `ext`. The caller ensures every
/// negation fits `T`.
#[inline(always)]
fn fill_extended<S: Copy, T: Copy + Default, const D: usize>(
    plane: &[S; D],
    ext: &mut Vec<T>,
    convert: impl Fn(S) -> T,
    negate: impl Fn(S) -> T,
) {
    ext.resize(extended_len::<D>(), T::default());
    let (copies, zeros) = ext.split_at_mut(3 * D);
    let (low, rest) = copies.split_at_mut(D);
    let (middle, high) = rest.split_at_mut(D);
    for (((low, middle), high), &value) in low.iter_mut().zip(middle).zip(high).zip(plane) {
        *low = negate(value);
        *middle = convert(value);
        *high = *low;
    }
    zeros.fill(T::default());
}

/// Portable sum of the listed windows, scaled by one or two.
#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
#[inline(always)]
fn add_listed<T: Copy + Into<i16>>(ext: &[T], words: &[u64], scale: i16, sum: &mut [i16]) {
    for &word in words {
        for slot in 0..WORD_OFFSETS {
            let offset = (word >> (16 * slot)) as u16 as usize;
            for (lane, &value) in sum.iter_mut().zip(&ext[offset..offset + GATHER]) {
                *lane = lane.wrapping_add(scale.wrapping_mul(value.into()));
            }
        }
    }
}

/// Add `challenge * plane` to `acc`.
///
/// The caller must prove that the complete partial sum stays in the `i16`
/// range, and the digit bound given to [`ShiftedChallenge::new`] must bound
/// every digit.
pub(super) fn shifted_mul_acc<const D: usize>(
    plane: &[i8; D],
    challenge: &ShiftedChallenge,
    scratch: &mut ShiftScratch<D>,
    acc: &mut [i16; D],
) {
    #[cfg(test)]
    routes::note(|routes| routes.unfused += 1);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        fill_extended(plane, &mut scratch.i16_plane, i16::from, |x| -i16::from(x));
        assert_eq!(
            challenge.words.len(),
            D / GATHER * challenge.words_per_window
        );
        // SAFETY: `ShiftedChallenge::new::<D>` only packs offsets `o` with
        // `o + GATHER <= 3 * D + GATHER`, the length of `scratch.i16_plane`, and
        // the check above ties the table to this `D`; the `cfg` enables the ISA.
        unsafe {
            super::windowed_accum::x86::gather_wide_slice(
                scratch.i16_plane.as_ptr(),
                &challenge.words,
                challenge.once_words,
                challenge.words_per_window,
                acc,
            );
        }
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    return_if_vector!(x86_rt::shifted(plane, challenge, scratch, acc));
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        if !challenge.negates_i8 {
            fill_extended(plane, &mut scratch.i16_plane, i16::from, |x| -i16::from(x));
            accumulate_portable(&scratch.i16_plane, challenge, acc);
            return;
        }
        fill_extended(plane, &mut scratch.i8_plane, |x| x, |x: i8| -x);
        #[cfg(target_arch = "aarch64")]
        if let Some(kernel) = &challenge.byte_fold {
            #[cfg(test)]
            routes::note(|routes| routes.unfused_byte_folds += 1);
            kernel.accumulate(&scratch.i8_plane, acc);
            return;
        }
        assert_eq!(
            challenge.words.len(),
            D / GATHER * challenge.words_per_window
        );
        #[cfg(target_arch = "aarch64")]
        for (acc_window, (once, twice)) in acc.chunks_exact_mut(WINDOW).zip(challenge.windows()) {
            // SAFETY: `ShiftedChallenge::new::<D>` only packs offsets `o` with
            // `o + WINDOW <= 3 * D + WINDOW`, the length of the extended plane,
            // and the length check above ties the table to this `D`;
            // `acc_window` is exactly one window; NEON is baseline on aarch64.
            unsafe {
                super::windowed_accum::neon::gather_window::<false>(
                    scratch.i8_plane.as_ptr(),
                    once,
                    twice,
                    0,
                    acc_window.as_mut_ptr(),
                );
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        accumulate_portable(&scratch.i8_plane, challenge, acc);
    }
}

/// Signed-`i16` source variant of [`shifted_mul_acc`].
pub(super) fn shifted_mul_acc_i16<const D: usize>(
    plane: &[i16; D],
    challenge: &ShiftedChallenge,
    scratch: &mut ShiftScratch<D>,
    acc: &mut [i16; D],
) {
    fill_extended(plane, &mut scratch.i16_plane, |x| x, |x: i16| -x);
    assert_eq!(
        challenge.words.len(),
        D / GATHER * challenge.words_per_window
    );
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    return_if_vector!(x86_rt::shifted_i16(challenge, scratch, acc));
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: as in `shifted_mul_acc`; the table length check matches `D`.
    unsafe {
        super::windowed_accum::x86::gather_wide_slice(
            scratch.i16_plane.as_ptr(),
            &challenge.words,
            challenge.once_words,
            challenge.words_per_window,
            acc,
        );
    }
    #[cfg(target_arch = "aarch64")]
    for (acc_window, (once, twice)) in acc.chunks_exact_mut(WINDOW).zip(challenge.windows()) {
        // SAFETY: as in `shifted_mul_acc`, every packed offset leaves one
        // window inside the extended plane, and `acc_window` is one window.
        unsafe {
            neon::gather_window_i16(
                scratch.i16_plane.as_ptr(),
                once,
                twice,
                acc_window.as_mut_ptr(),
            );
        }
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", target_feature = "avx2")
    )))]
    accumulate_portable(&scratch.i16_plane, challenge, acc);
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{WINDOW, WORD_OFFSETS};
    use std::arch::aarch64::*;

    /// Low and high halves of one window.
    type Halves = (int16x8_t, int16x8_t);

    /// Sum of the `i16` windows listed in `words`, in one running sum per
    /// word slot so the add chains overlap.
    ///
    /// # Safety
    ///
    /// Every offset in `words` must leave [`WINDOW`] readable values at
    /// `sources + offset`.
    #[inline(always)]
    unsafe fn sum_windows(sources: *const i16, words: &[u64]) -> Halves {
        let mut sums = [(vdupq_n_s16(0), vdupq_n_s16(0)); WORD_OFFSETS];
        for &word in words {
            for (slot, sum) in sums.iter_mut().enumerate() {
                let source = sources.add((word >> (16 * slot)) as u16 as usize);
                sum.0 = vaddq_s16(sum.0, vld1q_s16(source));
                sum.1 = vaddq_s16(sum.1, vld1q_s16(source.add(WINDOW / 2)));
            }
        }
        (
            vaddq_s16(
                vaddq_s16(sums[0].0, sums[1].0),
                vaddq_s16(sums[2].0, sums[3].0),
            ),
            vaddq_s16(
                vaddq_s16(sums[0].1, sums[1].1),
                vaddq_s16(sums[2].1, sums[3].1),
            ),
        )
    }

    /// Add the windows listed in `once` and twice those listed in `twice` to
    /// the accumulator window.
    ///
    /// # Safety
    ///
    /// Same contract as [`sum_windows`] for both lists, and `acc_window` must
    /// address [`WINDOW`] valid `i16` values.
    #[inline(always)]
    pub(super) unsafe fn gather_window_i16(
        sources: *const i16,
        once: &[u64],
        twice: &[u64],
        acc_window: *mut i16,
    ) {
        let (mut low, mut high) = sum_windows(sources, once);
        if !twice.is_empty() {
            let (twice_low, twice_high) = sum_windows(sources, twice);
            low = vaddq_s16(low, vshlq_n_s16::<1>(twice_low));
            high = vaddq_s16(high, vshlq_n_s16::<1>(twice_high));
        }
        vst1q_s16(acc_window, vaddq_s16(vld1q_s16(acc_window), low));
        let acc_high = acc_window.add(WINDOW / 2);
        vst1q_s16(acc_high, vaddq_s16(vld1q_s16(acc_high), high));
    }
}

#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
#[inline(always)]
fn accumulate_portable<T: Copy + Into<i16>, const D: usize>(
    ext: &[T],
    challenge: &ShiftedChallenge,
    acc: &mut [i16; D],
) {
    for (acc_window, (once, twice)) in acc.chunks_exact_mut(GATHER).zip(challenge.windows()) {
        let mut sum = [0i16; GATHER];
        add_listed(ext, once, 1, &mut sum);
        add_listed(ext, twice, 2, &mut sum);
        for (lane, sum) in acc_window.iter_mut().zip(sum) {
            *lane = lane.wrapping_add(sum);
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
use super::fold_x86::return_if_vector;

/// The kernels of an x86-64 build that selects its vector level at run time.
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
mod x86_rt {
    use super::super::fold_x86::{self, Mode};
    use super::{fill_extended, ShiftScratch, ShiftedChallenge};

    /// `return_if_vector!` for [`fused`]: its argument list is too long for one
    /// line as a nested call, and the hook must stay one line.
    macro_rules! return_if_vector_fused {
        ($($arg:expr),*) => {
            $crate::sources::poly_helpers::fold_x86::return_if_vector!(x86_rt::fused($($arg),*))
        };
    }
    pub(super) use return_if_vector_fused;

    /// The fused path of [`super::shifted_mul_acc_fused_i8`] at the vector
    /// level `mode`: the decode, the three `i16` planes, the range scan and
    /// the gather run inside one function compiled for that level.
    #[inline]
    pub(super) fn fused<const D: usize>(
        mode: Mode,
        challenge: &ShiftedChallenge,
        scratch: &mut ShiftScratch<D>,
        acc: &mut [i16; D],
        half: i64,
        fill_neg_bits: impl FnOnce(&mut [i8; D]) -> Option<bool>,
        fill_raw: impl FnOnce(&mut [i8; D]) -> bool,
    ) -> bool {
        let ShiftScratch {
            i8_plane,
            i16_plane,
        } = scratch;
        if i8_plane.len() < D {
            i8_plane.resize(D, 0);
        }
        let tmp: &mut [i8; D] = (&mut i8_plane[..D])
            .try_into()
            .expect("exact D-element i8 plane");
        let len = fold_x86::extended_len::<D>();
        if i16_plane.len() != len {
            i16_plane.resize(len, 0);
            i16_plane[3 * D..].fill(0);
        }
        // SAFETY: `challenge` holds a table of `ShiftedChallenge::new`, whose
        // live offsets `o` satisfy `o + D <= 3 * D` and whose padding offset
        // is `3 * D`; the callee checks the table length against this `D` and
        // the plane length; `mode` is a vector level, built after detection.
        unsafe {
            fold_x86::fused(
                mode,
                tmp,
                i16_plane,
                half,
                &challenge.words,
                challenge.once_words,
                challenge.words_per_window,
                acc,
                fill_neg_bits,
                fill_raw,
            )
        }
    }

    /// [`super::shifted_mul_acc`] at the vector level `mode`.
    #[inline]
    pub(super) fn shifted<const D: usize>(
        mode: Mode,
        plane: &[i8; D],
        challenge: &ShiftedChallenge,
        scratch: &mut ShiftScratch<D>,
        acc: &mut [i16; D],
    ) {
        fill_extended(plane, &mut scratch.i16_plane, i16::from, |x| -i16::from(x));
        shifted_i16(mode, challenge, scratch, acc);
    }

    /// [`super::shifted_mul_acc_i16`] at the vector level `mode`, on the
    /// plane the caller has already extended into `scratch`.
    #[inline]
    pub(super) fn shifted_i16<const D: usize>(
        mode: Mode,
        challenge: &ShiftedChallenge,
        scratch: &mut ShiftScratch<D>,
        acc: &mut [i16; D],
    ) {
        // The 32-lane kernel reads two windows of zeros at the padding offset.
        scratch.i16_plane.resize(fold_x86::extended_len::<D>(), 0);
        // SAFETY: as in `fused`.
        unsafe {
            fold_x86::gather_shifted(
                mode,
                &scratch.i16_plane,
                &challenge.words,
                challenge.once_words,
                challenge.words_per_window,
                acc,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::narrow_accum::{sparse_mul_acc, sparse_mul_acc_i16};
    #[cfg(target_arch = "aarch64")]
    use super::routes::Routes;
    use super::*;

    fn challenge(seed: u32) -> SparseChallenge {
        let positions = (0..41u32)
            .map(|term| (term * 37 + seed * 11) % 512)
            .collect();
        let coeffs = (0..41)
            .map(|term| [1i8, -1, 2, -2][(term + seed as usize) % 4])
            .collect();
        SparseChallenge { positions, coeffs }
    }

    #[test]
    fn shifted_windows_match_per_term_accumulation() {
        const D: usize = 512;
        let mut scratch = ShiftScratch::<D>::new();
        for seed in 0..4u32 {
            let challenge = challenge(seed);
            let shifted = ShiftedChallenge::new::<D>(&challenge, 64).expect("small coefficients");
            let widened = ShiftedChallenge::new::<D>(&challenge, 128).expect("small coefficients");
            let plane: [i8; D] = std::array::from_fn(|index| {
                (((index * 29 + seed as usize) % 129) as i16 - 64) as i8
            });
            let full: [i8; D] = std::array::from_fn(|index| {
                (((index * 23 + seed as usize) % 256) as i16 - 128) as i8
            });
            let wide: [i16; D] =
                std::array::from_fn(|index| ((index * 31 + seed as usize) % 801) as i16 - 400);
            let start: [i16; D] = std::array::from_fn(|index| (index % 17) as i16 - 8);

            let (mut expected, mut actual) = (start, start);
            sparse_mul_acc(&plane, &challenge, &mut expected);
            shifted_mul_acc(&plane, &shifted, &mut scratch, &mut actual);
            assert_eq!(actual, expected);

            let (mut expected, mut actual) = (start, start);
            sparse_mul_acc(&full, &challenge, &mut expected);
            shifted_mul_acc(&full, &widened, &mut scratch, &mut actual);
            assert_eq!(actual, expected);

            let (mut expected, mut actual) = (start, start);
            sparse_mul_acc_i16(&wide, &challenge, &mut expected);
            shifted_mul_acc_i16(&wide, &shifted, &mut scratch, &mut actual);
            assert_eq!(actual, expected);
        }
    }

    fn boxed<T: std::fmt::Debug, const D: usize>(value: impl Fn(usize) -> T) -> Box<[T; D]> {
        let values: Vec<T> = (0..D).map(value).collect();
        values.try_into().expect("D values")
    }

    /// Compare against the per-term kernels on one challenge, with `i8` digits
    /// at the bound 127, widened `i8` digits that reach -128, and `i16` digits.
    fn check_boundaries<const D: usize>(challenge: &SparseChallenge, seed: usize) {
        let mut scratch = ShiftScratch::<D>::new();
        let narrow = ShiftedChallenge::new::<D>(challenge, 127).expect("admitted challenge");
        let widened = ShiftedChallenge::new::<D>(challenge, 128).expect("admitted challenge");
        assert!(narrow.negates_i8 && !widened.negates_i8);
        let at_bound: Box<[i8; D]> = boxed(|index| [127, -127, 0, 1][(index + seed) % 4]);
        let full: Box<[i8; D]> = boxed(|index| [-128, 127, -1, 0][(index + seed) % 4]);
        let wide: Box<[i16; D]> = boxed(|index| [255, -255, 3, 0][(index + seed) % 4]);
        let start: Box<[i16; D]> = boxed(|index| (index % 17) as i16 - 8);
        for (plane, table) in [(&at_bound, &narrow), (&full, &widened)] {
            let (mut expected, mut actual) = (start.clone(), start.clone());
            sparse_mul_acc(plane, challenge, &mut expected);
            shifted_mul_acc(plane, table, &mut scratch, &mut actual);
            assert_eq!(actual, expected);
        }
        let (mut expected, mut actual) = (start.clone(), start);
        sparse_mul_acc_i16(&wide, challenge, &mut expected);
        shifted_mul_acc_i16(&wide, &narrow, &mut scratch, &mut actual);
        assert_eq!(actual, expected);
    }

    #[test]
    fn shifted_tables_match_per_window_reference_with_partial_words() {
        use rand::{rngs::StdRng, Rng, SeedableRng};
        const D: usize = 512;
        let mut rng = StdRng::seed_from_u64(0xa731);
        for count in 1..=65 {
            let challenge = SparseChallenge {
                positions: (0..count).map(|_| rng.gen_range(0..D as u32)).collect(),
                coeffs: (0..count)
                    .map(|_| [-2, -1, 1, 2][rng.gen_range(0..4)])
                    .collect(),
            };
            let table = ShiftedChallenge::new::<D>(&challenge, 4).unwrap();
            for (window, (once, twice)) in table.windows().enumerate() {
                for (magnitude, words) in [(1, once), (2, twice)] {
                    let mut offsets = Vec::new();
                    for (&p, &c) in challenge.positions.iter().zip(&challenge.coeffs) {
                        if c.unsigned_abs() == magnitude {
                            let address = D - p as usize + window * GATHER;
                            offsets.push(address + if c < 0 { D } else { 0 });
                        }
                    }
                    offsets.resize(offsets.len().next_multiple_of(WORD_OFFSETS), 3 * D);
                    let actual: Vec<_> = words
                        .iter()
                        .flat_map(|&word| {
                            (0..WORD_OFFSETS)
                                .map(move |slot| ((word >> (16 * slot)) & 0xffff) as usize)
                        })
                        .collect();
                    assert_eq!(actual, offsets);
                }
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn byte_fold31_matches_term_fold_on_random_planes() {
        use rand::{rngs::StdRng, seq::SliceRandom, Rng, SeedableRng};

        const D: usize = 512;
        let mut rng = StdRng::seed_from_u64(0x7134);
        let mut scratch = ShiftScratch::<D>::new();
        for trial in 0..64 {
            let mut positions: Vec<u32> = (1..D as u32 - 1).collect();
            positions.shuffle(&mut rng);
            let mut challenge = SparseChallenge {
                positions: [0, 511]
                    .into_iter()
                    .chain(positions[..29].iter().copied())
                    .collect(),
                coeffs: (0..31)
                    .map(|_| {
                        if trial == 0 || rng.gen_bool(0.5) {
                            -1
                        } else {
                            1
                        }
                    })
                    .collect(),
            };
            let plane = std::array::from_fn(|_| {
                if trial == 0 {
                    -4
                } else {
                    rng.gen_range(-4..=3)
                }
            });
            let start: [i16; D] = std::array::from_fn(|_| rng.gen_range(-32000..=32000));
            let table = ShiftedChallenge::new::<D>(&challenge, 4).unwrap();
            assert!(table.byte_fold.is_some());
            let (mut reference, mut got) = (start, start);
            sparse_mul_acc(&plane, &challenge, &mut reference);
            shifted_mul_acc(&plane, &table, &mut scratch, &mut got);
            assert_eq!(got, reference);
            assert!(ByteFold31::new::<D>(&challenge, 5).is_none());
            challenge.coeffs[1] = -2;
            assert!(ByteFold31::new::<D>(&challenge, 4).is_none());
        }
    }

    /// The byte fold at degree 1024 against the per-term fold, from the
    /// unfused kernel and from both fills of the fused one: terms at
    /// positions 0 and 1023, digits of magnitude up to four, and planes whose
    /// tail is zero. Every call is checked for the route it took. A fused
    /// call at a half of eight must take the window gather: its digits reach
    /// -8, and in the first trial the 31 terms add 248 to the last
    /// coefficient, which the byte fold cannot hold.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn byte_fold31_at_degree_1024_matches_term_fold_unfused_and_fused() {
        use rand::{rngs::StdRng, seq::SliceRandom, Rng, SeedableRng};

        const D: usize = 1024;
        let mut rng = StdRng::seed_from_u64(0x91024);
        let mut scratch = ShiftScratch::<D>::new();
        for trial in 0..48 {
            let mut positions: Vec<u32> = (1..D as u32 - 1).collect();
            positions.shuffle(&mut rng);
            let challenge = SparseChallenge {
                positions: [0, D as u32 - 1]
                    .into_iter()
                    .chain(positions[..29].iter().copied())
                    .collect(),
                coeffs: (0..31)
                    .map(|_| {
                        if trial == 0 || rng.gen_bool(0.5) {
                            -1
                        } else {
                            1
                        }
                    })
                    .collect(),
            };
            let live = [D, D - 1, 65, D - 64][trial % 4];
            let plane: [i8; D] = std::array::from_fn(|index| match (index < live, trial) {
                (false, _) => 0,
                (true, 0) => -4,
                (true, _) => rng.gen_range(-4..=3),
            });
            let bits: [i8; D] = std::array::from_fn(|index| match (index < live, trial) {
                (false, _) => 0,
                (true, 0) => 1,
                (true, _) => i8::from(rng.gen_bool(0.5)),
            });
            let start: [i16; D] = std::array::from_fn(|_| rng.gen_range(-32000..=32000));
            let table = ShiftedChallenge::new::<D>(&challenge, 4).unwrap();
            assert!(table.byte_fold.is_some());
            let fused_byte_fold = Routes {
                fused: 1,
                fused_byte_folds: 1,
                ..Routes::default()
            };
            routes::take();

            let mut reference = start;
            sparse_mul_acc(&plane, &challenge, &mut reference);
            let mut got = start;
            shifted_mul_acc(&plane, &table, &mut scratch, &mut got);
            assert_eq!(got, reference, "unfused, trial {trial}");
            let unfused_byte_fold = Routes {
                unfused: 1,
                unfused_byte_folds: 1,
                ..Routes::default()
            };
            assert_eq!(routes::take(), unfused_byte_fold, "unfused, trial {trial}");
            got = start;
            let raw = |dst: &mut [i8; D]| {
                *dst = plane;
                true
            };
            assert!(shifted_mul_acc_fused_i8(
                &table,
                &mut scratch,
                &mut got,
                4,
                |_| None,
                raw
            ));
            assert_eq!(got, reference, "fused raw plane, trial {trial}");
            assert_eq!(routes::take(), fused_byte_fold, "raw plane, trial {trial}");

            let negated = bits.map(|bit| -bit);
            reference = start;
            sparse_mul_acc(&negated, &challenge, &mut reference);
            got = start;
            let negated_bits = |dst: &mut [i8; D]| {
                *dst = bits;
                Some(false)
            };
            assert!(shifted_mul_acc_fused_i8(
                &table,
                &mut scratch,
                &mut got,
                4,
                negated_bits,
                |_| false
            ));
            assert_eq!(got, reference, "fused negated bits, trial {trial}");
            assert_eq!(routes::take(), fused_byte_fold, "bits, trial {trial}");

            // A fused call that allows wider digits than the byte fold
            // serves takes the window gather.
            let wide: [i8; D] = std::array::from_fn(|index| match (index < live, trial) {
                (false, _) => 0,
                (true, 0) => -8,
                (true, _) => rng.gen_range(-8..=7),
            });
            reference = start;
            sparse_mul_acc(&wide, &challenge, &mut reference);
            if trial == 0 {
                assert_eq!(reference[D - 1], start[D - 1] + 248);
            }
            got = start;
            let raw_wide = |dst: &mut [i8; D]| {
                *dst = wide;
                true
            };
            assert!(shifted_mul_acc_fused_i8(
                &table,
                &mut scratch,
                &mut got,
                8,
                |_| None,
                raw_wide
            ));
            assert_eq!(got, reference, "fused gather, trial {trial}");
            let fused_gather = Routes {
                fused: 1,
                fused_gathers: 1,
                ..Routes::default()
            };
            assert_eq!(routes::take(), fused_gather, "wide half, trial {trial}");
            assert!(ShiftedChallenge::new::<D>(&challenge, 5)
                .unwrap()
                .byte_fold
                .is_none());
        }
    }

    /// A list built at degree 1024 holds offsets up to 2048. Used with an
    /// accumulator of degree 512 it is refused before any load, whatever the
    /// length of the plane.
    #[cfg(target_arch = "aarch64")]
    #[test]
    #[should_panic(expected = "byte fold used at another ring degree")]
    fn byte_fold31_refuses_an_accumulator_of_another_degree() {
        let challenge = SparseChallenge {
            positions: (0..31u32).collect(),
            coeffs: vec![-1; 31].into(),
        };
        let fold = ByteFold31::new::<1024>(&challenge, 4).expect("a byte fold at degree 1024");
        let plane = vec![0i8; extended_len::<1024>()];
        let mut acc = [0i16; 512];
        fold.accumulate(&plane, &mut acc);
    }

    /// A plane shorter than three times the degree is refused before any
    /// load.
    #[cfg(target_arch = "aarch64")]
    #[test]
    #[should_panic(expected = "extended.len() >= 3 * self.degree")]
    fn byte_fold31_refuses_a_short_plane() {
        let challenge = SparseChallenge {
            positions: (0..31u32).collect(),
            coeffs: vec![-1; 31].into(),
        };
        let fold = ByteFold31::new::<1024>(&challenge, 4).expect("a byte fold at degree 1024");
        let plane = vec![0i8; 3 * 1024 - 1];
        let mut acc = [0i16; 1024];
        fold.accumulate(&plane, &mut acc);
    }

    /// The table boundaries: positions 0 and `D - 1`, single-sign and
    /// magnitude-two challenges up to 64 terms, and the largest degree whose
    /// extended plane the `u16` offsets address.
    #[test]
    fn shifted_windows_match_per_term_accumulation_at_boundaries() {
        const D: usize = 512;
        let sparse = |positions: Vec<u32>, coeffs: Vec<i8>| SparseChallenge {
            positions: positions.into(),
            coeffs: coeffs.into(),
        };
        let cases = [
            sparse(vec![0, D as u32 - 1, 255], vec![1, -2, -1]),
            sparse((0..41).map(|term| term * 12 + 5).collect(), vec![-1; 41]),
            sparse(
                (0..64).map(|term| term * 8 + 7).collect(),
                (0..64)
                    .map(|term| if term % 2 == 0 { 2 } else { -2 })
                    .collect(),
            ),
            sparse((0..64).map(|term| term * 8).collect(), vec![-2; 64]),
        ];
        for (seed, challenge) in cases.iter().enumerate() {
            check_boundaries::<D>(challenge, seed);
        }

        // 3 * 21,824 + 16 = 65,488 fits a u16 offset; 3 * 21,840 + 16 does not.
        const MAX_D: usize = 21_824;
        check_boundaries::<MAX_D>(
            &sparse(vec![0, MAX_D as u32 - 1, 10_000], vec![-2, 1, 2]),
            0,
        );
        assert!(ShiftedChallenge::new::<21_840>(&sparse(vec![0], vec![1]), 64).is_none());
    }

    #[test]
    fn shifted_challenge_rejects_large_coefficients_and_ragged_degrees() {
        let mut large = challenge(0);
        large.coeffs[3] = 3;
        assert!(ShiftedChallenge::new::<512>(&large, 64).is_none());
        let single = |position| SparseChallenge {
            positions: vec![position].into(),
            coeffs: vec![1].into(),
        };
        assert!(ShiftedChallenge::new::<24>(&single(1), 64).is_none());
        assert!(ShiftedChallenge::new::<16>(&single(16), 64).is_none());
    }

    /// Subring stride-4 challenges on binary, all-zero, all-one, and signed
    /// planes match both the per-term and portable kernels.
    #[test]
    fn shifted_windows_match_portable_and_scalar_on_stride4_binary_planes() {
        const D: usize = 512;
        let challenge = SparseChallenge {
            positions: (0..31u32).map(|k| (k * 4 * 5 + 4) % D as u32).collect(),
            coeffs: (0..31).map(|k| [1i8, -1, 2, -2][k % 4]).collect(),
        };
        let shifted = ShiftedChallenge::new::<D>(&challenge, 1).expect("stride-4 challenge");
        let mut scratch = ShiftScratch::<D>::new();
        let planes: [[i8; D]; 4] = [
            [0i8; D],
            [1i8; D],
            std::array::from_fn(|i| ((i * 17 + 3) & 1) as i8),
            std::array::from_fn(|i| if i % 7 == 0 { 1 } else { 0 }),
        ];
        let start: [i16; D] = std::array::from_fn(|i| (i as i16 * 5) % 41 - 20);
        for plane in &planes {
            let (mut scalar, mut portable, mut simd) = (start, start, start);
            sparse_mul_acc(plane, &challenge, &mut scalar);
            fill_extended(plane, &mut scratch.i16_plane, i16::from, |x| -i16::from(x));
            accumulate_portable(&scratch.i16_plane, &shifted, &mut portable);
            shifted_mul_acc(plane, &shifted, &mut scratch, &mut simd);
            assert_eq!(simd, scalar);
            assert_eq!(simd, portable);
        }
    }
}
