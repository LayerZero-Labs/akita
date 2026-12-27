//! Run-time selection of the x86-64 decompose-fold kernels.
//!
//! This module is compiled only in x86-64 builds that do not enable AVX2 at
//! compile time. A build that does enable it (`-C target-cpu=x86-64-v3`,
//! `-C target-cpu=native` on such a CPU) keeps the kernels its flags select,
//! inlined as before, and never reads the variable below.
//!
//! Four kernel groups are selected here, once per process:
//!
//! - the sparse products into `i32` of `kernels::decompose_fold_avx`;
//! - the windowed accumulation of `windowed_accum`;
//! - the shifted accumulation of `shifted_accum`, with its fused decode;
//! - the wide shifted accumulation into `i32` of `wide_shifted_accum`, which
//!   the fold plans only at a vector level, where it adds 8 (`avx2`) or 16
//!   (`avx512`) `i32` lanes per term.
//!
//! # `AKITA_DECOMPOSE_FOLD`
//!
//! | Value | Level |
//! |---|---|
//! | unset | `avx2` when the CPU reports AVX2 and `AKITA_SCALAR_NTT` is not `1`, else `portable` |
//! | `portable` | the per-term kernels of a build without AVX2 (what the default build ran before) |
//! | `avx2` | 16 `i16` lanes per gather; refused when the CPU lacks AVX2 |
//! | `avx512` | 32 `i16` lanes per gather; refused when the CPU lacks AVX2, AVX-512F or AVX-512BW |
//!
//! Any other value (the empty string and non-UTF-8 included), a level the CPU
//! lacks, and a vector level together with `AKITA_SCALAR_NTT=1` are refused:
//! the first selection panics with the variable, its value and the reason,
//! and so does every later one. Nothing falls back silently. The selection
//! is lazy, like the transform's: it happens at the first fold of a process,
//! so set the variable before that and use one process per value.
//! `AKITA_AVX512_NTT` does not change the fold's level. The sparse products
//! have no 512-bit form and use AVX2 at both vector levels.
//!
//! Every level adds the same terms to every output coefficient, with
//! wraparound under the caller's proven bound, so the folded integers are
//! the same at every level.
//!
//! The table of a challenge always has one entry per 16-coefficient window
//! in these builds. The 32-lane kernel reads every second entry: the offsets
//! of an even window address 32 contiguous lanes, by the layout of the plane
//! (`windowed_accum`: plane, negation, head; `shifted_accum`: `-x, x, -x`),
//! and it reads two windows of zeros at the padding offset. A ring degree
//! that is not a multiple of 32 is served by the 16-lane kernel.

use super::windowed_accum::{GATHER, WINDOW, WORD_OFFSETS};
use std::sync::OnceLock;

/// The variable that forces a level.
pub(super) const LEVEL_VARIABLE: &str = "AKITA_DECOMPOSE_FOLD";

// The tables of these builds step by one window.
const _: () = assert!(GATHER == WINDOW);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Level {
    Portable,
    Avx2,
    Avx512,
}

/// A selected level. Only this module builds one, and a vector level only
/// after the CPU reported every feature its kernels enable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Mode(Level);

impl Mode {
    /// Whether a vector level was selected.
    #[inline]
    pub(super) fn simd(self) -> bool {
        self.0 != Level::Portable
    }

    /// Whether the 32-lane level was selected.
    #[inline]
    pub(super) fn wide(self) -> bool {
        self.0 == Level::Avx512
    }
}

#[derive(Clone, Copy)]
struct Cpu {
    avx2: bool,
    /// AVX-512F and AVX-512BW.
    bw: bool,
}

fn select(cpu: Cpu, scalar: bool, forced: Option<&str>) -> Result<Level, &'static str> {
    let enabled = cpu.avx2 && !scalar;
    match forced {
        Some("portable") => Ok(Level::Portable),
        Some("avx2") if enabled => Ok(Level::Avx2),
        Some("avx512") if enabled && cpu.bw => Ok(Level::Avx512),
        Some("avx2" | "avx512") if scalar => {
            Err("a vector level conflicts with AKITA_SCALAR_NTT=1")
        }
        Some("avx2") => Err("avx2 requires AVX2"),
        Some("avx512") => Err("avx512 requires AVX2, AVX-512F and AVX-512BW"),
        Some(_) => Err("expected portable, avx2 or avx512"),
        None if enabled => Ok(Level::Avx2),
        None => Ok(Level::Portable),
    }
}

/// The level of this process: read once, then the same for every caller.
///
/// # Panics
///
/// When `AKITA_DECOMPOSE_FOLD` holds a value that is refused (module text).
#[inline]
pub(super) fn mode() -> Mode {
    static MODE: OnceLock<Result<Mode, &'static str>> = OnceLock::new();
    let selected = MODE.get_or_init(|| {
        let forced = std::env::var_os(LEVEL_VARIABLE);
        let forced = forced
            .as_deref()
            .map(|value| value.to_str().ok_or("expected UTF-8"))
            .transpose()?;
        let cpu = Cpu {
            avx2: std::is_x86_feature_detected!("avx2"),
            bw: std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512bw"),
        };
        let scalar = std::env::var("AKITA_SCALAR_NTT").as_deref() == Ok("1");
        select(cpu, scalar, forced).map(Mode)
    });
    match *selected {
        Ok(mode) => mode,
        Err(why) => panic!(
            "{LEVEL_VARIABLE}={:?}: {why}",
            std::env::var_os(LEVEL_VARIABLE).unwrap_or_default()
        ),
    }
}

/// The level when it is a vector level.
#[inline]
pub(super) fn vector_mode() -> Option<Mode> {
    let mode = mode();
    mode.simd().then_some(mode)
}

/// Whether the vector decompose-fold kernels run in this process.
#[inline]
pub(super) fn use_simd_decompose_fold() -> bool {
    mode().simd()
}

/// Return from the calling function through the named vector kernel when a
/// vector level is selected; fall through to the portable path otherwise.
macro_rules! return_if_vector {
    ($($kernel:ident)::+ ($($arg:expr),* $(,)?)) => {
        if let Some(mode) = $crate::sources::poly_helpers::fold_x86::vector_mode() {
            return $($kernel)::+(mode, $($arg),*);
        }
    };
}
pub(super) use return_if_vector;

/// Length of the extended plane `(-x, x, -x)` of a degree-`D` ring followed
/// by two windows of zeros, which either gather width can read whole.
pub(super) const fn extended_len<const D: usize>() -> usize {
    3 * D + 2 * WINDOW
}

/// A digit plane widened to `i16`, its negation and zeros, so one offset
/// selects the source and its sign, and padding offsets add nothing.
///
/// The offsets are those of `windowed_accum`'s signed plane, counted in
/// coefficients. `head` repeats the first window of the plane, so a
/// two-window read that starts in the last window of `negated` continues
/// with the opposite sign; `zero` is two windows for the 32-lane read.
#[repr(C, align(64))]
struct WidePlane<const D: usize> {
    plane: [i16; D],
    negated: [i16; D],
    head: [i16; WINDOW],
    zero: [i16; 2 * WINDOW],
}

// One body per lane width. The bodies are always inlined into the three
// entries below them, which are the only functions compiled for the level's
// features; no vector value crosses an entry.
macro_rules! kernel {
    ($name:ident, $isa:tt, $width:literal, $lanes:ty,
     $zero:ident, $load:ident, $add:ident, $store:ident) => {
        mod $name {
            use super::*;
            use std::arch::x86_64::*;

            /// Sum of all sources listed in `words`, in four independent
            /// running sums so the add chains overlap.
            ///
            /// # Safety
            ///
            /// The level's features are enabled where this is inlined, and
            /// every offset in `words` leaves the lane width of readable
            /// values at `sources + offset`.
            #[inline(always)]
            unsafe fn sum_sources(sources: *const i16, words: &[u64]) -> $lanes {
                let mut sums = [$zero(); WORD_OFFSETS];
                for &word in words {
                    for (slot, sum) in sums.iter_mut().enumerate() {
                        let offset = (word >> (16 * slot)) as u16 as usize;
                        *sum = $add(*sum, $load(sources.add(offset).cast()));
                    }
                }
                $add($add(sums[0], sums[1]), $add(sums[2], sums[3]))
            }

            /// Accumulate every output slice of the lane width from
            /// `sources`, reading the table entry of its first window.
            ///
            /// # Safety
            ///
            /// As [`sum_sources`] for every entry read; `acc.len()` is a
            /// multiple of the lane width and `words` holds one entry of
            /// `words_per_window >= once_words` words per window of `acc`.
            #[inline(always)]
            unsafe fn gather_body(
                sources: *const i16,
                words: &[u64],
                once_words: usize,
                words_per_window: usize,
                acc: &mut [i16],
            ) {
                #[cfg(test)]
                crate::sources::poly_helpers::dispatch_tests::record($width);
                let entries = words
                    .chunks_exact(words_per_window)
                    .step_by($width / WINDOW);
                for (acc_lanes, words) in acc.chunks_exact_mut($width).zip(entries) {
                    let (once, twice) = words.split_at(once_words);
                    let mut sum = sum_sources(sources, once);
                    if !twice.is_empty() {
                        let twice = sum_sources(sources, twice);
                        sum = $add(sum, $add(twice, twice));
                    }
                    let acc_lanes = acc_lanes.as_mut_ptr();
                    let old = $load(acc_lanes.cast_const().cast());
                    $store(acc_lanes.cast(), $add(old, sum));
                }
            }

            /// # Safety
            ///
            /// The CPU has the level's features; then as `gather_body`.
            #[target_feature(enable = $isa)]
            pub(super) unsafe fn gather(
                sources: *const i16,
                words: &[u64],
                once_words: usize,
                words_per_window: usize,
                acc: &mut [i16],
            ) {
                gather_body(sources, words, once_words, words_per_window, acc);
            }

            /// Widen the plane and gather it.
            ///
            /// # Safety
            ///
            /// The CPU has the level's features, and `words` is the table
            /// `WindowedChallenge::new::<D>` built, with `D` a multiple of
            /// the lane width.
            #[target_feature(enable = $isa)]
            pub(super) unsafe fn windowed<const D: usize>(
                digit_plane: &[i8; D],
                words: &[u64],
                once_words: usize,
                words_per_window: usize,
                acc: &mut [i16; D],
            ) {
                let mut wide = WidePlane {
                    plane: [0i16; D],
                    negated: [0i16; D],
                    head: [0i16; WINDOW],
                    zero: [0i16; 2 * WINDOW],
                };
                let widened = wide.plane.iter_mut().zip(&mut wide.negated);
                for ((plane, negated), &digit) in widened.zip(digit_plane) {
                    *plane = i16::from(digit);
                    *negated = -i16::from(digit);
                }
                wide.head.copy_from_slice(&wide.plane[..WINDOW]);
                let sources = (&raw const wide).cast::<i16>();
                gather_body(sources, words, once_words, words_per_window, acc);
            }

            /// The fused shifted path: decode into `tmp`, write the three
            /// `i16` planes of `ext` with the range scan, gather. The same
            /// statements, in the same order, as the block of
            /// `shifted_mul_acc_fused_i8` that a build with AVX2 compiles.
            ///
            /// # Safety
            ///
            /// The CPU has the level's features; `ext` has
            /// [`extended_len`]`::<D>()` values with zeros from `3 * D`;
            /// `words` is the table `ShiftedChallenge::new::<D>` built, with
            /// `D` a multiple of the lane width.
            #[allow(clippy::too_many_arguments)]
            #[target_feature(enable = $isa)]
            pub(super) unsafe fn fused<const D: usize>(
                tmp: &mut [i8; D],
                ext: &mut [i16],
                half: i64,
                words: &[u64],
                once_words: usize,
                words_per_window: usize,
                acc: &mut [i16; D],
                fill_neg_bits: impl FnOnce(&mut [i8; D]) -> Option<bool>,
                fill_raw: impl FnOnce(&mut [i8; D]) -> bool,
            ) -> bool {
                let (low_rest, _) = ext.split_at_mut(3 * D);
                let (low, rest) = low_rest.split_at_mut(D);
                let (middle, high) = rest.split_at_mut(D);

                if let Some(all_zero) = fill_neg_bits(tmp) {
                    if all_zero {
                        return true;
                    }
                    for (((l, m), h), &pos) in low.iter_mut().zip(middle).zip(high).zip(tmp.iter())
                    {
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
                gather_body(ext.as_ptr(), words, once_words, words_per_window, acc);
                true
            }
        }
    };
}

kernel!(
    avx2,
    "avx2",
    16,
    __m256i,
    _mm256_setzero_si256,
    _mm256_loadu_si256,
    _mm256_add_epi16,
    _mm256_storeu_si256
);
kernel!(
    avx512,
    "avx2,avx512f,avx512bw",
    32,
    __m512i,
    _mm512_setzero_si512,
    _mm512_loadu_si512,
    _mm512_add_epi16,
    _mm512_storeu_si512
);

/// Whether the 32-lane kernel serves a degree-`D` ring at `mode`.
#[inline]
fn wide<const D: usize>(mode: Mode) -> bool {
    mode.wide() && D.is_multiple_of(2 * WINDOW)
}

/// The checks every entry makes before it enters a kernel.
#[inline]
fn check_table<const D: usize>(
    mode: Mode,
    words: &[u64],
    once_words: usize,
    words_per_window: usize,
) {
    assert!(mode.simd() && D.is_multiple_of(WINDOW));
    assert!(once_words <= words_per_window);
    assert_eq!(words.len(), D / WINDOW * words_per_window);
}

/// Add `challenge * digit_plane` to `acc` through the windowed table `words`.
///
/// # Safety
///
/// `words` must be the table `WindowedChallenge::new::<D>` built: every
/// packed offset is that of a whole window of a [`WidePlane<D>`].
#[inline]
pub(super) unsafe fn windowed<const D: usize>(
    mode: Mode,
    digit_plane: &[i8; D],
    words: &[u64],
    once_words: usize,
    words_per_window: usize,
    acc: &mut [i16; D],
) {
    check_table::<D>(mode, words, once_words, words_per_window);
    // SAFETY: a vector `Mode` exists only after detection of its features,
    // and the 32-lane kernel only when `D` is a multiple of 32.
    if wide::<D>(mode) {
        avx512::windowed(digit_plane, words, once_words, words_per_window, acc);
    } else {
        avx2::windowed(digit_plane, words, once_words, words_per_window, acc);
    }
}

/// Add the shifted windows of the extended plane `ext` listed in `words`.
///
/// # Safety
///
/// `words` must be the table `ShiftedChallenge::new::<D>` built: every live
/// offset `o` has `o + D <= 3 * D`, and the padding offset is `3 * D`.
#[inline]
pub(super) unsafe fn gather_shifted<const D: usize>(
    mode: Mode,
    ext: &[i16],
    words: &[u64],
    once_words: usize,
    words_per_window: usize,
    acc: &mut [i16; D],
) {
    check_table::<D>(mode, words, once_words, words_per_window);
    assert_eq!(ext.len(), extended_len::<D>());
    // SAFETY: as in `windowed`; `ext` holds two windows past `3 * D`.
    if wide::<D>(mode) {
        avx512::gather(ext.as_ptr(), words, once_words, words_per_window, acc);
    } else {
        avx2::gather(ext.as_ptr(), words, once_words, words_per_window, acc);
    }
}

/// The fused shifted path (see the kernel's `fused`).
///
/// # Safety
///
/// As [`gather_shifted`]; the tail of `ext` from `3 * D` must be zeros.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) unsafe fn fused<const D: usize>(
    mode: Mode,
    tmp: &mut [i8; D],
    ext: &mut [i16],
    half: i64,
    words: &[u64],
    once_words: usize,
    words_per_window: usize,
    acc: &mut [i16; D],
    fill_neg_bits: impl FnOnce(&mut [i8; D]) -> Option<bool>,
    fill_raw: impl FnOnce(&mut [i8; D]) -> bool,
) -> bool {
    check_table::<D>(mode, words, once_words, words_per_window);
    assert_eq!(ext.len(), extended_len::<D>());
    // SAFETY: as in `gather_shifted`.
    if wide::<D>(mode) {
        avx512::fused(
            tmp,
            ext,
            half,
            words,
            once_words,
            words_per_window,
            acc,
            fill_neg_bits,
            fill_raw,
        )
    } else {
        avx2::fused(
            tmp,
            ext,
            half,
            words,
            once_words,
            words_per_window,
            acc,
            fill_neg_bits,
            fill_raw,
        )
    }
}

#[cfg(test)]
#[test]
fn selection_controls() {
    use Level::*;
    let full = Cpu {
        avx2: true,
        bw: true,
    };
    let v3 = Cpu { bw: false, ..full };
    let old = Cpu {
        avx2: false,
        ..full
    };
    assert_eq!(select(old, false, None), Ok(Portable));
    assert_eq!(select(v3, false, None), Ok(Avx2));
    assert_eq!(select(full, false, None), Ok(Avx2));
    assert_eq!(select(full, true, None), Ok(Portable));
    assert_eq!(select(full, false, Some("portable")), Ok(Portable));
    assert_eq!(select(full, true, Some("portable")), Ok(Portable));
    assert_eq!(select(old, false, Some("portable")), Ok(Portable));
    assert_eq!(select(full, false, Some("avx2")), Ok(Avx2));
    assert_eq!(select(v3, false, Some("avx2")), Ok(Avx2));
    assert_eq!(select(full, false, Some("avx512")), Ok(Avx512));
    assert!(select(old, false, Some("avx2")).is_err());
    assert!(select(old, false, Some("avx512")).is_err());
    assert!(select(v3, false, Some("avx512")).is_err());
    assert!(select(full, true, Some("avx2")).is_err());
    assert!(select(full, true, Some("avx512")).is_err());
    for refused in ["typo", "", "AVX2", "avx2 ", "1"] {
        assert!(select(full, false, Some(refused)).is_err());
    }
}
