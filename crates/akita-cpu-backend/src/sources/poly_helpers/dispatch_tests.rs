//! The kernels of the level this process selected against the per-term
//! kernels, on the same deterministic vectors. Run the file in a fresh
//! process for each forced level (`AKITA_DECOMPOSE_FOLD`); the `require_*`
//! tests fail, instead of passing on another level, when the level is not the
//! one they name.

use super::shifted_accum::{shifted_mul_acc, shifted_mul_acc_i16, shifts_windows};
use super::wide_shifted_accum::{wide_shifted_mul_acc, WideShiftedChallenge};
use super::windowed_accum::{gathers_windows, windowed_mul_acc, WindowedChallenge};
use super::*;
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::cell::Cell;

// The lane count of the last gather kernel entered on this test thread.
// Zero means that no vector gather was entered since the previous check.
thread_local! {
    static LANES: Cell<usize> = const { Cell::new(0) };
}

pub(crate) fn record(width: usize) {
    LANES.with(|lanes| lanes.set(width));
}

fn check_lanes(expected: usize) {
    LANES.with(|lanes| assert_eq!(lanes.replace(0), expected));
}

/// Lanes of the gather kernel a degree-`degree` ring gets at this level.
fn gather_lanes(degree: usize) -> usize {
    let mode = fold_x86::mode();
    assert_eq!(use_simd_decompose_fold(), mode.simd());
    assert_eq!(gathers_windows(), mode.simd());
    assert_eq!(shifts_windows(), mode.simd());
    if mode.wide() && degree.is_multiple_of(32) {
        32
    } else if mode.simd() {
        16
    } else {
        0
    }
}

const D: usize = 128;

fn challenge(positions: &[u32], coeffs: &[i8]) -> SparseChallenge {
    SparseChallenge {
        positions: positions.iter().copied().collect(),
        coeffs: coeffs.iter().copied().collect(),
    }
}

#[test]
fn sparse_dispatch_matches_scalar() {
    let mut rng = StdRng::seed_from_u64(0xd38);
    for _ in 0..24 {
        let mut bytes: [i8; D] = std::array::from_fn(|_| rng.gen());
        let mut words: [i16; D] = std::array::from_fn(|_| rng.gen());
        bytes[..3].copy_from_slice(&[i8::MIN, 0, i8::MAX]);
        words[..3].copy_from_slice(&[i16::MIN, 0, i16::MAX]);
        let pos = [0, 1, 17, 127, 63, rng.gen_range(64..127)];
        let start = [37i32; D];
        for coeffs in [
            [1, -1, 2, -2, 0, 1],
            [1, 1, 1, -1, -1, -1],
            [3, -2, 1, 2, 1, 1],
        ] {
            let c = challenge(&pos, &coeffs);
            let checked = ValidatedSparseChallenge::<D>::new(&c).unwrap();
            let (mut b, mut w) = (start, start);
            sparse_mul_acc_scalar(&bytes, &c, &mut b);
            sparse_mul_acc_i16_scalar(&words, &c, &mut w);
            let mut got = start;
            sparse_mul_acc(&bytes, checked, &mut got);
            assert_eq!(got, b);
            got = start;
            sparse_mul_acc_i16(&words, checked, &mut got);
            assert_eq!(got, w);

            if coeffs[3] == -1 {
                got = start;
                sparse_mul_acc_pm1(&bytes, &pos[..3], &pos[3..], &mut got);
                assert_eq!(got, b);
                got = start;
                sparse_mul_acc_i16_pm1(&words, &pos[..3], &pos[3..], &mut got);
                assert_eq!(got, w);
            }
        }
    }
}

fn windowed_case<const N: usize>(rng: &mut StdRng, positions: &[u32], coeffs: &[i8]) {
    let lanes = gather_lanes(N);
    let c = challenge(positions, coeffs);
    let table = WindowedChallenge::new::<N>(&c, I8DigitSpan::Full).unwrap();
    for trial in 0..24 {
        let mut plane: [i8; N] = std::array::from_fn(|_| rng.gen());
        plane[0] = i8::MIN;
        plane[N - 1] = i8::MAX;
        if trial == 0 {
            plane.fill(0);
        }
        let mut expected = [29i16; N];
        let mut got = expected;
        narrow_accum::sparse_mul_acc(&plane, &c, &mut expected);
        windowed_mul_acc(&plane, &table, &mut got);
        check_lanes(lanes);
        assert_eq!(got, expected);
    }
}

#[test]
fn windowed_dispatch_matches_terms() {
    let mut rng = StdRng::seed_from_u64(0xface38);
    let off = challenge(&[1], &[1]);
    assert!(WindowedChallenge::new::<D>(&off, I8DigitSpan::Full).is_none());
    windowed_case::<D>(&mut rng, &[0, 16, 48, 112, 80], &[1, -2, 2, -1, 1]);
    // Every shift, so that both halves of a 32-lane read cross each wrap.
    let all: Vec<u32> = (0..D as u32).step_by(16).collect();
    windowed_case::<D>(&mut rng, &all, &[1, -1, 2, -2, 1, 1, -1, -2]);
    // A degree that is a multiple of 16 and not of 32: the 16-lane kernel
    // at both vector levels.
    windowed_case::<48>(&mut rng, &[16, 32, 0], &[-1, 2, 1]);
}

fn shifted_case<const N: usize>(rng: &mut StdRng, positions: &[u32], coeffs: &[i8]) {
    let lanes = gather_lanes(N);
    let mut scratch = ShiftScratch::new();
    let c = challenge(positions, coeffs);
    let table = ShiftedChallenge::new::<N>(&c, 1024).unwrap();
    let bits = ShiftedChallenge::new::<N>(&c, 4).unwrap();
    for trial in 0..24 {
        let mut plane: [i8; N] = std::array::from_fn(|_| rng.gen());
        plane[0] = i8::MIN;
        plane[N - 1] = i8::MAX;
        let mut wide: [i16; N] = std::array::from_fn(|_| rng.gen_range(-1024..=1024));
        wide[..2].copy_from_slice(&[-1024, 1024]);
        let start = [13i16; N];
        let (mut expected, mut got) = (start, start);
        narrow_accum::sparse_mul_acc(&plane, &c, &mut expected);
        shifted_mul_acc(&plane, &table, &mut scratch, &mut got);
        check_lanes(lanes);
        assert_eq!(got, expected);

        let (mut expected, mut got) = (start, start);
        narrow_accum::sparse_mul_acc_i16(&wide, &c, &mut expected);
        shifted_mul_acc_i16(&wide, &table, &mut scratch, &mut got);
        check_lanes(lanes);
        assert_eq!(got, expected);

        for direct in [false, true] {
            let mut raw: [i8; N] = std::array::from_fn(|_| {
                if direct {
                    rng.gen_range(-1..=0)
                } else {
                    rng.gen_range(-4..=3)
                }
            });
            raw[0] = -1;
            if trial == 0 {
                raw.fill(0);
            }
            let (mut expected, mut got) = (start, start);
            narrow_accum::sparse_mul_acc(&raw, &c, &mut expected);
            assert!(shifted_mul_acc_fused_i8(
                &bits,
                &mut scratch,
                &mut got,
                4,
                |dst| {
                    if !direct {
                        return None;
                    }
                    *dst = raw.map(|x| -x);
                    Some(trial == 0)
                },
                |dst| {
                    assert!(!direct);
                    *dst = raw;
                    true
                },
            ));
            // An all-zero plane returns before any gather at a vector level;
            // the portable path of a default build has no vector gather.
            check_lanes(if trial == 0 { 0 } else { lanes });
            assert_eq!(got, expected);
        }
        // A digit outside `[-half, half)` is refused and nothing is added.
        let mut got = start;
        assert!(!shifted_mul_acc_fused_i8(
            &bits,
            &mut scratch,
            &mut got,
            4,
            |_| None,
            |dst| {
                dst.fill(4);
                true
            },
        ));
        check_lanes(0);
        assert_eq!(got, start);
    }
}

#[test]
fn shifted_dispatch_matches_terms() {
    let mut rng = StdRng::seed_from_u64(0x5a38);
    shifted_case::<D>(&mut rng, &[0, 1, 127, 17, 59], &[-2, 1, -1, 2, -1]);
    // The geometry of a subring-128 challenge in a degree-512 ring: 31 unit
    // terms at multiples of four.
    let positions: Vec<u32> = (0..31u32)
        .map(|term| (term * 52 + 8) % 512 / 4 * 4)
        .collect();
    let coeffs: Vec<i8> = (0..31)
        .map(|term| if term % 3 == 0 { -1 } else { 1 })
        .collect();
    shifted_case::<512>(&mut rng, &positions, &coeffs);
    // A multiple of 16 and not of 32: the 16-lane kernel at both levels.
    shifted_case::<48>(&mut rng, &[1, 47, 16], &[1, -2, -1]);
}

/// The wide shifted kernel against the scalar rotate-and-add fold, on `i16`
/// planes holding `i16::MIN` and on `i8` planes. The kernel's entry at this
/// level runs: AVX-512F, AVX2, or the baseline body at `portable`.
fn wide_shifted_case<const N: usize>(rng: &mut StdRng, positions: &[u32], coeffs: &[i8]) {
    let c = challenge(positions, coeffs);
    let words_table = WideShiftedChallenge::new::<N>(&c, 32_768).unwrap();
    let bytes_table = WideShiftedChallenge::new::<N>(&c, 128).unwrap();
    for _ in 0..24 {
        let mut words: [i16; N] = std::array::from_fn(|_| rng.gen());
        let mut bytes: [i8; N] = std::array::from_fn(|_| rng.gen());
        words[..3].copy_from_slice(&[i16::MIN, 0, i16::MAX]);
        bytes[..3].copy_from_slice(&[i8::MIN, 0, i8::MAX]);
        let start = [37i32; N];
        let (mut expected, mut got) = (start, start);
        sparse_mul_acc_i16_scalar(&words, &c, &mut expected);
        wide_shifted_mul_acc(&words, &words_table, &mut got);
        assert_eq!(got, expected);

        let (mut expected, mut got) = (start, start);
        sparse_mul_acc_scalar(&bytes, &c, &mut expected);
        wide_shifted_mul_acc(&bytes, &bytes_table, &mut got);
        assert_eq!(got, expected);
    }
}

#[test]
fn wide_shifted_dispatch_matches_scalar() {
    let mut rng = StdRng::seed_from_u64(0x3216);
    // `±2` terms at both ends and a zero term, in 64-coefficient strips.
    wide_shifted_case::<D>(&mut rng, &[0, 127, 1, 64, 5, 90], &[-2, 2, -1, 1, 0, -2]);
    // Strips of 32, 16 and 8 coefficients.
    wide_shifted_case::<56>(&mut rng, &[0, 55, 13, 40], &[2, -2, -1, 1]);
}

/// The control of the comparisons above: a gather that drops one table word
/// does not give the per-term sum, so the comparison can fail.
#[test]
fn comparison_fails_on_a_wrong_gather() {
    let c = challenge(&[0, 1, 127, 17, 59], &[-2, 1, -1, 2, -1]);
    let other = challenge(&[0, 1, 127, 17, 60], &[-2, 1, -1, 2, -1]);
    let table = ShiftedChallenge::new::<D>(&other, 4).unwrap();
    let mut scratch = ShiftScratch::new();
    let plane: [i8; D] = std::array::from_fn(|index| (index % 7) as i8 - 3);
    let (mut expected, mut got) = ([0i16; D], [0i16; D]);
    narrow_accum::sparse_mul_acc(&plane, &c, &mut expected);
    shifted_mul_acc(&plane, &table, &mut scratch, &mut got);
    LANES.with(|lanes| lanes.set(0));
    assert_ne!(got, expected);
}

// Explicit box gates. A wrong level or a refused capability must never turn
// a requested coverage run into a green skip.
fn require_lanes(lanes: usize) {
    assert_eq!(gather_lanes(D), lanes);
    sparse_dispatch_matches_scalar();
    windowed_dispatch_matches_terms();
    shifted_dispatch_matches_terms();
    wide_shifted_dispatch_matches_scalar();
}

#[test]
#[ignore = "run with AKITA_DECOMPOSE_FOLD=portable"]
fn require_portable() {
    require_lanes(0);
}

#[test]
#[ignore = "requires AVX2 and AKITA_DECOMPOSE_FOLD=avx2"]
fn require_avx2() {
    require_lanes(16);
}

#[test]
#[ignore = "requires AVX2, AVX-512F/BW and AKITA_DECOMPOSE_FOLD=avx512"]
fn require_avx512() {
    require_lanes(32);
}
