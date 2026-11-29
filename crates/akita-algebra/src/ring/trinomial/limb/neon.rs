//! Four signed 32-bit lanes; exact rounded-quotient twiddle multiplication.

use super::arithmetic::{Split, Twiddle};
use super::{TrinomialLimbDomain, TrinomialLimbSlots, DEGREE, LANES};
use std::arch::aarch64::*;

#[inline(always)]
unsafe fn mul(a: int32x4_t, w: int32x4_t, q: int32x4_t, p: int32x4_t) -> int32x4_t {
    // SAFETY: Register operations only. Centered twiddle quotients have
    // magnitude <=2^30, excluding the SQRDMULH saturating MIN*MIN case.
    // Wrapping low products recover the exact bounded signed remainder.
    // Assembly touches only registers. Early output constraints keep both
    // outputs distinct from every input: a must survive the first MUL.
    // The three instructions access no memory, stack, or condition flags.
    // The value equals `vmlsq_s32(vmulq_s32(a, w), vqrdmulhq_s32(a, q), p)`;
    // written with those intrinsics, the signed bit transform measured about
    // 8% slower on an Apple M4 Max, so the instruction order is fixed here.
    unsafe {
        let result;
        std::arch::asm!(
            "mul {result:v}.4s, {a:v}.4s, {w:v}.4s",
            "sqrdmulh {correction:v}.4s, {a:v}.4s, {q:v}.4s",
            "mls {result:v}.4s, {correction:v}.4s, {p:v}.4s",
            result = out(vreg) result,
            correction = out(vreg) _,
            a = in(vreg) a,
            w = in(vreg) w,
            q = in(vreg) q,
            p = in(vreg) p,
            options(pure, nomem, nostack, preserves_flags),
        );
        result
    }
}

#[inline(always)]
unsafe fn reduce_one(a: int32x4_t, quotient: int32x4_t, p: int32x4_t) -> int32x4_t {
    // SAFETY: Multiplication by the residue one uses the same exact rounded
    // quotient formula. The lazy B4 bound ensures the result lies in (-p,p).
    unsafe { vmlsq_s32(a, vqrdmulhq_s32(a, quotient), p) }
}

#[inline(always)]
unsafe fn center(a: int32x4_t, p: int32x4_t, half: int32x4_t) -> int32x4_t {
    // SAFETY: Input magnitude is strictly below p, so at most one correction
    // is needed; additions and subtractions fit signed 32-bit lanes.
    unsafe {
        let a = vsubq_s32(a, vandq_s32(vreinterpretq_s32_u32(vcgtq_s32(a, half)), p));
        vaddq_s32(
            a,
            vandq_s32(vreinterpretq_s32_u32(vcltq_s32(a, vnegq_s32(half))), p),
        )
    }
}

#[inline(always)]
unsafe fn weights(w: &[Twiddle; LANES], lane: usize) -> (int32x4_t, int32x4_t) {
    // SAFETY: lane is 0 or 4. Twiddle is repr(C), containing two i32 fields;
    // the size assertion proves no padding. The deinterleaving load reads
    // exactly four initialized value/quotient pairs inside the eight-element
    // array, producing one vector of each field.
    unsafe {
        let pair = vld2q_s32(w.as_ptr().add(lane).cast::<i32>());
        (pair.0, pair.1)
    }
}

struct ButterflyRegisters {
    omega: (int32x4_t, int32x4_t),
    one: (int32x4_t, int32x4_t),
    p: int32x4_t,
    half: int32x4_t,
    inverse: bool,
}

#[inline(always)]
unsafe fn row(
    ptr: *mut i32,
    offset: usize,
    step: usize,
    r: (int32x4_t, int32x4_t),
    r2: (int32x4_t, int32x4_t),
    registers: &ButterflyRegisters,
    normalize: bool,
) {
    // SAFETY: Caller supplies disjoint four-lane rows within the 648-value
    // array. Forward B4<5.67p<2^31 bounds all additions/subtractions;
    // inverse inputs are centered and its intermediates are <2p.
    unsafe {
        let ButterflyRegisters {
            omega,
            one,
            p,
            half,
            inverse,
        } = *registers;
        let a = vld1q_s32(ptr.add(offset));
        let mut b = vld1q_s32(ptr.add(offset + step));
        let mut c = vld1q_s32(ptr.add(offset + 2 * step));
        if !inverse {
            b = mul(b, r.0, r.1, p);
            c = mul(c, r2.0, r2.1, p);
        }
        let d = mul(vsubq_s32(b, c), omega.0, omega.1, p);
        let mut o0 = vaddq_s32(vaddq_s32(a, b), c);
        let mut o1 = vaddq_s32(vsubq_s32(a, c), d);
        let mut o2 = vsubq_s32(vsubq_s32(a, b), d);
        if inverse {
            o0 = center(reduce_one(o0, one.1, p), p, half);
            o1 = center(mul(o1, r.0, r.1, p), p, half);
            o2 = center(mul(o2, r2.0, r2.1, p), p, half);
        }
        if normalize && !inverse {
            o0 = reduce_one(o0, one.1, p);
            o1 = reduce_one(o1, one.1, p);
            o2 = reduce_one(o2, one.1, p);
        }
        vst1q_s32(ptr.add(offset), o0);
        vst1q_s32(ptr.add(offset + step), o1);
        vst1q_s32(ptr.add(offset + 2 * step), o2);
    }
}

pub(super) fn transform(
    domain: &TrinomialLimbDomain,
    values: &mut [i32; DEGREE],
    inverse: bool,
    skip_first: bool,
) {
    // SAFETY: NEON is statically available on this target. Each split covers disjoint eight-lane
    // rows inside the 648-value array, processed in two complete four-lane
    // halves. Twiddle loads are bounded by their eight-element arrays.
    unsafe {
        let p = vdupq_n_s32(domain.prime() as i32);
        let half = vdupq_n_s32((domain.prime() / 2) as i32);
        let w = if inverse {
            domain.inverse_omega
        } else {
            domain.omega
        };
        let omega = (vdupq_n_s32(w.value), vdupq_n_s32(w.quotient));
        let one = (
            vdupq_n_s32(domain.one.value),
            vdupq_n_s32(domain.one.quotient),
        );
        let registers = ButterflyRegisters {
            omega,
            one,
            p,
            half,
            inverse,
        };
        let ptr = values.as_mut_ptr();
        for index in usize::from(skip_first)..domain.splits.len() {
            let split: &Split = &domain.splits[if inverse {
                domain.splits.len() - 1 - index
            } else {
                index
            }];
            for lane in [0, 4] {
                let r = weights(if inverse { &split.ri } else { &split.r }, lane);
                let r2 = weights(if inverse { &split.ri2 } else { &split.r2 }, lane);
                let step = split.stride * LANES;
                if split.stride == 1 {
                    row(
                        ptr,
                        split.start * LANES + lane,
                        step,
                        r,
                        r2,
                        &registers,
                        true,
                    );
                } else {
                    for t in 0..split.stride {
                        row(
                            ptr,
                            (split.start + t) * LANES + lane,
                            step,
                            r,
                            r2,
                            &registers,
                            false,
                        );
                    }
                }
            }
        }
    }
}

pub(super) fn accumulate(sums: &mut [i64; DEGREE], lhs: &[i32; DEGREE], rhs: &[i32; DEGREE]) {
    // SAFETY: Complete four-lane loads are inside the input arrays; each
    // output pair is inside sums. The 128-product checkpoint proves that
    // signed 64-bit additions cannot overflow.
    unsafe {
        for offset in (0..DEGREE).step_by(4) {
            let a = vld1q_s32(lhs.as_ptr().add(offset));
            let b = vld1q_s32(rhs.as_ptr().add(offset));
            let ptr = sums.as_mut_ptr().add(offset);
            vst1q_s64(
                ptr,
                vmlal_s32(vld1q_s64(ptr), vget_low_s32(a), vget_low_s32(b)),
            );
            vst1q_s64(ptr.add(2), vmlal_high_s32(vld1q_s64(ptr.add(2)), a, b));
        }
    }
}

/// Retain both halves of a four-lane product across a checkpoint slice.
pub(super) fn accumulate_batch(
    sums: &mut [i64; DEGREE],
    lhs: &[TrinomialLimbSlots],
    rhs: &[TrinomialLimbSlots],
) {
    // SAFETY: Complete four-lane inputs and their two i64 output pairs are
    // inside their arrays. The caller splits the batch at 128-term
    // checkpoints, so the existing multiply-add arithmetic cannot overflow.
    unsafe {
        for offset in (0..DEGREE).step_by(4) {
            let ptr = sums.as_mut_ptr().add(offset);
            let mut low = vld1q_s64(ptr);
            let mut high = vld1q_s64(ptr.add(2));
            for (a, b) in lhs.iter().zip(rhs) {
                let a = vld1q_s32(a.values.as_ptr().add(offset));
                let b = vld1q_s32(b.values.as_ptr().add(offset));
                low = vmlal_s32(low, vget_low_s32(a), vget_low_s32(b));
                high = vmlal_high_s32(high, a, b);
            }
            vst1q_s64(ptr, low);
            vst1q_s64(ptr.add(2), high);
        }
    }
}

/// Accumulate two matrix rows against two source columns: `sums` are
/// `[row 0 column 0, row 0 column 1, row 1 column 0, row 1 column 1]`.
///
/// Each loaded matrix and source vector serves two products, and the eight
/// accumulator vectors of one offset are independent chains. The products
/// and their i64 sums are those of [`accumulate_batch`] on every pair. The
/// terms are those of the first matrix row; the caller validates the other
/// lengths (slicing below rejects shorter ones) and splits the terms at every
/// participant's 128-term checkpoint.
pub(super) fn accumulate_2x2(
    sums: [&mut [i64; DEGREE]; 4],
    matrix: [&[TrinomialLimbSlots]; 2],
    sources: [&[TrinomialLimbSlots]; 2],
) {
    let terms = matrix[0].len();
    let matrix = matrix.map(|row| &row[..terms]);
    let sources = sources.map(|column| &column[..terms]);
    // SAFETY: NEON is statically available on this target. Every row and
    // column slice holds exactly `terms` slots, so each pointer below stays in
    // its slice; each offset reads four complete lanes of a fixed 648-value
    // array and writes two complete i64 pairs of each sum. Splitting at
    // checkpoints keeps every sum in i64, as for the batch path.
    unsafe {
        let [s00, s01, s10, s11] = sums.map(|sum| sum.as_mut_ptr());
        let [matrix0, matrix1] = matrix.map(|row| row.as_ptr());
        let [source0, source1] = sources.map(|column| column.as_ptr());
        for offset in (0..DEGREE).step_by(4) {
            let mut s00l = vld1q_s64(s00.add(offset));
            let mut s00h = vld1q_s64(s00.add(offset + 2));
            let mut s01l = vld1q_s64(s01.add(offset));
            let mut s01h = vld1q_s64(s01.add(offset + 2));
            let mut s10l = vld1q_s64(s10.add(offset));
            let mut s10h = vld1q_s64(s10.add(offset + 2));
            let mut s11l = vld1q_s64(s11.add(offset));
            let mut s11h = vld1q_s64(s11.add(offset + 2));
            for term in 0..terms {
                let a = vld1q_s32((*matrix0.add(term)).values.as_ptr().add(offset));
                let b = vld1q_s32((*matrix1.add(term)).values.as_ptr().add(offset));
                let c = vld1q_s32((*source0.add(term)).values.as_ptr().add(offset));
                let d = vld1q_s32((*source1.add(term)).values.as_ptr().add(offset));
                let (al, bl) = (vget_low_s32(a), vget_low_s32(b));
                let (cl, dl) = (vget_low_s32(c), vget_low_s32(d));
                s00l = vmlal_s32(s00l, al, cl);
                s00h = vmlal_high_s32(s00h, a, c);
                s01l = vmlal_s32(s01l, al, dl);
                s01h = vmlal_high_s32(s01h, a, d);
                s10l = vmlal_s32(s10l, bl, cl);
                s10h = vmlal_high_s32(s10h, b, c);
                s11l = vmlal_s32(s11l, bl, dl);
                s11h = vmlal_high_s32(s11h, b, d);
            }
            vst1q_s64(s00.add(offset), s00l);
            vst1q_s64(s00.add(offset + 2), s00h);
            vst1q_s64(s01.add(offset), s01l);
            vst1q_s64(s01.add(offset + 2), s01h);
            vst1q_s64(s10.add(offset), s10l);
            vst1q_s64(s10.add(offset + 2), s10h);
            vst1q_s64(s11.add(offset), s11l);
            vst1q_s64(s11.add(offset + 2), s11h);
        }
    }
}

#[cfg(test)]
fn mul_lanes(arithmetic: super::arithmetic::Arithmetic, input: [i32; 4], w: Twiddle) -> [i32; 4] {
    let mut output = [0; 4];
    // SAFETY: NEON is statically available on this target; both arrays contain four initialized
    // lanes. The load/store cover their complete arrays and twiddles obey
    // the same centered quotient contract as the production transform.
    unsafe {
        let result = mul(
            vld1q_s32(input.as_ptr()),
            vdupq_n_s32(w.value),
            vdupq_n_s32(w.quotient),
            vdupq_n_s32(arithmetic.prime as i32),
        );
        vst1q_s32(output.as_mut_ptr(), result);
    }
    output
}

#[cfg(test)]
fn rounded_high_lanes(a: [i32; 4], b: [i32; 4]) -> [i32; 4] {
    let mut output = [0; 4];
    // SAFETY: NEON is statically available on this target; the complete four-lane loads and
    // store stay within the initialized input and output arrays.
    unsafe {
        vst1q_s32(
            output.as_mut_ptr(),
            vqrdmulhq_s32(vld1q_s32(a.as_ptr()), vld1q_s32(b.as_ptr())),
        );
    }
    output
}

#[cfg(test)]
mod tests {
    use super::super::arithmetic::{self, Arithmetic};
    use super::*;

    /// Slots at the coefficient extremes `±(p - 1)`, alternating, or mixed.
    fn extreme_slots(prime: u32, term: usize, lane: usize, scenario: usize) -> TrinomialLimbSlots {
        let bound = (prime - 1) as i32;
        TrinomialLimbSlots {
            prime,
            values: std::array::from_fn(|i| match scenario {
                0 => bound,
                1 => -bound,
                2 if (term + lane + i).is_multiple_of(2) => bound,
                2 => -bound,
                _ => [0, 1, -1, bound, -bound, bound / 2, -(bound / 2)]
                    [(i + 5 * term + 3 * lane) % 7],
            }),
        }
    }

    /// The 2x2 tile adds exactly the products of the four row/column pairs,
    /// from nonzero starting sums, up to a full 128-term checkpoint slice.
    #[test]
    fn neon_tiles_match_scalar_raw_checkpoint_bounded_sums() {
        for prime in TrinomialLimbDomain::ADMITTED_PRIMES {
            for count in [0, 1, 7, 8, 127, 128] {
                for scenario in 0..4 {
                    let matrix: [Vec<_>; 2] = std::array::from_fn(|row| {
                        (0..count)
                            .map(|term| extreme_slots(prime, term, row, scenario))
                            .collect()
                    });
                    let sources: [Vec<_>; 2] = std::array::from_fn(|column| {
                        (0..count + 3)
                            .map(|term| {
                                extreme_slots(prime, term, column + 2, (scenario + column) % 4)
                            })
                            .collect()
                    });
                    let initial: [[i64; DEGREE]; 4] = std::array::from_fn(|cell| {
                        std::array::from_fn(|i| {
                            let half = i64::from(prime / 2);
                            if (cell + i).is_multiple_of(2) {
                                half
                            } else {
                                -half
                            }
                        })
                    });
                    let mut expected = initial;
                    for (row, matrix) in matrix.iter().enumerate() {
                        for (column, source) in sources.iter().enumerate() {
                            for (a, b) in matrix.iter().zip(source) {
                                for ((sum, &a), &b) in expected[2 * row + column]
                                    .iter_mut()
                                    .zip(&a.values)
                                    .zip(&b.values)
                                {
                                    *sum += i64::from(a) * i64::from(b);
                                }
                            }
                        }
                    }
                    let mut actual = initial;
                    accumulate_2x2(
                        actual.each_mut(),
                        [matrix[0].as_slice(), matrix[1].as_slice()],
                        [sources[0].as_slice(), sources[1].as_slice()],
                    );
                    assert_eq!(
                        actual, expected,
                        "prime={prime} count={count} scenario={scenario}"
                    );
                }
            }
        }
    }

    #[test]
    fn neon_constant_products_match_i128_at_lane_and_lazy_extremes() {
        for p in TrinomialLimbDomain::ADMITTED_PRIMES {
            let arithmetic = Arithmetic { prime: p };
            let bounds = arithmetic::forward_bounds(p);
            let mut operands = vec![i32::MIN, i32::MAX, -1, 0, 1];
            for bound in bounds {
                operands.extend([bound as i32, -(bound as i32)]);
            }
            let half = (p / 2) as i32;
            for weight in [-half, -1, 0, 1, half] {
                let twiddle = Twiddle::new(arithmetic, weight);
                let expected_quotient = (i128::from(weight) * (1i128 << 31) + i128::from(p / 2))
                    .div_euclid(i128::from(p));
                assert_eq!(i128::from(twiddle.quotient), expected_quotient);
                for offset in (0..operands.len()).step_by(4) {
                    let lanes =
                        std::array::from_fn(|lane| operands[(offset + lane) % operands.len()]);
                    let result = mul_lanes(arithmetic, lanes, twiddle);
                    for (a, actual) in lanes.into_iter().zip(result) {
                        let quotient = (i128::from(a) * expected_quotient + (1i128 << 30)) >> 31;
                        let expected =
                            i128::from(a) * i128::from(weight) - quotient * i128::from(p);
                        assert_eq!(i128::from(actual), expected);
                        assert_eq!(actual, arithmetic.mul(a, twiddle));
                        assert!(
                            i64::from(actual).abs()
                                <= arithmetic::multiply_bound(p, i64::from(a).abs())
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn neon_rounded_high_matches_i128_including_saturation() {
        let extrema = [i32::MIN, i32::MAX, -(1 << 30), 1 << 30, -1, 0, 1];
        for a in extrema {
            for offset in 0..extrema.len() {
                let b = std::array::from_fn(|lane| extrema[(offset + lane) % extrema.len()]);
                let result = rounded_high_lanes([a; 4], b);
                for (b, actual) in b.into_iter().zip(result) {
                    let expected = ((i128::from(a) * i128::from(b) + (1i128 << 30)) >> 31)
                        .clamp(i128::from(i32::MIN), i128::from(i32::MAX));
                    assert_eq!(i128::from(actual), expected);
                    assert_eq!(actual, arithmetic::sqrdmulh(a, b));
                }
            }
        }
    }
}
