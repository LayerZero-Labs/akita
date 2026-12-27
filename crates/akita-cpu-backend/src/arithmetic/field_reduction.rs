use crate::opaque::RecursiveWitnessFlat;
use crate::sources::packed_digits::PackedSignedDigits;
use crate::sources::witness_coeffs::{CoeffExtrema, CoeffKernel, CoeffView, WitnessCoeffs};
use akita_error::{checked, AkitaError};
use akita_types::SubfieldParams;
use jolt_field::{ExtField, Field};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Avoid Rayon scheduling for the short witnesses of the deep fold levels,
/// where one serial pass is cheaper.
#[cfg(feature = "parallel")]
const PARALLEL_TENSOR_PACK_THRESHOLD: usize = 1 << 16;
/// Output rings packed by one parallel task.
#[cfg(feature = "parallel")]
const TENSOR_PACK_RINGS_PER_TASK: usize = 64;

fn tensor_extension_split<F, E>(context: &'static str) -> Result<(usize, usize), AkitaError>
where
    F: Field,
    E: ExtField<F>,
{
    let split_bits = E::DEGREE.trailing_zeros() as usize;
    let width = checked::pow2(split_bits)
        .ok_or_else(|| AkitaError::InvalidInput("tensor extension width overflow".to_string()))?;
    if width != E::DEGREE || !E::DEGREE.is_power_of_two() {
        return Err(AkitaError::InvalidInput(format!(
            "tensor extension {context} requires power-of-two extension degree"
        )));
    }
    Ok((split_bits, width))
}

/// Pack a logical recursive witness into the canonical tensor extension
/// ring-subfield layout.
pub(crate) fn tensor_pack_recursive_witness<F, E, const D: usize>(
    logical_w: &RecursiveWitnessFlat,
) -> Result<RecursiveWitnessFlat, AkitaError>
where
    F: Field,
    E: ExtField<F>,
{
    let (_split_bits, width) = tensor_extension_split::<F, E>("packing")?;
    let coeffs = logical_w.coeffs().dispatch(TensorPack::<D> {
        extension_degree: E::DEGREE,
        width,
    })?;
    RecursiveWitnessFlat::from_tensor_packed_coeffs(coeffs, logical_w.live_coeff_len())?
        .align_for_commitment_ring_dim(D)
}

/// Tensor-subfield projection of one witness store under ring dimension `D`.
struct TensorPack<const D: usize> {
    extension_degree: usize,
    width: usize,
}

impl<const D: usize> CoeffKernel for TensorPack<D> {
    type Output = Result<WitnessCoeffs, AkitaError>;

    fn run<S: CoeffView>(self, view: S) -> Self::Output {
        if self.width == 0 || self.width > self.extension_degree {
            return Err(AkitaError::InvalidInput(
                "tensor pack width must be in 1..=extension_degree".to_string(),
            ));
        }
        if self.extension_degree == 1 {
            if self.width != 1 {
                return Err(AkitaError::InvalidInput(
                    "degree-one tensor pack must have width 1".to_string(),
                ));
            }
            return Ok(S::store(view.iter().collect()));
        }
        let len = view.len();
        if !len.is_multiple_of(self.width) {
            return Err(AkitaError::InvalidSize {
                expected: self.width,
                actual: len,
            });
        }
        if self.width != self.extension_degree {
            return Err(AkitaError::InvalidInput(
                "tensor pack requires full width equal to extension degree".to_string(),
            ));
        }
        if D == 64 && self.extension_degree == 2 && view.extrema().fits_balanced_log_basis(7) {
            if let Some(packed) = view.try_map_packed_64(quadratic_64_ring) {
                return packed;
            }
        }
        match self.extension_degree {
            2 => pack_view::<S, D, 2>(view),
            4 => pack_view::<S, D, 4>(view),
            8 => pack_view::<S, D, 8>(view),
            _ => Err(AkitaError::InvalidInput(format!(
                "unsupported ring-subfield extension degree {}",
                self.extension_degree
            ))),
        }
    }
}

fn pack_view<S: CoeffView, const D: usize, const K: usize>(
    view: S,
) -> Result<WitnessCoeffs, AkitaError> {
    SubfieldParams::<D, K>::new()?;
    let len = view.len();
    let num_rings = len.div_ceil(D);
    let output_len = checked::product([num_rings, D])
        .ok_or_else(|| AkitaError::InvalidInput("tensor packed witness length overflow".into()))?;
    if output_len == 0 {
        return Ok(WitnessCoeffs::Packed(
            PackedSignedDigits::from_i8_digits_auto(Vec::new()),
        ));
    }
    let extrema = view.extrema();
    if extrema.fits_balanced_log_basis(7) {
        return pack_view_i8::<S, D, K>(view, len, output_len);
    }
    if extrema.fits_balanced_log_basis(15) {
        return pack_view_i16_unchecked::<S, D, K>(view, len, output_len);
    }
    pack_view_i16_checked::<S, D, K>(view, len, output_len)
}

#[inline(always)]
fn read_ring<S: CoeffView, const D: usize>(
    view: S,
    len: usize,
    ring_index: usize,
) -> Result<[S::Coeff; D], AkitaError> {
    let mut src = [S::Coeff::default(); D];
    let start = ring_index * D;
    let live = (len - start).min(D);
    view.read_range(start, &mut src[..live])?;
    Ok(src)
}

fn pack_view_i8<S: CoeffView, const D: usize, const K: usize>(
    view: S,
    len: usize,
    output_len: usize,
) -> Result<WitnessCoeffs, AkitaError> {
    let mut packed = vec![0i8; output_len];
    let pack_run = |(start_ring, out): (usize, &mut [[i8; D]])| -> Result<(), AkitaError> {
        for (offset, dst) in out.iter_mut().enumerate() {
            let src = read_ring::<S, D>(view, len, start_ring + offset)?;
            pack_ring_i8::<S::Coeff, D, K>(&src, dst);
        }
        Ok(())
    };
    let (rings, _) = packed.as_chunks_mut::<D>();
    #[cfg(feature = "parallel")]
    {
        let task_digits = D.saturating_mul(TENSOR_PACK_RINGS_PER_TASK);
        if len >= PARALLEL_TENSOR_PACK_THRESHOLD && len > task_digits {
            rings
                .par_chunks_mut(TENSOR_PACK_RINGS_PER_TASK)
                .enumerate()
                .try_for_each(|(task, chunk)| {
                    pack_run((task * TENSOR_PACK_RINGS_PER_TASK, chunk))
                })?;
            return Ok(WitnessCoeffs::Packed(
                PackedSignedDigits::from_i8_digits_auto(packed),
            ));
        }
    }
    pack_run((0, rings))?;
    Ok(WitnessCoeffs::Packed(
        PackedSignedDigits::from_i8_digits_auto(packed),
    ))
}

fn pack_view_i16_unchecked<S: CoeffView, const D: usize, const K: usize>(
    view: S,
    len: usize,
    output_len: usize,
) -> Result<WitnessCoeffs, AkitaError> {
    let mut packed = vec![0i16; output_len];
    let pack_run = |(start_ring, out): (usize, &mut [[i16; D]])| -> Result<(i16, i16), AkitaError> {
        let (mut min, mut max) = (0i16, 0i16);
        for (offset, dst) in out.iter_mut().enumerate() {
            let src = read_ring::<S, D>(view, len, start_ring + offset)?;
            let (rmin, rmax) = pack_ring_i16_unchecked::<S::Coeff, D, K>(&src, dst);
            min = min.min(rmin);
            max = max.max(rmax);
        }
        Ok((min, max))
    };
    let (rings, _) = packed.as_chunks_mut::<D>();
    #[cfg(feature = "parallel")]
    let (min, max) = {
        let task_digits = D.saturating_mul(TENSOR_PACK_RINGS_PER_TASK);
        if len >= PARALLEL_TENSOR_PACK_THRESHOLD && len > task_digits {
            rings
                .par_chunks_mut(TENSOR_PACK_RINGS_PER_TASK)
                .enumerate()
                .map(|(task, chunk)| pack_run((task * TENSOR_PACK_RINGS_PER_TASK, chunk)))
                .try_reduce(
                    || (0i16, 0i16),
                    |(a_min, a_max), (b_min, b_max)| Ok((a_min.min(b_min), a_max.max(b_max))),
                )?
        } else {
            pack_run((0, rings))?
        }
    };
    #[cfg(not(feature = "parallel"))]
    let (min, max) = pack_run((0, rings))?;
    Ok(WitnessCoeffs::from_i16_coeffs_with_extrema(
        packed,
        CoeffExtrema::from_min_max(min, max),
    ))
}

fn pack_view_i16_checked<S: CoeffView, const D: usize, const K: usize>(
    view: S,
    len: usize,
    output_len: usize,
) -> Result<WitnessCoeffs, AkitaError> {
    let mut packed = vec![0i16; output_len];
    let pack_run = |(start_ring, out): (usize, &mut [[i16; D]])| -> Result<(i16, i16), AkitaError> {
        let (mut min, mut max) = (0i16, 0i16);
        let mut overflow = 0i32;
        for (offset, dst) in out.iter_mut().enumerate() {
            let src = read_ring::<S, D>(view, len, start_ring + offset)?;
            let (rmin, rmax, ring_overflow) = pack_ring_i16_checked::<S::Coeff, D, K>(&src, dst);
            min = min.min(rmin);
            max = max.max(rmax);
            overflow |= ring_overflow;
        }
        if overflow != 0 {
            return Err(AkitaError::InvalidInput(
                "packed tensor digit overflow".to_string(),
            ));
        }
        Ok((min, max))
    };
    let (rings, _) = packed.as_chunks_mut::<D>();
    #[cfg(feature = "parallel")]
    let (min, max) = {
        let task_digits = D.saturating_mul(TENSOR_PACK_RINGS_PER_TASK);
        if len >= PARALLEL_TENSOR_PACK_THRESHOLD && len > task_digits {
            rings
                .par_chunks_mut(TENSOR_PACK_RINGS_PER_TASK)
                .enumerate()
                .map(|(task, chunk)| pack_run((task * TENSOR_PACK_RINGS_PER_TASK, chunk)))
                .try_reduce(
                    || (0i16, 0i16),
                    |(a_min, a_max), (b_min, b_max)| Ok((a_min.min(b_min), a_max.max(b_max))),
                )?
        } else {
            pack_run((0, rings))?
        }
    };
    #[cfg(not(feature = "parallel"))]
    let (min, max) = pack_run((0, rings))?;
    Ok(WitnessCoeffs::from_i16_coeffs_with_extrema(
        packed,
        CoeffExtrema::from_min_max(min, max),
    ))
}

#[inline(always)]
fn pack_ring_i8<C: Copy + Into<i16>, const D: usize, const K: usize>(
    src: &[C; D],
    dst: &mut [i8; D],
) {
    let step = D / (2 * K);
    let (low, high) = src.split_at(D / 2);
    if K == 2 {
        let (q0, rest) = dst.split_at_mut(step);
        let (q1, rest) = rest.split_at_mut(step);
        let (q2, q3) = rest.split_at_mut(step);
        for (((((o0, o1), o2), o3), x), y) in q0
            .iter_mut()
            .zip(q1)
            .zip(q2)
            .zip(q3)
            .zip(low.chunks_exact(2))
            .zip(high.chunks_exact(2))
        {
            let a = x[0].into() as i8;
            let b = x[1].into() as i8;
            let c = y[0].into() as i8;
            let d = y[1].into() as i8;
            *o0 = a;
            *o1 = b.wrapping_add(d);
            *o2 = c;
            *o3 = d.wrapping_sub(b);
        }
        return;
    }
    for (r, (lo, hi)) in low.chunks_exact(K).zip(high.chunks_exact(K)).enumerate() {
        dst[r] = lo[0].into() as i8;
        dst[K * step + r] = hi[0].into() as i8;
        for j in 1..K {
            let b = lo[j].into() as i8;
            let d = hi[K - j].into() as i8;
            dst[j * step + r] = b.wrapping_add(d);
            dst[(2 * K - j) * step + r] = d.wrapping_sub(b);
        }
    }
}

/// Inputs in `[-16384, 16383]` keep every `b + d` and `d - b` inside `i16`.
#[inline(always)]
fn pack_ring_i16_unchecked<C: Copy + Into<i16>, const D: usize, const K: usize>(
    src: &[C; D],
    dst: &mut [i16; D],
) -> (i16, i16) {
    let step = D / (2 * K);
    let (low, high) = src.split_at(D / 2);
    let (mut min, mut max) = (0i16, 0i16);
    if K == 2 {
        let (q0, rest) = dst.split_at_mut(step);
        let (q1, rest) = rest.split_at_mut(step);
        let (q2, q3) = rest.split_at_mut(step);
        for (((((o0, o1), o2), o3), x), y) in q0
            .iter_mut()
            .zip(q1)
            .zip(q2)
            .zip(q3)
            .zip(low.chunks_exact(2))
            .zip(high.chunks_exact(2))
        {
            let a = x[0].into();
            let b = x[1].into();
            let c = y[0].into();
            let d = y[1].into();
            let sum = b.wrapping_add(d);
            let diff = d.wrapping_sub(b);
            *o0 = a;
            *o1 = sum;
            *o2 = c;
            *o3 = diff;
            min = min.min(a).min(sum).min(c).min(diff);
            max = max.max(a).max(sum).max(c).max(diff);
        }
        return (min, max);
    }
    for (r, (lo, hi)) in low.chunks_exact(K).zip(high.chunks_exact(K)).enumerate() {
        let a = lo[0].into();
        let c = hi[0].into();
        dst[r] = a;
        dst[K * step + r] = c;
        min = min.min(a).min(c);
        max = max.max(a).max(c);
        for j in 1..K {
            let b = lo[j].into();
            let d = hi[K - j].into();
            let sum = b.wrapping_add(d);
            let diff = d.wrapping_sub(b);
            dst[j * step + r] = sum;
            dst[(2 * K - j) * step + r] = diff;
            min = min.min(sum).min(diff);
            max = max.max(sum).max(diff);
        }
    }
    (min, max)
}

#[inline(always)]
fn pack_ring_i16_checked<C: Copy + Into<i16>, const D: usize, const K: usize>(
    src: &[C; D],
    dst: &mut [i16; D],
) -> (i16, i16, i32) {
    let step = D / (2 * K);
    let (low, high) = src.split_at(D / 2);
    let (mut min, mut max) = (0i16, 0i16);
    let mut overflow = 0i32;
    if K == 2 {
        let (q0, rest) = dst.split_at_mut(step);
        let (q1, rest) = rest.split_at_mut(step);
        let (q2, q3) = rest.split_at_mut(step);
        for (((((o0, o1), o2), o3), x), y) in q0
            .iter_mut()
            .zip(q1)
            .zip(q2)
            .zip(q3)
            .zip(low.chunks_exact(2))
            .zip(high.chunks_exact(2))
        {
            let a = x[0].into();
            let b = i32::from(x[1].into());
            let c = y[0].into();
            let d = i32::from(y[1].into());
            let sum = b + d;
            let diff = d - b;
            let sum_i16 = sum as i16;
            let diff_i16 = diff as i16;
            overflow |= (sum ^ i32::from(sum_i16)) | (diff ^ i32::from(diff_i16));
            *o0 = a;
            *o1 = sum_i16;
            *o2 = c;
            *o3 = diff_i16;
            min = min.min(a).min(sum_i16).min(c).min(diff_i16);
            max = max.max(a).max(sum_i16).max(c).max(diff_i16);
        }
        return (min, max, overflow);
    }
    for (r, (lo, hi)) in low.chunks_exact(K).zip(high.chunks_exact(K)).enumerate() {
        let a = lo[0].into();
        let c = hi[0].into();
        dst[r] = a;
        dst[K * step + r] = c;
        min = min.min(a).min(c);
        max = max.max(a).max(c);
        for j in 1..K {
            let b = i32::from(lo[j].into());
            let d = i32::from(hi[K - j].into());
            let sum = b + d;
            let diff = d - b;
            let sum_i16 = sum as i16;
            let diff_i16 = diff as i16;
            overflow |= (sum ^ i32::from(sum_i16)) | (diff ^ i32::from(diff_i16));
            dst[j * step + r] = sum_i16;
            dst[(2 * K - j) * step + r] = diff_i16;
            min = min.min(sum_i16).min(diff_i16);
            max = max.max(sum_i16).max(diff_i16);
        }
    }
    (min, max, overflow)
}

// For a fixed quarter-lane j, let (a,b) and (c,d) be the two head
// pairs separated by half a ring. The four physical quarters of psi are
// (a, b+d, c, d-b). Inputs in [-64,63] make the sum and difference exact
// signed bytes, including -128.
fn quadratic_64_ring(source: &[i8; 64]) -> [i8; 64] {
    let mut ring = [0; 64];
    let (low, high) = source.split_at(32);
    for (j, (x, y)) in low.chunks_exact(2).zip(high.chunks_exact(2)).enumerate() {
        ring[j] = x[0];
        ring[j + 16] = x[1] + y[1];
        ring[j + 32] = y[0];
        ring[j + 48] = y[1] - x[1];
    }
    ring
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sources::witness_coeffs::I16CoeffView;
    use jolt_field::{Ext2, FpExt4, Prime32Offset99, Prime64Offset59};

    fn unpack_i16(coeffs: &WitnessCoeffs) -> Vec<i16> {
        match coeffs {
            WitnessCoeffs::Packed(digits) => digits.iter().map(i16::from).collect(),
            WitnessCoeffs::I16(cells) => cells.view().iter().collect(),
        }
    }

    #[test]
    fn recursive_tensor_pack_rejects_non_divisible_digit_count() {
        type F = Prime32Offset99;
        type E = FpExt4<F>;
        const D: usize = 32;
        let witness = RecursiveWitnessFlat::from_i8_digits(vec![1, 2, 3]);

        let err = tensor_pack_recursive_witness::<F, E, D>(&witness).unwrap_err();
        assert!(matches!(
            err,
            AkitaError::InvalidSize {
                expected: 4,
                actual: 3
            }
        ));
    }

    #[test]
    fn recursive_tensor_pack_preserves_logical_live_length() {
        type F = Prime32Offset99;
        type E = FpExt4<F>;
        const D: usize = 128;
        let logical_len = D + <E as ExtField<F>>::DEGREE;
        let witness = RecursiveWitnessFlat::from_i8_digits(vec![1; logical_len]);

        let packed = tensor_pack_recursive_witness::<F, E, D>(&witness).unwrap();

        assert_eq!(packed.live_coeff_len(), logical_len);
        assert_eq!(packed.to_i8_digits().len(), 2 * D);
        assert_eq!(packed.committed_coeff_len().unwrap(), 2 * D);
    }

    #[test]
    fn tensor_packed_extrema_in_physical_tail_are_admitted() {
        type F = Prime32Offset99;
        type E = FpExt4<F>;
        const D: usize = 128;
        let logical_len = D + <E as ExtField<F>>::DEGREE;
        let mut digits = vec![0; logical_len];
        digits[D + 1] = 3;
        let witness = RecursiveWitnessFlat::from_i8_digits(digits);
        let packed = tensor_pack_recursive_witness::<F, E, D>(&witness).unwrap();
        let stored = packed.to_i8_digits();
        assert!(stored[logical_len..].contains(&3));
        let digits = packed.coeffs().packed().unwrap();
        let bounds = digits.bounds();

        crate::sources::packed_digits::PackedSignedDigitView::from_encoded(
            digits.encoded_bytes(),
            packed.live_coeff_len(),
            stored.len(),
            packed.committed_coeff_len().unwrap(),
            digits.bit_width(),
            bounds.negative_abs_max(),
            bounds.positive_max(),
        )
        .unwrap();
    }

    #[test]
    fn quadratic_64_tensor_pack_matches_canonical_embedding() {
        type F = Prime64Offset59;
        type E = Ext2<F>;
        use rand::{rngs::StdRng, Rng, SeedableRng};
        let mut rng = StdRng::seed_from_u64(0xac72);
        for len in [0, 2, 32, 62, 64, 66, 8194, 65538] {
            let mut digits: Vec<i8> = (0..len).map(|_| rng.gen_range(-64..=63)).collect();
            if len >= 64 {
                digits[1] = -64;
                digits[33] = -64;
                digits[3] = -64;
                digits[35] = 63;
            }
            let witness = RecursiveWitnessFlat::from_i8_digits(digits.clone());
            let reference_i16 = tensor_pack_reference_i16::<64>(
                &digits.into_iter().map(i16::from).collect::<Vec<_>>(),
                2,
            );
            let reference = PackedSignedDigits::from_i8_digits_auto(
                reference_i16
                    .into_iter()
                    .map(|v| i8::try_from(v).expect("reference fits i8"))
                    .collect(),
            );
            let result = tensor_pack_recursive_witness::<F, E, 64>(&witness);
            if len == 0 {
                assert!(result.is_err());
                continue;
            }
            let result = result.unwrap();
            let got = result.coeffs().packed().unwrap();
            assert_eq!(got.encoded_bytes(), reference.encoded_bytes());
            assert_eq!(got.bit_width(), reference.bit_width());
            assert_eq!(got.bounds(), reference.bounds());
        }
        let mut sparse = vec![0i8; 65536];
        sparse[0] = -4;
        let source = RecursiveWitnessFlat::from_i8_digits(sparse);
        let narrow = tensor_pack_recursive_witness::<F, E, 64>(&source).unwrap();
        assert_eq!(narrow.coeffs().packed().unwrap().bit_width(), 3);
        assert_eq!(
            narrow.coeffs().packed().unwrap().encoded_bytes(),
            source.coeffs().packed().unwrap().encoded_bytes()
        );
        let mut promoted = vec![0i8; 64];
        promoted[1] = 100;
        promoted[33] = 100;
        let wide = tensor_pack_recursive_witness::<F, E, 64>(
            &RecursiveWitnessFlat::from_i8_digits(promoted),
        )
        .unwrap();
        let wide_vals = unpack_i16(wide.coeffs());
        assert!(matches!(wide.coeffs(), WitnessCoeffs::I16(_)));
        assert_eq!(wide_vals[16], 200);
        assert_eq!(wide_vals[48], 0);
        let mut overflow = vec![0i16; 64];
        overflow[1] = 20_000;
        overflow[33] = 20_000;
        assert!(
            tensor_pack_recursive_witness::<F, E, 64>(&RecursiveWitnessFlat::from_i16_coeffs(
                overflow
            ))
            .is_err()
        );
    }

    /// The full-width layout written one ring at a time from its definition.
    fn tensor_pack_reference_i16<const D: usize>(cells: &[i16], degree: usize) -> Vec<i16> {
        let step = D / (2 * degree);
        let mut packed = vec![0i32; cells.len().div_ceil(D) * D];
        for (ring, source) in packed.chunks_mut(D).zip(cells.chunks(D)) {
            for (slot, coordinates) in source.chunks(degree).enumerate() {
                let lower = slot < step;
                let shift = if lower { slot } else { slot - step + D / 2 };
                ring[shift] += i32::from(coordinates[0]);
                for (j, &coordinate) in coordinates.iter().enumerate().skip(1) {
                    let c = i32::from(coordinate);
                    ring[shift + j * step] += c;
                    if lower {
                        ring[shift + D - j * step] -= c;
                    } else {
                        ring[shift - j * step] += c;
                    }
                }
            }
        }
        packed
            .into_iter()
            .map(|v| i16::try_from(v).expect("reference fits i16"))
            .collect()
    }

    const PACK_D: usize = 64;
    const PACK_GUARD: usize = 1 << 16;
    const PACK_TASK: usize = 64 * PACK_D;

    #[test]
    fn tensor_pack_runs_match_ring_by_ring_reference() {
        #[cfg(feature = "parallel")]
        {
            assert_eq!(PACK_GUARD, PARALLEL_TENSOR_PACK_THRESHOLD);
            assert_eq!(PACK_TASK, PACK_D * TENSOR_PACK_RINGS_PER_TASK);
        }
        for degree in [2usize, 4, 8] {
            let lengths = [
                0,
                degree,
                PACK_D,
                PACK_D + degree,
                PACK_TASK,
                PACK_TASK + degree,
                PACK_GUARD - PACK_D,
                PACK_GUARD - degree,
                PACK_GUARD,
                PACK_GUARD + degree,
                PACK_GUARD + PACK_D,
                PACK_GUARD + 3 * PACK_TASK + 5 * PACK_D + degree,
            ];
            for len in lengths {
                let digits: Vec<i8> = (0..len)
                    .map(|index| ((index * 7 + index / 5) % 7) as i8 - 3)
                    .collect();
                let witness = RecursiveWitnessFlat::from_i8_digits(digits.clone());

                let packed = witness
                    .coeffs()
                    .dispatch(TensorPack::<PACK_D> {
                        extension_degree: degree,
                        width: degree,
                    })
                    .unwrap()
                    .packed()
                    .unwrap()
                    .decode();

                let reference_i16 = tensor_pack_reference_i16::<PACK_D>(
                    &digits.iter().copied().map(i16::from).collect::<Vec<_>>(),
                    degree,
                );
                assert_eq!(
                    packed.iter().copied().map(i16::from).collect::<Vec<_>>(),
                    reference_i16,
                    "degree {degree}, {len} digits"
                );
            }
        }
    }

    #[test]
    fn tensor_pack_runs_report_single_pass_errors() {
        let len = PACK_GUARD + 3 * PACK_TASK;
        let mut overflowing = vec![0i16; len];
        overflowing[len - PACK_D..].fill(i16::MAX);
        let overflow_witness = RecursiveWitnessFlat::from_i16_coeffs(overflowing);
        assert!(matches!(
            overflow_witness.coeffs().dispatch(TensorPack::<PACK_D> {
                extension_degree: 4,
                width: 4,
            }),
            Err(AkitaError::InvalidInput(_))
        ));

        let ragged = RecursiveWitnessFlat::from_i8_digits(vec![1i8; len + 1]);
        assert_eq!(
            ragged.coeffs().dispatch(TensorPack::<PACK_D> {
                extension_degree: 4,
                width: 4,
            }),
            Err(AkitaError::InvalidSize {
                expected: 4,
                actual: len + 1,
            })
        );
    }

    #[test]
    fn tensor_packing_i16_slab_matches_packed_slab() {
        for degree in [2usize, 4, 8] {
            for len in [
                degree,
                PACK_D,
                PACK_D + degree,
                PACK_GUARD + PACK_TASK + degree,
            ] {
                for full_i8_range in [false, true] {
                    let digits: Vec<i8> = (0..len)
                        .map(|index| {
                            if full_i8_range {
                                ((index * 53 + 17) % 256) as i16 as i8
                            } else {
                                ((index * 29 + 7) % 128) as i8 - 64
                            }
                        })
                        .collect();
                    let cells: Vec<i16> = digits.iter().copied().map(i16::from).collect();
                    let packed = PackedSignedDigits::from_i8_digits_auto(digits);

                    let from_packed = TensorPack::<PACK_D> {
                        extension_degree: degree,
                        width: degree,
                    }
                    .run(packed.view())
                    .unwrap();
                    let from_i16 = TensorPack::<PACK_D> {
                        extension_degree: degree,
                        width: degree,
                    }
                    .run(I16CoeffView::from_slice(&cells))
                    .unwrap();
                    assert_eq!(
                        from_i16, from_packed,
                        "degree {degree}, len {len}, full_i8={full_i8_range}"
                    );
                    let expected = tensor_pack_reference_i16::<PACK_D>(&cells, degree);
                    assert_eq!(
                        unpack_i16(&from_i16),
                        expected,
                        "degree {degree}, len {len}, full_i8={full_i8_range}"
                    );
                }
            }
        }
    }

    #[test]
    fn tensor_packing_wide_inputs_match_reference_and_canonical_store() {
        let assert_canonical_and_exact = |out: &WitnessCoeffs, cells: &[i16], degree: usize| {
            let expected = tensor_pack_reference_i16::<PACK_D>(cells, degree);
            assert_eq!(
                unpack_i16(out),
                expected,
                "degree {degree}, len {}",
                cells.len()
            );
            let fits_i8 = expected.iter().all(|&v| i8::try_from(v).is_ok());
            assert_eq!(
                matches!(out, WitnessCoeffs::Packed(_)),
                fits_i8,
                "canonical store mismatch for degree {degree}, len {}",
                cells.len()
            );
            let min = expected.iter().copied().min().unwrap_or(0);
            let max = expected.iter().copied().max().unwrap_or(0);
            assert_eq!(out.extrema(), CoeffExtrema::from_min_max(min, max));
        };

        for degree in [2usize, 4, 8] {
            for len in [
                degree,
                PACK_D,
                PACK_D + degree,
                PACK_GUARD + PACK_D + degree,
            ] {
                for checked_path in [false, true] {
                    let mut cells: Vec<i16> = (0..len)
                        .map(|i| {
                            (((i.wrapping_mul(0x9e37) ^ (i >> 3)) % 32_768) as i32 - 16_384) as i16
                        })
                        .collect();
                    if checked_path {
                        // Force `pack_view_i16_checked` via c0 extrema and an
                        // asymmetric pair whose sum and difference still fit `i16`.
                        cells[0] = i16::MIN;
                        if len >= PACK_D {
                            cells[PACK_D / 2] = i16::MAX;
                            cells[1] = 20_000;
                            cells[PACK_D / 2 + degree - 1] = -10_000;
                        }
                    } else if len >= PACK_D {
                        cells[1] = -16_384;
                        cells[PACK_D / 2 + degree - 1] = 16_383;
                    }
                    let out = TensorPack::<PACK_D> {
                        extension_degree: degree,
                        width: degree,
                    }
                    .run(I16CoeffView::from_slice(&cells))
                    .unwrap();
                    assert_canonical_and_exact(&out, &cells, degree);
                }
            }

            // Difference-only overflow: `b = -32768, d = 0` keeps `b + d = -32768`
            // inside `i16` while `d - b = +32768` overflows `i16`.
            for len in [degree, PACK_D] {
                let mut diff_overflow = vec![0i16; len];
                diff_overflow[1] = i16::MIN;
                assert!(
                    matches!(
                        TensorPack::<PACK_D> {
                            extension_degree: degree,
                            width: degree,
                        }
                        .run(I16CoeffView::from_slice(&diff_overflow)),
                        Err(AkitaError::InvalidInput(m)) if m == "packed tensor digit overflow"
                    ),
                    "expected difference-only overflow for degree {degree}, len {len}"
                );
            }
            // Mirror `b = 0, d = -32768` keeps both `b + d` and `d - b` at `-32768`.
            let mut mirror = vec![0i16; PACK_D];
            mirror[PACK_D / 2 + degree - 1] = i16::MIN;
            let mirror_out = TensorPack::<PACK_D> {
                extension_degree: degree,
                width: degree,
            }
            .run(I16CoeffView::from_slice(&mirror))
            .unwrap();
            assert_canonical_and_exact(&mirror_out, &mirror, degree);

            // Inputs outside `[-64, 63]` enter the unchecked i16 path, yet
            // outputs inside `[-128, 127]` must still canonicalize to `Packed`.
            let mut stays_packed = vec![0i16; PACK_D];
            stays_packed[1] = 127;
            let packed_out = TensorPack::<PACK_D> {
                extension_degree: degree,
                width: degree,
            }
            .run(I16CoeffView::from_slice(&stays_packed))
            .unwrap();
            assert!(matches!(packed_out, WitnessCoeffs::Packed(_)));
            assert_canonical_and_exact(&packed_out, &stays_packed, degree);

            // `b = -128, d = 0` produces `d - b = +128`, promoting to `I16`,
            // while `b = 0, d = -128` keeps both outputs at `-128` (`Packed`).
            let mut promotes_diff = vec![0i16; PACK_D];
            promotes_diff[1] = -128;
            let promoted_out = TensorPack::<PACK_D> {
                extension_degree: degree,
                width: degree,
            }
            .run(
                PackedSignedDigits::from_i8_digits_auto(
                    promotes_diff.iter().map(|&v| v as i8).collect(),
                )
                .view(),
            )
            .unwrap();
            assert!(matches!(promoted_out, WitnessCoeffs::I16(_)));
            assert_canonical_and_exact(&promoted_out, &promotes_diff, degree);

            let mut stays_i8_min = vec![0i16; PACK_D];
            stays_i8_min[PACK_D / 2 + degree - 1] = -128;
            let stays_min_out = TensorPack::<PACK_D> {
                extension_degree: degree,
                width: degree,
            }
            .run(I16CoeffView::from_slice(&stays_i8_min))
            .unwrap();
            assert!(matches!(stays_min_out, WitnessCoeffs::Packed(_)));
            assert_canonical_and_exact(&stays_min_out, &stays_i8_min, degree);
        }

        // End-to-end recursive witness wrapper preserves live length on wide K=2.
        type F = Prime64Offset59;
        type E = Ext2<F>;
        let len = PACK_GUARD + PACK_D + 2;
        let mut cells: Vec<i16> = (0..len)
            .map(|i| ((i.wrapping_mul(0x9e37) % 32_768) as i32 - 16_384) as i16)
            .collect();
        cells[0] = i16::MIN;
        cells[PACK_D / 2] = i16::MAX;
        let witness = RecursiveWitnessFlat::from_i16_coeffs(cells.clone());
        let packed = tensor_pack_recursive_witness::<F, E, PACK_D>(&witness).unwrap();
        assert_eq!(packed.live_coeff_len(), len);
        assert_canonical_and_exact(packed.coeffs(), &cells, 2);
    }
}
