use crate::opaque::RecursiveWitnessFlat;
use crate::sources::packed_digits::PackedSignedDigits;
use crate::sources::witness_coeffs::{CoeffExtrema, CoeffKernel, CoeffView, WitnessCoeffs};
use akita_error::{checked, AkitaError};
use akita_types::{tensor_opening_split, SubfieldParams};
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

/// Pack a logical recursive witness into the canonical tensor extension
/// ring-subfield layout.
pub(crate) fn tensor_pack_recursive_witness<F, E, const D: usize>(
    logical_w: &RecursiveWitnessFlat,
) -> Result<RecursiveWitnessFlat, AkitaError>
where
    F: Field,
    E: ExtField<F>,
{
    let (_, extension_degree) = tensor_opening_split::<F, E>()?;
    let coeffs = logical_w
        .coeffs()
        .dispatch(TensorPack::<D> { extension_degree })?;
    RecursiveWitnessFlat::from_tensor_packed_coeffs(coeffs, logical_w.live_coeff_len())?
        .align_for_commitment_ring_dim(D)
}

/// Tensor-subfield projection of one witness store under ring dimension `D`.
struct TensorPack<const D: usize> {
    extension_degree: usize,
}

impl<const D: usize> CoeffKernel for TensorPack<D> {
    type Output = Result<WitnessCoeffs, AkitaError>;

    fn run<S: CoeffView>(self, view: S) -> Self::Output {
        if self.extension_degree == 1 {
            return Ok(S::store(view.iter().collect()));
        }
        let len = view.len();
        if !len.is_multiple_of(self.extension_degree) {
            return Err(AkitaError::InvalidSize {
                expected: self.extension_degree,
                actual: len,
            });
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
        return pack_view_as::<I8Cells, S, D, K>(view, len, output_len);
    }
    if extrema.fits_balanced_log_basis(15) {
        return pack_view_as::<I16Cells, S, D, K>(view, len, output_len);
    }
    pack_view_as::<CheckedI16Cells, S, D, K>(view, len, output_len)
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

/// How tensor packing stores the outputs `a`, `b + d`, `c` and `d - b` of
/// one ring, and what it gathers from them for the store. Each width is its
/// own monomorphization of [`pack_ring`].
trait TensorCells {
    type Cell: Copy + Default + Send + Sync;
    type Summary: Copy + Send;
    const EMPTY: Self::Summary;
    fn one<C: Into<i16>>(value: C, summary: &mut Self::Summary) -> Self::Cell;
    fn pair<C: Into<i16>>(b: C, d: C, summary: &mut Self::Summary) -> (Self::Cell, Self::Cell);
    fn merge(a: Self::Summary, b: Self::Summary) -> Self::Summary;
    fn store(cells: Vec<Self::Cell>, summary: Self::Summary) -> Result<WitnessCoeffs, AkitaError>;
}

/// Inputs in `[-64, 63]`: every sum and difference is a signed byte.
struct I8Cells;

/// Inputs in `[-16384, 16383]` keep every `b + d` and `d - b` inside `i16`.
struct I16Cells;

/// Other 16-bit inputs, refused when a sum or difference leaves `i16`.
struct CheckedI16Cells;

impl TensorCells for I8Cells {
    type Cell = i8;
    type Summary = ();
    const EMPTY: () = ();

    #[inline(always)]
    fn one<C: Into<i16>>(value: C, (): &mut ()) -> i8 {
        value.into() as i8
    }

    #[inline(always)]
    fn pair<C: Into<i16>>(b: C, d: C, (): &mut ()) -> (i8, i8) {
        let (b, d) = (b.into() as i8, d.into() as i8);
        (b.wrapping_add(d), d.wrapping_sub(b))
    }

    fn merge((): (), (): ()) {}

    fn store(cells: Vec<i8>, (): ()) -> Result<WitnessCoeffs, AkitaError> {
        Ok(WitnessCoeffs::Packed(
            PackedSignedDigits::from_i8_digits_auto(cells),
        ))
    }
}

impl TensorCells for I16Cells {
    type Cell = i16;
    type Summary = (i16, i16);
    const EMPTY: (i16, i16) = (0, 0);

    #[inline(always)]
    fn one<C: Into<i16>>(value: C, (min, max): &mut (i16, i16)) -> i16 {
        let value = value.into();
        (*min, *max) = ((*min).min(value), (*max).max(value));
        value
    }

    #[inline(always)]
    fn pair<C: Into<i16>>(b: C, d: C, (min, max): &mut (i16, i16)) -> (i16, i16) {
        let (b, d) = (b.into(), d.into());
        let (sum, diff) = (b.wrapping_add(d), d.wrapping_sub(b));
        (*min, *max) = ((*min).min(sum).min(diff), (*max).max(sum).max(diff));
        (sum, diff)
    }

    fn merge(a: (i16, i16), b: (i16, i16)) -> (i16, i16) {
        (a.0.min(b.0), a.1.max(b.1))
    }

    fn store(cells: Vec<i16>, (min, max): (i16, i16)) -> Result<WitnessCoeffs, AkitaError> {
        Ok(WitnessCoeffs::from_i16_coeffs_with_extrema(
            cells,
            CoeffExtrema::from_min_max(min, max),
        ))
    }
}

impl TensorCells for CheckedI16Cells {
    type Cell = i16;
    /// The extrema and the OR of every output's bits lost to `i16`.
    type Summary = ((i16, i16), i32);
    const EMPTY: ((i16, i16), i32) = ((0, 0), 0);

    #[inline(always)]
    fn one<C: Into<i16>>(value: C, (extrema, _): &mut ((i16, i16), i32)) -> i16 {
        I16Cells::one(value, extrema)
    }

    #[inline(always)]
    fn pair<C: Into<i16>>(b: C, d: C, (extrema, overflow): &mut ((i16, i16), i32)) -> (i16, i16) {
        let (b, d) = (i32::from(b.into()), i32::from(d.into()));
        let (sum, diff) = (b + d, d - b);
        let (sum_i16, diff_i16) = (sum as i16, diff as i16);
        *overflow |= (sum ^ i32::from(sum_i16)) | (diff ^ i32::from(diff_i16));
        let (min, max) = extrema;
        (*min, *max) = (
            (*min).min(sum_i16).min(diff_i16),
            (*max).max(sum_i16).max(diff_i16),
        );
        (sum_i16, diff_i16)
    }

    fn merge(a: ((i16, i16), i32), b: ((i16, i16), i32)) -> ((i16, i16), i32) {
        (I16Cells::merge(a.0, b.0), a.1 | b.1)
    }

    fn store(
        cells: Vec<i16>,
        (extrema, overflow): ((i16, i16), i32),
    ) -> Result<WitnessCoeffs, AkitaError> {
        if overflow != 0 {
            return Err(AkitaError::InvalidInput(
                "packed tensor digit overflow".to_string(),
            ));
        }
        I16Cells::store(cells, extrema)
    }
}

fn pack_view_as<T: TensorCells, S: CoeffView, const D: usize, const K: usize>(
    view: S,
    len: usize,
    output_len: usize,
) -> Result<WitnessCoeffs, AkitaError> {
    let mut packed = vec![T::Cell::default(); output_len];
    let pack_run =
        |(start_ring, out): (usize, &mut [[T::Cell; D]])| -> Result<T::Summary, AkitaError> {
            let mut summary = T::EMPTY;
            for (offset, dst) in out.iter_mut().enumerate() {
                let src = read_ring::<S, D>(view, len, start_ring + offset)?;
                let mut ring = T::EMPTY;
                pack_ring::<T, S::Coeff, D, K>(&src, dst, &mut ring);
                summary = T::merge(summary, ring);
            }
            Ok(summary)
        };
    let (rings, _) = packed.as_chunks_mut::<D>();
    #[cfg(feature = "parallel")]
    let summary = if len >= PARALLEL_TENSOR_PACK_THRESHOLD
        && len > D.saturating_mul(TENSOR_PACK_RINGS_PER_TASK)
    {
        rings
            .par_chunks_mut(TENSOR_PACK_RINGS_PER_TASK)
            .enumerate()
            .map(|(task, chunk)| pack_run((task * TENSOR_PACK_RINGS_PER_TASK, chunk)))
            .try_reduce(|| T::EMPTY, |a, b| Ok(T::merge(a, b)))?
    } else {
        pack_run((0, rings))?
    };
    #[cfg(not(feature = "parallel"))]
    let summary = pack_run((0, rings))?;
    T::store(packed, summary)
}

#[inline(always)]
fn pack_ring<T: TensorCells, C: Copy + Into<i16>, const D: usize, const K: usize>(
    src: &[C; D],
    dst: &mut [T::Cell; D],
    summary: &mut T::Summary,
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
            *o0 = T::one(x[0], summary);
            (*o1, *o3) = T::pair(x[1], y[1], summary);
            *o2 = T::one(y[0], summary);
        }
        return;
    }
    for (r, (lo, hi)) in low.chunks_exact(K).zip(high.chunks_exact(K)).enumerate() {
        dst[r] = T::one(lo[0], summary);
        dst[K * step + r] = T::one(hi[0], summary);
        for j in 1..K {
            let (sum, diff) = T::pair(lo[j], hi[K - j], summary);
            dst[j * step + r] = sum;
            dst[(2 * K - j) * step + r] = diff;
        }
    }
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
            }),
            Err(AkitaError::InvalidInput(_))
        ));

        let ragged = RecursiveWitnessFlat::from_i8_digits(vec![1i8; len + 1]);
        assert_eq!(
            ragged.coeffs().dispatch(TensorPack::<PACK_D> {
                extension_degree: 4,
            }),
            Err(AkitaError::InvalidSize {
                expected: 4,
                actual: len + 1,
            })
        );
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
                        // Force the checked 16-bit path via c0 extrema and an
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
