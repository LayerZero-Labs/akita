//! Storage access for digit-based commitment and folding kernels.

use crate::sources::packed_digits::PackedSignedDigitView;
use crate::sources::poly_helpers::{
    I8DigitSpan, NarrowKernel, ShiftScratch, ShiftedChallenge, SignedDigitBasis,
    ValidatedSparseChallenge, WidePlan,
};
use akita_algebra::ring::cyclotomic::{BalancedDecomposePow2Params, SmallSignedValue};
use akita_algebra::CyclotomicRing;
use akita_challenges::SparseChallenge;
use akita_error::AkitaError;
use akita_params::{balanced_signed_digit_abs_bound, SignedDigitKernel};
use jolt_field::{CanonicalEncoding, Field};
use std::ops::Range;

pub(crate) mod evaluate;

#[derive(Clone, Copy)]
pub(crate) struct DigitShape {
    pub num_digits: usize,
    pub log_basis: u32,
}

pub(crate) trait RingValues<F: Field, const D: usize> {
    const HAS_I16_COEFFS: bool = false;

    fn coeff(&self, k: usize) -> F;
    /// The ring as stored signed bytes, when `coeff(k)` is `F::from_i8` of
    /// entry `k` for every `k`.
    fn i8_coeffs(&self) -> Option<&[i8; D]> {
        None
    }
    /// The ring as stored signed 16-bit cells, when `coeff(k)` is
    /// `F::from_i16` of entry `k` for every `k`.
    fn i16_coeffs(&self) -> Option<&[i16; D]> {
        None
    }
}

impl<F: Field, const D: usize> RingValues<F, D> for &[F; D] {
    fn coeff(&self, k: usize) -> F {
        self[k]
    }
}

impl<F: Field, const D: usize> RingValues<F, D> for [i8; D] {
    fn coeff(&self, k: usize) -> F {
        F::from_i8(self[k])
    }
    fn i8_coeffs(&self) -> Option<&[i8; D]> {
        Some(self)
    }
}

impl<F: Field, const D: usize> RingValues<F, D> for [i16; D] {
    const HAS_I16_COEFFS: bool = true;

    fn coeff(&self, k: usize) -> F {
        F::from_i16(self[k])
    }
    fn i16_coeffs(&self) -> Option<&[i16; D]> {
        Some(self)
    }
}

impl<F: Field, const D: usize> RingValues<F, D> for [i32; D] {
    fn coeff(&self, k: usize) -> F {
        F::from_i32(self[k])
    }
}

pub(crate) trait RingValueSource<F: Field, const D: usize>: Sync {
    type Values<'a>: RingValues<F, D> + Sync
    where
        Self: 'a;

    fn num_rings(&self) -> usize;
    fn values(&self, ring: usize) -> Result<Self::Values<'_>, AkitaError>;
}

impl<F: Field, const D: usize> RingValueSource<F, D> for &[CyclotomicRing<F, D>] {
    type Values<'a>
        = &'a [F; D]
    where
        Self: 'a;

    fn num_rings(&self) -> usize {
        self.len()
    }
    fn values(&self, ring: usize) -> Result<Self::Values<'_>, AkitaError> {
        self.get(ring)
            .map(CyclotomicRing::coefficients)
            .ok_or_else(|| {
                AkitaError::InvalidInput("ring value index is outside the source".into())
            })
    }
}

pub(crate) trait BlockDigits<const D: usize>: Sync {
    type Scratch: Send;
    type Planes<'a>: DigitPlaneSet<D>
    where
        Self: 'a;

    fn num_rings(&self) -> usize;
    fn scratch(&self, shape: DigitShape, max_rings: usize) -> Self::Scratch;
    fn digit_abs_bound(&self, shape: DigitShape) -> u64;
    fn i8_digit_span(&self, shape: DigitShape) -> Option<I8DigitSpan>;
    fn digit_planes<'a>(
        &'a self,
        ring: usize,
        shape: DigitShape,
        s: &'a mut Self::Scratch,
    ) -> Result<Self::Planes<'a>, AkitaError>;

    /// Optional fused decode-into-extended-plane accumulation for single-digit
    /// `ShiftedChallenge` rings. Returns `Ok(true)` if handled directly without
    /// staging through `Self::Scratch`, or `Ok(false)` to fall back to
    /// `digit_planes` + `accumulate_narrow`.
    fn try_accumulate_shifted_narrow(
        &self,
        _ring: usize,
        _shape: DigitShape,
        _shifted: &ShiftedChallenge,
        _shift: &mut ShiftScratch<D>,
        _acc: &mut [i16; D],
    ) -> Result<bool, AkitaError> {
        Ok(false)
    }
}

/// Rows decoded as `{0, 1}` bits with their all-zero flag, or `None` when the
/// source has no direct negated-bit path.
pub(crate) type NegatedBinaryRows<'a, const D: usize> =
    Option<Result<(&'a [[i8; D]], bool), AkitaError>>;

pub(crate) trait I8Rows<const D: usize>: Sync {
    type I8Scratch: Send;

    fn i8_scratch(&self, shape: DigitShape, max_rings: usize) -> Self::I8Scratch;
    fn digit_abs_bound(&self, shape: DigitShape) -> u64;
    /// Whether every row yielded for `shape` is guaranteed to hold `{0, 1}` bits only.
    fn is_binary_01(&self, _shape: DigitShape) -> bool {
        false
    }
    /// Whether every row yielded for `shape` is guaranteed to hold `{-1, 0}` negated bits only.
    fn is_negated_binary(&self, _shape: DigitShape) -> bool {
        false
    }
    /// `rings` is local to the block; `block_start` locates it in a flat source.
    fn i8_rows<'a>(
        &'a self,
        block_index: usize,
        block_start: usize,
        rings: Range<usize>,
        shape: DigitShape,
        s: &'a mut Self::I8Scratch,
    ) -> Result<&'a [[i8; D]], AkitaError>;

    /// Borrow packed `{0, 1}` negated-bit words for `rings` (each ring occupies
    /// `D / 64` consecutive `u64` words) when `shape.num_digits == 1` and the
    /// underlying source holds live packed negated bits without a partial tail.
    fn borrowed_negated_binary_u64(
        &self,
        _block_index: usize,
        _block_start: usize,
        _rings: Range<usize>,
        _shape: DigitShape,
    ) -> Option<&[u64]> {
        None
    }

    /// For a `negated_binary` source, decode `rings` directly as `{0, 1}` bits
    /// (`-1 -> 1`, `0 -> 0`) while checking that every coefficient lies in
    /// `{-1, 0}`. Returns `(rows, all_zero)`, or `None` when the source has no
    /// direct negated-bit path and callers should fall back to `i8_rows`.
    fn i8_rows_negated_binary_01<'a>(
        &'a self,
        _block_index: usize,
        _block_start: usize,
        _rings: Range<usize>,
        _shape: DigitShape,
        _s: &'a mut Self::I8Scratch,
    ) -> NegatedBinaryRows<'a, D> {
        None
    }
}

pub(crate) trait I16Rows<const D: usize>: Sync {
    type I16Scratch: Send;

    fn i16_scratch(&self, shape: DigitShape, max_rings: usize) -> Self::I16Scratch;
    fn i16_rows<'a>(
        &'a self,
        rings: Range<usize>,
        shape: DigitShape,
        s: &'a mut Self::I16Scratch,
    ) -> Result<&'a [[i16; D]], AkitaError>;
}

fn bounded_i8_digit_span(digit_abs_bound: u64) -> I8DigitSpan {
    if digit_abs_bound <= 63 {
        I8DigitSpan::Half
    } else {
        I8DigitSpan::Full
    }
}

pub(crate) struct CachedDigits<'a, const D: usize> {
    pub(crate) digit_planes: &'a [[i8; D]],
    pub(crate) num_rings: usize,
    pub(crate) digit_abs_bound: u64,
}

impl<'a, const D: usize> CachedDigits<'a, D> {
    pub(crate) fn new(
        digit_planes: &'a [[i8; D]],
        num_digits: usize,
        basis: SignedDigitBasis,
    ) -> Result<Self, AkitaError> {
        let num_rings = digit_planes.len().checked_div(num_digits).ok_or_else(|| {
            AkitaError::InvalidInput("cached fold digit count must be nonzero".into())
        })?;
        Ok(Self {
            digit_planes,
            num_rings,
            digit_abs_bound: basis.abs_bound.min(u64::from(i8::MIN.unsigned_abs())),
        })
    }
}

impl<const D: usize> BlockDigits<D> for CachedDigits<'_, D> {
    type Scratch = ();
    type Planes<'a>
        = DigitPlanes<'a, D>
    where
        Self: 'a;
    fn num_rings(&self) -> usize {
        self.num_rings
    }
    fn digit_abs_bound(&self, _shape: DigitShape) -> u64 {
        self.digit_abs_bound
    }
    fn i8_digit_span(&self, _shape: DigitShape) -> Option<I8DigitSpan> {
        Some(bounded_i8_digit_span(self.digit_abs_bound))
    }
    fn scratch(&self, _shape: DigitShape, _max_rings: usize) {}
    fn digit_planes<'a>(
        &'a self,
        ring: usize,
        shape: DigitShape,
        _s: &'a mut (),
    ) -> Result<Self::Planes<'a>, AkitaError> {
        let start = ring * shape.num_digits;
        Ok(DigitPlanes::I8(
            &self.digit_planes[start..start + shape.num_digits],
        ))
    }
}

pub(crate) struct LiveRings<'a, F: Field + CanonicalEncoding, const D: usize> {
    pub(crate) coeffs: &'a [CyclotomicRing<F, D>],
    pub(crate) params: &'a BalancedDecomposePow2Params<F>,
    pub(crate) basis: SignedDigitBasis,
}

pub(crate) enum LiveDigitScratch<const D: usize> {
    I8(Vec<[i8; D]>),
    I16(Vec<[i16; D]>),
}

impl<F: Field + CanonicalEncoding, const D: usize> RingValueSource<F, D> for LiveRings<'_, F, D> {
    type Values<'a>
        = &'a [F; D]
    where
        Self: 'a;
    fn num_rings(&self) -> usize {
        self.coeffs.len()
    }
    fn values(&self, ring: usize) -> Result<Self::Values<'_>, AkitaError> {
        self.coeffs.values(ring)
    }
}

impl<F: Field + CanonicalEncoding, const D: usize> BlockDigits<D> for LiveRings<'_, F, D> {
    type Scratch = LiveDigitScratch<D>;
    type Planes<'a>
        = DigitPlanes<'a, D>
    where
        Self: 'a;
    fn num_rings(&self) -> usize {
        self.coeffs.len()
    }
    fn digit_abs_bound(&self, _shape: DigitShape) -> u64 {
        self.basis.abs_bound
    }
    fn i8_digit_span(&self, _shape: DigitShape) -> Option<I8DigitSpan> {
        matches!(self.basis.kernel, SignedDigitKernel::I8).then(|| {
            if self.basis.abs_bound <= 64 {
                I8DigitSpan::Half
            } else {
                I8DigitSpan::Full
            }
        })
    }
    fn scratch(&self, shape: DigitShape, max_rings: usize) -> Self::Scratch {
        let width = shape.num_digits * max_rings;
        match self.basis.kernel {
            SignedDigitKernel::I8 => LiveDigitScratch::I8(vec![[0; D]; width]),
            SignedDigitKernel::I16 => LiveDigitScratch::I16(vec![[0; D]; width]),
        }
    }

    fn digit_planes<'a>(
        &'a self,
        ring: usize,
        shape: DigitShape,
        s: &'a mut Self::Scratch,
    ) -> Result<Self::Planes<'a>, AkitaError> {
        match s {
            LiveDigitScratch::I8(buffer) => {
                let planes = &mut buffer[..shape.num_digits];
                self.coeffs[ring].balanced_decompose_pow2_i8_into_with_params(planes, self.params);
                Ok(DigitPlanes::I8(planes))
            }
            LiveDigitScratch::I16(buffer) => {
                let planes = &mut buffer[..shape.num_digits];
                self.coeffs[ring].balanced_decompose_pow2_i16_into(planes, self.params);
                Ok(DigitPlanes::I16(planes))
            }
        }
    }
}

impl<F: Field + CanonicalEncoding, const D: usize> I8Rows<D> for LiveRings<'_, F, D> {
    type I8Scratch = Vec<[i8; D]>;
    fn i8_scratch(&self, shape: DigitShape, max_rings: usize) -> Self::I8Scratch {
        vec![[0; D]; shape.num_digits * max_rings]
    }
    fn digit_abs_bound(&self, _shape: DigitShape) -> u64 {
        self.basis.abs_bound
    }
    fn i8_rows<'a>(
        &'a self,
        _block_index: usize,
        block_start: usize,
        rings: Range<usize>,
        shape: DigitShape,
        s: &'a mut Self::I8Scratch,
    ) -> Result<&'a [[i8; D]], AkitaError> {
        let width = rings.len() * shape.num_digits;
        for (ring, dst) in self.coeffs[block_start + rings.start..block_start + rings.end]
            .iter()
            .zip(s[..width].chunks_mut(shape.num_digits))
        {
            ring.balanced_decompose_pow2_i8_into_with_params(dst, self.params);
        }
        Ok(&s[..width])
    }
}

impl<F: Field + CanonicalEncoding, const D: usize> I16Rows<D> for LiveRings<'_, F, D> {
    type I16Scratch = Vec<[i16; D]>;
    fn i16_scratch(&self, shape: DigitShape, max_rings: usize) -> Self::I16Scratch {
        vec![[0; D]; shape.num_digits * max_rings]
    }
    fn i16_rows<'a>(
        &'a self,
        rings: Range<usize>,
        shape: DigitShape,
        s: &'a mut Self::I16Scratch,
    ) -> Result<&'a [[i16; D]], AkitaError> {
        let width = rings.len() * shape.num_digits;
        for (ring, dst) in self.coeffs[rings]
            .iter()
            .zip(s[..width].chunks_mut(shape.num_digits))
        {
            ring.balanced_decompose_pow2_i16_into(dst, self.params);
        }
        s[width..].fill([0; D]);
        Ok(s)
    }
}

pub(crate) struct PackedDigits<'a> {
    pub(crate) digits: PackedSignedDigitView<'a>,
    pub(crate) num_rings: usize,
}

impl<F: Field, const D: usize> RingValueSource<F, D> for PackedDigits<'_> {
    type Values<'a>
        = [i8; D]
    where
        Self: 'a;
    fn num_rings(&self) -> usize {
        self.num_rings
    }
    fn values(&self, ring: usize) -> Result<Self::Values<'_>, AkitaError> {
        self.digits.decode_array(ring * D)
    }
}

impl<const D: usize> BlockDigits<D> for PackedDigits<'_> {
    type Scratch = [i8; D];
    type Planes<'a>
        = &'a [i8; D]
    where
        Self: 'a;
    fn num_rings(&self) -> usize {
        self.num_rings
    }
    fn digit_abs_bound(&self, _shape: DigitShape) -> u64 {
        let bounds = self.digits.bounds();
        u64::from(bounds.negative_abs_max().max(bounds.positive_max()))
    }
    fn i8_digit_span(&self, shape: DigitShape) -> Option<I8DigitSpan> {
        Some(bounded_i8_digit_span(
            <Self as BlockDigits<D>>::digit_abs_bound(self, shape),
        ))
    }
    fn scratch(&self, _shape: DigitShape, _max_rings: usize) -> Self::Scratch {
        [0; D]
    }
    fn digit_planes<'a>(
        &'a self,
        ring: usize,
        shape: DigitShape,
        s: &'a mut Self::Scratch,
    ) -> Result<Self::Planes<'a>, AkitaError> {
        debug_assert_eq!(shape.num_digits, 1);
        self.digits.decode_range(ring * D, s)?;
        Ok(s)
    }
}

impl<const D: usize> I8Rows<D> for PackedDigits<'_> {
    type I8Scratch = Vec<[i8; D]>;
    fn i8_scratch(&self, _shape: DigitShape, max_rings: usize) -> Self::I8Scratch {
        vec![[0; D]; max_rings]
    }
    fn digit_abs_bound(&self, shape: DigitShape) -> u64 {
        <Self as BlockDigits<D>>::digit_abs_bound(self, shape)
    }
    fn i8_rows<'a>(
        &'a self,
        _block_index: usize,
        block_start: usize,
        rings: Range<usize>,
        shape: DigitShape,
        s: &'a mut Self::I8Scratch,
    ) -> Result<&'a [[i8; D]], AkitaError> {
        if shape.num_digits != 1 {
            return Err(AkitaError::InvalidInput(
                "packed rows require one inner digit".into(),
            ));
        }
        let rows = &mut s[..rings.len()];
        self.digits
            .decode_range((block_start + rings.start) * D, rows.as_flattened_mut())?;
        Ok(rows)
    }
}

impl<const D: usize> I16Rows<D> for PackedDigits<'_> {
    type I16Scratch = (Vec<[i8; D]>, Vec<[i16; D]>);
    fn i16_scratch(&self, shape: DigitShape, max_rings: usize) -> Self::I16Scratch {
        (
            <Self as I8Rows<D>>::i8_scratch(self, shape, max_rings),
            vec![[0; D]; max_rings],
        )
    }
    fn i16_rows<'a>(
        &'a self,
        rings: Range<usize>,
        shape: DigitShape,
        s: &'a mut Self::I16Scratch,
    ) -> Result<&'a [[i16; D]], AkitaError> {
        let rows = <Self as I8Rows<D>>::i8_rows(self, 0, 0, rings, shape, &mut s.0)?;
        s.1.fill([0; D]);
        for (dst, src) in s.1.iter_mut().zip(rows) {
            *dst = std::array::from_fn(|k| i16::from(src[k]));
        }
        Ok(&s.1)
    }
}

/// Rings of small signed cells, decoded by range for [`DecomposedDigits`].
pub(crate) trait SignedRingCells<const D: usize>: Sync {
    type Cell: SmallSignedValue + Default + Send;

    /// Copies rings `rings` into the front of `out`.
    fn decode_rings(
        &self,
        rings: Range<usize>,
        out: &mut [[Self::Cell; D]],
    ) -> Result<(), AkitaError>;
}

impl<const D: usize> SignedRingCells<D> for PackedDigits<'_> {
    type Cell = i8;

    fn decode_rings(&self, rings: Range<usize>, out: &mut [[i8; D]]) -> Result<(), AkitaError> {
        let out = out.get_mut(..rings.len()).ok_or_else(|| {
            AkitaError::InvalidInput("decoded ring range exceeds its scratch".into())
        })?;
        self.digits
            .decode_range(rings.start * D, out.as_flattened_mut())
            .map(drop)
    }
}

/// Small signed rings split into `num_digits` balanced planes.
pub(crate) struct DecomposedDigits<S, F: Field + CanonicalEncoding> {
    pub(crate) rings: S,
    pub(crate) params: BalancedDecomposePow2Params<F>,
}

impl<S, F, const D: usize> I8Rows<D> for DecomposedDigits<S, F>
where
    S: SignedRingCells<D>,
    F: Field + CanonicalEncoding,
{
    type I8Scratch = (Vec<[S::Cell; D]>, Vec<[i8; D]>);
    fn i8_scratch(&self, shape: DigitShape, max_rings: usize) -> Self::I8Scratch {
        (
            vec![[S::Cell::default(); D]; max_rings],
            vec![[0; D]; shape.num_digits * max_rings],
        )
    }
    fn digit_abs_bound(&self, shape: DigitShape) -> u64 {
        1 << (shape.log_basis - 1)
    }
    fn i8_rows<'a>(
        &'a self,
        _block_index: usize,
        block_start: usize,
        rings: Range<usize>,
        shape: DigitShape,
        s: &'a mut Self::I8Scratch,
    ) -> Result<&'a [[i8; D]], AkitaError> {
        let width = rings.len() * shape.num_digits;
        let count = rings.len();
        self.rings
            .decode_rings(block_start + rings.start..block_start + rings.end, &mut s.0)?;
        for (ring, planes) in s.0[..count]
            .iter()
            .zip(s.1[..width].chunks_mut(shape.num_digits))
        {
            self.params.decompose_small_signed_into(ring, planes);
        }
        Ok(&s.1[..width])
    }
}

impl<S, F, const D: usize> I16Rows<D> for DecomposedDigits<S, F>
where
    S: SignedRingCells<D>,
    F: Field + CanonicalEncoding,
{
    type I16Scratch = (Vec<[S::Cell; D]>, Vec<[i16; D]>);
    fn i16_scratch(&self, shape: DigitShape, max_rings: usize) -> Self::I16Scratch {
        (
            vec![[S::Cell::default(); D]; max_rings],
            vec![[0; D]; shape.num_digits * max_rings],
        )
    }
    fn i16_rows<'a>(
        &'a self,
        rings: Range<usize>,
        shape: DigitShape,
        s: &'a mut Self::I16Scratch,
    ) -> Result<&'a [[i16; D]], AkitaError> {
        let count = rings.len();
        self.rings.decode_rings(rings, &mut s.0)?;
        s.1.fill([0; D]);
        for (ring, planes) in s.0[..count].iter().zip(s.1.chunks_mut(shape.num_digits)) {
            self.params.decompose_small_signed_into(ring, planes);
        }
        Ok(&s.1)
    }
}

/// The first `num_rings` rings of `D` consecutive 16-bit cells, zero past
/// the stored cells.
pub(crate) struct I16Rings<'a> {
    pub(crate) cells: &'a [i16],
    pub(crate) num_rings: usize,
    /// The largest magnitude of a cell.
    pub(crate) abs_max: u64,
}

impl I16Rings<'_> {
    /// Ring `ring`, borrowed when all its cells are stored and otherwise
    /// copied into `scratch` and zero-padded.
    fn ring<'s, const D: usize>(
        &'s self,
        ring: usize,
        scratch: &'s mut [i16; D],
    ) -> Result<&'s [i16; D], AkitaError> {
        if ring >= self.num_rings {
            return Err(AkitaError::InvalidInput(
                "16-bit ring index is outside the source".into(),
            ));
        }
        let stored = self.cells.get(ring * D..).unwrap_or_default();
        if let Some(cells) = stored.first_chunk::<D>() {
            return Ok(cells);
        }
        scratch[..stored.len()].copy_from_slice(stored);
        scratch[stored.len()..].fill(0);
        Ok(scratch)
    }
}

/// One ring of 16-bit cells, borrowed from contiguous storage when whole and
/// zero-padded in place otherwise.
pub(crate) enum I16RingValues<'a, const D: usize> {
    Borrowed(&'a [i16; D]),
    Padded([i16; D]),
}

impl<const D: usize> I16RingValues<'_, D> {
    #[inline(always)]
    fn as_array(&self) -> &[i16; D] {
        match self {
            Self::Borrowed(cells) => cells,
            Self::Padded(cells) => cells,
        }
    }
}

impl<F: Field, const D: usize> RingValues<F, D> for I16RingValues<'_, D> {
    const HAS_I16_COEFFS: bool = true;

    #[inline(always)]
    fn coeff(&self, k: usize) -> F {
        F::from_i16(self.as_array()[k])
    }

    #[inline(always)]
    fn i16_coeffs(&self) -> Option<&[i16; D]> {
        Some(self.as_array())
    }
}

impl<F: Field, const D: usize> RingValueSource<F, D> for I16Rings<'_> {
    type Values<'a>
        = I16RingValues<'a, D>
    where
        Self: 'a;
    fn num_rings(&self) -> usize {
        self.num_rings
    }
    fn values(&self, ring: usize) -> Result<Self::Values<'_>, AkitaError> {
        if ring >= self.num_rings {
            return Err(AkitaError::InvalidInput(
                "16-bit ring index is outside the source".into(),
            ));
        }
        let stored = self.cells.get(ring * D..).unwrap_or_default();
        if let Some(cells) = stored.first_chunk::<D>() {
            return Ok(I16RingValues::Borrowed(cells));
        }
        let mut scratch = [0; D];
        scratch[..stored.len()].copy_from_slice(stored);
        Ok(I16RingValues::Padded(scratch))
    }
}

impl<const D: usize> BlockDigits<D> for I16Rings<'_> {
    type Scratch = [[i16; D]; 1];
    type Planes<'a>
        = DigitPlanes<'a, D>
    where
        Self: 'a;
    fn num_rings(&self) -> usize {
        self.num_rings
    }
    fn digit_abs_bound(&self, _shape: DigitShape) -> u64 {
        self.abs_max
    }
    fn i8_digit_span(&self, _shape: DigitShape) -> Option<I8DigitSpan> {
        None
    }
    fn scratch(&self, _shape: DigitShape, _max_rings: usize) -> Self::Scratch {
        [[0; D]]
    }
    fn digit_planes<'a>(
        &'a self,
        ring: usize,
        shape: DigitShape,
        s: &'a mut Self::Scratch,
    ) -> Result<Self::Planes<'a>, AkitaError> {
        debug_assert_eq!(shape.num_digits, 1);
        let [scratch] = s;
        Ok(DigitPlanes::I16(std::slice::from_ref(
            self.ring(ring, scratch)?,
        )))
    }
}

impl<const D: usize> I8Rows<D> for I16Rings<'_> {
    type I8Scratch = ();
    fn i8_scratch(&self, _shape: DigitShape, _max_rings: usize) {}
    fn digit_abs_bound(&self, _shape: DigitShape) -> u64 {
        self.abs_max
    }
    fn i8_rows<'a>(
        &'a self,
        _block_index: usize,
        _block_start: usize,
        _rings: Range<usize>,
        _shape: DigitShape,
        _s: &'a mut (),
    ) -> Result<&'a [[i8; D]], AkitaError> {
        Err(AkitaError::UnsupportedSchedule(
            "16-bit witness cells have no 8-bit commitment rows".into(),
        ))
    }
}

impl<const D: usize> I16Rows<D> for I16Rings<'_> {
    type I16Scratch = Vec<[i16; D]>;
    fn i16_scratch(&self, _shape: DigitShape, max_rings: usize) -> Self::I16Scratch {
        vec![[0; D]; max_rings]
    }
    /// Borrows a block whose cells are all stored, and copies and pads any
    /// other.
    fn i16_rows<'a>(
        &'a self,
        rings: Range<usize>,
        shape: DigitShape,
        s: &'a mut Self::I16Scratch,
    ) -> Result<&'a [[i16; D]], AkitaError> {
        if shape.num_digits != 1 {
            return Err(AkitaError::InvalidInput(
                "16-bit rows require one inner digit".into(),
            ));
        }
        // The exact product's primes cover cells of the balanced basis bound
        // only.
        if balanced_signed_digit_abs_bound(shape.log_basis).is_none_or(|abs| self.abs_max > abs) {
            return Err(AkitaError::InvalidSetup(
                "16-bit cells exceed the balanced bound of the inner basis".into(),
            ));
        }
        if rings.end > self.num_rings || rings.len() > s.len() {
            return Err(AkitaError::InvalidInput(
                "16-bit row range is outside the source".into(),
            ));
        }
        if rings.len() == s.len() {
            if let Some(cells) = self.cells.get(rings.start * D..rings.end * D) {
                return Ok(cells.as_chunks::<D>().0);
            }
        }
        self.decode_rings(rings, s)?;
        Ok(s)
    }
}

impl<const D: usize> SignedRingCells<D> for I16Rings<'_> {
    type Cell = i16;

    /// Zero-fills the rest of `out`.
    fn decode_rings(&self, rings: Range<usize>, out: &mut [[i16; D]]) -> Result<(), AkitaError> {
        if rings.end > self.num_rings || rings.len() > out.len() {
            return Err(AkitaError::InvalidInput(
                "16-bit ring range is outside the source".into(),
            ));
        }
        let out = out.as_flattened_mut();
        let stored = self.cells.get(rings.start * D..).unwrap_or_default();
        let take = stored.len().min(rings.len() * D);
        out[..take].copy_from_slice(&stored[..take]);
        out[take..].fill(0);
        Ok(())
    }
}

pub(crate) struct DigitRows<'a, const D: usize> {
    pub(crate) blocks: &'a [&'a [[i8; D]]],
    pub(crate) digit_abs_bound: u64,
}

impl<const D: usize> I8Rows<D> for DigitRows<'_, D> {
    type I8Scratch = ();
    fn i8_scratch(&self, _shape: DigitShape, _max_rings: usize) {}
    fn digit_abs_bound(&self, _shape: DigitShape) -> u64 {
        self.digit_abs_bound
    }
    fn i8_rows<'a>(
        &'a self,
        block_index: usize,
        _block_start: usize,
        rings: Range<usize>,
        _shape: DigitShape,
        _s: &'a mut (),
    ) -> Result<&'a [[i8; D]], AkitaError> {
        Ok(&self.blocks[block_index][rings])
    }
}
/// A ring's digit planes, independent of how the source supplied them.
pub(crate) enum DigitPlanes<'a, const D: usize> {
    I8(&'a [[i8; D]]),
    I16(&'a [[i16; D]]),
}

pub(crate) trait DigitPlaneSet<const D: usize> {
    fn accumulate_wide(
        self,
        acc: &mut [[i32; D]],
        challenge: ValidatedSparseChallenge<'_, D>,
        plan: &WidePlan<D>,
    );
    fn accumulate_narrow(
        self,
        acc: &mut [[i16; D]],
        challenge: &SparseChallenge,
        kernel: &NarrowKernel,
        shift: &mut ShiftScratch<D>,
    );
    fn accumulate_chunked_narrow(
        self,
        narrow: &mut [[i16; D]],
        wide: &mut [[i32; D]],
        challenge: &SparseChallenge,
        term_ranges: &[Range<usize>],
    );
}
