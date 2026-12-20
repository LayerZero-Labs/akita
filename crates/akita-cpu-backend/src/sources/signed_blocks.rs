//! Signed coefficient storage for shared commitment and opening kernels.

use crate::commitment::{AcceptedReach, SignedBlockDecoder, SignedValues};
use crate::sources::block_digits::{
    BlockDigits, DigitPlanes, DigitShape, I16Rows, I8Rows, RingValueSource, RingValues,
};
use crate::sources::poly_helpers::{
    shifted_mul_acc_fused_i8, I8DigitSpan, ShiftScratch, ShiftedChallenge, SignedDigitBasis,
};
use akita_algebra::ring::cyclotomic::{BalancedDecomposePow2Params, SmallSignedValue};
use akita_error::{checked, AkitaError};
use akita_params::SignedDigitKernel;
use jolt_field::{CanonicalEncoding, Field};
use std::marker::PhantomData;
use std::ops::Range;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

mod kernels;
pub use kernels::{negate_binary_slice, negate_binary_slice_scalar};
mod owned;
pub use owned::SignedBlockPoly;

pub(crate) struct I8Slice<'a>(pub(crate) &'a [i8]);
pub(crate) struct I16Slice<'a>(pub(crate) &'a [i16]);
pub(crate) struct I32Slice<'a>(pub(crate) &'a [i32]);
pub(crate) struct Decoded<'a>(pub(crate) &'a dyn SignedBlockDecoder);

pub(crate) trait SignedStorage: Sync {
    type Value: Copy + Default + Ord + Into<i64> + SmallSignedValue + Send + Sync;
    const NEGATIVE_ABS: u128;
    const POSITIVE: u128;
    /// Every stored value, when the storage holds them in memory.
    fn resident(&self) -> Option<&[Self::Value]>;
    /// Writes values `start..start + out.len()`.
    fn load(&self, start: usize, out: &mut [Self::Value]);
    /// Writes `i8` values directly into `out` when `Self::Value` is `i8`,
    /// avoiding an intermediate `raw` staging buffer.
    fn load_i8_direct(&self, _start: usize, _out: &mut [i8]) -> bool {
        false
    }
    /// Direct negated-bit (`{-1, 0}` -> `{0, 1}`) decode when supported by the
    /// underlying decoder, enforcing the strict `{-1, 0}` range check.
    fn load_negated_binary_01(
        &self,
        _start: usize,
        _out: &mut [i8],
    ) -> Option<Result<bool, AkitaError>> {
        None
    }
    fn borrowed_i8<const D: usize>(&self, _rings: Range<usize>) -> Option<&[[i8; D]]> {
        None
    }
    fn borrowed_negated_binary_u64(&self, _start: usize, _num_bits: usize) -> Option<&[u64]> {
        None
    }
}

pub(crate) struct Scan {
    min: i64,
    max: i64,
    negative_abs: u128,
    positive: u128,
    accepted: Option<AcceptedReach>,
}

/// Values per task of the extrema pass.
const EXTREMA_CHUNK: usize = 1 << 15;

/// The least and greatest of `values` and zero, in the carrier type.
fn carrier_extrema<V: Copy + Default + Ord>(values: &[V]) -> (V, V) {
    values
        .iter()
        .fold((V::default(), V::default()), |(min, max), &value| {
            (min.min(value), max.max(value))
        })
}

fn slice_extrema<V: Copy + Default + Ord + Into<i64> + Send + Sync>(values: &[V]) -> (i64, i64) {
    #[cfg(feature = "parallel")]
    let (min, max) = values
        .par_chunks(EXTREMA_CHUNK)
        .map(carrier_extrema)
        .reduce(
            || (V::default(), V::default()),
            |a, b| (a.0.min(b.0), a.1.max(b.1)),
        );
    #[cfg(not(feature = "parallel"))]
    let (min, max) = carrier_extrema(values);
    (min.into(), max.into())
}

/// The least and greatest coefficient of a zero-extended signed table: one
/// pass in the carrier type, decoding in chunks when the table is encoded.
pub(crate) fn signed_extrema(values: SignedValues<'_>, len: usize) -> (i64, i64) {
    match values {
        SignedValues::I8(values) => slice_extrema(&values[..len]),
        SignedValues::I16(values) => slice_extrema(&values[..len]),
        SignedValues::I32(values) => slice_extrema(&values[..len]),
        SignedValues::DecodedI8(decoder) => {
            if let Some((min, max)) = decoder.exact_extrema_i8(len) {
                return (i64::from(min.min(0)), i64::from(max.max(0)));
            }
            let chunk = |index: usize| {
                let mut buffer = [0i8; EXTREMA_CHUNK];
                let start = index * EXTREMA_CHUNK;
                let values = &mut buffer[..EXTREMA_CHUNK.min(len - start)];
                decoder.decode_i8(start, values);
                carrier_extrema(values)
            };
            let chunks = len.div_ceil(EXTREMA_CHUNK);
            #[cfg(feature = "parallel")]
            let (min, max) = (0..chunks)
                .into_par_iter()
                .map(chunk)
                .reduce(|| (0, 0), |a, b| (a.0.min(b.0), a.1.max(b.1)));
            #[cfg(not(feature = "parallel"))]
            let (min, max) = (0..chunks)
                .map(chunk)
                .fold((0, 0), |a, b| (a.0.min(b.0), a.1.max(b.1)));
            (min.into(), max.into())
        }
    }
}

/// Folds `values` into `scan`. The extrema pass stays in the carrier type so
/// it vectorizes; only an interval that wraps the carrier visits each value.
fn track<V: Copy + Ord + Into<i64>>(scan: &mut Option<Scan>, values: &[V]) {
    let (Some(scan), Some(&first)) = (scan.as_mut(), values.first()) else {
        return;
    };
    let (min, max) = values.iter().fold((first, first), |(min, max), &value| {
        (min.min(value), max.max(value))
    });
    scan.min = scan.min.min(min.into());
    scan.max = scan.max.max(max.into());
    if let Some(bounds) = scan.accepted {
        for &value in values {
            let (negative_abs, positive) = bounds.centered(value.into());
            scan.negative_abs = scan.negative_abs.max(negative_abs);
            scan.positive = scan.positive.max(positive);
        }
    }
}

impl AcceptedReach {
    pub(crate) fn centered(self, value: i64) -> (u128, u128) {
        let magnitude = u128::from(value.unsigned_abs());
        let magnitude = if magnitude < self.modulus {
            magnitude
        } else {
            magnitude % self.modulus
        };
        let canonical = if value < 0 && magnitude != 0 {
            self.modulus - magnitude
        } else {
            magnitude
        };
        if canonical > self.centering_threshold {
            (self.modulus - canonical, 0)
        } else {
            (0, canonical)
        }
    }

    fn preserves_carrier(self, negative_abs: u128, positive: u128) -> bool {
        self.centering_threshold >= positive
            && self.modulus - self.centering_threshold > negative_abs
    }

    fn covers_carrier(self, negative_abs: u128, positive: u128) -> bool {
        if self.modulus <= negative_abs || self.centering_threshold >= self.modulus {
            return false;
        }
        let negative_start = self.modulus - negative_abs;
        let positive_reach = positive.min(self.centering_threshold).max(
            if negative_start <= self.centering_threshold {
                self.centering_threshold
            } else {
                0
            },
        );
        let negative_reach = if positive > self.centering_threshold {
            self.modulus - self.centering_threshold - 1
        } else {
            negative_abs.min(self.modulus - self.centering_threshold - 1)
        };
        self.negative_abs
            .is_none_or(|bound| bound >= negative_reach)
            && self.positive.is_none_or(|bound| bound >= positive_reach)
    }
}

macro_rules! slice_storage {
    ($storage:ident, $value:tt, $negative:expr, $positive:expr) => {
        impl SignedStorage for $storage<'_> {
            type Value = $value;
            const NEGATIVE_ABS: u128 = $negative;
            const POSITIVE: u128 = $positive;
            fn resident(&self) -> Option<&[Self::Value]> {
                Some(self.0)
            }
            fn load(&self, start: usize, out: &mut [Self::Value]) {
                out.copy_from_slice(&self.0[start..start + out.len()]);
            }
            slice_storage!(@borrow $value);
        }
    };
    (@borrow i8) => {
        fn load_i8_direct(&self, start: usize, out: &mut [i8]) -> bool {
            out.copy_from_slice(&self.0[start..start + out.len()]);
            true
        }
        fn borrowed_i8<const D: usize>(&self, rings: Range<usize>) -> Option<&[[i8; D]]> {
            self.0.as_chunks::<D>().0.get(rings)
        }
    };
    (@borrow $other:tt) => {};
}
slice_storage!(I8Slice, i8, 128, 127);
slice_storage!(I16Slice, i16, 32768, 32767);
slice_storage!(I32Slice, i32, 1u128 << 31, i32::MAX as u128);

impl SignedStorage for Decoded<'_> {
    type Value = i8;
    const NEGATIVE_ABS: u128 = 128;
    const POSITIVE: u128 = 127;
    fn resident(&self) -> Option<&[i8]> {
        None
    }
    fn load(&self, start: usize, out: &mut [i8]) {
        self.0.decode_i8(start, out);
    }
    fn load_i8_direct(&self, start: usize, out: &mut [i8]) -> bool {
        self.0.decode_i8(start, out);
        true
    }
    fn load_negated_binary_01(
        &self,
        start: usize,
        out: &mut [i8],
    ) -> Option<Result<bool, AkitaError>> {
        self.0.decode_negated_binary_01_i8(start, out)
    }
    fn borrowed_negated_binary_u64(&self, start: usize, num_bits: usize) -> Option<&[u64]> {
        self.0.borrowed_negated_binary_u64(start, num_bits)
    }
}

/// Whole-source extrema known when the source is built for a commit.
#[derive(Clone, Copy)]
struct Known {
    min: i64,
    max: i64,
    within_bounds: bool,
}

pub(crate) struct SignedBlockDigits<'a, F, St, const D: usize> {
    storage: St,
    len: usize,
    num_rings: usize,
    accepted: Option<AcceptedReach>,
    check_required: bool,
    known: Option<Known>,
    marker: PhantomData<&'a F>,
}

impl<'a, F, St, const D: usize> SignedBlockDigits<'a, F, St, D>
where
    F: Field + CanonicalEncoding,
    St: SignedStorage,
{
    /// `extrema`, when given, are the least and greatest stored value; with
    /// an accepted interval that keeps the carrier centered they settle the
    /// bound check once instead of per row request.
    #[cfg(test)]
    pub(crate) fn new(
        storage: St,
        num_vars: usize,
        len: usize,
        accepted: Option<AcceptedReach>,
        extrema: Option<(i64, i64)>,
    ) -> Result<Self, AkitaError> {
        let domain = checked::pow2(num_vars)
            .ok_or_else(|| AkitaError::InvalidInput("signed block extent overflow".into()))?;
        Self::new_with_live_len(storage, num_vars, len, domain, accepted, extrema)
    }

    /// Construct signed-block digit access restricted to the declared live
    /// coefficient prefix `live_len` inside the `2^num_vars` logical domain.
    pub(crate) fn new_with_live_len(
        storage: St,
        num_vars: usize,
        len: usize,
        live_len: usize,
        accepted: Option<AcceptedReach>,
        extrema: Option<(i64, i64)>,
    ) -> Result<Self, AkitaError> {
        if D == 0 || !D.is_power_of_two() {
            return Err(AkitaError::InvalidInput(
                "signed block ring dimension must be a power of two".into(),
            ));
        }
        let domain = checked::pow2(num_vars)
            .ok_or_else(|| AkitaError::InvalidInput("signed block extent overflow".into()))?;
        if live_len == 0 || live_len > domain {
            return Err(AkitaError::InvalidInput(
                "signed block live prefix is outside its domain".into(),
            ));
        }
        if len > live_len {
            let msg = if live_len == domain {
                "signed block length exceeds its domain"
            } else {
                "signed block length exceeds its declared live prefix"
            };
            return Err(AkitaError::InvalidInput(msg.into()));
        }
        if live_len < domain && !live_len.is_multiple_of(D) {
            return Err(AkitaError::InvalidInput(
                "signed block live prefix must be a multiple of the ring dimension".into(),
            ));
        }
        let check_required = !signed_bound_fault::is_relaxed()
            && accepted
                .is_some_and(|bounds| !bounds.covers_carrier(St::NEGATIVE_ABS, St::POSITIVE));
        let mut source = Self {
            storage,
            len,
            num_rings: live_len.div_ceil(D),
            accepted,
            check_required,
            known: None,
            marker: PhantomData,
        };
        // An interval that wraps the carrier needs every value, per request.
        if let (Some(_), Some((min, max)), None) = (accepted, extrema, source.per_value_bounds()) {
            let scan = Some(Scan {
                min,
                max,
                negative_abs: 0,
                positive: 0,
                accepted: None,
            });
            source.known = Some(Known {
                min,
                max,
                within_bounds: source.check(&scan).is_ok(),
            });
        }
        Ok(source)
    }

    /// The accepted interval when it wraps the carrier, so that only each
    /// value's centered representative decides the check.
    fn per_value_bounds(&self) -> Option<AcceptedReach> {
        self.accepted.filter(|bounds| {
            self.check_required && !bounds.preserves_carrier(St::NEGATIVE_ABS, St::POSITIVE)
        })
    }

    /// A per-request scan, unless the known extrema already cover it.
    fn scan(&self, digits: bool) -> Option<Scan> {
        if self.known.is_some() || !(self.check_required || digits) {
            return None;
        }
        Some(Scan {
            min: 0,
            max: 0,
            negative_abs: 0,
            positive: 0,
            accepted: self.per_value_bounds(),
        })
    }

    fn check(&self, scan: &Option<Scan>) -> Result<(), AkitaError> {
        if self.known.is_some_and(|known| !known.within_bounds) {
            return Err(AkitaError::InvalidInput(
                "committed source exceeds the scheduled coefficient bound".into(),
            ));
        }
        if let (Some(scan), Some(bounds)) = (scan, self.accepted.filter(|_| self.check_required)) {
            let (negative_abs, positive) = if scan.accepted.is_some() {
                (scan.negative_abs, scan.positive)
            } else {
                (u128::from(scan.min.unsigned_abs()), scan.max as u128)
            };
            if bounds
                .negative_abs
                .is_some_and(|bound| negative_abs > bound)
                || bounds.positive.is_some_and(|bound| positive > bound)
            {
                return Err(AkitaError::InvalidInput(
                    "committed source exceeds the scheduled coefficient bound".into(),
                ));
            }
        }
        Ok(())
    }

    fn single_fits(&self, shape: DigitShape) -> bool {
        let half = 1u128 << (shape.log_basis - 1);
        (St::NEGATIVE_ABS <= half && St::POSITIVE < half)
            || self.accepted.is_some_and(|bounds| {
                bounds.preserves_carrier(St::NEGATIVE_ABS, St::POSITIVE)
                    && bounds.negative_abs.is_some_and(|bound| bound <= half)
                    && bounds.positive.is_some_and(|bound| bound < half)
            })
    }

    /// Whether one-digit rows equal the values themselves: the carrier or
    /// the accepted interval proves it, or the scanned extrema show it.
    fn digits_fit(&self, scan: &Option<Scan>, shape: DigitShape) -> bool {
        let half = 1i64 << (shape.log_basis - 1);
        let extrema = self
            .known
            .map(|known| (known.min, known.max))
            .or(scan.as_ref().map(|scan| (scan.min, scan.max)));
        self.single_fits(shape) || extrema.is_some_and(|(min, max)| min >= -half && max < half)
    }

    /// Rings `rings` of the zero-extended source, borrowed from resident
    /// storage when fully live and otherwise staged in `raw`.
    fn source_rings<'s>(
        &'s self,
        rings: Range<usize>,
        raw: &'s mut [[St::Value; D]],
        scan: &mut Option<Scan>,
    ) -> Result<&'s [[St::Value; D]], AkitaError> {
        if rings.start > rings.end || rings.end > self.num_rings || raw.len() < rings.len() {
            return Err(AkitaError::InvalidInput(
                "signed block range exceeds its source".into(),
            ));
        }
        if rings.end <= self.len / D {
            if let Some(values) = self.storage.resident() {
                let rows = &values.as_chunks::<D>().0[rings];
                track(scan, rows.as_flattened());
                self.check(scan)?;
                return Ok(rows);
            }
        }
        let raw = &mut raw[..rings.len()];
        let start = rings.start * D;
        let live = self.len.saturating_sub(start).min(rings.len() * D);
        let (live_raw, tail) = raw.as_flattened_mut().split_at_mut(live);
        if live != 0 {
            self.storage.load(start, live_raw);
            track(scan, live_raw);
        }
        tail.fill(St::Value::default());
        self.check(scan)?;
        Ok(raw)
    }

    /// Writes the digit rows of `rings` into `out`, `num_digits` per ring.
    fn write_rows<O: Copy>(
        &self,
        rings: Range<usize>,
        shape: DigitShape,
        raw: &mut [[St::Value; D]],
        out: &mut [[O; D]],
        narrow: impl Fn(i32) -> O,
        decompose: impl Fn(&[St::Value; D], &mut [[O; D]]),
    ) -> Result<(), AkitaError> {
        let single = shape.num_digits == 1;
        let mut scan = self.scan(single && !self.single_fits(shape));
        let source = self.source_rings(rings, raw, &mut scan)?;
        if single && self.digits_fit(&scan, shape) {
            for (dst, &value) in out.as_flattened_mut().iter_mut().zip(source.as_flattened()) {
                *dst = narrow(value.widen());
            }
        } else {
            for (ring, planes) in source.iter().zip(out.chunks_mut(shape.num_digits)) {
                decompose(ring, planes);
            }
        }
        Ok(())
    }
}

pub(crate) struct SignedScratch<F: Field + CanonicalEncoding, V, const D: usize> {
    params: BalancedDecomposePow2Params<F>,
    raw: Vec<[V; D]>,
    /// Digit rows per request; the row buffers are allocated on first use.
    width: usize,
    i8: Vec<[i8; D]>,
    i16: Vec<[i16; D]>,
}

impl<F: Field + CanonicalEncoding, V: Copy + Default, const D: usize> SignedScratch<F, V, D> {
    fn new(shape: DigitShape, max_rings: usize) -> Self {
        Self {
            params: BalancedDecomposePow2Params::new(shape.num_digits, shape.log_basis),
            raw: vec![[V::default(); D]; max_rings],
            width: max_rings * shape.num_digits,
            i8: Vec::new(),
            i16: Vec::new(),
        }
    }
}

fn row_buffer<T: Copy + Default, const D: usize>(
    rows: &mut Vec<[T; D]>,
    width: usize,
) -> &mut [[T; D]] {
    if rows.len() < width {
        rows.resize(width, [T::default(); D]);
    }
    rows
}

impl<F, St, const D: usize> RingValueSource<F, D> for SignedBlockDigits<'_, F, St, D>
where
    F: Field,
    St: SignedStorage,
    [St::Value; D]: RingValues<F, D>,
{
    type Values<'a>
        = [St::Value; D]
    where
        Self: 'a;
    fn num_rings(&self) -> usize {
        self.num_rings
    }
    fn values(&self, ring: usize) -> Result<Self::Values<'_>, AkitaError> {
        if ring >= self.num_rings {
            return Err(AkitaError::InvalidInput(
                "ring value index is outside the source".into(),
            ));
        }
        let mut values = [St::Value::default(); D];
        let start = ring * D;
        let live = self.len.saturating_sub(start).min(D);
        if live != 0 {
            self.storage.load(start, &mut values[..live]);
        }
        Ok(values)
    }
}

impl<F, St, const D: usize> BlockDigits<D> for SignedBlockDigits<'_, F, St, D>
where
    F: Field + CanonicalEncoding,
    St: SignedStorage,
    [St::Value; D]: RingValues<F, D>,
{
    type Scratch = SignedScratch<F, St::Value, D>;
    type Planes<'a>
        = DigitPlanes<'a, D>
    where
        Self: 'a;
    fn num_rings(&self) -> usize {
        self.num_rings
    }
    fn scratch(&self, shape: DigitShape, max_rings: usize) -> Self::Scratch {
        SignedScratch::new(shape, max_rings)
    }
    fn digit_abs_bound(&self, shape: DigitShape) -> u64 {
        1 << (shape.log_basis - 1)
    }
    fn i8_digit_span(&self, shape: DigitShape) -> Option<I8DigitSpan> {
        matches!(
            SignedDigitKernel::for_log_basis(shape.log_basis),
            Some(SignedDigitKernel::I8)
        )
        .then_some(if shape.log_basis <= 7 {
            I8DigitSpan::Half
        } else {
            I8DigitSpan::Full
        })
    }
    fn digit_planes<'a>(
        &'a self,
        ring: usize,
        shape: DigitShape,
        s: &'a mut Self::Scratch,
    ) -> Result<Self::Planes<'a>, AkitaError> {
        match SignedDigitBasis::new(shape.log_basis)?.kernel {
            SignedDigitKernel::I8 => Ok(DigitPlanes::I8(self.rows_i8(ring..ring + 1, shape, s)?)),
            SignedDigitKernel::I16 => Ok(DigitPlanes::I16(
                &self.rows_i16(ring..ring + 1, shape, s)?[..shape.num_digits],
            )),
        }
    }
    fn try_accumulate_shifted_narrow(
        &self,
        ring: usize,
        shape: DigitShape,
        shifted: &ShiftedChallenge,
        shift: &mut ShiftScratch<D>,
        acc: &mut [i16; D],
    ) -> Result<bool, AkitaError> {
        if shape.num_digits != 1
            || self.check_required
            || self.known.is_some_and(|known| !known.within_bounds)
            || ring >= self.num_rings
            || SignedDigitKernel::for_log_basis(shape.log_basis) != Some(SignedDigitKernel::I8)
        {
            return Ok(false);
        }
        let start = ring * D;
        let live = self.len.saturating_sub(start).min(D);
        if live == 0 {
            return Ok(true);
        }
        let half = 1i64 << (shape.log_basis - 1);
        let handled = shifted_mul_acc_fused_i8(
            shifted,
            shift,
            acc,
            half,
            |dst| match self.storage.load_negated_binary_01(start, &mut dst[..live]) {
                Some(Ok(_)) => {
                    let all_zero = verify_binary_01(&dst[..live])?;
                    if live < D {
                        dst[live..].fill(0);
                    }
                    Some(all_zero)
                }
                _ => None,
            },
            |dst| {
                if !self.storage.load_i8_direct(start, &mut dst[..live]) {
                    return false;
                }
                if live < D {
                    dst[live..].fill(0);
                }
                true
            },
        );
        Ok(handled)
    }
}

/// Verify that every byte in `vals` lies in `{0, 1}`, returning `Some(all_zero)`
/// or `None` if any byte has a bit above bit 0 set.
#[inline]
fn verify_binary_01(vals: &[i8]) -> Option<bool> {
    let mut bad = 0_u8;
    let mut any = 0_u8;
    for &v in vals {
        let b = v as u8;
        bad |= b & 0xFE;
        any |= b;
    }
    (bad == 0).then_some(any == 0)
}

impl<F, St, const D: usize> SignedBlockDigits<'_, F, St, D>
where
    F: Field + CanonicalEncoding,
    St: SignedStorage,
    [St::Value; D]: RingValues<F, D>,
{
    /// The packed words of one stored ring of a negated-bit source, `D / 64`
    /// words whose bit `i` is set when coefficient `i` of the ring is `-1`,
    /// or `None` when the storage lends no words for it or the ring is not
    /// stored whole.
    pub(crate) fn borrowed_negated_binary_u64_ring(&self, ring: usize) -> Option<&[u64]> {
        if ring >= self.num_rings || !D.is_multiple_of(64) {
            return None;
        }
        let start = ring.checked_mul(D)?;
        if start.checked_add(D)? > self.len {
            return None;
        }
        let words = self.storage.borrowed_negated_binary_u64(start, D)?;
        (words.len() == D / 64).then_some(words)
    }

    /// Decode one ring directly as `{0, 1}` bits for a negated-bit source,
    /// enforcing that every live coefficient lies in `{-1, 0}`. Returns `None`
    /// when the storage has no direct negated-bit decode path.
    pub(crate) fn values_negated_binary_01(
        &self,
        ring: usize,
    ) -> Option<Result<[i8; D], AkitaError>> {
        if ring >= self.num_rings {
            return Some(Err(AkitaError::InvalidInput(
                "ring value index is outside the source".into(),
            )));
        }
        let mut values = [0i8; D];
        let start = ring * D;
        let live = self.len.saturating_sub(start).min(D);
        if live == 0 {
            return Some(Ok(values));
        }
        match self
            .storage
            .load_negated_binary_01(start, &mut values[..live])?
        {
            Ok(_) if verify_binary_01(&values[..live]).is_some() => Some(Ok(values)),
            _ => Some(Err(AkitaError::InvalidInput(
                "negated-bit packing ring contains coefficient outside {-1, 0}".into(),
            ))),
        }
    }

    fn rows_negated_binary_01<'a>(
        &'a self,
        rings: Range<usize>,
        shape: DigitShape,
        s: &'a mut SignedScratch<F, St::Value, D>,
    ) -> crate::sources::block_digits::NegatedBinaryRows<'a, D> {
        if !self.is_negated_binary(shape) {
            return None;
        }
        if rings.start > rings.end || rings.end > self.num_rings {
            return Some(Err(AkitaError::InvalidInput(
                "signed block range exceeds its source".into(),
            )));
        }
        let width = rings.len();
        let out = &mut row_buffer(&mut s.i8, width)[..width];
        let start = rings.start * D;
        let live = self.len.saturating_sub(start).min(width * D);
        let (live_out, tail) = out.as_flattened_mut().split_at_mut(live);
        if live == 0 {
            tail.fill(0);
            return Some(Ok((out, true)));
        }
        match self.storage.load_negated_binary_01(start, live_out)? {
            Ok(_) => {}
            Err(err) => return Some(Err(err)),
        }
        let Some(all_zero) = verify_binary_01(live_out) else {
            return Some(Err(AkitaError::InvalidInput(
                "negated-bit plane contains coefficient outside {-1, 0}".into(),
            )));
        };
        tail.fill(0);
        Some(Ok((out, all_zero)))
    }

    fn rows_i8<'a>(
        &'a self,
        rings: Range<usize>,
        shape: DigitShape,
        s: &'a mut SignedScratch<F, St::Value, D>,
    ) -> Result<&'a [[i8; D]], AkitaError> {
        if shape.num_digits == 1 && rings.start <= rings.end && rings.end <= self.len / D {
            if let Some(rows) = self.storage.borrowed_i8::<D>(rings.clone()) {
                let mut scan = self.scan(!self.single_fits(shape));
                track(&mut scan, rows.as_flattened());
                self.check(&scan)?;
                if self.digits_fit(&scan, shape) {
                    return Ok(rows);
                }
            }
        }
        let width = rings.len() * shape.num_digits;
        let SignedScratch {
            params, raw, i8, ..
        } = s;
        let out = &mut row_buffer(i8, width)[..width];
        if shape.num_digits == 1 && rings.start <= rings.end && rings.end <= self.num_rings {
            let start = rings.start * D;
            let live = self.len.saturating_sub(start).min(width * D);
            let (live_out, tail) = out.as_flattened_mut().split_at_mut(live);
            let direct_ok = if live == 0 {
                true
            } else {
                self.storage.load_i8_direct(start, live_out)
            };
            if direct_ok {
                let mut scan = self.scan(!self.single_fits(shape));
                if live != 0 {
                    track(&mut scan, live_out);
                }
                tail.fill(0);
                self.check(&scan)?;
                if !self.digits_fit(&scan, shape) {
                    for ring in out.iter_mut() {
                        let copy = *ring;
                        params.decompose_small_signed_into(&copy, std::slice::from_mut(ring));
                    }
                }
                return Ok(out);
            }
        }
        self.write_rows(
            rings,
            shape,
            raw,
            out,
            |value| value as i8,
            |ring, planes| params.decompose_small_signed_into(ring, planes),
        )?;
        Ok(out)
    }

    /// The `I16Rows` contract: every row of the scratch, zero past `rings`.
    fn rows_i16<'a>(
        &'a self,
        rings: Range<usize>,
        shape: DigitShape,
        s: &'a mut SignedScratch<F, St::Value, D>,
    ) -> Result<&'a [[i16; D]], AkitaError> {
        let width = rings.len() * shape.num_digits;
        let SignedScratch {
            params,
            raw,
            width: rows,
            i16,
            ..
        } = s;
        let all = row_buffer(i16, (*rows).max(width));
        let (out, tail) = all.split_at_mut(width);
        self.write_rows(
            rings,
            shape,
            raw,
            out,
            |value| value as i16,
            |ring, planes| params.decompose_small_signed_into(ring, planes),
        )?;
        tail.fill([0; D]);
        Ok(all)
    }
}

impl<F, St, const D: usize> I8Rows<D> for SignedBlockDigits<'_, F, St, D>
where
    F: Field + CanonicalEncoding,
    St: SignedStorage,
    [St::Value; D]: RingValues<F, D>,
{
    type I8Scratch = SignedScratch<F, St::Value, D>;
    fn i8_scratch(&self, shape: DigitShape, max_rings: usize) -> Self::I8Scratch {
        SignedScratch::new(shape, max_rings)
    }
    fn digit_abs_bound(&self, shape: DigitShape) -> u64 {
        <Self as BlockDigits<D>>::digit_abs_bound(self, shape)
    }
    fn is_binary_01(&self, shape: DigitShape) -> bool {
        shape.num_digits == 1
            && self.digits_fit(&None, shape)
            && self
                .known
                .is_some_and(|known| known.within_bounds && known.min >= 0 && known.max <= 1)
    }
    fn is_negated_binary(&self, shape: DigitShape) -> bool {
        shape.num_digits == 1
            && self.digits_fit(&None, shape)
            && self
                .known
                .is_some_and(|known| known.within_bounds && known.min >= -1 && known.max <= 0)
    }
    fn i8_rows<'a>(
        &'a self,
        _block_index: usize,
        block_start: usize,
        rings: Range<usize>,
        shape: DigitShape,
        s: &'a mut Self::I8Scratch,
    ) -> Result<&'a [[i8; D]], AkitaError> {
        self.rows_i8(block_start + rings.start..block_start + rings.end, shape, s)
    }
    fn i8_rows_negated_binary_01<'a>(
        &'a self,
        _block_index: usize,
        block_start: usize,
        rings: Range<usize>,
        shape: DigitShape,
        s: &'a mut Self::I8Scratch,
    ) -> Option<Result<(&'a [[i8; D]], bool), AkitaError>> {
        self.rows_negated_binary_01(block_start + rings.start..block_start + rings.end, shape, s)
    }
    fn borrowed_negated_binary_u64(
        &self,
        _block_index: usize,
        block_start: usize,
        rings: Range<usize>,
        shape: DigitShape,
    ) -> Option<&[u64]> {
        if !self.is_negated_binary(shape) || D < 64 || !D.is_power_of_two() {
            return None;
        }
        let abs_start = block_start.checked_add(rings.start)?.checked_mul(D)?;
        let abs_end = block_start.checked_add(rings.end)?.checked_mul(D)?;
        if abs_end > self.len {
            return None;
        }
        let words = self
            .storage
            .borrowed_negated_binary_u64(abs_start, abs_end - abs_start)?;
        if words.len() != rings.len() * (D / 64) {
            return None;
        }
        Some(words)
    }
}

impl<F, St, const D: usize> I16Rows<D> for SignedBlockDigits<'_, F, St, D>
where
    F: Field + CanonicalEncoding,
    St: SignedStorage,
    [St::Value; D]: RingValues<F, D>,
{
    type I16Scratch = SignedScratch<F, St::Value, D>;
    fn i16_scratch(&self, shape: DigitShape, max_rings: usize) -> Self::I16Scratch {
        SignedScratch::new(shape, max_rings)
    }
    fn i16_rows<'a>(
        &'a self,
        rings: Range<usize>,
        shape: DigitShape,
        s: &'a mut Self::I16Scratch,
    ) -> Result<&'a [[i16; D]], AkitaError> {
        self.rows_i16(rings, shape, s)
    }
}

#[cfg(any(test, feature = "false-claim-test-seam"))]
pub(crate) mod signed_bound_fault {
    use std::cell::Cell;

    thread_local! {
        static RELAXED: Cell<bool> = const { Cell::new(false) };
    }

    #[inline]
    pub(crate) fn is_relaxed() -> bool {
        RELAXED.with(Cell::get)
    }

    /// Run `f` with the prover-side signed coefficient bound check bypassed on
    /// the calling thread so tests can commit a signed value in `[-4, 3]`
    /// outside `[-1, 0]` and verify that the downstream bit test refuses it.
    pub fn with_relaxed_signed_bound<R>(f: impl FnOnce() -> R) -> R {
        struct Reset(bool);
        impl Drop for Reset {
            fn drop(&mut self) {
                RELAXED.with(|flag| flag.set(self.0));
            }
        }
        let prev = RELAXED.with(|flag| flag.replace(true));
        let _guard = Reset(prev);
        f()
    }
}

#[cfg(not(any(test, feature = "false-claim-test-seam")))]
pub(crate) mod signed_bound_fault {
    #[inline]
    pub(crate) fn is_relaxed() -> bool {
        false
    }
}

#[cfg(test)]
mod extrema_tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingDecoder {
        values: Vec<i8>,
        fast: Option<(i8, i8)>,
        decode_calls: AtomicUsize,
    }

    impl SignedBlockDecoder for CountingDecoder {
        fn decode_i8(&self, start: usize, out: &mut [i8]) {
            self.decode_calls.fetch_add(1, Ordering::Relaxed);
            out.copy_from_slice(&self.values[start..start + out.len()]);
        }

        fn exact_extrema_i8(&self, _len: usize) -> Option<(i8, i8)> {
            self.fast
        }
    }

    #[test]
    fn signed_extrema_uses_decoder_fast_path_and_clamps_zero() {
        let dec = CountingDecoder {
            values: vec![-1, -1, 0, -1],
            fast: Some((-1, -1)),
            decode_calls: AtomicUsize::new(0),
        };
        let ext = signed_extrema(SignedValues::DecodedI8(&dec), dec.values.len());
        assert_eq!(ext, (-1, 0));
        assert_eq!(dec.decode_calls.load(Ordering::Relaxed), 0);

        let fallback = CountingDecoder {
            values: vec![-2, 0, 3, -1],
            fast: None,
            decode_calls: AtomicUsize::new(0),
        };
        let ext_fb = signed_extrema(SignedValues::DecodedI8(&fallback), fallback.values.len());
        assert_eq!(ext_fb, (-2, 3));
        assert!(fallback.decode_calls.load(Ordering::Relaxed) > 0);
    }
}
