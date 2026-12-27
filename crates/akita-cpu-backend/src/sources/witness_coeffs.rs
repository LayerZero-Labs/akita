//! Stored coefficients of a recursive witness.
//!
//! A witness is held in one [`WitnessCoeffs`] store. A kernel with a path for
//! every store implements [`CoeffKernel`] and runs through
//! [`WitnessCoeffs::dispatch`]: one branch per call, and inside it code
//! monomorphized for that store's [`CoeffView`]. An engine with a path for one
//! store only reads it through [`WitnessCoeffs::packed`].

use std::ops::Range;

use akita_algebra::ring::cyclotomic::BalancedDecomposePow2Params;
use akita_error::{checked, AkitaError};
use akita_params::sis::balanced_digit_representable_bounds;
use akita_params::{WitnessCoeffBound, MAX_I8_LOG_BASIS};
use akita_sumcheck::CompactPairFoldLut;
use jolt_field::solinas::parallel::*;
use jolt_field::{CanonicalEncoding, Field, Unreduced};

use crate::sources::block_digits::{
    BlockDigits, DecomposedDigits, I16Rows, I8Rows, PackedDigits, RingValueSource,
};
use crate::sources::packed_digits::{PackedSignedDigitView, PackedSignedDigits, SignedDigitBounds};

mod i16_coeffs;

#[cfg(test)]
pub(crate) use i16_coeffs::I16CoeffView;
pub(crate) use i16_coeffs::I16Coeffs;

/// The coefficients of one recursive witness, in the narrowest store that
/// holds them.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum WitnessCoeffs {
    /// Bit-packed signed coefficients of at most eight bits.
    Packed(PackedSignedDigits),
    /// Signed 16-bit coefficients, at least one outside the packed range.
    I16(I16Coeffs),
}

impl Default for WitnessCoeffs {
    fn default() -> Self {
        Self::Packed(PackedSignedDigits::default())
    }
}

impl WitnessCoeffs {
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Packed(digits) => digits.len(),
            Self::I16(cells) => cells.len(),
        }
    }

    pub(crate) fn extrema(&self) -> CoeffExtrema {
        match self {
            Self::Packed(digits) => digits.view().extrema(),
            Self::I16(cells) => cells.extrema(),
        }
    }

    /// The exact extrema of the coefficients at `range`.
    pub(crate) fn range_extrema(&self, range: Range<usize>) -> Result<CoeffExtrema, AkitaError> {
        match self {
            Self::Packed(digits) => Ok(digits.view().slice(range)?.scan_bounds().into()),
            Self::I16(cells) => cells.range_extrema(range),
        }
    }

    /// The two's-complement width a coefficient is stored in.
    pub(crate) fn signed_bit_width(&self) -> u8 {
        match self {
            Self::Packed(digits) => digits.bit_width(),
            Self::I16(_) => 16,
        }
    }

    /// The packed store, for engines that have no path for another store.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::UnsupportedSchedule`] for any other store, which
    /// the prover admission (`akita_params::PROVER_CAPACITY`) keeps away
    /// from such an engine.
    pub(crate) fn packed(&self) -> Result<&PackedSignedDigits, AkitaError> {
        match self {
            Self::Packed(digits) => Ok(digits),
            Self::I16(_) => Err(packed_only()),
        }
    }

    /// [`Self::packed`] by value.
    pub(crate) fn into_packed(self) -> Result<PackedSignedDigits, AkitaError> {
        match self {
            Self::Packed(digits) => Ok(digits),
            Self::I16(_) => Err(packed_only()),
        }
    }

    #[inline]
    pub(crate) fn dispatch<K: CoeffKernel>(&self, kernel: K) -> K::Output {
        match self {
            Self::Packed(digits) => kernel.run(digits.view()),
            Self::I16(cells) => kernel.run(cells.view()),
        }
    }

    /// [`CoeffView::first_bind`] over the store.
    pub(crate) fn first_bind<E: Field + Unreduced>(&self, r: E) -> Vec<E> {
        self.dispatch(FirstBind(r))
    }
}

fn packed_only() -> AkitaError {
    AkitaError::UnsupportedSchedule(
        "this prover engine has no kernel for 16-bit witness cells".into(),
    )
}

struct FirstBind<E>(E);

impl<E: Field + Unreduced> CoeffKernel for FirstBind<E> {
    type Output = Vec<E>;

    fn run<S: CoeffView>(self, view: S) -> Vec<E> {
        view.first_bind(self.0)
    }
}

/// Extrema of a store's coefficients: the largest magnitude of a negative
/// coefficient and the largest nonnegative coefficient, each zero when there
/// is none.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct CoeffExtrema {
    negative_abs_max: u16,
    positive_max: u16,
}

impl CoeffExtrema {
    pub(crate) fn from_min_max(min: i16, max: i16) -> Self {
        Self {
            negative_abs_max: min.min(0).unsigned_abs(),
            positive_max: max.max(0).unsigned_abs(),
        }
    }

    pub(crate) fn negative_abs_max(self) -> u16 {
        self.negative_abs_max
    }

    pub(crate) fn positive_max(self) -> u16 {
        self.positive_max
    }

    /// Whether every coefficient `c` satisfies `-abs_bound <= c < abs_bound`.
    pub(crate) fn fits_balanced_abs(self, abs_bound: u64) -> bool {
        u64::from(self.negative_abs_max) <= abs_bound && u64::from(self.positive_max) < abs_bound
    }

    /// Whether every coefficient lies in the balanced base-`2^log_basis`
    /// interval `[-2^(log_basis - 1), 2^(log_basis - 1) - 1]`.
    pub(crate) fn fits_balanced_log_basis(self, log_basis: u32) -> bool {
        akita_params::balanced_signed_digit_abs_bound(log_basis)
            .is_some_and(|abs_bound| self.fits_balanced_abs(abs_bound))
    }

    /// Whether `bound` admits every coefficient, under its producer's
    /// convention.
    pub(crate) fn fits(self, bound: WitnessCoeffBound) -> bool {
        bound.admits(
            u64::from(self.negative_abs_max),
            u64::from(self.positive_max),
        )
    }

    /// Whether every coefficient is a signed byte, the range of the packed
    /// store.
    pub(crate) fn fits_packed(self) -> bool {
        self.fits_balanced_log_basis(MAX_I8_LOG_BASIS)
    }

    /// Whether `num_digits` balanced digits of radix `2^log_basis` represent
    /// every coefficient ([`balanced_digit_representable_bounds`]).
    pub(crate) fn fits_balanced_digits(self, log_basis: u32, num_digits: usize) -> bool {
        let (negative, positive) = balanced_digit_representable_bounds(log_basis, num_digits);
        u128::from(self.negative_abs_max) <= negative && u128::from(self.positive_max) <= positive
    }

    /// The largest magnitude of a coefficient.
    pub(crate) fn abs_max(self) -> u64 {
        u64::from(self.negative_abs_max.max(self.positive_max))
    }
}

impl From<SignedDigitBounds> for CoeffExtrema {
    fn from(bounds: SignedDigitBounds) -> Self {
        Self {
            negative_abs_max: u16::from(bounds.negative_abs_max()),
            positive_max: u16::from(bounds.positive_max()),
        }
    }
}

/// Read access to one store's coefficients: a borrowed view, passed by value.
pub(crate) trait CoeffView: Copy + Sync {
    /// A coefficient converts to `i16`, so kernels may form `w1 - w0` in
    /// `i32` and [`CoeffExtrema`] holds every magnitude in `u16`.
    /// `Coeff::default()` is the zero coefficient.
    type Coeff: Copy + Default + Into<i16> + Into<i32>;

    /// A store of this view's kind holding `coeffs`.
    fn store(coeffs: Vec<Self::Coeff>) -> WitnessCoeffs;

    fn len(self) -> usize;

    /// The coefficient at `index`, or `None` at or past [`Self::len`].
    fn get(self, index: usize) -> Option<Self::Coeff>;

    /// [`Self::get`] at an index the caller has already bounds-checked.
    #[inline(always)]
    fn at(self, index: usize) -> Self::Coeff {
        self.get(index).expect("coefficient index is in bounds")
    }

    fn iter(self) -> impl Iterator<Item = Self::Coeff>;

    /// Copies the `out.len()` coefficients from `start` into `out`, or returns
    /// an error if they run past [`Self::len`].
    fn read_range(self, start: usize, out: &mut [Self::Coeff]) -> Result<(), AkitaError>;

    /// Bounds every coefficient of the view, and is exact for a view over its
    /// whole store: a slice reports its store's extrema.
    fn extrema(self) -> CoeffExtrema;

    /// The Stage 2 first bind: `w[2j] + r * (w[2j + 1] - w[2j])` for every
    /// pair `j`, with `w` zero past [`Self::len`].
    fn first_bind<E: Field + Unreduced>(self, r: E) -> Vec<E>;

    /// The first `num_rings` rings of `D` consecutive coefficients, with zero
    /// coefficients past [`Self::len`].
    fn rings<F: Field, const D: usize>(
        self,
        num_rings: usize,
    ) -> Result<impl RingValueSource<F, D>, AkitaError>;

    /// [`Self::rings`] as one digit plane per ring, read in blocks: the fold
    /// reads [`BlockDigits`] and the commitment [`I8Rows`] or [`I16Rows`].
    fn block_digits<const D: usize>(
        self,
        num_rings: usize,
    ) -> Result<impl BlockDigits<D> + I8Rows<D> + I16Rows<D>, AkitaError>;

    /// [`Self::rings`], each ring split into the balanced digit planes of
    /// `params`, for a commitment with more than one inner digit.
    fn decomposed_digits<F: Field + CanonicalEncoding, const D: usize>(
        self,
        num_rings: usize,
        params: BalancedDecomposePow2Params<F>,
    ) -> Result<impl I8Rows<D> + I16Rows<D>, AkitaError>;

    /// Maps whole 64-coefficient blocks directly in the packed store when the
    /// view is packed; returns `None` for other stores.
    fn try_map_packed_64(
        self,
        _transform: impl Fn(&[i8; 64]) -> [i8; 64] + Sync,
    ) -> Option<Result<WitnessCoeffs, AkitaError>> {
        None
    }
}

/// A computation over one store's coefficients, monomorphized per view.
pub(crate) trait CoeffKernel {
    type Output;

    fn run<S: CoeffView>(self, view: S) -> Self::Output;
}

impl CoeffView for PackedSignedDigitView<'_> {
    type Coeff = i8;

    fn store(coeffs: Vec<i8>) -> WitnessCoeffs {
        WitnessCoeffs::Packed(PackedSignedDigits::from_i8_digits_auto(coeffs))
    }

    #[inline(always)]
    fn len(self) -> usize {
        PackedSignedDigitView::len(self)
    }

    #[inline(always)]
    fn get(self, index: usize) -> Option<i8> {
        PackedSignedDigitView::get(self, index)
    }

    #[inline(always)]
    fn iter(self) -> impl Iterator<Item = i8> {
        PackedSignedDigitView::iter(self)
    }

    /// Decodes whole 64-digit blocks at once.
    #[inline(always)]
    fn read_range(self, start: usize, out: &mut [i8]) -> Result<(), AkitaError> {
        self.decode_range(start, out).map(drop)
    }

    fn extrema(self) -> CoeffExtrema {
        self.bounds().into()
    }

    /// Folds through a lookup table over the stored extrema.
    fn first_bind<E: Field + Unreduced>(self, r: E) -> Vec<E> {
        let bounds = self.bounds();
        let lut = CompactPairFoldLut::from_contiguous_range(
            -i16::from(bounds.negative_abs_max()),
            i16::from(bounds.positive_max()),
            r,
        );
        fold_compact_pairs(self, &lut)
    }

    fn rings<F: Field, const D: usize>(
        self,
        num_rings: usize,
    ) -> Result<impl RingValueSource<F, D>, AkitaError> {
        packed_rings::<D>(self, num_rings)
    }

    fn block_digits<const D: usize>(
        self,
        num_rings: usize,
    ) -> Result<impl BlockDigits<D> + I8Rows<D> + I16Rows<D>, AkitaError> {
        packed_rings::<D>(self, num_rings)
    }

    fn decomposed_digits<F: Field + CanonicalEncoding, const D: usize>(
        self,
        num_rings: usize,
        params: BalancedDecomposePow2Params<F>,
    ) -> Result<impl I8Rows<D> + I16Rows<D>, AkitaError> {
        Ok(DecomposedDigits {
            rings: packed_rings::<D>(self, num_rings)?,
            params,
        })
    }

    fn try_map_packed_64(
        self,
        transform: impl Fn(&[i8; 64]) -> [i8; 64] + Sync,
    ) -> Option<Result<WitnessCoeffs, AkitaError>> {
        Some(
            self.map_blocks_with_one_extra_bit(transform)
                .map(WitnessCoeffs::Packed),
        )
    }
}

/// The first `num_rings` rings of `D` consecutive digits, zero-padded.
fn packed_rings<const D: usize>(
    digits: PackedSignedDigitView<'_>,
    num_rings: usize,
) -> Result<PackedDigits<'_>, AkitaError> {
    let len = checked::product([num_rings, D])
        .ok_or_else(|| AkitaError::InvalidInput("ring source extent overflow".into()))?;
    Ok(PackedDigits {
        digits: digits.zero_padded(len.max(digits.len()))?,
        num_rings,
    })
}

/// `lut.fold(w[2j], w[2j + 1])` for every pair `j` of `digits`, with `w`
/// zero past its length.
pub(crate) fn fold_compact_pairs<E: Field>(
    digits: PackedSignedDigitView<'_>,
    lut: &CompactPairFoldLut<E>,
) -> Vec<E> {
    cfg_into_iter!(0..digits.len().div_ceil(2))
        .map(|j| {
            lut.fold(
                digits.get(2 * j).map_or(0, i16::from),
                digits.get(2 * j + 1).map_or(0, i16::from),
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolt_field::{Ext2, ExtField, Prime64Offset59, Ring};

    #[test]
    fn packed_first_bind_folds_pairs_over_stored_extrema_and_zero_padding() {
        type F = Prime64Offset59;
        type E = Ext2<F>;
        let r = E::from_base_fn(|i| F::from_u64(19 + 7 * i as u64));
        for digits in [
            vec![],
            vec![0],
            vec![3, 1, 2],
            vec![-4, -1, -2],
            vec![1, 2, 3, 1, 2, 3],
            vec![-128, 127, 0],
            vec![127, -128, -128, 127, 5],
            vec![-128, -128, 127, 127],
        ] {
            let packed = PackedSignedDigits::from_i8_digits_auto(digits.clone());
            let expected = digits
                .chunks(2)
                .map(|pair| {
                    let left = E::from_i64(i64::from(pair[0]));
                    let right = E::from_i64(i64::from(pair.get(1).copied().unwrap_or(0)));
                    left + r * (right - left)
                })
                .collect::<Vec<_>>();
            assert_eq!(packed.view().first_bind(r), expected, "{digits:?}");
        }
    }
}
