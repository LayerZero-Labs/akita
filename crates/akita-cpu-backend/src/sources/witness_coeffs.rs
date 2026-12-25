//! Stored coefficients of a recursive witness.
//!
//! A witness is held in one [`WitnessCoeffs`] store. A kernel with a path for
//! every store implements [`CoeffKernel`] and runs through
//! [`WitnessCoeffs::dispatch`]: one branch per call, and inside it code
//! monomorphized for that store's [`CoeffSlab`]. An engine with a path for one
//! store only reads it through [`WitnessCoeffs::packed`].

use akita_error::{checked, AkitaError};
use akita_sumcheck::CompactPairFoldLut;
use jolt_field::solinas::parallel::*;
use jolt_field::{Field, Unreduced};

use crate::sources::block_digits::{PackedDigits, RingValueSource};
use crate::sources::packed_digits::{PackedSignedDigitView, PackedSignedDigits};

/// The coefficients of one recursive witness.
///
/// Extension seam: projected L2 norm check (#538). 16-bit witness cells add an
/// I16 variant here, with a `CoeffSlab` over its cells.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum WitnessCoeffs {
    /// Bit-packed signed coefficients of at most eight bits.
    Packed(PackedSignedDigits),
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
        }
    }

    pub(crate) fn extrema(&self) -> CoeffExtrema {
        match self {
            Self::Packed(digits) => digits.view().extrema(),
        }
    }

    /// The packed store, for engines that have no path for another store.
    pub(crate) fn packed(&self) -> Result<&PackedSignedDigits, AkitaError> {
        match self {
            Self::Packed(digits) => Ok(digits),
        }
    }

    /// [`Self::packed`] by value.
    pub(crate) fn into_packed(self) -> Result<PackedSignedDigits, AkitaError> {
        match self {
            Self::Packed(digits) => Ok(digits),
        }
    }

    #[inline]
    pub(crate) fn dispatch<K: CoeffKernel>(&self, kernel: K) -> K::Output {
        match self {
            Self::Packed(digits) => kernel.run(digits.view()),
        }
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
    pub(crate) fn negative_abs_max(self) -> u16 {
        self.negative_abs_max
    }

    pub(crate) fn positive_max(self) -> u16 {
        self.positive_max
    }
}

/// Read access to one store's coefficients: a borrowed view, passed by value.
pub(crate) trait CoeffSlab: Copy + Sync {
    /// A cell converts to `i16`, so kernels may form `w1 - w0` in `i32` and
    /// [`CoeffExtrema`] holds every magnitude in `u16`.
    type Cell: Copy + Into<i16> + Into<i32>;

    fn len(self) -> usize;

    /// The coefficient at `index`, or `None` at or past [`Self::len`].
    fn get(self, index: usize) -> Option<Self::Cell>;

    /// [`Self::get`] at an index the caller has already bounds-checked.
    #[inline(always)]
    fn at(self, index: usize) -> Self::Cell {
        self.get(index).expect("coefficient index is in bounds")
    }

    fn iter(self) -> impl Iterator<Item = Self::Cell>;

    /// Bounds every coefficient of the slab, and is exact for a slab over its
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
}

/// A computation over one store's coefficients, monomorphized per slab.
pub(crate) trait CoeffKernel {
    type Output;

    fn run<S: CoeffSlab>(self, slab: S) -> Self::Output;
}

impl CoeffSlab for PackedSignedDigitView<'_> {
    type Cell = i8;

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

    fn extrema(self) -> CoeffExtrema {
        let bounds = self.bounds();
        CoeffExtrema {
            negative_abs_max: u16::from(bounds.negative_abs_max()),
            positive_max: u16::from(bounds.positive_max()),
        }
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
        let len = checked::product([num_rings, D])
            .ok_or_else(|| AkitaError::InvalidInput("ring source extent overflow".into()))?;
        Ok(PackedDigits {
            digits: self.zero_padded(len.max(PackedSignedDigitView::len(self)))?,
            num_rings,
        })
    }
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
