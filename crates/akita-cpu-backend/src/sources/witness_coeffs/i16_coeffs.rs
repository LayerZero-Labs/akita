//! The `I16` store: signed 16-bit coefficients, for a witness whose cells
//! leave the packed range.

use std::ops::Range;
use std::sync::Arc;

use akita_algebra::ring::cyclotomic::BalancedDecomposePow2Params;
use akita_error::{checked, AkitaError};
use akita_sumcheck::fold_small_pair;
use jolt_field::solinas::parallel::*;
use jolt_field::{CanonicalEncoding, Field, Unreduced};

use super::{CoeffExtrema, CoeffView, WitnessCoeffs};
use crate::sources::block_digits::{
    BlockDigits, DecomposedDigits, I16CoeffRings, I16Rows, I8Rows, RingValueSource,
};
use crate::sources::packed_digits::PackedSignedDigits;

/// Signed 16-bit coefficients with their exact extrema, at least one
/// coefficient outside the packed range: cells that all fit it are stored
/// packed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct I16Coeffs {
    cells: Arc<Vec<i16>>,
    extrema: CoeffExtrema,
}

impl I16Coeffs {
    pub(crate) fn len(&self) -> usize {
        self.cells.len()
    }

    pub(crate) fn extrema(&self) -> CoeffExtrema {
        self.extrema
    }

    pub(crate) fn view(&self) -> I16CoeffView<'_> {
        I16CoeffView {
            cells: &self.cells,
            extrema: self.extrema,
        }
    }

    pub(crate) fn range_extrema(&self, range: Range<usize>) -> Result<CoeffExtrema, AkitaError> {
        self.cells.get(range).map(coeff_extrema).ok_or_else(|| {
            AkitaError::InvalidInput("16-bit cell range is outside the store".into())
        })
    }

    /// The cells as little-endian pairs of bytes.
    pub(crate) fn to_le_bytes(&self) -> Vec<u8> {
        self.cells
            .iter()
            .flat_map(|cell| cell.to_le_bytes())
            .collect()
    }

    /// Decode `len` cells from little-endian pairs of bytes.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidInput`] when `bytes` is not two bytes per
    /// cell, or when every cell fits the packed range, which has one encoding
    /// only: packed.
    pub(crate) fn from_le_bytes(len: usize, bytes: &[u8]) -> Result<Self, AkitaError> {
        if checked::product([len, 2]) != Some(bytes.len()) {
            return Err(AkitaError::InvalidInput(
                "16-bit cell section length differs from two bytes per cell".into(),
            ));
        }
        let cells = bytes
            .chunks_exact(2)
            .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
            .collect::<Vec<_>>();
        let extrema = coeff_extrema(&cells);
        if extrema.fits_packed() {
            return Err(AkitaError::InvalidInput(
                "16-bit cells that fit the packed range are noncanonical".into(),
            ));
        }
        Ok(Self {
            cells: Arc::new(cells),
            extrema,
        })
    }
}

impl WitnessCoeffs {
    /// The canonical store of `coeffs`: packed when every coefficient is a
    /// signed byte, otherwise `I16`.
    pub fn from_i16_coeffs(coeffs: Vec<i16>) -> Self {
        let extrema = coeff_extrema(&coeffs);
        Self::from_i16_coeffs_with_extrema(coeffs, extrema)
    }

    /// Canonical store of `coeffs` when `extrema` are already exact for
    /// `coeffs`.
    pub(crate) fn from_i16_coeffs_with_extrema(coeffs: Vec<i16>, extrema: CoeffExtrema) -> Self {
        debug_assert_eq!(extrema, coeff_extrema(&coeffs));
        if extrema.fits_packed() {
            return Self::Packed(PackedSignedDigits::from_i8_digits_auto(
                coeffs.into_iter().map(|coeff| coeff as i8).collect(),
            ));
        }
        Self::I16(I16Coeffs {
            cells: Arc::new(coeffs),
            extrema,
        })
    }
}

fn coeff_extrema(coeffs: &[i16]) -> CoeffExtrema {
    let (min, max) = coeffs.iter().fold((0i16, 0i16), |(min, max), &coeff| {
        (min.min(coeff), max.max(coeff))
    });
    CoeffExtrema::from_min_max(min, max)
}

/// A borrowed [`I16Coeffs`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct I16CoeffView<'a> {
    cells: &'a [i16],
    extrema: CoeffExtrema,
}

impl<'a> I16CoeffView<'a> {
    #[cfg(test)]
    pub(crate) fn from_slice(cells: &'a [i16]) -> Self {
        Self {
            cells,
            extrema: coeff_extrema(cells),
        }
    }

    /// The first `num_rings` rings of `D` consecutive coefficients, zero-padded.
    fn ring_coeffs<const D: usize>(
        self,
        num_rings: usize,
    ) -> Result<I16CoeffRings<'a>, AkitaError> {
        checked::product([num_rings, D])
            .ok_or_else(|| AkitaError::InvalidInput("ring source extent overflow".into()))?;
        Ok(I16CoeffRings {
            cells: self.cells,
            num_rings,
            abs_max: self.extrema.abs_max(),
        })
    }
}

impl CoeffView for I16CoeffView<'_> {
    type Coeff = i16;

    fn store(coeffs: Vec<i16>) -> WitnessCoeffs {
        WitnessCoeffs::from_i16_coeffs(coeffs)
    }

    #[inline(always)]
    fn len(self) -> usize {
        self.cells.len()
    }

    #[inline(always)]
    fn get(self, index: usize) -> Option<i16> {
        self.cells.get(index).copied()
    }

    #[inline(always)]
    fn iter(self) -> impl Iterator<Item = i16> {
        self.cells.iter().copied()
    }

    #[inline(always)]
    fn read_range(self, start: usize, out: &mut [i16]) -> Result<(), AkitaError> {
        let cells = start
            .checked_add(out.len())
            .and_then(|end| self.cells.get(start..end))
            .ok_or_else(|| {
                AkitaError::InvalidInput("16-bit cell range is outside the store".into())
            })?;
        out.copy_from_slice(cells);
        Ok(())
    }

    fn extrema(self) -> CoeffExtrema {
        self.extrema
    }

    /// Folds each pair directly: the values are too many to tabulate.
    fn first_bind<E: Field + Unreduced>(self, r: E) -> Vec<E> {
        cfg_chunks!(self.cells, 2)
            .map(|pair| fold_small_pair(pair[0], pair.get(1).copied().unwrap_or(0), r))
            .collect()
    }

    fn rings<F: Field, const D: usize>(
        self,
        num_rings: usize,
    ) -> Result<impl RingValueSource<F, D>, AkitaError> {
        self.ring_coeffs::<D>(num_rings)
    }

    fn block_digits<const D: usize>(
        self,
        num_rings: usize,
    ) -> Result<impl BlockDigits<D> + I8Rows<D> + I16Rows<D>, AkitaError> {
        self.ring_coeffs::<D>(num_rings)
    }

    fn decomposed_digits<F: Field + CanonicalEncoding, const D: usize>(
        self,
        num_rings: usize,
        params: BalancedDecomposePow2Params<F>,
    ) -> Result<impl I8Rows<D> + I16Rows<D>, AkitaError> {
        Ok(DecomposedDigits {
            rings: self.ring_coeffs::<D>(num_rings)?,
            params,
        })
    }
}

#[cfg(test)]
mod tests;
