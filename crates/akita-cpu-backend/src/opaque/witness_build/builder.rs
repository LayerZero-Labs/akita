//! The one writer of a recursive witness, which owns its storage choice.

use crate::sources::packed_digits::PackedSignedDigitWriter;
use crate::sources::witness_coeffs::WitnessCoeffs;
use akita_error::AkitaError;
use akita_params::{WitnessCoeffBound, PROVER_CAPACITY};
use jolt_field::solinas::parallel::*;

/// Digits a promotion widens from the packed store per task.
const PROMOTE_CHUNK: usize = 4096;

/// Writes a recursive witness in physical order into the narrowest store
/// that holds it.
///
/// A witness whose bound ([`akita_params::FoldSchedule::witness_coeff_abs`])
/// lies in the packed range is written by the packed writer at the narrowest
/// width of that bound. A wider bound starts with 8-bit packed digits and
/// promotes when its caller writes rows that its fit check found to leave
/// them ([`Self::write_generated_i16_planes`]): the packed prefix widens to
/// `i16` cells and every later write lands there. A witness that never
/// promoted finishes packed.
pub(crate) struct CpuRecursiveWitnessBuilder {
    cells: BuilderCells,
    /// Whether a write may promote the packed digits to `i16` cells.
    promotes: bool,
}

enum BuilderCells {
    Packed(PackedSignedDigitWriter),
    I16 {
        cells: Vec<i16>,
        /// One past the last written cell.
        position: usize,
    },
}

impl CpuRecursiveWitnessBuilder {
    /// Storage for `len` coefficients within `bound`.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidInput`] when `bound` admits a value no
    /// `i16` cell holds, and the errors of the packed writer.
    pub(crate) fn new(len: usize, bound: WitnessCoeffBound) -> Result<Self, AkitaError> {
        if bound.fits_packed() {
            let half_open_abs = match bound {
                WitnessCoeffBound::HalfOpen(abs) => abs,
                WitnessCoeffBound::Closed(abs) => abs + 1,
            };
            return Ok(Self {
                cells: BuilderCells::Packed(PackedSignedDigitWriter::for_balanced_abs(
                    len,
                    half_open_abs,
                )?),
                promotes: false,
            });
        }
        if !bound.fits_cells(PROVER_CAPACITY.cell_abs) {
            return Err(AkitaError::InvalidInput(format!(
                "witness bound {} does not fit 16-bit cells",
                bound.abs()
            )));
        }
        Ok(Self {
            cells: BuilderCells::Packed(PackedSignedDigitWriter::new(len, 8)?),
            promotes: true,
        })
    }

    pub(crate) fn position(&self) -> usize {
        match &self.cells {
            BuilderCells::Packed(writer) => writer.position(),
            BuilderCells::I16 { position, .. } => *position,
        }
    }

    pub(crate) fn write_at(&mut self, start: usize, digits: &[i8]) -> Result<(), AkitaError> {
        match &mut self.cells {
            BuilderCells::Packed(writer) => writer.write_at(start, digits),
            BuilderCells::I16 { cells, position } => {
                let destination = i16_destination(cells, *position, start, digits.len())?;
                for (cell, &digit) in destination.iter_mut().zip(digits) {
                    *cell = i16::from(digit);
                }
                *position = start + digits.len();
                Ok(())
            }
        }
    }

    /// Whether the witness bound leaves the packed range, so a write may
    /// promote the store to `i16` cells.
    pub(crate) fn promotes(&self) -> bool {
        self.promotes
    }

    /// Generates block-aligned rows straight into packed storage; returns
    /// `false`, writing nothing, where the caller writes them instead.
    pub(crate) fn try_write_generated_planes<const D: usize>(
        &mut self,
        start: usize,
        rows: &[[i32; D]],
        depth: usize,
        generate: impl Fn(&[i32; D], &mut [[i8; D]]) + Sync,
    ) -> Result<bool, AkitaError> {
        match &mut self.cells {
            BuilderCells::Packed(writer) => {
                writer.try_write_generated_planes(start, rows, depth, generate)
            }
            BuilderCells::I16 { .. } => Ok(false),
        }
    }

    /// Generates block rows straight into `i16` cells, promoting the store
    /// first: the response digits of a projected-L2 level some of whose
    /// digits leave `i8`.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidInput`] on a witness whose bound keeps it
    /// packed, on a write out of physical order, or when the rows' cell count
    /// overflows; [`AkitaError::InvalidSize`] when the rows run past the
    /// witness; and the errors of the promotion.
    pub(crate) fn write_generated_i16_planes<const D: usize>(
        &mut self,
        start: usize,
        rows: &[[i32; D]],
        depth: usize,
        generate: impl Fn(&[i32; D], &mut [[i16; D]]) + Sync,
    ) -> Result<(), AkitaError> {
        if matches!(self.cells, BuilderCells::Packed(_)) {
            if !self.promotes {
                return Err(AkitaError::InvalidInput(
                    "a witness value leaves the packed range its bound declares".into(),
                ));
            }
            self.promote()?;
        }
        let BuilderCells::I16 { cells, position } = &mut self.cells else {
            return Err(AkitaError::Internal(
                "a promoted recursive witness writer holds packed digits".into(),
            ));
        };
        let len = rows
            .len()
            .checked_mul(depth)
            .and_then(|planes| planes.checked_mul(D))
            .ok_or_else(|| AkitaError::InvalidInput("generated plane extent overflow".into()))?;
        let destination = i16_destination(cells, *position, start, len)?;
        if depth > 0 {
            let (planes, _) = destination.as_chunks_mut::<D>();
            cfg_chunks_mut!(planes, depth)
                .zip(cfg_iter!(rows))
                .for_each(|(planes, row)| generate(row, planes));
        }
        *position = start + len;
        Ok(())
    }

    pub(crate) fn finish(self) -> Result<WitnessCoeffs, AkitaError> {
        match self.cells {
            BuilderCells::Packed(writer) => writer.finish().map(WitnessCoeffs::Packed),
            BuilderCells::I16 { cells, .. } => Ok(WitnessCoeffs::from_i16_coeffs(cells)),
        }
    }

    /// Moves the packed digits written so far into `i16` cells; the cells
    /// past them, which no write has reached, stay zero. A failure leaves the
    /// writer empty.
    fn promote(&mut self) -> Result<(), AkitaError> {
        let empty = BuilderCells::I16 {
            cells: Vec::new(),
            position: 0,
        };
        let BuilderCells::Packed(writer) = std::mem::replace(&mut self.cells, empty) else {
            return Ok(());
        };
        let position = writer.position();
        let digits = writer.finish()?;
        let mut cells = Vec::new();
        cells
            .try_reserve_exact(digits.len())
            .map_err(|_| AkitaError::Internal("16-bit witness allocation failed".into()))?;
        cells.resize(digits.len(), 0);
        let view = digits.view();
        let written = cells.get_mut(..position).ok_or_else(|| {
            AkitaError::Internal("packed witness position is past its length".into())
        })?;
        cfg_chunks_mut!(written, PROMOTE_CHUNK)
            .enumerate()
            .try_for_each(|(chunk, cells)| -> Result<(), AkitaError> {
                let mut packed = [0i8; PROMOTE_CHUNK];
                let packed = &mut packed[..cells.len()];
                view.decode_range(chunk * PROMOTE_CHUNK, packed)?;
                for (cell, &digit) in cells.iter_mut().zip(packed.iter()) {
                    *cell = i16::from(digit);
                }
                Ok(())
            })?;
        self.cells = BuilderCells::I16 { cells, position };
        Ok(())
    }
}

impl akita_types::WitnessCoefficientSink for CpuRecursiveWitnessBuilder {
    fn write_coefficients(&mut self, start: usize, coefficients: &[i8]) -> Result<(), AkitaError> {
        self.write_at(start, coefficients)
    }
}

/// The cells a write of `len` values at `start` fills: writes run in
/// physical order, and gaps keep their zeroes.
fn i16_destination(
    cells: &mut [i16],
    position: usize,
    start: usize,
    len: usize,
) -> Result<&mut [i16], AkitaError> {
    if start < position {
        return Err(AkitaError::InvalidInput(
            "recursive witness writes must be in physical order".into(),
        ));
    }
    let capacity = cells.len();
    start
        .checked_add(len)
        .and_then(|end| cells.get_mut(start..end))
        .ok_or(AkitaError::InvalidSize {
            expected: capacity,
            actual: start.saturating_add(len),
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    const BLOCK: usize = 64;

    fn cells(coeffs: &WitnessCoeffs) -> Vec<i16> {
        match coeffs {
            WitnessCoeffs::Packed(digits) => digits.iter().map(i16::from).collect(),
            WitnessCoeffs::I16(cells) => {
                crate::sources::witness_coeffs::CoeffView::iter(cells.view()).collect()
            }
        }
    }

    /// One-plane rows of one cell, whose digit is the cell.
    fn copy_row(row: &[i32; 1], planes: &mut [[i16; 1]]) {
        planes[0][0] = i16::try_from(row[0]).unwrap();
    }

    #[test]
    fn a_wide_value_at_a_block_boundary_widens_the_written_prefix() {
        let narrow: Vec<i8> = (0..BLOCK).map(|index| (index as i8) - 32).collect();
        let mut builder =
            CpuRecursiveWitnessBuilder::new(3 * BLOCK, WitnessCoeffBound::Closed(32_767)).unwrap();
        builder.write_at(0, &narrow).unwrap();
        builder
            .write_generated_i16_planes(BLOCK, &[[127], [-128], [128]], 1, copy_row)
            .unwrap();
        builder.write_at(BLOCK + 3, &[-1, 1]).unwrap();
        builder
            .write_generated_i16_planes(2 * BLOCK, &[[-32_768], [32_767], [-32_767]], 1, copy_row)
            .unwrap();
        let coeffs = builder.finish().unwrap();

        let mut expected = vec![0i16; 3 * BLOCK];
        for (cell, &digit) in expected.iter_mut().zip(&narrow) {
            *cell = i16::from(digit);
        }
        expected[BLOCK..BLOCK + 5].copy_from_slice(&[127, -128, 128, -1, 1]);
        expected[2 * BLOCK..2 * BLOCK + 3].copy_from_slice(&[i16::MIN, 32_767, -32_767]);
        assert!(matches!(coeffs, WitnessCoeffs::I16(_)));
        assert_eq!(cells(&coeffs), expected);
    }

    /// A promotion past several widening tasks keeps every written digit, a
    /// gap before the generated rows stays zero, and the rows land plane by
    /// plane in physical order.
    #[test]
    fn a_promotion_keeps_a_long_written_prefix_and_its_gaps() {
        const D: usize = 2;
        let prefix = 3 * PROMOTE_CHUNK + 5;
        let narrow: Vec<i8> = (0..prefix)
            .map(|index| ((index % 255) as i16 - 127) as i8)
            .collect();
        let rows = [[300, -1], [7, -300]];
        let start = prefix + 10;
        let len = start + rows.len() * 2 * D + 1;
        let mut builder =
            CpuRecursiveWitnessBuilder::new(len, WitnessCoeffBound::Closed(32_767)).unwrap();
        builder.write_at(0, &narrow).unwrap();
        builder
            .write_generated_i16_planes(start, &rows, 2, |row: &[i32; D], planes| {
                planes[0] = row.map(|cell| i16::try_from(cell).unwrap());
                planes[1] = row.map(|cell| i16::try_from(-cell).unwrap());
            })
            .unwrap();
        builder.write_at(len - 1, &[-5]).unwrap();
        let coeffs = builder.finish().unwrap();

        let mut expected: Vec<i16> = narrow.iter().map(|&digit| i16::from(digit)).collect();
        expected.resize(start, 0);
        expected.extend([300, -1, -300, 1, 7, -300, -7, 300, -5]);
        assert!(matches!(coeffs, WitnessCoeffs::I16(_)));
        assert_eq!(cells(&coeffs), expected);
    }

    #[test]
    fn a_wide_bound_without_a_wide_value_finishes_packed() {
        let mut builder =
            CpuRecursiveWitnessBuilder::new(BLOCK + 2, WitnessCoeffBound::Closed(32_767)).unwrap();
        builder.write_at(0, &[-3, 3]).unwrap();
        builder.write_at(BLOCK, &[127, -128]).unwrap();
        let coeffs = builder.finish().unwrap();

        let mut expected = vec![0i16; BLOCK + 2];
        expected[..2].copy_from_slice(&[-3, 3]);
        expected[BLOCK..].copy_from_slice(&[127, -128]);
        assert!(matches!(coeffs, WitnessCoeffs::Packed(_)));
        assert_eq!(cells(&coeffs), expected);
    }

    #[test]
    fn a_packed_bound_refuses_a_value_beyond_a_signed_byte() {
        let mut builder =
            CpuRecursiveWitnessBuilder::new(BLOCK, WitnessCoeffBound::HalfOpen(128)).unwrap();
        assert!(matches!(
            builder.write_generated_i16_planes(0, &[[128]], 1, copy_row),
            Err(AkitaError::InvalidInput(_))
        ));
    }

    #[test]
    fn a_bound_beyond_16_bit_cells_has_no_store() {
        for bound in [
            WitnessCoeffBound::HalfOpen(32_768),
            WitnessCoeffBound::Closed(32_767),
        ] {
            assert!(CpuRecursiveWitnessBuilder::new(BLOCK, bound).is_ok());
        }
        for bound in [
            WitnessCoeffBound::HalfOpen(32_769),
            WitnessCoeffBound::Closed(32_768),
        ] {
            assert!(matches!(
                CpuRecursiveWitnessBuilder::new(BLOCK, bound),
                Err(AkitaError::InvalidInput(_))
            ));
        }
    }
}
