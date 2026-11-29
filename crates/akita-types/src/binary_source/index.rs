//! Exact source addressing, including committed padding and virtual MLE slots.

use akita_error::{checked, AkitaError};

/// Location of a bit in the signed degree-648 source ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BinaryRingPosition {
    /// Commitment column (the low carrier-address bits).
    pub column: usize,
    /// Degree-648 ring element within that column.
    pub ring_row: usize,
    /// Coefficient slot, including virtual slots through 1023.
    pub coefficient: usize,
    /// Signed packing multiplier, either 1 or -1.
    pub sign: i8,
}

/// Location in the scalar-coordinate MLE layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BinaryScalarPosition {
    /// F128 carrier address in canonical low-column-bit order.
    pub carrier: usize,
    /// Scalar coordinate, including virtual coordinates through 255.
    pub coordinate: usize,
}

/// Whether a source position is data, constrained padding, or definitionally zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryPositionClass {
    /// One bit of a logical word.
    Payload {
        /// Logical word address.
        word: usize,
        /// Low-bit-first coordinate within the logical word.
        bit: usize,
    },
    /// A real committed coefficient that the agreement contract requires zero.
    CommittedPadding,
    /// An MLE slot outside the source ring, zero by definition.
    Virtual,
}

/// Low-bit-first variable split for logical word claims.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BinaryClaimVariableSplit {
    /// Low logical-address variables selecting a word inside one F128 carrier.
    pub intra_carrier: usize,
    /// Remaining variables selecting a carrier, including committed padding.
    pub carrier_address: usize,
    /// Bit variables selecting a coordinate inside the logical word.
    pub word_bit: usize,
}

/// Widest A block in ring rows: the widest certified q24 width.
///
/// A column of `m` ring rows is split into blocks of `a_block_rows` rows and
/// the same A is applied to every block (`specs/binary-source-block-rows.md`).
/// By default a column is one block up to this width and blocks of this width
/// above it, so every root up to `2^28` carriers keeps its single A.
pub const BINARY_A_BLOCK_RING_ROWS: usize = 65_536;
/// Narrowest certified q24 width. Every row of [`BINARY_EVIDENCED_A_BLOCKS`]
/// is at least this wide; narrower blocks exist only in test-only fixtures
/// ([`BinaryIndexMap::admit_a_blocks`]).
pub const BINARY_A_MIN_BLOCK_RING_ROWS: usize = 256;

/// One source geometry of more than one A block: `2^log_carriers` carriers,
/// `columns` columns and A blocks of `a_block_rows` ring rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BinaryABlockRow {
    pub log_carriers: usize,
    pub columns: usize,
    pub a_block_rows: usize,
}

const fn evidenced(log_carriers: usize, a_block_rows: usize) -> BinaryABlockRow {
    BinaryABlockRow {
        log_carriers,
        columns: 1024,
        a_block_rows,
    }
}

/// The only source geometries of more than one A block that are admitted:
/// the rows with security evidence, all `wide-c-v1` (`C = 1024`) and, by the
/// root identity gate, one P128 polynomial with a word claim
/// (`specs/binary-source-block-rows.md`, "Admitted block rows"). Each row has
/// a committed planned catalog, every SIS instance re-estimated exactly
/// (binding instance at least 0.33 bits above 169 modeled quantum bits),
/// every Fiat-Shamir run at 128 bits per query, a root B width inside the
/// certified rank-two width, and real proofs or measurements
/// (`specs/evidence/binary-source-block-rows/`).
///
/// - the default blocks of 65536 rows at `2^29..2^32` carriers (`G = 2..16`);
/// - narrower planner candidates, each half the default width:
///   `2^26` with 8192 rows, `2^27` with 16384, `2^28` with 32768 and 16384,
///   `2^29` and `2^30` with 32768.
///
/// Every other width fails closed, among them `2^32` with 32768 rows (binding
/// instance 0.07 bits above the target) and every width whose root B exceeds
/// the certified rank-two width (from 256 rows at `2^29`).
pub const BINARY_EVIDENCED_A_BLOCKS: &[BinaryABlockRow] = &[
    evidenced(26, 8_192),
    evidenced(27, 16_384),
    evidenced(28, 32_768),
    evidenced(28, 16_384),
    evidenced(29, 65_536),
    evidenced(29, 32_768),
    evidenced(30, 65_536),
    evidenced(30, 32_768),
    evidenced(31, 65_536),
    evidenced(32, 65_536),
];

/// With `test-support`, sources of fewer carriers than the smallest planned
/// root (`2^18`) may split their columns into A blocks of any power-of-two
/// width, so small fixtures exercise several blocks and several polynomials.
/// Production builds have no such source.
const TEST_BLOCK_FIXTURE_CARRIERS: usize = 1 << 18;

/// Validated immutable geometry for dense binary words and signed source rings.
///
/// A carrier stores `128 / ell` words. Canonical carrier address `i` has column
/// `i % C`, scalar row `i / C`, component `a = (i / C) % 4`, and ring row
/// `i / (4*C)`. Scalar coordinate `s` occupies coefficient `4*s+a`, with sign
/// `(-1)^s`. The existing source packing kernel instead stores whole columns
/// contiguously; [`Self::kernel_carrier_index`] publishes that permutation.
///
/// Ring row `j` lies in A block `j / a_block_rows`
/// ([`Self::a_block_rows`]): the blocks are the high carrier-address bits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BinaryIndexMap {
    ell: usize,
    logical_len: usize,
    padded_carriers: usize,
    columns: usize,
    a_block_rows: usize,
}

impl BinaryIndexMap {
    /// Validate a nonempty source and power-of-two, full-`4*C` carrier geometry.
    ///
    /// The logical length counts words; the padded length counts F128 carriers.
    /// Unsupported word widths, insufficient padding, and overflowing capacities
    /// are rejected before any index operation or allocation.
    pub fn new(
        ell: usize,
        logical_len: usize,
        padded_carriers: usize,
        columns: usize,
    ) -> Result<Self, AkitaError> {
        if !ell.is_power_of_two() || ell > 128 {
            return Err(AkitaError::InvalidInput(
                "binary word width must be a power of two from 1 through 128".into(),
            ));
        }
        let block = checked::product([4, columns])
            .ok_or_else(|| AkitaError::InvalidInput("binary carrier block size overflow".into()))?;
        if logical_len == 0
            || !columns.is_power_of_two()
            || !padded_carriers.is_power_of_two()
            || padded_carriers < block
            || checked::exact_div(padded_carriers, block).is_none()
        {
            return Err(AkitaError::InvalidInput(
                "binary source requires a nonempty power-of-two full-block layout".into(),
            ));
        }
        let capacity = checked::product([padded_carriers, 128 / ell])
            .ok_or_else(|| AkitaError::InvalidInput("binary word capacity overflow".into()))?;
        // Check the entire padded MLE address space at the admission boundary.
        checked::product([padded_carriers, 256])
            .ok_or_else(|| AkitaError::InvalidInput("binary MLE size overflow".into()))?;
        if logical_len > capacity {
            return Err(AkitaError::InvalidSize {
                expected: capacity,
                actual: logical_len,
            });
        }
        let ring_rows = padded_carriers / block;
        Ok(Self {
            ell,
            logical_len,
            padded_carriers,
            columns,
            a_block_rows: ring_rows.min(BINARY_A_BLOCK_RING_ROWS),
        })
    }

    /// The same source with A blocks of `rows` ring rows, a planner choice
    /// bound by the descriptor, admitted by [`Self::admit_a_blocks`]: the
    /// whole column (at most [`BINARY_A_BLOCK_RING_ROWS`] rows), a row of
    /// [`BINARY_EVIDENCED_A_BLOCKS`], or any power of two dividing the column
    /// in a test-only fixture.
    pub fn with_a_block_rows(mut self, rows: usize) -> Result<Self, AkitaError> {
        if !rows.is_power_of_two() || rows > self.ring_rows() {
            return Err(AkitaError::InvalidInput(
                "binary A block rows outside the column".into(),
            ));
        }
        self.a_block_rows = rows;
        self.admit_a_blocks()?;
        Ok(self)
    }

    /// Admit this source's A blocks: one block per column of at most
    /// [`BINARY_A_BLOCK_RING_ROWS`] rows, or a geometry of
    /// [`BINARY_EVIDENCED_A_BLOCKS`]. Every other split fails closed, in
    /// particular every other width above `2^28` carriers, whose default is
    /// checked here as well. Only with `test-support`, sources below `2^18`
    /// carriers may use any power-of-two width that divides the column.
    /// Every source descriptor is admitted through this check.
    pub fn admit_a_blocks(&self) -> Result<(), AkitaError> {
        let rows = self.a_block_rows;
        let split = rows.is_power_of_two()
            && rows <= BINARY_A_BLOCK_RING_ROWS
            && self.ring_rows().is_multiple_of(rows);
        let row = BinaryABlockRow {
            log_carriers: self.padded_carriers.trailing_zeros() as usize,
            columns: self.columns,
            a_block_rows: rows,
        };
        let admitted = split
            && (self.a_blocks() == 1
                || self.is_test_block_fixture()
                || BINARY_EVIDENCED_A_BLOCKS.contains(&row));
        if !admitted {
            return Err(AkitaError::InvalidInput(format!(
                "binary A blocks of {rows} ring rows at 2^{} carriers and {} columns have no \
                 security evidence",
                row.log_carriers, self.columns
            )));
        }
        Ok(())
    }

    /// Whether this source is a test-only fixture that may use any A block
    /// width (see `TEST_BLOCK_FIXTURE_CARRIERS`); never in production builds.
    pub fn is_test_block_fixture(&self) -> bool {
        cfg!(any(test, feature = "test-support"))
            && self.padded_carriers < TEST_BLOCK_FIXTURE_CARRIERS
    }

    /// Logical word width in bits.
    pub fn word_width(&self) -> usize {
        self.ell
    }

    /// Number of logical words before committed padding.
    pub fn logical_len(&self) -> usize {
        self.logical_len
    }

    /// Number of F128 carriers, including full-block committed padding.
    pub fn padded_carriers(&self) -> usize {
        self.padded_carriers
    }

    /// Number of commitment columns.
    pub fn columns(&self) -> usize {
        self.columns
    }

    /// Ring rows of one column, `padded_carriers / (4 * columns)`.
    pub fn ring_rows(&self) -> usize {
        self.padded_carriers / (4 * self.columns)
    }

    /// Ring rows of one A block: the width of the q24 matrix A.
    pub fn a_block_rows(&self) -> usize {
        self.a_block_rows
    }

    /// A blocks per column; one up to [`BINARY_A_BLOCK_RING_ROWS`] ring rows.
    pub fn a_blocks(&self) -> usize {
        self.ring_rows() / self.a_block_rows
    }

    /// Publish the low-bit-first split used to form field-switch weights.
    pub fn claim_variable_split(&self) -> BinaryClaimVariableSplit {
        BinaryClaimVariableSplit {
            intra_carrier: (128 / self.ell).trailing_zeros() as usize,
            carrier_address: self.padded_carriers.trailing_zeros() as usize,
            word_bit: self.ell.trailing_zeros() as usize,
        }
    }

    /// Map one logical payload bit to its signed source coefficient.
    pub fn logical_to_ring(
        &self,
        word: usize,
        bit: usize,
    ) -> Result<BinaryRingPosition, AkitaError> {
        if word >= self.logical_len || bit >= self.ell {
            return Err(AkitaError::InvalidInput(
                "binary logical bit address out of range".into(),
            ));
        }
        let words_per_carrier = 128 / self.ell;
        let coordinate = checked::mul_add(word % words_per_carrier, self.ell, bit)
            .ok_or_else(|| AkitaError::InvalidInput("binary coordinate overflow".into()))?;
        self.scalar_to_ring(word / words_per_carrier, coordinate)
    }

    /// Map a scalar MLE slot to its signed ring slot, including virtual slots.
    pub fn scalar_to_ring(
        &self,
        carrier: usize,
        coordinate: usize,
    ) -> Result<BinaryRingPosition, AkitaError> {
        if carrier >= self.padded_carriers || coordinate >= 256 {
            return Err(AkitaError::InvalidInput(
                "binary scalar address out of range".into(),
            ));
        }
        let scalar_row = carrier / self.columns;
        let coefficient = checked::mul_add(4, coordinate, scalar_row % 4)
            .ok_or_else(|| AkitaError::InvalidInput("binary coefficient overflow".into()))?;
        Ok(BinaryRingPosition {
            column: carrier % self.columns,
            ring_row: scalar_row / 4,
            coefficient,
            sign: if coordinate.is_multiple_of(2) { 1 } else { -1 },
        })
    }

    /// Invert the canonical ring layout, including coefficient slots 648..1023.
    ///
    /// The sign is determined by the returned scalar coordinate; it is never a
    /// caller-controlled degree of freedom.
    pub fn ring_to_scalar(
        &self,
        column: usize,
        ring_row: usize,
        coefficient: usize,
    ) -> Result<BinaryScalarPosition, AkitaError> {
        if column >= self.columns
            || ring_row >= (self.padded_carriers / self.columns) / 4
            || coefficient >= 1024
        {
            return Err(AkitaError::InvalidInput(
                "binary ring address out of range".into(),
            ));
        }
        let scalar_row = checked::mul_add(ring_row, 4, coefficient % 4)
            .ok_or_else(|| AkitaError::InvalidInput("binary scalar row overflow".into()))?;
        let carrier = checked::mul_add(scalar_row, self.columns, column)
            .ok_or_else(|| AkitaError::InvalidInput("binary carrier address overflow".into()))?;
        Ok(BinaryScalarPosition {
            carrier,
            coordinate: coefficient / 4,
        })
    }

    /// Classify a scalar position and recover its logical payload bit, if any.
    ///
    /// Coordinates 128..161 and unused low coordinates are committed padding;
    /// coordinates 162..255 are virtual, even in an otherwise unused carrier.
    pub fn classify_scalar(
        &self,
        carrier: usize,
        coordinate: usize,
    ) -> Result<BinaryPositionClass, AkitaError> {
        if carrier >= self.padded_carriers || coordinate >= 256 {
            return Err(AkitaError::InvalidInput(
                "binary scalar address out of range".into(),
            ));
        }
        if coordinate >= 162 {
            return Ok(BinaryPositionClass::Virtual);
        }
        if coordinate >= 128 {
            return Ok(BinaryPositionClass::CommittedPadding);
        }
        let word = checked::mul_add(carrier, 128 / self.ell, coordinate / self.ell)
            .ok_or_else(|| AkitaError::InvalidInput("binary word address overflow".into()))?;
        Ok(if word < self.logical_len {
            BinaryPositionClass::Payload {
                word,
                bit: coordinate % self.ell,
            }
        } else {
            BinaryPositionClass::CommittedPadding
        })
    }

    /// Classify a ring position and invert payload positions to `(word, bit)`.
    pub fn ring_to_logical(
        &self,
        column: usize,
        ring_row: usize,
        coefficient: usize,
    ) -> Result<BinaryPositionClass, AkitaError> {
        let scalar = self.ring_to_scalar(column, ring_row, coefficient)?;
        self.classify_scalar(scalar.carrier, scalar.coordinate)
    }

    /// Convert canonical carrier order to the existing column-contiguous kernel.
    ///
    /// The permutation is `i -> (i % C)*(N/C) + i/C`. It applies to source tables
    /// and point coordinates consistently; packing four adjacent kernel entries
    /// still uses exactly coefficient `4*s+a` and sign `(-1)^s`.
    pub fn kernel_carrier_index(&self, carrier: usize) -> Result<usize, AkitaError> {
        if carrier >= self.padded_carriers {
            return Err(AkitaError::InvalidInput(
                "binary carrier address out of range".into(),
            ));
        }
        checked::mul_add(
            carrier % self.columns,
            self.padded_carriers / self.columns,
            carrier / self.columns,
        )
        .ok_or_else(|| AkitaError::InvalidInput("binary kernel address overflow".into()))
    }

    /// Invert the published column-contiguous kernel permutation.
    pub fn carrier_from_kernel_index(&self, index: usize) -> Result<usize, AkitaError> {
        if index >= self.padded_carriers {
            return Err(AkitaError::InvalidInput(
                "binary kernel address out of range".into(),
            ));
        }
        let rows = self.padded_carriers / self.columns;
        checked::mul_add(index % rows, self.columns, index / rows)
            .ok_or_else(|| AkitaError::InvalidInput("binary carrier address overflow".into()))
    }
}

#[cfg(test)]
#[path = "index_tests.rs"]
mod tests;
