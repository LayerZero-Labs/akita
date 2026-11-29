//! Coefficient addresses shared by a mixed root and its ordinary successor.
//!
//! Repacking is a change of coefficient layout, not a ring homomorphism. The
//! root relation must read the digit table that the successor commits. Its
//! linear coefficient weights below address that same table; there is no
//! separately supplied source buffer whose equality could be assumed.
//! The caller still proves the root equations and digit ranges in the shared
//! stages. Constructing or locally validating a table is not a proof of those
//! statements.

use core::ops::Range;

use akita_error::{checked, AkitaError};
use akita_params::RelationRowGeometry;
#[cfg(feature = "parallel")]
use jolt_field::solinas::parallel::*;
use jolt_field::{cfg_iter, Field};

/// Alignment of the committed live table length under
/// [`RootLaneLayout::InterleavedRuns`].
///
/// The padded-stride layout always ends a binary root on a multiple of the
/// 256-cell scalar stride. Keeping that alignment admits every successor
/// coefficient block it admitted, independently of the destination ring.
pub const LIVE_ALIGNMENT: usize = 256;

/// Alignment of a rebased table's first address: the widest padded lane
/// stride (a degree-648 ring lane pads to 1024).
pub const REBASE_ALIGNMENT: usize = 1024;

/// Public placement of the lanes of a padded segment in the outgoing table.
///
/// A lane is one digit of one element, numbered `element * digits + digit`,
/// holding the element's natural coefficients. The layout is a public
/// parameter of the root: prover and verifier derive it from the same source
/// descriptor, whose canonical bytes bind it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum RootLaneLayout {
    /// Every lane at its geometry's padded power-of-two stride: coefficient
    /// `c` of lane `l` lies at `start + l * S + c` (the c256 layout).
    #[default]
    PaddedStride,
    /// A padded segment's lanes form runs of `W`, the largest power of two
    /// dividing its lane count, and coefficient `c` of lane `l` lies at
    /// `start + (l / W) * W * N + c * W + l mod W`, where `N` is the natural
    /// lane width and `start` a multiple of `W`. A segment without padding
    /// keeps `W = 1`, contiguous lanes. The table holds no lane padding; the
    /// live length rounds up to [`LIVE_ALIGNMENT`]
    /// (`specs/binary-source-dense-lanes.md`, interleaved lane runs).
    InterleavedRuns,
}

/// One bounded coefficient family in the root witness.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RootRepackingSegment {
    pub geometry: RelationRowGeometry,
    pub elements: usize,
    /// Number of balanced base-eight digits per coefficient.
    pub digits: usize,
}

/// Checked, source-independent addresses for one ordinary successor digit table.
///
/// Segment order is followed by element, digit, coordinate plane, and natural
/// polynomial coefficient. Under [`RootLaneLayout::PaddedStride`] each plane
/// uses the row geometry's padded stride; [`RootLaneLayout::InterleavedRuns`]
/// interleaves the lanes of each padded segment instead.
/// Destination ring elements are consecutive chunks of the resulting table;
/// their boundaries have no effect on any root polynomial identity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RootCoefficientRepacking {
    segments: Vec<RootRepackingSegment>,
    ranges: Vec<Range<usize>>,
    destination_ring_dimension: usize,
    live_len: usize,
    domain_len: usize,
    layout: RootLaneLayout,
}

impl RootCoefficientRepacking {
    /// The padded-stride layout.
    pub fn new(
        segments: Vec<RootRepackingSegment>,
        destination_ring_dimension: usize,
    ) -> Result<Self, AkitaError> {
        Self::new_with_layout(
            segments,
            destination_ring_dimension,
            RootLaneLayout::PaddedStride,
        )
    }

    /// Lay out the segments in an explicit lane layout.
    pub fn new_with_layout(
        segments: Vec<RootRepackingSegment>,
        destination_ring_dimension: usize,
        layout: RootLaneLayout,
    ) -> Result<Self, AkitaError> {
        if layout == RootLaneLayout::InterleavedRuns {
            return Self::interleaved(segments, destination_ring_dimension);
        }
        if segments.is_empty() || !destination_ring_dimension.is_power_of_two() {
            return Err(AkitaError::InvalidSetup(
                "root repacking needs segments and an ordinary power-of-two destination ring"
                    .into(),
            ));
        }
        let mut live_len = 0;
        let mut ranges = Vec::new();
        ranges.try_reserve_exact(segments.len()).map_err(|_| {
            AkitaError::InvalidSetup("root repacking segment allocation is too large".into())
        })?;
        for segment in &segments {
            if segment.elements == 0 || segment.digits == 0 {
                return Err(AkitaError::InvalidSetup(
                    "root repacking segments require nonzero elements and digits".into(),
                ));
            }
            let width = checked::product([
                segment.elements,
                segment.digits,
                segment.geometry.physical_coefficient_width(),
            ])
            .ok_or_else(|| AkitaError::InvalidSetup("root repacking width overflow".into()))?;
            let range = checked::range(live_len, width)
                .ok_or_else(|| AkitaError::InvalidSetup("root repacking range overflow".into()))?;
            live_len = range.end;
            ranges.push(range);
        }
        let domain_len = checked::ceil_log2(live_len.max(destination_ring_dimension))
            .and_then(checked::pow2)
            .ok_or_else(|| AkitaError::InvalidSetup("root repacking domain overflow".into()))?;
        Ok(Self {
            segments,
            ranges,
            destination_ring_dimension,
            live_len,
            domain_len,
            layout: RootLaneLayout::PaddedStride,
        })
    }

    /// [`RootLaneLayout::InterleavedRuns`]: each segment starts at the
    /// previous end aligned to its run width and holds only natural cells.
    fn interleaved(
        segments: Vec<RootRepackingSegment>,
        destination_ring_dimension: usize,
    ) -> Result<Self, AkitaError> {
        if segments.is_empty() || !destination_ring_dimension.is_power_of_two() {
            return Err(AkitaError::InvalidSetup(
                "root repacking needs segments and an ordinary power-of-two destination ring"
                    .into(),
            ));
        }
        let mut end = 0;
        let mut ranges = Vec::new();
        ranges.try_reserve_exact(segments.len()).map_err(|_| {
            AkitaError::InvalidSetup("root repacking segment allocation is too large".into())
        })?;
        for segment in &segments {
            if segment.elements == 0 || segment.digits == 0 {
                return Err(AkitaError::InvalidSetup(
                    "root repacking segments require nonzero elements and digits".into(),
                ));
            }
            let width =
                checked::product([segment.elements, segment.digits, natural_width(segment)?])
                    .ok_or_else(|| {
                        AkitaError::InvalidSetup("root repacking width overflow".into())
                    })?;
            let range = checked::align_up(end, run_lanes(segment)?)
                .and_then(|start| checked::range(start, width))
                .ok_or_else(|| AkitaError::InvalidSetup("root repacking range overflow".into()))?;
            end = range.end;
            ranges.push(range);
        }
        let live_len = checked::align_up(end, LIVE_ALIGNMENT)
            .ok_or_else(|| AkitaError::InvalidSetup("root repacking range overflow".into()))?;
        let domain_len = checked::ceil_log2(live_len.max(destination_ring_dimension))
            .and_then(checked::pow2)
            .ok_or_else(|| AkitaError::InvalidSetup("root repacking domain overflow".into()))?;
        Ok(Self {
            segments,
            ranges,
            destination_ring_dimension,
            live_len,
            domain_len,
            layout: RootLaneLayout::InterleavedRuns,
        })
    }

    /// The public lane layout of this table.
    pub const fn layout(&self) -> RootLaneLayout {
        self.layout
    }

    /// Lanes per interleaved run of one segment: the largest power of two
    /// dividing its lane count, or one for a segment without padding.
    ///
    /// Only [`RootLaneLayout::InterleavedRuns`] has runs.
    pub fn run_lanes(&self, segment: usize) -> Result<usize, AkitaError> {
        if self.layout != RootLaneLayout::InterleavedRuns {
            return Err(AkitaError::InvalidSetup(
                "padded-stride root lanes form no runs".into(),
            ));
        }
        self.segments
            .get(segment)
            .ok_or_else(|| {
                AkitaError::InvalidInput("root repacking segment index is invalid".into())
            })
            .and_then(run_lanes)
    }

    /// Enlarge the authenticated table to a scheduled ordinary witness domain.
    ///
    /// Every added address is padding, like the tail of the minimal domain, and
    /// an honest prover fills it with zeros. A binary root places no constraint
    /// on padding values (`specs/binary-source-zero-padding.md`); only the
    /// generic `NativeRootRelation::ring_switch` compiler gives padding public
    /// weights. Live coefficient addresses never move. The domain must remain a power of two and contain the complete
    /// natural table and at least one ordinary destination ring element.
    pub fn with_domain_len(mut self, domain_len: usize) -> Result<Self, AkitaError> {
        if !domain_len.is_power_of_two() || domain_len < self.domain_len {
            return Err(AkitaError::InvalidSetup(
                "scheduled root domain is smaller than its coefficient table".into(),
            ));
        }
        self.domain_len = domain_len;
        Ok(self)
    }

    /// Move every segment `base` addresses up, into a common table of
    /// `domain_len` addresses that several roots share (a grouped root).
    ///
    /// Only padded-stride tables move, and only by a multiple of
    /// [`REBASE_ALIGNMENT`], the widest lane stride: every lane stays aligned
    /// to its stride, so every structured weight family and lane address keeps
    /// its form. Addresses below `base` belong to other roots; this table
    /// reads them as padding.
    pub fn rebased(&self, base: usize, domain_len: usize) -> Result<Self, AkitaError> {
        if self.layout != RootLaneLayout::PaddedStride
            || !base.is_multiple_of(REBASE_ALIGNMENT)
            || self.ranges.first().is_none_or(|range| range.start != 0)
        {
            return Err(AkitaError::InvalidSetup(
                "only a padded-stride table at address zero moves, by a multiple of 1024".into(),
            ));
        }
        let ranges = self
            .ranges
            .iter()
            .map(|range| {
                checked::sum([range.start, base])
                    .zip(checked::sum([range.end, base]))
                    .map(|(start, end)| start..end)
                    .ok_or_else(|| AkitaError::InvalidSetup("root repacking range overflow".into()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let live_len = checked::sum([self.live_len, base])
            .ok_or_else(|| AkitaError::InvalidSetup("root repacking range overflow".into()))?;
        if !domain_len.is_power_of_two() || domain_len < live_len {
            return Err(AkitaError::InvalidSetup(
                "rebased root table exceeds its common domain".into(),
            ));
        }
        Ok(Self {
            segments: self.segments.clone(),
            ranges,
            destination_ring_dimension: self.destination_ring_dimension,
            live_len,
            domain_len,
            layout: self.layout,
        })
    }

    /// First address of the first segment: zero unless [`Self::rebased`].
    pub fn base(&self) -> usize {
        self.ranges.first().map_or(0, |range| range.start)
    }

    pub fn segments(&self) -> &[RootRepackingSegment] {
        &self.segments
    }

    pub const fn destination_ring_dimension(&self) -> usize {
        self.destination_ring_dimension
    }

    /// Full digit table length, including plane tails and final ordinary padding.
    pub const fn domain_len(&self) -> usize {
        self.domain_len
    }

    /// Physical cells occupied by segments, before final domain padding.
    ///
    /// Under [`RootLaneLayout::InterleavedRuns`] this is the natural end,
    /// with the alignment gaps between segments, rounded up to
    /// [`LIVE_ALIGNMENT`].
    pub const fn live_len(&self) -> usize {
        self.live_len
    }

    /// Segment range including each coordinate plane's virtual tail. An
    /// interleaved segment's range holds exactly its natural cells.
    pub fn segment_range(&self, segment: usize) -> Result<Range<usize>, AkitaError> {
        self.ranges.get(segment).cloned().ok_or_else(|| {
            AkitaError::InvalidInput("root repacking segment index is invalid".into())
        })
    }

    /// Address one natural coefficient's digit in the shared committed table.
    ///
    /// `coefficient` flattens the natural coordinate planes: plane times natural
    /// polynomial degree, followed by its polynomial coefficient. Padding has
    /// no natural coefficient address.
    pub fn coefficient_address(
        &self,
        segment: usize,
        element: usize,
        digit: usize,
        coefficient: usize,
    ) -> Result<usize, AkitaError> {
        let shape = self.segments.get(segment).ok_or_else(|| {
            AkitaError::InvalidInput("root repacking segment index is invalid".into())
        })?;
        let degree = shape.geometry.polynomial_modulus_dimension();
        let natural_width = checked::product([degree, shape.geometry.coordinate_plane_count()])
            .ok_or_else(|| AkitaError::InvalidSetup("root natural width overflow".into()))?;
        if element >= shape.elements || digit >= shape.digits || coefficient >= natural_width {
            return Err(AkitaError::InvalidInput(
                "root repacking coefficient index is invalid".into(),
            ));
        }
        if self.layout == RootLaneLayout::InterleavedRuns {
            let lane = checked::mul_add(element, shape.digits, digit)
                .ok_or_else(|| AkitaError::InvalidSetup("root repacking lane overflow".into()))?;
            let range = self.ranges.get(segment).ok_or(AkitaError::InvalidProof)?;
            let run = run_lanes(shape)?;
            return checked::product([lane / run, run, natural_width])
                .and_then(|offset| checked::mul_add(coefficient, run, offset))
                .and_then(|offset| checked::sum([range.start, offset, lane % run]))
                .filter(|&address| address < range.end)
                .ok_or_else(|| {
                    AkitaError::InvalidSetup("root coefficient address overflow".into())
                });
        }
        let physical = shape
            .geometry
            .physical_coefficient_index(coefficient / degree, coefficient % degree)?;
        let lane = checked::mul_add(element, shape.digits, digit)
            .ok_or_else(|| AkitaError::InvalidSetup("root repacking lane overflow".into()))?;
        let offset = checked::mul_add(lane, shape.geometry.physical_coefficient_width(), physical)
            .ok_or_else(|| AkitaError::InvalidSetup("root coefficient offset overflow".into()))?;
        let range = self.ranges.get(segment).ok_or(AkitaError::InvalidProof)?;
        checked::sum([range.start, offset])
            .filter(|&address| address < range.end)
            .ok_or_else(|| AkitaError::InvalidSetup("root coefficient address overflow".into()))
    }

    /// Whether a table address holds no natural coefficient.
    ///
    /// Honest construction writes zero at these addresses. The binary root
    /// compiles no row on them; [`NativeRootRelation::ring_switch`] adds one
    /// zero row per address, including the final ordinary-ring padding.
    ///
    /// [`NativeRootRelation::ring_switch`]: crate::native_root_relation::NativeRootRelation::ring_switch
    pub fn is_padding_address(&self, address: usize) -> Result<bool, AkitaError> {
        if address >= self.domain_len {
            return Err(AkitaError::InvalidInput(
                "root repacking table address is invalid".into(),
            ));
        }
        if self.layout == RootLaneLayout::InterleavedRuns {
            // Interleaved segments hold natural cells only; padding is the
            // alignment gap before a segment and the tail.
            return Ok(!self.ranges.iter().any(|range| range.contains(&address)));
        }
        if address >= self.live_len || address < self.base() {
            return Ok(true);
        }
        for (shape, range) in self.segments.iter().zip(&self.ranges) {
            if range.contains(&address) {
                return Ok(
                    (address - range.start) % shape.geometry.padded_coefficient_count()
                        >= shape.geometry.polynomial_modulus_dimension(),
                );
            }
        }
        Err(AkitaError::InvalidProof)
    }

    /// One past the largest natural coefficient address.
    ///
    /// Every address at or beyond this bound is a padding address.
    pub fn natural_end(&self) -> Result<usize, AkitaError> {
        if self.layout == RootLaneLayout::InterleavedRuns {
            return self
                .ranges
                .last()
                .map(|range| range.end)
                .ok_or(AkitaError::InvalidProof);
        }
        let (shape, range) = self
            .segments
            .last()
            .zip(self.ranges.last())
            .ok_or(AkitaError::InvalidProof)?;
        range
            .end
            .checked_sub(shape.geometry.padded_coefficient_count())
            .and_then(|start| checked::sum([start, shape.geometry.polynomial_modulus_dimension()]))
            .ok_or(AkitaError::InvalidProof)
    }

    /// Construct a prover table from natural, already balanced base-eight digits.
    ///
    /// Inputs follow segment/element/digit/natural-coordinate order. Every
    /// supplied digit lies in `[-4, 3]`; virtual tails are constructed as zero.
    pub fn repack(&self, natural_digits: &[&[i8]]) -> Result<Vec<i8>, AkitaError> {
        self.check_natural_digits(natural_digits)?;
        let mut table = Vec::new();
        table.try_reserve_exact(self.domain_len).map_err(|_| {
            AkitaError::InvalidSetup("root repacking table allocation is too large".into())
        })?;
        #[cfg(feature = "parallel")]
        table.par_extend((0..self.domain_len).into_par_iter().map(|_| 0i8));
        #[cfg(not(feature = "parallel"))]
        table.resize(self.domain_len, 0);
        if self.layout == RootLaneLayout::InterleavedRuns {
            self.repack_interleaved(natural_digits, &mut table)?;
            return Ok(table);
        }
        self.fill_padded(natural_digits, &mut table)?;
        Ok(table)
    }

    /// [`Self::repack`] into a zeroed common table: writes this root's
    /// segments only (a rebased root among others, padded-stride).
    pub fn repack_into(
        &self,
        natural_digits: &[&[i8]],
        table: &mut [i8],
    ) -> Result<(), AkitaError> {
        self.check_natural_digits(natural_digits)?;
        if self.layout != RootLaneLayout::PaddedStride || table.len() != self.domain_len {
            return Err(AkitaError::InvalidSize {
                expected: self.domain_len,
                actual: table.len(),
            });
        }
        self.fill_padded(natural_digits, table)
    }

    fn check_natural_digits(&self, natural_digits: &[&[i8]]) -> Result<(), AkitaError> {
        if natural_digits.len() != self.segments.len() {
            return Err(AkitaError::InvalidSize {
                expected: self.segments.len(),
                actual: natural_digits.len(),
            });
        }
        for (shape, digits) in self.segments.iter().zip(natural_digits) {
            let natural_width = checked::product([
                shape.geometry.polynomial_modulus_dimension(),
                shape.geometry.coordinate_plane_count(),
            ])
            .ok_or_else(|| AkitaError::InvalidSetup("root natural width overflow".into()))?;
            let expected = checked::product([shape.elements, shape.digits, natural_width])
                .ok_or_else(|| AkitaError::InvalidSetup("root digit count overflow".into()))?;
            if digits.len() != expected {
                return Err(AkitaError::InvalidSize {
                    expected,
                    actual: digits.len(),
                });
            }
            // Reject bad digits before allocating the table.
            if !cfg_iter!(digits).all(|value| (-4..=3).contains(value)) {
                return Err(AkitaError::InvalidInput(
                    "root repacking digit is outside the balanced base-eight interval".into(),
                ));
            }
        }
        Ok(())
    }

    /// Write checked natural digits into their padded-stride lanes.
    fn fill_padded(&self, natural_digits: &[&[i8]], table: &mut [i8]) -> Result<(), AkitaError> {
        // Lane `l` of a segment is the block `[l * width, (l + 1) * width)`
        // past the segment start, laid out as lane zero, so
        // [`Self::coefficient_address`] runs once per coefficient of lane
        // zero and the lanes fill their disjoint blocks in parallel.
        for (segment, (shape, digits)) in self.segments.iter().zip(natural_digits).enumerate() {
            let natural_width = checked::product([
                shape.geometry.polynomial_modulus_dimension(),
                shape.geometry.coordinate_plane_count(),
            ])
            .ok_or_else(|| AkitaError::InvalidSetup("root natural width overflow".into()))?;
            if shape.elements == 0 || shape.digits == 0 {
                continue;
            }
            let range = self.segment_range(segment)?;
            let width = shape.geometry.physical_coefficient_width();
            let offsets = (0..natural_width)
                .map(|coefficient| {
                    self.coefficient_address(segment, 0, 0, coefficient)?
                        .checked_sub(range.start)
                        .filter(|&offset| offset < width)
                        .ok_or(AkitaError::InvalidProof)
                })
                .collect::<Result<Vec<_>, AkitaError>>()?;
            let end = checked::product([shape.elements, shape.digits, width])
                .and_then(|len| checked::sum([range.start, len]))
                .filter(|&end| end <= range.end)
                .ok_or(AkitaError::InvalidProof)?;
            let lanes = table
                .get_mut(range.start..end)
                .ok_or(AkitaError::InvalidProof)?;
            let fill = |(lane, lane_digits): (&mut [i8], &[i8])| {
                for (&offset, &value) in offsets.iter().zip(lane_digits) {
                    lane[offset] = value;
                }
            };
            #[cfg(feature = "parallel")]
            lanes
                .par_chunks_exact_mut(width)
                .zip(digits.par_chunks_exact(natural_width))
                .for_each(fill);
            #[cfg(not(feature = "parallel"))]
            lanes
                .chunks_exact_mut(width)
                .zip(digits.chunks_exact(natural_width))
                .for_each(fill);
        }
        Ok(())
    }

    /// Write every interleaved segment of checked natural digits: a run's
    /// lane-major digits move coefficient-major, and a segment without
    /// padding is copied as it is.
    fn repack_interleaved(
        &self,
        natural_digits: &[&[i8]],
        table: &mut [i8],
    ) -> Result<(), AkitaError> {
        for (segment, (shape, digits)) in self.segments.iter().zip(natural_digits).enumerate() {
            let width = natural_width(shape)?;
            let run = run_lanes(shape)?;
            let region = self
                .ranges
                .get(segment)
                .and_then(|range| table.get_mut(range.clone()))
                .filter(|region| region.len() == digits.len())
                .ok_or(AkitaError::InvalidProof)?;
            if run == 1 {
                region.copy_from_slice(digits);
                continue;
            }
            let run_len = checked::product([run, width]).ok_or(AkitaError::InvalidProof)?;
            for (run_table, run_digits) in region
                .chunks_exact_mut(run_len)
                .zip(digits.chunks_exact(run_len))
            {
                transpose_run(run_table, run_digits, run, width)?;
            }
        }
        Ok(())
    }

    /// Check a complete field-encoded digit table as the honest prover builds it.
    ///
    /// Every digit lies in `[-4, 3]` and every padding address holds zero. This
    /// is a local construction check. The verifier enforces only the digit
    /// range on the authenticated witness. The binary root's equations do not
    /// read padding, so a nonzero in-range padding digit is not a proof
    /// failure there.
    pub fn validate_digit_table<F: Field>(&self, table: &[F]) -> Result<(), AkitaError> {
        if table.len() != self.domain_len {
            return Err(AkitaError::InvalidSize {
                expected: self.domain_len,
                actual: table.len(),
            });
        }
        let allowed = [-4, -3, -2, -1, 0, 1, 2, 3].map(F::from_i64);
        for (address, value) in table.iter().enumerate() {
            if !allowed.contains(value) || (self.is_padding_address(address)? && !value.is_zero()) {
                return Err(AkitaError::InvalidInput(
                    "root digit table has an invalid digit or nonzero padding".into(),
                ));
            }
        }
        Ok(())
    }

    /// Public linear weights for recomposing one root coefficient in Stage 2.
    ///
    /// These addresses are the ordinary successor's digit witness addresses.
    /// A root equation compiled from them authenticates coefficient repacking
    /// against that witness without a second coefficient table.
    ///
    /// The digit lanes of one element are consecutive, so digit `d` sits `d`
    /// lane widths after digit zero. Both end addresses are checked here; the
    /// weights are then yielded without allocation.
    pub fn coefficient_weights<F: Field>(
        &self,
        segment: usize,
        element: usize,
        coefficient: usize,
        scale: F,
    ) -> Result<impl Iterator<Item = (usize, F)>, AkitaError> {
        let shape = self.segments.get(segment).ok_or_else(|| {
            AkitaError::InvalidInput("root repacking segment index is invalid".into())
        })?;
        let first = match shape.digits.checked_sub(1) {
            Some(last) => {
                self.coefficient_address(segment, element, last, coefficient)?;
                self.coefficient_address(segment, element, 0, coefficient)?
            }
            None => 0,
        };
        // Padded stride: digit `d` lies `d` lane widths after digit zero.
        // Interleaved runs: lane `l` starts `(l / W) * W * N + l mod W =
        // l + (l / W) * W * (N - 1)` after the segment start, so digit `d`
        // of the element's first lane `l0` lies at `first + d + ((l0 + d) / W
        // - l0 / W) * W * (N - 1)`. This increases with `d`, and the last
        // digit's address was checked above.
        let width = shape.geometry.physical_coefficient_width();
        let (lane, run, jump) = match self.layout {
            RootLaneLayout::PaddedStride => (0, 1, 0),
            RootLaneLayout::InterleavedRuns => {
                let run = run_lanes(shape)?;
                let jump = natural_width(shape)?
                    .checked_sub(1)
                    .and_then(|gap| checked::product([run, gap]))
                    .ok_or(AkitaError::InvalidProof)?;
                let lane =
                    checked::product([element, shape.digits]).ok_or(AkitaError::InvalidProof)?;
                (lane, run, jump)
            }
        };
        let interleaved = self.layout == RootLaneLayout::InterleavedRuns;
        let mut power = scale;
        Ok((0..shape.digits).map(move |digit| {
            let weight = power;
            power *= F::from_u64(8);
            if interleaved {
                let (from, to) = (lane / run, (lane + digit) / run);
                (first + digit + (to - from) * jump, weight)
            } else {
                (first + digit * width, weight)
            }
        }))
    }

    /// Evaluate the same linear coefficient map used by the root relation.
    ///
    /// The table must pass the shared digit-range and zero-padding constraints.
    /// This evaluation checks its length and addresses, without repeating that
    /// full boundary validation for every coefficient.
    pub fn recompose_coefficient<F: Field>(
        &self,
        table: &[F],
        segment: usize,
        element: usize,
        coefficient: usize,
    ) -> Result<F, AkitaError> {
        if table.len() != self.domain_len {
            return Err(AkitaError::InvalidSize {
                expected: self.domain_len,
                actual: table.len(),
            });
        }
        self.coefficient_weights(segment, element, coefficient, F::one())?
            .try_fold(F::zero(), |sum, (address, weight)| {
                Ok(sum + *table.get(address).ok_or(AkitaError::InvalidProof)? * weight)
            })
    }
}

/// Natural coefficients of one lane: every coordinate plane's degree.
fn natural_width(shape: &RootRepackingSegment) -> Result<usize, AkitaError> {
    checked::product([
        shape.geometry.polynomial_modulus_dimension(),
        shape.geometry.coordinate_plane_count(),
    ])
    .ok_or_else(|| AkitaError::InvalidSetup("root natural width overflow".into()))
}

/// Lanes per interleaved run: one when the geometry has no padding, so lanes
/// stay contiguous, and otherwise the largest power of two dividing the lane
/// count.
fn run_lanes(shape: &RootRepackingSegment) -> Result<usize, AkitaError> {
    if shape.geometry.padded_coefficient_count() == shape.geometry.polynomial_modulus_dimension() {
        return Ok(1);
    }
    let lanes = checked::product([shape.elements, shape.digits])
        .filter(|&lanes| lanes > 0)
        .ok_or_else(|| AkitaError::InvalidSetup("root repacking lane overflow".into()))?;
    checked::pow2(lanes.trailing_zeros() as usize)
        .ok_or_else(|| AkitaError::InvalidSetup("root repacking lane overflow".into()))
}

/// Coefficient rows of one transpose tile; 64 one-byte digits of a lane
/// share a cache line.
const TRANSPOSE_ROWS: usize = 64;
/// Lanes of one transpose tile. A 64 x 256 tile reads 256 source lines and
/// writes 64 destination row pieces, which stay in the core's cache, and a
/// wide run splits into many tiles.
const TRANSPOSE_LANES: usize = 256;

/// Write one run's lane-major digits coefficient-major: lane `j`, coefficient
/// `c` moves from `digits[j * width + c]` to `table[c * run + j]`.
///
/// The work is split into tiles of [`TRANSPOSE_ROWS`] coefficient rows by
/// [`TRANSPOSE_LANES`] lanes; each tile owns its pieces of those rows.
fn transpose_run(
    table: &mut [i8],
    digits: &[i8],
    run: usize,
    width: usize,
) -> Result<(), AkitaError> {
    let cells = checked::product([run, width]).ok_or(AkitaError::InvalidProof)?;
    if run == 0 || table.len() != cells || digits.len() != cells {
        return Err(AkitaError::InvalidProof);
    }
    let rows = checked::product([TRANSPOSE_ROWS, run]).ok_or(AkitaError::InvalidProof)?;
    let lanes = TRANSPOSE_LANES.min(run);
    // (first coefficient, first lane, the tile's row pieces)
    let mut tiles = Vec::new();
    for (chunk, block) in table.chunks_mut(rows).enumerate() {
        let first = checked::product([chunk, TRANSPOSE_ROWS]).ok_or(AkitaError::InvalidProof)?;
        let mut pieces = block
            .chunks_mut(run)
            .map(|row| row.chunks_mut(lanes))
            .collect::<Vec<_>>();
        for lane in (0..run).step_by(lanes) {
            let tile = pieces
                .iter_mut()
                .map(Iterator::next)
                .collect::<Option<Vec<_>>>()
                .ok_or(AkitaError::InvalidProof)?;
            tiles.push((first, lane, tile));
        }
    }
    let transpose = |(first, lane, tile): (usize, usize, Vec<&mut [i8]>)| {
        for (offset, piece) in tile.into_iter().enumerate() {
            for (j, slot) in piece.iter_mut().enumerate() {
                *slot = *(lane + j)
                    .checked_mul(width)
                    .and_then(|start| digits.get(start + first + offset))
                    .ok_or(AkitaError::InvalidProof)?;
            }
        }
        Ok::<(), AkitaError>(())
    };
    #[cfg(feature = "parallel")]
    let result = tiles.into_par_iter().try_for_each(transpose);
    #[cfg(not(feature = "parallel"))]
    let result = tiles.into_iter().try_for_each(transpose);
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use akita_params::RelationPolynomial;
    use jolt_field::{Prime128OffsetA7F7, Ring, Zero};
    use std::collections::BTreeSet;

    type F = Prime128OffsetA7F7;

    fn plan() -> RootCoefficientRepacking {
        plan_in(RootLaneLayout::PaddedStride)
    }

    fn plan_in(layout: RootLaneLayout) -> RootCoefficientRepacking {
        RootCoefficientRepacking::new_with_layout(
            vec![
                RootRepackingSegment {
                    geometry: RelationRowGeometry::for_polynomial(
                        RelationPolynomial::minus_trinomial(648).unwrap(),
                        1,
                        1024,
                    )
                    .unwrap(),
                    elements: 2,
                    digits: 4,
                },
                RootRepackingSegment {
                    geometry: RelationRowGeometry::new(8, 2).unwrap(),
                    elements: 1,
                    digits: 2,
                },
            ],
            256,
            layout,
        )
        .unwrap()
    }

    /// Every natural coefficient has one non-padding address, digits
    /// recompose to the i128 value, and every other cell is zero padding.
    fn check_natural_addresses(plan: &RootCoefficientRepacking) {
        let binary = (0..2 * 4 * 648)
            .map(|index| (index % 8) as i8 - 4)
            .collect::<Vec<_>>();
        let ordinary = (0..2 * 16)
            .map(|index| (index % 7) as i8 - 3)
            .collect::<Vec<_>>();
        let natural = [&binary[..], &ordinary[..]];
        let table = plan.repack(&natural).unwrap();
        let field_table = table
            .iter()
            .map(|&value| F::from_i64(i64::from(value)))
            .collect::<Vec<_>>();
        plan.validate_digit_table(&field_table).unwrap();
        let mut addresses = BTreeSet::new();
        for (segment, shape) in plan.segments().iter().enumerate() {
            let width = shape.geometry.polynomial_modulus_dimension()
                * shape.geometry.coordinate_plane_count();
            for element in 0..shape.elements {
                for coefficient in 0..width {
                    let mut reference = 0i128;
                    let mut power = 1i128;
                    for digit in 0..shape.digits {
                        let address = plan
                            .coefficient_address(segment, element, digit, coefficient)
                            .unwrap();
                        assert!(addresses.insert(address));
                        assert!(!plan.is_padding_address(address).unwrap());
                        assert_eq!(
                            table[address],
                            natural[segment]
                                [(element * shape.digits + digit) * width + coefficient]
                        );
                        reference += i128::from(
                            natural[segment]
                                [(element * shape.digits + digit) * width + coefficient],
                        ) * power;
                        power *= 8;
                    }
                    assert_eq!(
                        plan.recompose_coefficient(&field_table, segment, element, coefficient)
                            .unwrap(),
                        F::from_i64(i64::try_from(reference).unwrap())
                    );
                }
            }
        }
        for (address, &value) in table.iter().enumerate() {
            if !addresses.contains(&address) {
                assert!(plan.is_padding_address(address).unwrap());
                assert_eq!(value, 0);
            }
        }
    }

    #[test]
    fn interleaved_mixed_ring_repacking_has_no_lane_padding() {
        let plan = plan_in(RootLaneLayout::InterleavedRuns);
        check_natural_addresses(&plan);
        // Eight binary lanes interleave coefficient-major; the ordinary
        // segment has no padding and stays lane-major.
        assert_eq!(plan.layout(), RootLaneLayout::InterleavedRuns);
        assert_eq!(plan.run_lanes(0).unwrap(), 8);
        assert_eq!(plan.run_lanes(1).unwrap(), 1);
        assert_eq!(plan.coefficient_address(0, 1, 2, 13).unwrap(), 13 * 8 + 6);
        assert_eq!(plan.coefficient_address(1, 0, 1, 3).unwrap(), 5184 + 16 + 3);
        assert_eq!(plan.segment_range(0).unwrap(), 0..5184);
        assert_eq!(plan.segment_range(1).unwrap(), 5184..5216);
        assert_eq!(plan.natural_end().unwrap(), 5216);
        assert_eq!(plan.live_len(), 5376);
        assert_eq!(plan.domain_len(), 8192);
        assert!(plan_in(RootLaneLayout::PaddedStride).run_lanes(0).is_err());
        let natural_end = (0..plan.domain_len())
            .rev()
            .find(|&address| !plan.is_padding_address(address).unwrap())
            .unwrap()
            + 1;
        assert_eq!(natural_end, plan.natural_end().unwrap());
        let mut table = plan
            .repack(&[&[0; 2 * 4 * 648], &[0; 32]])
            .unwrap()
            .iter()
            .map(|&value| F::from_i64(i64::from(value)))
            .collect::<Vec<_>>();
        for address in [5216, 6000, plan.domain_len() - 1] {
            assert!(plan.is_padding_address(address).unwrap());
            table[address] = F::from_u64(1);
            assert!(plan.validate_digit_table(&table).is_err());
            table[address] = F::zero();
        }
        let address = plan.coefficient_address(0, 1, 2, 13).unwrap();
        table[address] = F::from_i64(3);
        plan.validate_digit_table(&table).unwrap();
        assert_eq!(
            plan.recompose_coefficient(&table, 0, 1, 13).unwrap(),
            F::from_u64(3 * 64)
        );
    }

    /// Wide and narrow runs: the tiled transpose puts every digit at its
    /// coefficient address (runs of 4, 256 and 512 lanes; tiles of 256
    /// lanes and 64 coefficient rows, with partial last tiles).
    #[test]
    fn interleaved_repack_places_every_digit_of_wide_runs() {
        let ring = |elements| RootRepackingSegment {
            geometry: RelationRowGeometry::for_polynomial(
                RelationPolynomial::minus_trinomial(648).unwrap(),
                1,
                1024,
            )
            .unwrap(),
            elements,
            digits: 4,
        };
        let plan = RootCoefficientRepacking::new_with_layout(
            vec![ring(3), ring(64), ring(384)],
            256,
            RootLaneLayout::InterleavedRuns,
        )
        .unwrap();
        assert_eq!(plan.run_lanes(0).unwrap(), 4);
        assert_eq!(plan.run_lanes(1).unwrap(), 256);
        assert_eq!(plan.run_lanes(2).unwrap(), 512);
        let natural = [3usize, 64, 384]
            .iter()
            .enumerate()
            .map(|(segment, elements)| {
                (0..elements * 4 * 648)
                    .map(|index| ((index * 7 + segment) % 8) as i8 - 4)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let slices = natural.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let table = plan.repack(&slices).unwrap();
        let mut seen = 0usize;
        for (segment, digits) in natural.iter().enumerate() {
            for element in 0..plan.segments()[segment].elements {
                for digit in 0..4 {
                    for coefficient in 0..648 {
                        let address = plan
                            .coefficient_address(segment, element, digit, coefficient)
                            .unwrap();
                        assert_eq!(
                            table[address],
                            digits[(element * 4 + digit) * 648 + coefficient]
                        );
                        seen += 1;
                    }
                }
            }
        }
        assert_eq!(seen, (3 + 64 + 384) * 4 * 648);
    }

    #[test]
    fn interleaved_runs_align_and_their_gaps_are_padding() {
        let scalar = RelationRowGeometry::for_polynomial(
            RelationPolynomial::plus_trinomial(162).unwrap(),
            1,
            256,
        )
        .unwrap();
        let plan = RootCoefficientRepacking::new_with_layout(
            vec![
                RootRepackingSegment {
                    geometry: scalar,
                    elements: 1,
                    digits: 1,
                },
                RootRepackingSegment {
                    geometry: scalar,
                    elements: 6,
                    digits: 2,
                },
            ],
            256,
            RootLaneLayout::InterleavedRuns,
        )
        .unwrap();
        // Twelve lanes form three runs of four, aligned past the first lane.
        assert_eq!(plan.run_lanes(1).unwrap(), 4);
        assert_eq!(plan.segment_range(0).unwrap(), 0..162);
        assert_eq!(plan.segment_range(1).unwrap(), 164..164 + 12 * 162);
        assert_eq!(
            plan.coefficient_address(1, 5, 1, 161).unwrap(),
            164 + 2 * 4 * 162 + 161 * 4 + 3
        );
        let natural = [
            vec![1i8; 162],
            (0..12 * 162).map(|i| (i % 7) as i8 - 3).collect(),
        ];
        let table = plan
            .repack(&[&natural[0], &natural[1]])
            .unwrap()
            .iter()
            .map(|&value| F::from_i64(i64::from(value)))
            .collect::<Vec<_>>();
        plan.validate_digit_table(&table).unwrap();
        for element in 0..6 {
            for coefficient in [0, 77, 161] {
                let expected = (0..2).rev().fold(0i64, |acc, digit| {
                    8 * acc + i64::from(natural[1][(element * 2 + digit) * 162 + coefficient])
                });
                assert_eq!(
                    plan.recompose_coefficient(&table, 1, element, coefficient)
                        .unwrap(),
                    F::from_i64(expected)
                );
            }
        }
        for address in [162, 163] {
            assert!(plan.is_padding_address(address).unwrap());
            let mut changed = table.clone();
            changed[address] = F::from_u64(1);
            assert!(plan.validate_digit_table(&changed).is_err());
        }
        assert_eq!(plan.live_len(), 2304);
    }

    /// Digit weights follow the coefficient addresses also where one
    /// element's digit lanes cross a run boundary.
    #[test]
    fn interleaved_digit_weights_cross_run_boundaries() {
        let scalar = RelationRowGeometry::for_polynomial(
            RelationPolynomial::plus_trinomial(162).unwrap(),
            1,
            256,
        )
        .unwrap();
        for (elements, digits) in [(4, 3), (2, 9), (3, 6), (8, 1), (5, 4)] {
            let plan = RootCoefficientRepacking::new_with_layout(
                vec![
                    RootRepackingSegment {
                        geometry: scalar,
                        elements: 3,
                        digits: 1,
                    },
                    RootRepackingSegment {
                        geometry: scalar,
                        elements,
                        digits,
                    },
                ],
                64,
                RootLaneLayout::InterleavedRuns,
            )
            .unwrap();
            let run = plan.run_lanes(1).unwrap();
            assert_eq!(run, 1 << (elements * digits).trailing_zeros());
            assert!(plan.segment_range(1).unwrap().start.is_multiple_of(run));
            assert!(plan.live_len().is_multiple_of(LIVE_ALIGNMENT));
            for element in 0..elements {
                for coefficient in [0, 1, 80, 161] {
                    let weights = plan
                        .coefficient_weights(1, element, coefficient, F::from_u64(5))
                        .unwrap()
                        .collect::<Vec<_>>();
                    let mut power = F::from_u64(5);
                    for (digit, &(address, weight)) in weights.iter().enumerate() {
                        assert_eq!(
                            address,
                            plan.coefficient_address(1, element, digit, coefficient)
                                .unwrap(),
                            "{elements}x{digits} element {element} digit {digit}"
                        );
                        assert_eq!(weight, power);
                        power *= F::from_u64(8);
                    }
                }
            }
        }
    }

    #[test]
    fn mixed_ring_repacking_matches_i128_and_has_no_address_aliases() {
        let plan = plan();
        let binary = (0..2 * 4 * 648)
            .map(|index| (index % 8) as i8 - 4)
            .collect::<Vec<_>>();
        let ordinary = (0..2 * 16)
            .map(|index| (index % 7) as i8 - 3)
            .collect::<Vec<_>>();
        let natural = [&binary[..], &ordinary[..]];
        let table = plan.repack(&natural).unwrap();
        let field_table = table
            .iter()
            .map(|&value| F::from_i64(i64::from(value)))
            .collect::<Vec<_>>();
        plan.validate_digit_table(&field_table).unwrap();
        let mut addresses = BTreeSet::new();
        for (segment, shape) in plan.segments().iter().enumerate() {
            let width = shape.geometry.polynomial_modulus_dimension()
                * shape.geometry.coordinate_plane_count();
            for element in 0..shape.elements {
                for coefficient in 0..width {
                    let mut reference = 0i128;
                    let mut power = 1i128;
                    for digit in 0..shape.digits {
                        let address = plan
                            .coefficient_address(segment, element, digit, coefficient)
                            .unwrap();
                        assert!(addresses.insert(address));
                        assert!(!plan.is_padding_address(address).unwrap());
                        reference += i128::from(
                            natural[segment]
                                [(element * shape.digits + digit) * width + coefficient],
                        ) * power;
                        power *= 8;
                    }
                    assert_eq!(
                        plan.recompose_coefficient(&field_table, segment, element, coefficient)
                            .unwrap(),
                        F::from_i64(i64::try_from(reference).unwrap())
                    );
                }
            }
        }
        assert_eq!(plan.segment_range(0).unwrap(), 0..8192);
        assert_eq!(plan.segment_range(1).unwrap(), 8192..8224);
        assert_eq!(plan.domain_len(), 16384);
        for (address, &value) in table.iter().enumerate() {
            if !addresses.contains(&address) {
                assert!(plan.is_padding_address(address).unwrap());
                assert_eq!(value, 0);
            }
        }
    }

    #[test]
    fn digit_and_padding_mutations_are_rejected() {
        let plan = plan();
        let binary = vec![0; 2 * 4 * 648];
        let ordinary = vec![0; 2 * 16];
        let mut table = plan
            .repack(&[&binary, &ordinary])
            .unwrap()
            .iter()
            .map(|&value| F::from_i64(i64::from(value)))
            .collect::<Vec<_>>();
        for address in [648, 8191, 8224, plan.domain_len() - 1] {
            assert!(plan.is_padding_address(address).unwrap());
            table[address] = F::from_u64(1);
            assert!(plan.validate_digit_table(&table).is_err());
            table[address] = F::zero();
        }
        let address = plan.coefficient_address(0, 1, 2, 13).unwrap();
        table[address] = F::from_i64(4);
        assert!(plan.validate_digit_table(&table).is_err());
        table[address] = F::from_i64(-5);
        assert!(plan.validate_digit_table(&table).is_err());
        table[address] = F::from_i64(3);
        plan.validate_digit_table(&table).unwrap();
        assert_eq!(
            plan.recompose_coefficient(&table, 0, 1, 13).unwrap(),
            F::from_u64(3 * 64)
        );
        let weights = plan.coefficient_weights(0, 1, 13, F::from_u64(11)).unwrap();
        let relation = weights
            .map(|(address, weight)| table[address] * weight)
            .sum::<F>();
        assert_eq!(relation, F::from_u64(11 * 3 * 64));
    }

    #[test]
    fn natural_end_matches_the_address_predicate() {
        let plan = plan();
        let natural_end = (0..plan.domain_len())
            .rev()
            .find(|&address| !plan.is_padding_address(address).unwrap())
            .unwrap()
            + 1;
        assert_eq!(plan.natural_end().unwrap(), natural_end);
        assert_eq!(natural_end, 8224);
    }

    #[test]
    fn malformed_shapes_addresses_and_input_digits_reject() {
        let plan = plan();
        assert!(plan.coefficient_address(2, 0, 0, 0).is_err());
        assert!(plan.coefficient_address(0, 2, 0, 0).is_err());
        assert!(plan.coefficient_address(0, 0, 4, 0).is_err());
        assert!(plan.coefficient_address(0, 0, 0, 648).is_err());
        assert!(plan.is_padding_address(plan.domain_len()).is_err());
        assert!(plan.repack(&[]).is_err());
        assert!(plan.repack(&[&[], &[]]).is_err());
        let mut bad = vec![0; 2 * 4 * 648];
        bad[0] = 4;
        assert!(plan.repack(&[&bad, &[0; 32]]).is_err());
        // A bad digit is rejected before the table is allocated, even for a
        // domain far too large to allocate.
        let huge = plan.clone().with_domain_len(1 << 60).unwrap();
        assert!(matches!(
            huge.repack(&[bad.as_slice(), &[0; 32]]),
            Err(AkitaError::InvalidInput(_))
        ));
        assert!(plan.validate_digit_table::<F>(&[]).is_err());
        let segment = RootRepackingSegment {
            geometry: RelationRowGeometry::native(8).unwrap(),
            elements: 1,
            digits: 1,
        };
        assert!(RootCoefficientRepacking::new(vec![], 256).is_err());
        assert!(RootCoefficientRepacking::new(vec![segment], 648).is_err());
        for (elements, digits) in [(0, 1), (1, 0), (usize::MAX, 2)] {
            assert!(RootCoefficientRepacking::new(
                vec![RootRepackingSegment {
                    elements,
                    digits,
                    ..segment
                }],
                256
            )
            .is_err());
        }
    }
}
