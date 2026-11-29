//! Structured public weight families on one root's outgoing digit table.
//!
//! A family keeps the public inputs of one linear identity instead of one
//! term per table address. The verifier evaluates its multilinear extension
//! at the Stage 2 point through [`RootEq`]; the prover streams exactly the same
//! field elements into its dense Stage 2 table. Both read one construction,
//! so the two sides cannot disagree about a weight.

use std::borrow::Cow;

use akita_algebra::eq_poly::EqPolynomial;
use akita_algebra::offset_eq::eq_eval_at_index;
use akita_algebra::ring::ResidueKernelPoint;
use akita_error::{checked, AkitaError};
#[cfg(feature = "parallel")]
use jolt_field::solinas::parallel::*;
use jolt_field::{cfg_chunks, cfg_chunks_mut, cfg_iter, Field};

use super::profiles::ProfileBuilder;
use crate::binary_source::{
    DigitAuthenticationWeights, DirectAWeights, ImageWeights, ParityRowWeights,
    PartialColumnWeights, PrimePlaneWeights, SourceEvaluationWeights,
};
use crate::root_repacking::{RootCoefficientRepacking, RootLaneLayout};

/// Low-block width of the split equality table: one 1024-coefficient lane.
const LOW_BITS: usize = 10;
/// Bound on the high table, which has one entry per 1024 table addresses.
const MAX_HIGH_BITS: usize = 22;

/// Equality weights at one point, split as `eq(r,a) = low[a mod 2^b] * high[a >> b]`.
///
/// Every padded-stride root lane has a power-of-two stride of at most 1024
/// and starts at a multiple of that stride, so one lane never crosses a low
/// block. Interleaved lanes are evaluated through [`SegmentEq`], built from
/// the kept point. The tables hold `2^b + 2^(n-b)` elements rather than `2^n`.
pub(crate) struct RootEq<E: Field> {
    point: Vec<E>,
    low_bits: usize,
    low: Vec<E>,
    high: Vec<E>,
}

impl<E: Field> RootEq<E> {
    pub(crate) fn new(point: &[E]) -> Result<Self, AkitaError> {
        let low_bits = point.len().min(LOW_BITS);
        let (low_point, high_point) = point.split_at(low_bits);
        if high_point.len() > MAX_HIGH_BITS {
            return Err(AkitaError::InvalidInput(
                "root weight domain exceeds the split equality bound".into(),
            ));
        }
        Ok(Self {
            point: point.to_vec(),
            low_bits,
            low: EqPolynomial::evals(low_point)?,
            high: EqPolynomial::evals(high_point)?,
        })
    }

    /// The equality point, low coordinate first.
    pub(crate) fn point(&self) -> &[E] {
        &self.point
    }

    /// Equality weights of the low address bits.
    pub(crate) fn low(&self) -> &[E] {
        &self.low
    }

    /// Offset of `address` inside its low block.
    pub(crate) fn low_offset(&self, address: usize) -> usize {
        address & (self.low.len() - 1)
    }

    /// High equality factor of the block that contains `address`.
    pub(crate) fn high(&self, address: usize) -> Result<E, AkitaError> {
        self.high
            .get(address >> self.low_bits)
            .copied()
            .ok_or(AkitaError::InvalidProof)
    }

    /// The lane and coefficient factors of one interleaved segment.
    pub(crate) fn segment(&self, lanes: &SegmentLanes) -> Result<SegmentEq<E>, AkitaError> {
        SegmentEq::new(&self.point, lanes)
    }
}

/// How one segment places its lanes ([`RootLaneLayout`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LaneSpacing {
    /// Lane `l` occupies `stride` addresses from `start + l * stride`; its
    /// first `degree` hold natural coefficients and the rest are padding.
    Stride(usize),
    /// Runs of `W` lanes: coefficient `c` of lane `l` lies at
    /// `start + (l / W) * W * degree + c * W + l mod W`.
    Runs(usize),
}

/// Lane addresses of one single-plane repacking segment.
///
/// A lane is one digit of one element, numbered `element * digits + digit`.
/// Under the padded-stride layout a lane is `stride` consecutive addresses
/// whose first `degree` hold natural coefficients and the rest are zero
/// padding. Under interleaved runs, coefficient `c` of a lane lies `c * W`
/// after its first address ([`RootCoefficientRepacking`] states the layout).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SegmentLanes {
    start: usize,
    spacing: LaneSpacing,
    degree: usize,
    digits: usize,
    elements: usize,
    pub(crate) radix: u64,
}

impl SegmentLanes {
    pub(crate) fn new(
        repacking: &RootCoefficientRepacking,
        segment: usize,
    ) -> Result<Self, AkitaError> {
        let shape = repacking
            .segments()
            .get(segment)
            .ok_or(AkitaError::InvalidProof)?;
        let start = repacking.segment_range(segment)?.start;
        let spacing = match repacking.layout() {
            RootLaneLayout::PaddedStride => {
                let stride = shape.geometry.padded_coefficient_count();
                if shape.geometry.coordinate_plane_count() != 1
                    || stride > 1 << LOW_BITS
                    || !start.is_multiple_of(stride)
                {
                    return Err(AkitaError::InvalidSetup(
                        "structured root weights require aligned single-plane lanes".into(),
                    ));
                }
                LaneSpacing::Stride(stride)
            }
            RootLaneLayout::InterleavedRuns => {
                let run = repacking.run_lanes(segment)?;
                if shape.geometry.coordinate_plane_count() != 1 || !start.is_multiple_of(run) {
                    return Err(AkitaError::InvalidSetup(
                        "structured root weights require aligned single-plane lanes".into(),
                    ));
                }
                LaneSpacing::Runs(run)
            }
        };
        Ok(Self {
            start,
            spacing,
            degree: shape.geometry.polynomial_modulus_dimension(),
            digits: shape.digits,
            elements: shape.elements,
            radix: 8,
        })
    }

    pub(crate) fn start(&self) -> usize {
        self.start
    }
    /// The padded lane stride. Interleaved lanes have none.
    pub(crate) fn stride(&self) -> Result<usize, AkitaError> {
        match self.spacing {
            LaneSpacing::Stride(stride) => Ok(stride),
            LaneSpacing::Runs(_) => Err(AkitaError::InvalidSetup(
                "interleaved root lanes have no padded stride".into(),
            )),
        }
    }
    /// Lanes per interleaved run, or `None` for padded-stride lanes.
    pub(crate) fn run(&self) -> Option<usize> {
        match self.spacing {
            LaneSpacing::Stride(_) => None,
            LaneSpacing::Runs(run) => Some(run),
        }
    }
    /// Whether the lanes are interleaved in runs.
    pub(crate) fn is_interleaved(&self) -> bool {
        self.run().is_some()
    }
    /// Address distance between consecutive coefficients of one lane.
    pub(crate) fn step(&self) -> usize {
        self.run().unwrap_or(1)
    }
    /// One past the last address of the segment's lanes.
    pub(crate) fn end(&self) -> Result<usize, AkitaError> {
        let width = match self.spacing {
            LaneSpacing::Stride(stride) => stride,
            LaneSpacing::Runs(_) => self.degree,
        };
        checked::product([self.elements, self.digits, width])
            .and_then(|len| checked::sum([self.start, len]))
            .ok_or(AkitaError::InvalidProof)
    }
    pub(crate) fn degree(&self) -> usize {
        self.degree
    }
    pub(crate) fn digits(&self) -> usize {
        self.digits
    }
    pub(crate) fn radix(&self) -> u64 {
        self.radix
    }
    pub(crate) fn elements(&self) -> usize {
        self.elements
    }

    /// Lane number of one digit of one element.
    pub(crate) fn lane(&self, element: usize, digit: usize) -> Result<usize, AkitaError> {
        if element >= self.elements || digit >= self.digits {
            return Err(AkitaError::InvalidInput(
                "root lane index is invalid".into(),
            ));
        }
        checked::mul_add(element, self.digits, digit).ok_or(AkitaError::InvalidProof)
    }

    /// Address of natural coefficient zero in one lane; coefficient `c` lies
    /// at this address plus `c * step`.
    pub(crate) fn base(&self, element: usize, digit: usize) -> Result<usize, AkitaError> {
        let lane = self.lane(element, digit)?;
        match self.spacing {
            LaneSpacing::Stride(stride) => checked::mul_add(lane, stride, self.start),
            LaneSpacing::Runs(run) => checked::product([lane / run, run, self.degree])
                .and_then(|offset| checked::sum([self.start, offset, lane % run])),
        }
        .ok_or(AkitaError::InvalidProof)
    }

    /// Address of one natural coefficient of one lane.
    pub(crate) fn address(
        &self,
        element: usize,
        digit: usize,
        coefficient: usize,
    ) -> Result<usize, AkitaError> {
        if coefficient >= self.degree {
            return Err(AkitaError::InvalidInput(
                "root lane coefficient is invalid".into(),
            ));
        }
        checked::mul_add(coefficient, self.step(), self.base(element, digit)?)
            .ok_or(AkitaError::InvalidProof)
    }

    /// Stream `8^d * value` onto natural coefficient `offset` of every digit
    /// lane `d` of `element`: the recomposed digits of one coefficient.
    pub(crate) fn recompose<E: Field>(
        &self,
        element: usize,
        offset: usize,
        value: E,
        visit: &mut impl FnMut(usize, E) -> Result<(), AkitaError>,
    ) -> Result<(), AkitaError> {
        if offset >= self.degree {
            return Err(AkitaError::InvalidProof);
        }
        let mut scale = value;
        for digit in 0..self.digits {
            visit(self.base(element, digit)? + offset * self.step(), scale)?;
            scale *= E::from_u64(self.radix);
        }
        Ok(())
    }

    /// `sum_d 8^d * high(lane d)` for one element whose lanes start a block.
    ///
    /// This is the digit recomposition of every coefficient of the element,
    /// contracted with the high equality factors. It requires each lane to
    /// start a low block, so that all lanes share the same low factors.
    /// Interleaved lanes read [`SegmentEq::digit_weights`] instead.
    pub(crate) fn block_digit_weight<E: Field>(
        &self,
        eq: &RootEq<E>,
        element: usize,
    ) -> Result<E, AkitaError> {
        let stride = self.stride()?;
        let mut sum = E::zero();
        let mut power = E::one();
        for digit in 0..self.digits {
            let base = self.base(element, digit)?;
            if eq.low_offset(base) != 0 || eq.low().len() < stride {
                return Err(AkitaError::InvalidSetup(
                    "root lane does not start an equality block".into(),
                ));
            }
            sum += power * eq.high(base)?;
            power *= E::from_u64(self.radix);
        }
        Ok(sum)
    }

    /// Stream `weight(element, digit, coefficient)` to every lane of the
    /// elements in `elements`, for the first `coefficients` coefficients.
    ///
    /// Groups of about [`VISIT_LANES`] lanes are written coefficient by
    /// coefficient, so consecutive writes of an interleaved run land on
    /// consecutive addresses instead of `step` apart.
    pub(crate) fn visit_elements<E>(
        &self,
        elements: std::ops::Range<usize>,
        coefficients: usize,
        mut weight: impl FnMut(usize, usize, usize) -> Result<E, AkitaError>,
        mut visit: impl FnMut(usize, E) -> Result<(), AkitaError>,
    ) -> Result<(), AkitaError> {
        if coefficients > self.degree || elements.end > self.elements {
            return Err(AkitaError::InvalidInput(
                "root lane visit exceeds the segment".into(),
            ));
        }
        let step = self.step();
        let group = (VISIT_LANES / self.digits).max(1);
        let mut bases = Vec::new();
        bases
            .try_reserve_exact(group * self.digits)
            .map_err(|_| AkitaError::InvalidProof)?;
        for first in elements.clone().step_by(group) {
            let last = elements.end.min(first + group);
            bases.clear();
            for element in first..last {
                for digit in 0..self.digits {
                    bases.push((element, digit, self.base(element, digit)?));
                }
            }
            for coefficient in 0..coefficients {
                let offset = coefficient * step;
                for &(element, digit, base) in &bases {
                    visit(base + offset, weight(element, digit, coefficient)?)?;
                }
            }
        }
        Ok(())
    }
}

impl SegmentLanes {
    /// Add `weight(lane, coefficient)` to the first `coefficients`
    /// coefficients of every interleaved lane in `lanes` (only the lanes of
    /// digit `digit`, if given), in parallel.
    ///
    /// Each run's coefficient rows are `run` consecutive addresses, so a
    /// group of consecutive rows is a disjoint slice of the table. One task
    /// fills a group lane by lane, so the weights of one lane are read for
    /// consecutive coefficients and each row is written in address order.
    pub(crate) fn fill_lanes<E: Field>(
        &self,
        table: &mut [E],
        lanes: std::ops::Range<usize>,
        digit: Option<usize>,
        coefficients: usize,
        weight: impl Fn(usize, usize) -> Result<E, AkitaError> + Sync + Send,
    ) -> Result<(), AkitaError> {
        let run = self.run().ok_or_else(|| {
            AkitaError::InvalidSetup("a lane fill needs interleaved lanes".into())
        })?;
        let lane_count =
            checked::product([self.elements, self.digits]).ok_or(AkitaError::InvalidProof)?;
        if coefficients > self.degree
            || lanes.end > lane_count
            || lanes.start > lanes.end
            || digit.is_some_and(|digit| digit >= self.digits)
        {
            return Err(AkitaError::InvalidInput(
                "root lane fill exceeds the segment".into(),
            ));
        }
        if lanes.is_empty() || coefficients == 0 {
            return Ok(());
        }
        let (step, phase) = match digit {
            Some(digit) => (self.digits, digit),
            None => (1, 0),
        };
        // Rows per task: 16 for wide runs, more for narrow ones.
        let group = (FILL_TASK_CELLS / run)
            .max(FILL_GROUP_ROWS)
            .min(self.degree.max(1));
        let run_cells = checked::product([run, self.degree]).ok_or(AkitaError::InvalidProof)?;
        for index in lanes.start / run..=(lanes.end - 1) / run {
            let first = index * run;
            let (low, high) = (lanes.start.max(first), lanes.end.min(first + run));
            // The first lane of the selected digit at or after `low`.
            let low = low + (phase + step - low % step) % step;
            let start =
                checked::mul_add(index, run_cells, self.start).ok_or(AkitaError::InvalidProof)?;
            let region = checked::sum([start, run_cells])
                .and_then(|end| table.get_mut(start..end))
                .ok_or(AkitaError::InvalidProof)?;
            cfg_chunks_mut!(region, run * group)
                .enumerate()
                .try_for_each(|(chunk, rows)| {
                    let base = chunk * group;
                    let count = (rows.len() / run).min(coefficients.saturating_sub(base));
                    for lane in (low..high).step_by(step) {
                        let column = lane - first;
                        for offset in 0..count {
                            *rows
                                .get_mut(offset * run + column)
                                .ok_or(AkitaError::InvalidProof)? += weight(lane, base + offset)?;
                        }
                    }
                    Ok::<(), AkitaError>(())
                })?;
        }
        Ok(())
    }
}

/// Coefficient rows one lane fill task writes at least.
const FILL_GROUP_ROWS: usize = 16;
/// Cells a lane fill task covers when runs are narrow.
const FILL_TASK_CELLS: usize = 4096;

/// Lanes a prover stream writes per coefficient before moving to the next.
const VISIT_LANES: usize = 256;

/// Equality weights of one interleaved segment's lanes at one point.
///
/// Lane `l`'s coefficient `c` lies at `start + (l / W) W N + c W + l mod W`,
/// and `start` is a multiple of `W`, so
/// `eq(r, address) = eq(r_[0,w), l mod W) * eq(r_[w,n), start / W + (l / W) N + c)`.
/// The first factor is the lane factor; the second is the coefficient vector
/// shared by every lane of run `l / W`. Building both costs `W`
/// multiplications for the lane table and about `N + n` per run.
pub(crate) struct SegmentEq<E: Field> {
    lanes: SegmentLanes,
    run: usize,
    lane_eq: Vec<E>,
    coefficients: Vec<Vec<E>>,
}

impl<E: Field> SegmentEq<E> {
    pub(crate) fn new(point: &[E], lanes: &SegmentLanes) -> Result<Self, AkitaError> {
        let run = lanes.run().ok_or_else(|| {
            AkitaError::InvalidSetup("segment equality factors need interleaved lanes".into())
        })?;
        let lane_bits = run.trailing_zeros() as usize;
        let (lane_point, rest) = point
            .get(..lane_bits)
            .zip(point.get(lane_bits..))
            .ok_or(AkitaError::InvalidProof)?;
        let low_bits = rest.len().min(LOW_BITS);
        let (low_point, high_point) = rest.split_at(low_bits);
        let low = EqPolynomial::evals(low_point)?;
        let mask = low.len() - 1;
        let lane_count =
            checked::product([lanes.elements, lanes.digits]).ok_or(AkitaError::InvalidProof)?;
        let runs = checked::exact_div(lane_count, run).ok_or(AkitaError::InvalidProof)?;
        let mut coefficients = Vec::new();
        coefficients
            .try_reserve_exact(runs)
            .map_err(|_| AkitaError::InvalidProof)?;
        for index in 0..runs {
            let first = checked::mul_add(index, lanes.degree, lanes.start / run)
                .ok_or(AkitaError::InvalidProof)?;
            let end = checked::sum([first, lanes.degree]).ok_or(AkitaError::InvalidProof)?;
            let mut vector = Vec::new();
            vector
                .try_reserve_exact(lanes.degree)
                .map_err(|_| AkitaError::InvalidProof)?;
            let mut block: Option<(usize, E)> = None;
            for address in first..end {
                let high = address >> low_bits;
                let factor = match block {
                    Some((current, factor)) if current == high => factor,
                    _ => {
                        // Every address lies inside the point's domain.
                        if checked::pow2(high_point.len()).is_none_or(|bound| high >= bound) {
                            return Err(AkitaError::InvalidProof);
                        }
                        let factor = eq_eval_at_index(high_point, high);
                        block = Some((high, factor));
                        factor
                    }
                };
                vector.push(*low.get(address & mask).ok_or(AkitaError::InvalidProof)? * factor);
            }
            coefficients.push(vector);
        }
        Ok(Self {
            lanes: *lanes,
            run,
            lane_eq: EqPolynomial::evals(lane_point)?,
            coefficients,
        })
    }

    /// Run and lane factor of one digit of one element.
    pub(crate) fn lane(&self, element: usize, digit: usize) -> Result<(usize, E), AkitaError> {
        let lane = self.lanes.lane(element, digit)?;
        let factor = self
            .lane_eq
            .get(lane % self.run)
            .copied()
            .ok_or(AkitaError::InvalidProof)?;
        Ok((lane / self.run, factor))
    }

    /// The coefficient factors shared by every lane of one run.
    pub(crate) fn coefficients(&self, run: usize) -> Result<&[E], AkitaError> {
        self.coefficients
            .get(run)
            .map(Vec::as_slice)
            .ok_or(AkitaError::InvalidProof)
    }

    pub(crate) fn runs(&self) -> usize {
        self.coefficients.len()
    }

    /// Visit `(run, sum_d 8^d * lane factor)` over one element's digit lanes,
    /// once per run they touch: the digit recomposition of every coefficient,
    /// contracted with the lane factors.
    pub(crate) fn digit_weights(
        &self,
        element: usize,
        mut visit: impl FnMut(usize, E) -> Result<(), AkitaError>,
    ) -> Result<(), AkitaError> {
        let mut current: Option<(usize, E)> = None;
        let mut power = E::one();
        for digit in 0..self.lanes.digits {
            let (run, factor) = self.lane(element, digit)?;
            current = match current {
                Some((open, sum)) if open == run => Some((open, sum + power * factor)),
                Some((open, sum)) => {
                    visit(open, sum)?;
                    Some((run, power * factor))
                }
                None => Some((run, power * factor)),
            };
            power *= E::from_u64(self.lanes.radix);
        }
        match current {
            Some((run, sum)) => visit(run, sum),
            None => Ok(()),
        }
    }
}

/// `scale * radix^d` for each of `digits` digits.
pub(crate) fn digit_powers<E: Field>(digits: usize, radix: u64, scale: E) -> Vec<E> {
    std::iter::successors(Some(scale), |&power| Some(power * E::from_u64(radix)))
        .take(digits)
        .collect()
}

/// Units a family weighs at once before streaming them; bounds the buffer.
pub(crate) const WEIGH_BATCH: usize = 4096;

/// Weigh the units in `range`, in order, in parallel under `parallel`.
///
/// Computing a unit's weights dominates a family's prover stream. Streaming
/// them into one table stays serial, so a family weighs a batch of units
/// with this and then visits their addresses.
pub(crate) fn weigh_units<W: Send>(
    range: std::ops::Range<usize>,
    weigh: impl Fn(usize) -> Result<W, AkitaError> + Sync + Send,
) -> Result<Vec<W>, AkitaError> {
    #[cfg(feature = "parallel")]
    let weights = range.into_par_iter().map(weigh).collect();
    #[cfg(not(feature = "parallel"))]
    let weights = range.map(weigh).collect();
    weights
}

/// The structured public weight families of a binary root.
#[derive(Clone, Debug)]
pub(crate) enum RootWeightFamily<E: Field> {
    DirectA(DirectAWeights<E>),
    Image(ImageWeights<E>),
    Prime(PrimePlaneWeights<E>),
    ParityRows(ParityRowWeights<E>),
    PartialColumns(PartialColumnWeights<E>),
    Authentication(DigitAuthenticationWeights<E>),
    Translated(TranslatedLanes<E>),
    SourceEvaluation(SourceEvaluationWeights<E>),
}

impl<E: Field> RootWeightFamily<E> {
    /// Whether this family addresses interleaved root lanes. Block profiles
    /// of such a table come from its materialized weights.
    pub(crate) fn reads_interleaved_lanes(&self) -> bool {
        match self {
            Self::DirectA(direct) => direct.is_interleaved(),
            Self::Image(image) => image.is_interleaved(),
            Self::Prime(prime) => prime.is_interleaved(),
            Self::ParityRows(rows) => rows.is_interleaved(),
            Self::PartialColumns(columns) => columns.is_interleaved(),
            Self::Authentication(authentication) => authentication.is_interleaved(),
            Self::Translated(_) | Self::SourceEvaluation(_) => false,
        }
    }

    pub(crate) fn table_len(&self) -> usize {
        match self {
            Self::DirectA(direct) => direct.table_len(),
            Self::Image(image) => image.table_len(),
            Self::Prime(prime) => prime.table_len(),
            Self::ParityRows(rows) => rows.table_len(),
            Self::PartialColumns(columns) => columns.table_len(),
            Self::Authentication(authentication) => authentication.table_len(),
            Self::Translated(lanes) => lanes.table_len(),
            Self::SourceEvaluation(source) => source.table_len(),
        }
    }

    pub(crate) fn evaluate(&self, eq: &RootEq<E>) -> Result<E, AkitaError> {
        match self {
            Self::DirectA(direct) => direct.evaluate(eq),
            Self::Image(image) => {
                let _span = tracing::info_span!("root_weights_evaluate_image").entered();
                image.evaluate(eq)
            }
            Self::Prime(prime) => {
                let _span = tracing::info_span!("root_weights_evaluate_prime").entered();
                prime.evaluate(eq)
            }
            Self::ParityRows(rows) => {
                let _span = tracing::info_span!("root_weights_evaluate_parity_rows").entered();
                rows.evaluate(eq)
            }
            Self::PartialColumns(columns) => {
                let _span = tracing::info_span!("root_weights_evaluate_partial_columns").entered();
                columns.evaluate(eq)
            }
            Self::Authentication(authentication) => {
                let _span = tracing::info_span!("root_weights_evaluate_authentication").entered();
                authentication.evaluate(eq)
            }
            Self::Translated(lanes) => {
                let _span = tracing::info_span!("root_weights_evaluate_translated").entered();
                lanes.evaluate(eq)
            }
            Self::SourceEvaluation(source) => {
                let _span = tracing::info_span!("root_weights_evaluate_source").entered();
                source.evaluate(eq)
            }
        }
    }

    /// Stream every `(address, weight)` term; addresses may repeat.
    pub(crate) fn visit(
        &self,
        mut visit: impl FnMut(usize, E) -> Result<(), AkitaError>,
    ) -> Result<(), AkitaError> {
        // Interleaved lanes stream coefficient-major within lane groups.
        match self {
            Self::DirectA(direct) if direct.is_interleaved() => {
                let _span = tracing::info_span!("root_weights_visit_direct_a").entered();
                return direct.visit_interleaved(visit);
            }
            Self::Image(image) if image.is_interleaved() => {
                let _span = tracing::info_span!("root_weights_visit_image").entered();
                return image.visit_interleaved(visit);
            }
            Self::Prime(prime) if prime.is_interleaved() => {
                let _span = tracing::info_span!("root_weights_visit_prime").entered();
                return prime.visit_interleaved(visit);
            }
            _ => {}
        }
        let mut recompose = |lanes: &SegmentLanes, element, offset, value| {
            lanes.recompose(element, offset, value, &mut visit)
        };
        match self {
            Self::DirectA(direct) => {
                let _span = tracing::info_span!("root_weights_visit_direct_a").entered();
                direct.profiles(&mut recompose)
            }
            Self::Image(image) => {
                let _span = tracing::info_span!("root_weights_visit_image").entered();
                image.profiles(&mut recompose)
            }
            Self::Prime(prime) => {
                let _span = tracing::info_span!("root_weights_visit_prime").entered();
                prime.profiles(&mut recompose)
            }
            Self::ParityRows(rows) => {
                let _span = tracing::info_span!("root_weights_visit_parity_rows").entered();
                rows.visit(visit)
            }
            Self::Authentication(authentication) => {
                let _span = tracing::info_span!("root_weights_visit_authentication").entered();
                authentication.visit(visit)
            }
            Self::PartialColumns(columns) => {
                let _span = tracing::info_span!("root_weights_visit_partial_columns").entered();
                columns.visit(visit)
            }
            Self::Translated(lanes) => {
                let _span = tracing::info_span!("root_weights_visit_translated").entered();
                lanes.visit(visit)
            }
            Self::SourceEvaluation(source) => {
                let _span = tracing::info_span!("root_weights_visit_source").entered();
                source.visit(visit)
            }
        }
    }

    /// One past the largest address this family weighs.
    pub(crate) fn address_end(&self) -> Result<usize, AkitaError> {
        match self {
            Self::DirectA(direct) => direct.address_end(),
            Self::Image(image) => image.address_end(),
            Self::Prime(prime) => prime.address_end(),
            Self::ParityRows(rows) => rows.address_end(),
            Self::PartialColumns(columns) => columns.address_end(),
            Self::Authentication(authentication) => authentication.address_end(),
            Self::Translated(lanes) => lanes.address_end(),
            Self::SourceEvaluation(source) => source.address_end(),
        }
    }

    /// Add every term to a dense table: families on interleaved lanes fill
    /// their runs in parallel; the others stream through [`Self::visit`].
    pub(crate) fn fill(&self, table: &mut [E]) -> Result<(), AkitaError> {
        match self {
            Self::DirectA(direct) if direct.is_interleaved() => {
                let _span = tracing::info_span!("root_weights_fill_direct_a").entered();
                direct.fill_interleaved(table)
            }
            Self::Image(image) if image.is_interleaved() => {
                let _span = tracing::info_span!("root_weights_fill_image").entered();
                image.fill_interleaved(table)
            }
            Self::Prime(prime) if prime.is_interleaved() => {
                let _span = tracing::info_span!("root_weights_fill_prime").entered();
                prime.fill_interleaved(table)
            }
            Self::ParityRows(rows) if rows.is_interleaved() => {
                let _span = tracing::info_span!("root_weights_fill_parity_rows").entered();
                rows.fill_interleaved(table)
            }
            Self::Authentication(authentication) if authentication.is_interleaved() => {
                let _span = tracing::info_span!("root_weights_fill_authentication").entered();
                authentication.fill_interleaved(table)
            }
            _ => self.visit(|address, weight| {
                *table.get_mut(address).ok_or(AkitaError::InvalidProof)? += weight;
                Ok(())
            }),
        }
    }

    /// Add this family to block profiles. Recomposed families add one
    /// profile per element; the others add per-address weights by lane.
    pub(crate) fn emit(&self, profiles: &mut ProfileBuilder<E>) -> Result<(), AkitaError> {
        // Interleaved lanes share no per-element profile; their weights are
        // added address by address.
        if self.reads_interleaved_lanes() {
            return self.visit(|address, value| profiles.add(address, value));
        }
        match self {
            Self::DirectA(direct) => {
                let _span = tracing::info_span!("root_weights_emit_direct_a").entered();
                direct.emit(profiles)
            }
            Self::Image(image) => {
                let _span = tracing::info_span!("root_weights_emit_image").entered();
                image.emit(profiles)
            }
            Self::Prime(prime) => {
                let _span = tracing::info_span!("root_weights_emit_prime").entered();
                prime.emit(profiles)
            }
            Self::ParityRows(rows) => {
                let _span = tracing::info_span!("root_weights_emit_parity_rows").entered();
                rows.emit(profiles)
            }
            Self::Authentication(authentication) => {
                let _span = tracing::info_span!("root_weights_emit_authentication").entered();
                authentication.emit(profiles)
            }
            Self::PartialColumns(columns) => {
                let _span = tracing::info_span!("root_weights_emit_partial_columns").entered();
                columns.visit(|address, value| profiles.add(address, value))
            }
            Self::Translated(lanes) => {
                let _span = tracing::info_span!("root_weights_emit_translated").entered();
                lanes.emit(profiles)
            }
            Self::SourceEvaluation(source) => {
                let _span = tracing::info_span!("root_weights_emit_source").entered();
                source.emit(profiles)
            }
        }
    }
}

/// One public lane pattern copied to several table addresses.
///
/// Copy `(base, scale)` and lane `(offset, weights)` put `scale * weights[c]`
/// at `base + offset + c`. A row family that repeats one public pattern, such
/// as one matrix row against every block or one recomposition against every
/// bit, stores the pattern once with one scale per copy.
///
/// Copies whose bases agree modulo the low block width read the same low
/// equality factors. One pass over the pattern per such class gives a partial
/// sum per high block, and every copy in the class combines them with its own
/// high factors. Verification costs `classes * pattern + copies * span / 2^b`
/// operations instead of `copies * pattern`.
///
/// With a residue point, each lane holds the coefficients `a` of one
/// negacyclic ring element and its weights are the residue kernel
/// `w_j = (X^j a mod X^d + 1)(alpha)`. That kernel is a Hankel product, so the
/// part of a lane inside one low block reads `<a, K(x)>`, where `x` holds the
/// lane's low factors in that block and zeros elsewhere. These kernels depend
/// only on the lane's low offset, so the verifier computes them once per
/// offset instead of one kernel per lane.
#[derive(Clone, Debug)]
pub(crate) struct TranslatedLanes<E: Field> {
    table_len: usize,
    copies: Vec<(usize, E)>,
    lanes: Vec<Lane<E>>,
    residue: Option<ResidueKernelPoint<E>>,
    /// One past the largest lane address relative to a base.
    span: usize,
}

/// A lane's offset from its copy's base and its weights.
type Lane<E> = (usize, Vec<E>);

/// Lanes per parallel chunk of one pattern pass.
const PATTERN_CHUNK_LANES: usize = 16;

impl<E: Field> TranslatedLanes<E> {
    /// Check that every copy of every lane stays inside the table, and that
    /// residue lanes hold one ring element of a power-of-two degree.
    pub(crate) fn new(
        table_len: usize,
        copies: Vec<(usize, E)>,
        lanes: Vec<(usize, Vec<E>)>,
        residue: Option<E>,
    ) -> Result<Self, AkitaError> {
        let residue = match (residue, lanes.first()) {
            (Some(alpha), Some((_, ring))) => {
                if lanes.iter().any(|(_, lane)| lane.len() != ring.len()) {
                    return Err(AkitaError::InvalidProof);
                }
                Some(ResidueKernelPoint::new(alpha, ring.len())?)
            }
            _ => None,
        };
        let span = lanes
            .iter()
            .map(|(offset, weights)| checked::sum([*offset, weights.len()]))
            .try_fold(0usize, |span, end| end.map(|end| span.max(end)))
            .ok_or(AkitaError::InvalidProof)?;
        let last = copies
            .iter()
            .map(|&(base, _)| checked::sum([base, span]))
            .try_fold(0usize, |last, end| end.map(|end| last.max(end)))
            .ok_or(AkitaError::InvalidProof)?;
        if last > table_len {
            return Err(AkitaError::InvalidSetup(
                "translated root lanes leave the weight table".into(),
            ));
        }
        Ok(Self {
            table_len,
            copies,
            lanes,
            residue,
            span,
        })
    }

    pub(crate) fn table_len(&self) -> usize {
        self.table_len
    }

    /// One past the largest address of every copy of every lane.
    pub(crate) fn address_end(&self) -> Result<usize, AkitaError> {
        self.copies
            .iter()
            .map(|&(base, _)| checked::sum([base, self.span]))
            .try_fold(0usize, |last, end| end.map(|end| last.max(end)))
            .ok_or(AkitaError::InvalidProof)
    }

    pub(crate) fn evaluate(&self, eq: &RootEq<E>) -> Result<E, AkitaError> {
        let block = eq.low().len();
        let mut classes = self
            .copies
            .iter()
            .map(|&(base, scale)| (eq.low_offset(base), base, scale))
            .collect::<Vec<_>>();
        classes.sort_unstable_by_key(|&(class, base, _)| (class, base));
        // The largest relative address is `block - 1 + span - 1`.
        let blocks = checked::sum([block - 1, self.span])
            .map(|end| end.div_ceil(block))
            .ok_or(AkitaError::InvalidProof)?;
        // Residue kernels of the low windows that lanes read, one per low
        // block a lane meets, by low offset; every class shares them.
        let mut windows = Vec::new();
        if let Some(point) = &self.residue {
            windows.resize(block, None);
            for copies in classes.chunk_by(|left, right| left.0 == right.0) {
                let class = copies.first().ok_or(AkitaError::InvalidProof)?.0;
                for (offset, _) in &self.lanes {
                    let start = (class + offset) % block;
                    let slot = windows.get_mut(start).ok_or(AkitaError::InvalidProof)?;
                    if slot.is_none() {
                        *slot = Some(residue_windows(point, eq.low(), start)?);
                    }
                }
            }
        }
        let mut sum = E::zero();
        for copies in classes.chunk_by(|left, right| left.0 == right.0) {
            let class = copies.first().ok_or(AkitaError::InvalidProof)?.0;
            let partials = self.pattern_partials(eq, class, blocks, &windows)?;
            for &(_, base, scale) in copies {
                let mut copy = E::zero();
                for (index, &partial) in partials.iter().enumerate() {
                    if partial.is_zero() {
                        continue;
                    }
                    let address = checked::mul_add(index, block, base - class)
                        .ok_or(AkitaError::InvalidProof)?;
                    copy += partial * eq.high(address)?;
                }
                sum += scale * copy;
            }
        }
        Ok(sum)
    }

    /// Low-weighted pattern sums per high block, for bases `class mod 2^b`.
    fn pattern_partials(
        &self,
        eq: &RootEq<E>,
        class: usize,
        blocks: usize,
        windows: &[Option<Vec<Vec<E>>>],
    ) -> Result<Vec<E>, AkitaError> {
        let low = eq.low();
        let block = low.len();
        cfg_chunks!(self.lanes, PATTERN_CHUNK_LANES)
            .map(|lanes| {
                let mut partials = vec![E::zero(); blocks];
                for (offset, lane) in lanes {
                    let mut address = class + offset;
                    if self.residue.is_some() {
                        let window = windows
                            .get(address % block)
                            .and_then(Option::as_ref)
                            .ok_or(AkitaError::InvalidProof)?;
                        for (index, kernel) in window.iter().enumerate() {
                            *partials
                                .get_mut(address / block + index)
                                .ok_or(AkitaError::InvalidProof)? += lane
                                .iter()
                                .zip(kernel)
                                .fold(E::zero(), |dot, (&weight, &factor)| dot + weight * factor);
                        }
                        continue;
                    }
                    let mut weights = lane.as_slice();
                    while !weights.is_empty() {
                        let start = address % block;
                        let (run, rest) = weights.split_at(weights.len().min(block - start));
                        let factors = low.get(start..).ok_or(AkitaError::InvalidProof)?;
                        let dot = run
                            .iter()
                            .zip(factors)
                            .fold(E::zero(), |dot, (&weight, &factor)| dot + weight * factor);
                        *partials
                            .get_mut(address / block)
                            .ok_or(AkitaError::InvalidProof)? += dot;
                        address += run.len();
                        weights = rest;
                    }
                }
                Ok(partials)
            })
            .collect::<Result<Vec<_>, AkitaError>>()?
            .into_iter()
            .try_fold(vec![E::zero(); blocks], |mut sum, partials| {
                for (total, partial) in sum.iter_mut().zip(partials) {
                    *total += partial;
                }
                Ok(sum)
            })
    }

    /// Each lane's per-address weights: its residue kernel, or the lane.
    fn kernels(&self) -> Result<Cow<'_, [Lane<E>]>, AkitaError> {
        Ok(match &self.residue {
            Some(point) => Cow::Owned(
                cfg_iter!(self.lanes)
                    .map(|(offset, ring)| Ok((*offset, point.field_kernel(ring)?)))
                    .collect::<Result<Vec<_>, AkitaError>>()?,
            ),
            None => Cow::Borrowed(&self.lanes),
        })
    }

    pub(crate) fn visit(
        &self,
        mut visit: impl FnMut(usize, E) -> Result<(), AkitaError>,
    ) -> Result<(), AkitaError> {
        let kernels = self.kernels()?;
        for &(base, scale) in &self.copies {
            for (offset, weights) in kernels.iter() {
                for (coefficient, &weight) in weights.iter().enumerate() {
                    visit(base + offset + coefficient, scale * weight)?;
                }
            }
        }
        Ok(())
    }

    /// Add every copy of every lane to block profiles, in parallel.
    pub(crate) fn emit(&self, profiles: &mut ProfileBuilder<E>) -> Result<(), AkitaError> {
        let kernels = self.kernels()?;
        let mut intervals = Vec::new();
        intervals
            .try_reserve_exact(
                checked::product([self.copies.len(), kernels.len()])
                    .ok_or(AkitaError::InvalidProof)?,
            )
            .map_err(|_| AkitaError::InvalidSetup("translated lane allocation".into()))?;
        for &(base, _) in &self.copies {
            for (offset, weights) in kernels.iter() {
                let start = checked::sum([base, *offset]).ok_or(AkitaError::InvalidProof)?;
                intervals.push((start, weights.len()));
            }
        }
        profiles.add_intervals(&intervals, |interval, first, row| {
            let scale = self.copies[interval / kernels.len()].1;
            let weights = kernels[interval % kernels.len()]
                .1
                .get(first..first + row.len())
                .ok_or(AkitaError::InvalidProof)?;
            for (slot, &weight) in row.iter_mut().zip(weights) {
                *slot += scale * weight;
            }
            Ok(())
        })
    }
}

/// Residue kernels of the low factors a degree-`d` lane at low offset
/// `start` reads, one per low block it meets, each zero outside its run.
fn residue_windows<E: Field>(
    point: &ResidueKernelPoint<E>,
    low: &[E],
    start: usize,
) -> Result<Vec<Vec<E>>, AkitaError> {
    let degree = point.dimension();
    let mut windows = Vec::new();
    let (mut position, mut low_start) = (0, start);
    while position < degree {
        let run = (degree - position).min(low.len() - low_start);
        let factors = low
            .get(low_start..low_start + run)
            .ok_or(AkitaError::InvalidProof)?;
        let mut window = vec![E::zero(); degree];
        window
            .get_mut(position..position + run)
            .ok_or(AkitaError::InvalidProof)?
            .copy_from_slice(factors);
        windows.push(point.field_kernel(&window)?);
        position += run;
        low_start = 0;
    }
    Ok(windows)
}
