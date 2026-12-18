use super::evaluation_trace::PreparedLaneWeights;
use super::{GruenSplitEq, NormRoundTerms, PreparedLinearQRecovery, PreparedProverLinearTerms};
use crate::sources::packed_digits::PackedDigitsBacking;
use akita_error::AkitaError;
use jolt_field::Field;

/// Extension seam: external compute devices (a16z/jolt#2604).
///
/// Witness lanes `target_lane_start..target_lane_start + lane_count`, scaled by
/// `factor`, add to the source-mass blocks starting at `source_block_start`.
#[derive(Clone, Copy, Debug)]
pub struct PrefixSourceSegment<E> {
    pub factor: E,
    pub target_lane_start: u32,
    pub source_block_start: u32,
    pub lane_count: u32,
}

/// Extension seam: external compute devices (a16z/jolt#2604).
///
/// `norm_grid` is the range-image grid of the first two coefficient rounds at
/// `{0, 1, Infinity}^2`, first coordinate major. Each witness quad
/// `[w00, w10, w01, w11]` adds `W (W + 1)`, or `W^2` when a coordinate is
/// `Infinity`, where `W` is its bilinear value (the leading coefficient at
/// `Infinity`). The even and odd quad of pair `p` are weighted by `1 - tau2`
/// and `tau2` times `eq_low[p mod eq_low.len()] * eq_high[p / eq_low.len()]`.
/// `alpha_mass` holds
/// `sum_lane lane_weight(lane) * w(lane, c)` per coefficient `c`, and
/// `source_mass` the same contraction per source block, `coeff_count` entries
/// per block.
pub struct PrefixScanOutput<E> {
    pub norm_grid: [E; 9],
    pub alpha_mass: Vec<E>,
    pub source_mass: Vec<E>,
}

/// Extension seam: external compute devices (a16z/jolt#2604).
///
/// Serves the compact quotient prefix of one Stage 2 instance with 3-bit
/// digits and six prefix coefficient rounds, then optionally the leading lane
/// rounds. Akita calls it in this order:
///
/// 1. `initial_scan` at most once; Akita skips it when the linear terms have
///    no segment form. `Ok(None)` declines; the host then scans, and the
///    device still serves the rounds below.
/// 2. `norm_round` for prefix rounds 2 to 5. Round `2 + k` reads `lookups`,
///    `2^k` challenge-scaled tables of the 4096 quad classes, offset major.
///    A quad of digits `d_0..d_3` has class `sum_i (d_i + 4) << 3i`, and
///    folded entry `m` is `sum_{i < 2^k} lookups[4096 i + class(quad 2^k m + i)]`.
///    The round returns `[sum eq w0 (w0 + 1), sum eq dw (2 w0 + 1),
///    sum eq dw^2]` over pairs `p` of folded entries, with
///    `eq = first[p mod first.len()] * second[p / first.len()]`.
///    The middle total is read only when `needs_linear`.
/// 3. `into_values`, which returns the `live_digits / 32` entries folded by
///    those five challenges. With six coefficient bits and more than `2^16`
///    live lanes, Akita instead calls `bind_last_for_lane` with the sixth
///    challenge and then `enter_lane_phase` with the lane weights; if that
///    declines, `into_values` returns the `live_digits / 64` entries folded by
///    all six challenges.
/// 4. `lane_round(None)` for the first lane round, then
///    `lane_round(Some(challenge))` per lane challenge, which first folds the
///    lane witness and weights by `challenge`. Both return the range-image
///    totals and `[sum w1 q1, sum dw (q1 - q0)]` over lane pairs, both tables
///    zero past their ends. Once at most `2^16` lanes are live, which leaves
///    at least two lane rounds, `into_lane_values` returns the lane witness,
///    one entry per live lane, and the lane weights. Before that,
///    `gather_lane_witness` replaces `out` with one entry of the current lane
///    witness per index, zero past its end.
///
/// Only the factory, `initial_scan` and `enter_lane_phase` decline. Any other
/// failure is an error that aborts the proof.
pub trait PrefixDevice<E>: Send + Sync {
    fn initial_scan(
        &mut self,
        lane_weights: &[E],
        source_segments: &[PrefixSourceSegment<E>],
        source_block_count: usize,
        eq_low: &[E],
        eq_high: &[E],
        tau2: E,
    ) -> Result<Option<PrefixScanOutput<E>>, AkitaError>;

    fn norm_round(
        &mut self,
        lookups: &[E],
        first: &[E],
        second: &[E],
        needs_linear: bool,
    ) -> Result<[E; 3], AkitaError>;

    fn into_values(self: Box<Self>) -> Result<Vec<E>, AkitaError>;

    fn bind_last_for_lane(&mut self, challenge: E) -> Result<(), AkitaError>;

    fn enter_lane_phase(&mut self, weights: &[E]) -> Result<bool, AkitaError>;

    fn lane_round(
        &mut self,
        challenge: Option<E>,
        first: &[E],
        second: &[E],
        needs_linear: bool,
    ) -> Result<([E; 3], [E; 2]), AkitaError>;

    fn gather_lane_witness(
        &mut self,
        indices: &[usize],
        out: &mut Vec<E>,
    ) -> Result<(), AkitaError>;

    fn into_lane_values(self: Box<Self>) -> Result<(Vec<E>, Vec<E>), AkitaError>;
}

/// Extension seam: external compute devices (a16z/jolt#2604).
///
/// Builds a [`PrefixDevice`] for a packed witness of `live_digits` digits with
/// `2^coefficient_bits` coefficients per lane, or declines with `Ok(None)`.
pub type PrefixDeviceFactory<E> = fn(
    backing: PackedDigitsBacking<'_>,
    live_digits: usize,
    coefficient_bits: usize,
) -> Result<Option<Box<dyn PrefixDevice<E>>>, AkitaError>;

/// The source terms [`PreparedProverLinearTerms::for_each_source_term`] visits
/// on the live lanes, as device segments. `None` when a packing segment leaves
/// the live lanes or its source, or an index does not fit in `u32`.
fn build_prefix_source_segments<E: Field>(
    linear_terms: &PreparedProverLinearTerms<E>,
    source_blocks: &[usize],
    live_lane_count: usize,
) -> Option<Vec<PrefixSourceSegment<E>>> {
    let source_lane_count = |source_index: usize| {
        linear_terms
            .sources
            .get(source_index)
            .map_or(0, |source| source.lane_count)
    };
    let mut segments = Vec::new();
    match &linear_terms.lane_weights {
        PreparedLaneWeights::Dense(_) => return None,
        PreparedLaneWeights::Packing(packing) => {
            for segment in packing.segments.iter().filter(|s| s.lane_count != 0) {
                if segment.source_lane_start.checked_add(segment.lane_count)?
                    > source_lane_count(segment.source_index)
                    || segment.target_lane_start.checked_add(segment.lane_count)? > live_lane_count
                {
                    return None;
                }
                let source_block_start = source_blocks
                    .get(segment.source_index)?
                    .checked_add(segment.source_lane_start)?;
                segments.push(PrefixSourceSegment {
                    factor: segment.factor,
                    target_lane_start: u32::try_from(segment.target_lane_start).ok()?,
                    source_block_start: u32::try_from(source_block_start).ok()?,
                    lane_count: u32::try_from(segment.lane_count).ok()?,
                });
            }
        }
        PreparedLaneWeights::Sparse(lane_terms) => {
            for (lane, terms) in lane_terms.iter().enumerate().take(live_lane_count) {
                for term in terms {
                    if term.lane < source_lane_count(term.source_index) {
                        let source_block_start = source_blocks
                            .get(term.source_index)?
                            .checked_add(term.lane)?;
                        segments.push(PrefixSourceSegment {
                            factor: term.factor,
                            target_lane_start: u32::try_from(lane).ok()?,
                            source_block_start: u32::try_from(source_block_start).ok()?,
                            lane_count: 1,
                        });
                    }
                }
            }
        }
    }
    Some(segments)
}

impl<E: Field> dyn PrefixDevice<E> {
    /// A declined or unrepresentable scan leaves the device available for rounds.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn scan_prefix(
        &mut self,
        lane_weights: &[E],
        linear_terms: &PreparedProverLinearTerms<E>,
        source_blocks: &[usize],
        source_block_count: usize,
        (eq_low, eq_high): (&[E], &[E]),
        tau2: E,
        coeff_count: usize,
    ) -> Result<Option<PrefixScanOutput<E>>, AkitaError> {
        let Some(segments) =
            build_prefix_source_segments(linear_terms, source_blocks, lane_weights.len())
        else {
            return Ok(None);
        };
        let Some(scan) = self.initial_scan(
            lane_weights,
            &segments,
            source_block_count,
            eq_low,
            eq_high,
            tau2,
        )?
        else {
            return Ok(None);
        };
        let source_mass_len = source_block_count
            .checked_mul(coeff_count)
            .ok_or_else(|| AkitaError::Internal("prefix source mass overflow".into()))?;
        if scan.alpha_mass.len() != coeff_count || scan.source_mass.len() != source_mass_len {
            return Err(AkitaError::Internal(
                "prefix device initial scan length mismatch".into(),
            ));
        }
        Ok(Some(scan))
    }

    pub(super) fn norm_terms<'a>(
        &mut self,
        lookups: &[E],
        split_eq: &GruenSplitEq<E>,
        recovery: Option<PreparedLinearQRecovery<'a, E>>,
    ) -> Result<NormRoundTerms<'a, E>, AkitaError> {
        let (first, second) = split_eq.remaining_eq_tables();
        let totals = self.norm_round(lookups, first, second, recovery.is_none())?;
        Ok(NormRoundTerms::from_totals(totals, recovery))
    }
}
