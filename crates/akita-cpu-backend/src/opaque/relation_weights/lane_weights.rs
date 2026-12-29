use std::ops::Range;

use akita_error::AkitaError;
use akita_types::{RelationWeightContribution, RelationWeightEvent};
use jolt_field::Field;

use super::split_disjoint_mut;

/// Relation weights accumulated per relation coefficient lane.
///
/// A contribution adds `scalar * alpha^(e + c)` to physical coefficient
/// `p + c` for every `c` below its width, where the first coefficient `p`, the
/// first alpha exponent `e`, and the width are multiples of the relation
/// coefficient block `L`. Coefficient `lane * L + c` with `c < L` then carries
/// `lanes[lane] * alpha^c`, so the contribution adds `scalar * alpha^(e + j L)`
/// to lane `p / L + j`. Overlapping contributions are intentionally additive.
pub(crate) struct RelationLaneWeights<E: Field> {
    lanes: Vec<E>,
    alpha_powers: Vec<E>,
    relation_coefficient_block_len: usize,
    setup_is_deferred: bool,
    recomposed_et: Option<RecomposedSegments<E>>,
}

/// The weights that read a shifted field segment, `ê` or `t̂`, recomposed, in
/// lanes of `lane_len` coefficients over each shifted segment's cells alone:
/// the consistency rows' weights on `ê` (the packed E events under
/// coefficient packing) and the inner rows' weights on `t̂`, without the `D`
/// and `B` rows' setup weights on their digits.
pub(crate) struct RecomposedSegments<E> {
    lane_len: usize,
    segments: Vec<SegmentLanes<E>>,
}

/// The lanes of one shifted segment, from lane `first_lane`.
struct SegmentLanes<E> {
    first_lane: usize,
    lanes: Vec<E>,
}

impl<E: Field> RecomposedSegments<E> {
    /// Zero lanes over the disjoint `spans`, each a range of whole lanes;
    /// `None` without a span.
    pub(crate) fn new(spans: &[Range<usize>], lane_len: usize) -> Result<Option<Self>, AkitaError> {
        if spans.is_empty() {
            return Ok(None);
        }
        let mut segments = spans
            .iter()
            .map(|span| {
                let lanes = aligned_lane_range(span.start, span.len(), lane_len)
                    .ok_or_else(unaligned_event)?;
                Ok(SegmentLanes {
                    first_lane: lanes.start,
                    lanes: vec![E::zero(); lanes.len()],
                })
            })
            .collect::<Result<Vec<_>, AkitaError>>()?;
        segments.sort_unstable_by_key(|segment| segment.first_lane);
        if segments
            .windows(2)
            .any(|pair| pair[0].first_lane + pair[0].lanes.len() > pair[1].first_lane)
        {
            return Err(AkitaError::Internal("recomposed segments overlap".into()));
        }
        Ok(Some(Self { lane_len, segments }))
    }

    /// Coefficients per lane.
    #[cfg_attr(
        not(feature = "projected-l2"),
        expect(dead_code, reason = "only the projected-L2 Stage 2 reads the lanes")
    )]
    pub(crate) fn lane_len(&self) -> usize {
        self.lane_len
    }

    /// The segment holding `lanes`, with the lanes' offset in it; `None` when
    /// `lanes` meets no segment.
    fn locate(&self, lanes: &Range<usize>) -> Result<Option<(usize, usize)>, AkitaError> {
        for (index, segment) in self.segments.iter().enumerate() {
            let end = segment.first_lane + segment.lanes.len();
            if lanes.start >= segment.first_lane && lanes.end <= end {
                return Ok(Some((index, lanes.start - segment.first_lane)));
            }
            if lanes.start < end && segment.first_lane < lanes.end {
                return Err(AkitaError::Internal(
                    "a relation address straddles a recomposed segment".into(),
                ));
            }
        }
        Ok(None)
    }

    /// The lanes of the `coefficient_count` coefficients from
    /// `physical_start`, `None` outside every segment.
    fn lanes_mut(
        &mut self,
        physical_start: usize,
        coefficient_count: usize,
    ) -> Result<Option<&mut [E]>, AkitaError> {
        let lanes = aligned_lane_range(physical_start, coefficient_count, self.lane_len)
            .ok_or_else(unaligned_event)?;
        Ok(match self.locate(&lanes)? {
            Some((index, offset)) => self.segments[index]
                .lanes
                .get_mut(offset..offset + lanes.len()),
            None => None,
        })
    }

    /// Disjoint windows over the aligned physical coefficient `extents`, in
    /// their order: `None` for an extent outside every segment.
    pub(super) fn windows_mut(
        &mut self,
        extents: &[Range<usize>],
    ) -> Result<Vec<Option<LaneWindow<'_, E>>>, AkitaError> {
        let mut placed = vec![Vec::new(); self.segments.len()];
        for (extent_index, extent) in extents.iter().enumerate() {
            if extent.is_empty() {
                continue;
            }
            let lanes = aligned_lane_range(extent.start, extent.len(), self.lane_len)
                .ok_or_else(unaligned_event)?;
            if let Some((segment, offset)) = self.locate(&lanes)? {
                placed[segment].push((extent_index, offset..offset + lanes.len()));
            }
        }
        let mut windows: Vec<Option<LaneWindow<'_, E>>> = extents.iter().map(|_| None).collect();
        let lane_len = self.lane_len;
        for (segment, placed) in self.segments.iter_mut().zip(placed) {
            let ranges: Vec<Range<usize>> = placed.iter().map(|(_, range)| range.clone()).collect();
            let first_lane = segment.first_lane;
            for ((extent_index, range), lanes) in placed
                .into_iter()
                .zip(split_disjoint_mut(&mut segment.lanes, &ranges)?)
            {
                windows[extent_index] = Some(LaneWindow {
                    lanes,
                    first_lane: first_lane + range.start,
                    relation_coefficient_block_len: lane_len,
                });
            }
        }
        Ok(windows)
    }

    /// The lane of physical coefficient `cell`, `None` outside every segment.
    #[cfg_attr(
        not(feature = "projected-l2"),
        expect(dead_code, reason = "only the projected-L2 Stage 2 reads the lanes")
    )]
    pub(crate) fn lane(&self, cell: usize) -> Option<E> {
        let lane = cell / self.lane_len;
        self.segments.iter().find_map(|segment| {
            lane.checked_sub(segment.first_lane)
                .and_then(|offset| segment.lanes.get(offset))
                .copied()
        })
    }
}

/// Rank-one response-norm weights in low coefficient and high lane coordinates.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ResponseNormFactors<E: Field> {
    pub(crate) coefficient_weights: Vec<E>,
    pub(crate) lane_weights: Vec<E>,
}

/// Exact common-alpha factorization of the padded relation-weight table.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RelationWeightFactorization<E: Field> {
    common_alpha_factor: Vec<E>,
    relation_lane_weights: Vec<E>,
}

impl<E: Field> RelationWeightFactorization<E> {
    #[cfg(test)]
    pub(crate) fn new(
        common_alpha_factor: Vec<E>,
        relation_lane_weights: Vec<E>,
    ) -> Result<Self, AkitaError> {
        if common_alpha_factor.is_empty()
            || !common_alpha_factor.len().is_power_of_two()
            || relation_lane_weights.is_empty()
            || !relation_lane_weights.len().is_power_of_two()
        {
            return Err(AkitaError::InvalidSetup(
                "relation factorization dimensions must be nonzero powers of two".into(),
            ));
        }
        Ok(Self {
            common_alpha_factor,
            relation_lane_weights,
        })
    }

    /// Alpha powers on the low coefficient block shared by every role.
    #[must_use]
    pub(crate) fn common_alpha_factor(&self) -> &[E] {
        &self.common_alpha_factor
    }

    /// Relation weights after removing the shared low alpha factor.
    #[must_use]
    pub(crate) fn relation_lane_weights(&self) -> &[E] {
        &self.relation_lane_weights
    }

    pub(crate) fn common_alpha_factor_mut(&mut self) -> &mut Vec<E> {
        &mut self.common_alpha_factor
    }

    pub(crate) fn take_lane_weights(&mut self) -> Vec<E> {
        std::mem::take(&mut self.relation_lane_weights)
    }

    pub(crate) fn take(&mut self) -> Self {
        Self {
            common_alpha_factor: std::mem::take(&mut self.common_alpha_factor),
            relation_lane_weights: self.take_lane_weights(),
        }
    }

    /// Expand this factorization over its complete padded flat domain.
    #[cfg(test)]
    pub(crate) fn materialize_dense(&self) -> Result<Vec<E>, AkitaError> {
        let length = self
            .common_alpha_factor
            .len()
            .checked_mul(self.relation_lane_weights.len())
            .ok_or_else(|| AkitaError::InvalidSetup("relation weight length overflow".into()))?;
        let mut weights = Vec::with_capacity(length);
        for &lane in &self.relation_lane_weights {
            weights.extend(
                self.common_alpha_factor
                    .iter()
                    .map(|&coefficient| lane * coefficient),
            );
        }
        Ok(weights)
    }
}

impl<E: Field> RelationLaneWeights<E> {
    /// Empty weights over `physical_field_len` coefficients.
    ///
    /// `alpha_powers` must cover every contribution's alpha exponents.
    pub(super) fn new(
        alpha_powers: Vec<E>,
        relation_coefficient_block_len: usize,
        physical_field_len: usize,
        setup_is_deferred: bool,
    ) -> Result<Self, AkitaError> {
        let lane_capacity = physical_field_len
            .checked_div(relation_coefficient_block_len)
            .filter(|capacity| {
                capacity.is_power_of_two()
                    && physical_field_len.is_multiple_of(relation_coefficient_block_len)
            })
            .ok_or_else(|| AkitaError::Internal("relation lane capacity is invalid".into()))?;
        if alpha_powers.len() < relation_coefficient_block_len {
            return Err(AkitaError::Internal(
                "relation alpha powers do not cover one coefficient block".into(),
            ));
        }
        Ok(Self {
            lanes: vec![E::zero(); lane_capacity],
            alpha_powers,
            relation_coefficient_block_len,
            setup_is_deferred,
            recomposed_et: None,
        })
    }

    /// Track, beside the relation lanes, the recomposed weights on the
    /// shifted segments' cells `spans` ([`Self::take_recomposed_et`]).
    pub(super) fn track_recomposed_et(&mut self, spans: &[Range<usize>]) -> Result<(), AkitaError> {
        self.recomposed_et = RecomposedSegments::new(spans, self.relation_coefficient_block_len)?;
        Ok(())
    }

    /// The relation lanes and the recomposed segments, for scatter windows.
    pub(super) fn lanes_and_recomposed_mut(
        &mut self,
    ) -> (&mut [E], Option<&mut RecomposedSegments<E>>) {
        (&mut self.lanes, self.recomposed_et.as_mut())
    }

    /// The recomposed weights under the relation's common alpha factor, on a
    /// level that shifts `ê` or `t̂`.
    pub(crate) fn take_recomposed_et(&mut self) -> Option<RecomposedSegments<E>> {
        self.recomposed_et.take()
    }

    #[must_use]
    pub(super) fn alpha_powers(&self) -> &[E] {
        &self.alpha_powers
    }

    /// `alpha^(j L)` for every lane-aligned exponent the alpha powers cover.
    #[must_use]
    pub(super) fn lane_alpha_powers(&self) -> Vec<E> {
        self.alpha_powers
            .iter()
            .step_by(self.relation_coefficient_block_len)
            .copied()
            .collect()
    }

    /// Accumulated lanes; a deferred setup claim leaves out setup terms.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn lanes(&self) -> &[E] {
        &self.lanes
    }

    fn lane_range(
        &self,
        physical_start: usize,
        coefficient_count: usize,
    ) -> Result<Range<usize>, AkitaError> {
        aligned_lane_range(
            physical_start,
            coefficient_count,
            self.relation_coefficient_block_len,
        )
        .filter(|lanes| lanes.end <= self.lanes.len())
        .ok_or_else(unaligned_event)
    }

    /// Accumulated lanes, for scatter windows.
    pub(super) fn lanes_mut(&mut self) -> &mut [E] {
        &mut self.lanes
    }

    pub(super) fn push(
        &mut self,
        physical_start: usize,
        coefficient_count: usize,
        alpha_exponent_start: usize,
        scalar: E,
        contribution: RelationWeightContribution,
    ) -> Result<(), AkitaError> {
        let Some(EventLanes {
            lanes,
            alpha_exponents,
        }) = self.event_lanes(
            physical_start,
            coefficient_count,
            alpha_exponent_start,
            scalar,
            contribution,
        )?
        else {
            return Ok(());
        };
        let alpha_powers = self.alpha_powers[alpha_exponents]
            .iter()
            .step_by(self.relation_coefficient_block_len);
        for (lane, &alpha_power) in self.lanes[lanes].iter_mut().zip(alpha_powers) {
            *lane += scalar * alpha_power;
        }
        Ok(())
    }

    /// The lanes and alpha exponents a contribution adds to, `None` for a
    /// zero scalar.
    fn event_lanes(
        &self,
        physical_start: usize,
        coefficient_count: usize,
        alpha_exponent_start: usize,
        scalar: E,
        contribution: RelationWeightContribution,
    ) -> Result<Option<EventLanes>, AkitaError> {
        if scalar.is_zero() {
            return Ok(None);
        }
        let alpha_exponent_end = alpha_exponent_start
            .checked_add(coefficient_count)
            .ok_or_else(|| AkitaError::Internal("relation alpha range overflow".into()))?;
        if !coefficient_count.is_power_of_two()
            || !alpha_exponent_start.is_multiple_of(self.relation_coefficient_block_len)
            || alpha_exponent_end > self.alpha_powers.len()
            || (self.setup_is_deferred && contribution == RelationWeightContribution::SetupMatrix)
        {
            return Err(unaligned_event());
        }
        Ok(Some(EventLanes {
            lanes: self.lane_range(physical_start, coefficient_count)?,
            alpha_exponents: alpha_exponent_start..alpha_exponent_end,
        }))
    }

    pub(super) fn extend_events(
        &mut self,
        events: impl IntoIterator<Item = RelationWeightEvent<E>>,
    ) -> Result<(), AkitaError> {
        for event in events {
            self.push(
                event.physical_coefficients().start,
                event.physical_coefficients().len(),
                event.alpha_exponent_start(),
                event.scalar(),
                event.contribution(),
            )?;
        }
        Ok(())
    }

    /// Add the events among `events` that lie on a shifted segment to the
    /// recomposed weights, on weights that track them
    /// ([`Self::track_recomposed_et`]).
    pub(super) fn extend_recomposed_events<'e>(
        &mut self,
        events: impl IntoIterator<Item = &'e RelationWeightEvent<E>>,
    ) -> Result<(), AkitaError>
    where
        E: 'e,
    {
        if self.recomposed_et.is_none() {
            return Ok(());
        }
        for event in events {
            let coefficients = event.physical_coefficients();
            let Some(EventLanes {
                alpha_exponents, ..
            }) = self.event_lanes(
                coefficients.start,
                coefficients.len(),
                event.alpha_exponent_start(),
                event.scalar(),
                event.contribution(),
            )?
            else {
                continue;
            };
            let alpha_powers = self.alpha_powers[alpha_exponents]
                .iter()
                .step_by(self.relation_coefficient_block_len);
            let recomposed = self
                .recomposed_et
                .as_mut()
                .ok_or_else(|| AkitaError::Internal("recomposed lanes are untracked".into()))?;
            let Some(lanes) = recomposed.lanes_mut(coefficients.start, coefficients.len())? else {
                continue;
            };
            for (lane, &alpha_power) in lanes.iter_mut().zip(alpha_powers) {
                *lane += event.scalar() * alpha_power;
            }
        }
        Ok(())
    }

    /// Split the weights into the shared low alpha factor and the lanes.
    pub(crate) fn into_factorization(self) -> Result<RelationWeightFactorization<E>, AkitaError> {
        if self.setup_is_deferred {
            return Err(AkitaError::Internal(
                "relation factorization requires direct setup contributions".into(),
            ));
        }
        let mut common_alpha_factor = self.alpha_powers;
        common_alpha_factor.truncate(self.relation_coefficient_block_len);
        Ok(RelationWeightFactorization {
            common_alpha_factor,
            relation_lane_weights: self.lanes,
        })
    }
}

/// Disjoint windows of `lanes`, a table of `lane_len`-coefficient lanes, over
/// the aligned physical coefficient `extents`, in the order of `extents`. An
/// empty extent has an empty window.
pub(super) fn lane_windows_mut<'a, E>(
    lanes: &'a mut [E],
    extents: &[Range<usize>],
    lane_len: usize,
) -> Result<Vec<LaneWindow<'a, E>>, AkitaError> {
    let lane_ranges = extents
        .iter()
        .map(|extent| {
            if extent.is_empty() {
                Ok(0..0)
            } else {
                aligned_lane_range(extent.start, extent.len(), lane_len).ok_or_else(unaligned_event)
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(split_disjoint_mut(lanes, &lane_ranges)?
        .into_iter()
        .zip(lane_ranges)
        .map(|(lanes, range)| LaneWindow {
            lanes,
            first_lane: range.start,
            relation_coefficient_block_len: lane_len,
        })
        .collect())
}

/// Mutable lanes of one aligned physical coefficient extent. A dense
/// coefficient table is the one-coefficient-lane case.
pub(super) struct LaneWindow<'a, E> {
    lanes: &'a mut [E],
    first_lane: usize,
    relation_coefficient_block_len: usize,
}

impl<E> LaneWindow<'_, E> {
    /// Lanes of the `coefficient_count` coefficients from `physical_start`,
    /// which must lie inside this window.
    pub(super) fn lanes_mut(
        &mut self,
        physical_start: usize,
        coefficient_count: usize,
    ) -> Result<&mut [E], AkitaError> {
        aligned_lane_range(
            physical_start,
            coefficient_count,
            self.relation_coefficient_block_len,
        )
        .and_then(|lanes| {
            let start = lanes.start.checked_sub(self.first_lane)?;
            self.lanes.get_mut(start..start + lanes.len())
        })
        .ok_or_else(|| AkitaError::Internal("relation address lies outside its window".into()))
    }
}

/// Lanes of `coefficient_count > 0` coefficients from `physical_start`, both
/// multiples of the relation coefficient block.
fn aligned_lane_range(
    physical_start: usize,
    coefficient_count: usize,
    relation_coefficient_block_len: usize,
) -> Option<Range<usize>> {
    let first = physical_start / relation_coefficient_block_len;
    (coefficient_count != 0
        && physical_start.is_multiple_of(relation_coefficient_block_len)
        && coefficient_count.is_multiple_of(relation_coefficient_block_len))
    .then(|| first.checked_add(coefficient_count / relation_coefficient_block_len))
    .flatten()
    .map(|end| first..end)
}

fn unaligned_event() -> AkitaError {
    AkitaError::Internal("relation event is unaligned or outside its checked domain".into())
}

/// The lanes a relation weight event adds to and its coefficients' alpha
/// exponents.
struct EventLanes {
    lanes: Range<usize>,
    alpha_exponents: Range<usize>,
}
