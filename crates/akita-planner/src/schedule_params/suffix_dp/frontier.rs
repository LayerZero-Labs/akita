use std::{cell::OnceCell, collections::BTreeMap, sync::Arc};

use akita_error::AkitaError;

use crate::{schedule_params::CompleteObjectiveBound, PlannerPolicy};

use super::{child_choice, ChildEdgePrice, ParentObservableKey, ScheduleCandidate};

#[derive(Clone, Copy)]
pub(super) enum Projection {
    FirstDirectSetup,
    Payload,
}

impl Projection {
    const ALL: [Self; 2] = [Self::FirstDirectSetup, Self::Payload];

    const fn bit(self) -> u8 {
        match self {
            Self::FirstDirectSetup => 1,
            Self::Payload => 2,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct ProjectionMask(u8);

impl ProjectionMask {
    fn insert(&mut self, projection: Projection) {
        self.0 |= projection.bit();
    }

    const fn contains(self, projection: Projection) -> bool {
        self.0 & projection.bit() != 0
    }

    const fn is_empty(self) -> bool {
        self.0 == 0
    }

    fn iter(self) -> impl Iterator<Item = Projection> {
        Projection::ALL
            .into_iter()
            .filter(move |&projection| self.contains(projection))
    }
}

pub(super) fn consider_child_suffixes<'a>(
    edge: &super::ChildEdge<'_>,
    child_candidates: impl IntoIterator<Item = &'a ScheduleCandidate>,
    priced_edge: ChildEdgePrice,
    parent_cost: &ParentObservableKey,
    incoming_setup_prefix: Option<usize>,
    projections: &[Projection],
    frontier: &mut ProjectedFrontier,
) -> Result<(), AkitaError> {
    for suffix in child_candidates {
        let Some(candidate) = child_choice(edge, priced_edge, suffix)? else {
            continue;
        };
        if incoming_setup_prefix.is_some_and(|natural_len| {
            candidate.suffix_folds.is_empty()
                || candidate.metrics().first_direct_setup_capacity
                    >= crate::schedule_params::SetupPrefixCapacity::for_natural_len(natural_len)
        }) {
            continue;
        }
        frontier.consider(
            edge.policy,
            edge.diagnostics,
            parent_cost,
            candidate.metrics(),
            candidate.suffix_folds.len() + 1,
            || candidate.into_candidate(),
            projections,
        )?;
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct SetupScore {
    first_direct_setup_capacity: crate::schedule_params::SetupPrefixCapacity,
    first_direct_output_witness_len: usize,
    cost: crate::schedule_params::ProofCost,
    setup_field_elements: usize,
}

#[derive(Clone, Copy)]
struct PayloadScore {
    cost: crate::schedule_params::ProofCost,
    setup_field_elements: usize,
}

fn setup_envelope_score(
    selection_policy: crate::SelectionPolicyId,
    setup_field_elements: usize,
) -> usize {
    if selection_policy
        == crate::SelectionPolicyId::MinPaddedSetupEnvelopeThenFirstDirectThenExactProofAndWorkV6
    {
        akita_params::padded_setup_prefix_len(setup_field_elements)
    } else {
        setup_field_elements
    }
}

fn setup_score(
    selection_policy: crate::SelectionPolicyId,
    metrics: super::super::CandidateMetrics,
) -> SetupScore {
    SetupScore {
        first_direct_setup_capacity: metrics.first_direct_setup_capacity,
        first_direct_output_witness_len: metrics.first_direct_output_witness_len,
        cost: metrics.cost,
        setup_field_elements: setup_envelope_score(selection_policy, metrics.setup_field_elements),
    }
}

fn payload_score(
    selection_policy: crate::SelectionPolicyId,
    metrics: super::super::CandidateMetrics,
) -> PayloadScore {
    PayloadScore {
        cost: metrics.cost,
        setup_field_elements: setup_envelope_score(selection_policy, metrics.setup_field_elements),
    }
}

#[derive(Clone)]
struct ProjectedCandidate {
    descriptor: OnceCell<Arc<[u8]>>,
    descriptor_context: OnceCell<DescriptorOrderContext>,
    admission: ParentAdmissionClass,
    schedule: ScheduleCandidate,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct DescriptorOrderContext {
    fold_count: usize,
    first_fold_descriptor: Option<Arc<[u8]>>,
}

impl DescriptorOrderContext {
    fn canonical_before<'a>(
        &self,
        other: &Self,
        descriptors: impl FnOnce() -> Result<(&'a [u8], &'a [u8]), AkitaError>,
    ) -> Result<bool, AkitaError> {
        if self != other {
            return Ok(false);
        }
        let (left, right) = descriptors()?;
        Ok(left <= right)
    }
}

impl ProjectedCandidate {
    fn context(&self) -> &DescriptorOrderContext {
        self.descriptor_context
            .get_or_init(|| DescriptorOrderContext {
                fold_count: self.schedule.folds.len(),
                first_fold_descriptor: self
                    .schedule
                    .first_fold_params()
                    .map(akita_params::CommittedGroupParams::canonical_descriptor_bytes)
                    .map(Arc::from),
            })
    }

    fn descriptor(
        &self,
        diagnostics: Option<&crate::diagnostics::PlannerDiagnostics>,
    ) -> Result<&[u8], AkitaError> {
        if let Some(bytes) = self.descriptor.get() {
            return Ok(bytes);
        }
        let bytes = self.schedule.descriptor_bytes(diagnostics)?;
        Ok(self.descriptor.get_or_init(|| bytes.into()))
    }

    fn dominates(
        &self,
        other: &Self,
        projection: Projection,
        policy: crate::SelectionPolicyId,
        diagnostics: Option<&crate::diagnostics::PlannerDiagnostics>,
    ) -> Result<bool, AkitaError> {
        let left = self.schedule.metrics();
        let right = other.schedule.metrics();
        // Only numeric ties reach this closure. A common parent preserves
        // descriptor order only for equal fold counts and first folds.
        let canonical = || {
            Ok(self.schedule.folds.len() == other.schedule.folds.len()
                && self.context().canonical_before(other.context(), || {
                    Ok((
                        self.descriptor(diagnostics)?,
                        other.descriptor(diagnostics)?,
                    ))
                })?)
        };
        match projection {
            Projection::FirstDirectSetup => setup_projection_dominates(
                policy,
                setup_score(policy, left),
                self.admission,
                setup_score(policy, right),
                other.admission,
                &canonical,
            ),
            Projection::Payload => payload_projection_dominates(
                policy,
                payload_score(policy, left),
                self.admission,
                payload_score(policy, right),
                other.admission,
                &canonical,
            ),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct ParentAdmissionClass {
    fold_depth: u8,
    first_direct_setup_capacity: crate::schedule_params::SetupPrefixCapacity,
}

impl ParentAdmissionClass {
    pub(super) fn new(folds: usize, metrics: super::super::CandidateMetrics) -> Self {
        Self {
            fold_depth: folds.min(2) as u8,
            first_direct_setup_capacity: metrics.first_direct_setup_capacity,
        }
    }

    fn admits_every_parent_of(self, other: Self) -> bool {
        self.fold_depth >= other.fold_depth
            && self.first_direct_setup_capacity <= other.first_direct_setup_capacity
    }

    pub(super) fn is_admitted_by(
        self,
        require_child_fold: bool,
        offloaded: bool,
        natural_setup_field_len: usize,
    ) -> bool {
        (!require_child_fold || self.fold_depth >= 1)
            && (!offloaded
                || (self.fold_depth >= 2
                    && self.first_direct_setup_capacity
                        < crate::schedule_params::SetupPrefixCapacity::for_natural_len(
                            natural_setup_field_len,
                        )))
    }
}

#[derive(Clone, Default)]
pub(crate) struct ProjectedObjectiveChoices {
    setup: Vec<ProjectedCandidate>,
    payload: Vec<ProjectedCandidate>,
}

/// Completed frontier choices stored in the exact suffix memo.
///
/// Parents consume only the schedules. Dropping the cached descriptors and
/// descriptor contexts here keeps the exact suffix memo compact.
pub(super) struct ObjectiveChoices {
    setup: Vec<ScheduleCandidate>,
    payload: Vec<ScheduleCandidate>,
}

impl ObjectiveChoices {
    pub(super) fn setup_candidates(&self) -> impl Iterator<Item = &ScheduleCandidate> {
        self.setup.iter()
    }

    pub(super) fn payload_candidates(&self) -> impl Iterator<Item = &ScheduleCandidate> {
        self.payload.iter()
    }
}

impl ProjectedObjectiveChoices {
    pub(super) fn candidate_count(&self) -> usize {
        self.setup.len().saturating_add(self.payload.len())
    }

    pub(super) fn setup_candidates(&self) -> impl Iterator<Item = &ScheduleCandidate> {
        self.setup.iter().map(|candidate| &candidate.schedule)
    }

    #[cfg(all(test, feature = "catalog-gen"))]
    pub(super) fn payload_candidates(&self) -> impl Iterator<Item = &ScheduleCandidate> {
        self.payload.iter().map(|candidate| &candidate.schedule)
    }

    pub(super) fn into_payload_candidates(self) -> Vec<ScheduleCandidate> {
        self.payload
            .into_iter()
            .map(|candidate| candidate.schedule)
            .collect()
    }

    pub(super) fn into_objective_choices(self) -> ObjectiveChoices {
        ObjectiveChoices {
            setup: self
                .setup
                .into_iter()
                .map(|candidate| candidate.schedule)
                .collect(),
            payload: self
                .payload
                .into_iter()
                .map(|candidate| candidate.schedule)
                .collect(),
        }
    }

    fn projected(&self, projection: Projection) -> &[ProjectedCandidate] {
        match projection {
            Projection::FirstDirectSetup => &self.setup,
            Projection::Payload => &self.payload,
        }
    }

    fn projected_mut(&mut self, projection: Projection) -> &mut Vec<ProjectedCandidate> {
        match projection {
            Projection::FirstDirectSetup => &mut self.setup,
            Projection::Payload => &mut self.payload,
        }
    }
}

#[derive(Default)]
enum ParentEdge {
    #[default]
    Direct,
    PrecommittedRoot,
    Offloaded,
}

#[derive(Default)]
pub(super) struct ProjectedFrontier {
    parent: ParentEdge,
    pub(super) by_parent_cost: BTreeMap<ParentObservableKey, ProjectedObjectiveChoices>,
}

impl ProjectedFrontier {
    pub(super) fn new(ctx: &super::SuffixCtx<'_>, state: super::SuffixState<'_>) -> Self {
        let parent = match state.topology {
            super::SuffixTopology::SetupPrefixed { .. } => ParentEdge::Offloaded,
            super::SuffixTopology::Direct { .. } if ctx.requires_fold_at(state.level) => {
                ParentEdge::PrecommittedRoot
            }
            super::SuffixTopology::Direct { .. } => ParentEdge::Direct,
        };
        Self {
            parent,
            by_parent_cost: BTreeMap::new(),
        }
    }

    fn admission(
        &self,
        folds: usize,
        metrics: super::super::CandidateMetrics,
    ) -> ParentAdmissionClass {
        // A direct edge fixes its own setup capacity. Only a precommitted
        // root requires a child fold. Offloading also checks two folds and
        // the child's first direct capacity, so keep both coordinates there.
        let fold_depth = match self.parent {
            ParentEdge::Offloaded => return ParentAdmissionClass::new(folds, metrics),
            ParentEdge::PrecommittedRoot => folds.min(1) as u8,
            ParentEdge::Direct => 0,
        };
        ParentAdmissionClass {
            fold_depth,
            first_direct_setup_capacity: crate::schedule_params::SetupPrefixCapacity::MAX,
        }
    }

    pub(super) fn candidate_count(&self) -> usize {
        self.by_parent_cost
            .values()
            .map(ProjectedObjectiveChoices::candidate_count)
            .sum()
    }

    pub(super) fn recursive_direct_bound_is_strictly_worse(
        &self,
        parent_cost: &ParentObservableKey,
        first_direct_setup_capacity: crate::schedule_params::SetupPrefixCapacity,
        lower_bound: CompleteObjectiveBound,
    ) -> bool {
        let candidate_admission = ParentAdmissionClass {
            fold_depth: 2,
            first_direct_setup_capacity,
        };
        let Some(choices) = self.by_parent_cost.get(parent_cost) else {
            return false;
        };
        recursive_direct_bound_is_dominated(candidate_admission, lower_bound, choices)
    }

    pub(super) fn consider_candidate(
        &mut self,
        policy: &PlannerPolicy,
        level: usize,
        diagnostics: Option<&crate::diagnostics::PlannerDiagnostics>,
        candidate: ScheduleCandidate,
        projections: &[Projection],
    ) -> Result<(), AkitaError> {
        let parent_cost = ParentObservableKey::new(policy, level, candidate.successor())?;
        self.consider(
            policy,
            diagnostics,
            &parent_cost,
            candidate.metrics(),
            candidate.folds.len(),
            || candidate,
            projections,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn consider(
        &mut self,
        policy: &PlannerPolicy,
        diagnostics: Option<&crate::diagnostics::PlannerDiagnostics>,
        parent_cost: &ParentObservableKey,
        metrics: super::super::CandidateMetrics,
        fold_count: usize,
        materialize: impl FnOnce() -> ScheduleCandidate,
        projections: &[Projection],
    ) -> Result<(), AkitaError> {
        let admission = self.admission(fold_count, metrics);
        let retained =
            self.retained_primary_projections(policy, parent_cost, metrics, admission, projections);
        if retained.is_empty() {
            return Ok(());
        }
        let candidate = ProjectedCandidate {
            descriptor: OnceCell::new(),
            descriptor_context: OnceCell::new(),
            admission,
            schedule: materialize(),
        };
        let choices = self.by_parent_cost.entry(parent_cost.clone()).or_default();
        'projection: for projection in retained.iter() {
            let frontier = choices.projected_mut(projection);
            for existing in frontier.iter() {
                if existing.dominates(
                    &candidate,
                    projection,
                    policy.selection_policy,
                    diagnostics,
                )? {
                    continue 'projection;
                }
            }
            for index in (0..frontier.len()).rev() {
                if candidate.dominates(
                    &frontier[index],
                    projection,
                    policy.selection_policy,
                    diagnostics,
                )? {
                    frontier.remove(index);
                }
            }
            frontier.push(candidate.clone());
        }
        Ok(())
    }

    fn retained_primary_projections(
        &self,
        policy: &PlannerPolicy,
        parent_cost: &ParentObservableKey,
        metrics: super::super::CandidateMetrics,
        admission: ParentAdmissionClass,
        projections: &[Projection],
    ) -> ProjectionMask {
        let choices = self.by_parent_cost.get(parent_cost);
        let keep = |projection| match projection {
            Projection::FirstDirectSetup => !choices.is_some_and(|choices| {
                choices.projected(projection).iter().any(|existing| {
                    setup_primary_strictly_dominates(
                        policy.selection_policy,
                        setup_score(policy.selection_policy, existing.schedule.metrics()),
                        existing.admission,
                        setup_score(policy.selection_policy, metrics),
                        admission,
                    )
                })
            }),
            Projection::Payload => !choices.is_some_and(|choices| {
                choices.projected(projection).iter().any(|existing| {
                    payload_primary_strictly_dominates(
                        policy.selection_policy,
                        payload_score(policy.selection_policy, existing.schedule.metrics()),
                        existing.admission,
                        payload_score(policy.selection_policy, metrics),
                        admission,
                    )
                })
            }),
        };
        let mut retained = ProjectionMask::default();
        for &projection in projections {
            if keep(projection) {
                retained.insert(projection);
            }
        }
        retained
    }
}

fn recursive_direct_bound_is_dominated(
    candidate_admission: ParentAdmissionClass,
    lower_bound: CompleteObjectiveBound,
    incumbents: &ProjectedObjectiveChoices,
) -> bool {
    Projection::ALL.into_iter().all(|projection| {
        projection_bound_is_dominated(
            projection,
            candidate_admission,
            lower_bound,
            incumbents
                .projected(projection)
                .iter()
                .map(|candidate| (candidate.admission, candidate.schedule.metrics())),
        )
    })
}

fn projection_bound_is_dominated(
    projection: Projection,
    candidate_admission: ParentAdmissionClass,
    lower_bound: CompleteObjectiveBound,
    incumbents: impl IntoIterator<Item = (ParentAdmissionClass, super::super::CandidateMetrics)>,
) -> bool {
    incumbents.into_iter().any(|(admission, metrics)| {
        admission.admits_every_parent_of(candidate_admission)
            && match projection {
                Projection::FirstDirectSetup => {
                    lower_bound.is_strictly_worse_for_recursive_parent(metrics)
                }
                Projection::Payload => lower_bound.is_strictly_worse_for_recursive_payload(metrics),
            }
    })
}

fn setup_primary_strictly_dominates(
    selection_policy: crate::SelectionPolicyId,
    left_score: SetupScore,
    left_admission: ParentAdmissionClass,
    right_score: SetupScore,
    right_admission: ParentAdmissionClass,
) -> bool {
    if !left_admission.admits_every_parent_of(right_admission) {
        return false;
    }
    if matches!(
        selection_policy,
        crate::SelectionPolicyId::MinPaddedSetupEnvelopeThenFirstDirectThenExactProofAndWorkV6
    ) {
        return left_score.setup_field_elements <= right_score.setup_field_elements
            && (left_score.first_direct_setup_capacity < right_score.first_direct_setup_capacity
                || (left_score.first_direct_setup_capacity
                    == right_score.first_direct_setup_capacity
                    && (left_score.cost.strictly_better(right_score.cost)
                        || (left_score.cost.never_worse(right_score.cost)
                            && left_score.first_direct_output_witness_len
                                < right_score.first_direct_output_witness_len))));
    }
    left_score.first_direct_setup_capacity < right_score.first_direct_setup_capacity
        || (left_score.first_direct_setup_capacity == right_score.first_direct_setup_capacity
            && left_score.cost.strictly_better(right_score.cost))
}

fn setup_projection_dominates(
    policy: crate::SelectionPolicyId,
    left: SetupScore,
    left_admission: ParentAdmissionClass,
    right: SetupScore,
    right_admission: ParentAdmissionClass,
    canonical: &dyn Fn() -> Result<bool, AkitaError>,
) -> Result<bool, AkitaError> {
    let envelope_first = policy
        == crate::SelectionPolicyId::MinPaddedSetupEnvelopeThenFirstDirectThenExactProofAndWorkV6;
    Ok(
        setup_primary_strictly_dominates(policy, left, left_admission, right, right_admission)
            || (left_admission.admits_every_parent_of(right_admission)
                && left.first_direct_setup_capacity == right.first_direct_setup_capacity
                && (!envelope_first
                    || left.first_direct_output_witness_len
                        == right.first_direct_output_witness_len)
                && left.cost.never_worse(right.cost)
                && left.setup_field_elements <= right.setup_field_elements
                && canonical()?),
    )
}

fn payload_primary_strictly_dominates(
    selection_policy: crate::SelectionPolicyId,
    left_score: PayloadScore,
    left_admission: ParentAdmissionClass,
    right_score: PayloadScore,
    right_admission: ParentAdmissionClass,
) -> bool {
    left_admission.admits_every_parent_of(right_admission)
        && left_score.cost.strictly_better(right_score.cost)
        && (selection_policy
            != crate::SelectionPolicyId::MinPaddedSetupEnvelopeThenFirstDirectThenExactProofAndWorkV6
            || left_score.setup_field_elements <= right_score.setup_field_elements)
}

fn payload_projection_dominates(
    policy: crate::SelectionPolicyId,
    left: PayloadScore,
    left_admission: ParentAdmissionClass,
    right: PayloadScore,
    right_admission: ParentAdmissionClass,
    canonical: &dyn Fn() -> Result<bool, AkitaError>,
) -> Result<bool, AkitaError> {
    Ok(
        payload_primary_strictly_dominates(policy, left, left_admission, right, right_admission)
            || (left_admission.admits_every_parent_of(right_admission)
                && left.cost.never_worse(right.cost)
                && left.setup_field_elements <= right.setup_field_elements
                && canonical()?),
    )
}

#[cfg(test)]
mod tests;
