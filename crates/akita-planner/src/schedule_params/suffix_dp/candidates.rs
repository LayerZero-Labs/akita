use akita_error::AkitaError;
use akita_params::ScheduleLookupKey;
use akita_params::{
    try_extension_opening_reduction_level_bytes, CommitmentRingDims, CommittedGroupParams,
    OpeningClaimsLayout, PolynomialGroupLayout, TerminalFoldParams,
};

use crate::{
    planner::{
        precommitted_group_equivalence_classes, smallest_witness_root_candidates,
        PreparedRootFinalGroup, PreparedRootProducers,
    },
    PlannerPolicy,
};

use super::{
    derive_fold_candidates, derive_recursive_candidate_views, derive_terminal_candidates,
    dimension_candidates, precommit_openings::packing_precommit_opening_products,
    suffix_opening_layout, CandidateLayoutGuide, FoldCandidatePolicy, PackingChallengeRoute,
    RecursiveCandidateRequest, RecursiveFoldWork, SetupPrefixLayoutGuide, SetupPrefixSearchCache,
    SplitBoundPolicy, SuffixCtx, SuffixState,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum OpeningPurpose {
    TerminalOnly,
    FoldOnly,
    TerminalAndFold,
}

impl OpeningPurpose {
    const fn allows_terminal(self) -> bool {
        matches!(self, Self::TerminalOnly | Self::TerminalAndFold)
    }

    const fn allows_fold(self) -> bool {
        matches!(self, Self::FoldOnly | Self::TerminalAndFold)
    }
}

const fn trace_opening_purpose(
    packing_required: bool,
    terminal_seed_is_relevant: bool,
) -> Option<OpeningPurpose> {
    match (packing_required, terminal_seed_is_relevant) {
        (true, true) => Some(OpeningPurpose::TerminalOnly),
        (true, false) => None,
        (false, true) => Some(OpeningPurpose::TerminalAndFold),
        (false, false) => Some(OpeningPurpose::FoldOnly),
    }
}

#[derive(Clone)]
struct OpeningWork {
    dimensions: CommitmentRingDims,
    opening: crate::schedule_params::PlannerOpeningCandidate,
    /// One opening per class; `None` defers a large product to witness ranking.
    precommitted_class_openings: Option<Vec<crate::schedule_params::PlannerOpeningCandidate>>,
    purpose: OpeningPurpose,
}

pub(super) struct RawFoldCandidate {
    pub(super) params: CommittedGroupParams,
    pub(super) next_witness_len: usize,
}

pub(super) struct GeneratedCandidates {
    pub(super) terminal: Vec<CommittedGroupParams>,
    pub(super) folds: Vec<RawFoldCandidate>,
}

pub(super) struct CandidateDomain<'a> {
    pub(super) root_level_key: Option<&'a ScheduleLookupKey>,
    root_main_constraint: Option<&'a CommittedGroupParams>,
    guide_fold: Option<&'a CommittedGroupParams>,
    guide_terminal: Option<&'a TerminalFoldParams>,
    adaptation_guided: bool,
    pub(super) opening_layout: OpeningClaimsLayout,
    inner_source: crate::InnerBasisSource,
    inner_basis_range: std::ops::RangeInclusive<u32>,
    pub(super) opening_basis_range: std::ops::RangeInclusive<u32>,
    opening_work: Vec<OpeningWork>,
    fold_policy: FoldCandidatePolicy,
}

pub(crate) const fn state_allows_terminal_seed(
    is_root_level: bool,
    has_incoming_setup_prefix: bool,
) -> bool {
    !is_root_level && !has_incoming_setup_prefix
}

/// Enumerate the method/dimension work for one suffix state.
///
/// EvaluationTrace work remains before coefficient-packing work to preserve
/// deterministic tie behavior from the original search order.
fn opening_work_domain(
    ctx: &SuffixCtx<'_>,
    state: SuffixState<'_>,
    root_level_key: Option<&ScheduleLookupKey>,
    root_main_constraint: Option<&CommittedGroupParams>,
    guide_fold: Option<&CommittedGroupParams>,
    guide_terminal: Option<&TerminalFoldParams>,
    opening_shape: PolynomialGroupLayout,
) -> Result<Vec<OpeningWork>, AkitaError> {
    let policy = ctx.policy;
    let packing_required = akita_params::fold_requires_coefficient_packing(
        policy.chunks_at_level(state.level),
        state.level,
    );
    let terminal_seed_is_relevant = state_allows_terminal_seed(
        root_level_key.is_some(),
        state.topology.incoming_setup_prefix().is_some(),
    );
    let mut trace_work = Vec::new();
    let mut packing_work = Vec::new();

    let fold_constraint = root_main_constraint.or(guide_fold);
    let dimension_domain = if let Some(constraint) = fold_constraint {
        vec![constraint.role_dims()]
    } else if let Some(terminal) = guide_terminal {
        vec![CommitmentRingDims::uniform(terminal.d_a())]
    } else {
        dimension_candidates(policy, state.level, state.dimension_ceiling)?
    };
    for dimensions in dimension_domain {
        if root_level_key.is_some_and(|root_key| {
            !crate::schedule_params::precommitted_groups_support_opening_dimension(
                root_key.precommitteds.iter(),
                dimensions.d_d(),
            )
        }) {
            continue;
        }
        let constrained_opening = fold_constraint
            .map(|constraint| guided_opening(policy, state.level, constraint))
            .transpose()?
            .or_else(|| {
                guide_terminal.and_then(|terminal| {
                    (ctx.ring_challenge_config)(terminal.d_a())
                        .ok()
                        .map(crate::schedule_params::PlannerOpeningCandidate::evaluation_trace)
                })
            });
        let packing_domain = if let Some(opening) = constrained_opening {
            opening
                .is_coefficient_packing()
                .then_some(opening)
                .into_iter()
                .collect()
        } else {
            crate::schedule_params::PlannerOpeningCandidate::coefficient_packing_domain(
                policy.claim_ext_degree,
                dimensions,
            )?
        };
        let root_precommit_products = if !packing_domain.is_empty() {
            root_level_key
                .map(|root_key| {
                    let products = packing_precommit_opening_products(
                        policy,
                        dimensions,
                        root_key,
                        ctx.precommitted_source_contracts,
                    )?;
                    Ok(products)
                })
                .transpose()?
        } else {
            None
        };

        let trace_opening = match constrained_opening {
            Some(opening) if !opening.is_coefficient_packing() => Some(opening),
            Some(_) => None,
            None => (ctx.ring_challenge_config)(dimensions.d_a())
                .ok()
                .map(crate::schedule_params::PlannerOpeningCandidate::evaluation_trace),
        };
        if let Some(trace_opening) = trace_opening {
            if try_extension_opening_reduction_level_bytes(
                policy.challenge_field_bits()?,
                policy.claim_ext_degree,
                opening_shape,
            )?
            .is_some()
            {
                let precommitted_class_openings = if let Some(root_key) = root_level_key {
                    precommitted_group_equivalence_classes(
                        &root_key.precommitteds,
                        ctx.precommitted_source_contracts,
                    )?
                    .iter()
                    .map(|indices| {
                        let profile = &root_key.precommitteds[indices[0]];
                        (ctx.ring_challenge_config)(profile.inner.matrix.ring_dimension())
                            .ok()
                            .map(crate::schedule_params::PlannerOpeningCandidate::evaluation_trace)
                    })
                    .collect::<Option<Vec<_>>>()
                } else {
                    Some(Vec::new())
                };
                if let Some(precommitted_class_openings) = precommitted_class_openings {
                    if let Some(purpose) =
                        trace_opening_purpose(packing_required, terminal_seed_is_relevant)
                    {
                        trace_work.push(OpeningWork {
                            dimensions,
                            opening: trace_opening,
                            precommitted_class_openings: Some(precommitted_class_openings),
                            purpose,
                        });
                    }
                }
            }
        }

        for opening in packing_domain {
            match root_precommit_products.as_ref() {
                Some(Some(products)) => {
                    for assignment in products {
                        packing_work.push(OpeningWork {
                            dimensions,
                            opening,
                            precommitted_class_openings: Some(assignment.clone()),
                            purpose: OpeningPurpose::FoldOnly,
                        });
                    }
                }
                Some(None) => packing_work.push(OpeningWork {
                    dimensions,
                    opening,
                    precommitted_class_openings: None,
                    purpose: OpeningPurpose::FoldOnly,
                }),
                None => packing_work.push(OpeningWork {
                    dimensions,
                    opening,
                    precommitted_class_openings: Some(Vec::new()),
                    purpose: OpeningPurpose::FoldOnly,
                }),
            }
        }
    }

    trace_work.extend(packing_work);
    #[cfg(feature = "test-support")]
    if let super::RelationModeFilter::ForceFold {
        level,
        opening_method,
        d_a,
        ..
    } = ctx.relation_mode_filter
    {
        // Every child dimension is bounded by its parent's. Stop before
        // generating splits that can never reach the requested fold.
        if state.level <= level {
            trace_work.retain_mut(|work| {
                let allowed = if state.level == level {
                    work.dimensions.d_a() == d_a && work.opening.method() == opening_method
                } else {
                    work.dimensions.d_a() >= d_a
                };
                if !allowed || !work.purpose.allows_fold() {
                    return false;
                }
                work.purpose = OpeningPurpose::FoldOnly;
                true
            });
        }
    }
    Ok(trace_work)
}

fn guided_opening(
    policy: &PlannerPolicy,
    level: usize,
    constraint: &CommittedGroupParams,
) -> Result<crate::schedule_params::PlannerOpeningCandidate, AkitaError> {
    constraint.validate_selective_l2_occurrence(level)?;
    // A guided L2 packing fold starts with the same production Linf seed
    // as an unguided fold. Only the emitted L2 candidate uses the guide's shell.
    let opening = match constraint.opening_method() {
        akita_params::OpeningMethod::EvaluationTrace => {
            crate::schedule_params::PlannerOpeningCandidate::evaluation_trace(
                constraint.fold_challenge_config(),
            )
        }
        akita_params::OpeningMethod::SubringCoefficientPacking {
            challenge_subring_dimension,
        } => crate::schedule_params::PlannerOpeningCandidate::coefficient_packing(
            policy.claim_ext_degree,
            constraint.role_dims(),
            challenge_subring_dimension,
        )?
        .ok_or_else(|| {
            AkitaError::InvalidSetup("adapted opening is outside the current packing domain".into())
        })?,
    };
    opening.validate_for(policy.claim_ext_degree, constraint.role_dims())?;
    Ok(opening)
}

fn root_candidate_matches_constraint(
    candidate: &CommittedGroupParams,
    constraint: &CommittedGroupParams,
) -> bool {
    candidate.own_group() == constraint.own_group()
        && candidate.payload_mode == constraint.payload_mode
        && candidate.ring_relation_mode == constraint.ring_relation_mode
        && candidate.source_encoding == constraint.source_encoding
        && candidate.witness_chunk == constraint.witness_chunk
        && candidate.role_dims() == constraint.role_dims()
        && candidate.open_matrix.sis_table_key() == constraint.open_matrix.sis_table_key()
}

fn candidate_layout_guide(guide: &CommittedGroupParams) -> CandidateLayoutGuide {
    CandidateLayoutGuide {
        split: Some((
            guide.blocks().position_index_bits(),
            guide.outer_slice_count(),
        )),
        inner_route: PackingChallengeRoute::from(guide.inner().matrix.security_route()),
        setup_prefix: guide.setup_prefix().map(|prefix| SetupPrefixLayoutGuide {
            log_basis_inner: prefix.profile.inner.digits.log_basis,
            position_index_bits: prefix.profile.blocks.position_index_bits(),
            outer_slice_count: prefix.profile.outer_slice_count,
        }),
    }
}

fn setup_prefix_structure_matches(
    candidate: Option<&akita_params::GroupOpenPhaseParams>,
    guide: Option<&akita_params::GroupOpenPhaseParams>,
) -> bool {
    match (candidate, guide) {
        (None, None) => true,
        (Some(candidate), Some(guide)) => {
            candidate.profile.inner.matrix.ring_dimension()
                == guide.profile.inner.matrix.ring_dimension()
                && candidate.profile.outer.matrix.ring_dimension()
                    == guide.profile.outer.matrix.ring_dimension()
                && candidate.profile.blocks.positions_per_block
                    == guide.profile.blocks.positions_per_block
                && candidate.profile.outer_slice_count == guide.profile.outer_slice_count
                && candidate.profile.inner.digits.log_basis == guide.profile.inner.digits.log_basis
                && candidate.profile.outer.digits.log_basis == guide.profile.outer.digits.log_basis
                && candidate.opening.opening_method == guide.opening.opening_method
                && candidate.opening.fold_challenge_config == guide.opening.fold_challenge_config
                && candidate.opening.log_basis_open == guide.opening.log_basis_open
        }
        _ => false,
    }
}

fn recursive_candidate_matches_guide(
    candidate: &CommittedGroupParams,
    guide: &CommittedGroupParams,
) -> bool {
    candidate.payload_mode == guide.payload_mode
        && candidate.ring_relation_mode == guide.ring_relation_mode
        && candidate.source_encoding == guide.source_encoding
        && candidate.witness_chunk == guide.witness_chunk
        && candidate.role_dims() == guide.role_dims()
        && candidate.opening_method() == guide.opening_method()
        && candidate.fold_challenge_config() == guide.fold_challenge_config()
        && candidate.inner().digits.log_basis == guide.inner().digits.log_basis
        && candidate.outer().digits.log_basis == guide.outer().digits.log_basis
        && candidate.open().digits.log_basis == guide.open().digits.log_basis
        && candidate.blocks().positions_per_block == guide.blocks().positions_per_block
        && candidate.outer_slice_count() == guide.outer_slice_count()
        && PackingChallengeRoute::from(candidate.inner().matrix.security_route())
            == PackingChallengeRoute::from(guide.inner().matrix.security_route())
        && setup_prefix_structure_matches(candidate.setup_prefix(), guide.setup_prefix())
}

fn terminal_candidate_matches_guide(
    candidate: &CommittedGroupParams,
    guide: &TerminalFoldParams,
) -> bool {
    candidate.d_a() == guide.d_a()
        && candidate.blocks().positions_per_block == guide.blocks.positions_per_block
        && candidate.inner().digits.log_basis == guide.inner.digits.log_basis
        && candidate.open().digits.log_basis == guide.fold.log_basis
        && candidate.opening_method() == akita_params::OpeningMethod::EvaluationTrace
        && matches!(
            candidate.inner().matrix.security_route(),
            akita_params::InnerCommitSecurityRoute::Linf(_)
        )
        && candidate.setup_prefix().is_none()
}

impl<'a> CandidateDomain<'a> {
    pub(super) fn prepare(ctx: &SuffixCtx<'a>, state: SuffixState<'_>) -> Result<Self, AkitaError> {
        let policy = ctx.policy;
        let root_level_key = ctx.root_lookup_key.filter(|_| state.level == 0);
        let root_main_constraint = ctx.root_main_constraint.filter(|_| state.level == 0);
        let (guide_fold, guide_terminal) = if let Some(guide) = ctx.adaptation_guide {
            let fold = if state.level == 0 {
                Some(&guide.root.params)
            } else {
                guide
                    .recursive_folds
                    .get(state.level.saturating_sub(1))
                    .map(|step| &step.params)
            };
            let terminal_level = guide.recursive_folds.len() + 1;
            let terminal = (state.level == terminal_level).then_some(&guide.terminal);
            if fold.is_none() && terminal.is_none() {
                return Err(AkitaError::UnsupportedSchedule(format!(
                    "adapted schedule reached level {} outside its frozen depth {terminal_level}",
                    state.level
                )));
            }
            (fold, terminal)
        } else {
            (None, None)
        };
        let incoming_setup_prefix = state.topology.incoming_setup_prefix();
        if let Some(guide) = guide_fold {
            if incoming_setup_prefix.is_some() != guide.setup_prefix().is_some() {
                return Err(AkitaError::UnsupportedSchedule(format!(
                    "adapted schedule cannot reproduce the frozen setup topology at level {}",
                    state.level
                )));
            }
        } else if guide_terminal.is_some() && incoming_setup_prefix.is_some() {
            return Err(AkitaError::UnsupportedSchedule(
                "adapted schedule cannot offload setup directly into its terminal fold".into(),
            ));
        }
        if root_level_key.is_some() && incoming_setup_prefix.is_some() {
            return Err(AkitaError::InvalidSetup(
                "root batch cannot consume an incoming setup prefix".into(),
            ));
        }
        if ctx.level_zero_is_root && state.level == 0 && root_level_key.is_none() {
            return Err(AkitaError::InvalidSetup(
                "root-level suffix state is missing its opening lookup key".into(),
            ));
        }
        let opening_layout = if let Some(root_key) = root_level_key {
            root_key.opening_layout()?
        } else {
            suffix_opening_layout(state.current_witness_len, incoming_setup_prefix)?
        };
        let opening_shape = opening_layout.aggregate_polynomial_group_layout()?;
        let inner_source = if ctx.level_zero_is_root && state.level == 0 {
            crate::schedule_params::root_inner_basis_source(ctx.root_source_contract.ok_or_else(
                || AkitaError::InvalidSetup("root batch is missing its source contract".into()),
            )?)
        } else {
            crate::InnerBasisSource::BalancedDigits {
                log_basis: state.current_lb,
            }
        };
        let (allowed_min_inner_basis, allowed_max_inner_basis) =
            inner_source.search_range(policy)?;
        let (allowed_min_open_basis, allowed_max_open_basis) =
            crate::policy::log_basis_search_range_at_level(policy, state.level);
        let guided_bases = root_main_constraint
            .or(guide_fold)
            .map(|constraint| {
                (
                    constraint.inner().digits.log_basis,
                    constraint.open().digits.log_basis,
                )
            })
            .or_else(|| {
                guide_terminal
                    .map(|terminal| (terminal.inner.digits.log_basis, terminal.fold.log_basis))
            });
        let (min_inner_basis, max_inner_basis, min_open_basis, max_open_basis) =
            if let Some((inner, open)) = guided_bases {
                if !(allowed_min_inner_basis..=allowed_max_inner_basis).contains(&inner)
                    || !(allowed_min_open_basis.max(state.current_lb)..=allowed_max_open_basis)
                        .contains(&open)
                {
                    return Err(AkitaError::UnsupportedSchedule(
                        "adapted schedule bases are outside the current planner policy".into(),
                    ));
                }
                (inner, inner, open, open)
            } else {
                (
                    allowed_min_inner_basis,
                    allowed_max_inner_basis,
                    allowed_min_open_basis,
                    allowed_max_open_basis,
                )
            };
        let mut opening_work = opening_work_domain(
            ctx,
            state,
            root_level_key,
            root_main_constraint,
            guide_fold,
            guide_terminal,
            opening_shape,
        )?;
        let retain_split_frontier = state.topology.incoming_setup_prefix().is_some()
            || state.level < policy.ring_dimension_schedule.num_search_levels;
        let fold_policy = if retain_split_frontier {
            FoldCandidatePolicy::Frontier(SplitBoundPolicy::Enabled)
        } else {
            FoldCandidatePolicy::Best
        };

        // After the adaptive prefix both methods use the same fold search
        // for each topology, including the same selective L2 seeds.
        if policy.claim_ext_degree == 1
            && state.level >= policy.ring_dimension_schedule.num_search_levels
        {
            let traces =
                opening_work.partition_point(|work| !work.opening.is_coefficient_packing());
            for index in (traces..opening_work.len()).rev() {
                let packing = &opening_work[index];
                let d_a = packing.dimensions.d_a();
                // Full-ring packing over the base field has the same source,
                // widths, grinding costs and child state as a matching trace.
                // Trace wins the descriptor tie. Check actual fold admission
                // after guides and forced openings have restricted the domain.
                if packing.opening.challenge_dimension(d_a) == d_a
                    && opening_work[..traces].iter().any(|trace| {
                        trace.purpose.allows_fold()
                            && trace.dimensions == packing.dimensions
                            && trace.opening.challenge_config()
                                == packing.opening.challenge_config()
                    })
                {
                    opening_work.remove(index);
                }
            }
        }

        Ok(Self {
            root_level_key,
            root_main_constraint,
            guide_fold,
            guide_terminal,
            adaptation_guided: ctx.adaptation_guide.is_some(),
            opening_layout,
            inner_source,
            inner_basis_range: min_inner_basis..=max_inner_basis,
            opening_basis_range: min_open_basis.max(state.current_lb)..=max_open_basis,
            opening_work,
            fold_policy,
        })
    }

    pub(super) fn generate_recursive_for_opening_basis(
        &self,
        ctx: &SuffixCtx<'_>,
        state: SuffixState<'_>,
        open_lb: u32,
        setup_prefixes: &mut SetupPrefixSearchCache,
    ) -> Result<GeneratedCandidates, AkitaError> {
        let policy = ctx.policy;
        let incoming_setup_prefix = state.topology.incoming_setup_prefix();
        let mut terminal = Vec::new();
        let mut folds = Vec::new();

        for inner_lb in self.inner_basis_range.clone() {
            for work in &self.opening_work {
                for &payload_mode in state
                    .topology
                    .payload_phase()
                    .candidate_modes(state.level, incoming_setup_prefix.is_some())
                {
                    if self
                        .guide_fold
                        .is_some_and(|guide| payload_mode != guide.payload_mode)
                    {
                        continue;
                    }
                    let guide = self.guide_fold.map(candidate_layout_guide).or_else(|| {
                        self.guide_terminal.map(|guide| CandidateLayoutGuide {
                            split: Some((
                                guide.blocks.position_index_bits(),
                                akita_params::CommitmentSliceCount::ONE,
                            )),
                            inner_route: PackingChallengeRoute::from(
                                guide.inner.matrix.security_route(),
                            ),
                            setup_prefix: None,
                        })
                    });
                    #[cfg(feature = "test-support")]
                    let guide = match ctx.relation_mode_filter {
                        super::RelationModeFilter::ForceFold { level, route, .. }
                            if level == state.level =>
                        {
                            Some(CandidateLayoutGuide {
                                split: None,
                                inner_route: route,
                                setup_prefix: None,
                            })
                        }
                        _ => guide,
                    };
                    let request = RecursiveCandidateRequest {
                        input_chunks: state.input_chunks.map(|chunks| **chunks),
                        policy,
                        payload_mode,
                        opening: work.opening,
                        dimensions: work.dimensions,
                        current_witness_len: state.current_witness_len,
                        source: self.inner_source,
                        log_basis_inner: inner_lb,
                        log_basis_open: open_lb,
                        fold_level: state.level,
                        source_moment: state.source_moment,
                        relation_traversal_order: ctx.relation_traversal_order,
                        guide,
                    };
                    let relation_domain = state
                        .topology
                        .relation_domain(
                            state.level,
                            ctx.policy.witness_chunk_at_level(state.level),
                            work.opening.method(),
                            ctx.diagnostics,
                        )?
                        .filtered(ctx.relation_mode_filter)?;
                    if work.purpose == OpeningPurpose::TerminalAndFold {
                        let views = derive_recursive_candidate_views(
                            request,
                            self.fold_policy,
                            relation_domain,
                        )?;
                        terminal.extend(views.terminal.into_iter().filter_map(|params| {
                            (!self.adaptation_guided
                                || self.guide_terminal.is_some_and(|guide| {
                                    terminal_candidate_matches_guide(&params, guide)
                                }))
                            .then_some(params)
                        }));
                        for (candidate, next_witness_len) in views.folds {
                            if !relation_domain.admits(candidate.ring_relation_mode) {
                                return Err(AkitaError::InvalidSetup(
                                    "combined recursive view emitted a fold outside its relation domain"
                                        .into(),
                                ));
                            }
                            if self.adaptation_guided
                                && !self.guide_fold.is_some_and(|guide| {
                                    recursive_candidate_matches_guide(&candidate, guide)
                                })
                            {
                                continue;
                            }
                            folds.push(RawFoldCandidate {
                                params: candidate,
                                next_witness_len,
                            });
                        }
                        continue;
                    }
                    if work.purpose.allows_terminal() {
                        terminal.extend(
                            derive_terminal_candidates(request)?
                                .into_iter()
                                .filter_map(|params| {
                                    (!self.adaptation_guided
                                        || self.guide_terminal.is_some_and(|guide| {
                                            terminal_candidate_matches_guide(&params, guide)
                                        }))
                                    .then_some(params)
                                }),
                        );
                    }
                    if !work.purpose.allows_fold() {
                        continue;
                    }
                    let fold_work = if let Some(natural_len) = incoming_setup_prefix {
                        RecursiveFoldWork::setup_prefixed(setup_prefixes, natural_len)
                    } else {
                        RecursiveFoldWork::direct(relation_domain)
                    };
                    let level_candidates =
                        derive_fold_candidates(request, fold_work, self.fold_policy)?;
                    for (candidate, next_witness_len) in level_candidates {
                        if self.adaptation_guided
                            && !self.guide_fold.is_some_and(|guide| {
                                recursive_candidate_matches_guide(&candidate, guide)
                            })
                        {
                            continue;
                        }
                        folds.push(RawFoldCandidate {
                            params: candidate,
                            next_witness_len,
                        });
                    }
                }
            }
        }

        Ok(GeneratedCandidates { terminal, folds })
    }

    /// Visit one bounded root work batch at a time.
    ///
    /// Root frontiers are shared across visits, so this changes temporary
    /// ownership only: it preserves every candidate while avoiding one large
    /// vector spanning the full grouped-opening product.
    pub(super) fn visit_root_batches(
        &self,
        ctx: &SuffixCtx<'_>,
        open_lb: u32,
        mut visit: impl FnMut(GeneratedCandidates) -> Result<(), AkitaError>,
    ) -> Result<(), AkitaError> {
        let root_key = self.root_level_key.ok_or_else(|| {
            AkitaError::InvalidSetup("root batch visitor requires a root lookup key".into())
        })?;
        let final_source_contract = ctx.root_source_contract.ok_or_else(|| {
            AkitaError::InvalidSetup("root batch is missing its source contract".into())
        })?;
        for work in &self.opening_work {
            let preparation = if let Some(openings) = &work.precommitted_class_openings {
                let Some(preparation) = PreparedRootProducers::prepare(
                    root_key,
                    ctx.precommitted_source_contracts,
                    ctx.policy,
                    work.dimensions,
                    work.opening,
                    openings,
                    open_lb,
                )?
                else {
                    continue;
                };
                Some(preparation)
            } else {
                None
            };
            for inner_lb in self.inner_basis_range.clone() {
                let main = PreparedRootFinalGroup::prepare(
                    root_key,
                    final_source_contract,
                    ctx.policy,
                    work.dimensions,
                    work.opening,
                    inner_lb,
                    open_lb,
                    self.root_main_constraint.map(candidate_layout_guide),
                )?;
                let mut dimension_candidates = if let Some(preparation) = &preparation {
                    main.candidates(ctx.policy, preparation, true)?
                } else {
                    smallest_witness_root_candidates(
                        root_key,
                        ctx.precommitted_source_contracts,
                        ctx.policy,
                        work.dimensions,
                        open_lb,
                        &main,
                    )?
                };
                if let Some(constraint) = self.root_main_constraint {
                    dimension_candidates.retain(|(params, _)| {
                        root_candidate_matches_constraint(params, constraint)
                    });
                }
                let mut terminal = Vec::new();
                let mut folds = Vec::new();
                for (params, next_witness_len) in dimension_candidates {
                    if (!self.adaptation_guided || self.guide_terminal.is_some())
                        && work.purpose.allows_terminal()
                    {
                        terminal.push(params.clone());
                    }
                    if (!self.adaptation_guided || self.guide_fold.is_some())
                        && work.purpose.allows_fold()
                    {
                        folds.push(RawFoldCandidate {
                            params,
                            next_witness_len,
                        });
                    }
                }
                if !terminal.is_empty() || !folds.is_empty() {
                    visit(GeneratedCandidates { terminal, folds })?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trace_purpose_separates_required_packing_and_terminal_admission() {
        assert_eq!(
            trace_opening_purpose(true, true),
            Some(OpeningPurpose::TerminalOnly)
        );
        assert_eq!(trace_opening_purpose(true, false), None);
        assert_eq!(
            trace_opening_purpose(false, true),
            Some(OpeningPurpose::TerminalAndFold)
        );
        assert_eq!(
            trace_opening_purpose(false, false),
            Some(OpeningPurpose::FoldOnly)
        );
    }

    #[test]
    fn guided_reduced_packing_uses_a_production_seed_and_checks_the_l2_occurrence() {
        use crate::schedule_params::{
            PlannerOpeningCandidate, RelationSearchDomain, RelationTraversalOrder,
        };
        use akita_config::{policy_of, proof_optimized::fp128::OneHot, RecursiveCommitmentConfig};
        use akita_params::{InnerCommitSecurityRoute, RingRelationMode};

        let policy = policy_of::<RecursiveCommitmentConfig<OneHot>>(
            akita_params::ChunkedWitnessCfg::default_non_chunked(),
        );
        let dimensions = CommitmentRingDims {
            inner: 128,
            outer: 64,
            opening: 64,
        };
        let opening =
            PlannerOpeningCandidate::coefficient_packing(policy.claim_ext_degree, dimensions, 64)
                .unwrap()
                .unwrap();
        let moment = crate::response_model::SourceMomentEstimate::new(1_000_000).unwrap();
        let request = RecursiveCandidateRequest {
            input_chunks: None,
            policy: &policy,
            payload_mode: akita_params::CommitmentPayloadMode::Compressed,
            opening,
            dimensions,
            current_witness_len: 948_672,
            source: crate::InnerBasisSource::BalancedDigits { log_basis: 4 },
            log_basis_inner: 4,
            log_basis_open: 4,
            fold_level: 3,
            source_moment: Some(moment),
            relation_traversal_order: RelationTraversalOrder::Canonical,
            guide: Some(CandidateLayoutGuide {
                split: None,
                inner_route: PackingChallengeRoute::L2,
                setup_prefix: None,
            }),
        };
        for retention in [
            FoldCandidatePolicy::Best,
            FoldCandidatePolicy::Frontier(SplitBoundPolicy::Enabled),
        ] {
            let candidates = derive_fold_candidates(
                request,
                RecursiveFoldWork::direct(RelationSearchDomain::ReducedOnly),
                retention,
            )
            .unwrap();
            let (params, table_key, response_l2_sq_cap) = candidates
                .into_iter()
                .find_map(|(params, _)| match params.inner().matrix.security_route() {
                    InnerCommitSecurityRoute::L2 {
                        table_key,
                        response_l2_sq_cap,
                        ..
                    } => Some((params, table_key, response_l2_sq_cap)),
                    InnerCommitSecurityRoute::Linf(_) => None,
                })
                .expect("guided L2 packing fold");
            assert_eq!(
                params.ring_relation_mode,
                RingRelationMode::ReducedEvaluation
            );
            assert_eq!(guided_opening(&policy, 3, &params).unwrap(), opening);
            assert_eq!(table_key.ring_dimension, 128);
            assert_eq!(Some(response_l2_sq_cap), moment.response_l2_sq_cap(75));
            assert!(guided_opening(&policy, 2, &params).is_err());
            for edit in [
                "family",
                "groups",
                "polynomials",
                "chunks",
                "prefix",
                "basis",
            ] {
                let mut invalid = params.clone();
                match edit {
                    "family" => {
                        invalid.own_group_mut().opening.fold_challenge_config =
                            opening.challenge_config()
                    }
                    "groups" => invalid
                        .insert_precommitted_group(*params.own_group())
                        .unwrap(),
                    "polynomials" => {
                        invalid.own_group_mut().profile.group =
                            PolynomialGroupLayout::new(params.group().num_vars(), 2)
                    }
                    "chunks" => invalid.witness_chunk.num_chunks = 2,
                    "prefix" => invalid
                        .set_setup_prefix(Some(akita_params::scheduled_setup_prefix(
                            64,
                            *params.own_group(),
                        )))
                        .unwrap(),
                    "basis" => invalid.own_group_mut().opening.log_basis_open = 2,
                    _ => unreachable!(),
                }
                assert!(guided_opening(&policy, 3, &invalid).is_err(), "{edit}");
            }
        }
    }

    #[test]
    fn opening_domain_requires_packing_prefix_then_keeps_both_methods_after_cutover() {
        use super::super::{
            attach_source_moments, derive_selected_suffix_schedule,
            price_level_candidate_with_children, CandidateChildren, LevelCandidateEdge,
            PlannedFoldCandidate, ProjectedFrontier, QuerySearch, RingRelationPhase, ScheduleMemo,
            SuffixTopology,
        };
        use akita_config::{policy_of, proof_optimized::fp128::OneHot, CommitmentConfig};

        let policy = policy_of::<OneHot>(akita_params::ChunkedWitnessCfg::default_non_chunked());
        let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(14));
        let ctx = SuffixCtx {
            policy: &policy,
            challenge_order: policy.transcript_grinding_order().unwrap(),
            diagnostics: None,
            ring_challenge_config: &OneHot::ring_challenge_config,
            key: key.final_group,
            setup_field_budget: None,
            root_lookup_key: Some(&key),
            root_main_constraint: None,
            adaptation_guide: None,
            root_source_contract: Some(OneHot::committed_source_contract().unwrap()),
            precommitted_source_contracts: &[],
            level_zero_is_root: true,
            relation_traversal_order: super::super::RelationTraversalOrder::Canonical,
            relation_mode_filter: super::super::RelationModeFilter::All,
        };
        let state_at = |level, relation_phase| SuffixState {
            input_chunks: None,
            level,
            current_witness_len: 16_384,
            current_lb: 3,
            source_moment: None,
            dimension_ceiling: CommitmentRingDims::uniform(64),
            topology: SuffixTopology::Direct {
                payload_phase: akita_params::CommitmentPayloadPhase::CompressedPrefix,
                relation_phase,
            },
        };
        for level in [0, 1, 2, 3] {
            for relation_phase in [
                RingRelationPhase::QuotientPrefix,
                RingRelationPhase::ReducedEvaluationSuffix,
            ] {
                let state = state_at(level, relation_phase);
                let work = opening_work_domain(
                    &ctx,
                    state,
                    (level == 0).then_some(&key),
                    None,
                    None,
                    None,
                    key.final_group,
                )
                .unwrap();
                assert_eq!(
                    work.iter()
                        .any(|work| !work.opening.is_coefficient_packing()
                            && work.purpose != OpeningPurpose::TerminalOnly),
                    level >= 2
                );
                assert!(
                    work.iter().any(|work| work.opening.is_coefficient_packing()
                        && work.purpose == OpeningPurpose::FoldOnly),
                    "single-chunk fold {level} in {relation_phase:?}",
                );
            }
        }

        let state = SuffixState {
            current_witness_len: 948_672,
            current_lb: 4,
            source_moment: crate::response_model::SourceMomentEstimate::new(1_000_000),
            ..state_at(3, RingRelationPhase::QuotientPrefix)
        };
        let trace = CandidateDomain::prepare(&ctx, state).unwrap();
        assert!(!trace
            .opening_work
            .iter()
            .any(|w| w.opening.is_coefficient_packing()));

        // Changing only the trace challenge keeps the original packing work available.
        let different_trace = SuffixCtx {
            ring_challenge_config: &|_| Ok(akita_challenges::D64_SELECTIVE_L2_CHALLENGE_CONFIG),
            ..ctx
        };
        let mut packing = CandidateDomain::prepare(&different_trace, state).unwrap();
        packing
            .opening_work
            .retain(|w| w.opening.is_coefficient_packing());
        assert_eq!(
            packing.opening_work.len(),
            1,
            "different challenges must keep packing"
        );

        let folds = |domain: &CandidateDomain<'_>| {
            let generated = domain
                .generate_recursive_for_opening_basis(
                    &ctx,
                    state,
                    state.current_lb,
                    &mut SetupPrefixSearchCache::default(),
                )
                .unwrap();
            let count = generated.folds.len();
            let folds = attach_source_moments(&ctx, state, false, generated.folds).unwrap();
            assert_eq!(folds.len(), count);
            folds
        };
        let mut trace_folds = folds(&trace);
        let packing_folds = folds(&packing);
        assert!(!trace_folds.is_empty());
        assert_eq!(trace_folds.len(), packing_folds.len());

        let mut memo = ScheduleMemo::new();
        let mut price = |fold: PlannedFoldCandidate| {
            assert!(fold.chunk_shape.is_none());
            let params = fold.params;
            let child = SuffixState {
                input_chunks: None,
                level: state.level + 1,
                current_witness_len: fold.next_witness_len,
                current_lb: state.current_lb,
                source_moment: fold.next_source_moment,
                dimension_ceiling: params.role_dims(),
                topology: state
                    .topology
                    .direct_successor(params.payload_mode, params.ring_relation_mode),
            };
            let suffix = derive_selected_suffix_schedule(
                &ctx,
                &mut memo,
                child,
                child.level,
                QuerySearch::Unconstrained,
            )
            .unwrap();
            let layout = params
                .opening_layout_for_final_group(params.group())
                .unwrap();
            let natural_len = akita_params::active_setup_field_len(&params, &layout).unwrap();
            let mut frontier = ProjectedFrontier::new(state.topology);
            price_level_candidate_with_children(
                &ctx,
                state,
                &layout,
                LevelCandidateEdge {
                    params,
                    fold_cost: fold.fold_cost,
                    natural_setup_field_len: natural_len,
                    offloaded_setup_field_len: natural_len,
                },
                CandidateChildren {
                    direct: Some(&suffix),
                    offloaded: None,
                },
                &mut frontier,
            )
            .unwrap();
            assert_eq!(frontier.candidate_count(), 1);
            let (parent, choices) = frontier.by_parent_cost.pop_first().unwrap();
            let winner = choices.into_payload_candidates().pop().unwrap();
            (
                (child.memo_key(&policy), parent, winner.metrics()),
                winner.descriptor_bytes(None).unwrap(),
            )
        };
        for packing in packing_folds {
            assert_eq!(
                packing.params.opening_method(),
                akita_params::OpeningMethod::SubringCoefficientPacking {
                    challenge_subring_dimension: packing.params.role_dims().d_a(),
                }
            );
            // Match by all other parameters, independently of generation order.
            let mut twin = packing.params.clone();
            twin.own_group_mut().opening.opening_method =
                akita_params::OpeningMethod::EvaluationTrace;
            let index = trace_folds
                .iter()
                .position(|fold| fold.params == twin)
                .expect("matching trace fold");
            let trace = trace_folds.swap_remove(index);
            assert_eq!(trace.fold_cost, packing.fold_cost);
            assert_eq!(
                trace.opening_reduction_bytes,
                packing.opening_reduction_bytes
            );
            let (trace_price, trace_descriptor) = price(trace);
            let (packing_price, packing_descriptor) = price(packing);
            assert_eq!(trace_price, packing_price);
            assert!(trace_descriptor < packing_descriptor);
        }
    }
}
