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
    schedule_params::ProjectedL2Offer,
    PlannerPolicy,
};

use super::{
    derive_fold_candidates, derive_recursive_candidate_views, derive_terminal_candidates,
    dimension_candidates, placed_dimension_candidates,
    precommit_openings::packing_precommit_opening_products, suffix_opening_layout,
    CandidateInnerRoute, CandidateLayoutGuide, FoldCandidate, FoldCandidatePolicy,
    ProjectedFormsCache, RecursiveCandidateRequest, RecursiveFoldWork, SetupPrefixLayoutGuide,
    SetupPrefixSearchCache, SplitBoundPolicy, SuffixCtx, SuffixState,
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
    /// Extension seam: projected L2 norm check (#538). Whether only the
    /// level's projected-L2 forms may take `dimensions`
    /// ([`level_dimension_domain`]).
    projected_only: bool,
}

pub(super) struct GeneratedCandidates {
    pub(super) terminal: Vec<CommittedGroupParams>,
    pub(super) folds: Vec<FoldCandidate>,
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
    opening_basis_range: std::ops::RangeInclusive<u32>,
    /// Extension seam: projected L2 norm check (#538). The opening radices
    /// the level's projected-L2 forms take
    /// ([`akita_params::ProjectedL2Placement::opening_basis_range`]) at a
    /// level the offer names; an offer that chains projected-L2 levels does
    /// not hold them to the witness basis the level reads.
    projected_opening_basis_range: Option<std::ops::RangeInclusive<u32>>,
    opening_work: Vec<OpeningWork>,
    fold_policy: FoldCandidatePolicy,
    pub(super) require_child_fold: bool,
}

pub(crate) const fn state_allows_terminal_seed(
    is_root_level: bool,
    has_incoming_setup_prefix: bool,
) -> bool {
    !is_root_level && !has_incoming_setup_prefix
}

/// Extension seam: projected L2 norm check (#538). The dimensions of
/// `state`'s level, each with whether only the level's projected-L2 forms may
/// take it. A placement's rings widen B and D only where a projected-L2 level
/// needs them: at a level the offer names, for that level's projected-L2
/// forms alone, and after a projected-L2 level that took a B or D ring
/// outside the policy's domain, which bounds every later level's ring
/// (`SuffixState::dimension_ceiling`), for the dimensions that keep that
/// ring. Every other dimension is the policy's ([`dimension_candidates`]), in
/// the policy's order. A replayed level takes the replay's rings alone.
fn level_dimension_domain(
    ctx: &SuffixCtx<'_>,
    state: SuffixState<'_>,
) -> Result<Vec<(CommitmentRingDims, bool)>, AkitaError> {
    let policy = ctx.policy;
    let ceiling = state.dimension_ceiling;
    if let Some(dims) = ctx
        .projected_l2_replay
        .and_then(|replay| replay.dimensions_at(state.level, ceiling))
    {
        return Ok(vec![(dims, false)]);
    }
    let mut ordinary = dimension_candidates(policy, state.level, ceiling)?;
    let Some(placement) = policy.projected_l2 else {
        return Ok(ordinary.into_iter().map(|dims| (dims, false)).collect());
    };
    let schedule = policy.ring_dimension_schedule;
    let forced = |ring: usize, policy_domain: &[usize]| {
        (state.projected.is_some()
            && placement.outer_opening_ring_dims.contains(&ring)
            && !policy_domain.contains(&ring))
        .then_some(ring)
    };
    let forced_b = forced(ceiling.d_b(), schedule.potential_b_dimensions);
    let forced_d = forced(ceiling.d_d(), schedule.potential_d_dimensions);
    if forced_b.is_some() || forced_d.is_some() {
        for dims in placed_dimension_candidates(
            policy,
            forced_b.as_slice(),
            forced_d.as_slice(),
            state.level,
            ceiling,
        ) {
            if (Some(dims.d_b()) == forced_b || Some(dims.d_d()) == forced_d)
                && !ordinary.contains(&dims)
            {
                ordinary.push(dims);
            }
        }
    }
    let projected_only = if ctx
        .projected_l2_offer
        .is_some_and(|offer| offer.offers_at(state.level))
    {
        placed_dimension_candidates(
            policy,
            placement.outer_opening_ring_dims,
            placement.outer_opening_ring_dims,
            state.level,
            ceiling,
        )
        .into_iter()
        .filter(|dims| !ordinary.contains(dims))
        .collect()
    } else {
        Vec::new()
    };
    Ok(ordinary
        .into_iter()
        .map(|dims| (dims, false))
        .chain(projected_only.into_iter().map(|dims| (dims, true)))
        .collect())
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
        vec![(constraint.role_dims(), false)]
    } else if let Some(terminal) = guide_terminal {
        vec![(CommitmentRingDims::uniform(terminal.d_a()), false)]
    } else {
        level_dimension_domain(ctx, state)?
    };
    for (dimensions, projected_only) in dimension_domain {
        if root_level_key.is_some_and(|root_key| {
            !crate::schedule_params::precommitted_groups_support_opening_dimension(
                root_key.precommitteds.iter(),
                dimensions.d_d(),
            )
        }) {
            continue;
        }
        let constrained_opening = fold_constraint
            .map(|constraint| guided_opening(policy, constraint))
            .transpose()?
            .or_else(|| {
                guide_terminal.and_then(|terminal| {
                    (ctx.ring_challenge_config)(terminal.d_a())
                        .ok()
                        .map(crate::schedule_params::PlannerOpeningCandidate::evaluation_trace)
                })
            });
        let packing_domain = if state.topology.relation_phase()
            == super::RingRelationPhase::ReducedEvaluationSuffix
        {
            Vec::new()
        } else if let Some(opening) = constrained_opening {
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
                            projected_only,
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
                            projected_only,
                        });
                    }
                }
                Some(None) => packing_work.push(OpeningWork {
                    dimensions,
                    opening,
                    precommitted_class_openings: None,
                    purpose: OpeningPurpose::FoldOnly,
                    projected_only,
                }),
                None => packing_work.push(OpeningWork {
                    dimensions,
                    opening,
                    precommitted_class_openings: Some(Vec::new()),
                    purpose: OpeningPurpose::FoldOnly,
                    projected_only,
                }),
            }
        }
    }

    trace_work.extend(packing_work);
    Ok(trace_work)
}

fn guided_opening(
    policy: &PlannerPolicy,
    constraint: &CommittedGroupParams,
) -> Result<crate::schedule_params::PlannerOpeningCandidate, AkitaError> {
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
    if opening.challenge_config() != constraint.fold_challenge_config() {
        return Err(AkitaError::InvalidSetup(
            "adapted opening challenge does not match its main-row guide".into(),
        ));
    }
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
        && candidate.open_matrix.security_key() == constraint.open_matrix.security_key()
}

/// Rebuild derived root candidates around the small-modulus A matrix of
/// `constraint`.
///
/// The search derives every A matrix over the field, so it never derives a
/// matrix taken modulo a small prime, and a constraint that carries one would
/// match no candidate. Only the prime and the rank are read from the
/// constraint, and only after its A matrix passes its own audit, which holds
/// the admitted rank cells. A candidate is kept when the A table key and the A
/// width the search derived for it are the constraint's. Its outer depth is
/// the depth of the prime at the candidate's outer basis, its B matrix is
/// derived again for the new rank and depth, and its output length is computed
/// again, which includes the integer quotient rows and their no-wrap check.
/// The caller still compares every rebuilt candidate with the constraint.
fn small_modulus_root_candidates(
    policy: &PlannerPolicy,
    opening_layout: &OpeningClaimsLayout,
    constraint: &CommittedGroupParams,
    candidates: Vec<(CommittedGroupParams, usize)>,
) -> Result<Vec<(CommittedGroupParams, usize)>, AkitaError> {
    let required = constraint.inner().matrix;
    let Some(prime) = required.commit_modulus().small_prime() else {
        return Ok(candidates);
    };
    if required.validate().is_err() {
        return Ok(Vec::new());
    }
    let mut rebuilt = Vec::with_capacity(candidates.len());
    for (mut params, _) in candidates {
        let mut own = *params.own_group();
        let derived = own.profile.inner.matrix;
        if !matches!(
            derived.security_route(),
            akita_params::InnerCommitSecurityRoute::Linf(_)
        ) || derived.sis_table_key() != required.sis_table_key()
            || derived.input_width() != required.input_width()
        {
            continue;
        }
        let log_basis_outer = own.profile.outer.digits.log_basis;
        let num_digits_outer = akita_params::small_modulus_outer_depth(prime, log_basis_outer);
        // A depth of zero, which means no depth exists, is refused here.
        let Ok(slices) = akita_params::CommitmentSliceGeometry::try_new(
            own.profile.outer_slice_count,
            own.profile.blocks.live_blocks,
            own.profile.group.num_polynomials(),
            required.output_rank(),
            num_digits_outer,
            required.ring_dimension(),
            own.profile.outer.matrix.ring_dimension(),
        ) else {
            continue;
        };
        let Ok(outer_matrix) = own
            .profile
            .outer
            .matrix
            .try_with_min_rank(slices.physical_input_width())
        else {
            continue;
        };
        if params.payload_mode.is_compressed()
            && akita_params::CompressionChainPlan::try_for_image(
                outer_matrix.sis_modulus_profile(),
                own.profile
                    .outer_slice_count
                    .logical_output_rows(outer_matrix.output_rank())?,
                outer_matrix.ring_dimension(),
            )?
            .is_none()
        {
            continue;
        }
        own.profile.inner.matrix = required;
        own.profile.outer.digits =
            akita_params::GadgetDigits::new(log_basis_outer, num_digits_outer);
        own.profile.outer.matrix = outer_matrix;
        *params.own_group_mut() = own;
        let Some(output_witness_len) = crate::planner::root_batch_next_w_len(
            policy.decomposition.field_bits(),
            policy.claim_ext_degree,
            &params,
            opening_layout,
        )?
        else {
            continue;
        };
        rebuilt.push((params, output_witness_len));
    }
    Ok(rebuilt)
}

fn inner_route_kind_matches(
    candidate: akita_params::InnerCommitSecurityRoute,
    guide: akita_params::InnerCommitSecurityRoute,
) -> bool {
    CandidateInnerRoute::of(candidate) == CandidateInnerRoute::of(guide)
}

fn candidate_layout_guide(guide: &CommittedGroupParams) -> CandidateLayoutGuide {
    CandidateLayoutGuide {
        position_index_bits: guide.blocks().position_index_bits(),
        outer_slice_count: guide.outer_slice_count(),
        inner_route: CandidateInnerRoute::of(guide.inner().matrix.security_route()),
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
        && inner_route_kind_matches(
            candidate.inner().matrix.security_route(),
            guide.inner().matrix.security_route(),
        )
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
        } else if let Some(source) = state.projected_source() {
            crate::InnerBasisSource::ProjectedCells {
                log_basis: state.current_lb,
                coeff_abs: source.abs,
                honest_energy: source.honest_energy,
            }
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
        let opening_work = opening_work_domain(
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
        let require_child_fold =
            root_level_key.is_some_and(|root_key| !root_key.precommitteds.is_empty());
        // Extension seam: projected L2 norm check (#538). A digit-range
        // witness keeps the opening radix from falling below its own. Under
        // an offer that chains projected-L2 levels, the level reading a
        // projected-L2 witness (cells bounded by its energy, not balanced
        // digits of `current_lb`) takes the terminal at any radix of the
        // policy's range, so the terminal still follows a level opened above
        // that range.
        let open_floor = if state.projected_source().is_some()
            && ctx.projected_l2_offer.is_some_and(ProjectedL2Offer::chains)
        {
            min_open_basis
        } else {
            min_open_basis.max(state.current_lb)
        };
        let projected_opening_basis_range = match (policy.projected_l2, ctx.projected_l2_offer) {
            (Some(placement), Some(offer))
                if guided_bases.is_none() && offer.offers_at(state.level) =>
            {
                let (min, max) = placement.opening_basis_range;
                let min = if offer.chains() {
                    min
                } else {
                    min.max(state.current_lb)
                };
                Some(min..=max)
            }
            _ => None,
        };

        Ok(Self {
            root_level_key,
            root_main_constraint,
            guide_fold,
            guide_terminal,
            adaptation_guided: ctx.adaptation_guide.is_some(),
            opening_layout,
            inner_source,
            inner_basis_range: min_inner_basis..=max_inner_basis,
            opening_basis_range: open_floor..=max_open_basis,
            projected_opening_basis_range,
            opening_work,
            fold_policy,
            require_child_fold,
        })
    }

    /// The opening radices the level searches, ascending, each with whether
    /// its L∞ forms and terminals take it; the others are offered only to
    /// projected-L2 forms.
    pub(super) fn opening_bases(&self) -> Vec<(u32, bool)> {
        let mut bases: Vec<u32> = self
            .opening_basis_range
            .clone()
            .chain(
                self.projected_opening_basis_range
                    .clone()
                    .into_iter()
                    .flatten(),
            )
            .collect();
        bases.sort_unstable();
        bases.dedup();
        bases
            .into_iter()
            .map(|basis| (basis, self.opening_basis_range.contains(&basis)))
            .collect()
    }

    pub(super) fn generate_recursive_for_opening_basis(
        &self,
        ctx: &SuffixCtx<'_>,
        state: SuffixState<'_>,
        open_lb: u32,
        linf_opening: bool,
        setup_prefixes: &mut SetupPrefixSearchCache,
        projected_forms: &mut ProjectedFormsCache,
    ) -> Result<GeneratedCandidates, AkitaError> {
        let policy = ctx.policy;
        let incoming_setup_prefix = state.topology.incoming_setup_prefix();
        let raw_at_placement = ctx.projected_l2_route.requires_raw_payload_at_placement()
            && ctx.projected_l2_route.required_level(policy) == Some(state.level);
        let mut terminal = Vec::new();
        let mut folds = Vec::new();

        for inner_lb in self.inner_basis_range.clone() {
            for work in &self.opening_work {
                let projected_only = work.projected_only || !linf_opening;
                for &payload_mode in state
                    .topology
                    .payload_phase()
                    .candidate_modes(state.level, incoming_setup_prefix.is_some())
                {
                    if (raw_at_placement && payload_mode.is_compressed())
                        || self
                            .guide_fold
                            .is_some_and(|guide| payload_mode != guide.payload_mode)
                    {
                        continue;
                    }
                    let guide = self.guide_fold.map(candidate_layout_guide).or_else(|| {
                        self.guide_terminal.map(|guide| CandidateLayoutGuide {
                            position_index_bits: guide.blocks.position_index_bits(),
                            outer_slice_count: akita_params::CommitmentSliceCount::ONE,
                            inner_route: CandidateInnerRoute::of(
                                guide.inner.matrix.security_route(),
                            ),
                            setup_prefix: None,
                        })
                    });
                    let request = RecursiveCandidateRequest {
                        input_chunks: state.input_chunks,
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
                        projected_ancestor: state.projected,
                        projected_l2_offer: ctx.projected_l2_offer,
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
                    let guided_out = |candidate: &FoldCandidate| {
                        self.adaptation_guided
                            && !self.guide_fold.is_some_and(|guide| {
                                recursive_candidate_matches_guide(&candidate.params, guide)
                            })
                    };
                    if !projected_only {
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
                            // After a fold that hands its witness to the
                            // terminal alone, no fold follows
                            // (`SuffixState::terminal_only`).
                            let views_folds = if state.terminal_only {
                                Vec::new()
                            } else {
                                views.folds
                            };
                            for candidate in views_folds {
                                if !relation_domain.admits(candidate.params.ring_relation_mode) {
                                    return Err(AkitaError::InvalidSetup(
                                        "combined recursive view emitted a fold outside its relation domain"
                                            .into(),
                                    ));
                                }
                                if !guided_out(&candidate) {
                                    folds.push(candidate);
                                }
                            }
                        } else {
                            if work.purpose.allows_terminal() {
                                terminal.extend(
                                    derive_terminal_candidates(request)?.into_iter().filter_map(
                                        |params| {
                                            (!self.adaptation_guided
                                                || self.guide_terminal.is_some_and(|guide| {
                                                    terminal_candidate_matches_guide(&params, guide)
                                                }))
                                            .then_some(params)
                                        },
                                    ),
                                );
                            }
                            if work.purpose.allows_fold() && !state.terminal_only {
                                let fold_work = RecursiveFoldWork::of_level(
                                    incoming_setup_prefix,
                                    setup_prefixes,
                                    relation_domain,
                                );
                                for candidate in
                                    derive_fold_candidates(request, fold_work, self.fold_policy)?
                                {
                                    if !guided_out(&candidate) {
                                        folds.push(candidate);
                                    }
                                }
                            }
                        }
                    }
                    if work.purpose.allows_fold() && !state.terminal_only {
                        let fold_work = RecursiveFoldWork::of_level(
                            incoming_setup_prefix,
                            setup_prefixes,
                            relation_domain,
                        );
                        for candidate in projected_forms.forms(&request, &fold_work)? {
                            if !guided_out(&candidate) {
                                folds.push(candidate);
                            }
                        }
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
        linf_opening: bool,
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
                    dimension_candidates = small_modulus_root_candidates(
                        ctx.policy,
                        &root_key.opening_layout()?,
                        constraint,
                        dimension_candidates,
                    )?;
                    dimension_candidates.retain(|(params, _)| {
                        root_candidate_matches_constraint(params, constraint)
                    });
                }
                let mut terminal = Vec::new();
                let mut folds = Vec::new();
                // Extension seam: projected L2 norm check (#538). Each L∞
                // root seeds the projected-L2 forms of its split.
                let projected_root = self
                    .projected_opening_basis_range
                    .as_ref()
                    .is_some_and(|range| range.contains(&open_lb))
                    && self.root_main_constraint.is_none()
                    && !self.adaptation_guided
                    && work.purpose.allows_fold();
                if let (true, Some(offer)) = (projected_root, ctx.projected_l2_offer) {
                    let opening_batch = root_key.opening_layout()?;
                    for (seed, _) in &dimension_candidates {
                        for (params, checked_level) in crate::schedule_params::projected_root_forms(
                            ctx.policy,
                            offer,
                            work.opening,
                            seed,
                            final_source_contract,
                        )? {
                            let Some(next_witness_len) = crate::planner::root_batch_next_w_len(
                                ctx.policy.decomposition.field_bits(),
                                ctx.policy.claim_ext_degree,
                                &params,
                                &opening_batch,
                            )?
                            else {
                                continue;
                            };
                            folds.push(FoldCandidate {
                                params,
                                next_witness_len,
                                checked_level: Some(checked_level),
                                terminal_successor: false,
                            });
                        }
                    }
                }
                if !linf_opening || work.projected_only {
                    dimension_candidates.clear();
                }
                for (params, next_witness_len) in dimension_candidates {
                    if (!self.adaptation_guided || self.guide_terminal.is_some())
                        && work.purpose.allows_terminal()
                    {
                        terminal.push(params.clone());
                    }
                    if (!self.adaptation_guided || self.guide_fold.is_some())
                        && work.purpose.allows_fold()
                    {
                        folds.push(FoldCandidate::unchecked(params, next_witness_len));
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
    fn opening_domain_requires_packing_prefix_then_keeps_both_methods_until_cutover() {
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
            root_setup_mode: None,
            root_source_contract: Some(OneHot::committed_source_contract().unwrap()),
            precommitted_source_contracts: &[],
            level_zero_is_root: true,
            relation_traversal_order: super::super::RelationTraversalOrder::Canonical,
            relation_mode_filter: super::super::RelationModeFilter::All,
            projected_l2_route: crate::schedule_params::ProjectedL2Route::Offered,
            projected_l2_offer: policy.projected_l2.map(|placement| {
                crate::schedule_params::ProjectedL2Offer::placed(placement.levels)
            }),
            projected_l2_replay: None,
        };
        for level in [0, 1, 2, 3] {
            for relation_phase in [
                super::super::RingRelationPhase::QuotientPrefix,
                super::super::RingRelationPhase::ReducedEvaluationSuffix,
            ] {
                let state = SuffixState {
                    terminal_only: false,
                    input_chunks: None,
                    level,
                    current_witness_len: 16_384,
                    current_lb: 3,
                    projected: None,
                    source_moment: None,
                    dimension_ceiling: CommitmentRingDims::uniform(64),
                    topology: super::super::SuffixTopology::Direct {
                        payload_phase: akita_params::CommitmentPayloadPhase::CompressedPrefix,
                        relation_phase,
                    },
                };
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
                assert_eq!(
                    work.iter()
                        .any(|work| work.opening.is_coefficient_packing()),
                    relation_phase == super::super::RingRelationPhase::QuotientPrefix,
                    "single-chunk fold {level} in {relation_phase:?}",
                );
            }
        }
    }

    /// After a projected-L2 level that took a D ring outside the policy's
    /// domain, the next level's L∞ dimensions keep that ring for D alone and
    /// fit both role ceilings the level set; only its projected-L2 forms take
    /// the placement's rings above them.
    #[test]
    fn a_ring_kept_after_a_projected_level_stays_within_each_role_ceiling() {
        use super::super::{
            ProjectedAncestor, RelationModeFilter, RelationTraversalOrder, RingRelationPhase,
            SuffixTopology,
        };
        use crate::schedule_params::{ProjectedL2Offer, ProjectedL2Route};
        use akita_config::{policy_of, proof_optimized::fp128::Dense, CommitmentConfig};
        use akita_params::{
            ChunkedWitnessCfg, CommitmentPayloadPhase, ProjectedL2Levels, ProjectedL2Placement,
        };

        if !crate::projected_l2_build() {
            return;
        }
        let mut policy = policy_of::<Dense>(ChunkedWitnessCfg::default_non_chunked());
        let placement = ProjectedL2Placement {
            levels: ProjectedL2Levels::Every,
            outer_opening_ring_dims: &[64, 128, 256],
            opening_basis_range: (3, 6),
        };
        placement
            .validate(policy.sis_modulus_profile, policy.sis_table_digest)
            .unwrap();
        policy.projected_l2 = Some(placement);
        let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(20));
        let ctx = SuffixCtx {
            policy: &policy,
            challenge_order: policy.transcript_grinding_order().unwrap(),
            diagnostics: None,
            ring_challenge_config: &Dense::ring_challenge_config,
            key: key.final_group,
            setup_field_budget: None,
            root_lookup_key: Some(&key),
            root_main_constraint: None,
            adaptation_guide: None,
            root_setup_mode: None,
            root_source_contract: Some(Dense::committed_source_contract().unwrap()),
            precommitted_source_contracts: &[],
            level_zero_is_root: true,
            relation_traversal_order: RelationTraversalOrder::Canonical,
            relation_mode_filter: RelationModeFilter::All,
            projected_l2_route: ProjectedL2Route::Offered,
            projected_l2_offer: Some(ProjectedL2Offer::placed(placement.levels)),
            projected_l2_replay: None,
        };
        let ceiling = CommitmentRingDims {
            inner: 512,
            outer: 128,
            opening: 256,
        };
        let state = SuffixState {
            terminal_only: false,
            input_chunks: None,
            level: 1,
            current_witness_len: 1 << 20,
            current_lb: 3,
            projected: Some(ProjectedAncestor {
                source: None,
                horizon: 8,
            }),
            source_moment: None,
            dimension_ceiling: ceiling,
            topology: SuffixTopology::Direct {
                payload_phase: CommitmentPayloadPhase::CompressedPrefix,
                relation_phase: RingRelationPhase::QuotientPrefix,
            },
        };
        let domain = level_dimension_domain(&ctx, state).unwrap();
        let linf: Vec<_> = domain
            .iter()
            .filter(|(_, projected_only)| !projected_only)
            .map(|(dims, _)| *dims)
            .collect();
        assert!(linf.iter().any(|dims| dims.d_d() == 256));
        assert!(
            linf.iter()
                .all(|dims| dims.d_b() <= ceiling.d_b() && dims.d_d() <= ceiling.d_d()),
            "{linf:?}"
        );
        assert!(domain
            .iter()
            .any(|(dims, projected_only)| *projected_only && dims.d_b() > ceiling.d_b()));
    }

    /// Under an every-level placement, at fold 5 of the dense fp128 plan at
    /// `2^26`, which reads 63,488 cells of a projected-L2 witness, some
    /// projected-L2 forms leave the witness no shorter. A state after such a
    /// form offers exactly the terminal forms of the ordinary state and no
    /// fold; the suffix search marks the child state of each such form so,
    /// and plans only terminals there.
    #[test]
    fn a_state_after_a_lengthening_fold_offers_only_the_terminal() {
        use super::super::{
            derive_selected_suffix_schedule, ProjectedAncestor, ProjectedSource, QuerySearch,
            ScheduleMemo,
        };
        use crate::schedule_params::{ProjectedL2Offer, ProjectedL2Route};
        use akita_config::{policy_of, proof_optimized::fp128::Dense, CommitmentConfig};
        use akita_params::{ProjectedL2Levels, ProjectedL2Placement};

        if !crate::projected_l2_build() {
            return;
        }
        const LEN: usize = 63_488;
        let placement = ProjectedL2Placement {
            levels: ProjectedL2Levels::Every,
            outer_opening_ring_dims: &[64],
            opening_basis_range: (4, 4),
        };
        let mut policy = policy_of::<Dense>(akita_params::ChunkedWitnessCfg::default_non_chunked());
        placement
            .validate(policy.sis_modulus_profile, policy.sis_table_digest)
            .unwrap();
        policy.projected_l2 = Some(placement);
        let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(26));
        let ctx = SuffixCtx {
            policy: &policy,
            challenge_order: policy.transcript_grinding_order().unwrap(),
            diagnostics: None,
            ring_challenge_config: &Dense::ring_challenge_config,
            key: key.final_group,
            setup_field_budget: None,
            root_lookup_key: None,
            root_main_constraint: None,
            adaptation_guide: None,
            root_setup_mode: None,
            root_source_contract: None,
            precommitted_source_contracts: &[],
            level_zero_is_root: true,
            relation_traversal_order: super::super::RelationTraversalOrder::Canonical,
            relation_mode_filter: super::super::RelationModeFilter::All,
            projected_l2_route: ProjectedL2Route::Offered,
            projected_l2_offer: Some(ProjectedL2Offer::placed(placement.levels)),
            projected_l2_replay: None,
        };
        let state = |terminal_only| SuffixState {
            terminal_only,
            input_chunks: None,
            level: 5,
            current_witness_len: LEN,
            current_lb: 8,
            projected: Some(ProjectedAncestor {
                source: Some(ProjectedSource {
                    abs: 32_303,
                    energy: 1_211_313_970,
                    honest_energy: 1_211_313_970,
                }),
                horizon: akita_params::AttemptMargin::horizon(0),
            }),
            source_moment: None,
            dimension_ceiling: CommitmentRingDims::uniform(64),
            topology: super::super::SuffixTopology::Direct {
                payload_phase: akita_params::CommitmentPayloadPhase::CompressedPrefix,
                relation_phase: super::super::RingRelationPhase::QuotientPrefix,
            },
        };
        let generate = |terminal_only| {
            let state = state(terminal_only);
            let domain = CandidateDomain::prepare(&ctx, state).unwrap();
            let mut setup_prefixes = SetupPrefixSearchCache::default();
            let mut projected_forms = ProjectedFormsCache::default();
            let generated = domain
                .generate_recursive_for_opening_basis(
                    &ctx,
                    state,
                    4,
                    true,
                    &mut setup_prefixes,
                    &mut projected_forms,
                )
                .unwrap();
            (generated.terminal, generated.folds)
        };
        let (open_terminal, open_folds) = generate(false);
        assert!(!open_terminal.is_empty());
        assert!(open_folds
            .iter()
            .any(|fold| fold.params.projected_l2.is_some() && fold.terminal_successor));
        let (terminal, folds) = generate(true);
        assert!(terminal == open_terminal);
        assert!(folds.is_empty());

        // One level below the depth limit, the search derives the child
        // state of each form and nothing below it.
        let mut memo = ScheduleMemo::new();
        derive_selected_suffix_schedule(
            &ctx,
            &mut memo,
            state(false),
            super::super::MAX_RECURSION_DEPTH - 1,
            QuerySearch::Unconstrained,
        )
        .unwrap();
        let terminal_only: Vec<_> = memo
            .entries()
            .filter(|(key, _)| key.terminal_only)
            .map(|(_, result)| result)
            .collect();
        assert!(!terminal_only.is_empty());
        assert!(terminal_only
            .iter()
            .flat_map(|result| result.payload_candidates())
            .all(|candidate| candidate.folds.is_empty()));
    }
}
