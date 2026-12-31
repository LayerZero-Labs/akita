use std::sync::Arc;

use super::*;
use akita_error::checked;

mod frontier;
mod level_search;
#[cfg(all(test, feature = "catalog-gen"))]
mod oracle;
mod projected;
mod projected_forms;
mod split;
mod views;

use frontier::derive_fold_candidate_frontier;
use level_search::{
    attach_recursive_setup_prefix, finalize_recursive_level_candidate,
    prepare_recursive_level_search, RecursiveLevelSearch,
};
#[cfg(all(test, feature = "catalog-gen"))]
pub(crate) use oracle::{
    derive_unpruned_fold_candidates_for_oracle, derive_unpruned_terminal_candidates_for_oracle,
};
pub(crate) use projected::{projected_draws, projected_root_forms};
pub(crate) use projected_forms::ProjectedFormsCache;
pub(crate) use split::recursive_split_search_domain;
use split::recursive_witness_body_lower_bound;
use split::{fold_nonce_bytes, SplitFrontier};
pub(super) use split::{
    recursive_candidate_order_key, recursive_split_lower_bound, RecursiveSplitLowerBoundInput,
};
pub(crate) use views::derive_recursive_candidate_views;

/// A fold candidate of one level and the length of the witness it emits.
/// A projected-L2 form carries the level check its generator ran
/// ([`akita_params::CheckedFoldLevel`]), which the suffix search reuses for
/// its witness energy and at every edge.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FoldCandidate {
    pub(crate) params: CommittedGroupParams,
    pub(crate) next_witness_len: usize,
    pub(crate) checked_level: Option<akita_params::CheckedFoldLevel>,
}

impl FoldCandidate {
    /// A candidate whose level the suffix search checks itself.
    pub(crate) const fn unchecked(params: CommittedGroupParams, next_witness_len: usize) -> Self {
        Self {
            params,
            next_witness_len,
            checked_level: None,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct RecursiveCandidateRequest<'a> {
    pub(crate) policy: &'a PlannerPolicy,
    pub(crate) payload_mode: akita_params::CommitmentPayloadMode,
    pub(crate) opening: PlannerOpeningCandidate,
    pub(crate) dimensions: CommitmentRingDims,
    pub(crate) current_witness_len: usize,
    /// The chunk shape of the witness the level reads, shared with the
    /// suffix state that plans it (`ScheduleMemoKey::input_chunks`).
    pub(crate) input_chunks: Option<&'a Arc<akita_params::WitnessChunkShape>>,
    pub(crate) source: crate::InnerBasisSource,
    pub(crate) log_basis_inner: u32,
    pub(crate) log_basis_open: u32,
    pub(crate) fold_level: usize,
    pub(crate) source_moment: Option<crate::response_model::SourceMomentEstimate>,
    pub(crate) relation_traversal_order: RelationTraversalOrder,
    /// Extension seam: projected L2 norm check (#538). The latest projected-L2
    /// level before this one, with the witness it emits when it is the fold
    /// right before. Only an offer that chains projected-L2 levels
    /// ([`crate::schedule_params::ProjectedL2Offer::chains`]) offers such a
    /// level projected-L2 forms.
    pub(crate) projected_ancestor: Option<crate::schedule_params::ProjectedAncestor>,
    /// Extension seam: projected L2 norm check (#538). The projected-L2
    /// forms the search offers; `None` without a placement.
    pub(crate) projected_l2_offer: Option<crate::schedule_params::ProjectedL2Offer>,
    /// Optional structural replay constraint. Current lengths and security
    /// ranks are still derived; only the approved split and slicing remain.
    pub(crate) guide: Option<CandidateLayoutGuide>,
}

#[derive(Clone, Copy)]
pub(crate) struct CandidateLayoutGuide {
    pub(crate) position_index_bits: usize,
    pub(crate) outer_slice_count: akita_params::CommitmentSliceCount,
    pub(crate) inner_route: CandidateInnerRoute,
    pub(crate) setup_prefix: Option<SetupPrefixLayoutGuide>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CandidateInnerRoute {
    Linf,
    L2,
}

impl CandidateInnerRoute {
    pub(crate) const fn of(route: akita_params::InnerCommitSecurityRoute) -> Self {
        match route {
            akita_params::InnerCommitSecurityRoute::Linf(_)
            | akita_params::InnerCommitSecurityRoute::LinfSmallModulus { .. } => Self::Linf,
            akita_params::InnerCommitSecurityRoute::L2 { .. } => Self::L2,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct SetupPrefixLayoutGuide {
    pub(crate) log_basis_inner: u32,
    pub(crate) position_index_bits: usize,
    pub(crate) outer_slice_count: akita_params::CommitmentSliceCount,
}

enum RecursiveSetupPrefix<'a> {
    None,
    Search {
        cache: &'a mut SetupPrefixSearchCache,
        natural_len: usize,
    },
}

pub(crate) enum RecursiveFoldWork<'a> {
    Direct {
        relation_domain: RelationSearchDomain,
    },
    SetupPrefixed {
        cache: &'a mut SetupPrefixSearchCache,
        natural_len: usize,
    },
}

impl<'a> RecursiveFoldWork<'a> {
    pub(crate) const fn direct(relation_domain: RelationSearchDomain) -> Self {
        Self::Direct { relation_domain }
    }

    pub(crate) fn setup_prefixed(
        cache: &'a mut SetupPrefixSearchCache,
        natural_len: usize,
    ) -> Self {
        Self::SetupPrefixed { cache, natural_len }
    }

    /// The fold work of a level that carries `incoming_setup_prefix`, the
    /// natural length of its setup prefix, or none and searches the relation
    /// modes of `relation_domain`.
    pub(crate) fn of_level(
        incoming_setup_prefix: Option<usize>,
        cache: &'a mut SetupPrefixSearchCache,
        relation_domain: RelationSearchDomain,
    ) -> Self {
        match incoming_setup_prefix {
            Some(natural_len) => Self::setup_prefixed(cache, natural_len),
            None => Self::direct(relation_domain),
        }
    }

    fn into_search_parts(self) -> (RecursiveSetupPrefix<'a>, RelationSearchDomain) {
        match self {
            Self::Direct { relation_domain } => (RecursiveSetupPrefix::None, relation_domain),
            Self::SetupPrefixed { cache, natural_len } => (
                RecursiveSetupPrefix::Search { cache, natural_len },
                RelationSearchDomain::QuotientOnly,
            ),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SplitBoundPolicy {
    Enabled,
    #[cfg(all(test, feature = "catalog-gen"))]
    DisabledForOracle,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum FoldCandidatePolicy {
    Best,
    Frontier(SplitBoundPolicy),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SuccessorPolicy {
    AllowNonContracting,
    RequireContraction,
    /// Extension seam: projected L2 norm check (#538). The next witness is at
    /// most [`PROJECTED_CONTRACTION`] of the current one.
    RequireProjectedContraction,
}

/// Extension seam: projected L2 norm check (#538). The largest ratio of next
/// to current witness length a projected-L2 form of the every-level search
/// keeps, `8/9`. The projected-L2 study's schedules and the search's picks
/// contract every level by `1/1.197` or more; the chains of levels that
/// contract less make the search run to its deepest fold level.
pub(super) const PROJECTED_CONTRACTION: (usize, usize) = (8, 9);

impl SuccessorPolicy {
    fn admits(self, current_witness_len: usize, next_witness_len: usize) -> bool {
        match self {
            Self::AllowNonContracting => true,
            Self::RequireContraction => next_witness_len < current_witness_len,
            Self::RequireProjectedContraction => {
                let (numerator, denominator) = PROJECTED_CONTRACTION;
                next_witness_len.saturating_mul(denominator)
                    <= current_witness_len.saturating_mul(numerator)
            }
        }
    }
}

#[derive(Clone, Copy)]
struct RecursiveCandidateContext<'request, 'policy> {
    request: &'request RecursiveCandidateRequest<'policy>,
    search: &'request RecursiveLevelSearch,
    source_moment: Option<crate::response_model::SourceMomentEstimate>,
    successor_policy: SuccessorPolicy,
}

#[derive(Clone)]
struct RecursiveCandidateCore {
    num_ring_elems: usize,
    num_positions_per_block: usize,
    num_live_blocks: usize,
    witness_chunk_ends: Vec<usize>,
    num_digits_inner: usize,
    num_digits_open: usize,
    /// The inner-image digits `t̂`, at the opening radix: `num_digits_open`
    /// but under a carry-plane shift of one segment.
    num_digits_outer: usize,
    num_digits_fold: usize,
    inner_commit_matrix: InnerCommitMatrixParams,
    open_commit_matrix: OpenCommitMatrixParams,
}

/// One split of the level a context plans, before its A: its blocks, its
/// witness chunks, its digit counts, A's input width and D, which reads only
/// the opening digits. The L∞ cores and the projected-L2 forms both build on
/// it, each with its own A and fold digits.
#[derive(Clone)]
struct RecursiveSplitGeometry {
    num_ring_elems: usize,
    num_positions_per_block: usize,
    num_live_blocks: usize,
    witness_chunk_ends: Vec<usize>,
    num_digits_inner: usize,
    num_digits_open: usize,
    /// The inner-image digits `t̂`, at the opening radix.
    num_digits_outer: usize,
    /// A's input width: the ring elements of one decomposed source block.
    width_s: usize,
    open_commit_matrix: OpenCommitMatrixParams,
}

impl RecursiveSplitGeometry {
    fn into_core(
        self,
        num_digits_fold: usize,
        inner_commit_matrix: InnerCommitMatrixParams,
    ) -> RecursiveCandidateCore {
        RecursiveCandidateCore {
            num_ring_elems: self.num_ring_elems,
            num_positions_per_block: self.num_positions_per_block,
            num_live_blocks: self.num_live_blocks,
            witness_chunk_ends: self.witness_chunk_ends,
            num_digits_inner: self.num_digits_inner,
            num_digits_open: self.num_digits_open,
            num_digits_outer: self.num_digits_outer,
            num_digits_fold,
            inner_commit_matrix,
            open_commit_matrix: self.open_commit_matrix,
        }
    }
}

impl RecursiveCandidateContext<'_, '_> {
    /// Build one recursive-fold candidate for an explicit ring-element bucket
    /// and split. Setup certification uses the maximum current length in each
    /// `ceil(log2(ring_elems))` bucket, which dominates every shorter member
    /// for the same split.
    ///
    /// This is the Linf route. The source moment lowers the fold digit count
    /// only under a policy that models it there; otherwise the count is that
    /// of the universal fold policy, as for a context without a source
    /// moment. The cap of a setup-prefix group and the cap of a direct
    /// terminal response are derived elsewhere and do not read that policy
    /// switch.
    fn candidate_core(
        &self,
        block_index_bits: usize,
        num_chunks: usize,
        delta_commit: usize,
        delta_open: usize,
    ) -> Result<Option<RecursiveCandidateCore>, AkitaError> {
        let fold_digit_moment = if self.request.policy.models_recursive_linf_fold_digits() {
            self.source_moment
        } else {
            None
        };
        self.candidate_core_with_fold_digit_moment(
            block_index_bits,
            num_chunks,
            delta_commit,
            delta_open,
            fold_digit_moment,
        )
    }

    /// Build the core of one selective L2 candidate, before its Euclidean
    /// inner matrix replaces the Linf one. The Euclidean pricing takes the
    /// fold digit count of this core, so the core keeps the cap of the
    /// source moment under every policy that derives selective L2 candidates.
    /// The caller compares the Euclidean rank with the rank of this core,
    /// which need not be a Linf candidate that `candidate_core` builds under
    /// the same policy.
    fn selective_l2_candidate_core(
        &self,
        block_index_bits: usize,
        num_chunks: usize,
        delta_commit: usize,
        delta_open: usize,
    ) -> Result<Option<RecursiveCandidateCore>, AkitaError> {
        self.candidate_core_with_fold_digit_moment(
            block_index_bits,
            num_chunks,
            delta_commit,
            delta_open,
            self.source_moment,
        )
    }

    /// The geometry of the split at `block_index_bits` over `num_chunks`
    /// chunks, with `delta_commit` source and `delta_open` opening digits.
    /// `None` when the split leaves no block or its D has no key.
    fn split_geometry(
        &self,
        block_index_bits: usize,
        num_chunks: usize,
        delta_commit: usize,
        delta_open: usize,
    ) -> Result<Option<RecursiveSplitGeometry>, AkitaError> {
        let request = self.request;
        let dimensions = request.dimensions;
        let reduced_vars = self.search.reduced_vars;
        if reduced_vars <= 2
            || reduced_vars >= 53
            || block_index_bits == 0
            || block_index_bits >= reduced_vars
        {
            return Ok(None);
        }
        let num_positions_per_block =
            checked::pow2(reduced_vars - block_index_bits).ok_or_else(|| {
                AkitaError::InvalidSetup("recursive candidate position count overflow".to_string())
            })?;
        let block_len = checked::product([num_positions_per_block, dimensions.d_a()])
            .ok_or_else(|| AkitaError::InvalidSetup("source block width overflow".into()))?;
        let (input_len, witness_chunk_ends) = request
            .input_chunks
            .map(|chunks| chunks.align(block_len, num_chunks))
            .transpose()?
            .unwrap_or_else(|| (request.current_witness_len, Vec::new()));
        let num_ring_elems = input_len.div_ceil(dimensions.d_a());
        let num_live_blocks = num_ring_elems.div_ceil(num_positions_per_block);
        let Some(width_s) = decomposed_s_block_ring_count(num_positions_per_block, delta_commit)
        else {
            return Ok(None);
        };
        let Some(open_commit_matrix) = self.open_commit_matrix(num_live_blocks, delta_open) else {
            return Ok(None);
        };
        Ok(Some(RecursiveSplitGeometry {
            num_ring_elems,
            num_positions_per_block,
            num_live_blocks,
            witness_chunk_ends,
            num_digits_inner: delta_commit,
            num_digits_open: delta_open,
            num_digits_outer: delta_open,
            width_s,
            open_commit_matrix,
        }))
    }

    /// D over `num_live_blocks` blocks of `delta_open` opening digits, at
    /// its least secure rank; `None` where no key or rank fits.
    fn open_commit_matrix(
        &self,
        num_live_blocks: usize,
        delta_open: usize,
    ) -> Option<OpenCommitMatrixParams> {
        let request = self.request;
        let dimensions = request.dimensions;
        let width_w = akita_params::opening_d_segment_width(
            request.opening.method(),
            request.policy.claim_ext_degree,
            dimensions.d_a(),
            dimensions.d_d(),
            delta_open,
            num_live_blocks,
            1,
        )
        .ok()?;
        let (open_key, width_w) = projected_collision_role_price(
            request.policy,
            akita_params::SisMatrixRole::Open,
            dimensions.d_d(),
            dimensions.d_d(),
            width_w,
            request.log_basis_open,
        )?;
        OpenCommitMatrixParams::try_new_with_min_rank(open_key, width_w).ok()
    }

    /// Build one candidate whose fold digit count is the universal count,
    /// lowered by the response cap of `fold_digit_moment` when one is given.
    fn candidate_core_with_fold_digit_moment(
        &self,
        block_index_bits: usize,
        num_chunks: usize,
        delta_commit: usize,
        delta_open: usize,
        fold_digit_moment: Option<crate::response_model::SourceMomentEstimate>,
    ) -> Result<Option<RecursiveCandidateCore>, AkitaError> {
        let Some(geometry) =
            self.split_geometry(block_index_bits, num_chunks, delta_commit, delta_open)?
        else {
            return Ok(None);
        };
        let request = self.request;
        let policy = request.policy;
        let ring_challenge_cfg = request.opening.challenge_config();
        let d_a = request.dimensions.d_a();
        let fold_policy =
            BalancedSignedDigitFoldPolicy::universal(policy.decomposition.field_bits());
        let num_fold_coeffs = geometry
            .width_s
            .checked_mul(d_a)
            .and_then(|count| count.checked_mul(num_chunks))
            .ok_or_else(|| AkitaError::InvalidSetup("fold response width overflow".into()))?;
        let cap_blocks = if geometry.witness_chunk_ends.is_empty() {
            geometry.num_live_blocks
        } else {
            let mut start = 0;
            let max = geometry
                .witness_chunk_ends
                .iter()
                .map(|&end| {
                    let len = end - start;
                    start = end;
                    len
                })
                .max()
                .unwrap_or(0);
            max.saturating_mul(num_chunks)
        };
        let modeled_linf_cap = fold_digit_moment.and_then(|moment| {
            moment.response_linf_cap(
                ring_challenge_cfg.challenge_l2_sq_max(),
                cap_blocks,
                num_chunks,
                num_fold_coeffs,
                d_a,
            )
        });
        let Some(inner_candidate) =
            derive_inner_commitment_candidate(InnerCommitmentCandidateRequest {
                policy,
                fold_policy: &fold_policy,
                ring_challenge_cfg: &ring_challenge_cfg,
                challenge_dimension: request.opening.challenge_dimension(d_a),
                dimensions: request.dimensions,
                num_claims: 1,
                num_live_ring_elements_per_claim: geometry.num_ring_elems,
                num_live_blocks: geometry.num_live_blocks,
                num_positions_per_block: geometry.num_positions_per_block,
                num_chunks,
                num_inner_digit_planes: delta_commit,
                witness_norms: request
                    .source
                    .fold_witness_norms(request.log_basis_inner, d_a)?,
                log_basis_open: request.log_basis_open,
                width_s: geometry.width_s,
                modeled_linf_cap,
            })?
        else {
            return Ok(None);
        };
        Ok(Some(geometry.into_core(
            inner_candidate.num_digits_fold,
            inner_candidate.inner_commit_matrix,
        )))
    }

    fn candidates_from_core(
        &self,
        core: &RecursiveCandidateCore,
        relation_domain: RelationSearchDomain,
    ) -> Result<Vec<CommittedGroupParams>, AkitaError> {
        let request = self.request;
        let d_a = request.dimensions.d_a();
        let source_encoding = akita_params::CommittedSourceEncoding::for_producer(
            request.opening.method(),
            request.policy.claim_ext_degree,
            d_a,
            self.search.current_witness_len.trailing_zeros() as usize,
            false,
        );
        if source_encoding.validate(d_a).is_err() {
            return Ok(Vec::new());
        }
        let mut candidates = Vec::new();
        for outer_slice_count in akita_params::CommitmentSliceCount::ALL {
            if request
                .guide
                .is_some_and(|guide| outer_slice_count != guide.outer_slice_count)
            {
                continue;
            }
            if outer_slice_count
                .validate_for_commitment(
                    request.fold_level,
                    request.payload_mode,
                    core.num_live_blocks,
                )
                .is_err()
            {
                continue;
            }
            let Some(outer_commit_matrix) =
                derive_outer_commitment_candidate(OuterCommitmentCandidateRequest {
                    policy: request.policy,
                    dimensions: request.dimensions,
                    payload_mode: request.payload_mode,
                    num_claims: 1,
                    num_live_blocks: core.num_live_blocks,
                    outer_slice_count,

                    log_basis_open: request.log_basis_open,
                    num_digits_outer: core.num_digits_outer,
                    inner_output_rank: core.inner_commit_matrix.output_rank(),
                })?
            else {
                continue;
            };
            for transition in relation_domain.transitions_in(self.request.relation_traversal_order)
            {
                let mut params = CommittedGroupParams::try_new(
                    // A recursive candidate consumes no frozen groups, so its own
                    // new group is the whole list.
                    vec![akita_params::GroupOpenPhaseParams {
                        profile: akita_params::GroupCommitPhaseParams {
                            blinding_cols: 0,
                            version: akita_params::GroupCommitPhaseParams::VERSION,
                            // It commits one polynomial over the witness arriving at
                            // its level.
                            group: akita_params::PolynomialGroupLayout::singleton(
                                akita_params::padded_boolean_opening_vars(
                                    checked::product([core.num_ring_elems, d_a]).ok_or_else(
                                        || {
                                            AkitaError::InvalidSetup(
                                                "witness length overflow".into(),
                                            )
                                        },
                                    )?,
                                )?,
                            ),
                            blocks: akita_params::BlockGeometry::new(
                                core.num_ring_elems,
                                core.num_positions_per_block,
                                core.num_live_blocks,
                            ),
                            outer_slice_count,
                            inner: akita_params::RoleParams::new(
                                akita_params::GadgetDigits::new(
                                    request.log_basis_inner,
                                    core.num_digits_inner,
                                ),
                                core.inner_commit_matrix,
                            ),
                            outer: akita_params::RoleParams::new(
                                akita_params::GadgetDigits::new(
                                    request.log_basis_open,
                                    core.num_digits_outer,
                                ),
                                outer_commit_matrix,
                            ),
                        },
                        opening: akita_params::GroupOpeningPlan {
                            opening_method: request.opening.method(),
                            fold_challenge_config: request.opening.challenge_config(),
                            log_basis_open: request.log_basis_open,
                            num_digits_open: core.num_digits_open,
                            num_digits_fold: core.num_digits_fold,
                        },
                        setup_natural_len: None,
                    }],
                    core.open_commit_matrix,
                    request.payload_mode,
                    *transition,
                    source_encoding,
                    request.policy.witness_chunk_at_level(request.fold_level),
                )?;
                params.witness_chunk_ends = core.witness_chunk_ends.clone();
                candidates.push(params);
            }
        }
        Ok(candidates)
    }
}

#[derive(Clone, Copy)]
struct RecursiveSplitBounds {
    score: Option<usize>,
    witness_body: Option<usize>,
    /// Least live block count of the split's candidates, or zero when it
    /// does not fit.
    live_blocks: usize,
}

impl RecursiveCandidateContext<'_, '_> {
    /// The digit counts of every split of the level: the source digits of
    /// its inner radix and the opening digits of its opening radix.
    fn split_digits(&self) -> Result<(usize, usize), AkitaError> {
        let request = self.request;
        let policy = request.policy;
        let delta_commit = request
            .source
            .num_digits_inner(policy.decomposition, request.log_basis_inner)?;
        let delta_open = num_digits_open(DecompositionParams {
            log_basis: request.log_basis_open,
            ..policy.decomposition
        });
        Ok((delta_commit, delta_open))
    }

    /// The splits the level searches, by their block-index bits: the
    /// guide's one split, or the policy's split search domain over
    /// `delta_commit` source and `delta_open` opening digits.
    fn split_domain(&self, delta_commit: usize, delta_open: usize) -> Vec<usize> {
        let search = self.search;
        if let Some(guide) = self.request.guide {
            return search
                .reduced_vars
                .checked_sub(guide.position_index_bits)
                .filter(|&split| split > 0 && split < search.reduced_vars)
                .into_iter()
                .collect();
        }
        recursive_split_search_domain(
            self.request.policy.recursive_split_search_policy,
            search.num_ring_elems,
            search.reduced_vars,
            delta_commit,
            delta_open,
            search.num_chunks,
        )
    }

    /// The coefficient width of one opening row of the level.
    fn opening_width(&self) -> Result<usize, AkitaError> {
        let request = self.request;
        request
            .opening
            .method()
            .physical_coefficient_width(request.policy.claim_ext_degree, request.dimensions.d_a())
    }

    /// The conservative bounds of every candidate of the split at `r`, over
    /// `delta_commit` source and `delta_open` opening digits, whose opening
    /// rows are `opening_width` coefficients wide.
    fn split_bounds(
        &self,
        r: usize,
        delta_commit: usize,
        delta_open: usize,
        opening_width: usize,
    ) -> RecursiveSplitBounds {
        let search = self.search;
        let lower_bound_input = RecursiveSplitLowerBoundInput {
            num_ring_elems: search.num_ring_elems,
            ring_dimension: self.request.dimensions.d_a(),
            opening_width,
            reduced_vars: search.reduced_vars,
            r,
            delta_commit,
            delta_open,
            num_chunks: search.num_chunks,
        };
        RecursiveSplitBounds {
            score: recursive_split_lower_bound(lower_bound_input),
            witness_body: recursive_witness_body_lower_bound(lower_bound_input),
            live_blocks: checked::pow2(search.reduced_vars - r)
                .map_or(0, |positions| search.num_ring_elems.div_ceil(positions)),
        }
    }

    fn walk_splits(
        &self,
        relation_domain: RelationSearchDomain,
        mut admit_split: impl FnMut(usize, RecursiveSplitBounds) -> bool,
        mut visit: impl FnMut(
            LayoutCandidateScore,
            usize,
            CommittedGroupParams,
            usize,
        ) -> Result<(), AkitaError>,
    ) -> Result<(), AkitaError> {
        let request = self.request;
        let policy = request.policy;
        let search = self.search;
        let (delta_commit, delta_open) = self.split_digits()?;
        let opening_width = self.opening_width()?;
        for r in self.split_domain(delta_commit, delta_open) {
            let bounds = self.split_bounds(r, delta_commit, delta_open, opening_width);
            if !admit_split(r, bounds) {
                continue;
            }
            let Some(core) = self.candidate_core(r, search.num_chunks, delta_commit, delta_open)?
            else {
                continue;
            };
            let base_slice_candidates = self.candidates_from_core(&core, relation_domain)?;
            for setup_prefix in &search.setup_prefixes {
                for transition in
                    relation_domain.transitions_in(self.request.relation_traversal_order)
                {
                    for base_candidate in base_slice_candidates
                        .iter()
                        .filter(|candidate| candidate.ring_relation_mode == *transition)
                    {
                        let params = attach_recursive_setup_prefix(
                            setup_prefix.as_ref(),
                            policy.claim_ext_degree,
                            base_candidate.clone(),
                        )?;
                        if !params.compression_sources_supported()? {
                            continue;
                        }
                        let Some((score, params, next_witness_len)) =
                            finalize_recursive_level_candidate(policy, search, params)?
                        else {
                            continue;
                        };
                        if *transition == akita_params::RingRelationMode::QuotientLift
                            && (bounds.score.is_some_and(|bound| bound > score.0)
                                || bounds
                                    .witness_body
                                    .is_some_and(|bound| bound > next_witness_len))
                        {
                            return Err(AkitaError::InvalidSetup(
                                "recursive split lower bound exceeds a materialized candidate"
                                    .into(),
                            ));
                        }
                        visit(score, r, params, next_witness_len)?;
                    }
                }
            }
        }
        Ok(())
    }
}

type BestLinfCandidate = (usize, CommittedGroupParams, usize);

fn best_linf_candidates_for(
    context: &RecursiveCandidateContext<'_, '_>,
    relation_domain: RelationSearchDomain,
) -> Result<Vec<BestLinfCandidate>, AkitaError> {
    // Larger `r` wins exact score ties independently for each relation mode.
    let best = std::cell::RefCell::new(std::collections::BTreeMap::<
        akita_params::RingRelationMode,
        SplitFrontier,
    >::new());
    context.walk_splits(
        relation_domain,
        |_, bounds| {
            relation_domain.has_multiple_modes()
                || best
                    .borrow()
                    .values()
                    .all(|frontier| frontier.admits(bounds))
        },
        |score, r, candidate, next_witness_len| {
            if !context
                .successor_policy
                .admits(context.search.current_witness_len, next_witness_len)
            {
                return Ok(());
            }
            let Some(nonce_bytes) = fold_nonce_bytes(&candidate)? else {
                return Ok(());
            };
            best.borrow_mut()
                .entry(candidate.ring_relation_mode)
                .or_default()
                .offer(score, r, candidate, next_witness_len, nonce_bytes)
        },
    )?;

    Ok(best
        .into_inner()
        .into_values()
        .flat_map(SplitFrontier::into_candidates)
        .collect())
}

fn all_linf_candidates_for(
    context: &RecursiveCandidateContext<'_, '_>,
    relation_domain: RelationSearchDomain,
) -> Result<Vec<BestLinfCandidate>, AkitaError> {
    let mut candidates = Vec::new();
    context.walk_splits(
        relation_domain,
        |_, _| true,
        |_, split, candidate, next_witness_len| {
            if context
                .successor_policy
                .admits(context.search.current_witness_len, next_witness_len)
                && !candidates
                    .iter()
                    .any(|(_, existing, next)| existing == &candidate && *next == next_witness_len)
            {
                candidates.push((split, candidate, next_witness_len));
            }
            Ok(())
        },
    )?;
    Ok(candidates)
}

/// Append the selective-L2 candidates seeded by each distinct split and
/// relation mode of `seeds`.
fn append_selective_l2_candidates(
    candidates: &mut Vec<(CommittedGroupParams, usize)>,
    seeds: &[BestLinfCandidate],
    request: &RecursiveCandidateRequest<'_>,
    search: &RecursiveLevelSearch,
    successor_policy: SuccessorPolicy,
) -> Result<(), AkitaError> {
    let RecursiveCandidateRequest {
        policy,
        dimensions,
        log_basis_open,
        fold_level,
        source_moment,
        ..
    } = *request;
    if !policy.selective_l2_response_model_enabled() {
        return Ok(());
    }
    if request
        .guide
        .is_some_and(|guide| guide.inner_route == CandidateInnerRoute::Linf)
    {
        return Ok(());
    }
    let (false, Some(source_moment)) = (seeds.is_empty(), source_moment) else {
        return Ok(());
    };
    let Some(l2_challenge) = akita_challenges::selective_l2_challenge_config(dimensions.d_a())
        .map(akita_challenges::FoldChallengeDistribution::SignedSparse)
    else {
        return Ok(());
    };
    let fold_basis = 1usize
        .checked_shl(log_basis_open)
        .ok_or_else(|| AkitaError::InvalidSetup("L2 fold basis overflow".into()))?;
    let response_l2_sq_cap = source_moment.response_l2_sq_cap(l2_challenge.challenge_l2_sq_max());
    let l2_request = RecursiveCandidateRequest {
        opening: PlannerOpeningCandidate::evaluation_trace(l2_challenge),
        source_moment: Some(source_moment),
        ..*request
    };
    let l2_context = RecursiveCandidateContext {
        request: &l2_request,
        search,
        source_moment: Some(source_moment),
        successor_policy,
    };
    let l2_delta_commit = l2_request
        .source
        .num_digits_inner(policy.decomposition, l2_request.log_basis_inner)?;
    let l2_delta_open = num_digits_open(DecompositionParams {
        log_basis: l2_request.log_basis_open,
        ..policy.decomposition
    });
    // A seed contributes only its split and relation mode, so a repeated pair
    // would append the same candidates again.
    let mut seen = Vec::new();
    for (block_index_bits, seed_candidate, _) in seeds {
        let relation_transition = seed_candidate.ring_relation_mode;
        if seen.contains(&(*block_index_bits, relation_transition)) {
            continue;
        }
        seen.push((*block_index_bits, relation_transition));
        let Some(mut l2_core) = l2_context.selective_l2_candidate_core(
            *block_index_bits,
            search.num_chunks,
            l2_delta_commit,
            l2_delta_open,
        )?
        else {
            continue;
        };
        let relation_domain = RelationSearchDomain::for_mode(relation_transition);
        let linf_slices = l2_context.candidates_from_core(&l2_core, relation_domain)?;
        if linf_slices.is_empty() {
            continue;
        }
        let linf_rank = l2_core.inner_commit_matrix.output_rank();
        let Some(inner_commit_matrix) = selective_l2_inner_matrix(
            policy,
            SelectiveL2CandidateGeometry {
                fold_level,
                num_claims: 1,
                num_chunks: search.num_chunks,
                inner_width: l2_core.inner_commit_matrix.input_width(),
                ring_dimension: dimensions.d_a(),
                fold_basis,
                fold_digit_count: l2_core.num_digits_fold,
                fold_challenge_config: &l2_challenge,
                response_l2_sq_cap,
                norm_proof_shape: None,
            },
        )?
        else {
            continue;
        };
        if request.guide.is_none() && inner_commit_matrix.output_rank() >= linf_rank {
            continue;
        }
        l2_core.inner_commit_matrix = inner_commit_matrix;
        let mut base_slices = l2_context.candidates_from_core(&l2_core, relation_domain)?;
        base_slices.retain(|candidate| {
            linf_slices
                .iter()
                .any(|linf| linf.outer_slice_count() == candidate.outer_slice_count())
        });
        for setup_prefix in &search.setup_prefixes {
            for base_candidate in &base_slices {
                let params = attach_recursive_setup_prefix(
                    setup_prefix.as_ref(),
                    policy.claim_ext_degree,
                    base_candidate.clone(),
                )?;
                if !params.compression_sources_supported()? {
                    continue;
                }
                let Some((_, params, next_witness_len)) =
                    finalize_recursive_level_candidate(policy, search, params)?
                else {
                    continue;
                };
                if successor_policy.admits(search.current_witness_len, next_witness_len) {
                    candidates.push((params, next_witness_len));
                }
            }
        }
    }
    Ok(())
}

fn derive_best_fold_candidates(
    request: RecursiveCandidateRequest<'_>,
    setup_prefix: RecursiveSetupPrefix<'_>,
    relation_domain: RelationSearchDomain,
) -> Result<Vec<FoldCandidate>, AkitaError> {
    let Some(search) = prepare_recursive_level_search(&request, setup_prefix)? else {
        return Ok(Vec::new());
    };
    let modeled_context = RecursiveCandidateContext {
        request: &request,
        search: &search,
        source_moment: request.source_moment,
        successor_policy: SuccessorPolicy::RequireContraction,
    };
    let best_modeled = best_linf_candidates_for(&modeled_context, relation_domain)?;
    let universal_context = RecursiveCandidateContext {
        source_moment: None,
        ..modeled_context
    };
    let modeled_universal = match request.source_moment {
        Some(_) => Some(best_linf_candidates_for(
            &universal_context,
            relation_domain,
        )?),
        None => None,
    };
    let mut candidates: Vec<_> = best_modeled
        .iter()
        .map(|(_, candidate, next)| (candidate.clone(), *next))
        .collect();
    for (_, candidate, next) in modeled_universal.into_iter().flatten() {
        if !candidates
            .iter()
            .any(|(existing, existing_next)| *existing == candidate && *existing_next == next)
        {
            candidates.push((candidate, next));
        }
    }
    if !request.opening.is_coefficient_packing() {
        append_selective_l2_candidates(
            &mut candidates,
            &best_modeled,
            &request,
            &search,
            SuccessorPolicy::RequireContraction,
        )?;
    }
    Ok(candidates
        .into_iter()
        .map(|(params, next_witness_len)| FoldCandidate::unchecked(params, next_witness_len))
        .collect())
}

/// Extension seam: projected L2 norm check (#538). The projected-L2 forms of
/// the eligible `level` `request` plans
/// ([`projected::projected_level_candidates`]), the same for every fold
/// candidate policy. The level carries no setup prefix
/// ([`projected::eligibility`]), so its search is prepared without one.
///
/// # Errors
///
/// Returns the errors of the level search and of the forms' geometries and
/// level checks.
fn derive_projected_forms(
    request: &RecursiveCandidateRequest<'_>,
    level: &projected::EligibleLevel,
) -> Result<Vec<FoldCandidate>, AkitaError> {
    let Some(search) = prepare_recursive_level_search(request, RecursiveSetupPrefix::None)? else {
        return Ok(Vec::new());
    };
    projected::projected_level_candidates(request, &search, level)
}

/// Derive EvaluationTrace parameters used only to certify a direct terminal
/// response. Unlike an emitted recursive fold, this boundary does not require
/// the unused successor witness layout to contract.
pub(crate) fn derive_terminal_candidates(
    request: RecursiveCandidateRequest<'_>,
) -> Result<Vec<CommittedGroupParams>, AkitaError> {
    if request.opening.is_coefficient_packing() {
        return Err(AkitaError::InvalidSetup(
            "terminal candidates require EvaluationTrace opening parameters".into(),
        ));
    }
    let Some(search) = prepare_recursive_level_search(&request, RecursiveSetupPrefix::None)? else {
        return Ok(Vec::new());
    };
    let modeled_context = RecursiveCandidateContext {
        request: &request,
        search: &search,
        source_moment: request.source_moment,
        successor_policy: SuccessorPolicy::AllowNonContracting,
    };
    let retain_setup_frontier = matches!(
        request.policy.selection_policy,
        crate::SelectionPolicyId::MinPaddedSetupEnvelopeThenFirstDirectThenExactProofAndWorkV6
    );
    let modeled = if retain_setup_frontier {
        all_linf_candidates_for(&modeled_context, RelationSearchDomain::QuotientOnly)?
    } else {
        best_linf_candidates_for(&modeled_context, RelationSearchDomain::QuotientOnly)?
    };
    let mut candidates = modeled
        .iter()
        .map(|(_, candidate, next)| (candidate.clone(), *next))
        .collect::<Vec<_>>();
    if request.source_moment.is_some() {
        let universal_context = RecursiveCandidateContext {
            source_moment: None,
            ..modeled_context
        };
        let universal = if retain_setup_frontier {
            all_linf_candidates_for(&universal_context, RelationSearchDomain::QuotientOnly)?
        } else {
            best_linf_candidates_for(&universal_context, RelationSearchDomain::QuotientOnly)?
        };
        for (_, candidate, next) in universal {
            let universal = (candidate, next);
            if !candidates.contains(&universal) {
                candidates.push(universal);
            }
        }
    }
    append_selective_l2_candidates(
        &mut candidates,
        &modeled,
        &request,
        &search,
        SuccessorPolicy::AllowNonContracting,
    )?;
    Ok(candidates
        .into_iter()
        .map(|(candidate, _)| candidate)
        .collect())
}

/// Derive recursive fold candidates under the requested retention policy.
pub(crate) fn derive_fold_candidates(
    request: RecursiveCandidateRequest<'_>,
    work: RecursiveFoldWork<'_>,
    policy: FoldCandidatePolicy,
) -> Result<Vec<FoldCandidate>, AkitaError> {
    let (setup_prefix, relation_domain) = work.into_search_parts();
    match policy {
        FoldCandidatePolicy::Best => {
            derive_best_fold_candidates(request, setup_prefix, relation_domain)
        }
        FoldCandidatePolicy::Frontier(bounds) => {
            derive_fold_candidate_frontier(request, setup_prefix, bounds, relation_domain)
        }
    }
}

#[cfg(all(test, feature = "catalog-gen"))]
#[path = "recursive/tests.rs"]
mod tests;
