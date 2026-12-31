//! FoldSchedule planner that applies each catalog-bound selection objective.
//!
//! Public entry: [`crate::find_schedule`]. The search is `Cfg`-free: every
//! per-preset input is carried by the plain-value [`PlannerPolicy`] plus
//! the `ring_challenge_config` closure,
//! exactly the shape generated catalog emission consumes. This keeps the DP a
//! pure function of `(policy, key, dimension domain)` for offline table generation.

use std::{num::NonZeroUsize, sync::Arc};

/// One modeled proof byte has the same weight as this many units of protocol work.
pub(crate) const WORK_ELEMENTS_PER_OBJECTIVE_BYTE: u128 = 1 << 18;

/// Charge the direct verifier for both scanning field elements and processing
/// each common-base setup ring. Offloaded edges do not incur this work.
pub(crate) fn direct_setup_scan_work_elements(
    natural_field_len: usize,
    base_ring_dim: usize,
) -> Result<usize, AkitaError> {
    let rings = akita_error::checked::div_ceil(natural_field_len, base_ring_dim)
        .ok_or_else(|| AkitaError::InvalidSetup("direct setup scan ring count overflow".into()))?;
    natural_field_len
        .checked_mul(2)
        .and_then(|fields| {
            rings
                .checked_mul(64)
                .and_then(|overhead| fields.checked_add(overhead))
        })
        .ok_or_else(|| AkitaError::InvalidSetup("direct setup scan work overflow".into()))
}

/// Extension seam: projected L2 norm check (#538). The work terms a policy
/// with a projected-L2 placement adds to a level's, in nanoseconds of one
/// core, the unit the direct setup scan's 2 per field element approximates.
/// Each is measured on the CPU backend's kernels at the 128-bit field
/// (`akita-cpu-backend` benches `projected_l2` and `digit_range`, one
/// thread) or, for the verifier's transpose evaluation, in
/// `specs/projected-l2-norm-check.md` (Performance). A policy without a
/// placement prices none of them, so its schedules do not change.
mod norm_check_work {
    /// The prover's projected-L2 norm check (Stage 2) per level, fixed: ten
    /// 128-bit levels from 65,536 to 19 million witness cells fit
    /// `25 ms + 23.6 ns` per cell.
    pub(super) const PROJECTED_LEVEL_FIXED: u128 = 25_000_000;
    /// The prover's projected-L2 norm check per witness cell, in thousandths
    /// of a nanosecond.
    pub(super) const PROJECTED_PER_CELL_MILLI: u128 = 23_600;
    /// The verifier's transpose evaluation per part: `0.26 ms` at `ν = 12`.
    pub(super) const TRANSPOSE_FIXED: u128 = 260_000;
    /// Its growth per domain variable past 12: `0.87 ms` at `ν = 22`.
    pub(super) const TRANSPOSE_PER_VARIABLE: u128 = 61_000;
    /// The prover's digit-range proof per live digit and unit of its basis,
    /// in thousandths of a nanosecond: 220 ns per base-64 digit and 62 ns per
    /// base-16 digit over `2^25` cells.
    pub(super) const DIGIT_RANGE_PER_DIGIT_BASIS_MILLI: u128 = 3_500;
    /// The root commitment per source cell, A row and inner digit plane, in
    /// thousandths of a nanosecond, and per source cell and A row, fixed:
    /// the 128-bit dense `2^26` root commits in 1.25 s at `d_A = 512` on 16
    /// planes of 8-bit digits and in 0.80 s at `d_A = 1024` on 8 planes of
    /// 16-bit digits, both one A row.
    pub(super) const ROOT_COMMIT_PER_PLANE_MILLI: u128 = 838;
    /// See [`ROOT_COMMIT_PER_PLANE_MILLI`].
    pub(super) const ROOT_COMMIT_PER_CELL_MILLI: u128 = 5_220;
}

/// Extension seam: projected L2 norm check (#538). The norm-check work of
/// the fold level `params` at `relation_geometry`, emitting
/// `output_witness_len` cells, under a policy with a projected-L2 placement
/// ([`norm_check_work`]): for a projected-L2 level, the prover's norm check
/// over its witness cells, the verifier's transpose evaluation per part, and
/// a second scan of A's setup on a level that shifts its response; for a
/// digit-range level, the prover's range proof over its live digits. Zero
/// without a placement.
pub(crate) fn norm_check_work_elements(
    policy: &PlannerPolicy,
    params: &akita_params::CommittedGroupParams,
    relation_geometry: akita_params::RelationAddressGeometry,
    output_witness_len: usize,
) -> Result<usize, AkitaError> {
    use norm_check_work::*;
    if policy.projected_l2.is_none() {
        return Ok(0);
    }
    let overflow = || AkitaError::InvalidSetup("norm-check work overflow".into());
    let work = match &params.projected_l2 {
        Some(stored) => {
            let domain_vars = relation_geometry.relation_point_variable_count();
            let prover = PROJECTED_LEVEL_FIXED
                + (output_witness_len as u128)
                    .checked_mul(PROJECTED_PER_CELL_MILLI)
                    .ok_or_else(overflow)?
                    / 1000;
            let verifier =
                TRANSPOSE_FIXED + TRANSPOSE_PER_VARIABLE * (domain_vars.saturating_sub(12) as u128);
            let parts = stored.parts.len().max(1) as u128;
            let shifted_scan = if stored.shifts.response {
                let inner = &params.inner().matrix;
                2 * (inner.output_rank() as u128)
                    * (inner.input_width() as u128)
                    * (inner.ring_dimension() as u128)
            } else {
                0
            };
            parts
                .checked_mul(verifier)
                .and_then(|work| work.checked_add(prover))
                .and_then(|work| work.checked_add(shifted_scan))
                .ok_or_else(overflow)?
        }
        None => {
            let basis = 1u128 << params.open().digits.log_basis;
            (output_witness_len as u128)
                .checked_mul(basis)
                .and_then(|work| work.checked_mul(DIGIT_RANGE_PER_DIGIT_BASIS_MILLI))
                .ok_or_else(overflow)?
                / 1000
        }
    };
    usize::try_from(work).map_err(|_| overflow())
}

/// Extension seam: projected L2 norm check (#538). The prover's commitment
/// of the root `params` to its `source_cells` source cells, committed under
/// `source`, under a policy with a projected-L2 placement
/// ([`norm_check_work`]): each cell, decomposed into the root's inner digit
/// planes, multiplied by each of A's rows. A root on wider digits commits
/// fewer planes. A unit one-hot source commits only its nonzero cells, one
/// per chunk, each on one plane; the constants are the dense source's, which
/// no one-hot measurement yet replaces. Zero without a placement.
pub(crate) fn root_commit_work_elements(
    policy: &PlannerPolicy,
    params: &akita_params::CommittedGroupParams,
    source: Option<akita_params::sis::CommittedSourceContract>,
    source_cells: usize,
) -> Result<usize, AkitaError> {
    use norm_check_work::{ROOT_COMMIT_PER_CELL_MILLI, ROOT_COMMIT_PER_PLANE_MILLI};
    if policy.projected_l2.is_none() {
        return Ok(0);
    }
    let inner = params.inner();
    let (cells, planes) = match source.map(|contract| contract.class()) {
        Some(akita_params::sis::CommittedSourceClass::UnitOneHot { source_chunk_size }) => {
            (source_cells / source_chunk_size.max(1), 1)
        }
        _ => (source_cells, inner.digits.num_digits),
    };
    let per_cell = ROOT_COMMIT_PER_PLANE_MILLI * (planes as u128) + ROOT_COMMIT_PER_CELL_MILLI;
    (cells as u128)
        .checked_mul(inner.matrix.output_rank() as u128)
        .and_then(|work| work.checked_mul(per_cell))
        .map(|work| work / 1000)
        .and_then(|work| usize::try_from(work).ok())
        .ok_or_else(|| AkitaError::InvalidSetup("root commit work overflow".into()))
}

/// Extension seam: projected L2 norm check (#538). The verifier's direct
/// scan of a terminal's `natural_field_len` setup field elements on
/// `base_ring_dim` rings ([`direct_setup_scan_work_elements`]) under a policy
/// with a projected-L2 placement; zero without one, whose terminals price no
/// work.
pub(crate) fn projected_terminal_work_elements(
    policy: &PlannerPolicy,
    natural_field_len: usize,
    base_ring_dim: usize,
) -> Result<usize, AkitaError> {
    if policy.projected_l2.is_none() {
        return Ok(0);
    }
    direct_setup_scan_work_elements(natural_field_len, base_ring_dim)
}

use akita_challenges::FoldChallengeDistribution;
use akita_error::AkitaError;
use akita_params::sis::{
    decomposed_s_block_ring_count, num_digits_for_linf_cap, num_digits_inner_for_bound,
    num_digits_open, rounded_up_collision_bound, rounded_up_role_a_inf_norm,
    BalancedSignedDigitFoldPolicy, FoldFailureTarget, FoldWitnessNorms, HonestFoldPolicy,
    HonestFoldSizingQuery, InnerCommitMatrixParams, OpenCommitMatrixParams,
    OuterCommitMatrixParams, ScheduleSisBound,
};
#[cfg(any(test, feature = "test-support"))]
use akita_params::ProjectedL2Levels;
use akita_params::{
    active_setup_field_len, padded_setup_prefix_len, CommitmentRingDims, CommittedGroupParams,
    DecompositionParams, GroupCommitPhaseParams, GroupOpenPhaseParams, OpeningClaimsLayout,
    PolynomialGroupLayout, SegmentBound, TranscriptGrindingCost,
};
#[cfg(all(test, feature = "catalog-gen"))]
use akita_params::{try_extension_opening_reduction_level_bytes, PlannedFoldSchedule};

use crate::{InnerBasisSource, PlannerPolicy};

mod candidate;
mod objective;
mod pareto;
mod projected_offer;
mod relation_transition;
mod setup_score;
mod suffix_dp;
#[cfg(all(test, feature = "catalog-gen"))]
#[path = "test/unpruned_search.rs"]
mod unpruned_search;
pub use akita_params::suffix_opening_layout;
pub(crate) use akita_schedules::planner_support::{
    materialize_candidate_schedule, CandidateFoldStep, CandidateMaterializationCost,
    CandidateTerminalResponse,
};
pub(crate) use candidate::{
    derive_ab_commitment_candidate, derive_fold_candidates, derive_recursive_candidate_views,
    derive_terminal_candidates, projected_draws, projected_root_forms,
    recursive_split_search_domain, AbCommitmentCandidateRequest, CandidateInnerRoute,
    CandidateLayoutGuide, FoldCandidate, FoldCandidatePolicy, PlannerOpeningCandidate,
    ProjectedFormsCache, RecursiveCandidateRequest, RecursiveFoldWork, SetupPrefixLayoutGuide,
    SetupPrefixSearchCache, SplitBoundPolicy,
};
#[cfg(all(test, feature = "catalog-gen"))]
pub(crate) use candidate::{
    derive_unpruned_fold_candidates_for_oracle, derive_unpruned_terminal_candidates_for_oracle,
};
pub(crate) use objective::{select_complete_candidate, CompleteObjectiveBound};
pub(crate) use projected_offer::ProjectedL2Offer;
#[cfg(not(feature = "catalog-gen"))]
pub(crate) use projected_offer::ReplayLevel;
#[cfg(feature = "catalog-gen")]
pub use projected_offer::{ProjectedL2Replay, ReplayLevel, ReplayOpening, ReplayRoot};
pub(crate) use projected_offer::{ResolvedReplay, ResolvedRoot};
#[cfg(feature = "test-support")]
pub use relation_transition::TestRelationModeFilter;
pub(crate) use relation_transition::{
    ReducedTransitionRejection, RelationModeFilter, RelationSearchDomain, RelationTraversalOrder,
};
pub(crate) use setup_score::{level_setup_field_elements, terminal_setup_field_elements};

/// Extension seam: projected L2 norm check (#538). How the search treats the
/// level a policy's placement names: the canonical search offers its
/// projected-L2 forms beside the digit-range ones and keeps the cheaper,
/// and a test-support search requires one, followed by the suffix it names,
/// so a test can prove a projected-L2 level on a shape where it costs more.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ProjectedL2Route {
    #[default]
    Offered,
    #[cfg(any(test, feature = "test-support"))]
    Required(ProjectedL2Suffix),
}

/// The suffix a test-support search plans after the projected-L2 level it
/// requires.
#[cfg(any(test, feature = "test-support"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProjectedL2Suffix {
    /// The cheapest suffix the search finds.
    Searched,
    /// The terminal fold, reading the projected-L2 witness.
    Terminal,
    /// The cheapest suffix with the projected-L2 level on a raw payload, and
    /// so every later level (`CommitmentPayloadPhase::after`). A placement
    /// where no fold may be raw (`CommitmentPayloadPhase::candidate_modes`)
    /// is refused as [`AkitaError::UnsupportedSchedule`].
    Raw,
}

impl ProjectedL2Route {
    /// The level whose projected-L2 form the search requires, ending no
    /// schedule before it: the level of the policy's placement at one level
    /// (`ProjectedL2Levels::At`). A required route under any
    /// other placement is refused before the search
    /// ([`crate::find_schedule_with_required_projected_l2_level`]).
    pub(crate) fn required_level(self, policy: &PlannerPolicy) -> Option<usize> {
        match (self, policy.projected_l2?.levels) {
            (Self::Offered, _) => None,
            #[cfg(any(test, feature = "test-support"))]
            (Self::Required(_), ProjectedL2Levels::At { fold_level, .. }) => Some(fold_level),
            #[cfg(any(test, feature = "test-support"))]
            (Self::Required(_), ProjectedL2Levels::Every) => None,
        }
    }

    /// Whether the search ends every schedule at the terminal right after
    /// the placed level.
    pub(crate) const fn requires_terminal_after_placement(self) -> bool {
        match self {
            Self::Offered => false,
            #[cfg(any(test, feature = "test-support"))]
            Self::Required(suffix) => matches!(suffix, ProjectedL2Suffix::Terminal),
        }
    }

    /// Whether the search plans the placed level on a raw payload alone.
    pub(crate) const fn requires_raw_payload_at_placement(self) -> bool {
        match self {
            Self::Offered => false,
            #[cfg(any(test, feature = "test-support"))]
            Self::Required(suffix) => matches!(suffix, ProjectedL2Suffix::Raw),
        }
    }
}
#[cfg(test)]
pub(crate) use suffix_dp::ProjectedSource;
pub(crate) use suffix_dp::{
    derive_selected_suffix_schedule, ProjectedAncestor, QuerySearch, ScheduleMemo,
    SetupFieldBudget, SuffixCtx, SuffixState, SuffixTopology, MAX_PRECOMMIT_OPENING_PRODUCTS,
};

pub(crate) fn root_inner_basis_source(
    source: akita_params::sis::CommittedSourceContract,
) -> InnerBasisSource {
    match source.class() {
        akita_params::sis::CommittedSourceClass::UnitOneHot { .. } => InnerBasisSource::UnitOneHot,
        akita_params::sis::CommittedSourceClass::BalancedSignedDigit => {
            InnerBasisSource::RawCoefficients {
                log_bound: source.decomposition().log_commit_bound,
            }
        }
    }
}

pub(crate) fn precommitted_groups_support_opening_dimension<'a>(
    profiles: impl IntoIterator<Item = &'a GroupCommitPhaseParams>,
    opening_ring_dimension: usize,
) -> bool {
    profiles.into_iter().all(|profile| {
        profile
            .inner
            .matrix
            .ring_dimension()
            .is_multiple_of(opening_ring_dimension)
    })
}

pub(crate) fn dimension_candidates(
    policy: &PlannerPolicy,
    level: usize,
    ceiling: CommitmentRingDims,
) -> Result<Vec<CommitmentRingDims>, AkitaError> {
    ceiling.validate_role_projection()?;
    let crate::RingDimensionSchedule {
        num_search_levels,
        suffix_dimensions,
        potential_a_dimensions,
        potential_b_dimensions,
        potential_d_dimensions,
    } = policy.ring_dimension_schedule;
    let candidates = if level >= num_search_levels {
        let Some(suffix_ceiling) = suffix_ceiling(suffix_dimensions, ceiling) else {
            return Ok(Vec::new());
        };
        // Extension seam: projected L2 norm check (#538). B and D may keep
        // a narrow dimension (`suffix_ceiling`).
        let role_options = |potential: &'static [usize], suffix: usize, role_ceiling: usize| {
            potential
                .iter()
                .copied()
                .filter(move |&dimension| {
                    akita_params::sis::is_narrow_outer_opening_dimension(dimension)
                        && dimension <= role_ceiling
                })
                .chain((suffix <= role_ceiling).then_some(suffix))
        };
        let mut candidates = Vec::new();
        for &inner in suffix_dimensions
            .iter()
            .take_while(|&&dimension| dimension <= suffix_ceiling.d_a())
        {
            for outer in role_options(potential_b_dimensions, inner, suffix_ceiling.d_b()) {
                for opening in role_options(potential_d_dimensions, inner, suffix_ceiling.d_d()) {
                    candidates.push(CommitmentRingDims {
                        inner,
                        outer,
                        opening,
                    });
                }
            }
        }
        candidates
    } else {
        let mut candidates = Vec::new();
        for &inner in potential_a_dimensions {
            if inner > ceiling.d_a() {
                continue;
            }
            for &outer in potential_b_dimensions {
                if outer > ceiling.d_b() || !inner.is_multiple_of(outer) {
                    continue;
                }
                for &opening in potential_d_dimensions {
                    if opening > ceiling.d_d() || !inner.is_multiple_of(opening) {
                        continue;
                    }
                    candidates.push(CommitmentRingDims {
                        inner,
                        outer,
                        opening,
                    });
                }
            }
        }
        candidates
    };
    Ok(candidates)
}

/// Extension seam: projected L2 norm check (#538). The dimensions of a level
/// whose B also takes the rings `placed_outer` and D the rings
/// `placed_opening`: each A dimension the level's domain admits, with each of
/// B and D at every one of its placed rings that divides `d_A`, above the
/// role's ceiling too, and at every ring of the role's domain (and `d_A`
/// itself at a suffix level) that divides `d_A` and fits the role's
/// ceiling. A level that takes a placed ring above its
/// predecessor's bounds every later level by it
/// (`SuffixState::dimension_ceiling`). Every ring of a placement has a key in
/// the policy's L∞ table, which the level and every later level, whose
/// ceiling the level sets, key B and D in: the policy's own domains fix its
/// table (`validate_ring_dimension_schedule`), and
/// [`akita_params::ProjectedL2Placement::validate`] refuses a narrow ring the
/// table has no key for.
pub(crate) fn placed_dimension_candidates(
    policy: &PlannerPolicy,
    placed_outer: &[usize],
    placed_opening: &[usize],
    level: usize,
    ceiling: CommitmentRingDims,
) -> Vec<CommitmentRingDims> {
    let schedule = policy.ring_dimension_schedule;
    let is_suffix_level = level >= schedule.num_search_levels;
    let (inner_domain, ceiling) = if is_suffix_level {
        let Some(suffix_ceiling) = suffix_ceiling(schedule.suffix_dimensions, ceiling) else {
            return Vec::new();
        };
        (schedule.suffix_dimensions, suffix_ceiling)
    } else {
        (schedule.potential_a_dimensions, ceiling)
    };
    let rings = |inner: usize, role_domain: &[usize], role_ceiling: usize, placed: &[usize]| {
        let mut rings: Vec<usize> = role_domain
            .iter()
            .copied()
            .chain(is_suffix_level.then_some(inner))
            .filter(|&ring| ring <= role_ceiling)
            .chain(placed.iter().copied())
            .filter(|&ring| inner.is_multiple_of(ring))
            .collect();
        rings.sort_unstable();
        rings.dedup();
        rings
    };
    let mut candidates = Vec::new();
    for &inner in inner_domain.iter().filter(|&&inner| inner <= ceiling.d_a()) {
        for outer in rings(
            inner,
            schedule.potential_b_dimensions,
            ceiling.d_b(),
            placed_outer,
        ) {
            for &opening in &rings(
                inner,
                schedule.potential_d_dimensions,
                ceiling.d_d(),
                placed_opening,
            ) {
                candidates.push(CommitmentRingDims {
                    inner,
                    outer,
                    opening,
                });
            }
        }
    }
    candidates
}

/// Extension seam: projected L2 norm check (#538). Whether the prover admits
/// `params` as nonterminal fold `level` reading the witness `predecessor`
/// names: the fold itself and, after another fold, its commitment of that
/// fold's witness, as the assembled schedule's admission checks them
/// ([`akita_params::FoldSchedule::validate_fold_response_capacity`]).
pub(crate) fn prover_admits_fold_reading(
    level: usize,
    params: &CommittedGroupParams,
    predecessor: akita_params::FoldPredecessor,
    extension_degree: usize,
) -> Result<bool, AkitaError> {
    let read = match predecessor {
        akita_params::FoldPredecessor::Level(witness) => {
            let producer = level
                .checked_sub(1)
                .ok_or_else(|| AkitaError::Internal("the root reads no fold's witness".into()))?;
            Some((producer, witness))
        }
        akita_params::FoldPredecessor::Root | akita_params::FoldPredecessor::Unplanned => None,
    };
    let capacity = &akita_params::PROVER_CAPACITY;
    match capacity
        .admit_fold(level, params, predecessor)
        .and_then(|_| {
            read.map_or(Ok(()), |(producer, witness)| {
                capacity.admit_witness_reader(
                    producer,
                    witness,
                    akita_params::FoldSuccessor::Recursive(params),
                    extension_degree,
                )
            })
        }) {
        Ok(()) => Ok(true),
        Err(AkitaError::UnsupportedSchedule(_)) => Ok(false),
        Err(error) => Err(error),
    }
}

pub(crate) fn initial_dimension_ceiling(
    policy: &PlannerPolicy,
) -> Result<CommitmentRingDims, AkitaError> {
    let crate::RingDimensionSchedule {
        potential_a_dimensions,
        potential_b_dimensions,
        potential_d_dimensions,
        ..
    } = policy.ring_dimension_schedule;
    let widest = |domain: &[usize], role: &str| {
        domain
            .iter()
            .copied()
            .max()
            .ok_or_else(|| AkitaError::InvalidSetup(format!("adaptive {role} domain is empty")))
    };
    Ok(CommitmentRingDims {
        inner: potential_a_dimensions
            .last()
            .copied()
            .ok_or_else(|| AkitaError::InvalidSetup("adaptive A domain is empty".into()))?,
        outer: widest(potential_b_dimensions, "B")?,
        opening: widest(potential_d_dimensions, "D")?,
    })
}

/// Extension seam: projected L2 norm check (#538).
///
/// The role ceilings that decide a suffix level's candidates.
///
/// A suffix level pairs one suffix dimension for A with, for B and D each,
/// the same dimension or a narrow one
/// ([`akita_params::sis::is_narrow_outer_opening_dimension`]). A narrow ceiling
/// therefore bounds only its own role and stays as it is; A and every other
/// ceiling collapse to the largest suffix dimension all three admit, so two
/// states with the same candidates share one memo entry. `None` when no
/// suffix dimension fits.
pub(crate) fn suffix_ceiling(
    suffix_dimensions: &[usize],
    ceiling: CommitmentRingDims,
) -> Option<CommitmentRingDims> {
    let role_ceiling = [ceiling.d_b(), ceiling.d_d()]
        .into_iter()
        .filter(|&dimension| !akita_params::sis::is_narrow_outer_opening_dimension(dimension))
        .fold(ceiling.d_a(), usize::min);
    let suffix = suffix_dimensions
        .iter()
        .rev()
        .copied()
        .find(|&dimension| dimension <= role_ceiling)?;
    let role = |dimension: usize| {
        if akita_params::sis::is_narrow_outer_opening_dimension(dimension) {
            dimension
        } else {
            suffix
        }
    };
    Some(CommitmentRingDims {
        inner: suffix,
        outer: role(ceiling.d_b()),
        opening: role(ceiling.d_d()),
    })
}

#[cfg(all(test, feature = "catalog-gen"))]
pub(crate) const ADAPTIVE_SUFFIX_RING_DIMENSION: usize = 64;

/// Explicit A/B/D tuples used to construct adaptive planner test domains.
#[cfg(test)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RingDimensionSearchDomain {
    candidates: Vec<CommitmentRingDims>,
}

#[cfg(test)]
impl RingDimensionSearchDomain {
    /// Construct and canonicalize a non-empty dimension domain.
    ///
    /// Every tuple must satisfy the schedule-local A-carrier invariant.
    pub(crate) fn new(
        candidates: impl IntoIterator<Item = CommitmentRingDims>,
    ) -> Result<Self, AkitaError> {
        let mut candidates = candidates.into_iter().collect::<Vec<_>>();
        candidates.sort_by_key(|dims| (dims.d_a(), dims.d_b(), dims.d_d()));
        candidates.dedup();
        if candidates.is_empty() {
            return Err(AkitaError::InvalidSetup(
                "ring-dimension search domain must be nonempty".into(),
            ));
        }
        for dims in &candidates {
            dims.validate_role_projection()?;
        }
        Ok(Self { candidates })
    }

    /// Canonically ordered admitted A/B/D tuples.
    pub(crate) fn candidates(&self) -> &[CommitmentRingDims] {
        &self.candidates
    }
}

#[cfg(all(test, feature = "catalog-gen"))]
fn componentwise_dimensions_at_most(
    dimensions: CommitmentRingDims,
    ceiling: CommitmentRingDims,
) -> bool {
    dimensions.d_a() <= ceiling.d_a()
        && dimensions.d_b() <= ceiling.d_b()
        && dimensions.d_d() <= ceiling.d_d()
}

#[derive(Clone, Debug, Default)]
pub(crate) struct CandidateFoldChain {
    head: Option<Arc<CandidateFoldNode>>,
    len: usize,
}

#[derive(Debug)]
struct CandidateFoldNode {
    step: CandidateFoldStep,
    tail: Option<Arc<CandidateFoldNode>>,
}

struct CandidateFoldIter<'a> {
    next: Option<&'a CandidateFoldNode>,
    remaining: usize,
}

struct CandidateFoldPartsIter<'a> {
    first: Option<&'a CandidateFoldStep>,
    suffix: CandidateFoldIter<'a>,
    remaining: usize,
}

impl<'a> Iterator for CandidateFoldPartsIter<'a> {
    type Item = &'a CandidateFoldStep;

    fn next(&mut self) -> Option<Self::Item> {
        let step = self.first.take().or_else(|| self.suffix.next())?;
        self.remaining -= 1;
        Some(step)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl ExactSizeIterator for CandidateFoldPartsIter<'_> {}

impl<'a> Iterator for CandidateFoldIter<'a> {
    type Item = &'a CandidateFoldStep;

    fn next(&mut self) -> Option<Self::Item> {
        let node = self.next?;
        self.next = node.tail.as_deref();
        self.remaining -= 1;
        Some(&node.step)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl ExactSizeIterator for CandidateFoldIter<'_> {}

impl CandidateFoldChain {
    pub(crate) fn is_empty(&self) -> bool {
        self.head.is_none()
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn first(&self) -> Option<&CandidateFoldStep> {
        self.head.as_deref().map(|node| &node.step)
    }

    #[cfg(all(test, feature = "catalog-gen"))]
    fn iter(&self) -> impl ExactSizeIterator<Item = &CandidateFoldStep> {
        CandidateFoldIter {
            next: self.head.as_deref(),
            remaining: self.len,
        }
    }

    fn iter_with_prefix<'a>(
        &'a self,
        first: Option<&'a CandidateFoldStep>,
    ) -> impl ExactSizeIterator<Item = &'a CandidateFoldStep> {
        CandidateFoldPartsIter {
            first,
            suffix: CandidateFoldIter {
                next: self.head.as_deref(),
                remaining: self.len,
            },
            remaining: self.len + usize::from(first.is_some()),
        }
    }

    pub(crate) fn prepend(&self, step: CandidateFoldStep) -> Self {
        Self {
            head: Some(Arc::new(CandidateFoldNode {
                step,
                tail: self.head.clone(),
            })),
            len: self.len + 1,
        }
    }

    pub(crate) fn to_vec(&self) -> Vec<CandidateFoldStep> {
        let mut folds = Vec::with_capacity(self.len);
        let mut node = self.head.as_deref();
        while let Some(current) = node {
            folds.push(current.step.clone());
            node = current.tail.as_deref();
        }
        folds
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ScheduleCandidate {
    pub(crate) first_direct_setup_field_len: Option<NonZeroUsize>,
    pub(crate) first_direct_output_witness_len: usize,
    pub(crate) cost: ProofCost,
    pub(crate) setup_field_elements: usize,
    pub(crate) folds: CandidateFoldChain,
    pub(crate) terminal: Arc<CandidateTerminalResponse>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ProofCost {
    payload_bytes: usize,
    nonce_bytes: usize,
    nonce_bits: usize,
    expanded_query_count: u64,
    work_elements: u128,
}

impl ProofCost {
    pub(crate) fn new(
        payload_bytes: usize,
        nonce_bytes: usize,
        expanded_query_count: u64,
        work_elements: u128,
    ) -> Result<Self, AkitaError> {
        let cost = Self {
            payload_bytes,
            nonce_bytes,
            nonce_bits: 0,
            expanded_query_count,
            work_elements,
        };
        cost.validate_objective()?;
        Ok(cost)
    }

    pub(crate) fn proof_bytes(self) -> usize {
        self.checked_proof_bytes()
            .expect("validated native proof cost")
    }

    pub(crate) fn exact_score(self) -> u128 {
        self.checked_exact_score()
            .expect("validated additive proof-and-work cost")
    }

    pub(crate) fn checked_prepend(
        self,
        payload_bytes: usize,
        nonce_bytes: usize,
        nonce_bits: usize,
        expanded_query_count: u64,
        work_elements: usize,
    ) -> Result<Self, AkitaError> {
        let payload_bytes = self
            .payload_bytes
            .checked_add(payload_bytes)
            .ok_or_else(|| AkitaError::InvalidSetup("suffix proof payload overflow".into()))?;
        let nonce_bits = self.nonce_bits.checked_add(nonce_bits).ok_or_else(|| {
            AkitaError::InvalidSetup("candidate nonce bit length overflow".into())
        })?;
        let nonce_bytes = self
            .nonce_bytes
            .checked_add(nonce_bytes)
            .ok_or_else(|| AkitaError::InvalidSetup("native nonce byte length overflow".into()))?;
        let expanded_query_count = self
            .expanded_query_count
            .checked_add(expanded_query_count)
            .ok_or_else(|| AkitaError::InvalidSetup("candidate query count overflow".into()))?;
        let work_elements = self
            .work_elements
            .checked_add(work_elements as u128)
            .ok_or_else(|| AkitaError::InvalidSetup("candidate work overflow".into()))?;
        let cost = Self {
            payload_bytes,
            nonce_bytes,
            nonce_bits,
            expanded_query_count,
            work_elements,
        };
        cost.validate_objective()?;
        Ok(cost)
    }

    pub(crate) fn grinding_cost(self) -> TranscriptGrindingCost {
        TranscriptGrindingCost {
            total_nonce_bits: self.nonce_bits,
            nonce_max_bytes: self.nonce_bytes,
            expanded_query_count: self.expanded_query_count,
        }
    }

    pub(crate) const fn expanded_query_count(self) -> u64 {
        self.expanded_query_count
    }

    pub(crate) const fn fits_query_limit(self) -> bool {
        self.expanded_query_count < akita_params::TRANSCRIPT_GRINDING_QUERY_LIMIT
    }

    pub(crate) fn never_worse(self, other: Self) -> bool {
        (self.exact_score(), self.proof_bytes()) <= (other.exact_score(), other.proof_bytes())
    }

    pub(crate) fn strictly_better(self, other: Self) -> bool {
        (self.exact_score(), self.proof_bytes()) < (other.exact_score(), other.proof_bytes())
    }

    fn validate_objective(self) -> Result<(), AkitaError> {
        self.checked_exact_score()
            .ok_or_else(|| AkitaError::InvalidSetup("candidate objective overflow".into()))?;
        Ok(())
    }

    fn checked_exact_score(self) -> Option<u128> {
        (self.checked_proof_bytes()? as u128)
            .checked_mul(WORK_ELEMENTS_PER_OBJECTIVE_BYTE)?
            .checked_add(self.work_elements)
    }

    fn checked_proof_bytes(self) -> Option<usize> {
        self.payload_bytes.checked_add(self.nonce_bytes)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub(crate) struct SetupPrefixCapacity(usize);

impl SetupPrefixCapacity {
    pub(crate) const MAX: Self = Self(usize::MAX);

    pub(crate) fn for_natural_len(natural_len: usize) -> Self {
        Self(padded_setup_prefix_len(natural_len))
    }

    pub(crate) const fn field_elements(self) -> usize {
        self.0
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct CandidateMetrics {
    pub(crate) first_direct_setup_capacity: SetupPrefixCapacity,
    pub(crate) first_direct_output_witness_len: usize,
    pub(crate) cost: ProofCost,
    pub(crate) setup_field_elements: usize,
}

impl CandidateMetrics {
    pub(crate) fn proof_bytes(self) -> usize {
        self.cost.proof_bytes()
    }
}

impl ScheduleCandidate {
    pub(crate) fn first_fold_params(&self) -> Option<&CommittedGroupParams> {
        self.folds.first().map(|fold| fold.params.as_ref())
    }

    pub(crate) fn metrics(&self) -> CandidateMetrics {
        CandidateMetrics {
            first_direct_setup_capacity: self
                .first_direct_setup_field_len
                .map_or(SetupPrefixCapacity::MAX, |natural_len| {
                    SetupPrefixCapacity::for_natural_len(natural_len.get())
                }),
            first_direct_output_witness_len: self.first_direct_output_witness_len,
            cost: self.cost,
            setup_field_elements: self.setup_field_elements,
        }
    }
}

/// Tie-break descriptor of a candidate, built from its terminal as derived,
/// before `FoldSchedule::fix_terminal_coeff_width`: every candidate is ranked
/// by its `I16` form.
pub(crate) fn candidate_schedule_descriptor_bytes(
    first_fold: Option<&CandidateFoldStep>,
    suffix_folds: &CandidateFoldChain,
    terminal: &akita_params::TerminalFoldParams,
    diagnostics: Option<&crate::diagnostics::PlannerDiagnostics>,
) -> Result<Vec<u8>, AkitaError> {
    let started = diagnostics.map(|_| std::time::Instant::now());
    let result = (|| {
        let fold_count = suffix_folds.len() + usize::from(first_fold.is_some());
        if fold_count == 0 {
            return Ok(terminal.canonical_descriptor_bytes());
        }
        let folds = || suffix_folds.iter_with_prefix(first_fold);
        let carrier_prefix_len = fold_count.min(2);
        let mut bytes = Vec::new();
        bytes.push(carrier_prefix_len as u8);
        bytes.extend(
            folds()
                .take(carrier_prefix_len)
                .map(|fold| fold.params.payload_mode.tag()),
        );
        let descriptor_steps =
            folds()
                .enumerate()
                .map(|(index, fold)| akita_params::FoldScheduleDescriptorStep {
                    params: &fold.params,
                    payload_mode: if index < carrier_prefix_len {
                        akita_params::CommitmentPayloadMode::Compressed
                    } else {
                        fold.params.payload_mode
                    },
                    input_witness_len: fold.input_witness_len,
                    output_witness_len: fold.output_witness_len,
                });
        akita_params::FoldSchedule::append_descriptor_bytes_from_steps(
            &mut bytes,
            descriptor_steps,
            terminal,
        )?;
        Ok(bytes)
    })();
    if let (Some(diagnostics), Some(started)) = (diagnostics, started) {
        diagnostics.record_descriptor(started.elapsed());
    }
    result
}

/// Stage-1 sparse-challenge closure shared by the planner entry points.
pub(crate) type RingChallengeConfigFn<'a> =
    &'a dyn Fn(usize) -> Result<akita_challenges::FoldChallengeDistribution, AkitaError>;

pub(crate) type LayoutCandidateScore = (usize, usize, usize, usize);

/// Retain the root slices that reach the smallest padded first-direct setup.
///
/// Under [`crate::SelectionPolicyId::MinFirstDirectSetupThenExactProofAndWorkV5`]
/// the root is the first direct edge, so its padded setup capacity is the
/// leading objective coordinate and a root slice with a larger capacity can
/// never win. Equal-capacity slices can still differ in proof size or the
/// complete descriptor, so all of them are kept.
///
/// No other level or objective admits this pruning. A recursive fold's setup
/// enters the V5 objective only as a tie-breaker after proof bytes and work,
/// and the V6 envelope is the maximum over every level, so another level can
/// tie it while a larger-setup slice wins on proof bytes.
pub(crate) fn prune_root_slices_by_first_direct_setup(
    policy: &PlannerPolicy,
    opening_layout: &OpeningClaimsLayout,
    candidates: Vec<CommittedGroupParams>,
) -> Result<Vec<CommittedGroupParams>, AkitaError> {
    if candidates.len() <= 1
        || policy.selection_policy
            != crate::SelectionPolicyId::MinFirstDirectSetupThenExactProofAndWorkV5
    {
        return Ok(candidates);
    }
    let mut best_setup = None;
    let mut retained = Vec::new();
    for params in candidates {
        let setup_score = padded_setup_prefix_len(active_setup_field_len(&params, opening_layout)?);
        match best_setup.map(|best| setup_score.cmp(&best)) {
            None | Some(std::cmp::Ordering::Less) => {
                best_setup = Some(setup_score);
                retained.clear();
                retained.push(params);
            }
            Some(std::cmp::Ordering::Equal) => retained.push(params),
            Some(std::cmp::Ordering::Greater) => {}
        }
    }
    Ok(retained)
}

/// Combine exact physical width, challenge work, chunk evaluator work,
/// and load imbalance when comparing `M` candidates. All terms count ring or
/// scalar work units; exact physical width remains an explicit tie-breaker.
pub(crate) fn layout_candidate_score(
    physical_width: usize,
    num_live_blocks: usize,
    num_chunks: usize,
) -> Result<LayoutCandidateScore, AkitaError> {
    if num_live_blocks == 0
        || num_chunks == 0
        || num_chunks > akita_params::MAX_WITNESS_CHUNKS
        || !num_chunks.is_power_of_two()
    {
        return Err(AkitaError::InvalidSetup(
            "layout candidate chunk geometry is malformed".to_string(),
        ));
    }
    let challenge_work = num_live_blocks;
    let chunk_work = num_live_blocks;
    // Canonical proportional partitioning gives every chunk either
    // `floor(blocks / chunks)` or `ceil(blocks / chunks)` blocks.
    let imbalance = usize::from(!num_live_blocks.is_multiple_of(num_chunks));
    let combined = physical_width
        .checked_add(challenge_work)
        .and_then(|cost| cost.checked_add(chunk_work))
        .and_then(|cost| cost.checked_add(imbalance))
        .ok_or_else(|| AkitaError::InvalidSetup("layout candidate score overflow".to_string()))?;
    Ok((combined, physical_width, chunk_work, imbalance))
}

#[cfg(test)]
#[path = "test/schedule_params.rs"]
mod tests;

#[cfg(all(test, feature = "catalog-gen"))]
#[path = "test/adaptive_dimensions.rs"]
mod adaptive_dimension_tests;

#[cfg(all(test, feature = "catalog-gen"))]
#[path = "test/adaptive_search.rs"]
mod adaptive_search_tests;

pub(crate) use akita_params::{RelationCandidateTopology, RingRelationPhase};
