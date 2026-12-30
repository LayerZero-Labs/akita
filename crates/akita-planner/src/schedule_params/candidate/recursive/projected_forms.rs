//! Extension seam: projected L2 norm check (#538). The projected-L2 forms of
//! the levels one schedule search plans, each derived once at a level that
//! does not read a projected-L2 witness.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use akita_error::AkitaError;
use akita_params::{CommitmentPayloadMode, CommitmentRingDims, WitnessChunkShape};

use super::projected::eligibility;
use super::{
    derive_projected_forms, FoldCandidate, PlannerOpeningCandidate, RecursiveCandidateRequest,
    RecursiveFoldWork, RelationSearchDomain, RelationTraversalOrder,
};
use crate::InnerBasisSource;

/// The most the cache holds, counting each request once and each of its
/// forms once; past it, the earliest requests' forms are dropped first. On
/// x86-64 a request's key takes 176 bytes, held once behind an `Arc`, and
/// shares its chunk shape with the suffix memo; a form takes 464 bytes plus
/// its parameters' heap. The keys of a full cache, with the map's and the
/// queue's slots, take about 140 MiB. A key keeps its chunk shape alive after
/// the suffix memo evicts the state that planned it; only a multi-chunk level
/// under a placement keys one, so at most `2^19` shapes stay alive, 800 bytes
/// each with the `Arc`'s counts: 400 MiB.
const MAX_CACHED_WEIGHT: usize = 1 << 19;

/// Which of a level's projected-L2 forms a search derives. The two differ
/// only at a level reading a projected-L2 witness, whose planned forms may
/// lengthen it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ProjectedFormScope {
    /// The forms the search plans
    /// ([`projected_level_candidates`](super::projected::projected_level_candidates)).
    Planned,
    /// The planned forms whose next witness contracts, derived with the
    /// refusals that drop the others before they are priced
    /// ([`contracting_level_candidates`](super::projected::contracting_level_candidates)):
    /// the forms a beam rollout prices first.
    Contracting,
}

/// What the projected-L2 forms of an eligible level read of its request, and
/// the relation modes searched. No form reads the request's source moment
/// (`projected_forms_do_not_read_the_source_moment` pins it). Only
/// [`eligibility`], which the cache runs first, reads whether a projected-L2
/// level precedes the level, and an eligible level has no layout guide. The
/// policy is the search's own, and so is the offer of every request entered:
/// a request offered no forms is refused first. The chunk shape is the suffix
/// memo's own. A level entered does not read a projected-L2 witness, so its
/// forms are the same in each [`ProjectedFormScope`].
#[derive(PartialEq, Eq, Hash)]
struct ProjectedFormsKey {
    payload_mode: CommitmentPayloadMode,
    opening: PlannerOpeningCandidate,
    dimensions: CommitmentRingDims,
    current_witness_len: usize,
    input_chunks: Option<Arc<WitnessChunkShape>>,
    source: InnerBasisSource,
    log_basis_inner: u32,
    log_basis_open: u32,
    fold_level: usize,
    relation_traversal_order: RelationTraversalOrder,
    relation_domain: RelationSearchDomain,
}

impl ProjectedFormsKey {
    fn of(request: &RecursiveCandidateRequest<'_>, relation_domain: RelationSearchDomain) -> Self {
        let RecursiveCandidateRequest {
            policy: _,
            payload_mode,
            opening,
            dimensions,
            current_witness_len,
            input_chunks,
            source,
            log_basis_inner,
            log_basis_open,
            fold_level,
            source_moment: _,
            relation_traversal_order,
            projected_ancestor: _,
            projected_l2_offer: _,
            guide: _,
        } = *request;
        Self {
            payload_mode,
            opening,
            dimensions,
            current_witness_len,
            input_chunks: input_chunks.cloned(),
            source,
            log_basis_inner,
            log_basis_open,
            fold_level,
            relation_traversal_order,
            relation_domain,
        }
    }
}

/// The projected-L2 forms of each eligible request one schedule search has
/// planned ([`derive_projected_forms`]), so states that differ only in what
/// the forms do not read, such as their source moment or topology, share
/// them. A request [`eligibility`] refuses is never entered, so a search
/// without a placement leaves the cache empty, and neither is a level reading
/// a projected-L2 witness ([`ProjectedFormsCache::forms`]). Each key is
/// stored once, for the map and the eviction order.
#[derive(Default)]
pub(crate) struct ProjectedFormsCache {
    entries: HashMap<Arc<ProjectedFormsKey>, Vec<FoldCandidate>>,
    insertion_order: VecDeque<Arc<ProjectedFormsKey>>,
    weight: usize,
}

impl ProjectedFormsCache {
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    /// The projected-L2 forms in `scope` of `request` under fold work
    /// `work`: none for a level [`eligibility`] refuses, and, for a level
    /// reading a projected-L2 witness, derived without being kept.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`derive_projected_forms`].
    pub(crate) fn forms(
        &mut self,
        request: &RecursiveCandidateRequest<'_>,
        work: &RecursiveFoldWork<'_>,
        scope: ProjectedFormScope,
    ) -> Result<Vec<FoldCandidate>, AkitaError> {
        let Ok(level) = eligibility(request, work) else {
            return Ok(Vec::new());
        };
        // A level reading a projected-L2 witness would key that witness's
        // exact bound and energy, and its lookups do not hit: none of 33,248
        // in `an_every_level_placement_never_worsens_the_objective`.
        if level.reads_projected_witness() {
            return derive_projected_forms(request, &level, scope);
        }
        let key = ProjectedFormsKey::of(request, level.relation_domain);
        if let Some(forms) = self.entries.get(&key) {
            return Ok(forms.clone());
        }
        let forms = derive_projected_forms(request, &level, scope)?;
        self.weight += 1 + forms.len();
        let key = Arc::new(key);
        self.entries.insert(Arc::clone(&key), forms.clone());
        self.insertion_order.push_back(key);
        while self.weight > MAX_CACHED_WEIGHT {
            let Some(oldest) = self.insertion_order.pop_front() else {
                break;
            };
            if let Some(evicted) = self.entries.remove(&oldest) {
                self.weight -= 1 + evicted.len();
            }
        }
        Ok(forms)
    }
}
