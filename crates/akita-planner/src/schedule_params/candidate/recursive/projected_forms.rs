//! Extension seam: projected L2 norm check (#538). The projected-L2 forms of
//! the levels one schedule search plans, each derived once.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use akita_error::AkitaError;
use akita_params::{AttemptMargin, CommitmentPayloadMode, CommitmentRingDims, WitnessChunkShape};

use super::projected::eligibility;
use super::{
    derive_projected_forms, FoldCandidate, PlannerOpeningCandidate, RecursiveCandidateRequest,
    RecursiveFoldWork, RelationSearchDomain, RelationTraversalOrder,
};
use crate::InnerBasisSource;

/// The most the cache holds, counting each request once and each of its
/// forms once; past it, the earliest requests' forms are dropped first. The
/// every-level search of `fp128_onehot_projected_l2` at `2^30`, which fills
/// it, peaks at about 2.3 GiB resident on x86-64; half the weight takes it
/// about 10% longer.
const MAX_CACHED_WEIGHT: usize = 1 << 20;

/// What the projected-L2 forms of an eligible level read of its request, and
/// the relation modes searched. No form reads the request's source moment
/// (`projected_forms_do_not_read_the_source_moment` pins it). Only
/// [`eligibility`], which the cache runs first, reads whether a projected-L2
/// level precedes the level, and an eligible level has no layout guide. The
/// policy and the offer are the search's own, fixed for one cache. The chunk
/// shape is the suffix memo's own. The fold level is the level the forms are
/// derived at ([`derivation_level`]), which levels past the first two share.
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
/// without a placement leaves the cache empty. A level reading a projected-L2
/// witness keys that witness's bound and energy (the request's source),
/// which the every-level search rounds so its states share forms
/// (`ProjectedSource::rounded_up`). Each key is stored once, for the map and
/// the eviction order.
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

    /// The projected-L2 forms of `request` under fold work `work`: none for
    /// a level [`eligibility`] refuses.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`derive_projected_forms`].
    pub(crate) fn forms(
        &mut self,
        request: &RecursiveCandidateRequest<'_>,
        work: &RecursiveFoldWork<'_>,
    ) -> Result<Vec<FoldCandidate>, AkitaError> {
        let Ok(level) = eligibility(request, work) else {
            return Ok(Vec::new());
        };
        let derivation_request = RecursiveCandidateRequest {
            fold_level: derivation_level(request.policy, request.fold_level),
            ..*request
        };
        let key = ProjectedFormsKey::of(&derivation_request, level.relation_domain);
        let forms = match self.entries.get(&key) {
            Some(forms) => forms.clone(),
            None => {
                let forms = derive_projected_forms(&derivation_request, &level)?;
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
                forms
            }
        };
        if derivation_request.fold_level == request.fold_level {
            return Ok(forms);
        }
        // A form derived at an earlier level passed its pool-exhaustion
        // check there; at this level the terminal reads its witness one or
        // more levels later ([`super::projected`]'s level check).
        let mut admitted = Vec::with_capacity(forms.len());
        for form in forms {
            let Some(loss) = form.params.projected_attempt_loss()? else {
                return Err(AkitaError::Internal(
                    "a projected-L2 form without an attempt loss".into(),
                ));
            };
            if AttemptMargin::horizon(loss) >= request.fold_level + 2 {
                admitted.push(form);
            }
        }
        Ok(admitted)
    }
}

/// The fold level the projected-L2 forms of a level at `fold_level` are
/// derived at: the forms read the level only through whether it is the root,
/// whether it may slice B (below level 2,
/// `CommitmentSliceCount::validate_for_commitment`), its witness chunking and
/// the pool-exhaustion check, which needs `fold_level + 2` levels of
/// horizon. So a level past 2 with level 2's chunking takes level 2's forms,
/// those whose horizon reaches its own level ([`ProjectedFormsCache::forms`]).
fn derivation_level(policy: &crate::PlannerPolicy, fold_level: usize) -> usize {
    let shared = fold_level.min(2);
    if policy.chunks_at_level(shared) == policy.chunks_at_level(fold_level)
        && policy.witness_chunk_at_level(shared) == policy.witness_chunk_at_level(fold_level)
    {
        shared
    } else {
        fold_level
    }
}
