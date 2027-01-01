use std::cell::OnceCell;

use akita_error::AkitaError;
use akita_params::{active_setup_field_len, OpeningClaimsLayout};

use crate::schedule_params::{level_setup_field_elements, pareto};

type LevelFrontierEntry = (
    [usize; 7],
    Option<u128>,
    OnceCell<Vec<u8>>,
    super::PlannedFoldCandidate,
);

/// `candidates` without those another dominates. `every_level_policy` is the
/// policy of the every-level search, whose projected-L2 forms are also compared by
/// their child states ([`successor_dominates`]).
pub(super) fn level_candidates(
    opening_layout: &OpeningClaimsLayout,
    incoming_chunk_padding: bool,
    candidates: Vec<super::PlannedFoldCandidate>,
    every_level_policy: Option<&crate::PlannerPolicy>,
) -> Result<Vec<super::PlannedFoldCandidate>, AkitaError> {
    let mut frontier: Vec<LevelFrontierEntry> = Vec::new();
    // The dominance closure cannot return an error; the first one a form's
    // level bytes raise is kept and returned once its insertion ends.
    let first_error: std::cell::RefCell<Option<AkitaError>> = std::cell::RefCell::new(None);
    let level_bytes = |loss: &Option<u128>, candidate: &super::PlannedFoldCandidate| {
        let policy = every_level_policy.filter(|_| loss.is_some())?;
        match projected_level_bytes(policy, candidate) {
            Ok(bytes) => Some(bytes),
            Err(error) => {
                first_error.borrow_mut().get_or_insert(error);
                None
            }
        }
    };
    for candidate in candidates {
        let params = &candidate.params;
        let outer_payload_coeffs = params.outer_payload_geometry()?.transmitted_coefficients();
        let coords = [
            akita_params::padded_setup_prefix_len(active_setup_field_len(params, opening_layout)?),
            level_setup_field_elements(params)?,
            outer_payload_coeffs,
            params
                .outer()
                .matrix
                .output_rank()
                .checked_mul(params.role_dims().d_b())
                .ok_or_else(|| AkitaError::InvalidSetup("B output dimension overflow".into()))?,
            params
                .open()
                .matrix
                .output_rank()
                .checked_mul(params.role_dims().d_d())
                .ok_or_else(|| AkitaError::InvalidSetup("D output dimension overflow".into()))?,
            candidate.opening_reduction_bytes,
            // The fold proof of work grows with the level's live challenges,
            // which the coordinates above do not see. The objective pays its
            // nonce bytes, so wider nonces of the same byte length tie.
            candidate.fold_cost.nonce_max_bytes(),
        ];
        // The coordinates do not price a projected-L2 level's messages, whose
        // caps scale with the draw's `κ₂²`. Two projected-L2 forms are
        // compared only at the same per-attempt loss, which separates the
        // draws a level offers; their child states keep the loss only as its
        // pool-exhaustion horizon (`ProjectedAncestor::horizon`). The
        // every-level search, which also compares their child states, adds
        // the messages' bytes ([`projected_level_bytes`]), derived only for a
        // pair whose other coordinates already dominate; an error deriving
        // them fails the prune.
        let projected_loss = match params.projected_l2 {
            Some(_) => Some(params.projected_attempt_loss()?.ok_or_else(|| {
                AkitaError::Internal("a projected-L2 candidate without an attempt loss".into())
            })?),
            None => None,
        };
        let descriptor = OnceCell::new();
        pareto::insert(
            &mut frontier,
            (coords, projected_loss, descriptor, candidate),
            |(best, best_loss, best_descriptor, best_candidate),
             (candidate, candidate_loss, candidate_descriptor, candidate_entry)| {
                best_candidate.params.payload_mode == candidate_entry.params.payload_mode
                    && best_candidate.params.ring_relation_mode
                        == candidate_entry.params.ring_relation_mode
                    && best_candidate.params.role_dims() == candidate_entry.params.role_dims()
                    && matches!(
                        best_candidate.params.opening_method(),
                        akita_params::OpeningMethod::SubringCoefficientPacking { .. }
                    ) == matches!(
                        candidate_entry.params.opening_method(),
                        akita_params::OpeningMethod::SubringCoefficientPacking { .. }
                    )
                    && std::mem::discriminant(
                        &best_candidate.params.inner().matrix.security_route(),
                    ) == std::mem::discriminant(
                        &candidate_entry.params.inner().matrix.security_route(),
                    )
                    // The consumer's block width affects its predecessor's
                    // padded output even when this consumer has one owner.
                    && (!incoming_chunk_padding
                        || best_candidate.params.blocks().positions_per_block
                            == candidate_entry.params.blocks().positions_per_block)
                    && (best_candidate.params.witness_chunk.num_chunks == 1
                        || (best_candidate.params.blocks().positions_per_block
                            == candidate_entry.params.blocks().positions_per_block
                            && best_candidate.chunk_shape == candidate_entry.chunk_shape))
                    && best_candidate.next_source_moment == candidate_entry.next_source_moment
                    && best_loss == candidate_loss
                    && pareto::canonical_dominates(best, &(), candidate, &())
                    && successor_dominates(
                        (best_candidate, &|| level_bytes(best_loss, best_candidate)),
                        (candidate_entry, &|| level_bytes(candidate_loss, candidate_entry)),
                    )
                    && (best_candidate.next_projected != candidate_entry.next_projected
                        || best_candidate.next_witness_len != candidate_entry.next_witness_len
                        || {
                        // Descriptors only break exact coordinate ties. Cache
                        // them on demand; unequal costs need no serialization.
                        let (best_descriptor, candidate_descriptor): (&[u8], &[u8]) =
                            if best == candidate {
                                (
                                    best_descriptor.get_or_init(|| {
                                        best_candidate.params.canonical_descriptor_bytes()
                                    }),
                                    candidate_descriptor.get_or_init(|| {
                                        candidate_entry.params.canonical_descriptor_bytes()
                                    }),
                                )
                            } else {
                                (&[], &[])
                            };
                        pareto::canonical_dominates(
                            best,
                            best_descriptor,
                            candidate,
                            candidate_descriptor,
                        )
                    })
            },
        );
        if let Some(error) = first_error.borrow_mut().take() {
            return Err(error);
        }
    }
    Ok(frontier
        .into_iter()
        .map(|(_, _, _, candidate)| candidate)
        .collect())
}

/// Extension seam: projected L2 norm check (#538). Whether `best`'s child
/// state is at least as good as `candidate`'s for every suffix: the same
/// witness length and projected-L2 ancestor, or, between two projected-L2
/// forms of the every-level search (each with its
/// [`projected_level_bytes`]), a witness no longer and no larger in bound
/// or energy, with a pool-exhaustion horizon no shorter, from a level whose
/// own bytes are no more. The second is a heuristic of that search, which
/// would otherwise keep a child state for nearly every form of a level: a
/// shorter witness of smaller bounds is assumed to cost no more to fold or
/// to end. Its bytes keep a form whose smaller witness costs a larger
/// message, such as a wider response radix, from displacing one whose
/// message is smaller. The exact search of the shape it selects sizes every
/// level again (`find_schedule_in_relation_order`).
fn successor_dominates(
    (best, best_bytes): (&super::PlannedFoldCandidate, &dyn Fn() -> Option<usize>),
    (candidate, candidate_bytes): (&super::PlannedFoldCandidate, &dyn Fn() -> Option<usize>),
) -> bool {
    let exact = || {
        best.next_projected == candidate.next_projected
            && best.next_witness_len == candidate.next_witness_len
    };
    let (Some(best_ancestor), Some(candidate_ancestor)) =
        (best.next_projected, candidate.next_projected)
    else {
        return exact();
    };
    let (Some(best_bytes), Some(candidate_bytes)) = (best_bytes(), candidate_bytes()) else {
        return exact();
    };
    if best_ancestor.horizon < candidate_ancestor.horizon || best_bytes > candidate_bytes {
        return false;
    }
    match (best_ancestor.source, candidate_ancestor.source) {
        (Some(best_source), Some(candidate_source)) => {
            best.next_witness_len <= candidate.next_witness_len
                && best_source.abs <= candidate_source.abs
                && best_source.energy <= candidate_source.energy
                && best_source.honest_energy <= candidate_source.honest_energy
        }
        (best_source, candidate_source) => {
            best_source == candidate_source && best.next_witness_len == candidate.next_witness_len
        }
    }
}

/// Extension seam: projected L2 norm check (#538). A level's own proof bytes
/// at its smallest successor, which the every-level search ranks its
/// projected-L2 forms by. A form the projection has no plan for there takes
/// no bytes, as in the guided search's bound. The bytes are derived once per
/// candidate and kept with it, so every call for one candidate passes the
/// policy of the search that planned it.
pub(super) fn projected_level_bytes(
    policy: &crate::PlannerPolicy,
    candidate: &super::PlannedFoldCandidate,
) -> Result<usize, AkitaError> {
    if let Some(&bytes) = candidate.projected_level_bytes.get() {
        return Ok(bytes);
    }
    let bytes = derive_projected_level_bytes(policy, candidate)?;
    let _ = candidate.projected_level_bytes.set(bytes);
    Ok(bytes)
}

fn derive_projected_level_bytes(
    policy: &crate::PlannerPolicy,
    candidate: &super::PlannedFoldCandidate,
) -> Result<usize, AkitaError> {
    let params = &candidate.params;
    let opening_layout = params.opening_layout_for_final_group(params.group())?;
    let relation_geometry = params.relation_address_geometry(
        &opening_layout,
        policy.claim_ext_degree,
        1,
        candidate.next_witness_len,
    )?;
    match candidate.checked_level.proof_shape(relation_geometry, None) {
        Ok(shape) => shape.encoded_len(
            policy.decomposition.field_bits(),
            policy.challenge_field_bits()?,
        ),
        Err(AkitaError::UnsupportedSchedule(_)) => Ok(0),
        Err(error) => Err(error),
    }
}

/// Extension seam: projected L2 norm check (#538). The most projected-L2
/// forms of one state the every-level search keeps per group
/// ([`projected_beam`]).
pub(super) const PROJECTED_BEAM_WIDTH: usize = 4;

/// Extension seam: projected L2 norm check (#538). `candidates` with, for
/// each payload and relation mode, and at the root for each padded direct
/// setup capacity (which the policy's objective ranks first), only the
/// projected-L2 forms on the Pareto front of the level's own proof bytes (at its smallest successor),
/// the bits of its next witness (cells times the bits of their bound) and
/// that witness's honest energy, at most `width` of them spread along the
/// front; every digit-range
/// candidate is kept. A heuristic of the every-level search: a form's cost
/// is its own bytes and what folding its next witness costs, which grows
/// with that witness's size, and the exact search of the selected shape
/// sizes every level again.
pub(super) fn projected_beam<T>(
    policy: &crate::PlannerPolicy,
    candidates: Vec<(T, super::PlannedFoldCandidate)>,
    width: usize,
    is_root_level: bool,
) -> Result<Vec<(T, super::PlannedFoldCandidate)>, AkitaError> {
    use std::collections::BTreeMap;
    let mut kept = Vec::new();
    // The descriptor breaks exact ties alone, so it is serialized on demand.
    type Ranked<T> = (
        usize,
        u128,
        u128,
        OnceCell<Vec<u8>>,
        T,
        super::PlannedFoldCandidate,
    );
    let mut groups: BTreeMap<(bool, bool, usize), Vec<Ranked<T>>> = BTreeMap::new();
    for (tag, candidate) in candidates {
        let Some(source) = candidate
            .next_projected
            .and_then(|ancestor| ancestor.source)
        else {
            kept.push((tag, candidate));
            continue;
        };
        let params = &candidate.params;
        let level_bytes = projected_level_bytes(policy, &candidate)?;
        let cell_bits = u128::from(u64::BITS - source.abs.leading_zeros() + 1);
        let witness_bits = (candidate.next_witness_len as u128).saturating_mul(cell_bits);
        let group = (
            params.payload_mode.is_compressed(),
            params.ring_relation_mode.is_reduced_evaluation(),
            if is_root_level {
                akita_params::padded_setup_prefix_len(active_setup_field_len(
                    params,
                    &params.opening_layout_for_final_group(params.group())?,
                )?)
            } else {
                0
            },
        );
        groups.entry(group).or_default().push((
            level_bytes,
            witness_bits,
            source.honest_energy,
            OnceCell::new(),
            tag,
            candidate,
        ));
    }
    for (_, mut group) in groups {
        group.sort_by(|left, right| {
            (left.0, left.1, left.2)
                .cmp(&(right.0, right.1, right.2))
                .then_with(|| {
                    left.3
                        .get_or_init(|| left.5.params.canonical_descriptor_bytes())
                        .cmp(
                            right
                                .3
                                .get_or_init(|| right.5.params.canonical_descriptor_bytes()),
                        )
                })
        });
        // Sorted by bytes, a form is on the front when no form before it
        // has a witness no larger in bits and in honest energy.
        let mut front: Vec<Ranked<T>> = Vec::new();
        for form in group {
            if !front
                .iter()
                .any(|kept| kept.1 <= form.1 && kept.2 <= form.2)
            {
                front.push(form);
            }
        }
        // A front wider than `width` keeps `width` forms spread evenly
        // along it by bytes, both ends included.
        let len = front.len();
        if len <= width || width < 2 {
            kept.extend(
                front
                    .into_iter()
                    .take(width.max(1).min(len))
                    .map(|form| (form.4, form.5)),
            );
            continue;
        }
        let mut next = 0;
        for (index, form) in front.into_iter().enumerate() {
            if index * (width - 1) >= next * (len - 1) {
                kept.push((form.4, form.5));
                next += 1;
            }
        }
    }
    Ok(kept)
}
