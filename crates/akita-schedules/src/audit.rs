//! Canonical security audit for one fully expanded schedule row.

use akita_error::AkitaError;
use akita_params::sis::{
    num_digits_inner, num_digits_open, rounded_up_collision_bound, rounded_up_role_a_inf_norm,
    small_modulus_outer_depth, CommitMatrix, InnerCommitMatrixParams, InnerCommitModulus,
    InnerCommitSecurityRoute, MatrixRole, SisKey, SisL2TableKey, SisMatrixRole, SisTableKey,
};
#[cfg(test)]
use akita_params::TerminalResponseShape;
use akita_params::{
    projected_acceptance_cap, shared_d_digit_log_basis, shifted_field_segment_depths,
    validate_role_dims, CommitmentSliceGeometry, CommittedGroupBatchProfile, CommittedGroupParams,
    DecompositionParams, FoldChallengeRule, FoldSchedule, GadgetDigits, GroupOpenPhaseParams,
    HonestSource, ProjectedCells, ProjectedShifts, SegmentBound, SisL2TableDigest,
    TerminalCoeffWidth, TerminalFoldParams, TerminalRiceEncoding,
};

use crate::candidate::{l2_inner_matrix, selective_l2_inner_matrix, SelectiveL2CandidateGeometry};
use crate::runtime::{validate_policy, walk_nonterminal_levels, NonterminalWalk};
use crate::traversal::{visit_schedule_groups, ScheduleGroup, ScheduleGroupPosition};
use crate::PlannerPolicy;

fn invalid(label: &str, detail: &str) -> AkitaError {
    AkitaError::InvalidSetup(format!("{label}: {detail}"))
}

/// Range-check every artifact-supplied `(log_basis, num_digits)` pair before any
/// digit formula reads it.
///
/// The digit-count helpers assert on the basis and the balanced-digit series
/// iterate over the depth, so an out-of-range pair must be an error here rather
/// than a panic or an unbounded loop later. The bound is
/// [`GadgetDigits::validate`]: a signed-digit kernel exists for the basis and
/// the depth lies within the field decomposition. A projected-L2 level's
/// response digits are checked by [`GadgetDigits::validate_projected_fold`]
/// instead. Exact canonical depths are audited per group afterwards.
fn audit_digit_ranges(schedule: &FoldSchedule, field_bits: u32) -> Result<(), AkitaError> {
    visit_schedule_groups(schedule, |group| {
        let label = group.position().to_string();
        let check = |role: &str, digits: GadgetDigits| {
            digits.validate(field_bits).map_err(|_| {
                invalid(
                    &label,
                    &format!(
                        "{role} log_basis {} with digit depth {} is outside the field decomposition",
                        digits.log_basis, digits.num_digits
                    ),
                )
            })
        };
        let (params, projected, shifts) = match group {
            ScheduleGroup::Frozen { params, .. } => (params, None, ProjectedShifts::default()),
            ScheduleGroup::Final { params, .. } => (
                params.own_group(),
                params.projected_response_digits(),
                params
                    .projected_l2
                    .as_ref()
                    .map(|stored| stored.shifts)
                    .unwrap_or_default(),
            ),
            ScheduleGroup::Terminal { params, .. } => {
                check("A", params.inner.digits)?;
                return check("fold", params.fold);
            }
        };
        let opening = &params.opening;
        // A shifted field segment may store a carry plane past the field
        // decomposition (`shifted_field_segment_depths`); its exact depth is
        // audited with the canonical depths.
        let segment = |role: &str, digits: GadgetDigits, shifted: bool| {
            let carries = usize::from(shifted);
            check(
                role,
                GadgetDigits::new(digits.log_basis, digits.num_digits.saturating_sub(carries)),
            )
        };
        check("A", params.profile.inner.digits)?;
        segment("B", params.profile.outer.digits, shifts.inner_image)?;
        segment(
            "opening",
            GadgetDigits::new(opening.log_basis_open, opening.num_digits_open),
            shifts.opening,
        )?;
        if let Some(response) = projected {
            // A projected-L2 level's response digits have their own radix,
            // bounded by its cell bound, not by a signed-digit kernel.
            return response
                .validate_projected_fold(field_bits)
                .map_err(|error| invalid(&label, &error.to_string()));
        }
        check(
            "fold",
            GadgetDigits::new(opening.log_basis_open, opening.num_digits_fold),
        )
    })
}

fn audit_sis_key(
    label: &str,
    key: SisTableKey,
    expected_role: SisMatrixRole,
    policy: &PlannerPolicy,
) -> Result<(), AkitaError> {
    if key.policy != policy.sis_security_policy
        || key.table_digest != policy.sis_table_digest
        || key.modulus_profile != policy.sis_modulus_profile
        || key.role != expected_role
    {
        return Err(invalid(
            label,
            "matrix SIS policy, table, modulus profile, or role disagrees with the catalog policy",
        ));
    }
    Ok(())
}

fn audit_inner_matrix(
    label: &str,
    matrix: &InnerCommitMatrixParams,
    policy: &PlannerPolicy,
) -> Result<(), AkitaError> {
    matrix.validate()?;
    match matrix.security_route() {
        // A small-modulus route carries a key of the field's table for its
        // bound bucket; the key is audited against the catalog policy like a
        // field route's. Its rank cell is audited by `matrix.validate()`.
        InnerCommitSecurityRoute::Linf(key)
        | InnerCommitSecurityRoute::LinfSmallModulus { key, .. } => {
            audit_sis_key(label, key, SisMatrixRole::Inner, policy)
        }
        InnerCommitSecurityRoute::L2 { table_key, .. } => audit_l2_key(label, table_key, policy),
    }
}

fn audit_l2_key(label: &str, key: SisL2TableKey, policy: &PlannerPolicy) -> Result<(), AkitaError> {
    if key.policy != policy.sis_security_policy
        || key.table_digest != policy.sis_l2_table_digest
        || key.modulus_profile != policy.sis_modulus_profile
    {
        return Err(invalid(
            label,
            "matrix L2 policy, table, or modulus profile disagrees with catalog policy",
        ));
    }
    Ok(())
}

fn audit_commit_matrix<R: MatrixRole>(
    label: &str,
    matrix: &CommitMatrix<R>,
    policy: &PlannerPolicy,
) -> Result<(), AkitaError> {
    matrix.validate()?;
    match matrix.security_key() {
        SisKey::Linf(key) => audit_sis_key(label, key, R::ROLE, policy),
        SisKey::L2(key) => audit_l2_key(label, key, policy),
    }
}

fn audit_bound(label: &str, declared: u128, required: Option<u128>) -> Result<(), AkitaError> {
    let required = required.ok_or_else(|| invalid(label, "accepted envelope has no SIS row"))?;
    if declared < required {
        return Err(invalid(
            label,
            &format!("declared coefficient bound {declared} is below required bound {required}"),
        ));
    }
    Ok(())
}

/// Check that `key` is priced to bind every collision of two `role` openings
/// within `bound`.
fn audit_price(
    label: &str,
    key: SisKey,
    role: SisMatrixRole,
    ring_dimension: usize,
    bound: SegmentBound,
    policy: &PlannerPolicy,
) -> Result<(), AkitaError> {
    let required = rounded_up_collision_bound(
        policy.sis_security_policy,
        policy.sis_table_digest,
        policy.sis_l2_table_digest,
        policy.sis_modulus_profile,
        role,
        ring_dimension,
        bound,
    )
    .ok_or_else(|| invalid(label, "accepted envelope has no SIS row"))?;
    let priced = key.priced_bound();
    if !priced.covers(required) {
        return Err(invalid(
            label,
            &format!("declared collision bound {priced:?} is below required bound {required:?}"),
        ));
    }
    Ok(())
}

fn audit_frozen_group(
    label: &str,
    params: &GroupOpenPhaseParams,
    num_response_chunks: usize,
    policy: &PlannerPolicy,
) -> Result<(), AkitaError> {
    params.validate()?;
    audit_inner_matrix(label, &params.profile.inner.matrix, policy)?;
    audit_commit_matrix(label, &params.profile.outer.matrix, policy)?;

    let expected_open_digits = num_digits_open(DecompositionParams {
        log_basis: params.opening.log_basis_open,
        ..policy.decomposition
    });
    if params.opening.num_digits_open != expected_open_digits {
        return Err(invalid(
            label,
            "opening digit depth is not canonical for the field and basis",
        ));
    }

    let declared_a_bound = params
        .profile
        .inner
        .matrix
        .coeff_linf_bound()
        .ok_or_else(|| invalid(label, "frozen groups cannot use an L2 A security route"))?;
    audit_bound(
        label,
        declared_a_bound,
        rounded_up_role_a_inf_norm(
            policy.sis_security_policy,
            policy.sis_table_digest,
            policy.sis_modulus_profile,
            params.profile.inner.matrix.ring_dimension(),
            params.opening.log_basis_open,
            &params.opening.fold_challenge_config,
            params.opening.num_digits_fold,
            num_response_chunks,
        ),
    )?;
    audit_price(
        label,
        params.profile.outer.matrix.security_key(),
        SisMatrixRole::Outer,
        params.profile.outer.matrix.ring_dimension(),
        SegmentBound::DigitRange {
            log_basis: params.opening.log_basis_open,
        },
        policy,
    )
}

fn expected_d_width(
    label: &str,
    params: &CommittedGroupParams,
    num_claims: usize,
    extension_degree: usize,
) -> Result<usize, AkitaError> {
    let dims = params.role_dims();
    let mut width = akita_params::opening_d_segment_width(
        params.opening_method(),
        extension_degree,
        dims.d_a(),
        dims.d_d(),
        params.open().digits.num_digits,
        params.blocks().live_blocks,
        num_claims,
    )
    .map_err(|_| invalid(label, "main D width is incompatible with opening geometry"))?;

    for group in params.precommitted_groups() {
        width = width
            .checked_add(group.d_segment_width(extension_degree, dims.d_d())?)
            .ok_or_else(|| invalid(label, "precommitted D width overflow"))?;
    }
    if let Some(prefix) = params.setup_prefix() {
        width = width
            .checked_add(prefix.d_segment_width(extension_degree, dims.d_d())?)
            .ok_or_else(|| invalid(label, "setup-prefix D width overflow"))?;
    }
    Ok(width)
}

fn audit_committed_params(
    label: &str,
    params: &CommittedGroupParams,
    num_claims: usize,
    fold_level: usize,
    policy: &PlannerPolicy,
) -> Result<(), AkitaError> {
    if num_claims == 0 {
        return Err(invalid(label, "fold claim count must be positive"));
    }
    params.validate_block_geometry()?;
    params.witness_chunk.validate()?;
    let expected = policy.witness_chunk_at_level(fold_level);
    if params.witness_chunk != expected {
        return Err(invalid(
            label,
            &format!(
                "witness chunks {:?} disagree with policy geometry {expected:?} at fold level {fold_level}",
                params.witness_chunk,
            ),
        ));
    }
    validate_role_dims(params.role_dims())?;
    params
        .fold_challenge_config()
        .validate_for_ring_dim(params.d_a())
        .map_err(|message| invalid(label, message))?;
    audit_inner_matrix(label, &params.inner().matrix, policy)?;
    audit_commit_matrix(label, &params.outer().matrix, policy)?;
    audit_commit_matrix(label, &params.open().matrix, policy)?;

    // The image of a field group is a field element. The image of a
    // small-modulus group is a centered residue of its prime; such a group is
    // admitted at the root only, and its outer depth follows from the prime
    // and the outer basis.
    let expected_outer_digits = match params.inner().matrix.commit_modulus() {
        InnerCommitModulus::Field => num_digits_open(DecompositionParams {
            log_basis: params.outer().digits.log_basis,
            ..policy.decomposition
        }),
        InnerCommitModulus::SmallPrime(prime) => {
            if fold_level != 0 {
                return Err(invalid(
                    label,
                    "a small-modulus inner matrix is admitted at the root only",
                ));
            }
            small_modulus_outer_depth(prime, params.outer().digits.log_basis)
        }
    };
    let expected_open_digits = num_digits_open(DecompositionParams {
        log_basis: params.open().digits.log_basis,
        ..policy.decomposition
    });
    // An artifact stores its own `num_digits_inner` verbatim, so pin it to the
    // depth the declared committed-source bound
    // demands at this level's selected A basis. At the root that bound is
    // `log_commit_bound` — the one place a bounded source differs from a
    // full-field one — and at a recursive level it collapses to the level's own
    // `log_basis`. Precommitted groups are audited separately: they are frozen
    // under a possibly different producer bound and are not covered here.
    let expected_inner_digits = num_digits_inner(
        DecompositionParams {
            log_basis: params.inner().digits.log_basis,
            ..policy.decomposition
        },
        fold_level == 0,
    );
    // A shifted field segment stores one of the depths its shift admits.
    let shifts = params
        .projected_l2
        .as_ref()
        .map(|stored| stored.shifts)
        .unwrap_or_default();
    let modulus = params.inner().matrix.sis_modulus_profile().modulus();
    let stored_depth = |stored: GadgetDigits, canonical: usize, shifted: bool| {
        if !shifted {
            return Ok(canonical);
        }
        let depths =
            shifted_field_segment_depths(GadgetDigits::new(stored.log_basis, canonical), modulus);
        match depths.first() {
            None => Err(invalid(
                label,
                "a shifted field segment has no stored depth",
            )),
            Some(_) if depths.contains(&stored) => Ok(stored.num_digits),
            Some(depth) => Ok(depth.num_digits),
        }
    };
    let expected_outer_digits = stored_depth(
        params.outer().digits,
        expected_outer_digits,
        shifts.inner_image,
    )?;
    let expected_open_digits =
        stored_depth(params.open().digits, expected_open_digits, shifts.opening)?;
    if params.inner().digits.num_digits != expected_inner_digits
        || params.outer().digits.num_digits != expected_outer_digits
        || params.open().digits.num_digits != expected_open_digits
    {
        return Err(invalid(label, "digit depths are missing or noncanonical"));
    }

    let dims = params.role_dims();
    let expected_a_width = params
        .blocks()
        .positions_per_block
        .checked_mul(params.inner().digits.num_digits)
        .ok_or_else(|| invalid(label, "A width overflow"))?;
    let expected_b_width = CommitmentSliceGeometry::try_new(
        params.outer_slice_count(),
        params.blocks().live_blocks,
        num_claims,
        params.inner().matrix.output_rank(),
        params.outer().digits.num_digits,
        dims.d_a(),
        dims.d_b(),
    )?
    .with_blinding_cols(params.own_group().profile.blinding_cols)?
    .physical_input_width();
    let expected_d_width = expected_d_width(label, params, num_claims, policy.claim_ext_degree)?
        .checked_add(params.eval_blinding_cols)
        .ok_or_else(|| invalid(label, "D width overflow"))?;
    if params.inner().matrix.input_width() != expected_a_width
        || params.outer().matrix.input_width() != expected_b_width
        || params.open().matrix.input_width() != expected_d_width
    {
        return Err(invalid(
            label,
            "A, B, or D width disagrees with the accepted digit geometry",
        ));
    }

    match params.inner().matrix.security_route() {
        InnerCommitSecurityRoute::Linf(key)
        | InnerCommitSecurityRoute::LinfSmallModulus { key, .. } => audit_bound(
            label,
            key.coeff_linf_bound,
            rounded_up_role_a_inf_norm(
                policy.sis_security_policy,
                policy.sis_table_digest,
                policy.sis_modulus_profile,
                dims.d_a(),
                params.open().digits.log_basis,
                &params.fold_challenge_config(),
                params.num_digits_fold(),
                params.witness_chunk.num_chunks,
            ),
        )?,
        InnerCommitSecurityRoute::L2 { .. } if params.projected_l2.is_some() => {
            audit_projected_l2_a_matrix(label, params, expected_a_width, dims.d_a(), policy)?;
        }
        InnerCommitSecurityRoute::L2 {
            response_l2_sq_cap, ..
        } => {
            let fold_basis = 1usize
                .checked_shl(params.open().digits.log_basis)
                .ok_or_else(|| invalid(label, "L2 balanced digit basis overflow"))?;
            let expected = selective_l2_inner_matrix(
                policy,
                SelectiveL2CandidateGeometry {
                    fold_level,
                    num_claims,
                    num_chunks: params.witness_chunk.num_chunks,
                    inner_width: expected_a_width,
                    ring_dimension: dims.d_a(),
                    fold_basis,
                    fold_digit_count: params.num_digits_fold(),
                    fold_challenge_config: &params.fold_challenge_config(),
                    response_l2_sq_cap: Some(response_l2_sq_cap),
                    norm_proof_shape: None,
                },
            )?
            .ok_or_else(|| {
                invalid(
                    label,
                    "L2 route is not admitted by the frozen suffix response cap",
                )
            })?;
            if params.inner().matrix != expected {
                return Err(invalid(
                    label,
                    "L2 A matrix disagrees with canonical cap, proof shape, table, or rank",
                ));
            }
        }
    }
    let (outer_bound, open_bound) = match &params.projected_l2 {
        // A projected-L2 level prices B and D at the bounds the verifier
        // enforces on the square sets of `I_T` and `I_E`.
        Some(stored) => {
            let bound = |cells| {
                stored
                    .segment_bound(cells)
                    .ok_or_else(|| invalid(label, "projected L2 segment bound overflows"))
            };
            (
                bound(ProjectedCells::InnerImage)?,
                bound(ProjectedCells::Opening)?,
            )
        }
        None => (
            // The shared witness scanner certifies the opening alphabet for
            // t_hat too; the honest outer decomposition can use a smaller base.
            SegmentBound::DigitRange {
                log_basis: params.open().digits.log_basis,
            },
            SegmentBound::DigitRange {
                log_basis: shared_d_digit_log_basis(
                    params.open().digits.log_basis,
                    params.precommitted_groups(),
                ),
            },
        ),
    };
    audit_price(
        label,
        params.outer().matrix.security_key(),
        SisMatrixRole::Outer,
        dims.d_b(),
        outer_bound,
        policy,
    )?;
    audit_price(
        label,
        params.open().matrix.security_key(),
        SisMatrixRole::Open,
        dims.d_d(),
        open_bound,
        policy,
    )
}

/// A projected-L2 level prices A at the collision operator bound of the
/// family its stored filter draws, at the `cap_Z2` derived from its
/// acceptance cap, over its one `Direct` shape.
fn audit_projected_l2_a_matrix(
    label: &str,
    params: &CommittedGroupParams,
    expected_a_width: usize,
    d_a: usize,
    policy: &PlannerPolicy,
) -> Result<(), AkitaError> {
    let cap_z2 = params
        .projected_response_cap()?
        .ok_or_else(|| invalid(label, "projected L2 level without a stored form"))?;
    let family = params
        .own_group()
        .fold_challenge_family(params.fold_challenge_rule())?;
    let physical_response_len = expected_a_width
        .checked_mul(d_a)
        .ok_or_else(|| invalid(label, "A physical response length overflow"))?;
    let expected = l2_inner_matrix(
        policy,
        d_a,
        expected_a_width,
        family.collision_operator_bound(),
        cap_z2,
        akita_params::PhysicalL2NormProofShape::Direct {
            physical_response_len,
        },
    )?
    .ok_or_else(|| {
        invalid(
            label,
            "L2 A matrix has no secure Euclidean row at the level's response cap",
        )
    })?;
    if params.inner().matrix != expected {
        return Err(invalid(
            label,
            "L2 A matrix disagrees with canonical cap, proof shape, table, or rank",
        ));
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct TerminalL2ModelState {
    fold_level: usize,
    /// The schedule's [`FoldSchedule::terminal_fold_challenge_rule`].
    rule: FoldChallengeRule,
    /// The terminal's [`TerminalFoldParams::projected_acceptance_cap`] at
    /// the witness energy of the fold it reads, which the projected-L2 rule
    /// prices the terminal's L2 route at.
    acceptance_cap: Option<u128>,
}

/// Audit the terminal fold. `expected_coeff_width` is the cell width the
/// policy fixes for the schedule ([`FoldSchedule::terminal_coeff_width`]),
/// which depends on the fold the terminal reads.
fn audit_terminal(
    params: &TerminalFoldParams,
    model_state: TerminalL2ModelState,
    policy: &PlannerPolicy,
    expected_coeff_width: TerminalCoeffWidth,
) -> Result<(), AkitaError> {
    let label = "terminal fold";
    let expected_chunks = policy.chunks_at_level(model_state.fold_level);
    if expected_chunks != 1 {
        return Err(invalid(
            label,
            &format!(
                "terminal witness chunks must be 1, but policy requires {expected_chunks} at fold level {}",
                model_state.fold_level,
            ),
        ));
    }
    let sparse = &params.fold_challenge_config;
    let response_shape = &params.response_shape;
    audit_inner_matrix(label, &params.inner.matrix, policy)?;
    sparse
        .validate_for_ring_dim(params.d_a())
        .map_err(|message| invalid(label, message))?;
    if params.blocks.live_ring_elements_per_claim == 0
        || params.blocks.positions_per_block == 0
        || !params.blocks.positions_per_block.is_power_of_two()
        || params.blocks.live_blocks
            != params
                .blocks
                .live_ring_elements_per_claim
                .div_ceil(params.blocks.positions_per_block)
    {
        return Err(invalid(label, "invalid terminal fold or block geometry"));
    }

    let expected_digits = num_digits_inner(
        DecompositionParams {
            log_basis: params.inner.digits.log_basis,
            ..policy.decomposition
        },
        false,
    );
    let expected_width = params
        .blocks
        .positions_per_block
        .checked_mul(expected_digits)
        .ok_or_else(|| invalid(label, "A width overflow"))?;
    if params.inner.digits.num_digits != expected_digits
        || params.inner.matrix.input_width() != expected_width
    {
        return Err(invalid(
            label,
            "terminal digits or A width are not canonical",
        ));
    }

    let group = response_shape
        .layout
        .groups
        .first()
        .ok_or_else(|| invalid(label, "terminal response shape is missing its group"))?;
    let d = params.d_a();
    let expected_z_coords = params
        .inner_width()
        .checked_mul(d)
        .ok_or_else(|| invalid(label, "terminal z coordinates overflow"))?;
    let sent_blocks = akita_params::terminal_sent_blocks(params.blocks.live_blocks)
        .ok_or_else(|| invalid(label, "terminal response has no live block"))?;
    let expected_e_field_elems = sent_blocks
        .checked_mul(d)
        .ok_or_else(|| invalid(label, "terminal e coordinates overflow"))?;
    let expected_t_field_elems = sent_blocks
        .checked_mul(params.inner.matrix.output_rank())
        .and_then(|value| value.checked_mul(d))
        .ok_or_else(|| invalid(label, "terminal t coordinates overflow"))?;
    let expected_logical_num_elems = expected_z_coords
        .checked_add(expected_e_field_elems)
        .and_then(|value| value.checked_add(expected_t_field_elems))
        .ok_or_else(|| invalid(label, "terminal response coordinates overflow"))?;
    let l2_route = matches!(
        params.inner.matrix.security_route(),
        akita_params::InnerCommitSecurityRoute::L2 { .. }
    );
    // Extension seam: projected L2 norm check (#538). A terminal reading a
    // projected-L2 witness prices A at its draw's collision operator bound,
    // at the fold attempt's acceptance cap, over its one `Direct` shape.
    if let FoldChallengeRule::ProjectedL2(_) = model_state.rule {
        let cap = model_state.acceptance_cap.ok_or_else(|| {
            AkitaError::Internal(
                "a terminal reading a projected-L2 witness without its acceptance cap".into(),
            )
        })?;
        if !l2_route || params.response_l2_sq_cap() != Some(cap) {
            return Err(invalid(
                label,
                "terminal reading a projected-L2 witness is not an L2 route at its acceptance cap",
            ));
        }
        let family = params.fold_challenge_family(model_state.rule)?;
        let expected = l2_inner_matrix(
            policy,
            d,
            expected_width,
            family.collision_operator_bound(),
            cap,
            akita_params::PhysicalL2NormProofShape::Direct {
                physical_response_len: expected_z_coords,
            },
        )?
        .ok_or_else(|| {
            invalid(
                label,
                "L2 A matrix has no secure Euclidean row at the terminal's acceptance cap",
            )
        })?;
        if params.inner.matrix != expected {
            return Err(invalid(
                label,
                "L2 A matrix disagrees with canonical cap, proof shape, table, or rank",
            ));
        }
    } else if l2_route {
        if sparse.operator_norm_rejection(d).is_none() {
            return Err(invalid(label, "terminal L2 challenge is not certified"));
        }
        let fold_basis = 1usize
            .checked_shl(params.fold.log_basis)
            .ok_or_else(|| invalid(label, "L2 balanced digit basis overflow"))?;
        let expected = selective_l2_inner_matrix(
            policy,
            SelectiveL2CandidateGeometry {
                fold_level: model_state.fold_level,
                num_claims: 1,
                num_chunks: 1,
                inner_width: expected_width,
                ring_dimension: d,
                fold_basis,
                fold_digit_count: params.fold.num_digits,
                fold_challenge_config: sparse,
                response_l2_sq_cap: params.response_l2_sq_cap(),
                norm_proof_shape: Some(akita_params::PhysicalL2NormProofShape::Direct {
                    physical_response_len: expected_z_coords,
                }),
            },
        )?
        .ok_or_else(|| {
            invalid(
                label,
                "L2 route is not admitted by the frozen terminal response cap",
            )
        })?;
        if params.inner.matrix != expected {
            return Err(invalid(
                label,
                "L2 A matrix disagrees with canonical cap, proof shape, table, or rank",
            ));
        }
    }
    if response_shape.layout.groups.len() != 1
        || response_shape.layout.ring_dimension != d
        || group.z_coords != expected_z_coords
        || group.e_field_elems != expected_e_field_elems
        || group.t_field_elems != expected_t_field_elems
        || response_shape.layout.logical_num_elems != expected_logical_num_elems
    {
        return Err(invalid(
            label,
            "terminal response shape disagrees with the committed witness geometry",
        ));
    }
    if params.validate_terminal_linf_cap(group.z_linf_cap).is_err()
        || group.z_rice_low_bits >= 64
        || group.z_payload_bytes == 0
    {
        return Err(invalid(
            label,
            "terminal response shape has invalid wire parameters or exceeds the matrix-certified cap",
        ));
    }
    // Extension seam: projected L2 norm check (#538). The policy may fix an
    // L2 route's cell width, Rice width and budget; every other terminal has
    // `I16` cells.
    params
        .validate_terminal_coeff_width()
        .map_err(|error| match error {
            AkitaError::UnsupportedSchedule(_) => error,
            error => invalid(label, &error.to_string()),
        })?;
    if group.coeff_width != expected_coeff_width {
        return Err(invalid(
            label,
            "terminal cell width is not the one its policy fixes",
        ));
    }
    let expected_rice = params
        .response_l2_sq_cap()
        .map(|cap| {
            policy
                .terminal_response_policy
                .l2_route_rice_encoding(group.z_coords, cap)
        })
        .transpose()
        .map_err(|error| invalid(label, &error.to_string()))?
        .flatten();
    let scheduled_rice = TerminalRiceEncoding {
        z_rice_low_bits: group.z_rice_low_bits,
        z_payload_bytes: group.z_payload_bytes,
    };
    if expected_rice.is_some_and(|expected| scheduled_rice != expected) {
        return Err(invalid(
            label,
            "terminal z encoding is not the one its policy fixes",
        ));
    }
    Ok(())
}

/// The verifier bounds a projected-L2 level's B and D openings by the
/// audited Euclidean table, so a row with such a level needs a policy that
/// names the current one.
fn audit_projected_l2_table(policy: &PlannerPolicy) -> Result<(), AkitaError> {
    if policy.sis_l2_table_digest != SisL2TableDigest::CURRENT {
        return Err(invalid(
            "schedule",
            "projected L2 norm check requires the current audited Euclidean table",
        ));
    }
    Ok(())
}

/// Re-audit one complete expanded row against the policy the verifier trusts.
///
/// On a row with a projected-L2 level the table pin runs before any group is
/// audited, and after every group passed its audit each nonterminal fold's
/// shape is derived against its schedule predecessor and successor, which
/// runs the level's checks before the row is trusted. When the terminal
/// reads a projected-L2 witness, that walk runs before the group audits
/// instead, because the terminal's acceptance cap depends on the energy of
/// that witness.
pub(crate) fn audit_resolved_schedule(
    profiles: &CommittedGroupBatchProfile,
    schedule: &FoldSchedule,
    policy: &PlannerPolicy,
) -> Result<(), AkitaError> {
    validate_policy(policy)?;
    profiles.validate(policy.decomposition.field_bits())?;
    schedule.validate_structure()?;
    audit_digit_ranges(schedule, policy.decomposition.field_bits())?;

    let final_params = &schedule.root.params;
    // Four of the five comparisons that used to live here compared a field with
    // a copy of itself and are deleted with the merge: the shared D matrix, the
    // precommitted-group count (twice over), and each group's `descriptor`
    // against its own `commitment.profile`. What survives is the only one that
    // relates two independent sources: the ordered profiles from the lookup key
    // against the expanded row.
    if profiles.final_group != final_params.own_group().profile
        || profiles.precommitteds.len() != final_params.precommitted_groups().len()
    {
        return Err(invalid(
            "root fold",
            "ordered profiles disagree with the expanded row",
        ));
    }

    for (index, (profile, group)) in profiles
        .precommitteds
        .iter()
        .zip(final_params.precommitted_groups())
        .enumerate()
    {
        if profile != &group.profile {
            return Err(invalid(
                &format!("root precommitted group {index}"),
                "profile and consuming parameters disagree",
            ));
        }
    }

    let projected = schedule.has_projected_l2_level();
    if projected {
        audit_projected_l2_table(policy)?;
    }
    // A terminal reading a projected-L2 witness is priced at the energy of
    // that witness, which the walk derives at the layout it is opened with.
    let terminal_rule = schedule.terminal_fold_challenge_rule();
    let terminal_walk = match terminal_rule {
        FoldChallengeRule::SelectiveL2 => None,
        FoldChallengeRule::ProjectedL2(_) => Some(walk_nonterminal_levels(
            schedule,
            policy,
            profiles.opening_layout()?,
        )?),
    };
    let terminal_acceptance_cap = terminal_walk
        .as_ref()
        .map(|walk| {
            let witness_energy = walk.last_witness_energy.ok_or_else(|| {
                AkitaError::Internal(
                    "a terminal reading a projected-L2 witness without its energy".into(),
                )
            })?;
            schedule
                .terminal
                .projected_acceptance_cap(policy.claim_ext_degree, witness_energy)
        })
        .transpose()?;

    visit_schedule_groups(schedule, |group| {
        let label = group.position().to_string();
        match group {
            ScheduleGroup::Frozen {
                params,
                num_response_chunks,
                ..
            } => audit_frozen_group(&label, params, num_response_chunks, policy),
            ScheduleGroup::Final {
                position,
                params,
                num_claims,
                fold_level,
            } => {
                if position == ScheduleGroupPosition::RootFinal
                    && params.projected_l2.is_none()
                    && !matches!(
                        params.inner().matrix.security_route(),
                        InnerCommitSecurityRoute::Linf(_)
                            | InnerCommitSecurityRoute::LinfSmallModulus { .. }
                    )
                {
                    return Err(invalid(
                        &label,
                        "a root without the projected L2 norm check cannot use an L2 A security route",
                    ));
                }
                audit_committed_params(&label, params, num_claims, fold_level, policy)
            }
            ScheduleGroup::Terminal {
                params, fold_level, ..
            } => {
                let expected_coeff_width = schedule
                    .terminal_coeff_width(policy.terminal_response_policy, policy.claim_ext_degree)
                    .map_err(|error| invalid(&label, &error.to_string()))?;
                audit_terminal(
                    params,
                    TerminalL2ModelState {
                        fold_level,
                        rule: terminal_rule,
                        acceptance_cap: terminal_acceptance_cap,
                    },
                    policy,
                    expected_coeff_width,
                )
            }
        }
    })?;
    let walk = match terminal_walk {
        Some(walk) => Some(walk),
        None if projected => Some(walk_nonterminal_levels(
            schedule,
            policy,
            profiles.opening_layout()?,
        )?),
        None => None,
    };
    if let Some(walk) = walk {
        audit_projected_acceptance_caps(schedule, &walk)?;
        audit_projected_successors(schedule, &walk)?;
    }
    Ok(())
}

/// Refuse each recursive projected-L2 level whose acceptance cap is below
/// the honest prover's ([`audit_projected_acceptance_cap`]), at the source
/// its predecessor leaves: that predecessor's honest witness energy when it
/// is a projected-L2 level, its witness bound otherwise. The root's source is
/// the committed source contract, which a row does not store; a catalog
/// bound to a config checks the root
/// ([`crate::ValidatedScheduleCatalog::validate_source_contract`]).
fn audit_projected_acceptance_caps(
    schedule: &FoldSchedule,
    walk: &NonterminalWalk,
) -> Result<(), AkitaError> {
    for (index, (fold, predecessor_energy)) in schedule
        .recursive_folds
        .iter()
        .zip(&walk.honest_witness_energies)
        .enumerate()
    {
        if fold.params.projected_l2.is_none() {
            continue;
        }
        let source = match *predecessor_energy {
            Some(honest_witness_energy) => HonestSource::ProjectedL2 {
                honest_witness_energy,
            },
            None => HonestSource::Coefficients(schedule.witness_coeff_abs(index)?.abs()),
        };
        audit_projected_acceptance_cap(
            ScheduleGroupPosition::RecursiveFinal(index),
            &fold.params,
            source,
        )?;
    }
    Ok(())
}

/// Refuse the projected-L2 level `params` at `position` when its acceptance
/// cap is below `⌈t·κ₂²·E_s⌉` at the energy of its honest `source`
/// ([`CommittedGroupParams::honest_source_energy`]). The cap bounds only
/// completeness: soundness rests on the enforced caps, A's `cap_Z2` and the
/// `ẑ` plane caps derived from it and the `ê` and `t̂` envelopes of the
/// level's geometry, at which A, B and D are priced.
pub(crate) fn audit_projected_acceptance_cap(
    position: ScheduleGroupPosition,
    params: &CommittedGroupParams,
    source: HonestSource,
) -> Result<(), AkitaError> {
    let Some(stored) = &params.projected_l2 else {
        return Ok(());
    };
    let honest_cap = params
        .honest_source_energy(source)?
        .and_then(|energy| {
            projected_acceptance_cap(params.fold_challenge_config().challenge_l2_sq_max(), energy)
        })
        .ok_or_else(|| AkitaError::InvalidSetup("the honest acceptance cap overflows".into()))?;
    if stored.response_acceptance_cap < honest_cap {
        return Err(invalid(
            &position.to_string(),
            &format!(
                "the projected-L2 acceptance cap {} falls below the honest prover's {honest_cap}",
                stored.response_acceptance_cap
            ),
        ));
    }
    Ok(())
}

/// Refuse a recursive fold whose fold digits cannot carry its response to
/// the projected-L2 witness it reads
/// ([`CommittedGroupParams::carries_projected_source_response`]).
fn audit_projected_successors(
    schedule: &FoldSchedule,
    walk: &NonterminalWalk,
) -> Result<(), AkitaError> {
    for (index, (successor, honest_witness_energy)) in schedule
        .recursive_folds
        .iter()
        .zip(&walk.honest_witness_energies)
        .enumerate()
    {
        let Some(honest_witness_energy) = *honest_witness_energy else {
            continue;
        };
        if !successor
            .params
            .carries_projected_source_response(honest_witness_energy)?
        {
            return Err(invalid(
                &ScheduleGroupPosition::RecursiveFinal(index).to_string(),
                "fold digits fall below the response floor of the projected-L2 witness it reads",
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{PlannerCostModelId, RingDimensionSchedule, SelectionPolicyId};
    use akita_params::{
        ChunkedWitnessCfg, InnerRoleParams, SisModulusProfileId, SisSecurityPolicyId,
        SisTableDigest, TailSegmentGroupLayout, TailSegmentLayout, TerminalResponsePolicyId,
    };

    const INNER_WIDTH: usize = 16;
    const RESPONSE_CAP: u128 = 500_000_000;

    fn policy() -> PlannerPolicy {
        PlannerPolicy {
            cost_model: PlannerCostModelId::NoncePayloadAndSetupEnvelopeV2,
            selective_l2_response_model: crate::SelectiveL2ResponseModelId::Disabled,
            selection_policy: SelectionPolicyId::MinFirstDirectSetupThenExactProofAndWorkV5,
            recursive_split_search_policy: crate::RecursiveSplitSearchPolicy::Exhaustive,
            recursive_setup_search_policy: crate::RecursiveSetupSearchPolicy::Exhaustive,
            setup_field_budget: None,
            min_offloaded_witness_contraction: 3,
            ring_dimension_schedule: RingDimensionSchedule {
                num_search_levels: 2,
                suffix_dimensions: &[64],
                potential_a_dimensions: &[64],
                potential_b_dimensions: &[64],
                potential_d_dimensions: &[64],
            },
            decomposition: DecompositionParams {
                log_basis: 4,
                log_commit_bound: 1,
                log_open_bound: Some(128),
            },
            sis_modulus_profile: SisModulusProfileId::Q128Offset6A23801F,
            sis_security_policy: SisSecurityPolicyId::Quantum169BitADPS16,
            sis_table_digest: SisTableDigest::CURRENT,
            sis_l2_table_digest: SisL2TableDigest::CURRENT,
            claim_ext_degree: 1,
            chal_ext_degree: 1,
            inner_basis_range: (3, 16),
            opening_basis_range: (3, 6),
            witness_chunk: ChunkedWitnessCfg::default(),
            recursive_setup_planning: false,
            terminal_response_policy: TerminalResponsePolicyId::I16CellsScaleRiceV1,
            projected_l2: None,
        }
    }

    fn l2_terminal(policy: &PlannerPolicy, response_cap: u128) -> TerminalFoldParams {
        let sparse = akita_challenges::selective_l2_challenge_config(64)
            .map(akita_challenges::FoldChallengeDistribution::SignedSparse)
            .expect("certified D64 L2 challenge");
        let expected = selective_l2_inner_matrix(
            policy,
            SelectiveL2CandidateGeometry {
                fold_level: 3,
                num_claims: 1,
                num_chunks: 1,
                inner_width: INNER_WIDTH,
                ring_dimension: 64,
                fold_basis: 16,
                fold_digit_count: 3,
                fold_challenge_config: &sparse,
                response_l2_sq_cap: Some(response_cap),
                norm_proof_shape: Some(akita_params::PhysicalL2NormProofShape::Direct {
                    physical_response_len: INNER_WIDTH * 64,
                }),
            },
        )
        .expect("candidate construction")
        .expect("exact terminal calibration");
        let mut terminal = TerminalFoldParams {
            blocks: akita_params::BlockGeometry::new(16, 16, 1),
            inner: InnerRoleParams::new(GadgetDigits::new(4, 1), expected),
            fold: GadgetDigits::new(4, 3),
            fold_challenge_config: sparse,
            response_shape: TerminalResponseShape {
                layout: TailSegmentLayout {
                    ring_dimension: 64,
                    groups: Vec::new(),
                    logical_num_elems: 0,
                },
            },
            input_witness_len: 1_024,
        };
        terminal.response_shape =
            TerminalResponseShape::derive(&terminal, 10, policy.terminal_response_policy)
                .expect("valid terminal response shape");
        terminal
    }

    #[test]
    fn terminal_audit_rejects_an_active_chunked_level() {
        let mut policy = policy();
        let terminal = l2_terminal(&policy, RESPONSE_CAP);
        policy.witness_chunk = akita_params::MultiChunkProfileId::W2R3.cfg();
        audit_terminal(
            &terminal,
            TerminalL2ModelState {
                fold_level: 3,
                rule: FoldChallengeRule::SelectiveL2,
                acceptance_cap: None,
            },
            &policy,
            TerminalCoeffWidth::I16,
        )
        .expect("terminal after the chunked prefix");
        let error = audit_terminal(
            &terminal,
            TerminalL2ModelState {
                fold_level: 2,
                rule: FoldChallengeRule::SelectiveL2,
                acceptance_cap: None,
            },
            &policy,
            TerminalCoeffWidth::I16,
        )
        .expect_err("terminal inside the chunked prefix");
        assert!(
            matches!(error, AkitaError::InvalidSetup(ref message)
            if message.contains("terminal fold") && message.contains("witness chunks")),
            "{error}"
        );
    }

    #[test]
    fn terminal_audit_rejects_a_stale_l2_bucket() {
        let policy = policy();
        let mut terminal = l2_terminal(&policy, RESPONSE_CAP);
        audit_terminal(
            &terminal,
            TerminalL2ModelState {
                fold_level: 3,
                rule: FoldChallengeRule::SelectiveL2,
                acceptance_cap: None,
            },
            &policy,
            TerminalCoeffWidth::I16,
        )
        .expect("canonical terminal matrix");

        let (table_key, norm_proof_shape) = match terminal.inner.matrix.security_route() {
            InnerCommitSecurityRoute::L2 {
                table_key,
                norm_proof_shape,
                ..
            } => (table_key, norm_proof_shape),
            InnerCommitSecurityRoute::Linf(_)
            | InnerCommitSecurityRoute::LinfSmallModulus { .. } => panic!("expected L2 terminal"),
        };
        terminal.inner.matrix = InnerCommitMatrixParams::try_new_l2_with_min_rank(
            table_key,
            INNER_WIDTH,
            RESPONSE_CAP * 16,
            norm_proof_shape,
        )
        .expect("locally well-formed matrix with a stale table bucket");
        assert!(audit_terminal(
            &terminal,
            TerminalL2ModelState {
                fold_level: 3,
                rule: FoldChallengeRule::SelectiveL2,
                acceptance_cap: None,
            },
            &policy,
            TerminalCoeffWidth::I16,
        )
        .is_err());
    }

    #[test]
    fn a_terminal_reading_a_projected_l2_witness_is_audited_at_its_cap_and_draw() {
        const FOLD_LEVEL: usize = 3;
        // κ₁ of the D=64 production family (31, 10), the draw of a terminal
        // reading a projected-L2 witness, and Γ of the selective (31, 11)
        // shell at D=64.
        const PRODUCTION_KAPPA_1: u128 = 51;
        const SELECTIVE_GAMMA: u128 = 18;
        let policy = policy();
        let rule = FoldChallengeRule::ProjectedL2(akita_params::ChallengeFilter::Unfiltered);
        let shape = akita_params::PhysicalL2NormProofShape::Direct {
            physical_response_len: INNER_WIDTH * 64,
        };
        let a_matrix = |gamma| {
            l2_inner_matrix(&policy, 64, INNER_WIDTH, gamma, RESPONSE_CAP, shape)
                .expect("candidate construction")
                .expect("a secure Euclidean row")
        };
        let mut terminal = TerminalFoldParams {
            blocks: akita_params::BlockGeometry::new(16, 16, 1),
            inner: InnerRoleParams::new(GadgetDigits::new(4, 1), a_matrix(PRODUCTION_KAPPA_1)),
            fold: GadgetDigits::new(4, 3),
            fold_challenge_config:
                akita_challenges::FoldChallengeDistribution::production_for_ring_dim(64)
                    .expect("D64 production family"),
            response_shape: TerminalResponseShape {
                layout: TailSegmentLayout {
                    ring_dimension: 64,
                    groups: Vec::new(),
                    logical_num_elems: 0,
                },
            },
            input_witness_len: 1_024,
        };
        assert_eq!(
            terminal
                .fold_challenge_family(rule)
                .expect("production draw")
                .collision_operator_bound(),
            PRODUCTION_KAPPA_1
        );
        terminal.response_shape = TerminalResponseShape::derive(
            &terminal,
            RESPONSE_CAP.isqrt(),
            policy.terminal_response_policy,
        )
        .expect("valid terminal response shape");
        let audit = |terminal: &TerminalFoldParams, acceptance_cap| {
            audit_terminal(
                terminal,
                TerminalL2ModelState {
                    fold_level: FOLD_LEVEL,
                    rule,
                    acceptance_cap: Some(acceptance_cap),
                },
                &policy,
                TerminalCoeffWidth::I16,
            )
        };
        let refusal = |result: Result<(), AkitaError>| match result {
            Err(AkitaError::InvalidSetup(message)) => message,
            other => panic!("expected an audit refusal, got {other:?}"),
        };
        audit(&terminal, RESPONSE_CAP).expect("A priced at the recomputed cap and κ₁");
        assert!(refusal(audit(&terminal, RESPONSE_CAP + 1)).contains("acceptance cap"));

        let selective = a_matrix(SELECTIVE_GAMMA);
        assert_ne!(selective, terminal.inner.matrix);
        let at_selective_gamma = TerminalFoldParams {
            inner: InnerRoleParams::new(GadgetDigits::new(4, 1), selective),
            ..terminal.clone()
        };
        assert!(refusal(audit(&at_selective_gamma, RESPONSE_CAP)).contains("L2 A matrix disagrees"));

        // Under a certified choice the terminal draws the (31, 11) shell, and
        // A is priced at its `Γ`.
        let certified_rule =
            FoldChallengeRule::ProjectedL2(akita_params::ChallengeFilter::Certified);
        let mut certified = TerminalFoldParams {
            fold_challenge_config: akita_challenges::FoldChallengeDistribution::SignedSparse(
                akita_challenges::D64_SELECTIVE_L2_CHALLENGE_CONFIG,
            ),
            ..at_selective_gamma.clone()
        };
        certified.response_shape = TerminalResponseShape::derive(
            &certified,
            RESPONSE_CAP.isqrt(),
            policy.terminal_response_policy,
        )
        .expect("valid terminal response shape")
        .with_challenge_filter(akita_params::ChallengeFilter::Certified)
        .expect("one response group");
        let audit_certified = |terminal: &TerminalFoldParams| {
            audit_terminal(
                terminal,
                TerminalL2ModelState {
                    fold_level: FOLD_LEVEL,
                    rule: certified_rule,
                    acceptance_cap: Some(RESPONSE_CAP),
                },
                &policy,
                TerminalCoeffWidth::I16,
            )
        };
        match certified.fold_challenge_family(certified_rule) {
            Ok(family) => {
                assert_eq!(family.collision_operator_bound(), SELECTIVE_GAMMA);
                audit_certified(&certified).expect("A priced at the certified Γ");
                let at_kappa_1 = TerminalFoldParams {
                    inner: terminal.inner,
                    ..certified
                };
                assert!(refusal(audit_certified(&at_kappa_1)).contains("L2 A matrix disagrees"));
            }
            Err(error) => assert!(matches!(error, AkitaError::UnsupportedSchedule(_))),
        }

        let linf = InnerCommitMatrixParams::try_new(
            policy.sis_security_policy,
            policy.sis_table_digest,
            policy.sis_modulus_profile,
            8,
            INNER_WIDTH,
            1 << 20,
            64,
        )
        .expect("a secure L-infinity matrix");
        let on_linf = TerminalFoldParams {
            inner: InnerRoleParams::new(GadgetDigits::new(4, 1), linf),
            ..terminal
        };
        assert!(refusal(audit(&on_linf, RESPONSE_CAP)).contains("acceptance cap"));
    }

    #[test]
    fn terminal_audit_admits_i32_cells_only_at_the_width_an_admitted_policy_fixes() {
        const WIDE_RESPONSE_CAP: u128 = 4_000_000_000;
        const X_TERM: u128 = 40_000;
        let state = TerminalL2ModelState {
            fold_level: 3,
            rule: FoldChallengeRule::SelectiveL2,
            acceptance_cap: None,
        };
        let wide = PlannerPolicy {
            terminal_response_policy: TerminalResponsePolicyId::I32CellsSearchedRiceV1,
            ..policy()
        };
        let i32_cells = TerminalCoeffWidth::I32 { x_term: X_TERM };
        let narrow = l2_terminal(&policy(), WIDE_RESPONSE_CAP);
        audit_terminal(&narrow, state, &policy(), TerminalCoeffWidth::I16).expect("i16 cells");
        let derived = TerminalResponseShape::derive(&narrow, 10, wide.terminal_response_policy);
        if wide.terminal_response_policy.validate().is_err() {
            assert!(matches!(derived, Err(AkitaError::UnsupportedSchedule(_))));
            let mut crafted = narrow;
            crafted.response_shape.layout.groups[0].coeff_width = i32_cells;
            assert!(matches!(
                audit_terminal(&crafted, state, &wide, i32_cells),
                Err(AkitaError::UnsupportedSchedule(_))
            ));
            return;
        }
        let mut terminal = TerminalFoldParams {
            response_shape: derived.expect("an admitted opted-in policy"),
            ..narrow
        };
        terminal.response_shape.layout.groups[0].coeff_width = i32_cells;
        audit_terminal(&terminal, state, &wide, i32_cells)
            .expect("an opted-in policy admits the i32 cells it fixes");
        assert!(audit_terminal(&terminal, state, &policy(), TerminalCoeffWidth::I16).is_err());
        assert!(audit_terminal(&terminal, state, &wide, TerminalCoeffWidth::I16).is_err());
        let stale = |edit: fn(&mut TailSegmentGroupLayout)| {
            let mut stale = terminal.clone();
            edit(&mut stale.response_shape.layout.groups[0]);
            stale
        };
        let admitted_per_proof =
            stale(|group| group.coeff_width = TerminalCoeffWidth::I32 { x_term: X_TERM + 1 });
        admitted_per_proof
            .validate_terminal_coeff_width()
            .expect("within the cap root");
        for stale in [
            admitted_per_proof,
            stale(|group| group.z_rice_low_bits += 1),
            stale(|group| group.z_payload_bytes += 1),
            stale(|group| {
                group.coeff_width = TerminalCoeffWidth::I32 {
                    x_term: WIDE_RESPONSE_CAP.isqrt() + 1,
                }
            }),
            stale(|group| group.z_linf_cap = Some(X_TERM)),
        ] {
            assert!(audit_terminal(&stale, state, &wide, i32_cells).is_err());
        }
    }
}
