use super::commitment_material::CpuCommitmentMaterial;
use super::compression_witness::{
    materialize_compression_witness, CompressionSourceId, CompressionSourceWitness,
    CompressionWitnessMaterialization,
};
use super::finalize::{cpu_recursive_witness_build, RelationDQuotientWitness, RingRelationWitness};
use super::prepared_openings::{
    prepare_group_opening_witness, prepare_opening_relation_rows, PreparedOpeningWitness,
};
use crate::opaque::OperationCtx;
use akita_error::AkitaError;
use akita_params::{dispatch_for_field, CommittedGroupParams};
use akita_serialization::AkitaSerialize;
use akita_types::{RingRelationInstance, RingVec};
use jolt_field::{CanonicalEncoding, Field, Ring};
use std::sync::Arc;

pub(crate) struct PreparedRelationPayload<F: Field + CanonicalEncoding> {
    inner: Vec<crate::opaque::OpaqueInnerRelationState<F>>,
    relation_rhs: RingVec<F>,
    opening_payload: RingVec<F>,
    opening_payload_ring_dimension: usize,
    compression: Option<CompressionWitnessMaterialization<F>>,
}

/// CPU consumer state retained between public payload publication and the
/// transcript-owned fold grind. No protocol module can inspect its E/T/R or
/// compression material. Finishing a build reads this state and never writes
/// it; a clone shares its opening rows and digits, D quotients,
/// inner-relation rows and compression material, and copies only the D
/// randomness.
#[derive(Clone)]
pub(crate) struct CpuRecursiveWitnessAssemblyState<F: Field + CanonicalEncoding> {
    group_openings: Vec<PreparedOpeningWitness<F>>,
    d_quotients: RelationDQuotientWitness<F>,
    /// D hiding randomness appended to the shared D input; empty when clear.
    d_randomness: Vec<i8>,
    inner_relation: Vec<crate::opaque::OpaqueInnerRelationState<F>>,
    compression: Option<Arc<CompressionWitnessMaterialization<F>>>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn begin_cpu_recursive_witness<F, E>(
    backend: &crate::opaque::CpuBackend<F, E>,
    prepared: &crate::opaque::CpuPreparedSetup<F>,
    binding: crate::opaque::OperationBinding,
    opening_bindings: Vec<crate::opaque::OperationBinding>,
    prepared_group_openings: &[crate::opaque::CpuPreparedOpeningHandle<F, E>],
    commitment_material: Vec<CpuCommitmentMaterial<F>>,
    level: &CommittedGroupParams,
    opening_batch: &akita_params::OpeningClaimsLayout,
    relation_rhs_layout: &akita_params::RelationRhsLayout,
    group_commitments: &[RingVec<F>],
) -> Result<
    crate::opaque::RecursiveWitnessBuildStart<F, E, crate::opaque::CpuWitnessBuildHandle<F>>,
    AkitaError,
>
where
    F: Field + CanonicalEncoding + AkitaSerialize + Ring + Send + Sync + 'static,
    E: jolt_field::ExtField<F> + akita_types::FpExtEncoding<F> + Send + Sync + 'static,
{
    let ctx = OperationCtx::new(
        backend,
        prepared,
        crate::opaque::ComputeBackendSetup::prepared_expanded_setup(backend, prepared),
    )?;
    if prepared_group_openings.len() != opening_batch.num_groups()
        || commitment_material.len() != opening_batch.num_groups()
        || opening_bindings.len() != opening_batch.num_groups()
    {
        return Err(AkitaError::Internal(format!(
            "retained witness build group count mismatch: expected {}, actual {}",
            opening_batch.num_groups(),
            prepared_group_openings
                .len()
                .min(commitment_material.len())
                .min(opening_bindings.len()),
        )));
    }
    let geometry =
        akita_params::RelationWitnessGeometry::for_level(level, opening_batch, E::DEGREE)?;
    let mut group_openings = Vec::with_capacity(opening_batch.num_groups());
    let mut public_groups = Vec::with_capacity(opening_batch.num_groups());
    for (group_index, opening) in prepared_group_openings.iter().enumerate() {
        let group_dims = level.group_role_dims_geometry(opening_batch, group_index)?;
        let (opening, public_kind, scalar_openings) = dispatch_for_field!(
            ProtocolDispatchSlot::Role(RingRole::Opening),
            F,
            group_dims.d_d(),
            |D_D| prepare_group_opening_witness::<F, E, D_D>(
                opening,
                level,
                opening_batch,
                &geometry,
                group_index,
                group_dims,
            )
        )?;
        group_openings.push(opening);
        public_groups.push(crate::opaque::PreparedRelationGroupPublic::new(
            public_kind,
            scalar_openings,
        ));
    }
    let opening_shift = match &level.projected_l2 {
        #[cfg(feature = "projected-l2")]
        Some(form) if form.shifts.opening => {
            let [opening] = group_openings.as_mut_slice() else {
                return Err(AkitaError::Internal(
                    "a shifted opening segment spans more than one opening group".into(),
                ));
            };
            let group = level.group_params_geometry(opening_batch, 0)?;
            Some(dispatch_for_field!(
                ProtocolDispatchSlot::Role(RingRole::Opening),
                F,
                level.group_role_dims_geometry(opening_batch, 0)?.d_d(),
                |D_D| opening
                    .shift_opening_digits::<D_D>(group.num_digits_open(), group.log_basis_open())
            )?)
        }
        _ => None,
    };
    crate::arithmetic::requirements::warm_relation_ntt_cache(backend, prepared, level)?;
    let dims = level.role_dims();
    // Extension seam: outer hiding randomness columns, zero width on main (akita#120). No route
    // samples D randomness, so a level that declares it cannot be opened.
    if level.eval_blinding_cols != 0 {
        return Err(AkitaError::UnsupportedSchedule(
            "D hiding randomness has no sampler".into(),
        ));
    }
    let d_randomness = Vec::new();
    let d_log_basis = level.shared_d_digit_log_basis();
    let d_digit_bound = match level.shifted_digit_bound(akita_params::ProjectedCells::Opening)? {
        Some(bound) => bound,
        None => akita_params::balanced_signed_digit_abs_bound(d_log_basis).ok_or_else(|| {
            AkitaError::InvalidSetup("opening basis has no balanced digits".into())
        })?,
    };
    let (v, d_quotients) = dispatch_for_field!(
        ProtocolDispatchSlot::Role(RingRole::Opening),
        F,
        dims.d_d(),
        |D_D| prepare_opening_relation_rows::<F, crate::opaque::CpuBackend<F, E>, D_D>(
            &ctx,
            opening_batch,
            &group_openings,
            level.has_preceding_groups(),
            level.open().matrix.output_rank(),
            d_log_basis,
            d_digit_bound,
            level.ring_relation_mode,
            &d_randomness,
        )
    )?;
    let payload = prepare_relation_payload(
        &ctx,
        level,
        opening_batch,
        relation_rhs_layout,
        group_commitments,
        commitment_material,
        &v,
    )?;
    let PreparedRelationPayload {
        inner,
        relation_rhs,
        opening_payload,
        opening_payload_ring_dimension,
        compression,
    } = payload;
    let build_handle = crate::opaque::CpuWitnessBuildHandle {
        binding,
        opening_bindings,
        assembly_state: Arc::new(CpuRecursiveWitnessAssemblyState {
            group_openings,
            d_quotients,
            d_randomness,
            inner_relation: inner,
            compression: compression.map(Arc::new),
        }),
        relation_rhs: Arc::new(relation_rhs),
        v: Arc::new(v),
        level: level.clone(),
        opening_batch: opening_batch.clone(),
    };
    Ok(crate::opaque::RecursiveWitnessBuildStart::new(
        public_groups,
        opening_payload,
        opening_payload_ring_dimension,
        opening_shift,
        build_handle,
    ))
}

pub(crate) fn finish_cpu_recursive_witness<F, E>(
    backend: &crate::opaque::CpuBackend<F, E>,
    prepared: &crate::opaque::CpuPreparedSetup<F>,
    build_handle: crate::opaque::CpuWitnessBuildHandle<F>,
    fold_inputs: Vec<crate::opaque::RecursiveWitnessFoldInput<crate::opaque::CpuAcceptedFold<F>>>,
    relation: &RingRelationInstance<F>,
    plan: &crate::opaque::ValidatedRecursiveWitnessPlan<'_, F>,
) -> Result<crate::opaque::CpuWitnessHandle, AkitaError>
where
    F: Field + CanonicalEncoding + AkitaSerialize + Ring + Send + Sync + 'static,
{
    for (group_index, fold_input) in fold_inputs.iter().enumerate() {
        let group_params = build_handle
            .level
            .group_params_geometry(&build_handle.opening_batch, group_index)?;
        fold_input.fold_handle().validate_for_build(
            &build_handle.binding,
            &group_params,
            build_handle
                .opening_batch
                .group_layout(group_index)?
                .num_polynomials(),
            build_handle.level.witness_chunk.num_chunks,
        )?;
    }
    let crate::opaque::CpuWitnessBuildHandle {
        binding,
        assembly_state,
        relation_rhs,
        v,
        level,
        opening_batch,
        ..
    } = build_handle;
    // A forked build still shares its state with the original; finishing
    // it clones the state, which shares the large components.
    let CpuRecursiveWitnessAssemblyState {
        group_openings,
        d_quotients,
        d_randomness,
        inner_relation,
        compression,
    } = Arc::unwrap_or_clone(assembly_state);
    if group_openings.len() != fold_inputs.len() || inner_relation.len() != fold_inputs.len() {
        return Err(AkitaError::Internal(
            "retained witness build opening or inner-relation count differs from the fold count"
                .into(),
        ));
    }
    let mut group_witnesses = Vec::with_capacity(fold_inputs.len());
    for (group_index, ((fold, opening), inner_relation)) in fold_inputs
        .into_iter()
        .zip(group_openings)
        .zip(inner_relation)
        .enumerate()
    {
        let (fold_handle, challenges) = fold.into_fold_handle_and_challenges();
        let group_dims = level.group_role_dims_geometry(&opening_batch, group_index)?;
        let source_count = opening_batch.group_layout(group_index)?.num_polynomials();
        if inner_relation.ring_dimension() != group_dims.d_a()
            || inner_relation.source_count() != source_count
        {
            return Err(AkitaError::Internal(
                "inner-relation state shape does not match its commitment group".into(),
            ));
        }
        let witness =
            opening.into_relation_witness(fold_handle, challenges, inner_relation, group_dims)?;
        group_witnesses.push(witness);
    }
    #[cfg(feature = "projected-l2")]
    if level
        .projected_l2
        .as_ref()
        .is_some_and(|form| form.shifts.inner_image)
        != plan.inner_image_shift().is_some()
    {
        return Err(AkitaError::Internal(
            "the sent inner-image shift differs from the level's".into(),
        ));
    }
    let witness = RingRelationWitness::from_groups(group_witnesses, d_quotients, compression)
        .with_d_randomness(d_randomness);
    #[cfg(feature = "projected-l2")]
    let witness = witness.with_inner_image_shift(plan.inner_image_shift());
    RingRelationInstance::check_v_shape_for_level(&v, &level)?;
    if *relation_rhs != *relation.rhs() {
        return Err(AkitaError::InvalidInput(
            "backend relation RHS disagrees with the transcript-bound relation".into(),
        ));
    }
    if relation.segment_layout(&level, None)?.live_coeff_len() != plan.logical_len() {
        return Err(AkitaError::InvalidInput(
            "recursive witness plan disagrees with its relation instance".into(),
        ));
    }
    let (schedule, _) = binding.scope_lease().proof_plan()?;
    let coeff_bound = schedule.witness_coeff_abs(binding.fold_level() as usize)?;
    let expanded = crate::opaque::ComputeBackendSetup::prepared_expanded_setup(backend, prepared);
    let ctx = OperationCtx::new(backend, prepared, expanded)?;
    let witness_handle = cpu_recursive_witness_build(
        relation,
        witness,
        &ctx,
        &ctx,
        &level,
        coeff_bound,
        plan.commitment_ring_dimension(),
        binding,
    )?;
    Ok(witness_handle)
}

fn prepare_relation_payload<F, B>(
    ring_switch_ctx: &OperationCtx<'_, F, B>,
    level: &CommittedGroupParams,
    opening_batch: &akita_params::OpeningClaimsLayout,
    layout: &akita_params::RelationRhsLayout,
    commitments: &[RingVec<F>],
    materials: Vec<CpuCommitmentMaterial<F>>,
    v: &RingVec<F>,
) -> Result<PreparedRelationPayload<F>, AkitaError>
where
    F: Field + CanonicalEncoding + AkitaSerialize,
    B: crate::opaque::CompressionComputeBackend<F>,
{
    if commitments.len() != opening_batch.num_groups()
        || materials.len() != opening_batch.num_groups()
    {
        return Err(AkitaError::Internal(format!(
            "retained relation payload group count mismatch: expected {}, actual {}",
            opening_batch.num_groups(),
            commitments.len().min(materials.len()),
        )));
    }
    let mut inner = Vec::with_capacity(materials.len());
    let mut outer = Vec::with_capacity(materials.len());
    for material in materials {
        inner.push(crate::opaque::OpaqueInnerRelationState::new(
            material.inner,
            material.source_count,
        ));
        outer.push(
            material
                .compression
                .map(crate::opaque::OpaqueCompressionState::new),
        );
    }
    let order = if level.has_preceding_groups() {
        opening_batch.root_group_order()?
    } else {
        (0..opening_batch.num_groups()).collect()
    };
    if level.payload_mode.is_compressed() {
        let sources = order
            .iter()
            .enumerate()
            .map(|(relation_group_index, &group_index)| {
                let (planned_group_index, plan) =
                    layout.group_compression_plan(relation_group_index)?;
                let commitment = commitments.get(group_index).ok_or_else(|| {
                    AkitaError::Internal(
                        "compressed relation payload public commitment is missing".into(),
                    )
                })?;
                if planned_group_index != group_index
                    || commitment.coeff_len() != plan.terminal_coefficients()
                {
                    return Err(AkitaError::InvalidInput(
                        "batched prover received a malformed compressed commitment".into(),
                    ));
                }
                let material = outer
                    .get_mut(group_index)
                    .and_then(Option::take)
                    .ok_or_else(|| {
                        AkitaError::Internal(
                            "compressed relation payload outer material is missing or consumed"
                                .into(),
                        )
                    })?
                    .into_material();
                CompressionSourceWitness::from_outer_state(
                    group_index,
                    plan,
                    material,
                    commitment.coeffs().to_vec(),
                    level.ring_relation_mode,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let (compression, report) = materialize_compression_witness(
            ring_switch_ctx,
            layout,
            sources,
            v,
            level.ring_relation_mode,
        )?;
        let opening = compression.source(CompressionSourceId::Opening)?;
        let opening_ring_dimension = opening
            .witness()
            .plan()
            .maps()
            .last()
            .ok_or_else(|| {
                AkitaError::Internal("opening compression witness has no terminal map".into())
            })?
            .ring_dimension();
        let opening_payload = RingVec::from_coeffs_with_ring_dim(
            opening.terminal.coefficients().to_vec(),
            opening_ring_dimension,
        )?;
        let group_payloads = (0..layout.groups.len())
            .map(|relation_group_index| {
                let (group_index, _) = layout.group_compression_plan(relation_group_index)?;
                Ok(compression
                    .source(CompressionSourceId::Outer { group_index })?
                    .terminal
                    .coefficients())
            })
            .collect::<Result<Vec<_>, AkitaError>>()?;
        let relation_rhs = akita_types::assemble_compressed_relation_rhs(
            layout,
            &group_payloads,
            opening.terminal.coefficients(),
        )?;
        tracing::info!(
            sources = report.sources,
            maps = report.maps,
            batches = report.batches.len(),
            source_bytes = report.source_bytes,
            terminal_bytes = report.terminal_bytes,
            retained_bytes = report.retained_packed_witness_bytes,
            peak_scratch_bytes = report.executor_peak_scratch_bytes,
            "materialized compression witness"
        );
        return Ok(PreparedRelationPayload {
            inner,
            relation_rhs,
            opening_payload,
            opening_payload_ring_dimension: opening_ring_dimension,
            compression: Some(compression),
        });
    }

    let mut coefficients = Vec::new();
    for &group_index in &order {
        let commitment = commitments.get(group_index).ok_or_else(|| {
            AkitaError::Internal("raw relation payload public commitment is missing".into())
        })?;
        let dims = level.group_role_dims_geometry(opening_batch, group_index)?;
        let params = level.group_params_geometry(opening_batch, group_index)?;
        if !commitment.can_decode_vec(dims.d_b())
            || commitment.coeff_len() / dims.d_b() != params.logical_b_rows_len()?
        {
            return Err(AkitaError::InvalidInput(
                "batched prover received a malformed raw commitment".into(),
            ));
        }
        coefficients.extend_from_slice(commitment.coeffs());
    }
    let commitment_rows = RingVec::from_coeffs(coefficients);
    Ok(PreparedRelationPayload {
        inner,
        relation_rhs: akita_types::assemble_relation_rhs(layout, v, &commitment_rows)?,
        opening_payload: v.clone(),
        opening_payload_ring_dimension: level.role_dims().d_d(),
        compression: None,
    })
}

pub(super) type GroupFoldedOpening<F> = akita_types::OpeningFamily<
    Arc<RingVec<F>>,
    crate::arithmetic::coefficient_packing_fold::CoefficientPackingFoldProduct<F>,
>;
