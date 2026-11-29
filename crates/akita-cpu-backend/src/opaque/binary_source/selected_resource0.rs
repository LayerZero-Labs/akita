//! Source-aware physical admission for the one selected typed-prefix receiver.
//! Source support, source domain and ordinary key capacity are distinct. This
//! module grants no lease and never changes the generic legacy envelope guard.
use crate::commitment::CommitmentExecutionPlan;
use crate::native_root::CpuSelectedSetup;
use akita_error::{checked, AkitaError};
use akita_params::{
    layout::selected_response::{TYPED_PREFIX_DOMAIN_CELLS, TYPED_PREFIX_NATURAL_CELLS},
    selected_magnetar::{
        MatrixPosition, SelectedCopy, SelectedModulus, ORDINARY_SHARED_PREFIX_COEFFICIENTS,
    },
    CommitmentPayloadMode, CommitmentSetupMatrixShape, FoldSchedule, OpeningClaimsLayout,
    SetupPrefixSlotId,
};
use akita_types::binary_source::{SelectedRootLayout, SelectedSetupMaterial};
use jolt_field::{CanonicalBytes, Prime128Offset275 as P};

/// Slot side validations over the actual constructor-owned source. Passing
/// these shape/support checks alone does not establish coefficient provenance.
pub(super) fn validate_slot_source(
    material: &SelectedSetupMaterial,
    slot: &SetupPrefixSlotId,
    coefficients: &[P],
    key_len: usize,
) -> Result<usize, AkitaError> {
    let layout = SelectedRootLayout::new(material.clone())?;
    let typed = layout.typed_prefix()?;
    slot.commitment_profile.validate(128)?;
    slot.commitment_profile
        .validate_setup_prefix_geometry(slot.natural_len)?;
    let domain = slot.n_prefix()?;
    if slot.natural_len != TYPED_PREFIX_NATURAL_CELLS
        || typed.natural_len != slot.natural_len
        || domain != TYPED_PREFIX_DOMAIN_CELLS
        || typed.domain_len != domain
        || coefficients.len() != domain
        || key_len
            != usize::try_from(ORDINARY_SHARED_PREFIX_COEFFICIENTS)
                .map_err(|_| AkitaError::InvalidProof)?
    {
        return Err(AkitaError::InvalidSetup(
            "selected source/domain/key extents".into(),
        ));
    }
    layout.validate_setup_source_padding(coefficients)?;
    // Retain the legacy slot's compression construction/overflow checks even
    // though its actual selected consuming plan is Raw and emits full B.
    let compression = slot.commitment_profile.outer_compression_plan()?;
    let compression_required = compression.max_setup_field_elements()?;
    let required = akita_params::commit_only_setup_field_elements(
        &slot.commitment_profile.inner.matrix,
        &slot.commitment_profile.outer.matrix,
        slot.commitment_profile.outer_slice_count,
    )?;
    if required > key_len || compression_required > key_len {
        return Err(AkitaError::InvalidSetup(
            "selected typed commitment physical capacity".into(),
        ));
    }
    Ok(required)
}

pub(super) fn validate(
    setup: &CpuSelectedSetup,
    material: &SelectedSetupMaterial,
    plan: &FoldSchedule,
    layout: &OpeningClaimsLayout,
    copy: u8,
) -> Result<(), AkitaError> {
    let params = &plan.root.params;
    let prepared = setup.backend.prepared()?;
    let key_len = prepared.expanded.shared_matrix().as_field_slice().len();
    let exact_key = usize::try_from(ORDINARY_SHARED_PREFIX_COEFFICIENTS)
        .map_err(|_| AkitaError::InvalidProof)?;
    if !material.same_material(&setup.material)
        || key_len != exact_key
        || prepared.expanded.descriptor.num_field_elements != exact_key
        || exact_key != 40_370_176
        || params.payload_mode != CommitmentPayloadMode::Raw
    {
        return Err(AkitaError::InvalidSetup(
            "selected actual ordinary key capacity".into(),
        ));
    }
    let slot = params
        .setup_prefix()
        .and_then(|p| p.slot_id())
        .ok_or(AkitaError::InvalidProof)?;
    let handle = &setup.prefix.commitment_handle;
    if slot != setup.prefix.public.id
        || handle.owner != setup.backend.owner_id()
        || handle.committed.parameters != slot.commitment_profile
        || handle.committed.metadata.num_polynomials() != 1
        || handle.committed.metadata.num_vars() != 26
        || handle.committed.retained.is_none()
        || setup.prefix.public.commitment.rows.len() != 1
        || setup.prefix.public.commitment.rows.first() != Some(&handle.committed.public.0)
        || plan.root_accumulated_setup_prefix_len != TYPED_PREFIX_DOMAIN_CELLS
        || plan
            .recursive_folds
            .iter()
            .any(|f| f.params.setup_prefix().is_some())
    {
        return Err(AkitaError::InvalidSetup(
            "selected actual source/slot/public identity".into(),
        ));
    }
    let source = handle
        .committed
        .source
        .retained_coefficients()
        .ok_or(AkitaError::InvalidProof)?;
    let typed_required = validate_slot_source(material, &slot, source, key_len)?;
    let payload = handle.committed.public.0.coeffs();
    if payload.len() != 256 {
        return Err(AkitaError::InvalidProof);
    }
    let mut actual_b = [0; 4096];
    for (value, bytes) in payload.iter().zip(actual_b.chunks_exact_mut(16)) {
        value.to_bytes_le(bytes);
    }
    if &actual_b != setup.setup_commitment_bytes() {
        return Err(AkitaError::InvalidProof);
    }
    params.witness_chunk.validate()?;
    for group in params.groups() {
        akita_params::validate_role_dims_for_field::<P>(
            group.role_dims(params.open().matrix.ring_dimension()),
        )?;
    }
    let group0 = CommitmentExecutionPlan::for_relation_group(params, layout, 0, 0)?;
    let group1 = CommitmentExecutionPlan::for_relation_group(params, layout, 1, 0)?;
    let successor = plan
        .recursive_folds
        .first()
        .ok_or(AkitaError::InvalidProof)?;
    let next = CommitmentExecutionPlan::for_recursive(&successor.params, 0, 1)?;
    let first = params.groups().first().ok_or(AkitaError::InvalidProof)?;
    let own = params.groups().get(1).ok_or(AkitaError::InvalidProof)?;
    let next_profile = &successor.params.own_group().profile;
    let open = params.open().matrix;
    let terms = [
        (
            MatrixPosition::SetupPrefixA,
            first.profile.inner.matrix.output_rank(),
            first.inner_width(),
            first.profile.inner.matrix.ring_dimension(),
            first
                .profile
                .inner
                .matrix
                .coeff_linf_bound()
                .ok_or(AkitaError::InvalidProof)?,
            22_020_096usize,
        ),
        (
            MatrixPosition::SetupPrefixB,
            first.profile.outer.matrix.output_rank(),
            first.outer_width(),
            first.profile.outer.matrix.ring_dimension(),
            first.profile.outer.matrix.coeff_linf_bound(),
            40_370_176,
        ),
        (
            MatrixPosition::FinalA(0),
            own.profile.inner.matrix.output_rank(),
            own.inner_width(),
            own.profile.inner.matrix.ring_dimension(),
            own.profile
                .inner
                .matrix
                .coeff_linf_bound()
                .ok_or(AkitaError::InvalidProof)?,
            3_670_016,
        ),
        (
            MatrixPosition::FinalB(0),
            own.profile.outer.matrix.output_rank(),
            own.outer_width(),
            own.profile.outer.matrix.ring_dimension(),
            own.profile.outer.matrix.coeff_linf_bound(),
            7_451_136,
        ),
        (
            MatrixPosition::SharedD(0),
            open.output_rank(),
            params.d_matrix_width(),
            open.ring_dimension(),
            open.coeff_linf_bound(),
            2_694_912,
        ),
        (
            MatrixPosition::FinalA(1),
            next_profile.inner.matrix.output_rank(),
            next_profile.inner.matrix.input_width(),
            next_profile.inner.matrix.ring_dimension(),
            next_profile
                .inner
                .matrix
                .coeff_linf_bound()
                .ok_or(AkitaError::InvalidProof)?,
            9_961_472,
        ),
        (
            MatrixPosition::FinalB(1),
            next_profile.outer.matrix.output_rank(),
            next_profile.outer.matrix.input_width(),
            next_profile.outer.matrix.ring_dimension(),
            next_profile.outer.matrix.coeff_linf_bound(),
            4_253_568,
        ),
    ];
    let copy = match copy {
        1 => SelectedCopy::Protected,
        2 => SelectedCopy::Second,
        _ => return Err(AkitaError::InvalidProof),
    };
    let mut maximum = 0;
    for (position, rank, width, degree, bound, expected) in terms {
        let matrix = material.matrix(copy, position)?;
        let shape = matrix.spec().shape;
        let count = checked::product([rank, width, degree]).ok_or(AkitaError::InvalidProof)?;
        if shape.modulus != SelectedModulus::P128
            || shape.rank as usize != rank
            || usize::try_from(shape.width).map_err(|_| AkitaError::InvalidProof)? != width
            || shape.degree as usize != degree
            || shape.coefficient_bound != bound
            || usize::try_from(matrix.coefficient_count()?).map_err(|_| AkitaError::InvalidProof)?
                != count
            || count != expected
        {
            return Err(AkitaError::InvalidSetup(
                "selected resource0 registered physical occurrence".into(),
            ));
        }
        maximum = maximum.max(count);
    }
    let d_required = akita_params::commitment_execution_setup_field_elements(
        CommitmentSetupMatrixShape {
            rows: open.output_rank(),
            columns: params.d_matrix_width(),
            ring_dimension: open.ring_dimension(),
        },
        None,
        None,
    )?;
    let required = [
        typed_required,
        group0.max_setup_field_elements()?,
        group1.max_setup_field_elements()?,
        d_required,
        next.max_setup_field_elements()?,
    ]
    .into_iter()
    .max()
    .ok_or(AkitaError::InvalidProof)?;
    if required != exact_key || maximum != exact_key {
        return Err(AkitaError::InvalidSetup(
            "selected resource0 physical maximum".into(),
        ));
    }
    Ok(())
}
