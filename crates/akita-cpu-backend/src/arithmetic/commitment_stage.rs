use super::{CpuBackend, CpuPreparedSetup};
use crate::commitment::{
    for_each_outer_slice_input, full_outer_slice_views, BackendStateRef, CommitmentStateBinding,
    InnerCommitOperation, InnerCommitOutput, InnerImage, InnerImageExportOperation,
    InnerImageInput, OuterCommitOperation, OuterCommitOutput, OuterCommitPlan,
    ResolvedCommitSource, StateOwnerCapability,
};
use crate::kernels::linear::decompose_commit_blocks_into;
use crate::opaque::{CommitInnerPlan, DigitRowsComputeBackend};
use akita_algebra::ring::CyclotomicRing;
use akita_error::{checked, AkitaError};
use akita_params::dispatch_for_field;
use akita_types::{DigitBlocks, RingVec};
use jolt_field::solinas::parallel::*;
use jolt_field::{CanonicalEncoding, Field, Unreduced, WithCommitAccumulator};
use std::mem::size_of;
use std::sync::Arc;

fn compute_outer_commitment_from_rows<F, B, const D_A: usize, const D_B: usize>(
    backend: &B,
    prepared: &B::PreparedSetup,
    inner_rows: &[&RingVec<F>],
    inner_plan: &CommitInnerPlan,
    outer_plan: &OuterCommitPlan,
) -> Result<OuterCommitOutput<F>, AkitaError>
where
    F: Field + CanonicalEncoding,
    B: DigitRowsComputeBackend<F>,
{
    if inner_plan.ring_dimension != D_A || outer_plan.ring_dimension() != D_B {
        return Err(AkitaError::Internal(
            "commitment stage plan ring dimensions disagree with dispatch".into(),
        ));
    }
    if outer_plan.geometry().num_polynomials() != inner_rows.len() {
        return Err(AkitaError::Internal(format!(
            "backend returned {} inner commitments for {} sources",
            inner_rows.len(),
            outer_plan.geometry().num_polynomials()
        )));
    }
    // `T_T` is one shift of the whole segment, so it spans one source.
    #[cfg(feature = "projected-l2")]
    if outer_plan.shifts_inner_image() && inner_rows.len() != 1 {
        return Err(AkitaError::Internal(
            "a shifted inner image spans more than one commitment source".into(),
        ));
    }
    let prepared_polynomials = cfg_into_iter!(inner_rows)
        .map(|rows| outer_digits::<F, D_A, D_B>(rows, inner_plan, outer_plan))
        .collect::<Result<Vec<_>, _>>()?;
    let typed_u = commit_outer_slices::<F, _, D_B>(
        backend,
        prepared,
        outer_plan.n_b(),
        prepared_polynomials.iter().map(|(t_hat, _)| t_hat),
        // Extension seam: outer hiding randomness columns, zero width on main (akita#120). No
        // commitment route samples B randomness, so every frozen profile it
        // commits has a zero randomness width.
        &[],
        outer_plan.geometry(),
        outer_plan.digit_bound()?,
    )?;
    let u = RingVec::from_ring_elems(&typed_u);
    let expected_coefficients = outer_plan.output_coefficient_len()?;
    if u.coeff_len() != expected_coefficients {
        return Err(AkitaError::Internal(format!(
            "backend returned {} outer commitment coefficients, expected {expected_coefficients}",
            u.coeff_len()
        )));
    }
    Ok(OuterCommitOutput {
        u,
        #[cfg(feature = "projected-l2")]
        inner_image_shift: prepared_polynomials.first().and_then(|(_, shift)| *shift),
    })
}

/// The digits `t̂` the B stage of `outer_plan` commits for one source's inner
/// rows, with `T_T` when the plan shifts them to decompose `x̄ + T_T·1`
/// ([`crate::projected_l2::shift_field_planes`]). The consuming level's
/// witness build shifts the same rows' digits the same way and checks its
/// shift against the `T_T` sent.
fn outer_digits<F, const D_A: usize, const D_B: usize>(
    rows: &RingVec<F>,
    inner_plan: &CommitInnerPlan,
    outer_plan: &OuterCommitPlan,
) -> Result<(DigitBlocks, Option<F>), AkitaError>
where
    F: Field + CanonicalEncoding,
{
    let expected_rows = inner_plan
        .num_live_blocks
        .checked_mul(inner_plan.n_a)
        .ok_or_else(|| AkitaError::Internal("inner commitment row count overflow".into()))?;
    if rows.ring_dim() != D_A || rows.count() != expected_rows {
        return Err(AkitaError::Internal(
            "resident inner commitment row shape is invalid".into(),
        ));
    }
    let typed = rows.as_ring_slice::<D_A>().map_err(|_| {
        AkitaError::Internal("resident inner commitment ring storage is invalid".into())
    })?;
    let blocks = typed.chunks_exact(inner_plan.n_a).collect::<Vec<_>>();
    if blocks.len() != inner_plan.num_live_blocks {
        return Err(AkitaError::Internal(
            "resident inner commitment block geometry is invalid".into(),
        ));
    }
    let (depth, log_basis) = (outer_plan.num_digits_outer(), outer_plan.log_basis_outer());
    #[cfg_attr(not(feature = "projected-l2"), expect(unused_mut))]
    let mut t_hat = decompose_commit_blocks_into::<F, D_A, D_B>(&blocks, depth, log_basis)?;
    #[cfg(feature = "projected-l2")]
    if outer_plan.shifts_inner_image() {
        let shift = crate::projected_l2::shift_field_planes::<F, D_B>(
            t_hat.typed_planes_mut::<D_B>()?,
            depth,
            log_basis,
        )?;
        return Ok((t_hat, Some(shift)));
    }
    Ok((t_hat, None))
}

/// Commit every B slice of one group, appending `randomness` (slice-major,
/// `geometry.blinding_cols()` rings per slice) after each slice's
/// message columns.
fn commit_outer_slices<'a, F, B, const D_B: usize>(
    backend: &B,
    prepared: &B::PreparedSetup,
    n_b: usize,
    polynomial_digits: impl IntoIterator<Item = &'a DigitBlocks>,
    randomness: &[[i8; D_B]],
    geometry: &akita_params::CommitmentSliceGeometry,
    digit_bound: u64,
) -> Result<Vec<CyclotomicRing<F, D_B>>, AkitaError>
where
    F: Field + CanonicalEncoding,
    B: DigitRowsComputeBackend<F>,
{
    let per_block = geometry.ring_elements_per_block_per_polynomial();
    let num_live_blocks = geometry
        .block_ranges()
        .last()
        .map(|range| range.end)
        .ok_or_else(|| AkitaError::Internal("outer commitment stage has no B slices".into()))?;
    let polynomial_planes = polynomial_digits
        .into_iter()
        .map(|digits| {
            if digits.block_count() != num_live_blocks
                || digits.block_sizes().iter().any(|&size| size != per_block)
            {
                return Err(AkitaError::Internal(
                    "outer commitment digits disagree with frozen block geometry".into(),
                ));
            }
            digits.typed_planes::<D_B>()
        })
        .collect::<Result<Vec<_>, AkitaError>>()?;
    let expected_batches = geometry.slice_count().get();
    let owned;
    let input_refs = if let Some(views) =
        full_outer_slice_views(&polynomial_planes, geometry).filter(|_| randomness.is_empty())
    {
        views.collect::<Vec<_>>()
    } else {
        let mut slices = Vec::with_capacity(expected_batches);
        for_each_outer_slice_input::<D_B>(polynomial_planes, randomness, geometry, |input| {
            slices.push(input.to_vec());
            Ok(())
        })?;
        owned = slices;
        owned.iter().map(Vec::as_slice).collect()
    };
    let row_batches = backend.digit_rows::<D_B>(prepared, n_b, &input_refs, digit_bound)?;
    if row_batches.len() != expected_batches || row_batches.iter().any(|rows| rows.len() != n_b) {
        return Err(AkitaError::Internal(format!(
            "backend returned B commitment row shape {:?}, expected {expected_batches} batches of {n_b} rows",
            row_batches.iter().map(Vec::len).collect::<Vec<_>>(),
        )));
    }
    let mut stacked = Vec::with_capacity(geometry.logical_output_rows(n_b)?);
    stacked.extend(row_batches.into_iter().flatten());
    Ok(stacked)
}

struct CpuInnerImageStore<F: Field> {
    owner: StateOwnerCapability<InnerImage>,
    marker: std::marker::PhantomData<fn() -> F>,
}

impl<F: Field> Clone for CpuInnerImageStore<F> {
    fn clone(&self) -> Self {
        Self {
            owner: self.owner.clone(),
            marker: std::marker::PhantomData,
        }
    }
}

impl<F: Field + 'static> CpuInnerImageStore<F> {
    fn with_witnesses<R>(
        &self,
        image: &BackendStateRef<InnerImage>,
        consume: impl FnOnce(&[RingVec<F>]) -> Result<R, AkitaError>,
    ) -> Result<R, AkitaError> {
        consume(self.owner.value::<Vec<RingVec<F>>>(image)?)
    }

    fn export_rows(
        &self,
        plan: &CommitInnerPlan,
        image: &BackendStateRef<InnerImage>,
    ) -> Result<Vec<RingVec<F>>, AkitaError> {
        if image.binding().inner_plan() != plan {
            return Err(AkitaError::InvalidInput(
                "CPU inner export plan disagrees with resident state".into(),
            ));
        }
        let expected_coefficients =
            checked::product([plan.num_live_blocks, plan.n_a, plan.ring_dimension])
                .ok_or_else(|| AkitaError::Internal("CPU inner export extent overflow".into()))?;
        self.with_witnesses(image, |witnesses| {
            if witnesses.len() != image.binding().source_count() {
                return Err(AkitaError::Internal(
                    "CPU inner export source count is invalid".into(),
                ));
            }
            witnesses
                .iter()
                .map(|witness| {
                    if witness.ring_dim() != plan.ring_dimension
                        || witness.coeff_len() != expected_coefficients
                    {
                        return Err(AkitaError::Internal(
                            "CPU inner export row shape is invalid".into(),
                        ));
                    }
                    Ok(witness.clone())
                })
                .collect()
        })
    }

    fn consume_rows(
        &self,
        plan: &CommitInnerPlan,
        image: BackendStateRef<InnerImage>,
    ) -> Result<Vec<RingVec<F>>, AkitaError> {
        if image.binding().inner_plan() != plan {
            return Err(AkitaError::InvalidInput(
                "CPU inner export plan disagrees with resident state".into(),
            ));
        }
        let source_count = image.binding().source_count();
        let expected_coefficients =
            checked::product([plan.num_live_blocks, plan.n_a, plan.ring_dimension])
                .ok_or_else(|| AkitaError::Internal("CPU inner consume extent overflow".into()))?;
        match self.owner.try_unwrap::<Vec<RingVec<F>>>(image)? {
            Ok(witnesses) => {
                if witnesses.len() != source_count {
                    return Err(AkitaError::Internal(
                        "CPU inner consume source count is invalid".into(),
                    ));
                }
                witnesses
                    .into_iter()
                    .map(|witness| {
                        if witness.ring_dim() != plan.ring_dimension
                            || witness.coeff_len() != expected_coefficients
                        {
                            return Err(AkitaError::Internal(
                                "CPU inner consume row shape is invalid".into(),
                            ));
                        }
                        Ok(witness)
                    })
                    .collect()
            }
            Err(shared) => self.export_rows(plan, &shared),
        }
    }
}

struct CpuInnerImageExporter<F: Field> {
    storage: CpuInnerImageStore<F>,
}

impl<F: Field + 'static> InnerImageExportOperation<F> for CpuInnerImageExporter<F> {
    fn export_inner_rows(
        &self,
        plan: &CommitInnerPlan,
        image: &BackendStateRef<InnerImage>,
    ) -> Result<Vec<RingVec<F>>, AkitaError> {
        self.storage.export_rows(plan, image)
    }

    fn consume_inner_rows(
        &self,
        plan: &CommitInnerPlan,
        image: BackendStateRef<InnerImage>,
    ) -> Result<Vec<RingVec<F>>, AkitaError> {
        self.storage.consume_rows(plan, image)
    }
}

/// CPU inner-stage operation whose returned state directly owns its witnesses.
pub(crate) struct CpuInnerCommitOperation<'a, F: Field, E> {
    backend: &'a CpuBackend<F, E>,
    prepared: &'a CpuPreparedSetup<F>,
    storage: CpuInnerImageStore<F>,
}

impl<'a, F: Field, E> CpuInnerCommitOperation<'a, F, E> {
    /// Construct a CPU inner operation for a custom commitment executor.
    pub(crate) fn new(backend: &'a CpuBackend<F, E>, prepared: &'a CpuPreparedSetup<F>) -> Self {
        Self {
            backend,
            prepared,
            storage: CpuInnerImageStore {
                owner: StateOwnerCapability::new(),
                marker: std::marker::PhantomData,
            },
        }
    }

    /// State owner used by this operation and compatible outer stages.
    pub(crate) fn owner(&self) -> &StateOwnerCapability<InnerImage> {
        &self.storage.owner
    }

    /// Exporter for crossing from this resident CPU image to another stage owner.
    pub(crate) fn portable_exporter(&self) -> Arc<dyn InnerImageExportOperation<F>>
    where
        F: 'static,
    {
        Arc::new(CpuInnerImageExporter {
            storage: self.storage.clone(),
        })
    }
}

impl<F, E> InnerCommitOperation<F> for CpuInnerCommitOperation<'_, F, E>
where
    F: Field + CanonicalEncoding + Unreduced + WithCommitAccumulator + 'static,
{
    fn commit_inner(
        &self,
        binding: &CommitmentStateBinding,
        plan: &CommitInnerPlan,
        sources: &[ResolvedCommitSource<'_, F>],
    ) -> Result<InnerCommitOutput, AkitaError> {
        if binding.inner_plan() != plan || binding.source_count() != sources.len() {
            return Err(AkitaError::InvalidInput(
                "CPU inner stage request disagrees with its registration binding".into(),
            ));
        }
        let images = if sources
            .first()
            .and_then(ResolvedCommitSource::external)
            .is_some()
        {
            // An external operation has no small-modulus inner stage; it would
            // commit under the field's matrix.
            if plan.inner_modulus != akita_params::InnerCommitModulus::Field {
                return Err(AkitaError::InvalidInput(
                    "small-modulus commitment requires signed-block sources".into(),
                ));
            }
            if sources.iter().any(|source| source.external().is_none()) {
                return Err(AkitaError::InvalidInput(
                    "CPU inner stage cannot mix external and standard source paths".into(),
                ));
            }
            let first = sources[0].external().ok_or_else(|| {
                AkitaError::InvalidInput("external CPU source group is empty".into())
            })?;
            let identity = first.operation().identity();
            let capability = first.input().capability();
            let mut inputs = Vec::with_capacity(sources.len());
            for source in sources {
                source.validate_plan(plan)?;
                let external = source.external().ok_or_else(|| {
                    AkitaError::InvalidInput(
                        "CPU inner stage cannot mix external and standard source paths".into(),
                    )
                })?;
                if external.operation().identity() != identity
                    || external.input().capability() != capability
                {
                    return Err(AkitaError::InvalidInput(
                        "external CPU source group is not operation-homogeneous".into(),
                    ));
                }
                inputs.push(*external.input());
            }
            first
                .operation()
                .commit_group(plan, &inputs, self.prepared)?
        } else {
            if sources.iter().any(|source| source.external().is_some()) {
                return Err(AkitaError::InvalidInput(
                    "CPU inner stage cannot mix standard and external source paths".into(),
                ));
            }
            dispatch_for_field!(
                akita_params::ProtocolDispatchSlot::Role(akita_params::RingRole::Inner),
                F,
                plan.ring_dimension,
                |D| self
                    .backend
                    .commit_resolved_inner_host::<D>(self.prepared, sources, *plan,)
            )?
        };
        let retained_coefficients = images.iter().try_fold(0usize, |total, image| {
            total.checked_add(image.coeff_len()).ok_or_else(|| {
                AkitaError::InvalidInput("CPU inner retained extent overflow".into())
            })
        })?;
        let retained_bytes = checked::product([retained_coefficients, size_of::<F>()])
            .ok_or_else(|| AkitaError::InvalidInput("CPU inner retained bytes overflow".into()))?;
        Ok(InnerCommitOutput::new(self.storage.owner.bind(
            binding.clone(),
            retained_bytes,
            images,
        )))
    }
}

impl<F, E> InnerImageExportOperation<F> for CpuInnerCommitOperation<'_, F, E>
where
    F: Field + CanonicalEncoding + Unreduced + WithCommitAccumulator + 'static,
{
    fn export_inner_rows(
        &self,
        plan: &CommitInnerPlan,
        image: &crate::commitment::BackendStateRef<InnerImage>,
    ) -> Result<Vec<RingVec<F>>, AkitaError> {
        self.storage.export_rows(plan, image)
    }

    fn consume_inner_rows(
        &self,
        plan: &CommitInnerPlan,
        image: BackendStateRef<InnerImage>,
    ) -> Result<Vec<RingVec<F>>, AkitaError> {
        self.storage.consume_rows(plan, image)
    }
}

/// CPU outer-stage operation over resident or explicitly exported inner rows.
pub(crate) struct CpuOuterCommitOperation<'a, F: Field, E> {
    backend: &'a CpuBackend<F, E>,
    prepared: &'a CpuPreparedSetup<F>,
    inner_storage: CpuInnerImageStore<F>,
}

impl<'a, F: Field, E> CpuOuterCommitOperation<'a, F, E> {
    /// Construct a CPU outer operation for a custom commitment executor.
    pub(crate) fn new(
        backend: &'a CpuBackend<F, E>,
        prepared: &'a CpuPreparedSetup<F>,
        inner: &CpuInnerCommitOperation<'a, F, E>,
    ) -> Self {
        Self {
            backend,
            prepared,
            inner_storage: inner.storage.clone(),
        }
    }

    fn commit_rows(
        &self,
        inner_plan: &CommitInnerPlan,
        outer_plan: &OuterCommitPlan,
        rows: &[&RingVec<F>],
    ) -> Result<OuterCommitOutput<F>, AkitaError>
    where
        F: CanonicalEncoding,
    {
        dispatch_for_field!(
            akita_params::ProtocolDispatchSlot::Role(akita_params::RingRole::Inner),
            F,
            inner_plan.ring_dimension,
            |D_A| dispatch_for_field!(
                akita_params::ProtocolDispatchSlot::Role(akita_params::RingRole::Outer),
                F,
                outer_plan.ring_dimension(),
                |D_B| compute_outer_commitment_from_rows::<F, CpuBackend<F, E>, D_A, D_B>(
                    self.backend,
                    self.prepared,
                    rows,
                    inner_plan,
                    outer_plan,
                )
            )
        )
    }
}

impl<F, E> OuterCommitOperation<F> for CpuOuterCommitOperation<'_, F, E>
where
    F: Field + CanonicalEncoding + 'static,
{
    fn commit_outer(
        &self,
        plan: &crate::commitment::UncompressedCommitPlan,
        inner: InnerImageInput<'_, F>,
    ) -> Result<OuterCommitOutput<F>, AkitaError> {
        let inner_plan = *plan.inner();
        let outer_plan = plan.outer();
        match inner {
            InnerImageInput::Owned(image) => {
                if image.binding().inner_plan() != plan.inner()
                    || image.binding().source_count() != outer_plan.geometry().num_polynomials()
                {
                    return Err(AkitaError::InvalidInput(
                        "CPU outer stage received an inner image from a different request".into(),
                    ));
                }
                self.inner_storage.with_witnesses(image, |witnesses| {
                    let rows = witnesses.iter().collect::<Vec<_>>();
                    self.commit_rows(&inner_plan, outer_plan, &rows)
                })
            }
            InnerImageInput::HostRows(rows) => {
                let rows = rows.iter().collect::<Vec<_>>();
                self.commit_rows(&inner_plan, outer_plan, &rows)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commitment::{
        compile_commitment_request, BackendKindId, CommitmentRequestCapabilities, CommitmentSource,
        DenseType, PolynomialType,
    };
    use crate::opaque::ComputeBackendSetup;
    use crate::{AkitaProverSetup, DensePoly};
    use akita_params::SetupMatrixCapacity;
    use jolt_field::{Prime128Offset275, Ring};

    type F = Prime128Offset275;

    struct CpuKind;

    #[test]
    fn object_safe_cpu_inner_stage_retains_and_exports_exact_rows() {
        let plan = CommitInnerPlan {
            ring_dimension: 64,
            num_live_blocks: 1,
            n_a: 2,
            num_positions_per_block: 8,
            num_digits_inner: 1,
            log_basis_inner: 1,
            inner_modulus: akita_params::InnerCommitModulus::Field,
        };
        let setup = AkitaProverSetup::<F>::generate_with_capacity(
            9,
            1,
            SetupMatrixCapacity {
                num_field_elements: 2 * 8 * 64,
            },
        )
        .unwrap();
        let backend = CpuBackend::<F, F>::for_arithmetic_tests();
        let prepared = backend.prepare_setup(&setup).unwrap();
        let poly = DensePoly::from_field_evals(9, vec![F::from_u64(1); 512]).unwrap();
        let sources: [&dyn CommitmentSource<F>; 1] = [&poly];
        let resolved = compile_commitment_request(
            &plan,
            &sources,
            &CommitmentRequestCapabilities::split::<()>(
                BackendKindId::of::<CpuKind>("cpu").unwrap(),
                vec![PolynomialType::Dense(DenseType::Coefficients)],
            ),
        )
        .unwrap()
        .materialize(None)
        .unwrap();
        let operation = CpuInnerCommitOperation::new(&backend, &prepared);
        let binding = crate::commitment::CommitmentStateBinding::new(
            setup.expanded.descriptor.clone(),
            plan,
            1,
            None,
            None,
        )
        .unwrap();
        let trait_object: &dyn InnerCommitOperation<F> = &operation;
        let output = trait_object
            .commit_inner(&binding, &plan, &resolved)
            .unwrap();
        let rows = operation.export_inner_rows(&plan, output.image()).unwrap();

        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].ring_dim(), 64);
        assert_eq!(rows[0].coeff_len(), 2 * 64);
        let resident_pointer = operation
            .owner()
            .value::<Vec<RingVec<F>>>(output.image())
            .unwrap()[0]
            .coeffs()
            .as_ptr();
        let moved = operation
            .consume_inner_rows(&plan, output.into_image())
            .unwrap();
        assert_eq!(moved[0].coeffs().as_ptr(), resident_pointer);
    }
}
