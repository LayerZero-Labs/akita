use super::{CpuBackend, CpuPreparedSetup};
use crate::commitment::{
    for_each_outer_slice_input, BackendStateRef, CommitmentStateBinding, InnerCommitOperation,
    InnerCommitOutput, InnerImage, InnerImageExportOperation, InnerImageInput,
    OuterCommitOperation, OuterCommitPlan, ResolvedCommitSource, StateOwnerCapability,
};
use crate::kernels::linear::{decompose_commit_block_rows_into, SecretDigitSpanSpec};
use crate::opaque::{CommitInnerPlan, DigitRowsComputeBackend};
use crate::sources::block_digits::WipingRingDigits;
use akita_algebra::ring::cyclotomic::BalancedDecomposePow2Params;
use akita_error::{checked, AkitaError};
use akita_params::dispatch_for_field;
use akita_types::RingVec;
use jolt_field::solinas::parallel::*;
use jolt_field::{CanonicalEncoding, Field, Unreduced, WithCommitAccumulator};
use std::mem::size_of;
use std::sync::Arc;
use zeroize::Zeroizing;

fn compute_outer_commitment_from_rows<F, B, const D_A: usize, const D_B: usize>(
    backend: &B,
    prepared: &B::PreparedSetup,
    inner_rows: &[&RingVec<F>],
    inner_plan: &CommitInnerPlan,
    outer_plan: &OuterCommitPlan,
    randomness: &[i8],
    source_is_secret: bool,
) -> Result<RingVec<F>, AkitaError>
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
    let geometry = outer_plan.geometry();
    if inner_plan.num_live_blocks != geometry.num_live_blocks() {
        return Err(AkitaError::Internal(
            "inner commitment block count disagrees with frozen outer geometry".into(),
        ));
    }
    let log_basis = outer_plan.log_basis_outer();
    let secret_span = match (
        randomness.is_empty(),
        outer_plan.effective_randomness_log_basis()?,
    ) {
        (true, _) => source_is_secret.then(|| SecretDigitSpanSpec::uniform(log_basis)),
        (false, Some(mask_log_basis)) => Some(SecretDigitSpanSpec::split(
            geometry.message_input_width(),
            log_basis,
            mask_log_basis,
        )),
        (false, None) => {
            return Err(AkitaError::Internal(
                "B randomness is present without a mask alphabet".into(),
            ));
        }
    };
    let secret = secret_span.is_some();
    let per_block = geometry.ring_elements_per_block_per_polynomial();
    let num_digits = outer_plan.num_digits_outer();
    if D_B == 0
        || !D_A.is_multiple_of(D_B)
        || per_block == 0
        || checked::product([inner_plan.n_a, D_A / D_B, num_digits]) != Some(per_block)
    {
        return Err(AkitaError::Internal(
            "outer commitment digits disagree with frozen block geometry".into(),
        ));
    }
    let expected_rows = inner_plan
        .num_live_blocks
        .checked_mul(inner_plan.n_a)
        .ok_or_else(|| AkitaError::Internal("inner commitment row count overflow".into()))?;
    let plane_count = inner_plan
        .num_live_blocks
        .checked_mul(per_block)
        .ok_or_else(|| AkitaError::Internal("outer commitment plane count overflow".into()))?;
    let params = BalancedDecomposePow2Params::new(num_digits, log_basis);
    let prepared_polynomials = cfg_into_iter!(inner_rows)
        .map(|rows| {
            if rows.ring_dim() != D_A || rows.count() != expected_rows {
                return Err(AkitaError::Internal(
                    "resident inner commitment row shape is invalid".into(),
                ));
            }
            let typed = rows.as_ring_slice::<D_A>().map_err(|_| {
                AkitaError::Internal("resident inner commitment ring storage is invalid".into())
            })?;
            let mut planes = WipingRingDigits::<i8, D_B>::zeroed(0, plane_count, secret);
            cfg_chunks_mut!(planes, per_block)
                .zip(cfg_chunks!(typed, inner_plan.n_a))
                .for_each(|(dst, rows)| {
                    decompose_commit_block_rows_into(rows, dst, &params, secret);
                });
            Ok(planes)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let polynomial_planes = prepared_polynomials.iter().map(std::ops::Deref::deref);
    let randomness = randomness_planes::<D_B>(randomness)?;
    let slice_count = geometry.slice_count().get();
    let n_b = outer_plan.n_b();
    let row_batches = if let Some(span_spec) = secret_span {
        let mut inputs = Vec::with_capacity(slice_count);
        for_each_outer_slice_input::<D_B>(
            polynomial_planes,
            &randomness,
            geometry,
            secret,
            |input| {
                inputs.push(Zeroizing::new(input.to_vec()));
                Ok(())
            },
        )?;
        let input_refs = inputs
            .iter()
            .map(|input| input.as_slice())
            .collect::<Vec<_>>();
        backend.digit_rows_secret::<D_B>(prepared, n_b, &input_refs, span_spec)?
    } else {
        let mut inputs = Vec::with_capacity(slice_count);
        for_each_outer_slice_input::<D_B>(
            polynomial_planes,
            &randomness,
            geometry,
            secret,
            |input| {
                inputs.push(input.to_vec());
                Ok(())
            },
        )?;
        let input_refs = inputs.iter().map(Vec::as_slice).collect::<Vec<_>>();
        backend.digit_rows::<D_B>(prepared, n_b, &input_refs, log_basis)?
    };
    if row_batches.len() != slice_count || row_batches.iter().any(|rows| rows.len() != n_b) {
        return Err(AkitaError::Internal(format!(
            "backend returned B commitment row shape {:?}, expected {slice_count} batches of {n_b} rows",
            row_batches.iter().map(Vec::len).collect::<Vec<_>>(),
        )));
    }
    let mut stacked = Vec::with_capacity(geometry.logical_output_rows(n_b)?);
    stacked.extend(row_batches.into_iter().flatten());
    let u = RingVec::from_ring_elems(&stacked);
    let expected_coefficients = outer_plan.output_coefficient_len()?;
    if u.coeff_len() != expected_coefficients {
        return Err(AkitaError::Internal(format!(
            "backend returned {} outer commitment coefficients, expected {expected_coefficients}",
            u.coeff_len()
        )));
    }
    Ok(u)
}

/// View flat slice-major randomness coefficients as `D`-coefficient rings.
pub(crate) fn randomness_planes<const D: usize>(
    randomness: &[i8],
) -> Result<Zeroizing<Vec<[i8; D]>>, AkitaError> {
    let (planes, remainder) = randomness.as_chunks::<D>();
    if !remainder.is_empty() {
        return Err(AkitaError::Internal(
            "hiding randomness is not a whole number of rings".into(),
        ));
    }
    Ok(Zeroizing::new(planes.to_vec()))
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
        randomness: &[i8],
        source_is_secret: bool,
    ) -> Result<RingVec<F>, AkitaError>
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
                    randomness,
                    source_is_secret,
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
        randomness: &[i8],
        source_is_secret: bool,
    ) -> Result<RingVec<F>, AkitaError> {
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
                    self.commit_rows(&inner_plan, outer_plan, &rows, randomness, source_is_secret)
                })
            }
            InnerImageInput::HostRows(rows) => {
                let rows = rows.iter().collect::<Vec<_>>();
                self.commit_rows(&inner_plan, outer_plan, &rows, randomness, source_is_secret)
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
