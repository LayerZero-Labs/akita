//! The B stage's `T_T` for a level whose stored form shifts `t̂`
//! (`specs/projected-l2-norm-check.md`), committed through the CPU executor in
//! both payload modes.

use crate::commitment::{
    BackendKindId, CommitmentExecutionPlan, CommitmentExecutor, CommitmentExecutorBuilder,
    CommitmentRequestCapabilities, CommitmentSource, CompressionOperationCapabilities,
    InnerImageInput, OuterCommitOperation, OuterCommitOutput, PortableCommitmentHandle,
    PortableStatePolicy, PreparedCommitmentResources, PreparedCompression, PreparedInnerCommitment,
    PreparedOuterCommitment, StageDimensionCapabilities, StageResources, UncompressedCommitPlan,
};
use crate::kernels::linear::decompose_commit_blocks_into;
use crate::opaque::{
    ComputeBackendSetup, CpuBackend, CpuCompressionOperation, CpuInnerCommitOperation,
    CpuOuterCommitOperation, CpuPreparedSetup,
};
use crate::projected_l2::shift_field_planes;
use crate::{AkitaProverSetup, DensePoly};
use akita_error::AkitaError;
use akita_params::sis::compute_num_digits_field_width;
use akita_params::test_fixtures::ProjectedL2Fixture;
use akita_params::{
    CommitmentPayloadMode, CommittedGroupParams, ProjectedCells, RingRole, SetupMatrixCapacity,
};
use akita_types::AkitaExpandedSetup;
use jolt_field::{Prime128Offset6A23801F as F, Ring};
use std::sync::Arc;

const D: usize = ProjectedL2Fixture::RING;

/// An outer stage that commits as the CPU's does and reports no shift.
struct UnshiftedOuter<'a>(CpuOuterCommitOperation<'a, F, F>);

impl OuterCommitOperation<F> for UnshiftedOuter<'_> {
    fn commit_outer(
        &self,
        plan: &UncompressedCommitPlan,
        inner: InnerImageInput<'_, F>,
    ) -> Result<OuterCommitOutput<F>, AkitaError> {
        let OuterCommitOutput { u, .. } = self.0.commit_outer(plan, inner)?;
        Ok(OuterCommitOutput {
            u,
            inner_image_shift: None,
        })
    }
}

/// `ProjectedL2Fixture`'s level in `payload_mode`, its stored form shifting
/// `t̂` when `shifted`. At the field's full depth every shifted digit stays
/// balanced, which the B stage's 8-bit digit kernel requires.
fn level(payload_mode: CommitmentPayloadMode, shifted: bool) -> CommittedGroupParams {
    let fixture = ProjectedL2Fixture::new(1);
    let field_bits = fixture.lp.inner().matrix.sis_modulus_profile().field_bits();
    let log_basis = fixture.lp.outer().digits.log_basis;
    let fixture = fixture.with_outer_digits(compute_num_digits_field_width(field_bits, log_basis));
    let mut stored = fixture.stored();
    if shifted {
        assert!(stored
            .shift_field_segment(
                ProjectedCells::InnerImage,
                fixture.lp.outer().digits,
                fixture.lp.inner().matrix.sis_modulus_profile().modulus(),
            )
            .unwrap());
    }
    let mut lp = fixture.lp;
    lp.projected_l2 = Some(stored);
    lp.payload_mode = payload_mode;
    lp
}

/// `CommitmentExecutor::cpu` with [`UnshiftedOuter`] as its outer stage.
fn unshifted_executor<'a>(
    backend: &'a CpuBackend<F, F>,
    prepared: &'a CpuPreparedSetup<F>,
    expanded: &AkitaExpandedSetup<F>,
) -> CommitmentExecutor<'a, F, PortableStatePolicy> {
    struct UnshiftedKind;

    let mut builder = CommitmentExecutorBuilder::new(expanded, PortableStatePolicy);
    let inner = Arc::new(CpuInnerCommitOperation::new(backend, prepared));
    let outer = UnshiftedOuter(CpuOuterCommitOperation::new(
        backend,
        prepared,
        inner.as_ref(),
    ));
    let compression = Arc::new(CpuCompressionOperation::new(backend, prepared, expanded).unwrap());
    let resources = StageResources::controlled(
        PreparedCommitmentResources::new(backend, prepared, expanded).unwrap(),
    );
    let instance = builder.issue_backend_instance();
    let inner_context = builder
        .operation_context(instance, "cpu-inner", resources.clone())
        .unwrap();
    let outer_context = builder
        .operation_context(instance, "unshifted-outer", resources.clone())
        .unwrap();
    let compression_context = builder
        .operation_context(instance, "cpu-compression", resources)
        .unwrap();
    let mut capabilities = CommitmentRequestCapabilities::split::<CpuPreparedSetup<F>>(
        BackendKindId::of::<UnshiftedKind>("unshifted").unwrap(),
        Vec::new(),
    );
    capabilities.accept_any_standard_type();
    builder
        .register_inner(
            PreparedInnerCommitment::new(
                inner.clone(),
                inner.owner().clone(),
                inner_context,
                capabilities,
                StageDimensionCapabilities::cpu_role::<F>(RingRole::Inner),
                Some(inner.portable_exporter()),
            )
            .unwrap(),
        )
        .unwrap();
    builder
        .register_outer(PreparedOuterCommitment::new(
            Arc::new(outer),
            inner.owner().clone(),
            outer_context,
            StageDimensionCapabilities::cpu_role::<F>(RingRole::Outer),
        ))
        .unwrap();
    builder
        .register_compression(PreparedCompression::new(
            compression.clone(),
            compression.owner().clone(),
            compression_context,
            CompressionOperationCapabilities::cpu::<F>(),
            Some(compression.portable_exporter()),
        ))
        .unwrap();
    builder.build().unwrap()
}

/// The consuming witness build's `T_T`: the committed rows' `t̂`, rebuilt and
/// shifted.
fn consumer_shift(lp: &CommittedGroupParams, state: &PortableCommitmentHandle<F>) -> F {
    let rows = state.inner_rows().unwrap();
    let [rows] = rows.as_ref() else {
        panic!("one committed polynomial")
    };
    let blocks = rows
        .as_ring_slice::<D>()
        .unwrap()
        .chunks_exact(lp.inner().matrix.output_rank())
        .collect::<Vec<_>>();
    let digits = lp.outer().digits;
    let mut t_hat =
        decompose_commit_blocks_into::<F, D, D>(&blocks, digits.num_digits, digits.log_basis)
            .unwrap();
    shift_field_planes::<F, D>(
        t_hat.typed_planes_mut::<D>().unwrap(),
        digits.num_digits,
        digits.log_basis,
    )
    .unwrap()
}

#[test]
fn the_b_stage_sends_the_projected_relation_inner_image_shift() {
    for payload_mode in [
        CommitmentPayloadMode::Raw,
        CommitmentPayloadMode::Compressed,
    ] {
        let lp = level(payload_mode, true);
        let plan = CommitmentExecutionPlan::for_recursive(&lp, 0, 1).unwrap();
        let unshifted_plan =
            CommitmentExecutionPlan::for_recursive(&level(payload_mode, false), 0, 1).unwrap();
        let num_vars = lp.group().num_vars();
        let setup = AkitaProverSetup::<F>::generate_with_capacity(
            num_vars,
            1,
            SetupMatrixCapacity {
                num_field_elements: plan
                    .max_setup_field_elements()
                    .unwrap()
                    .max(unshifted_plan.max_setup_field_elements().unwrap()),
            },
        )
        .unwrap();
        let expanded = setup.expanded.as_ref();
        let backend = CpuBackend::<F, F>::for_arithmetic_tests();
        let prepared = backend.prepare_setup(&setup).unwrap();
        let source = DensePoly::from_field_evals(
            num_vars,
            (0..1i64 << num_vars)
                .map(|i| F::from_i64(i % 7 - 3))
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let sources: [&dyn CommitmentSource<F>; 1] = [&source];
        let execute = |executor: &CommitmentExecutor<'_, F, PortableStatePolicy>,
                       plan: &CommitmentExecutionPlan| {
            if payload_mode.is_compressed() {
                executor.execute_full(plan, &sources)
            } else {
                executor.execute_uncompressed(plan, &sources)
            }
        };

        let cpu = CommitmentExecutor::cpu(
            &backend,
            &prepared,
            expanded,
            Vec::new(),
            PortableStatePolicy,
        )
        .unwrap();
        let output = execute(&cpu, &plan).unwrap();
        let sent = output.inner_image_shift();
        let (_, state) = output.into_parts();
        assert_eq!(sent, Some(consumer_shift(&lp, &state)), "{payload_mode:?}");

        let unshifted = unshifted_executor(&backend, &prepared, expanded);
        let control = execute(&unshifted, &unshifted_plan).unwrap();
        assert_eq!(control.inner_image_shift(), None, "{payload_mode:?}");
        assert!(
            matches!(execute(&unshifted, &plan), Err(AkitaError::Internal(_))),
            "{payload_mode:?}"
        );
    }
}
