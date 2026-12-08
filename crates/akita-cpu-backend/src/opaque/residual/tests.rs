use super::*;
use crate::commitment::{CommitmentExecutionPlan, CommitmentExecutor, PortableStatePolicy};
use crate::opaque::{
    CpuBackend, CpuCommitmentMaterial, CpuProofSessionHandle, CpuWitnessHandle,
    RecursiveWitnessFlat, WitnessPhase,
};
use akita_config::{proof_optimized::fp128, test_support::workspace_schedule_catalog};
use akita_params::{
    ChunkedWitnessCfg, PolynomialGroupLayout, ScheduleLookupKey, SetupMatrixCapacity,
};
use akita_prover::backend::{OpaqueWitnessCommitKernel, ProofContext, ProofScopeConsumer};
use std::sync::Arc;

#[test]
fn residual_export_rejects_mispaired_commitments_and_unadmitted_params() {
    type F = fp128::Field;
    let num_vars = 14;
    let catalog =
        workspace_schedule_catalog::<fp128::Dense>(ChunkedWitnessCfg::default_non_chunked())
            .unwrap();
    let row = catalog
        .resolve_key(&ScheduleLookupKey::single(
            PolynomialGroupLayout::singleton(num_vars),
        ))
        .unwrap();
    let schedule = row.schedule();
    let layout = row.profiles().opening_layout().unwrap();
    let producer = schedule.recursive_folds.len() - 1;
    let fold = &schedule.recursive_folds[producer];
    let params = &fold.params;
    let plan = CommitmentExecutionPlan::for_recursive(params, producer, 1).unwrap();
    let capacity = SetupMatrixCapacity {
        num_field_elements: plan.max_setup_field_elements().unwrap().next_power_of_two(),
    };
    let setup =
        crate::AkitaProverSetup::<F>::generate_with_capacity(num_vars, 1, capacity).unwrap();
    let backend = CpuBackend::<F, F>::new(setup.expanded.clone()).unwrap();
    let executor = CommitmentExecutor::cpu(
        &backend,
        backend.prepared().unwrap(),
        &setup.expanded,
        Vec::new(),
        PortableStatePolicy,
    )
    .unwrap();
    let begin_proof = || {
        let lease = backend.owner().begin_proof(schedule, &layout).unwrap();
        CpuProofSessionHandle::new(Arc::clone(backend.owner()), lease)
    };
    let commit = |session: &CpuProofSessionHandle, digit| {
        let producer = producer as u32;
        let ctx = ProofContext::new(
            backend.owner_id(),
            backend.owner().setup_digest(),
            session.scope_id(),
            producer,
        );
        let parent = backend.binding(session, &ctx).unwrap();
        let binding = backend.next_level_binding(parent.clone()).unwrap();
        let ring_dim = plan.inner().ring_dimension;
        let mut witness = CpuWitnessHandle::from_cpu(
            RecursiveWitnessFlat::from_i8_digits(vec![digit; fold.input_witness_len]),
            ring_dim,
            parent.for_operation(binding.operation_id()),
        )
        .unwrap()
        .align_for_commitment_ring_dim(ring_dim)
        .unwrap();
        let (public, state) = executor
            .execute_uncompressed(&plan, &[&witness.commitment_source()])
            .unwrap()
            .into_parts();
        let mut material = CpuCommitmentMaterial::from_state(state, &plan, 1).unwrap();
        material.bind_commitment(binding.operation_id(), Some(public));
        material.bind(binding);
        witness.phase = WitnessPhase::CommittedForSuccessor {
            producer,
            successor: producer + 1,
        };
        backend.advance_witness_level(&mut witness).unwrap();
        (witness, material)
    };

    let first = begin_proof();
    let second = begin_proof();
    let (witness_a, material_a) = commit(&first, 1);
    let (witness_b, material_b) = commit(&second, -1);
    let (_, other_material) = commit(&first, 2);
    assert!(backend
        .export_residual(&witness_a, &material_a, params)
        .is_ok());
    assert!(backend
        .export_residual(&witness_b, &material_b, params)
        .is_ok());

    for material in [&material_b, &other_material] {
        assert!(matches!(
            backend.export_residual(&witness_a, material, params),
            Err(AkitaError::InvalidInput(_))
        ));
    }
    let mut wrong_params = params.clone();
    wrong_params.open_randomness_columns += 1;
    assert!(matches!(
        backend.export_residual(&witness_a, &material_a, &wrong_params),
        Err(AkitaError::InvalidInput(_))
    ));
    backend.finish_scope(&first).unwrap();
    backend.finish_scope(&second).unwrap();
}
