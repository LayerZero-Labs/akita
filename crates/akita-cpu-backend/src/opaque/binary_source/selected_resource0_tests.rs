//! Actual selected-source/key admission negatives before scope allocation.
use super::*;
use crate::opaque::binary_source::selected::prefix_tests::Context;
use akita_params::selected_magnetar::{
    SelectedSetupContext, NORMATIVE_DESCRIPTOR_BYTES, SELECTED_SETUP_SUITE,
};
use jolt_field::Ring;

#[test]
fn selected_resource0_physical_source_slot_capacity_fail_before_allocation() {
    let material = SelectedSetupMaterial::new(
        SelectedSetupContext::new(SELECTED_SETUP_SUITE, NORMATIVE_DESCRIPTOR_BYTES, [0; 32])
            .unwrap()
            .register()
            .unwrap(),
    );
    let mut setup = CpuSelectedSetup::prepare(material.clone()).unwrap();
    let source = CpuSelectedSource::commit(material.clone(), vec![0; 1 << 22]).unwrap();
    let mut header = include_bytes!(
        "../../../../../specs/magnetar-selected/transcript-vectors/trusted-headers/header-0.bin"
    )
    .to_vec();
    let end = header.len();
    header[end - 4096..].copy_from_slice(setup.setup_commitment_bytes());
    let context = Context {
        header,
        root: source.commitment_bytes(),
        role: 493,
        copy: 1,
    };
    // The authoritative consumed boundary reruns physical/source validation.
    SelectedContinuation::new(&setup, &source, &context)
        .unwrap()
        .into_resource_plan(setup.backend.owner_id())
        .unwrap();
    let (canonical, _) = continuation_resource_plan().unwrap();
    let mut generic_required = 0;
    akita_params::accumulate_matrix_field_elements_for_level(
        &canonical.root.params,
        &mut generic_required,
    )
    .unwrap();
    assert_eq!(generic_required, 1 << 26);
    assert!(
        generic_required
            > setup
                .backend
                .prepared()
                .unwrap()
                .expanded
                .descriptor
                .num_field_elements
    );
    assert!(
        generic_required
            > setup
                .backend
                .prepared()
                .unwrap()
                .expanded
                .shared_matrix()
                .as_field_slice()
                .len()
    );
    // The REAL generic0 trait rejection is preserved as historical110f runtime
    // evidence; this current check executes its unchanged public calculator.
    let slot = setup.prefix.public.id.clone();
    setup.prefix.public.id.natural_len -= 1;
    assert!(setup
        .backend
        .owner()
        .begin_selected_continuation(SelectedContinuation::new(&setup, &source, &context).unwrap())
        .is_err());
    setup.prefix.public.id = slot.clone();
    // Keep the actual immutable source length, but insert one nonzero cell at
    // the FIRST structural-tail cell37,291,008 (well below2^26).
    let good_source = Arc::clone(&setup.prefix.commitment_handle.committed);
    let mut coefficients = good_source.source.retained_coefficients().unwrap().to_vec();
    coefficients[akita_params::layout::selected_response::TYPED_PREFIX_NATURAL_CELLS] =
        P::from_u64(1);
    setup.prefix.commitment_handle.committed = Arc::new(CommittedSource {
        source: Arc::new(crate::opaque::owned::OwnedPolynomials {
            polynomials: vec![crate::DensePoly::from_field_evals(26, coefficients).unwrap()],
        }),
        metadata: good_source.metadata,
        commitment_id: good_source.commitment_id,
        parameters: good_source.parameters,
        producer_contract: good_source.producer_contract,
        public: good_source.public.clone(),
        retained: good_source.retained.clone(),
    });
    assert!(setup
        .backend
        .owner()
        .begin_selected_continuation(SelectedContinuation::new(&setup, &source, &context).unwrap())
        .is_err());
    setup.prefix.commitment_handle.committed = good_source;
    // Actual short key, with a matching short descriptor. No substitute
    // capacity number is passed into the production consumed-token boundary.
    let expanded = Arc::clone(&setup.backend.prepared().unwrap().expanded);
    let mut descriptor = expanded.descriptor.clone();
    descriptor.num_field_elements -= 1;
    let short = crate::CpuBackend::<P, P>::new(Arc::new(akita_types::AkitaExpandedSetup {
        descriptor,
        shared_matrix: akita_params::FlatMatrix::from_flat_data(
            expanded.shared_matrix().as_field_slice()[..40_370_175].to_vec(),
        ),
    }))
    .unwrap();
    let original = std::mem::replace(&mut setup.backend, short);
    let owner = setup.prefix.commitment_handle.owner;
    setup.prefix.commitment_handle.owner = setup.backend.owner_id();
    let error = setup
        .backend
        .owner()
        .begin_selected_continuation(SelectedContinuation::new(&setup, &source, &context).unwrap())
        .unwrap_err();
    assert!(
        matches!(error, AkitaError::InvalidSetup(ref s) if s == "selected actual ordinary key capacity")
    );
    // Existing unplanned UNIT-TEST allocator observes its first scope number;
    // there is no new lifecycle seam or injected postallocation failure.
    let probe = setup.backend.owner().begin_test_scope(vec![1]).unwrap();
    assert_eq!(probe.scope_id().raw() as u64, 1);
    setup.backend.owner().abort_scope(&probe);
    setup.backend = original;
    setup.prefix.commitment_handle.owner = owner;
    let proof = setup.begin_opening(&source, &context).unwrap();
    assert_eq!(proof.session.scope_id().raw() as u64, 1);
    let lease = proof.session.scope_lease();
    lease.require_prepared(0).unwrap();
    for resource in 1..=6 {
        assert!(lease.require_prepared(resource).is_err());
    }
    assert!(lease.require_prepared(7).is_err());
    proof.validate_context(&context).unwrap();
}
