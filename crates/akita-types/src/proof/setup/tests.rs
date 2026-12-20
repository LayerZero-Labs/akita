use super::*;
use jolt_field::Zero;
use jolt_field::{
    Fp32, Fp64, Prime128Offset275, Prime128Offset6A23801F, Prime32Offset99, Prime64Offset59,
};

type F = Prime128Offset6A23801F;
const D: usize = 4;
type SmallF = Fp64<4294967197>;
const SMALL_D: usize = 64;

fn prefix_commitment_params(n_prefix: usize, d_setup: usize) -> akita_params::GroupOpenPhaseParams {
    let a_bound = *akita_params::sis::inner_coeff_linf_bounds(
        akita_params::sis::SisModulusProfileId::Q128Offset6A23801F,
        u32::try_from(d_setup).expect("test ring dimension"),
    )
    .first()
    .expect("exact prefix A bounds");
    let inner_digits = akita_params::sis::compute_num_digits_field_width(
        akita_params::sis::SisModulusProfileId::Q128Offset6A23801F.field_bits(),
        1,
    );
    let inner_commit_matrix = akita_params::InnerCommitMatrixParams::try_new_with_min_rank(
        akita_params::SisTableKey {
            policy: akita_params::sis::DEFAULT_SIS_SECURITY_POLICY,
            table_digest: akita_params::sis::SisTableDigest::CURRENT,
            modulus_profile: akita_params::sis::SisModulusProfileId::Q128Offset6A23801F,
            role: akita_params::sis::SisMatrixRole::Inner,
            ring_dimension: u32::try_from(d_setup).expect("test ring dimension"),
            coeff_linf_bound: a_bound,
        },
        inner_digits,
    )
    .expect("audited prefix A matrix");
    let outer_commit_matrix = akita_params::OuterCommitMatrixParams::try_new_with_min_rank(
        akita_params::SisTableKey {
            policy: akita_params::sis::DEFAULT_SIS_SECURITY_POLICY,
            table_digest: akita_params::sis::SisTableDigest::CURRENT,
            modulus_profile: akita_params::sis::SisModulusProfileId::Q128Offset6A23801F,
            role: akita_params::sis::SisMatrixRole::Outer,
            ring_dimension: u32::try_from(d_setup).expect("test ring dimension"),
            coeff_linf_bound: 3,
        },
        inner_commit_matrix.output_rank() * (n_prefix / d_setup),
    )
    .expect("audited prefix B matrix");
    akita_params::GroupOpenPhaseParams {
        setup_natural_len: None,
        profile: akita_params::GroupCommitPhaseParams {
            blinding_cols: 0,
            version: akita_params::GroupCommitPhaseParams::VERSION,
            group: akita_params::PolynomialGroupLayout::singleton(
                n_prefix.trailing_zeros() as usize
            ),
            blocks: akita_params::BlockGeometry::new(n_prefix / d_setup, 1, n_prefix / d_setup),
            outer_slice_count: akita_params::CommitmentSliceCount::ONE,
            inner: akita_params::RoleParams::new(
                akita_params::GadgetDigits::new(1, inner_digits),
                inner_commit_matrix,
            ),
            outer: akita_params::RoleParams::new(
                akita_params::GadgetDigits::new(1, 1),
                outer_commit_matrix,
            ),
        },
        opening: akita_params::GroupOpeningPlan::evaluation_trace(
            akita_challenges::FoldChallengeDistribution::pm1_only(0),
            1,
            1,
            1,
        ),
    }
}

fn seed(public_matrix_seed: [u8; 32]) -> AkitaSetupDescriptor {
    AkitaSetupDescriptor {
        max_num_vars: 8,
        max_num_batched_polys: 1,
        num_field_elements: 2 * D,
        setup_seed: public_matrix_seed.into(),
    }
}

#[test]
fn verifier_setup_prefix_slots_roundtrip() {
    use crate::proof::{RingVec, SetupPrefixPublicCommitment, SetupPrefixVerifierSlot};

    let setup_seed = seed([7u8; 32]);
    let shared_matrix = derive_public_matrix_prefix::<F>(2 * D, &setup_seed.setup_seed);
    let mut prefix_slots = SetupPrefixVerifierRegistry::new(setup_seed.setup_seed.clone());
    let d_setup = 64;
    let commitment_params = prefix_commitment_params(d_setup, d_setup);
    let matrix = &commitment_params.profile.outer.matrix;
    let payload_coefficients = akita_params::CompressionChainPlan::for_complete_source(
        matrix.sis_modulus_profile(),
        matrix.output_rank() * matrix.ring_dimension(),
    )
    .expect("setup-prefix compression plan")
    .terminal_coefficients();
    let slot = SetupPrefixVerifierSlot {
        id: akita_params::scheduled_setup_prefix(d_setup - 1, commitment_params)
            .slot_id()
            .expect("setup prefix group"),
        commitment: SetupPrefixPublicCommitment {
            rows: vec![RingVec::from_coeffs(vec![F::zero(); payload_coefficients])],
        },
    };
    prefix_slots.insert(slot).expect("insert prefix slot");
    let mut registry = Vec::new();
    prefix_slots.serialize_compressed(&mut registry).unwrap();
    assert_eq!(registry[0], 1);
    registry[0] = 3;
    assert!(
        SetupPrefixVerifierRegistry::<F>::deserialize_compressed_exact(&registry, &()).is_err()
    );
    let setup = AkitaVerifierSetup {
        expanded: Arc::new(
            AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(
                setup_seed,
                shared_matrix,
            ),
        ),
        prefix_slots,
        prefix_contexts: BTreeMap::new(),
    };

    let mut bytes = Vec::new();
    setup.serialize_compressed(&mut bytes).expect("serialize");
    let decoded =
        AkitaVerifierSetup::<F>::deserialize_compressed_exact(&bytes, &()).expect("deserialize");

    assert_eq!(decoded.prefix_slots.len(), 1);
    assert_eq!(decoded, setup);

    let mut expected_bytes = Vec::new();
    setup
        .expanded
        .serialize_compressed(&mut expected_bytes)
        .unwrap();
    setup
        .prefix_slots
        .serialize_compressed(&mut expected_bytes)
        .unwrap();
    assert_eq!(
        bytes, expected_bytes,
        "ordinary setup bytes must stay unchanged"
    );

    for suffix in [0, 0xa5] {
        let mut suffixed = bytes.clone();
        suffixed.push(suffix);
        assert!(AkitaVerifierSetup::<F>::deserialize_compressed_exact(&suffixed, &()).is_err());
    }

    let mut expanded_bytes = Vec::new();
    setup
        .expanded
        .serialize_compressed(&mut expanded_bytes)
        .expect("serialize expanded setup");
    assert!(AkitaExpandedSetup::<F>::deserialize_compressed_exact(&expanded_bytes, &()).is_ok());
    for suffix in [0, 0xa5] {
        let mut suffixed = expanded_bytes.clone();
        suffixed.push(suffix);
        assert!(AkitaExpandedSetup::<F>::deserialize_compressed_exact(&suffixed, &()).is_err());
    }
}

#[test]
fn verifier_setup_prefix_context_survives_clone_and_rejects_serialization() {
    use crate::proof::{RingVec, SetupPrefixPublicCommitment, SetupPrefixVerifierSlot};
    let descriptor = seed([7u8; 32]);
    let matrix = derive_public_matrix_prefix::<F>(2 * D, &descriptor.setup_seed);
    let expanded = Arc::new(
        AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(descriptor.clone(), matrix),
    );
    let params = prefix_commitment_params(64, 64);
    let outer = &params.profile.outer.matrix;
    let payload = akita_params::CompressionChainPlan::for_complete_source(
        outer.sis_modulus_profile(),
        outer.output_rank() * outer.ring_dimension(),
    )
    .unwrap()
    .terminal_coefficients();
    let id = akita_params::scheduled_setup_prefix(63, params)
        .slot_id()
        .unwrap();
    let mut prefixes = SetupPrefixVerifierRegistry::new(descriptor.setup_seed.clone());
    prefixes
        .insert(SetupPrefixVerifierSlot {
            id: id.clone(),
            commitment: SetupPrefixPublicCommitment {
                rows: vec![RingVec::from_coeffs(vec![F::zero(); payload])],
            },
        })
        .unwrap();
    let ordinary = AkitaVerifierSetup::from_parts(expanded.clone(), prefixes).unwrap();
    assert!(ordinary.prefix_context(&id).is_none());
    assert!(ordinary
        .clone()
        .with_prefix_context(id.clone(), Vec::new())
        .is_err());
    assert!(ordinary
        .clone()
        .with_prefix_context(id.clone(), vec![0; (1 << 18) + 1])
        .is_err());
    let absent = AkitaVerifierSetup::from_parts(
        expanded,
        SetupPrefixVerifierRegistry::new(descriptor.setup_seed),
    )
    .unwrap();
    assert!(absent.with_prefix_context(id.clone(), vec![1]).is_err());
    let context = b"typed source identity".to_vec();
    let scoped = ordinary
        .with_prefix_context(id.clone(), context.clone())
        .unwrap();
    assert_eq!(scoped.clone().prefix_context(&id), Some(context.as_slice()));
    assert!(scoped.clone().with_prefix_context(id, context).is_err());
    for compress in [Compress::Yes, Compress::No] {
        let mut bytes = Vec::new();
        assert!(scoped.serialize_with_mode(&mut bytes, compress).is_err());
        assert!(
            bytes.is_empty(),
            "reject before writing an unscoped representation"
        );
    }
}

#[test]
fn borrowed_verifier_setup_matches_decode_and_rejects_misalignment() {
    let setup_seed = seed([7u8; 32]);
    let shared_matrix = derive_public_matrix_prefix::<F>(2 * D, &setup_seed.setup_seed);
    let prefix_slots = SetupPrefixVerifierRegistry::new(setup_seed.setup_seed.clone());
    let setup = AkitaVerifierSetup {
        expanded: Arc::new(
            AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(
                setup_seed,
                shared_matrix,
            ),
        ),
        prefix_slots,
        prefix_contexts: BTreeMap::new(),
    };
    let mut bytes = Vec::new();
    setup.serialize_uncompressed(&mut bytes).expect("serialize");
    let offset = AkitaExpandedSetup::<F>::coefficient_offset(&bytes).expect("offset");
    let align = core::mem::align_of::<F>();
    // Copy the bytes so the matrix starts `shift` bytes past an aligned address.
    let place = |bytes: &[u8], shift: usize| -> &'static [u8] {
        let storage = Box::leak(vec![0u8; bytes.len() + 2 * align].into_boxed_slice());
        let lead = (align - (storage.as_ptr() as usize + offset) % align) % align + shift;
        storage[lead..lead + bytes.len()].copy_from_slice(bytes);
        &storage[lead..lead + bytes.len()]
    };
    // SAFETY: the bytes are this setup's own canonical serialization,
    // possibly followed by a suffix that is never viewed in place.
    let trusted = |bytes: &[u8], shift| unsafe { TrustedBytes::new(place(bytes, shift)) };
    let borrowed = AkitaVerifierSetup::<F>::borrow_trusted(trusted(&bytes, 0)).expect("borrow");
    assert_eq!(borrowed, setup);
    assert!(AkitaVerifierSetup::<F>::borrow_trusted(trusted(&bytes, 1)).is_err());
    for suffix in [0x00, 0xa5] {
        let mut extended = bytes.clone();
        extended.push(suffix);
        assert!(
            AkitaVerifierSetup::<F>::borrow_trusted(trusted(&extended, 0)).is_err(),
            "trailing {suffix:#04x} accepted"
        );
    }
}

#[test]
fn borrowed_setup_is_bounded_by_its_bytes_not_the_copying_decode_cap() {
    let large = AkitaSetupDescriptor {
        max_num_vars: 32,
        max_num_batched_polys: 1,
        num_field_elements: MAX_GENERIC_SETUP_DECODE_FIELD_ELEMENTS + 1,
        setup_seed: [7u8; 32].into(),
    };
    let mut header = Vec::new();
    large.serialize_uncompressed(&mut header).unwrap();
    large
        .num_field_elements
        .serialize_uncompressed(&mut header)
        .unwrap();
    // SAFETY: the bytes hold no field words, so nothing is viewed in place.
    let bytes = unsafe { TrustedBytes::new(Box::leak(header.clone().into_boxed_slice())) };

    let borrowed = AkitaVerifierSetup::<F>::borrow_trusted(bytes).unwrap_err();
    assert!(
        borrowed.to_string().contains("field run is truncated"),
        "{borrowed}"
    );
    let copied = AkitaExpandedSetup::<F>::deserialize_uncompressed(&header[..], &()).unwrap_err();
    assert!(matches!(
        copied,
        SerializationError::LengthLimitExceeded { max, .. }
            if max == MAX_GENERIC_SETUP_DECODE_FIELD_ELEMENTS
    ));
}

#[test]
fn verifier_setup_rejects_prefix_registry_from_another_public_matrix() {
    let setup_seed = seed([7u8; 32]);
    let shared_matrix = derive_public_matrix_prefix::<F>(2 * D, &setup_seed.setup_seed);
    let expanded = Arc::new(
        AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(setup_seed, shared_matrix),
    );
    let other_stream = SetupPrefixVerifierRegistry::new(AkitaSetupSeed::shake128_paged_v1([7; 32]));
    assert!(AkitaVerifierSetup::from_parts(Arc::clone(&expanded), other_stream).is_err());
    let foreign_registry =
        SetupPrefixVerifierRegistry::new(AkitaSetupSeed::shake256_paged_v1([9u8; 32]));

    let err = AkitaVerifierSetup::from_parts(expanded, foreign_registry)
        .expect_err("cross-seed prefix registry must be rejected");
    assert!(err.to_string().contains("different public matrix"));
}

fn small_modulus_key() -> akita_params::sis::SmallModulusMatrixKey {
    akita_params::sis::SmallModulusMatrixKey {
        prime: akita_params::sis::SmallCommitPrime::try_new(8_404_993).expect("prime"),
        ring_dimension: 64,
        rows: 1,
        cols: 2,
    }
}

fn expanded_setup(public_matrix_seed: [u8; 32]) -> AkitaExpandedSetup<F> {
    let descriptor = seed(public_matrix_seed);
    let shared_matrix = derive_public_matrix_prefix::<F>(2 * D, &descriptor.setup_seed);
    AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(descriptor, shared_matrix)
}

fn small_modulus_matrix_of(public_matrix_seed: [u8; 32]) -> Arc<SmallModulusMatrix<F>> {
    Arc::new(
        SmallModulusMatrix::derive(
            &AkitaSetupSeed::shake256_paged_v1(public_matrix_seed),
            small_modulus_key(),
        )
        .expect("derive"),
    )
}

#[test]
fn small_modulus_lookup_returns_the_matrix_of_the_setup_seed() {
    let mut setup = expanded_setup([7u8; 32]);
    assert!(setup.small_modulus_matrix(&small_modulus_key()).is_none());
    setup
        .small_modulus_matrices
        .push(small_modulus_matrix_of([7u8; 32]));

    let found = setup
        .small_modulus_matrix(&small_modulus_key())
        .expect("matrix of the setup seed");
    assert_eq!(found.key(), small_modulus_key());
    assert_eq!(found.seed(), &setup.descriptor.setup_seed);
    assert!(found.is_derived_from(&setup.descriptor.setup_seed));
    setup.check().expect("matrix matches the seed");

    let mut other_key = small_modulus_key();
    other_key.cols = 3;
    assert!(setup.small_modulus_matrix(&other_key).is_none());

    let registry = SetupPrefixVerifierRegistry::new(setup.descriptor.setup_seed.clone());
    let verifier_setup =
        AkitaVerifierSetup::from_parts(Arc::new(setup), registry).expect("verifier setup");
    assert!(verifier_setup
        .expanded()
        .small_modulus_matrix(&small_modulus_key())
        .is_some());

    let mut bytes = Vec::new();
    verifier_setup
        .expanded()
        .serialize_compressed(&mut bytes)
        .expect("serialize");
    let decoded =
        AkitaExpandedSetup::<F>::deserialize_compressed_exact(&bytes, &()).expect("deserialize");
    assert!(decoded.small_modulus_matrices.is_empty());
}

#[test]
fn small_modulus_lookup_finds_the_matrices_the_setup_derives() {
    let setup = expanded_setup([7u8; 32])
        .with_small_modulus_matrices(&[small_modulus_key()])
        .expect("derive");
    let found = setup
        .small_modulus_matrix(&small_modulus_key())
        .expect("derived matrix");
    assert!(*found == *small_modulus_matrix_of([7u8; 32]));
}

#[test]
fn small_modulus_lookup_passes_over_a_matrix_of_another_seed() {
    let mut setup = expanded_setup([7u8; 32]);
    setup
        .small_modulus_matrices
        .push(small_modulus_matrix_of([9u8; 32]));
    assert_eq!(
        setup.small_modulus_matrices[0].key(),
        small_modulus_key(),
        "the pushed matrix has the key that is looked up"
    );
    assert!(setup.small_modulus_matrix(&small_modulus_key()).is_none());
    let err = setup.check().expect_err("matrix of another seed");
    assert!(err
        .to_string()
        .contains("setup small-modulus matrix does not match public matrix seed"));

    setup
        .small_modulus_matrices
        .push(small_modulus_matrix_of([7u8; 32]));
    let found = setup
        .small_modulus_matrix(&small_modulus_key())
        .expect("matrix of the setup seed behind the other one");
    assert!(found.is_derived_from(&setup.descriptor.setup_seed));

    setup.descriptor.setup_seed = AkitaSetupSeed::shake256_paged_v1([8u8; 32]);
    assert!(setup.small_modulus_matrix(&small_modulus_key()).is_none());
}

#[test]
fn small_modulus_lookup_passes_over_a_matrix_of_another_label() {
    let mut setup = expanded_setup([7u8; 32]);
    setup.small_modulus_matrices.push(Arc::new(
        SmallModulusMatrix::derive_with_domain_for_test(
            &setup.descriptor.setup_seed,
            small_modulus_key(),
            b"akita/commitment/another-residue-stream",
        )
        .expect("derive"),
    ));
    assert!(setup.small_modulus_matrix(&small_modulus_key()).is_none());
}

#[test]
fn verifier_setup_rejects_small_modulus_matrix_of_another_seed() {
    let mut setup = expanded_setup([7u8; 32]);
    setup
        .small_modulus_matrices
        .push(small_modulus_matrix_of([7u8; 32]));
    setup
        .small_modulus_matrices
        .push(small_modulus_matrix_of([9u8; 32]));
    let registry = SetupPrefixVerifierRegistry::new(setup.descriptor.setup_seed.clone());

    let err = AkitaVerifierSetup::from_parts(Arc::new(setup), registry)
        .expect_err("matrix of another seed must be rejected");
    assert!(err
        .to_string()
        .contains("setup small-modulus matrix belongs to a different setup seed"));
}

#[test]
fn verifier_setup_with_small_modulus_matrices_preserves_centered() {
    let base = expanded_setup([7u8; 32]);
    let registry = SetupPrefixVerifierRegistry::new(base.descriptor.setup_seed.clone());
    let verifier_setup = AkitaVerifierSetup::from_parts(Arc::new(base), registry)
        .expect("verifier setup")
        .with_small_modulus_matrices(&[small_modulus_key()])
        .expect("full small-modulus matrices");

    let matrix = verifier_setup
        .expanded()
        .small_modulus_matrix(&small_modulus_key())
        .expect("matrix present");
    let full = small_modulus_matrix_of([7u8; 32]);
    assert!(matrix.has_centered());
    assert_eq!(matrix.centered(), full.centered());
    assert_eq!(
        matrix.field().as_field_slice(),
        full.field().as_field_slice()
    );
    verifier_setup
        .check()
        .expect("full verifier setup passes Valid::check");
}

#[test]
fn verifier_setup_small_modulus_matrices_field_only_omit_centered_and_pass_check() {
    let mut base = expanded_setup([7u8; 32]);
    let registry = SetupPrefixVerifierRegistry::new(base.descriptor.setup_seed.clone());
    let key = small_modulus_key();
    let matrix = SmallModulusMatrix::<F>::derive_field_only(&base.descriptor.setup_seed, key)
        .expect("field-only matrix");
    assert!(!matrix.has_centered());
    assert!(matrix.centered().is_empty());
    let full = small_modulus_matrix_of([7u8; 32]);
    assert_eq!(
        matrix.field().as_field_slice(),
        full.field().as_field_slice()
    );
    base.small_modulus_matrices.push(Arc::new(matrix));
    AkitaVerifierSetup::from_parts(Arc::new(base), registry)
        .expect("verifier setup")
        .check()
        .expect("field-only verifier setup passes Valid::check");
}

#[test]
fn verifier_setup_small_modulus_matrices_store_only_centered_and_pass_check() {
    let base = expanded_setup([7u8; 32]);
    let registry = SetupPrefixVerifierRegistry::new(base.descriptor.setup_seed.clone());
    let verifier_setup = AkitaVerifierSetup::from_parts(Arc::new(base), registry)
        .expect("verifier setup")
        .with_centered_small_modulus_matrices(&[small_modulus_key()])
        .expect("compact small-modulus matrices");

    let matrix = verifier_setup
        .expanded()
        .small_modulus_matrix(&small_modulus_key())
        .expect("matrix present");
    assert!(matrix.has_centered());
    assert_eq!(matrix.field().num_field_elements(), 0);
    let full = small_modulus_matrix_of([7u8; 32]);
    assert_eq!(matrix.centered(), full.centered());
    assert!(!matrix
        .matches_seed(&seed([9u8; 32]).setup_seed)
        .expect("foreign seed"));
    verifier_setup
        .check()
        .expect("compact verifier setup passes Valid::check");
}

#[test]
fn streaming_verifier_setup_passes_check_and_refuses_serialization() {
    let mut descriptor = seed([7u8; 32]);
    descriptor.num_field_elements = 4 * D;
    let prefix = derive_public_matrix_prefix::<F>(2 * D, &descriptor.setup_seed);
    let expanded = AkitaExpandedSetup::from_trusted_seed_derived_prefix_streaming_unchecked(
        descriptor.clone(),
        prefix,
    )
    .expect("streaming expanded setup");
    assert!(expanded.is_streaming_shared());
    assert_eq!(expanded.shared_matrix().num_field_elements(), 2 * D);
    assert_eq!(expanded.shared_matrix_capacity(), 4 * D);

    let registry = SetupPrefixVerifierRegistry::new(descriptor.setup_seed.clone());
    let verifier_setup = AkitaVerifierSetup::from_parts(Arc::new(expanded), registry)
        .expect("verifier setup")
        .with_streaming_small_modulus_matrices(&[small_modulus_key()])
        .expect("streaming small-modulus matrices");

    let matrix = verifier_setup
        .expanded()
        .small_modulus_matrix(&small_modulus_key())
        .expect("streaming matrix present");
    assert!(matrix.is_streaming());
    assert!(!matrix.has_centered());
    assert_eq!(matrix.field().num_field_elements(), 0);
    verifier_setup
        .check()
        .expect("streaming verifier setup passes Valid::check");

    let mut wire = Vec::new();
    assert!(
        verifier_setup.serialize_compressed(&mut wire).is_err(),
        "streaming verifier setup must refuse serialization"
    );
}

#[test]
fn strict_verifier_setup_decode_rejects_matrix_not_derived_from_seed() {
    let descriptor = seed([7u8; 32]);
    let setup_seed = descriptor.setup_seed.clone();
    let wrong_seed = AkitaSetupSeed::shake256_paged_v1([9u8; 32]);
    let wrong_matrix = derive_public_matrix_prefix::<F>(2 * D, &wrong_seed);
    let setup = AkitaVerifierSetup {
        expanded: Arc::new(
            AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(descriptor, wrong_matrix),
        ),
        prefix_slots: SetupPrefixVerifierRegistry::new(setup_seed),
        prefix_contexts: BTreeMap::new(),
    };

    let mut bytes = Vec::new();
    setup.serialize_compressed(&mut bytes).unwrap();
    let err = AkitaVerifierSetup::<F>::deserialize_compressed(&bytes[..], &()).unwrap_err();

    assert!(err
        .to_string()
        .contains("setup shared_matrix does not match public matrix seed"));
}

#[test]
fn strict_verifier_setup_decode_rejects_truncated_seed_prefix_matrix() {
    let descriptor = seed([7u8; 32]);
    let setup_seed = descriptor.setup_seed.clone();
    let short_matrix = derive_public_matrix_prefix::<F>(D, &setup_seed);
    let setup = AkitaVerifierSetup {
        expanded: Arc::new(
            AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(descriptor, short_matrix),
        ),
        prefix_slots: SetupPrefixVerifierRegistry::new(setup_seed),
        prefix_contexts: BTreeMap::new(),
    };

    let mut bytes = Vec::new();
    setup.serialize_compressed(&mut bytes).unwrap();
    let err = AkitaVerifierSetup::<F>::deserialize_compressed(&bytes[..], &()).unwrap_err();

    assert!(err
        .to_string()
        .contains("flat matrix field count does not match expected setup shape"));
}

#[test]
fn strict_setup_decode_rejects_matrix_shape_before_payload() {
    let setup_seed = seed([7u8; 32]);
    let mut bytes = Vec::new();
    setup_seed.serialize_compressed(&mut bytes).unwrap();
    usize::MAX.serialize_compressed(&mut bytes).unwrap();
    let err = AkitaExpandedSetup::<F>::deserialize_compressed(&bytes[..], &()).unwrap_err();

    assert!(err
        .to_string()
        .contains("flat matrix field count does not match expected setup shape"));
}

#[test]
fn setup_seed_validity_is_not_the_generic_decode_allocation_cap() {
    let setup_seed = AkitaSetupDescriptor {
        max_num_vars: 32,
        max_num_batched_polys: 1,
        num_field_elements: MAX_GENERIC_SETUP_DECODE_FIELD_ELEMENTS + 1,
        setup_seed: [7u8; 32].into(),
    };

    setup_seed.check().unwrap();
    assert!(setup_seed.num_field_elements > MAX_GENERIC_SETUP_DECODE_FIELD_ELEMENTS);
}

#[test]
fn generic_setup_decode_still_rejects_shapes_above_allocation_cap() {
    let setup_seed = AkitaSetupDescriptor {
        max_num_vars: 32,
        max_num_batched_polys: 1,
        num_field_elements: MAX_GENERIC_SETUP_DECODE_FIELD_ELEMENTS + 1,
        setup_seed: [7u8; 32].into(),
    };
    let mut bytes = Vec::new();
    setup_seed.serialize_compressed(&mut bytes).unwrap();

    let err = AkitaExpandedSetup::<F>::deserialize_compressed(&bytes[..], &()).unwrap_err();

    assert!(matches!(
        err,
        SerializationError::LengthLimitExceeded { max, .. }
            if max == MAX_GENERIC_SETUP_DECODE_FIELD_ELEMENTS
    ));
}

#[test]
fn flat_derivation_is_deterministic_for_same_seed() {
    let seed = AkitaSetupSeed::shake256_paged_v1([42u8; 32]);
    let m1 = derive_public_matrix_prefix::<SmallF>(15 * SMALL_D, &seed);
    let m2 = derive_public_matrix_prefix::<SmallF>(15 * SMALL_D, &seed);
    assert_eq!(m1, m2);
}

#[test]
fn flat_derivation_is_prefix_stable() {
    let seed = AkitaSetupSeed::shake256_paged_v1([7u8; 32]);
    let small = derive_public_matrix_prefix::<SmallF>(6 * SMALL_D, &seed);
    let large = derive_public_matrix_prefix::<SmallF>(24 * SMALL_D, &seed);
    let small_view = small.ring_view::<SMALL_D>(1, 6).unwrap();
    let large_view = large.ring_view::<SMALL_D>(1, 6).unwrap();
    for c in 0..6 {
        assert_eq!(small_view.row(0).unwrap()[c], large_view.row(0).unwrap()[c]);
    }
}

#[test]
fn flat_derivation_matches_sequential_page_stream() {
    let seed = AkitaSetupSeed::shake256_paged_v1([5u8; 32]);
    let got = derive_public_matrix_prefix::<SmallF>(6 * SMALL_D, &seed);
    let mut page = SetupSeedPageXof::new::<SmallF>(&seed, 0);
    let expected = (0..6 * SMALL_D)
        .map(|_| SmallF::random(&mut page))
        .collect::<Vec<_>>();

    assert_eq!(got.as_field_slice(), expected.as_slice());
}

#[test]
fn flat_derivation_is_independent_of_ring_dimension() {
    let seed = AkitaSetupSeed::shake256_paged_v1([17u8; 32]);
    let d64 = derive_public_matrix_prefix::<SmallF>(8 * 64, &seed);
    let d128 = derive_public_matrix_prefix::<SmallF>(4 * 128, &seed);

    assert_eq!(d64.as_field_slice(), d128.as_field_slice());
}

#[test]
fn flat_derivation_is_prefix_stable_across_page_boundary() {
    let seed = AkitaSetupSeed::shake256_paged_v1([23u8; 32]);
    let page_field_elements = seed.derivation.page_field_elements();
    let through_page_zero = derive_public_matrix_prefix::<SmallF>(page_field_elements, &seed);
    let into_page_one = derive_public_matrix_prefix::<SmallF>(page_field_elements + 64, &seed);

    assert_eq!(
        through_page_zero.as_field_slice(),
        &into_page_one.as_field_slice()[..page_field_elements]
    );
}

#[test]
fn setup_format_rejects_foreign_tag() {
    for (tag, seed) in [
        (1, AkitaSetupSeed::shake256_paged_v1([31; 32])),
        (2, AkitaSetupSeed::shake128_paged_v1([31; 32])),
    ] {
        let mut bytes = Vec::new();
        seed.serialize_compressed(&mut bytes).unwrap();
        assert_eq!(bytes[0], tag);
        bytes[0] = 3;
        assert!(AkitaSetupSeed::deserialize_compressed_exact(&bytes, &()).is_err());
        let registry = SetupPrefixVerifierRegistry::<F>::new(seed);
        let mut envelope = Vec::new();
        registry.serialize_compressed(&mut envelope).unwrap();
        assert_eq!(envelope[0], tag);
        let decoded =
            SetupPrefixVerifierRegistry::<F>::deserialize_compressed_exact(&envelope, &()).unwrap();
        assert_eq!(decoded, registry);
        envelope[0] = 3;
        assert!(
            SetupPrefixVerifierRegistry::<F>::deserialize_compressed_exact(&envelope, &()).is_err()
        );
    }
}

#[test]
fn shake128_requires_new_domains() {
    let mode = PublicMatrixDerivation::Shake128PagedV1;
    assert_eq!(
        mode.field_domain(),
        b"akita/commitment/public-field-stream/shake128"
    );
    assert_eq!(
        mode.residue_domain(),
        b"akita/commitment/small-modulus-residue-stream/wide-v1/shake128"
    );
}

// The SHAKE128 page boundaries were computed independently with Python hashlib.
#[test]
fn paged_derivation_golden_vector() {
    let seed = AkitaSetupSeed::shake256_paged_v1([31u8; 32]);
    let wide = AkitaSetupSeed::shake128_paged_v1(seed.seed);
    fn samples<F: Field + CanonicalEncoding>(seed: &AkitaSetupSeed) -> [u128; 3] {
        let page_field_elements = seed.derivation.page_field_elements();
        let derived = derive_public_matrix_prefix::<F>(page_field_elements + 64, seed);
        let canonical = derived
            .as_field_slice()
            .iter()
            .map(|value| {
                value
                    .to_u128_checked()
                    .expect("Akita field element must fit in u128")
            })
            .collect::<Vec<_>>();
        [
            canonical[0],
            canonical[page_field_elements - 1],
            canonical[page_field_elements],
        ]
    }

    assert_eq!(
        samples::<Prime32Offset99>(&wide),
        [142_537_152, 3_009_554_449, 553_050_767,]
    );
    assert_eq!(
        samples::<Prime32Offset99>(&seed),
        [985_701_565, 215_851_758, 196_317_274]
    );
    assert_eq!(
        samples::<Prime64Offset59>(&wide),
        [
            15_008_140_181_877_296_472,
            11_175_990_602_842_502_386,
            9_592_775_759_048_213_026,
        ]
    );
    assert_eq!(
        samples::<Prime64Offset59>(&seed),
        [
            15_459_661_060_209_904_737,
            1_106_841_764_157_043_686,
            11_841_567_322_073_738_392,
        ]
    );
    assert_eq!(
        samples::<Prime128Offset275>(&wide),
        [
            245_044_288_089_403_722_588_107_993_989_687_092_453,
            262_286_276_504_267_137_013_506_360_234_552_019_100,
            114_189_610_725_104_906_820_939_784_642_793_900_478,
        ]
    );
    assert_eq!(
        samples::<Prime128Offset275>(&seed),
        [
            9_840_922_769_526_400_152_209_492_837_491_680_711,
            87_058_165_705_274_552_119_584_186_413_843_782_366,
            214_441_952_004_995_181_775_787_633_634_410_275_750,
        ]
    );
}

#[test]
fn page_xof_binds_the_field_modulus() {
    type OtherF = Fp32<4294967291>;

    let seed = AkitaSetupSeed::shake256_paged_v1([29u8; 32]);
    let mut small = SetupSeedPageXof::new::<SmallF>(&seed, 0);
    let mut other = SetupSeedPageXof::new::<OtherF>(&seed, 0);
    let mut small_bytes = [0u8; 32];
    let mut other_bytes = [0u8; 32];
    small.fill_bytes(&mut small_bytes);
    other.fill_bytes(&mut other_bytes);

    assert_ne!(small_bytes, other_bytes);
}

#[test]
fn different_shapes_from_same_flat() {
    let seed = AkitaSetupSeed::shake256_paged_v1([13u8; 32]);
    let flat = derive_public_matrix_prefix::<SmallF>(12 * SMALL_D, &seed);
    let view_3x4 = flat.ring_view::<SMALL_D>(3, 4).unwrap();
    let view_2x6 = flat.ring_view::<SMALL_D>(2, 6).unwrap();

    assert_eq!(view_3x4.row(0).unwrap()[0], view_2x6.row(0).unwrap()[0]);
    assert_eq!(view_3x4.row(0).unwrap()[3], view_2x6.row(0).unwrap()[3]);
    assert_ne!(view_3x4.row(1).unwrap()[0], view_2x6.row(1).unwrap()[0]);
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
fn detect_aarch64_sha3_for_test() -> bool {
    let detected = std::arch::is_aarch64_feature_detected!("sha3");
    if std::env::var_os("AKITA_REQUIRE_AARCH64_SHA3").is_some() {
        assert!(
            detected,
            "AArch64 SHA3 feature is required by AKITA_REQUIRE_AARCH64_SHA3"
        );
    }
    if std::env::var_os("AKITA_REQUIRE_NO_AARCH64_SHA3").is_some() {
        assert!(
            !detected,
            "AArch64 SHA3 feature must be absent under AKITA_REQUIRE_NO_AARCH64_SHA3"
        );
    }
    detected
}

#[test]
fn shared_page_pairs_match_the_previous_generator_at_odd_page_counts() {
    type Field64 = Prime64Offset59;
    let seed = AkitaSetupSeed::shake256_paged_v1([0x37; 32]);
    let page = seed.derivation.page_field_elements();
    let prefix = public_matrix_prefix_bytes(&seed, &field_modulus_bytes::<Field64>());
    let width = keccak_simd::simd_batch_width();
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        let sha3 = detect_aarch64_sha3_for_test();
        assert_eq!(PairedFieldPages::<Field64>::new(&seed).is_some(), sha3);
    }
    for start in [0, 255] {
        for len in [page - 1, 2 * page + 17, 5 * page, 6 * page + 1] {
            let mut previous = vec![Field64::zero(); len];
            for (i, chunk) in previous.chunks_mut(width * page).enumerate() {
                let base = start + width * i;
                if !keccak_simd::try_fill_field_pages(
                    seed.derivation,
                    &prefix,
                    page,
                    8,
                    base,
                    chunk,
                ) {
                    for (j, dst) in chunk.chunks_mut(page).enumerate() {
                        range::fill_page(&seed, base + j, 0, dst);
                    }
                }
            }
            let mut actual = vec![Field64::zero(); len];
            derive_public_matrix_pages_into(start, &seed, &mut actual);
            assert_eq!(actual, previous, "first page {start}, length {len}");
            if start == 0 {
                assert_eq!(
                    derive_public_matrix_prefix::<Field64>(len, &seed).as_field_slice(),
                    previous.as_slice()
                );
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[test]
fn shared_field_prefixes_match_hybrid_for_four_prefix_lengths() {
    if !detect_aarch64_sha3_for_test() {
        return;
    }
    type Field64 = Prime64Offset59;
    let seed = AkitaSetupSeed::shake128_paged_v1(sample_akita_setup_seed().seed);
    assert!(PairedFieldPages::<Field64>::new(&seed).is_some());
    let page = seed.derivation.page_field_elements();
    let prefix = public_matrix_prefix_bytes(&seed, &field_modulus_bytes::<Field64>());
    let mut previous = vec![Field64::zero(); 3 * page];
    for len in [3_198_976, 1_610_752, 1_179_648, 6_533_120] {
        let current = derive_public_matrix_prefix::<Field64>(len, &seed);
        for (batch, actual) in current.as_field_slice().chunks(3 * page).enumerate() {
            let expected = &mut previous[..actual.len()];
            let base = batch * 3;
            if !keccak_simd::try_fill_field_pages(seed.derivation, &prefix, page, 8, base, expected)
            {
                range::fill_page(&seed, base, 0, expected);
            }
            assert_eq!(actual, expected, "length {len}, first page {base}");
        }
    }
}
