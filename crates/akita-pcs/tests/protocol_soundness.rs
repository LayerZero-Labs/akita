#![allow(missing_docs)]

use akita_config::proof_optimized::{fp128, fp32, fp64};
use akita_config::{CommitmentConfig, TrustedScheduleCatalog};
use akita_cpu_backend::{CommitmentHandle, CpuBackend, DensePoly, GroupContext};
use akita_error::AkitaError;
use akita_params::{
    lagrange_weights, BasisMode, CommittedGroupBatchProfile, OpeningScheduleSelection,
    PolynomialGroupLayout, ScheduleLookupKey,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_prover::SelectedProverOpeningData;
use akita_serialization::{AkitaDeserialize, AkitaSerialize, Valid};
use akita_types::{
    AkitaVerifierSetup, CommittedGroup, FpExtEncoding, GroupBatchStatement, OpeningClaims,
    PolynomialGroupClaims,
};
use jolt_field::{
    CanonicalBytes, CanonicalEncoding, ExtField, Field, Fold, One, PseudoMersenne, Ring, Unreduced,
    Zero,
};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::common;
use common::load_workspace_scheme;
#[cfg(feature = "logging-transcript")]
use common::mutations::{
    assert_ranges_match_context, representative_mutation_ranges, selected_sumcheck_protocols,
};

const STACK_SIZE: usize = 256 * 1024 * 1024;

fn run_on_large_stack(f: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(STACK_SIZE)
        .spawn(f)
        .expect("failed to spawn soundness test thread")
        .join()
        .expect("soundness test thread panicked");
}

fn selection_for<Cfg: CommitmentConfig>(
    commitment: &CommittedGroup<Cfg::Field>,
    schedules: &TrustedScheduleCatalog<Cfg>,
) -> OpeningScheduleSelection {
    schedules
        .resolve_profiles(
            &CommittedGroupBatchProfile {
                final_group: *commitment.profile(),
                precommitteds: Vec::new(),
            },
            0,
        )
        .expect("select schedule")
        .selection()
}

type ProverInput<'a, Cfg> = SelectedProverOpeningData<
    'a,
    <Cfg as CommitmentConfig>::ExtField,
    CommitmentHandle<<Cfg as CommitmentConfig>::Field, <Cfg as CommitmentConfig>::ExtField>,
    <Cfg as CommitmentConfig>::Field,
>;

fn prove_input<'a, Cfg>(
    selection: OpeningScheduleSelection,
    point: &'a [Cfg::ExtField],
    opening: Cfg::ExtField,
    commitment: &'a CommittedGroup<Cfg::Field>,
    hint: CommitmentHandle<Cfg::Field, Cfg::ExtField>,
    schedules: &TrustedScheduleCatalog<Cfg>,
) -> ProverInput<'a, Cfg>
where
    Cfg: CommitmentConfig,
{
    let group = PolynomialGroupClaims::new(point.to_vec(), vec![opening], commitment.clone())
        .expect("valid prover group");
    let selected = SelectedProverOpeningData::from_committed_claims::<Cfg>(
        OpeningClaims::from_groups(vec![group]).expect("valid prover claims"),
        vec![hint],
        schedules,
    )
    .expect("valid prover opening data");
    assert_eq!(selected.selection(), selection);
    selected
}

fn verify_input<'a, Cfg: CommitmentConfig>(
    selection: OpeningScheduleSelection,
    point: &[Cfg::ExtField],
    opening: Cfg::ExtField,
    commitment: &'a CommittedGroup<Cfg::Field>,
) -> GroupBatchStatement<'a, Cfg::ExtField, Cfg::Field> {
    let group = PolynomialGroupClaims::new(point.to_vec(), vec![opening], commitment)
        .expect("valid verifier group");
    GroupBatchStatement::new(
        selection,
        OpeningClaims::from_groups(vec![group]).expect("valid verifier claims"),
    )
    .expect("valid verifier statement")
}

type Fixture<F, E> = (
    AkitaVerifierSetup<F>,
    CommittedGroup<F>,
    Vec<u8>,
    Vec<E>,
    E,
    OpeningScheduleSelection,
);

fn make_dense_fixture<F, Cfg>(
    scheme: &AkitaCommitmentScheme<Cfg>,
    num_vars: usize,
    label: &'static [u8],
) -> Fixture<F, Cfg::ExtField>
where
    F: CanonicalBytes
        + CanonicalEncoding
        + Unreduced
        + Field
        + Ring
        + PseudoMersenne
        + Valid
        + AkitaDeserialize<Context = ()>
        + AkitaSerialize
        + jolt_field::WithCommitAccumulator
        + 'static,
    <F as Unreduced>::Wide: From<F>,
    Cfg: CommitmentConfig<Field = F>,
    Cfg::ExtField: ExtField<F> + FpExtEncoding<F> + Unreduced + Fold + AkitaSerialize,
{
    let mut rng = StdRng::seed_from_u64(0x0ddc_0ffe_e123_4567);
    let evaluations = (0..1usize << num_vars)
        .map(|_| F::from_u128_reduced(rng.gen::<u128>()))
        .collect::<Vec<_>>();
    let polynomial = DensePoly::from_field_evals(num_vars, &evaluations).expect("dense fixture");
    let point = (0..num_vars)
        .map(|_| {
            let coordinates = (0..Cfg::ExtField::DEGREE)
                .map(|_| F::from_u128_reduced(rng.gen::<u128>()))
                .collect::<Vec<_>>();
            Cfg::ExtField::from_base_slice(&coordinates)
        })
        .collect::<Vec<_>>();
    let weights = lagrange_weights(&point).expect("Lagrange weights");
    let opening = evaluations
        .iter()
        .zip(weights)
        .fold(Cfg::ExtField::zero(), |sum, (&value, weight)| {
            sum + Cfg::ExtField::lift_base(value) * weight
        });

    let setup = scheme.setup_prover(num_vars, 1).expect("prover setup");
    let stack = CpuBackend::new(setup.expanded.clone()).expect("prover backend");
    let verifier_setup = scheme.setup_verifier(&setup).expect("verifier setup");
    let akita_cpu_backend::CommitOutput {
        committed_group: commitment,
        private_handle: hint,
    } = stack
        .commit(
            scheme.schedules(),
            &stack.import_source(vec![polynomial]).expect("source"),
            GroupContext::scheduler_without_precommitted_groups(),
        )
        .expect("commitment");
    let selection = selection_for::<Cfg>(&commitment, scheme.schedules());
    let proof = scheme
        .batched_prove(
            &setup,
            prove_input::<Cfg>(
                selection,
                &point,
                opening,
                &commitment,
                hint,
                scheme.schedules(),
            ),
            &stack,
            label,
            BasisMode::Lagrange,
        )
        .expect("native proof");
    (verifier_setup, commitment, proof, point, opening, selection)
}

fn assert_soundness_boundaries<F, Cfg>(num_vars: usize, label: &'static [u8])
where
    F: CanonicalBytes
        + CanonicalEncoding
        + Unreduced
        + Field
        + Ring
        + PseudoMersenne
        + Valid
        + AkitaDeserialize<Context = ()>
        + AkitaSerialize
        + jolt_field::WithCommitAccumulator
        + 'static,
    <F as Unreduced>::Wide: From<F>,
    Cfg: CommitmentConfig<Field = F> + 'static,
    Cfg::ExtField: ExtField<F> + FpExtEncoding<F> + Unreduced + Fold + AkitaSerialize,
{
    let scheme =
        load_workspace_scheme::<Cfg>(akita_params::ChunkedWitnessCfg::default_non_chunked())
            .expect("workspace schedule catalog");
    #[cfg(feature = "logging-transcript")]
    akita_transcript::clear_thread_events();
    let (setup, commitment, proof, point, opening, selection) =
        make_dense_fixture::<F, Cfg>(&scheme, num_vars, label);
    #[cfg(feature = "logging-transcript")]
    let proof_ranges = akita_transcript::thread_proof_ranges();
    #[cfg(feature = "logging-transcript")]
    assert_ranges_match_context(&proof_ranges);
    let resolved = scheme
        .schedules()
        .resolve_selection(selection)
        .expect("selected schedule");
    let bound = akita_schedules::expanded_schedule_proof_bound(
        &ScheduleLookupKey {
            root_accumulated_setup_prefix_len: 0,
            final_group: resolved.profiles().final_group.group,
            precommitteds: resolved.profiles().precommitteds.clone(),
        },
        resolved.schedule(),
        scheme.schedules().policy(),
    )
    .expect("native proof bound");
    assert!(
        proof.len() <= bound,
        "valid native proof exceeds its schedule-derived parser bound"
    );
    let verify = |candidate: &[u8], claimed: Cfg::ExtField, session: &[u8]| {
        scheme.verifier(setup.clone()).and_then(|verifier| {
            verifier.batched_verify(
                candidate,
                session,
                verify_input::<Cfg>(selection, &point, claimed, &commitment),
                BasisMode::Lagrange,
                akita_verifier::SetupPolicy::Check(None),
            )
        })
    };

    verify(&proof, opening, label).expect("honest native proof must verify");
    verify(&proof, opening + Cfg::ExtField::one(), label)
        .expect_err("claimed opening must be bound");
    verify(&proof, opening, b"soundness/wrong-session").expect_err("session must be bound");

    let mut trailing = proof.clone();
    trailing.push(0);
    assert!(matches!(
        verify(&trailing, opening, label),
        Err(AkitaError::InvalidProof)
    ));
    assert!(matches!(
        verify(&proof[..proof.len() - 1], opening, label),
        Err(AkitaError::InvalidProof)
    ));

    #[cfg(feature = "logging-transcript")]
    let mutation_offsets = {
        let by_role = representative_mutation_ranges(proof_ranges);
        assert!(
            !by_role.is_empty(),
            "native proof must expose fixed-shape semantic-role ranges"
        );
        let sumcheck_protocols = selected_sumcheck_protocols(&by_role);
        for protocol in [
            akita_params::SumcheckProtocol::Stage1,
            akita_params::SumcheckProtocol::Stage2,
        ] {
            assert!(
                sumcheck_protocols.contains(&protocol),
                "native fixture must exercise {protocol:?} sumcheck messages"
            );
        }
        for (family, protocol) in [
            (
                akita_transcript::SITE_FAMILY_PHYSICAL_L2,
                akita_params::SumcheckProtocol::PhysicalL2,
            ),
            (
                akita_transcript::SITE_FAMILY_STAGE3,
                akita_params::SumcheckProtocol::Stage3,
            ),
        ] {
            if by_role.iter().any(|(bucket, _)| bucket.family == family) {
                assert!(
                    sumcheck_protocols.contains(&protocol),
                    "fixture with {protocol:?} messages must mutate its sumcheck"
                );
            }
        }
        if Cfg::ExtField::DEGREE > 1 {
            assert!(
                by_role.iter().any(|(bucket, _)| bucket.family
                    == akita_transcript::SITE_FAMILY_EXTENSION_OPENING_REDUCTION),
                "extension-field workload must exercise native EOR messages"
            );
            assert!(
                sumcheck_protocols
                    .contains(&akita_params::SumcheckProtocol::ExtensionOpeningReduction),
                "extension-field workload must exercise EOR sumcheck messages"
            );
        }
        by_role
            .into_iter()
            .map(|(_, range)| range.start)
            .collect::<Vec<_>>()
    };
    #[cfg(not(feature = "logging-transcript"))]
    let mutation_offsets = vec![
        0,
        proof.len() / 4,
        proof.len() / 2,
        proof.len() * 3 / 4,
        proof.len() - 1,
    ];
    for offset in mutation_offsets {
        let mut malformed = proof.clone();
        malformed[offset] ^= 1;
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            verify(&malformed, opening, label)
        }));
        assert!(
            matches!(outcome, Ok(Err(AkitaError::InvalidProof))),
            "mutated native proof at offset {offset} must be classified as InvalidProof: {outcome:?}"
        );
    }
}

#[test]
fn fp128_stream_rejects_statement_session_and_proof_mutations() {
    run_on_large_stack(|| {
        assert_soundness_boundaries::<fp128::Field, fp128::Dense>(14, b"soundness/fp128-native");
    });
}

#[test]
fn fp32_extension_stream_rejects_statement_session_and_proof_mutations() {
    run_on_large_stack(|| {
        assert_soundness_boundaries::<fp32::Field, fp32::Dense>(
            20,
            b"soundness/fp32-extension-native",
        );
    });
}

#[test]
fn small_field_dense_uncataloged_roots_fail_fast() {
    let fp32_catalog = akita_config::test_support::workspace_schedule_catalog::<fp32::Dense>(
        akita_params::ChunkedWitnessCfg::default_non_chunked(),
    )
    .expect("fp32 dense catalog");
    let fp64_catalog = akita_config::test_support::workspace_schedule_catalog::<fp64::Dense>(
        akita_params::ChunkedWitnessCfg::default_non_chunked(),
    )
    .expect("fp64 dense catalog");
    for result in [
        fp32_catalog.resolve_key(&ScheduleLookupKey::single(
            PolynomialGroupLayout::singleton(8),
        )),
        fp64_catalog.resolve_key(&ScheduleLookupKey::single(
            PolynomialGroupLayout::singleton(9),
        )),
    ] {
        assert!(matches!(
            result,
            Err(akita_error::AkitaError::UnsupportedSchedule(_))
        ));
    }
}

#[test]
fn tiny_roots_and_setup_capacities_are_rejected() {
    let scheme = load_workspace_scheme::<fp128::Dense>(
        akita_params::ChunkedWitnessCfg::default_non_chunked(),
    )
    .expect("workspace schedule catalog");
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(4));
    assert!(matches!(
        scheme.schedules().resolve_key(&key),
        Err(akita_error::AkitaError::UnsupportedSchedule(_))
    ));
    let error = scheme
        .setup_prover(4, 1)
        .expect_err("tiny setup capacity must reject");
    assert!(matches!(error, akita_error::AkitaError::InvalidSetup(_)));
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
fn detect_aarch64_sha3_for_soundness_test() -> bool {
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

/// The shared-matrix prefix a streaming verifier setup must hold resident
/// for `selection`: the terminal matrix and the compression maps.
fn resident_prefix_len(
    scheme: &AkitaCommitmentScheme<fp64::Dense>,
    selection: OpeningScheduleSelection,
) -> usize {
    let resolved = scheme
        .schedules()
        .resolve_selection(selection)
        .expect("resolved schedule");
    let layout = resolved
        .profiles()
        .opening_layout()
        .expect("opening layout");
    akita_params::verifier_setup_resident_prefix_capacity_for_schedule(resolved.schedule(), &layout)
        .expect("resident prefix capacity")
        .num_field_elements
}

fn streaming_verifier_setup_with_prefix(
    setup: &AkitaVerifierSetup<fp64::Field>,
    prefix_len: usize,
) -> AkitaVerifierSetup<fp64::Field> {
    let descriptor = setup.expanded().descriptor().clone();
    assert!(
        prefix_len < descriptor.num_field_elements,
        "streaming fixture must leave a non-empty root tail ({prefix_len} vs {})",
        descriptor.num_field_elements
    );
    let prefix =
        akita_types::derive_public_matrix_prefix::<fp64::Field>(prefix_len, &descriptor.setup_seed);
    let streaming_expanded =
        akita_types::AkitaExpandedSetup::from_trusted_seed_derived_prefix_streaming_unchecked(
            descriptor, prefix,
        )
        .expect("streaming expanded setup");
    assert!(streaming_expanded.is_streaming_shared());
    AkitaVerifierSetup::from_parts(
        std::sync::Arc::new(streaming_expanded),
        setup.prefix_slots().clone(),
    )
    .expect("streaming verifier setup")
}

fn build_streaming_verifier_setup(
    scheme: &AkitaCommitmentScheme<fp64::Dense>,
    selection: OpeningScheduleSelection,
    setup: &AkitaVerifierSetup<fp64::Field>,
) -> (AkitaVerifierSetup<fp64::Field>, usize) {
    let prefix_len = resident_prefix_len(scheme, selection);
    (
        streaming_verifier_setup_with_prefix(setup, prefix_len),
        prefix_len,
    )
}

#[test]
fn fp64_fused_root_tail_matches_materialized_end_to_end() {
    run_on_large_stack(|| {
        type Cfg = fp64::Dense;
        const NV: usize = 20;
        let label = b"setup/fused-root-tail-e2e";
        let scheme =
            load_workspace_scheme::<Cfg>(akita_params::ChunkedWitnessCfg::default_non_chunked())
                .expect("fp64 dense catalog");
        let (materialized, commitment, proof, point, opening, selection) =
            make_dense_fixture::<fp64::Field, Cfg>(&scheme, NV, label);
        let (streaming, resident_prefix_len) =
            build_streaming_verifier_setup(&scheme, selection, &materialized);

        // Admission follows what the streaming setup holds resident: the
        // prefix of the stored reads is enough and one element less is not.
        let row = scheme
            .schedules()
            .resolve_selection(selection)
            .expect("resolved schedule");
        let admits = |setup: &AkitaVerifierSetup<fp64::Field>| {
            akita_config::TrustedScheduleCatalog::<Cfg>::verifier_admits(
                setup.expanded(),
                row,
                akita_params::SetupMode::Check,
            )
            .expect("admission")
        };
        assert!(admits(&materialized));
        assert!(admits(&streaming));
        let short = streaming_verifier_setup_with_prefix(&materialized, resident_prefix_len - 1);
        assert!(!admits(&short));

        // The catalog-wide sizer covers this row, and a setup that keeps the
        // prefix it returns resident admits every row it priced.
        let descriptor = materialized.expanded().descriptor().clone();
        let capacities = akita_config::VerifierSetupCapacities::from_catalog(
            scheme.schedules(),
            descriptor.max_num_vars,
            descriptor.max_num_batched_polys,
        )
        .expect("verifier setup capacities");
        let sized_prefix = capacities.reused_prefix_capacity().num_field_elements;
        assert!(sized_prefix >= resident_prefix_len);
        assert!(capacities.matrix_capacity().num_field_elements <= descriptor.num_field_elements);
        let sized = if sized_prefix < descriptor.num_field_elements {
            streaming_verifier_setup_with_prefix(&materialized, sized_prefix)
        } else {
            materialized.clone()
        };
        let priced = scheme
            .schedules()
            .rows_within_setup_capacity(descriptor.max_num_vars, descriptor.max_num_batched_polys)
            .expect("rows within the setup capacity");
        assert!(!priced.is_empty());
        for priced_row in priced {
            assert!(
                akita_config::TrustedScheduleCatalog::<Cfg>::verifier_admits(
                    sized.expanded(),
                    priced_row,
                    akita_params::SetupMode::Check,
                )
                .expect("admission"),
                "a row the sizer priced is not admitted"
            );
        }

        let verify_with = |setup: &AkitaVerifierSetup<fp64::Field>,
                           candidate: &[u8],
                           claimed: <Cfg as CommitmentConfig>::ExtField,
                           session: &[u8]| {
            scheme
                .verifier(setup.clone())
                .expect("valid setup shape")
                .batched_verify(
                    candidate,
                    session,
                    verify_input::<Cfg>(selection, &point, claimed, &commitment),
                    BasisMode::Lagrange,
                    akita_verifier::SetupPolicy::Check(None),
                )
        };

        verify_with(&materialized, &proof, opening, label)
            .expect("materialized setup must accept honest proof");
        verify_with(&streaming, &proof, opening, label)
            .expect("streaming fused-tail setup must accept honest proof");

        let mut tampered_proof = proof.clone();
        let mid = tampered_proof.len() / 2;
        tampered_proof[mid] ^= 1;
        for (name, candidate, claimed, session) in [
            (
                "wrong_opening",
                proof.as_slice(),
                opening + <Cfg as CommitmentConfig>::ExtField::one(),
                label.as_slice(),
            ),
            (
                "wrong_session",
                proof.as_slice(),
                opening,
                b"setup/wrong-session".as_slice(),
            ),
            (
                "flipped_proof_byte",
                tampered_proof.as_slice(),
                opening,
                label.as_slice(),
            ),
        ] {
            let mat_res = verify_with(&materialized, candidate, claimed, session);
            let str_res = verify_with(&streaming, candidate, claimed, session);
            assert!(
                matches!(mat_res, Err(AkitaError::InvalidProof)),
                "materialized path must refuse {name} with InvalidProof, got {mat_res:?}"
            );
            assert!(
                matches!(str_res, Err(AkitaError::InvalidProof)),
                "streaming path must refuse {name} with InvalidProof, got {str_res:?}"
            );
        }
    });
}

fn check_one_changed_public_coefficient_refusal() -> Result<(), String> {
    type Cfg = fp64::Dense;
    const NV: usize = 20;
    let label = b"setup/one-changed-coefficient";
    let scheme =
        load_workspace_scheme::<Cfg>(akita_params::ChunkedWitnessCfg::default_non_chunked())
            .map_err(|e| format!("fp64 dense catalog: {e}"))?;

    let prover_setup = scheme
        .setup_prover(NV, 1)
        .map_err(|e| format!("prover setup: {e}"))?;
    let descriptor = prover_setup.expanded.descriptor().clone();
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        let sha3 = detect_aarch64_sha3_for_soundness_test();
        let paired_available =
            akita_types::PairedFieldPages::<fp64::Field>::new(&descriptor.setup_seed).is_some();
        if paired_available != sha3 {
            return Err(format!(
                "PairedFieldPages availability ({paired_available}) disagreed with sha3 ({sha3})"
            ));
        }
    }

    let verifier_setup = scheme
        .setup_verifier(&prover_setup)
        .map_err(|e| format!("verifier setup: {e}"))?;

    let mut rng = StdRng::seed_from_u64(0x0ddc_0ffe_e123_4567);
    let evaluations = (0..1usize << NV)
        .map(|_| fp64::Field::from_u128_reduced(rng.gen::<u128>()))
        .collect::<Vec<_>>();
    let point = (0..NV)
        .map(|_| {
            let coords = (0..<Cfg as CommitmentConfig>::ExtField::DEGREE)
                .map(|_| fp64::Field::from_u128_reduced(rng.gen::<u128>()))
                .collect::<Vec<_>>();
            <Cfg as CommitmentConfig>::ExtField::from_base_slice(&coords)
        })
        .collect::<Vec<_>>();
    let weights = lagrange_weights(&point).map_err(|e| format!("lagrange: {e}"))?;
    let opening = evaluations.iter().zip(weights).fold(
        <Cfg as CommitmentConfig>::ExtField::zero(),
        |sum, (&v, w)| sum + <Cfg as CommitmentConfig>::ExtField::lift_base(v) * w,
    );

    let prove_with_expanded =
        |expanded: std::sync::Arc<akita_types::AkitaExpandedSetup<fp64::Field>>| {
            let polynomial =
                DensePoly::from_field_evals(NV, &evaluations).map_err(|e| format!("poly: {e}"))?;
            let setup = akita_cpu_backend::AkitaProverSetup {
                expanded: expanded.clone(),
                prefix_slots: prover_setup.prefix_slots.clone(),
            };
            let stack = CpuBackend::new(expanded).map_err(|e| format!("backend: {e}"))?;
            let akita_cpu_backend::CommitOutput {
                committed_group: commitment,
                private_handle: hint,
            } = stack
                .commit(
                    scheme.schedules(),
                    &stack
                        .import_source(vec![polynomial])
                        .map_err(|e| format!("import: {e}"))?,
                    GroupContext::scheduler_without_precommitted_groups(),
                )
                .map_err(|e| format!("commit: {e}"))?;
            let selection = selection_for::<Cfg>(&commitment, scheme.schedules());
            let proof = scheme
                .batched_prove(
                    &setup,
                    prove_input::<Cfg>(
                        selection,
                        &point,
                        opening,
                        &commitment,
                        hint,
                        scheme.schedules(),
                    ),
                    &stack,
                    label,
                    BasisMode::Lagrange,
                )
                .map_err(|e| format!("prove: {e}"))?;
            Ok::<_, String>((commitment, selection, proof))
        };

    let full_derived = akita_types::derive_public_matrix_prefix::<fp64::Field>(
        descriptor.num_field_elements,
        &descriptor.setup_seed,
    );
    let honest_expanded = std::sync::Arc::new(
        akita_types::AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(
            descriptor.clone(),
            full_derived.clone(),
        ),
    );
    let (honest_commitment, honest_selection, honest_proof) = prove_with_expanded(honest_expanded)?;
    let (streaming_setup, resident_prefix_len) =
        build_streaming_verifier_setup(&scheme, honest_selection, &verifier_setup);

    // Choose a coefficient in the page-aligned streaming root tail so that
    // `paired::contract` reads it directly on AArch64 SHA3, while lower folds
    // and prefix slots remain untouched.
    let page_size = descriptor.setup_seed.derivation.page_field_elements();
    let tail_idx = resident_prefix_len.div_ceil(page_size) * page_size;
    if tail_idx >= full_derived.as_field_slice().len() {
        return Err(format!(
            "tail_idx {tail_idx} out of range for matrix len {}",
            full_derived.as_field_slice().len()
        ));
    }

    let mut mutated_coeffs = full_derived.as_field_slice().to_vec();
    let word = mutated_coeffs[tail_idx]
        .to_u64_checked()
        .ok_or_else(|| "non-canonical prime field word".to_string())?;
    let flipped = if word == 0 { 1 } else { word ^ 1 };
    mutated_coeffs[tail_idx] = fp64::Field::from_u64(flipped);

    let mutated_expanded = std::sync::Arc::new(
        akita_types::AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(
            descriptor,
            akita_params::FlatMatrix::from_flat_data(mutated_coeffs),
        ),
    );
    let mutated_verifier_setup = AkitaVerifierSetup::from_parts(
        mutated_expanded.clone(),
        verifier_setup.prefix_slots().clone(),
    )
    .map_err(|e| format!("mutated verifier setup: {e}"))?;

    let run_verify = |setup: &AkitaVerifierSetup<fp64::Field>,
                      commitment: &CommittedGroup<fp64::Field>,
                      selection: OpeningScheduleSelection,
                      proof: &[u8]| {
        scheme
            .verifier(setup.clone())
            .expect("valid setup shape")
            .batched_verify(
                proof,
                label,
                verify_input::<Cfg>(selection, &point, opening, commitment),
                BasisMode::Lagrange,
                akita_verifier::SetupPolicy::Check(None),
            )
    };

    run_verify(
        &verifier_setup,
        &honest_commitment,
        honest_selection,
        &honest_proof,
    )
    .map_err(|e| format!("honest materialized verification failed: {e}"))?;

    let mat_mut_res = run_verify(
        &mutated_verifier_setup,
        &honest_commitment,
        honest_selection,
        &honest_proof,
    );
    if !matches!(mat_mut_res, Err(AkitaError::InvalidProof)) {
        return Err(format!(
            "materialized flipped coefficient must fail with InvalidProof, got {mat_mut_res:?}"
        ));
    }
    // Part 2: prove against the mutated matrix (one flipped bit at `tail_idx`)
    // and verify against the honest streaming setup whose fused tail derives
    // `tail_idx` via `paired::contract`.
    let (mut_commitment, mut_selection, mut_proof) = prove_with_expanded(mutated_expanded)?;
    run_verify(
        &mutated_verifier_setup,
        &mut_commitment,
        mut_selection,
        &mut_proof,
    )
    .map_err(|e| format!("control verification with matching mutated matrix failed: {e}"))?;

    let stream_refusal = run_verify(&streaming_setup, &mut_commitment, mut_selection, &mut_proof);
    if !matches!(stream_refusal, Err(AkitaError::InvalidProof)) {
        return Err(format!(
            "streaming fused tail must refuse proof with flipped tail coefficient, got {stream_refusal:?}"
        ));
    }
    Ok(())
}

#[test]
fn fp64_opening_rejects_one_changed_public_coefficient() {
    run_on_large_stack(|| {
        check_one_changed_public_coefficient_refusal()
            .expect("flipped public coefficient must be refused at root Stage 2");
    });
}
