use super::*;
use akita_types::{Commitment, CommittedGroup, RingVec};
use akita_zk::{
    AkitaZkProfile, CompletionFp64Aux2, CompletionFp64Z26, ProfileSetup, Q128Profile,
    Q64Ext2Profile,
};
use jolt_field::ExtField;
use jolt_zk::masking::ZkError;

#[test]
fn standalone_akita_zk_opening_e2e_with_cold_multiblock_residual() {
    run_q128(false, 256, 3);
}

#[test]
fn standalone_akita_zk_offloaded_tail_rejects_tampered_answers() {
    run_q128(true, 256, 3);
}

#[test]
fn mixed_ring_degrees_with_direct_completion() {
    run_q128(false, 128, 6);
    run_q128(false, 512, 2);
}

#[test]
fn mixed_ring_degrees_with_offloaded_completion() {
    run_q128(true, 128, 6);
    run_q128(true, 512, 2);
}

fn run_q128(offload: bool, pad_dim: usize, pad_rank: usize) {
    run_on_large_stack(move || {
        const NUM_VARS: usize = 16;
        const NUM_POLYS: usize = 2;
        let chunk_size = akita_config::unit_onehot_source_chunk_size::<TestZkOneHot>().unwrap();
        let chunks_per_poly = (1usize << NUM_VARS) / chunk_size;
        let polys = (0..NUM_POLYS)
            .map(|p| OneHotPoly::<F, u8>::new(chunk_size, vec![Some(p as u8); chunks_per_poly]))
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        let point: Vec<F> = (0..NUM_VARS)
            .map(|i| F::from_u128_reduced(i as u128 + 3))
            .collect();
        let low_vars = chunk_size.trailing_zeros() as usize;
        let low_weights = akita_params::lagrange_weights(&point[..low_vars]).unwrap();
        let evaluations = low_weights[..NUM_POLYS].to_vec();

        if offload {
            type Aux = akita_config::RecursiveCommitmentConfig<akita_zk::CompletionAux2>;
            run_standalone::<
                _,
                _,
                Q128Profile,
                TestZkOneHot,
                _,
                Aux,
                128,
                32,
                16,
                6,
                { Q128Profile::FIRST_MSG_SLICES },
            >(
                polys,
                point,
                evaluations,
                "standalone-zk",
                (pad_dim, pad_rank),
                |nz, na, required| {
                    let chunking = ChunkedWitnessCfg::default_non_chunked();
                    let z = test_catalog(&format!("completion-z-{nz}"), chunking, || {
                        plan_z_catalog::<akita_zk::CompletionZ31>(nz, chunking)
                    });
                    // Reserve Jolt's 2^21 domain even on this smaller fixture.
                    // The cheapest unconstrained root only covers 2^20.
                    let aux = completion_fixture::plan_offloaded_aux::<_, Aux>(
                        nz,
                        na,
                        chunking,
                        &z,
                        required.max(1 << 21),
                    );
                    Arc::new(RealAkitaCompletionHarness::new(nz, na, z, aux))
                },
            );
        } else {
            run_standalone::<
                _,
                _,
                Q128Profile,
                TestZkOneHot,
                _,
                _,
                128,
                32,
                16,
                6,
                { Q128Profile::FIRST_MSG_SLICES },
            >(
                polys,
                point,
                evaluations,
                "standalone-zk",
                (pad_dim, pad_rank),
                |nz, na, _| RealAkitaCompletionHarness::cached(nz, na),
            );
        }
    });
}

#[test]
fn q64_ext2_masked_prefix_and_residual_residual() {
    use akita_config::proof_optimized::fp64::{ExtensionField as E, Field as B};
    run_on_large_stack(|| {
        const NV: usize = 12;
        let poly: Vec<_> = (0..1usize << NV)
            .map(|i| B::from_u64((i & 1) as u64))
            .collect();
        let poly = akita_cpu_backend::DensePoly::from_field_evals(NV, &poly).unwrap();
        let point: Vec<_> = (0..NV)
            .map(|i| E::from_base_fn(|k| B::from_u64((i + k + 3) as u64)))
            .collect();
        let eval: E = akita_params::lagrange_weights(&point)
            .unwrap()
            .into_iter()
            .skip(1)
            .step_by(2)
            .fold(E::zero(), |sum, weight| sum + weight);
        assert_ne!(eval.base_coefficient(1), B::zero());
        run_standalone::<
            _,
            _,
            Q64Ext2Profile,
            TestZkDense64,
            _,
            CompletionFp64Aux2,
            64,
            64,
            32,
            { Q64Ext2Profile::CRT_NUM_PRIMES },
            { Q64Ext2Profile::FIRST_MSG_SLICES },
        >(
            vec![poly],
            point,
            vec![eval],
            "standalone-q64",
            (256, 5),
            |nz, na, _| q64_completion(nz, na),
        );
    });
}

type Q64Completion = RealAkitaCompletionHarness<CompletionFp64Aux2>;

fn q64_completion(nz: usize, na: usize) -> Arc<Q64Completion> {
    let chunking = ChunkedWitnessCfg::default_non_chunked();
    let z = test_catalog(&format!("q64-completion-z-{nz}"), chunking, || {
        plan_z_catalog::<CompletionFp64Z26>(nz, chunking)
    });
    let aux = test_catalog(&format!("q64-completion-aux-{nz}-{na}"), chunking, || {
        plan_aux_catalog(nz, na, chunking, &z)
    });
    Arc::new(RealAkitaCompletionHarness::new(nz, na, z, aux))
}

#[path = "pad_only_q64.rs"]
mod pad_only_q64;

// The Akita error that a Whiteout rejection carries, if any.
fn akita_error(err: &ZkError) -> Option<&AkitaError> {
    match err {
        ZkError::Whiteout(source) => source.downcast_ref::<AkitaError>(),
        _ => None,
    }
}

fn is_invalid_proof(err: &ZkError) -> bool {
    matches!(akita_error(err), Some(AkitaError::InvalidProof))
}

fn standalone_zk_config() -> AkitaZkConfig {
    AkitaZkConfig::new(2, 7, 256).unwrap()
}

fn plan_standalone_catalog<Cfg: CommitmentConfig>(
    num_vars: usize,
    num_polys: usize,
    chunking: ChunkedWitnessCfg,
) -> TrustedScheduleCatalog<Cfg> {
    let planned = find_zk_schedule(
        &ScheduleLookupKey::single(PolynomialGroupLayout::new(num_vars, num_polys)),
        Cfg::committed_source_contract().unwrap(),
        &[],
        &policy_of::<Cfg>(chunking),
        Cfg::ring_challenge_config,
        ZkOpeningSchedule::from_config(standalone_zk_config()),
    )
    .expect("plan ZK schedule");
    let schedule = planned.schedule;
    let profiles =
        CommittedGroupBatchProfile::from_profiles(vec![schedule.root.params.own_group().profile])
            .unwrap();
    TrustedScheduleCatalog::<Cfg>::try_from_rows([(profiles, schedule)], chunking)
        .expect("admit ZK catalog")
}

// Plan the catalog that `test_catalog` stores under `name`.
fn plan_test_catalog(name: &str, chunking: ChunkedWitnessCfg) -> Vec<u8> {
    fn encode<Cfg: CommitmentConfig>(catalog: TrustedScheduleCatalog<Cfg>) -> Vec<u8> {
        catalog
            .catalog()
            .to_artifact_bytes()
            .expect("encode test catalog")
    }
    let sizes = |name: &str, prefix: &str| -> Option<Vec<usize>> {
        let sizes = name.strip_prefix(prefix)?.split('-');
        Some(sizes.map(|size| size.parse().unwrap()).collect())
    };
    if let Some([nz]) = sizes(name, "completion-z-").as_deref() {
        return encode(plan_z_catalog::<akita_zk::CompletionZ31>(*nz, chunking));
    }
    if let Some([nz, na]) = sizes(name, "completion-aux-").as_deref() {
        let z = plan_z_catalog::<akita_zk::CompletionZ31>(*nz, chunking);
        return encode(plan_aux_catalog::<_, akita_zk::CompletionAux2>(
            *nz, *na, chunking, &z,
        ));
    }
    if let Some([nz]) = sizes(name, "q64-completion-z-").as_deref() {
        return encode(plan_z_catalog::<CompletionFp64Z26>(*nz, chunking));
    }
    if let Some([nz, na]) = sizes(name, "q64-completion-aux-").as_deref() {
        let z = plan_z_catalog::<CompletionFp64Z26>(*nz, chunking);
        return encode(plan_aux_catalog::<_, CompletionFp64Aux2>(
            *nz, *na, chunking, &z,
        ));
    }
    match name {
        "standalone-zk" => encode(plan_standalone_catalog::<TestZkOneHot>(16, 2, chunking)),
        "standalone-q64" => encode(plan_standalone_catalog::<TestZkDense64>(12, 1, chunking)),
        _ => panic!("no planner for test catalog {name}"),
    }
}

// Every checked-in catalog must match the current planner. Planning them
// takes minutes, so only Full tests runs this check. Regenerating into an
// empty folder shows which catalogs the tests load.
#[test]
#[ignore = "plans every test catalog; Full tests runs it"]
fn checked_in_test_catalogs_match_the_planner() {
    let chunking = ChunkedWitnessCfg::default_non_chunked();
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/akita_zk_e2e/catalogs");
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    files.sort();
    let stale: Vec<&String> = std::thread::scope(|scope| {
        let checks: Vec<_> = files
            .iter()
            .map(|file| {
                let dir = &dir;
                scope.spawn(move || {
                    let name = file.strip_suffix(".json").expect("catalog file name");
                    let start = std::time::Instant::now();
                    let planned = plan_test_catalog(name, chunking);
                    eprintln!("planned {name} in {:?}", start.elapsed());
                    (planned != std::fs::read(dir.join(file)).unwrap()).then_some(file)
                })
            })
            .collect();
        checks
            .into_iter()
            .filter_map(|check| check.join().unwrap())
            .collect()
    });
    assert!(
        stale.is_empty(),
        "{stale:?} differ from the planner; regenerate the test catalogs"
    );
}

fn run_standalone<
    F,
    E,
    P,
    Cfg,
    Poly,
    A,
    const D: usize,
    const D1: usize,
    const D2: usize,
    const N: usize,
    const NS: usize,
>(
    polys: Vec<Poly>,
    point: Vec<E>,
    evaluations: Vec<E>,
    catalog_name: &str,
    (pad_dim, pad_rank): (usize, usize),
    completion: impl FnOnce(usize, usize, usize) -> Arc<RealAkitaCompletionHarness<A>>,
) where
    P: AkitaZkProfile<Field = F, ExtField = E>,
    Cfg: CommitmentConfig<Field = F, ExtField = E>,
    A: CommitmentConfig<Field = F, ExtField = E>,
    F: jolt_field::Field
        + CanonicalEncoding
        + jolt_field::PseudoMersenne
        + jolt_field::Fold
        + spongefish::Encoding
        + jolt_field::Unreduced
        + jolt_field::WithCommitAccumulator
        + akita_serialization::AkitaSerialize
        + akita_serialization::AkitaDeserialize<Context = ()>
        + akita_serialization::Valid,
    F::Wide: From<F> + jolt_field::AdditiveGroup,
    E: akita_types::FpExtEncoding<F>
        + jolt_field::MulBaseUnreduced<F>
        + jolt_field::Unreduced
        + jolt_field::Fold
        + akita_serialization::AkitaSerialize
        + akita_serialization::Valid
        + spongefish::Encoding
        + akita_zk_common::MatrixWeight<F>
        + 'static,
    Poly: akita_cpu_backend::CpuSource<F, E>,
{
    let num_vars = point.len();
    let num_polys = polys.len();
    let domain = b"akita-zk-standalone-e2e";
    let chunking = ChunkedWitnessCfg::default_non_chunked();
    let source_contract = Cfg::committed_source_contract().unwrap();
    let zk_cfg = standalone_zk_config();
    let catalog = test_catalog(catalog_name, chunking, || {
        plan_standalone_catalog::<Cfg>(num_vars, num_polys, chunking)
    });
    let scheme = AkitaCommitmentScheme::<Cfg>::new(catalog.clone());
    let setup = scheme.setup_prover(num_vars, num_polys).unwrap();
    let backend = CpuBackend::<F, E>::new(setup.expanded.clone()).unwrap();

    let source = backend.import_source(polys).unwrap();
    let commit_out = backend
        .commit(
            &catalog,
            &source,
            GroupContext::scheduler_without_precommitted_groups(),
        )
        .unwrap();
    let committed_group = commit_out.committed_group;
    let commitment_handle = commit_out.private_handle;

    let opening_data = akita_prover::SelectedProverOpeningData::from_committed_claims::<Cfg>(
        OpeningClaims::from_groups(vec![PolynomialGroupClaims::new(
            point.clone(),
            evaluations.clone(),
            committed_group.clone(),
        )
        .unwrap()])
        .unwrap(),
        vec![commitment_handle],
        &catalog,
    )
    .unwrap();
    let selection = opening_data.selection();
    let resolved = catalog.resolve_selection(selection).unwrap();
    if P::EXT_DEGREE == 2 {
        let mut malformed = resolved.schedule().clone();
        let cut = malformed.zk.unwrap().cut_level() as usize;
        malformed.recursive_folds[cut].params.source_encoding =
            akita_params::CommittedSourceEncoding::TensorSubfieldProjection {
                extension_degree: 2,
            };
        assert!(AdmittedZkSchedule::new(&malformed, source_contract, Cfg::EXT_DEGREE).is_err());
    }
    let prefix_ids = akita_config::required_setup_prefix_slot_ids_for_schedule(
        resolved.schedule(),
        opening_data.opening_layout(),
    )
    .unwrap();
    let prefixes = backend
        .import_setup_prefixes(&setup.prefix_slots, &prefix_ids)
        .unwrap();
    let verifier = scheme
        .verifier(scheme.setup_verifier(&setup).unwrap())
        .unwrap();

    // Build real ResidualCommitmentSetup using TwoLevelBinaryCompression for cm(u_res)!
    let admitted =
        AdmittedZkSchedule::new(resolved.schedule(), source_contract, Cfg::EXT_DEGREE).unwrap();
    let geometry = ResidualGeometry::new(admitted).unwrap();
    let cut_level_idx = zk_cfg.cut_level() as usize;
    let w_k_len = resolved.schedule().recursive_folds[cut_level_idx - 1].output_witness_len;
    let count_compression = TwoLevelBinaryCompression::<F, D1, D2, N>::from_expanded(
        Arc::clone(&setup.expanded),
        geometry.commitment_len().unwrap(),
    )
    .unwrap();

    // 1. Count masked prefix pads & operand_pads using the REAL 2-level binary compressor!
    let mut count_view = CommittedPadsView::counting();
    let _ = count_view.take(num_polys).unwrap();
    let placeholder_openings: MaskedOpeningClaims<E> = (0..num_polys)
        .map(|idx| AffineRow::masked(E::zero(), PadIndex(idx)))
        .collect();
    let statement_at = |point: &[E]| {
        GroupBatchStatement::new(
            selection,
            OpeningClaims::from_groups(vec![PolynomialGroupClaims::new(
                point.to_vec(),
                vec![E::zero(); num_polys],
                &committed_group,
            )
            .unwrap()])
            .unwrap(),
        )
        .unwrap()
    };
    let make_statement = || statement_at(&point);
    let count_layout = verifier
        .count_masked_prefix(
            &mut count_view,
            make_statement(),
            placeholder_openings,
            &count_compression,
            BasisMode::Lagrange,
        )
        .expect("count_masked_prefix");
    let mut shape = OperandShapeDomain::new(count_view.used());
    count_layout.shape(&mut shape).expect("shape");
    let pad_layout = shape.layout().expect("pad layout");

    // 2. Build Whiteout setups + real Akita completion harness.
    let pad_params =
        PadCommitmentParams::new(P::MODULUS_PROFILE, pad_dim, pad_rank, &pad_layout).unwrap();
    let first_msg_len = SigmaWitnessLayout::required_v_len(Some(&geometry), &pad_params).unwrap();
    let required =
        required_zk_shared_matrix_elements(Some(&geometry), &pad_params, first_msg_len).unwrap();
    let expanded = if setup.expanded.shared_matrix().num_field_elements() >= required {
        Arc::clone(&setup.expanded)
    } else {
        Arc::new(
            AkitaExpandedSetup::derive_stream(
                setup.expanded.descriptor().setup_seed.clone(),
                required,
            )
            .unwrap(),
        )
    };
    let residual_setup_p =
        ResidualCommitmentSetup::new(geometry.clone(), Arc::clone(&expanded), w_k_len).unwrap();
    let residual_setup_v =
        ResidualCommitmentSetup::new(geometry.clone(), Arc::clone(&expanded), w_k_len).unwrap();
    let pad_setup_p = PadCommitmentSetup::from_expanded(
        Arc::clone(&expanded),
        pad_params,
        pad_layout.operand_pads.clone(),
    )
    .unwrap();
    let pad_setup_v = PadCommitmentSetup::from_expanded(
        Arc::clone(&expanded),
        pad_params,
        pad_layout.operand_pads.clone(),
    )
    .unwrap();
    // The layout fixes the response bound. A setup without a completion
    // PCS sizes the completion groups.
    let sizing = ProfileSetup::<F, E, (), D, D1, D2, N, NS>::new(
        PadCommitmentSetup::from_expanded(
            Arc::clone(&expanded),
            pad_params,
            pad_layout.operand_pads.clone(),
        )
        .unwrap(),
        &pad_layout,
        Some(ResidualCommitmentSetup::new(geometry, Arc::clone(&expanded), w_k_len).unwrap()),
        (),
    )
    .unwrap();
    let wit_layout = sizing.layout();
    assert_eq!(wit_layout.first_msg_len, first_msg_len);
    let residual_dim = zk_cfg.residual_ring_dimension();
    assert_eq!(
        wit_layout.ring_layout().0,
        [
            (0..wit_layout.pad_offset, residual_dim),
            (wit_layout.pad_offset..wit_layout.n_z, pad_dim),
        ]
    );
    if pad_dim > residual_dim {
        // The prefix has an odd number of residual rings. Keep this
        // fixture sensitive to a carry into the next pad column.
        assert_eq!(wit_layout.pad_offset % pad_dim, residual_dim);
    }

    let nu_z = sizing.sigma_params().projection_plan().nu_z() as usize;
    let nu_aux = wit_layout.nu_aux;
    let comp_harness = completion(nu_z, nu_aux, required);
    println!("Tail setup={required}, nu_z={nu_z}, nu_aux={nu_aux}");

    let zk_setup_p = ProfileSetup::<F, E, _, D, D1, D2, N, NS>::new(
        pad_setup_p,
        &pad_layout,
        Some(residual_setup_p),
        comp_harness.prover_pcs(),
    )
    .unwrap();
    let zk_setup_v = ProfileSetup::<F, E, _, D, D1, D2, N, NS>::new(
        pad_setup_v,
        &pad_layout,
        Some(residual_setup_v),
        comp_harness.verifier_pcs(),
    )
    .unwrap();

    // Exercise the prover's own preparation with a cold multi-block residual.
    assert!(zk_setup_p.residual_setup().unwrap().live_blocks() > 1);
    let mut rng = ChaCha20Rng::from_seed([0x64u8; 32]);
    let zk_proof = prove_standalone_zk_opening::<Cfg, _, _, _, _, _, _, _, _>(
        domain,
        setup.expanded.descriptor(),
        &catalog,
        &verifier,
        &backend,
        &prefixes,
        opening_data,
        make_statement(),
        &evaluations,
        &zk_setup_p,
        BasisMode::Lagrange,
        &mut rng,
    )
    .expect("prove_standalone_zk_opening must succeed!");

    let verify = |proof: &_| {
        verify_standalone_zk_opening::<Cfg, _, _, _, _, _, _>(
            domain,
            &verifier,
            make_statement(),
            &zk_setup_v,
            proof,
            BasisMode::Lagrange,
        )
    };
    verify(&zk_proof).expect("verify standalone opening");

    let reject = |mutate: fn(&mut _)| {
        let mut bad = zk_proof.clone();
        mutate(&mut bad);
        verify(&bad).expect_err("accepted a malformed standalone proof")
    };
    assert!(matches!(
        reject(|p| p.pad_commitment.payload.push(F::zero())),
        ZkError::InvalidLayout { .. }
    ));
    assert!(matches!(
        reject(|p| p.masked_evals.clear()),
        ZkError::InvalidLayout { .. }
    ));
    reject(|p| p.masked_auxiliary.push(E::zero()));
    assert!(matches!(
        reject(|p| p.masked_prefix_narg.push(0)),
        ZkError::TranscriptRejected
    ));
    reject(|p| {
        p.akita_zk_proof
            .completion
            .opening_proof
            .proof_bytes
            .clear()
    });
    reject(|p| p.masked_evals[0] += E::from_base_fn(|_| F::one()));

    // These cases each cost a full verification, so run them once per field,
    // on the direct-completion fixtures with 256-dimensional pads.
    if pad_dim == 256 && !A::recursive_setup_planning() {
        let mut other_point = point.clone();
        other_point[0] += E::from_base_fn(|_| F::one());
        let mut rows = committed_group.rows().coeffs().to_vec();
        rows[0] += F::one();
        let other_group = CommittedGroup::new(
            *committed_group.profile(),
            Commitment::new(RingVec::from_coeffs(rows)),
        )
        .unwrap();
        let verify_with = |domain: &[u8], statement, setup: &_| {
            verify_standalone_zk_opening::<Cfg, _, _, _, _, _, _>(
                domain,
                &verifier,
                statement,
                setup,
                &zk_proof,
                BasisMode::Lagrange,
            )
            .expect_err("accepted a proof for another statement")
        };
        let other_commitment = GroupBatchStatement::new(
            selection,
            OpeningClaims::from_groups(vec![PolynomialGroupClaims::new(
                point.clone(),
                vec![E::zero(); num_polys],
                &other_group,
            )
            .unwrap()])
            .unwrap(),
        )
        .unwrap();
        for statement in [statement_at(&other_point), other_commitment] {
            let err = verify_with(domain, statement, &zk_setup_v);
            assert!(is_invalid_proof(&err), "{err:?}");
        }
        assert!(is_invalid_proof(&verify_with(
            b"another-domain",
            make_statement(),
            &zk_setup_v
        )));
        // Move one pad from the base range into the auxiliary range. The pad
        // count and operand pads, and so the pad commitment, stay the same.
        let mut shifted = pad_layout.clone();
        shifted.auxiliary = shifted.auxiliary.start - 1..shifted.auxiliary.end;
        let shifted_setup = ProfileSetup::<F, E, _, D, D1, D2, N, NS>::new_verifier_only(
            setup.expanded.descriptor().setup_seed.clone(),
            pad_params,
            &shifted,
            Some((
                zk_setup_v.residual_setup().unwrap().geometry().clone(),
                w_k_len,
            )),
            comp_harness.verifier_pcs(),
        )
        .unwrap();
        assert!(matches!(
            akita_error(&verify_with(domain, make_statement(), &shifted_setup)),
            Some(AkitaError::InvalidSetup(reason)) if reason.contains("base pad range")
        ));

        assert!(is_invalid_proof(&reject(|p| {
            p.masked_prefix_narg.pop();
        })));
        assert!(is_invalid_proof(&reject(|p| {
            let n = &mut p.akita_zk_proof.completion.alpha_eval_nonce;
            *n = Some(n.map_or(0, |n| n ^ 1));
        })));
        assert!(is_invalid_proof(&reject(|p| {
            let n = &mut p.akita_zk_proof.completion.lambda_nonce;
            *n = Some(n.map_or(0, |n| n ^ 1));
        })));
        assert!(is_invalid_proof(&reject(|p| {
            let n = &mut p.akita_zk_proof.completion.eta_tau_pad_nonce;
            *n = Some(n.map_or(0, |n| n ^ 1));
        })));
        assert!(is_invalid_proof(&reject(|p| {
            let n = &mut p.akita_zk_proof.completion.tau_aux_nonce;
            *n = Some(n.map_or(0, |n| n ^ 1));
        })));
        assert!(is_invalid_proof(&reject(|p| {
            let n = &mut p.akita_zk_proof.completion.gamma_zeta_nonce;
            *n = Some(n.map_or(0, |n| n ^ 1));
        })));
        // These relations have product rows, so dropping the product
        // sumcheck removes a required part. The Q64 pad-only test covers a
        // stray product sumcheck.
        assert!(zk_proof
            .akita_zk_proof
            .completion
            .product_sumcheck
            .is_some());
        assert!(is_invalid_proof(&reject(|p| {
            p.akita_zk_proof.completion.product_sumcheck = None;
        })));
        assert!(is_invalid_proof(&reject(|p| p
            .akita_zk_proof
            .completion
            .root_commitment
            .cm_z_bytes[0] ^= 1)));
        assert!(is_invalid_proof(&reject(|p| p
            .akita_zk_proof
            .completion
            .root_commitment
            .cm_aux_bytes[0] ^= 1)));
    }

    if A::recursive_setup_planning() {
        use akita_zk::CompletionPcsVerifier;
        use akita_zk_common::TailMatrixMode;
        assert!(
            matches!(zk_setup_v.completion_pcs().tail_matrix_mode(), TailMatrixMode::Offload { prefix_len, .. } if prefix_len >= 1 << 21)
        );
        let direct_pcs = comp_harness.direct_verifier_pcs();
        let direct = ProfileSetup::<F, E, _, D, D1, D2, N, NS>::new_verifier_only(
            setup.expanded.descriptor().setup_seed.clone(),
            pad_params,
            &pad_layout,
            Some((
                zk_setup_v.residual_setup().unwrap().geometry().clone(),
                w_k_len,
            )),
            direct_pcs,
        )
        .unwrap();
        assert!(
            verify_standalone_zk_opening::<Cfg, _, _, _, _, _, _>(
                domain,
                &verifier,
                make_statement(),
                &direct,
                &zk_proof,
                BasisMode::Lagrange,
            )
            .is_err(),
            "direct replay accepted offloaded proof"
        );
        for index in [0, 16] {
            let mut bad = zk_proof.clone();
            bad.akita_zk_proof.completion.opening_proof.proof_bytes[index] ^= 1;
            assert!(
                verify(&bad).is_err(),
                "accepted altered tail answer at byte {index}"
            );
        }
    }
    let honest_commitment = &zk_proof.akita_zk_proof.completion.root_commitment;
    assert!(honest_commitment.to_groups::<F>().is_ok());
    for trailing_aux in [false, true] {
        let mut commitment = honest_commitment.clone();
        if trailing_aux {
            commitment.cm_aux_bytes.push(0);
        } else {
            commitment.cm_z_bytes.push(0);
        }
        assert!(matches!(
            commitment.to_groups::<F>(),
            Err(AkitaError::InvalidProof)
        ));
    }
}
