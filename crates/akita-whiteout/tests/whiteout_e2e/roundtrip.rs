use super::*;

#[test]
fn whiteout_backend_e2e_d256_and_d512_real_akita_completion() {
    run_on_large_stack(|| {
        for (ring_dim, rank_p) in [(256usize, 3usize), (512, 2)] {
            let mut layout = PadLayout::new(6, 2).unwrap();
            layout.operand_pads = vec![PadIndex(0), PadIndex(2)];

            let params = PadCommitmentParams::new(ring_dim, rank_p, &layout).unwrap();
            let v_len = SigmaWitnessLayout::required_v_len(None, &params).unwrap();
            let required = required_zk_shared_matrix_elements(None, &params, v_len).unwrap();
            let expanded = Arc::new(
                AkitaExpandedSetup::<F>::derive_stream([0x51; 32].into(), required).unwrap(),
            );
            let pad_setup_p = PadCommitmentSetup::from_expanded(
                Arc::clone(&expanded),
                params,
                layout.operand_pads.clone(),
            )
            .unwrap();
            let first_msg =
                FirstMessageCommitSetup::from_expanded(Arc::clone(&expanded), v_len).unwrap();
            let wit_layout = SigmaWitnessLayout::compute(None, &pad_setup_p, &first_msg).unwrap();
            let s_priv_l2_sq = (wit_layout.n_priv as u128) * 64;
            let sigma_params =
                SigmaParams::from_bounds(wit_layout.n_priv, s_priv_l2_sq, 0, 0, 16.0).unwrap();
            let nu_z = sigma_params.projection_plan.nu_z() as usize;
            let nu_aux = wit_layout.nu_aux;

            let harness = RealAkitaCompletionHarness::cached(nu_z, nu_aux);
            let prover_setup = WhiteoutSetup::new(
                pad_setup_p,
                None,
                sigma_params.clone(),
                harness.prover_pcs(),
            )
            .unwrap();

            let pad_setup_v = PadCommitmentSetup::from_expanded(
                Arc::clone(&expanded),
                params,
                layout.operand_pads.clone(),
            )
            .unwrap();
            let verifier_setup = WhiteoutSetup::new(
                pad_setup_v,
                None,
                sigma_params.clone(),
                harness.verifier_pcs(),
            )
            .unwrap();

            let mut rng = ChaCha20Rng::from_seed([0x53u8; 32]);
            let domain = b"whiteout-backend-e2e-test";
            let mut p_tr = new_prover_channel(domain);

            // 1. ZkBackendProver::commit_pads
            let (mut pads, pad_cm) =
                WhiteoutBackend::commit_pads(&prover_setup, &layout, &mut p_tr, &mut rng)
                    .expect("commit_pads");
            let relation = build_pad_only_relation(&layout, pads.pads(), 42);
            // Consume all scheduled pads (mimicking masked transcript).
            let (_slots, _masked_dummy) = pads.mask(&vec![F::zero(); layout.num_pads]).unwrap();

            // 2. ZkBackendProver::prove
            let proof = WhiteoutBackend::prove(
                &prover_setup,
                &relation,
                pads,
                &WhiteoutResidualCommitment::pad_only(),
                &WhiteoutResidualWitness::pad_only(),
                &mut p_tr,
                &mut rng,
            )
            .expect("WhiteoutBackend::prove must succeed");

            // 3. ZkBackend::receive_pad_commitment + ZkBackend::verify
            let mut v_tr = new_verifier_channel(domain, p_tr.narg_string());
            let mut v_pads = WhiteoutBackend::receive_pad_commitment(
                &verifier_setup,
                &layout,
                pad_cm,
                &mut v_tr,
            )
            .expect("receive_pad_commitment");
            let _ = v_pads.take(layout.num_pads).unwrap();
            let empty_tape = jolt_zk::masking::MaskedMessages::<F>::default();
            let reader = MaskedReader::new(&empty_tape);
            let session = MaskedSession {
                pads: v_pads,
                tape: reader,
            };
            WhiteoutBackend::verify(
                &verifier_setup,
                &relation,
                session,
                &WhiteoutResidualCommitment::pad_only(),
                &proof,
                &mut v_tr,
            )
            .expect("WhiteoutBackend::verify with real Akita completion must pass!");
        }
    });
}

#[test]
fn standalone_akita_zk_opening_e2e_with_cold_multiblock_anchor() {
    run_on_large_stack(|| {
        const NUM_VARS: usize = 16;
        const NUM_POLYS: usize = 2;
        const DOMAIN: &[u8] = b"akita-whiteout-standalone-e2e";

        let chunking = ChunkedWitnessCfg::default_non_chunked();
        let key = ScheduleLookupKey::single(PolynomialGroupLayout::new(NUM_VARS, NUM_POLYS));
        let source_contract = TestZkOneHot::committed_source_contract().unwrap();
        let zk_cfg = WhiteoutConfig::new(2, 7, 80, 256).unwrap();
        let catalog = test_catalog("standalone-zk", chunking, || {
            let policy = policy_of::<TestZkOneHot>(chunking);
            let zk_schedule = ZkOpeningSchedule::from_config(zk_cfg);
            let planned = find_zk_schedule(
                &key,
                source_contract,
                &[],
                &policy,
                TestZkOneHot::ring_challenge_config,
                zk_schedule,
            )
            .expect("plan ZK schedule");
            let schedule = planned.schedule;
            let profiles = CommittedGroupBatchProfile::from_profiles(vec![
                schedule.root.params.own_group().profile,
            ])
            .unwrap();
            TrustedScheduleCatalog::<TestZkOneHot>::try_from_rows([(profiles, schedule)], chunking)
                .expect("admit ZK catalog")
        });
        let scheme = AkitaCommitmentScheme::<TestZkOneHot>::new(catalog.clone());
        let setup = scheme.setup_prover(NUM_VARS, NUM_POLYS).unwrap();
        let backend = CpuBackend::<F, F>::new(setup.expanded.clone()).unwrap();

        let chunk_size = akita_config::unit_onehot_source_chunk_size::<TestZkOneHot>().unwrap();
        let chunks_per_poly = (1usize << NUM_VARS) / chunk_size;
        let polys = (0..NUM_POLYS)
            .map(|p| OneHotPoly::<F, u8>::new(chunk_size, vec![Some(p as u8); chunks_per_poly]))
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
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

        let point: Vec<F> = (0..NUM_VARS)
            .map(|i| F::from_u128_reduced(i as u128 + 3))
            .collect();
        let low_vars = chunk_size.trailing_zeros() as usize;
        let low_weights = akita_params::lagrange_weights(&point[..low_vars]).unwrap();
        let evaluations = low_weights[..NUM_POLYS].to_vec();

        let opening_data =
            akita_prover::SelectedProverOpeningData::from_committed_claims::<TestZkOneHot>(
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

        // Build real ResidualAnchorSetup using TwoLevelBinaryCompression for cm(u_a)!
        let admitted = AdmittedZkSchedule::new(
            resolved.schedule(),
            source_contract,
            TestZkOneHot::EXT_DEGREE,
        )
        .unwrap();
        let geometry =
            ResidualGeometry::new(admitted, <F as CanonicalEncoding>::MODULUS_BITS).unwrap();
        let cut_level_idx = zk_cfg.cut_level() as usize;
        let w_k_len = resolved.schedule().recursive_folds[cut_level_idx - 1].output_witness_len;
        let count_compression = TwoLevelBinaryCompression::from_expanded(
            Arc::clone(&setup.expanded),
            geometry.commitment_len().unwrap(),
        )
        .unwrap();

        // 1. Count masked prefix pads & operand_pads using the REAL 2-level binary compressor!
        let mut count_view = CommittedPadsView::counting();
        let _ = count_view.take(NUM_POLYS).unwrap();
        let placeholder_openings: MaskedOpeningClaims<F> = (0..NUM_POLYS)
            .map(|idx| AffineRow::masked(F::zero(), PadIndex(idx)))
            .collect();
        let make_statement = || {
            GroupBatchStatement::new(
                selection,
                OpeningClaims::from_groups(vec![PolynomialGroupClaims::new(
                    point.clone(),
                    vec![F::zero(); NUM_POLYS],
                    &committed_group,
                )
                .unwrap()])
                .unwrap(),
            )
            .unwrap()
        };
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
        let pad_params = PadCommitmentParams::new(256, 3, &pad_layout).unwrap();
        let v_len = SigmaWitnessLayout::required_v_len(Some(&geometry), &pad_params).unwrap();
        let required =
            required_zk_shared_matrix_elements(Some(&geometry), &pad_params, v_len).unwrap();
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
        let anchor_setup_p =
            ResidualAnchorSetup::new(geometry.clone(), Arc::clone(&expanded), w_k_len).unwrap();
        let anchor_setup_v =
            ResidualAnchorSetup::new(geometry, Arc::clone(&expanded), w_k_len).unwrap();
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
        let first_msg = FirstMessageCommitSetup::from_expanded(expanded, v_len).unwrap();
        let wit_layout =
            SigmaWitnessLayout::compute(Some(&anchor_setup_p), &pad_setup_p, &first_msg).unwrap();
        // Exact honest s_priv_l2_sq upper bound: w_k digits in [-2^(b-1), 2^(b-1)), t_hat/r_a/s_p in [-8, 7].
        let w_half = 1u128 << (anchor_setup_p.geometry().witness_log_basis - 1);
        let t_half = 1u128 << (anchor_setup_p.outer_log_basis() - 1);
        let s_priv_l2_sq = (anchor_setup_p.w_k_len() as u128) * (w_half * w_half)
            + (anchor_setup_p.t_hat_a_len() as u128) * (t_half * t_half)
            + ((anchor_setup_p.r_a_len() + wit_layout.pad_len) as u128) * 64;
        let sigma_params =
            SigmaParams::from_bounds(wit_layout.n_priv, s_priv_l2_sq, wit_layout.n_pub, 0, 16.0)
                .unwrap();

        let nu_z = sigma_params.projection_plan.nu_z() as usize;
        let nu_aux = wit_layout.nu_aux;
        let comp_harness = RealAkitaCompletionHarness::cached(nu_z, nu_aux);

        let wo_setup_p = WhiteoutSetup::new(
            pad_setup_p,
            Some(anchor_setup_p),
            sigma_params.clone(),
            comp_harness.prover_pcs(),
        )
        .unwrap();
        let wo_setup_v = WhiteoutSetup::new(
            pad_setup_v,
            Some(anchor_setup_v),
            sigma_params,
            comp_harness.verifier_pcs(),
        )
        .unwrap();

        // Exercise the prover's own preparation with a cold multi-block anchor.
        assert!(wo_setup_p.anchor_setup().unwrap().live_blocks() > 1);
        let mut rng = ChaCha20Rng::from_seed([0x64u8; 32]);
        let (zk_proof, timings) = prove_standalone_zk_opening::<TestZkOneHot, _, _, _>(
            DOMAIN,
            setup.expanded.descriptor(),
            &catalog,
            &verifier,
            &backend,
            &prefixes,
            opening_data,
            make_statement(),
            &evaluations,
            &pad_layout,
            &wo_setup_p,
            BasisMode::Lagrange,
            &mut rng,
        )
        .expect("prove_standalone_zk_opening must succeed!");
        assert!(timings.whiteout.sigma_attempts >= 1);

        // 4. Verify standalone ZK opening end-to-end!
        verify_standalone_zk_opening::<TestZkOneHot, _>(
            DOMAIN,
            &verifier,
            make_statement(),
            NUM_POLYS,
            &pad_layout,
            &wo_setup_v,
            &zk_proof,
            BasisMode::Lagrange,
        )
        .expect("verify_standalone_zk_opening must pass!");

        let honest_commitment = &zk_proof.whiteout_proof.completion.root_commitment;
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

        // Tamper masked evaluation claim -> must reject!
        let mut bad_proof = zk_proof.clone();
        bad_proof.masked_evals[0] += F::one();
        assert!(
            verify_standalone_zk_opening::<TestZkOneHot, _>(
                DOMAIN,
                &verifier,
                make_statement(),
                NUM_POLYS,
                &pad_layout,
                &wo_setup_v,
                &bad_proof,
                BasisMode::Lagrange,
            )
            .is_err(),
            "tampered masked_evals must reject"
        );
    });
}
