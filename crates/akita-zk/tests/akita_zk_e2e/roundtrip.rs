use super::*;
use akita_zk::Q128Profile;

#[test]
fn akita_zk_backend_e2e_d256_and_d512_real_akita_completion() {
    run_on_large_stack(|| {
        for (ring_dim, rank_p) in [(256usize, 3usize), (512, 2)] {
            let mut layout = PadLayout::new(6, 2).unwrap();
            layout.operand_pads = vec![PadIndex(0), PadIndex(2)];

            let params = PadCommitmentParams::new(
                akita_params::SisModulusProfileId::Q128Offset6A23801F,
                ring_dim,
                rank_p,
                &layout,
            )
            .unwrap();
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
                FirstMessageCommitSetup::<_, 128, 32, 16, 6, FIRST_MSG_SLICES>::from_expanded(
                    Arc::clone(&expanded),
                    v_len,
                )
                .unwrap();
            let wit_layout = SigmaWitnessLayout::compute(None, &pad_setup_p, &first_msg).unwrap();
            let s_priv_l2_sq = (wit_layout.n_priv as u128) * 64;
            let sigma_params = SigmaParams::from_bounds::<Q128Profile>(
                wit_layout.n_priv,
                s_priv_l2_sq,
                0,
                0,
                16.0,
            )
            .unwrap();
            let nu_z = sigma_params.projection_plan.nu_z() as usize;
            let nu_aux = wit_layout.nu_aux;

            let harness = RealAkitaCompletionHarness::cached(nu_z, nu_aux);
            let prover_setup = AkitaZkSetup::<Q128Profile, _>::new(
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
            let verifier_setup = AkitaZkSetup::<Q128Profile, _>::new(
                pad_setup_v,
                None,
                sigma_params.clone(),
                harness.verifier_pcs(),
            )
            .unwrap();

            let mut rng = ChaCha20Rng::from_seed([0x53u8; 32]);
            let domain = b"akita-zk-backend-e2e-test";
            let mut p_tr = new_prover_channel(domain);

            // 1. ZkBackendProver::commit_pads
            let (mut pads, pad_cm) = AkitaZkBackend::<Q128Profile, _>::commit_pads(
                &prover_setup,
                &layout,
                &mut p_tr,
                &mut rng,
            )
            .expect("commit_pads");
            let relation = build_pad_only_relation(&layout, pads.pads(), 42);
            // Consume all scheduled pads (mimicking masked transcript).
            let (_slots, _masked_dummy) = pads.mask(&vec![F::zero(); layout.num_pads]).unwrap();

            // 2. ZkBackendProver::prove
            let proof = AkitaZkBackend::<Q128Profile, _>::prove(
                &prover_setup,
                &relation,
                pads,
                &AkitaZkResidualCommitment::pad_only(),
                &AkitaZkResidualWitness::pad_only(),
                &mut p_tr,
                &mut rng,
            )
            .expect("prove pad-only residual");

            // 3. ZkBackend::receive_pad_commitment + ZkBackend::verify
            let mut v_tr = new_verifier_channel(domain, p_tr.narg_string());
            let mut v_pads = AkitaZkBackend::<Q128Profile, _>::receive_pad_commitment(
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
            AkitaZkBackend::<Q128Profile, _>::verify(
                &verifier_setup,
                &relation,
                session,
                &AkitaZkResidualCommitment::pad_only(),
                &proof,
                &mut v_tr,
            )
            .expect("verify pad-only residual with real Akita completion");
        }
    });
}

#[path = "standalone.rs"]
mod standalone;
