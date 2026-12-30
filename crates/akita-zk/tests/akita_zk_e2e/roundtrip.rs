use super::*;
use akita_zk::Q128Profile;

#[test]
fn akita_zk_backend_e2e_d256_and_d512_real_akita_completion() {
    run_on_large_stack(|| {
        for (ring_dim, rank_p) in [(256usize, 3usize), (512, 2)] {
            let mut layout = PadLayout::new(6, 2).unwrap();
            layout.operand_pads = vec![PadIndex(0), PadIndex(2)];

            let pad_only = PadOnlySetup::new(0x51, ring_dim, rank_p, &layout);
            let sizing = pad_only.with_pcs(());
            let (sigma_params, wit_layout) = (sizing.sigma_params(), sizing.layout());
            let nu_z = sigma_params.projection_plan().nu_z() as usize;
            let nu_aux = wit_layout.nu_aux;

            let harness = RealAkitaCompletionHarness::cached(nu_z, nu_aux);
            let prover_setup = pad_only.with_pcs(harness.prover_pcs());
            let verifier_setup = pad_only.with_pcs(harness.verifier_pcs());

            let mut rng = ChaCha20Rng::from_seed([0x53u8; 32]);
            let domain = b"akita-zk-backend-e2e-test";
            let mut p_tr = new_prover_channel(domain);

            // 1. AkitaZkBackend::commit_pads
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

            // 2. AkitaZkBackend::prove
            let proof = AkitaZkBackend::<Q128Profile, _>::prove(
                &prover_setup,
                &relation,
                pads,
                &None,
                &None,
                &mut p_tr,
                &mut rng,
            )
            .expect("prove pad-only residual");

            // 3. AkitaZkBackend::receive_pad_commitment + AkitaZkBackend::verify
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
                &None,
                &proof,
                &mut v_tr,
            )
            .expect("verify pad-only residual with real Akita completion");
        }
    });
}

#[path = "standalone.rs"]
mod standalone;
