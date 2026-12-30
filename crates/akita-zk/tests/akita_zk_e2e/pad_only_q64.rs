use super::*;

#[test]
fn q64_ext2_real_pcs_pad_only_rejects_tampering() {
    use akita_config::proof_optimized::fp64::{ExtensionField as E, Field as B};
    run_on_large_stack(|| {
        let layout = PadLayout::new(1, 0).unwrap();
        let params =
            PadCommitmentParams::new(Q64Ext2Profile::MODULUS_PROFILE, 256, 6, &layout).unwrap();
        let first_msg_len = SigmaWitnessLayout::required_v_len(None, &params).unwrap();
        let required = required_zk_shared_matrix_elements(None, &params, first_msg_len).unwrap();
        let seed = [0xc3; 32];
        let expanded =
            Arc::new(AkitaExpandedSetup::<B>::derive_stream(seed.into(), required).unwrap());
        let pad = || {
            PadCommitmentSetup::<B, E, 64, 32, 4>::from_expanded(expanded.clone(), params, vec![])
                .unwrap()
        };
        // The layout fixes the response bound, so a setup without a
        // completion PCS sizes the completion groups.
        let sizing = AkitaZkSetup::<Q64Ext2Profile, ()>::new(pad(), &layout, None, ()).unwrap();
        let (shape, sigma) = (sizing.layout(), sizing.sigma_params());
        assert_eq!(shape.n_aux, 302_976);
        assert_eq!(shape.nu_aux, 19);
        let plan = sigma.projection_plan();
        let pcs = q64_completion(plan.nu_z() as usize, shape.nu_aux);
        let prover =
            AkitaZkSetup::<Q64Ext2Profile, _>::new(pad(), &layout, None, pcs.prover_pcs()).unwrap();
        let domain = b"q64-ext2-real-pad-only";
        let mut tr = new_prover_channel(domain);
        let mut rng = ChaCha20Rng::from_seed([13; 32]);
        let (mut pads, cm) = commit_pads(prover.pad_setup(), &layout, &mut tr, &mut rng).unwrap();
        let mut relation = ResidualRelation::new(layout.clone(), 0);
        relation
            .affine
            .push(AffineRow::masked(pads.pads()[0], PadIndex(0)));
        pads.mask(&[E::zero()]).unwrap();
        let proof = prove(&prover, &relation, pads, None, None, &mut tr, &mut rng).unwrap();
        assert_eq!(
            proof.sigma.cm_t_fm.len() * <B as jolt_field::CanonicalBytes>::NUM_BYTES,
            256
        );
        assert_eq!(
            proof.completion.fused_sumcheck.round_polys.len(),
            shape.nu_aux
        );
        let verify = |seed: [u8; 32], proof: &_| {
            let setup = AkitaZkSetup::<Q64Ext2Profile, _>::new_verifier_only(
                seed.into(),
                params,
                &layout,
                None,
                pcs.verifier_pcs(),
            )
            .unwrap();
            let mut vt = new_verifier_channel(domain, tr.narg_string());
            let mut view =
                receive_pad_commitment(setup.pad_setup(), &layout, cm.clone(), &mut vt).unwrap();
            view.take(1).unwrap();
            let tape = jolt_zk::masking::MaskedMessages::<E>::default();
            AkitaZkVerifierBackend::<Q64Ext2Profile, _>::verify(
                &setup,
                &relation,
                MaskedSession {
                    pads: view,
                    tape: MaskedReader::new(&tape),
                },
                &None,
                proof,
                &mut vt,
            )
        };
        verify(seed, &proof).unwrap();
        assert!(verify([0xe4; 32], &proof).is_err());
        let mut changed = proof.clone();
        changed.sigma.lift[31] ^= 0x10;
        assert!(verify(seed, &changed).is_err());
        let mut changed = proof.clone();
        changed.sigma.attempt_nonce[31] ^= 1;
        assert!(verify(seed, &changed).is_err());
        // The relation has no product rows, so a product sumcheck is stray.
        assert!(proof.completion.product_sumcheck.is_none());
        let mut stray = proof.clone();
        stray.completion.product_sumcheck = Some((
            E::zero(),
            akita_zk_common::ProductSumcheckProof {
                round_polys: Vec::new(),
                round_nonces: Vec::new(),
                v_u: E::zero(),
                v_w: E::zero(),
            },
        ));
        assert!(matches!(verify(seed, &stray), Err(err) if is_invalid_proof(&err)));
        let mut changed = proof.clone();
        let mut response =
            ProjectionResponse::decode_packed(&plan, &proof.completion.packed_projection).unwrap();
        response.y[0] += 1;
        changed.completion.packed_projection = response.encode_packed(&plan).unwrap();
        assert!(verify(seed, &changed).is_err());
        let mut outside = proof.clone();
        let start = plan.num_outputs() * plan.elem_bits() as usize;
        for bit in start..plan.packed_response_bits() {
            outside.completion.packed_projection[bit / 8] |= 1 << (bit % 8);
        }
        assert!(
            ProjectionResponse::decode_packed(&plan, &outside.completion.packed_projection)
                .is_err()
        );
        assert!(verify(seed, &outside).is_err());
    });
}
