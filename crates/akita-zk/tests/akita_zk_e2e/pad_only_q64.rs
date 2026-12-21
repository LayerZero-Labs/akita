use super::*;

#[test]
fn q64_ext2_real_pcs_pad_only_binds_gaussian_width() {
    use akita_config::proof_optimized::fp64::{ExtensionField as E, Field as B};
    type Backend<Pcs> = AkitaZkBackend<Q64Ext2Profile, Pcs>;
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
        let first = FirstMessageCommitSetup::<
            B,
            64,
            64,
            32,
            4,
            { Q64Ext2Profile::FIRST_MSG_SLICES },
        >::from_expanded(expanded.clone(), first_msg_len)
        .unwrap();
        let shape = SigmaWitnessLayout::compute(None, &pad(), &first).unwrap();
        assert_eq!(shape.n_aux, 302_976);
        assert_eq!(shape.nu_aux, 19);
        let bounds = |digit_bound: u128| {
            SigmaParams::from_bounds::<Q64Ext2Profile>(
                shape.n_z,
                shape.n_z as u128 * digit_bound.pow(2),
            )
            .unwrap()
        };
        for (digit_bound, other_bound, coins) in [(8, 9, 13), (9, 8, 16)] {
            let sigma = bounds(digit_bound);
            let pcs = q64_completion(sigma.projection_plan.nu_z() as usize, shape.nu_aux);
            let prover = AkitaZkSetup::<Q64Ext2Profile, _>::new(
                pad(),
                None,
                sigma.clone(),
                pcs.prover_pcs(),
            )
            .unwrap();
            let domain = b"q64-ext2-real-pad-only";
            let mut tr = new_prover_channel(domain);
            let mut rng = ChaCha20Rng::from_seed([coins; 32]);
            let (mut pads, cm) = Backend::commit_pads(&prover, &layout, &mut tr, &mut rng).unwrap();
            let mut relation = ResidualRelation::new(layout.clone(), 0);
            relation
                .affine
                .push(AffineRow::masked(pads.pads()[0], PadIndex(0)));
            pads.mask(&[E::zero()]).unwrap();
            let proof =
                Backend::prove(&prover, &relation, pads, &None, &None, &mut tr, &mut rng).unwrap();
            assert_eq!(
                proof.sigma.cm_t_fm.len() * <B as jolt_field::CanonicalBytes>::NUM_BYTES,
                256
            );
            assert_eq!(
                proof.completion.fused_sumcheck.round_polys.len(),
                shape.nu_aux
            );
            let verify = |seed: [u8; 32], sigma: SigmaParams, proof: &_| {
                let setup = AkitaZkSetup::<Q64Ext2Profile, _>::new_verifier_only(
                    seed.into(),
                    params,
                    &layout,
                    None,
                    sigma,
                    pcs.verifier_pcs(),
                )
                .unwrap();
                let mut vt = new_verifier_channel(domain, tr.narg_string());
                let mut view =
                    Backend::receive_pad_commitment(&setup, &layout, cm.clone(), &mut vt).unwrap();
                view.take(1).unwrap();
                let tape = jolt_zk::masking::MaskedMessages::<E>::default();
                Backend::verify(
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
            verify(seed, sigma.clone(), &proof).unwrap();
            assert!(verify([0xe4; 32], sigma.clone(), &proof).is_err());
            assert!(verify(seed, bounds(other_bound), &proof).is_err());
            let mut changed = proof.clone();
            changed.sigma.lift[31] ^= 0x10;
            assert!(verify(seed, sigma.clone(), &changed).is_err());
            let mut changed = proof.clone();
            changed.sigma.attempt_nonce[31] ^= 1;
            assert!(verify(seed, sigma.clone(), &changed).is_err());
            let plan = &sigma.projection_plan;
            let mut changed = proof.clone();
            let mut response =
                ProjectionResponse::decode_packed(plan, &proof.completion.packed_projection)
                    .unwrap();
            response.y[0] += 1;
            changed.completion.packed_projection = response.encode_packed(plan).unwrap();
            assert!(verify(seed, sigma.clone(), &changed).is_err());
            let mut outside = proof.clone();
            let start = plan.num_outputs() * plan.elem_bits() as usize;
            for bit in start..plan.packed_response_bits() {
                outside.completion.packed_projection[bit / 8] |= 1 << (bit % 8);
            }
            assert!(
                ProjectionResponse::decode_packed(plan, &outside.completion.packed_projection)
                    .is_err()
            );
            assert!(verify(seed, sigma, &outside).is_err());
        }
    });
}
