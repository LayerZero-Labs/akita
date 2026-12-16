use super::*;
use akita_zk::Q128Profile;

#[test]
fn tampering_soundness_every_check_rejects() {
    run_on_large_stack(|| {
        let mut layout = PadLayout::new(6, 2).unwrap();
        layout.operand_pads = vec![PadIndex(0), PadIndex(2)];

        let params = PadCommitmentParams::new(
            akita_params::SisModulusProfileId::Q128Offset6A23801F,
            256,
            3,
            &layout,
        )
        .unwrap();
        let first_msg_len = SigmaWitnessLayout::required_v_len(None, &params).unwrap();
        let required = required_zk_shared_matrix_elements(None, &params, first_msg_len).unwrap();
        let expanded =
            Arc::new(AkitaExpandedSetup::<F>::derive_stream([0x71; 32].into(), required).unwrap());
        let pad_setup_p = PadCommitmentSetup::from_expanded(
            Arc::clone(&expanded),
            params,
            layout.operand_pads.clone(),
        )
        .unwrap();
        let first_msg =
            FirstMessageCommitSetup::<_, 128, 32, 16, 6, FIRST_MSG_SLICES>::from_expanded(
                Arc::clone(&expanded),
                first_msg_len,
            )
            .unwrap();
        let wit_layout = SigmaWitnessLayout::compute(None, &pad_setup_p, &first_msg).unwrap();
        let b_sq = (wit_layout.n_z as u128) * 64;
        let sigma_params = SigmaParams::from_bounds::<Q128Profile>(wit_layout.n_z, b_sq).unwrap();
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

        let mut rng = ChaCha20Rng::from_seed([0x73u8; 32]);
        let domain = b"akita-zk-tampering-suite";
        let mut p_tr = new_prover_channel(domain);
        let (mut pads, pad_cm) = AkitaZkBackend::<Q128Profile, _>::commit_pads(
            &prover_setup,
            &layout,
            &mut p_tr,
            &mut rng,
        )
        .unwrap();
        let saved_pads = pads.pads().to_vec();
        let relation = build_pad_only_relation(&layout, &saved_pads, 99);
        let _ = pads.mask(&vec![F::zero(); layout.num_pads]).unwrap();
        let honest_proof = AkitaZkBackend::<Q128Profile, _>::prove(
            &prover_setup,
            &relation,
            pads,
            &None,
            &None,
            &mut p_tr,
            &mut rng,
        )
        .unwrap();
        let narg = p_tr.narg_string().to_vec();

        let try_verify = |cm: &akita_zk::AkitaZkPadCommitment<F>,
                          rel: &ResidualRelation<F>,
                          proof: &akita_zk::AkitaZkProof<
            F,
            akita_zk::AkitaCompletionCommitment,
            akita_zk::AkitaCompletionProof,
        >| {
            let mut v_tr = new_verifier_channel(domain, &narg);
            let mut v_pads = AkitaZkBackend::<Q128Profile, _>::receive_pad_commitment(
                &verifier_setup,
                &layout,
                cm.clone(),
                &mut v_tr,
            )?;
            let _ = v_pads.take(layout.num_pads)?;
            let empty_tape = jolt_zk::masking::MaskedMessages::<F>::default();
            let session = MaskedSession {
                pads: v_pads,
                tape: MaskedReader::new(&empty_tape),
            };
            AkitaZkBackend::<Q128Profile, _>::verify(
                &verifier_setup,
                rel,
                session,
                &None,
                proof,
                &mut v_tr,
            )
        };

        // Baseline passes.
        assert!(try_verify(&pad_cm, &relation, &honest_proof).is_ok());

        let mut different_run = pad_cm.clone();
        different_run.run_salt[0] ^= 1;
        assert!(try_verify(&different_run, &relation, &honest_proof).is_err());

        // 1. Tamper cm(t_p)
        let mut bad_pad_cm = pad_cm.clone();
        bad_pad_cm.payload[0] += F::one();
        assert!(try_verify(&bad_pad_cm, &relation, &honest_proof).is_err());

        // 2. Tamper cm(t_fm)
        let mut p = honest_proof.clone();
        p.sigma.cm_t_fm[0] += F::one();
        assert!(try_verify(&pad_cm, &relation, &p).is_err());

        // 3. Tamper attempt_nonce
        let mut p = honest_proof.clone();
        p.sigma.attempt_nonce[0] ^= 0x01;
        assert!(try_verify(&pad_cm, &relation, &p).is_err());

        // Change one lift digit without changing its residue.
        let mut p = honest_proof.clone();
        p.sigma.lift[0] ^= 1;
        assert!(try_verify(&pad_cm, &relation, &p).is_err());

        // 4. Tamper rho_pow_nonce
        let mut p = honest_proof.clone();
        p.sigma.rho_pow_nonce = p.sigma.rho_pow_nonce.map(|n| n ^ 1);
        assert!(try_verify(&pad_cm, &relation, &p).is_err());

        // 5. Tamper B_z (+1) inside packed_projection
        let decoded = ProjectionResponse::decode_packed(
            &sigma_params.projection_plan,
            &honest_proof.completion.packed_projection,
        )
        .unwrap();
        let mut p = honest_proof.clone();
        let bad_bz_resp = ProjectionResponse::new(decoded.y.clone(), decoded.sum_sq_z + 1);
        p.completion.packed_projection = bad_bz_resp
            .encode_packed(&sigma_params.projection_plan)
            .unwrap();
        assert!(try_verify(&pad_cm, &relation, &p).is_err());

        // 6. Tamper y_Pi inside packed_projection
        let mut p = honest_proof.clone();
        let mut bad_y = decoded.y.clone();
        bad_y[0] += 1;
        p.completion.packed_projection = ProjectionResponse::new(bad_y, decoded.sum_sq_z)
            .encode_packed(&sigma_params.projection_plan)
            .unwrap();
        assert!(try_verify(&pad_cm, &relation, &p).is_err());

        // 7. Tamper product sumcheck round poly
        let mut p = honest_proof.clone();
        let (_, ref mut prod_sc) = p.completion.product_sumcheck.as_mut().unwrap();
        prod_sc.round_polys[0][0] += F::one();
        assert!(try_verify(&pad_cm, &relation, &p).is_err());

        // 8. Tamper fused sumcheck round poly
        let mut p = honest_proof.clone();
        p.completion.fused_sumcheck.round_polys[0][0] += F::one();
        assert!(try_verify(&pad_cm, &relation, &p).is_err());

        // 9. Tamper the two fused terminal evaluations
        let mut p = honest_proof.clone();
        p.completion.fused_sumcheck.v_z += F::one();
        assert!(try_verify(&pad_cm, &relation, &p).is_err());
        let mut p = honest_proof.clone();
        p.completion.fused_sumcheck.v_aux += F::one();
        assert!(try_verify(&pad_cm, &relation, &p).is_err());

        // 10. Tamper completion opening proof bytes
        let mut p = honest_proof.clone();
        let last = p.completion.opening_proof.proof_bytes.len() - 1;
        p.completion.opening_proof.proof_bytes[last] ^= 0x01;
        assert!(try_verify(&pad_cm, &relation, &p).is_err());

        // 11. Violate a ProductRow (x * y != z) -> both prover AND verifier reject!
        let mut bad_prod_rel = relation.clone();
        bad_prod_rel.products[0].z.constant += F::one();
        assert!(try_verify(&pad_cm, &bad_prod_rel, &honest_proof).is_err());
        {
            let mut p_tr2 = new_prover_channel(domain);
            let (mut pads2, _) = AkitaZkBackend::<Q128Profile, _>::commit_pads(
                &prover_setup,
                &layout,
                &mut p_tr2,
                &mut rng,
            )
            .unwrap();
            let mut rel2 = build_pad_only_relation(&layout, pads2.pads(), 99);
            rel2.products[0].z.constant += F::one();
            let _ = pads2.mask(&vec![F::zero(); layout.num_pads]).unwrap();
            assert!(AkitaZkBackend::<Q128Profile, _>::prove(
                &prover_setup,
                &rel2,
                pads2,
                &None,
                &None,
                &mut p_tr2,
                &mut rng,
            )
            .is_err());
        }

        // 12. Violate an AffineRow -> both prover AND verifier reject!
        let mut bad_aff_rel = relation.clone();
        bad_aff_rel.affine[0].constant += F::one();
        assert!(try_verify(&pad_cm, &bad_aff_rel, &honest_proof).is_err());
        {
            let mut p_tr3 = new_prover_channel(domain);
            let (mut pads3, _) = AkitaZkBackend::<Q128Profile, _>::commit_pads(
                &prover_setup,
                &layout,
                &mut p_tr3,
                &mut rng,
            )
            .unwrap();
            let mut rel3 = build_pad_only_relation(&layout, pads3.pads(), 99);
            rel3.affine[0].constant += F::one();
            let _ = pads3.mask(&vec![F::zero(); layout.num_pads]).unwrap();
            assert!(AkitaZkBackend::<Q128Profile, _>::prove(
                &prover_setup,
                &rel3,
                pads3,
                &None,
                &None,
                &mut p_tr3,
                &mut rng,
            )
            .is_err());
        }

        // 13. Nonzero entry in zero-padding of [z] or [aux] -> fused sumcheck rejects!
        {
            let plan = sigma_params.projection_plan;
            let dom_z = 1usize << plan.nu_z();
            let dom_aux = 1usize << nu_aux;
            let mut z = vec![0i32; dom_z];
            let mut aux = vec![0i8; dom_aux];
            z[0] = 3;
            z[wit_layout.n_z] = 1; // illegal nonzero entry in zero-padding!
            aux[0] = -1;
            let seed_pi = [0x88u8; 32];
            let (y_pi, sum_sq_z) =
                akita_projection::project_and_l2_sq_i32(&plan, seed_pi, &z).unwrap();
            let nu = (plan.nu_z() as usize).max(nu_aux);
            let inst = FusedSumcheckInstance {
                projection_plan: plan,
                seed_pi,
                active_z_len: wit_layout.n_z,
                nu_aux,
                active_aux_len: wit_layout.n_aux,
                sum_sq_z,
                y_pi,
                b_eta: F::zero(),
                lambda: vec![F::from_u64(3); plan.num_outputs()],
                tau_grp: F::from_u64(5),
                tau_pad: vec![F::from_u64(7); nu],
                tau_aux: vec![F::from_u64(11); nu_aux],
                gamma_lin: F::from_u64(13),
                zeta: F::from_u64(17),
                pow_bits_per_round: FUSED_SUMCHECK_POW_BITS,
            };
            let mut sc_tr = new_prover_channel(b"pad-violation");
            let res = prove_fused_sumcheck(&inst, &z, &aux, &[], &[], &mut sc_tr);
            assert!(
                res.is_err(),
                "nonzero padding entry in [z] must fail fused sumcheck"
            );

            // Also test illegal nonzero padding entry in [aux]:
            z[wit_layout.n_z] = 0;
            aux[wit_layout.n_aux] = -1;
            let (y_pi2, b_z2) =
                akita_projection::project_and_l2_sq_i32(&plan, seed_pi, &z).unwrap();
            let mut inst2 = inst;
            inst2.y_pi = y_pi2;
            inst2.sum_sq_z = b_z2;
            let mut sc_tr2 = new_prover_channel(b"pad-violation-aux");
            let res2 = prove_fused_sumcheck(&inst2, &z, &aux, &[], &[], &mut sc_tr2);
            assert!(
                res2.is_err(),
                "nonzero padding entry in [aux] must fail fused sumcheck"
            );
        }
    });
}

#[test]
fn statistical_independence_zk_two_distinct_witnesses() {
    run_on_large_stack(|| {
        let mut layout = PadLayout::new(6, 2).unwrap();
        layout.operand_pads = vec![PadIndex(0), PadIndex(2)];

        let params = PadCommitmentParams::new(
            akita_params::SisModulusProfileId::Q128Offset6A23801F,
            256,
            3,
            &layout,
        )
        .unwrap();
        let first_msg_len = SigmaWitnessLayout::required_v_len(None, &params).unwrap();
        let required = required_zk_shared_matrix_elements(None, &params, first_msg_len).unwrap();
        let expanded =
            Arc::new(AkitaExpandedSetup::<F>::derive_stream([0x91; 32].into(), required).unwrap());
        let pad_setup_p = PadCommitmentSetup::from_expanded(
            Arc::clone(&expanded),
            params,
            layout.operand_pads.clone(),
        )
        .unwrap();
        let first_msg =
            FirstMessageCommitSetup::<_, 128, 32, 16, 6, FIRST_MSG_SLICES>::from_expanded(
                Arc::clone(&expanded),
                first_msg_len,
            )
            .unwrap();
        let wit_layout = SigmaWitnessLayout::compute(None, &pad_setup_p, &first_msg).unwrap();
        let b_sq = (wit_layout.n_z as u128) * 64;
        let sigma_params = SigmaParams::from_bounds::<Q128Profile>(wit_layout.n_z, b_sq).unwrap();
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

        // Witness 0: all-zero secret values (x_i = 0)
        // Witness 1: large high-entropy secret values
        let mut rng = ChaCha20Rng::from_seed([0x93u8; 32]);
        let domain = b"akita-zk-independence";
        let mut stats = Vec::new();

        for (w_idx, witness_seed) in [0u64, 0x00ff_ee11_2233_4455u64].into_iter().enumerate() {
            let mut p_tr = new_prover_channel(domain);
            let (mut pads, pad_cm) = AkitaZkBackend::<Q128Profile, _>::commit_pads(
                &prover_setup,
                &layout,
                &mut p_tr,
                &mut rng,
            )
            .unwrap();
            let relation = if witness_seed == 0 {
                // Exact all-zeros secret witness!
                let p = pads.pads();
                let mut rel = ResidualRelation::new(layout.clone(), 0);
                rel.affine.push(
                    AffineRow::masked(p[0], PadIndex(0))
                        .add_scaled(&AffineRow::masked(p[1], PadIndex(1)), F::from_u64(3))
                        .add_scaled(&AffineRow::masked(p[2], PadIndex(2)), -F::one())
                        .add_scaled(&AffineRow::masked(p[5], PadIndex(5)), -F::one()),
                );
                rel.products.push(ProductRow {
                    first: ProductPair {
                        x: ProductOperand::Masked(MaskedOperand {
                            masked: p[0],
                            pad: PadIndex(0),
                        }),
                        y: AffineRow::masked(p[3], PadIndex(3)),
                    },
                    rest: vec![ProductPair {
                        x: ProductOperand::Masked(MaskedOperand {
                            masked: p[2],
                            pad: PadIndex(2),
                        }),
                        y: AffineRow::masked(p[4], PadIndex(4)),
                    }],
                    z: AffineRow::masked(p[6], PadIndex(6)),
                });
                rel.products.push(ProductRow {
                    first: ProductPair {
                        x: ProductOperand::Masked(MaskedOperand {
                            masked: p[0],
                            pad: PadIndex(0),
                        }),
                        y: AffineRow::masked(p[1], PadIndex(1)),
                    },
                    rest: Vec::new(),
                    z: AffineRow::masked(p[7], PadIndex(7)),
                });
                rel
            } else {
                build_pad_only_relation(&layout, pads.pads(), witness_seed)
            };

            // Measure the accepted response before proving the full opening.
            let mut sigma_tr = new_prover_channel(domain);
            let _ = AkitaZkBackend::<Q128Profile, _>::receive_pad_commitment(
                &verifier_setup,
                &layout,
                pad_cm.clone(),
                &mut sigma_tr,
            );
            let sigma_out = prove_sigma(
                &relation,
                prover_setup.pad_setup(),
                pads.opening(),
                None,
                None,
                None,
                prover_setup.first_msg_setup(),
                prover_setup.layout(),
                prover_setup.sigma_params(),
                &mut sigma_tr,
                &mut rng,
            )
            .unwrap();
            let n = sigma_out.z.len() as f64;
            let mean: f64 = sigma_out.z.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
            let m2: f64 = sigma_out
                .z
                .iter()
                .map(|&v| {
                    let x = f64::from(v);
                    x * x
                })
                .sum::<f64>()
                / n;
            let m4: f64 = sigma_out
                .z
                .iter()
                .map(|&v| {
                    let x = f64::from(v);
                    x * x * x * x
                })
                .sum::<f64>()
                / n;
            let sigma = f64::from(sigma_params.sigma);
            let var_ratio = m2 / (sigma * sigma);
            let kurtosis = m4 / (m2 * m2);
            let mean_zscore = mean.abs() / (sigma / n.sqrt());
            assert!(
                mean_zscore < 5.0,
                "witness {w_idx}: empirical mean deviates from 0 (z-score {mean_zscore})"
            );
            assert!(
                (var_ratio - 1.0).abs() < 0.05,
                "witness {w_idx}: empirical var/sigma^2={var_ratio} deviates from 1.0"
            );
            assert!(
                (kurtosis - 3.0).abs() < 0.15,
                "witness {w_idx}: empirical kurtosis={kurtosis} deviates from Gaussian 3.0"
            );
            stats.push((var_ratio, kurtosis));

            // Full end-to-end AkitaZkBackend prove + verify for both witnesses!
            let _ = pads.mask(&vec![F::zero(); layout.num_pads]).unwrap();
            let proof = AkitaZkBackend::<Q128Profile, _>::prove(
                &prover_setup,
                &relation,
                pads,
                &None,
                &None,
                &mut p_tr,
                &mut rng,
            )
            .unwrap();

            let mut v_tr = new_verifier_channel(domain, p_tr.narg_string());
            let mut v_pads = AkitaZkBackend::<Q128Profile, _>::receive_pad_commitment(
                &verifier_setup,
                &layout,
                pad_cm,
                &mut v_tr,
            )
            .unwrap();
            let _ = v_pads.take(layout.num_pads).unwrap();
            let empty_tape = jolt_zk::masking::MaskedMessages::<F>::default();
            let session = MaskedSession {
                pads: v_pads,
                tape: MaskedReader::new(&empty_tape),
            };
            AkitaZkBackend::<Q128Profile, _>::verify(
                &verifier_setup,
                &relation,
                session,
                &None,
                &proof,
                &mut v_tr,
            )
            .expect("both distinct witnesses must verify");
        }

        // Confirm moments of the two witnesses are statistically indistinguishable.
        assert!((stats[0].0 - stats[1].0).abs() < 0.05);
        assert!((stats[0].1 - stats[1].1).abs() < 0.20);
        let _ = rng.next_u64();
    });
}
