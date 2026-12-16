use super::*;
use akita_params::zk::SigmaSamplerMode;
use akita_types::setup_claims::{SetupBatchStatement, SetupPolynomialId};
use akita_zk::backend::{
    prove_standalone_zk_transport_opening, verify_standalone_zk_transport_opening,
};
use akita_zk::completion::{
    check_transport_z_schedule_binding, prove_completion_transport, transport_completion_z_width,
    transport_max_certified_response_box, verify_completion_transport, AkitaCompletionCommitment,
    AkitaCompletionProof, AkitaCompletionVerifier, CompletionAux2, CompletionPcsVerifier,
    CompletionZ20Transport, CompletionZ21Transport, CompletionZ23Transport, CompletionZ24,
    TailMatrixMode,
};
use akita_zk::gaussian::{
    transport_attempt_decide_with_coins_for_test, transport_sample_attempts_for_witness,
    transport_step_probs_q192_for_sigma,
};
use akita_zk::pad_commit::{commit_pads, receive_pad_commitment};
use akita_zk::sigma::{
    aggregation_rho_pow_bits, compute_aggregation_ell, prove_sigma_transport,
    sample_mod5_challenge_ct, verify_sigma_transport_transcript, PackedTransportHead,
    TRANSPORT_HEAD_L1_CAP, TRANSPORT_HEAD_MAX, TRANSPORT_HEAD_MIN, TRANSPORT_HEAD_PACKED_BYTES,
    TRANSPORT_MAX_ATTEMPTS, TRANSPORT_M_INV_R14_Q192, TRANSPORT_M_INV_R23_Q192,
    TRANSPORT_SIGMA_TRANSCRIPT_DOMAIN,
};
use akita_zk::{AkitaZkProfile, AkitaZkProverError, FusedSumcheckVerification, Q128Profile};
use jolt_transcript::{FieldTranscript, ProverTranscript, Transcript};
use jolt_zk::masking::ZkError;

enum TransportCompletionHarness {
    Z20(
        Arc<
            RealAkitaCompletionHarness<
                CompletionZ20Transport,
                CompletionZ20Transport,
                CompletionAux2,
            >,
        >,
    ),
    Z21(
        Arc<
            RealAkitaCompletionHarness<
                CompletionZ21Transport,
                CompletionZ21Transport,
                CompletionAux2,
            >,
        >,
    ),
    Z23(
        Arc<
            RealAkitaCompletionHarness<
                CompletionZ23Transport,
                CompletionZ23Transport,
                CompletionAux2,
            >,
        >,
    ),
}

fn check_catalog_s1<C: CommitmentConfig>(
    zk_cfg: AkitaZkConfig,
    catalog: &TrustedScheduleCatalog<C>,
) {
    for row in catalog.rows() {
        let digits = row.profiles().final_group.inner.digits;
        check_transport_z_schedule_binding(&zk_cfg, digits.log_basis, digits.num_digits)
            .expect("transport Z catalog row must satisfy S1 certified-box bound");
    }
}

/// Load or regenerate (under `AKITA_ZK_REGENERATE_TEST_CATALOGS=1`) the S1-certified
/// transport completion catalogs for `(nu_z, nu_aux, l_box)`.
fn cached_transport_harness(
    zk_cfg: AkitaZkConfig,
    nu_z: usize,
    nu_aux: usize,
    l_box: u32,
) -> TransportCompletionHarness {
    let chunking = ChunkedWitnessCfg::default_non_chunked();
    match transport_completion_z_width(l_box).expect("l_box must fit Z20/Z21/Z23Transport") {
        20 => {
            let cat_z = test_catalog(
                &format!("completion-z20-transport-{nu_z}"),
                chunking,
                || plan_z_catalog::<CompletionZ20Transport>(nu_z, chunking),
            );
            check_catalog_s1(zk_cfg, &cat_z);
            let cat_aux = test_catalog(
                &format!("completion-aux-z20-transport-{nu_z}-{nu_aux}"),
                chunking,
                || plan_aux_catalog(nu_z, nu_aux, chunking, &cat_z),
            );
            TransportCompletionHarness::Z20(Arc::new(RealAkitaCompletionHarness::new(
                nu_z,
                nu_aux,
                completion_fixture::ResponseCatalog::Z30(cat_z),
                cat_aux,
            )))
        }
        21 => {
            let cat_z = test_catalog(
                &format!("completion-z21-transport-{nu_z}"),
                chunking,
                || plan_z_catalog::<CompletionZ21Transport>(nu_z, chunking),
            );
            check_catalog_s1(zk_cfg, &cat_z);
            let cat_aux = test_catalog(
                &format!("completion-aux-z21-transport-{nu_z}-{nu_aux}"),
                chunking,
                || plan_aux_catalog(nu_z, nu_aux, chunking, &cat_z),
            );
            TransportCompletionHarness::Z21(Arc::new(RealAkitaCompletionHarness::new(
                nu_z,
                nu_aux,
                completion_fixture::ResponseCatalog::Z30(cat_z),
                cat_aux,
            )))
        }
        23 => {
            let cat_z = test_catalog(
                &format!("completion-z23-transport-{nu_z}"),
                chunking,
                || plan_z_catalog::<CompletionZ23Transport>(nu_z, chunking),
            );
            check_catalog_s1(zk_cfg, &cat_z);
            let cat_aux = test_catalog(
                &format!("completion-aux-z23-transport-{nu_z}-{nu_aux}"),
                chunking,
                || plan_aux_catalog(nu_z, nu_aux, chunking, &cat_z),
            );
            TransportCompletionHarness::Z23(Arc::new(RealAkitaCompletionHarness::new(
                nu_z,
                nu_aux,
                completion_fixture::ResponseCatalog::Z30(cat_z),
                cat_aux,
            )))
        }
        width => panic!("unexpected transport Z width {width}"),
    }
}

fn pack_raw_head_unchecked(z_u: &[i8; 64]) -> PackedTransportHead {
    let mut raw = [0u8; TRANSPORT_HEAD_PACKED_BYTES];
    for g in 0..16 {
        let u0 = (z_u[4 * g] - TRANSPORT_HEAD_MIN) as u8;
        let u1 = (z_u[4 * g + 1] - TRANSPORT_HEAD_MIN) as u8;
        let u2 = (z_u[4 * g + 2] - TRANSPORT_HEAD_MIN) as u8;
        let u3 = (z_u[4 * g + 3] - TRANSPORT_HEAD_MIN) as u8;
        raw[3 * g] = u0 | ((u1 & 0x03) << 6);
        raw[3 * g + 1] = (u1 >> 2) | ((u2 & 0x0f) << 4);
        raw[3 * g + 2] = (u2 >> 4) | (u3 << 2);
    }
    PackedTransportHead(raw)
}

/// Repack a valid `ProjectionResponse`'s `y` coordinates together with an
/// explicit `sum_sq_z` (without running `ProjectionResponse::verify`), keeping
/// exact byte length, zero trailing padding bits, and valid `y` norms so only
/// the `sum_sq_z <= H_z` verifier check is violated.
fn pack_projection_with_custom_norm(
    plan: &akita_projection::ProjectionPlan,
    y: &[i64],
    sum_sq_z: u128,
) -> Vec<u8> {
    let elem_bits = plan.elem_bits();
    let sum_sq_z_bits = plan.sum_sq_z_bits();
    assert!(
        sum_sq_z_bits == 128 || sum_sq_z < (1u128 << sum_sq_z_bits),
        "custom sum_sq_z must fit in sum_sq_z_bits"
    );
    let m_cap = i128::from(plan.m_cap());
    let mut bytes = vec![0u8; plan.packed_response_bytes()];
    let mut bit_pos = 0usize;
    let mut write_bits = |val: u128, nbits: usize| {
        for b in 0..nbits {
            if ((val >> b) & 1) != 0 {
                let idx = bit_pos + b;
                bytes[idx / 8] |= 1u8 << (idx % 8);
            }
        }
        bit_pos += nbits;
    };
    for &coord in y {
        write_bits((i128::from(coord) + m_cap) as u128, elem_bits as usize);
    }
    write_bits(sum_sq_z, sum_sq_z_bits as usize);
    bytes
}

/// Thin verifier wrapper delegating every method to an inner real
/// [`AkitaCompletionVerifier`] except `certified_response_box` and
/// `certified_setup_response_box`, which return an explicit override box.
struct OverrideBoxVerifier<V> {
    inner: V,
    override_box: u128,
}

impl<V> CompletionPcsVerifier<F, F> for OverrideBoxVerifier<V>
where
    V: CompletionPcsVerifier<
        F,
        F,
        Commitment = AkitaCompletionCommitment,
        OpeningProof = AkitaCompletionProof,
    >,
{
    type Commitment = AkitaCompletionCommitment;
    type OpeningProof = AkitaCompletionProof;

    fn tail_matrix_mode(&self) -> TailMatrixMode {
        self.inner.tail_matrix_mode()
    }

    fn tail_polynomial(
        &self,
        setup: &AkitaExpandedSetup<F>,
    ) -> Result<Option<SetupPolynomialId>, AkitaError> {
        self.inner.tail_polynomial(setup)
    }

    fn tail_values(&self, proof: &Self::OpeningProof) -> Result<[F; 2], AkitaError> {
        self.inner.tail_values(proof)
    }

    fn certified_response_box(&self, _commitment: &Self::Commitment) -> Result<u128, AkitaError> {
        Ok(self.override_box)
    }

    fn certified_setup_response_box(&self) -> Result<u128, AkitaError> {
        Ok(self.override_box)
    }

    fn absorb_commitment<T: Transcript>(
        &self,
        commitment: &Self::Commitment,
        transcript: &mut T,
    ) -> Result<(), AkitaError> {
        self.inner.absorb_commitment(commitment, transcript)
    }

    fn prepare_opening<'a, T: Transcript>(
        &'a self,
        commitment: &'a Self::Commitment,
        nu_z: usize,
        nu_aux: usize,
        transcript: &mut T,
    ) -> Result<
        impl FnOnce(
                &FusedSumcheckVerification<F>,
                &Self::OpeningProof,
                Option<SetupBatchStatement<F>>,
                &[u8; 32],
            ) -> Result<(), AkitaError>
            + 'a,
        AkitaError,
    > {
        self.inner
            .prepare_opening(commitment, nu_z, nu_aux, transcript)
    }

    fn verify_opening(
        &self,
        commitment: &Self::Commitment,
        nu_z: usize,
        nu_aux: usize,
        r_z: &[F],
        v_z: F,
        r_aux: &[F],
        v_aux: F,
        proof: &Self::OpeningProof,
        session_tag: &[u8; 32],
    ) -> Result<(), AkitaError> {
        self.inner.verify_opening(
            commitment,
            nu_z,
            nu_aux,
            r_z,
            v_z,
            r_aux,
            v_aux,
            proof,
            session_tag,
        )
    }
}

fn u192_to_f64(v: [u64; 3]) -> f64 {
    (v[2] as f64) * 2.0_f64.powi(-64)
        + (v[1] as f64) * 2.0_f64.powi(-128)
        + (v[0] as f64) * 2.0_f64.powi(-192)
}

fn sub_one_u192(v: [u64; 3]) -> [u64; 3] {
    let (w0, b0) = v[0].overflowing_sub(1);
    let (w1, b1) = v[1].overflowing_sub(u64::from(b0));
    let (w2, _) = v[2].overflowing_sub(u64::from(b1));
    [w0, w1, w2]
}

fn add_u192(a: [u64; 3], b: [u64; 3]) -> [u64; 3] {
    let s0 = u128::from(a[0]) + u128::from(b[0]);
    let s1 = u128::from(a[1]) + u128::from(b[1]) + (s0 >> 64);
    let s2 = u128::from(a[2]) + u128::from(b[2]) + (s1 >> 64);
    [s0 as u64, s1 as u64, s2 as u64]
}

fn put_coin(buf: &mut [u8; 64 * 24], pos: usize, coin: [u64; 3]) {
    let base = pos * 24;
    buf[base..base + 8].copy_from_slice(&coin[0].to_le_bytes());
    buf[base + 8..base + 16].copy_from_slice(&coin[1].to_le_bytes());
    buf[base + 16..base + 24].copy_from_slice(&coin[2].to_le_bytes());
}

/// Shared small pad-only transport fixture (d = 256, rank_p = 3) used by items 1-4.
struct SmallPadTransportFixture {
    layout: PadLayout,
    pad_params: PadCommitmentParams,
    expanded: Arc<AkitaExpandedSetup<F>>,
    pad_setup: PadCommitmentSetup<F>,
    first_msg: FirstMessageCommitSetup<F, 128, 32, 16, 6, { Q128Profile::FIRST_MSG_SLICES }>,
    wit_layout: SigmaWitnessLayout,
    sigma_params: SigmaParams,
    zk_cfg: AkitaZkConfig,
}

impl SmallPadTransportFixture {
    fn build(seed: [u8; 32]) -> Self {
        let mut layout = PadLayout::new(6, 2).unwrap();
        layout.operand_pads = vec![PadIndex(0), PadIndex(2)];
        let pad_params =
            PadCommitmentParams::new(Q128Profile::MODULUS_PROFILE, 256, 3, &layout).unwrap();
        let first_msg_len = SigmaWitnessLayout::required_v_len(None, &pad_params).unwrap();
        let required =
            required_zk_shared_matrix_elements(None, &pad_params, first_msg_len).unwrap();
        let expanded =
            Arc::new(AkitaExpandedSetup::<F>::derive_stream(seed.into(), required).unwrap());
        let pad_setup = PadCommitmentSetup::from_expanded(
            Arc::clone(&expanded),
            pad_params,
            layout.operand_pads.clone(),
        )
        .unwrap();
        let first_msg = FirstMessageCommitSetup::<
            F,
            128,
            32,
            16,
            6,
            { Q128Profile::FIRST_MSG_SLICES },
        >::from_expanded(Arc::clone(&expanded), first_msg_len)
        .unwrap();
        let wit_layout = SigmaWitnessLayout::compute(None, &pad_setup, &first_msg).unwrap();
        let s_priv_l2_sq = (wit_layout.n_priv as u128) * 64;
        let sigma_params =
            SigmaParams::from_bounds_transport::<Q128Profile>(wit_layout.n_priv, s_priv_l2_sq)
                .unwrap();
        let zk_cfg =
            AkitaZkConfig::new_with_sampler(2, 7, 32, 256, SigmaSamplerMode::TransportMod5)
                .unwrap();
        Self {
            layout,
            pad_params,
            expanded,
            pad_setup,
            first_msg,
            wit_layout,
            sigma_params,
            zk_cfg,
        }
    }

    fn fresh_pad_setup(&self) -> PadCommitmentSetup<F> {
        PadCommitmentSetup::from_expanded(
            Arc::clone(&self.expanded),
            self.pad_params,
            self.layout.operand_pads.clone(),
        )
        .unwrap()
    }
}

/// Items 1 & 4: Full completion-level transport round trip (`prove_sigma_transport` +
/// `prove_completion_transport` -> `verify_sigma_transport_transcript` +
/// `verify_completion_transport`) on a real small instance with a real S1-certified
/// Akita completion PCS, followed by five isolated tamper tests, each violating
/// strictly one verifier check (`z_u` out of range; `||z_u||_1 > 440`;
/// `z_u != c (mod 5)`; response norm `B_z > H_z`; response box `B_cert > cap`).
#[test]
fn completion_level_transport_roundtrip_and_five_isolated_tampers() {
    run_on_large_stack(|| {
        let fix = SmallPadTransportFixture::build([0x81; 32]);
        let nu_z = fix.sigma_params.projection_plan.nu_z() as usize;
        let nu_aux = fix.wit_layout.nu_aux;
        let harness = cached_transport_harness(fix.zk_cfg, nu_z, nu_aux, fix.sigma_params.l_box);

        let domain = b"akita-zk-completion-transport-roundtrip-and-tampers";
        let mut rng = ChaCha20Rng::from_seed([0x82; 32]);
        let mut p_tr = new_prover_channel(domain);
        let (pads, pad_cm) = commit_pads(&fix.pad_setup, &fix.layout, &mut p_tr, &mut rng).unwrap();
        let relation = build_pad_only_relation(&fix.layout, pads.pads(), 31);

        let sigma_out = prove_sigma_transport(
            &relation,
            &fix.pad_setup,
            pads.opening(),
            None,
            None,
            None,
            &fix.first_msg,
            &fix.wit_layout,
            &fix.sigma_params,
            &mut p_tr,
            &mut rng,
        )
        .expect("prove_sigma_transport must succeed");
        assert!((1..=TRANSPORT_MAX_ATTEMPTS).contains(&sigma_out.attempts_used));

        macro_rules! run_completion_suite {
            ($h:expr) => {{
                let prover_pcs = $h.prover_pcs();
                let verifier_pcs: AkitaCompletionVerifier<CompletionAux2> = $h.verifier_pcs();
                let (comp_proof, _) = prove_completion_transport(
                    &sigma_out,
                    &fix.pad_setup,
                    &pad_cm.payload,
                    None,
                    None,
                    &fix.first_msg,
                    &fix.wit_layout,
                    &fix.sigma_params,
                    &prover_pcs,
                    &mut p_tr,
                )
                .expect("prove_completion_transport must succeed");

                let narg = p_tr.narg_string().to_vec();
                let verify_with = |sigma_msg: &akita_zk::sigma::TransportSigmaProofMessage<F>,
                                   comp: &akita_zk::completion::CompletionProof<
                    F,
                    AkitaCompletionCommitment,
                    AkitaCompletionProof,
                >,
                                   pcs: &dyn Fn(
                    &akita_zk::sigma::CompiledResidualQuadratic<F>,
                    &[i8; 64],
                    &[F],
                    &akita_zk::completion::CompletionProof<
                        F,
                        AkitaCompletionCommitment,
                        AkitaCompletionProof,
                    >,
                    &mut akita_transcript::VerifierChannel<'_>,
                ) -> Result<(), AkitaError>|
                 -> Result<(), ZkError> {
                    let mut v_tr = new_verifier_channel(domain, &narg);
                    let _view = receive_pad_commitment(
                        &fix.pad_setup,
                        &fix.layout,
                        pad_cm.clone(),
                        &mut v_tr,
                    )?;
                    let v_sigma = verify_sigma_transport_transcript(
                        &relation,
                        &fix.pad_setup,
                        false,
                        sigma_msg,
                        &mut v_tr,
                    )?;
                    pcs(
                        &v_sigma.quadratic,
                        &v_sigma.z_u,
                        &sigma_msg.cm_t_fm,
                        comp,
                        &mut v_tr,
                    )
                    .map_err(|e| ZkError::Whiteout(Box::new(e)))
                };

                let honest_verify_comp =
                    |quad: &akita_zk::sigma::CompiledResidualQuadratic<F>,
                     z_u: &[i8; 64],
                     cm_t_fm: &[F],
                     comp: &akita_zk::completion::CompletionProof<
                        F,
                        AkitaCompletionCommitment,
                        AkitaCompletionProof,
                    >,
                     v_tr: &mut akita_transcript::VerifierChannel<'_>| {
                        verify_completion_transport(
                            quad,
                            z_u,
                            cm_t_fm,
                            &fix.pad_setup,
                            &pad_cm.payload,
                            None,
                            None,
                            &fix.first_msg,
                            &fix.wit_layout,
                            &fix.sigma_params,
                            &verifier_pcs,
                            comp,
                            v_tr,
                        )
                    };

                // Item 1: Honest completion-level transport round trip accepts.
                verify_with(&sigma_out.message, &comp_proof, &honest_verify_comp)
                    .expect("honest completion-level transport round trip must accept");

                // Item 4a: Tamper ONLY z_u out of range (non-canonical 6-bit code 50 > 43).
                let mut bad_range = sigma_out.message.clone();
                bad_range.z_u_packed.0[0] = (bad_range.z_u_packed.0[0] & 0xc0) | 50;
                assert!(
                    verify_with(&bad_range, &comp_proof, &honest_verify_comp).is_err(),
                    "tamper 4a (z_u out of range) must reject"
                );

                // Item 4b: Tamper ONLY ||z_u||_1 > 440 (in [-22, 21]^64 AND z_u == c mod 5).
                let mut z_u_long = [0i8; 64];
                for (slot, &r) in z_u_long.iter_mut().zip(sigma_out.challenge_mod5.iter()) {
                    *slot = 15 + (r as i8);
                }
                assert!(z_u_long
                    .iter()
                    .all(|&v| (TRANSPORT_HEAD_MIN..=TRANSPORT_HEAD_MAX).contains(&v)));
                assert!(z_u_long
                    .iter()
                    .zip(sigma_out.challenge_mod5.iter())
                    .all(|(&v, &c)| v.rem_euclid(5) as u8 == c));
                let long_l1: u32 = z_u_long.iter().map(|v| u32::from(v.unsigned_abs())).sum();
                assert!(long_l1 > TRANSPORT_HEAD_L1_CAP);
                let mut bad_l1 = sigma_out.message.clone();
                bad_l1.z_u_packed = pack_raw_head_unchecked(&z_u_long);
                assert!(
                    verify_with(&bad_l1, &comp_proof, &honest_verify_comp).is_err(),
                    "tamper 4b (||z_u||_1 > 440) must reject"
                );

                // Item 4c: Tamper ONLY z_u != c (mod 5) (in [-22, 21]^64 AND ||z_u||_1 <= 440).
                let mut z_u_bad_mod5 = sigma_out.z_u;
                let shift_idx = (0..64).find(|&j| z_u_bad_mod5[j] != 0).unwrap_or(0);
                z_u_bad_mod5[shift_idx] = if z_u_bad_mod5[shift_idx] > 0 {
                    z_u_bad_mod5[shift_idx] - 1
                } else {
                    z_u_bad_mod5[shift_idx] + 1
                };
                assert!(z_u_bad_mod5
                    .iter()
                    .all(|&v| (TRANSPORT_HEAD_MIN..=TRANSPORT_HEAD_MAX).contains(&v)));
                let bad_mod5_l1: u32 = z_u_bad_mod5
                    .iter()
                    .map(|v| u32::from(v.unsigned_abs()))
                    .sum();
                assert!(bad_mod5_l1 <= TRANSPORT_HEAD_L1_CAP);
                assert_ne!(
                    z_u_bad_mod5[shift_idx].rem_euclid(5) as u8,
                    sigma_out.challenge_mod5[shift_idx]
                );
                let mut bad_mod5 = sigma_out.message.clone();
                bad_mod5.z_u_packed = pack_raw_head_unchecked(&z_u_bad_mod5);
                assert!(
                    verify_with(&bad_mod5, &comp_proof, &honest_verify_comp).is_err(),
                    "tamper 4c (z_u != c mod 5) must reject"
                );

                // Item 4d: Tamper ONLY response norm (sum_sq_z = H_z + 1 > H_z, keeping y_Pi,
                // trailing pad bits, z_u, and certified response box strictly valid).
                let plan = &fix.sigma_params.projection_plan;
                let decoded_proj =
                    ProjectionResponse::decode_packed(plan, &comp_proof.packed_projection)
                        .expect("decode honest projection");
                let mut bad_norm = comp_proof.clone();
                bad_norm.packed_projection =
                    pack_projection_with_custom_norm(plan, &decoded_proj.y, plan.h_z_bound() + 1);
                assert_eq!(
                    bad_norm.packed_projection.len(),
                    comp_proof.packed_projection.len()
                );
                assert!(
                    verify_with(&sigma_out.message, &bad_norm, &honest_verify_comp).is_err(),
                    "tamper 4d (response norm B_z > H_z) must reject"
                );

                // Item 4e: Tamper ONLY response box (certified_response_box = cap + 1 while
                // z_u, response norm, projection, sumchecks, and opening proof are all valid).
                let cap = transport_max_certified_response_box().unwrap();
                let oversized_pcs = OverrideBoxVerifier {
                    inner: verifier_pcs.clone(),
                    override_box: cap + 1,
                };
                let oversized_verify_comp =
                    |quad: &akita_zk::sigma::CompiledResidualQuadratic<F>,
                     z_u: &[i8; 64],
                     cm_t_fm: &[F],
                     comp: &akita_zk::completion::CompletionProof<
                        F,
                        AkitaCompletionCommitment,
                        AkitaCompletionProof,
                    >,
                     v_tr: &mut akita_transcript::VerifierChannel<'_>| {
                        verify_completion_transport(
                            quad,
                            z_u,
                            cm_t_fm,
                            &fix.pad_setup,
                            &pad_cm.payload,
                            None,
                            None,
                            &fix.first_msg,
                            &fix.wit_layout,
                            &fix.sigma_params,
                            &oversized_pcs,
                            comp,
                            v_tr,
                        )
                    };
                assert!(
                    verify_with(&sigma_out.message, &comp_proof, &oversized_verify_comp).is_err(),
                    "tamper 4e (certified response box > cap) must reject"
                );
            }};
        }

        match &harness {
            TransportCompletionHarness::Z20(h) => run_completion_suite!(h),
            TransportCompletionHarness::Z21(h) => run_completion_suite!(h),
            TransportCompletionHarness::Z23(h) => run_completion_suite!(h),
        }
    });
}

/// Item 2: Certified-box rejection on a real proof AND setup-time rejection of a
/// stock `CompletionZ24` profile wired to the transport verifier.
#[test]
fn transport_certified_box_reject_on_real_proof_and_z24_setup_reject() {
    run_on_large_stack(|| {
        let fix = SmallPadTransportFixture::build([0x83; 32]);
        let nu_z = fix.sigma_params.projection_plan.nu_z() as usize;
        let nu_aux = fix.wit_layout.nu_aux;
        let chunking = ChunkedWitnessCfg::default_non_chunked();

        // Plan a real stock CompletionZ24 + CompletionAux2 completion harness.
        let cat_z24 = plan_z_catalog::<CompletionZ24>(nu_z, chunking);
        let cat_aux_z24 =
            plan_aux_catalog::<CompletionZ24, CompletionAux2>(nu_z, nu_aux, chunking, &cat_z24);
        // Every CompletionZ24 row has certified box > floor(R_7 / 3520), so S1 check rejects it.
        for row in cat_z24.rows() {
            let digits = row.profiles().final_group.inner.digits;
            assert!(
                check_transport_z_schedule_binding(
                    &fix.zk_cfg,
                    digits.log_basis,
                    digits.num_digits
                )
                .is_err(),
                "stock CompletionZ24 row must exceed S1 certified-box cap"
            );
        }
        let z24_harness =
            RealAkitaCompletionHarness::<CompletionZ24, CompletionZ24, CompletionAux2>::new(
                nu_z,
                nu_aux,
                completion_fixture::ResponseCatalog::Z30(cat_z24),
                cat_aux_z24,
            );

        // 1. Setup-time rejection: wiring a stock CompletionZ24 verifier to
        //    ProfileSetup::new with TransportMod5 fails closed at setup.
        let setup_res = AkitaZkSetup::<Q128Profile, _>::new(
            fix.fresh_pad_setup(),
            None,
            fix.sigma_params.clone(),
            z24_harness.verifier_pcs(),
        );
        assert!(
            matches!(setup_res, Err(AkitaError::InvalidSetup(_))),
            "stock Z24 profile wired to transport verifier must be rejected at setup"
        );

        // 2. Real-proof rejection: commit and prove completion directly with the
        //    real CompletionZ24 prover PCS, then check with the real CompletionZ24
        //    AkitaCompletionVerifier through verify_completion_transport; the
        //    certified_response_box hook must reject the real proof.
        let domain = b"akita-zk-transport-z24-box-reject";
        let mut rng = ChaCha20Rng::from_seed([0x84; 32]);
        let mut p_tr = new_prover_channel(domain);
        let (pads, pad_cm) = commit_pads(&fix.pad_setup, &fix.layout, &mut p_tr, &mut rng).unwrap();
        let relation = build_pad_only_relation(&fix.layout, pads.pads(), 37);
        let sigma_out = prove_sigma_transport(
            &relation,
            &fix.pad_setup,
            pads.opening(),
            None,
            None,
            None,
            &fix.first_msg,
            &fix.wit_layout,
            &fix.sigma_params,
            &mut p_tr,
            &mut rng,
        )
        .expect("transport sigma prove");
        let z24_prover_pcs = z24_harness.prover_pcs();
        let z24_verifier_pcs = z24_harness.verifier_pcs();
        let (z24_comp_proof, _) = prove_completion_transport(
            &sigma_out,
            &fix.pad_setup,
            &pad_cm.payload,
            None,
            None,
            &fix.first_msg,
            &fix.wit_layout,
            &fix.sigma_params,
            &z24_prover_pcs,
            &mut p_tr,
        )
        .expect("prove_completion_transport with Z24 commitment");
        let cert_box = z24_verifier_pcs
            .certified_response_box(&z24_comp_proof.root_commitment)
            .expect("decode Z24 certified response box");
        let cap = transport_max_certified_response_box().unwrap();
        assert!(
            cert_box > cap,
            "real Z24 certified box {cert_box} must exceed cap {cap}"
        );

        let mut v_tr = new_verifier_channel(domain, p_tr.narg_string());
        let _view =
            receive_pad_commitment(&fix.pad_setup, &fix.layout, pad_cm.clone(), &mut v_tr).unwrap();
        let v_sigma = verify_sigma_transport_transcript(
            &relation,
            &fix.pad_setup,
            false,
            &sigma_out.message,
            &mut v_tr,
        )
        .expect("sigma transcript replay passes before completion box check");
        let verify_res = verify_completion_transport(
            &v_sigma.quadratic,
            &v_sigma.z_u,
            &sigma_out.message.cm_t_fm,
            &fix.pad_setup,
            &pad_cm.payload,
            None,
            None,
            &fix.first_msg,
            &fix.wit_layout,
            &fix.sigma_params,
            &z24_verifier_pcs,
            &z24_comp_proof,
            &mut v_tr,
        );
        assert!(
            matches!(verify_res, Err(AkitaError::InvalidProof)),
            "verify_completion_transport must reject real proof whose Z24 profile exceeds certified box cap, got {verify_res:?}"
        );
    });
}

/// Item 3: Forcing rejection on every attempt exhausts the cap at exactly
/// `TRANSPORT_MAX_ATTEMPTS == 19` and returns `AttemptsExhausted { attempts: 19 }`
/// with no extra bytes written to the transcript beyond Step 1 (`rho`).
#[test]
fn transport_attempt_cap_exhausts_at_exactly_19_with_no_side_leak() {
    run_on_large_stack(|| {
        let fix = SmallPadTransportFixture::build([0x85; 32]);
        let mut impossible_params = fix.sigma_params.clone();
        // Force every attempt to reject inside transport_attempt_decide_ct after
        // executing the full constant-time sampler, CRT-NTT, and 64-step loop.
        impossible_params.h_priv = 0;
        impossible_params.l_box = 0;

        let domain = b"akita-zk-transport-attempt-cap-19";
        let mut rng_a = ChaCha20Rng::from_seed([0x86; 32]);
        let mut tr_a = new_prover_channel(domain);
        let (pads_a, _) = commit_pads(&fix.pad_setup, &fix.layout, &mut tr_a, &mut rng_a).unwrap();
        let relation_a = build_pad_only_relation(&fix.layout, pads_a.pads(), 101);

        // Build a Step-1-only reference transcript to verify zero attempt bytes leak.
        let mut tr_ref = new_prover_channel(domain);
        let mut rng_ref = ChaCha20Rng::from_seed([0x86; 32]);
        let _ = commit_pads(&fix.pad_setup, &fix.layout, &mut tr_ref, &mut rng_ref).unwrap();
        let ell =
            compute_aggregation_ell(&relation_a, fix.pad_setup.params().num_operand_pads).unwrap();
        let rho_pow_bits = aggregation_rho_pow_bits(ell);
        tr_ref.append_bytes(TRANSPORT_SIGMA_TRANSCRIPT_DOMAIN);
        let _ = tr_ref.public_grind(rho_pow_bits).unwrap();
        let _: Vec<F> = tr_ref.challenge_vector(ell).unwrap();

        let err = match prove_sigma_transport(
            &relation_a,
            &fix.pad_setup,
            pads_a.opening(),
            None,
            None,
            None,
            &fix.first_msg,
            &fix.wit_layout,
            &impossible_params,
            &mut tr_a,
            &mut rng_a,
        ) {
            Ok(_) => panic!("impossible bounds must exhaust attempts"),
            Err(err) => err,
        };
        assert!(
            matches!(
                err,
                AkitaZkProverError::AttemptsExhausted {
                    attempts: TRANSPORT_MAX_ATTEMPTS
                }
            ),
            "expected AttemptsExhausted after exactly 19 attempts, got {err:?}"
        );
        assert_eq!(TRANSPORT_MAX_ATTEMPTS, 19);
        assert!(err.is_rerunnable());
        assert!(matches!(
            err.into_zk_error(),
            jolt_zk::masking::ZkError::AttemptsExhausted
        ));
        assert_eq!(
            tr_a.narg_string(),
            tr_ref.narg_string(),
            "rejected attempts must not write cm_t_fm, attempt_nonce, or z_u to the transcript"
        );
    });
}

/// Item 5 (parts 1 & 2): Exact toy enumeration through BOTH `transport_step_probs_q192_for_sigma`
/// AND the full `transport_attempt_decide_with_coins_for_test` pipeline (exercising
/// `correlate_y`, CRT-NTT, `crt_reconstruct_signed`, Gram update, and `z = y + d * s`
/// on positive and negative inner products), plus chi-square marginal law check at small size.
#[test]
fn transport_law_exact_toy_enumeration_full_decide_and_chi_square() {
    let m_inv_r14 = u192_to_f64(TRANSPORT_M_INV_R14_Q192);
    let m_inv_r23 = u192_to_f64(TRANSPORT_M_INV_R23_Q192);

    // Part A: 1D balance check across all four active residues r in {1, 2, 3, 4}.
    let scale_k = 10u64;
    let norm_s_sq = 25u128;
    let k_sq = i128::from(scale_k * scale_k);
    let b = k_sq + norm_s_sq as i128;
    let sigma = 4.5 * (scale_k as f64);
    let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    for r in 1..=4u8 {
        let m_inv = if r == 1 || r == 4 {
            m_inv_r14
        } else {
            m_inv_r23
        };
        for target_u in [-15i128, -10, -5, 0, 5, 10, 15] {
            let x = target_u + i128::from(r);
            let y1 = x - i128::from(r);
            let y2 = x + (5 - i128::from(r));
            for corr in [-80i128, 0, 80] {
                // The three points lie on the line P(z) = (z, y_0 + z * X^j s) with
                // corr = <y_0, X^j s>. At head value z the private part has inner product
                // corr + z * norm_s_sq with X^j s, so a_j = k_sq * z + corr + z * norm_s_sq
                // = b * z + corr, and the two sources of x are 5 * b apart.
                let a1 = b * y1 + corr;
                let a2 = b * y2 + corr;
                let (p1_plus, _) = transport_step_probs_q192_for_sigma(a1, b, r, sigma).unwrap();
                let (_, p2_minus) = transport_step_probs_q192_for_sigma(a2, b, r, sigma).unwrap();
                let w_x = (-(2.0 * (x as f64) * (corr as f64) + (x * x) as f64 * (b as f64))
                    * inv_2s2)
                    .exp();
                let w_1 = (-(2.0 * (y1 as f64) * (corr as f64) + (y1 * y1) as f64 * (b as f64))
                    * inv_2s2)
                    .exp();
                let w_2 = (-(2.0 * (y2 as f64) * (corr as f64) + (y2 * y2) as f64 * (b as f64))
                    * inv_2s2)
                    .exp();
                let lhs = w_1 * u192_to_f64(p1_plus) + w_2 * u192_to_f64(p2_minus);
                let rhs = w_x * m_inv;
                let rel = (lhs - rhs).abs() / rhs.max(1e-300);
                assert!(
                    rel < 1e-12,
                    "exact toy 1D balance failed for r={r}, x={x}, corr={corr}: rel={rel:e}"
                );
            }
        }
    }

    // Part B: Full `transport_attempt_decide_with_coins_for_test` enumeration on a
    // 2-active-coordinate witness exercising `correlate_y` (CRT-NTT + `crt_reconstruct_signed`),
    // Gram update `corr[1] += delta_0 * gram_row[1]`, and `z = y + d * s`.
    // Both positive and negative inner products <y, X^k s> are tested so any sign
    // defect in `crt_reconstruct_signed` (review F19, finding F19-2) fails immediately.
    let n_priv = 64usize;
    let mut s_i8 = vec![0i8; n_priv];
    s_i8[0] = 3;
    s_i8[1] = -2;
    s_i8[2] = 1;
    let s_l2_sq: u128 = s_i8
        .iter()
        .map(|&v| (i64::from(v) * i64::from(v)) as u128)
        .sum();
    let toy_k = 10u64;
    let toy_sigma = 4.5 * (toy_k as f64);
    let toy_k_sq = i128::from(toy_k * toy_k);
    let toy_b = toy_k_sq + s_l2_sq as i128;
    let mut c_mod5 = [0u8; 64];
    c_mod5[0] = 2;
    c_mod5[1] = 4;

    // Direct reference negacyclic inner product <y, X^k s> in R_64.
    let ref_inner = |y: &[i32], s: &[i8], k: usize| -> i128 {
        let mut acc = 0i128;
        for (i, &s_i) in s.iter().enumerate().take(64) {
            let shifted = i + k;
            let (idx, sign) = if shifted < 64 {
                (shifted, 1i128)
            } else {
                (shifted - 64, -1i128)
            };
            acc += i128::from(y[idx]) * i128::from(s_i) * sign;
        }
        acc
    };
    let gram_1 = ref_inner(
        &s_i8.iter().map(|&v| i32::from(v)).collect::<Vec<_>>(),
        &s_i8,
        1,
    );
    assert_ne!(gram_1, 0, "witness must exercise non-zero Gram coupling");

    // Test both positive and negative y vectors (flipping sign of <y, X^k s>).
    let mut saw_neg_corr = false;
    let mut saw_pos_corr = false;
    for y0_val in [-25i32, -7, 0, 7, 25] {
        for y1_val in [-19i32, 19] {
            let mut y_priv = vec![0i32; n_priv];
            y_priv[0] = y0_val;
            y_priv[1] = y1_val;
            y_priv[2] = -y0_val / 2;
            let corr0 = ref_inner(&y_priv, &s_i8, 0);
            let corr1_base = ref_inner(&y_priv, &s_i8, 1);
            if corr0 < 0 || corr1_base < 0 {
                saw_neg_corr = true;
            }
            if corr0 > 0 || corr1_base > 0 {
                saw_pos_corr = true;
            }

            let mut y_u = [0i8; 64];
            y_u[0] = 5;
            y_u[1] = -5;

            let a0 = toy_k_sq * i128::from(y_u[0]) + corr0;
            let (p0_plus, p0_minus) =
                transport_step_probs_q192_for_sigma(a0, toy_b, c_mod5[0], toy_sigma).unwrap();
            let p0_sum = add_u192(p0_plus, p0_minus);

            // Check exact boundary coins on step 0 and step 1 (coupled via gram_1):
            // (delta0 = +2 with coin0 = p0_plus - 1; delta0 = -3 with coin0 = p0_plus;
            //  reject on step 0 with coin0 = p0_sum).
            for &(coin0, exp_ok0, exp_d0) in &[
                (sub_one_u192(p0_plus), true, 2i8),
                (p0_plus, true, -3i8),
                (p0_sum, false, -3i8),
            ] {
                let corr1 = corr1_base + i128::from(exp_d0) * gram_1;
                let a1 = toy_k_sq * i128::from(y_u[1]) + corr1;
                let (p1_plus, p1_minus) =
                    transport_step_probs_q192_for_sigma(a1, toy_b, c_mod5[1], toy_sigma).unwrap();
                let p1_sum = add_u192(p1_plus, p1_minus);

                for &(coin1, exp_ok1, exp_d1) in &[
                    (sub_one_u192(p1_plus), true, 4i8),
                    (p1_plus, true, -1i8),
                    (p1_sum, false, -1i8),
                ] {
                    let mut coins = [0u8; 64 * 24];
                    put_coin(&mut coins, 0, coin0);
                    put_coin(&mut coins, 1, coin1);
                    let (acc, z_u, z) = transport_attempt_decide_with_coins_for_test(
                        &y_u,
                        &y_priv,
                        &s_i8,
                        64,
                        s_l2_sq,
                        &c_mod5,
                        toy_k,
                        toy_sigma,
                        u128::MAX,
                        u32::MAX,
                        &coins,
                    )
                    .unwrap();
                    assert_eq!(acc, exp_ok0 && exp_ok1);
                    assert_eq!(z_u[0], y_u[0] + exp_d0);
                    assert_eq!(z_u[1], y_u[1] + exp_d1);
                    // Verify z = y + (d0 + d1 * X) * s exactly on every coordinate.
                    for i in 0..64 {
                        let s_rot1 = if i == 0 {
                            -i32::from(s_i8[63])
                        } else {
                            i32::from(s_i8[i - 1])
                        };
                        let expected_z = y_priv[i]
                            + i32::from(exp_d0) * i32::from(s_i8[i])
                            + i32::from(exp_d1) * s_rot1;
                        assert_eq!(z[i], expected_z, "z[{i}] mismatch");
                    }
                }
            }
        }
    }
    assert!(
        saw_neg_corr && saw_pos_corr,
        "must test both negative and positive inner products"
    );

    // Part C: Chi-square at small size (N_priv = 128, 4,000 trials, df = 6, threshold < 28.0 at p < 1e-4).
    let n_small = 128usize;
    let s_small: Vec<i8> = (0..n_small).map(|i| ((i % 7) as i8) - 3).collect();
    let s_small_l2: u128 = s_small
        .iter()
        .map(|&v| (i64::from(v) * i64::from(v)) as u128)
        .sum();
    let c_small = sample_mod5_challenge_ct(&[0x77; 32]);
    let target_idx = c_small.iter().position(|&r| r == 2).unwrap();
    let (accepted, heads) = transport_sample_attempts_for_witness(
        &s_small, n_small, s_small_l2, &c_small, [0x31; 32], 4_000,
    )
    .unwrap();
    assert_eq!(accepted, heads.len());
    let mut counts = [0usize; 7];
    for head in &heads {
        let v = head[target_idx];
        assert_eq!(v.rem_euclid(5), 2);
        let bin = ((v - 2) / 5 + 3).clamp(0, 6) as usize;
        counts[bin] += 1;
    }
    let mut probs = [0.0_f64; 7];
    let mut z_norm = 0.0_f64;
    for m in -4..=3i32 {
        let x = (5 * m + 2) as f64;
        let w = (-x * x / (2.0 * 4.5 * 4.5)).exp();
        z_norm += w;
        probs[(m + 3).clamp(0, 6) as usize] += w;
    }
    let chi2: f64 = (0..7)
        .map(|bin| {
            let expected = (accepted as f64) * (probs[bin] / z_norm);
            let diff = (counts[bin] as f64) - expected;
            diff * diff / expected
        })
        .sum();
    assert!(
        chi2 < 28.0,
        "small-size chi-square failed (df=6, p<1e-4 threshold 28.0): chi2={chi2:.2}, counts={counts:?}"
    );
}

/// Item 5 (part 3): Attempt statistics and witness independence on the zero-shift
/// (`s = 0`) and maximal-shift (`||s||_2^2 == S_priv`) witnesses.
#[test]
fn transport_attempt_statistics_witness_independence_zero_vs_maximal_shift() {
    let n_priv = 128usize;
    let s_zero = vec![0i8; n_priv];
    let s_max = vec![8i8; n_priv];
    let s_priv_bound = (n_priv as u128) * 64;
    let c = sample_mod5_challenge_ct(&[0x99; 32]);
    let runs = 10_000usize;

    let (acc_zero, _) =
        transport_sample_attempts_for_witness(&s_zero, n_priv, s_priv_bound, &c, [0x50; 32], runs)
            .unwrap();
    let (acc_max, _) =
        transport_sample_attempts_for_witness(&s_max, n_priv, s_priv_bound, &c, [0x51; 32], runs)
            .unwrap();
    let rate_zero = (acc_zero as f64) / (runs as f64);
    let rate_max = (acc_max as f64) / (runs as f64);
    for (label, rate) in [("zero-shift", rate_zero), ("maximal-shift", rate_max)] {
        let mean_att = 1.0 / rate;
        assert!(
            (mean_att - 1.0094).abs() <= 0.0029,
            "{label}: mean_att={mean_att:.5} outside 1.0094 +/- 0.0029 (rate={rate:.5})"
        );
    }
    assert!(
        (rate_zero - rate_max).abs() < 0.006,
        "witness dependence: zero_rate={rate_zero:.5}, max_rate={rate_max:.5}"
    );
    // Fix 1 check: witness exceeding S_priv is rejected before any attempt.
    assert!(transport_sample_attempts_for_witness(
        &s_max,
        n_priv,
        s_priv_bound - 1,
        &c,
        [0x52; 32],
        1
    )
    .is_err());
}

/// Full standalone Akita ZK polynomial opening (`prove_standalone_zk_transport_opening` /
/// `verify_standalone_zk_transport_opening`) with real masked prefix, residual commitment,
/// S1-certified transport Z catalog generation/check (Item 7 / B1), and accept.
#[test]
fn standalone_akita_zk_transport_opening_e2e_accept() {
    run_on_large_stack(|| {
        const NUM_VARS: usize = 16;
        const NUM_POLYS: usize = 2;
        let domain = b"akita-zk-standalone-transport-e2e";
        let chunking = ChunkedWitnessCfg::default_non_chunked();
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

        let key = ScheduleLookupKey::single(PolynomialGroupLayout::new(NUM_VARS, NUM_POLYS));
        let source_contract = TestZkOneHot::committed_source_contract().unwrap();
        let zk_cfg =
            AkitaZkConfig::new_with_sampler(2, 7, 80, 256, SigmaSamplerMode::TransportMod5)
                .unwrap();
        let catalog = test_catalog("standalone-zk-transport", chunking, || {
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
            .expect("plan transport ZK schedule");
            let schedule = planned.schedule;
            let profiles = CommittedGroupBatchProfile::from_profiles(vec![
                schedule.root.params.own_group().profile,
            ])
            .unwrap();
            TrustedScheduleCatalog::<TestZkOneHot>::try_from_rows([(profiles, schedule)], chunking)
                .expect("admit transport ZK catalog")
        });

        let scheme = AkitaCommitmentScheme::<TestZkOneHot>::new(catalog.clone());
        let setup = scheme.setup_prover(NUM_VARS, NUM_POLYS).unwrap();
        let backend = CpuBackend::<F, F>::new(setup.expanded.clone()).unwrap();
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
        let count_compression = TwoLevelBinaryCompression::<F, 32, 16, 6>::from_expanded(
            Arc::clone(&setup.expanded),
            geometry.commitment_len().unwrap(),
        )
        .unwrap();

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

        let pad_params =
            PadCommitmentParams::new(Q128Profile::MODULUS_PROFILE, 256, 3, &pad_layout).unwrap();
        let first_msg_len =
            SigmaWitnessLayout::required_v_len(Some(&geometry), &pad_params).unwrap();
        let required =
            required_zk_shared_matrix_elements(Some(&geometry), &pad_params, first_msg_len)
                .unwrap();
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
        let first_msg = FirstMessageCommitSetup::<
            F,
            128,
            32,
            16,
            6,
            { Q128Profile::FIRST_MSG_SLICES },
        >::from_expanded(Arc::clone(&expanded), first_msg_len)
        .unwrap();
        let wit_layout =
            SigmaWitnessLayout::compute(Some(&residual_setup_p), &pad_setup_p, &first_msg).unwrap();
        assert_eq!(
            wit_layout.n_pub, 0,
            "Fix 2: TransportMod5 requires n_pub == 0"
        );

        let w_half = 1u128 << (residual_setup_p.geometry().witness_log_basis - 1);
        let t_half = 1u128 << (residual_setup_p.outer_log_basis() - 1);
        let constant_operand_zeros = pad_params.num_operand_pads * 32 * 63;
        let live_pad_digits = wit_layout.pad_len - constant_operand_zeros;
        let s_priv_l2_sq = (residual_setup_p.w_k_len() as u128) * (w_half * w_half)
            + (residual_setup_p.t_hat_res_len() as u128) * (t_half * t_half)
            + ((residual_setup_p.r_res_len() + live_pad_digits) as u128) * 64;
        let sigma_params =
            SigmaParams::from_bounds_transport::<Q128Profile>(wit_layout.n_priv, s_priv_l2_sq)
                .unwrap();
        let nu_z = sigma_params.projection_plan.nu_z() as usize;
        let nu_aux = wit_layout.nu_aux;
        let harness = cached_transport_harness(zk_cfg, nu_z, nu_aux, sigma_params.l_box);

        macro_rules! run_standalone {
            ($h:expr) => {{
                let zk_setup_p = AkitaZkSetup::<Q128Profile, _>::new(
                    pad_setup_p,
                    Some(residual_setup_p),
                    sigma_params.clone(),
                    $h.prover_pcs(),
                )
                .unwrap();
                let zk_setup_v = AkitaZkSetup::<Q128Profile, _>::new(
                    pad_setup_v,
                    Some(residual_setup_v),
                    sigma_params.clone(),
                    $h.verifier_pcs(),
                )
                .unwrap();

                let mut rng = ChaCha20Rng::from_seed([0x74u8; 32]);
                let (zk_proof, timings) =
                    prove_standalone_zk_transport_opening::<TestZkOneHot, _, _, _, _, _, _, _, _>(
                        domain,
                        setup.expanded.descriptor(),
                        &catalog,
                        &verifier,
                        &backend,
                        &prefixes,
                        opening_data,
                        make_statement(),
                        &evaluations,
                        &pad_layout,
                        &zk_setup_p,
                        BasisMode::Lagrange,
                        &mut rng,
                    )
                    .expect("prove_standalone_zk_transport_opening must succeed");
                assert!((1..=TRANSPORT_MAX_ATTEMPTS).contains(&timings.akita_zk.sigma_attempts));

                verify_standalone_zk_transport_opening::<TestZkOneHot, _, _, _, _, _, _>(
                    domain,
                    &verifier,
                    make_statement(),
                    NUM_POLYS,
                    &pad_layout,
                    &zk_setup_v,
                    &zk_proof,
                    BasisMode::Lagrange,
                )
                .expect("verify_standalone_zk_transport_opening must accept");
            }};
        }

        match &harness {
            TransportCompletionHarness::Z20(h) => run_standalone!(h),
            TransportCompletionHarness::Z21(h) => run_standalone!(h),
            TransportCompletionHarness::Z23(h) => run_standalone!(h),
        }
    });
}
