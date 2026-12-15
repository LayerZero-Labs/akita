use akita_algebra::poly::multilinear_eval;
use akita_algebra::CyclotomicRing;
use akita_challenges::SparseChallenge;
use akita_config::CommitmentConfig;
use akita_error::AkitaError;
use akita_projection::project_and_l2_sq_i32;
use akita_transcript::{new_prover_channel, new_verifier_channel};
use akita_zk::completion::*;
use akita_zk::pad_commit::{commit_pads, receive_pad_commitment};
use akita_zk::sigma::{prove_sigma, verify_sigma_transcript};
use akita_zk::*;
use akita_zk_common::completion::adjoint::eval_residual_mle_adjoint_inner;
use akita_zk_common::completion::weights::*;
use jolt_field::{One, Prime128Offset6A23801F as F, Ring, Zero};
use jolt_transcript::Transcript;
use jolt_zk::masking::{
    AffineRow, MaskedOperand, PadIndex, PadLayout, ProductOperand, ProductPair, ProductRow,
    ResidualRelation,
};
use rand_chacha::ChaCha20Rng;
use rand_core::SeedableRng;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Lightweight unit-test PCS checking exact polynomial evaluations directly
/// (real Akita PCS E2E tests live in `tests/`).
struct DirectUnitPcs;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct DirectCommit {
    digest: [u8; 32],
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct DirectProof {
    z: Vec<i32>,
    aux: Vec<i8>,
}

fn hash_direct_commit(z: &[i32], aux: &[i8]) -> [u8; 32] {
    use shake::digest::{ExtendableOutput, Update, XofReader};
    let mut h = shake::Shake256::default();
    h.update(b"direct-unit-pcs");
    for &v in z {
        h.update(&v.to_le_bytes());
    }
    for &v in aux {
        h.update(&[v as u8]);
    }
    let mut out = [0u8; 32];
    h.finalize_xof().read(&mut out);
    out
}

impl<B: jolt_field::Field, F: jolt_field::ExtField<B>> CompletionPcsVerifier<B, F>
    for DirectUnitPcs
{
    type Commitment = DirectCommit;
    type OpeningProof = DirectProof;

    fn absorb_commitment<T: Transcript>(
        &self,
        commitment: &Self::Commitment,
        transcript: &mut T,
    ) -> Result<(), AkitaError> {
        transcript.append(&commitment.digest);
        Ok(())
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
        _session_tag: &[u8; 32],
    ) -> Result<(), AkitaError> {
        if proof.z.len() != (1usize << nu_z) || proof.aux.len() != (1usize << nu_aux) {
            return Err(AkitaError::InvalidProof);
        }
        if hash_direct_commit(&proof.z, &proof.aux) != commitment.digest {
            return Err(AkitaError::InvalidProof);
        }
        let z_f: Vec<_> = proof.z.iter().copied().map(F::from_i32).collect();
        if multilinear_eval(&z_f, r_z) != Ok(v_z) {
            return Err(AkitaError::InvalidProof);
        }
        let aux_f: Vec<F> = proof
            .aux
            .iter()
            .map(|&d| F::from_i64(i64::from(d)))
            .collect();
        if multilinear_eval(&aux_f, r_aux) != Ok(v_aux) {
            return Err(AkitaError::InvalidProof);
        }
        Ok(())
    }
}

impl<B: jolt_field::Field, F: jolt_field::ExtField<B>> CompletionPcsProver<B, F> for DirectUnitPcs {
    type OpeningHint = DirectProof;

    fn commit_completion_groups(
        &self,
        mut z: Vec<i32>,
        mut aux: Vec<i8>,
        nu_z: usize,
        nu_aux: usize,
    ) -> Result<(Self::Commitment, Self::OpeningHint), AkitaError> {
        assert!(z.len() <= 1 << nu_z && aux.len() <= 1 << nu_aux);
        z.resize(1 << nu_z, 0);
        aux.resize(1 << nu_aux, 0);
        let digest = hash_direct_commit(&z, &aux);
        Ok((DirectCommit { digest }, DirectProof { z, aux }))
    }

    fn prove_opening(
        &self,
        _commitment: &Self::Commitment,
        hint: Self::OpeningHint,
        _r_z: &[F],
        _v_z: F,
        _r_aux: &[F],
        _v_aux: F,
        _tail: Option<TailSetupQueries<F>>,
        _session_tag: &[u8; 32],
    ) -> Result<Self::OpeningProof, AkitaError> {
        Ok(hint)
    }
}

#[test]
fn completion_sources_cover_signed_response_and_auxiliary_bounds() {
    let z = CompletionZ31::committed_source_contract().unwrap();
    let z30 = CompletionZ30::committed_source_contract().unwrap();
    let aux = CompletionAux2::committed_source_contract().unwrap();
    const CAP: i32 = (1 << 30) - 1;
    assert_eq!(z.decomposition().log_commit_bound, 31);
    assert_eq!(z30.decomposition().log_commit_bound, 30);
    assert_eq!(z30.class(), z.class());
    assert_eq!(z30.declared_bounds(), (Some(1 << 29), Some((1 << 29) - 1)));
    assert!(CompletionZ30::covers_response_box((1 << 29) - 1));
    assert!(!CompletionZ30::covers_response_box(1 << 29));
    assert!(!CompletionZ30::covers_response_box(CAP as u32));
    assert_eq!(z.declared_bounds().1, Some(CAP as u128));
    assert_eq!(aux.decomposition().log_commit_bound, 2);
    assert_eq!(z.class(), aux.class());

    let values = [
        0,
        1,
        -1,
        32767,
        32768,
        -32768,
        -32769,
        65535,
        65536,
        -65536,
        100_000_000,
        -100_000_000,
        CAP,
        -CAP,
    ];
    for &value in &values {
        assert_eq!(
            akita_zk_prover::field_from_i64_ct::<F>(i64::from(value)),
            F::from_i32(value)
        );
    }
    let projection = akita_projection::ProjectionPlan::select(10, 1 << 62, CAP as u64, 40).unwrap();
    let (_, squared_norm) = project_and_l2_sq_i32(&projection, [0; 32], &values).unwrap();
    assert_eq!(
        squared_norm,
        values
            .iter()
            .map(|&v| i64::from(v).pow(2) as u128)
            .sum::<u128>()
    );
    for outside in [CAP + 1, -CAP - 1] {
        assert!(project_and_l2_sq_i32(&projection, [0; 32], &[outside]).is_err());
    }
}

#[test]
fn full_sigma_plus_completion_roundtrip_and_succinct_weights_match_dense() {
    for (ring_dim, rank_p) in [(256, 3), (512, 2)] {
        check_completion::<F, F, Q128Profile, 128, 32, 16, 6, FIRST_MSG_SLICES>(
            ring_dim, rank_p, 16,
        );
    }
}

#[test]
fn q64_ext2_pad_only_completion_with_product_claims() {
    use jolt_field::{Ext2, Prime64Offset59};
    for alpha in [13, 16] {
        check_completion::<Prime64Offset59, Ext2<Prime64Offset59>, Q64Ext2Profile, 64, 64, 32, 4, 1>(
            256, 3, alpha,
        );
    }
}

fn check_completion<
    B,
    F,
    P,
    const D: usize,
    const D1: usize,
    const D2: usize,
    const N: usize,
    const S: usize,
>(
    ring_dim: usize,
    rank_p: usize,
    alpha: u32,
) where
    B: jolt_field::Field + jolt_field::CanonicalEncoding + spongefish::Encoding,
    F: jolt_field::ExtField<B>
        + jolt_field::Unreduced
        + jolt_transcript::ChallengeCodec
        + spongefish::Encoding
        + MatrixWeight<B>
        + jolt_field::Fold
        + 'static,
    P: AkitaZkProfile<Field = B, ExtField = F>,
    akita_transcript::ProverChannel: jolt_transcript::FieldTranscript<F>,
    for<'a> akita_transcript::VerifierChannel<'a>: jolt_transcript::FieldTranscript<F>,
{
    let mut layout = PadLayout::new(6, 2).unwrap();
    layout.operand_pads = vec![PadIndex(0), PadIndex(2)];
    let pad_setup =
        PadCommitmentSetup::<B, F, D1, D2, N>::for_layout([0x41u8; 32], ring_dim, rank_p, &layout)
            .unwrap();
    let first_msg_len = SigmaWitnessLayout::compute_first_msg_len(None, &pad_setup);
    let first_msg_setup =
        FirstMessageCommitSetup::<B, D, D1, D2, N, S>::new([0x42u8; 32], first_msg_len).unwrap();
    let wit_layout = SigmaWitnessLayout::compute(None, &pad_setup, &first_msg_setup).unwrap();

    let mut rng = ChaCha20Rng::from_seed([0x43u8; 32]);
    let mut p_tr = new_prover_channel(b"akita-zk-completion-unit");
    let (committed, pad_cm) = commit_pads(&pad_setup, &layout, &mut p_tr, &mut rng).unwrap();
    let pads = committed.pads();

    let x0 = F::from_base_fn(|k| B::from_u64(5 + k as u64));
    let x1 = F::from_u64(9);
    let x2 = F::from_u64(13);
    let x3 = F::from_u64(17);
    let x4 = F::from_u64(21);
    let m0 = x0 + pads[0];
    let m1 = x1 + pads[1];
    let m2 = x2 + pads[2];
    let m3 = x3 + pads[3];
    let m4 = x4 + pads[4];
    let m6 = (x0 + F::from_u64(2) * x1) + pads[6];
    let m7 = (x0 * x3 + x2 * x4) + pads[7];

    let mut relation = ResidualRelation::new(layout.clone(), 0);
    relation.affine.push(
        AffineRow::masked(m0, PadIndex(0))
            .add_scaled(&AffineRow::masked(m1, PadIndex(1)), F::from_u64(2))
            .add_scaled(&AffineRow::masked(m6, PadIndex(6)), -F::one()),
    );
    relation.products.push(ProductRow {
        first: ProductPair {
            x: ProductOperand::Masked(MaskedOperand {
                masked: m0,
                pad: PadIndex(0),
            }),
            y: AffineRow::masked(m3, PadIndex(3)),
        },
        rest: vec![ProductPair {
            x: ProductOperand::Masked(MaskedOperand {
                masked: m2,
                pad: PadIndex(2),
            }),
            y: AffineRow::masked(m4, PadIndex(4)),
        }],
        z: AffineRow::masked(m7, PadIndex(7)),
    });

    let s_priv_l2_sq = (wit_layout.n_priv as u128) * 64;
    let sigma_params =
        SigmaParams::from_bounds::<P>(wit_layout.n_priv, s_priv_l2_sq, 0, 0, f64::from(alpha))
            .unwrap();

    let mut sigma_out = prove_sigma(
        &relation,
        &pad_setup,
        committed.opening(),
        None,
        None,
        None,
        &first_msg_setup,
        &wit_layout,
        &sigma_params,
        &mut p_tr,
        &mut rng,
    )
    .expect("sigma prove");

    #[cfg(feature = "parallel")]
    {
        let rows = AffineRowLayout::compute(&wit_layout, true).unwrap();
        let eta: Vec<F> = (0..rows.b_row).map(|i| F::from_u64(i as u64 + 2)).collect();
        let prod_claims = ProdTerminalClaims {
            v_prod: F::from_u64(3),
            r_prod: &[F::from_u64(13)],
            v_u: F::from_u64(5),
            v_w: F::from_u64(7),
        };
        let batch = compute_affine_batch_weights(
            &wit_layout,
            &pad_setup,
            None,
            None,
            &pad_cm.payload,
            &sigma_out.message.cm_t_fm,
            &sigma_out.quadratic,
            &sigma_out.challenge,
            F::from_u64(11),
            Some(prod_claims),
            &eta,
            F::one(),
        )
        .unwrap();
        let weights = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    build_prover_linear_weights(
                        &batch,
                        &wit_layout,
                        &pad_setup,
                        None,
                        None,
                        &first_msg_setup,
                        &sigma_out.quadratic,
                        &sigma_out.challenge,
                    )
                    .unwrap()
                })
        };
        assert_eq!(weights(1), weights(4));
    }

    let (comp_proof, _timings) = prove_completion(
        &sigma_out,
        &pad_setup,
        &pad_cm.payload,
        None,
        None,
        &first_msg_setup,
        &wit_layout,
        &sigma_params,
        &DirectUnitPcs,
        &mut p_tr,
    )
    .expect("completion prove");

    // Replay full verification on verifier channel!
    let mut v_tr = new_verifier_channel(b"akita-zk-completion-unit", p_tr.narg_string());
    let _view = receive_pad_commitment(&pad_setup, &layout, pad_cm.clone(), &mut v_tr).unwrap();
    let v_sigma =
        verify_sigma_transcript(&relation, &pad_setup, false, &sigma_out.message, &mut v_tr)
            .expect("sigma verify");
    verify_completion(
        &v_sigma.quadratic,
        &v_sigma.challenge,
        &sigma_out.message.cm_t_fm,
        &pad_setup,
        &pad_cm.payload,
        None,
        None,
        &first_msg_setup,
        &wit_layout,
        &sigma_params,
        &DirectUnitPcs,
        &comp_proof,
        &mut v_tr,
    )
    .expect("completion verify must pass!");
    if F::DEGREE == 2 && alpha == 13 {
        // Flip a bit of the u component in each of E_0, E_1 and h. Even when
        // the prover recommits to the modified Aux, the fused identity fails.
        let start = wit_layout.f_res_inner_len + wit_layout.f_res_outer_len + wit_layout.f_pad_len;
        for ring in 0..3 {
            let bit = start + ring * CHALLENGE_RING_DIM * F::DEGREE + 1;
            sigma_out.aux[bit] = -1 - sigma_out.aux[bit];
            let mut tr = new_prover_channel(b"changed first-message extension coordinate");
            let result = prove_completion(
                &sigma_out,
                &pad_setup,
                &pad_cm.payload,
                None,
                None,
                &first_msg_setup,
                &wit_layout,
                &sigma_params,
                &DirectUnitPcs,
                &mut tr,
            );
            assert!(matches!(result, Err(AkitaError::InvalidInput(reason))
                if reason == "fused sumcheck round-0 polynomial does not match initial claim"));
            sigma_out.aux[bit] = -1 - sigma_out.aux[bit];
        }
    }
}
#[test]
fn succinct_residual_mle_adjoint_matches_dense_including_non_pow2_tail_rings() {
    let r_z: Vec<F> = (0..11).map(|i| F::from_u64(13 + i * 7)).collect();
    let eval_htl: Vec<F> = (0..10).map(|i| F::from_u64(3 + i * 5)).collect();
    let w_r64 =
        CyclotomicRing::<F, CHALLENGE_RING_DIM>::from_coefficients(core::array::from_fn(|t| {
            F::from_u64(101 + t as u64 * 3)
        }));
    let scale = F::from_u64(19);

    for d_a in [128usize, 256, 512] {
        let stride = d_a / CHALLENGE_RING_DIM;
        for w_k_len in [d_a, d_a + 1, d_a + 73, 2 * d_a + 127, 3 * d_a] {
            let padded = w_k_len.div_ceil(d_a) * d_a;
            let mut dense = vec![F::zero(); 1usize << r_z.len()];
            let mut rev_point = eval_htl.clone();
            rev_point.reverse();
            let eq_weights = eq_table_le(&rev_point);
            let scaled_w =
                CyclotomicRing::from_coefficients(w_r64.coefficients().map(|v| v * scale));
            for ring_idx in 0..padded / d_a {
                let ring_base = ring_idx * d_a;
                for r in 0..stride {
                    let mut beta = [F::zero(); CHALLENGE_RING_DIM];
                    let mut any = false;
                    for (t, beta_coeff) in beta.iter_mut().enumerate() {
                        let idx = ring_base + t * stride + r;
                        if idx < w_k_len && idx < eq_weights.len() {
                            *beta_coeff = eq_weights[idx];
                            any = true;
                        }
                    }
                    if any {
                        let prod = CyclotomicRing::from_coefficients(beta) * scaled_w;
                        for (t, &val) in prod.coefficients().iter().enumerate() {
                            dense[ring_base + t * stride + r] += val;
                        }
                    }
                }
            }
            let expected = multilinear_eval(&dense, &r_z).unwrap();
            let succinct =
                eval_residual_mle_adjoint_inner(d_a, w_k_len, &eval_htl, scale, w_r64, &r_z);
            assert_eq!(
                succinct, expected,
                "succinct residual MLE mismatch for d_a={d_a}, w_k_len={w_k_len}"
            );
        }
    }
}

#[test]
fn ct_g_violation_is_rejected_by_completion_verifier() {
    let mut layout = PadLayout::new(4, 1).unwrap();
    layout.operand_pads = vec![PadIndex(0)];
    let pad_setup = PadCommitmentSetup::<F>::for_layout([0x44u8; 32], 128, 2, &layout).unwrap();
    let first_msg_len = SigmaWitnessLayout::compute_first_msg_len(None, &pad_setup);
    let first_msg_setup = FirstMessageCommitSetup::<F, 128, 32, 16, 6, FIRST_MSG_SLICES>::new(
        [0x45u8; 32],
        first_msg_len,
    )
    .unwrap();
    let wit_layout = SigmaWitnessLayout::compute(None, &pad_setup, &first_msg_setup).unwrap();
    let s_priv_l2_sq = (wit_layout.n_priv as u128) * 64;
    let sigma_params =
        SigmaParams::from_bounds::<Q128Profile>(wit_layout.n_priv, s_priv_l2_sq, 0, 0, 16.0)
            .unwrap();

    let mut rng = ChaCha20Rng::from_seed([0x46u8; 32]);
    let mut p_tr = new_prover_channel(b"akita-zk-ct-g-tamper");
    let (pads, pad_cm) = commit_pads(&pad_setup, &layout, &mut p_tr, &mut rng).unwrap();
    let p = pads.pads();
    let mut relation = ResidualRelation::new(layout.clone(), 0);
    relation.affine.push(
        AffineRow::masked(p[0], PadIndex(0))
            .add_scaled(&AffineRow::masked(p[1], PadIndex(1)), -F::one()),
    );
    let mut sigma_out = prove_sigma(
        &relation,
        &pad_setup,
        pads.opening(),
        None,
        None,
        None,
        &first_msg_setup,
        &wit_layout,
        &sigma_params,
        &mut p_tr,
        &mut rng,
    )
    .unwrap();
    let (mut proof, _) = prove_completion(
        &sigma_out,
        &pad_setup,
        &pad_cm.payload,
        None,
        None,
        &first_msg_setup,
        &wit_layout,
        &sigma_params,
        &DirectUnitPcs,
        &mut p_tr,
    )
    .unwrap();
    let verify = |proof: &CompletionProof<_, _, _>| {
        let mut v_tr = new_verifier_channel(b"akita-zk-ct-g-tamper", p_tr.narg_string());
        receive_pad_commitment(&pad_setup, &layout, pad_cm.clone(), &mut v_tr).unwrap();
        let state =
            verify_sigma_transcript(&relation, &pad_setup, false, &sigma_out.message, &mut v_tr)
                .unwrap();
        verify_completion(
            &state.quadratic,
            &state.challenge,
            &sigma_out.message.cm_t_fm,
            &pad_setup,
            &pad_cm.payload,
            None,
            None,
            &first_msg_setup,
            &wit_layout,
            &sigma_params,
            &DirectUnitPcs,
            proof,
            &mut v_tr,
        )
    };
    verify(&proof).expect("honest proof");
    let g0_idx = wit_layout.pad_offset + pad_setup.params().mask_g_scalar_offset(0, 0);
    proof.opening_proof.z[g0_idx] += 1;
    assert!(matches!(verify(&proof), Err(AkitaError::InvalidProof)));

    // The changed response also fails the fused polynomial identity when the
    // prover commits to it and recomputes the projection.
    sigma_out.z[g0_idx] += 1;
    let mut bad_tr = new_prover_channel(b"akita-zk-ct-g-tamper");
    let res = prove_completion(
        &sigma_out,
        &pad_setup,
        &pad_cm.payload,
        None,
        None,
        &first_msg_setup,
        &wit_layout,
        &sigma_params,
        &DirectUnitPcs,
        &mut bad_tr,
    );
    assert!(matches!(
        res,
        Err(AkitaError::InvalidInput(message))
            if message == "fused sumcheck round-0 polynomial does not match initial claim"
    ));
}

fn multiblock_residual_geometry(
    d: usize,
    cols: usize,
    profile: akita_params::SisModulusProfileId,
) -> akita_params::zk::ResidualGeometry {
    use akita_params::sis::{SisTableDigest, DEFAULT_SIS_SECURITY_POLICY};
    use akita_params::zk::{AkitaZkConfig, ResidualGeometry};
    use akita_params::{
        BlockGeometry, CommitmentSliceCount, GadgetDigits, GroupCommitPhaseParams,
        InnerCommitMatrixParams, OuterCommitMatrixParams, PolynomialGroupLayout, RoleParams,
    };

    let policy = DEFAULT_SIS_SECURITY_POLICY;
    let inner = InnerCommitMatrixParams::new_unchecked(
        policy,
        SisTableDigest::CURRENT,
        profile,
        2,
        cols,
        8,
        d,
    );
    let outer = OuterCommitMatrixParams::new_unchecked(
        policy,
        SisTableDigest::CURRENT,
        profile,
        2,
        200,
        8,
        d,
    );
    ResidualGeometry {
        config: AkitaZkConfig::new(2, 7, 80, d).unwrap(),
        cut_level: 2,
        witness_log_basis: 4,
        profile: GroupCommitPhaseParams {
            version: GroupCommitPhaseParams::VERSION,
            group: PolynomialGroupLayout::new(10, 1),
            blocks: BlockGeometry::new(3 * cols * d, cols * d, 3),
            outer_slice_count: CommitmentSliceCount::ONE,
            inner: RoleParams::new(GadgetDigits::new(4, 1), inner),
            outer: RoleParams::new(GadgetDigits::new(4, 32), outer),
            blinding_cols: 8,
        },
        randomness_log_basis: 4,
        public_spans: Vec::new(),
    }
}

#[test]
fn fused_shared_matrix_scan_matches_individual_adjoints() {
    use akita_types::AkitaExpandedSetup;
    use akita_zk::{required_zk_shared_matrix_elements, PadCommitmentParams};

    for (d, cols) in [(128, 5), (256, 4), (512, 3)] {
        let geometry = multiblock_residual_geometry(d, cols, Q128Profile::MODULUS_PROFILE);
        let mut pads = PadLayout::new(5, 1).unwrap();
        pads.operand_pads = vec![PadIndex(0)];
        let params = PadCommitmentParams::new(
            akita_params::SisModulusProfileId::Q128Offset6A23801F,
            d,
            2,
            &pads,
        )
        .unwrap();
        let first_msg_len = SigmaWitnessLayout::required_v_len(Some(&geometry), &params).unwrap();
        let required =
            required_zk_shared_matrix_elements(Some(&geometry), &params, first_msg_len).unwrap();
        let seed = [0x52; 32];
        let expanded =
            Arc::new(AkitaExpandedSetup::<F>::derive_stream(seed.into(), required).unwrap());
        let residual =
            ResidualCommitmentSetup::new(geometry, Arc::clone(&expanded), 3 * cols * d - 5)
                .unwrap();
        let pad = PadCommitmentSetup::from_expanded(
            Arc::clone(&expanded),
            params,
            pads.operand_pads.clone(),
        )
        .unwrap();
        let first = FirstMessageCommitSetup::<_, 128, 32, 16, 6, FIRST_MSG_SLICES>::from_expanded(
            Arc::clone(&expanded),
            first_msg_len,
        )
        .unwrap();
        let mixed_first = FirstMessageCommitSetup::<_, 128, 32, 16, 6, FIRST_MSG_SLICES>::new(
            seed,
            first_msg_len,
        )
        .unwrap();
        let layout = SigmaWitnessLayout::compute(Some(&residual), &pad, &first).unwrap();
        let residual_commitment = ResidualCommitment {
            cm_u_res: vec![F::from_u64(7); COMPRESSION_D2],
            eval_point_htl: vec![F::from_u64(13); 10],
        };
        let quadratic = CompiledResidualQuadratic {
            ell: 0,
            rho_pow_bits: 0,
            product_pairs: Vec::new(),
            kappa_const: F::from_u64(19),
            total_pad_weights: vec![(PadIndex(1), F::from_u64(10))],
            total_witness_weight: F::from_u64(23),
            rho_scal_conj: CyclotomicRing::one(),
            scalarity_scales: vec![F::one()],
        };
        let challenge = SparseChallenge {
            positions: [1, 3].into_iter().collect(),
            coeffs: [1, -1].into_iter().collect(),
        };
        let rows = AffineRowLayout::compute(&layout, false).unwrap();
        let eta: Vec<_> = (0..rows.b_row).map(|i| F::from_u64(i as u64 + 3)).collect();
        let batch = compute_affine_batch_weights(
            &layout,
            &pad,
            Some(&residual),
            Some(&residual_commitment),
            &[F::from_u64(5); COMPRESSION_D2],
            &[F::from_u64(9); COMPRESSION_D2],
            &quadratic,
            &challenge,
            F::from_u64(11),
            None,
            &eta,
            F::one(),
        )
        .unwrap();
        let r_z: Vec<_> = (0..layout.n_z.next_power_of_two().trailing_zeros())
            .map(|i| F::from_u64(u64::from(i) + 17))
            .collect();
        let r_aux: Vec<_> = (0..layout.nu_aux)
            .map(|i| F::from_u64(i as u64 + 37))
            .collect();
        let eval = |first| {
            eval_verifier_linear_weights(
                &batch,
                &layout,
                &pad,
                Some(&residual),
                Some(&residual_commitment),
                first,
                &quadratic,
                &challenge,
                &r_z,
                &r_aux,
                None,
            )
            .unwrap()
        };
        assert!(eval_tail_matrix_terms(
            &batch,
            &layout,
            &pad,
            Some(&residual),
            &first,
            &r_z,
            &r_aux
        )
        .unwrap()
        .is_some());
        assert!(eval_tail_matrix_terms(
            &batch,
            &layout,
            &pad,
            Some(&residual),
            &mixed_first,
            &r_z,
            &r_aux
        )
        .unwrap()
        .is_none());
        assert_eq!(eval(&first), eval(&mixed_first), "d = {d}");
    }
}

#[test]
fn verify_completion_with_mixed_residual_and_pad_ring_dimensions() {
    use akita_types::AkitaExpandedSetup;
    use akita_zk::{required_zk_shared_matrix_elements, PadCommitmentParams, ResidualWitness};
    use zeroize::Zeroizing;

    let geometry = multiblock_residual_geometry(256, 16, Q128Profile::MODULUS_PROFILE);
    let pads = PadLayout::new(1, 0).unwrap();
    let params = PadCommitmentParams::new(
        akita_params::SisModulusProfileId::Q128Offset6A23801F,
        128,
        2,
        &pads,
    )
    .unwrap();
    let first_msg_len = SigmaWitnessLayout::required_v_len(Some(&geometry), &params).unwrap();
    let required =
        required_zk_shared_matrix_elements(Some(&geometry), &params, first_msg_len).unwrap();
    let expanded =
        Arc::new(AkitaExpandedSetup::derive_stream([0x66; 32].into(), required).unwrap());
    let residual = ResidualCommitmentSetup::new(geometry, Arc::clone(&expanded), 1024).unwrap();
    assert!(residual.live_blocks() > 1);
    assert!(residual.inner_rank() * residual.block_width() >= 32);
    let pad = PadCommitmentSetup::from_expanded(Arc::clone(&expanded), params, Vec::new()).unwrap();
    let first = FirstMessageCommitSetup::<_, 128, 32, 16, 6, FIRST_MSG_SLICES>::from_expanded(
        expanded,
        first_msg_len,
    )
    .unwrap();
    let layout = SigmaWitnessLayout::compute(Some(&residual), &pad, &first).unwrap();

    let compression = residual.u_res_compression();
    let residual_cm = ResidualCommitment {
        cm_u_res: vec![F::zero(); COMPRESSION_D2],
        eval_point_htl: vec![F::from_u64(7); 10],
    };
    let residual_witness = ResidualWitness {
        w_k: Zeroizing::new(vec![0; residual.w_k_len()]),
        t_hat_res: Zeroizing::new(vec![0; residual.t_hat_res_len()]),
        r_res: Zeroizing::new(vec![0; residual.r_res_len()]),
        u_res_raw: vec![F::zero(); residual.outer_rank() * residual.ring_dim()],
        u_res_compression_witness: Zeroizing::new(vec![
            0;
            compression.xi1_len()
                + compression.xi2_len()
        ]),
    };

    let domain = b"akita-zk-completion-mixed-ring";
    let mut rng = ChaCha20Rng::from_seed([0x67; 32]);
    let mut p_tr = new_prover_channel(domain);
    let (committed, pad_cm) = commit_pads(&pad, &pads, &mut p_tr, &mut rng).unwrap();
    let mut relation = ResidualRelation::new(pads.clone(), 1);
    relation
        .affine
        .push(AffineRow::masked(committed.pads()[0], PadIndex(0)));
    let sigma_params = SigmaParams::from_bounds::<Q128Profile>(
        layout.n_priv,
        layout.n_priv as u128 * 64,
        0,
        0,
        16.0,
    )
    .unwrap();
    let sigma_out = prove_sigma(
        &relation,
        &pad,
        committed.opening(),
        Some(&residual),
        Some(&residual_cm),
        Some(&residual_witness),
        &first,
        &layout,
        &sigma_params,
        &mut p_tr,
        &mut rng,
    )
    .unwrap();
    let (proof, _) = prove_completion(
        &sigma_out,
        &pad,
        &pad_cm.payload,
        Some(&residual),
        Some(&residual_cm),
        &first,
        &layout,
        &sigma_params,
        &DirectUnitPcs,
        &mut p_tr,
    )
    .unwrap();

    let mut v_tr = new_verifier_channel(domain, p_tr.narg_string());
    receive_pad_commitment(&pad, &pads, pad_cm.clone(), &mut v_tr).unwrap();
    let sigma =
        verify_sigma_transcript(&relation, &pad, true, &sigma_out.message, &mut v_tr).unwrap();
    verify_completion(
        &sigma.quadratic,
        &sigma.challenge,
        &sigma_out.message.cm_t_fm,
        &pad,
        &pad_cm.payload,
        Some(&residual),
        Some(&residual_cm),
        &first,
        &layout,
        &sigma_params,
        &DirectUnitPcs,
        &proof,
        &mut v_tr,
    )
    .unwrap();
}

#[test]
fn offloaded_tail_matches_shared_scan_q128_and_ext2() {
    use jolt_field::{Ext2, Prime64Offset59};
    check_tail_queries::<F, F, 128, 32, 16, 6, 8>(Q128Profile::MODULUS_PROFILE);
    check_tail_queries::<Prime64Offset59, Ext2<Prime64Offset59>, 64, 64, 32, 4, 8>(
        Q64Ext2Profile::MODULUS_PROFILE,
    );
}

fn check_tail_queries<
    B,
    E,
    const D: usize,
    const D1: usize,
    const D2: usize,
    const N: usize,
    const S: usize,
>(
    profile: akita_params::SisModulusProfileId,
) where
    B: jolt_field::Field
        + jolt_field::CanonicalEncoding
        + akita_serialization::AkitaSerialize
        + akita_serialization::Valid,
    E: akita_types::FpExtEncoding<B> + MatrixWeight<B> + jolt_field::MulBaseUnreduced<B>,
{
    use akita_prover::backend::SetupBatchBackend;
    use akita_types::{
        setup_claims::{SetupBatchMemory, SetupPolynomialId},
        AkitaExpandedSetup,
    };
    use rand_core::RngCore;
    let geometry = multiblock_residual_geometry(256, 4, profile);
    let mut pads = PadLayout::new(5, 1).unwrap();
    pads.operand_pads = vec![PadIndex(0)];
    let params = PadCommitmentParams::new(profile, 256, 3, &pads).unwrap();
    let len = SigmaWitnessLayout::required_v_len(Some(&geometry), &params).unwrap();
    let domain = required_zk_shared_matrix_elements(Some(&geometry), &params, len)
        .unwrap()
        .next_power_of_two();
    let expanded =
        Arc::new(AkitaExpandedSetup::<B>::derive_stream([42; 32].into(), domain).unwrap());
    let residual =
        ResidualCommitmentSetup::new(geometry, expanded.clone(), 3 * 4 * 256 - 5).unwrap();
    let pad =
        PadCommitmentSetup::from_expanded(expanded.clone(), params, pads.operand_pads).unwrap();
    let first = FirstMessageCommitSetup::<_, D, D1, D2, N, S>::from_expanded(expanded.clone(), len)
        .unwrap();
    let layout = SigmaWitnessLayout::compute(Some(&residual), &pad, &first).unwrap();
    let rows = AffineRowLayout::compute(&layout, false).unwrap();
    let polynomial = SetupPolynomialId::new::<B, E>(&expanded, domain).unwrap();
    let backend = akita_cpu_backend::CpuBackend::<B, E>::new(expanded).unwrap();
    let quadratic = CompiledResidualQuadratic {
        ell: 0,
        rho_pow_bits: 0,
        product_pairs: vec![],
        kappa_const: E::zero(),
        total_pad_weights: vec![],
        total_witness_weight: E::one(),
        rho_scal_conj: CyclotomicRing::one(),
        scalarity_scales: vec![],
    };
    let challenge = SparseChallenge {
        positions: [1, 3].into_iter().collect(),
        coeffs: [1, -1].into_iter().collect(),
    };
    let mut rng = ChaCha20Rng::from_seed([29; 32]);
    for _ in 0..3 {
        let mut random = || {
            let a = rng.next_u64();
            let b = rng.next_u64();
            E::from_base_fn(|i| B::from_u64(if i == 0 { a } else { b }))
        };
        let eta: Vec<_> = (0..rows.b_row).map(|_| random()).collect();
        let rz: Vec<_> = (0..layout.n_z.next_power_of_two().trailing_zeros())
            .map(|_| random())
            .collect();
        let ra: Vec<_> = (0..layout.nu_aux).map(|_| random()).collect();
        let batch = compute_affine_batch_weights(
            &layout,
            &pad,
            Some(&residual),
            None,
            &[B::one(); D2],
            &[B::one(); D2],
            &quadratic,
            &challenge,
            random(),
            None,
            &eta,
            E::one(),
        )
        .unwrap();
        let (z, aux) =
            eval_tail_matrix_terms(&batch, &layout, &pad, Some(&residual), &first, &rz, &ra)
                .unwrap()
                .unwrap();
        let queries = TailSetupQueries::new(
            polynomial.clone(),
            &batch,
            &layout,
            &pad,
            Some(&residual),
            &first,
            &rz,
            &ra,
        )
        .unwrap();
        for (query, expected) in queries.queries.iter().zip([z, aux]) {
            let (value, _) = backend
                .prepare_setup_query(
                    &polynomial,
                    query,
                    queries.coefficient_len,
                    SetupBatchMemory::Retain,
                )
                .unwrap();
            assert_eq!(value, expected);
        }
    }
}

#[test]
fn rectangular_setup_query_checks_both_index_domains() {
    use akita_algebra::offset_eq::{EqPairTensorAxis, EqPairTensorFamily};
    use akita_types::{
        setup_claims::{SetupPolynomialId, SetupQuery},
        AkitaExpandedSetup,
    };

    let setup = AkitaExpandedSetup::<F>::derive_stream([42; 32].into(), 256).unwrap();
    let polynomial = SetupPolynomialId::new::<F, F>(&setup, 256).unwrap();
    let rectangle = |d, left_offset, right_offset, stride| {
        let family = EqPairTensorFamily {
            left_offset,
            right_offset,
            scalar: F::one(),
            axes: vec![EqPairTensorAxis::unit(2, stride, 1)],
        };
        SetupQuery::from_rectangles(
            &polynomial,
            vec![(vec![F::one(); d], vec![F::one(); 3], vec![family])],
        )
    };
    assert!(rectangle(16, 13, 6, 2).is_ok());
    assert!(rectangle(15, 13, 6, 2).is_err());
    assert!(rectangle(16, 14, 6, 2).is_err());
    assert!(rectangle(16, 13, 7, 2).is_err());
    assert!(rectangle(16, 13, 6, usize::MAX).is_err());
}

/// Length-prefixed SHAKE256 digest of `parts`, in hex.
fn whiteout_tail_gate_hex(parts: &[&[u8]]) -> String {
    use shake::digest::{ExtendableOutput, Update, XofReader};
    use std::fmt::Write as _;
    let mut h = shake::Shake256::default();
    h.update(b"whiteout-tail-gate-v1");
    for part in parts {
        h.update(&(part.len() as u64).to_le_bytes());
        h.update(part);
    }
    let mut out = [0u8; 32];
    h.finalize_xof().read(&mut out);
    let mut hex = String::with_capacity(64);
    for byte in out {
        write!(hex, "{byte:02x}").unwrap();
    }
    hex
}

/// One seeded pad-only sigma proof and its completion, at sizes above every
/// parallel threshold of the prover tail, verified and then digested whole.
/// Returns the full digest, the wire digest, the digested byte count and the
/// attempt count.
fn whiteout_tail_gate_run(seed: [u8; 32]) -> (String, String, usize, usize) {
    const OPERANDS: usize = 16;
    const TERMS: usize = 16;
    const PAIRS_PER_ROW: usize = 4;
    const DOMAIN: &[u8] = b"akita-zk-whiteout-tail-gate";
    let base = OPERANDS + OPERANDS * TERMS;
    let rows = OPERANDS / PAIRS_PER_ROW;

    let mut layout = PadLayout::new(base, rows + 1).unwrap();
    layout.operand_pads = (0..OPERANDS).map(PadIndex).collect();
    let pad_setup = PadCommitmentSetup::<F>::for_layout([0x51u8; 32], 256, 3, &layout).unwrap();
    let first_msg_len = SigmaWitnessLayout::compute_first_msg_len(None, &pad_setup);
    let first_msg_setup = FirstMessageCommitSetup::<F, 128, 32, 16, 6, FIRST_MSG_SLICES>::new(
        [0x52u8; 32],
        first_msg_len,
    )
    .unwrap();
    let wit_layout = SigmaWitnessLayout::compute(None, &pad_setup, &first_msg_setup).unwrap();
    let s_priv_l2_sq = (wit_layout.n_priv as u128) * 64;
    let sigma_params =
        SigmaParams::from_bounds::<Q128Profile>(wit_layout.n_priv, s_priv_l2_sq, 0, 0, 16.0)
            .unwrap();

    // Public sizes: each must sit above the threshold of the path it gates.
    let pad_params = pad_setup.params();
    assert!(wit_layout.n_z >= 1 << 15, "n_z = {}", wit_layout.n_z);
    println!(
        "WHITEOUT_TAIL_GATE sizes n_z={} n_aux={} pad_len={}",
        wit_layout.n_z, wit_layout.n_aux, wit_layout.pad_len,
    );
    assert!(wit_layout.pad_len >= 32 * pad_params.ring_dim);
    assert!(pad_params.pad_ring_cols * pad_params.stride_to_r64() >= 64);
    assert!(pad_params.num_operand_pads >= 8);

    let mut rng = ChaCha20Rng::from_seed(seed);
    let mut p_tr = new_prover_channel(DOMAIN);
    let (committed, pad_cm) = commit_pads(&pad_setup, &layout, &mut p_tr, &mut rng).unwrap();
    let pads = committed.pads();

    let x_val = |j: usize| F::from_u64(1000 + j as u64);
    let a_val = |j: usize, k: usize| F::from_u64(3 + (j * TERMS + k) as u64);
    let scale = |k: usize| F::from_u64(k as u64 + 1);
    let term_pad = |j: usize, k: usize| OPERANDS + j * TERMS + k;
    let term = |j: usize, k: usize| {
        let pad = term_pad(j, k);
        AffineRow::masked(a_val(j, k) + pads[pad], PadIndex(pad))
    };
    let y_val = |j: usize| (0..TERMS).fold(F::zero(), |acc, k| acc + scale(k) * a_val(j, k));
    let y_row =
        |j: usize| (1..TERMS).fold(term(j, 0), |row, k| row.add_scaled(&term(j, k), scale(k)));
    let pair = |j: usize| ProductPair {
        x: ProductOperand::Masked(MaskedOperand {
            masked: x_val(j) + pads[j],
            pad: PadIndex(j),
        }),
        y: y_row(j),
    };

    let mut relation = ResidualRelation::new(layout.clone(), 0);
    // One wide affine row: every product term pad, less their committed total.
    let mut total = F::zero();
    let mut wide = AffineRow::constant(F::zero());
    for j in 0..OPERANDS {
        for k in 0..TERMS {
            total += a_val(j, k);
            wide = wide.add_scaled(&term(j, k), F::one());
        }
    }
    let total_pad = base + rows;
    relation.affine.push(wide.add_scaled(
        &AffineRow::masked(total + pads[total_pad], PadIndex(total_pad)),
        -F::one(),
    ));
    for row in 0..rows {
        let first = row * PAIRS_PER_ROW;
        let z_val =
            (first..first + PAIRS_PER_ROW).fold(F::zero(), |acc, j| acc + x_val(j) * y_val(j));
        let z_pad = base + row;
        relation.products.push(ProductRow {
            first: pair(first),
            rest: (first + 1..first + PAIRS_PER_ROW).map(&pair).collect(),
            z: AffineRow::masked(z_val + pads[z_pad], PadIndex(z_pad)),
        });
    }

    let sigma_out = prove_sigma(
        &relation,
        &pad_setup,
        committed.opening(),
        None,
        None,
        None,
        &first_msg_setup,
        &wit_layout,
        &sigma_params,
        &mut p_tr,
        &mut rng,
    )
    .expect("sigma prove");
    let (comp_proof, _timings) = prove_completion(
        &sigma_out,
        &pad_setup,
        &pad_cm.payload,
        None,
        None,
        &first_msg_setup,
        &wit_layout,
        &sigma_params,
        &DirectUnitPcs,
        &mut p_tr,
    )
    .expect("completion prove");

    // A digest of a proof the verifier rejects would gate nothing.
    let mut v_tr = new_verifier_channel(DOMAIN, p_tr.narg_string());
    let _view = receive_pad_commitment(&pad_setup, &layout, pad_cm.clone(), &mut v_tr).unwrap();
    let v_sigma =
        verify_sigma_transcript(&relation, &pad_setup, false, &sigma_out.message, &mut v_tr)
            .expect("sigma verify");
    verify_completion(
        &v_sigma.quadratic,
        &v_sigma.challenge,
        &sigma_out.message.cm_t_fm,
        &pad_setup,
        &pad_cm.payload,
        None,
        None,
        &first_msg_setup,
        &wit_layout,
        &sigma_params,
        &DirectUnitPcs,
        &comp_proof,
        &mut v_tr,
    )
    .expect("completion verify");

    // The transcript bytes, the sigma message, the quotient, the first-message
    // witness and the whole completion proof. The stub opening proof carries
    // the response z and the auxiliary witness in full, so both are covered.
    let narg = p_tr.narg_string();
    let message = format!("{:?}", sigma_out.message);
    let theta = format!("{:?}", sigma_out.theta);
    let first_msg = format!("{:?}", sigma_out.first_msg);
    let completion = format!("{comp_proof:?}");
    let full = whiteout_tail_gate_hex(&[
        narg,
        message.as_bytes(),
        theta.as_bytes(),
        first_msg.as_bytes(),
        completion.as_bytes(),
    ]);
    // Integers and transcript bytes only: independent of how a field element
    // prints, so it separates a real change from a change of representation.
    let z_bytes: Vec<u8> = comp_proof
        .opening_proof
        .z
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let aux_bytes: Vec<u8> = comp_proof
        .opening_proof
        .aux
        .iter()
        .map(|&v| v as u8)
        .collect();
    let wire = whiteout_tail_gate_hex(&[narg, &z_bytes, &aux_bytes]);
    let digested = narg.len() + message.len() + theta.len() + first_msg.len() + completion.len();
    (full, wire, digested, sigma_out.attempts_used)
}

/// Byte gate for prover-tail changes that must leave proofs unchanged. Run it
/// on the two source trees with the same `RAYON_NUM_THREADS` and compare the
/// printed line; with `WHITEOUT_TAIL_GATE_DIGEST` set it asserts the digest.
#[test]
fn whiteout_tail_seeded_byte_gate() {
    let first = whiteout_tail_gate_run([0x53u8; 32]);
    let second = whiteout_tail_gate_run([0x53u8; 32]);
    assert_eq!(first, second, "same seed must give the same proof bytes");
    println!(
        "WHITEOUT_TAIL_GATE digest={} wire={} bytes={} attempts={} threads={}",
        first.0,
        first.1,
        first.2,
        first.3,
        rayon::current_num_threads(),
    );
    if let Ok(expected) = std::env::var("WHITEOUT_TAIL_GATE_DIGEST") {
        assert_eq!(first.0, expected.trim(), "prover tail bytes changed");
    }
}

/// One seeded sigma proof and completion on the residual branch (mixed
/// residual and pad ring dimensions), verified and then digested whole. Same
/// layout and parameters as
/// `verify_completion_with_mixed_residual_and_pad_ring_dimensions`.
/// Returns the full digest, the wire digest, the digested byte count and the
/// attempt count.
fn whiteout_tail_residual_gate_run(seed: [u8; 32]) -> (String, String, usize, usize) {
    use akita_types::AkitaExpandedSetup;
    use akita_zk::{required_zk_shared_matrix_elements, PadCommitmentParams, ResidualWitness};
    use zeroize::Zeroizing;

    const DOMAIN: &[u8] = b"akita-zk-whiteout-tail-residual-gate";

    let geometry = multiblock_residual_geometry(256, 16, Q128Profile::MODULUS_PROFILE);
    let pads = PadLayout::new(1, 0).unwrap();
    let params = PadCommitmentParams::new(
        akita_params::SisModulusProfileId::Q128Offset6A23801F,
        128,
        2,
        &pads,
    )
    .unwrap();
    let first_msg_len = SigmaWitnessLayout::required_v_len(Some(&geometry), &params).unwrap();
    let required =
        required_zk_shared_matrix_elements(Some(&geometry), &params, first_msg_len).unwrap();
    let expanded =
        Arc::new(AkitaExpandedSetup::derive_stream([0x68; 32].into(), required).unwrap());
    let residual = ResidualCommitmentSetup::new(geometry, Arc::clone(&expanded), 1024).unwrap();
    let pad = PadCommitmentSetup::from_expanded(Arc::clone(&expanded), params, Vec::new()).unwrap();
    let first = FirstMessageCommitSetup::<_, 128, 32, 16, 6, FIRST_MSG_SLICES>::from_expanded(
        expanded,
        first_msg_len,
    )
    .unwrap();
    let layout = SigmaWitnessLayout::compute(Some(&residual), &pad, &first).unwrap();
    println!(
        "WHITEOUT_TAIL_RESIDUAL_GATE sizes n_z={} n_aux={} pad_len={}",
        layout.n_z, layout.n_aux, layout.pad_len,
    );

    let compression = residual.u_res_compression();
    let residual_cm = ResidualCommitment {
        cm_u_res: vec![F::zero(); COMPRESSION_D2],
        eval_point_htl: vec![F::from_u64(7); 10],
    };
    let residual_witness = ResidualWitness {
        w_k: Zeroizing::new(vec![0; residual.w_k_len()]),
        t_hat_res: Zeroizing::new(vec![0; residual.t_hat_res_len()]),
        r_res: Zeroizing::new(vec![0; residual.r_res_len()]),
        u_res_raw: vec![F::zero(); residual.outer_rank() * residual.ring_dim()],
        u_res_compression_witness: Zeroizing::new(vec![
            0;
            compression.xi1_len()
                + compression.xi2_len()
        ]),
    };

    let mut rng = ChaCha20Rng::from_seed(seed);
    let mut p_tr = new_prover_channel(DOMAIN);
    let (committed, pad_cm) = commit_pads(&pad, &pads, &mut p_tr, &mut rng).unwrap();
    let mut relation = ResidualRelation::new(pads.clone(), 1);
    relation
        .affine
        .push(AffineRow::masked(committed.pads()[0], PadIndex(0)));
    let sigma_params = SigmaParams::from_bounds::<Q128Profile>(
        layout.n_priv,
        layout.n_priv as u128 * 64,
        0,
        0,
        16.0,
    )
    .unwrap();
    let sigma_out = prove_sigma(
        &relation,
        &pad,
        committed.opening(),
        Some(&residual),
        Some(&residual_cm),
        Some(&residual_witness),
        &first,
        &layout,
        &sigma_params,
        &mut p_tr,
        &mut rng,
    )
    .expect("sigma prove");
    let (comp_proof, _timings) = prove_completion(
        &sigma_out,
        &pad,
        &pad_cm.payload,
        Some(&residual),
        Some(&residual_cm),
        &first,
        &layout,
        &sigma_params,
        &DirectUnitPcs,
        &mut p_tr,
    )
    .expect("completion prove");

    // A digest of a proof the verifier rejects would gate nothing.
    let mut v_tr = new_verifier_channel(DOMAIN, p_tr.narg_string());
    receive_pad_commitment(&pad, &pads, pad_cm.clone(), &mut v_tr).unwrap();
    let v_sigma = verify_sigma_transcript(&relation, &pad, true, &sigma_out.message, &mut v_tr)
        .expect("sigma verify");
    verify_completion(
        &v_sigma.quadratic,
        &v_sigma.challenge,
        &sigma_out.message.cm_t_fm,
        &pad,
        &pad_cm.payload,
        Some(&residual),
        Some(&residual_cm),
        &first,
        &layout,
        &sigma_params,
        &DirectUnitPcs,
        &comp_proof,
        &mut v_tr,
    )
    .expect("completion verify");

    let narg = p_tr.narg_string();
    let message = format!("{:?}", sigma_out.message);
    let theta = format!("{:?}", sigma_out.theta);
    let first_msg = format!("{:?}", sigma_out.first_msg);
    let completion = format!("{comp_proof:?}");
    let full = whiteout_tail_gate_hex(&[
        narg,
        message.as_bytes(),
        theta.as_bytes(),
        first_msg.as_bytes(),
        completion.as_bytes(),
    ]);
    let z_bytes: Vec<u8> = comp_proof
        .opening_proof
        .z
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let aux_bytes: Vec<u8> = comp_proof
        .opening_proof
        .aux
        .iter()
        .map(|&v| v as u8)
        .collect();
    let wire = whiteout_tail_gate_hex(&[narg, &z_bytes, &aux_bytes]);
    let digested = narg.len() + message.len() + theta.len() + first_msg.len() + completion.len();
    (full, wire, digested, sigma_out.attempts_used)
}

/// Byte gate for the residual branch of the default tail. Run it on the base
/// tree and on the patched tree with the same `RAYON_NUM_THREADS` and compare
/// the printed line; with `WHITEOUT_TAIL_RESIDUAL_GATE_DIGEST` set it asserts
/// the digest.
#[test]
fn whiteout_tail_residual_seeded_byte_gate() {
    let first = whiteout_tail_residual_gate_run([0x69u8; 32]);
    let second = whiteout_tail_residual_gate_run([0x69u8; 32]);
    assert_eq!(first, second, "same seed must give the same proof bytes");
    println!(
        "WHITEOUT_TAIL_RESIDUAL_GATE digest={} wire={} bytes={} attempts={} threads={}",
        first.0,
        first.1,
        first.2,
        first.3,
        rayon::current_num_threads(),
    );
    if let Ok(expected) = std::env::var("WHITEOUT_TAIL_RESIDUAL_GATE_DIGEST") {
        assert_eq!(first.0, expected.trim(), "residual tail bytes changed");
    }
}
