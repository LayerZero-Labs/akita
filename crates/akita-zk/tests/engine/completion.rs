use akita_algebra::poly::multilinear_eval;
use akita_algebra::CyclotomicRing;
use akita_config::CommitmentConfig;
use akita_error::AkitaError;
use akita_projection::Projection;
use akita_transcript::{new_prover_channel, new_verifier_channel};
// These tests drive the engine crates directly, below the `akita-zk` surface.
use akita_zk_common::completion::adjoint::eval_residual_mle_adjoint_inner;
use akita_zk_common::completion::weights::*;
use akita_zk_common::*;
use akita_zk_prover::*;
use akita_zk_verifier::*;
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

// The proof carries z as `i32`, so every signed 32-bit response fits.
impl CompletionZWidth for DirectUnitPcs {
    fn completion_z_width(&self) -> Option<u32> {
        Some(32)
    }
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
    type Verifier = Self;
    type OpeningHint = DirectProof;

    fn as_verifier(&self) -> &Self {
        self
    }

    fn commit_completion_groups(
        &self,
        z: SharedCompletionCoordinates<i32>,
        aux: SharedCompletionCoordinates<i8>,
        nu_z: usize,
        nu_aux: usize,
    ) -> Result<(DirectCommit, Self::OpeningHint), AkitaError> {
        let (mut z, mut aux) = (z.to_vec(), aux.to_vec());
        assert!(z.len() <= 1 << nu_z && aux.len() <= 1 << nu_aux);
        z.resize(1 << nu_z, 0);
        aux.resize(1 << nu_aux, 0);
        let digest = hash_direct_commit(&z, &aux);
        Ok((DirectCommit { digest }, DirectProof { z, aux }))
    }

    fn prove_opening(
        &self,
        _commitment: &DirectCommit,
        hint: Self::OpeningHint,
        _r_z: &[F],
        _v_z: F,
        _r_aux: &[F],
        _v_aux: F,
        _tail: Option<TailSetupQueries<F>>,
        _session_tag: &[u8; 32],
    ) -> Result<DirectProof, AkitaError> {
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
            akita_algebra::lift_ct::<F>(i64::from(value)),
            F::from_i32(value)
        );
    }
    let plan = akita_projection::ProjectionPlan::select(10, 1 << 62, CAP as u64, 40).unwrap();
    let projection = Projection::sample(plan, [0; 32]);
    let (_, squared_norm) = projection.project_and_l2_sq_i32(&values).unwrap();
    assert_eq!(
        squared_norm,
        values
            .iter()
            .map(|&v| i64::from(v).pow(2) as u128)
            .sum::<u128>()
    );
    for outside in [CAP + 1, -CAP - 1] {
        assert!(projection.project_and_l2_sq_i32(&[outside]).is_err());
    }
}

#[test]
fn full_sigma_plus_completion_roundtrip_and_succinct_weights_match_dense() {
    for ring_dim in [256, 512] {
        check_completion::<F, F, Q128Profile, 128, 32, 16, 6, { Q128Profile::FIRST_MSG_SLICES }>(
            ring_dim,
        );
    }
}

#[test]
fn q64_ext2_pad_only_completion_with_product_claims() {
    use jolt_field::{Ext2, Prime64Offset59};
    check_completion::<
        Prime64Offset59,
        Ext2<Prime64Offset59>,
        Q64Ext2Profile,
        64,
        64,
        32,
        4,
        { Q64Ext2Profile::FIRST_MSG_SLICES },
    >(256);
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
) where
    B: jolt_field::Field + jolt_field::CanonicalEncoding + spongefish::Encoding,
    F: akita_types::FpExtEncoding<B>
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
    let pad_params = PadCommitmentParams::new(P::MODULUS_PROFILE, ring_dim, 6, &layout).unwrap();
    let setup = ProfileSetup::<B, F, (), D, D1, D2, N, S>::new_verifier_only(
        [0x41u8; 32].into(),
        pad_params,
        &layout,
        None,
        (),
    )
    .unwrap();
    let (pad_setup, first_msg_setup) = (setup.pad_setup(), setup.first_msg_setup());
    let (wit_layout, sigma_params) = (setup.layout(), setup.sigma_params());

    let mut rng = ChaCha20Rng::from_seed([0x43u8; 32]);
    let mut p_tr = new_prover_channel(b"akita-zk-completion-unit");
    let (committed, pad_cm) = commit_pads(pad_setup, &layout, &mut p_tr, &mut rng).unwrap();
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

    let mut sigma_out = prove_sigma(
        &relation,
        pad_setup,
        committed.opening(),
        None,
        None,
        None,
        first_msg_setup,
        wit_layout,
        sigma_params,
        &mut p_tr,
        &mut rng,
    )
    .expect("sigma prove");
    #[cfg(feature = "profiling")]
    assert!(sigma_out.timings.attempts >= 1);

    #[cfg(feature = "parallel")]
    {
        let rows = AffineRowLayout::compute(wit_layout, true).unwrap();
        let eta: Vec<F> = (0..rows.b_row).map(|i| F::from_u64(i as u64 + 2)).collect();
        let prod_claims = ProdTerminalClaims {
            v_prod: F::from_u64(3),
            r_prod: &[F::from_u64(13)],
            v_u: F::from_u64(5),
            v_w: F::from_u64(7),
        };
        let batch = compute_affine_batch_weights(
            wit_layout,
            first_msg_setup,
            pad_setup,
            None,
            None,
            &pad_cm.payload,
            &sigma_out.message.cm_t_fm,
            &sigma_out.quadratic,
            &sigma_out.lift,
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
                        wit_layout,
                        pad_setup,
                        None,
                        None,
                        first_msg_setup,
                        &sigma_out.quadratic,
                        &sigma_out.lift,
                    )
                    .unwrap()
                })
        };
        assert_eq!(weights(1), weights(4));
    }

    let comp_proof = prove_completion(
        &sigma_out,
        pad_setup,
        &pad_cm.payload,
        None,
        None,
        first_msg_setup,
        wit_layout,
        sigma_params,
        &DirectUnitPcs,
        &mut p_tr,
    )
    .expect("completion prove");

    // Replay the pad and Sigma transcript once for all completion checks.
    let mut v_tr = new_verifier_channel(b"akita-zk-completion-unit", p_tr.narg_string());
    let _view = receive_pad_commitment(pad_setup, &layout, pad_cm.clone(), &mut v_tr).unwrap();
    let v_sigma = verify_sigma_transcript(
        &relation,
        pad_setup,
        sigma_params,
        &pad_cm.payload,
        None,
        &sigma_out.message,
        &mut v_tr,
    )
    .expect("sigma verify");
    // A rejected layout must leave this same verifier channel ready for the honest replay.
    let mut verify = |candidate: &SigmaWitnessLayout| {
        verify_completion(
            &v_sigma.quadratic,
            &v_sigma.lift,
            &sigma_out.message.cm_t_fm,
            pad_setup,
            &pad_cm.payload,
            None,
            None,
            first_msg_setup,
            candidate,
            sigma_params,
            &DirectUnitPcs,
            &comp_proof,
            &mut v_tr,
        )
    };
    let mut short_message = wit_layout.clone();
    short_message.first_msg_len = 0;
    assert!(matches!(
        verify(&short_message),
        Err(AkitaError::InvalidSetup(_))
    ));
    let mut oversized_aux = wit_layout.clone();
    oversized_aux.nu_aux = usize::MAX;
    assert!(matches!(
        verify(&oversized_aux),
        Err(AkitaError::InvalidSetup(_))
    ));
    verify(wit_layout).expect("completion verify must pass");
    if F::DEGREE == 2 {
        // Flip a bit of the u component in each of E_0, E_1 and h. Even when
        // the prover recommits to the modified Aux, the fused identity fails.
        let start = wit_layout.f_res_inner_len + wit_layout.f_res_outer_len + wit_layout.f_pad_len;
        for ring in 0..3 {
            let bit = start + ring * CHALLENGE_RING_DIM * F::DEGREE + 1;
            sigma_out.aux[bit] = -1 - sigma_out.aux[bit];
            let mut tr = new_prover_channel(b"changed first-message extension coordinate");
            let result = prove_completion(
                &sigma_out,
                pad_setup,
                &pad_cm.payload,
                None,
                None,
                first_msg_setup,
                wit_layout,
                sigma_params,
                &DirectUnitPcs,
                &mut tr,
            );
            assert!(matches!(result, Err(AkitaError::InvalidInput(_))));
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
            let eq_weights = akita_algebra::eq_evals(&rev_point).unwrap();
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
                eval_residual_mle_adjoint_inner(d_a, w_k_len, &eval_htl, scale, w_r64, &r_z)
                    .unwrap();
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
    let pad_params =
        PadCommitmentParams::new(Q128Profile::MODULUS_PROFILE, 128, 6, &layout).unwrap();
    let setup = AkitaZkSetup::<Q128Profile, ()>::new_verifier_only(
        [0x44u8; 32].into(),
        pad_params,
        &layout,
        None,
        (),
    )
    .unwrap();
    let (pad_setup, first_msg_setup) = (setup.pad_setup(), setup.first_msg_setup());
    let (wit_layout, sigma_params) = (setup.layout(), setup.sigma_params());

    let mut rng = ChaCha20Rng::from_seed([0x46u8; 32]);
    let mut p_tr = new_prover_channel(b"akita-zk-ct-g-tamper");
    let (pads, pad_cm) = commit_pads(pad_setup, &layout, &mut p_tr, &mut rng).unwrap();
    let p = pads.pads();
    let mut relation = ResidualRelation::new(layout.clone(), 0);
    relation.affine.push(
        AffineRow::masked(p[0], PadIndex(0))
            .add_scaled(&AffineRow::masked(p[1], PadIndex(1)), -F::one()),
    );
    let mut sigma_out = prove_sigma(
        &relation,
        pad_setup,
        pads.opening(),
        None,
        None,
        None,
        first_msg_setup,
        wit_layout,
        sigma_params,
        &mut p_tr,
        &mut rng,
    )
    .unwrap();
    let mut proof = prove_completion(
        &sigma_out,
        pad_setup,
        &pad_cm.payload,
        None,
        None,
        first_msg_setup,
        wit_layout,
        sigma_params,
        &DirectUnitPcs,
        &mut p_tr,
    )
    .unwrap();
    let verify = |proof: &CompletionProof<_, _, _>| {
        let mut v_tr = new_verifier_channel(b"akita-zk-ct-g-tamper", p_tr.narg_string());
        receive_pad_commitment(pad_setup, &layout, pad_cm.clone(), &mut v_tr).unwrap();
        let state = verify_sigma_transcript(
            &relation,
            pad_setup,
            sigma_params,
            &pad_cm.payload,
            None,
            &sigma_out.message,
            &mut v_tr,
        )
        .unwrap();
        verify_completion(
            &state.quadratic,
            &state.lift,
            &sigma_out.message.cm_t_fm,
            pad_setup,
            &pad_cm.payload,
            None,
            None,
            first_msg_setup,
            wit_layout,
            sigma_params,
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
        pad_setup,
        &pad_cm.payload,
        None,
        None,
        first_msg_setup,
        wit_layout,
        sigma_params,
        &DirectUnitPcs,
        &mut bad_tr,
    );
    assert!(matches!(res, Err(AkitaError::InvalidInput(_))));
}

fn multiblock_residual_geometry(
    d: usize,
    cols: usize,
    rank: usize,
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
        rank,
        cols,
        8,
        d,
    );
    let digits = akita_params::sis::compute_num_digits_field_width(profile.field_bits(), 4);
    // Three blocks of `rank` inner rows, plus eight blinding columns.
    let outer = OuterCommitMatrixParams::new_unchecked(
        policy,
        SisTableDigest::CURRENT,
        profile,
        rank,
        3 * rank * digits + 8,
        8,
        d,
    );
    ResidualGeometry {
        config: AkitaZkConfig::new(2, 7, d).unwrap(),
        cut_level: 2,
        witness_log_basis: 4,
        profile: GroupCommitPhaseParams {
            version: GroupCommitPhaseParams::VERSION,
            group: PolynomialGroupLayout::new(10, 1),
            blocks: BlockGeometry::new(3 * cols * d, cols * d, 3),
            outer_slice_count: CommitmentSliceCount::ONE,
            inner: RoleParams::new(GadgetDigits::new(4, 1), inner),
            outer: RoleParams::new(GadgetDigits::new(4, digits), outer),
            blinding_cols: 8,
        },
        randomness_log_basis: 4,
        public_spans: Vec::new(),
    }
}

#[test]
fn fused_shared_matrix_scan_matches_individual_adjoints() {
    use akita_types::AkitaExpandedSetup;

    for (d, cols) in [(128, 5), (256, 4), (512, 3)] {
        let geometry = multiblock_residual_geometry(d, cols, 2, Q128Profile::MODULUS_PROFILE);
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
        let first = FirstMessageCommitSetup::<_, 128, 32, 16, 6, { Q128Profile::FIRST_MSG_SLICES }>::from_expanded(
            Arc::clone(&expanded),
            first_msg_len,
        )
        .unwrap();
        let mixed_first =
            FirstMessageCommitSetup::<_, 128, 32, 16, 6, { Q128Profile::FIRST_MSG_SLICES }>::new(
                seed,
                first_msg_len,
            )
            .unwrap();
        let layout = SigmaWitnessLayout::compute(Some(&residual), &pad, &first).unwrap();
        let residual_commitment = ResidualCommitment {
            cm_u_res: vec![F::from_u64(7); Q128Profile::COMPRESSION_D2],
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
        let mut lift = ChallengeLift([0; 64]);
        lift.0[1] = 1;
        lift.0[3] = -1;
        let rows = AffineRowLayout::compute(&layout, false).unwrap();
        let eta: Vec<_> = (0..rows.b_row).map(|i| F::from_u64(i as u64 + 3)).collect();
        let mut batch = compute_affine_batch_weights(
            &layout,
            &first,
            &pad,
            Some(&residual),
            Some(&residual_commitment),
            &[F::from_u64(5); Q128Profile::COMPRESSION_D2],
            &[F::from_u64(9); Q128Profile::COMPRESSION_D2],
            &quadratic,
            &lift,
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
        let eval = |batch: &AffineBatchWeights<F>, first, answers| {
            eval_verifier_linear_weights(
                batch,
                &layout,
                &pad,
                Some(&residual),
                Some(&residual_commitment),
                first,
                &quadratic,
                &lift,
                &r_z,
                &r_aux,
                answers,
            )
        };
        let scan = |batch: &AffineBatchWeights<F>, first| {
            eval_tail_matrix_terms(batch, &layout, &pad, Some(&residual), first, &r_z, &r_aux)
        };
        let (z, aux) = scan(&batch, &first).unwrap().unwrap();
        // A first-message setup from another stream has different matrices,
        // so the scan does not apply.
        let other_first =
            FirstMessageCommitSetup::<_, 128, 32, 16, 6, { Q128Profile::FIRST_MSG_SLICES }>::new(
                [0x53; 32],
                first_msg_len,
            )
            .unwrap();
        assert!(scan(&batch, &other_first).unwrap().is_none());
        // A separately derived copy of the shared stream has the same
        // descriptor, so the scan still applies.
        let copied_first = FirstMessageCommitSetup::<
            _,
            128,
            32,
            16,
            6,
            { Q128Profile::FIRST_MSG_SLICES },
        >::from_expanded(
            Arc::new(AkitaExpandedSetup::<F>::derive_stream(seed.into(), required).unwrap()),
            first_msg_len,
        )
        .unwrap();
        assert_eq!(scan(&batch, &copied_first).unwrap(), Some((z, aux)));
        let expected = eval(&batch, &first, None).unwrap();
        assert_eq!(
            expected,
            eval(&batch, &mixed_first, None).unwrap(),
            "d = {d}"
        );
        assert_eq!(expected, eval(&batch, &first, Some([z, aux])).unwrap());

        batch.rows.xi_p_l1_start = usize::MAX;
        assert!(matches!(
            scan(&batch, &first),
            Err(AkitaError::InvalidInput(_))
        ));
        batch.rows = rows;

        // Keep all first-message weights but remove the pad compression rows.
        batch.eta_w.truncate(batch.rows.xi_p_l1_start);
        assert!(matches!(
            scan(&batch, &first),
            Err(AkitaError::InvalidInput(_))
        ));
        assert!(matches!(
            eval(&batch, &mixed_first, None),
            Err(AkitaError::InvalidInput(_))
        ));
        assert!(matches!(
            eval(&batch, &first, Some([z, aux])),
            Err(AkitaError::InvalidInput(_))
        ));
    }
}

#[test]
fn verify_completion_with_mixed_residual_and_pad_ring_dimensions() {
    use akita_types::AkitaExpandedSetup;
    use zeroize::Zeroizing;

    // The setup checks each binding rank against the SIS table, so this test
    // uses more rows than the tests that build no setup.
    let mut geometry = multiblock_residual_geometry(256, 16, 4, Q128Profile::MODULUS_PROFILE);
    // Neither public span aligns to a ring. All coordinates still receive Gaussian masks.
    geometry.public_spans = vec![7..81, 193..519];
    let pads = PadLayout::new(1, 0).unwrap();
    let params = PadCommitmentParams::new(
        akita_params::SisModulusProfileId::Q128Offset6A23801F,
        128,
        6,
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
    let setup = AkitaZkSetup::<Q128Profile, ()>::new(pad, Some(residual), ()).unwrap();
    let (pad, first) = (setup.pad_setup(), setup.first_msg_setup());
    let (layout, sigma_params) = (setup.layout(), setup.sigma_params());
    let residual = setup.residual_setup().unwrap();
    assert_eq!(layout.first_msg_len, first_msg_len);

    let compression = residual.u_res_compression();
    let residual_cm = ResidualCommitment {
        cm_u_res: vec![F::zero(); Q128Profile::COMPRESSION_D2],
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
    let (committed, pad_cm) = commit_pads(pad, &pads, &mut p_tr, &mut rng).unwrap();
    let mut relation = ResidualRelation::new(pads.clone(), 1);
    relation
        .affine
        .push(AffineRow::masked(committed.pads()[0], PadIndex(0)));
    let sigma_out = prove_sigma(
        &relation,
        pad,
        committed.opening(),
        Some(residual),
        Some(&residual_cm),
        Some(&residual_witness),
        first,
        layout,
        sigma_params,
        &mut p_tr,
        &mut rng,
    )
    .unwrap();
    for span in &residual.geometry().public_spans {
        assert!(sigma_out.z[span.clone()].iter().any(|&z| z != 0));
    }
    let proof = prove_completion(
        &sigma_out,
        pad,
        &pad_cm.payload,
        Some(residual),
        Some(&residual_cm),
        first,
        layout,
        sigma_params,
        &DirectUnitPcs,
        &mut p_tr,
    )
    .unwrap();

    let verify = |pad_payload: &[F], first_payload: &[F], cm: Option<&ResidualCommitment<F>>| {
        let mut v_tr = new_verifier_channel(domain, p_tr.narg_string());
        receive_pad_commitment(pad, &pads, pad_cm.clone(), &mut v_tr).unwrap();
        // The Sigma replay sees the honest statement. Only the completion
        // check receives the changed targets.
        let sigma = verify_sigma_transcript(
            &relation,
            pad,
            sigma_params,
            &pad_cm.payload,
            Some(&residual_cm),
            &sigma_out.message,
            &mut v_tr,
        )
        .unwrap();
        verify_completion(
            &sigma.quadratic,
            &sigma.lift,
            first_payload,
            pad,
            pad_payload,
            Some(residual),
            cm,
            first,
            layout,
            sigma_params,
            &DirectUnitPcs,
            &proof,
            &mut v_tr,
        )
    };
    let pad_payload = &pad_cm.payload;
    let first_payload = &sigma_out.message.cm_t_fm;
    verify(pad_payload, first_payload, Some(&residual_cm)).unwrap();

    // The low-level completion API must reject malformed targets even after
    // a successful replay of the original pad and Sigma commitments.
    let mut extra = residual_cm.clone();
    extra.cm_u_res.push(F::zero());
    let mut oversized = residual_cm.clone();
    oversized
        .eval_point_htl
        .resize(usize::BITS as usize, F::zero());
    for result in [
        verify(&pad_payload[1..], first_payload, Some(&residual_cm)),
        verify(pad_payload, &first_payload[1..], Some(&residual_cm)),
        verify(pad_payload, first_payload, None),
        verify(pad_payload, first_payload, Some(&extra)),
        verify(pad_payload, first_payload, Some(&oversized)),
    ] {
        assert_eq!(result, Err(AkitaError::InvalidProof));
    }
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
    let geometry = multiblock_residual_geometry(256, 4, 2, profile);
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
    let residual_cm = ResidualCommitment {
        cm_u_res: vec![B::from_u64(7); D2],
        eval_point_htl: vec![E::from_u64(13); 10],
    };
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
    let mut lift = ChallengeLift([0; 64]);
    lift.0[1] = 1;
    lift.0[3] = -1;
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
            &first,
            &pad,
            Some(&residual),
            Some(&residual_cm),
            &[B::one(); D2],
            &[B::one(); D2],
            &quadratic,
            &lift,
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
