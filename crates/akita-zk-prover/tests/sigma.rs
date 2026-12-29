use akita_algebra::CyclotomicRing;
use akita_transcript::{new_prover_channel, new_verifier_channel};
use akita_zk_common::*;
use akita_zk_prover::*;
use akita_zk_verifier::*;
use jolt_field::{One, Prime128Offset6A23801F as F, Ring, Zero};
use jolt_transcript::{ChallengeBytes, FieldTranscript, ProverTranscript, Transcript};
use jolt_zk::masking::{AffineRow, PadIndex, ProductOperand, ResidualRelation};
use jolt_zk::masking::{MaskedOperand, PadLayout, ProductPair, ProductRow, ZkError};
use rand_chacha::ChaCha20Rng;
use rand_core::SeedableRng;

#[test]
fn negative_binary_bit_major_roundtrip_matches_g1() {
    let vals: Vec<F> = vec![
        F::zero(),
        F::one(),
        -F::one(),
        F::from_u64(0x1234_5678_9abc_def0),
        -F::from_u64(42),
    ];
    let bin = encode_negative_binary_bit_major(&vals).unwrap();
    assert!(bin.iter().all(|&d| d == 0 || d == -1));
    let recon = TwoLevelBinaryCompression::<F>::apply_g1(vals.len(), &bin).unwrap();
    assert_eq!(recon, vals);
}

/// The prover's constant-time encoder and the packed public encoding in
/// akita-params must give the same digits for both compression maps.
#[test]
fn negative_binary_bit_major_matches_packed_compression_digits() {
    use rand_core::RngCore;
    let compression = TwoLevelBinaryCompression::<F>::new([7; 32], 64).unwrap();
    let mut rng = ChaCha20Rng::seed_from_u64(0x6e62);
    for map in [compression.map1(), compression.map2()] {
        let mut vals: Vec<F> = (0..map.input_coefficients())
            .map(|_| {
                F::from_u64(rng.next_u64()) * F::from_u64(rng.next_u64())
                    + F::from_u64(rng.next_u64())
            })
            .collect();
        vals[0] = F::zero();
        vals[1] = F::one();
        vals[2] = -F::one();
        let ours = encode_negative_binary_bit_major(&vals).unwrap();
        let packed = akita_params::PackedNegativeBinary::from_coefficients(map, &vals).unwrap();
        let digits: Vec<i8> = (0..map.real_digit_count())
            .map(|k| -(((packed.bytes()[k / 8] >> (k % 8)) & 1) as i8))
            .collect();
        assert_eq!(ours, digits);
    }
}

#[test]
fn r64_eval_adjoint_matches_direct_ring_product_eval() {
    let a = CyclotomicRing::<F, 64>::from_coefficients(core::array::from_fn(|i| {
        F::from_u64((i as u64) * 17 + 3)
    }));
    let u = CyclotomicRing::<F, 64>::from_coefficients(core::array::from_fn(|i| {
        F::from_u64((i as u64) * 31 + 11)
    }));
    let alpha = F::from_u64(999_983);
    let prod = a * u;
    let lhs = eval_poly_at(prod.coefficients(), alpha);

    let w = r64_eval_adjoint_weights(a, alpha_powers_r64(alpha));
    let rhs: F = w
        .iter()
        .zip(u.coefficients())
        .fold(F::zero(), |acc, (&wi, &ui)| acc + wi * ui);
    assert_eq!(lhs, rhs);
}

#[test]
fn sigma_prove_and_verify_transcript_on_product_and_affine_rows() {
    check_sigma::<F, F, 128, 32, 16, 6, { Q128Profile::FIRST_MSG_SLICES }>(
        Q128Profile::MODULUS_PROFILE,
    );
}

#[test]
fn q64_ext2_sigma_product_and_affine_transcript() {
    use jolt_field::{Ext2, Prime64Offset59};
    check_sigma::<
        Prime64Offset59,
        Ext2<Prime64Offset59>,
        64,
        64,
        32,
        4,
        { Q64Ext2Profile::FIRST_MSG_SLICES },
    >(Q64Ext2Profile::MODULUS_PROFILE);
}

fn check_sigma<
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
    B: jolt_field::Field + jolt_field::CanonicalEncoding + spongefish::Encoding,
    E: jolt_field::ExtField<B>
        + jolt_field::Unreduced
        + jolt_transcript::ChallengeCodec
        + spongefish::Encoding,
    akita_transcript::ProverChannel: jolt_transcript::FieldTranscript<E>,
    for<'a> akita_transcript::VerifierChannel<'a>: jolt_transcript::FieldTranscript<E>,
{
    let mut layout = PadLayout::new(6, 2).unwrap();
    layout.operand_pads = vec![PadIndex(0), PadIndex(2)];
    let pad_params = PadCommitmentParams::new(profile, 256, 6, &layout).unwrap();
    let setup = ProfileSetup::<B, E, (), D, D1, D2, N, S>::new_verifier_only(
        [0x11u8; 32].into(),
        pad_params,
        &layout,
        None,
        (),
    )
    .unwrap();
    let (pad_setup, first_msg_setup) = (setup.pad_setup(), setup.first_msg_setup());
    let (wit_layout, sigma_params) = (setup.layout(), setup.sigma_params());

    let mut rng = ChaCha20Rng::from_seed([0x33u8; 32]);
    let mut p_tr = new_prover_channel(b"akita-zk-sigma-unit-test");
    let (committed, pad_cm) = commit_pads(pad_setup, &layout, &mut p_tr, &mut rng).unwrap();
    let pads = committed.pads();

    // Build honest relation:
    //   Affine: (m0 - p0) + 3*(m1 - p1) - m_out + p6 = 0
    //   Product: (m0 - p0) * (m3 - p3) + (m2 - p2) * (m4 - p4) = (m7 - p7)
    let x0 = E::from_base_fn(|k| B::from_u64(7 + k as u64));
    let x1 = E::from_u64(11);
    let x2 = E::from_u64(13);
    let x3 = E::from_u64(19);
    let x4 = E::from_u64(23);
    let m0 = x0 + pads[0];
    let m1 = x1 + pads[1];
    let m2 = x2 + pads[2];
    let m3 = x3 + pads[3];
    let m4 = x4 + pads[4];
    let m6 = (x0 + E::from_u64(3) * x1) + pads[6];
    let m7 = (x0 * x3 + x2 * x4) + pads[7];

    let mut relation = ResidualRelation::new(layout.clone(), 0);
    // Affine: (m0 - p0) + 3*(m1 - p1) - (m6 - p6) = 0
    let a_row = AffineRow::masked(m0, PadIndex(0))
        .add_scaled(&AffineRow::masked(m1, PadIndex(1)), E::from_u64(3))
        .add_scaled(&AffineRow::masked(m6, PadIndex(6)), -E::one());
    relation.affine.push(a_row);
    // Product: (m0 - p0)*(m3 - p3) + (m2 - p2)*(m4 - p4) = (m7 - p7)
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
    assert_eq!(relation.first_violation(pads, &[]).unwrap(), None);

    absorb_sigma_statement::<B, E>(
        &mut p_tr,
        &pad_setup.seed(),
        sigma_params.sigma(),
        &pad_cm.payload,
        None,
    );
    let out = prove_sigma(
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
    .expect("sigma prove must succeed");

    #[cfg(feature = "profiling")]
    assert!(out.timings.attempts >= 1);
    assert_eq!(out.z.len(), wit_layout.n_z);
    assert_eq!(out.aux.len(), wit_layout.n_aux);
    assert!(out.aux.iter().all(|&d| d == 0 || d == -1));
    let z_norm_sq: u128 = out
        .z
        .iter()
        .map(|&v| (i64::from(v) * i64::from(v)) as u128)
        .sum();
    assert!(z_norm_sq <= sigma_params.z_l2_sq_bound());
    assert!(out
        .z
        .iter()
        .all(|v| v.unsigned_abs() <= sigma_params.z_linf_bound()));
    assert!(out.lift.is_admissible());
    assert_eq!(out.message.lift, out.lift.encode());

    // Replay only the accepted attempt. The next challenge also binds the lift.
    let wire = p_tr.narg_string().to_vec();
    let replay_prefix = || {
        let mut verifier = new_verifier_channel(b"akita-zk-sigma-unit-test", &wire);
        receive_pad_commitment(pad_setup, &layout, pad_cm.clone(), &mut verifier).unwrap();
        absorb_sigma_statement::<B, E>(
            &mut verifier,
            &pad_setup.seed(),
            sigma_params.sigma(),
            &pad_cm.payload,
            None,
        );
        verifier
    };
    let mut v_tr = replay_prefix();
    let v_state = verify_sigma_transcript(&relation, pad_setup, false, &out.message, &mut v_tr)
        .expect("sigma verify transcript");
    assert_eq!(v_state.lift, out.lift);
    assert_eq!(v_state.quadratic.kappa_const, out.quadratic.kappa_const);
    let next: E = p_tr.challenge().unwrap();
    let replayed: E = v_tr.challenge().unwrap();
    assert_eq!(next, replayed);
    v_tr.check_eof().unwrap();

    let mut malformed = out.message.clone();
    // All offsets at the minimum give coefficients in -32..=-29,
    // outside the admissible norm for every possible residue label.
    malformed.lift.fill(0);
    assert!(matches!(
        verify_sigma_transcript(
            &relation,
            pad_setup,
            false,
            &malformed,
            &mut replay_prefix()
        ),
        Err(ZkError::ChallengeRejected)
    ));
    malformed.cm_t_fm.pop();
    assert!(matches!(
        verify_sigma_transcript(
            &relation,
            pad_setup,
            false,
            &malformed,
            &mut replay_prefix()
        ),
        Err(ZkError::InvalidRelation { .. })
    ));
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_sigma_linear_map_matches_sequential() {
    let mut pad_layout = PadLayout::new(4, 1).unwrap();
    pad_layout.operand_pads = vec![PadIndex(0), PadIndex(1)];
    let pad_setup = PadCommitmentSetup::<F>::for_layout([0x51; 32], 128, 2, &pad_layout).unwrap();
    assert!(pad_setup.params().total_cols > 16);
    let first_msg_len = SigmaWitnessLayout::required_v_len(None, &pad_setup.params()).unwrap();
    let first_message =
        FirstMessageCommitSetup::<_, 128, 32, 16, 6, { Q128Profile::FIRST_MSG_SLICES }>::new(
            [0x52; 32],
            first_msg_len,
        )
        .unwrap();
    let layout = SigmaWitnessLayout::compute(None, &pad_setup, &first_message).unwrap();
    let coords: Vec<i32> = (0..layout.n_z)
        .map(|i| (i as i32).wrapping_mul(1_234_567) >> 3)
        .collect();
    let sequential = apply_linear_map_n_i32(&coords, &layout, None, &pad_setup).unwrap();
    let parallel = akita_constant_time::run_secret(|| {
        apply_linear_map_n_i32(&coords, &layout, None, &pad_setup)
    })
    .unwrap()
    .unwrap();
    assert_eq!(parallel, sequential);
}

#[test]
fn standalone_sigma_transcript_rejects_residual_mutations() {
    let domain = b"akita-zk-residual-binding";
    let layout = PadLayout::new(1, 0).unwrap();
    let pad_setup = PadCommitmentSetup::<F>::for_layout([0; 32], 128, 3, &layout).unwrap();
    let mut relation = ResidualRelation::new(layout, 1);
    relation
        .affine
        .push(AffineRow::masked(F::one(), PadIndex(0)));

    let pad_payload = [F::one(); Q128Profile::COMPRESSION_D2];
    let residual = ResidualCommitment {
        cm_u_res: vec![F::one(); Q128Profile::COMPRESSION_D2],
        eval_point_htl: vec![F::zero()],
    };
    let mut bad_cm = residual.clone();
    bad_cm.cm_u_res[0] += F::one();
    let mut bad_point = residual.clone();
    bad_point.eval_point_htl[0] += F::one();

    let ell = compute_aggregation_ell(&relation, 0).unwrap();
    let mut prover = new_prover_channel(domain);
    absorb_sigma_statement(
        &mut prover,
        &pad_setup.seed(),
        4096,
        &pad_payload,
        Some(&residual),
    );
    prover.append_bytes(SIGMA_TRANSCRIPT_DOMAIN);
    let rho_pow_nonce = prover.public_grind(aggregation_rho_pow_bits(ell)).unwrap();
    let _: Vec<F> = prover.challenge_vector(ell).unwrap();
    let cm_t_fm = vec![F::zero(); Q128Profile::COMPRESSION_D2];
    prover.append_values(&cm_t_fm);

    let verify = |residual, message: &SigmaProofMessage<F>| {
        let mut verifier = new_verifier_channel(domain, &[]);
        absorb_sigma_statement(
            &mut verifier,
            &pad_setup.seed(),
            4096,
            &pad_payload,
            Some(residual),
        );
        verify_sigma_transcript(&relation, &pad_setup, true, message, &mut verifier)
    };

    // Classify each nonce with the prover oracle before replay. A changed
    // statement may still pass the one-bit gate, so require a concrete
    // rejection for both mutations on the same honest transcript.
    let oracle = prover.verifier_message_oracle();
    let mut tape = [0; 24];
    let mut rejected_work = false;
    let mut rejected_mutations = false;
    for n in 0..MAX_ATTEMPT_NONCE_TRIALS as u64 {
        let mut attempt_nonce = [0; 32];
        attempt_nonce[..8].copy_from_slice(&n.to_le_bytes());
        oracle(&attempt_nonce, &mut tape);
        let message = SigmaProofMessage {
            rho_pow_nonce,
            cm_t_fm: cm_t_fm.clone(),
            attempt_nonce,
            // k = 0 gives c_j in 0..=3, hence operator norm at most 64·3.
            lift: [0x88; 32],
        };
        if SigmaChallenge::from_challenge(&ChallengeBytes(tape)).pow_bit {
            assert!(matches!(
                verify(&residual, &message),
                Err(ZkError::TranscriptRejected)
            ));
            rejected_work = true;
        } else {
            assert!(verify(&residual, &message).is_ok());
            rejected_mutations |=
                verify(&bad_cm, &message).is_err() && verify(&bad_point, &message).is_err();
        }
        if rejected_work && rejected_mutations {
            break;
        }
    }
    assert!(rejected_work, "exercise the failing work bit");
    assert!(
        rejected_mutations,
        "both modified statements must fail sigma verification"
    );
}

#[test]
fn exhausted_response_attempts_leave_only_the_public_prefix() {
    let layout = PadLayout::new(1, 0).unwrap();
    let pad_params =
        PadCommitmentParams::new(Q128Profile::MODULUS_PROFILE, 128, 6, &layout).unwrap();
    let profile = AkitaZkSetup::<Q128Profile, ()>::new_verifier_only(
        [5; 32].into(),
        pad_params,
        &layout,
        None,
        (),
    )
    .unwrap();
    let (setup, first, witness) = (
        profile.pad_setup(),
        profile.first_msg_setup(),
        profile.layout(),
    );
    // Force rejection after nonce search, without changing the sampler or transcript.
    let params = profile.sigma_params().clone().with_test_caps(2, 0);
    let mut rng = ChaCha20Rng::from_seed([7; 32]);
    let domain = b"akita-zk-exhaustion";
    let mut prover = new_prover_channel(domain);
    let (pads, cm) = commit_pads(setup, &layout, &mut prover, &mut rng).unwrap();
    let mut relation = ResidualRelation::new(layout.clone(), 0);
    relation
        .affine
        .push(AffineRow::masked(pads.pads()[0], PadIndex(0)));
    absorb_sigma_statement::<F, F>(
        &mut prover,
        &setup.seed(),
        params.sigma(),
        &cm.payload,
        None,
    );
    let Err(error) = prove_sigma(
        &relation,
        setup,
        pads.opening(),
        None,
        None,
        None,
        first,
        witness,
        &params,
        &mut prover,
        &mut rng,
    ) else {
        panic!("zero cap must exhaust the response attempts")
    };
    assert!(matches!(
        error,
        AkitaZkProverError::AttemptsExhausted { attempts: 2 }
    ));
    assert!(error.is_rerunnable());
    assert!(matches!(error.into_zk_error(), ZkError::AttemptsExhausted));

    let mut prefix = new_prover_channel(domain);
    let mut prefix_rng = ChaCha20Rng::from_seed([7; 32]);
    let (_, prefix_cm) = commit_pads(setup, &layout, &mut prefix, &mut prefix_rng).unwrap();
    assert_eq!(prefix_cm, cm);
    absorb_sigma_statement::<F, F>(
        &mut prefix,
        &setup.seed(),
        params.sigma(),
        &cm.payload,
        None,
    );
    prefix.append_bytes(SIGMA_TRANSCRIPT_DOMAIN);
    let ell = compute_aggregation_ell(&relation, 0).unwrap();
    let _nonce = prefix.public_grind(aggregation_rho_pow_bits(ell)).unwrap();
    let _: Vec<F> = prefix.challenge_vector(ell).unwrap();
    assert_eq!(prefix.narg_string(), prover.narg_string());
    let expected: F = prefix.challenge().unwrap();
    let actual: F = prover.challenge().unwrap();
    assert_eq!(expected, actual);

    let mut rerun = new_prover_channel(domain);
    let (_, fresh) = commit_pads(setup, &layout, &mut rerun, &mut rng).unwrap();
    assert_ne!(cm.run_salt, fresh.run_salt);
    assert_ne!(cm.payload, fresh.payload);
}

fn q64_residual_geometry() -> akita_params::zk::ResidualGeometry {
    use akita_params::sis::{SisTableDigest, DEFAULT_SIS_SECURITY_POLICY};
    use akita_params::zk::{AkitaZkConfig, ResidualGeometry};
    use akita_params::{
        BlockGeometry, CommitmentSliceCount, GadgetDigits, GroupCommitPhaseParams,
        InnerCommitMatrixParams, OuterCommitMatrixParams, PolynomialGroupLayout, RoleParams,
    };

    let policy = DEFAULT_SIS_SECURITY_POLICY;
    let digest = SisTableDigest::CURRENT;
    let modulus = Q64Ext2Profile::MODULUS_PROFILE;
    // Rank 4 at ring dimension 256 is the smallest pair that passes the
    // setup's SIS checks.
    let inner = InnerCommitMatrixParams::new_unchecked(policy, digest, modulus, 4, 4, 8, 256);
    // One block of four rows with 16 digits per row, plus eight blinding columns.
    let outer = OuterCommitMatrixParams::new_unchecked(policy, digest, modulus, 4, 72, 8, 256);
    ResidualGeometry {
        config: AkitaZkConfig::new(2, 7, 256).unwrap(),
        cut_level: 2,
        witness_log_basis: 4,
        profile: GroupCommitPhaseParams {
            version: GroupCommitPhaseParams::VERSION,
            group: PolynomialGroupLayout::new(9, 1),
            blocks: BlockGeometry::new(4, 4, 1),
            outer_slice_count: CommitmentSliceCount::ONE,
            inner: RoleParams::new(GadgetDigits::new(4, 1), inner),
            outer: RoleParams::new(GadgetDigits::new(4, 16), outer),
            blinding_cols: 8,
        },
        randomness_log_basis: 4,
        public_spans: Vec::new(),
    }
}

#[test]
fn q64_residual_sigma_checks_dimensions_before_drawing_rho() {
    use akita_error::AkitaError;
    use akita_prover::ResidualOpening;
    use akita_types::{residual_point, ImageCompressor};
    use jolt_field::{Ext2, Prime64Offset59 as B};
    use jolt_zk::masking::ResidualVar;
    use zeroize::Zeroizing;
    type E = Ext2<B>;
    type Pad = PadCommitmentSetup<B, E, 64, 32, 4>;

    let geometry = q64_residual_geometry();
    let pads = PadLayout::new(1, 0).unwrap();
    let pad_params =
        PadCommitmentParams::new(Q64Ext2Profile::MODULUS_PROFILE, 256, 4, &pads).unwrap();
    let profile = AkitaZkSetup::<Q64Ext2Profile, ()>::new_verifier_only(
        [31; 32].into(),
        pad_params,
        &pads,
        Some((geometry, 256)),
        (),
    )
    .unwrap();
    let (pad, first, setup) = (
        profile.pad_setup(),
        profile.first_msg_setup(),
        profile.residual_setup().unwrap(),
    );
    let (layout, params) = (profile.layout().clone(), profile.sigma_params());

    // A zero witness and one nonzero blinding digit give a nontrivial compression witness.
    let mut outer_digits = vec![0; setup.t_hat_res_len() + setup.r_res_len()];
    outer_digits[setup.t_hat_res_len()] = 1;
    let image = setup.apply_b_res_i32(&outer_digits).unwrap();
    let compressed = PreparedCompression(setup.u_res_compression())
        .compress(&image)
        .unwrap();
    let opening = ResidualOpening {
        cut_level: setup.geometry().cut_level,
        point: residual_point(vec![E::from_u64(7); 9], setup.w_k_len()),
        witness_eval: akita_types::zk::Secret::new(vec![E::zero()], true),
        residual_commitment: image,
        residual_payload: compressed.payload,
        stage2_oracle_weights: None,
        u_res_compression_witness: Zeroizing::new(compressed.witness),
        w_k: Zeroizing::new(vec![0; setup.w_k_len()]),
        w_k_log_basis: setup.geometry().witness_log_basis,
        t_hat_res: Zeroizing::new(vec![0; setup.t_hat_res_len()]),
        t_hat_log_basis: setup.outer_log_basis(),
        r_res: Zeroizing::new(
            outer_digits[setup.t_hat_res_len()..]
                .iter()
                .map(|&v| v as i8)
                .collect(),
        ),
        r_res_log_basis: setup.geometry().randomness_log_basis,
    };
    let commitment = ResidualCommitment {
        cm_u_res: opening.residual_payload.clone(),
        eval_point_htl: opening.point.as_slice().to_vec(),
    };
    let mut witness = ResidualWitness::from_residual_opening(opening);
    let domain = b"akita-zk-q64-residual";
    let mut rng = ChaCha20Rng::from_seed([32; 32]);
    let mut prover = new_prover_channel(domain);
    let (committed, cm) = commit_pads(pad, &pads, &mut prover, &mut rng).unwrap();
    let mut relation = ResidualRelation::new(pads.clone(), 1);
    relation
        .affine
        .push(AffineRow::variable(ResidualVar::Witness(0)).add_scaled(
            &AffineRow::masked(committed.pads()[0], PadIndex(0)),
            -E::one(),
        ));
    absorb_sigma_statement(
        &mut prover,
        &pad.seed(),
        params.sigma(),
        &cm.payload,
        Some(&commitment),
    );

    // Use the same coins for each call. A rejected input must leave the
    // statement prefix intact for the successful proof and verifier replay.
    let mut prove = |opening: &PadOpening<B, E>,
                     claim: &ResidualCommitment<B, E>,
                     wit: &ResidualWitness<B>,
                     offsets: &SigmaWitnessLayout| {
        prove_sigma(
            &relation,
            pad,
            opening,
            Some(setup),
            Some(claim),
            Some(wit),
            first,
            offsets,
            params,
            &mut prover,
            &mut rng.clone(),
        )
    };
    let expected = witness.u_res_compression_witness.len();
    let last = witness.u_res_compression_witness.pop().unwrap();
    for actual in [expected - 1, expected + 1] {
        witness.u_res_compression_witness.resize(actual, last);
        assert!(matches!(
            prove(committed.opening(), &commitment, &witness, &layout),
            Err(AkitaZkProverError::Akita(AkitaError::InvalidSize { expected: e, actual: a }))
                if (e, a) == (expected, actual)
        ));
    }
    witness.u_res_compression_witness.truncate(expected);

    let invalid = |result| {
        assert!(matches!(
            result,
            Err(AkitaZkProverError::Akita(AkitaError::InvalidInput(_)))
        ))
    };
    let mut bad_layout = layout.clone();
    bad_layout.pad_offset += 1;
    invalid(prove(
        committed.opening(),
        &commitment,
        &witness,
        &bad_layout,
    ));
    // The point needs between log2(w_k_len) and log2(w_k_padded_len) variables.
    let max_vars = setup.w_k_padded_len().next_power_of_two().ilog2() as usize;
    for vars in [7, max_vars + 1, usize::BITS as usize] {
        let mut bad = commitment.clone();
        bad.eval_point_htl.resize(vars, E::zero());
        invalid(prove(committed.opening(), &bad, &witness, &layout));
    }
    // Two pads fit in the same ring as one. Seventeen need more rings.
    for count in [2, 17] {
        let other_pads = PadLayout::new(count, 0).unwrap();
        let other_pad = Pad::for_layout(pad.seed(), 256, 4, &other_pads).unwrap();
        let (other, _) = commit_pads(
            &other_pad,
            &other_pads,
            &mut new_prover_channel(domain),
            &mut rng.clone(),
        )
        .unwrap();
        assert_eq!(
            other.opening().witness_digits().len() == layout.pad_len,
            count == 2
        );
        invalid(prove(other.opening(), &commitment, &witness, &layout));
    }

    let out = prove(committed.opening(), &commitment, &witness, &layout).unwrap();
    assert_eq!(out.aux.len(), layout.n_aux);
    assert_eq!(
        &out.aux[layout.xi_res_offset..layout.xi_p_offset],
        witness.u_res_compression_witness.as_slice()
    );
    assert_eq!(
        &out.aux[layout.xi_p_offset..layout.xi_fm_offset],
        committed.opening().compressed().witness.as_slice()
    );
    let wire = prover.narg_string().to_vec();
    let mut verifier = new_verifier_channel(domain, &wire);
    receive_pad_commitment(pad, &pads, cm.clone(), &mut verifier).unwrap();
    absorb_sigma_statement(
        &mut verifier,
        &pad.seed(),
        params.sigma(),
        &cm.payload,
        Some(&commitment),
    );
    let state = verify_sigma_transcript(&relation, pad, true, &out.message, &mut verifier).unwrap();
    assert_eq!(state.lift, out.lift);
    let next: E = prover.challenge().unwrap();
    let replayed: E = verifier.challenge().unwrap();
    assert_eq!(next, replayed);
    verifier.check_eof().unwrap();
}
