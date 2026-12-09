use akita_algebra::CyclotomicRing;
use akita_error::AkitaError;
use akita_transcript::{new_prover_channel, new_verifier_channel};
use akita_types::zk::ImageCompression;
use akita_zk::*;
use jolt_field::{One, Prime128Offset6A23801F as F, Ring, Zero};
use jolt_transcript::FieldTranscript;
use jolt_zk::masking::{PadIndex, PadLayout, ZkError};
use rand_chacha::ChaCha20Rng;
use rand_core::SeedableRng;

fn recompose_pad_digits(digits: &[i8]) -> F {
    digits.iter().rev().fold(F::zero(), |acc, &digit| {
        acc * F::from_u64(16) + F::from_i64(i64::from(digit))
    })
}

#[test]
fn pad_commit_roundtrip_d256_and_d512_and_exact_equations() {
    for (ring_dim, rank_p, num_pads) in [(256usize, 3usize, 137usize), (512, 2, 211)] {
        let layout = PadLayout::new(num_pads - 20, 20).unwrap();
        let params = PadCommitmentParams::new(ring_dim, rank_p, &layout).unwrap();
        let setup = PadCommitmentSetup::<F>::new([0x5au8; 32], params).unwrap();

        let mut rng = ChaCha20Rng::from_seed([0x77u8; 32]);
        let mut p_tr = new_prover_channel(b"akita-zk-pad-commit-test");
        let (committed, commitment) = commit_pads(&setup, &layout, &mut p_tr, &mut rng).unwrap();
        assert_eq!(commitment.payload.len(), COMPRESSED_PAYLOAD_LEN);

        // Mirror on verifier transcript and check identical post-commit challenge.
        let narg = p_tr.narg_string().to_vec();
        let mut v_tr = new_verifier_channel(b"akita-zk-pad-commit-test", &narg);
        let view = receive_pad_commitment(&setup, &layout, commitment.clone(), &mut v_tr).unwrap();
        assert_eq!(view.commitment(), &commitment);
        let p_chal: F = p_tr.challenge().unwrap();
        let v_chal: F = v_tr.challenge().unwrap();
        assert_eq!(p_chal, v_chal);

        // Check ct(g) == 0 and g[1..] non-degenerate.
        let opening = committed.opening();
        assert_eq!(opening.mask_g()[0], F::zero());
        assert!(opening.mask_g()[1..].iter().any(|&c| !c.is_zero()));

        // Check every pad and mask_g recomposes exactly from its 32 balanced base-16 digits.
        for (i, &pad) in committed.pads().iter().enumerate() {
            let digits = &opening.pad_digits()[i * 32..(i + 1) * 32];
            assert!(digits.iter().all(|&d| (-8..8).contains(&d)));
            assert_eq!(recompose_pad_digits(digits), pad);
        }
        for (i, &g_coeff) in opening.mask_g().iter().enumerate() {
            let digits: Vec<i8> = (0..PAD_DIGITS_PER_SCALAR)
                .map(|h| opening.witness_digits()[params.mask_g_scalar_offset(h, i)])
                .collect();
            assert!(digits.iter().all(|&d| (-8..8).contains(&d)));
            assert_eq!(recompose_pad_digits(&digits), g_coeff);
        }
        assert!(opening.salt_digits().iter().all(|&d| (-8..8).contains(&d)));

        // Check exact opening equation A_p s_p == t_p and 2-level binary chain:
        //   G_1 xi_1 == t_p, K_1 xi_1 == G_1 xi_2, K_2 xi_2 == cm(t_p), L r_p == cross_term.
        let comp = setup.compression();
        let compression_witness = &opening.compressed().witness;
        let t_p = setup.apply_a_p_i8(opening.witness_digits()).unwrap();
        comp.check(params.image_len, &commitment.payload, compression_witness)
            .unwrap();
        assert_eq!(
            comp.reconstruct(params.image_len, compression_witness)
                .unwrap(),
            t_p
        );
        assert_eq!(
            setup.apply_l_i8(opening.salt_digits()).unwrap(),
            *opening.cross_term_image()
        );

        // Verify adjoint identities for A_p^T, L^T, G_1^T, K_1^T, K_2^T!
        let img_w: Vec<F> = (0..params.image_len)
            .map(|i| F::from_u64((i as u64) * 37 + 13))
            .collect();
        let sp_w = setup.eval_a_p_transpose(&img_w).unwrap();
        let xi1_neg_w = TwoLevelBinaryCompression::<F>::apply_g1_transpose(&img_w)
            .unwrap()
            .into_iter()
            .map(core::ops::Neg::neg)
            .collect::<Vec<_>>();
        let lhs_ap: F = img_w
            .iter()
            .zip(opening.raw_image())
            .fold(F::zero(), |a, (&w, &y)| a + w * y);
        let rhs_ap: F = sp_w
            .iter()
            .zip(opening.witness_digits())
            .fold(F::zero(), |a, (&w, &d)| a + w * F::from_i64(i64::from(d)));
        assert_eq!(lhs_ap, rhs_ap, "A_p adjoint mismatch at d={ring_dim}");

        let xi1 = &opening.compressed().witness[..setup.compression().xi1_len()];
        let xi2 = &opening.compressed().witness[setup.compression().xi1_len()..];
        let lhs_open_zero: F = rhs_ap
            + xi1_neg_w
                .iter()
                .zip(xi1)
                .fold(F::zero(), |a, (&w, &d)| a + w * F::from_i64(i64::from(d)));
        assert_eq!(lhs_open_zero, F::zero(), "A_p s_p - G_1 xi_1 != 0");

        let r64_w: [F; 64] = core::array::from_fn(|i| F::from_u64((i as u64) * 19 + 7));
        let l_t_w = setup.eval_l_transpose(&r64_w).unwrap();
        let lhs_l: F = r64_w
            .iter()
            .zip(opening.cross_term_image())
            .fold(F::zero(), |a, (&w, &y)| a + w * y);
        let rhs_l: F = l_t_w
            .iter()
            .zip(opening.salt_digits())
            .fold(F::zero(), |a, (&w, &d)| a + w * F::from_i64(i64::from(d)));
        assert_eq!(lhs_l, rhs_l, "L adjoint mismatch at d={ring_dim}");

        let j_w: [F; 32] = core::array::from_fn(|i| F::from_u64((i as u64) * 23 + 5));
        let k1_t = comp.apply_k1_transpose(&j_w).unwrap();
        let g1_neg_t = TwoLevelBinaryCompression::<F>::apply_g1_transpose(&j_w)
            .unwrap()
            .into_iter()
            .map(core::ops::Neg::neg)
            .collect::<Vec<_>>();
        let link_zero: F = k1_t
            .iter()
            .zip(xi1)
            .fold(F::zero(), |a, (&w, &d)| a + w * F::from_i64(i64::from(d)))
            + g1_neg_t
                .iter()
                .zip(xi2)
                .fold(F::zero(), |a, (&w, &d)| a + w * F::from_i64(i64::from(d)));
        assert_eq!(link_zero, F::zero(), "K_1 xi_1 - G_1 xi_2 != 0");

        let cm_w: [F; 16] = core::array::from_fn(|i| F::from_u64((i as u64) * 29 + 11));
        let k2_t = comp.apply_k2_transpose(&cm_w).unwrap();
        let lhs_cm: F = cm_w
            .iter()
            .zip(&commitment.payload)
            .fold(F::zero(), |a, (&w, &y)| a + w * y);
        let rhs_cm: F = k2_t
            .iter()
            .zip(xi2)
            .fold(F::zero(), |a, (&w, &d)| a + w * F::from_i64(i64::from(d)));
        assert_eq!(lhs_cm, rhs_cm, "K_2 xi_2 != cm(t_p)");

        // Also verify NARG payload commit/receive path reaches exact same challenge.
        let mut p_narg = new_prover_channel(b"akita-zk-pad-narg-test");
        let (_, payload) = commit_pad_payload(&setup, &layout, &mut p_narg, &mut rng).unwrap();
        let narg2 = p_narg.narg_string().to_vec();
        let mut v_narg = new_verifier_channel(b"akita-zk-pad-narg-test", &narg2);
        let v_view = receive_pad_payload(&setup, &layout, &mut v_narg).unwrap();
        assert_eq!(v_view.commitment(), &payload);
        let p_c2: F = p_narg.challenge().unwrap();
        let v_c2: F = v_narg.challenge().unwrap();
        assert_eq!(p_c2, v_c2);
        v_narg.check_eof().unwrap();
    }
}

#[test]
fn pad_commit_l_row_is_r64_linear() {
    // Verify stride_0(A_{p,extra} * (c(Y^s) * r_p)) == c(X) * stride_0(A_{p,extra} * r_p) in R_64.
    for ring_dim in [128usize, 256, 512] {
        let layout = PadLayout::new(16, 4).unwrap();
        let params = PadCommitmentParams::new(ring_dim, 2, &layout).unwrap();
        let setup = PadCommitmentSetup::<F>::new([0x33u8; 32], params).unwrap();

        // Small challenge c in R_64 with entries in {-1, 0, 1} and small salt r_p in {-1, 0, 1}
        // so c * r_p fits in i8.
        let mut c_coeffs = [0i8; 64];
        c_coeffs[0] = 1;
        c_coeffs[7] = -1;
        c_coeffs[31] = 1;
        let c_ring =
            CyclotomicRing::<F, 64>::from_coefficients(c_coeffs.map(|v| F::from_i64(i64::from(v))));

        let mut r_p = vec![0i8; params.salt_ring_cols * ring_dim];
        for (i, slot) in r_p.iter_mut().enumerate() {
            *slot = ((i % 3) as i8) - 1;
        }
        let lr = setup.apply_l_i8(&r_p).unwrap();
        let expected = (c_ring * CyclotomicRing::<F, 64>::from_coefficients(lr))
            .coefficients()
            .to_owned();

        // Multiply each R_{ring_dim} column of r_p by c(Y^stride) in Z[Y]/(Y^{ring_dim} + 1).
        let stride = ring_dim / 64;
        let mut c_times_rp = vec![0i8; r_p.len()];
        for col in 0..params.salt_ring_cols {
            let src = &r_p[col * ring_dim..(col + 1) * ring_dim];
            let dst = &mut c_times_rp[col * ring_dim..(col + 1) * ring_dim];
            for (k, &ck) in c_coeffs.iter().enumerate() {
                if ck == 0 {
                    continue;
                }
                let shift = k * stride;
                for (j, &s_val) in src.iter().enumerate() {
                    let idx = j + shift;
                    if idx < ring_dim {
                        dst[idx] += ck * s_val;
                    } else {
                        dst[idx - ring_dim] -= ck * s_val;
                    }
                }
            }
        }
        let actual = setup.apply_l_i8(&c_times_rp).unwrap();
        assert_eq!(actual, expected, "L failed R_64 linearity at d={ring_dim}");
    }
}

#[test]
fn pad_commit_rejects_shape_mismatch_and_tampering() {
    let layout = PadLayout::new(32, 8).unwrap();
    let params = PadCommitmentParams::new(256, 3, &layout).unwrap();
    let setup = PadCommitmentSetup::<F>::new([0x22u8; 32], params).unwrap();

    let mut rng = ChaCha20Rng::from_seed([0x88u8; 32]);
    let mut p_tr = new_prover_channel(b"akita-zk-pad-reject-test");
    let (committed, commitment) = commit_pads(&setup, &layout, &mut p_tr, &mut rng).unwrap();

    // Wrong pad layout count:
    let bad_layout = PadLayout::new(33, 8).unwrap();
    let mut v_tr = new_verifier_channel(b"akita-zk-pad-reject-test", p_tr.narg_string());
    assert!(matches!(
        receive_pad_commitment(&setup, &bad_layout, commitment.clone(), &mut v_tr),
        Err(ZkError::InvalidLayout { .. })
    ));

    // Wrong payload length:
    let mut short_cm = commitment.clone();
    short_cm.payload.pop();
    let mut v_tr2 = new_verifier_channel(b"akita-zk-pad-reject-test", p_tr.narg_string());
    assert!(matches!(
        receive_pad_commitment(&setup, &layout, short_cm, &mut v_tr2),
        Err(ZkError::InvalidLayout { .. })
    ));

    // Tampered compression payload or witness must fail check():
    let opening = committed.opening();
    let mut bad_payload = commitment.payload.clone();
    bad_payload[0] += F::one();
    assert_eq!(
        setup.compression().check(
            params.image_len,
            &bad_payload,
            &opening.compressed().witness
        ),
        Err(AkitaError::InvalidProof)
    );

    let mut bad_witness = opening.compressed().witness.clone();
    bad_witness[0] = 1; // outside {-1, 0}!
    assert_eq!(
        setup
            .compression()
            .check(params.image_len, &commitment.payload, &bad_witness),
        Err(AkitaError::InvalidProof)
    );
}

#[test]
fn operand_pads_and_mask_g_are_r64_linear_and_i32_apply_matches_ring() {
    for ring_dim in [128usize, 256, 512] {
        let mut layout = PadLayout::new(12, 3).unwrap();
        layout.operand_pads = vec![PadIndex(1), PadIndex(5), PadIndex(13)];
        let setup =
            PadCommitmentSetup::<F>::for_layout([0x44u8; 32], ring_dim, 2, &layout).unwrap();
        let params = setup.params();
        assert_eq!(params.num_operand_pads, 3);
        assert_eq!(params.num_regular_pads(), 12);

        let mut rng = ChaCha20Rng::from_seed([0x99u8; 32]);
        let mut p_tr = new_prover_channel(b"akita-zk-pad-operand-test");
        let (committed, _commitment) = commit_pads(&setup, &layout, &mut p_tr, &mut rng).unwrap();
        let opening = committed.opening();

        // Check every operand pad recomposes at coeff_t = 0 and vanishes at coeff_t = 1..64.
        for (op_idx, &pad_index) in layout.operand_pads.iter().enumerate() {
            assert_eq!(
                setup.pad_location(pad_index),
                Some(PadSlotLocation::ConstOp { op_index: op_idx })
            );
            for t in 0..CHALLENGE_RING_DIM {
                let digits: Vec<i8> = (0..PAD_DIGITS_PER_SCALAR)
                    .map(|h| opening.witness_digits()[params.const_op_scalar_offset(op_idx, h, t)])
                    .collect();
                let val = recompose_pad_digits(&digits);
                if t == 0 {
                    assert_eq!(val, committed.pads()[pad_index.0]);
                } else {
                    assert_eq!(val, F::zero());
                }
            }
        }

        // Multiply s_p by c(Y^stride) in i32 and check R_64 linearity on both const_ops and mask_g,
        // AND verify apply_a_p_i32 at large i32 coordinates matches exact ring multiplication.
        let mut c_coeffs = [0i8; 64];
        c_coeffs[0] = 2;
        c_coeffs[13] = -1;
        c_coeffs[47] = 1;
        let c_ring =
            CyclotomicRing::<F, 64>::from_coefficients(c_coeffs.map(|v| F::from_i64(i64::from(v))));
        let stride = params.stride_to_r64();
        let mut c_sp = vec![0i32; params.total_digits()];
        for col in 0..params.total_cols {
            let src = &opening.witness_digits()[col * ring_dim..(col + 1) * ring_dim];
            let dst = &mut c_sp[col * ring_dim..(col + 1) * ring_dim];
            for (k, &ck) in c_coeffs.iter().enumerate() {
                if ck == 0 {
                    continue;
                }
                let shift = k * stride;
                for (j, &s_val) in src.iter().enumerate() {
                    let idx = j + shift;
                    let prod = i32::from(ck) * i32::from(s_val);
                    if idx < ring_dim {
                        dst[idx] += prod;
                    } else {
                        dst[idx - ring_dim] -= prod;
                    }
                }
            }
        }

        // Recompose g(c · s_p) and verify it equals c · g(s_p) in R_64!
        let g_ring = CyclotomicRing::<F, 64>::from_coefficients(*opening.mask_g());
        let expected_cg = c_ring * g_ring;
        let mut actual_cg = [F::zero(); 64];
        for t in 0..64 {
            let mut acc = F::zero();
            let mut pow16 = F::one();
            for h in 0..PAD_DIGITS_PER_SCALAR {
                acc += F::from_i64(i64::from(c_sp[params.mask_g_scalar_offset(h, t)])) * pow16;
                pow16 *= F::from_u64(16);
            }
            actual_cg[t] = acc;
        }
        assert_eq!(actual_cg, *expected_cg.coefficients());

        // Check apply_a_p_i32 linearity with large scaling factor (50_000_000)!
        let scale = 50_000_000i32;
        let scaled: Vec<i32> = opening
            .witness_digits()
            .iter()
            .map(|&d| i32::from(d) * scale)
            .collect();
        let img_scaled = setup.apply_a_p_i32(&scaled).unwrap();
        let f_scale = F::from_i64(i64::from(scale));
        let expected_img: Vec<F> = opening.raw_image().iter().map(|&v| v * f_scale).collect();
        assert_eq!(img_scaled, expected_img);

        let salt_scaled = &scaled[params.salt_digit_offset()..];
        let l_scaled = setup.apply_l_i32(salt_scaled).unwrap();
        let expected_l: [F; 64] = core::array::from_fn(|i| opening.cross_term_image()[i] * f_scale);
        assert_eq!(l_scaled, expected_l);
    }
}
