use akita_algebra::CyclotomicRing;
use akita_error::AkitaError;
use akita_transcript::{new_prover_channel, new_verifier_channel};
use akita_zk_common::*;
use akita_zk_prover::*;
use akita_zk_verifier::*;
use jolt_field::{One, Prime128Offset6A23801F as F, Ring, Zero};
use jolt_transcript::FieldTranscript;
use jolt_zk::masking::{PadIndex, PadLayout, ZkError};
use rand_chacha::ChaCha20Rng;
use rand_core::SeedableRng;

fn g1_transpose(weights: &[F]) -> Vec<F> {
    let len = <F as jolt_field::CanonicalEncoding>::MODULUS_BITS as usize * weights.len();
    let mut out = vec![F::zero(); len];
    TwoLevelBinaryCompression::<F>::add_g1_transpose(weights, F::one(), &mut out).unwrap();
    out
}

fn recompose_pad_digits(digits: &[i8]) -> F {
    digits.iter().rev().fold(F::zero(), |acc, &digit| {
        acc * F::from_u64(16) + F::from_i64(i64::from(digit))
    })
}

#[test]
fn pad_commit_roundtrip_d256_and_d512_and_exact_equations() {
    for (ring_dim, rank_p, num_pads) in [(256usize, 3usize, 137usize), (512, 2, 211)] {
        let layout = PadLayout::new(num_pads - 20, 20).unwrap();
        let params = PadCommitmentParams::new(
            akita_params::SisModulusProfileId::Q128Offset6A23801F,
            ring_dim,
            rank_p,
            &layout,
        )
        .unwrap();
        let setup = PadCommitmentSetup::<F>::new([0x5au8; 32], params).unwrap();

        let mut rng = ChaCha20Rng::from_seed([0x77u8; 32]);
        let mut p_tr = new_prover_channel(b"akita-zk-pad-commit-test");
        let (committed, commitment) = commit_pads(&setup, &layout, &mut p_tr, &mut rng).unwrap();
        assert_eq!(commitment.payload.len(), Q128Profile::COMPRESSION_D2);

        // Mirror on verifier transcript and check identical post-commit challenge.
        let narg = p_tr.narg_string().to_vec();
        let mut v_tr = new_verifier_channel(b"akita-zk-pad-commit-test", &narg);
        let view = receive_pad_commitment(&setup, &layout, commitment.clone(), &mut v_tr).unwrap();
        assert_eq!(view.commitment(), &commitment);
        let p_chal: F = p_tr.challenge().unwrap();
        let v_chal: F = v_tr.challenge().unwrap();
        assert_eq!(p_chal, v_chal);

        let mut changed = commitment.clone();
        changed.run_salt[0] ^= 1;
        let mut other = new_verifier_channel(b"akita-zk-pad-commit-test", &narg);
        receive_pad_commitment(&setup, &layout, changed, &mut other).unwrap();
        let changed_challenge: F = other.challenge().unwrap();
        assert_ne!(p_chal, changed_challenge);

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
            let digits: Vec<i8> = (0..PAD_DIGITS_PER_FIELD_ELEMENT)
                .map(|h| opening.witness_digits()[params.mask_g_scalar_offset(h, i)])
                .collect();
            assert!(digits.iter().all(|&d| (-8..8).contains(&d)));
            assert_eq!(recompose_pad_digits(&digits), g_coeff);
        }
        assert!(opening
            .blinding_digits()
            .iter()
            .all(|&d| (-8..8).contains(&d)));

        // Check exact opening equation A_p applied to the pad segment of s equals t_p and 2-level binary chain:
        //   G_1 xi_1 == t_p, K_1 xi_1 == G_1 xi_2, K_2 xi_2 == cm(t_p), L r_p == cross_term.
        let comp = setup.compression();
        let compression_witness = &opening.compressed().witness;
        let t_p = setup.apply_a_p_i8(opening.witness_digits()).unwrap();
        comp.check(params.image_len, &commitment.payload, compression_witness)
            .unwrap();
        assert_eq!(
            TwoLevelBinaryCompression::<F>::apply_g1(
                params.image_len,
                &compression_witness[..comp.xi1_len()]
            )
            .unwrap(),
            t_p
        );
        assert_eq!(
            setup.apply_l_i8(opening.blinding_digits()).unwrap(),
            *opening.cross_term_image()
        );

        // Verify adjoint identities for A_p^T, L^T, G_1^T, K_1^T, K_2^T!
        let img_w: Vec<F> = (0..params.image_len)
            .map(|i| F::from_u64((i as u64) * 37 + 13))
            .collect();
        let sp_w = setup.eval_a_p_transpose(&img_w).unwrap();
        let xi1_neg_w = g1_transpose(&img_w)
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
        assert_eq!(
            lhs_open_zero,
            F::zero(),
            "pad commitment opening equation failed"
        );

        let r64_w: [F; 64] = core::array::from_fn(|i| F::from_u64((i as u64) * 19 + 7));
        let l_t_w = setup.eval_l_transpose(0, &r64_w).unwrap();
        let lhs_l: F = r64_w
            .iter()
            .zip(opening.cross_term_image())
            .fold(F::zero(), |a, (&w, &y)| a + w * y);
        let rhs_l: F = l_t_w
            .iter()
            .zip(opening.blinding_digits())
            .fold(F::zero(), |a, (&w, &d)| a + w * F::from_i64(i64::from(d)));
        assert_eq!(lhs_l, rhs_l, "L adjoint mismatch at d={ring_dim}");

        let j_w: [F; 32] = core::array::from_fn(|i| F::from_u64((i as u64) * 23 + 5));
        let k1_t = comp.apply_k1_transpose(&j_w).unwrap();
        let g1_neg_t = g1_transpose(&j_w)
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
        assert_eq!(narg2.len(), 32 + 256);
        for end in [0, 31, 32, narg2.len() - 1] {
            let mut truncated = new_verifier_channel(b"akita-zk-pad-narg-test", &narg2[..end]);
            assert!(receive_pad_payload(&setup, &layout, &mut truncated).is_err());
        }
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
        let params = PadCommitmentParams::new(
            akita_params::SisModulusProfileId::Q128Offset6A23801F,
            ring_dim,
            2,
            &layout,
        )
        .unwrap();
        let setup = PadCommitmentSetup::<F>::new([0x33u8; 32], params).unwrap();

        // Small challenge c in R_64 with entries in {-1, 0, 1} and small blinding r_p in {-1, 0, 1}
        // so c * r_p fits in i8.
        let mut c_coeffs = [0i8; 64];
        c_coeffs[0] = 1;
        c_coeffs[7] = -1;
        c_coeffs[31] = 1;
        let c_ring =
            CyclotomicRing::<F, 64>::from_coefficients(c_coeffs.map(|v| F::from_i64(i64::from(v))));

        let mut r_p = vec![0i8; params.blinding_cols * ring_dim];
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
        for col in 0..params.blinding_cols {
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
    let params = PadCommitmentParams::new(
        akita_params::SisModulusProfileId::Q128Offset6A23801F,
        256,
        3,
        &layout,
    )
    .unwrap();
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
                let digits: Vec<i8> = (0..PAD_DIGITS_PER_FIELD_ELEMENT)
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

        // Multiply the pad segment of s by c(Y^stride) in i32 and check R_64 linearity on both const_ops and mask_g,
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

        // Verify that multiplication by c commutes with recomposition by g in R_64.
        let g_ring = CyclotomicRing::<F, 64>::from_coefficients(*opening.mask_g());
        let expected_cg = c_ring * g_ring;
        let mut actual_cg = [F::zero(); 64];
        for t in 0..64 {
            let mut acc = F::zero();
            let mut pow16 = F::one();
            for h in 0..PAD_DIGITS_PER_FIELD_ELEMENT {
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

        let blinding_scaled = &scaled[params.blinding_digit_offset()..];
        let l_scaled = setup.apply_l_i32(blinding_scaled).unwrap();
        let expected_l: [F; 64] = core::array::from_fn(|i| opening.cross_term_image()[i] * f_scale);
        assert_eq!(l_scaled, expected_l);
    }
}

#[test]
fn q64_compression_roundtrip_checks_both_binary_maps() {
    use akita_types::zk::ImageCompressor;
    use jolt_field::Prime64Offset59 as Base;
    type Compressor = TwoLevelBinaryCompression<Base, 64, 32, 4>;
    let setup = Compressor::new([0xa7; 32], 128).unwrap();
    let image = (0..128).map(|i| -Base::from_u64(i + 1)).collect::<Vec<_>>();
    let mut proof = PreparedCompression(&setup).compress(&image).unwrap();
    assert_eq!(proof.payload.len(), 32);
    assert_eq!(proof.witness.len(), (128 + 64) * 64);
    setup
        .check(image.len(), &proof.payload, &proof.witness)
        .unwrap();
    assert_eq!(
        Compressor::apply_g1(image.len(), &proof.witness[..setup.xi1_len()]).unwrap(),
        image
    );
    proof.payload[0] += Base::one();
    assert!(setup
        .check(image.len(), &proof.payload, &proof.witness)
        .is_err());
}

#[test]
fn q64_ext2_pad_commitment_opens_both_components() {
    use jolt_field::{Ext2, ExtField, Prime64Offset59 as Base};
    type Claim = Ext2<Base>;
    type Setup = PadCommitmentSetup<Base, Claim, 64, 32, 4>;
    let mut layout = PadLayout::new(3, 0).unwrap();
    layout.operand_pads = vec![PadIndex(1)];
    let setup = Setup::for_layout([82; 32], 256, 2, &layout).unwrap();
    let mut rng = ChaCha20Rng::from_seed([26; 32]);
    let mut prover = new_prover_channel(b"q64-ext2-pad");
    let (committed, commitment) = commit_pads(&setup, &layout, &mut prover, &mut rng).unwrap();
    let wire = prover.narg_string().to_vec();
    let mut verifier = new_verifier_channel(b"q64-ext2-pad", &wire);
    receive_pad_commitment(&setup, &layout, commitment.clone(), &mut verifier).unwrap();
    let p: Claim = prover.challenge().unwrap();
    let v: Claim = verifier.challenge().unwrap();
    assert_eq!(p, v);
    assert_eq!(commitment.payload.len(), 32);
    let opening = committed.opening();
    let params = setup.params();
    let digits = opening.witness_digits();
    for (slot, &value) in committed.pads().iter().enumerate() {
        assert_ne!(value.base_coefficient(1), Base::zero());
        for k in 0..2 {
            let mut rebuilt = Base::zero();
            for h in (0..16).rev() {
                let plane = k * 16 + h;
                let pos = match setup.pad_location(PadIndex(slot)).unwrap() {
                    PadSlotLocation::Regular { regular_slot } => regular_slot * 32 + plane,
                    PadSlotLocation::ConstOp { op_index } => {
                        params.const_op_scalar_offset(op_index, plane, 0)
                    }
                };
                rebuilt = rebuilt * Base::from_u64(16) + Base::from_i64(i64::from(digits[pos]));
            }
            assert_eq!(value.base_coefficient(k), rebuilt);
        }
    }
    assert_eq!(opening.mask_g()[0], Claim::zero());
    for component in 0..2 {
        let weights = core::array::from_fn(|i| Base::from_u64(7 + i as u64));
        let transpose = setup.eval_l_transpose(component, &weights).unwrap();
        let lhs = weights
            .iter()
            .zip(opening.cross_term_image())
            .map(|(&w, l)| w * l.base_coefficient(component))
            .sum::<Base>();
        let rhs = transpose
            .iter()
            .zip(opening.blinding_digits())
            .map(|(&w, &s)| w * Base::from_i64(i64::from(s)))
            .sum::<Base>();
        assert_eq!(lhs, rhs);
    }
    setup
        .compression()
        .check(
            params.image_len,
            &commitment.payload,
            &opening.compressed().witness,
        )
        .unwrap();
}

#[test]
fn pad_adjoint_handles_every_residual_column_offset() {
    use akita_algebra::offset_eq::eq_eval_at_index;
    use akita_zk_common::completion::weights::PadAdjoint;
    let layout = PadLayout::new(8, 2).unwrap();
    let point: [F; 18] = core::array::from_fn(|i| F::from_u64(3 + i as u64));
    let lane_weights = core::array::from_fn(|i| F::from_u64(5 + i as u64));
    for (d, rank) in [(128, 6), (256, 3), (512, 2)] {
        let setup = PadCommitmentSetup::<F>::for_layout([91; 32], d, rank, &layout).unwrap();
        let params = setup.params();
        for offset in (d..2 * d).step_by(64) {
            let mut expected = F::zero();
            for (h, radix) in setup.radix_weights().into_iter().enumerate() {
                for (t, &weight) in lane_weights.iter().enumerate() {
                    let index = offset + params.mask_g_scalar_offset(h, t);
                    expected += radix * weight * eq_eval_at_index(&point, index);
                }
            }
            let got = PadAdjoint::components(&setup, offset, &point)
                .unwrap()
                .map(|factor| {
                    factor.scalar_radix(params.mask_g_scalar_offset(0, 0))
                        * factor.lane_dot(&lane_weights)
                })
                .fold(F::zero(), |x, y| x + y);
            assert_eq!(got, expected, "d={d}, offset={offset}");
        }
    }
}
