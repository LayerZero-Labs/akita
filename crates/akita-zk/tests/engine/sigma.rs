use akita_algebra::CyclotomicRing;
use akita_transcript::{new_prover_channel, new_verifier_channel};
use akita_zk::pad_commit::commit_pads;
use akita_zk::*;
use jolt_field::{One, Prime128Offset6A23801F as F, Ring, Zero};
use jolt_zk::masking::{AffineRow, PadIndex, ProductOperand, ResidualRelation};
use jolt_zk::masking::{MaskedOperand, PadLayout, ProductPair, ProductRow};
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
    check_sigma::<F, F, Q128Profile, 128, 32, 16, 6, FIRST_MSG_SLICES>(8);
}

#[test]
fn q64_ext2_sigma_product_and_affine_transcript() {
    use jolt_field::{Ext2, Prime64Offset59};
    for digit_bound in [8, 9] {
        check_sigma::<Prime64Offset59, Ext2<Prime64Offset59>, Q64Ext2Profile, 64, 64, 32, 4, 1>(
            digit_bound,
        );
    }
}

fn check_sigma<
    B,
    E,
    P,
    const D: usize,
    const D1: usize,
    const D2: usize,
    const N: usize,
    const S: usize,
>(
    digit_bound: u128,
) where
    B: jolt_field::Field + jolt_field::CanonicalEncoding + spongefish::Encoding,
    E: jolt_field::ExtField<B>
        + jolt_field::Unreduced
        + jolt_transcript::ChallengeCodec
        + spongefish::Encoding,
    P: AkitaZkProfile<Field = B, ExtField = E>,
    akita_transcript::ProverChannel: jolt_transcript::FieldTranscript<E>,
    for<'a> akita_transcript::VerifierChannel<'a>: jolt_transcript::FieldTranscript<E>,
{
    let mut layout = PadLayout::new(6, 2).unwrap();
    layout.operand_pads = vec![PadIndex(0), PadIndex(2)];
    let pad_setup =
        PadCommitmentSetup::<B, E, D1, D2, N>::for_layout([0x11u8; 32], 256, 3, &layout).unwrap();
    let first_msg_len = SigmaWitnessLayout::compute_first_msg_len(None, &pad_setup);
    let first_msg_setup =
        FirstMessageCommitSetup::<B, D, D1, D2, N, S>::new([0x22u8; 32], first_msg_len).unwrap();
    let wit_layout = SigmaWitnessLayout::compute(None, &pad_setup, &first_msg_setup).unwrap();

    let mut rng = ChaCha20Rng::from_seed([0x33u8; 32]);
    let mut p_tr = new_prover_channel(b"akita-zk-sigma-unit-test");
    let (committed, _pad_cm) = commit_pads(&pad_setup, &layout, &mut p_tr, &mut rng).unwrap();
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

    // Both the tight radix-16 bound and a looser public bound are valid.
    let b_sq = wit_layout.n_z as u128 * digit_bound.pow(2);
    let sigma_params = SigmaParams::from_bounds::<P>(wit_layout.n_z, b_sq).unwrap();

    let out = prove_sigma(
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
    .expect("sigma prove must succeed");

    assert!(out.attempts_used >= 1);
    assert_eq!(out.z.len(), wit_layout.n_z);
    assert_eq!(out.aux.len(), wit_layout.n_aux);
    assert!(out.aux.iter().all(|&d| d == 0 || d == -1));
    let z_norm_sq: u128 = out
        .z
        .iter()
        .map(|&v| (i64::from(v) * i64::from(v)) as u128)
        .sum();
    assert!(z_norm_sq <= sigma_params.z_l2_sq_bound);
    assert!(out
        .z
        .iter()
        .all(|v| v.unsigned_abs() <= sigma_params.z_linf_bound));
    assert!(out.lift.is_admissible());
    assert_eq!(out.message.lift, out.lift.encode());

    // Replay on verifier transcript and check exact challenge identity!
    let mut v_tr = new_verifier_channel(b"akita-zk-sigma-unit-test", p_tr.narg_string());
    let _v_view = receive_pad_commitment(&pad_setup, &layout, _pad_cm, &mut v_tr).unwrap();
    let v_state = verify_sigma_transcript(&relation, &pad_setup, false, &out.message, &mut v_tr)
        .expect("sigma verify transcript");
    assert_eq!(v_state.lift, out.lift);
    assert_eq!(v_state.quadratic.kappa_const, out.quadratic.kappa_const);
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_sigma_linear_map_matches_sequential() {
    let mut pad_layout = PadLayout::new(4, 1).unwrap();
    pad_layout.operand_pads = vec![PadIndex(0), PadIndex(1)];
    let pad_setup = PadCommitmentSetup::<F>::for_layout([0x51; 32], 128, 2, &pad_layout).unwrap();
    assert!(pad_setup.params().total_cols > 16);
    let first_msg_len = SigmaWitnessLayout::compute_first_msg_len(None, &pad_setup);
    let first_message = FirstMessageCommitSetup::<_, 128, 32, 16, 6, FIRST_MSG_SLICES>::new(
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
