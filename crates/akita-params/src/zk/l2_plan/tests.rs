use super::*;

/// Headline operating-point input approximating `T = 2^24, k = 3` from
/// `whiteout-l2-option-a-params.md` Table 1A.
fn headline_k3_input(alpha: u32, ring_dimension: Option<usize>) -> AkitaZkL2Input {
    AkitaZkL2Input {
        modulus: SisModulusProfileId::Q128Offset6A23801F,
        claim_extension_degree: 1,
        rej1_alpha: alpha,
        ring_dimension,
        residual_witness_priv_len: 1_736_324,
        residual_witness_pub_len: 0,
        residual_witness_abs_bound: 8,
        residual_block_count: 13,
        residual_block_cells: 131_072,
        residual_pub_block_count: 0,
        min_inner_rows: 256,
        outer_slices: 1,
        outer_digits: 32,
        outer_digit_abs_bound: 8,
        pad_cells: 24_576,
        operand_pad_cells: 16 * 16 * 64,
        operand_pad_l2_sq: 16 * 16 * 128 * 128,
        challenge_op_norm: DEFAULT_CHALLENGE_OP_NORM,
        weak_opening_factor: DEFAULT_WEAK_OPENING_FACTOR,
        projection_honest_abort_bits: DEFAULT_PROJECTION_HONEST_ABORT_BITS,
        box_cap_failure_bits: DEFAULT_BOX_CAP_FAILURE_BITS,
    }
}

#[test]
fn auto_dimension_selects_d256_for_headline_k3_points() {
    // alpha = 16 -> 3 x R_256 (768 rows beats 2 x R_512 = 1024 rows)
    let plan16 = AkitaZkL2Plan::select(&headline_k3_input(16, None)).unwrap();
    assert_eq!(plan16.ring_dimension, 256);
    assert_eq!(
        (plan16.inner_rank, plan16.outer_rank, plan16.rank_p),
        (3, 3, 3)
    );
    assert_eq!(plan16.residual_blinding_cols, 97);
    assert_eq!(plan16.pad_blinding_cols, 105);
    assert_eq!(plan16.projection.nu_z(), 22);
    assert_eq!(plan16.projection.num_layers(), 3);
    assert!(plan16.l_box_cap < 50_000_000);

    // alpha = 32 -> 4 x R_256 (ties 2 x R_512 on 1024 rows, wins on smaller n_z and d)
    let plan32 = AkitaZkL2Plan::select(&headline_k3_input(32, None)).unwrap();
    assert_eq!(plan32.ring_dimension, 256);
    assert_eq!(
        (plan32.inner_rank, plan32.outer_rank, plan32.rank_p),
        (4, 4, 4)
    );
    assert_eq!(plan32.residual_blinding_cols, 129);
    assert_eq!(plan32.pad_blinding_cols, 137);
    assert_eq!(plan32.projection.nu_z(), 22);
    assert!(plan32.l_box_cap < 100_000_000);

    // Explicit d = 512 enforces MIN_RESIDUAL_SIGMA_BINDING_RANK >= 2 -> 2 x R_512
    let plan512 = AkitaZkL2Plan::select(&headline_k3_input(32, Some(512))).unwrap();
    assert_eq!(plan512.ring_dimension, 512);
    assert_eq!(
        (plan512.inner_rank, plan512.outer_rank, plan512.rank_p),
        (2, 2, 2)
    );
    assert_eq!(plan512.residual_blinding_cols, 65);
    assert_eq!(plan512.pad_blinding_cols, 69);
    assert_eq!(plan512.projection.nu_z(), 22);

    // Explicit d = 128 also works (7 x R_128 at alpha = 32).
    let plan128 = AkitaZkL2Plan::select(&headline_k3_input(32, Some(128))).unwrap();
    assert_eq!(plan128.ring_dimension, 128);
    assert!(plan128.inner_rank >= 6 && plan128.outer_rank >= 6 && plan128.rank_p >= 6);
}

#[test]
fn small_synthetic_instance_selects_valid_plan() {
    let input = AkitaZkL2Input {
        modulus: SisModulusProfileId::Q128Offset6A23801F,
        claim_extension_degree: 1,
        rej1_alpha: 16,
        ring_dimension: None,
        residual_witness_priv_len: 1024,
        residual_witness_pub_len: 0,
        residual_witness_abs_bound: 8,
        residual_block_count: 1,
        residual_block_cells: 1024,
        residual_pub_block_count: 0,
        min_inner_rows: 256,
        outer_slices: 1,
        outer_digits: 32,
        outer_digit_abs_bound: 8,
        pad_cells: 1024,
        operand_pad_cells: 1024,
        operand_pad_l2_sq: 16 * 128 * 128,
        challenge_op_norm: DEFAULT_CHALLENGE_OP_NORM,
        weak_opening_factor: DEFAULT_WEAK_OPENING_FACTOR,
        projection_honest_abort_bits: 129,
        box_cap_failure_bits: 40,
    };
    let plan = AkitaZkL2Plan::select(&input).unwrap();
    assert!(matches!(plan.ring_dimension, 256 | 512));
    assert!(plan.inner_rank >= MIN_RESIDUAL_SIGMA_BINDING_RANK);
    assert!(plan.outer_rank >= MIN_RESIDUAL_SIGMA_BINDING_RANK);
    assert!(plan.rank_p >= MIN_RESIDUAL_SIGMA_BINDING_RANK);
    assert!(plan.n_z <= plan.projection.domain_len());
}

#[test]
fn rejects_invalid_modulus_dimension_and_excessive_alpha() {
    let mut bad_mod = headline_k3_input(16, None);
    bad_mod.modulus = SisModulusProfileId::Q64Offset59;
    assert!(matches!(
        AkitaZkL2Plan::select(&bad_mod),
        Err(AkitaError::InvalidSetup(_))
    ));

    let bad_dim = headline_k3_input(16, Some(64));
    assert!(matches!(
        AkitaZkL2Plan::select(&bad_dim),
        Err(AkitaError::InvalidSetup(_))
    ));

    // Huge alpha blows past the 2^84 L2 SIS table ceiling and fails closed.
    let huge_alpha = headline_k3_input(2048, None);
    assert!(matches!(
        AkitaZkL2Plan::select(&huge_alpha),
        Err(AkitaError::InvalidSetup(_))
    ));
}

#[test]
fn exact_box_cap_and_private_public_split() {
    // At sigma = 16 and n=3, ceil(log2(2*n)) = 3. The exact
    // squared-cap argument is 355 * (3 + 40) before the square root.
    let cap = gaussian_box_cap(16.0, 3, 40).unwrap();
    assert_eq!(cap, 124);
    assert!(gaussian_box_cap(MAX_GAUSSIAN_SIGMA, 1 << 26, 200).is_err());

    let mut input = headline_k3_input(16, Some(256));
    input.residual_witness_pub_len = 128;
    let plan = AkitaZkL2Plan::select(&input).unwrap();
    assert!(plan.h_priv_bound > 0);
    assert!(plan.h_pub_bound > 0);
    assert_eq!(plan.h_priv_bound + plan.h_pub_bound, plan.h_z_bound);
}

#[test]
fn q64_extension_certifies_single_limb_response_at_each_dimension() {
    for alpha in [13, 16] {
        for d in [128, 256, 512] {
            let input = AkitaZkL2Input {
                modulus: SisModulusProfileId::Q64Offset59,
                claim_extension_degree: 2,
                residual_witness_priv_len: 2048,
                residual_block_count: 1,
                residual_block_cells: 2048,
                outer_digits: 16,
                operand_pad_cells: 2048,
                pad_cells: 2048,
                ..headline_k3_input(alpha, Some(d))
            };
            let plan = AkitaZkL2Plan::select(&input).unwrap();
            assert_eq!(plan.ring_dimension, d);
            assert_eq!(plan.projection.modulus(), input.modulus.modulus());
            assert!(plan.h_z_bound < input.modulus.modulus());
            assert_eq!(
                plan.pad_blinding_cols,
                blinding_cols_for(
                    HiddenImage {
                        rows: plan.rank_p,
                        ring_dim: d,
                        modulus: input.modulus,
                        hidden: HiddenRows::StrideZero(2)
                    },
                    DigitAlphabet { log_basis: 4 }
                )
                .unwrap()
            );
        }
    }
}

#[test]
fn transport_mod5_headline_k3_and_rejects_public_or_crt_overflow() {
    let mut input = headline_k3_input(32, Some(256));
    input.weak_opening_factor = TRANSPORT_MOD5_WEAK_OPENING_FACTOR;
    let plan = AkitaZkTransportL2Plan::select(&input).unwrap();
    assert_eq!(plan.base.ring_dimension, 256);
    assert_eq!(plan.base.n_pub, 0);
    assert!(plan.base.l_box_cap <= TRANSPORT_MOD5_MAX_L_BOX);
    assert!(plan.base.l_box_cap < (1 << 20)); // fits Z21Transport
    assert!(81u128 * u128::from(plan.scale_k).pow(2) >= 169u128 * plan.s_priv_l2_sq_bound);
    assert_eq!(plan.base.gaussian_sigma, 4.5 * (plan.scale_k as f64));

    // Fix 2: public coordinates must fail closed.
    let mut pub_input = input;
    pub_input.residual_witness_pub_len = 256;
    assert!(AkitaZkTransportL2Plan::select(&pub_input).is_err());

    // Wrong weak-opening factor must fail closed.
    let mut bad_factor = input;
    bad_factor.weak_opening_factor = DEFAULT_WEAK_OPENING_FACTOR;
    assert!(AkitaZkTransportL2Plan::select(&bad_factor).is_err());

    // Fix 3: CRT correlation overflow must fail closed.
    assert!(check_transport_mod5_crt_range(1e12, 1 << 26, 1u128 << 50).is_err());
}
