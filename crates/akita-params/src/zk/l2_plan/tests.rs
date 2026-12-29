use super::*;

/// Residual layout for a trace of about 2^24 steps with cut level 3.
fn headline_k3_input(ring_dimension: Option<usize>) -> AkitaZkL2Input {
    AkitaZkL2Input {
        modulus: SisModulusProfileId::Q128Offset6A23801F,
        claim_extension_degree: 1,
        ring_dimension,
        residual_witness_len: 1_736_324,
        residual_witness_abs_bound: 8,
        residual_block_count: 13,
        residual_block_cells: 131_072,
        min_inner_rows: 256,
        outer_slices: 1,
        outer_digits: 32,
        outer_digit_abs_bound: 8,
        pad_cells: 24_576,
        operand_pad_cells: 16 * 16 * 64,
        projection_honest_abort_bits: DEFAULT_PROJECTION_HONEST_ABORT_BITS,
    }
}

#[test]
fn auto_dimension_selects_d256_for_headline_k3_points() {
    // Three R_256 rows cost less than two R_512 rows per matrix.
    let plan = AkitaZkL2Plan::select(&headline_k3_input(None)).unwrap();
    assert_eq!(plan.ring_dimension, 256);
    assert_eq!((plan.inner_rank, plan.outer_rank, plan.rank_p), (3, 3, 3));
    assert_eq!(plan.residual_blinding_cols, 97);
    assert_eq!(plan.pad_blinding_cols, 105);
    assert_eq!(plan.projection.nu_z(), 22);
    assert_eq!(plan.projection.num_layers(), 3);
    assert_eq!(plan.n_z, 2_148_484);
    assert_eq!(plan.sigma, 46_729);
    assert_eq!(plan.z_l2_sq_bound, 4_752_211_135_437_120);
    assert_eq!(plan.z_linf_bound, 436_769);
    assert_eq!(plan.collision_l2_sq, 1536 * 1536 * plan.z_l2_sq_bound);
    assert_eq!(plan.sis_l2_key.collision_l2_sq, 1 << 74);

    // At the largest admitted witness magnitude the ranks tie in scalar
    // rows. The smaller response breaks the tie in favor of d = 256.
    let wide = AkitaZkL2Plan::select(&AkitaZkL2Input {
        residual_witness_abs_bound: 127,
        ..headline_k3_input(None)
    })
    .unwrap();
    assert_eq!(wide.ring_dimension, 256);
    assert_eq!((wide.inner_rank, wide.outer_rank, wide.rank_p), (4, 4, 4));
    assert_eq!(wide.residual_blinding_cols, 129);
    assert_eq!(wide.pad_blinding_cols, 137);
    assert_eq!(wide.projection.nu_z(), 22);
    assert_eq!(wide.z_linf_bound, 6_260_388);

    // Explicit d = 512 enforces MIN_RESIDUAL_SIGMA_BINDING_RANK >= 2 -> 2 x R_512
    let plan512 = AkitaZkL2Plan::select(&headline_k3_input(Some(512))).unwrap();
    assert_eq!(plan512.ring_dimension, 512);
    assert_eq!(
        (plan512.inner_rank, plan512.outer_rank, plan512.rank_p),
        (2, 2, 2)
    );
    assert_eq!(plan512.residual_blinding_cols, 65);
    assert_eq!(plan512.pad_blinding_cols, 69);
    assert_eq!(plan512.projection.nu_z(), 22);

    // Explicit d = 128 also works.
    let plan128 = AkitaZkL2Plan::select(&headline_k3_input(Some(128))).unwrap();
    assert_eq!(plan128.ring_dimension, 128);
    assert_eq!(
        (plan128.inner_rank, plan128.outer_rank, plan128.rank_p),
        (6, 6, 6)
    );
}

#[test]
fn small_synthetic_instance_selects_valid_plan() {
    let input = AkitaZkL2Input {
        modulus: SisModulusProfileId::Q128Offset6A23801F,
        claim_extension_degree: 1,
        ring_dimension: None,
        residual_witness_len: 1024,
        residual_witness_abs_bound: 8,
        residual_block_count: 1,
        residual_block_cells: 1024,
        min_inner_rows: 256,
        outer_slices: 1,
        outer_digits: 32,
        outer_digit_abs_bound: 8,
        pad_cells: 1024,
        operand_pad_cells: 1024,
        projection_honest_abort_bits: 129,
    };
    let plan = AkitaZkL2Plan::select(&input).unwrap();
    assert!(matches!(plan.ring_dimension, 256 | 512));
    assert!(plan.inner_rank >= MIN_RESIDUAL_SIGMA_BINDING_RANK);
    assert!(plan.outer_rank >= MIN_RESIDUAL_SIGMA_BINDING_RANK);
    assert!(plan.rank_p >= MIN_RESIDUAL_SIGMA_BINDING_RANK);
    assert!(plan.n_z <= plan.projection.domain_len());
}

#[test]
fn rejects_invalid_geometry_and_out_of_table_collisions() {
    let mut bad_mod = headline_k3_input(None);
    bad_mod.modulus = SisModulusProfileId::Q64Offset59;
    assert!(matches!(
        AkitaZkL2Plan::select(&bad_mod),
        Err(AkitaError::InvalidSetup(_))
    ));

    let bad_dim = headline_k3_input(Some(64));
    assert!(matches!(
        AkitaZkL2Plan::select(&bad_dim),
        Err(AkitaError::InvalidSetup(_))
    ));

    let input = headline_k3_input(Some(256));
    for invalid in [
        AkitaZkL2Input {
            residual_witness_abs_bound: 128,
            ..input
        },
        AkitaZkL2Input {
            outer_digit_abs_bound: 128,
            ..input
        },
        AkitaZkL2Input {
            operand_pad_cells: 63,
            ..input
        },
        AkitaZkL2Input {
            residual_witness_len: usize::MAX,
            ..input
        },
        AkitaZkL2Input {
            residual_block_count: usize::MAX,
            ..input
        },
    ] {
        assert!(matches!(
            AkitaZkL2Plan::select(&invalid),
            Err(AkitaError::InvalidSetup(_))
        ));
    }

    // The width still fits, but 1536² H_z exceeds the 2^84 table. The
    // dimension search reports the failure at both dimensions.
    let large = AkitaZkL2Input {
        residual_witness_len: 1 << 25,
        residual_witness_abs_bound: 32,
        ..input
    };
    assert!(matches!(
        AkitaZkL2Plan::select(&large),
        Err(AkitaError::InvalidSetup(msg)) if msg.contains("collision_l2_sq")
    ));
    assert!(matches!(
        AkitaZkL2Plan::select(&AkitaZkL2Input {
            ring_dimension: None,
            ..large
        }),
        Err(AkitaError::InvalidSetup(msg))
            if msg.contains("collision_l2_sq") && msg.contains("d=256: ") && msg.contains("d=512: ")
    ));
}

#[test]
fn transport_arithmetic_limits_and_strict_modulus_bound() {
    let q = SisModulusProfileId::Q128Offset6A23801F.modulus();
    let max_b_sq = u128::from((1u32 << 20) - 1).pow(2) / 16;
    let bounds = ResponseBounds::new(q, 1 << 27, max_b_sq).unwrap();
    assert_eq!(bounds.sigma, (1 << 20) - 1);
    assert!(bounds.z_linf_bound < 1 << 31);
    assert!(ResponseBounds::new(q, 1 << 27, max_b_sq + 1).is_err());
    assert!(ResponseBounds::new(q, (1 << 27) + 1, 1).is_err());
    assert!(ResponseBounds::new(q, 0, 1).is_err());
    assert!(ResponseBounds::new(q, 1, 0).is_err());
    assert!(ResponseBounds::new(q, 1, u128::MAX).is_err());
    assert!(ResponseBounds::new(bounds.z_l2_sq_bound, 1 << 27, max_b_sq).is_err());
    assert!(ResponseBounds::new(bounds.z_l2_sq_bound + 1, 1 << 27, max_b_sq).is_ok());
}

#[test]
fn public_coordinates_increase_both_length_and_width() {
    let mut input = headline_k3_input(Some(256));
    let base = AkitaZkL2Plan::select(&input).unwrap();
    // Append 128 public coordinates to the residual witness.
    input.residual_witness_len += 128;
    let plan = AkitaZkL2Plan::select(&input).unwrap();
    assert_eq!(plan.n_z, base.n_z + 128);
    assert!(plan.sigma > base.sigma);
    let b_sq = (plan.n_z - input.operand_pad_cells + input.operand_pad_cells / 64) as u128 * 64;
    assert!(u128::from(plan.sigma - 1).pow(2) < 16 * b_sq);
    assert!(u128::from(plan.sigma).pow(2) >= 16 * b_sq);
    assert!(plan.z_l2_sq_bound > base.z_l2_sq_bound);
    assert_eq!(plan.projection.h_z_bound(), plan.z_l2_sq_bound);
    assert_eq!(plan.projection.z_abs_cap(), u64::from(plan.z_linf_bound));
}

#[test]
fn q64_extension_certifies_single_limb_response_at_each_dimension() {
    for witness_len in [2048, 4096] {
        for d in [128, 256, 512] {
            let input = AkitaZkL2Input {
                modulus: SisModulusProfileId::Q64Offset59,
                claim_extension_degree: 2,
                residual_witness_len: witness_len,
                residual_block_count: 1,
                residual_block_cells: witness_len,
                outer_digits: 16,
                operand_pad_cells: 2048,
                pad_cells: 2048,
                ..headline_k3_input(Some(d))
            };
            let plan = AkitaZkL2Plan::select(&input).unwrap();
            assert_eq!(plan.ring_dimension, d);
            assert_eq!(plan.projection.modulus(), input.modulus.modulus());
            assert!(plan.z_l2_sq_bound < input.modulus.modulus());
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

/// Configuration whose residual rank floor `fixed_residual_input` uses.
fn fixed_residual_config() -> AkitaZkConfig {
    AkitaZkConfig::new(3, 7, 256).unwrap()
}

fn fixed_residual_input() -> AkitaZkL2Input {
    let mut input = headline_k3_input(Some(256));
    input.min_inner_rows = 3 * 256;
    input.residual_witness_len = input.residual_block_count * input.residual_block_cells;
    input
}

#[test]
fn fixed_residual_charges_only_live_digits_but_keeps_the_full_response() {
    let input = fixed_residual_input();
    let witness = input.residual_witness_len - 1024;
    let pads = input.pad_cells + input.operand_pad_cells / 64 - 96;
    let plan =
        AkitaZkL2Plan::select_for_residual(fixed_residual_config(), &input, witness, pads, 4)
            .unwrap();
    let base = AkitaZkL2Plan::select(&input).unwrap();
    assert_eq!(plan.outer_rank, 4);
    assert_eq!(
        plan.n_z,
        base.n_z + (plan.residual_blinding_cols - base.residual_blinding_cols) * 256
    );
    let live = plan.n_z - 1024 - 96 - input.operand_pad_cells / 64 * 63;
    assert_eq!(Some(plan.sigma), gaussian_width(live as u128 * 64));
    assert_eq!(
        Some(plan.z_l2_sq_bound),
        z_l2_sq_bound(plan.sigma, plan.n_z)
    );
    for (w, p, rank) in [
        (0, pads, 4),
        (input.residual_witness_len + 1, pads, 4),
        (witness, pads + 97, 4),
        (witness, pads, 1),
        (witness, pads, 2),
    ] {
        assert!(
            AkitaZkL2Plan::select_for_residual(fixed_residual_config(), &input, w, p, rank)
                .is_err()
        );
    }
}

#[test]
fn fixed_residual_requires_padded_length_to_match_block_capacity() {
    let input = fixed_residual_input();
    let pads = input.pad_cells + input.operand_pad_cells / 64 - 96;
    let original = headline_k3_input(Some(256)).residual_witness_len;
    for padded in [
        original,
        input.residual_witness_len - 1,
        input.residual_witness_len + 1,
    ] {
        let invalid = AkitaZkL2Input {
            residual_witness_len: padded,
            ..input
        };
        assert!(matches!(
            AkitaZkL2Plan::select_for_residual(
                fixed_residual_config(),
                &invalid,
                padded - 1024,
                pads,
                4
            ),
            Err(AkitaError::InvalidSetup(_))
        ));
    }
}

#[test]
fn fixed_residual_rejects_missing_dimension_partial_rows_and_overflow() {
    let input = fixed_residual_input();
    let witness = input.residual_witness_len;
    let pads = input.pad_cells + input.operand_pad_cells / 64;
    AkitaZkL2Plan::select_for_residual(fixed_residual_config(), &input, witness, pads, 4).unwrap();
    for invalid in [
        AkitaZkL2Input {
            ring_dimension: None,
            ..input
        },
        AkitaZkL2Input {
            min_inner_rows: input.min_inner_rows + 1,
            ..input
        },
        AkitaZkL2Input {
            pad_cells: usize::MAX,
            ..input
        },
        AkitaZkL2Input {
            residual_block_cells: usize::MAX,
            ..input
        },
    ] {
        assert!(matches!(
            AkitaZkL2Plan::select_for_residual(fixed_residual_config(), &invalid, witness, pads, 4),
            Err(AkitaError::InvalidSetup(_))
        ));
    }
}

#[test]
fn fixed_residual_rejects_an_inner_rank_below_the_collision_bound() {
    // The headline layout needs rank 3 at d = 256. A committed A_res of
    // rank 2 is a whole number of rows and meets the rank-two minimum, so
    // only the certification of the ranks rejects it.
    let input = AkitaZkL2Input {
        min_inner_rows: 2 * 256,
        ..fixed_residual_input()
    };
    let witness = input.residual_witness_len;
    let pads = input.pad_cells + input.operand_pad_cells / 64;
    assert!(matches!(
        AkitaZkL2Plan::select_for_residual(fixed_residual_config(), &input, witness, pads, 4),
        Err(AkitaError::InvalidSetup(message)) if message.contains("do not cover")
    ));
}

#[test]
fn fixed_residual_rejects_a_response_outside_the_floor_range() {
    // At the largest witness digit the response cap exceeds the signed
    // 20-bit range that the Q128 floor at D = 7 covers. D = 8 takes its
    // floor from the coefficient-bound table and covers any response.
    let input = AkitaZkL2Input {
        residual_witness_abs_bound: 127,
        ..fixed_residual_input()
    };
    let witness = input.residual_witness_len;
    let pads = input.pad_cells + input.operand_pad_cells / 64;
    assert!(matches!(
        AkitaZkL2Plan::select_for_residual(fixed_residual_config(), &input, witness, pads, 4),
        Err(AkitaError::InvalidSetup(message)) if message.contains("rank floor covers")
    ));
    let d8 = AkitaZkConfig::new(3, 8, 256).unwrap();
    assert!(!matches!(
        AkitaZkL2Plan::select_for_residual(d8, &input, witness, pads, 4),
        Err(AkitaError::InvalidSetup(message)) if message.contains("rank floor covers")
    ));
}
