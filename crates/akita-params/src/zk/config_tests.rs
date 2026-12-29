use super::*;

#[test]
fn transport_prefix_buckets_cover_their_response_domains() {
    // Invert the coefficient cap at each ceil(log2 N). The norm
    // multiplier is monotone within a bin, so use its largest N.
    for range in [Q64_RESIDUAL_RESPONSE, Q128_RESIDUAL_RESPONSE] {
        let cap = (1u128 << (range.coeff_bits - 1)) - 1;
        let largest = (0..=range.max_log_len)
            .map(|log_n| {
                let n = 1usize << log_n;
                let sigma_sq = cap.pow(2) * 256 / (355 * (41 + u128::from(log_n)));
                let sigma = sigma_sq.isqrt() as u32;
                assert!(u128::from(transport::z_linf_bound(sigma, n).unwrap()) <= cap);
                assert!(u128::from(transport::z_linf_bound(sigma + 1, n).unwrap()) > cap);
                transport::z_l2_sq_bound(sigma, n).unwrap()
                    * u128::from(transport::WEAK_OPENING_FACTOR).pow(2)
            })
            .max()
            .unwrap();
        assert_eq!(largest.next_power_of_two(), range.collision_sq);
    }
    let cfg = AkitaZkConfig::DEFAULT;
    assert_eq!(
        cfg.residual_sigma_binding_min_rank(SisModulusProfileId::Q64Offset59, 128, 512),
        Some(10)
    );
    assert_eq!(
        cfg.residual_sigma_binding_min_rank(SisModulusProfileId::Q128Offset6A23801F, 256, 512),
        Some(3)
    );
}

#[test]
fn residual_responses_must_stay_inside_the_floor_range() {
    let q64 = SisModulusProfileId::Q64Offset59;
    let q128 = SisModulusProfileId::Q128Offset6A23801F;
    let d7 = AkitaZkConfig::DEFAULT;
    let d8 = AkitaZkConfig::new(3, 8, 128).unwrap();
    for (config, profile, d, max_n, max_coeff) in [
        (d7, q64, 128, 1 << 20, (1 << 18) - 1),
        (d8, q64, 512, 1 << 20, (1 << 18) - 1),
        (d7, q128, 128, 1 << 27, (1 << 19) - 1),
        (d7, q128, 256, 1 << 27, (1 << 19) - 1),
    ] {
        assert!(config
            .check_residual_response(profile, d, max_n, max_coeff)
            .is_ok());
        for (n_z, coeff) in [(max_n + 1, 1), (1, max_coeff + 1)] {
            assert!(matches!(
                config.check_residual_response(profile, d, n_z, coeff),
                Err(AkitaError::InvalidSetup(message)) if message.contains("rank floor covers")
            ));
        }
    }
    // The coefficient-bound table covers any response.
    for (config, d) in [(d7, 512), (d8, 128), (d8, 256), (d8, 512)] {
        assert!(config
            .check_residual_response(q128, d, usize::MAX, u32::MAX)
            .is_ok());
    }
}

#[test]
fn default_matches_locked_phase1_operating_point() {
    let cfg = AkitaZkConfig::default();
    assert_eq!(cfg, AkitaZkConfig::DEFAULT);
    assert_eq!(cfg.cut_level(), 3);
    assert_eq!(cfg.response_digits(), 7);
    assert_eq!(cfg.residual_ring_dimension(), 128);
    assert_eq!(cfg.masked_level_count(), 4);
    assert_eq!(
        sigma_binding_radius(cfg.response_digits()),
        Some(60_702_204_224)
    );
    assert_eq!(
        cfg.one_shot_fold_target(1).unwrap(),
        FoldFailureTarget::OneShot {
            security_bits: ZK_FOLD_SECURITY_BITS,
            masked_folds: 4,
        }
    );

    let json = serde_json::to_string(&cfg).unwrap();
    let roundtrip: AkitaZkConfig = serde_json::from_str(&json).unwrap();
    assert_eq!(roundtrip, cfg);
}

#[test]
fn valid_non_default_tuning_points_succeed() {
    let cfg = AkitaZkConfig::new(2, 8, 256).unwrap();
    assert_eq!(cfg.cut_level(), 2);
    assert_eq!(cfg.response_digits(), 8);
    assert_eq!(cfg.residual_ring_dimension(), 256);
    assert_eq!(cfg.masked_level_count(), 3);
    assert_eq!(
        sigma_binding_radius(cfg.response_digits()),
        Some(971_235_270_976)
    );
    assert_eq!(
        cfg.one_shot_fold_target(3).unwrap(),
        FoldFailureTarget::OneShot {
            security_bits: ZK_FOLD_SECURITY_BITS,
            masked_folds: 9,
        }
    );
    assert_eq!(
        sigma_binding_min_rank_for_digits(
            SisModulusProfileId::Q128Offset6A23801F,
            256,
            613,
            cfg.response_digits()
        ),
        Some(4)
    );
    assert_eq!(
        sigma_binding_min_rank_for_digits(
            SisModulusProfileId::Q128Offset6A23801F,
            128,
            6_149,
            AkitaZkConfig::DEFAULT.response_digits()
        ),
        Some(7)
    );

    assert!(AkitaZkConfig::new(2, 7, 128).is_ok());
    assert!(AkitaZkConfig::new(3, 8, 256).is_ok());

    let cfg_512_d7 = AkitaZkConfig::new(3, 7, 512).unwrap();
    assert_eq!(cfg_512_d7.residual_ring_dimension(), 512);
    // Raw table gives rank 1 at narrow width 4, while residual rank enforces >= 2.
    assert_eq!(
        sigma_binding_min_rank_for_digits(
            SisModulusProfileId::Q128Offset6A23801F,
            512,
            4,
            cfg_512_d7.response_digits()
        ),
        Some(1)
    );
    assert_eq!(
        cfg_512_d7.residual_sigma_binding_min_rank(SisModulusProfileId::Q128Offset6A23801F, 512, 4),
        Some(2)
    );
    assert_eq!(
        cfg_512_d7.residual_sigma_binding_min_rank(
            SisModulusProfileId::Q128Offset6A23801F,
            512,
            157_102
        ),
        Some(2)
    );
    assert_eq!(
        cfg_512_d7.residual_sigma_binding_min_rank(
            SisModulusProfileId::Q128Offset6A23801F,
            512,
            157_103
        ),
        Some(3)
    );

    let cfg_512_d8 = AkitaZkConfig::new(2, 8, 512).unwrap();
    assert_eq!(cfg_512_d8.residual_ring_dimension(), 512);
    assert_eq!(
        sigma_binding_min_rank_for_digits(
            SisModulusProfileId::Q128Offset6A23801F,
            512,
            3,
            cfg_512_d8.response_digits()
        ),
        Some(1)
    );
    assert_eq!(
        cfg_512_d8.residual_sigma_binding_min_rank(SisModulusProfileId::Q128Offset6A23801F, 512, 3),
        Some(2)
    );
    assert_eq!(
        cfg_512_d8.residual_sigma_binding_min_rank(
            SisModulusProfileId::Q128Offset6A23801F,
            512,
            306
        ),
        Some(2)
    );
    assert_eq!(
        cfg_512_d8.residual_sigma_binding_min_rank(
            SisModulusProfileId::Q128Offset6A23801F,
            512,
            307
        ),
        Some(3)
    );

    for sample in [cfg, cfg_512_d7, cfg_512_d8] {
        let json = serde_json::to_string(&sample).unwrap();
        let roundtrip: AkitaZkConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(roundtrip, sample);
    }
}

#[test]
fn invalid_values_are_rejected_by_constructor_and_serde() {
    let cases = [
        // Invalid cut levels below and above the supported interval.
        (0, 7, 128),
        (1, 7, 128),
        (MAX_ZK_CUT_LEVEL + 1, 7, 128),
        // Invalid response_digits: 0, 6, 9
        (3, 0, 128),
        (3, 6, 128),
        (3, 9, 128),
        // Invalid residual_ring_dimension: 64, 1024
        (3, 7, 64),
        (3, 7, 1024),
    ];

    for (cut_level, response_digits, residual_ring_dimension) in cases {
        assert!(
            AkitaZkConfig::new(
                cut_level,
                response_digits,
                residual_ring_dimension,
            )
            .is_err(),
            "constructor accepted invalid ({cut_level}, {response_digits}, {residual_ring_dimension})"
        );

        let json = format!(
            r#"{{"cut_level":{cut_level},"response_digits":{response_digits},"residual_ring_dimension":{residual_ring_dimension}}}"#
        );
        assert!(
            serde_json::from_str::<AkitaZkConfig>(&json).is_err(),
            "serde accepted invalid {json}"
        );
    }
}

#[test]
fn cut_three_and_four_price_every_masked_fold_for_sweep_parameters() {
    for cut in [3, 4] {
        for d in [128, 256, 512] {
            let cfg = AkitaZkConfig::new(cut, 7, d).unwrap();
            assert_eq!(cfg.masked_level_count(), cut + 1);
            assert_eq!(
                cfg.one_shot_fold_target(2).unwrap(),
                FoldFailureTarget::OneShot {
                    security_bits: ZK_FOLD_SECURITY_BITS,
                    masked_folds: 2 * (cut + 1),
                },
            );
        }
    }
}

#[test]
fn one_shot_fold_target_validates_witness_groups_and_computes_product() {
    let default_cfg = AkitaZkConfig::DEFAULT;
    assert!(default_cfg.one_shot_fold_target(0).is_err());
    assert_eq!(
        default_cfg.one_shot_fold_target(5).unwrap(),
        FoldFailureTarget::OneShot {
            security_bits: ZK_FOLD_SECURITY_BITS,
            masked_folds: 20,
        }
    );

    let cut2 = AkitaZkConfig::new(2, 7, 128).unwrap();
    assert!(cut2.one_shot_fold_target(0).is_err());
    assert_eq!(
        cut2.one_shot_fold_target(4).unwrap(),
        FoldFailureTarget::OneShot {
            security_bits: ZK_FOLD_SECURITY_BITS,
            masked_folds: 12,
        }
    );

    // Overflow on `masked_level_count * witness_groups` is rejected.
    assert!(default_cfg
        .one_shot_fold_target((u32::MAX / 4) as usize + 1)
        .is_err());
}

#[test]
fn allows_setup_prefix_at_forbids_root_cut_and_cut_successor() {
    let cut2 = AkitaZkConfig::new(2, 7, 128).unwrap();
    assert!(!cut2.allows_setup_prefix_at(0));
    assert!(cut2.allows_setup_prefix_at(1));
    assert!(!cut2.allows_setup_prefix_at(2));
    assert!(!cut2.allows_setup_prefix_at(3));
    assert!(cut2.allows_setup_prefix_at(4));

    let cut3 = AkitaZkConfig::DEFAULT;
    assert!(!cut3.allows_setup_prefix_at(0));
    assert!(cut3.allows_setup_prefix_at(1));
    assert!(cut3.allows_setup_prefix_at(2));
    assert!(!cut3.allows_setup_prefix_at(3));
    assert!(!cut3.allows_setup_prefix_at(4));
    assert!(cut3.allows_setup_prefix_at(5));
}

#[test]
fn every_supported_configuration_has_the_expected_json_encoding() {
    for cut in 2..=7 {
        for digits in [7, 8] {
            for dimension in [128, 256, 512] {
                let config = AkitaZkConfig::new(cut, digits, dimension).unwrap();
                let json = format!(
                    r#"{{"cut_level":{cut},"response_digits":{digits},"residual_ring_dimension":{dimension}}}"#
                );
                assert_eq!(serde_json::to_string(&config).unwrap(), json);
                assert_eq!(
                    serde_json::from_str::<AkitaZkConfig>(&json).unwrap(),
                    config
                );
            }
        }
    }
}

#[test]
fn decoding_requires_each_field_exactly_once() {
    for json in [
        r#"{"cut_level":3,"response_digits":7}"#,
        r#"{"cut_level":3,"cut_level":4,"response_digits":7,"residual_ring_dimension":128}"#,
        r#"{"cut_level":3,"response_digits":7,"residual_ring_dimension":128,"extra":0}"#,
        r#"{"cut_level":4294967296,"response_digits":7,"residual_ring_dimension":128}"#,
        r#"{"cut_level":3,"response_digits":7,"residual_ring_dimension":-128}"#,
    ] {
        assert!(
            serde_json::from_str::<AkitaZkConfig>(json).is_err(),
            "{json}"
        );
    }
}
