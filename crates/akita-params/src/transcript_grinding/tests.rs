use super::*;

#[test]
fn indexed_binary_group_work_prices_exact_thresholds() {
    for (coordinates, bits, max_bytes) in [
        (1, 0, 0),
        (256, 0, 0),
        (257, 1, 2),
        (1024, 2, 2),
        (1_048_576, 12, 3),
    ] {
        let work = GrindingRun::binary_group_challenge_work(0, 63, coordinates).unwrap();
        assert_eq!(work.kind(), GrindingQueryKind::FoldChallengeWork);
        assert_eq!(work.binary_group(), Some(63));
        assert_eq!(work.challenge_set_bits(), 136);
        assert_eq!(work.loss_factor(), coordinates);
        assert_eq!(work.grind_bits(), bits);
        assert_eq!(work.nonce_max_bytes().unwrap(), max_bytes);
        // Dividing the specified inequality by 2^128 is exact. This checks
        // minimality independently of the implementation's multiword engine.
        assert!(u128::from(coordinates) <= 1u128 << (8 + bits));
        if bits != 0 {
            assert!(u128::from(coordinates) > 1u128 << (7 + bits));
        } else {
            assert_eq!(work.nonce_bits(), 0);
        }
    }
}

#[test]
fn indexed_group_plan_digest_binds_presence_order_group_and_price() {
    let order = ChallengeFieldOrder::from_full_capacity(128).unwrap();
    let response = GrindingRun::binary_group_response(0, 0).unwrap();
    let work = GrindingRun::binary_group_challenge_work(0, 0, 256).unwrap();
    let plan = GrindingPlan::new(vec![response, work], order).unwrap();
    let digest = plan.digest().unwrap();
    for runs in [
        vec![response],
        vec![work, response],
        vec![
            GrindingRun::binary_group_response(0, 1).unwrap(),
            GrindingRun::binary_group_challenge_work(0, 1, 256).unwrap(),
        ],
        vec![
            response,
            GrindingRun::binary_group_challenge_work(0, 0, 257).unwrap(),
        ],
        vec![
            GrindingRun::fold_response(0),
            GrindingRun::fold_challenge_work(0, 256, 136).unwrap(),
        ],
    ] {
        assert_ne!(
            GrindingPlan::new(runs, order).unwrap().digest().unwrap(),
            digest
        );
    }
    let mut response_bytes = Vec::new();
    response.append_canonical_bytes(&mut response_bytes);
    let mut work_bytes = Vec::new();
    work.append_canonical_bytes(&mut work_bytes);
    assert_ne!(response_bytes[0], work_bytes[0]);
    assert_eq!(GrindingRun::fold_response(0).binary_group(), None);
    assert_eq!(
        GrindingRun::fold_challenge_work(0, 256, 136)
            .unwrap()
            .binary_group(),
        None
    );
}

#[test]
fn indexed_binary_group_runs_reject_caps_sentinels_and_wrong_kinds() {
    for (level, group) in [(0, 64), (0, u32::MAX), (u32::MAX, 0)] {
        assert!(matches!(
            GrindingRun::binary_group_response(level, group),
            Err(AkitaError::InvalidSetup(_))
        ));
        assert!(matches!(
            GrindingRun::binary_group_challenge_work(level, group, 256),
            Err(AkitaError::InvalidSetup(_))
        ));
    }
    for coordinates in [0, 1_048_577, u64::MAX] {
        assert!(matches!(
            GrindingRun::binary_group_challenge_work(0, 0, coordinates),
            Err(AkitaError::InvalidSetup(_))
        ));
    }
    let order = ChallengeFieldOrder::from_full_capacity(128).unwrap();
    let mut wrong_kind = GrindingRun::fold_challenge_group(0, 0, 1).unwrap();
    wrong_kind.binary_group = Some(0);
    let mut wrong_family = GrindingRun::fold_challenge_work(0, 1, 137).unwrap();
    wrong_family.binary_group = Some(0);
    let mut underpriced = GrindingRun::binary_group_challenge_work(0, 0, 257).unwrap();
    underpriced.grind_bits = 0;
    underpriced.nonce_bits = 0;
    for invalid in [wrong_kind, wrong_family, underpriced] {
        assert!(matches!(
            GrindingPlan::new(vec![invalid], order),
            Err(AkitaError::InvalidSetup(_))
        ));
    }
}

#[test]
fn full_capacity_prices_exact_loss_bits() {
    let order = ChallengeFieldOrder::from_full_capacity(128).unwrap();
    for (loss, expected) in [(1, 0), (2, 1), (3, 2), (4, 2), (5, 3), (u64::MAX, 64)] {
        let actual = if expected > u32::from(MAX_GRINDING_BITS) {
            order.grind_bits(loss).expect_err("oversized target")
        } else {
            let actual = order.grind_bits(loss).expect("supported target");
            assert_eq!(u32::from(actual), expected);
            continue;
        };
        assert!(matches!(actual, AkitaError::InvalidSetup(_)));
    }
}

#[test]
fn full_capacity_security_inequality_holds_for_every_supported_target() {
    let losses = [
        1,
        2,
        3,
        4,
        5,
        (1u64 << (MAX_GRINDING_BITS - 1)) - 1,
        1u64 << (MAX_GRINDING_BITS - 1),
        (1u64 << MAX_GRINDING_BITS) - 1,
        1u64 << MAX_GRINDING_BITS,
    ];
    let order = ChallengeFieldOrder::from_full_capacity(128).unwrap();
    for loss in losses {
        let grind = order.grind_bits(loss).expect("supported loss");
        assert!(u128::from(loss) <= (1u128 << grind));
    }
}

#[test]
fn exact_pseudo_mersenne_orders_meet_the_security_bound_with_minimal_bits() {
    const FP128_MODULUS: u128 = 340_282_366_920_938_463_463_374_607_427_473_266_697;
    const FP64_MODULUS: u128 = 18_446_744_073_709_551_557;
    const FP32_MODULUS: u128 = 4_294_967_197;

    fn assert_exact_price(field_modulus: u128, modulus_bits: u32, extension_degree: u32) {
        let order = field_modulus
            .checked_pow(extension_degree)
            .expect("selected exact challenge order fits in u128");
        for (loss, expected_bits) in [(1u64, 1u8), (2, 2), (3, 2), (4, 3), (5, 3), (7, 3), (8, 4)] {
            let challenge_order = ChallengeFieldOrder::from_field(
                modulus_bits,
                usize::try_from(extension_degree).unwrap(),
                field_modulus,
            )
            .expect("valid exact field order");
            let bits = challenge_order
                .grind_bits(loss)
                .expect("supported exact price");
            assert_eq!(
                bits, expected_bits,
                "loss={loss}, degree={extension_degree}"
            );

            let security_shift = TRANSCRIPT_SECURITY_BITS - u16::from(bits);
            let exact_threshold = if u32::from(security_shift) >= u128::BITS {
                None
            } else {
                let shift = u32::from(security_shift);
                u128::from(loss)
                    .checked_shl(shift)
                    .filter(|threshold| *threshold >> shift == u128::from(loss))
            };
            assert!(
                exact_threshold.is_some_and(|threshold| threshold <= order),
                "priced inequality must hold for loss={loss}, bits={bits}"
            );
            if bits > 0 {
                let previous_shift = TRANSCRIPT_SECURITY_BITS - u16::from(bits - 1);
                let previous_threshold = if u32::from(previous_shift) >= u128::BITS {
                    None
                } else {
                    let shift = u32::from(previous_shift);
                    u128::from(loss)
                        .checked_shl(shift)
                        .filter(|threshold| *threshold >> shift == u128::from(loss))
                };
                assert!(
                    previous_threshold.is_none_or(|threshold| threshold > order),
                    "one fewer bit must fail for loss={loss}, bits={bits}"
                );
            }
        }
    }

    assert_exact_price(FP128_MODULUS, 128, 1);
    assert_exact_price(FP64_MODULUS, 64, 2);
    assert_exact_price(FP32_MODULUS, 32, 4);
}

#[test]
fn exact_orders_above_the_comparison_width_require_no_small_loss_grinding() {
    const FP128_MODULUS: u128 = 340_282_366_920_938_463_463_374_607_427_473_266_697;
    let quadratic = ChallengeFieldOrder::from_field(128, 2, FP128_MODULUS).unwrap();
    assert_eq!(quadratic.grind_bits(2).unwrap(), 0);
    assert_eq!(quadratic.grind_bits(u64::MAX).unwrap(), 0);

    let quartic = ChallengeFieldOrder::from_field(128, 4, FP128_MODULUS).unwrap();
    assert_eq!(quartic.grind_bits(u64::MAX).unwrap(), 0);
}

#[test]
fn nonce_slack_provisions_exactly_128_expected_trials() {
    // At 57 bits the nonce space is all of `u64`, so count it in `u128`.
    assert_eq!(
        u32::from(MAX_GRINDING_BITS + GRINDING_NONCE_SLACK_BITS),
        u64::BITS
    );
    for grind in 1..=MAX_GRINDING_BITS {
        let nonce_bits = grind + GRINDING_NONCE_SLACK_BITS;
        assert_eq!((1u128 << nonce_bits) / (1u128 << grind), 128);
        // Exhaustion probability `(1 - 2^-g)^(2^(g+7))`, compared in the log
        // domain: above 53 bits `1 - 2^-g` rounds to 1.0, but `ln_1p` keeps
        // `ln(1 - 2^-g)` accurate, and scaling by a power of two is exact.
        let ln_failure = 2f64.powi(i32::from(nonce_bits)) * (-2f64.powi(-i32::from(grind))).ln_1p();
        assert!(
            ln_failure <= -128.0,
            "grind={grind}, ln_failure={ln_failure}"
        );
    }
}

#[test]
fn plan_encoding_covers_every_discriminator() {
    use jolt_transcript::{DigestHash, DIGEST_HASH};

    let capacity = 128;
    let sites = [
        GrindingSite::EvaluationBatch { level: 0 },
        GrindingSite::ExtensionOpeningPoint { level: 0 },
        GrindingSite::ExtensionOpeningClaimBatch { level: 0 },
        GrindingSite::SumcheckRound {
            protocol: SumcheckProtocol::ExtensionOpeningReduction,
            level: 0,
            stage: 1,
            round: 2,
        },
        GrindingSite::SumcheckRound {
            protocol: SumcheckProtocol::Stage1,
            level: 3,
            stage: 4,
            round: 5,
        },
        GrindingSite::SumcheckRound {
            protocol: SumcheckProtocol::PhysicalL2,
            level: 6,
            stage: 7,
            round: 8,
        },
        GrindingSite::SumcheckRound {
            protocol: SumcheckProtocol::Stage2,
            level: 9,
            stage: 10,
            round: 11,
        },
        GrindingSite::SumcheckRound {
            protocol: SumcheckProtocol::Stage3,
            level: 12,
            stage: 13,
            round: 14,
        },
        GrindingSite::RingSwitchAlpha { level: 1 },
        GrindingSite::Tau0Point { level: 1 },
        GrindingSite::Tau1Point { level: 1 },
        GrindingSite::Stage1InterstageBatch { level: 1, stage: 2 },
        GrindingSite::L2SubclaimBatch { level: 1 },
        GrindingSite::L2NormMerge { level: 1 },
        GrindingSite::L2VirtualBatch { level: 1 },
        GrindingSite::CompressionBinary { level: 1 },
        GrindingSite::Stage2Batch { level: 1 },
    ];
    let mut runs = sites
        .into_iter()
        .map(|site| {
            GrindingRun::proof_of_work(
                site,
                3,
                ChallengeFieldOrder::from_full_capacity(capacity).unwrap(),
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    runs.push(GrindingRun::fold_response(2));
    runs.push(GrindingRun::fold_challenge_work(2, 3, 128).unwrap());
    runs.push(GrindingRun::fold_challenge_group(2, 3, 4).unwrap());
    let plan = GrindingPlan::new(
        runs,
        ChallengeFieldOrder::from_full_capacity(capacity).unwrap(),
    )
    .unwrap();
    let bytes = plan.canonical_bytes().unwrap();
    assert!(bytes.starts_with(GRINDING_PLAN_DOMAIN));
    assert_eq!(plan.expanded_query_count(), 24);
    assert_eq!(plan.total_nonce_bits(), 18 * 9 + 12);
    let expected = match DIGEST_HASH {
        DigestHash::Sha3_256 => [
            221, 22, 158, 189, 155, 93, 120, 42, 5, 41, 246, 165, 27, 108, 42, 131, 33, 24, 42,
            117, 186, 242, 72, 28, 68, 63, 194, 27, 30, 155, 183, 104,
        ],
        DigestHash::Keccak256 => [
            11, 136, 121, 17, 189, 178, 228, 156, 140, 13, 44, 197, 14, 106, 216, 153, 182, 33, 6,
            39, 32, 93, 40, 79, 110, 102, 1, 173, 120, 210, 246, 149,
        ],
    };
    assert_eq!(plan.digest().unwrap(), expected);
}

#[test]
fn ring_switch_loss_uses_the_native_inner_ring_dimension() {
    let order = ChallengeFieldOrder::from_full_capacity(128).unwrap();
    for (inner_dimension, expected_loss, expected_bits) in
        [(64, 127, 7), (128, 255, 8), (256, 511, 9), (1024, 2047, 11)]
    {
        for method in [
            OpeningMethod::EvaluationTrace,
            OpeningMethod::SubringCoefficientPacking {
                challenge_subring_dimension: 64,
            },
        ] {
            let loss = ring_switch_alpha_loss_factor(method, inner_dimension).unwrap();
            assert_eq!(loss, expected_loss);
            assert_eq!(order.grind_bits(loss).unwrap(), expected_bits);
            assert!(ring_switch_alpha_loss_factor(method, 0).is_err());
            assert!(ring_switch_alpha_loss_factor(method, usize::MAX).is_err());
        }
    }
}

#[test]
fn special_proof_of_work_site_and_reserved_sentinel_are_rejected() {
    let order = ChallengeFieldOrder::from_full_capacity(128).unwrap();
    assert!(GrindingRun::proof_of_work(GrindingSite::FoldResponse { level: 0 }, 1, order).is_err());

    let mut underpriced =
        GrindingRun::proof_of_work(GrindingSite::RingSwitchAlpha { level: 0 }, 3, order).unwrap();
    underpriced.grind_bits = 1;
    underpriced.nonce_bits = 8;
    assert!(GrindingPlan::new(vec![underpriced], order).is_err());

    let reserved = GrindingRun::proof_of_work(
        GrindingSite::SumcheckRound {
            protocol: SumcheckProtocol::Stage2,
            level: u32::MAX,
            stage: 0,
            round: 0,
        },
        3,
        order,
    )
    .unwrap();
    assert!(GrindingPlan::new(vec![reserved], order).is_err());
}

#[test]
fn public_plan_rejects_query_limit_without_expanding_runs() {
    let order = ChallengeFieldOrder::from_full_capacity(128).unwrap();
    let accepted =
        GrindingRun::fold_challenge_group(0, 0, TRANSCRIPT_GRINDING_QUERY_LIMIT - 2).unwrap();
    assert_eq!(
        GrindingPlan::new(vec![accepted], order)
            .unwrap()
            .expanded_query_count(),
        TRANSCRIPT_GRINDING_QUERY_LIMIT - 1
    );

    let excessive =
        GrindingRun::fold_challenge_group(0, 0, TRANSCRIPT_GRINDING_QUERY_LIMIT - 1).unwrap();
    assert!(matches!(
        GrindingPlan::new(vec![excessive], order),
        Err(AkitaError::InvalidSetup(_))
    ));
}

#[test]
fn planner_accumulator_prices_an_oversized_edge_without_plan_validation() {
    let run = GrindingRun::fold_challenge_group(0, 0, TRANSCRIPT_GRINDING_QUERY_LIMIT - 1).unwrap();
    let mut accumulator =
        GrindingPlanAccumulator::new(ChallengeFieldOrder::from_full_capacity(128).unwrap());
    accumulator.push(run).unwrap();
    assert_eq!(
        accumulator.cost(),
        TranscriptGrindingCost {
            total_nonce_bits: 0,
            nonce_max_bytes: 0,
            expanded_query_count: TRANSCRIPT_GRINDING_QUERY_LIMIT,
        }
    );
}

/// A grouped binary root derives its plan at 129 bits
/// ([`GrindingPlan::at_target_bits`]): every grinding run is repriced, the
/// target is bound in the plan's bytes, the default target keeps every
/// existing plan's bytes, and runs priced at another target are rejected.
#[test]
fn a_raised_target_reprices_every_run_and_binds_the_plan() {
    let order = ChallengeFieldOrder::from_full_capacity(128).unwrap();
    let alpha =
        GrindingRun::proof_of_work(GrindingSite::RingSwitchAlpha { level: 0 }, 648, order).unwrap();
    let work = GrindingRun::fold_challenge_work(0, 1024, 136).unwrap();
    let runs = vec![GrindingRun::fold_response(0), work, alpha];
    let plan = GrindingPlan::new(runs.clone(), order).unwrap();
    assert_eq!(order.target_bits(), TRANSCRIPT_SECURITY_BITS);
    assert_eq!(
        plan.at_target_bits(128).unwrap().canonical_bytes().unwrap(),
        plan.canonical_bytes().unwrap()
    );
    let raised = plan.at_target_bits(129).unwrap();
    assert_ne!(raised.digest().unwrap(), plan.digest().unwrap());
    assert_eq!((plan.target_bits(), raised.target_bits()), (128, 129));
    let bits = |plan: &GrindingPlan| {
        plan.runs()
            .iter()
            .map(|run| run.grind_bits())
            .collect::<Vec<_>>()
    };
    // Response search: none; column work 1024 / 2^136: 2 -> 3; alpha 648 / 2^128: 10 -> 11.
    assert_eq!(bits(&plan), vec![0, 2, 10]);
    assert_eq!(bits(&raised), vec![0, 3, 11]);
    // |C| 2^b >= L 2^129 with b least (the column set is floored to 2^136).
    for (loss, set_bits, b) in [(1024u32, 136u32, 3u32), (648, 128, 11)] {
        assert!(f64::from(loss).log2() + 129.0 <= f64::from(set_bits + b));
        assert!(f64::from(loss).log2() + 129.0 > f64::from(set_bits + b - 1));
    }
    // A plan priced at 128 under a 129-bit order, and the reverse, are rejected.
    let order129 = order.with_target_bits(129).unwrap();
    assert!(GrindingPlan::new(runs, order129).is_err());
    assert!(GrindingPlan::new(raised.runs().to_vec(), order).is_err());
    assert!(GrindingPlan::new(raised.runs().to_vec(), order129).is_ok());
    // Targets below the certified 128 bits or above 136 are refused.
    assert!(order.with_target_bits(127).is_err());
    assert!(order.with_target_bits(137).is_err());
}
