use super::*;

#[test]
fn headline_operating_points_certify_cleanly() {
    // Table 4A headline operating points from whiteout-l2-option-a-params.md:
    // 1. T24, k=3, a=32, full: nu_z=22, log2(H_z)~67.02, z_max~72.1M
    let p_k3_a32 = ProjectionPlan::select(22, 1u128 << 67, 73_000_000, 40).unwrap();
    assert_eq!(p_k3_a32.num_layers(), 3);
    assert_eq!(p_k3_a32.radices(), &[1024, 64, 64]);
    assert_eq!(p_k3_a32.widths(), &[43, 43, 40]);
    assert_eq!(p_k3_a32.num_outputs(), 160);
    assert!(p_k3_a32.q_z_upper() < Q128_MODULUS);
    // Check 2^-129 abort tier too.
    let p_k3_a32_129 = ProjectionPlan::select(22, 1u128 << 67, 73_000_000, 129).unwrap();
    assert!(p_k3_a32_129.c_z_cap() > p_k3_a32.c_z_cap());
    assert!(p_k3_a32_129.q_z_upper() < Q128_MODULUS);

    // 2. T24, k=2, a=32, full: nu_z=24, log2(H_z)~69.65, z_max~112.6M
    let p_k2_a32 = ProjectionPlan::select(24, 1u128 << 70, 113_000_000, 40).unwrap();
    assert_eq!(p_k2_a32.radices(), &[4096, 64, 64]);
    assert!(p_k2_a32.q_z_upper() < Q128_MODULUS);
    assert!(p_k2_a32.layer_det_abs_bounds()[2] > 0);

    // 3. T24, k=2, a=80, full: nu_z=24, log2(H_z)~72.30, z_max~281.6M
    let p_k2_a80 = ProjectionPlan::select(24, 1u128 << 73, 282_000_000, 129).unwrap();
    assert!(p_k2_a80.q_z_upper() < Q128_MODULUS);
    assert!(p_k2_a80.layer_det_abs_bounds()[2] > 0);

    // 4. All small and large domains nu_z in 10..=26 work with reasonable bounds.
    for nu_z in MIN_NU_Z..=MAX_NU_Z {
        let plan = ProjectionPlan::select(nu_z, 1u128 << 50, 1_000_000, 40).unwrap();
        assert_eq!(plan.domain_len(), 1usize << nu_z);
        let prod: usize = plan.radices().iter().product();
        assert_eq!(prod, 1usize << nu_z);
        if nu_z < THREE_LAYER_MIN_NU_Z {
            assert_eq!(plan.num_layers(), 2);
        } else {
            assert_eq!(plan.num_layers(), 3);
        }
    }
}

#[test]
fn rejects_invalid_inputs_and_overflow_conditions() {
    // Out-of-range nu_z
    assert!(matches!(
        ProjectionPlan::select(9, 1 << 40, 1000, 40),
        Err(AkitaError::InvalidSetup(_))
    ));
    assert!(matches!(
        ProjectionPlan::select(27, 1 << 40, 1000, 40),
        Err(AkitaError::InvalidSetup(_))
    ));
    // Invalid h_z_bound
    assert!(matches!(
        ProjectionPlan::select(14, 0, 1000, 40),
        Err(AkitaError::InvalidSetup(_))
    ));
    assert!(matches!(
        ProjectionPlan::select(14, Q128_MODULUS, 1000, 40),
        Err(AkitaError::InvalidSetup(_))
    ));
    // Invalid honest_abort_bits
    assert!(matches!(
        ProjectionPlan::select(14, 1 << 40, 1000, 0),
        Err(AkitaError::InvalidSetup(_))
    ));
    assert!(matches!(
        ProjectionPlan::select(14, 1 << 40, 1000, 130),
        Err(AkitaError::InvalidSetup(_))
    ));
    // Q_z >= q fails closed
    assert!(matches!(
        ProjectionPlan::select(22, 1u128 << 120, 1000, 40),
        Err(AkitaError::InvalidSetup(msg)) if msg.contains("Q_z") || msg.contains("C_z")
    ));
    // Deterministic i64 overflow fails closed:
    // At nu_z = 24, total fan-in product = 4096 * (43 * 64) * (43 * 64) = 31_020_744_704.
    // With z_abs_cap = 350_000_000, product exceeds i64::MAX (~9.22e18).
    assert!(matches!(
        ProjectionPlan::select(24, 1u128 << 70, 350_000_000, 40),
        Err(AkitaError::InvalidSetup(msg)) if msg.contains("deterministic i64")
    ));
}

#[test]
fn exact_rational_constants_verified_by_big_integer_arithmetic() {
    // Verify rho_lb_num / 2^64 <= (1/1024)^L * (33/32)^e directly via exact
    // multiprecision (base-10^9 limbs) multiplication!
    fn mul_small(digits: &mut alloc::vec::Vec<u64>, factor: u64) {
        const BASE: u64 = 1_000_000_000;
        let mut carry = 0u128;
        for d in digits.iter_mut() {
            let v = u128::from(*d) * u128::from(factor) + carry;
            *d = (v % u128::from(BASE)) as u64;
            carry = v / u128::from(BASE);
        }
        while carry > 0 {
            digits.push((carry % u128::from(BASE)) as u64);
            carry /= u128::from(BASE);
        }
    }
    fn from_u128(mut v: u128) -> alloc::vec::Vec<u64> {
        const BASE: u128 = 1_000_000_000;
        let mut out = alloc::vec::Vec::new();
        while v > 0 {
            out.push((v % BASE) as u64);
            v /= BASE;
        }
        if out.is_empty() {
            out.push(0);
        }
        out
    }
    fn cmp_big(a: &[u64], b: &[u64]) -> core::cmp::Ordering {
        a.len()
            .cmp(&b.len())
            .then_with(|| a.iter().rev().cmp(b.iter().rev()))
    }

    for topo in [&TOPOLOGY_3L_4X_43_43_40, &TOPOLOGY_2L_4X_43_40] {
        // Check rho_lb_num * 1024^L * 32^e <= 2^64 * 33^e
        // and (rho_lb_num + 1) * 1024^L * 32^e > 2^64 * 33^e (tight floor!).
        let mut lhs_lo = from_u128(topo.rho_lb_num);
        let mut lhs_hi = from_u128(topo.rho_lb_num + 1);
        for _ in 0..topo.num_layers {
            mul_small(&mut lhs_lo, 1024);
            mul_small(&mut lhs_hi, 1024);
        }
        for _ in 0..topo.rho_grid_exponent {
            mul_small(&mut lhs_lo, 32);
            mul_small(&mut lhs_hi, 32);
        }
        let mut rhs = from_u128(1u128 << RHO_LB_SHIFT);
        for _ in 0..topo.rho_grid_exponent {
            mul_small(&mut rhs, 33);
        }
        assert_ne!(
            cmp_big(&lhs_lo, &rhs),
            core::cmp::Ordering::Greater,
            "{}: rho_lb_num exceeds exact rho",
            topo.name
        );
        assert_eq!(
            cmp_big(&lhs_hi, &rhs),
            core::cmp::Ordering::Greater,
            "{}: rho_lb_num is not tight floor",
            topo.name
        );

        // Check every honest cap tier:
        // (mult_num)^p * 2^(p * L) >= groups * 2^(abort_bits + 32 * p) * prod_i prod_{j=0}^{p-1} (w_i + 2*j)
        for tier in topo.honest_tiers {
            let p = tier.moment_order;
            // Compute lhs = mult_num^p via big mul by splitting into 30-bit chunks? Easier: mul_u128!
            fn mul_big(a: &[u64], b: &[u64]) -> alloc::vec::Vec<u64> {
                const BASE: u128 = 1_000_000_000;
                let mut out = alloc::vec![0u64; a.len() + b.len()];
                for (i, &da) in a.iter().enumerate() {
                    let mut carry = 0u128;
                    for (j, &db) in b.iter().enumerate() {
                        let cur = u128::from(out[i + j]) + u128::from(da) * u128::from(db) + carry;
                        out[i + j] = (cur % BASE) as u64;
                        carry = cur / BASE;
                    }
                    let mut k = i + b.len();
                    while carry > 0 {
                        if k == out.len() {
                            out.push(0);
                        }
                        let cur = u128::from(out[k]) + carry;
                        out[k] = (cur % BASE) as u64;
                        carry = cur / BASE;
                        k += 1;
                    }
                }
                while out.len() > 1 && *out.last().unwrap() == 0 {
                    out.pop();
                }
                out
            }
            fn pow_big(base: u128, mut exp: u32) -> alloc::vec::Vec<u64> {
                let mut acc = from_u128(1);
                let mut cur = from_u128(base);
                while exp > 0 {
                    if exp & 1 == 1 {
                        acc = mul_big(&acc, &cur);
                    }
                    exp >>= 1;
                    if exp > 0 {
                        cur = mul_big(&cur, &cur);
                    }
                }
                acc
            }
            let lhs = pow_big(tier.mult_num, p);
            let lhs_prev = pow_big(tier.mult_num - 1, p);
            let extra_lhs_bits = p * (topo.num_layers as u32);
            let extra_rhs_bits = tier.abort_bits + CAP_MULT_SHIFT * p;
            let mut rhs = from_u128(topo.groups as u128);
            for &w in topo.active_widths() {
                for j in 0..p {
                    mul_small(&mut rhs, (w as u64) + 2 * u64::from(j));
                }
            }
            let net_rhs_shift = extra_rhs_bits - extra_lhs_bits;
            for _ in 0..(net_rhs_shift / 30) {
                mul_small(&mut rhs, 1 << 30);
            }
            if !net_rhs_shift.is_multiple_of(30) {
                mul_small(&mut rhs, 1 << (net_rhs_shift % 30));
            }
            assert_ne!(
                cmp_big(&lhs, &rhs),
                core::cmp::Ordering::Less,
                "{} tier {}: mult_num too small",
                topo.name,
                tier.abort_bits
            );
            assert_eq!(
                cmp_big(&lhs_prev, &rhs),
                core::cmp::Ordering::Less,
                "{} tier {}: mult_num not tight ceiling",
                topo.name,
                tier.abort_bits
            );
        }
    }
}
