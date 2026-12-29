use super::*;
use crate::core::Projection;
use shake::digest::{ExtendableOutput, Update, XofReader};
use shake::Shake128;

#[test]
fn headline_operating_points_certify_cleanly() {
    // Representative projection plans and their certified coordinate bounds.
    // 1. T24, k=3, a=32, full: nu_z=22, log2(H_z)~67.02, z_max~72.1M
    let p_k3_a32 = ProjectionPlan::select(22, 1u128 << 67, 73_000_000, 40).unwrap();
    assert_eq!(
        p_k3_a32,
        ProjectionPlan::select_for_modulus(Q128_MODULUS, 22, 1u128 << 67, 73_000_000, 40).unwrap()
    );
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

    // 4. All small and large domains nu_z in 10..=30 work with reasonable bounds.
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
        ProjectionPlan::select(31, 1 << 40, 1000, 40),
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
fn plans_up_to_2_26_keep_their_radices_and_bounds() {
    // Pins the plans up to 2^26 on this grid: radices feed
    // `TernaryCore::layer_key`, so a change changes proof bytes.
    let mut hasher = Shake128::default();
    for nu_z in MIN_NU_Z..=26 {
        for modulus in [Q64_MODULUS, Q128_MODULUS] {
            for (h_z, z_abs_cap) in [
                (1u128 << 33, 512),
                (1 << 50, 1_000_000),
                (1 << 60, 4_000_000),
            ] {
                for abort_bits in [40, 129] {
                    let Ok(plan) = ProjectionPlan::select_for_modulus(
                        modulus, nu_z, h_z, z_abs_cap, abort_bits,
                    ) else {
                        hasher.update(&[0]);
                        continue;
                    };
                    hasher.update(plan.topology().name.as_bytes());
                    for &radix in plan.radices() {
                        hasher.update(&(radix as u64).to_le_bytes());
                    }
                    for bound in plan.layer_det_abs_bounds() {
                        hasher.update(&bound.to_le_bytes());
                    }
                    hasher.update(&plan.c_z_cap().to_le_bytes());
                    hasher.update(&plan.m_cap().to_le_bytes());
                    hasher.update(&plan.q_z_upper().to_le_bytes());
                    hasher.update(&plan.elem_bits().to_le_bytes());
                }
            }
        }
    }
    let mut digest = [0u8; 32];
    hasher.finalize_xof().read(&mut digest);
    let hex: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
    assert_eq!(
        hex,
        "a13e4fee2f0b5c070fcd0e00d8caa10fa50b3c1eac15be463f09cbe35c3d9476"
    );
}

#[test]
fn primary_plans_past_2_26_balance_radices_up_to_the_accumulator_cap() {
    // The largest cell bound whose layer-2 accumulator `X·2^ν·43²` fits i64,
    // `⌊(2^63 − 1) / (2^ν·43²)⌋ ≈ 2^(52.15 − ν)`, and the radices both moduli
    // balance there. One past it, Q64 has no fallback to take.
    for (nu_z, z_abs_cap, radices) in [
        (27, 37_165_752, [16_384, 64, 128]),
        (28, 18_582_876, [16_384, 128, 128]),
        (29, 9_291_438, [32_768, 128, 128]),
        (30, 4_645_719, [32_768, 128, 256]),
    ] {
        for modulus in [Q64_MODULUS, Q128_MODULUS] {
            let plan =
                ProjectionPlan::select_for_modulus(modulus, nu_z, 1 << 33, z_abs_cap, 40).unwrap();
            assert_eq!(plan.topology(), &TOPOLOGY_3L_4X_43_43_40);
            assert_eq!(plan.domain_len(), 1 << nu_z);
            assert_eq!(plan.radices(), radices);
            assert!(matches!(
                ProjectionPlan::select_for_modulus(modulus, nu_z, 1 << 33, z_abs_cap + 1, 40),
                Err(AkitaError::InvalidSetup(message)) if message.contains("deterministic i64")
            ));
        }
    }
}

#[test]
fn q64_falls_back_from_the_primary_topology_only_up_to_2_26() {
    let high_energy = |nu_z| {
        ProjectionPlan::select_for_modulus(Q64_MODULUS, nu_z, 250_000_000_000_000_000, 512, 129)
    };
    assert_eq!(high_energy(26).unwrap().topology(), &TOPOLOGY_2L_1X_384_384);
    for nu_z in 27..=MAX_NU_Z {
        assert!(matches!(
            high_energy(nu_z),
            Err(AkitaError::InvalidSetup(message)) if message.contains("integer lift")
        ));
    }
}

/// The storage bounds of [`crate::transpose`] and [`crate::forward`] read
/// each layer's fan-in, `c_in · radix` entries (a forward fiber, the slab
/// evaluation's top contraction), and its dense expansion,
/// `groups · c_out · c_in · radix` coefficients.
#[test]
fn plans_past_2_26_pin_their_fan_ins_and_expansions() {
    for (nu_z, fan_ins, expansions) in [
        (27, [16_384, 2_752, 5_504], [2_818_048, 473_344, 880_640]),
        (28, [16_384, 5_504, 5_504], [2_818_048, 946_688, 880_640]),
        (29, [32_768, 5_504, 5_504], [5_636_096, 946_688, 880_640]),
        (30, [32_768, 5_504, 11_008], [5_636_096, 946_688, 1_761_280]),
    ] {
        for modulus in [Q64_MODULUS, Q128_MODULUS] {
            for (h_z_bound, honest_abort_bits) in [(1 << 20, 129), (1 << 33, 40)] {
                let plan = ProjectionPlan::select_for_modulus(
                    modulus,
                    nu_z,
                    h_z_bound,
                    512,
                    honest_abort_bits,
                )
                .unwrap();
                let projection = Projection::sample(plan, [7; 32]);
                let cores = projection.cores();
                let fan_in = |layer: usize| cores[layer].c_in * cores[layer].radix;
                let expansion =
                    |layer: usize| cores[layer].groups * cores[layer].c_out * fan_in(layer);
                assert_eq!([0, 1, 2].map(fan_in), fan_ins);
                assert_eq!([0, 1, 2].map(expansion), expansions);
            }
        }
    }
}

#[test]
fn q64_aerie_bounds_across_domain_sizes_and_tiers() {
    assert_eq!(HALF_Q64, 9_223_372_036_854_775_778);
    for nu_z in 14..=21 {
        for h_z in [140_000, 220_000, 300_000] {
            for abort_bits in [40, 64, 80, 128, 129] {
                let plan =
                    ProjectionPlan::select_for_modulus(Q64_MODULUS, nu_z, h_z, 512, abort_bits)
                        .unwrap();
                assert_eq!(plan.modulus(), Q64_MODULUS);
                assert_eq!(plan.topology(), &TOPOLOGY_3L_4X_43_43_40);
                assert_eq!(plan.certified_abort_bits(), abort_bits);
                assert!(plan.radices()[0] <= 1 << 15);
                assert_eq!(plan.radices().iter().product::<usize>(), 1 << nu_z);
                let q_z = plan.q_z_upper();
                assert!(q_z < Q64_MODULUS);
                assert!((q_z << nu_z) < (Q64_MODULUS - q_z).pow(2));
                let mut c_in = 1;
                let mut det = 512;
                for (i, &radix) in plan.radices().iter().enumerate() {
                    let tau = (2 * u128::from(plan.m_cap()) + 1) << (plan.num_layers() - i);
                    let fan_in = c_in * radix as u128;
                    assert!(fan_in * (tau - 1) <= HALF_Q64);
                    det *= fan_in;
                    assert_eq!(plan.layer_det_abs_bounds()[i] as u128, det);
                    c_in = plan.widths()[i] as u128;
                }
            }
        }
    }
}

#[test]
fn q64_tries_topologies_in_order_with_balanced_radices() {
    let cases = [
        (13, 300_000, &TOPOLOGY_2L_4X_43_40, &[512, 16][..]),
        (
            13,
            100_000_000_000_000_000,
            &TOPOLOGY_2L_4X_64_64,
            &[1024, 8],
        ),
        (
            13,
            400_000_000_000_000_000,
            &TOPOLOGY_2L_2X_128_128,
            &[1024, 8],
        ),
        (21, 300_000, &TOPOLOGY_3L_4X_43_43_40, &[2048, 32, 32]),
        (
            21,
            3_000_000_000_000_000,
            &TOPOLOGY_3L_4X_56_56_56,
            &[2048, 32, 32],
        ),
        (
            21,
            100_000_000_000_000_000,
            &TOPOLOGY_2L_4X_64_64,
            &[16384, 128],
        ),
        (
            21,
            400_000_000_000_000_000,
            &TOPOLOGY_2L_2X_128_128,
            &[16384, 128],
        ),
    ];
    for (nu_z, h_z, topology, radices) in cases {
        let plan = ProjectionPlan::select_for_modulus(Q64_MODULUS, nu_z, h_z, 512, 40).unwrap();
        assert_eq!(plan.topology(), topology);
        assert_eq!(plan.radices(), radices);
    }
}

#[test]
fn q64_rejects_strict_lift_and_accumulator_overflow() {
    let largest_h_z = 1_521_465_420_939_743_971;
    assert!(ProjectionPlan::select_for_modulus(Q64_MODULUS, 21, largest_h_z, 512, 40).is_ok());
    assert!(matches!(
        ProjectionPlan::select_for_modulus(Q64_MODULUS, 21, largest_h_z + 1, 512, 40),
        Err(AkitaError::InvalidSetup(msg)) if msg.contains("2^nu_z * Q_z")
    ));

    let box_cap = 1 << 31;
    let plan =
        ProjectionPlan::select_for_modulus(Q64_MODULUS, 26, 300_000, box_cap - 1, 40).unwrap();
    assert_eq!(plan.topology(), &TOPOLOGY_2L_4X_64_64);
    assert!(matches!(
        ProjectionPlan::select_for_modulus(Q64_MODULUS, 26, 300_000, box_cap, 40),
        Err(AkitaError::InvalidSetup(msg)) if msg.contains("deterministic i64")
    ));
}

#[test]
fn wire_round_trip_and_rejects_invalid_modulus_and_bounds() {
    use serde::de::value::{Error, MapDeserializer};
    use serde::de::{Deserializer, IntoDeserializer, Visitor};

    enum Integer {
        Small(u64),
        Wide(u128),
        Name(&'static str),
    }

    impl<'de> IntoDeserializer<'de, Error> for Integer {
        type Deserializer = Self;

        fn into_deserializer(self) -> Self {
            self
        }
    }

    impl<'de> Deserializer<'de> for Integer {
        type Error = Error;

        fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
            match self {
                Self::Small(value) => visitor.visit_u64(value),
                Self::Wide(value) => visitor.visit_u128(value),
                Self::Name(name) => visitor.visit_str(name),
            }
        }

        fn deserialize_enum<V: Visitor<'de>>(
            self,
            name: &'static str,
            variants: &'static [&'static str],
            visitor: V,
        ) -> Result<V::Value, Self::Error> {
            match self {
                Self::Name(variant) => IntoDeserializer::<Error>::into_deserializer(variant)
                    .deserialize_enum(name, variants, visitor),
                other => other.deserialize_any(visitor),
            }
        }

        serde::forward_to_deserialize_any! {
            bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
            bytes byte_buf option unit unit_struct newtype_struct seq tuple
            tuple_struct map struct identifier ignored_any
        }
    }

    let decode = |wire: ProjectionPlanWire| {
        use Integer::{Name, Small, Wide};
        let mut entries = vec![
            ("modulus", Wide(wire.modulus)),
            ("nu_z", Small(u64::from(wire.nu_z))),
            ("h_z_bound", Wide(wire.h_z_bound)),
            ("z_abs_cap", Small(wire.z_abs_cap)),
            (
                "honest_abort_bits",
                Small(u64::from(wire.honest_abort_bits)),
            ),
        ];
        let layout = match wire.layout {
            ProjectionLayout::FourGroup => "FourGroup",
            ProjectionLayout::FourLayer => "FourLayer",
            ProjectionLayout::TwelveGroup => "TwelveGroup",
        };
        entries.push(("layout", Name(layout)));
        ProjectionPlan::deserialize(MapDeserializer::new(entries.into_iter()))
    };

    for modulus in [Q64_MODULUS, Q128_MODULUS] {
        let plan = ProjectionPlan::select_for_modulus(modulus, 21, 300_000, 512, 80).unwrap();
        assert_eq!(decode(plan.into()).unwrap(), plan);

        for modulus in [(1 << 32) - 5, Q64_MODULUS - 2] {
            let mut tampered = ProjectionPlanWire::from(plan);
            tampered.modulus = modulus;
            assert!(decode(tampered)
                .unwrap_err()
                .to_string()
                .contains("unsupported projection modulus"));
        }
        let mut tampered = ProjectionPlanWire::from(plan);
        tampered.h_z_bound = modulus;
        assert!(decode(tampered).is_err());
    }

    let q128 = ProjectionPlan::select(21, 1 << 70, 512, 40).unwrap();
    let mut tampered = ProjectionPlanWire::from(q128);
    tampered.modulus = Q64_MODULUS;
    assert!(decode(tampered).is_err());

    // A plan of another layout names it, and rederives from no other.
    for (layout, modulus, nu_z) in [
        (ProjectionLayout::TwelveGroup, Q64_MODULUS, 12),
        (ProjectionLayout::TwelveGroup, Q128_MODULUS, 26),
        (ProjectionLayout::FourLayer, Q128_MODULUS, 20),
        (ProjectionLayout::FourLayer, Q128_MODULUS, 33),
    ] {
        let plan =
            ProjectionPlan::select_with_layout(layout, modulus, nu_z, 1 << 34, 1024, 64).unwrap();
        let wire = ProjectionPlanWire::from(plan);
        assert_eq!(wire.layout, layout);
        assert_eq!(decode(wire).unwrap(), plan);
        for other in [
            ProjectionLayout::FourGroup,
            ProjectionLayout::FourLayer,
            ProjectionLayout::TwelveGroup,
        ] {
            if other != layout {
                let mut tampered = ProjectionPlanWire::from(plan);
                tampered.layout = other;
                assert_ne!(decode(tampered).ok(), Some(plan));
            }
        }
    }
}

#[test]
fn four_layers_reach_2_34_at_q128_only() {
    // The four-group layout stops at MAX_NU_Z, as select_for_modulus does.
    assert!(ProjectionPlan::select_with_layout(
        ProjectionLayout::FourGroup,
        Q128_MODULUS,
        MAX_NU_Z + 1,
        1 << 40,
        1024,
        80,
    )
    .is_err());
    for nu_z in MAX_NU_Z + 1..=FOUR_LAYER_MAX_NU_Z {
        let plan = ProjectionPlan::select_with_layout(
            ProjectionLayout::FourLayer,
            Q128_MODULUS,
            nu_z,
            1 << 40,
            1024,
            80,
        )
        .unwrap();
        assert_eq!(plan.topology(), &TOPOLOGY_4L_4X_43_43_43_40);
        assert_eq!(plan.layout(), ProjectionLayout::FourLayer);
        assert_eq!(plan.radices().iter().product::<usize>(), 1 << nu_z);
        assert_eq!(plan.radices()[0], 1 << 15);
        assert_eq!(plan.num_outputs(), 160);
        assert!(ProjectionPlan::select_for_modulus(Q128_MODULUS, nu_z, 1 << 40, 1024, 80).is_err());
        // The deterministic bound z_abs_cap * 2^nu_z * 43^3 caps the box.
        assert!(ProjectionPlan::select_with_layout(
            ProjectionLayout::FourLayer,
            Q128_MODULUS,
            nu_z,
            1 << 40,
            1 << 16,
            80,
        )
        .is_err());
    }
    for (modulus, nu_z) in [
        (Q64_MODULUS, 20),
        (Q128_MODULUS, MIN_NU_Z - 1),
        (Q128_MODULUS, FOUR_LAYER_MAX_NU_Z + 1),
    ] {
        assert!(matches!(
            ProjectionPlan::select_with_layout(
                ProjectionLayout::FourLayer,
                modulus,
                nu_z,
                1 << 40,
                1024,
                80
            ),
            Err(AkitaError::InvalidSetup(_))
        ));
    }
}

#[test]
fn twelve_group_layout_takes_its_topologies_by_domain_and_energy() {
    for (nu_z, expected) in [
        (MIN_NU_Z, &TOPOLOGY_2L_12X_15_14),
        (13, &TOPOLOGY_2L_12X_15_14),
        (14, &TOPOLOGY_3L_12X_15_16_14),
        (17, &TOPOLOGY_3L_12X_15_16_14),
        (18, &TOPOLOGY_4L_12X_15_18_18_14),
        (21, &TOPOLOGY_4L_12X_15_18_18_14),
        (22, &TOPOLOGY_5L_12X_15_18_18_18_14),
        (25, &TOPOLOGY_5L_12X_15_18_18_18_14),
        (26, &TOPOLOGY_6L_12X_15_22_22_22_22_14),
        (MAX_NU_Z, &TOPOLOGY_6L_12X_15_22_22_22_22_14),
    ] {
        for modulus in [Q64_MODULUS, Q128_MODULUS] {
            let plan = ProjectionPlan::select_with_layout(
                ProjectionLayout::TwelveGroup,
                modulus,
                nu_z,
                1 << 34,
                1024,
                64,
            )
            .unwrap();
            assert_eq!(plan.topology(), expected, "modulus {modulus}, nu_z {nu_z}");
            assert_eq!(plan.layout(), ProjectionLayout::TwelveGroup);
            assert_eq!(plan.num_outputs(), 168);
            assert_eq!(plan.radices().iter().product::<usize>(), 1 << nu_z);
            assert!(plan.radices()[0] <= 1 << 15);
        }
    }
    // Past the lift headroom of the deeper topologies, Q64 falls back to
    // the four-layer ones, then admits no plan.
    let select = |nu_z, h_z| {
        ProjectionPlan::select_with_layout(
            ProjectionLayout::TwelveGroup,
            Q64_MODULUS,
            nu_z,
            h_z,
            4096,
            64,
        )
    };
    assert_eq!(
        select(22, 1 << 44).unwrap().topology(),
        &TOPOLOGY_4L_12X_15_18_18_14
    );
    assert_eq!(
        select(20, 1 << 46).unwrap().topology(),
        &TOPOLOGY_4L_12X_15_22_22_14
    );
    // From nu_z = 14 on, every band admits what the four-layer
    // 12 x (15, 22, 22, 14) admits; past it, no plan.
    for nu_z in [14, 17] {
        assert_eq!(
            select(nu_z, 1 << 46).unwrap().topology(),
            &TOPOLOGY_4L_12X_15_22_22_14
        );
    }
    for h_z in [1u128 << 44, 1 << 45, 1 << 46, 3 << 45] {
        let four_layer =
            ProjectionPlan::certify(&TOPOLOGY_4L_12X_15_22_22_14, Q64_MODULUS, 14, h_z, 4096, 64)
                .is_ok();
        for nu_z in 14..=MAX_NU_Z {
            assert_eq!(
                select(nu_z, h_z).is_ok(),
                four_layer,
                "nu_z {nu_z}, h_z {h_z}"
            );
        }
    }
    assert!(select(14, 1 << 50).is_err());
    assert!(matches!(
        ProjectionPlan::select_with_layout(
            ProjectionLayout::TwelveGroup,
            Q128_MODULUS,
            MAX_NU_Z + 1,
            1 << 34,
            1024,
            64
        ),
        Err(AkitaError::InvalidSetup(_))
    ));
}

#[test]
fn every_layout_round_trips_through_a_positional_binary_wire() {
    for (layout, modulus, nu_z) in [
        (ProjectionLayout::FourGroup, Q64_MODULUS, 20),
        (ProjectionLayout::FourGroup, Q128_MODULUS, 12),
        (ProjectionLayout::FourLayer, Q128_MODULUS, 33),
        (ProjectionLayout::TwelveGroup, Q64_MODULUS, 26),
    ] {
        let plan =
            ProjectionPlan::select_with_layout(layout, modulus, nu_z, 1 << 34, 1024, 64).unwrap();
        let bytes = postcard::to_allocvec(&plan).unwrap();
        assert_eq!(
            postcard::from_bytes::<ProjectionPlan>(&bytes).unwrap(),
            plan
        );
        // A plan embedded before another field keeps that field aligned.
        let pair = postcard::to_allocvec(&(plan, 0xA5u8)).unwrap();
        assert_eq!(
            postcard::from_bytes::<(ProjectionPlan, u8)>(&pair).unwrap(),
            (plan, 0xA5)
        );
        // The layout is the wire's last field, one byte.
        let mut other = bytes.clone();
        *other.last_mut().unwrap() ^= 1;
        assert_ne!(
            postcard::from_bytes::<ProjectionPlan>(&other).ok(),
            Some(plan)
        );
        assert!(postcard::from_bytes::<ProjectionPlan>(&bytes[..bytes.len() - 1]).is_err());
    }
}

#[test]
fn certificate_ids_match_the_pinned_topologies() {
    for (topology, id) in [
        (TOPOLOGY_3L_4X_43_43_40, "f0737abc72ed49c37946"),
        (TOPOLOGY_2L_4X_43_40, "674909441219c29aa3ad"),
        (TOPOLOGY_2L_4X_64_64, "4c48cb2aefd83ff69cd8"),
        (TOPOLOGY_3L_4X_56_56_56, "2e05739c6adcc387bd81"),
        (TOPOLOGY_2L_2X_128_128, "93325168a9bfa4b88718"),
        (TOPOLOGY_2L_1X_384_384, "53cc43b0d638ec6fa1d3"),
        (TOPOLOGY_2L_1X_512_512, "a870d04b466b99e0e5b2"),
        (TOPOLOGY_4L_4X_43_43_43_40, "9fda9b7d99b0081702b0"),
        (TOPOLOGY_2L_12X_15_14, "002f537d8fd9d96c589e"),
        (TOPOLOGY_3L_12X_15_16_14, "e09f8ed137c5e873897c"),
        (TOPOLOGY_4L_12X_15_18_18_14, "15cd3d5c9abe8ac73405"),
        (TOPOLOGY_4L_12X_15_22_22_14, "d3586f2d8e686ff443e7"),
        (TOPOLOGY_5L_12X_15_18_18_18_14, "baf44c61498ee7116c88"),
        (TOPOLOGY_6L_12X_15_22_22_22_22_14, "2a1be968d3e31236512b"),
    ] {
        assert_eq!(topology.certificate_hash, id, "{}", topology.name);
    }
}

#[test]
fn rejects_inconsistent_certificate_parameters() {
    let original = TOPOLOGY_3L_4X_43_43_40;
    for invalid in [
        CertifiedTopology {
            num_layers: MAX_LAYERS + 1,
            ..original
        },
        CertifiedTopology {
            rho_grid_exponent: original.rho_grid_exponent + 1,
            ..original
        },
        CertifiedTopology {
            comparison_peak_num: original.comparison_peak_num - 1,
            ..original
        },
        CertifiedTopology {
            comparison_peak_den: original.comparison_peak_den + 1,
            ..original
        },
        CertifiedTopology {
            rho_lb_num: original.rho_lb_num + 1,
            ..original
        },
    ] {
        assert!(!certificate::holds(&invalid));
    }
}

#[test]
fn exact_rational_constants_verified_by_big_integer_arithmetic() {
    // Verify rho_lb_num / 2^64 <= (1/1024)^L * (33/32)^e directly via exact
    // multiprecision (base-10^9 limbs) multiplication.
    fn mul_small(digits: &mut Vec<u64>, factor: u64) {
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
    fn from_u128(mut v: u128) -> Vec<u64> {
        const BASE: u128 = 1_000_000_000;
        let mut out = Vec::new();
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

    for topo in TOPOLOGIES_BELOW_THREE_LAYER_MIN_NU_Z
        .into_iter()
        .chain(TOPOLOGIES_FROM_THREE_LAYER_MIN_NU_Z)
        .chain([&TOPOLOGY_4L_4X_43_43_43_40])
        .chain(
            TWELVE_GROUP_TOPOLOGIES
                .iter()
                .flat_map(|(_, topologies)| topologies.iter().copied()),
        )
    {
        assert!(certificate::holds(topo));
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
            fn mul_big(a: &[u64], b: &[u64]) -> Vec<u64> {
                const BASE: u128 = 1_000_000_000;
                let mut out = vec![0u64; a.len() + b.len()];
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
            fn pow_big(base: u128, mut exp: u32) -> Vec<u64> {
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
