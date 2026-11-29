use super::*;
use akita_params::binary_setup::BinaryFieldProfile;

fn source() -> BinarySourceDescriptor {
    BinarySourceDescriptor::new(
        BinaryIndexMap::new(8, 19, 8, 2).unwrap(),
        vec![[1; 32], [2; 32]],
        BinaryCommitmentProfiles {
            a: [3; 32],
            b: [4; 32],
        },
    )
    .unwrap()
}
#[test]
fn canonical_descriptor_and_all_fixed_fields() {
    let source = source();
    let bytes = source.canonical_bytes();
    assert_eq!(BinarySourceDescriptor::from_bytes(&bytes).unwrap(), source);
    // Every fixed byte, including all identity tags and every interval endpoint.
    for i in (0..24).chain(64..93) {
        let mut bad = bytes.clone();
        bad[i] ^= 1;
        assert!(
            BinarySourceDescriptor::from_bytes(&bad).is_err(),
            "offset {i}"
        );
    }
    for len in 0..bytes.len() {
        assert!(BinarySourceDescriptor::from_bytes(&bytes[..len]).is_err());
    }
    let mut bad = bytes.clone();
    bad.push(0);
    assert!(BinarySourceDescriptor::from_bytes(&bad).is_err());
    for offset in [24, 32, 40, 48, 56] {
        let mut bad = bytes.clone();
        bad[offset..offset + 8].copy_from_slice(&0u64.to_le_bytes());
        assert!(BinarySourceDescriptor::from_bytes(&bad).is_err());
    }
    let mut bad = bytes.clone();
    bad[24..32].copy_from_slice(&3u64.to_le_bytes());
    assert!(BinarySourceDescriptor::from_bytes(&bad).is_err());
    let mut bad = bytes.clone();
    bad[56..64].copy_from_slice(&3u64.to_le_bytes());
    assert!(BinarySourceDescriptor::from_bytes(&bad).is_err());
    let mut bad = bytes.clone();
    bad[189..221].copy_from_slice(&[1; 32]);
    assert!(BinarySourceDescriptor::from_bytes(&bad).is_err());
}
/// Interleaved root lanes are a separate descriptor identity: version 2 with
/// one layout byte, while the padded-stride layout keeps its v1 bytes.
#[test]
fn interleaved_root_lanes_encode_as_a_distinct_descriptor() {
    let padded = source();
    assert_eq!(padded.root_lane_layout(), RootLaneLayout::PaddedStride);
    let dense = source().with_root_lane_layout(RootLaneLayout::InterleavedRuns);
    assert_ne!(dense, padded);
    let (v1, v2) = (padded.canonical_bytes(), dense.canonical_bytes());
    assert_eq!(v1[17], 1);
    assert_eq!(v2[17], 2);
    assert_eq!(v2.len(), v1.len() + 1);
    assert_eq!(v2[..17], v1[..17]);
    assert_eq!(v2[18..24], v1[18..24]);
    assert_eq!(v2[24], 2);
    assert_eq!(v2[25..], v1[24..]);
    let decoded = BinarySourceDescriptor::from_bytes(&v2).unwrap();
    assert_eq!(decoded, dense);
    assert_eq!(decoded.root_lane_layout(), RootLaneLayout::InterleavedRuns);
    assert_eq!(BinarySourceDescriptor::from_bytes(&v1).unwrap(), padded);
    // One encoding per layout: v2 admits only the interleaved layout byte,
    // and no other version exists.
    for tag in [0u8, 1, 3, 255] {
        let mut bad = v2.clone();
        bad[24] = tag;
        assert!(BinarySourceDescriptor::from_bytes(&bad).is_err(), "{tag}");
    }
    for version in [0u8, 3, 255] {
        let mut bad = v2.clone();
        bad[17] = version;
        assert!(BinarySourceDescriptor::from_bytes(&bad).is_err());
    }
    let mut missing = v2.clone();
    missing.remove(24);
    assert!(BinarySourceDescriptor::from_bytes(&missing).is_err());
    for len in 0..v2.len() {
        assert!(BinarySourceDescriptor::from_bytes(&v2[..len]).is_err());
    }
    let mut trailing = v2;
    trailing.push(0);
    assert!(BinarySourceDescriptor::from_bytes(&trailing).is_err());
}

/// A source of several A blocks is its own identity: version 3, one layout
/// byte for either layout, then the block width; a single-block source keeps
/// its v1/v2 bytes, and each geometry has exactly one encoding.
#[test]
fn a_blocks_encode_as_a_distinct_descriptor_with_their_width() {
    let profiles = || BinaryCommitmentProfiles {
        a: [3; 32],
        b: [4; 32],
    };
    let single = BinarySourceDescriptor::new(
        BinaryIndexMap::new(8, 19, 32, 2).unwrap(),
        vec![[1; 32], [2; 32]],
        profiles(),
    )
    .unwrap();
    assert_eq!(single.index_map().ring_rows(), 4);
    assert_eq!(single.index_map().a_blocks(), 1);
    assert_eq!(single.a_owners(), 2);
    let v1 = single.canonical_bytes();
    assert_eq!(v1[17], 1);
    for layout in [
        RootLaneLayout::PaddedStride,
        RootLaneLayout::InterleavedRuns,
    ] {
        let blocks = BinarySourceDescriptor::new(
            BinaryIndexMap::new(8, 19, 32, 2)
                .unwrap()
                .with_a_block_rows(1)
                .unwrap(),
            vec![[1; 32], [2; 32]],
            profiles(),
        )
        .unwrap()
        .with_root_lane_layout(layout);
        assert_eq!(blocks.index_map().a_blocks(), 4);
        assert_eq!(blocks.a_owners(), 8);
        assert_ne!(blocks.index_map(), single.index_map());
        let v3 = blocks.canonical_bytes();
        assert_eq!(v3[17], 3);
        assert_eq!(v3[18..24], v1[18..24]);
        assert_eq!(
            v3[24],
            match layout {
                RootLaneLayout::PaddedStride => 1,
                RootLaneLayout::InterleavedRuns => 2,
            }
        );
        assert_eq!(v3[25..33], 1u64.to_le_bytes());
        assert_eq!(v3[33..], v1[24..]);
        assert_eq!(BinarySourceDescriptor::from_bytes(&v3).unwrap(), blocks);
        // The whole column (one block), a non-power of two and a width
        // beyond the column are not v3 encodings.
        for rows in [4u64, 3, 8, 0] {
            let mut bad = v3.clone();
            bad[25..33].copy_from_slice(&rows.to_le_bytes());
            assert!(BinarySourceDescriptor::from_bytes(&bad).is_err(), "{rows}");
        }
        for tag in [0u8, 3, 255] {
            let mut bad = v3.clone();
            bad[24] = tag;
            assert!(BinarySourceDescriptor::from_bytes(&bad).is_err(), "{tag}");
        }
        for len in 0..v3.len() {
            assert!(BinarySourceDescriptor::from_bytes(&v3[..len]).is_err());
        }
    }
    // 2^29 carriers at C = 1024 default to two blocks of 65536 rows: only the
    // v3 encoding exists, and its width must be an admitted one.
    let large = BinarySourceDescriptor::new(
        BinaryIndexMap::new(128, 1 << 29, 1 << 29, 1024).unwrap(),
        vec![[1; 32]],
        profiles(),
    )
    .unwrap();
    assert_eq!(large.index_map().a_block_rows(), BINARY_A_BLOCK_RING_ROWS);
    assert_eq!(large.index_map().a_blocks(), 2);
    let v3 = large.canonical_bytes();
    assert_eq!(v3[17], 3);
    assert_eq!(v3[25..33], 65_536u64.to_le_bytes());
    assert_eq!(BinarySourceDescriptor::from_bytes(&v3).unwrap(), large);
    let mut v1 = v3.clone();
    v1[17] = 1;
    v1.drain(24..33);
    assert!(BinarySourceDescriptor::from_bytes(&v1).is_err());
    let mut wide = v3.clone();
    wide[25..33].copy_from_slice(&131_072u64.to_le_bytes());
    assert!(BinarySourceDescriptor::from_bytes(&wide).is_err());
    // An evidenced narrower width (32768 rows at 2^29) decodes; widths without
    // evidence do not, among them 256 rows (G = 512, root B 127,401,984 wide,
    // 165.6 modeled quantum bits) and every other power of two.
    let mut narrow = v3.clone();
    narrow[25..33].copy_from_slice(&32_768u64.to_le_bytes());
    let decoded = BinarySourceDescriptor::from_bytes(&narrow).unwrap();
    assert_eq!(decoded.index_map().a_blocks(), 4);
    assert_eq!(decoded.canonical_bytes(), narrow);
    for rows in [256u64, 512, 1024, 2048, 4096, 8192, 16_384] {
        let mut bad = v3.clone();
        bad[25..33].copy_from_slice(&rows.to_le_bytes());
        assert!(BinarySourceDescriptor::from_bytes(&bad).is_err(), "{rows}");
    }
}

/// The admitted A blocks are exactly one block per column of at most 65536
/// rows and the rows of `BINARY_EVIDENCED_A_BLOCKS`, at every planned size
/// and every power-of-two width; the default above 2^28 is itself an
/// evidenced row. Descriptors cannot be built for any other split.
#[test]
fn a_block_widths_are_exactly_the_evidenced_set() {
    let profiles = || BinaryCommitmentProfiles {
        a: [3; 32],
        b: [4; 32],
    };
    for row in BINARY_EVIDENCED_A_BLOCKS {
        assert_eq!(row.columns, 1024);
        assert!(
            (BINARY_A_MIN_BLOCK_RING_ROWS..=BINARY_A_BLOCK_RING_ROWS).contains(&row.a_block_rows)
        );
        assert!((26..=32).contains(&row.log_carriers));
    }
    let mut admitted = 0;
    for log in 18..=32 {
        for columns in [256usize, 512, 1024] {
            let carriers = 1usize << log;
            if carriers < 4 * columns * 256 {
                continue;
            }
            let index = BinaryIndexMap::new(128, carriers, carriers, columns).unwrap();
            assert!(!index.is_test_block_fixture());
            let m = index.ring_rows();
            for rows in (0..=20).map(|k| 1usize << k).filter(|&rows| rows <= m) {
                let evidenced = BINARY_EVIDENCED_A_BLOCKS.contains(&BinaryABlockRow {
                    log_carriers: log,
                    columns,
                    a_block_rows: rows,
                });
                let expected = (rows == m && m <= BINARY_A_BLOCK_RING_ROWS) || evidenced;
                let split = index.clone().with_a_block_rows(rows);
                assert_eq!(split.is_ok(), expected, "2^{log} C {columns} rows {rows}");
                if let Ok(split) = split {
                    admitted += usize::from(split.a_blocks() > 1);
                    let descriptor =
                        BinarySourceDescriptor::new(split, vec![[1; 32]], profiles()).unwrap();
                    assert_eq!(
                        BinarySourceDescriptor::from_bytes(&descriptor.canonical_bytes()).unwrap(),
                        descriptor
                    );
                }
            }
            // The default split: one block up to 65536 rows, else an evidenced
            // row (only wide-c-v1's 1024 columns have one).
            let default = BinarySourceDescriptor::new(index.clone(), vec![[1; 32]], profiles());
            assert_eq!(
                default.is_ok(),
                m <= BINARY_A_BLOCK_RING_ROWS || columns == 1024,
                "2^{log} C {columns}"
            );
        }
    }
    assert_eq!(admitted, BINARY_EVIDENCED_A_BLOCKS.len());
    // The rows the review named: 2^29 with 256-row blocks (B 127,401,984,
    // 165.6 bits), 2^32 with 256-row blocks (B 1,019,215,872, 132 bits), 2^32
    // with 32768-row blocks (binding instance 0.07 bits above 169), and 2^26
    // with 256-row blocks.
    for (log, rows) in [(29, 256), (32, 256), (32, 32_768), (26, 256), (26, 4096)] {
        let index = BinaryIndexMap::new(128, 1 << log, 1 << log, 1024).unwrap();
        assert!(index.with_a_block_rows(rows).is_err(), "2^{log} {rows}");
    }
    let large = BinaryIndexMap::new(128, 1 << 32, 1 << 32, 1024).unwrap();
    assert_eq!(large.ring_rows(), 1 << 20);
    assert_eq!((large.a_block_rows(), large.a_blocks()), (65_536, 16));
    assert!(large.clone().with_a_block_rows(131_072).is_err());
    // 2^29 at C = 256 or 512 defaults to unevidenced blocks: no descriptor.
    for columns in [256, 512] {
        let index = BinaryIndexMap::new(128, 1 << 29, 1 << 29, columns).unwrap();
        assert!(index.admit_a_blocks().is_err());
        assert!(BinarySourceDescriptor::new(index, vec![[1; 32]], profiles()).is_err());
    }
}

/// Test-only fixtures below 2^18 carriers may use any power-of-two width
/// (this crate's unit tests build with the test configuration); from 2^18
/// carriers on, the production rule applies in every build.
#[test]
fn only_test_fixtures_below_two_to_the_eighteen_take_any_block_width() {
    let fixture = BinaryIndexMap::new(128, 1 << 17, 1 << 17, 2).unwrap();
    assert!(fixture.is_test_block_fixture());
    assert_eq!(fixture.ring_rows(), 1 << 14);
    for rows in [1, 2, 256, 4096, 1 << 14] {
        assert!(fixture.clone().with_a_block_rows(rows).is_ok(), "{rows}");
    }
    assert!(fixture.clone().with_a_block_rows(3).is_err());
    assert!(fixture.with_a_block_rows(1 << 15).is_err());
    let planned = BinaryIndexMap::new(128, 1 << 18, 1 << 18, 2).unwrap();
    assert!(!planned.is_test_block_fixture());
    assert!(planned.clone().with_a_block_rows(1 << 15).is_ok());
    for rows in [1, 256, 1 << 14] {
        assert!(planned.clone().with_a_block_rows(rows).is_err(), "{rows}");
    }
}

#[test]
fn windows_are_exact_and_off_by_one_is_rejected() {
    let s8 = (8i32.pow(8) - 1) / 7;
    assert_eq!(
        CANONICAL_IMAGE_WINDOW,
        (
            -((BINARY_SOURCE_Q as i32 - 1) / 2),
            (BINARY_SOURCE_Q as i32 - 1) / 2
        )
    );
    assert_eq!(ENFORCED_IMAGE_WINDOW, (-4 * s8, 3 * s8));
    assert_eq!(
        BINARY_RESPONSE_INTERVAL,
        (-4 * ((8i32.pow(4) - 1) / 7), 3 * ((8i32.pow(4) - 1) / 7))
    );
    for (offset, value) in [
        (68, CANONICAL_IMAGE_WINDOW.0),
        (72, CANONICAL_IMAGE_WINDOW.1),
        (76, ENFORCED_IMAGE_WINDOW.0),
        (80, ENFORCED_IMAGE_WINDOW.1),
    ] {
        for delta in [-1, 1] {
            let mut bytes = source().canonical_bytes();
            bytes[offset..offset + 4].copy_from_slice(&(value + delta).to_le_bytes());
            assert!(BinarySourceDescriptor::from_bytes(&bytes).is_err());
        }
    }
}
#[test]
fn prime_planes_are_bounded_by_the_committed_polynomial_count() {
    let s = source();
    let mut claim = PrimeGroupClaim {
        point: vec![0.into(); 11],
        evaluations: vec![
            PrimePlaneClaim {
                polynomial: 0,
                value: 0.into(),
            },
            PrimePlaneClaim {
                polynomial: 1,
                value: 0.into(),
            },
        ],
    };
    assert_eq!(
        PrimePlaneManifest::with_field_profile(&s, Some(claim.clone()), BinaryFieldProfile::P128)
            .unwrap()
            .planes()
            .len(),
        2
    );
    claim.evaluations.push(PrimePlaneClaim {
        polynomial: 0,
        value: 0.into(),
    });
    assert!(
        PrimePlaneManifest::with_field_profile(&s, Some(claim), BinaryFieldProfile::P128).is_err()
    );
}
struct Token(SourceAgreementBinding);
impl SourceAgreementProof for Token {
    fn binding(&self) -> &SourceAgreementBinding {
        &self.0
    }
}
#[test]
fn agreement_binds_every_context_component() {
    let binding = SourceAgreementBinding {
        session: [1; 32],
        group: [2; 32],
        source: source(),
        terminal_prime_claims: [3; 32],
    };
    let opening = BinaryOpening::from_authenticated_readings(1u8, 1u128, binding.clone());
    assert!(opening.agreement_requires(&Token(binding.clone())).is_ok());
    let mut wrong = binding.clone();
    wrong.session = [9; 32];
    assert!(opening.agreement_requires(&Token(wrong)).is_err());
    let mut wrong = binding.clone();
    wrong.group = [9; 32];
    assert!(opening.agreement_requires(&Token(wrong)).is_err());
    let mut wrong = binding.clone();
    wrong.terminal_prime_claims = [9; 32];
    assert!(opening.agreement_requires(&Token(wrong)).is_err());
    let mut wrong = binding;
    wrong.source = BinarySourceDescriptor::new(
        BinaryIndexMap::new(16, 19, 8, 2).unwrap(),
        vec![[8; 32]],
        BinaryCommitmentProfiles {
            a: [3; 32],
            b: [4; 32],
        },
    )
    .unwrap();
    assert!(opening.agreement_requires(&Token(wrong)).is_err());
}

#[test]
fn descriptor_rejects_overflow_and_invalid_relations() {
    let good = source().canonical_bytes();
    for (offset, values) in [
        (24, vec![0, 3, 129, u64::MAX]),
        (32, vec![0, 129, u64::MAX]),
        (40, vec![0, 1, 7, u64::MAX]),
        (48, vec![0, 3, 4, u64::MAX]),
        (56, vec![0, 1, 3, 4097, u64::MAX]),
    ] {
        for value in values {
            let mut bytes = good.clone();
            bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
            assert!(
                BinarySourceDescriptor::from_bytes(&bytes).is_err(),
                "offset {offset}, value {value}"
            );
        }
    }
}

#[test]
fn agreement_rejects_each_descriptor_binding_change() {
    let source = source();
    let binding = SourceAgreementBinding {
        session: [1; 32],
        group: [2; 32],
        source: source.clone(),
        terminal_prime_claims: [3; 32],
    };
    let opening = BinaryOpening::from_authenticated_readings(1u8, 1u128, binding.clone());
    let changes = [
        BinarySourceDescriptor::new(
            BinaryIndexMap::new(16, 19, 8, 2).unwrap(),
            source.polynomials().to_vec(),
            source.profiles().clone(),
        )
        .unwrap(),
        BinarySourceDescriptor::new(
            BinaryIndexMap::new(8, 20, 8, 2).unwrap(),
            source.polynomials().to_vec(),
            source.profiles().clone(),
        )
        .unwrap(),
        BinarySourceDescriptor::new(
            BinaryIndexMap::new(8, 19, 16, 2).unwrap(),
            source.polynomials().to_vec(),
            source.profiles().clone(),
        )
        .unwrap(),
        BinarySourceDescriptor::new(
            BinaryIndexMap::new(8, 19, 8, 1).unwrap(),
            source.polynomials().to_vec(),
            source.profiles().clone(),
        )
        .unwrap(),
        BinarySourceDescriptor::new(
            source.index_map().clone(),
            vec![[2; 32], [1; 32]],
            source.profiles().clone(),
        )
        .unwrap(),
        BinarySourceDescriptor::new(
            source.index_map().clone(),
            source.polynomials().to_vec(),
            BinaryCommitmentProfiles {
                a: [9; 32],
                b: [4; 32],
            },
        )
        .unwrap(),
    ];
    for source in changes {
        let mut wrong = binding.clone();
        wrong.source = source;
        assert!(opening.agreement_requires(&Token(wrong)).is_err());
    }
}

#[test]
fn group_dimensions_cannot_overflow_across_polynomials() {
    let map = BinaryIndexMap::new(128, 1, 1usize << (usize::BITS - 9), 1).unwrap();
    assert!(BinarySourceDescriptor::new(
        map,
        vec![[1; 32], [2; 32]],
        BinaryCommitmentProfiles {
            a: [3; 32],
            b: [4; 32]
        }
    )
    .is_err());
}
