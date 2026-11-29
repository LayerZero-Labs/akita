use super::*;
use akita_algebra::binary::BinaryField162;
use akita_algebra::ring::trinomial::signed::signed_trinomial_product;
use akita_algebra::MinusTrinomial;
use akita_challenges::{FoldChallengeDrawDomain, FoldChallengeFamily, FoldDraw};
use akita_params::binary_setup::BinaryFieldProfile;
use akita_types::binary_source::{
    BinaryCommitmentProfiles, BinaryIndexMap, BinaryTerminalClaim, PrimeGroupClaim,
    PrimePlaneClaim, PrimePlaneManifest,
};
use jolt_field::Prime128Offset275;

struct SeedDraw;
impl FoldDraw for SeedDraw {
    fn draw_message<T>(
        &mut self,
        len: usize,
        decode: impl FnOnce(&[u8]) -> Result<Option<T>, AkitaError>,
    ) -> Result<Option<T>, AkitaError> {
        decode(&vec![17; len])
    }
}

fn expand(descriptor: &BinarySourceDescriptor, words: &[Vec<u128>]) -> Vec<[i128; 648]> {
    let index = descriptor.index_map();
    let rows = index.padded_carriers() / (4 * index.columns());
    let mut expanded = vec![[0; 648]; words.len() * index.columns() * rows];
    for (owner, words) in words.iter().enumerate() {
        for (word, value) in words.iter().enumerate() {
            for bit in 0..index.word_width() {
                let position = index.logical_to_ring(word, bit).unwrap();
                expanded[(owner * index.columns() + position.column) * rows + position.ring_row]
                    [position.coefficient] =
                    i128::from(position.sign) * ((value >> bit) & 1) as i128;
            }
        }
    }
    expanded
}

#[test]
fn packed_kernels_match_signed_reference_with_padding_and_owners() {
    for width in [1, 8, 32, 128] {
        check_packed_kernels(width, 2, 16, 2, None);
    }
}

/// Several polynomials over several test-only A blocks: the image kernel's
/// regrouping from its (polynomial, column, block) chunks to the A-owner
/// order (polynomial, block, column, rank) equals a naive per-block product
/// `T_((p,g),b) = A f_((p,g),b)`, and the factored residual, the limb-CRT
/// remainders and the reference relation agree row for row, at
/// `(P, G) = (2, 2)` and `(3, 4)`.
#[test]
fn packed_kernels_match_per_block_reference_for_several_polynomials() {
    for width in [8, 128] {
        check_packed_kernels(width, 2, 16, 2, Some(1));
        check_packed_kernels(width, 3, 16, 1, Some(1));
        check_packed_kernels(width, 2, 32, 2, Some(2));
    }
}

fn check_packed_kernels(
    width: usize,
    polynomials: usize,
    carriers: usize,
    columns: usize,
    a_block_rows: Option<usize>,
) {
    type F = Prime128Offset275;
    let logical_len = carriers * (128 / width) - 3;
    let mut index = BinaryIndexMap::new(width, logical_len, carriers, columns).unwrap();
    if let Some(rows) = a_block_rows {
        index = index.with_a_block_rows(rows).unwrap();
        assert!(index.a_blocks() >= 2);
    }
    let (ring_rows, block_rows, blocks) =
        (index.ring_rows(), index.a_block_rows(), index.a_blocks());
    let descriptor = BinarySourceDescriptor::new(
        index,
        (0..polynomials).map(|p| [p as u8 + 1; 32]).collect(),
        BinaryCommitmentProfiles {
            a: [3; 32],
            b: [4; 32],
        },
    )
    .unwrap();
    assert_eq!(descriptor.a_owners(), polynomials * blocks);
    let mask = u128::MAX >> (128 - width);
    let words = (0..polynomials)
        .map(|owner| {
            (0..logical_len)
                .map(|i| {
                    ((i as u128).wrapping_mul(0x9137_afe9_1234_5678)
                        ^ ((owner + 1) as u128).rotate_left((i % 128) as u32))
                        & mask
                })
                .collect()
        })
        .collect::<Vec<Vec<u128>>>();
    let packed = pack_logical_words(&descriptor, &words).unwrap().carriers;
    let expanded = expand(&descriptor, &words);
    for owner in 0..polynomials {
        for carrier in 0..carriers {
            let mut expected = 0u128;
            for slot in 0..128 / width {
                if let Some(&word) = words[owner].get(carrier * (128 / width) + slot) {
                    expected |= word << (slot * width);
                }
            }
            assert_eq!(
                packed[owner * carriers
                    + descriptor
                        .index_map()
                        .kernel_carrier_index(carrier)
                        .unwrap()],
                expected
            );
        }
    }
    // A has the width of one block.
    let matrix = (0..3)
        .map(|rank| {
            (0..block_rows)
                .map(|row| {
                    std::array::from_fn(|i| {
                        ((i * 997 + row * 123 + rank * 11) % 10001) as i128 - 5000
                    })
                })
                .collect()
        })
        .collect::<Vec<Vec<[i128; 648]>>>();
    let images = image_hint(&descriptor, 3, &matrix, &packed).unwrap();
    // Naive per-block products, in A-owner order: polynomial, block, column,
    // rank. `expand` lays out polynomial, column, ring row.
    let mut reference_images = Vec::new();
    for polynomial in 0..polynomials {
        for block in 0..blocks {
            for column in 0..columns {
                let start = (polynomial * columns + column) * ring_rows + block * block_rows;
                let source = &expanded[start..start + block_rows];
                for row in &matrix {
                    let mut image = [0i128; 648];
                    for (source, multiplier) in source.iter().zip(row) {
                        for (output, value) in image.iter_mut().zip(
                            signed_trinomial_product::<648, MinusTrinomial>(source, multiplier)
                                .unwrap(),
                        ) {
                            *output += value;
                        }
                    }
                    reference_images.push(image.map(|x| {
                        Q24Image::from_residue(x.rem_euclid(i128::from(BINARY_SOURCE_Q)) as u32)
                            .unwrap()
                    }));
                }
            }
        }
    }
    assert_eq!(images, reference_images);
    let challenges = SeedDraw
        .draw_fold_challenges(
            &FoldChallengeFamily::new(
                FoldChallengeDrawDomain::EvaluationTrace,
                162,
                FoldChallengeDistribution::BinaryRoot,
                None,
            )
            .unwrap(),
            columns,
            polynomials,
        )
        .unwrap()
        .unwrap();
    let reference = crate::binary_root::BinaryRootRelation::build(
        &descriptor,
        &matrix,
        &expanded,
        &images,
        &challenges,
        FoldChallengeDistribution::BinaryRoot,
    )
    .unwrap();
    assert_eq!(reference.rows.len(), 3 * polynomials * blocks);
    let actual = probe_packed(
        &descriptor,
        &matrix,
        &packed,
        &images,
        &challenges,
        FoldChallengeDistribution::BinaryRoot,
    )
    .unwrap()
    .unwrap();
    assert_eq!(actual.response, reference.response);
    assert_eq!(actual.embedded_challenges, reference.embedded_challenges);
    for (actual, reference) in actual.rows.iter().zip(&reference.rows) {
        assert_eq!(actual.remainder, reference.remainder);
        assert_eq!(actual.quotient, reference.quotient);
    }
    let remainders = crate::binary_root::BinaryRootRelation::remainders(
        &descriptor,
        &matrix,
        &actual.response,
        &images,
        &challenges,
        FoldChallengeDistribution::BinaryRoot,
    )
    .unwrap();
    assert!(remainders
        .iter()
        .eq(reference.rows.iter().map(|row| &row.remainder)));
    // A forged image of A owner 1 (block 1 of polynomial 0), column 0, A row
    // 0 leaves that owner's residual off q: both the limb-CRT remainders and
    // the reference relation refuse it.
    if blocks >= 2 {
        let mut forged = images.clone();
        let target = columns * 3;
        forged[target][0] =
            Q24Image::from_residue((forged[target][0].residue() + 1) % BINARY_SOURCE_Q).unwrap();
        assert!(crate::binary_root::BinaryRootRelation::remainders(
            &descriptor,
            &matrix,
            &actual.response,
            &forged,
            &challenges,
            FoldChallengeDistribution::BinaryRoot,
        )
        .is_err());
        assert!(crate::binary_root::BinaryRootRelation::build(
            &descriptor,
            &matrix,
            &expanded,
            &forged,
            &challenges,
            FoldChallengeDistribution::BinaryRoot,
        )
        .is_err());
    }
    let row_bits = (carriers / columns).trailing_zeros() as usize;
    let column_bits = columns.trailing_zeros() as usize;
    let point = (0..row_bits + column_bits)
        .map(|i| {
            BinaryField162::from_words([13 + i as u64, 0, 0])
                .unwrap()
                .to_bytes()
        })
        .collect::<Vec<_>>();
    let terminal = BinaryTerminalClaim::new(
        &descriptor,
        [2; 32],
        point[..row_bits].to_vec(),
        point[row_bits..].to_vec(),
        [0; 21],
    )
    .unwrap();
    assert_eq!(
        crate::binary_root::evaluation::packed_row_partials(&descriptor, &terminal, &packed)
            .unwrap(),
        crate::binary_root::binary_row_partials(&descriptor, &terminal, &expanded).unwrap()
    );
    let primes = PrimePlaneManifest::with_field_profile(
        &descriptor,
        Some(PrimeGroupClaim {
            point: (0..8 + carriers.trailing_zeros() as usize)
                .map(|i| ((i + 3) as u128).into())
                .collect(),
            evaluations: vec![PrimePlaneClaim {
                polynomial: 1,
                value: 0.into(),
            }],
        }),
        BinaryFieldProfile::P128,
    )
    .unwrap();
    assert_eq!(
        crate::binary_root::prime::packed_prime_plane_digits::<F>(&descriptor, &primes, &packed)
            .unwrap(),
        crate::binary_root::prime_plane_digits::<F>(&descriptor, &primes, &expanded).unwrap()
    );
}

#[test]
fn compact_import_rejects_wrong_shapes_and_oversized_words() {
    let descriptor = BinarySourceDescriptor::new(
        BinaryIndexMap::new(8, 3, 8, 2).unwrap(),
        vec![[1; 32]],
        BinaryCommitmentProfiles {
            a: [3; 32],
            b: [4; 32],
        },
    )
    .unwrap();
    assert!(pack_logical_words(&descriptor, &[]).is_err());
    assert!(pack_logical_words(&descriptor, &[vec![1, 2]]).is_err());
    assert!(pack_logical_words(&descriptor, &[vec![1, 2, 256]]).is_err());
}

/// The base's serial response scan, verbatim: the oracle of the parallel
/// row packing.
fn base_serial_scan(
    scalar: &[[i64; 162]],
) -> Result<Option<Vec<[i128; SOURCE_RING_DEGREE]>>, AkitaError> {
    let mut response = Vec::new();
    for components in scalar.chunks_exact(4) {
        let mut lifted = [[0i128; 162]; 4];
        for (destination, source) in lifted.iter_mut().zip(components) {
            for (out, &value) in destination.iter_mut().zip(source) {
                *out = i128::from(value);
            }
        }
        let packed = pack_signed_components(&lifted)?;
        if packed.iter().any(|&coefficient| {
            coefficient < i128::from(BINARY_RESPONSE_INTERVAL.0)
                || coefficient > i128::from(BINARY_RESPONSE_INTERVAL.1)
        }) {
            return Ok(None);
        }
        response.push(packed);
    }
    Ok(Some(response))
}

/// The parallel row packing against the base serial scan: the same rows after
/// the rows already present when every row is in range, and a rejection
/// exactly when some row leaves the interval (wherever it is, and whichever
/// rows follow it).
#[test]
fn response_rows_pack_like_the_base_serial_scan() {
    let rows = 37;
    let scalar = (0..4 * rows)
        .map(|component| {
            std::array::from_fn(|s| ((component * 162 + s) as i64 * 7919) % 1500 - 700)
        })
        .collect::<Vec<[i64; 162]>>();
    let mut response = vec![[1; SOURCE_RING_DEGREE]];
    assert!(pack_response_rows(&scalar, &mut response).unwrap());
    let expected = base_serial_scan(&scalar).unwrap().unwrap();
    assert_eq!(response[0], [1; SOURCE_RING_DEGREE]);
    assert_eq!(response[1..], expected[..]);

    for bad_rows in [vec![0], vec![rows - 1], vec![5, 30], vec![17, 18]] {
        let mut rejected = scalar.clone();
        for &row in &bad_rows {
            // An even position keeps its sign in the packed row.
            rejected[4 * row + 2][10] = i64::from(BINARY_RESPONSE_INTERVAL.1) + 1;
        }
        assert!(base_serial_scan(&rejected).unwrap().is_none());
        let mut response = Vec::new();
        assert!(
            !pack_response_rows(&rejected, &mut response).unwrap(),
            "{bad_rows:?}"
        );
    }
}

/// The parallel row packing against the base serial scan on random rows with
/// random failing rows on either bound and at the i64 extremes, after 0..2
/// rows already present, under 1, 2, 7 and 16 threads. Adopted from
/// a review probe.
#[cfg(feature = "parallel")]
#[test]
fn response_rows_match_the_base_serial_scan_under_every_thread_count() {
    use rand::{rngs::StdRng, Rng, SeedableRng};
    let (low, high) = (
        i64::from(BINARY_RESPONSE_INTERVAL.0),
        i64::from(BINARY_RESPONSE_INTERVAL.1),
    );
    let mut rng = StdRng::seed_from_u64(0xc0ffee);
    let mut rejected = 0;
    for threads in [1usize, 2, 7, 16] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        for trial in 0..400 {
            let rows = rng.gen_range(1..=300usize);
            // In-range values: even positions keep their sign, odd ones flip it.
            let mut scalar = (0..4 * rows)
                .map(|_| {
                    std::array::from_fn(|s| {
                        let value = rng.gen_range(low.max(-high)..=high.min(-low));
                        if s % 2 == 0 {
                            value
                        } else {
                            -value
                        }
                    })
                })
                .collect::<Vec<[i64; 162]>>();
            let failures = if trial % 4 == 0 {
                0
            } else {
                rng.gen_range(1..=5usize)
            };
            for _ in 0..failures {
                let row = rng.gen_range(0..rows);
                let component = rng.gen_range(0..4);
                let s = rng.gen_range(0..162);
                // Out of the interval on either side, including i64 extremes.
                scalar[4 * row + component][s] = match rng.gen_range(0..4) {
                    0 => high + 1,
                    1 => low - 1,
                    2 => i64::MAX,
                    _ => i64::MIN,
                };
            }
            let expected = base_serial_scan(&scalar);
            let prefix = vec![[3i128; SOURCE_RING_DEGREE]; trial % 3];
            let mut response = prefix.clone();
            let got = pool.install(|| pack_response_rows(&scalar, &mut response));
            match (expected, got) {
                (Ok(Some(rows_expected)), Ok(true)) => {
                    assert_eq!(response[..prefix.len()], prefix[..]);
                    assert_eq!(response[prefix.len()..], rows_expected[..]);
                }
                (Ok(None), Ok(false)) => rejected += 1,
                (Err(a), Err(b)) => assert_eq!(format!("{a:?}"), format!("{b:?}")),
                (e, g) => panic!("trial {trial} threads {threads}: base {e:?} candidate {g:?}"),
            }
        }
    }
    // Both outcomes occur.
    assert!(rejected > 0 && rejected < 4 * 400);
}
