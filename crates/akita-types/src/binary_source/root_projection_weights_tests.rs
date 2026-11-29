use super::*;
use crate::binary_source::{
    binary_scalar_challenges, BinaryCommitmentProfiles, BinaryIndexMap, BinarySourceDescriptor,
};
use akita_algebra::ring::trinomial::module_map::pack_signed_components;
use akita_algebra::ring::trinomial::signed::signed_trinomial_product;
use akita_challenges::{Challenges, SparseChallenge};
use akita_params::binary_setup::BinaryFieldProfile;
use jolt_field::{One, Prime128Offset275 as F, Ring, Zero};

#[test]
fn projection_direct_weights_match_integer_residual_for_arbitrary_coefficient_rows() {
    let descriptor = BinarySourceDescriptor::new(
        BinaryIndexMap::new(128, 8, 8, 2).unwrap(),
        vec![[1; 32], [9; 32]],
        BinaryCommitmentProfiles {
            a: [2; 32],
            b: [3; 32],
        },
    )
    .unwrap();
    let plan =
        BinaryRootWitnessPlan::for_profile(&descriptor, 3, 256, BinaryFieldProfile::P128, true, 0)
            .unwrap();
    let challenges = Challenges::from_sparse(
        (0..4)
            .map(|column| SparseChallenge {
                positions: vec![0, 81, 161].into(),
                coeffs: vec![1, -1, if column == 0 { 1 } else { -1 }].into(),
            })
            .collect(),
        2,
        2,
    )
    .unwrap();
    let matrix: Vec<Vec<[i128; 648]>> = (0..3)
        .map(|i| {
            vec![std::array::from_fn(|t| {
                ((t * 7 + i * 13) % 101) as i128 - 50
            })]
        })
        .collect();
    let rho: Vec<[F; 648]> = (0..6)
        .map(|i| std::array::from_fn(|t| F::from_u64((t * 17 + i * 29 + 1) as u64)))
        .collect();
    let mut natural = plan
        .repacking()
        .segments()
        .iter()
        .map(|segment| {
            vec![
                0i8;
                segment.elements * segment.digits * segment.geometry.polynomial_modulus_dimension()
            ]
        })
        .collect::<Vec<_>>();
    for (segment, values) in natural.iter_mut().take(2).enumerate() {
        for (index, digit) in values.iter_mut().enumerate() {
            *digit = ((index * 3 + segment * 5) % 8) as i8 - 4;
        }
    }
    let recompose = |segment: usize, element: usize, digits: usize| {
        std::array::from_fn::<_, 648, _>(|t| {
            (0..digits)
                .map(|d| {
                    i128::from(natural[segment][(element * digits + d) * 648 + t])
                        * 8i128.pow(d as u32)
                })
                .sum::<i128>()
        })
    };
    let scalar = binary_scalar_challenges(&descriptor, &challenges).unwrap();
    let mut expected = F::zero();
    for owner in 0..2 {
        let response = recompose(0, owner, 4);
        for (i, row) in matrix.iter().enumerate() {
            let mut residual =
                signed_trinomial_product::<648, MinusTrinomial>(&row[0], &response).unwrap();
            for (column, scalar) in scalar[owner * 2..(owner + 1) * 2].iter().enumerate() {
                let challenge =
                    pack_signed_components(&[*scalar, [0; 162], [0; 162], [0; 162]]).unwrap();
                let image = recompose(1, (owner * 2 + column) * 3 + i, 8);
                let product =
                    signed_trinomial_product::<648, MinusTrinomial>(&challenge, &image).unwrap();
                for (value, term) in residual.iter_mut().zip(product) {
                    *value -= term;
                }
            }
            for (&weight, value) in rho[owner * 3 + i].iter().zip(residual) {
                expected += weight * F::from_i128(value);
            }
        }
    }
    let weights = binary_direct_a_weights(
        &plan,
        Some(BinaryAOperand::new::<F>(&matrix)),
        &challenges,
        &rho,
    )
    .unwrap();
    let table = plan
        .repacking()
        .repack(&natural.iter().map(Vec::as_slice).collect::<Vec<_>>())
        .unwrap()
        .into_iter()
        .map(|x| F::from_i64(i64::from(x)))
        .collect::<Vec<_>>();
    let terms = weights
        .materialize()
        .unwrap()
        .into_iter()
        .enumerate()
        .filter(|(_, weight)| !weight.is_zero())
        .collect();
    let relation = NativeRootWeights::new(table.len(), terms, expected).unwrap();
    relation.check_table(&table).unwrap();
    let mut changed = table.clone();
    let address = plan.repacking().coefficient_address(1, 0, 0, 647).unwrap();
    changed[address] += F::one();
    assert!(relation.check_table(&changed).is_err());
    assert!(binary_direct_a_weights(
        &plan,
        Some(BinaryAOperand::new::<F>(&matrix)),
        &challenges,
        &rho[..2]
    )
    .is_err());
}

/// Direct A weights over several polynomials and several test-only A blocks
/// against an independent integer residual: A owner `o = p G + g` reads the
/// response rows `g m_A .. (g + 1) m_A` of polynomial `p`, the images of owner
/// `o` (A-owner, column, A row) and polynomial `p`'s column challenges, and
/// carries its own `rho` per A row. `(P, G) = (2, 2)`, `(3, 4)` and `(2, 4)`.
#[test]
fn projection_direct_weights_match_block_residual_for_several_polynomials() {
    use crate::binary_source::RootLaneLayout;
    for (polynomials, carriers, columns, a_block_rows, layout) in [
        (
            2usize,
            16usize,
            2usize,
            1usize,
            RootLaneLayout::PaddedStride,
        ),
        (3, 16, 1, 1, RootLaneLayout::PaddedStride),
        (2, 32, 1, 2, RootLaneLayout::PaddedStride),
        (2, 16, 2, 1, RootLaneLayout::InterleavedRuns),
        (3, 16, 1, 1, RootLaneLayout::InterleavedRuns),
    ] {
        let index = BinaryIndexMap::new(128, carriers, carriers, columns)
            .unwrap()
            .with_a_block_rows(a_block_rows)
            .unwrap();
        let (ring_rows, blocks) = (index.ring_rows(), index.a_blocks());
        assert!(blocks >= 2);
        let descriptor = BinarySourceDescriptor::new(
            index,
            (0..polynomials).map(|p| [p as u8 + 1; 32]).collect(),
            BinaryCommitmentProfiles {
                a: [2; 32],
                b: [3; 32],
            },
        )
        .unwrap()
        .with_root_lane_layout(layout);
        let owners = polynomials * blocks;
        assert_eq!(descriptor.a_owners(), owners);
        let plan = BinaryRootWitnessPlan::for_profile(
            &descriptor,
            3,
            256,
            BinaryFieldProfile::P128,
            true,
            0,
        )
        .unwrap();
        assert_eq!(plan.projection_bounds().residual_rows(), 3 * owners);
        let challenges = Challenges::from_sparse(
            (0..polynomials * columns)
                .map(|slot| SparseChallenge {
                    positions: vec![0, 81, 161 - (slot % 7) as u32].into(),
                    coeffs: vec![1, -1, if slot % 2 == 0 { 1 } else { -1 }].into(),
                })
                .collect(),
            columns,
            polynomials,
        )
        .unwrap();
        // A has the width of one block.
        let matrix: Vec<Vec<[i128; 648]>> = (0..3)
            .map(|i| {
                (0..a_block_rows)
                    .map(|j| std::array::from_fn(|t| ((t * 7 + i * 13 + j * 5) % 101) as i128 - 50))
                    .collect()
            })
            .collect();
        let rho: Vec<[F; 648]> = (0..3 * owners)
            .map(|i| std::array::from_fn(|t| F::from_u64((t * 17 + i * 29 + 1) as u64)))
            .collect();
        let mut natural = plan
            .repacking()
            .segments()
            .iter()
            .map(|segment| {
                vec![
                    0i8;
                    segment.elements
                        * segment.digits
                        * segment.geometry.polynomial_modulus_dimension()
                ]
            })
            .collect::<Vec<_>>();
        for (segment, values) in natural.iter_mut().take(2).enumerate() {
            for (index, digit) in values.iter_mut().enumerate() {
                *digit = ((index * 3 + segment * 5 + index / 648) % 8) as i8 - 4;
            }
        }
        let recompose = |segment: usize, element: usize, digits: usize| {
            std::array::from_fn::<_, 648, _>(|t| {
                (0..digits)
                    .map(|d| {
                        i128::from(natural[segment][(element * digits + d) * 648 + t])
                            * 8i128.pow(d as u32)
                    })
                    .sum::<i128>()
            })
        };
        let scalar = binary_scalar_challenges(&descriptor, &challenges).unwrap();
        let mut expected = F::zero();
        for polynomial in 0..polynomials {
            for block in 0..blocks {
                let owner = polynomial * blocks + block;
                for (i, row) in matrix.iter().enumerate() {
                    let mut residual = [0i128; 648];
                    for (j, entry) in row.iter().enumerate() {
                        // Response: polynomial-major ring rows.
                        let response =
                            recompose(0, polynomial * ring_rows + block * a_block_rows + j, 4);
                        let product =
                            signed_trinomial_product::<648, MinusTrinomial>(entry, &response)
                                .unwrap();
                        for (value, term) in residual.iter_mut().zip(product) {
                            *value += term;
                        }
                    }
                    for column in 0..columns {
                        let challenge = pack_signed_components(&[
                            scalar[polynomial * columns + column],
                            [0; 162],
                            [0; 162],
                            [0; 162],
                        ])
                        .unwrap();
                        let image = recompose(1, (owner * columns + column) * 3 + i, 8);
                        let product =
                            signed_trinomial_product::<648, MinusTrinomial>(&challenge, &image)
                                .unwrap();
                        for (value, term) in residual.iter_mut().zip(product) {
                            *value -= term;
                        }
                    }
                    for (&weight, value) in rho[owner * 3 + i].iter().zip(residual) {
                        expected += weight * F::from_i128(value);
                    }
                }
            }
        }
        let weights = binary_direct_a_weights(
            &plan,
            Some(BinaryAOperand::new::<F>(&matrix)),
            &challenges,
            &rho,
        )
        .unwrap();
        let table = plan
            .repacking()
            .repack(&natural.iter().map(Vec::as_slice).collect::<Vec<_>>())
            .unwrap()
            .into_iter()
            .map(|x| F::from_i64(i64::from(x)))
            .collect::<Vec<_>>();
        let dense = weights.materialize().unwrap();
        // The structured oracle (direct A and image families, padded or
        // interleaved lanes) equals the dense table at a point.
        let point = (0..table.len().trailing_zeros())
            .map(|i| F::from_u64(3 + 11 * i as u64))
            .collect::<Vec<_>>();
        let at_point = dense
            .iter()
            .enumerate()
            .filter(|(_, weight)| !weight.is_zero())
            .fold(F::zero(), |sum, (address, &weight)| {
                sum + weight * akita_algebra::offset_eq::eq_eval_at_index(&point, address)
            });
        assert_eq!(weights.evaluate(&point).unwrap(), at_point, "{layout:?}");
        let terms = dense
            .into_iter()
            .enumerate()
            .filter(|(_, weight)| !weight.is_zero())
            .collect();
        let relation = NativeRootWeights::new(table.len(), terms, expected).unwrap();
        relation.check_table(&table).unwrap();
        // One more unit in the last image of the last owner, or in the last
        // response row of the last polynomial, breaks the relation.
        for (segment, element) in [
            (1, owners * columns * 3 - 1),
            (0, polynomials * ring_rows - 1),
        ] {
            let mut changed = table.clone();
            let address = plan
                .repacking()
                .coefficient_address(segment, element, 0, 647)
                .unwrap();
            changed[address] += F::one();
            assert!(
                relation.check_table(&changed).is_err(),
                "{segment} {element}"
            );
        }
        // Rho per polynomial (the single-block count) is rejected.
        assert!(binary_direct_a_weights(
            &plan,
            Some(BinaryAOperand::new::<F>(&matrix)),
            &challenges,
            &rho[..3 * polynomials]
        )
        .is_err());
    }
}

use jolt_field::{Ext2, Prime64Offset59};
use rand::{rngs::StdRng, Rng, SeedableRng};
type E64 = Ext2<Prime64Offset59>;

fn extension(rng: &mut StdRng) -> E64 {
    E64::new(
        Prime64Offset59::from_u64(rng.gen()),
        Prime64Offset59::from_u64(rng.gen::<u64>() | 1),
    )
}

fn quotient_plan(owners: usize, rows: usize, columns: usize) -> BinaryRootWitnessPlan {
    quotient_plan_in(
        owners,
        rows,
        columns,
        crate::root_repacking::RootLaneLayout::PaddedStride,
    )
}

fn quotient_plan_in(
    owners: usize,
    rows: usize,
    columns: usize,
    layout: crate::root_repacking::RootLaneLayout,
) -> BinaryRootWitnessPlan {
    use akita_params::binary_setup::BinaryFieldProfile;
    let descriptor = BinarySourceDescriptor::new(
        BinaryIndexMap::new(128, 4 * rows * columns, 4 * rows * columns, columns).unwrap(),
        (0..owners).map(|owner| [owner as u8; 32]).collect(),
        BinaryCommitmentProfiles {
            a: [2; 32],
            b: [3; 32],
        },
    )
    .unwrap()
    .with_root_lane_layout(layout);
    BinaryRootWitnessPlan::for_profile(&descriptor, 3, 256, BinaryFieldProfile::P64, true, 0)
        .unwrap()
}

#[test]
fn scalar_preparation_rejects_malformed_challenges_and_reuse_for_other_geometry() {
    let plan = quotient_plan(1, 1, 2);
    let raw = |challenge| Challenges::from_sparse(vec![challenge; 2], 2, 1).unwrap();
    let valid = raw(SparseChallenge {
        positions: vec![0, 81, 161].into(),
        coeffs: vec![1, -1, 1].into(),
    });
    let prepared = valid.prepare(plan.descriptor()).unwrap();
    for other in [quotient_plan(2, 1, 2), quotient_plan(1, 2, 1)] {
        assert!(prepared.as_ref().prepare(other.descriptor()).is_err());
    }
    let excessive_weight = akita_challenges::FoldChallengeDistribution::BinaryRoot.weight() + 1;
    for malformed in [
        SparseChallenge {
            positions: vec![0].into(),
            coeffs: vec![2].into(),
        },
        SparseChallenge {
            positions: vec![0, 0].into(),
            coeffs: vec![1, -1].into(),
        },
        SparseChallenge {
            positions: vec![162].into(),
            coeffs: vec![1].into(),
        },
        SparseChallenge {
            positions: (0..excessive_weight).map(|s| s as u32).collect(),
            coeffs: vec![1; excessive_weight].into(),
        },
    ] {
        let challenges = raw(malformed);
        assert!(challenges.prepare(plan.descriptor()).is_err());
        assert!(
            binary_direct_a_weights::<E64>(&plan, None, &challenges, &[[E64::zero(); 648]; 3],)
                .is_err()
        );
    }
}

#[test]
fn p64_generic_adjoint_and_quotient_weights_match_dense_reference_at_extension_rho() {
    use crate::root_repacking::RootLaneLayout;
    let mut rng = StdRng::seed_from_u64(0x0006_4864);
    // The padded cases keep their draws; interleaved root lanes (and their
    // explicit quotient terms) follow.
    for (owners, rows, columns, layout) in [
        (1, 1, 2, RootLaneLayout::PaddedStride),
        (2, 1, 2, RootLaneLayout::PaddedStride),
        (1, 2, 1, RootLaneLayout::PaddedStride),
        (1, 1, 2, RootLaneLayout::InterleavedRuns),
        (2, 1, 2, RootLaneLayout::InterleavedRuns),
        (3, 2, 1, RootLaneLayout::InterleavedRuns),
    ] {
        let plan = quotient_plan_in(owners, rows, columns, layout);
        assert_eq!(plan.repacking().layout(), layout);
        let challenges = Challenges::from_sparse(
            (0..owners * columns)
                .map(|_| SparseChallenge {
                    positions: vec![0, 81, 161].into(),
                    coeffs: vec![1, -1, 1].into(),
                })
                .collect(),
            columns,
            owners,
        )
        .unwrap();
        let matrix = (0..3)
            .map(|_| {
                (0..rows)
                    .map(|_| std::array::from_fn(|_| rng.gen_range(-100..=100)))
                    .collect()
            })
            .collect::<Vec<Vec<[i128; 648]>>>();
        let rho = (0..3 * owners)
            .map(|_| std::array::from_fn(|_| extension(&mut rng)))
            .collect::<Vec<_>>();
        for with_a in [false, true] {
            let operand = with_a.then_some(BinaryAOperand::new::<Prime64Offset59>(&matrix));
            let fast = binary_direct_a_weights(&plan, operand, &challenges, &rho).unwrap();
            let reference = crate::binary_source::root_public::reference::direct_a_weights(
                &plan,
                with_a.then_some(matrix.as_slice()),
                &challenges,
                &rho,
            )
            .unwrap();
            let dense = fast.materialize().unwrap();
            assert_eq!(dense, reference.materialize().unwrap());
            // Quotient lanes may start inside an equality block. Both the
            // bulk profile path and its per-address fallback must preserve
            // their coefficients before and after a sumcheck fold.
            for block_bits in [0, 8, 10] {
                let mut profiles = fast.profiles(block_bits).unwrap();
                assert_eq!(profiles.clone().take_dense(), dense);
                if block_bits != 0 {
                    let challenge = extension(&mut rng);
                    let mut folded = dense.clone();
                    akita_algebra::poly::fold_evals_in_place(&mut folded, challenge);
                    profiles.bind(challenge);
                    assert_eq!(profiles.take_dense(), folded);
                }
            }
            if with_a {
                let natural = plan
                    .repacking()
                    .segments()
                    .iter()
                    .map(|shape| {
                        (0..shape.elements
                            * shape.digits
                            * shape.geometry.polynomial_modulus_dimension())
                            .map(|_| rng.gen_range(-4..=3))
                            .collect::<Vec<i8>>()
                    })
                    .collect::<Vec<_>>();
                let integer = plan
                    .repacking()
                    .repack(&natural.iter().map(Vec::as_slice).collect::<Vec<_>>())
                    .unwrap();
                let table = integer
                    .into_iter()
                    .map(|digit| E64::from_i64(i64::from(digit)))
                    .collect::<Vec<_>>();
                let recompose = |segment: usize, element: usize| {
                    let shape = plan.repacking().segments()[segment];
                    std::array::from_fn::<_, 648, _>(|coefficient| {
                        (0..shape.digits)
                            .map(|digit| {
                                i128::from(
                                    natural[segment]
                                        [(element * shape.digits + digit) * 648 + coefficient],
                                ) * 8i128.pow(digit as u32)
                            })
                            .sum::<i128>()
                    })
                };
                let scalars = binary_scalar_challenges(plan.descriptor(), &challenges).unwrap();
                let mut residuals = vec![[0i128; 648]; 3 * owners];
                for owner in 0..owners {
                    for (row_index, matrix_row) in matrix.iter().enumerate() {
                        let residual = &mut residuals[owner * 3 + row_index];
                        for (column, a) in matrix_row.iter().enumerate() {
                            let z = recompose(0, owner * rows + column);
                            let product =
                                signed_trinomial_product::<648, MinusTrinomial>(a, &z).unwrap();
                            for (slot, term) in residual.iter_mut().zip(product) {
                                *slot += term;
                            }
                        }
                        for column in 0..columns {
                            let scalar = scalars[owner * columns + column];
                            let challenge =
                                pack_signed_components(&[scalar, [0; 162], [0; 162], [0; 162]])
                                    .unwrap();
                            let image = recompose(1, (owner * columns + column) * 3 + row_index);
                            let product =
                                signed_trinomial_product::<648, MinusTrinomial>(&challenge, &image)
                                    .unwrap();
                            for (slot, term) in residual.iter_mut().zip(product) {
                                *slot -= term;
                            }
                        }
                    }
                }
                let expected = crate::binary_source::root_public::reference::coefficient_defect(
                    &plan, &residuals, &table, &rho,
                )
                .unwrap();
                let actual = dense
                    .iter()
                    .zip(&table)
                    .fold(E64::zero(), |sum, (&weight, &value)| sum + weight * value);
                assert_eq!(actual, expected);
            }
            let point = (0..plan.repacking().domain_len().trailing_zeros())
                .map(|_| extension(&mut rng))
                .collect::<Vec<_>>();
            assert_eq!(
                fast.evaluate(&point).unwrap(),
                reference.evaluate(&point).unwrap()
            );
            let segment = plan.quotient_segment().unwrap();
            let depth = plan.projection_bounds().quotient().unwrap().digits;
            for (element, row) in rho.iter().enumerate() {
                let mut power = E64::one();
                for digit in 0..depth {
                    for (coefficient, &weight) in row.iter().enumerate() {
                        let address = plan
                            .repacking()
                            .coefficient_address(segment, element, digit, coefficient)
                            .unwrap();
                        assert_eq!(dense[address], -E64::from_u64(14_253_409) * power * weight);
                    }
                    power *= E64::from_u64(8);
                }
            }
            for (address, &weight) in dense.iter().enumerate() {
                if plan.repacking().is_padding_address(address).unwrap() {
                    assert_eq!(weight, E64::zero());
                }
            }
        }
    }
}

fn write_balanced(natural: &mut [i8], digits: usize, coefficient: usize, mut value: i128) {
    for digit in 0..digits {
        let residue = value.rem_euclid(8);
        let next = if residue >= 4 { residue - 8 } else { residue };
        natural[digit * 648 + coefficient] = next as i8;
        value = (value - next) / 8;
    }
    assert_eq!(value, 0);
}

#[test]
fn p64_coefficient_relation_vanishes_exactly_for_planted_quotients() {
    let plan = quotient_plan(1, 1, 2);
    let challenges = Challenges::from_sparse(
        vec![
            SparseChallenge {
                positions: vec![0].into(),
                coeffs: vec![1].into()
            };
            2
        ],
        2,
        1,
    )
    .unwrap();
    let mut matrix = vec![vec![[0i128; 648]]; 3];
    matrix[0][0][0] = i128::from(CANONICAL_IMAGE_WINDOW.1);
    let mut rng = StdRng::seed_from_u64(59);
    let rho = (0..3)
        .map(|_| std::array::from_fn(|_| extension(&mut rng)))
        .collect::<Vec<_>>();
    let weights = binary_direct_a_weights(
        &plan,
        Some(BinaryAOperand::new::<Prime64Offset59>(&matrix)),
        &challenges,
        &rho,
    )
    .unwrap();
    let segment = plan.quotient_segment().unwrap();
    let depth = plan.projection_bounds().quotient().unwrap().digits;
    for quotient in [-4, -1, 1, 3] {
        let mut natural = plan
            .repacking()
            .segments()
            .iter()
            .map(|shape| {
                vec![
                    0i8;
                    shape.elements * shape.digits * shape.geometry.polynomial_modulus_dimension()
                ]
            })
            .collect::<Vec<_>>();
        // A*(2*k) - (-k) = (q-1)*k + k = q*k.
        write_balanced(&mut natural[0], 4, 0, 2 * quotient);
        write_balanced(&mut natural[1], 8, 0, -quotient);
        write_balanced(&mut natural[segment], depth, 0, quotient);
        let table = plan
            .repacking()
            .repack(&natural.iter().map(Vec::as_slice).collect::<Vec<_>>())
            .unwrap()
            .into_iter()
            .map(|digit| E64::from_i64(i64::from(digit)))
            .collect::<Vec<_>>();
        let mut residuals = vec![[0i128; 648]; 3];
        residuals[0][0] = 14_253_409 * quotient;
        assert_eq!(
            crate::binary_source::root_public::reference::coefficient_defect(
                &plan, &residuals, &table, &rho
            )
            .unwrap(),
            E64::zero()
        );
        weights.check_table(&table).unwrap();
        let reference = crate::binary_source::root_public::reference::direct_a_weights(
            &plan,
            Some(&matrix),
            &challenges,
            &rho,
        )
        .unwrap();
        reference.check_table(&table).unwrap();
        for digit in [0, depth - 1] {
            let mut altered = table.clone();
            let address = plan
                .repacking()
                .coefficient_address(segment, 0, digit, 0)
                .unwrap();
            // Move either endpoint inward, keeping the digit accepted.
            altered[address] += if quotient == 3 && digit == 0 {
                -E64::one()
            } else {
                E64::one()
            };
            let defect = crate::binary_source::root_public::reference::coefficient_defect(
                &plan, &residuals, &altered, &rho,
            )
            .unwrap();
            assert_ne!(defect, E64::zero());
            let evaluated = weights
                .materialize()
                .unwrap()
                .iter()
                .zip(&altered)
                .fold(E64::zero(), |sum, (&weight, &value)| sum + weight * value);
            assert_eq!(evaluated, defect);
            assert!(weights.check_table(&altered).is_err());
            assert!(reference.check_table(&altered).is_err());
        }
    }
    assert!(binary_direct_a_weights(&plan, None, &challenges, &rho[..2]).is_err());
}

// Bounded reduced-q28 DirectA weights against the materialized integer path
// and an independent integer residual. These never route the P64 extension
// path above through canonical integer conversion.

use akita_algebra::ring::trinomial::q28::{CENTERED_BOUND, MODULUS as Q28};

const Q28_BOUND: u128 = CENTERED_BOUND as u128;
const REDUCED_RANK: usize = 3;

fn canonical_p128(x: &F) -> Option<u128> {
    jolt_field::CanonicalEncoding::to_u128_checked(x)
}

/// A P128 plan whose response segment has `owners * rows` elements.
fn reduced_plan(owners: usize, rows: usize) -> BinaryRootWitnessPlan {
    let descriptor = BinarySourceDescriptor::new(
        BinaryIndexMap::new(128, 8, 8 * rows, 2).unwrap(),
        (0..owners).map(|owner| [owner as u8 + 1; 32]).collect(),
        BinaryCommitmentProfiles {
            a: [2; 32],
            b: [3; 32],
        },
    )
    .unwrap();
    BinaryRootWitnessPlan::for_profile(
        &descriptor,
        REDUCED_RANK,
        64,
        BinaryFieldProfile::P128,
        true,
        0,
    )
    .unwrap()
}

/// Canonical q28 residues in row/column/coefficient order. The centering
/// boundaries 0, (q-1)/2, (q+1)/2 and q-1 recur at a fixed stride and are
/// planted at the first coefficients of every `seams` column of every row.
fn reduced_q28_rows(rank: usize, width: usize, seams: &[usize], seed: u64) -> Vec<u32> {
    let mut rng = StdRng::seed_from_u64(seed);
    let boundary = [0, Q28 / 2, Q28 / 2 + 1, Q28 - 1];
    let mut values: Vec<u32> = (0..rank * width * 648)
        .map(|index| match index % 17 {
            k @ 0..=3 => boundary[k],
            _ => rng.gen_range(0..Q28),
        })
        .collect();
    for row in 0..rank {
        for (k, &column) in seams.iter().enumerate() {
            for t in 0..4 {
                values[(row * width + column) * 648 + t] = boundary[(k + t + row) % 4];
            }
        }
    }
    values
}

/// Independent centering: a residue above (q-1)/2 represents its negative.
fn centered_q28_rows(values: &[u32], rank: usize, width: usize) -> Vec<Vec<[i128; 648]>> {
    (0..rank)
        .map(|row| {
            (0..width)
                .map(|column| {
                    std::array::from_fn(|t| {
                        let value = i128::from(values[(row * width + column) * 648 + t]);
                        if value > i128::from(Q28 / 2) {
                            value - i128::from(Q28)
                        } else {
                            value
                        }
                    })
                })
                .collect()
        })
        .collect()
}

fn random_rho(count: usize, rng: &mut StdRng) -> Vec<[F; 648]> {
    (0..count)
        .map(|_| std::array::from_fn(|_| F::from_u128(rng.gen())))
        .collect()
}

fn streamed_profile(weights: &DirectAWeights<F>) -> Vec<(usize, usize, F)> {
    let mut out = Vec::new();
    weights
        .profiles(|_, element, t, weight| {
            out.push((element, t, weight));
            Ok(())
        })
        .unwrap();
    out
}

fn as_relation(plan: &BinaryRootWitnessPlan, weights: DirectAWeights<F>) -> NativeRootWeights<F> {
    NativeRootWeights::structured(
        plan.repacking().domain_len(),
        Vec::new(),
        vec![RootWeightFamily::DirectA(weights)],
        F::zero(),
    )
    .unwrap()
}

#[test]
fn reduced_q28_direct_weights_equal_materialized_weights_across_block_seams() {
    let mut rng = StdRng::seed_from_u64(0x0028_5ea3);
    // Column weights do not depend on the radix; it only scales digit lanes.
    for (owners, rows, blocks, radices) in [
        (
            1usize,
            256usize,
            &[1usize, 127, 128, 129, 255, 256, 4096][..],
            &[16u64][..],
        ),
        (2, 4, &[1, 3, 4, 5][..], &[8, 16][..]),
    ] {
        let plan = reduced_plan(owners, rows);
        let seams: Vec<usize> = [0, 126, 127, 128, 129, rows - 1]
            .into_iter()
            .filter(|&column| column < rows)
            .collect();
        let values = reduced_q28_rows(REDUCED_RANK, rows, &seams, 0x0028_0000 ^ rows as u64);
        let matrix = centered_q28_rows(&values, REDUCED_RANK, rows);
        let bound = i128::from(CENTERED_BOUND);
        for (row, centered) in matrix.iter().enumerate() {
            for (k, &column) in seams.iter().enumerate() {
                let expected = [0, bound, -bound, -1];
                for t in 0..4 {
                    assert_eq!(centered[column][t], expected[(k + t + row) % 4]);
                }
            }
        }
        let rho = random_rho(REDUCED_RANK * owners, &mut rng);
        for &radix in radices {
            let materialized = DirectAWeights::new(
                plan.repacking(),
                REDUCED_RANK,
                radix,
                1,
                BinaryAOperand::with_bound::<F>(&matrix, Q28_BOUND),
                &rho,
            )
            .unwrap();
            let reference = streamed_profile(&materialized);
            let production = DirectAWeights::from_reduced_q28(
                plan.repacking(),
                REDUCED_RANK,
                rows,
                radix,
                Q28_BOUND,
                &values,
                canonical_p128,
                &rho,
            )
            .unwrap();
            let mut candidates = vec![(REDUCED_A_BLOCK_COLUMNS, production)];
            for &block in blocks {
                candidates.push((
                    block,
                    DirectAWeights::from_reduced_q28_blocks(
                        plan.repacking(),
                        REDUCED_RANK,
                        rows,
                        radix,
                        Q28_BOUND,
                        &values,
                        canonical_p128,
                        &rho,
                        block,
                    )
                    .unwrap(),
                ));
            }
            let point: Vec<F> = (0..plan.repacking().domain_len().trailing_zeros())
                .map(|_| F::from_u128(rng.gen()))
                .collect();
            let expected = as_relation(&plan, materialized.clone());
            let evaluation = expected.evaluate(&point).unwrap();
            // Dense tables and emitted profiles only for the small plan; the
            // 256-column plan compares columns, streamed profiles and the MLE.
            let small = plan.repacking().domain_len() <= 1 << 20;
            let dense = small.then(|| expected.materialize().unwrap());
            for (block, streamed) in candidates {
                let context = format!("owners {owners} rows {rows} radix {radix} block {block}");
                assert_eq!(streamed.lanes, materialized.lanes, "{context}");
                assert_eq!(streamed.table_len(), materialized.table_len(), "{context}");
                assert!(streamed.columns() == materialized.columns(), "{context}");
                assert!(streamed_profile(&streamed) == reference, "{context}");
                let relation = as_relation(&plan, streamed);
                assert_eq!(relation.claim(), expected.claim(), "{context}");
                assert_eq!(relation.evaluate(&point).unwrap(), evaluation, "{context}");
                if let Some(dense) = &dense {
                    assert!(relation.materialize().unwrap() == *dense, "{context}");
                    // Shared lane profiles (4, 10) and per-address terms (11).
                    for block_bits in [4, 10, 11] {
                        assert!(
                            relation.profiles(block_bits).unwrap().take_dense() == *dense,
                            "{context} profile bits {block_bits}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn reduced_q28_direct_weights_satisfy_the_independent_integer_residual() {
    let (owners, rows) = (2, 4);
    let plan = reduced_plan(owners, rows);
    let values = reduced_q28_rows(REDUCED_RANK, rows, &[0, rows - 1], 0x0028_0e51);
    let matrix = centered_q28_rows(&values, REDUCED_RANK, rows);
    let mut rng = StdRng::seed_from_u64(0x0028_7e57);
    let rho = random_rho(REDUCED_RANK * owners, &mut rng);
    let segments = plan.repacking().segments().to_vec();
    let mut natural: Vec<Vec<i8>> = segments
        .iter()
        .map(|shape| {
            vec![0i8; shape.elements * shape.digits * shape.geometry.polynomial_modulus_dimension()]
        })
        .collect();
    let digits = segments[0].digits;
    for digit in natural[0].iter_mut() {
        *digit = rng.gen_range(-4..=3);
    }
    let response = |element: usize| -> [i128; 648] {
        std::array::from_fn(|t| {
            (0..digits)
                .map(|d| {
                    i128::from(natural[0][(element * digits + d) * 648 + t]) * 8i128.pow(d as u32)
                })
                .sum()
        })
    };
    // sum_owner sum_i <rho_i, sum_j A_ij * z_(owner, j)> over the integers.
    let mut expected = F::zero();
    for owner in 0..owners {
        for (i, row) in matrix.iter().enumerate() {
            let mut residual = [0i128; 648];
            for (j, a) in row.iter().enumerate() {
                let product =
                    signed_trinomial_product::<648, MinusTrinomial>(a, &response(owner * rows + j))
                        .unwrap();
                for (slot, term) in residual.iter_mut().zip(product) {
                    *slot += term;
                }
            }
            for (&weight, value) in rho[owner * REDUCED_RANK + i].iter().zip(residual) {
                expected += weight * F::from_i128(value);
            }
        }
    }
    let table: Vec<F> = plan
        .repacking()
        .repack(&natural.iter().map(Vec::as_slice).collect::<Vec<_>>())
        .unwrap()
        .into_iter()
        .map(|digit| F::from_i64(i64::from(digit)))
        .collect();
    let address = plan
        .repacking()
        .coefficient_address(0, owners * rows - 1, digits - 1, 647)
        .unwrap();
    for block in [1, 3, 4, REDUCED_A_BLOCK_COLUMNS] {
        let weights = DirectAWeights::from_reduced_q28_blocks(
            plan.repacking(),
            REDUCED_RANK,
            rows,
            8,
            Q28_BOUND,
            &values,
            canonical_p128,
            &rho,
            block,
        )
        .unwrap();
        let relation = NativeRootWeights::structured(
            plan.repacking().domain_len(),
            Vec::new(),
            vec![RootWeightFamily::DirectA(weights)],
            expected,
        )
        .unwrap();
        relation.check_table(&table).unwrap();
        let mut changed = table.clone();
        changed[address] += F::one();
        assert!(relation.check_table(&changed).is_err(), "block {block}");
    }
}

#[test]
fn reduced_q28_direct_weights_reject_malformed_inputs() {
    let (owners, rows) = (2, 4);
    let plan = reduced_plan(owners, rows);
    let values = reduced_q28_rows(REDUCED_RANK, rows, &[], 0x0028_bad0);
    let mut rng = StdRng::seed_from_u64(0x0028_bad1);
    let rho = random_rho(REDUCED_RANK * owners, &mut rng);
    let build = |values: &[u32], rank: usize, width: usize, bound: u128, rho: &[[F; 648]]| {
        DirectAWeights::from_reduced_q28_blocks(
            plan.repacking(),
            rank,
            width,
            16,
            bound,
            values,
            canonical_p128,
            rho,
            3,
        )
    };
    build(&values, REDUCED_RANK, rows, Q28_BOUND, &rho).unwrap();
    // Exact extent: one coefficient short or long, one entry missing.
    let mut long = values.clone();
    long.push(0);
    for wrong in [
        &values[..0],
        &values[..values.len() - 1],
        &long[..],
        &values[..values.len() - 648],
    ] {
        assert_eq!(
            build(wrong, REDUCED_RANK, rows, Q28_BOUND, &rho).unwrap_err(),
            AkitaError::InvalidSize {
                expected: values.len(),
                actual: wrong.len()
            }
        );
    }
    // A noncanonical residue anywhere, including the last coefficient.
    for position in [0, values.len() / 2, values.len() - 1] {
        for unreduced in [Q28, u32::MAX] {
            let mut bad = values.clone();
            bad[position] = unreduced;
            assert!(
                build(&bad, REDUCED_RANK, rows, Q28_BOUND, &rho).is_err(),
                "position {position} value {unreduced}"
            );
        }
    }
    // Rank, width, block and functional geometry.
    assert!(build(&values, 0, rows, Q28_BOUND, &rho).is_err());
    assert!(build(&values[..0], REDUCED_RANK, 0, Q28_BOUND, &rho).is_err());
    assert!(build(&values, 2 * REDUCED_RANK, rows / 2, Q28_BOUND, &rho).is_err());
    assert!(build(&values, REDUCED_RANK, rows, Q28_BOUND, &[]).is_err());
    assert!(build(
        &values,
        REDUCED_RANK,
        rows,
        Q28_BOUND,
        &rho[..rho.len() - 1]
    )
    .is_err());
    assert!(build(&values, REDUCED_RANK, rows, Q28_BOUND, &rho[..REDUCED_RANK]).is_err());
    assert!(DirectAWeights::from_reduced_q28_blocks(
        plan.repacking(),
        REDUCED_RANK,
        rows,
        16,
        Q28_BOUND,
        &values,
        canonical_p128,
        &rho,
        0,
    )
    .is_err());
    // Both centered extremes need the full (q-1)/2 bound; the exact adjoint
    // refuses a smaller one rather than weakening its lift.
    for extreme in [Q28 / 2, Q28 / 2 + 1] {
        let mut values = vec![0u32; values.len()];
        values[rows * 648 + 5] = extreme;
        build(&values, REDUCED_RANK, rows, Q28_BOUND, &rho).unwrap();
        assert!(build(&values, REDUCED_RANK, rows, Q28_BOUND - 1, &rho).is_err());
    }
    // Field values without a 128-bit canonical integer are refused.
    assert!(DirectAWeights::from_reduced_q28_blocks(
        plan.repacking(),
        REDUCED_RANK,
        rows,
        16,
        Q28_BOUND,
        &values,
        |_| None,
        &rho,
        3,
    )
    .is_err());
    let extension_rho: Vec<[E64; 648]> = (0..REDUCED_RANK * owners)
        .map(|_| std::array::from_fn(|_| extension(&mut rng)))
        .collect();
    assert!(DirectAWeights::<E64>::from_reduced_q28_blocks(
        plan.repacking(),
        REDUCED_RANK,
        rows,
        16,
        Q28_BOUND,
        &values,
        |_| None,
        &extension_rho,
        3,
    )
    .is_err());
}

#[test]
#[ignore = "actual selected geometry with matched materialization and block-size observations; run explicitly under the host lock"]
fn actual_selected_direct_a_block_size_observations() {
    use crate::binary_source::{SelectedRootLayout, SelectedSetupMaterial};
    use akita_params::selected_magnetar::{
        SelectedSetupContext, NORMATIVE_DESCRIPTOR_BYTES, SELECTED_SETUP_SUITE,
    };
    use std::{hint::black_box, mem::size_of, time::Instant};
    let material = SelectedSetupMaterial::new(
        SelectedSetupContext::new(SELECTED_SETUP_SUITE, NORMATIVE_DESCRIPTOR_BYTES, [0; 32])
            .unwrap()
            .register()
            .unwrap(),
    );
    let layout = SelectedRootLayout::new(material).unwrap();
    let (rank, width, degree) = (6, 4096, 648);
    let values = reduced_q28_rows(
        rank,
        width,
        &[0, 127, 128, 511, 512, 1023, 1024, 4095],
        0x7690_b10c,
    );
    let mut rng = StdRng::seed_from_u64(0x7690_f00d);
    let rho = random_rho(rank, &mut rng);
    let mut oracle = Vec::new();
    // Every observation uses the same residues, functionals, exact integer
    // adjoint, worker pool and output. Alternate candidate order; no timing
    // assertion. Legacy observations include its fresh centered allocation.
    for sample in 0..3 {
        let started = Instant::now();
        let matrix = centered_q28_rows(black_box(&values), rank, width);
        let legacy = black_box(
            DirectAWeights::new(
                layout.repacking(),
                rank,
                16,
                1,
                BinaryAOperand::with_bound::<F>(&matrix, Q28_BOUND),
                black_box(&rho),
            )
            .unwrap(),
        );
        let elapsed = started.elapsed().as_nanos();
        if sample == 0 {
            oracle = legacy.columns().to_vec();
        }
        assert!(legacy.columns() == oracle.as_slice());
        println!("selected-direct-a-block sample:{sample}; block:materialized; elapsed-ns:{elapsed}; centered-bytes:{}; block-output-bytes:0; retained-weight-bytes:{}", rank * width * degree * size_of::<i128>(), width * degree * size_of::<F>());
        drop((legacy, matrix));
        let blocks = if sample % 2 == 0 {
            [128, 256, 512, 1024]
        } else {
            [1024, 512, 256, 128]
        };
        for block in blocks {
            let started = Instant::now();
            let streamed = black_box(
                DirectAWeights::from_reduced_q28_blocks(
                    layout.repacking(),
                    rank,
                    width,
                    16,
                    Q28_BOUND,
                    black_box(&values),
                    canonical_p128,
                    black_box(&rho),
                    block,
                )
                .unwrap(),
            );
            let elapsed = started.elapsed().as_nanos();
            assert!(
                streamed.columns() == oracle.as_slice(),
                "sample {sample} block {block}"
            );
            println!("selected-direct-a-block sample:{sample}; block:{block}; elapsed-ns:{elapsed}; centered-bytes:{}; block-output-bytes:{}; retained-weight-bytes:{}", rank * block * degree * size_of::<i128>(), block * degree * size_of::<F>(), width * degree * size_of::<F>());
        }
    }
}

/// The degree-one adjoint runs the kernel on the field itself; it must give
/// the columns of the per-coordinate recombination, for integer and prepared
/// rows, at more than one owner's worth of columns.
#[test]
fn base_field_adjoint_equals_the_coordinate_recombination() {
    let matrix: Vec<Vec<[i128; 648]>> = (0..3)
        .map(|i| {
            (0..5)
                .map(|j| std::array::from_fn(|t| ((t * 7 + i * 13 + j * 31) % 201) as i128 - 100))
                .collect()
        })
        .collect();
    let rho: Vec<[F; 648]> = (0..3)
        .map(|i| {
            std::array::from_fn(|t| {
                F::from_u64((t as u64 * 17 + i * 29 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15))
            })
        })
        .collect();
    let bound = canonical_a_bound();
    let prepared = PreparedBinaryA::new(std::sync::Arc::new(matrix.clone())).unwrap();
    for rows in [None, Some(&prepared.rows)] {
        let direct = base_field_adjoint::<F, F>(&rho, &matrix, bound, rows).unwrap();
        let recombined = recombined_coordinate_adjoint::<F, F>(&rho, &matrix, bound, rows).unwrap();
        assert_eq!(direct.len(), 5);
        assert_eq!(direct, recombined);
        assert_eq!(
            coordinate_adjoint::<F, F>(&rho, &matrix, bound, rows).unwrap(),
            direct
        );
    }
}
