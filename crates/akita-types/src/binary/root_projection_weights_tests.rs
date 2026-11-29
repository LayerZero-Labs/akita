use super::*;
use crate::binary::{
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
    let plan = BinaryRootWitnessPlan::for_profile(&descriptor, 3, 256, BinaryFieldProfile::P128, 0)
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
    use crate::binary::RootLaneLayout;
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
    BinaryRootWitnessPlan::for_profile(&descriptor, 3, 256, BinaryFieldProfile::P64, 0).unwrap()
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
            let reference = crate::binary::root_public::reference::direct_a_weights(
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
                let expected = crate::binary::root_public::reference::coefficient_defect(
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
            crate::binary::root_public::reference::coefficient_defect(
                &plan, &residuals, &table, &rho
            )
            .unwrap(),
            E64::zero()
        );
        weights.check_table(&table).unwrap();
        let reference = crate::binary::root_public::reference::direct_a_weights(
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
            let defect = crate::binary::root_public::reference::coefficient_defect(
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
