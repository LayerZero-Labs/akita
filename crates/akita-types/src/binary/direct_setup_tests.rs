//! Differential test of the root's direct setup value.
//!
//! The reference has no typed layout in it. It writes, on a table over the
//! whole witness domain, the weight that the A rows put on the response
//! digits and the B and D commitment rows put on their compact digits, each
//! from its definition: the remainder of a monomial by long division, the
//! residue kernel as a sum over reduced monomials, compact digits cut into
//! setup columns of 64. It then sums that table against an equality table of
//! the point built here.
//!
//! What the value and the reference still share, and so what this test cannot
//! detect: the derivation of the setup entries from the seed
//! (`binary_root_matrix`, `setup_entry`), the witness plan and its address
//! map (`BinaryRootWitnessPlan::for_profile`, `coefficient_address`), and the
//! field arithmetic.

use super::{binary_root_direct_setup_value, A_DEGREE};
use crate::binary::authentication::setup_entry;
use crate::binary::test_random::element;
use crate::binary::{
    binary_manifest_fixture, binary_root_matrix, BinaryAProduct, BinaryCommittedGroupManifest,
    BinaryIndexMap, BinaryRootWitnessPlan, BinaryTypedPrefix, BINARY_DIGIT_COMMITMENT_DEGREE,
};
use akita_algebra::eq_poly::EqPolynomial;
use akita_error::AkitaError;
use akita_params::binary_setup::{BinaryFieldProfile, SetupStreamLabel};
use jolt_field::{
    Ext2, ExtField, Field, MulBaseUnreduced, Prime128Offset275, Prime64Offset59, Zero,
};
use rand::{rngs::StdRng, SeedableRng};

const SEED: [u8; 32] = [41; 32];
const SLOTS: usize = BINARY_DIGIT_COMMITMENT_DEGREE;

/// One small word root: its logical length in words, its padded carriers,
/// columns, owners and prime planes, and how many times its witness domain is
/// doubled beyond the natural one. A word is one carrier wide, so a logical
/// length below the carriers leaves committed padding.
#[derive(Clone, Copy, Debug)]
struct Shape {
    logical_words: usize,
    carriers: usize,
    columns: usize,
    owners: usize,
    planes: usize,
    domain_doublings: usize,
}

/// The manifest and the witness plan of one shape.
struct Root {
    manifest: BinaryCommittedGroupManifest,
    plan: BinaryRootWitnessPlan,
    planes: usize,
}

impl Root {
    fn new(field: BinaryFieldProfile, shape: Shape) -> Self {
        let index =
            BinaryIndexMap::new(128, shape.logical_words, shape.carriers, shape.columns).unwrap();
        let manifest = binary_manifest_fixture(field, index, shape.owners);
        let plan = BinaryRootWitnessPlan::for_profile(
            manifest.descriptor(),
            manifest.a_rank(),
            64,
            field,
            shape.planes,
        )
        .unwrap();
        let domain_len = plan.repacking().domain_len() << shape.domain_doublings;
        Self {
            manifest,
            plan: plan.with_domain_len(domain_len).unwrap(),
            planes: shape.planes,
        }
    }

    fn point_bits(&self) -> usize {
        self.plan.repacking().domain_len().trailing_zeros() as usize
    }

    /// The B and D setup labels.
    fn labels(&self) -> [SetupStreamLabel; 2] {
        [
            self.manifest.b_label(),
            self.manifest.d_label(self.planes).unwrap(),
        ]
    }

    /// Elements, digits and natural coefficients of a segment.
    fn extent(&self, segment: usize) -> (usize, usize, usize) {
        let shape = self.plan.repacking().segments()[segment];
        let coefficients =
            shape.geometry.polynomial_modulus_dimension() * shape.geometry.coordinate_plane_count();
        (shape.elements, shape.digits, coefficients)
    }

    /// Witness address of one digit of one natural coefficient.
    fn address(&self, segment: usize, element: usize, digit: usize, coefficient: usize) -> usize {
        self.plan
            .repacking()
            .coefficient_address(segment, element, digit, coefficient)
            .unwrap()
    }

    /// Named witness addresses, and whether a setup row has a weight there.
    fn addresses(&self) -> Vec<(&'static str, usize, bool)> {
        let last = |segment: usize| {
            let (elements, digits, coefficients) = self.extent(segment);
            self.address(segment, elements - 1, digits - 1, coefficients - 1)
        };
        let mut addresses = vec![
            ("first response digit", self.address(0, 0, 0, 0), true),
            ("last response digit", last(0), true),
            ("first image digit", self.address(1, 0, 0, 0), true),
            ("last image digit", last(1), true),
            ("first U digit", self.address(2, 0, 0, 0), true),
            ("last U digit", last(2), true),
            ("parity carry digit", self.address(3, 0, 0, 0), false),
            (
                "response coefficient padding",
                self.address(0, 0, 0, 0) + A_DEGREE,
                false,
            ),
            ("last cell", self.plan.repacking().domain_len() - 1, false),
        ];
        if self.planes > 0 {
            addresses.push(("first prime digit", self.address(5, 0, 0, 0), true));
            addresses.push(("last prime digit", last(5), true));
        }
        if let Some(segment) = self.plan.quotient_segment() {
            addresses.push(("quotient digit", self.address(segment, 0, 0, 0), false));
        }
        addresses
    }
}

/// The coefficient rows, the ring-switch challenge and the B and D row batches.
#[derive(Clone)]
struct Inputs<E> {
    rho: Vec<[E; A_DEGREE]>,
    alpha: E,
    batches: [Vec<E>; 2],
}

fn random_point<F: Field, E: ExtField<F>>(bits: usize, rng: &mut StdRng) -> Vec<E> {
    (0..bits).map(|_| element::<F, E>(rng)).collect()
}

impl<E: Field> Inputs<E> {
    fn sample<F: Field>(root: &Root, rng: &mut StdRng) -> Self
    where
        E: ExtField<F>,
    {
        let owners = root.manifest.descriptor().polynomials().len();
        let rho = (0..owners * root.manifest.a_rank())
            .map(|_| std::array::from_fn(|_| element::<F, E>(rng)))
            .collect::<Vec<[E; A_DEGREE]>>();
        let alpha = element::<F, E>(rng);
        let batches = root.labels().map(|label| {
            (0..label.rank)
                .map(|_| element::<F, E>(rng))
                .collect::<Vec<E>>()
        });
        Self {
            rho,
            alpha,
            batches,
        }
    }
}

fn direct<F: Field, E: MulBaseUnreduced<F>>(
    root: &Root,
    seed: &[u8; 32],
    inputs: &Inputs<E>,
    point: &[E],
) -> Result<E, AkitaError> {
    binary_root_direct_setup_value::<F, E>(
        seed,
        &root.manifest,
        &root.plan,
        &inputs.rho,
        point,
        inputs.alpha,
        [&inputs.batches[0][..], &inputs.batches[1][..]],
    )
}

/// The remainder of `Y^l` modulo `Y^648 - Y^324 + 1` for every `l` below
/// `2 * 648 - 1`, by long division of the monomial.
fn monomial_remainders() -> Vec<Vec<i32>> {
    (0..2 * A_DEGREE - 1)
        .map(|power| {
            let mut remainder = vec![0i32; 2 * A_DEGREE - 1];
            remainder[power] = 1;
            for high in (A_DEGREE..=power).rev() {
                let coefficient = remainder[high];
                remainder[high] = 0;
                remainder[high - A_DEGREE] -= coefficient;
                remainder[high - A_DEGREE / 2] += coefficient;
            }
            remainder.truncate(A_DEGREE);
            remainder
        })
        .collect()
}

/// Add the weight of the A rows: digit `d` of coefficient `t` of source row
/// `j` of owner `u` has weight
/// `8^d * sum_i sum_s A[i][j][s] * <rho[u][i], Y^(s + t) mod (Y^648 - Y^324 + 1)>`.
fn add_a_weights<E: Field>(root: &Root, seed: &[u8; 32], rho: &[[E; A_DEGREE]], table: &mut [E]) {
    let matrix = binary_root_matrix(seed, &root.manifest).unwrap();
    let remainders = monomial_remainders();
    let source_rows = matrix[0].len();
    for (owner, rows) in rho.chunks_exact(matrix.len()).enumerate() {
        // functionals[i][l] = <rho[u][i], Y^l mod (Y^648 - Y^324 + 1)>.
        let functionals = rows
            .iter()
            .map(|row| {
                remainders
                    .iter()
                    .map(|remainder| {
                        remainder
                            .iter()
                            .zip(row)
                            .fold(E::zero(), |sum, (&coefficient, &weight)| {
                                if coefficient == 0 {
                                    sum
                                } else {
                                    sum + weight * E::from_i128(i128::from(coefficient))
                                }
                            })
                    })
                    .collect::<Vec<E>>()
            })
            .collect::<Vec<_>>();
        for source_row in 0..source_rows {
            let mut weights = [E::zero(); A_DEGREE];
            for (entries, functional) in matrix.iter().zip(&functionals) {
                let entry = entries[source_row].map(E::from_i128);
                for (t, weight) in weights.iter_mut().enumerate() {
                    *weight += entry
                        .iter()
                        .zip(&functional[t..])
                        .fold(E::zero(), |sum, (&a, &g)| sum + a * g);
                }
            }
            let element = owner * source_rows + source_row;
            for (t, &weight) in weights.iter().enumerate() {
                let mut power = E::one();
                for digit in 0..4 {
                    table[root.address(0, element, digit, t)] += power * weight;
                    power *= E::from_u64(8);
                }
            }
        }
    }
}

/// `K(w)[s] = sum_t w[t] * (X^(s + t) mod X^64 + 1)(alpha)`, term by term.
fn residue_kernel<E: Field>(weights: &[E; SLOTS], alpha: E) -> [E; SLOTS] {
    let powers = std::iter::successors(Some(E::one()), |&power| Some(power * alpha))
        .take(SLOTS)
        .collect::<Vec<_>>();
    std::array::from_fn(|s| {
        weights
            .iter()
            .enumerate()
            .fold(E::zero(), |sum, (t, &weight)| {
                let term = weight * powers[(s + t) % SLOTS];
                if s + t < SLOTS {
                    sum + term
                } else {
                    sum - term
                }
            })
    })
}

/// Add the weight of one role's commitment rows. The role's compact digits
/// run through the natural coefficients of every digit of every element of
/// `segments`; compact digit `i` has weight
/// `sum_r batches[r] * K(M[r][i / 64])[i % 64]` for the setup entries `M` of
/// `label`. `K` is linear, so the rows are combined before it.
fn add_digit_weights<F: Field, E: ExtField<F>>(
    root: &Root,
    seed: &[u8; 32],
    segments: &[usize],
    label: SetupStreamLabel,
    alpha: E,
    batches: &[E],
    table: &mut [E],
) {
    let mut addresses = Vec::new();
    for &segment in segments {
        let (elements, digits, coefficients) = root.extent(segment);
        for element in 0..elements {
            for digit in 0..digits {
                for coefficient in 0..coefficients {
                    addresses.push(root.address(segment, element, digit, coefficient));
                }
            }
        }
    }
    for (column, addresses) in addresses.chunks(SLOTS).enumerate() {
        let mut combined = [E::zero(); SLOTS];
        for (row, &batch) in batches.iter().enumerate() {
            let entry = setup_entry::<F>(seed, label, u32::try_from(row).unwrap(), column).unwrap();
            for (sum, &value) in combined.iter_mut().zip(entry.coefficients()) {
                *sum += batch.mul_base(value);
            }
        }
        for (&address, weight) in addresses.iter().zip(residue_kernel(&combined, alpha)) {
            table[address] += weight;
        }
    }
}

/// The weight of the A, B and D rows on every cell of the witness domain. B
/// reads the image segment, D the U segment and then the prime segment.
fn reference_weights<F: Field, E: ExtField<F>>(
    root: &Root,
    seed: &[u8; 32],
    labels: [SetupStreamLabel; 2],
    inputs: &Inputs<E>,
) -> Vec<E> {
    let mut table = vec![E::zero(); root.plan.repacking().domain_len()];
    add_a_weights(root, seed, &inputs.rho, &mut table);
    let opening = if root.planes > 0 { vec![2, 5] } else { vec![2] };
    for (role, segments) in [vec![1], opening].iter().enumerate() {
        add_digit_weights::<F, E>(
            root,
            seed,
            segments,
            labels[role],
            inputs.alpha,
            &inputs.batches[role],
            &mut table,
        );
    }
    table
}

/// `eq(point, x)` for every `x`, with coordinate `k` of the point on bit `k`.
fn equality_table<E: Field>(point: &[E]) -> Vec<E> {
    let mut table = vec![E::one()];
    for &coordinate in point {
        let high = table
            .iter()
            .map(|&value| value * coordinate)
            .collect::<Vec<_>>();
        for value in &mut table {
            *value *= E::one() - coordinate;
        }
        table.extend(high);
    }
    table
}

/// The multilinear extension of `weights` at `point`, as a sum over the domain.
fn dense_sum<E: Field>(weights: &[E], point: &[E]) -> E {
    let equality = equality_table(point);
    assert_eq!(equality.len(), weights.len());
    equality
        .iter()
        .zip(weights)
        .fold(E::zero(), |sum, (&equality, &weight)| {
            sum + equality * weight
        })
}

fn boolean_point<E: Field>(address: usize, bits: usize) -> Vec<E> {
    (0..bits)
        .map(|bit| {
            if (address >> bit) & 1 == 1 {
                E::one()
            } else {
                E::zero()
            }
        })
        .collect()
}

/// Every change below must move the value away from the reference of the
/// unchanged inputs, or be refused. `other_planes` is another admitted number
/// of prime planes for the shape.
fn check_controls<F: Field, E: MulBaseUnreduced<F>>(
    field: BinaryFieldProfile,
    shape: Shape,
    other_planes: usize,
) {
    let mut rng = StdRng::seed_from_u64(41);
    let root = Root::new(field, shape);
    let inputs = Inputs::<E>::sample::<F>(&root, &mut rng);
    let point = random_point::<F, E>(root.point_bits(), &mut rng);
    let reference = dense_sum(
        &reference_weights::<F, E>(&root, &SEED, root.labels(), &inputs),
        &point,
    );
    assert_ne!(reference, E::zero());
    // The controls below compare with this reference, so the unchanged
    // inputs must give it.
    assert_eq!(
        direct::<F, E>(&root, &SEED, &inputs, &point).unwrap(),
        reference,
        "unchanged inputs"
    );

    // One seed bit.
    let mut seed = SEED;
    seed[31] ^= 0x80;
    assert_ne!(
        direct::<F, E>(&root, &seed, &inputs, &point).unwrap(),
        reference,
        "seed bit"
    );

    // One batch coefficient, for every row of B and of D.
    for role in 0..2 {
        for row in 0..inputs.batches[role].len() {
            let mut changed = inputs.clone();
            changed.batches[role][row] += E::one();
            assert_ne!(
                direct::<F, E>(&root, &SEED, &changed, &point).unwrap(),
                reference,
                "batch coefficient {row} of role {role}"
            );
        }
    }

    // The ring-switch challenge, one coefficient of rho, one point coordinate.
    let mut changed = inputs.clone();
    changed.alpha += E::one();
    assert_ne!(
        direct::<F, E>(&root, &SEED, &changed, &point).unwrap(),
        reference,
        "alpha"
    );
    let mut changed = inputs.clone();
    changed.rho[0][A_DEGREE - 1] += E::one();
    assert_ne!(
        direct::<F, E>(&root, &SEED, &changed, &point).unwrap(),
        reference,
        "rho"
    );
    for bit in 0..point.len() {
        let mut changed = point.clone();
        changed[bit] += E::one();
        assert_ne!(
            direct::<F, E>(&root, &SEED, &inputs, &changed).unwrap(),
            reference,
            "point coordinate {bit}"
        );
    }

    // A rank changed by one is refused: the B and D ranks through the row
    // batches, the A rank through the plan.
    for role in 0..2 {
        let mut longer = inputs.clone();
        longer.batches[role].push(E::one());
        assert!(
            direct::<F, E>(&root, &SEED, &longer, &point).is_err(),
            "one more row in role {role}"
        );
        let mut shorter = inputs.clone();
        shorter.batches[role].pop();
        assert!(
            direct::<F, E>(&root, &SEED, &shorter, &point).is_err(),
            "one row fewer in role {role}"
        );
    }
    let lower_rank = BinaryRootWitnessPlan::for_profile(
        root.manifest.descriptor(),
        root.manifest.a_rank() - 1,
        64,
        field,
        shape.planes,
    )
    .and_then(|plan| {
        binary_root_direct_setup_value::<F, E>(
            &SEED,
            &root.manifest,
            &plan,
            &inputs.rho,
            &point,
            inputs.alpha,
            [&inputs.batches[0][..], &inputs.batches[1][..]],
        )
    });
    assert!(lower_rank.is_err(), "A rank");

    // The rank is part of a setup label: a reference that reads the entries
    // of a B or D label of another rank has another value.
    let value = direct::<F, E>(&root, &SEED, &inputs, &point).unwrap();
    for role in 0..2 {
        let mut labels = root.labels();
        labels[role].rank += 1;
        let changed = reference_weights::<F, E>(&root, &SEED, labels, &inputs);
        assert_ne!(
            dense_sum(&changed, &point),
            value,
            "reference with another rank in role {role}"
        );
    }

    // Another number of prime planes: another D width, and so another D
    // label, row count and witness domain.
    let other = Root::new(
        field,
        Shape {
            planes: other_planes,
            ..shape
        },
    );
    let mut moved = inputs.clone();
    moved.batches[1].truncate(other.labels()[1].rank as usize);
    while moved.batches[1].len() < other.labels()[1].rank as usize {
        moved.batches[1].push(element::<F, E>(&mut rng));
    }
    let mut moved_point = point.clone();
    moved_point.truncate(other.point_bits());
    while moved_point.len() < other.point_bits() {
        moved_point.push(element::<F, E>(&mut rng));
    }
    assert_ne!(
        direct::<F, E>(&other, &SEED, &moved, &moved_point).unwrap(),
        reference,
        "prime planes"
    );
}

/// The value equals the reference at random and at Boolean points, for random
/// inputs and for the ring-switch challenges 0, 1 and -1; with the last, rho
/// is zero and so is the first batch coefficient of each role that has more
/// than one row.
fn check_equalities<F: Field, E: MulBaseUnreduced<F>>(field: BinaryFieldProfile, shapes: &[Shape]) {
    let mut rng = StdRng::seed_from_u64(648);
    for &shape in shapes {
        let root = Root::new(field, shape);
        let bits = root.point_bits();
        for case in 0..4 {
            let mut inputs = Inputs::<E>::sample::<F>(&root, &mut rng);
            match case {
                1 => inputs.alpha = E::zero(),
                2 => inputs.alpha = E::one(),
                3 => {
                    inputs.alpha = -E::one();
                    inputs.rho = vec![[E::zero(); A_DEGREE]; inputs.rho.len()];
                    for batches in &mut inputs.batches {
                        if batches.len() > 1 {
                            batches[0] = E::zero();
                        }
                    }
                }
                _ => {}
            }
            let reference = reference_weights::<F, E>(&root, &SEED, root.labels(), &inputs);
            let random_points = if case == 0 { 8 } else { 2 };
            for index in 0..random_points {
                let point = random_point::<F, E>(bits, &mut rng);
                let expected = dense_sum(&reference, &point);
                assert_ne!(expected, E::zero(), "{shape:?} case {case}");
                assert_eq!(
                    direct::<F, E>(&root, &SEED, &inputs, &point).unwrap(),
                    expected,
                    "{shape:?} case {case} random point {index}"
                );
            }
            // At a Boolean point the sum over the domain is one table cell.
            for (name, address, weighted) in root.addresses() {
                let expected = reference[address];
                if case == 0 {
                    assert_eq!(expected != E::zero(), weighted, "{shape:?} {name}");
                }
                assert_eq!(
                    direct::<F, E>(&root, &SEED, &inputs, &boolean_point(address, bits)).unwrap(),
                    expected,
                    "{shape:?} case {case} {name}"
                );
            }
        }
    }
}

type Base64 = Prime64Offset59;
type Base128 = Prime128Offset275;

/// P64 roots with 0, 2 and 4 prime planes (no, one and two prime claims; the
/// number of planes is even on this profile), with one, two and four source
/// rows, one with a doubled witness domain, and one whose logical length of
/// 11 words is below its 16 padded carriers and is not a power of two.
const P64_SHAPES: [Shape; 5] = [
    Shape {
        logical_words: 8,
        carriers: 8,
        columns: 2,
        owners: 1,
        planes: 0,
        domain_doublings: 0,
    },
    Shape {
        logical_words: 8,
        carriers: 8,
        columns: 2,
        owners: 1,
        planes: 2,
        domain_doublings: 0,
    },
    Shape {
        logical_words: 64,
        carriers: 64,
        columns: 4,
        owners: 2,
        planes: 4,
        domain_doublings: 0,
    },
    Shape {
        logical_words: 16,
        carriers: 16,
        columns: 2,
        owners: 1,
        planes: 2,
        domain_doublings: 1,
    },
    Shape {
        logical_words: 11,
        carriers: 16,
        columns: 2,
        owners: 1,
        planes: 2,
        domain_doublings: 0,
    },
];

/// P128 roots with 0, 1 and 2 prime planes.
const P128_SHAPES: [Shape; 3] = [
    Shape {
        logical_words: 8,
        carriers: 8,
        columns: 2,
        owners: 1,
        planes: 0,
        domain_doublings: 0,
    },
    Shape {
        logical_words: 8,
        carriers: 8,
        columns: 2,
        owners: 1,
        planes: 1,
        domain_doublings: 0,
    },
    Shape {
        logical_words: 16,
        carriers: 16,
        columns: 2,
        owners: 2,
        planes: 2,
        domain_doublings: 1,
    },
];

#[test]
fn p64_direct_setup_value_controls_move_the_value_or_are_refused() {
    let field = BinaryFieldProfile::P64;
    check_controls::<Base64, Ext2<Base64>>(field, P64_SHAPES[1], 0);
    check_controls::<Base64, Ext2<Base64>>(field, P64_SHAPES[0], 2);
    // An odd number of planes is not a P64 root.
    let root = Root::new(field, P64_SHAPES[1]);
    let odd = BinaryRootWitnessPlan::for_profile(
        root.manifest.descriptor(),
        root.manifest.a_rank(),
        64,
        field,
        1,
    );
    assert!(odd.is_err());
}

#[test]
fn p128_direct_setup_value_controls_move_the_value_or_are_refused() {
    let field = BinaryFieldProfile::P128;
    check_controls::<Base128, Base128>(field, P128_SHAPES[1], 0);
    check_controls::<Base128, Base128>(field, P128_SHAPES[0], 1);
}

/// The smallest P64 shape, on every run.
#[test]
fn p64_direct_setup_value_equals_the_dense_reference() {
    check_equalities::<Base64, Ext2<Base64>>(BinaryFieldProfile::P64, &P64_SHAPES[..1]);
}

/// The other P64 shapes. The dense reference is slow in a debug build.
#[test]
#[ignore = "production-sized; run explicitly with --release"]
fn p64_direct_setup_value_equals_the_dense_reference_on_larger_shapes() {
    check_equalities::<Base64, Ext2<Base64>>(BinaryFieldProfile::P64, &P64_SHAPES[1..]);
}

/// The smallest P128 shape, on every run.
#[test]
fn p128_direct_setup_value_equals_the_dense_reference() {
    check_equalities::<Base128, Base128>(BinaryFieldProfile::P128, &P128_SHAPES[..1]);
}

/// The other P128 shapes. The dense reference is slow in a debug build.
#[test]
#[ignore = "production-sized; run explicitly with --release"]
fn p128_direct_setup_value_equals_the_dense_reference_on_larger_shapes() {
    check_equalities::<Base128, Base128>(BinaryFieldProfile::P128, &P128_SHAPES[1..]);
}

/// The setup rows put their weight on witness cells by the padded layout
/// alone. A root of 11 logical words in 16 carriers and the root of 16
/// logical words in the same carriers have different index maps and the same
/// direct setup value for the same seed, challenges and point.
#[test]
fn p64_direct_setup_value_does_not_read_the_logical_length() {
    type E = Ext2<Base64>;
    let field = BinaryFieldProfile::P64;
    let shape = P64_SHAPES[4];
    let short = Root::new(field, shape);
    let full = Root::new(
        field,
        Shape {
            logical_words: shape.carriers,
            ..shape
        },
    );
    let logical_len = |root: &Root| root.manifest.descriptor().index_map().logical_len();
    assert_eq!((logical_len(&short), logical_len(&full)), (11, 16));
    assert_eq!(short.point_bits(), full.point_bits());

    let mut rng = StdRng::seed_from_u64(11);
    let inputs = Inputs::<E>::sample::<Base64>(&short, &mut rng);
    let point = random_point::<Base64, E>(short.point_bits(), &mut rng);
    let value = direct::<Base64, E>(&short, &SEED, &inputs, &point).unwrap();
    assert_ne!(value, E::zero());
    assert_eq!(
        value,
        direct::<Base64, E>(&full, &SEED, &inputs, &point).unwrap()
    );
}

/// The direct value sums the table of `prover_weight_blocks` against the
/// setup table, and the verifier of a typed transition evaluates the same
/// weight by formula. On every P64 shape the two agree: at a random point of
/// the prefix domain, the multilinear extension of the block weights equals
/// `BinaryAProduct::evaluate` plus `BinaryTypedPrefix::digit_weight`.
#[test]
fn p64_block_weights_extend_to_the_typed_verifier_formula() {
    type E = Ext2<Base64>;
    let mut rng = StdRng::seed_from_u64(166);
    for shape in P64_SHAPES {
        let root = Root::new(BinaryFieldProfile::P64, shape);
        let inputs = Inputs::<E>::sample::<Base64>(&root, &mut rng);
        let root_point = random_point::<Base64, E>(root.point_bits(), &mut rng);
        let batches = [&inputs.batches[0][..], &inputs.batches[1][..]];
        let typed = BinaryTypedPrefix::from_plan(&root.manifest, &root.plan).unwrap();
        let prefix_len = typed.domain_len;
        let product =
            BinaryAProduct::new(&root.plan, &inputs.rho, &root_point, prefix_len).unwrap();
        let weights = typed
            .prover_weight_blocks(&product, &root_point, inputs.alpha, batches, prefix_len)
            .unwrap();
        let mut dense = vec![E::zero(); prefix_len];
        for (live, &block) in weights.blocks().iter().enumerate() {
            for (scale, row) in weights.block_terms(live).unwrap() {
                for (slot, &value) in row.iter().enumerate() {
                    dense[SLOTS * block + slot] += scale * value;
                }
            }
        }
        let point = random_point::<Base64, E>(prefix_len.trailing_zeros() as usize, &mut rng);
        let extension = dense
            .iter()
            .zip(EqPolynomial::evals(&point).unwrap())
            .fold(E::zero(), |sum, (&weight, equality)| {
                sum + weight * equality
            });
        let formula = product.evaluate(&point).unwrap()
            + typed
                .digit_weight(&point, &root_point, inputs.alpha, batches)
                .unwrap();
        assert_ne!(formula, E::zero(), "{shape:?}");
        assert_eq!(extension, formula, "{shape:?}");
    }
}
