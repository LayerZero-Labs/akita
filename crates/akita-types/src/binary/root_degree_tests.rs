//! Degree in the ring-switch challenge of every row of a pure P64 binary root.
//!
//! The root's grinding plan prices that challenge for
//! `PURE_P64_ROOT_MAX_NATIVE_DEGREE`. A new row kind, or a row that starts to
//! evaluate a residual of a larger ring at the challenge, must fail here.
//!
//! The plan prices every root whose claims hold one P64 binary group, so the
//! rows are tested on three shapes of such a root: one owner with a prime
//! claim, one owner without a prime claim, and two owners with a prime claim
//! each. The shape with one owner and a prime claim has every row kind and
//! runs on every run; the other two are slow in a debug build and are marked
//! production-sized.

use crate::binary::a_product::DEGREE as A_DEGREE;
use crate::binary::test_random::element;
use crate::binary::{
    binary_word_manifest_fixture, BinaryAOperand, BinaryRootPublic, BinaryTerminalClaim,
    PrimeClaimValue, PrimeGroupClaim, PrimePlaneClaim, PrimePlaneManifest, CANONICAL_IMAGE_WINDOW,
    PURE_P64_ROOT_MAX_NATIVE_DEGREE,
};
use crate::AkitaSetupDescriptor;
use akita_challenges::{Challenges, FoldChallengeDistribution, SparseChallenge};
use akita_params::binary_setup::BinaryFieldProfile;
use jolt_field::{CanonicalEncoding, Ext2, ExtField, Field, Prime64Offset59};
use rand::{rngs::StdRng, Rng, SeedableRng};

/// One small pure P64 root with a word claim on its last owner and a prime
/// claim on each of its first `prime_claims` owners, its public inputs, the
/// prover's A operand and a fixed table on its domain.
struct PureRoot<E> {
    public: BinaryRootPublic,
    challenges: Challenges,
    commitment: Vec<E>,
    d_payload: Vec<E>,
    matrix: Vec<Vec<[i128; A_DEGREE]>>,
    table: Vec<E>,
}

impl<E: Field> PureRoot<E> {
    fn new<F: Field>(owners: usize, prime_claims: usize, rng: &mut StdRng) -> Self
    where
        E: ExtField<F>,
    {
        let field = BinaryFieldProfile::P64;
        let manifest = binary_word_manifest_fixture(field, owners);
        let descriptor = manifest.descriptor().clone();
        let scalar = |rng: &mut StdRng| {
            let mut bytes: [u8; 21] = rng.gen();
            bytes[20] &= 0x03;
            bytes
        };
        let claim = BinaryTerminalClaim::new(
            &descriptor,
            descriptor.polynomials()[owners - 1],
            vec![scalar(rng), scalar(rng)],
            vec![scalar(rng)],
            scalar(rng),
        )
        .unwrap();
        let residue = |rng: &mut StdRng| {
            PrimeClaimValue::from([u128::from(rng.gen::<u32>()), u128::from(rng.gen::<u32>())])
        };
        let prime = PrimePlaneManifest::with_field_profile(
            &descriptor,
            (prime_claims > 0).then(|| PrimeGroupClaim {
                point: (0..11).map(|_| residue(rng)).collect(),
                evaluations: (0..prime_claims)
                    .map(|polynomial| PrimePlaneClaim {
                        polynomial,
                        value: residue(rng),
                    })
                    .collect(),
            }),
            field,
        )
        .unwrap();
        let setup = AkitaSetupDescriptor {
            max_num_vars: 0,
            max_num_batched_polys: 0,
            num_field_elements: crate::MAX_GENERIC_SETUP_DECODE_FIELD_ELEMENTS,
            setup_seed: [41; 32].into(),
        };
        let build = |logical_len| {
            BinaryRootPublic::new(&manifest, &claim, &prime, &setup, logical_len, 256, None)
        };
        let natural_end = build(1 << 22)
            .and_then(|public| public.plan().repacking().natural_end())
            .unwrap();
        let public = build(natural_end).unwrap();
        let columns = descriptor.index_map().columns();
        let weight = FoldChallengeDistribution::BinaryRoot.weight();
        let challenges = Challenges::from_sparse(
            (0..columns * owners)
                .map(|index| SparseChallenge {
                    positions: (0..weight)
                        .map(|k| (3 * k + index) as u32)
                        .collect::<Vec<_>>()
                        .into(),
                    coeffs: (0..weight)
                        .map(|_| if rng.gen() { 1i8 } else { -1 })
                        .collect::<Vec<_>>()
                        .into(),
                })
                .collect(),
            columns,
            owners,
        )
        .unwrap();
        let planes = prime.planes().len();
        let commitment = (0..manifest.payload_coefficients().unwrap())
            .map(|_| element::<F, E>(rng))
            .collect();
        let d_payload = (0..manifest.d_label(planes).unwrap().rank as usize * 64)
            .map(|_| element::<F, E>(rng))
            .collect();
        let a_rows = descriptor.index_map().padded_carriers() / (4 * columns);
        let matrix = (0..public.plan().rank())
            .map(|_| {
                (0..a_rows)
                    .map(|_| {
                        std::array::from_fn(|_| {
                            i128::from(
                                rng.gen_range(CANONICAL_IMAGE_WINDOW.0..=CANONICAL_IMAGE_WINDOW.1),
                            )
                        })
                    })
                    .collect()
            })
            .collect();
        let table = (0..public.plan().repacking().domain_len())
            .map(|_| element::<F, E>(rng))
            .collect();
        Self {
            public,
            challenges,
            commitment,
            d_payload,
            matrix,
            table,
        }
    }

    /// `sum_x Lambda(x; alpha, batches) * table(x) - claim(alpha, batches)`
    /// for the relation compiled with every weight family kept.
    fn residual<F: Field + CanonicalEncoding>(&self, alpha: E, batches: &[E]) -> E
    where
        E: ExtField<F>,
    {
        let (weights, negative) = self
            .public
            .relation::<F, E>(
                &self.challenges,
                alpha,
                batches,
                &[],
                &[],
                &self.commitment,
                &self.d_payload,
                None,
                Some(BinaryAOperand::new::<F>(&self.matrix)),
            )
            .unwrap();
        assert!(negative.is_empty());
        E::dot_product(&weights.materialize().unwrap(), &self.table) - weights.claim()
    }

    /// The residual at `start`, `start + 1`, ..., one value per node.
    fn residuals<F: Field + CanonicalEncoding>(&self, start: E, batches: &[E]) -> Vec<E>
    where
        E: ExtField<F>,
    {
        (0..NODES as u64)
            .map(|node| self.residual::<F>(start + E::from_u64(node), batches))
            .collect()
    }
}

/// One node more than a polynomial of the priced degree needs.
const NODES: usize = PURE_P64_ROOT_MAX_NATIVE_DEGREE + 2;

/// Whether the last value equals the interpolant through the others, for
/// `values[i] = P(start + i)`. It does for every `P` of degree at most
/// `values.len() - 2`, and never for one of degree `values.len() - 1`.
///
/// With `n = values.len() - 1`, the Lagrange basis of the nodes `0..n` takes
/// the value `(-1)^(n - 1 - i) * binomial(n, i)` at `n`.
fn last_value_is_interpolated<E: Field>(values: &[E]) -> bool {
    let n = values.len() - 1;
    let mut binomials = vec![E::zero(); n + 1];
    binomials[0] = E::one();
    for row in 1..=n {
        for i in (1..=row).rev() {
            let previous = binomials[i - 1];
            binomials[i] += previous;
        }
    }
    let interpolant = (0..n).fold(E::zero(), |sum, i| {
        let term = binomials[i] * values[i];
        if (n - 1 - i).is_multiple_of(2) {
            sum + term
        } else {
            sum - term
        }
    });
    interpolant == values[n]
}

fn depends_on_the_challenge<E: Field>(values: &[E]) -> bool {
    values.iter().any(|value| *value != values[0])
}

fn check_degree_test<F: Field, E: ExtField<F>>() {
    let mut rng = StdRng::seed_from_u64(161);
    let start = element::<F, E>(&mut rng);
    let powers = |degree: usize| {
        (0..NODES as u64)
            .map(|node| {
                let alpha = start + E::from_u64(node);
                (0..degree).fold(E::one(), |power, _| power * alpha)
            })
            .collect::<Vec<_>>()
    };
    assert!(last_value_is_interpolated(&powers(0)));
    assert!(last_value_is_interpolated(&powers(
        PURE_P64_ROOT_MAX_NATIVE_DEGREE
    )));
    assert!(!last_value_is_interpolated(&powers(
        PURE_P64_ROOT_MAX_NATIVE_DEGREE + 1
    )));
}

#[test]
fn degree_test_accepts_the_priced_degree_and_rejects_the_next() {
    check_degree_test::<Prime64Offset59, Ext2<Prime64Offset59>>();
}

fn check_pure_root_rows<F: Field + CanonicalEncoding, E: ExtField<F>>(
    owners: usize,
    prime_claims: usize,
    seed: u64,
) {
    let mut rng = StdRng::seed_from_u64(seed);
    let root = PureRoot::<E>::new::<F>(owners, prime_claims, &mut rng);
    let start = element::<F, E>(&mut rng);
    let [terminal, b, d, ordinary_rows, negative_bits, prime_rows] =
        root.public.batch_ranges().unwrap();
    assert!(ordinary_rows.is_empty() && negative_bits.is_empty());
    let count = root.public.batch_count();

    // The coefficient rows do not read the challenge. They are tested
    // together under independent weights; a unit vector for each of them
    // would compile the relation at every node once per coefficient.
    let mut batches = vec![E::zero(); count];
    for batch in &mut batches[..terminal.start] {
        *batch = element::<F, E>(&mut rng);
    }
    let values = root.residuals::<F>(start, &batches);
    assert!(last_value_is_interpolated(&values), "coefficient rows");
    assert!(!depends_on_the_challenge(&values), "coefficient rows");

    // Parity and value, B, D, then the ring and reading rows of each prime
    // claim: one unit batch vector per row, so that a failure names its row.
    let mut dependent = [0usize; 4];
    for (kind, rows) in [terminal.clone(), b.clone(), d.clone(), prime_rows.clone()]
        .into_iter()
        .enumerate()
    {
        for row in rows {
            let mut batches = vec![E::zero(); count];
            batches[row] = E::one();
            let values = root.residuals::<F>(start, &batches);
            assert!(last_value_is_interpolated(&values), "batch row {row}");
            dependent[kind] += usize::from(depends_on_the_challenge(&values));
        }
    }
    // The fixture is not degenerate: every row that the plan's degree is
    // priced for reads the challenge, and no prime reading row does.
    assert_eq!(
        dependent,
        [terminal.len(), b.len(), d.len(), prime_rows.len() / 2]
    );
    assert_eq!((terminal.len(), prime_rows.len()), (2, 2 * prime_claims));
    assert!(!b.is_empty() && !d.is_empty());
}

/// One owner with a word claim and a prime claim.
#[test]
fn pure_p64_root_rows_have_degree_below_the_scalar_ring_degree() {
    check_pure_root_rows::<Prime64Offset59, Ext2<Prime64Offset59>>(1, 1, 648);
}

/// One owner with a word claim only. The root has no prime segment, no prime
/// row and a D commitment to the word view alone, so this covers the
/// coefficient, parity, value, B and D rows of a root that opens no prime
/// plane.
#[test]
#[ignore = "production-sized; run explicitly with --release"]
fn pure_p64_root_without_a_prime_claim_has_rows_of_degree_below_the_scalar_ring_degree() {
    check_pure_root_rows::<Prime64Offset59, Ext2<Prime64Offset59>>(1, 0, 649);
}

/// Two owners, the word claim on the second and a prime claim on each. This
/// covers the coefficient rows of both owners, fold challenges of two claims,
/// a word claim on an owner that is not the first, and two pairs of prime
/// rows in one D commitment.
#[test]
#[ignore = "production-sized; run explicitly with --release"]
fn pure_p64_root_with_two_owners_has_rows_of_degree_below_the_scalar_ring_degree() {
    check_pure_root_rows::<Prime64Offset59, Ext2<Prime64Offset59>>(2, 2, 650);
}
