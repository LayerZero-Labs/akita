use super::{Fp128, Kernel, PairFold};
use jolt_field::{Field, Fold, One, Prime64Offset59, Ring, Zero};
use rand::{rngs::StdRng, Rng, SeedableRng};

/// `even + r·(odd − even)` through the field's own operations.
fn oracle<E: Field>(r: E, even: E, odd: E) -> E {
    even + r * (odd - even)
}

/// Fp128 edge cells: zero, one, `p − 1`, `p − 2`, `2^127`, `2^64 − 1` and
/// `2^64`, then random cells.
fn fp128_cells(rng: &mut StdRng, len: usize) -> Vec<Fp128> {
    let minus_one = Fp128::zero() - Fp128::one();
    let edges = [
        Fp128::zero(),
        Fp128::one(),
        minus_one,
        minus_one - Fp128::one(),
        Fp128::from_u128(1 << 127),
        Fp128::from_u128(u128::from(u64::MAX)),
        Fp128::from_u128(1 << 64),
    ];
    (0..len)
        .map(|index| match edges.get(index) {
            Some(&edge) => edge,
            None => Fp128::from_u128(rng.gen()),
        })
        .collect()
}

/// Every pairing of the edge cells, as consecutive pairs.
fn fp128_edge_pairs(rng: &mut StdRng) -> Vec<Fp128> {
    let edges = fp128_cells(rng, 7);
    edges
        .iter()
        .flat_map(|&even| edges.iter().flat_map(move |&odd| [even, odd]))
        .collect()
}

fn fp128_challenges(rng: &mut StdRng) -> Vec<Fp128> {
    let mut challenges = fp128_cells(rng, 7);
    challenges.push(Fp128::from_u128(rng.gen()));
    challenges
}

/// Checks `fold` and `fold_pairs` against the oracle on every prefix length
/// up to `input.len() / 2`, so that every tail length meets the vector body.
fn check<E: Fold + 'static>(fold: &PairFold<E>, r: E, input: &[E]) {
    for (even, odd) in input.iter().zip(&input[1..]) {
        assert_eq!(fold.fold(*even, *odd), oracle(r, *even, *odd));
    }
    let expected: Vec<E> = input
        .chunks_exact(2)
        .map(|pair| oracle(r, pair[0], pair[1]))
        .collect();
    for len in 0..=expected.len() {
        let mut out = vec![E::zero(); len];
        fold.fold_pairs(input, &mut out);
        assert_eq!(out, expected[..len], "length {len}");
    }
}

#[test]
fn fp128_folds_match_the_field_operations() {
    let mut rng = StdRng::seed_from_u64(0x5eed);
    let mut input = fp128_edge_pairs(&mut rng);
    input.extend(fp128_cells(&mut rng, 70).split_off(7));
    for r in fp128_challenges(&mut rng) {
        let fold = PairFold::new(r);
        assert!(matches!(fold.kernel, Kernel::Fp128 { .. }));
        check(&fold, r, &input);
    }
}

/// The scalar two-product kernel, which hosts without AVX-512IFMA run.
#[test]
fn fp128_scalar_folds_match_the_field_operations() {
    let mut rng = StdRng::seed_from_u64(0xf01d);
    let mut input = fp128_edge_pairs(&mut rng);
    input.extend(fp128_cells(&mut rng, 40).split_off(7));
    for r in fp128_challenges(&mut rng) {
        let fold = PairFold {
            kernel: Kernel::Fp128 {
                low: Fp128::one() - r,
                high: r,
                #[cfg(target_arch = "x86_64")]
                ifma: None,
            },
            ..PairFold::new(r)
        };
        check(&fold, r, &input);
    }
}

#[test]
fn other_fields_fold_through_fold_one() {
    let mut rng = StdRng::seed_from_u64(0x64);
    let input: Vec<Prime64Offset59> = (0..37)
        .map(|_| Prime64Offset59::from_u64(rng.gen()))
        .collect();
    let r = Prime64Offset59::from_u64(rng.gen());
    let fold = PairFold::new(r);
    assert!(matches!(fold.kernel, Kernel::Generic));
    check(&fold, r, &input);
}

/// The IFMA52 kernel itself, which [`fp128_folds_match_the_field_operations`]
/// runs only on hosts that have it.
#[test]
#[ignore = "requires AVX-512F/DQ/IFMA hardware or emulation"]
#[cfg(target_arch = "x86_64")]
fn fp128_ifma_folds_match_the_field_operations() {
    let mut rng = StdRng::seed_from_u64(0x1f3a);
    let mut input = fp128_edge_pairs(&mut rng);
    input.extend(fp128_cells(&mut rng, 70).split_off(7));
    for r in fp128_challenges(&mut rng) {
        let fold = PairFold::new(r);
        assert!(
            matches!(fold.kernel, Kernel::Fp128 { ifma: Some(_), .. }),
            "the IFMA52 kernel was not selected"
        );
        check(&fold, r, &input);
    }
}
