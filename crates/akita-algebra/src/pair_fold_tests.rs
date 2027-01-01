use super::{
    pair_product_sums, scale, scale_add, sums::scalar_sums, Fp128, Kernel, PairFold,
    PairProductSums,
};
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
    assert!(
        matches!(
            PairFold::new(Fp128::one()).kernel,
            Kernel::Fp128 { ifma: Some(_), .. }
        ),
        "the IFMA52 kernel was not selected"
    );
    fp128_folds_match_the_field_operations();
}

type Ext2Fp64 = jolt_field::Ext2<Prime64Offset59>;

/// `Ext2<Fp64>` cells whose coordinates take every pairing of `0`, `1`,
/// `p − 1` and `p − 2`, then random cells.
fn ext2_fp64_cells(rng: &mut StdRng, random: usize) -> Vec<Ext2Fp64> {
    let minus_one = Prime64Offset59::zero() - Prime64Offset59::one();
    let edges = [
        Prime64Offset59::zero(),
        Prime64Offset59::one(),
        minus_one,
        minus_one - Prime64Offset59::one(),
    ];
    let mut cells: Vec<Ext2Fp64> = edges
        .iter()
        .flat_map(|&c0| edges.iter().map(move |&c1| Ext2Fp64::new(c0, c1)))
        .collect();
    cells.extend((0..random).map(|_| {
        Ext2Fp64::new(
            Prime64Offset59::from_u64(rng.gen()),
            Prime64Offset59::from_u64(rng.gen()),
        )
    }));
    cells
}

#[test]
fn ext2_fp64_folds_match_the_field_operations() {
    let mut rng = StdRng::seed_from_u64(0xe2f6);
    let edges = ext2_fp64_cells(&mut rng, 0);
    // Every edge cell against every edge cell, as consecutive pairs, then
    // random cells.
    // First, under `directed`, the two rarest steps of the reduction in
    // coordinate 0: two carries out of its four-term sum, and the carry of
    // folding those carries back. Both pairs lie in the first vector block.
    let cell = |c0: u64, c1: u64| {
        Ext2Fp64::new(Prime64Offset59::from_u64(c0), Prime64Offset59::from_u64(c1))
    };
    let directed = cell(1, 0xba93_86ff_ffff_fff0);
    let mut input = vec![
        cell(0, 0),
        cell(0x7527_0e00_0000_0090, 0xffff_ffff_ffff_ffc4),
        cell(0, 0),
        cell(0x7527_4800_0000_0653, 0xffff_ffff_ffff_ffc4),
    ];
    input.extend(
        edges
            .iter()
            .flat_map(|&even| edges.iter().flat_map(move |&odd| [even, odd])),
    );
    input.extend(ext2_fp64_cells(&mut rng, 70).split_off(16));
    let mut challenges = ext2_fp64_cells(&mut rng, 4);
    challenges.insert(0, directed);
    for r in challenges {
        let fold = PairFold::new(r);
        #[cfg(target_arch = "x86_64")]
        if super::ifma_enabled() {
            assert!(
                matches!(fold.kernel, Kernel::Ext2Fp64(_)),
                "the IFMA52 kernel was not selected"
            );
        }
        check(&fold, r, &input);
    }
}

/// The pair sums of `w` and `l` through the field's own operations.
fn sums_oracle<E: Field>(w: &[E], l: &[E], squares: bool) -> PairProductSums<E> {
    let mut sums = PairProductSums {
        constant: E::zero(),
        slope: E::zero(),
        square: E::zero(),
        slope_square: E::zero(),
    };
    for (w, l) in w.chunks_exact(2).zip(l.chunks_exact(2)) {
        let dw = w[1] - w[0];
        sums.constant += l[0] * w[0];
        sums.slope += (l[1] - l[0]) * dw;
        if squares {
            sums.square += w[0] * w[0];
            sums.slope_square += dw * dw;
        }
    }
    sums
}

/// Checks [`pair_product_sums`] and the scalar sums against the oracle on
/// every even prefix of `w` and `l` up to `short` cells, so that every tail
/// length meets the vector body, and on the whole tables.
fn check_sums<E: Field + jolt_field::Unreduced + 'static>(w: &[E], l: &[E], short: usize) {
    let lengths = (0..=short.min(w.len())).step_by(2).chain([w.len()]);
    for len in lengths {
        let (w, l) = (&w[..len], &l[..len]);
        for squares in [false, true] {
            let expected = sums_oracle(w, l, squares);
            assert_eq!(pair_product_sums(w, l, squares), expected, "length {len}");
            assert_eq!(scalar_sums(w, l, squares), expected, "scalar, length {len}");
        }
    }
}

/// Blocks the vector sums accumulate between flushes of their columns.
#[cfg(target_arch = "x86_64")]
const FLUSH_BLOCKS: usize = super::x86::FLUSH_BLOCKS;
#[cfg(not(target_arch = "x86_64"))]
const FLUSH_BLOCKS: usize = 256;

/// More than two flushes of the vector sums' columns: [`FLUSH_BLOCKS`]
/// blocks of sixteen cells each, twice, and a tail.
const FLUSHED_CELLS: usize = 2 * FLUSH_BLOCKS * 16 + 16 + 6;

/// [`FLUSHED_CELLS`] cells of pairs `(x, x + x)`, whose `even` and `Δ` are
/// both `x`, so every product the sums take of them is `x²`.
fn doubled_pairs<E: Field>(x: E) -> Vec<E> {
    [x, x + x].into_iter().cycle().take(FLUSHED_CELLS).collect()
}

#[test]
fn fp128_pair_sums_match_the_field_operations() {
    let mut rng = StdRng::seed_from_u64(0x5a5);
    let mut w = fp128_edge_pairs(&mut rng);
    w.extend(fp128_cells(&mut rng, FLUSHED_CELLS).split_off(8));
    let mut l = fp128_cells(&mut rng, w.len());
    l.rotate_left(3);
    check_sums(&w, &l, 90);
    check_sums(&l, &w, 90);
}

/// Every product one value squared, across flushes: `p − 1`, the largest
/// product, and `2^128 − 2^104 − 1`, whose limbs `(2^52 − 1, 2^52 − 1,
/// 2^24 − 2)` give column 2 its largest growth per block.
#[test]
fn fp128_pair_sums_hold_the_largest_columns() {
    for x in [
        Fp128::zero() - Fp128::one(),
        Fp128::from_u128(u128::MAX - (1 << 104)),
    ] {
        let table = doubled_pairs(x);
        check_sums(&table, &table, 40);
    }
}

#[test]
fn ext2_fp64_pair_sums_match_the_field_operations() {
    let mut rng = StdRng::seed_from_u64(0xe25);
    let edges = ext2_fp64_cells(&mut rng, 0);
    let mut w: Vec<Ext2Fp64> = edges
        .iter()
        .flat_map(|&even| edges.iter().flat_map(move |&odd| [even, odd]))
        .collect();
    w.extend(ext2_fp64_cells(&mut rng, FLUSHED_CELLS).split_off(16));
    let mut l = ext2_fp64_cells(&mut rng, w.len() - 16);
    l.rotate_left(5);
    check_sums(&w, &l, 90);
    check_sums(&l, &w, 90);
    // `even = Δ = (p − 1, p − 1)`: all twelve base products are `(p − 1)²`.
    let minus_one = Prime64Offset59::zero() - Prime64Offset59::one();
    let table = doubled_pairs(Ext2Fp64::new(minus_one, minus_one));
    check_sums(&table, &table, 40);
}

#[test]
fn other_fields_sum_through_unreduced_products() {
    let mut rng = StdRng::seed_from_u64(0x64);
    let w: Vec<Prime64Offset59> = (0..70)
        .map(|_| Prime64Offset59::from_u64(rng.gen()))
        .collect();
    let l: Vec<Prime64Offset59> = w.iter().rev().copied().collect();
    check_sums(&w, &l, 70);
}

/// The IFMA52 sums and scalings themselves, which the tests below run only
/// on hosts that have them.
#[test]
#[ignore = "requires AVX-512F/DQ/IFMA hardware or emulation"]
#[cfg(target_arch = "x86_64")]
fn ifma_sums_and_scales_match_the_field_operations() {
    use super::{scaled_blocks, sums::vector_sums};
    assert!(super::ifma_enabled(), "the IFMA52 kernel does not run");
    // The kernel covers every whole block of sixteen cells in both fields,
    // rather than falling back to the scalar sums.
    let mut rng = StdRng::seed_from_u64(0x1f3a);
    let fp128 = fp128_cells(&mut rng, 70);
    let ext2 = ext2_fp64_cells(&mut rng, 54);
    for squares in [false, true] {
        assert_eq!(vector_sums(&fp128, &fp128, squares).1, 64);
        assert_eq!(vector_sums(&ext2, &ext2, squares).1, 64);
    }
    // The scalings cover every whole block of eight cells in both fields.
    for len in [8, 21, 40] {
        let (x, mut out) = (&fp128[..len], fp128[30..30 + len].to_vec());
        assert_eq!(
            scaled_blocks::<_, false>(fp128[3], x, &mut out),
            len / 8 * 8
        );
        assert_eq!(scaled_blocks::<_, true>(fp128[3], x, &mut out), len / 8 * 8);
        let (x, mut out) = (&ext2[..len], ext2[20..20 + len].to_vec());
        assert_eq!(scaled_blocks::<_, false>(ext2[3], x, &mut out), len / 8 * 8);
        assert_eq!(scaled_blocks::<_, true>(ext2[3], x, &mut out), len / 8 * 8);
    }
    fp128_pair_sums_match_the_field_operations();
    fp128_pair_sums_hold_the_largest_columns();
    fp128_scales_match_the_field_operations();
    ext2_fp64_scales_match_the_field_operations();
    ext2_fp64_pair_sums_match_the_field_operations();
}

/// Checks [`scale`] and [`scale_add`] against the field's product on every
/// length up to `x.len()`, so that every tail length meets the vector body.
fn check_scale<E: Field + 'static>(r: E, x: &[E], addend: &[E]) {
    for len in 0..=x.len() {
        let (x, addend) = (&x[..len], &addend[..len]);
        let mut out = vec![E::zero(); len];
        scale(r, x, &mut out);
        let expected: Vec<E> = x.iter().map(|&x| r * x).collect();
        assert_eq!(out, expected, "scale, length {len}");
        let mut out = addend.to_vec();
        scale_add(r, x, &mut out);
        let expected: Vec<E> = x.iter().zip(addend).map(|(&x, &a)| a + r * x).collect();
        assert_eq!(out, expected, "scale_add, length {len}");
    }
}

#[test]
fn fp128_scales_match_the_field_operations() {
    let mut rng = StdRng::seed_from_u64(0x5ca1e);
    let x = fp128_cells(&mut rng, 40);
    let mut addend = fp128_cells(&mut rng, 40);
    addend.rotate_left(2);
    for r in fp128_challenges(&mut rng) {
        check_scale(r, &x, &addend);
        check_scale(r, &addend, &x);
    }
}

#[test]
fn ext2_fp64_scales_match_the_field_operations() {
    let mut rng = StdRng::seed_from_u64(0xe25ca);
    let cell = |c0: u64, c1: u64| {
        Ext2Fp64::new(Prime64Offset59::from_u64(c0), Prime64Offset59::from_u64(c1))
    };
    // First, in the first vector block, the fold test's directed cells: at
    // the directed challenge, coordinate 0 of their products takes two
    // carries out of its four-term sum, and the carry of folding those back.
    let mut x = vec![
        cell(0x7527_0e00_0000_0090, 0xffff_ffff_ffff_ffc4),
        cell(0x7527_4800_0000_0653, 0xffff_ffff_ffff_ffc4),
    ];
    x.extend(ext2_fp64_cells(&mut rng, 24));
    let mut addend = ext2_fp64_cells(&mut rng, 26);
    addend.rotate_left(5);
    let mut challenges = ext2_fp64_cells(&mut rng, 4);
    challenges.push(cell(1, 0xba93_86ff_ffff_fff0));
    for r in challenges {
        check_scale(r, &x, &addend);
        check_scale(r, &addend, &x);
    }
}
