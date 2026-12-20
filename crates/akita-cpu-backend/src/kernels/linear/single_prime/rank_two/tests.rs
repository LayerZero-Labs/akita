use super::*;
use jolt_field::{Prime64Offset59 as F, Ring};
use rand::{rngs::StdRng, Rng, SeedableRng};

const SHAPE: DigitShape = DigitShape {
    log_basis: 8,
    num_digits: 1,
};

struct Bits {
    bytes: Vec<[i8; N]>,
    words: Vec<u64>,
    negated: bool,
}

impl I8Rows<N> for Bits {
    type I8Scratch = Vec<[i8; N]>;

    fn i8_scratch(&self, _: DigitShape, max_rings: usize) -> Self::I8Scratch {
        vec![[0; N]; max_rings]
    }

    fn digit_abs_bound(&self, _: DigitShape) -> u64 {
        128
    }

    fn is_binary_01(&self, _: DigitShape) -> bool {
        !self.negated
    }

    fn is_negated_binary(&self, _: DigitShape) -> bool {
        self.negated
    }

    fn borrowed_negated_binary_u64(
        &self,
        index: usize,
        start: usize,
        rings: Range<usize>,
        _: DigitShape,
    ) -> Option<&[u64]> {
        // Mix packed and checked byte input within a single pair.
        (self.negated && index == 0)
            .then(|| &self.words[(start + rings.start) * 16..(start + rings.end) * 16])
    }

    fn i8_rows_negated_binary_01<'a>(
        &'a self,
        index: usize,
        start: usize,
        rings: Range<usize>,
        _: DigitShape,
        scratch: &'a mut Self::I8Scratch,
    ) -> crate::sources::block_digits::NegatedBinaryRows<'a, N> {
        if !self.negated || index != TILE {
            return None;
        }
        let rows = &mut scratch[..rings.len()];
        let mut all_zero = true;
        for (row, plane) in rows
            .iter_mut()
            .zip(&self.bytes[start + rings.start..start + rings.end])
        {
            all_zero &= negate_binary_plane_or_zero(plane, row).unwrap();
        }
        Some(Ok((rows, all_zero)))
    }

    fn i8_rows<'a>(
        &'a self,
        _: usize,
        start: usize,
        rings: Range<usize>,
        _: DigitShape,
        _: &'a mut Self::I8Scratch,
    ) -> Result<&'a [[i8; N]], AkitaError> {
        Ok(&self.bytes[start + rings.start..start + rings.end])
    }
}

// Independent portable product for a matrix of random signed monomials.
// Every column contributes one negacyclic rotation, including the wrap.
fn check(
    matrix: &SinglePrimeMatrix<N>,
    terms: &[(usize, i32)],
    source: &impl I8Rows<N>,
    bytes: &[[i8; N]],
) {
    let blocks: Vec<_> = (0..bytes.len() / WIDTH)
        .map(|b| b * WIDTH..(b + 1) * WIDTH)
        .collect();
    assert!(eligible(matrix, &blocks, SHAPE));
    let before = COMMIT_ENTRIES.get();
    let got = single_prime_mat_vec_blocks_i8_ring_vec::<F, _, N>(
        matrix,
        source,
        &blocks,
        SHAPE,
        I8CommitPolicy::Dense,
    )
    .unwrap();
    assert_eq!(COMMIT_ENTRIES.get(), before + 1);
    let fallback = single_prime_mat_vec_blocks_i8::<F, _, N>(
        matrix,
        source,
        &blocks,
        SHAPE,
        I8CommitPolicy::Dense,
    )
    .unwrap();
    let old = crate::typed_inner_rows(fallback).unwrap();
    assert_eq!(got.ring_dim(), N);
    assert_eq!(got.coeffs(), old.coeffs());
    let mut expected = Vec::new();
    for block in bytes.chunks_exact(WIDTH) {
        for row in terms.chunks_exact(WIDTH) {
            let mut sums = [0i64; N];
            for (&(shift, c), digits) in row.iter().zip(block) {
                for (j, &digit) in digits.iter().enumerate() {
                    let term = i64::from(c) * i64::from(digit);
                    let k = j + shift;
                    sums[k % N] += if k < N { term } else { -term };
                }
            }
            let half = i64::from(Q / 2);
            expected.extend(sums.map(|x| F::from_i64((x + half).rem_euclid(i64::from(Q)) - half)));
        }
    }
    assert_eq!(got.coeffs(), expected.as_slice());
    assert_ne!(&expected[..N], &expected[N..2 * N]);
}

#[test]
fn rank_two_matches_portable_rotations() {
    if !simd::available() || std::env::var("AKITA_SCALAR_NTT").as_deref() == Ok("1") {
        return;
    }
    let mut rng = StdRng::seed_from_u64(169);
    let mut coefficients = vec![0; 2 * WIDTH * N];
    let terms: Vec<_> = coefficients
        .chunks_exact_mut(N)
        .enumerate()
        .map(|(i, entry)| {
            let pos = rng.gen_range(0..N);
            entry[pos] = match i % 8 {
                0 => Q / 2,
                1 => -(Q / 2),
                2 => -1,
                3 => 1,
                _ => rng.gen_range(-(Q / 2)..=Q / 2),
            };
            (pos, entry[pos])
        })
        .collect();
    let prime = SmallCommitPrime::try_new(Q as u32).unwrap();
    let matrix = SinglePrimeMatrix::<N>::prepare(prime, 2, WIDTH, &coefficients).unwrap();
    let mut words: Vec<u64> = (0..(TILE + 1) * WIDTH * 16).map(|_| rng.gen()).collect();
    words[..16].fill(u64::MAX);
    words[16..32].fill(0);
    words[WIDTH * 16..(WIDTH + BATCH) * 16].fill(0);
    // Keep the singleton in the second tile live for direct byte decoding.
    words[(TILE - 1) * WIDTH * 16..TILE * WIDTH * 16].fill(0);
    words[TILE * WIDTH * 16..(TILE * WIDTH + BATCH) * 16].fill(0);
    let bytes = words
        .chunks_exact(16)
        .map(|w| from_fn(|i| -(((w[i / 64] >> (i % 64)) & 1) as i8)))
        .collect();
    let mut bits = Bits {
        words,
        bytes,
        negated: true,
    };
    check(&matrix, &terms, &bits, &bits.bytes);
    bits.bytes[WIDTH][N - 1] = 1;
    let blocks = [0..WIDTH, WIDTH..2 * WIDTH];
    assert!(single_prime_mat_vec_blocks_i8_ring_vec::<F, _, N>(
        &matrix,
        &bits,
        &blocks,
        SHAPE,
        I8CommitPolicy::Dense,
    )
    .is_err());

    bits.bytes.truncate(WIDTH);
    for x in bits.bytes.as_flattened_mut() {
        *x = -*x;
    }
    bits.negated = false;
    check(&matrix, &terms, &bits, &bits.bytes);

    let signed = (0..WIDTH)
        .map(|_| {
            from_fn(|i| match i % 4 {
                0 => i8::MIN,
                1 => i8::MAX,
                _ => rng.gen(),
            })
        })
        .collect::<Vec<_>>();
    let source = DigitRows {
        blocks: &[&signed],
        digit_abs_bound: 128,
    };
    check(&matrix, &terms, &source, &signed);

    // The smaller matrix has the same rank and degree but width 512.
    let narrow =
        SinglePrimeMatrix::<N>::prepare(prime, 2, 512, &coefficients[..2 * 512 * N]).unwrap();
    let block = 0..512;
    let blocks = std::slice::from_ref(&block);
    assert!(!eligible(&narrow, blocks, SHAPE));
    let before = COMMIT_ENTRIES.get();
    let out = single_prime_mat_vec_blocks_i8_ring_vec::<F, _, N>(
        &narrow,
        &source,
        blocks,
        SHAPE,
        I8CommitPolicy::Dense,
    )
    .unwrap();
    assert_eq!(out.coeffs().len(), 2 * N);
    assert_eq!(COMMIT_ENTRIES.get(), before);
}

#[test]
fn rank_two_bit_transform_matches_scalar_evaluation() {
    if !simd::available() {
        return;
    }
    let prime = NttPrime::<i32>::new(Q);
    let params = CrtNttParamSet::<i32, 1, N>::new([prime]);
    let tables = simd::Tables::new(&params);
    let psi = params.twiddles[0].negacyclic_tables()[2];
    let mut rng = StdRng::seed_from_u64(10169);
    let mut single = [0u64; N / 64];
    single[N / 64 - 1] = 1 << 63;
    let mut patterns = vec![[0; N / 64], [u64::MAX; N / 64], single, rng.gen()];
    // Align with each sign of each quarter's centered Montgomery head.
    for power in [1usize, 5, 3, 7] {
        let mut positive = [0u64; N / 64];
        let mut negative = [0u64; N / 64];
        for j in 0..N {
            let e = power * j;
            let x = prime.center(psi[e % N].raw());
            let term = if e & N == 0 { x } else { -x };
            positive[j / 64] |= u64::from(term > 0) << (j % 64);
            negative[j / 64] |= u64::from(term < 0) << (j % 64);
        }
        patterns.extend([positive, negative]);
    }
    for words in patterns {
        let bits: [i8; N] = from_fn(|j| ((words[j / 64] >> (j % 64)) & 1) as i8);
        let mut bytes = [0; N];
        let mut packed = [0; N];
        tables.bytes(&bits, &mut bytes).unwrap();
        tables.packed(&words, &mut packed);
        assert_eq!(packed, bytes);
        // Read one lane from each of the four vectors in succession to
        // compare with scalar evaluations in ordinary bit-reversed order.
        let ordered = bytes.chunks_exact(4 * simd::LANES).flat_map(|group| {
            (0..simd::LANES).flat_map(move |lane| group.iter().skip(lane).step_by(simd::LANES))
        });
        for (i, &x) in ordered.enumerate() {
            assert!(x.abs() < 8 * Q);
            let power = 2 * (i.reverse_bits() >> (usize::BITS - N.ilog2())) + 1;
            let mut sum = 0i64;
            for (j, &bit) in bits.iter().enumerate() {
                let e = j * power;
                let value = i64::from(bit) * i64::from(psi[e % N].raw());
                sum += if e & N == 0 { value } else { -value };
            }
            assert_eq!(
                i64::from(x).rem_euclid(i64::from(Q)),
                sum.rem_euclid(i64::from(Q))
            );
        }
    }
    for bad in [-1, 2, i8::MIN, i8::MAX] {
        let mut bits = [0; N];
        bits[N - 1] = bad;
        assert!(matches!(
            tables.bytes(&bits, &mut [0; N]),
            Err(AkitaError::InvalidInput(_))
        ));
    }
}

#[test]
fn rank_two_wide_dot_extrema() {
    if !simd::available() {
        return;
    }
    let params = CrtNttParamSet::<i32, 1, N>::new([NttPrime::<i32>::new(Q)]);
    let tables = simd::Tables::new(&params);
    let panels = (0..N / 16)
        .map(|_| Panel([[[Q - 1; 16], [1 - Q; 16]]; BATCH]))
        .collect::<Vec<_>>();
    let rhs = [8 * Q - 1, 1 - 8 * Q].map(|v| {
        (0..BATCH)
            .map(|_| Limb {
                data: [v; N],
                _pad: [0; 16],
            })
            .collect()
    });
    let mut pair = [[[0i64; N]; 2]; 2];
    for _ in 0..WIDTH / BATCH {
        tables.dot(&mut pair, &panels, &rhs);
    }
    let max = WIDTH as i128 * i128::from(Q - 1) * i128::from(8 * Q - 1);
    for (i, row) in pair.as_flattened().iter().enumerate() {
        let expected = if i == 0 || i == 3 { max } else { -max };
        assert!(row.iter().all(|&x| i128::from(x) == expected));
    }
}

/// The one shape this kernel serves is an admitted small-modulus cell whose
/// least rank is the kernel's two rows. The cell list is private to
/// akita-params and its lookup is not a `const fn`, so the tie is a test.
#[test]
fn kernel_shape_is_an_admitted_cell_of_rank_two() {
    let prime =
        akita_params::SmallCommitPrime::try_new(u32::try_from(Q).expect("modulus")).expect("prime");
    let degree = u32::try_from(N).expect("degree");
    let width = u64::try_from(WIDTH).expect("width");
    assert_eq!(
        akita_params::sis::small_modulus_min_rank(prime, degree, 1, width),
        Some(2)
    );
}
