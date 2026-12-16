//! Exercise both inner matrix layouts with packed and decoded digits.

use super::*;
use crate::commitment::{AcceptedReach, SignedBlockDecoder};
use crate::sources::signed_blocks::{Decoded, SignedBlockDigits};
use jolt_field::Prime64Offset59 as F;
use rand::{rngs::StdRng, Rng, SeedableRng};

const BLOCKS: usize = 8;
const WORDS_PER_BLOCK: usize = 2048 * 16;

struct Input {
    words: Vec<u64>,
    expand: [[i8; 8]; 256],
    packed: bool,
    dense: bool,
}

impl SignedBlockDecoder for Input {
    fn decode_i8(&self, start: usize, out: &mut [i8]) {
        for (i, x) in out.iter_mut().enumerate() {
            let j = start + i;
            *x = -(((self.words[j / 64] >> (j % 64)) & 1) as i8);
        }
    }

    fn decode_negated_binary_01_i8(
        &self,
        start: usize,
        out: &mut [i8],
    ) -> Option<Result<bool, AkitaError>> {
        if !start.is_multiple_of(64) || !out.len().is_multiple_of(64) {
            return None;
        }
        let mut any = 0;
        for (&w, dst) in self.words[start / 64..]
            .iter()
            .zip(out.chunks_exact_mut(64))
        {
            any |= w;
            for (byte, chunk) in w.to_le_bytes().into_iter().zip(dst.chunks_exact_mut(8)) {
                chunk.copy_from_slice(&self.expand[byte as usize]);
            }
        }
        Some(Ok(any == 0))
    }

    fn borrowed_negated_binary_u64(&self, start: usize, len: usize) -> Option<&[u64]> {
        (self.packed && start.is_multiple_of(64) && len.is_multiple_of(64))
            .then(|| &self.words[start / 64..(start + len) / 64])
    }
}

fn check<const D: usize>(rows: usize, cols: usize, input: &Input) {
    let prime = SmallCommitPrime::try_new(8_404_993).unwrap();
    let half = prime.half() as i32;
    let mut rng = StdRng::seed_from_u64(169);
    let centered: Vec<_> = (0..rows * cols * D)
        .map(|_| rng.gen_range(-half..=half))
        .collect();
    let ranges: Vec<_> = (0..BLOCKS).map(|b| b * cols..(b + 1) * cols).collect();
    let len = BLOCKS * cols * D;
    assert_eq!(len, input.words.len() * 64);
    let source = SignedBlockDigits::<F, _, D>::new_with_live_len(
        Decoded(input),
        len.next_power_of_two().trailing_zeros() as usize,
        len,
        len,
        Some(AcceptedReach {
            modulus: 1u128 << 60,
            centering_threshold: (1u128 << 59) - 1,
            negative_abs: Some(1),
            positive: Some(0),
        }),
        Some((-1, 0)),
    )
    .unwrap();
    let shape = DigitShape {
        num_digits: 1,
        log_basis: 3,
    };
    assert!(source.is_negated_binary(shape));
    // Both halves of a live 1024-bit plane have a nonzero first word.
    let live = input
        .words
        .chunks_exact(D / 64)
        .filter(|p| p[0] != 0)
        .count();
    let total = BLOCKS * cols;
    let expected = if input.dense { total } else { total / 2 };
    assert_eq!(live, expected);
    let matrix = SinglePrimeMatrix::<D>::prepare(prime, rows, cols, &centered).unwrap();
    let out = single_prime_mat_vec_blocks_i8_ring_vec::<F, _, D>(
        &matrix,
        &source,
        &ranges,
        shape,
        I8CommitPolicy::Dense,
    )
    .unwrap();
    assert_eq!(out.coeffs().len(), BLOCKS * rows * D);
}

#[test]
fn single_prime_inner_split() {
    // A complete eight-block cycle covers all four masks and two tiles.
    for (pattern, packed) in [
        ("dense", true),
        ("blocks", false),
        ("sparse", true),
        ("planes", false),
    ] {
        let mut rng = StdRng::seed_from_u64(1024);
        let mut words: Vec<_> = (0..BLOCKS * WORDS_PER_BLOCK)
            .map(|_| rng.gen::<u64>() | 1)
            .collect();
        // Mask the same seeded stream in units of 1024 bits
        // so each zero also removes two complete degree-512 planes.
        for (b, block) in words.chunks_exact_mut(WORDS_PER_BLOCK).enumerate() {
            match pattern {
                "dense" => {}
                "blocks" if b % 4 < 2 => block.fill(0),
                "blocks" => {}
                "sparse" if b % 8 < 2 => block.fill(0),
                "sparse" if b % 8 < 4 => {}
                "planes" | "sparse" => {
                    for plane in block.chunks_exact_mut(16).step_by(2) {
                        plane.fill(0);
                    }
                }
                _ => unreachable!(),
            }
        }
        let input = Input {
            words,
            expand: from_fn(|b| from_fn(|i| ((b >> i) & 1) as i8)),
            packed,
            dense: pattern == "dense",
        };
        check::<512>(4, 4096, &input);
        check::<1024>(2, 2048, &input);
    }
}
