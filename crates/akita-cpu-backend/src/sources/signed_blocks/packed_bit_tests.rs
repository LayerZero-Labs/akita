//! Negated-bit packing at ring degree 1024 and an embedding stride of eight,
//! through the choice a commitment's opening makes: which rings the packed
//! kernel reads as lent words, which it decodes, and that the partials equal
//! those of the general kernel on the same coefficients in every case.

use super::*;
use crate::arithmetic::coefficient_packing::take_last_stride8_fill;
use crate::commitment::SignedBlockDecoder;
use crate::sources::signed_blocks::SignedBlockPoly;
use akita_params::{BasisMode, SubringCoefficientPackingGeometry};
use akita_types::{PreparedSubringCoefficientPackingPoint, SubringCoefficientPackingTables};
use jolt_field::{Ext2, Prime64Offset59, Ring};
use std::sync::{Arc, OnceLock};

type B = Prime64Offset59;
type X = Ext2<B>;
type Weights<'a> = FusedPackingWeights<'a, X>;

const RING: usize = 1024;
const PER_BLOCK: usize = 4;
/// Nine live blocks.
const RINGS: usize = 9 * PER_BLOCK;
const VARS: usize = 16;
const FULL: usize = RINGS * RING;
const _: () = assert!(FULL <= 1 << VARS);

/// Negated bits held as packed words: bit `i` set means coefficient `i` is
/// `-1`. The decoder lends the words of every whole ring that is not in
/// `declined` and that no override touches. `overrides` replace single
/// coefficients in what it decodes.
#[derive(Clone, Default)]
struct WordDecoder {
    words: Vec<u64>,
    declined: Vec<usize>,
    overrides: Vec<(usize, i8)>,
    /// Whether it decodes negated bits directly.
    direct: bool,
}

impl WordDecoder {
    fn new(seed: u64) -> Self {
        let mut state = seed;
        let words = (0..FULL / 64)
            .map(|word| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                // The second ring is zero and every ninth word is.
                if word / (RING / 64) == 1 || word % 9 == 0 {
                    0
                } else {
                    state ^ (state >> 29)
                }
            })
            .collect();
        Self {
            words,
            ..Self::default()
        }
    }

    /// The first `len` coefficients as this decoder decodes them.
    fn values(&self, len: usize) -> Vec<i8> {
        let mut values = vec![0; len];
        self.decode_i8(0, &mut values);
        values
    }
}

impl SignedBlockDecoder for WordDecoder {
    fn decode_i8(&self, start: usize, out: &mut [i8]) {
        for (offset, value) in out.iter_mut().enumerate() {
            let index = start + offset;
            *value = -(((self.words[index >> 6] >> (index & 63)) & 1) as i8);
        }
        for &(index, value) in &self.overrides {
            if (start..start + out.len()).contains(&index) {
                out[index - start] = value;
            }
        }
    }

    fn decode_negated_binary_01_i8(
        &self,
        start: usize,
        out: &mut [i8],
    ) -> Option<Result<bool, AkitaError>> {
        if !self.direct {
            return None;
        }
        self.decode_i8(start, out);
        let mut any = 0u8;
        for value in out.iter_mut() {
            if !matches!(*value, -1 | 0) {
                return Some(Err(AkitaError::InvalidInput(
                    "negated-bit plane contains coefficient outside {-1, 0}".into(),
                )));
            }
            *value = -*value;
            any |= *value as u8;
        }
        Some(Ok(any == 0))
    }

    fn borrowed_negated_binary_u64(&self, start: usize, num_bits: usize) -> Option<&[u64]> {
        let end = start + num_bits;
        let touched = |index: usize| (start..end).contains(&index);
        if !start.is_multiple_of(64)
            || !num_bits.is_multiple_of(64)
            || (start / RING..end.div_ceil(RING)).any(|ring| self.declined.contains(&ring))
            || self.overrides.iter().any(|&(index, _)| touched(index))
        {
            return None;
        }
        self.words.get(start / 64..end / 64)
    }
}

/// A decoder that lends nothing.
struct TableDecoder(Vec<i8>);

impl SignedBlockDecoder for TableDecoder {
    fn decode_i8(&self, start: usize, out: &mut [i8]) {
        out.copy_from_slice(&self.0[start..start + out.len()]);
    }
}

fn tables() -> SubringCoefficientPackingTables<X> {
    let geometry = SubringCoefficientPackingGeometry::try_new(2, RING, RING / 8).unwrap();
    let point = (0..VARS)
        .map(|index| X::from_base_fn(|part| B::from_u64((11 + 7 * index + 3 * part) as u64)))
        .collect::<Vec<_>>();
    PreparedSubringCoefficientPackingPoint::new(
        geometry,
        BasisMode::Lagrange,
        RINGS,
        PER_BLOCK,
        VARS,
        &point,
    )
    .and_then(SubringCoefficientPackingTables::new)
    .unwrap()
}

/// The general kernel's partials of an eight-bit table.
fn general(values: &[i8], weights: &Weights<'_>) -> Vec<B> {
    let (storage, len) = (I8Slice(values), values.len());
    let source = SignedBlockDigits::<B, _, RING>::new(storage, VARS, len, None, None).unwrap();
    seam_packing_partials::<B, X, _, RING>(&source, len, VARS, weights).unwrap()
}

/// The partials the opening chooses for `decoder`, with the rings the packed
/// kernel served and how many of them it decoded, or `None` when the unpacked
/// kernel served the opening.
fn chosen(
    decoder: WordDecoder,
    len: usize,
    weights: &Weights<'_>,
) -> (Vec<B>, Option<(usize, usize)>) {
    let poly = SignedBlockPoly::decoded_i8(Arc::new(decoder), len, VARS).unwrap();
    let (min, max) = poly.blocks().extrema();
    assert!(min >= -1 && max <= 0);
    take_last_stride8_fill();
    let partials = bit_packing_partials::<B, X, RING>(poly.blocks(), weights)
        .expect("cached extrema choose the bit kernel")
        .unwrap();
    (partials, take_last_stride8_fill())
}

/// What the opening gave before the packed kernel: the same coefficients
/// from a decoder that lends nothing.
fn unpacked(values: Vec<i8>, weights: &Weights<'_>) -> Vec<B> {
    let len = values.len();
    let poly = SignedBlockPoly::decoded_i8(Arc::new(TableDecoder(values)), len, VARS).unwrap();
    poly.blocks().extrema();
    take_last_stride8_fill();
    let partials = bit_packing_partials::<B, X, RING>(poly.blocks(), weights)
        .expect("cached extrema choose the bit kernel")
        .unwrap();
    assert_eq!(take_last_stride8_fill(), None);
    partials
}

#[test]
fn lent_rings_take_the_packed_kernel_and_match_the_general_kernel() {
    let tables = tables();
    let weights = FusedPackingWeights::new(&tables).unwrap();
    for direct in [false, true] {
        let decoder = WordDecoder {
            direct,
            ..WordDecoder::new(3)
        };
        let values = decoder.values(FULL);
        let (got, served) = chosen(decoder, FULL, &weights);
        assert_eq!(served, Some((RINGS, 0)));
        assert_eq!(got, general(&values, &weights));
        assert_eq!(got, unpacked(values, &weights));
    }
}

/// The decoder's contract lets it decline any range. An interior ring that
/// it declines is decoded, as every ring was before the packed kernel.
#[test]
fn a_declined_interior_ring_is_decoded_with_the_same_partials() {
    let tables = tables();
    let weights = FusedPackingWeights::new(&tables).unwrap();
    for (direct, declined) in [(false, vec![17]), (true, vec![5, 6, 30]), (false, vec![35])] {
        let holes = declined.len();
        let decoder = WordDecoder {
            direct,
            declined,
            ..WordDecoder::new(5)
        };
        let values = decoder.values(FULL);
        let (got, served) = chosen(decoder, FULL, &weights);
        assert_eq!(served, Some((RINGS, holes)));
        assert_eq!(got, general(&values, &weights));
        assert_eq!(got, unpacked(values, &weights));
    }
}

/// A last ring that is not stored whole is never lent. Its stored
/// coefficients are decoded and the rest are zero.
#[test]
fn a_partial_final_ring_is_decoded_with_the_same_partials() {
    let tables = tables();
    let weights = FusedPackingWeights::new(&tables).unwrap();
    for (direct, len, decoded) in [
        (false, FULL - 5, 1),
        (true, FULL - RING + 64, 1),
        (true, FULL - RING, 1),
        (false, FULL - 2 * RING - 1, 3),
    ] {
        let decoder = WordDecoder {
            direct,
            ..WordDecoder::new(7)
        };
        let values = decoder.values(len);
        let (got, served) = chosen(decoder, len, &weights);
        assert_eq!(served, Some((RINGS, decoded)));
        assert_eq!(got, general(&values, &weights));
        assert_eq!(got, unpacked(values, &weights));
    }
}

/// A ring with an overridden coefficient is not lent; the override is read.
#[test]
fn overridden_rings_are_decoded_with_the_same_partials() {
    let tables = tables();
    let weights = FusedPackingWeights::new(&tables).unwrap();
    for direct in [false, true] {
        let mut decoder = WordDecoder {
            direct,
            ..WordDecoder::new(9)
        };
        // One coefficient set and one cleared in ring 3, one set in the zero
        // ring, and the last coefficient of ring 20 flipped.
        let flat = decoder.values(FULL);
        let set = (3 * RING..4 * RING).find(|&i| flat[i] == 0).unwrap();
        let cleared = (3 * RING..4 * RING).find(|&i| flat[i] == -1).unwrap();
        let last = 21 * RING - 1;
        decoder.overrides = vec![
            (set, -1),
            (cleared, 0),
            (RING + 700, -1),
            (last, -1 - flat[last]),
        ];
        let values = decoder.values(FULL);
        assert_ne!(values, flat);
        let (got, served) = chosen(decoder, FULL, &weights);
        assert_eq!(served, Some((RINGS, 3)));
        assert_eq!(got, general(&values, &weights));
        assert_eq!(got, unpacked(values, &weights));
    }
}

/// An override outside `{-1, 0}` under extrema that claim negated bits is
/// refused by the packed kernel as it is by the unpacked one.
#[test]
fn a_non_bit_in_a_decoded_ring_is_refused() {
    let tables = tables();
    let weights = FusedPackingWeights::new(&tables).unwrap();
    let cache = OnceLock::from((-1i64, 0i64));
    for direct in [false, true] {
        for stray in [1i8, -2, 2, 127, i8::MIN] {
            let decoder = WordDecoder {
                direct,
                overrides: vec![(12 * RING + 7, stray)],
                ..WordDecoder::new(13)
            };
            let mut blocks = SignedBlocks::decoded_i8(&decoder, FULL, VARS).unwrap();
            blocks.extrema = Some(&cache);
            let got = bit_packing_partials::<B, X, RING>(blocks, &weights).unwrap();
            assert!(matches!(got, Err(AkitaError::InvalidInput(_))));

            let table = TableDecoder(decoder.values(FULL));
            let mut blocks = SignedBlocks::decoded_i8(&table, FULL, VARS).unwrap();
            blocks.extrema = Some(&cache);
            let got = bit_packing_partials::<B, X, RING>(blocks, &weights).unwrap();
            assert!(matches!(got, Err(AkitaError::InvalidInput(_))));
        }
    }
}

/// A source whose first ring is not lent keeps the unpacked kernel.
#[test]
fn a_declined_first_ring_keeps_the_unpacked_kernel() {
    let tables = tables();
    let weights = FusedPackingWeights::new(&tables).unwrap();
    let decoder = WordDecoder {
        declined: vec![0],
        ..WordDecoder::new(15)
    };
    let values = decoder.values(FULL);
    let (got, served) = chosen(decoder, FULL, &weights);
    assert_eq!(served, None);
    assert_eq!(got, general(&values, &weights));
}
