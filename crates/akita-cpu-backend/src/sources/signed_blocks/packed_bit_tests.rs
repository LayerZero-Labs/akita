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
use std::cell::Cell;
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

/// The largest width the packed kernel serves, at exactly eight blocks.
const WIDE: usize = 2048;
const WIDE_RINGS: usize = 8 * WIDE;
const WIDE_VARS: usize = 24;
const WIDE_FULL: usize = WIDE_RINGS * RING;
const _: () = assert!(WIDE_FULL == 1 << WIDE_VARS);

thread_local! {
    /// How often the last batch packed on this thread built the packed
    /// kernel's position tables, and how many of its openings that kernel
    /// served.
    static LAST_BATCH: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
}

/// Called by the batch kernel when it has packed a batch.
pub(super) fn record_batch(builds_and_reads: (usize, usize)) {
    LAST_BATCH.with(|last| last.set(Some(builds_and_reads)));
}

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
        Self::with_len(seed, FULL)
    }

    /// A decoder of `len` coefficients, a multiple of 64.
    fn with_len(seed: u64, len: usize) -> Self {
        let mut state = seed;
        let words = (0..len / 64)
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
    tables_at(RINGS, PER_BLOCK, VARS)
}

/// Tables for `rings` live rings in blocks of `per_block` under `vars`
/// variables.
fn tables_at(rings: usize, per_block: usize, vars: usize) -> SubringCoefficientPackingTables<X> {
    let geometry = SubringCoefficientPackingGeometry::try_new(2, RING, RING / 8).unwrap();
    let point = (0..vars)
        .map(|index| X::from_base_fn(|part| B::from_u64((11 + 7 * index + 3 * part) as u64)))
        .collect::<Vec<_>>();
    PreparedSubringCoefficientPackingPoint::new(
        geometry,
        BasisMode::Lagrange,
        rings,
        per_block,
        vars,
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
    unpacked_at(values, VARS, weights)
}

/// [`unpacked`] under `vars` variables.
fn unpacked_at(values: Vec<i8>, vars: usize, weights: &Weights<'_>) -> Vec<B> {
    let len = values.len();
    let poly = SignedBlockPoly::decoded_i8(Arc::new(TableDecoder(values)), len, vars).unwrap();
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

/// The batch kernel's partials of `sources`, with how often the batch built
/// the packed kernel's position tables and how many openings that kernel
/// served.
fn batch(
    sources: Vec<SignedBlocks<'_>>,
    tables: &SubringCoefficientPackingTables<X>,
) -> (Vec<SubringCoefficientPackingPartials<B>>, (usize, usize)) {
    let backend = CpuBackend::<B, X>::for_arithmetic_tests();
    LAST_BATCH.with(Cell::take);
    let partials =
        SubringCoefficientPackingBatchKernel::<_, B, X, RING>::coefficient_packing_partials_batch(
            &backend,
            None,
            sources,
            SubringCoefficientPackingPlan { tables },
        )
        .unwrap();
    let counts = LAST_BATCH.with(Cell::take);
    (partials, counts.expect("the batch kernel packed a batch"))
}

/// A batch packs up to 16 polynomials at the same time. Sixteen polynomials
/// that the packed kernel serves, at its largest width, are packed from one
/// set of position tables, built once, and each has the partials the
/// unpacked kernel gives. Each source keeps its own choice: rings it
/// declines or overrides are decoded, and a batch that also holds sources
/// the packed kernel does not serve still builds one set.
#[test]
fn a_batch_at_the_largest_width_builds_its_position_tables_once() {
    let tables = tables_at(WIDE_RINGS, WIDE, WIDE_VARS);
    let geometry = tables.point().geometry();
    let weights = FusedPackingWeights::new(&tables).unwrap();
    let decoders = [
        WordDecoder::with_len(21, WIDE_FULL),
        WordDecoder {
            direct: true,
            declined: vec![5, 4000, WIDE_RINGS - 1],
            ..WordDecoder::with_len(22, WIDE_FULL)
        },
        WordDecoder {
            overrides: vec![(9 * RING + 1, -1), (WIDE_FULL - RING, 0)],
            ..WordDecoder::with_len(23, WIDE_FULL)
        },
    ];
    // Each decoder whole, and the first one with its last ring not stored
    // and the ring before it not stored whole.
    let short = WIDE_FULL - RING - 5;
    let cases = [(0, WIDE_FULL), (1, WIDE_FULL), (2, WIDE_FULL), (0, short)];
    let expected: Vec<Vec<B>> = cases
        .iter()
        .map(|&(decoder, len)| unpacked_at(decoders[decoder].values(len), WIDE_VARS, &weights))
        .collect();
    assert_eq!(weights.stride8_table_builds_and_reads(), (0, 0));
    let partials = |coordinates: &[B]| {
        SubringCoefficientPackingPartials::new(geometry, WIDE_RINGS / WIDE, coordinates.to_vec())
            .unwrap()
    };
    let negated_bits = OnceLock::from((-1i64, 0i64));
    let source = |case: usize| {
        let (decoder, len) = cases[case % cases.len()];
        let mut blocks = SignedBlocks::decoded_i8(&decoders[decoder], len, WIDE_VARS).unwrap();
        blocks.extrema = Some(&negated_bits);
        blocks
    };

    let sources: Vec<_> = (0..PACKING_BATCH_WINDOW).map(source).collect();
    let (got, counts) = batch(sources, &tables);
    assert_eq!(counts, (1, PACKING_BATCH_WINDOW));
    for (index, got) in got.iter().enumerate() {
        assert_eq!(*got, partials(&expected[index % cases.len()]), "{index}");
    }

    // The same sixteen among three sources the packed kernel does not
    // serve: one that declines its first ring, one of zeros and one of
    // bits. The bits are the first decoder's coefficients negated, so
    // their partials are the negated partials of that decoder.
    let first_declined = WordDecoder {
        declined: vec![0],
        ..decoders[0].clone()
    };
    let zeros = WordDecoder {
        words: vec![0; WIDE_FULL / 64],
        ..WordDecoder::default()
    };
    let bits = decoders[0].values(WIDE_FULL).iter().map(|v| -v).collect();
    let bits = SignedBlockPoly::i8(bits, WIDE_VARS).unwrap();
    assert_eq!(bits.blocks().extrema(), (0, 1));
    let all_zero = OnceLock::from((0i64, 0i64));
    let mut others = [&first_declined, &zeros]
        .map(|decoder| SignedBlocks::decoded_i8(decoder, WIDE_FULL, WIDE_VARS).unwrap());
    others[0].extrema = Some(&negated_bits);
    others[1].extrema = Some(&all_zero);
    let mut sources = vec![others[0]];
    sources.extend((0..7).map(source));
    sources.push(others[1]);
    sources.extend((7..PACKING_BATCH_WINDOW).map(source));
    sources.push(bits.blocks());
    let (got, counts) = batch(sources, &tables);
    assert_eq!(got.len(), PACKING_BATCH_WINDOW + 3);
    assert_eq!(counts, (1, PACKING_BATCH_WINDOW));
    let negated: Vec<B> = expected[0].iter().map(|&v| -v).collect();
    let zero = vec![B::from_u64(0); expected[0].len()];
    let mut served = (0..PACKING_BATCH_WINDOW).map(|case| &expected[case % cases.len()]);
    for (index, got) in got.iter().enumerate() {
        let expected = match index {
            0 => &expected[0],
            8 => &zero,
            18 => &negated,
            _ => served.next().unwrap(),
        };
        assert_eq!(*got, partials(expected), "{index}");
    }
}
