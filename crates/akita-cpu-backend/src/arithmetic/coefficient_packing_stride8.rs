//! Stride-eight bit packing at ring degree 1024, read from packed ring words.
//!
//! With an embedding stride of eight, the eight coefficients of one subring
//! index are one byte of the ring's packed bits. That byte selects a subset
//! of the position's eight fused weights, so a ring adds one tabulated subset
//! sum per subring index and no coefficient is unpacked to a byte first.

use super::{subset_sums, zero_vec, AkitaError, FusedPackingWeights, BIT_STRIDE};
use crate::opaque::SubringCoefficientPackingPlan;
use akita_types::FpExtEncoding;
use jolt_field::solinas::parallel::*;
use jolt_field::{CanonicalEncoding, Ext2, ExtField, Field, Prime64Offset59, Ring};
use std::sync::OnceLock;

type Base = Prime64Offset59;
type Weight = Ext2<Base>;
/// Entry `b` holds the sum of the weights `j` of one position for which bit
/// `j` of `b` is set: both canonical coordinates, each as two 32-bit pieces.
type Table = [[u32; 4]; 256];
type Sum = [u64; 4];

const RING: usize = 1024;
const STRIDE: usize = 8;
const SUBRING: usize = RING / STRIDE;
const RING_WORDS: usize = RING / 64;
const BLOCK_LEN: usize = 2 * SUBRING;
/// Blocks that share one pass over the position tables.
const BLOCK_TILE: usize = 4;
/// Fewer live blocks do not repay the tables.
const MIN_BLOCKS: usize = 8;
/// Each output piece sums at most this many 32-bit table pieces, so it stays
/// below `2^43`. The tables of a weight set take 4 KiB per position, 8 MiB
/// at most.
const MAX_WIDTH: usize = 2048;

fn position_table(weights: &[Weight; STRIDE]) -> Table {
    let (groups, _) = weights.as_chunks::<BIT_STRIDE>();
    let low = subset_sums(&groups[0]);
    let high = subset_sums(&groups[1]);
    std::array::from_fn(|index| {
        let sum = low[index & 15] + high[index >> 4];
        let a = sum.c0().to_canonical_u64();
        let b = sum.c1().to_canonical_u64();
        [a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32]
    })
}

/// The position tables of one weight set.
///
/// The first opening this kernel serves builds them and every later opening
/// of the same weights reads them. The openings of a batch share their
/// weights and are packed several at a time, so the batch holds one set of
/// tables, not one set for each opening in flight.
#[derive(Default)]
pub(crate) struct PositionTables {
    cell: OnceLock<Result<Vec<Table>, AkitaError>>,
    /// How often the tables were built and how often they were asked for.
    #[cfg(test)]
    counts: [std::sync::atomic::AtomicUsize; 2],
}

impl PositionTables {
    /// The tables of `weights`, built on the first call. Every call must
    /// pass the weights this value is kept beside.
    ///
    /// The first caller holds the cell while it builds, and the build stays
    /// on its thread. Had it a parallel loop, a pool worker waiting on that
    /// loop could take up another opening of the same batch, which would
    /// then wait on the cell its own thread holds.
    fn get<F, E>(&self, weights: &[E]) -> Result<&[Table], AkitaError>
    where
        F: Field + CanonicalEncoding,
        E: FpExtEncoding<F>,
    {
        #[cfg(test)]
        self.counts[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.cell
            .get_or_init(|| {
                #[cfg(test)]
                self.counts[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                build_tables::<F, E>(weights)
            })
            .as_deref()
            .map_err(AkitaError::clone)
    }

    /// Test hook: how many times the tables were built, and how many
    /// openings asked for them.
    #[cfg(test)]
    pub(crate) fn builds_and_reads(&self) -> (usize, usize) {
        let [builds, reads] = &self.counts;
        let order = std::sync::atomic::Ordering::Relaxed;
        (builds.load(order), reads.load(order))
    }
}

fn build_tables<F, E>(weights: &[E]) -> Result<Vec<Table>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: FpExtEncoding<F>,
{
    let (positions, _) = weights.as_chunks::<STRIDE>();
    let mut tables = Vec::new();
    tables.try_reserve_exact(positions.len()).map_err(|_| {
        AkitaError::InvalidInput("coefficient-packing position table allocation failed".into())
    })?;
    // Only additions follow, so the two base coordinates of a weight are
    // summed independently in their canonical form.
    let read = |v: &F| {
        let mut bytes = [0; 8];
        v.to_bytes_le(&mut bytes);
        Base::from_u64(u64::from_le_bytes(bytes))
    };
    let zero = Weight::new(Base::from_u64(0), Base::from_u64(0));
    for position in positions {
        let mut canonical = [zero; STRIDE];
        for (canonical, weight) in canonical.iter_mut().zip(position) {
            let [a, b] = weight.ext_coords() else {
                return Err(AkitaError::InvalidSetup(
                    "coefficient-packing extension encoding width mismatch".into(),
                ));
            };
            *canonical = Weight::new(read(a), read(b));
        }
        tables.push(position_table(&canonical));
    }
    Ok(tables)
}

/// Add the table entries selected by the bytes of one ring. Byte `k` of the
/// ring's little-endian words holds the eight coefficients of subring index
/// `k`.
#[inline]
fn add_ring_portable(words: &[u64; RING_WORDS], table: &Table, sums: &mut [Sum; SUBRING]) {
    for (word, sums) in words.iter().zip(sums.chunks_exact_mut(8)) {
        if *word == 0 {
            continue;
        }
        for (acc, byte) in sums.iter_mut().zip(word.to_le_bytes()) {
            for (piece, addend) in acc.iter_mut().zip(table[usize::from(byte)]) {
                *piece += u64::from(addend);
            }
        }
    }
}

/// [`add_ring_portable`] with the four pieces of an entry added in two
/// widening vector steps.
///
/// # Safety
///
/// The CPU must have NEON.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn add_ring_neon(words: &[u64; RING_WORDS], table: &Table, sums: &mut [Sum; SUBRING]) {
    use std::arch::aarch64::*;

    for (word, sums) in words.iter().zip(sums.chunks_exact_mut(8)) {
        if *word == 0 {
            continue;
        }
        for (acc, byte) in sums.iter_mut().zip(word.to_le_bytes()) {
            // A byte indexes one of the 256 entries. An entry is four `u32`
            // and a sum is four `u64`, read and written as two pairs.
            let term = vld1q_u32(table[usize::from(byte)].as_ptr());
            let ptr = acc.as_mut_ptr();
            vst1q_u64(ptr, vaddw_u32(vld1q_u64(ptr), vget_low_u32(term)));
            vst1q_u64(ptr.add(2), vaddw_high_u32(vld1q_u64(ptr.add(2)), term));
        }
    }
}

/// The packed words of a ring of coefficients that are all 0 or 1.
fn pack_bits<const D: usize>(ring: &[i8; D]) -> Result<[u64; RING_WORDS], AkitaError> {
    let mut words = [0u64; RING_WORDS];
    let mut seen = 0u8;
    for (word, cells) in words.iter_mut().zip(ring.chunks_exact(64)) {
        for (bit, &cell) in cells.iter().enumerate() {
            seen |= cell as u8;
            *word |= u64::from(cell as u8 & 1) << bit;
        }
    }
    if seen > 1 {
        return Err(AkitaError::InvalidInput(
            "bit coefficient packing met a coefficient other than 0 or 1".into(),
        ));
    }
    Ok(words)
}

/// The shape of an opening this kernel serves.
struct Shape {
    width: usize,
    num_blocks: usize,
    live_positions: usize,
}

fn shape<F, E, const D: usize>(
    fused_weights: &FusedPackingWeights<'_, E>,
    source_num_vars: usize,
) -> Option<Shape>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F>,
{
    let plan = SubringCoefficientPackingPlan {
        tables: fused_weights.tables(),
    };
    plan.validate::<D>(source_num_vars).ok()?;
    let point = plan.tables.point();
    let geometry = point.geometry();
    let width = point.num_positions_per_block();
    let serves = D == RING
        && geometry.subring_embedding_stride() == STRIDE
        && geometry.challenge_subring_dimension() == SUBRING
        && geometry.extension_degree() == 2
        && E::DEGREE == 2
        && geometry.partial_base_field_width() == BLOCK_LEN
        && std::any::TypeId::of::<F>() == std::any::TypeId::of::<Base>()
        && point.num_live_blocks() >= MIN_BLOCKS
        && (1..=MAX_WIDTH).contains(&width)
        && point.num_live_positions() != 0
        && fused_weights.values().len() == width * STRIDE;
    serves.then(|| Shape {
        width,
        num_blocks: point.num_live_blocks(),
        live_positions: point.num_live_positions(),
    })
}

/// Canonical partials of a source whose coefficients are all 0 or 1, at ring
/// degree 1024 and embedding stride eight over the 64-bit prime field with a
/// quadratic extension, or `None` when the opening has another shape or the
/// source lends no packed words for its first ring. On `None` the caller
/// uses [`super::bit_coefficient_packing_partials`], whose result this kernel
/// equals.
///
/// `ring_words_at(position)` lends the 16 packed words of one ring, bit `i`
/// of the ring being coefficient `i`, or `None`. A source may decline any
/// ring. A ring it declines, or lends at another length, is read through
/// `ring_at(position)`, the zero-extended coefficients of that ring, exactly
/// as the unpacked kernel reads it.
///
/// # Errors
///
/// An error of `ring_at` is returned. A ring from `ring_at` that holds a
/// coefficient other than 0 or 1 is rejected with
/// [`AkitaError::InvalidInput`].
pub(crate) fn bit_coefficient_packing_partials_stride8<'a, F, E, const D: usize>(
    fused_weights: &FusedPackingWeights<'_, E>,
    source_num_vars: usize,
    ring_words_at: impl Fn(usize) -> Option<&'a [u64]> + Sync,
    ring_at: impl Fn(usize) -> Result<[i8; D], AkitaError> + Sync,
) -> Option<Result<Vec<F>, AkitaError>>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F> + FpExtEncoding<F>,
{
    let shape = shape::<F, E, D>(fused_weights, source_num_vars)?;
    ring_words_at(0)?;
    let tables = &fused_weights.stride8_tables;
    let weights = fused_weights.values();
    Some(fill(weights, tables, &shape, ring_words_at, ring_at))
}

#[tracing::instrument(skip_all, name = "coefficient_packing_bit_partials")]
fn fill<'a, F, E, const D: usize>(
    weights: &[E],
    tables: &PositionTables,
    shape: &Shape,
    ring_words_at: impl Fn(usize) -> Option<&'a [u64]> + Sync,
    ring_at: impl Fn(usize) -> Result<[i8; D], AkitaError> + Sync,
) -> Result<Vec<F>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: FpExtEncoding<F>,
{
    let output_len = shape.num_blocks.checked_mul(BLOCK_LEN).ok_or_else(|| {
        AkitaError::InvalidInput("coefficient-packing output length overflow".into())
    })?;
    let tables = tables.get::<F, E>(weights)?;

    #[cfg(target_arch = "aarch64")]
    let neon = std::arch::is_aarch64_feature_detected!("neon");
    let add = |words: &[u64; RING_WORDS], table: &Table, sums: &mut [Sum; SUBRING]| {
        #[cfg(target_arch = "aarch64")]
        if neon {
            // SAFETY: NEON was detected.
            unsafe { add_ring_neon(words, table, sums) };
            return;
        }
        add_ring_portable(words, table, sums);
    };

    #[cfg(test)]
    let unpacked = std::sync::atomic::AtomicUsize::new(0);
    let mut output = zero_vec::<F>(output_len)?;
    cfg_chunks_mut!(output, BLOCK_TILE * BLOCK_LEN)
        .enumerate()
        .try_for_each(|(tile, out)| -> Result<(), AkitaError> {
            let mut sums = vec![[[0u64; 4]; SUBRING]; out.len() / BLOCK_LEN];
            // Use each 4 KiB table for up to four blocks while it is in L1.
            for (position, table) in tables.iter().enumerate() {
                for (block, sums) in sums.iter_mut().enumerate() {
                    let ring = (tile * BLOCK_TILE + block) * shape.width + position;
                    if ring >= shape.live_positions {
                        continue;
                    }
                    let lent = ring_words_at(ring)
                        .and_then(|words| <&[u64; RING_WORDS]>::try_from(words).ok());
                    match lent {
                        Some(words) => add(words, table, sums),
                        None => {
                            #[cfg(test)]
                            unpacked.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            add(&pack_bits(&ring_at(ring)?)?, table, sums);
                        }
                    }
                }
            }
            for (sums, dst) in sums.iter().zip(out.chunks_exact_mut(BLOCK_LEN)) {
                let (c0, c1) = dst.split_at_mut(SUBRING);
                let reduce = |lo, hi| F::from_u128(u128::from(lo) + (u128::from(hi) << 32));
                for ((&[a, b, c, d], x), y) in sums.iter().zip(c0).zip(c1) {
                    *x = reduce(a, b);
                    *y = reduce(c, d);
                }
            }
            Ok(())
        })?;
    #[cfg(test)]
    tests::LAST_FILL.with(|last| last.set(Some((shape.live_positions, unpacked.into_inner()))));
    Ok(output)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::super::bit_coefficient_packing_partials;
    use super::*;
    use crate::arithmetic::coefficient_packing_fold::coefficient_packing_partials;
    use akita_params::{BasisMode, SubringCoefficientPackingGeometry};
    use akita_types::{PreparedSubringCoefficientPackingPoint, SubringCoefficientPackingTables};
    use rand::{rngs::StdRng, RngCore, SeedableRng};
    use std::cell::Cell;
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    thread_local! {
        /// The rings of the last opening this kernel served on this thread
        /// and how many of them it read unpacked.
        pub(super) static LAST_FILL: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
    }

    /// Takes the record of the last opening served on this thread. `None`
    /// means that the kernel served no opening since the record was taken.
    pub(crate) fn take_last_fill() -> Option<(usize, usize)> {
        LAST_FILL.with(Cell::take)
    }

    type Tables = SubringCoefficientPackingTables<Weight>;
    type Rings = Vec<[u64; RING_WORDS]>;

    const WIDTH: usize = 16;
    /// Nine blocks, the last one three positions short.
    const LIVE: usize = 9 * WIDTH - 3;
    const VARS: usize = 18;

    /// The source arity of `live` rings of degree `D`.
    fn vars<const D: usize>(live: usize) -> usize {
        (D * live.next_power_of_two()).trailing_zeros() as usize
    }

    fn tables<const D: usize>(subring: usize, live: usize, width: usize, seed: u64) -> Tables {
        let mut rng = StdRng::seed_from_u64(seed);
        let point: Vec<Weight> = (0..vars::<D>(live))
            .map(|_| {
                Weight::new(
                    Base::from_u64(rng.next_u64()),
                    Base::from_u64(rng.next_u64()),
                )
            })
            .collect();
        let geometry = SubringCoefficientPackingGeometry::try_new(2, D, subring).unwrap();
        PreparedSubringCoefficientPackingPoint::new(
            geometry,
            BasisMode::Lagrange,
            live,
            width,
            vars::<D>(live),
            &point,
        )
        .and_then(SubringCoefficientPackingTables::new)
        .unwrap()
    }

    /// Pseudo-random rings with every seventh ring zero, one ring of ones and
    /// zero words inside the others.
    fn rings(count: usize, seed: u64) -> Rings {
        let mut rng = StdRng::seed_from_u64(seed);
        (0..count)
            .map(|ring| {
                std::array::from_fn(|word| match (ring % 7, word % 5) {
                    (0, _) => 0,
                    (3, _) if ring == 3 => u64::MAX,
                    (_, 4) => 0,
                    _ => rng.next_u64(),
                })
            })
            .collect()
    }

    fn unpack(words: &[u64; RING_WORDS]) -> [i8; RING] {
        std::array::from_fn(|i| ((words[i >> 6] >> (i & 63)) & 1) as i8)
    }

    /// The flat reference: every partial as a sum of field products.
    fn reference(rings: &Rings, tables: &Tables, width: usize) -> Vec<Base> {
        let source: Vec<Base> = rings.iter().flat_map(unpack).map(Base::from_i8).collect();
        coefficient_packing_partials::<Base, Weight>(
            tables.point().geometry(),
            rings.len(),
            width,
            &source,
            tables.position_weights(),
            tables.packing_weights(),
        )
        .unwrap()
    }

    /// A second reference that shares no table with the kernels: every set
    /// bit adds the product of its position weight and its packing weight to
    /// the sum of its block and subring index.
    fn streamed(rings: &Rings, tables: &Tables, width: usize) -> Vec<Base> {
        let zero = Weight::new(Base::from_u64(0), Base::from_u64(0));
        let (position, packing) = (tables.position_weights(), tables.packing_weights());
        let mut blocks = vec![[zero; SUBRING]; rings.len().div_ceil(width)];
        for (ring, words) in rings.iter().enumerate() {
            let sums = &mut blocks[ring / width];
            for bit in (0..RING).filter(|bit| (words[bit >> 6] >> (bit & 63)) & 1 == 1) {
                sums[bit / STRIDE] += position[ring % width] * packing[bit % STRIDE];
            }
        }
        let mut partials = Vec::with_capacity(blocks.len() * BLOCK_LEN);
        for sums in &blocks {
            partials.extend(sums.iter().map(Weight::c0));
            partials.extend(sums.iter().map(Weight::c1));
        }
        partials
    }

    /// Runs `run` on a pool of `threads` workers of its own when the crate
    /// has its pool, and on the calling thread otherwise.
    fn on_workers<R: Send>(threads: usize, run: impl FnOnce() -> R + Send) -> R {
        #[cfg(feature = "parallel")]
        {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
            pool.build().unwrap().install(run)
        }
        #[cfg(not(feature = "parallel"))]
        {
            let _ = threads;
            run()
        }
    }

    fn declined() -> AkitaError {
        AkitaError::Internal("a lent ring was read unpacked".into())
    }

    #[test]
    fn lent_rings_match_the_reference_and_the_unpacked_kernel() {
        let tables = tables::<RING>(SUBRING, LIVE, WIDTH, 0x5781_0240);
        let weights = FusedPackingWeights::new(&tables).unwrap();
        let rings = rings(LIVE, 11);
        take_last_fill();
        let got = bit_coefficient_packing_partials_stride8::<Base, Weight, RING>(
            &weights,
            VARS,
            |ring| rings.get(ring).map(|words| words.as_slice()),
            |_| Err(declined()),
        )
        .expect("the kernel serves this shape")
        .unwrap();
        assert_eq!(take_last_fill(), Some((LIVE, 0)));
        assert_eq!(got, reference(&rings, &tables, WIDTH));
        assert_eq!(got, streamed(&rings, &tables, WIDTH));
        // A second opening under the same weights reads the tables the
        // first one built.
        assert_eq!(weights.stride8_table_builds_and_reads(), (1, 1));
        let again = bit_coefficient_packing_partials_stride8::<Base, Weight, RING>(
            &weights,
            VARS,
            |ring| rings.get(ring).map(|words| words.as_slice()),
            |_| Err(declined()),
        )
        .expect("the kernel serves this shape")
        .unwrap();
        assert_eq!(again, got);
        assert_eq!(weights.stride8_table_builds_and_reads(), (1, 2));
        let unpacked =
            bit_coefficient_packing_partials::<Base, Weight, RING>(&weights, VARS, |ring| {
                Ok(unpack(&rings[ring]))
            })
            .unwrap();
        assert_eq!(got, unpacked);
    }

    /// A source may decline any ring. An interior ring, the first ring of a
    /// block, the last live ring and a ring lent at another length are read
    /// unpacked, and no other ring is.
    #[test]
    fn declined_rings_are_read_unpacked_with_the_same_partials() {
        let tables = tables::<RING>(SUBRING, LIVE, WIDTH, 0x5781_0241);
        let weights = FusedPackingWeights::new(&tables).unwrap();
        let rings = rings(LIVE, 13);
        let holes = [37, 5 * WIDTH, LIVE - 1];
        let short = 50;
        take_last_fill();
        let got = bit_coefficient_packing_partials_stride8::<Base, Weight, RING>(
            &weights,
            VARS,
            |ring| {
                if holes.contains(&ring) {
                    None
                } else if ring == short {
                    Some(&rings[ring][..RING_WORDS - 1])
                } else {
                    Some(rings[ring].as_slice())
                }
            },
            |ring| {
                if holes.contains(&ring) || ring == short {
                    Ok(unpack(&rings[ring]))
                } else {
                    Err(declined())
                }
            },
        )
        .expect("the kernel serves this shape")
        .unwrap();
        assert_eq!(take_last_fill(), Some((LIVE, holes.len() + 1)));
        assert_eq!(got, reference(&rings, &tables, WIDTH));
    }

    #[test]
    fn a_declined_ring_that_fails_or_holds_a_non_bit_is_refused() {
        let tables = tables::<RING>(SUBRING, LIVE, WIDTH, 0x5781_0242);
        let weights = FusedPackingWeights::new(&tables).unwrap();
        let rings = rings(LIVE, 17);
        for stray in [2i8, -1, i8::MIN] {
            let got = bit_coefficient_packing_partials_stride8::<Base, Weight, RING>(
                &weights,
                VARS,
                |ring| (ring != 70).then(|| rings[ring].as_slice()),
                |ring| {
                    let mut cells = unpack(&rings[ring]);
                    cells[RING - 1] = stray;
                    Ok(cells)
                },
            )
            .expect("the kernel serves this shape");
            assert!(matches!(got, Err(AkitaError::InvalidInput(_))));
        }
        let got = bit_coefficient_packing_partials_stride8::<Base, Weight, RING>(
            &weights,
            VARS,
            |ring| (ring != 70).then(|| rings[ring].as_slice()),
            |_| {
                Err(AkitaError::InvalidSize {
                    expected: 1,
                    actual: 2,
                })
            },
        )
        .expect("the kernel serves this shape");
        assert!(matches!(got, Err(AkitaError::InvalidSize { .. })));
    }

    /// Another shape, or a first ring that is not lent, leaves the opening to
    /// the unpacked kernel: no ring is read.
    #[test]
    fn other_shapes_and_a_declined_first_ring_are_not_served() {
        fn served<const D: usize>(subring: usize, live: usize, first_lent: bool) -> bool {
            served_at::<D>(subring, live, WIDTH, first_lent)
        }
        fn served_at<const D: usize>(
            subring: usize,
            live: usize,
            width: usize,
            first_lent: bool,
        ) -> bool {
            let tables = tables::<D>(subring, live, width, 1);
            let weights = FusedPackingWeights::new(&tables).unwrap();
            let words = [0u64; RING_WORDS];
            take_last_fill();
            let got = bit_coefficient_packing_partials_stride8::<Base, Weight, D>(
                &weights,
                vars::<D>(live),
                |ring| (first_lent || ring != 0).then_some(words.as_slice()),
                |_| Err(declined()),
            );
            assert_eq!(got.is_some(), take_last_fill().is_some());
            // An opening that is not served builds no tables.
            let count = usize::from(got.is_some());
            assert_eq!(weights.stride8_table_builds_and_reads(), (count, count));
            got.is_some()
        }
        assert_eq!(vars::<RING>(LIVE), VARS);
        assert!(served::<RING>(SUBRING, LIVE, true));
        // The first ring is not lent.
        assert!(!served::<RING>(SUBRING, LIVE, false));
        // Seven live blocks.
        assert!(!served::<RING>(SUBRING, 7 * WIDTH, true));
        // An embedding stride of four and of sixteen.
        assert!(!served::<RING>(256, LIVE, true));
        assert!(!served::<RING>(64, LIVE, true));
        // Ring degree 512 at an embedding stride of eight.
        assert!(!served::<512>(64, LIVE, true));
        // Exactly eight blocks at the largest width, and at twice that width.
        assert!(served_at::<RING>(SUBRING, 8 * MAX_WIDTH, MAX_WIDTH, true));
        assert!(!served_at::<RING>(
            SUBRING,
            16 * MAX_WIDTH,
            2 * MAX_WIDTH,
            true
        ));
    }

    /// Widths one, two and the largest, at exactly eight blocks and with a
    /// short ninth block, on one worker and on several. The source lends its
    /// first ring to the probe and never again, and declines its last ring:
    /// both are read unpacked and the partials are the streamed sums.
    #[test]
    fn widths_one_two_and_the_largest_match_the_streamed_sums() {
        for (width, live) in [
            (1, 8),
            (1, 9),
            (2, 16),
            (2, 17),
            (MAX_WIDTH, 8 * MAX_WIDTH),
            (MAX_WIDTH, 8 * MAX_WIDTH + 3),
        ] {
            let tables = tables::<RING>(SUBRING, live, width, 0x5781_0250 + live as u64);
            let rings = rings(live, 23);
            let expected = streamed(&rings, &tables, width);
            for threads in [1, 4] {
                let weights = FusedPackingWeights::new(&tables).unwrap();
                let (probes, decoded) = (AtomicUsize::new(0), AtomicUsize::new(0));
                let got = on_workers(threads, || {
                    bit_coefficient_packing_partials_stride8::<Base, Weight, RING>(
                        &weights,
                        vars::<RING>(live),
                        |ring| {
                            let lent = match ring {
                                0 => probes.fetch_add(1, Relaxed) == 0,
                                last => last != live - 1,
                            };
                            lent.then(|| rings[ring].as_slice())
                        },
                        |ring| {
                            assert!(ring == 0 || ring == live - 1);
                            decoded.fetch_add(1, Relaxed);
                            Ok(unpack(&rings[ring]))
                        },
                    )
                })
                .expect("the kernel serves this shape")
                .unwrap();
                let case = format!("width {width}, {live} rings, {threads} workers");
                assert_eq!(got, expected, "{case}");
                assert_eq!(probes.load(Relaxed), 2, "{case}");
                assert_eq!(decoded.load(Relaxed), 2, "{case}");
                assert_eq!(weights.stride8_table_builds_and_reads(), (1, 1), "{case}");
            }
        }
    }

    /// The largest width adds 2048 entries to one sum. With every piece of
    /// every entry close to `2^32` no piece overflows and the reduced sum is
    /// the field sum.
    #[test]
    fn sums_at_the_largest_width_match_the_field_sum() {
        let nearly_full = Weight::new(-Base::from_u64(1), -Base::from_u64(2));
        let table = position_table(&[nearly_full; STRIDE]);
        let words = [u64::MAX; RING_WORDS];
        let mut sums = [[0u64; 4]; SUBRING];
        for _ in 0..MAX_WIDTH {
            add_ring_portable(&words, &table, &mut sums);
        }
        let expected = nearly_full * Weight::from_u64((STRIDE * MAX_WIDTH) as u64);
        for [a, b, c, d] in sums {
            let reduce = |lo, hi| Base::from_u128(u128::from(lo) + (u128::from(hi) << 32));
            assert_eq!(Weight::new(reduce(a, b), reduce(c, d)), expected);
        }
    }

    #[test]
    fn packed_bits_round_trip_and_refuse_non_bits() {
        for words in rings(8, 19) {
            assert_eq!(pack_bits(&unpack(&words)).unwrap(), words);
        }
        for (cell, stray) in [(0, 2i8), (63, -1), (64, 3), (RING - 1, i8::MIN)] {
            let mut cells = [1i8; RING];
            cells[cell] = stray;
            assert!(matches!(
                pack_bits(&cells),
                Err(AkitaError::InvalidInput(_))
            ));
        }
    }

    /// The NEON adder against the portable one on the same tables and rings,
    /// from nonzero sums.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_adder_matches_the_portable_adder() {
        assert!(std::arch::is_aarch64_feature_detected!("neon"));
        let mut rng = StdRng::seed_from_u64(0x8a64);
        for trial in 0..64 {
            let table: Table = std::array::from_fn(|_| {
                std::array::from_fn(|_| match trial {
                    0 => u32::MAX,
                    _ => rng.next_u32(),
                })
            });
            let words: [u64; RING_WORDS] = std::array::from_fn(|word| match (trial, word % 4) {
                (0, _) => u64::MAX,
                (1, _) | (_, 3) => 0,
                _ => rng.next_u64(),
            });
            let start: [Sum; SUBRING] =
                std::array::from_fn(|_| std::array::from_fn(|_| rng.next_u64() >> 22));
            let (mut portable, mut neon) = (start, start);
            add_ring_portable(&words, &table, &mut portable);
            // SAFETY: NEON was detected above.
            unsafe { add_ring_neon(&words, &table, &mut neon) };
            assert_eq!(neon, portable, "trial {trial}");
        }
    }
}
