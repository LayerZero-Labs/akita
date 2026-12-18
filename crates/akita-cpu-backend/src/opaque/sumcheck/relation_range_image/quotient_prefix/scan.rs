//! Initial compact-witness scan and construction of the prefix round state.

use super::super::prefix_cache::PrefixBasis;
use super::*;

/// Maximum number of coefficient rounds served from the compact witness.
const MAX_PREFIX_ROUNDS: usize = 6;
const _: () = assert!(MAX_PREFIX_ROUNDS >= 2 && MAX_PREFIX_ROUNDS <= 7);

#[inline(always)]
fn quad_class<const DIGIT_BITS: usize>(quad: [i8; 4]) -> u16 {
    // Adding `b / 2` to a digit in `[-b / 2, b / 2)` flips the top bit of its
    // low `DIGIT_BITS` bits; two shift-merge steps then pack the four bytes.
    let bytes = u32::from_le_bytes(quad.map(|digit| digit as u8));
    let biased =
        (bytes & (((1 << DIGIT_BITS) - 1) * 0x0101_0101)) ^ ((1 << (DIGIT_BITS - 1)) * 0x0101_0101);
    let pairs =
        (biased | (biased >> (8 - DIGIT_BITS))) & (((1 << (2 * DIGIT_BITS)) - 1) * 0x0001_0001);
    ((pairs | (pairs >> (16 - 2 * DIGIT_BITS))) & ((1 << (4 * DIGIT_BITS)) - 1)) as u16
}

struct ScanLayout<'a, E: Field> {
    witness: PackedSignedDigitView<'a>,
    lane_weights: &'a [E],
    linear_terms: &'a PreparedProverLinearTerms<E>,
    /// First source-mass block of each linear source.
    source_blocks: &'a [usize],
    source_block_count: usize,
    eq_low: &'a [E],
    eq_high: &'a [E],
    tau2: E,
    b: usize,
    coeff_count: usize,
    class_count: usize,
    /// Per-class base-`2b - 1` digit code; empty when round 2 is not served.
    delta_code: &'a [i32],
    delta_offset: i32,
    delta_count: usize,
}

struct ScanTotals<E: Field> {
    alpha_mass: Vec<E>,
    source_mass: Vec<E>,
    even_histogram: Vec<E>,
    odd_histogram: Vec<E>,
    delta_histogram: Vec<E>,
}

impl<E: Field> ScanTotals<E> {
    fn merge(mut self, other: Self) -> Self {
        add_assign_all(&mut self.alpha_mass, &other.alpha_mass);
        add_assign_all(&mut self.source_mass, &other.source_mass);
        add_assign_all(&mut self.even_histogram, &other.even_histogram);
        add_assign_all(&mut self.odd_histogram, &other.odd_histogram);
        add_assign_all(&mut self.delta_histogram, &other.delta_histogram);
        self
    }
}

/// Scan the lanes whose quad classes `classes` receives.
///
/// With at least eight coefficients per lane, the round-2 pair of a quad is the
/// adjacent quad in the same lane, so even and odd quads get separate
/// histograms. With four coefficients the pair crosses lanes; only the mixed
/// histogram for the first two rounds exists, and the engine stops at round 1.
fn scan_lanes<E: Field + Unreduced + 'static, const DIGIT_BITS: usize>(
    layout: &ScanLayout<'_, E>,
    first_lane: usize,
    classes: &mut [u16],
) -> ScanTotals<E> {
    let coeff_count = layout.coeff_count;
    let quads_per_lane = coeff_count / 4;
    let split_pairs = quads_per_lane >= 2;
    let low_mask = layout.eq_low.len() - 1;
    let low_bits = layout.eq_low.len().trailing_zeros();
    let one_minus_tau2 = E::one() - layout.tau2;

    let mut alpha_mass = WideMass::<E>::new(1, coeff_count, layout.b);
    let mut source_mass = WideMass::<E>::new(layout.source_block_count, coeff_count, layout.b);
    let chunk_lanes = SCAN_CHUNK_LANES.min(alpha_mass.max_rows());
    let mut digits = vec![0i8; chunk_lanes * coeff_count];
    let mut alpha_rows = Vec::with_capacity(chunk_lanes);
    let mut source_rows = BlockRows::<E>::new(layout.source_block_count);
    let mut even_histogram = vec![E::zero(); layout.class_count];
    let mut odd_histogram = if split_pairs {
        vec![E::zero(); layout.class_count]
    } else {
        Vec::new()
    };
    let mut delta_histogram = vec![E::zero(); layout.delta_count];

    for (chunk, chunk_classes) in classes.chunks_mut(chunk_lanes * quads_per_lane).enumerate() {
        let chunk_first = first_lane + chunk * chunk_lanes;
        let lanes = chunk_classes.len() / quads_per_lane;
        let digits = &mut digits[..lanes * coeff_count];
        layout
            .witness
            .decode_range(chunk_first * coeff_count, digits)
            .expect("compact prefix lanes are in bounds");

        alpha_rows.clear();
        alpha_rows.extend(
            layout.lane_weights[chunk_first..chunk_first + lanes]
                .iter()
                .zip(0u32..)
                .map(|(&weight, row)| (weight, row)),
        );
        alpha_mass.add_rows(0, &alpha_rows, digits);
        for row in 0..lanes {
            layout.linear_terms.for_each_source_term(
                chunk_first + row,
                |factor, source_index, source_lane| {
                    source_rows.push(
                        layout.source_blocks[source_index] + source_lane,
                        factor,
                        row as u32,
                    );
                },
            );
        }
        source_rows.add_to(&mut source_mass, digits);

        for ((local_lane, lane_classes), lane_digits) in chunk_classes
            .chunks_exact_mut(quads_per_lane)
            .enumerate()
            .zip(digits.chunks_exact(coeff_count))
        {
            let lane = chunk_first + local_lane;
            for (class, &quad) in lane_classes.iter_mut().zip(lane_digits.as_chunks::<4>().0) {
                *class = quad_class::<DIGIT_BITS>(quad);
            }

            if split_pairs {
                let first_pair = lane * (quads_per_lane / 2);
                for (pair_offset, pair) in lane_classes.chunks_exact(2).enumerate() {
                    let pair_index = first_pair + pair_offset;
                    let weight = layout.eq_low[pair_index & low_mask]
                        * layout.eq_high[pair_index >> low_bits];
                    let (even, odd) = (usize::from(pair[0]), usize::from(pair[1]));
                    even_histogram[even] += weight;
                    odd_histogram[odd] += weight;
                    if !delta_histogram.is_empty() {
                        let delta =
                            layout.delta_code[odd] - layout.delta_code[even] + layout.delta_offset;
                        delta_histogram[delta as usize] += weight;
                    }
                }
            } else {
                let pair_index = lane >> 1;
                let side = if lane & 1 == 0 {
                    one_minus_tau2
                } else {
                    layout.tau2
                };
                let weight = side
                    * layout.eq_low[pair_index & low_mask]
                    * layout.eq_high[pair_index >> low_bits];
                even_histogram[usize::from(lane_classes[0])] += weight;
            }
        }
    }

    ScanTotals {
        alpha_mass: alpha_mass.finish(),
        source_mass: source_mass.finish(),
        even_histogram,
        odd_histogram,
        delta_histogram,
    }
}

impl<E: Field + Ring + Unreduced> CompactQuotientPrefix<E> {
    /// Scan the compact witness, or return `None` when its geometry or digit
    /// range is outside the engine's domain.
    #[allow(clippy::too_many_arguments)]
    #[tracing::instrument(skip_all, name = "CompactQuotientPrefix::new")]
    pub(in super::super) fn new(
        witness: &PackedSignedDigits,
        lane_weights: &[E],
        linear_terms: &PreparedProverLinearTerms<E>,
        split_eq: &GruenSplitEq<E>,
        stage1_point: &[E],
        batching_coeff: E,
        b: usize,
        live_lane_count: usize,
        coefficient_bits: usize,
        prefix_device: Option<PrefixDeviceFactory<E>>,
    ) -> Result<Option<Self>, AkitaError>
    where
        E: 'static,
    {
        let (basis, digit_bits) = match b {
            4 => (PrefixBasis::B4, 2),
            8 => (PrefixBasis::B8, 3),
            16 => (PrefixBasis::B16, 4),
            _ => return Ok(None), // Other bases use the ordinary coefficient-round path.
        };
        if coefficient_bits < 2
            || stage1_point.len() < 3
            || !witness.bounds().fits_balanced_log_basis(digit_bits as u32)
            || matches!(linear_terms.lane_weights, PreparedLaneWeights::Dense(_))
            || lane_weights.len() < live_lane_count
            || witness.len() != live_lane_count << coefficient_bits
        {
            return Ok(None); // Unsupported geometry uses the ordinary coefficient-round path.
        }
        // The optimization needs equality tables after two prefix folds.
        let Some((eq_low, eq_high)) = split_eq.remaining_eq_tables_after(2) else {
            return Ok(None);
        };
        let last_round = coefficient_bits.min(MAX_PREFIX_ROUNDS) - 1;
        let coeff_count = 1usize << coefficient_bits;
        let quads_per_lane = coeff_count / 4;
        let class_count = 1usize << (4 * digit_bits);

        let source_blocks = linear_terms
            .sources
            .iter()
            .scan(0usize, |block, source| {
                let start = *block;
                *block += source.lane_count;
                Some(start)
            })
            .collect::<Vec<_>>();
        let source_block_count = linear_terms
            .sources
            .iter()
            .map(|source| source.lane_count)
            .sum();
        let split_source_mass = |source_mass: &[E]| -> Vec<Vec<E>> {
            source_blocks
                .iter()
                .zip(&linear_terms.sources)
                .map(|(&block, source)| {
                    source_mass[block * coeff_count..(block + source.lane_count) * coeff_count]
                        .to_vec()
                })
                .collect()
        };

        let mut device = match prefix_device {
            Some(factory) if b == 8 && witness.bit_width() == 3 && last_round == 5 => {
                factory(witness.device_backing(), witness.len(), coefficient_bits)?
            }
            _ => None,
        };
        if let Some(active) = device.as_mut() {
            if let Some(scan) = active.scan_prefix(
                &lane_weights[..live_lane_count],
                linear_terms,
                &source_blocks,
                source_block_count,
                (eq_low, eq_high),
                stage1_point[2],
                coeff_count,
            )? {
                return Ok(Some(Self {
                    b,
                    digit_bits,
                    last_round,
                    classes: Vec::new(),
                    device,
                    norm_cache: Stage2PrefixCache::from_norm_grid(
                        scan.norm_grid,
                        stage1_point[0],
                        stage1_point[1],
                        batching_coeff,
                    ),
                    histogram_round2: false,
                    even_histogram: Vec::new(),
                    odd_histogram: Vec::new(),
                    delta_histogram: Vec::new(),
                    relation_moments: CoefficientRelationMoments::new(
                        scan.alpha_mass,
                        split_source_mass(&scan.source_mass),
                    ),
                    quad_fold: Vec::new(),
                    challenges: Vec::new(),
                }));
            }
        }

        let serves_round2 = last_round >= 2 && b <= 8;
        let radix = delta_radix(b);
        let delta_code = if serves_round2 {
            (0..class_count)
                .map(|class| {
                    (0..4).rev().fold(0i32, |code, digit| {
                        code * radix as i32 + ((class >> (digit_bits * digit)) & (b - 1)) as i32
                    })
                })
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        let delta_offset = ((b - 1) * (1 + radix + radix * radix + radix * radix * radix)) as i32;
        let layout = ScanLayout {
            witness: witness.view(),
            lane_weights,
            linear_terms,
            source_blocks: &source_blocks,
            source_block_count,
            eq_low,
            eq_high,
            tau2: stage1_point[2],
            b,
            coeff_count,
            class_count,
            delta_code: &delta_code,
            delta_offset,
            delta_count: if serves_round2 { radix.pow(4) } else { 0 },
        };

        let task_lanes = live_lane_count
            .div_ceil(parallel_tasks(TASKS_PER_THREAD))
            .max(MIN_SCAN_TASK_LANES);
        let mut classes = vec![0u16; live_lane_count * quads_per_lane];
        let scan = |(task, task_classes): (usize, &mut [u16])| match digit_bits {
            2 => scan_lanes::<E, 2>(&layout, task * task_lanes, task_classes),
            3 => scan_lanes::<E, 3>(&layout, task * task_lanes, task_classes),
            _ => scan_lanes::<E, 4>(&layout, task * task_lanes, task_classes),
        };
        // An empty scan has no compact-prefix work; use the ordinary path.
        #[cfg(feature = "parallel")]
        let totals = classes
            .par_chunks_mut(task_lanes * quads_per_lane)
            .enumerate()
            .map(scan)
            .reduce_with(ScanTotals::merge);
        #[cfg(not(feature = "parallel"))]
        let totals = classes
            .chunks_mut(task_lanes * quads_per_lane)
            .enumerate()
            .map(scan)
            .reduce(ScanTotals::merge);

        let Some(totals) = totals else {
            return Ok(None);
        };

        let tau2 = stage1_point[2];
        let mixed_histogram = if quads_per_lane >= 2 {
            totals
                .even_histogram
                .iter()
                .zip(&totals.odd_histogram)
                .map(|(&even, &odd)| even + tau2 * (odd - even))
                .collect()
        } else {
            totals.even_histogram.clone()
        };
        let norm_cache = Stage2PrefixCache::from_norm_histogram(
            &mixed_histogram,
            basis,
            stage1_point[0],
            stage1_point[1],
            batching_coeff,
        )?;
        let (even_histogram, odd_histogram) = if serves_round2 {
            (totals.even_histogram, totals.odd_histogram)
        } else {
            (Vec::new(), Vec::new())
        };
        let source_mass = split_source_mass(&totals.source_mass);

        Ok(Some(Self {
            b,
            digit_bits,
            last_round,
            classes,
            device,
            norm_cache,
            histogram_round2: serves_round2,
            even_histogram,
            odd_histogram,
            delta_histogram: totals.delta_histogram,
            relation_moments: CoefficientRelationMoments::new(totals.alpha_mass, source_mass),
            quad_fold: Vec::new(),
            challenges: Vec::new(),
        }))
    }
}
