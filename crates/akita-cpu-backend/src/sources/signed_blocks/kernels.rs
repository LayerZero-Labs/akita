use super::{Decoded, I16Slice, I32Slice, I8Slice, SignedBlockDigits, SignedStorage};
use crate::arithmetic::coefficient_packing::{
    bit_coefficient_packing_partials, bit_coefficient_packing_partials_stride8,
    FusedPackingWeights, BIT_STRIDE,
};
use crate::commitment::{SignedBlocks, SignedValues};
use crate::opaque::{
    aggregate_decompose_fold_witnesses, CpuBackend, CpuFoldResponses, DecomposeFoldBatchPlan,
    DecomposeFoldPlan, DecomposeFoldWitness, OpeningBatchKernel, OpeningFoldKernel,
    OpeningFoldOutput, OpeningFoldPlan, SubringCoefficientPackingBatchKernel,
    SubringCoefficientPackingPartials, SubringCoefficientPackingPlan,
};
use crate::sources::block_digits::evaluate::{evaluate_and_fold_base, evaluate_and_fold_ring};
use crate::sources::block_digits::{DigitShape, RingValueSource, RingValues};
use crate::sources::dense::seam_packing_partials;
use crate::sources::poly_helpers::{element_partitioned_decompose_fold, SignedDigitBasis};
use akita_challenges::SparseChallenge;
use akita_error::{checked, AkitaError};
use jolt_field::{CanonicalEncoding, ExtField, Field, MulBaseUnreduced};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::ops::Range;

/// Polynomials of one sparse batch folded at the same time. Their responses
/// are summed one by one in batch order, so the window does not affect the
/// sum. It bounds the memory in flight: at most this many folds run at once,
/// and at most this many finished responses are held beside the running sum.
const FOLD_BATCH_WINDOW: usize = 16;

/// Polynomials of one batch whose coefficient-packing partials are computed
/// at the same time. Each polynomial's partials depend on that polynomial
/// alone and are returned in batch order, so the window does not affect the
/// output. It bounds the memory in flight: at most this many polynomials hold
/// per-block accumulators and block coordinates not yet joined into their
/// output at once.
const PACKING_BATCH_WINDOW: usize = 16;

macro_rules! with_source {
    ($blocks:expr, $source:ident => $body:expr) => {{
        let blocks = $blocks;
        match blocks.values {
            SignedValues::I8(values) => {
                let $source = SignedBlockDigits::<F, _, D>::new_with_live_len(
                    I8Slice(values),
                    blocks.num_vars(),
                    blocks.len(),
                    blocks.live_len(),
                    None,
                    None,
                )?;
                $body
            }
            SignedValues::I16(values) => {
                let $source = SignedBlockDigits::<F, _, D>::new_with_live_len(
                    I16Slice(values),
                    blocks.num_vars(),
                    blocks.len(),
                    blocks.live_len(),
                    None,
                    None,
                )?;
                $body
            }
            SignedValues::I32(values) => {
                let $source = SignedBlockDigits::<F, _, D>::new_with_live_len(
                    I32Slice(values),
                    blocks.num_vars(),
                    blocks.len(),
                    blocks.live_len(),
                    None,
                    None,
                )?;
                $body
            }
            SignedValues::DecodedI8(decoder) => {
                let $source = SignedBlockDigits::<F, _, D>::new_with_live_len(
                    Decoded(decoder),
                    blocks.num_vars(),
                    blocks.len(),
                    blocks.live_len(),
                    None,
                    None,
                )?;
                $body
            }
        }
    }};
}

fn num_rings<const D: usize>(blocks: SignedBlocks<'_>) -> Result<usize, AkitaError> {
    if D == 0 || !D.is_power_of_two() {
        return Err(AkitaError::InvalidInput(
            "signed block ring dimension must be a power of two".into(),
        ));
    }
    let domain = checked::pow2(blocks.num_vars())
        .ok_or_else(|| AkitaError::InvalidInput("signed block extent overflow".into()))?;
    let live_len = blocks.live_len();
    if live_len == 0 || live_len > domain {
        return Err(AkitaError::InvalidInput(
            "signed block live prefix is outside its domain".into(),
        ));
    }
    Ok(live_len.div_ceil(D))
}

/// Whether the cached extrema of `blocks` show every coefficient to be 0 or
/// 1. An empty cache stays empty and shows nothing.
fn cached_extrema_are_bits(blocks: SignedBlocks<'_>) -> bool {
    let cached = blocks.extrema.and_then(|cache| cache.get());
    cached.is_some_and(|&(min, max)| min >= 0 && max <= 1)
}

/// Whether the cached extrema of `blocks` show every coefficient to be -1 or
/// 0. An empty cache stays empty and shows nothing.
fn cached_extrema_are_negated_bits(blocks: SignedBlocks<'_>) -> bool {
    let cached = blocks.extrema.and_then(|cache| cache.get());
    cached.is_some_and(|&(min, max)| min >= -1 && max <= 0)
}

/// Portable scalar reference for [`negate_binary_slice`].
#[inline]
pub fn negate_binary_slice_scalar(vals: &mut [i8]) -> Result<(), AkitaError> {
    let mut bad = 0_u8;
    for v in vals {
        let u = *v as u8;
        bad |= u.wrapping_add(1) & 0xFE;
        *v = (u & 1) as i8;
    }
    if bad != 0 {
        return Err(AkitaError::InvalidInput(
            "negated-bit packing ring contains coefficient outside {-1, 0}".into(),
        ));
    }
    Ok(())
}

/// Validate that every byte of `vals` lies in `{-1, 0}` and negate it in place to `{0, 1}`.
#[inline]
pub fn negate_binary_slice(vals: &mut [i8]) -> Result<(), AkitaError> {
    crate::kernels::linear::negate_binary_slice_in_place(vals).map_err(|_| {
        AkitaError::InvalidInput(
            "negated-bit packing ring contains coefficient outside {-1, 0}".into(),
        )
    })
}

/// The packing partials of an eight-bit carrier by the bit kernel.
fn bit_partials<F, E, St, const D: usize>(
    storage: St,
    blocks: SignedBlocks<'_>,
    weights: &FusedPackingWeights<'_, E>,
    negated: bool,
) -> Result<Vec<F>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F> + akita_types::FpExtEncoding<F>,
    St: SignedStorage<Value = i8>,
{
    let (num_vars, len, live_len) = (blocks.num_vars(), blocks.len(), blocks.live_len());
    let source = SignedBlockDigits::<F, _, D>::new_with_live_len(
        storage, num_vars, len, live_len, None, None,
    )?;
    if !negated {
        return bit_coefficient_packing_partials::<F, E, D>(weights, num_vars, |ring| {
            source.values(ring)
        });
    }
    let negated_ring = |ring: usize| {
        if let Some(res) = source.values_negated_binary_01(ring) {
            return res;
        }
        let mut vals = source.values(ring)?;
        negate_binary_slice(&mut vals)?;
        Ok(vals)
    };
    // The packed kernel reads the rings the storage lends as packed words and
    // every other ring through `negated_ring`, as the unpacked kernel does.
    let packed = bit_coefficient_packing_partials_stride8::<F, E, D>(
        weights,
        num_vars,
        |ring| source.borrowed_negated_binary_u64_ring(ring),
        negated_ring,
    );
    let mut partials = match packed {
        Some(partials) => partials?,
        None => bit_coefficient_packing_partials::<F, E, D>(weights, num_vars, negated_ring)?,
    };
    for v in &mut partials {
        *v = -*v;
    }
    Ok(partials)
}

/// The packing partials of `blocks` by the bit kernel, or `None` when the
/// general kernel serves them: the embedding stride is not a positive multiple
/// of `BIT_STRIDE`, the carrier is sixteen bits wide, or no cached extrema show
/// every coefficient to lie in `{0, 1}` or `{-1, 0}`. The choice reads no coefficient.
fn bit_packing_partials<F, E, const D: usize>(
    blocks: SignedBlocks<'_>,
    weights: &FusedPackingWeights<'_, E>,
) -> Option<Result<Vec<F>, AkitaError>>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F> + akita_types::FpExtEncoding<F>,
{
    let stride = weights
        .tables()
        .point()
        .geometry()
        .subring_embedding_stride();
    if stride == 0 || !stride.is_multiple_of(BIT_STRIDE) {
        return None;
    }
    let negated = if cached_extrema_are_bits(blocks) {
        false
    } else if cached_extrema_are_negated_bits(blocks) {
        true
    } else {
        return None;
    };
    match blocks.values {
        SignedValues::I8(values) => {
            let source = I8Slice(values);
            Some(bit_partials::<F, E, _, D>(source, blocks, weights, negated))
        }
        SignedValues::DecodedI8(decoder) => {
            let source = Decoded(decoder);
            Some(bit_partials::<F, E, _, D>(source, blocks, weights, negated))
        }
        SignedValues::I16(_) | SignedValues::I32(_) => None,
    }
}

fn fold_chunks<F, St, const D: usize>(
    source: &SignedBlockDigits<'_, F, St, D>,
    challenges: &[SparseChallenge],
    ranges: &[Range<usize>],
    positions: usize,
    shape: DigitShape,
) -> Result<Vec<DecomposeFoldWitness>, AkitaError>
where
    F: Field + CanonicalEncoding,
    St: SignedStorage,
    [St::Value; D]: RingValues<F, D>,
{
    SignedDigitBasis::new(shape.log_basis)?;
    if shape.num_digits == 0 {
        return Err(AkitaError::InvalidInput(
            "signed block fold digit count must be nonzero".into(),
        ));
    }
    Ok(
        element_partitioned_decompose_fold::<_, D>(source, challenges, ranges, positions, shape)?
            .into_iter()
            .map(DecomposeFoldWitness::from_centered_rows)
            .collect(),
    )
}

/// The unchunked response of one polynomial of a sparse batch.
fn fold_batch_polynomial<F, const D: usize>(
    blocks: SignedBlocks<'_>,
    challenges: &[SparseChallenge],
    live_blocks: usize,
    positions: usize,
    shape: DigitShape,
) -> Result<DecomposeFoldWitness, AkitaError>
where
    F: Field + CanonicalEncoding,
{
    with_source!(blocks, storage => {
        let rows = fold_chunks::<F, _, D>(&storage, challenges, std::slice::from_ref(&(0..live_blocks)), positions, shape)?;
        rows.into_iter().next().ok_or_else(|| AkitaError::Internal("signed block fold omitted its output".into()))
    })
}

/// The coefficient-packing partials of one polynomial of a batch.
fn packing_batch_polynomial<F, E, const D: usize>(
    blocks: SignedBlocks<'_>,
    weights: &FusedPackingWeights<'_, E>,
) -> Result<SubringCoefficientPackingPartials<F>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F> + akita_types::FpExtEncoding<F> + MulBaseUnreduced<F>,
{
    let point = weights.tables().point();
    let rings = num_rings::<D>(blocks)?;
    if rings != point.num_live_positions() {
        return Err(AkitaError::InvalidSize {
            expected: point.num_live_positions(),
            actual: rings,
        });
    }
    let coordinates = match bit_packing_partials::<F, E, D>(blocks, weights) {
        Some(coordinates) => coordinates?,
        None => with_source!(blocks, storage => {
            seam_packing_partials::<F, E, _, D>(&storage, blocks.len(), blocks.num_vars(), weights)
        })?,
    };
    SubringCoefficientPackingPartials::new(point.geometry(), point.num_live_blocks(), coordinates)
}

impl<F, E, const D: usize> OpeningFoldKernel<SignedBlocks<'_>, F, D> for CpuBackend<F, E>
where
    F: Field + CanonicalEncoding,
{
    fn evaluate_and_fold(
        &self,
        _prepared: Option<&Self::PreparedSetup>,
        blocks: SignedBlocks<'_>,
        plan: OpeningFoldPlan<'_, F>,
    ) -> Result<OpeningFoldOutput<F, D>, AkitaError> {
        let positions = plan.num_positions_per_block();
        if positions == 0 {
            return Err(AkitaError::InvalidInput(
                "num_positions_per_block must be positive".into(),
            ));
        }
        let live_blocks = num_rings::<D>(blocks)?.div_ceil(positions);
        plan.validate::<D>(live_blocks)?;
        with_source!(blocks, source => {
            let (eval, folded) = match plan {
                OpeningFoldPlan::Base { live_block_weights, position_weights, num_positions_per_block } => evaluate_and_fold_base::<F, _, D>(&source, live_block_weights, position_weights, num_positions_per_block, live_blocks)?,
                OpeningFoldPlan::Subfield { multipliers, num_positions_per_block } => {
                    let block_weights = multipliers.materialize_fold_rings::<D>()?;
                    let position_weights = multipliers.materialize_position_rings::<D>()?;
                    evaluate_and_fold_ring::<F, _, D>(&source, &block_weights, &position_weights, num_positions_per_block, live_blocks)?
                },
            };
            Ok(OpeningFoldOutput { eval, folded })
        })
    }
    fn decompose_fold(
        &self,
        _prepared: Option<&Self::PreparedSetup>,
        blocks: SignedBlocks<'_>,
        plan: DecomposeFoldPlan<'_>,
    ) -> Result<DecomposeFoldWitness, AkitaError> {
        if plan.num_positions_per_block == 0 {
            return Err(AkitaError::InvalidInput(
                "num_positions_per_block must be positive".into(),
            ));
        }
        let live_blocks = num_rings::<D>(blocks)?.div_ceil(plan.num_positions_per_block);
        if plan.challenges.len() != live_blocks {
            return Err(AkitaError::InvalidSize {
                expected: live_blocks,
                actual: plan.challenges.len(),
            });
        }
        with_source!(blocks, source => {
            let rows = fold_chunks::<F, _, D>(&source, plan.challenges, std::slice::from_ref(&(0..live_blocks)), plan.num_positions_per_block, DigitShape { num_digits: plan.num_digits, log_basis: plan.log_basis })?;
            rows.into_iter().next().ok_or_else(|| AkitaError::Internal("signed block fold omitted its output".into()))
        })
    }
}

impl<F, E, const D: usize> OpeningBatchKernel<Vec<SignedBlocks<'_>>, F, D> for CpuBackend<F, E>
where
    F: Field + CanonicalEncoding,
{
    fn evaluate_and_fold_batch(
        &self,
        prepared: Option<&Self::PreparedSetup>,
        source: Vec<SignedBlocks<'_>>,
        plan: OpeningFoldPlan<'_, F>,
    ) -> Result<Vec<OpeningFoldOutput<F, D>>, AkitaError> {
        source
            .into_iter()
            .map(|blocks| {
                <Self as OpeningFoldKernel<SignedBlocks<'_>, F, D>>::evaluate_and_fold(
                    self, prepared, blocks, plan,
                )
            })
            .collect()
    }
    fn decompose_fold_batch(
        &self,
        _prepared: Option<&Self::PreparedSetup>,
        source: Vec<SignedBlocks<'_>>,
        plan: DecomposeFoldBatchPlan<'_>,
    ) -> Result<CpuFoldResponses, AkitaError> {
        let (positions, num_digits, log_basis) = plan.scalar_params();
        let ring_counts = source
            .iter()
            .map(|&blocks| num_rings::<D>(blocks))
            .collect::<Result<Vec<_>, _>>()?;
        let per_poly = plan.validate_uniform_batch(
            ring_counts
                .into_iter()
                .map(|rings| rings.div_ceil(positions)),
        )?;
        let shape = DigitShape {
            num_digits,
            log_basis,
        };
        match plan {
            DecomposeFoldBatchPlan::Sparse { challenges, .. } => {
                // Each polynomial's response depends only on that polynomial
                // and its own challenges. A window folds its polynomials at
                // the same time and yields the results in batch order; the
                // sum below consumes them in that order, so every partial
                // sum and the first error returned are those of a fold of
                // one polynomial after another. A window is folded whole:
                // when one of its polynomials fails, the later ones of the
                // same window have been folded too, and a panic in one of
                // them takes precedence over the error.
                let jobs = source
                    .into_iter()
                    .zip(challenges.chunks_exact(per_poly))
                    .collect::<Vec<_>>();
                let fold = |job: &(SignedBlocks<'_>, &[SparseChallenge])| {
                    fold_batch_polynomial::<F, D>(job.0, job.1, per_poly, positions, shape)
                };
                let folded = jobs.chunks(FOLD_BATCH_WINDOW).flat_map(|window| {
                    #[cfg(feature = "parallel")]
                    let responses = window.par_iter().map(&fold).collect::<Vec<_>>();
                    #[cfg(not(feature = "parallel"))]
                    let responses = window.iter().map(&fold).collect::<Vec<_>>();
                    responses
                });
                Ok(CpuFoldResponses::sparse(
                    aggregate_decompose_fold_witnesses::<D>(folded)?,
                ))
            }
            DecomposeFoldBatchPlan::SparseChunked {
                challenges,
                chunk_ranges,
                ..
            } => {
                let mut by_chunk = (0..chunk_ranges.len())
                    .map(|_| Vec::with_capacity(source.len()))
                    .collect::<Vec<_>>();
                for (blocks, challenges) in source
                    .into_iter()
                    .zip(challenges.as_slice().chunks_exact(per_poly))
                {
                    let chunks = with_source!(blocks, storage => fold_chunks::<F, _, D>(&storage, challenges, chunk_ranges, positions, shape))?;
                    for (chunk, witness) in by_chunk.iter_mut().zip(chunks) {
                        chunk.push(Ok(witness));
                    }
                }
                CpuFoldResponses::chunked::<D>(
                    by_chunk
                        .into_iter()
                        .map(aggregate_decompose_fold_witnesses::<D>)
                        .collect::<Result<Vec<_>, _>>()?,
                )
            }
        }
    }
}

impl<F, E, const D: usize> SubringCoefficientPackingBatchKernel<Vec<SignedBlocks<'_>>, F, E, D>
    for CpuBackend<F, E>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F> + akita_types::FpExtEncoding<F> + MulBaseUnreduced<F>,
{
    fn coefficient_packing_partials_batch(
        &self,
        _prepared: Option<&Self::PreparedSetup>,
        source: Vec<SignedBlocks<'_>>,
        plan: SubringCoefficientPackingPlan<'_, E>,
    ) -> Result<Vec<SubringCoefficientPackingPartials<F>>, AkitaError> {
        let fused_weights = FusedPackingWeights::new(plan.tables)?;
        // Each polynomial's partials depend only on that polynomial and the
        // shared weights. A window packs its polynomials at the same time,
        // each still split over its blocks, and yields the results in batch
        // order; the loop below consumes them in that order, so the output
        // and the first error returned are those of packing one polynomial
        // after another. A window is packed whole: when one of its
        // polynomials fails, the later ones of the same window have been
        // packed too, and a panic in one of them takes precedence over the
        // error. No window after the failing one is packed.
        let pack = |blocks: &SignedBlocks<'_>| {
            packing_batch_polynomial::<F, E, D>(*blocks, &fused_weights)
        };
        let mut partials = Vec::with_capacity(source.len());
        for window in source.chunks(PACKING_BATCH_WINDOW) {
            #[cfg(feature = "parallel")]
            let packed = window.par_iter().map(&pack).collect::<Vec<_>>();
            #[cfg(not(feature = "parallel"))]
            let packed = window.iter().map(&pack).collect::<Vec<_>>();
            for polynomial in packed {
                partials.push(polynomial?);
            }
        }
        #[cfg(test)]
        packed_bit_tests::record_batch(fused_weights.stride8_table_builds_and_reads());
        Ok(partials)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commitment::SignedBlockDecoder;
    use jolt_field::Prime128Offset6A23801F as F;
    use jolt_field::Ring;

    /// The windowed sparse batch equals folding the polynomials one by one
    /// and summing their responses in batch order, for batches shorter than,
    /// equal to and longer than one window.
    #[test]
    fn sparse_batch_fold_matches_one_by_one_sum() {
        const D: usize = 64;
        const NUM_VARS: usize = 8;
        let positions = 2;
        let live_blocks = (1usize << NUM_VARS) / D / positions;
        let backend = CpuBackend::<F, F>::for_arithmetic_tests();
        for count in [
            1,
            FOLD_BATCH_WINDOW - 1,
            FOLD_BATCH_WINDOW,
            FOLD_BATCH_WINDOW + 1,
            2 * FOLD_BATCH_WINDOW + 3,
        ] {
            let tables = (0..count)
                .map(|polynomial| {
                    (0..1usize << NUM_VARS)
                        .map(|index| ((index * 31 + polynomial * 17) % 15) as i8 - 7)
                        .collect::<Vec<i8>>()
                })
                .collect::<Vec<_>>();
            let challenges = (0..count * live_blocks)
                .map(|index| SparseChallenge {
                    positions: vec![(index % D) as u32, ((index * 5 + 11) % D) as u32].into(),
                    coeffs: vec![1i8, if index % 3 == 0 { -1 } else { 2 }].into(),
                })
                .collect::<Vec<_>>();
            let sources = tables
                .iter()
                .map(|table| SignedBlocks::i8(table, NUM_VARS).unwrap())
                .collect::<Vec<_>>();
            let one_by_one = aggregate_decompose_fold_witnesses::<D>(
                sources
                    .iter()
                    .zip(challenges.chunks_exact(live_blocks))
                    .map(|(&blocks, challenges)| {
                        <CpuBackend<F, F> as OpeningFoldKernel<SignedBlocks<'_>, F, D>>::decompose_fold(
                            &backend,
                            None,
                            blocks,
                            DecomposeFoldPlan {
                                challenges,
                                num_positions_per_block: positions,
                                num_digits: 1,
                                log_basis: 4,
                            },
                        )
                    }),
            )
            .unwrap();
            let batch =
                <CpuBackend<F, F> as OpeningBatchKernel<Vec<SignedBlocks<'_>>, F, D>>::decompose_fold_batch(
                    &backend,
                    None,
                    sources,
                    DecomposeFoldBatchPlan::Sparse {
                        challenges: &challenges,
                        num_positions_per_block: positions,
                        num_digits: 1,
                        log_basis: 4,
                    },
                )
                .unwrap();
            assert_eq!(batch, CpuFoldResponses::sparse(one_by_one));
        }
    }

    type Backend = CpuBackend<F, F>;

    const RING: usize = 64;
    const VARS: usize = 8;
    const POSITIONS: usize = 2;
    const LIVE_BLOCKS: usize = (1 << VARS) / RING / POSITIONS;
    /// Two whole windows and a partial third.
    const POLYNOMIALS: usize = 2 * FOLD_BATCH_WINDOW + 3;
    // The failing indices below need four polynomials in a window.
    const _: () = assert!(FOLD_BATCH_WINDOW >= 4);

    /// A defect in the challenges of one polynomial. The layout check of the
    /// batch counts challenges only, so the fold of that polynomial is the
    /// first place that rejects it.
    #[derive(Clone, Copy)]
    enum Defect {
        /// A position equal to the ring dimension.
        Position,
        /// One coefficient fewer than positions.
        Length,
    }

    impl Defect {
        fn apply(self, challenges: &mut [SparseChallenge], polynomial: usize) {
            let challenge = &mut challenges[polynomial * LIVE_BLOCKS];
            match self {
                Self::Position => challenge.positions[0] = RING as u32,
                Self::Length => {
                    challenge.coeffs.pop();
                }
            }
        }

        fn error(self) -> AkitaError {
            match self {
                Self::Position => AkitaError::InvalidInput(
                    "sparse fold challenge position exceeds the ring dimension".into(),
                ),
                Self::Length => AkitaError::InvalidSize {
                    expected: 2,
                    actual: 1,
                },
            }
        }
    }

    /// Decoder over a resident table.
    struct TableDecoder(Vec<i8>);

    impl SignedBlockDecoder for TableDecoder {
        fn decode_i8(&self, start: usize, out: &mut [i8]) {
            out.copy_from_slice(&self.0[start..start + out.len()]);
        }
    }

    /// Tables of `count` polynomials with values in `[-7, 7]`.
    fn i8_tables(count: usize) -> Vec<Vec<i8>> {
        (0..count)
            .map(|polynomial| {
                (0..1usize << VARS)
                    .map(|index| ((index * 31 + polynomial * 17) % 15) as i8 - 7)
                    .collect()
            })
            .collect()
    }

    fn i8_sources(tables: &[Vec<i8>]) -> Vec<SignedBlocks<'_>> {
        tables
            .iter()
            .map(|table| SignedBlocks::i8(table, VARS).unwrap())
            .collect()
    }

    /// Two-term challenges for `count` polynomials, valid at dimension `RING`.
    fn valid_challenges(count: usize) -> Vec<SparseChallenge> {
        (0..count * LIVE_BLOCKS)
            .map(|index| SparseChallenge {
                positions: vec![(index % RING) as u32, ((index * 5 + 11) % RING) as u32].into(),
                coeffs: vec![1i8, if index % 3 == 0 { -1 } else { 2 }].into(),
            })
            .collect()
    }

    /// The batch kernel, then the fold of one polynomial after another with
    /// the responses summed in batch order.
    fn batch_and_one_by_one(
        sources: Vec<SignedBlocks<'_>>,
        challenges: &[SparseChallenge],
        num_digits: usize,
    ) -> [Result<CpuFoldResponses, AkitaError>; 2] {
        let backend = Backend::for_arithmetic_tests();
        let one_by_one = aggregate_decompose_fold_witnesses::<RING>(
            sources
                .iter()
                .zip(challenges.chunks_exact(LIVE_BLOCKS))
                .map(|(&blocks, challenges)| {
                    <Backend as OpeningFoldKernel<SignedBlocks<'_>, F, RING>>::decompose_fold(
                        &backend,
                        None,
                        blocks,
                        DecomposeFoldPlan {
                            challenges,
                            num_positions_per_block: POSITIONS,
                            num_digits,
                            log_basis: 4,
                        },
                    )
                }),
        )
        .map(CpuFoldResponses::sparse);
        let batch =
            <Backend as OpeningBatchKernel<Vec<SignedBlocks<'_>>, F, RING>>::decompose_fold_batch(
                &backend,
                None,
                sources,
                DecomposeFoldBatchPlan::Sparse {
                    challenges,
                    num_positions_per_block: POSITIONS,
                    num_digits,
                    log_basis: 4,
                },
            );
        [batch, one_by_one]
    }

    /// One failing polynomial in the second window: the batch returns the
    /// error of the fold of one polynomial after another.
    #[test]
    fn sparse_batch_fold_returns_error_from_second_window() {
        let tables = i8_tables(POLYNOMIALS);
        for defect in [Defect::Position, Defect::Length] {
            let mut challenges = valid_challenges(POLYNOMIALS);
            defect.apply(&mut challenges, FOLD_BATCH_WINDOW + 2);
            let [batch, one_by_one] = batch_and_one_by_one(i8_sources(&tables), &challenges, 1);
            assert_eq!(batch, one_by_one);
            assert_eq!(batch.unwrap_err(), defect.error());
        }
    }

    /// Two failing polynomials with different errors: the batch returns the
    /// error of the one with the lower index, whether both lie in one window
    /// or in two, and whichever of the two errors comes first.
    #[test]
    fn sparse_batch_fold_returns_error_of_earliest_polynomial() {
        let window = FOLD_BATCH_WINDOW;
        let tables = i8_tables(POLYNOMIALS);
        for (earlier, later) in [
            (window + 2, window + 3),
            (window, 2 * window - 1),
            (3, window + 2),
            (2 * window - 1, 2 * window),
        ] {
            for (first, second) in [
                (Defect::Position, Defect::Length),
                (Defect::Length, Defect::Position),
            ] {
                let mut challenges = valid_challenges(POLYNOMIALS);
                first.apply(&mut challenges, earlier);
                second.apply(&mut challenges, later);
                let sources = i8_sources(&tables);
                let [batch, one_by_one] = batch_and_one_by_one(sources, &challenges, 1);
                assert_eq!(batch, one_by_one);
                assert_eq!(batch.unwrap_err(), first.error());
            }
        }
    }

    /// Sixteen-bit storage with two digits, and decoded storage with one
    /// digit, which also equals the fold of the same values held as a slice.
    #[test]
    fn sparse_batch_fold_matches_one_by_one_sum_for_other_storage() {
        for count in [FOLD_BATCH_WINDOW - 1, FOLD_BATCH_WINDOW + 1, POLYNOMIALS] {
            let challenges = valid_challenges(count);

            let wide_tables = (0..count)
                .map(|polynomial| {
                    (0..1usize << VARS)
                        .map(|index| ((index * 31 + polynomial * 17) % 201) as i16 - 100)
                        .collect::<Vec<i16>>()
                })
                .collect::<Vec<_>>();
            let wide_sources = wide_tables
                .iter()
                .map(|table| SignedBlocks::i16(table, VARS).unwrap())
                .collect::<Vec<_>>();
            let [batch, one_by_one] = batch_and_one_by_one(wide_sources, &challenges, 2);
            assert_eq!(batch, one_by_one);
            assert_eq!(batch.unwrap().global.row_count(), 2 * POSITIONS);

            let tables = i8_tables(count);
            let decoders = tables.iter().cloned().map(TableDecoder).collect::<Vec<_>>();
            let decoded_sources = decoders
                .iter()
                .map(|decoder| SignedBlocks::decoded_i8(decoder, 1 << VARS, VARS).unwrap())
                .collect::<Vec<_>>();
            let [batch, one_by_one] = batch_and_one_by_one(decoded_sources, &challenges, 1);
            assert_eq!(batch, one_by_one);
            let [resident, _] = batch_and_one_by_one(i8_sources(&tables), &challenges, 1);
            assert_eq!(batch, resident);
            assert!(batch.is_ok());
        }
    }

    type PackingTables = akita_types::SubringCoefficientPackingTables<F>;

    /// Stored values of the polynomials that keep a live prefix; the prefix
    /// ends inside the last ring.
    const LIVE_PREFIX: usize = 3 * RING + 8;
    // The failing indices below need four polynomials in a window.
    const _: () = assert!(PACKING_BATCH_WINDOW >= 4);

    /// Packing tables for the four rings of one polynomial, in two blocks.
    fn packing_tables() -> PackingTables {
        let geometry =
            akita_params::SubringCoefficientPackingGeometry::try_new(1, RING, RING).unwrap();
        let point = (0..VARS)
            .map(|index| F::from_u64(index as u64 + 2))
            .collect::<Vec<_>>();
        akita_types::PreparedSubringCoefficientPackingPoint::new(
            geometry,
            akita_params::BasisMode::Lagrange,
            (1 << VARS) / RING,
            POSITIONS,
            VARS,
            &point,
        )
        .and_then(akita_types::SubringCoefficientPackingTables::new)
        .unwrap()
    }

    /// Tables of `count` polynomials with values in `[-4, 3]`, each different
    /// from the others.
    fn small_i8_tables(count: usize) -> Vec<Vec<i8>> {
        (0..count)
            .map(|polynomial| {
                (0..1usize << VARS)
                    .map(|index| ((index / (polynomial + 1) + index * 3) % 8) as i8 - 4)
                    .collect()
            })
            .collect()
    }

    /// Tables of `count` polynomials with values in `[-100, 100]`.
    fn i16_tables(count: usize) -> Vec<Vec<i16>> {
        (0..count)
            .map(|polynomial| {
                (0..1usize << VARS)
                    .map(|index| ((index * 31 + polynomial * 17) % 201) as i16 - 100)
                    .collect()
            })
            .collect()
    }

    /// Storage of a batch whose polynomials cycle through four kinds:
    /// eight-bit values in `[-4, 3]`, a live prefix of eight-bit values in
    /// `[-7, 7]`, sixteen-bit values, and decoded eight-bit values.
    struct MixedTables {
        small: Vec<Vec<i8>>,
        narrow: Vec<Vec<i8>>,
        wide: Vec<Vec<i16>>,
        decoders: Vec<TableDecoder>,
    }

    impl MixedTables {
        fn new(count: usize) -> Self {
            Self {
                small: small_i8_tables(count),
                narrow: i8_tables(count),
                wide: i16_tables(count),
                decoders: i8_tables(count).into_iter().map(TableDecoder).collect(),
            }
        }

        fn sources(&self) -> Vec<SignedBlocks<'_>> {
            (0..self.small.len())
                .map(|polynomial| match polynomial % 4 {
                    0 => SignedBlocks::i8(&self.small[polynomial], VARS),
                    1 => SignedBlocks::i8(&self.narrow[polynomial][..LIVE_PREFIX], VARS),
                    2 => SignedBlocks::i16(&self.wide[polynomial], VARS),
                    _ => SignedBlocks::decoded_i8(&self.decoders[polynomial], 1 << VARS, VARS),
                })
                .map(Result::unwrap)
                .collect()
        }
    }

    /// The batch kernel.
    fn packing_batch(
        sources: Vec<SignedBlocks<'_>>,
        tables: &PackingTables,
    ) -> Result<Vec<SubringCoefficientPackingPartials<F>>, AkitaError> {
        let backend = Backend::for_arithmetic_tests();
        SubringCoefficientPackingBatchKernel::<_, F, F, RING>::coefficient_packing_partials_batch(
            &backend,
            None,
            sources,
            SubringCoefficientPackingPlan { tables },
        )
    }

    /// One polynomial after another on the calling thread, stopping at the
    /// first error.
    fn packing_one_by_one(
        sources: &[SignedBlocks<'_>],
        tables: &PackingTables,
    ) -> Result<Vec<SubringCoefficientPackingPartials<F>>, AkitaError> {
        let fused_weights = FusedPackingWeights::new(tables)?;
        sources
            .iter()
            .map(|&blocks| packing_batch_polynomial::<F, F, RING>(blocks, &fused_weights))
            .collect()
    }

    /// The windowed packing batch returns, in batch order, the partials of
    /// packing one polynomial after another, for batches shorter than, equal
    /// to and longer than one window; the longest ends in a partial window.
    #[test]
    fn packing_batch_matches_one_by_one() {
        let tables = packing_tables();
        for count in [
            PACKING_BATCH_WINDOW - 1,
            PACKING_BATCH_WINDOW,
            PACKING_BATCH_WINDOW + 1,
            2 * PACKING_BATCH_WINDOW + 3,
        ] {
            let mixed = MixedTables::new(count);
            let sources = mixed.sources();
            let one_by_one = packing_one_by_one(&sources, &tables).unwrap();
            let batch = packing_batch(sources, &tables).unwrap();
            assert_eq!(batch.len(), count);
            assert_eq!(batch, one_by_one);
        }
    }

    /// An empty batch packs to no partials, and a batch of one to the
    /// partials of its polynomial, for each kind of storage.
    #[test]
    fn packing_batch_of_none_and_of_one() {
        let tables = packing_tables();
        assert!(packing_batch(Vec::new(), &tables).unwrap().is_empty());
        let mixed = MixedTables::new(4);
        for blocks in mixed.sources() {
            let one_by_one = packing_one_by_one(&[blocks], &tables).unwrap();
            let batch = packing_batch(vec![blocks], &tables).unwrap();
            assert_eq!(batch.len(), 1);
            assert_eq!(batch, one_by_one);
        }
    }

    /// Two polynomials of other arities fail the ring count with different
    /// errors: the batch returns the error of the one with the lower index,
    /// whether both lie in one window or in two, and whichever of the two
    /// errors comes first.
    #[test]
    fn packing_batch_returns_error_of_earliest_polynomial() {
        let window = PACKING_BATCH_WINDOW;
        let tables = packing_tables();
        let mixed = MixedTables::new(2 * window + 3);
        let half = vec![1i8; 1 << (VARS - 1)];
        let double = vec![1i8; 1 << (VARS + 1)];
        let half = (SignedBlocks::i8(&half, VARS - 1).unwrap(), 2);
        let double = (SignedBlocks::i8(&double, VARS + 1).unwrap(), 8);
        for (earlier, later) in [
            (window + 2, window + 3),
            (window, 2 * window - 1),
            (3, window + 2),
            (2 * window - 1, 2 * window),
        ] {
            for (first, second) in [(half, double), (double, half)] {
                let mut sources = mixed.sources();
                sources[earlier] = first.0;
                sources[later] = second.0;
                let one_by_one = packing_one_by_one(&sources, &tables);
                let batch = packing_batch(sources, &tables);
                assert_eq!(batch, one_by_one);
                assert_eq!(
                    batch.unwrap_err(),
                    AkitaError::InvalidSize {
                        expected: 4,
                        actual: first.1,
                    }
                );
            }
        }
    }
}

#[cfg(test)]
mod bit_packing_tests {
    use super::*;
    use crate::arithmetic::coefficient_packing_fold::coefficient_packing_partials;
    use crate::commitment::SignedBlockDecoder;
    use crate::sources::signed_blocks::SignedBlockPoly;
    use akita_params::{BasisMode, SubringCoefficientPackingGeometry};
    use akita_types::{PreparedSubringCoefficientPackingPoint, SubringCoefficientPackingTables};
    use jolt_field::{Ext2, Prime64Offset59, Ring};
    use std::sync::{Arc, OnceLock};

    type B = Prime64Offset59;
    type X = Ext2<B>;
    type Tables = SubringCoefficientPackingTables<X>;
    type Weights<'a> = FusedPackingWeights<'a, X>;
    type Partials = Result<Vec<B>, AkitaError>;

    const RING: usize = 512;
    const RINGS: usize = 8;
    const PER_BLOCK: usize = 4;
    const VARS: usize = 12;
    const FULL: usize = RINGS * RING;
    const _: () = assert!(FULL == 1 << VARS);

    /// Decoder over a resident table.
    struct TableDecoder(Vec<i8>);

    impl SignedBlockDecoder for TableDecoder {
        fn decode_i8(&self, start: usize, out: &mut [i8]) {
            out.copy_from_slice(&self.0[start..start + out.len()]);
        }
    }

    /// A point coordinate with both extension parts nonzero.
    fn coordinate(index: usize) -> X {
        X::from_base_fn(|part| B::from_u64((7 + 5 * index + 3 * part) as u64))
    }

    /// Tables at ring dimension `RING` and challenge subring dimension
    /// `subring`, for `RINGS` live rings in blocks of `PER_BLOCK`.
    fn tables_at(subring: usize) -> Tables {
        let geometry = SubringCoefficientPackingGeometry::try_new(2, RING, subring).unwrap();
        let public_point = (0..VARS).map(coordinate).collect::<Vec<_>>();
        PreparedSubringCoefficientPackingPoint::new(
            geometry,
            BasisMode::Lagrange,
            RINGS,
            PER_BLOCK,
            VARS,
            &public_point,
        )
        .and_then(SubringCoefficientPackingTables::new)
        .unwrap()
    }

    /// `len` pseudo-random bits.
    fn random_bits(len: usize, seed: u32) -> Vec<i8> {
        let mut state = seed;
        let mut bits = vec![0; len];
        for bit in &mut bits {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *bit = ((state >> 16) & 1) as i8;
        }
        bits
    }

    /// The general kernel's partials of an eight-bit table.
    fn general(values: &[i8], weights: &Weights<'_>) -> Partials {
        let (storage, len) = (I8Slice(values), values.len());
        let source = SignedBlockDigits::<B, _, RING>::new(storage, VARS, len, None, None)?;
        seam_packing_partials::<B, X, _, RING>(&source, len, VARS, weights)
    }

    /// The flat reference's partials of a zero-extended eight-bit table.
    fn reference(values: &[i8], tables: &Tables) -> Vec<B> {
        let mut source = vec![B::from_i8(0); FULL];
        for (coefficient, &value) in source.iter_mut().zip(values) {
            *coefficient = B::from_i8(value);
        }
        coefficient_packing_partials::<B, X>(
            tables.point().geometry(),
            RINGS,
            PER_BLOCK,
            &source,
            tables.position_weights(),
            tables.packing_weights(),
        )
        .unwrap()
    }

    /// The choice of kernel for `blocks` and, when the bit kernel is chosen,
    /// its result.
    fn chosen(blocks: SignedBlocks<'_>, weights: &Weights<'_>) -> Option<Partials> {
        bit_packing_partials::<B, X, RING>(blocks, weights)
    }

    /// On bit tables the bit kernel is chosen and returns the partials of
    /// the general kernel and of the flat reference, for resident and decoded
    /// carriers, across strides 4 and 8 at ring dimension 512, and for live
    /// lengths on and off a ring boundary.
    #[test]
    fn bit_kernel_matches_the_general_kernel() {
        for subring in [128, 64] {
            let tables = tables_at(subring);
            let weights = FusedPackingWeights::new(&tables).unwrap();
            for len in [FULL, FULL - 1, 5 * RING, 5 * RING + 3, RING, 1] {
                let mut edges = vec![0; len];
                edges[len - 1] = 1;
                edges[len.min(RING) - 1] = 1;
                if len > RING {
                    edges[RING] = 1;
                }
                for values in [random_bits(len, 7), vec![0; len], vec![1; len], edges] {
                    let expected = general(&values, &weights).unwrap();
                    assert_eq!(expected, reference(&values, &tables));

                    let resident = SignedBlockPoly::i8(values.clone(), VARS).unwrap();
                    assert_eq!(resident.blocks().extrema().0, 0);
                    let got = chosen(resident.blocks(), &weights).unwrap();
                    assert_eq!(got.unwrap(), expected);

                    let decoder = Arc::new(TableDecoder(values));
                    let decoded = SignedBlockPoly::decoded_i8(decoder, len, VARS).unwrap();
                    assert_eq!(decoded.blocks().extrema().0, 0);
                    let got = chosen(decoded.blocks(), &weights).unwrap();
                    assert_eq!(got.unwrap(), expected);
                }
            }
        }
    }

    /// Ring dimension 1024 with challenge subring 64 (embedding stride 16)
    /// matches both the general kernel and the flat reference, and rejects
    /// coefficients outside `{0, 1}`.
    #[test]
    fn bit_kernel_matches_general_kernel_at_ring_1024_stride_16() {
        const WIDE_RING: usize = 1024;
        const WIDE_RINGS: usize = 4;
        const WIDE_PER_BLOCK: usize = 2;
        const WIDE_FULL: usize = WIDE_RINGS * WIDE_RING;
        let geometry = SubringCoefficientPackingGeometry::try_new(2, WIDE_RING, 64).unwrap();
        let public_point = (0..VARS).map(coordinate).collect::<Vec<_>>();
        let tables = PreparedSubringCoefficientPackingPoint::new(
            geometry,
            BasisMode::Lagrange,
            WIDE_RINGS,
            WIDE_PER_BLOCK,
            VARS,
            &public_point,
        )
        .and_then(SubringCoefficientPackingTables::new)
        .unwrap();
        let weights = FusedPackingWeights::new(&tables).unwrap();

        for len in [WIDE_FULL, WIDE_FULL - 1, 2 * WIDE_RING + 5] {
            let values = random_bits(len, 19);
            let source =
                SignedBlockDigits::<B, _, WIDE_RING>::new(I8Slice(&values), VARS, len, None, None)
                    .unwrap();
            let expected =
                seam_packing_partials::<B, X, _, WIDE_RING>(&source, len, VARS, &weights).unwrap();
            let resident = SignedBlockPoly::i8(values.clone(), VARS).unwrap();
            assert_eq!(resident.blocks().extrema(), (0, 1));
            let got = bit_packing_partials::<B, X, WIDE_RING>(resident.blocks(), &weights)
                .unwrap()
                .unwrap();
            assert_eq!(got, expected);
        }

        let cache = OnceLock::from((0, 1));
        let mut bad = random_bits(WIDE_FULL, 23);
        bad[WIDE_RING + 13] = 2;
        let mut blocks = SignedBlocks::i8(&bad, VARS).unwrap();
        blocks.extrema = Some(&cache);
        let got = bit_packing_partials::<B, X, WIDE_RING>(blocks, &weights).unwrap();
        assert!(matches!(got, Err(AkitaError::InvalidInput(_))));
    }

    /// The general kernel serves a source whose cache is empty or absent or
    /// holds a value outside 0 and 1, a sixteen-bit carrier, and every source
    /// at another embedding stride. The choice fills no cache.
    #[test]
    fn bit_kernel_is_chosen_only_by_cached_bit_extrema() {
        let tables = tables_at(128);
        let weights = FusedPackingWeights::new(&tables).unwrap();
        let bits = random_bits(FULL, 11);

        let unscanned = SignedBlockPoly::i8(bits.clone(), VARS).unwrap();
        assert!(chosen(unscanned.blocks(), &weights).is_none());
        let cache = unscanned.blocks().extrema.unwrap();
        assert!(cache.get().is_none());

        let uncached = SignedBlocks::i8(&bits, VARS).unwrap();
        assert!(chosen(uncached, &weights).is_none());

        for stray in [2, -1] {
            let mut values = bits.clone();
            values[RING + 5] = stray;
            let extrema = (i64::from(stray).min(0), i64::from(stray).max(1));
            let scanned = SignedBlockPoly::i8(values.clone(), VARS).unwrap();
            assert_eq!(scanned.blocks().extrema(), extrema);
            assert!(chosen(scanned.blocks(), &weights).is_none());
            let expected = general(&values, &weights).unwrap();
            assert_eq!(expected, reference(&values, &tables));
        }

        let wide = bits.iter().map(|&value| i16::from(value)).collect();
        let wide = SignedBlockPoly::i16(wide, VARS).unwrap();
        assert_eq!(wide.blocks().extrema(), (0, 1));
        assert!(chosen(wide.blocks(), &weights).is_none());

        let non_multiple_tables = tables_at(256);
        let non_multiple_weights = FusedPackingWeights::new(&non_multiple_tables).unwrap();
        let stride_eight_tables = tables_at(64);
        let stride_eight_weights = FusedPackingWeights::new(&stride_eight_tables).unwrap();
        let scanned = SignedBlockPoly::i8(bits, VARS).unwrap();
        assert_eq!(scanned.blocks().extrema(), (0, 1));
        assert!(chosen(scanned.blocks(), &non_multiple_weights).is_none());
        assert!(chosen(scanned.blocks(), &stride_eight_weights).is_some());
        assert!(chosen(scanned.blocks(), &weights).is_some());
    }

    /// A cache that the coefficients do not honour chooses the bit kernel,
    /// which rejects the source; the general kernel serves the same table.
    #[test]
    fn bit_kernel_rejects_coefficients_outside_the_cached_extrema() {
        for subring in [128, 64] {
            let tables = tables_at(subring);
            let weights = FusedPackingWeights::new(&tables).unwrap();
            let cache = OnceLock::from((0, 1));
            for stray in [2, -1, 3, i8::MIN] {
                let mut values = random_bits(FULL, 13);
                values[3 * RING + 2] = stray;
                let mut blocks = SignedBlocks::i8(&values, VARS).unwrap();
                blocks.extrema = Some(&cache);
                let got = chosen(blocks, &weights).unwrap();
                assert!(matches!(got, Err(AkitaError::InvalidInput(_))));
                assert!(general(&values, &weights).is_ok());
            }
        }
    }

    /// At an embedding stride not divisible by four, the bit kernel returns an error.
    #[test]
    fn bit_kernel_rejects_non_multiple_embedding_stride() {
        let tables = tables_at(256);
        let weights = FusedPackingWeights::new(&tables).unwrap();
        let ring_at = |_: usize| Ok([0; RING]);
        let got = bit_coefficient_packing_partials::<B, X, RING>(&weights, VARS, ring_at);
        assert!(matches!(got, Err(AkitaError::InvalidSetup(_))));
    }

    struct DirectNegatedTableDecoder(Vec<i8>);

    impl SignedBlockDecoder for DirectNegatedTableDecoder {
        fn decode_i8(&self, start: usize, out: &mut [i8]) {
            out.copy_from_slice(&self.0[start..start + out.len()]);
        }

        fn decode_negated_binary_01_i8(
            &self,
            start: usize,
            out: &mut [i8],
        ) -> Option<Result<bool, AkitaError>> {
            let end = start + out.len();
            let mut any = 0u8;
            for (dst, &src) in out.iter_mut().zip(&self.0[start..end]) {
                if src != 0 && src != -1 {
                    return Some(Err(AkitaError::InvalidInput(
                        "negated-bit plane contains coefficient outside {-1, 0}".into(),
                    )));
                }
                let bit = (-src) as u8;
                *dst = bit as i8;
                any |= bit;
            }
            Some(Ok(any == 0))
        }
    }

    #[test]
    fn negated_bit_kernel_direct_and_fallback_match_general_and_refuse_non_bits() {
        for subring in [128, 64] {
            let tables = tables_at(subring);
            let weights = FusedPackingWeights::new(&tables).unwrap();
            for len in [FULL, FULL - 1, 5 * RING, 5 * RING + 3, RING, 1] {
                let bits = random_bits(len, 41);
                let neg_bits: Vec<i8> = bits.iter().map(|&b| -b).collect();
                let expected = general(&neg_bits, &weights).unwrap();
                assert_eq!(expected, reference(&neg_bits, &tables));

                // Fallback decoder (no decode_negated_binary_01_i8 override).
                let fallback = SignedBlockPoly::decoded_i8(
                    Arc::new(TableDecoder(neg_bits.clone())),
                    len,
                    VARS,
                )
                .unwrap();
                let (min, max) = fallback.blocks().extrema();
                assert!(min >= -1 && max <= 0);
                let got_fallback = chosen(fallback.blocks(), &weights).unwrap().unwrap();
                assert_eq!(got_fallback, expected);

                // Direct {0, 1} decoder.
                let direct = SignedBlockPoly::decoded_i8(
                    Arc::new(DirectNegatedTableDecoder(neg_bits)),
                    len,
                    VARS,
                )
                .unwrap();
                let (min, max) = direct.blocks().extrema();
                assert!(min >= -1 && max <= 0);
                let got_direct = chosen(direct.blocks(), &weights).unwrap().unwrap();
                assert_eq!(got_direct, expected);
            }

            // Forged cached extrema (-1, 0) with a stray non-bit cell must be
            // refused by BOTH fallback and direct negated-bit decoders.
            let cache = OnceLock::from((-1i64, 0i64));
            for stray in [1i8, -2, 2, 127, i8::MIN] {
                let mut neg_bits: Vec<i8> = random_bits(FULL, 53).into_iter().map(|b| -b).collect();
                neg_bits[3 * RING + 7] = stray;

                let fb_dec = TableDecoder(neg_bits.clone());
                let mut fb_blocks = SignedBlocks::decoded_i8(&fb_dec, FULL, VARS).unwrap();
                fb_blocks.extrema = Some(&cache);
                assert!(matches!(
                    chosen(fb_blocks, &weights).unwrap(),
                    Err(AkitaError::InvalidInput(_))
                ));

                let dir_dec = DirectNegatedTableDecoder(neg_bits);
                let mut dir_blocks = SignedBlocks::decoded_i8(&dir_dec, FULL, VARS).unwrap();
                dir_blocks.extrema = Some(&cache);
                assert!(matches!(
                    chosen(dir_blocks, &weights).unwrap(),
                    Err(AkitaError::InvalidInput(_))
                ));
            }
        }
    }
}

#[cfg(test)]
#[path = "packed_bit_tests.rs"]
mod packed_bit_tests;
