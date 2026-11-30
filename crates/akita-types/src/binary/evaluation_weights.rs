//! Direct public coefficient weights for the two binary terminal identities.

use std::{borrow::Cow, sync::Arc};

use akita_algebra::ring::{shifted_remainder_evaluations, PlusTrinomial};
use akita_challenges::{Challenges, FoldChallengeDistribution, SparseChallenge};
use akita_error::{checked, AkitaError};
use akita_params::{RelationPolynomial, RelationRowGeometry};
use jolt_field::Field;

use super::{
    binary_scalar_lift, BinaryEvaluationBounds, BinarySourceDescriptor, BinaryTerminalClaim,
};
use crate::native_root_relation::{
    weigh_units, NativeRootWeights, ProfileBuilder, RootEq, RootWeightFamily, SegmentLanes,
    WEIGH_BATCH,
};
use crate::root_repacking::RootCoefficientRepacking;

/// Nonzero scalar coefficients, as `(position, negative)` in coefficient order.
pub(crate) type ScalarChallengeSupport = Vec<(usize, bool)>;

/// Checked replayed fold challenges shared by the root relation compilers.
#[derive(Clone, Debug)]
pub struct PreparedBinaryScalarChallenges {
    rows: Arc<[ScalarChallengeSupport]>,
    owners: usize,
    columns: usize,
}

impl PreparedBinaryScalarChallenges {
    /// Check and sparsify raw challenges for an explicit owner/column grid.
    pub(crate) fn from_challenges(
        challenges: &Challenges,
        owners: usize,
        columns: usize,
    ) -> Result<Self, AkitaError> {
        if challenges.num_claims() != owners || challenges.num_live_blocks_per_claim() != columns {
            return Err(AkitaError::InvalidProof);
        }
        // The support of the dense scalar is the challenge's positions in
        // increasing order; build it directly when they already are, and
        // through the dense scalar otherwise (same checks, same errors).
        let rows = challenges
            .as_slice()
            .iter()
            .map(|challenge| {
                validate_scalar_challenge(challenge)?;
                if challenge.positions.windows(2).all(|pair| pair[0] < pair[1]) {
                    return challenge
                        .positions
                        .iter()
                        .zip(&challenge.coeffs)
                        .map(|(&position, &coefficient)| {
                            let position = position as usize;
                            if position >= 162 {
                                return Err(AkitaError::InvalidProof);
                            }
                            Ok((position, coefficient < 0))
                        })
                        .collect();
                }
                Ok(dense_scalar_challenge(challenge)?
                    .iter()
                    .enumerate()
                    .filter(|(_, &value)| value != 0)
                    .map(|(position, &value)| (position, value < 0))
                    .collect())
            })
            .collect::<Result<Arc<[ScalarChallengeSupport]>, AkitaError>>()?;
        Ok(Self {
            rows,
            owners,
            columns,
        })
    }

    pub(crate) fn len(&self) -> usize {
        self.rows.len()
    }

    pub(crate) fn support(&self, index: usize) -> Result<&ScalarChallengeSupport, AkitaError> {
        self.rows.get(index).ok_or(AkitaError::InvalidProof)
    }
}

mod scalar_challenge_source {
    pub trait Sealed {}

    impl Sealed for akita_challenges::Challenges {}
    impl Sealed for super::PreparedBinaryScalarChallenges {}
}

/// Raw challenges validate at standalone compiler boundaries; a root relation
/// prepares them once and lends the immutable result to all its compilers.
pub trait BinaryScalarChallengeSource: scalar_challenge_source::Sealed {
    fn prepare(
        &self,
        descriptor: &BinarySourceDescriptor,
    ) -> Result<Cow<'_, PreparedBinaryScalarChallenges>, AkitaError>;
}

impl BinaryScalarChallengeSource for Challenges {
    fn prepare(
        &self,
        descriptor: &BinarySourceDescriptor,
    ) -> Result<Cow<'_, PreparedBinaryScalarChallenges>, AkitaError> {
        Ok(Cow::Owned(PreparedBinaryScalarChallenges::from_challenges(
            self,
            descriptor.polynomials().len(),
            descriptor.index_map().columns(),
        )?))
    }
}

impl BinaryScalarChallengeSource for PreparedBinaryScalarChallenges {
    fn prepare(
        &self,
        descriptor: &BinarySourceDescriptor,
    ) -> Result<Cow<'_, PreparedBinaryScalarChallenges>, AkitaError> {
        if self.owners != descriptor.polynomials().len()
            || self.columns != descriptor.index_map().columns()
        {
            return Err(AkitaError::InvalidProof);
        }
        Ok(Cow::Borrowed(self))
    }
}

/// Addresses of the response low digit, authenticated U view and both carries.
#[derive(Clone, Copy, Debug)]
pub struct BinaryEvaluationSegments {
    pub response: usize,
    pub partials: usize,
    pub parity_carry: usize,
    pub value_carry: usize,
}

impl BinaryTerminalClaim {
    /// The claim of [`Self::relation_weights`], which does not depend on the
    /// column challenges.
    pub fn relation_claim<E: Field>(&self, alpha: E, batches: [E; 2]) -> Result<E, AkitaError> {
        let value = akita_algebra::binary::BinaryField162::from_bytes(self.value())
            .ok_or(AkitaError::InvalidProof)?;
        Ok(terminal_identity_claim(value, alpha, batches[1]))
    }

    /// Compile parity and value identities into the fused Stage-2 public oracle.
    ///
    /// The response reads its low balanced digit only, undoing signed packing.
    /// U and both carries read the same outgoing table as the ordinary suffix.
    /// Two independently sampled batching weights combine the identities after
    /// U, K and K_val have been fixed by their commitments.
    #[allow(clippy::too_many_arguments)]
    pub fn relation_weights<E: Field>(
        &self,
        descriptor: &BinarySourceDescriptor,
        repacking: &RootCoefficientRepacking,
        segments: BinaryEvaluationSegments,
        challenges: &impl BinaryScalarChallengeSource,
        alpha: E,
        batches: [E; 2],
        proof_modulus: u128,
    ) -> Result<NativeRootWeights<E>, AkitaError> {
        let (row_weights, column_weights) = self.equality_weights(descriptor)?;
        let columns = descriptor.index_map().columns();
        let bounds = BinaryEvaluationBounds::new(row_weights.len(), columns, proof_modulus)?;
        let owner = descriptor
            .polynomials()
            .iter()
            .position(|id| id == self.polynomial())
            .ok_or(AkitaError::InvalidProof)?;
        terminal_weights(
            repacking,
            segments,
            descriptor.polynomials().len(),
            owner,
            columns,
            row_weights,
            column_weights,
            challenges.prepare(descriptor)?.into_owned(),
            akita_algebra::binary::BinaryField162::from_bytes(self.value())
                .ok_or(AkitaError::InvalidProof)?,
            alpha,
            batches,
            bounds.parity_carry_digits,
            bounds.value_carry_digits,
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn terminal_weights<E: Field>(
    repacking: &RootCoefficientRepacking,
    segments: BinaryEvaluationSegments,
    polynomials: usize,
    owner: usize,
    columns: usize,
    row_weights: Vec<akita_algebra::binary::BinaryField162>,
    column_weights: Vec<akita_algebra::binary::BinaryField162>,
    scalar_challenges: PreparedBinaryScalarChallenges,
    value: akita_algebra::binary::BinaryField162,
    alpha: E,
    batches: [E; 2],
    parity_carry_digits: usize,
    value_carry_digits: usize,
) -> Result<NativeRootWeights<E>, AkitaError> {
    let scalar_rows = row_weights.len();
    let ring_rows = checked::exact_div(scalar_rows, 4).ok_or(AkitaError::InvalidProof)?;
    let expected_response =
        checked::product([polynomials, ring_rows]).ok_or(AkitaError::InvalidProof)?;
    let expected_partials =
        checked::product([polynomials, columns]).ok_or(AkitaError::InvalidProof)?;
    let response_shape = repacking
        .segments()
        .get(segments.response)
        .ok_or(AkitaError::InvalidProof)?;
    if response_shape.elements != expected_response
        || response_shape.digits != 4
        || response_shape.geometry.polynomial() != RelationPolynomial::minus_trinomial(648)?
        || response_shape.geometry.coordinate_plane_count() != 1
    {
        return Err(AkitaError::InvalidProof);
    }
    for (segment, elements, digits) in [
        (segments.partials, expected_partials, 1),
        (segments.parity_carry, polynomials, parity_carry_digits),
        (segments.value_carry, polynomials, value_carry_digits),
    ] {
        let shape = repacking
            .segments()
            .get(segment)
            .ok_or(AkitaError::InvalidProof)?;
        if shape.elements != elements
            || shape.digits != digits
            || shape.geometry.polynomial() != RelationPolynomial::plus_trinomial(162)?
            || shape.geometry.coordinate_plane_count() != 1
        {
            return Err(AkitaError::InvalidProof);
        }
    }
    let mut rows = Vec::new();
    rows.try_reserve_exact(scalar_rows)
        .map_err(|_| AkitaError::InvalidProof)?;
    rows.extend(row_weights.into_iter().map(|weight| weight.to_words()));
    let parity_rows = ParityRowWeights {
        response: SegmentLanes::new(repacking, segments.response)?,
        table_len: repacking.domain_len(),
        alpha,
        batch: batches[0],
        first_element: checked::product([owner, ring_rows]).ok_or(AkitaError::InvalidProof)?,
        rows,
    };
    let first_column = checked::product([owner, columns]).ok_or(AkitaError::InvalidProof)?;
    if column_weights.len() != columns
        || scalar_challenges.owners != polynomials
        || scalar_challenges.columns != columns
    {
        return Err(AkitaError::InvalidProof);
    }
    let partial_columns = PartialColumnWeights {
        partials: SegmentLanes::new(repacking, segments.partials)?,
        table_len: repacking.domain_len(),
        alpha,
        batches,
        first_element: first_column,
        columns: column_weights
            .into_iter()
            .map(|weight| weight.to_words())
            .collect(),
        challenges: scalar_challenges,
    };
    let mut terms = Vec::new();
    let mut power = E::one();
    for coefficient in 0..162 {
        for (segment, batch) in [
            (segments.parity_carry, batches[0]),
            (segments.value_carry, batches[1]),
        ] {
            terms.extend(repacking.coefficient_weights(
                segment,
                owner,
                coefficient,
                -E::from_u64(2) * batch * power,
            )?);
        }
        power *= alpha;
    }
    NativeRootWeights::structured(
        repacking.domain_len(),
        terms,
        vec![
            RootWeightFamily::ParityRows(parity_rows),
            RootWeightFamily::PartialColumns(partial_columns),
        ],
        terminal_identity_claim(value, alpha, batches[1]),
    )
}

/// The claim of the batched terminal identities: the value identity's batch
/// times the terminal value's scalar lift evaluated at `alpha`. The parity
/// identity is homogeneous.
pub(super) fn terminal_identity_claim<E: Field>(
    value: akita_algebra::binary::BinaryField162,
    alpha: E,
    value_batch: E,
) -> E {
    let target = binary_scalar_lift(value)
        .into_iter()
        .rev()
        .fold(E::zero(), |acc, coefficient| {
            acc * alpha + E::from_i128(coefficient)
        });
    value_batch * target
}

/// Bits per Four Russians chunk of a 162-bit scalar row.
const PARITY_CHUNK_BITS: usize = 8;
/// Chunks covering the 162 scalar bits; the last holds bits 160 and 161.
const PARITY_CHUNKS: usize = 162usize.div_ceil(PARITY_CHUNK_BITS);

/// The parity identity's row part: every scalar row of the claimed owner
/// against its response element's low digit.
///
/// Row `r` weighs packed coefficient `4c + r mod 4` by
/// `batch * (-1)^c * SRE(bits_r, alpha)[c]`. Response lanes start equality
/// blocks, and by the Hankel symmetry of the shifted remainders the row reads
/// `high * sum_{s in bits_r} P_k[s]`, where
/// `P_k = SRE(((-1)^c low[4c+k])_c, alpha)` and `k = r mod 4`. The verifier
/// answers these subset sums with Four Russians tables: 21 lookups per row
/// after `4 * 21 * 256` table additions. The prover needs each row's full
/// kernel, which one shifted-remainder pass gives in fewer operations than
/// 21 table vectors of 162 entries, so it keeps that pass.
#[derive(Clone, Debug)]
pub(crate) struct ParityRowWeights<E: Field> {
    response: SegmentLanes,
    table_len: usize,
    alpha: E,
    batch: E,
    first_element: usize,
    /// Canonical 162-bit row weights as little-endian words.
    rows: Vec<[u64; 3]>,
}

impl<E: Field> ParityRowWeights<E> {
    pub(crate) fn table_len(&self) -> usize {
        self.table_len
    }

    fn element(&self, row: usize) -> Result<usize, AkitaError> {
        checked::sum([self.first_element, row / 4]).ok_or(AkitaError::InvalidProof)
    }

    pub(crate) fn is_interleaved(&self) -> bool {
        self.response.is_interleaved()
    }

    pub(crate) fn address_end(&self) -> Result<usize, AkitaError> {
        self.response.end()
    }

    /// Four Russians subset-sum tables over `SRE` of the four signed residue
    /// classes of one coefficient factor vector `z`.
    fn tables(&self, z: &[E]) -> Result<Vec<E>, AkitaError> {
        let mut tables = Vec::new();
        tables
            .try_reserve_exact((4 * PARITY_CHUNKS) << PARITY_CHUNK_BITS)
            .map_err(|_| AkitaError::InvalidProof)?;
        for k in 0..4 {
            let mut signed = [E::zero(); 162];
            for (c, slot) in signed.iter_mut().enumerate() {
                let value = *z.get(4 * c + k).ok_or(AkitaError::InvalidProof)?;
                *slot = if c % 2 == 0 { value } else { -value };
            }
            let mut sums = [E::zero(); 162];
            shifted_remainder_evaluations::<E, PlusTrinomial>(&signed, self.alpha, &mut sums)
                .map_err(|error| AkitaError::InvalidInput(error.to_string()))?;
            for chunk in 0..PARITY_CHUNKS {
                let start = tables.len();
                tables.push(E::zero());
                for mask in 1usize..1 << PARITY_CHUNK_BITS {
                    let bit = chunk * PARITY_CHUNK_BITS + mask.trailing_zeros() as usize;
                    let rest = *tables
                        .get(start + (mask & (mask - 1)))
                        .ok_or(AkitaError::InvalidProof)?;
                    tables.push(match sums.get(bit) {
                        Some(&value) => rest + value,
                        None => rest,
                    });
                }
            }
        }
        Ok(tables)
    }

    /// Interleaved runs: the response lanes of one run share the
    /// coefficient factors `z_run`, so each row quad reads the tables of its
    /// run, built once per run, weighted by the low digit's lane factor.
    fn evaluate_interleaved(&self, eq: &RootEq<E>) -> Result<E, AkitaError> {
        let lanes_eq = eq.segment(&self.response)?;
        let mut run_tables: Vec<Option<Vec<E>>> = Vec::new();
        run_tables
            .try_reserve_exact(lanes_eq.runs())
            .map_err(|_| AkitaError::InvalidProof)?;
        run_tables.resize(lanes_eq.runs(), None);
        let mut sum = E::zero();
        for (quad, rows) in self.rows.chunks(4).enumerate() {
            let (run, lane) = lanes_eq.lane(self.element(4 * quad)?, 0)?;
            let slot = run_tables.get_mut(run).ok_or(AkitaError::InvalidProof)?;
            let tables = match slot {
                Some(tables) => tables,
                None => slot.insert(self.tables(lanes_eq.coefficients(run)?)?),
            };
            let mut lanes = E::zero();
            for (k, words) in rows.iter().enumerate() {
                let table = (k * PARITY_CHUNKS) << PARITY_CHUNK_BITS;
                for chunk in 0..PARITY_CHUNKS {
                    let bit = chunk * PARITY_CHUNK_BITS;
                    let word = *words.get(bit / 64).ok_or(AkitaError::InvalidProof)?;
                    let mask = (word >> (bit % 64)) as usize & ((1 << PARITY_CHUNK_BITS) - 1);
                    lanes += *tables
                        .get(table + (chunk << PARITY_CHUNK_BITS) + mask)
                        .ok_or(AkitaError::InvalidProof)?;
                }
            }
            sum += lane * lanes;
        }
        Ok(self.batch * sum)
    }

    /// Add every row's kernel to the low digit lanes of a dense table, in
    /// parallel over coefficient rows. Row `r` weighs packed coefficient
    /// `4c + r mod 4` of its element's low digit lane.
    pub(crate) fn fill_interleaved(&self, table: &mut [E]) -> Result<(), AkitaError> {
        let digits = self.response.digits();
        for start in (0..self.rows.len()).step_by(WEIGH_BATCH) {
            let end = self.rows.len().min(start + WEIGH_BATCH);
            let kernels = weigh_units(start..end, |row| self.kernel(row))?;
            let lanes = checked::product([self.element(start)?, digits])
                .zip(
                    checked::sum([self.element(end - 1)?, 1])
                        .and_then(|last| checked::product([last, digits])),
                )
                .map(|(first, last)| first..last)
                .ok_or(AkitaError::InvalidProof)?;
            self.response
                .fill_lanes(table, lanes, Some(0), 648, |lane, packed| {
                    let row = (lane / digits)
                        .checked_sub(self.first_element)
                        .and_then(|element| checked::mul_add(element, 4, packed % 4))
                        .ok_or(AkitaError::InvalidProof)?;
                    let Some(kernel) = row.checked_sub(start).and_then(|row| kernels.get(row))
                    else {
                        return Ok(E::zero());
                    };
                    let coefficient = packed / 4;
                    let weight = *kernel.get(coefficient).ok_or(AkitaError::InvalidProof)?;
                    Ok(if coefficient % 2 == 0 {
                        self.batch * weight
                    } else {
                        -(self.batch * weight)
                    })
                })?;
        }
        Ok(())
    }

    /// Stream every row's kernel onto interleaved response lanes,
    /// coefficient by coefficient over each batch of rows.
    fn visit_interleaved(
        &self,
        mut visit: impl FnMut(usize, E) -> Result<(), AkitaError>,
    ) -> Result<(), AkitaError> {
        let step = self.response.step();
        for start in (0..self.rows.len()).step_by(WEIGH_BATCH) {
            let end = self.rows.len().min(start + WEIGH_BATCH);
            let kernels = weigh_units(start..end, |row| self.kernel(row))?;
            let bases = (start..end)
                .map(|row| self.response.address(self.element(row)?, 0, row % 4))
                .collect::<Result<Vec<_>, AkitaError>>()?;
            for coefficient in 0..162 {
                let offset = 4 * coefficient * step;
                let sign = if coefficient % 2 == 0 {
                    self.batch
                } else {
                    -self.batch
                };
                for (kernel, &base) in kernels.iter().zip(&bases) {
                    let weight = kernel.get(coefficient).ok_or(AkitaError::InvalidProof)?;
                    visit(base + offset, sign * *weight)?;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn evaluate(&self, eq: &RootEq<E>) -> Result<E, AkitaError> {
        if self.is_interleaved() {
            return self.evaluate_interleaved(eq);
        }
        let low = eq.low();
        let mut tables = Vec::new();
        tables
            .try_reserve_exact((4 * PARITY_CHUNKS) << PARITY_CHUNK_BITS)
            .map_err(|_| AkitaError::InvalidProof)?;
        for k in 0..4 {
            let mut signed = [E::zero(); 162];
            for (c, slot) in signed.iter_mut().enumerate() {
                let value = *low.get(4 * c + k).ok_or(AkitaError::InvalidProof)?;
                *slot = if c % 2 == 0 { value } else { -value };
            }
            let mut sums = [E::zero(); 162];
            shifted_remainder_evaluations::<E, PlusTrinomial>(&signed, self.alpha, &mut sums)
                .map_err(|error| AkitaError::InvalidInput(error.to_string()))?;
            for chunk in 0..PARITY_CHUNKS {
                let start = tables.len();
                tables.push(E::zero());
                for mask in 1usize..1 << PARITY_CHUNK_BITS {
                    let bit = chunk * PARITY_CHUNK_BITS + mask.trailing_zeros() as usize;
                    let rest = *tables
                        .get(start + (mask & (mask - 1)))
                        .ok_or(AkitaError::InvalidProof)?;
                    tables.push(match sums.get(bit) {
                        Some(&value) => rest + value,
                        None => rest,
                    });
                }
            }
        }
        let mut sum = E::zero();
        for (quad, rows) in self.rows.chunks(4).enumerate() {
            let mut lanes = E::zero();
            for (k, words) in rows.iter().enumerate() {
                let table = (k * PARITY_CHUNKS) << PARITY_CHUNK_BITS;
                for chunk in 0..PARITY_CHUNKS {
                    let bit = chunk * PARITY_CHUNK_BITS;
                    let word = *words.get(bit / 64).ok_or(AkitaError::InvalidProof)?;
                    let mask = (word >> (bit % 64)) as usize & ((1 << PARITY_CHUNK_BITS) - 1);
                    lanes += *tables
                        .get(table + (chunk << PARITY_CHUNK_BITS) + mask)
                        .ok_or(AkitaError::InvalidProof)?;
                }
            }
            let base = self.response.base(self.element(4 * quad)?, 0)?;
            if eq.low_offset(base) != 0 {
                return Err(AkitaError::InvalidSetup(
                    "root lane does not start an equality block".into(),
                ));
            }
            sum += eq.high(base)? * lanes;
        }
        Ok(self.batch * sum)
    }

    /// `SRE(bits_r, alpha)`, the shifted-remainder kernel of row `r`.
    fn kernel(&self, row: usize) -> Result<[E; 162], AkitaError> {
        let words = self.rows.get(row).ok_or(AkitaError::InvalidProof)?;
        let multiplier: [E; 162] = std::array::from_fn(|index| {
            let word = words.get(index / 64).copied().unwrap_or(0);
            E::from_u64((word >> (index % 64)) & 1)
        });
        let mut kernel = [E::zero(); 162];
        shifted_remainder_evaluations::<E, PlusTrinomial>(&multiplier, self.alpha, &mut kernel)
            .map_err(|error| AkitaError::InvalidInput(error.to_string()))?;
        Ok(kernel)
    }

    /// Add the row weights to block profiles. Each response element's low
    /// digit lane takes its four rows in one parallel task when the lanes
    /// are whole blocks; otherwise the addresses stream one by one.
    pub(crate) fn emit(&self, profiles: &mut ProfileBuilder<E>) -> Result<(), AkitaError> {
        let width = profiles.width();
        if self.is_interleaved() || !self.response.stride()?.is_multiple_of(width) {
            return self.visit(|address, value| profiles.add(address, value));
        }
        let bases = (0..self.rows.len().div_ceil(4))
            .map(|quad| self.response.base(self.element(4 * quad)?, 0))
            .collect::<Result<Vec<_>, _>>()?;
        profiles.add_lanes(&bases, self.response.degree(), |run, lanes| {
            let lane_rows = lanes.len() / run.len().max(1);
            for (quad, lane) in run.zip(lanes.chunks_exact_mut(lane_rows)) {
                for row in 4 * quad..self.rows.len().min(4 * quad + 4) {
                    for (coefficient, weight) in self.kernel(row)?.into_iter().enumerate() {
                        let signed = if coefficient % 2 == 0 {
                            weight
                        } else {
                            -weight
                        };
                        let offset = 4 * coefficient + row % 4;
                        *lane
                            .get_mut(offset / width)
                            .and_then(|slots| slots.get_mut(offset % width))
                            .ok_or(AkitaError::InvalidProof)? += self.batch * signed;
                    }
                }
            }
            Ok(())
        })
    }

    /// Each row's shifted-remainder kernel is computed in batches through
    /// [`weigh_units`]; the weights are then streamed in row order.
    pub(crate) fn visit(
        &self,
        mut visit: impl FnMut(usize, E) -> Result<(), AkitaError>,
    ) -> Result<(), AkitaError> {
        if self.is_interleaved() {
            return self.visit_interleaved(visit);
        }
        for start in (0..self.rows.len()).step_by(WEIGH_BATCH) {
            let end = self.rows.len().min(start + WEIGH_BATCH);
            for (row, kernel) in (start..end).zip(weigh_units(start..end, |row| self.kernel(row))?)
            {
                let base = self.response.base(self.element(row)?, 0)?;
                for (coefficient, weight) in kernel.into_iter().enumerate() {
                    let signed = if coefficient % 2 == 0 {
                        weight
                    } else {
                        -weight
                    };
                    visit(base + 4 * coefficient + row % 4, self.batch * signed)?;
                }
            }
        }
        Ok(())
    }
}

/// The terminal identities' column part: every authenticated U column of the
/// claimed owner against its value multiplier and its parity challenge.
///
/// Column `j` weighs natural coefficient `c` of its partials lane by
/// `value_batch * SRE(bits_j, alpha)[c] - parity_batch * SRE(chi_j, alpha)[c]`.
/// Partials lanes are aligned, so by the Hankel symmetry of the shifted
/// remainders the column reads `high * sum_s (value_batch * bits_j[s] -
/// parity_batch * chi_j[s]) * P[s]`, where `P = SRE(low[o..o + 162], alpha)`
/// for the lane's low offset `o`. Bits and challenge coefficients lie in
/// `{-1, 0, 1}`, so each column costs additions only. The prover needs each
/// column's full kernel, which one shifted-remainder pass of the combined
/// multiplier gives.
#[derive(Clone, Debug)]
pub(crate) struct PartialColumnWeights<E: Field> {
    partials: SegmentLanes,
    table_len: usize,
    alpha: E,
    /// Parity then value batching weights.
    batches: [E; 2],
    first_element: usize,
    /// Canonical column weights as little-endian words.
    columns: Vec<[u64; 3]>,
    challenges: PreparedBinaryScalarChallenges,
}

impl<E: Field> PartialColumnWeights<E> {
    pub(crate) fn table_len(&self) -> usize {
        self.table_len
    }

    fn base(&self, column: usize) -> Result<usize, AkitaError> {
        checked::sum([self.first_element, column])
            .ok_or(AkitaError::InvalidProof)
            .and_then(|element| self.partials.base(element, 0))
    }

    pub(crate) fn is_interleaved(&self) -> bool {
        self.partials.is_interleaved()
    }

    pub(crate) fn address_end(&self) -> Result<usize, AkitaError> {
        self.partials.end()
    }

    /// Interleaved runs: the partials lanes of one run share the
    /// coefficient factors `z_run`, so each column reads
    /// `P = SRE(z_run, alpha)` of its run, weighted by its lane factor.
    fn evaluate_interleaved(&self, eq: &RootEq<E>) -> Result<E, AkitaError> {
        let lanes_eq = eq.segment(&self.partials)?;
        let mut patterns: Vec<Option<[E; 162]>> = vec![None; lanes_eq.runs()];
        let (mut values, mut parities) = (E::zero(), E::zero());
        for (column, words) in self.columns.iter().enumerate() {
            let element =
                checked::sum([self.first_element, column]).ok_or(AkitaError::InvalidProof)?;
            let challenge = self.challenges.support(element)?;
            let (run, lane) = lanes_eq.lane(element, 0)?;
            let slot = patterns.get_mut(run).ok_or(AkitaError::InvalidProof)?;
            let sums = match slot {
                Some(sums) => sums,
                None => {
                    let z = lanes_eq
                        .coefficients(run)?
                        .get(..162)
                        .ok_or(AkitaError::InvalidProof)?;
                    let mut sums = [E::zero(); 162];
                    shifted_remainder_evaluations::<E, PlusTrinomial>(z, self.alpha, &mut sums)
                        .map_err(|error| AkitaError::InvalidInput(error.to_string()))?;
                    slot.insert(sums)
                }
            };
            let (mut value, mut parity) = (E::zero(), E::zero());
            for (s, &sum) in sums.iter().enumerate() {
                if (words.get(s / 64).copied().unwrap_or(0) >> (s % 64)) & 1 == 1 {
                    value += sum;
                }
            }
            for &(s, negative) in challenge {
                let sum = *sums.get(s).ok_or(AkitaError::InvalidProof)?;
                parity += if negative { -sum } else { sum };
            }
            values += lane * value;
            parities += lane * parity;
        }
        Ok(self.batches[1] * values - self.batches[0] * parities)
    }

    pub(crate) fn evaluate(&self, eq: &RootEq<E>) -> Result<E, AkitaError> {
        if self.is_interleaved() {
            return self.evaluate_interleaved(eq);
        }
        let mut patterns: Vec<(usize, [E; 162])> = Vec::new();
        let (mut values, mut parities) = (E::zero(), E::zero());
        for (column, words) in self.columns.iter().enumerate() {
            let challenge = self.challenges.support(
                checked::sum([self.first_element, column]).ok_or(AkitaError::InvalidProof)?,
            )?;
            let base = self.base(column)?;
            let offset = eq.low_offset(base);
            let pattern = match patterns.iter().position(|(start, _)| *start == offset) {
                Some(index) => index,
                None => {
                    let low = checked::range(offset, 162)
                        .and_then(|range| eq.low().get(range))
                        .ok_or(AkitaError::InvalidProof)?;
                    let mut sums = [E::zero(); 162];
                    shifted_remainder_evaluations::<E, PlusTrinomial>(low, self.alpha, &mut sums)
                        .map_err(|error| AkitaError::InvalidInput(error.to_string()))?;
                    patterns.push((offset, sums));
                    patterns.len() - 1
                }
            };
            let sums = &patterns.get(pattern).ok_or(AkitaError::InvalidProof)?.1;
            let (mut value, mut parity) = (E::zero(), E::zero());
            for (s, &sum) in sums.iter().enumerate() {
                if (words.get(s / 64).copied().unwrap_or(0) >> (s % 64)) & 1 == 1 {
                    value += sum;
                }
            }
            for &(s, negative) in challenge {
                let sum = *sums.get(s).ok_or(AkitaError::InvalidProof)?;
                parity += if negative { -sum } else { sum };
            }
            let high = eq.high(base)?;
            values += high * value;
            parities += high * parity;
        }
        Ok(self.batches[1] * values - self.batches[0] * parities)
    }

    pub(crate) fn visit(
        &self,
        mut visit: impl FnMut(usize, E) -> Result<(), AkitaError>,
    ) -> Result<(), AkitaError> {
        for (column, words) in self.columns.iter().enumerate() {
            let challenge = self.challenges.support(
                checked::sum([self.first_element, column]).ok_or(AkitaError::InvalidProof)?,
            )?;
            let mut multiplier = [E::zero(); 162];
            for (index, slot) in multiplier.iter_mut().enumerate() {
                let bit = (words.get(index / 64).copied().unwrap_or(0) >> (index % 64)) & 1;
                *slot = self.batches[1] * E::from_u64(bit);
            }
            for &(s, negative) in challenge {
                let slot = multiplier.get_mut(s).ok_or(AkitaError::InvalidProof)?;
                *slot += if negative {
                    self.batches[0]
                } else {
                    -self.batches[0]
                };
            }
            let mut kernel = [E::zero(); 162];
            shifted_remainder_evaluations::<E, PlusTrinomial>(&multiplier, self.alpha, &mut kernel)
                .map_err(|error| AkitaError::InvalidInput(error.to_string()))?;
            let base = self.base(column)?;
            let step = self.partials.step();
            for (coefficient, weight) in kernel.into_iter().enumerate() {
                visit(base + coefficient * step, weight)?;
            }
        }
        Ok(())
    }
}

/// Validate and lift the replayed bounded-weight binary fold challenges.
pub fn binary_scalar_challenges(
    descriptor: &BinarySourceDescriptor,
    challenges: &Challenges,
) -> Result<Vec<[i128; 162]>, AkitaError> {
    scalar_challenges(
        challenges,
        descriptor.polynomials().len(),
        descriptor.index_map().columns(),
    )
}

pub(super) fn scalar_challenges(
    challenges: &Challenges,
    owners: usize,
    columns: usize,
) -> Result<Vec<[i128; 162]>, AkitaError> {
    if challenges.num_claims() != owners || challenges.num_live_blocks_per_claim() != columns {
        return Err(AkitaError::InvalidProof);
    }
    challenges
        .as_slice()
        .iter()
        .map(|challenge| {
            validate_scalar_challenge(challenge)?;
            dense_scalar_challenge(challenge)
        })
        .collect()
}

/// Weight and sign checks shared by the dense and sparse scalar views.
fn validate_scalar_challenge(challenge: &SparseChallenge) -> Result<(), AkitaError> {
    challenge.validate_dyn(162)?;
    if challenge.positions.len() > FoldChallengeDistribution::BinaryRoot.weight()
        || challenge
            .coeffs
            .iter()
            .any(|&coefficient| coefficient != -1 && coefficient != 1)
    {
        return Err(AkitaError::InvalidProof);
    }
    Ok(())
}

fn dense_scalar_challenge(challenge: &SparseChallenge) -> Result<[i128; 162], AkitaError> {
    let mut scalar = [0; 162];
    for (&position, &coefficient) in challenge.positions.iter().zip(&challenge.coeffs) {
        *scalar
            .get_mut(position as usize)
            .ok_or(AkitaError::InvalidProof)? = i128::from(coefficient);
    }
    Ok(scalar)
}

/// Standard scalar-ring geometry for the bounded U and carry segments.
pub fn binary_scalar_geometry() -> Result<RelationRowGeometry, AkitaError> {
    RelationRowGeometry::for_polynomial(RelationPolynomial::plus_trinomial(162)?, 1, 256)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn challenge(terms: &[(u32, i8)]) -> SparseChallenge {
        SparseChallenge {
            positions: terms.iter().map(|&(position, _)| position).collect(),
            coeffs: terms.iter().map(|&(_, coefficient)| coefficient).collect(),
        }
    }

    /// The sparse view read from the dense scalar, the original construction.
    fn dense_rows(challenges: &Challenges) -> Result<Vec<ScalarChallengeSupport>, AkitaError> {
        Ok(
            scalar_challenges(challenges, 1, challenges.as_slice().len())?
                .iter()
                .map(|dense| {
                    dense
                        .iter()
                        .enumerate()
                        .filter(|(_, &value)| value != 0)
                        .map(|(position, &value)| (position, value < 0))
                        .collect()
                })
                .collect(),
        )
    }

    /// Increasing positions build the support directly; any other order goes
    /// through the dense scalar. Both match the dense construction, and
    /// malformed challenges fail with the same error.
    #[test]
    fn sparse_scalar_support_matches_the_dense_scalar() {
        let cases = [
            vec![challenge(&[(0, 1), (7, -1), (161, 1)]), challenge(&[])],
            vec![
                challenge(&[(90, -1), (3, 1), (40, -1)]),
                challenge(&[(5, 1)]),
            ],
            vec![challenge(&[(2, 1), (162, -1)])],
            vec![challenge(&[(2, 1), (2, -1)])],
            vec![challenge(&[(4, 2)])],
            vec![challenge(&[(4, 0)])],
            vec![
                challenge(&[(9, 1), (4, -1)]),
                challenge(&[(4, -1), (9, 1), (3, 1)]),
            ],
        ];
        for challenges in cases {
            let columns = challenges.len();
            let challenges = Challenges::from_sparse(challenges, columns, 1).unwrap();
            let prepared = PreparedBinaryScalarChallenges::from_challenges(&challenges, 1, columns)
                .map(|prepared| prepared.rows.to_vec());
            assert_eq!(prepared, dense_rows(&challenges));
        }
        let challenges = Challenges::from_sparse(vec![challenge(&[(1, 1)])], 1, 1).unwrap();
        assert!(PreparedBinaryScalarChallenges::from_challenges(&challenges, 2, 1).is_err());
        assert!(PreparedBinaryScalarChallenges::from_challenges(&challenges, 1, 2).is_err());
    }
}
