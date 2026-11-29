//! The Stage 3 weight of a typed prefix in aligned blocks of 64 cells.
//!
//! The dense weight is `16 * 2^k'` bytes, but it has little information. On
//! the A tensor it is the row equality times one coefficient factor. On a
//! B/D piece, copy column `j` of period `q` is `beta * K(e)`, and `e` splits
//! by the period's lane-high value: `e = G_0(q) E_0[j] + G_1(q) E_1[j]`, where
//! `G_s(q) = eq(r_hi, lane_high + s + q)` and `E_s[j]` does not depend on `q`
//! (except in a partial last period). `K` is linear, so every 64-cell block is
//! `sum scale * row` over at most two rows of a small pool.

use akita_algebra::eq_poly::EqPolynomial;
use akita_algebra::offset_eq::eq_eval_at_index;
use akita_algebra::ring::ResidueKernelPoint;
use akita_error::{checked, AkitaError};
#[cfg(feature = "parallel")]
use jolt_field::solinas::parallel::*;
use jolt_field::Field;

use super::{
    BinaryAProduct, BinaryTypedPrefix, DigitSegment, A_DEGREE, A_STRIDE, SLOTS, SLOT_BITS,
};
use crate::native_root_relation::SegmentEq;

/// Pool row of zeros; a block term on it is absent.
const ZERO_ROW: u32 = 0;

/// The Stage 3 weight of a typed prefix, served in aligned blocks of 64 cells.
///
/// A *live* block holds the A cells of one live rank and 64-coefficient chunk
/// of one source row, or one column copy of a B/D piece. Every other block is
/// zero in the weight and in the typed setup table. The weights of live block
/// `k` are `scales[k][0] * pool[rows[k][0]] + scales[k][1] * pool[rows[k][1]]`,
/// with row 0 of the pool all zeros and an absent term scaled by zero. Binding the lowest address bit folds the
/// pool rows; the block records do not change.
#[derive(Clone, Debug)]
pub struct TypedPrefixWeights<E> {
    domain_len: usize,
    width: usize,
    pool: Vec<E>,
    blocks: Vec<usize>,
    scales: Vec<[E; 2]>,
    rows: Vec<[u32; 2]>,
}

impl<E: Field> TypedPrefixWeights<E> {
    /// Cells of the prefix domain before any binding.
    pub fn domain_len(&self) -> usize {
        self.domain_len
    }

    /// Current cells per block: 64 halved once per bound bit.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Index of every live block, at 64 cells per block.
    pub fn blocks(&self) -> &[usize] {
        &self.blocks
    }

    /// The sum of several weights on one prefix domain (the slots of a grouped
    /// root): their live blocks side by side, each keeping its own pool rows.
    /// A block may then appear once per part; the weight of a block is the sum
    /// over its records, which is what the Stage 3 kernel computes (it adds the
    /// records of a repeated block).
    pub fn sum(parts: Vec<Self>) -> Result<Self, AkitaError> {
        let mut parts = parts.into_iter();
        let mut total = parts.next().ok_or(AkitaError::InvalidProof)?;
        for part in parts {
            if part.domain_len != total.domain_len || part.width != total.width {
                return Err(AkitaError::InvalidInput(
                    "summed typed prefix weights differ in domain or width".into(),
                ));
            }
            let offset = u32::try_from(total.pool.len() / total.width)
                .map_err(|_| AkitaError::InvalidProof)?;
            total.pool.extend_from_slice(&part.pool);
            total.blocks.extend_from_slice(&part.blocks);
            total.scales.extend_from_slice(&part.scales);
            for rows in part.rows {
                total.rows.push(
                    rows.map(|row| row.checked_add(offset).ok_or(AkitaError::InvalidProof))
                        .into_iter()
                        .collect::<Result<Vec<_>, _>>()?
                        .try_into()
                        .map_err(|_| AkitaError::InvalidProof)?,
                );
            }
            if total.pool.len() / total.width > u32::MAX as usize {
                return Err(AkitaError::InvalidProof);
            }
        }
        Ok(total)
    }

    /// The two `(scale, row)` terms of live block `live` at the current
    /// width; its weights are `scale_0 * row_0 + scale_1 * row_1`. An absent
    /// term has scale zero.
    pub fn block_terms(&self, live: usize) -> Result<[(E, &[E]); 2], AkitaError> {
        let (scales, rows) = self
            .scales
            .get(live)
            .zip(self.rows.get(live))
            .ok_or(AkitaError::InvalidProof)?;
        Ok([
            (scales[0], self.row(rows[0])?),
            (scales[1], self.row(rows[1])?),
        ])
    }

    /// Bind the lowest unbound address bit to `challenge`.
    pub fn bind(&mut self, challenge: E) -> Result<(), AkitaError> {
        if self.width < 2 {
            return Err(AkitaError::InvalidInput(
                "typed prefix weight blocks are fully bound".into(),
            ));
        }
        // Rows are contiguous and of even width, so one pairwise fold over
        // the pool folds every row.
        let half = self.pool.len() / 2;
        for index in 0..half {
            let (low, high) = (self.pool[2 * index], self.pool[2 * index + 1]);
            self.pool[index] = low + challenge * (high - low);
        }
        self.pool.truncate(half);
        self.width /= 2;
        Ok(())
    }

    fn row(&self, row: u32) -> Result<&[E], AkitaError> {
        let start = checked::product([row as usize, self.width]).ok_or(AkitaError::InvalidProof)?;
        self.pool
            .get(start..)
            .and_then(|rows| rows.get(..self.width))
            .ok_or(AkitaError::InvalidProof)
    }
}

/// Pool and block records under construction.
struct Builder<E> {
    pool: Vec<E>,
    blocks: Vec<usize>,
    scales: Vec<[E; 2]>,
    rows: Vec<[u32; 2]>,
}

impl<E: Field> Builder<E> {
    fn push_row(&mut self, row: &[E]) -> Result<u32, AkitaError> {
        let index = u32::try_from(self.pool.len() / SLOTS).map_err(|_| AkitaError::InvalidProof)?;
        if row.len() != SLOTS {
            return Err(AkitaError::InvalidProof);
        }
        self.pool.extend_from_slice(row);
        Ok(index)
    }

    fn push_block(&mut self, cell: usize, scales: [E; 2], rows: [u32; 2]) {
        self.blocks.push(cell >> SLOT_BITS);
        self.scales.push(scales);
        self.rows.push(rows);
    }

    /// Append `count` blocks in order, block `k` being `block(k)` as
    /// `(cell, scales, rows)`; the same records as `count` pushes, built in
    /// parallel.
    fn extend_blocks(
        &mut self,
        count: usize,
        block: impl Fn(usize) -> (usize, [E; 2], [u32; 2]) + Sync + Send,
    ) {
        #[cfg(feature = "parallel")]
        {
            let block = &block;
            self.blocks
                .par_extend((0..count).into_par_iter().map(|k| block(k).0 >> SLOT_BITS));
            self.scales
                .par_extend((0..count).into_par_iter().map(|k| block(k).1));
            self.rows
                .par_extend((0..count).into_par_iter().map(|k| block(k).2));
        }
        #[cfg(not(feature = "parallel"))]
        for k in 0..count {
            let (cell, scales, rows) = block(k);
            self.push_block(cell, scales, rows);
        }
    }
}

impl BinaryTypedPrefix {
    /// The Stage 3 weights of the typed prefix, as live 64-cell blocks over a
    /// small pool of rows: the A product, then every B/D column copy
    /// `batch_row * K(e)`, where `e` holds the root-point equality of the
    /// copy's digits and `K` is the residue kernel at alpha. Expanding the
    /// blocks gives the dense table exactly.
    pub fn prover_weight_blocks<E: Field>(
        &self,
        a: &BinaryAProduct<E>,
        root_point: &[E],
        alpha: E,
        batches: [&[E]; 2],
        prefix_len: usize,
    ) -> Result<TypedPrefixWeights<E>, AkitaError> {
        self.prover_weight_blocks_at(a, root_point, alpha, batches, prefix_len, None, self)
    }

    /// `layout` places the B/D column copies: this prefix itself, or the
    /// envelope prefix of a grouped root ([`Self::check_envelope`]), whose
    /// copies of the first periods hold the same setup columns.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prover_weight_blocks_at<E: Field>(
        &self,
        a: &BinaryAProduct<E>,
        root_point: &[E],
        alpha: E,
        batches: [&[E]; 2],
        prefix_len: usize,
        starts: Option<&[usize]>,
        layout: &Self,
    ) -> Result<TypedPrefixWeights<E>, AkitaError> {
        self.validate_prefix(prefix_len)?;
        layout.validate_prefix(prefix_len)?;
        self.check_envelope(layout)?;
        self.validate_batches(batches)?;
        let mut builder = Builder {
            pool: vec![E::zero(); SLOTS],
            blocks: Vec::new(),
            scales: Vec::new(),
            rows: Vec::new(),
        };
        // A: one pool row per live rank and coefficient chunk, shared by
        // every source row.
        let terms = a.factor_terms()?;
        if terms.len() == 1 {
            let (index, coefficient) = terms.first().ok_or(AkitaError::InvalidProof)?;
            if coefficient.len() != self.a.row_stride || index.len() < self.a.rows {
                return Err(AkitaError::InvalidProof);
            }
            let chunks = A_DEGREE.div_ceil(SLOTS);
            let mut a_rows = Vec::new();
            for rank in 0..self.a_rank {
                for chunk in 0..chunks {
                    let start = checked::mul_add(rank, A_STRIDE, chunk * SLOTS)
                        .ok_or(AkitaError::InvalidProof)?;
                    let row = coefficient
                        .get(start..)
                        .and_then(|row| row.get(..SLOTS))
                        .ok_or(AkitaError::InvalidProof)?;
                    a_rows.push((start, builder.push_row(row)?));
                }
            }
            // One block per source row and pool row, source-row major.
            let row_weights = index.get(..self.a.rows).ok_or(AkitaError::InvalidProof)?;
            let (stride, per_row) = (self.a.row_stride, a_rows.len());
            let count = checked::product([self.a.rows, per_row]).ok_or(AkitaError::InvalidProof)?;
            checked::product([self.a.rows, stride]).ok_or(AkitaError::InvalidProof)?;
            builder.extend_blocks(count, |block| {
                let (source_row, (start, row)) = (block / per_row, a_rows[block % per_row]);
                (
                    source_row * stride + start,
                    [row_weights[source_row], E::zero()],
                    [row, ZERO_ROW],
                )
            });
        } else {
            for source_row in 0..self.a.rows {
                let base = checked::product([source_row, self.a.row_stride])
                    .ok_or(AkitaError::InvalidProof)?;
                for rank in 0..self.a_rank {
                    for chunk in 0..A_DEGREE.div_ceil(SLOTS) {
                        let start = checked::mul_add(rank, A_STRIDE, chunk * SLOTS)
                            .ok_or(AkitaError::InvalidProof)?;
                        let mut row = [E::zero(); SLOTS];
                        for (index, coefficient) in &terms {
                            if coefficient.len() != self.a.row_stride || index.len() < self.a.rows {
                                return Err(AkitaError::InvalidProof);
                            }
                            let scale = *index.get(source_row).ok_or(AkitaError::InvalidProof)?;
                            let coefficients = coefficient
                                .get(start..)
                                .and_then(|c| c.get(..SLOTS))
                                .ok_or(AkitaError::InvalidProof)?;
                            for (target, &value) in row.iter_mut().zip(coefficients) {
                                *target += scale * value;
                            }
                        }
                        let row = builder.push_row(&row)?;
                        builder.push_block(base + start, [E::one(), E::zero()], [row, ZERO_ROW]);
                    }
                }
            }
        }
        let kernel = ResidueKernelPoint::new(alpha, SLOTS)?;
        for (segment_index, segment) in self.segments.iter().enumerate() {
            if segment.lanes.is_interleaved() {
                if starts.is_some() {
                    return Err(AkitaError::InvalidInput(
                        "translated typed prefix requires padded-stride root lanes".into(),
                    ));
                }
                let row_batches = *batches.get(segment.role).ok_or(AkitaError::InvalidProof)?;
                self.interleaved_blocks(
                    &mut builder,
                    &kernel,
                    segment_index,
                    segment,
                    root_point,
                    row_batches,
                )?;
                continue;
            }
            let stride_bits = segment.lanes.stride()?.trailing_zeros() as usize;
            let period_bits = segment.period.trailing_zeros() as usize;
            let lane_end =
                checked::sum([stride_bits, period_bits]).ok_or(AkitaError::InvalidProof)?;
            let coefficient_eq = EqPolynomial::evals(
                root_point
                    .get(..stride_bits)
                    .ok_or(AkitaError::InvalidProof)?,
            )?;
            let lane_eq = EqPolynomial::evals(
                root_point
                    .get(stride_bits..lane_end)
                    .ok_or(AkitaError::InvalidProof)?,
            )?;
            let lane_point = root_point.get(lane_end..).ok_or(AkitaError::InvalidProof)?;
            let start = match starts {
                Some(starts) => *starts.get(segment_index).ok_or(AkitaError::InvalidProof)?,
                None => segment.lanes.start(),
            };
            let window = checked::pow2(lane_end).ok_or(AkitaError::InvalidProof)?;
            let low_start = start % window;
            let first_lane = segment.lanes.start() / segment.lanes.stride()?;
            let low_lane = first_lane & (segment.period - 1);
            let count = segment.lane_count();
            let degree = segment.lanes.degree();
            let shift = segment.offset % SLOTS;
            // Variant 0 is a full period; variant 1, when present, is the
            // partial last period with `count mod period` live lanes.
            let partial = count % segment.period;
            let mut profiles = Vec::new();
            for live in [segment.period, partial]
                .into_iter()
                .filter(|&live| live > 0)
            {
                for column in 0..segment.columns {
                    let mut equality = [[E::zero(); SLOTS]; 2];
                    let mut present = [false; 2];
                    for slot in 0..SLOTS {
                        let Some(local) = checked::mul_add(column, SLOTS, slot)
                            .and_then(|local| local.checked_sub(shift))
                        else {
                            continue;
                        };
                        let (lane, coefficient) = (local / degree, local % degree);
                        if lane >= live {
                            continue;
                        }
                        // The lane-high value of `first_lane + q * period + lane` is
                        // `(first_lane >> period_bits) + high + q`.
                        let (high, weight) = if starts.is_some() {
                            let address =
                                checked::mul_add(lane, segment.lanes.stride()?, low_start)
                                    .and_then(|base| checked::sum([base, coefficient]))
                                    .ok_or(AkitaError::InvalidProof)?;
                            (
                                address / window,
                                eq_eval_at_index(&root_point[..lane_end], address % window),
                            )
                        } else {
                            (
                                (low_lane + lane) >> period_bits,
                                *coefficient_eq
                                    .get(coefficient)
                                    .ok_or(AkitaError::InvalidProof)?
                                    * *lane_eq
                                        .get((first_lane + lane) & (segment.period - 1))
                                        .ok_or(AkitaError::InvalidProof)?,
                            )
                        };
                        let side = equality.get_mut(high).ok_or(AkitaError::InvalidProof)?;
                        *side.get_mut(slot).ok_or(AkitaError::InvalidProof)? = weight;
                        present[high] = true;
                    }
                    let mut rows = [ZERO_ROW; 2];
                    for ((row, equality), present) in rows.iter_mut().zip(&equality).zip(present) {
                        if present {
                            *row = builder.push_row(&kernel.field_kernel(equality)?)?;
                        }
                    }
                    profiles.push(rows);
                }
            }
            let lane_high = start / window;
            let period_factors = (0..segment.periods)
                .map(|q| [0, 1].map(|side| eq_eval_at_index(lane_point, lane_high + side + q)))
                .collect::<Vec<_>>();
            let row_batches = *batches.get(segment.role).ok_or(AkitaError::InvalidProof)?;
            for piece in layout
                .pieces
                .iter()
                .filter(|piece| piece.segment == segment_index)
            {
                let region = layout
                    .regions
                    .get(piece.region)
                    .ok_or(AkitaError::InvalidProof)?;
                let batch = *row_batches.get(piece.row).ok_or(AkitaError::InvalidProof)?;
                let width = 1usize << piece.width_bits;
                for chunk in 0..1usize << (piece.period_bits + piece.width_bits) {
                    let column = piece.first + (chunk & (width - 1));
                    let q = piece.q0 + (chunk >> piece.width_bits);
                    // An envelope holds periods past this root's last one:
                    // this root weighs none of their copies.
                    if q >= segment.periods {
                        continue;
                    }
                    let variant = usize::from(partial > 0 && q + 1 == segment.periods);
                    let rows = *profiles
                        .get(variant * segment.columns + column)
                        .ok_or(AkitaError::InvalidProof)?;
                    let factors = period_factors.get(q).ok_or(AkitaError::InvalidProof)?;
                    let scales = [0, 1].map(|side| {
                        if rows[side] == ZERO_ROW {
                            E::zero()
                        } else {
                            batch * factors[side]
                        }
                    });
                    let cell = checked::mul_add(chunk, SLOTS, piece.base)
                        .and_then(|local| region.deposit(local))
                        .ok_or(AkitaError::InvalidProof)?;
                    builder.push_block(cell, scales, rows);
                }
            }
        }
        // Live blocks are disjoint and inside the domain. Sorting a copy keeps
        // the check proportional to the live blocks, not to `prefix_len`.
        let block_count = prefix_len >> SLOT_BITS;
        let mut sorted = Vec::new();
        sorted
            .try_reserve_exact(builder.blocks.len())
            .map_err(|_| AkitaError::InvalidProof)?;
        sorted.extend_from_slice(&builder.blocks);
        #[cfg(feature = "parallel")]
        sorted.par_sort_unstable();
        #[cfg(not(feature = "parallel"))]
        sorted.sort_unstable();
        if sorted.last().is_some_and(|&block| block >= block_count)
            || sorted.windows(2).any(|pair| pair[0] == pair[1])
        {
            return Err(AkitaError::InvalidProof);
        }
        Ok(TypedPrefixWeights {
            domain_len: prefix_len,
            width: SLOTS,
            pool: builder.pool,
            blocks: builder.blocks,
            scales: builder.scales,
            rows: builder.rows,
        })
    }

    /// Blocks of one interleaved segment. Copy `(q, j)` holds
    /// `beta * K(e)` with `e[t] = f(l) * z_(l / W)[c]` for the slot's lane
    /// `l = q * period + p` and coefficient `c` ([`SegmentEq`]).
    ///
    /// When `period` divides the run width `W`, the lane factor splits by
    /// bits into `eq(r_[0,b), p) * eq(r_[b,w), q mod (W / period))`, and the
    /// run is `q / (W / period)`: one pool row per run and period column,
    /// scaled per period. A narrower run gives each copy its own row.
    fn interleaved_blocks<E: Field>(
        &self,
        builder: &mut Builder<E>,
        kernel: &ResidueKernelPoint<E>,
        segment_index: usize,
        segment: &DigitSegment,
        root_point: &[E],
        row_batches: &[E],
    ) -> Result<(), AkitaError> {
        let root = SegmentEq::new(root_point, &segment.lanes)?;
        let run = segment.lanes.run().ok_or(AkitaError::InvalidProof)?;
        let period = segment.period;
        let columns = segment.columns;
        let count = segment.lane_count();
        let digits = segment.lanes.digits();
        let pieces = self
            .pieces
            .iter()
            .filter(|piece| piece.segment == segment_index);
        if run.is_multiple_of(period) {
            let period_bits = period.trailing_zeros() as usize;
            let run_bits = run.trailing_zeros() as usize;
            if !count.is_multiple_of(period) {
                return Err(AkitaError::InvalidProof);
            }
            let low_eq = EqPolynomial::evals(
                root_point
                    .get(..period_bits)
                    .ok_or(AkitaError::InvalidProof)?,
            )?;
            let period_point = root_point
                .get(period_bits..run_bits)
                .ok_or(AkitaError::InvalidProof)?;
            let mut rows = Vec::new();
            rows.try_reserve_exact(
                checked::product([root.runs(), columns]).ok_or(AkitaError::InvalidProof)?,
            )
            .map_err(|_| AkitaError::InvalidProof)?;
            for index in 0..root.runs() {
                let z = root.coefficients(index)?;
                for j in 0..columns {
                    let mut equality = [E::zero(); SLOTS];
                    let mut present = false;
                    for (t, value) in equality.iter_mut().enumerate() {
                        if let Some((p, coefficient)) = segment.slot_digit(j, t) {
                            *value = *low_eq.get(p).ok_or(AkitaError::InvalidProof)?
                                * *z.get(coefficient).ok_or(AkitaError::InvalidProof)?;
                            present = true;
                        }
                    }
                    rows.push(if present {
                        builder.push_row(&kernel.field_kernel(&equality)?)?
                    } else {
                        ZERO_ROW
                    });
                }
            }
            let periods_per_run = run / period;
            for piece in pieces {
                let region = self
                    .regions
                    .get(piece.region)
                    .ok_or(AkitaError::InvalidProof)?;
                let batch = *row_batches.get(piece.row).ok_or(AkitaError::InvalidProof)?;
                let width = 1usize << piece.width_bits;
                for chunk in 0..1usize << (piece.period_bits + piece.width_bits) {
                    let column = piece.first + (chunk & (width - 1));
                    let q = piece.q0 + (chunk >> piece.width_bits);
                    let row = *checked::mul_add(q / periods_per_run, columns, column)
                        .and_then(|index| rows.get(index))
                        .ok_or(AkitaError::InvalidProof)?;
                    let scale = if row == ZERO_ROW {
                        E::zero()
                    } else {
                        batch * eq_eval_at_index(period_point, q % periods_per_run)
                    };
                    let cell = checked::mul_add(chunk, SLOTS, piece.base)
                        .and_then(|local| region.deposit(local))
                        .ok_or(AkitaError::InvalidProof)?;
                    builder.push_block(cell, [scale, E::zero()], [row, ZERO_ROW]);
                }
            }
            return Ok(());
        }
        for piece in pieces {
            let region = self
                .regions
                .get(piece.region)
                .ok_or(AkitaError::InvalidProof)?;
            let batch = *row_batches.get(piece.row).ok_or(AkitaError::InvalidProof)?;
            let width = 1usize << piece.width_bits;
            for chunk in 0..1usize << (piece.period_bits + piece.width_bits) {
                let column = piece.first + (chunk & (width - 1));
                let q = piece.q0 + (chunk >> piece.width_bits);
                let mut equality = [E::zero(); SLOTS];
                let mut present = false;
                for (t, value) in equality.iter_mut().enumerate() {
                    let Some((p, coefficient)) = segment.slot_digit(column, t) else {
                        continue;
                    };
                    let lane = checked::mul_add(q, period, p).ok_or(AkitaError::InvalidProof)?;
                    if lane >= count {
                        continue;
                    }
                    let (index, factor) = root.lane(lane / digits, lane % digits)?;
                    *value = factor
                        * *root
                            .coefficients(index)?
                            .get(coefficient)
                            .ok_or(AkitaError::InvalidProof)?;
                    present = true;
                }
                let (scale, row) = if present {
                    (batch, builder.push_row(&kernel.field_kernel(&equality)?)?)
                } else {
                    (E::zero(), ZERO_ROW)
                };
                let cell = checked::mul_add(chunk, SLOTS, piece.base)
                    .and_then(|local| region.deposit(local))
                    .ok_or(AkitaError::InvalidProof)?;
                builder.push_block(cell, [scale, E::zero()], [row, ZERO_ROW]);
            }
        }
        Ok(())
    }
}
