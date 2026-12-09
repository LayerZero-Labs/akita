//! Evaluate the two completion matrix adjoints together over the shared prefix.

use super::*;
use crate::pad_commit::RingAdjointKernel;
use crate::sigma::FIRST_MSG_RING_DIM;
use crate::sumcheck::SplitEqLe;
use akita_error::checked::{pow2, product, range};

const TILE_ELEMS: usize = 8192;

/// One matrix term. Each coefficient is weighted by the low-tensor contraction
/// for its row and the high equality weight for its column.
struct MatrixTerm<F> {
    start: usize,
    end: usize,
    ring_dim: usize,
    rows: Vec<F>,
    columns: Vec<F>,
}

fn invalid_geometry() -> AkitaError {
    AkitaError::InvalidInput("invalid Akita ZK side scan geometry".into())
}

impl<F: Field> MatrixTerm<F> {
    fn new<const D: usize>(
        start: usize,
        cols: usize,
        row_weights: &[F],
        offset: usize,
        point: &[F],
    ) -> Result<Self, AkitaError> {
        let log_d = D.trailing_zeros() as usize;
        if !offset.is_multiple_of(D) || point.len() < log_d {
            return Err(invalid_geometry());
        }
        let (low, high) = point.split_at(log_d);
        let column_range = range(offset / D, cols).ok_or_else(invalid_geometry)?;
        if column_range.end > pow2(point.len() - log_d).ok_or_else(invalid_geometry)? {
            return Err(invalid_geometry());
        }
        let high = SplitEqLe::new(high);
        let columns = column_range.map(|index| high.eval(index)).collect();
        Self::from_tensors(
            start,
            columns,
            row_weights,
            &RingAdjointKernel::<F, D>::new(low),
        )
    }

    fn from_tensors<const D: usize>(
        start: usize,
        columns: Vec<F>,
        row_weights: &[F],
        kernel: &RingAdjointKernel<F, D>,
    ) -> Result<Self, AkitaError> {
        if columns.is_empty()
            || row_weights.is_empty()
            || !row_weights.len().is_multiple_of(D)
            || !start.is_multiple_of(D)
        {
            return Err(invalid_geometry());
        }
        let end = product([columns.len(), row_weights.len()])
            .and_then(|len| start.checked_add(len))
            .ok_or_else(invalid_geometry)?;
        let rows = row_weights
            .chunks_exact(D)
            .flat_map(|row| kernel.convolve(row))
            .collect();
        Ok(Self {
            start,
            end,
            ring_dim: D,
            rows,
            columns,
        })
    }

    fn rings_in_tile(
        &self,
        tile_start: usize,
        tile_len: usize,
    ) -> impl Iterator<Item = (usize, &[F], F)> {
        let start = tile_start.max(self.start);
        let end = (tile_start + tile_len).min(self.end);
        (start..end).step_by(self.ring_dim).map(move |index| {
            let ring = (index - self.start) / self.ring_dim;
            let row = ring / self.columns.len() * self.ring_dim;
            let col = ring % self.columns.len();
            (
                index - tile_start,
                &self.rows[row..row + self.ring_dim],
                self.columns[col],
            )
        })
    }
}

fn eval_tile<F: Field>(terms: &[MatrixTerm<F>], start: usize, values: &[F]) -> F {
    let mut active = terms
        .iter()
        .filter(|term| term.start < start + values.len() && start < term.end);
    let Some(first) = active.next() else {
        return F::zero();
    };
    let Some(second) = active.next() else {
        return first.rings_in_tile(start, values.len()).fold(
            F::zero(),
            |acc, (offset, row, col)| {
                F::dot_product(row, &values[offset..offset + row.len()]).mul_add(col, acc)
            },
        );
    };
    let mut coefficients = [F::zero(); TILE_ELEMS];
    for term in [first, second].into_iter().chain(active) {
        for (offset, row, col) in term.rings_in_tile(start, values.len()) {
            for (dst, &weight) in coefficients[offset..offset + row.len()].iter_mut().zip(row) {
                *dst = weight.mul_add(col, *dst);
            }
        }
    }
    F::dot_product(&coefficients[..values.len()], values)
}

/// The block index occupies independent high bits when the block stride is a
/// power of two. Contract those bits before preparing the row kernels.
fn add_anchor_inner<F: Field, const D: usize>(
    terms: &mut Vec<MatrixTerm<F>>,
    cols: usize,
    offset: usize,
    weights_per_block: usize,
    weights: &[F],
    point: &[F],
) -> Result<(), AkitaError> {
    let stride = product([cols, D]).ok_or_else(invalid_geometry)?;
    if weights_per_block == 0 || !weights.len().is_multiple_of(weights_per_block) {
        return Err(invalid_geometry());
    }
    let blocks = weights.chunks_exact(weights_per_block);
    if stride.is_power_of_two() && offset.is_multiple_of(stride) {
        let block_bits = stride.trailing_zeros() as usize;
        let log_d = D.trailing_zeros() as usize;
        let end = range(offset / stride, blocks.len())
            .ok_or_else(invalid_geometry)?
            .end;
        if block_bits > point.len()
            || end > pow2(point.len() - block_bits).ok_or_else(invalid_geometry)?
        {
            return Err(invalid_geometry());
        }
        let block_eq = SplitEqLe::new(&point[block_bits..]);
        let mut folded = vec![F::zero(); weights_per_block];
        for (block, row_weights) in blocks.enumerate() {
            let scale = block_eq.eval(offset / stride + block);
            for (dst, &weight) in folded.iter_mut().zip(row_weights) {
                *dst = scale.mul_add(weight, *dst);
            }
        }
        terms.push(MatrixTerm::from_tensors(
            0,
            eq_table_le(&point[log_d..block_bits]),
            &folded,
            &RingAdjointKernel::<F, D>::new(&point[..log_d]),
        )?);
    } else {
        for (block, weights) in blocks.enumerate() {
            let block_offset = akita_error::checked::mul_add(block, stride, offset)
                .ok_or_else(invalid_geometry)?;
            terms.push(MatrixTerm::new::<D>(0, cols, weights, block_offset, point)?);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn response_terms<F: Field + CanonicalEncoding, const D: usize>(
    batch: &AffineBatchWeights<F>,
    layout: &SigmaWitnessLayout,
    pad: &PadCommitmentSetup<F>,
    anchor: Option<&ResidualAnchorSetup<F>>,
    point: &[F],
) -> Result<Vec<MatrixTerm<F>>, AkitaError> {
    let rows = batch.rows;
    let mut terms = Vec::new();
    if let Some(anchor) = anchor {
        let fa = &batch.eta_w[rows.fa_start..rows.fa_start + layout.f_a_len];
        add_anchor_inner::<F, D>(
            &mut terms,
            anchor.cols_a(),
            layout.w_k_offset,
            anchor.n_a() * D,
            fa,
            point,
        )?;
        let fb = &batch.eta_w[rows.fb_start..rows.fb_start + layout.f_b_len];
        terms.push(MatrixTerm::new::<D>(
            0,
            (layout.t_hat_a_len + layout.r_a_len) / D,
            fb,
            layout.t_hat_a_offset,
            point,
        )?);
    }
    let params = pad.params();
    let fp = &batch.eta_w[rows.fp_start..rows.fp_start + layout.f_p_len];
    terms.push(MatrixTerm::new::<D>(
        0,
        params.total_cols,
        fp,
        layout.pad_offset,
        point,
    )?);

    let mut salt = [F::zero(); D];
    for (slot, &weight) in salt
        .iter_mut()
        .step_by(D / CHALLENGE_RING_DIM)
        .zip(batch.alpha_pows.coefficients())
    {
        *slot = -(batch.w_lift * weight);
    }
    terms.push(MatrixTerm::new::<D>(
        params.rank_p * params.total_digits(),
        params.salt_ring_cols,
        &salt,
        layout.pad_offset + params.salt_digit_offset(),
        point,
    )?);
    Ok(terms)
}

/// Matrix contributions to the terminal linear evaluations. Mixed setup
/// instances use the independent adjoints in the caller.
pub(super) fn eval_shared_matrix_terms<F: Field + CanonicalEncoding>(
    batch: &AffineBatchWeights<F>,
    layout: &SigmaWitnessLayout,
    pad: &PadCommitmentSetup<F>,
    anchor: Option<&ResidualAnchorSetup<F>>,
    first: &FirstMessageCommitSetup<F>,
    r_z: &[F],
    r_aux: &[F],
) -> Result<Option<(F, F)>, AkitaError> {
    let expanded = pad.expanded();
    if !Arc::ptr_eq(expanded, first.expanded())
        || anchor.is_some_and(|anchor| {
            !Arc::ptr_eq(expanded, anchor.expanded()) || anchor.ring_dim() != pad.params().ring_dim
        })
    {
        return Ok(None);
    }

    let z = match pad.params().ring_dim {
        128 => response_terms::<F, 128>(batch, layout, pad, anchor, r_z)?,
        256 => response_terms::<F, 256>(batch, layout, pad, anchor, r_z)?,
        512 => response_terms::<F, 512>(batch, layout, pad, anchor, r_z)?,
        _ => return Err(invalid_geometry()),
    };
    let rows = batch.rows;
    let ad = &batch.eta_w[rows.ad_start..rows.ad_start + FIRST_MSG_IMAGE_LEN];
    let mut aux = vec![MatrixTerm::new::<FIRST_MSG_RING_DIM>(
        0,
        first.v_len(),
        ad,
        layout.bin_v_offset,
        r_aux,
    )?];
    let mut add_chain =
        |comp: &TwoLevelBinaryCompression<F>, base, l1, l2| -> Result<(), AkitaError> {
            aux.push(MatrixTerm::new::<COMPRESSION_D1>(
                0,
                comp.map1().input_width(),
                &batch.eta_w[l1..l1 + COMPRESSION_D1],
                base,
                r_aux,
            )?);
            aux.push(MatrixTerm::new::<COMPRESSION_D2>(
                0,
                comp.map2().input_width(),
                &batch.eta_w[l2..l2 + COMPRESSION_D2],
                base + comp.xi1_len(),
                r_aux,
            )?);
            Ok(())
        };
    if let Some(anchor) = anchor {
        add_chain(
            anchor.u_a_compression(),
            layout.xi_a_offset,
            rows.xi_a_l1_start,
            rows.xi_a_l2_start,
        )?;
    }
    add_chain(
        pad.compression(),
        layout.xi_p_offset,
        rows.xi_p_l1_start,
        rows.xi_p_l2_start,
    )?;
    add_chain(
        first.compression(),
        layout.xi_d_offset,
        rows.xi_d_l1_start,
        rows.xi_d_l2_start,
    )?;

    let max_elems = z.iter().chain(&aux).map(|term| term.end).max().unwrap_or(0);
    let values = expanded
        .shared_matrix()
        .as_field_slice()
        .get(..max_elems)
        .ok_or_else(invalid_geometry)?;
    let scan_tile = |(tile, values): (usize, &[F])| {
        let start = tile * TILE_ELEMS;
        (eval_tile(&z, start, values), eval_tile(&aux, start, values))
    };
    let zero = || (F::zero(), F::zero());
    let add = |(z, aux), (tile_z, tile_aux)| (z + tile_z, aux + tile_aux);
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        Ok(Some(
            values
                .par_chunks(TILE_ELEMS)
                .enumerate()
                .map(scan_tile)
                .reduce(zero, add),
        ))
    }
    #[cfg(not(feature = "parallel"))]
    Ok(Some(
        values
            .chunks(TILE_ELEMS)
            .enumerate()
            .map(scan_tile)
            .fold(zero(), add),
    ))
}
