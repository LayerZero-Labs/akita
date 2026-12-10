//! Evaluate the two completion matrix adjoints together over the shared prefix.

use super::*;
use akita_error::checked::{pow2, product, range};
use akita_zk_common::pad_commit::RingAdjointKernel;

use akita_zk_common::sumcheck::SplitEqLe;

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
        let ring = (start - self.start) / self.ring_dim;
        let mut row = ring / self.columns.len() * self.ring_dim;
        let mut col = ring % self.columns.len();
        (start..end).step_by(self.ring_dim).map(move |index| {
            let out = (
                index - tile_start,
                &self.rows[row..row + self.ring_dim],
                self.columns[col],
            );
            col += 1;
            if col == self.columns.len() {
                col = 0;
                row += self.ring_dim;
            }
            out
        })
    }
}

fn eval_tile<B: Field, F: MatrixWeight<B>>(
    terms: &[MatrixTerm<F>],
    start: usize,
    values: &[B],
) -> F {
    F::sum_weighted(
        terms
            .iter()
            .filter(|term| term.start < start + values.len() && start < term.end)
            .flat_map(|term| term.rings_in_tile(start, values.len()))
            .map(|(offset, row, col)| (F::dot_base(row, &values[offset..offset + row.len()]), col)),
    )
}

/// The compression chains all address the same one-row matrix prefix.
struct ChainTerms<F, const D: usize> {
    terms: Vec<MatrixTerm<F>>,
    end: usize,
}

impl<F: Field, const D: usize> ChainTerms<F, D> {
    fn new() -> Self {
        Self {
            terms: Vec::new(),
            end: 0,
        }
    }

    fn push(&mut self, term: MatrixTerm<F>) {
        self.end = self.end.max(term.end);
        self.terms.push(term);
    }

    fn eval_tile<B: Field>(&self, start: usize, values: &[B]) -> F
    where
        F: MatrixWeight<B>,
    {
        let active = self.end.saturating_sub(start).min(values.len());
        F::sum_weighted(
            values[..active]
                .chunks_exact(D)
                .enumerate()
                .flat_map(|(i, ring)| {
                    let col = start / D + i;
                    self.terms.iter().filter_map(move |term| {
                        term.columns
                            .get(col)
                            .map(|&scale| (F::dot_base(&term.rows, ring), scale))
                    })
                }),
        )
    }
}

struct ResponseTerms<F> {
    ring_dim: usize,
    low: Vec<F>,
    weights: Vec<F>,
    salt: Vec<MatrixTerm<F>>,
}

impl<F: Field> ResponseTerms<F> {
    fn end(&self) -> usize {
        self.salt
            .iter()
            .map(|term| term.end)
            .fold(self.weights.len() * self.ring_dim, usize::max)
    }

    fn eval_tile<B: Field>(&self, start: usize, values: &[B]) -> F
    where
        F: MatrixWeight<B>,
    {
        let first = start / self.ring_dim;
        let weights = self.weights.get(first..).unwrap_or_default();
        eval_tile(&self.salt, start, values)
            + F::sum_weighted(
                values
                    .chunks_exact(self.ring_dim)
                    .zip(weights)
                    .map(|(ring, &weight)| (F::dot_base(&self.low, ring), weight)),
            )
    }
}

#[allow(clippy::too_many_arguments)]
fn response_terms<
    B: Field + CanonicalEncoding,
    F: ExtField<B> + MatrixWeight<B>,
    const D1: usize,
    const D2: usize,
    const N: usize,
    const D: usize,
>(
    batch: &AffineBatchWeights<F>,
    layout: &SigmaWitnessLayout,
    pad: &PadCommitmentSetup<B, F, D1, D2, N>,
    anchor: Option<&ResidualAnchorSetup<B, D1, D2, N>>,
    point: &[F],
) -> Result<ResponseTerms<F>, AkitaError> {
    let log_d = D.trailing_zeros() as usize;
    if point.len() < log_d || batch.eta_point.len() < log_d {
        return Err(invalid_geometry());
    }
    let rows = batch.rows;
    let row_eq = SplitEqLe::new(&batch.eta_point[log_d..]);
    let col_eq = SplitEqLe::new(&point[log_d..]);
    let row_domain = pow2(batch.eta_point.len() - log_d).ok_or_else(invalid_geometry)?;
    let col_domain = pow2(point.len() - log_d).ok_or_else(invalid_geometry)?;
    let mut weights = Vec::new();
    let mut add_weights = |row_offset: usize,
                           row_count: usize,
                           col_offset: usize,
                           cols: usize|
     -> Result<(), AkitaError> {
        if !row_offset.is_multiple_of(D) || !col_offset.is_multiple_of(D) || cols == 0 {
            return Err(invalid_geometry());
        }
        let row_range = range(row_offset / D, row_count).ok_or_else(invalid_geometry)?;
        let col_range = range(col_offset / D, cols).ok_or_else(invalid_geometry)?;
        if row_range.end > row_domain || col_range.end > col_domain {
            return Err(invalid_geometry());
        }
        let len = product([row_count, cols, D]).ok_or_else(invalid_geometry)? / D;
        if weights.len() < len {
            weights.resize(len, F::zero());
        }
        let columns: Vec<_> = col_range.map(|col| col_eq.eval(col)).collect();
        for (row, dst) in row_range.zip(weights.chunks_exact_mut(cols)) {
            let scale = row_eq.eval(row) * batch.eta_scale;
            for (weight, &column) in dst.iter_mut().zip(&columns) {
                *weight = scale.mul_add(column, *weight);
            }
        }
        Ok(())
    };
    if let Some(anchor) = anchor {
        let cols = anchor.cols_a();
        let stride = product([cols, D]).ok_or_else(invalid_geometry)?;
        let block_rows = product([anchor.n_a(), D]).ok_or_else(invalid_geometry)?;
        for block in 0..anchor.live_blocks() {
            let start = akita_error::checked::mul_add(block, block_rows, rows.fa_start)
                .ok_or_else(invalid_geometry)?;
            let col = akita_error::checked::mul_add(block, stride, layout.w_k_offset)
                .ok_or_else(invalid_geometry)?;
            add_weights(start, anchor.n_a(), col, cols)?;
        }
        add_weights(
            rows.fb_start,
            layout.f_b_len / D,
            layout.t_hat_a_offset,
            (layout.t_hat_a_len + layout.r_a_len) / D,
        )?;
    }
    let params = pad.params();
    add_weights(
        rows.fp_start,
        params.rank_p,
        layout.pad_offset,
        params.total_cols,
    )?;

    let kernel = RingAdjointKernel::<F, D>::new(&point[..log_d]);
    let low = kernel
        .convolve(&eq_table_le(&batch.eta_point[..log_d]))
        .to_vec();
    let mut salt_terms = Vec::with_capacity(F::DEGREE);
    let mut salt = [F::zero(); D];
    for (slot, &weight) in salt
        .iter_mut()
        .step_by(D / CHALLENGE_RING_DIM)
        .zip(batch.alpha_pows.coefficients())
    {
        *slot = -(batch.w_lift * weight);
    }
    for k in 0..F::DEGREE {
        let u = F::from_base_fn(|i| if i == k { B::one() } else { B::zero() });
        salt_terms.push(MatrixTerm::new::<D>(
            params.rank_p * params.total_digits() + k * params.salt_ring_cols * D,
            params.salt_ring_cols,
            &salt.map(|w| w * u),
            layout.pad_offset + params.salt_digit_offset(),
            point,
        )?);
    }
    Ok(ResponseTerms {
        ring_dim: D,
        low,
        weights,
        salt: salt_terms,
    })
}

/// Matrix contributions to the terminal linear evaluations. Mixed setup
/// instances use the independent adjoints in the caller.
pub fn eval_shared_matrix_terms<
    B: Field + CanonicalEncoding,
    F: ExtField<B> + MatrixWeight<B>,
    const D1: usize,
    const D2: usize,
    const N: usize,
    const AD: usize,
>(
    batch: &AffineBatchWeights<F>,
    layout: &SigmaWitnessLayout,
    pad: &PadCommitmentSetup<B, F, D1, D2, N>,
    anchor: Option<&ResidualAnchorSetup<B, D1, D2, N>>,
    first: &FirstMessageCommitSetup<B, AD, D1, D2, N>,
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
        128 => response_terms::<B, F, D1, D2, N, 128>(batch, layout, pad, anchor, r_z)?,
        256 => response_terms::<B, F, D1, D2, N, 256>(batch, layout, pad, anchor, r_z)?,
        512 => response_terms::<B, F, D1, D2, N, 512>(batch, layout, pad, anchor, r_z)?,
        _ => return Err(invalid_geometry()),
    };
    let rows = batch.rows;
    let ad = &batch.eta_w[rows.ad_start..rows.ad_start + layout.first_msg_image_len];
    let aux = [MatrixTerm::new::<AD>(
        0,
        first.v_len(),
        ad,
        layout.bin_v_offset,
        r_aux,
    )?];
    let mut k1 = ChainTerms::<F, D1>::new();
    let mut k2 = ChainTerms::<F, D2>::new();
    let mut add_chain =
        |comp: &TwoLevelBinaryCompression<B, D1, D2, N>, base, l1, l2| -> Result<(), AkitaError> {
            k1.push(MatrixTerm::new::<D1>(
                0,
                comp.map1().input_width(),
                &batch.eta_w[l1..l1 + D1],
                base,
                r_aux,
            )?);
            k2.push(MatrixTerm::new::<D2>(
                0,
                comp.map2().input_width(),
                &batch.eta_w[l2..l2 + D2],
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

    let max_elems = z.end().max(aux[0].end).max(k1.end).max(k2.end);
    let values = expanded
        .shared_matrix()
        .as_field_slice()
        .get(..max_elems)
        .ok_or_else(invalid_geometry)?;
    let scan_tile = |(tile, values): (usize, &[B])| {
        let start = tile * TILE_ELEMS;
        let aux = eval_tile(&aux, start, values)
            + k1.eval_tile(start, values)
            + k2.eval_tile(start, values);
        (z.eval_tile(start, values), aux)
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
