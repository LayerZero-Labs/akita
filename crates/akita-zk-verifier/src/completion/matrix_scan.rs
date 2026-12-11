//! Evaluate the two completion matrix adjoints together over the shared prefix.

use super::*;
use akita_error::checked::{pow2, product, range};
use akita_zk_common::pad_commit::RingAdjointKernel;

use akita_algebra::{eq_evals, tensor_eq_table};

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
    AkitaError::InvalidInput("invalid Akita ZK matrix scan geometry".into())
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
        let high = tensor_eq_table(high)?;
        let columns = column_range
            .map(|index| high.evaluate_index(index))
            .collect();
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
    blinding: Vec<MatrixTerm<F>>,
}

impl<F: Field> ResponseTerms<F> {
    fn end(&self) -> usize {
        self.blinding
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
        eval_tile(&self.blinding, start, values)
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
    residual: Option<&ResidualCommitmentSetup<B, D1, D2, N>>,
    point: &[F],
) -> Result<ResponseTerms<F>, AkitaError> {
    let log_d = D.trailing_zeros() as usize;
    if point.len() < log_d || batch.eta_point.len() < log_d {
        return Err(invalid_geometry());
    }
    let rows = batch.rows;
    let row_eq = tensor_eq_table(&batch.eta_point[log_d..])?;
    let col_eq = tensor_eq_table(&point[log_d..])?;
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
        let columns: Vec<_> = col_range.map(|col| col_eq.evaluate_index(col)).collect();
        for (row, dst) in row_range.zip(weights.chunks_exact_mut(cols)) {
            let scale = row_eq.evaluate_index(row) * batch.eta_scale;
            for (weight, &column) in dst.iter_mut().zip(&columns) {
                *weight = scale.mul_add(column, *weight);
            }
        }
        Ok(())
    };
    if let Some(residual) = residual {
        let cols = residual.block_width();
        let stride = product([cols, D]).ok_or_else(invalid_geometry)?;
        let block_rows = product([residual.inner_rank(), D]).ok_or_else(invalid_geometry)?;
        for block in 0..residual.live_blocks() {
            let start = akita_error::checked::mul_add(block, block_rows, rows.res_inner_rows_start)
                .ok_or_else(invalid_geometry)?;
            let col = akita_error::checked::mul_add(block, stride, layout.w_k_offset)
                .ok_or_else(invalid_geometry)?;
            add_weights(start, residual.inner_rank(), col, cols)?;
        }
        add_weights(
            rows.res_outer_rows_start,
            layout.f_res_outer_len / D,
            layout.t_hat_res_offset,
            (layout.t_hat_res_len + layout.r_res_len) / D,
        )?;
    }
    let params = pad.params();
    add_weights(
        rows.pad_rows_start,
        params.rank_p,
        layout.pad_offset,
        params.total_cols,
    )?;

    let kernel = RingAdjointKernel::<F, D>::new(&point[..log_d]);
    let low = kernel
        .convolve(&eq_evals(&batch.eta_point[..log_d])?)
        .to_vec();
    let mut blinding_terms = Vec::with_capacity(F::DEGREE);
    let mut blinding = [F::zero(); D];
    for (slot, &weight) in blinding
        .iter_mut()
        .step_by(D / CHALLENGE_RING_DIM)
        .zip(batch.alpha_pows.coefficients())
    {
        *slot = -(batch.w_lift * weight);
    }
    for k in 0..F::DEGREE {
        let u = F::from_base_fn(|i| if i == k { B::one() } else { B::zero() });
        blinding_terms.push(MatrixTerm::new::<D>(
            params.rank_p * params.total_digits() + k * params.blinding_cols * D,
            params.blinding_cols,
            &blinding.map(|w| w * u),
            layout.pad_offset + params.blinding_digit_offset(),
            point,
        )?);
    }
    Ok(ResponseTerms {
        ring_dim: D,
        low,
        weights,
        blinding: blinding_terms,
    })
}

fn first_message_term<
    B: Field + CanonicalEncoding,
    F: Field,
    const A_FM: usize,
    const D1: usize,
    const D2: usize,
    const N: usize,
    const S: usize,
>(
    first: &FirstMessageCommitSetup<B, A_FM, D1, D2, N, S>,
    weights: &[F],
    offset: usize,
    point: &[F],
) -> Result<MatrixTerm<F>, AkitaError> {
    let factors = first.adjoint_factors(weights, offset, point)?;
    let eq_hi = tensor_eq_table(factors.high_point)?;
    let columns = factors
        .columns
        .map(|col| eq_hi.evaluate_index(col))
        .collect();
    // A_fm' is stored row-major at the start of the common coefficient stream.
    MatrixTerm::from_tensors(
        0,
        columns,
        &factors.row_weights,
        &RingAdjointKernel::<F, A_FM>::new(factors.low_point),
    )
}

/// Matrix contributions to the terminal linear evaluations. Mixed setup
/// instances use the independent adjoints in the caller.
pub fn eval_tail_matrix_terms<
    B: Field + CanonicalEncoding,
    F: ExtField<B> + MatrixWeight<B>,
    const D1: usize,
    const D2: usize,
    const N: usize,
    const S: usize,
    const A_FM: usize,
>(
    batch: &AffineBatchWeights<F>,
    layout: &SigmaWitnessLayout,
    pad: &PadCommitmentSetup<B, F, D1, D2, N>,
    residual: Option<&ResidualCommitmentSetup<B, D1, D2, N>>,
    first: &FirstMessageCommitSetup<B, A_FM, D1, D2, N, S>,
    r_z: &[F],
    r_aux: &[F],
) -> Result<Option<(F, F)>, AkitaError> {
    let expanded = pad.expanded();
    if !Arc::ptr_eq(expanded, first.expanded())
        || residual.is_some_and(|residual| {
            !Arc::ptr_eq(expanded, residual.expanded())
                || residual.ring_dim() != pad.params().ring_dim
        })
    {
        return Ok(None);
    }

    let z = match pad.params().ring_dim {
        128 => response_terms::<B, F, D1, D2, N, 128>(batch, layout, pad, residual, r_z)?,
        256 => response_terms::<B, F, D1, D2, N, 256>(batch, layout, pad, residual, r_z)?,
        512 => response_terms::<B, F, D1, D2, N, 512>(batch, layout, pad, residual, r_z)?,
        _ => return Err(invalid_geometry()),
    };
    let rows = batch.rows;
    let a_fm_rows = range(rows.a_fm_rows_start, layout.first_msg_commitment_len)
        .ok_or_else(invalid_geometry)?;
    let a_fm_weights = batch.eta_w.get(a_fm_rows).ok_or_else(invalid_geometry)?;
    let aux = [first_message_term(
        first,
        a_fm_weights,
        layout.bin_first_msg_offset,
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
    if let Some(residual) = residual {
        add_chain(
            residual.u_res_compression(),
            layout.xi_res_offset,
            rows.xi_res_l1_start,
            rows.xi_res_l2_start,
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
        layout.xi_fm_offset,
        rows.xi_fm_l1_start,
        rows.xi_fm_l2_start,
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

#[cfg(test)]
mod tests {
    use super::*;
    use akita_types::AkitaExpandedSetup;
    use jolt_field::{Ext2, Prime128Offset6A23801F, Prime64Offset59};

    fn check_first_message_mle<
        B: Field + CanonicalEncoding,
        F: ExtField<B> + MatrixWeight<B>,
        const D: usize,
        const D1: usize,
        const D2: usize,
        const N: usize,
        const S: usize,
    >() {
        let first = FirstMessageCommitSetup::<B, D, D1, D2, N, S>::new([37; 32], 72).unwrap();
        let image_len = FirstMessageCommitSetup::<B, D, D1, D2, N, S>::IMAGE_LEN;
        let point_len = D.trailing_zeros() as usize + 7;
        let sample = AkitaExpandedSetup::<B>::derive_stream(
            [38; 32].into(),
            (image_len + point_len) * F::DEGREE,
        )
        .unwrap();
        let random: Vec<_> = sample
            .shared_matrix()
            .as_field_slice()
            .chunks_exact(F::DEGREE)
            .map(|coeffs| F::from_base_fn(|k| coeffs[k]))
            .collect();
        let (weights, point) = random.split_at(image_len);
        let point = &point[..point_len];
        let dense: Vec<_> = (0..F::DEGREE)
            .map(|k| {
                let coords: Vec<_> = weights.iter().map(|w| w.base_coefficient(k)).collect();
                first.eval_a_fm_transpose(&coords).unwrap()
            })
            .collect();
        let eq = eq_table_le(point);

        for offset in [0, 3 * S * D] {
            let expected = (0..first.bin_first_msg_len()).fold(F::zero(), |sum, i| {
                sum + F::from_base_fn(|k| dense[k][i]) * eq[offset + i]
            });
            let term = first_message_term(&first, weights, offset, point).unwrap();
            assert_eq!(term.start, 0);
            assert_eq!(term.end, FIRST_MSG_RANK * first.slice_cols() * D);
            let stream = first.expanded().shared_matrix().as_field_slice();
            let scanned = stream[..term.end]
                .chunks(TILE_ELEMS)
                .enumerate()
                .map(|(tile, values)| {
                    eval_tile(core::slice::from_ref(&term), tile * TILE_ELEMS, values)
                })
                .fold(F::zero(), |sum, tile| sum + tile);
            assert_eq!(scanned, expected, "shared scan, S={S}, offset={offset}");
            let succinct = first
                .eval_a_fm_transpose_mle_le(weights, offset, point)
                .unwrap();
            assert_eq!(succinct, expected, "fallback, S={S}, offset={offset}");
        }

        let misaligned = if S == 1 { 1 } else { D };
        assert!(first_message_term(&first, weights, misaligned, point).is_err());
        assert!(first
            .eval_a_fm_transpose_mle_le(weights, misaligned, point)
            .is_err());
        let short_point = &point[..(D * S).trailing_zeros() as usize - 1];
        assert!(first_message_term(&first, weights, 0, short_point).is_err());
        assert!(first
            .eval_a_fm_transpose_mle_le(weights, 0, short_point)
            .is_err());
    }

    #[test]
    fn sliced_first_message_mle_matches_dense_adjoint() {
        type Q128 = Prime128Offset6A23801F;
        type Q64 = Prime64Offset59;
        check_first_message_mle::<Q128, Q128, 128, 32, 16, 6, 1>();
        check_first_message_mle::<Q128, Q128, 128, 32, 16, 6, 2>();
        check_first_message_mle::<Q128, Q128, 128, 32, 16, 6, 8>();
        check_first_message_mle::<Q64, Ext2<Q64>, 64, 64, 32, 4, 1>();
    }
}
