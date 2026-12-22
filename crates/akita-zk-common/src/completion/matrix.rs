//! Public setup functionals for the two terminal affine evaluations.
use super::{weights::AffineBatchWeights, *};
use crate::pad_commit::{RingAdjointKernel, TwoLevelBinaryCompression};
use crate::sigma::FirstMessageCommitSetup;
use akita_algebra::{
    eq_evals,
    offset_eq::{EqPairTensorAxis as Axis, EqPairTensorFamily as Family},
};
use akita_error::checked;
use akita_types::setup_claims::{SetupBatchStatement, SetupClaim, SetupPolynomialId, SetupQuery};
use jolt_field::ExtField;

/// Trusted clear completion schedule choice, independent of the masked cut.
/// The offloaded domain is the first recursive fold's setup-prefix slot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TailMatrixMode {
    #[default]
    Direct,
    Offload {
        selection: akita_params::OpeningScheduleSelection,
        prefix_len: usize,
    },
}

impl TailMatrixMode {
    /// Only a real setup-prefixed successor can discharge the inherited
    /// queries without a direct scan. Its padded length must match exactly.
    pub fn offloaded(row: &akita_config::ResolvedScheduleRow) -> Result<Self, AkitaError> {
        let prefix = row
            .schedule()
            .recursive_folds
            .first()
            .and_then(|fold| fold.params.setup_prefix())
            .ok_or_else(|| {
                AkitaError::InvalidSetup("completion root needs a setup prefix".into())
            })?;
        Ok(Self::Offload {
            selection: row.selection(),
            prefix_len: prefix.n_prefix()?,
        })
    }
}

/// Two public answers in (Z, Aux) order. Both are simulatable from the public
/// seed, geometry and transcript challenges. No witness coordinates enter them.
pub struct TailSetupQueries<E: Field> {
    pub polynomial: SetupPolynomialId,
    pub coefficient_len: usize,
    pub queries: [SetupQuery<E>; 2],
}

type Term<E> = (Vec<E>, Vec<E>, Vec<Family<E>>);

fn invalid() -> AkitaError {
    AkitaError::InvalidInput("invalid completion setup geometry".into())
}

impl<E: Field> TailSetupQueries<E> {
    pub fn into_batch(self, values: [E; 2]) -> Result<SetupBatchStatement<E>, AkitaError> {
        let claims = self
            .queries
            .into_iter()
            .zip(values)
            .map(|(query, value)| SetupClaim::new(self.polynomial.clone(), query, value))
            .collect::<Result<_, _>>()?;
        SetupBatchStatement::new(self.polynomial, self.coefficient_len, claims)
    }

    /// Build the unscaled matrix weights. The prover has already absorbed
    /// gamma_lin into eta_w, whereas verifier replay multiplies by gamma_lin
    /// outside the terminal adjoints. Re-expand eta without dividing by gamma.
    #[allow(clippy::too_many_arguments)]
    pub fn new<
        B: Field + CanonicalEncoding,
        const D1: usize,
        const D2: usize,
        const N: usize,
        const S: usize,
        const A: usize,
    >(
        polynomial: SetupPolynomialId,
        batch: &AffineBatchWeights<E>,
        layout: &SigmaWitnessLayout,
        pad: &PadCommitmentSetup<B, E, D1, D2, N>,
        residual: Option<&ResidualCommitmentSetup<B, D1, D2, N>>,
        first: &FirstMessageCommitSetup<B, A, D1, D2, N, S>,
        r_z: &[E],
        r_aux: &[E],
    ) -> Result<Self, AkitaError>
    where
        E: akita_types::FpExtEncoding<B>,
    {
        polynomial.validate::<B, E>(pad.expanded())?;
        let seed = &pad.expanded().descriptor().setup_seed;
        let params = pad.params();
        if seed != &first.expanded().descriptor().setup_seed
            || residual.is_some_and(|r| seed != &r.expanded().descriptor().setup_seed)
            || crate::required_zk_shared_matrix_elements(
                residual.map(ResidualCommitmentSetup::geometry),
                &params,
                first.first_msg_len(),
            )? > polynomial.field_len()
        {
            return Err(invalid());
        }
        let unscaled;
        let eta = if batch.eta_scale == E::one() {
            &batch.eta_w
        } else {
            unscaled = crate::sumcheck::eq_table_le_prefix_scaled(
                &batch.eta_point,
                batch.eta_w.len(),
                E::one(),
            )?;
            &unscaled
        };
        let rows = batch.rows;
        let lift = *eta.get(rows.lift_row).ok_or_else(invalid)?;
        let z = match params.ring_dim {
            128 => response::<_, _, D1, D2, N, 128>(batch, layout, pad, residual, r_z, lift)?,
            256 => response::<_, _, D1, D2, N, 256>(batch, layout, pad, residual, r_z, lift)?,
            512 => response::<_, _, D1, D2, N, 512>(batch, layout, pad, residual, r_z, lift)?,
            _ => return Err(invalid()),
        };
        let weights = |start, len| {
            eta.get(checked::range(start, len).ok_or_else(invalid)?)
                .ok_or_else(invalid)
        };
        let fm = first.adjoint_factors(
            weights(rows.a_fm_rows_start, layout.first_msg_commitment_len)?,
            layout.bin_first_msg_offset,
            r_aux,
        )?;
        let mut aux = Vec::new();
        let kernel = RingAdjointKernel::<E, A>::new(fm.low_point);
        for (row, w) in fm.row_weights.chunks_exact(A).enumerate() {
            let start = checked::product([row, fm.columns.len()]).ok_or_else(invalid)?;
            aux.push((
                kernel.convolve(w).to_vec(),
                fm.high_point.to_vec(),
                vec![Family::new(
                    start,
                    fm.columns.start,
                    E::one(),
                    vec![Axis::unit(fm.columns.len(), 1, 1)],
                )?],
            ));
        }
        let mut chain = |comp: &TwoLevelBinaryCompression<B, D1, D2, N>,
                         base: usize,
                         l1,
                         l2|
         -> Result<(), AkitaError> {
            aux.push(single_row::<_, D1>(
                0,
                comp.map1().input_width(),
                weights(l1, D1)?,
                base,
                r_aux,
            )?);
            aux.push(single_row::<_, D2>(
                0,
                comp.map2().input_width(),
                weights(l2, D2)?,
                base.checked_add(comp.xi1_len()).ok_or_else(invalid)?,
                r_aux,
            )?);
            Ok(())
        };
        if let Some(r) = residual {
            chain(
                r.u_res_compression(),
                layout.xi_res_offset,
                rows.xi_res_l1_start,
                rows.xi_res_l2_start,
            )?;
        }
        chain(
            pad.compression(),
            layout.xi_p_offset,
            rows.xi_p_l1_start,
            rows.xi_p_l2_start,
        )?;
        chain(
            first.compression(),
            layout.xi_fm_offset,
            rows.xi_fm_l1_start,
            rows.xi_fm_l2_start,
        )?;
        let queries = [
            SetupQuery::from_rectangles(&polynomial, z)?,
            SetupQuery::from_rectangles(&polynomial, aux)?,
        ];
        Ok(Self {
            polynomial,
            coefficient_len: D1
                .min(D2)
                .min(A)
                .min(params.ring_dim)
                .min(residual.map_or(params.ring_dim, ResidualCommitmentSetup::ring_dim)),
            queries,
        })
    }
}

fn single_row<E: Field, const D: usize>(
    start: usize,
    cols: usize,
    weights: &[E],
    offset: usize,
    point: &[E],
) -> Result<Term<E>, AkitaError> {
    let (low, high) = point
        .split_at_checked(D.trailing_zeros() as usize)
        .ok_or_else(invalid)?;
    let col = checked::exact_div(offset, D).ok_or_else(invalid)?;
    if weights.len() != D {
        return Err(invalid());
    }
    Ok((
        RingAdjointKernel::<E, D>::new(low)
            .convolve(weights)
            .to_vec(),
        high.to_vec(),
        vec![Family::new(
            start,
            col,
            E::one(),
            vec![Axis::unit(cols, 1, 1)],
        )?],
    ))
}

fn response<
    B: Field + CanonicalEncoding,
    E: ExtField<B>,
    const D1: usize,
    const D2: usize,
    const N: usize,
    const D: usize,
>(
    batch: &AffineBatchWeights<E>,
    layout: &SigmaWitnessLayout,
    pad: &PadCommitmentSetup<B, E, D1, D2, N>,
    residual: Option<&ResidualCommitmentSetup<B, D1, D2, N>>,
    point: &[E],
    lift: E,
) -> Result<Vec<Term<E>>, AkitaError> {
    let params = pad.params();
    let mut terms = Vec::new();
    // Within the residual prefix all row and column starts are aligned to
    // its native degree. Group the pad rectangle with that prefix only if
    // the degrees agree. Every rectangle still starts at setup index zero.
    if let Some(r) = residual.filter(|r| r.ring_dim() != D) {
        let prefix = match r.ring_dim() {
            128 => aligned::<_, _, D1, D2, N, 128>(batch, layout, None, Some(r), point)?,
            256 => aligned::<_, _, D1, D2, N, 256>(batch, layout, None, Some(r), point)?,
            512 => aligned::<_, _, D1, D2, N, 512>(batch, layout, None, Some(r), point)?,
            _ => return Err(invalid()),
        };
        terms.push(prefix);
        append_pad::<E, D>(
            &mut terms,
            batch.rows.pad_rows_start,
            layout.pad_offset,
            params.rank_p,
            params.total_cols,
            &batch.eta_point,
            point,
        )?;
    } else {
        terms.push(aligned::<_, _, D1, D2, N, D>(
            batch,
            layout,
            Some(params),
            residual,
            point,
        )?);
    }
    visit_blinding_rows::<B, E, D>(batch, layout, params, lift, |start, offset, weights| {
        if offset.is_multiple_of(D) {
            terms.push(single_row::<_, D>(
                start,
                params.blinding_cols,
                weights,
                offset,
                point,
            )?);
        } else {
            let high = &point[D.trailing_zeros() as usize..];
            let row = CyclotomicRing::from_coefficients(*weights);
            for (col, low) in shifted_eq::<E, D>(point, offset, params.blinding_cols)? {
                terms.push((
                    (row * low.sigma_m1()).coefficients().to_vec(),
                    high.to_vec(),
                    vec![Family::new(
                        start,
                        col,
                        E::one(),
                        vec![Axis::unit(params.blinding_cols, 1, 1)],
                    )?],
                ));
            }
        }
        Ok(())
    })?;
    Ok(terms)
}

// Offset o = qD + s may cut a ring in two. For coefficient j the
// equality weight splits into low[(s+j) mod D] and high[q + carry].
// Each carry selects a disjoint interval of j. The two low tensors are
// zero outside their intervals, with no negacyclic sign on the address.
fn shifted_eq<E: Field, const D: usize>(
    point: &[E],
    offset: usize,
    count: usize,
) -> Result<Vec<(usize, CyclotomicRing<E, D>)>, AkitaError> {
    let end = checked::mul_add(count, D, offset).ok_or_else(invalid)?;
    if count == 0 || end > checked::pow2(point.len()).ok_or_else(invalid)? {
        return Err(invalid());
    }
    let low = eq_evals(&point[..D.trailing_zeros() as usize])?;
    let s = offset % D;
    let mut terms = Vec::with_capacity(2);
    terms.push((offset / D, CyclotomicRing::from_slice(&low[s..])));
    if s != 0 {
        let mut carry = [E::zero(); D];
        carry[D - s..].copy_from_slice(&low[..s]);
        terms.push((offset / D + 1, CyclotomicRing::from_coefficients(carry)));
    }
    Ok(terms)
}

fn append_pad<E: Field, const D: usize>(
    terms: &mut Vec<Term<E>>,
    row_offset: usize,
    col_offset: usize,
    rows: usize,
    cols: usize,
    eta: &[E],
    point: &[E],
) -> Result<(), AkitaError> {
    let row_parts = shifted_eq::<E, D>(eta, row_offset, rows)?;
    let col_parts = shifted_eq::<E, D>(point, col_offset, cols)?;
    let bits = D.trailing_zeros() as usize;
    let high = [&point[bits..], &eta[bits..]].concat();
    let stride = checked::pow2(point.len() - bits).ok_or_else(invalid)?;
    for (row, w) in row_parts {
        for &(col, v) in &col_parts {
            // <w, M*v> = <w*sigma_{-1}(v), M> in coefficient order.
            let coefficient = w * v.sigma_m1();
            let right = checked::mul_add(row, stride, col).ok_or_else(invalid)?;
            terms.push((
                coefficient.coefficients().to_vec(),
                high.clone(),
                vec![Family::new(
                    0,
                    right,
                    E::one(),
                    vec![Axis::unit(cols, 1, 1), Axis::unit(rows, cols, stride)],
                )?],
            ));
        }
    }
    Ok(())
}

fn aligned<
    B: Field + CanonicalEncoding,
    E: ExtField<B>,
    const D1: usize,
    const D2: usize,
    const N: usize,
    const D: usize,
>(
    batch: &AffineBatchWeights<E>,
    layout: &SigmaWitnessLayout,
    pad: Option<crate::PadCommitmentParams>,
    residual: Option<&ResidualCommitmentSetup<B, D1, D2, N>>,
    point: &[E],
) -> Result<Term<E>, AkitaError> {
    let bits = D.trailing_zeros() as usize;
    let (low, high) = point.split_at_checked(bits).ok_or_else(invalid)?;
    let (eta_low, eta_high) = batch.eta_point.split_at_checked(bits).ok_or_else(invalid)?;
    let cols_domain = checked::pow2(high.len()).ok_or_else(invalid)?;
    let mut rectangles = Vec::new();
    // Concatenating the column and row points multiplies their equality
    // factors. Each new block reuses the setup rectangle at index zero.
    visit_aligned(batch, layout, D, pad, residual, |row, count, col, cols| {
        if checked::range(col, cols).ok_or_else(invalid)?.end > cols_domain {
            return Err(invalid());
        }
        let right = checked::mul_add(row, cols_domain, col).ok_or_else(invalid)?;
        rectangles.push(Family::new(
            0,
            right,
            E::one(),
            vec![Axis::unit(cols, 1, 1), Axis::unit(count, cols, cols_domain)],
        )?);
        Ok(())
    })?;
    let coefficient = RingAdjointKernel::<E, D>::new(low).convolve(&eq_evals(eta_low)?);
    Ok((coefficient.to_vec(), [high, eta_high].concat(), rectangles))
}

/// Visit the A_res, B_res and A_p rectangles shared by both evaluators.
/// Offsets and lengths count rings, starting at zero in the setup stream.
#[doc(hidden)]
pub fn visit_response_rectangles<
    B: Field + CanonicalEncoding,
    E: ExtField<B>,
    const D1: usize,
    const D2: usize,
    const N: usize,
>(
    batch: &AffineBatchWeights<E>,
    layout: &SigmaWitnessLayout,
    pad: &PadCommitmentSetup<B, E, D1, D2, N>,
    residual: Option<&ResidualCommitmentSetup<B, D1, D2, N>>,
    visit: impl FnMut(usize, usize, usize, usize) -> Result<(), AkitaError>,
) -> Result<(), AkitaError> {
    let params = pad.params();
    visit_aligned(
        batch,
        layout,
        params.ring_dim,
        Some(params),
        residual,
        visit,
    )
}

fn visit_aligned<
    B: Field + CanonicalEncoding,
    E: ExtField<B>,
    const D1: usize,
    const D2: usize,
    const N: usize,
>(
    batch: &AffineBatchWeights<E>,
    layout: &SigmaWitnessLayout,
    d: usize,
    pad: Option<crate::PadCommitmentParams>,
    residual: Option<&ResidualCommitmentSetup<B, D1, D2, N>>,
    mut visit: impl FnMut(usize, usize, usize, usize) -> Result<(), AkitaError>,
) -> Result<(), AkitaError> {
    if residual.is_some_and(|r| r.ring_dim() != d) || pad.is_some_and(|p| p.ring_dim != d) {
        return Err(invalid());
    }
    let mut rectangle = |row, count, col, cols| {
        visit(
            checked::exact_div(row, d).ok_or_else(invalid)?,
            count,
            checked::exact_div(col, d).ok_or_else(invalid)?,
            cols,
        )
    };
    let rows = batch.rows;
    if let Some(r) = residual {
        let stride = checked::product([r.block_width(), d]).ok_or_else(invalid)?;
        let height = checked::product([r.inner_rank(), d]).ok_or_else(invalid)?;
        for b in 0..r.live_blocks() {
            rectangle(
                checked::mul_add(b, height, rows.res_inner_rows_start).ok_or_else(invalid)?,
                r.inner_rank(),
                checked::mul_add(b, stride, layout.w_k_offset).ok_or_else(invalid)?,
                r.block_width(),
            )?;
        }
        rectangle(
            rows.res_outer_rows_start,
            r.outer_rank(),
            layout.t_hat_res_offset,
            checked::sum([layout.t_hat_res_len, layout.r_res_len])
                .and_then(|n| checked::exact_div(n, d))
                .ok_or_else(invalid)?,
        )?;
    }
    if let Some(params) = pad {
        rectangle(
            rows.pad_rows_start,
            params.rank_p,
            layout.pad_offset,
            params.total_cols,
        )?;
    }
    Ok(())
}

/// Visit the extension-basis rows of L. The stream start counts rings,
/// while the response offset counts scalar digits.
#[doc(hidden)]
pub fn visit_blinding_rows<B: Field, E: ExtField<B>, const D: usize>(
    batch: &AffineBatchWeights<E>,
    layout: &SigmaWitnessLayout,
    params: crate::PadCommitmentParams,
    lift: E,
    mut visit: impl FnMut(usize, usize, &[E; D]) -> Result<(), AkitaError>,
) -> Result<(), AkitaError> {
    if D != params.ring_dim || D < CHALLENGE_RING_DIM {
        return Err(invalid());
    }
    let start = checked::product([params.rank_p, params.total_cols]).ok_or_else(invalid)?;
    let offset = layout
        .pad_offset
        .checked_add(params.blinding_digit_offset())
        .ok_or_else(invalid)?;
    let mut blinding = [E::zero(); D];
    for (slot, &w) in blinding
        .iter_mut()
        .step_by(D / CHALLENGE_RING_DIM)
        .zip(batch.alpha_pows.coefficients())
    {
        *slot = -(lift * w);
    }
    for k in 0..E::DEGREE {
        let basis = E::from_base_fn(|i| if i == k { B::one() } else { B::zero() });
        visit(
            checked::mul_add(k, params.blinding_cols, start).ok_or_else(invalid)?,
            offset,
            &blinding.map(|w| w * basis),
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use akita_types::AkitaExpandedSetup;
    use jolt_field::{Prime128Offset6A23801F as F, Ring};

    #[test]
    fn offloaded_pad_query_matches_direct_matrix_evaluation() {
        const D: usize = 128;
        let setup = AkitaExpandedSetup::<F>::derive_stream([13; 32].into(), 1024).unwrap();
        let polynomial = SetupPolynomialId::new::<F, F>(&setup, 1024).unwrap();
        let eta = [2, 3, 5, 7, 11, 13, 17, 19].map(F::from_u64);
        let point = [23, 29, 31, 37, 41, 43, 47, 53, 59].map(F::from_u64);
        let matrix = setup.shared_matrix();
        let view = matrix.ring_view::<D>(2, 3).unwrap();
        let direct = crate::eval_ring_mat_transpose_mle_le(
            view.as_slice(),
            2,
            3,
            &eq_evals(&eta).unwrap(),
            D,
            &point,
        )
        .unwrap();

        let mut terms = Vec::new();
        append_pad::<_, D>(&mut terms, 0, D, 2, 3, &eta, &point).unwrap();
        let query = SetupQuery::from_rectangles(&polynomial, terms).unwrap();
        let compiled = query.compile(&polynomial, 16, None).unwrap();
        let mut offloaded = F::from_u64(0);
        for term in compiled {
            for (index, chunk) in matrix.as_field_slice().chunks_exact(16).enumerate() {
                let weight = term.index_weight(index);
                for (&coefficient, &value) in term.coefficient().iter().zip(chunk) {
                    offloaded += weight * coefficient * value;
                }
            }
        }
        assert_eq!(direct, offloaded);
    }

    #[test]
    fn rectangular_queries_check_both_address_spaces() {
        let setup = AkitaExpandedSetup::<F>::derive_stream([11; 32].into(), 64).unwrap();
        let polynomial = SetupPolynomialId::new::<F, F>(&setup, 64).unwrap();
        let query = |left, right, d| {
            let family =
                Family::new(left, right, F::from_u64(1), vec![Axis::unit(2, 1, 1)]).unwrap();
            SetupQuery::from_rectangles(
                &polynomial,
                vec![(
                    vec![F::from_u64(1); d],
                    vec![F::from_u64(2); 2],
                    vec![family],
                )],
            )
        };
        assert!(query(6, 2, 8).is_ok());
        assert!(query(7, 2, 8).is_err());
        assert!(query(6, 3, 8).is_err());
        assert!(query(0, 0, 3).is_err());
        assert!(query(0, 0, 0).is_err());
    }

    #[test]
    fn pad_rectangles_match_negacyclic_products_across_both_carries() {
        const D: usize = 8;
        let setup = AkitaExpandedSetup::<F>::derive_stream([11; 32].into(), 64).unwrap();
        let polynomial = SetupPolynomialId::new::<F, F>(&setup, 64).unwrap();
        let eta = [2, 3, 5, 7, 11].map(F::from_u64);
        let point = [13, 17, 19, 23, 29].map(F::from_u64);
        let rows = eq_evals(&eta).unwrap();
        let cols = eq_evals(&point).unwrap();
        for (row, col) in [(0, 0), (4, 0), (0, 6), (4, 6)] {
            let mut terms = Vec::new();
            append_pad::<_, D>(&mut terms, row, col, 2, 3, &eta, &point).unwrap();
            let query = SetupQuery::from_rectangles(&polynomial, terms).unwrap();
            // Evaluate each basis vector of the row-major setup matrix.
            // A monomial X^k multiplies the input by a signed rotation.
            for index in 0..64 {
                let i = index / (3 * D);
                let j = index / D % 3;
                let k = index % D;
                let mut expected = F::from_u64(0);
                if i < 2 {
                    for l in 0..D {
                        let weight = rows[row + i * D + (k + l) % D] * cols[col + j * D + l];
                        expected += if k + l < D { weight } else { -weight };
                    }
                }
                let bits: [F; 6] = core::array::from_fn(|b| F::from_u64(((index >> b) & 1) as u64));
                assert_eq!(query.evaluate_weight(&polynomial, &bits).unwrap(), expected);
            }
        }
        assert!(shifted_eq::<_, D>(&point, 9, 3).is_err());
        assert!(shifted_eq::<_, D>(&point, usize::MAX, 1).is_err());
    }
}
