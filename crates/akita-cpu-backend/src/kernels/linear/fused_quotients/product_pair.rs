//! Both parts of a centered matrix product: the product reduced modulo
//! `X^D + 1` and its quotient by `X^D + 1`.

use super::*;

/// The product `matrix * z` over `F[X]`, split by `X^D + 1`.
///
/// With `P_j = sum_k matrix[j][k] * z[k]` of degree below `2D - 1`, written
/// `P_j = low_j + X^D * high_j`, row `j` holds `low_j - high_j` and `high_j`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CenteredProductRows<F: Field, const D: usize> {
    /// For each matrix row, the product reduced modulo `X^D + 1`.
    pub(crate) negacyclic: Vec<CyclotomicRing<F, D>>,
    /// For each matrix row, the quotient of the unreduced product by
    /// `X^D + 1`.
    pub(crate) quotients: Vec<CyclotomicRing<F, D>>,
}

fn centered_product_rows_with_params<
    F: Field + CanonicalEncoding,
    W: PrimeWidth,
    const K: usize,
    const D: usize,
>(
    source: &FusedMatrixSource<'_, F, W, K, D>,
    z: &[[i32; D]],
    plan: FusedQuotientPlan,
    params: &CrtNttParamSet<W, K, D>,
) -> Result<CenteredProductRows<F, D>, AkitaError> {
    source.validate(plan)?;
    let num_rows = plan.n_a;
    if plan.z_len == 0 || plan.z_bounds.lut == 0 {
        return Ok(CenteredProductRows {
            negacyclic: vec![CyclotomicRing::<F, D>::zero(); num_rows],
            quotients: vec![CyclotomicRing::<F, D>::zero(); num_rows],
        });
    }
    let safe_width = plan.z_chunk_width.ok_or_else(|| {
        AkitaError::InvalidSetup(
            "CRT parameters cannot represent one centered product term".to_string(),
        )
    })?;
    // Any chunk no wider than the capacity-safe width is exact. Chunks are
    // kept narrow so that every worker has columns to transform.
    let chunk_width = safe_width.min(fused_tile_width(plan, params)).max(1);
    let centered_lut = (plan.z_bounds.lut <= u64::from(CENTERED_LUT_MAX_ABS))
        .then(|| CenteredMontLut::<W, K>::new(params, plan.z_bounds.lut as i32));
    let num_chunks = plan.z_len.div_ceil(chunk_width);
    let dot_batch = params.pointwise_dot_batch_size();

    let (negacyclic, cyclic) = cfg_fold_reduce!(
        0..num_chunks,
        || (
            vec![CyclotomicRing::<F, D>::zero(); num_rows],
            vec![CyclotomicRing::<F, D>::zero(); num_rows]
        ),
        |mut out: (Vec<CyclotomicRing<F, D>>, Vec<CyclotomicRing<F, D>>), chunk_idx| {
            let chunk = FusedQuotientPlan::chunk_range(plan.z_len, chunk_width, chunk_idx);
            let mut neg_accs = vec![CyclotomicCrtNtt::<W, K, D>::zero(); num_rows];
            let mut cyc_accs = vec![CyclotomicCrtNtt::<W, K, D>::zero(); num_rows];
            let mut scratch = PairedRunScratch::new(dot_batch);
            accumulate_centered_pair_runs(
                source,
                z,
                num_rows,
                chunk,
                centered_lut.as_ref(),
                &mut neg_accs,
                &mut cyc_accs,
                &mut scratch,
                None,
                params,
            );
            for ((neg_dst, cyc_dst), (neg_acc, cyc_acc)) in out
                .0
                .iter_mut()
                .zip(out.1.iter_mut())
                .zip(neg_accs.into_iter().zip(cyc_accs))
            {
                let neg_ring: CyclotomicRing<F, D> = neg_acc.to_ring(params);
                let cyc_ring: CyclotomicRing<F, D> = cyc_acc.to_ring_cyclic(params);
                *neg_dst += neg_ring;
                *cyc_dst += cyc_ring;
            }
            out
        },
        |mut left: (Vec<CyclotomicRing<F, D>>, Vec<CyclotomicRing<F, D>>),
         right: (Vec<CyclotomicRing<F, D>>, Vec<CyclotomicRing<F, D>>)| {
            for (dst, src) in left.0.iter_mut().zip(right.0) {
                *dst += src;
            }
            for (dst, src) in left.1.iter_mut().zip(right.1) {
                *dst += src;
            }
            left
        }
    );

    let quotients = cyclic
        .iter()
        .zip(&negacyclic)
        .map(|(cyc_ring, neg_ring)| quotient_from_cyclic_and_negacyclic(cyc_ring, neg_ring))
        .collect();
    Ok(CenteredProductRows {
        negacyclic,
        quotients,
    })
}

/// Product of a field-form matrix with centered rings, as its reduction
/// modulo `X^D + 1` and its quotient by `X^D + 1`.
///
/// `source` holds `num_rows * z.len()` ring entries in row-major order; each
/// entry is transformed as it is read, so no transform cache is kept. Columns
/// are accumulated in chunks no wider than the CRT capacity of the field's
/// parameter set allows for the largest coefficient of `z`.
///
/// # Errors
///
/// Returns an error when `num_rows` is zero, when `source` is shorter than the
/// matrix shape, when the field has no CRT parameter set at `D`, or when that
/// set cannot represent one product term at the magnitude of `z`.
pub(crate) fn centered_product_rows_streamed<F: Field + CanonicalEncoding, const D: usize>(
    source: &[CyclotomicRing<F, D>],
    num_rows: usize,
    z: &[[i32; D]],
) -> Result<CenteredProductRows<F, D>, AkitaError> {
    if num_rows == 0 {
        return Err(AkitaError::InvalidInput(
            "centered product requires at least one matrix row".to_string(),
        ));
    }
    macro_rules! run {
        ($params:expr) => {{
            let params = $params;
            // No digit rows take part, so the digit bound is never applied.
            let plan = plan_fused_quotients::<F, _, _, D>(&[], z, 0, num_rows, 0, 1, &params)?;
            centered_product_rows_with_params(&FusedMatrixSource::Field(source), z, plan, &params)
        }};
    }
    match select_crt_ntt_params::<F, D>()? {
        ProtocolCrtNttParams::Q32(params) if FieldCrtBases::<F>::Q32 => run!(params),
        ProtocolCrtNttParams::Q64(params) if FieldCrtBases::<F>::Q64 => run!(params),
        ProtocolCrtNttParams::Q128(params) if FieldCrtBases::<F>::Q128 => run!(params),
        _ => Err(FieldCrtBases::<F>::unselectable_base()),
    }
}
