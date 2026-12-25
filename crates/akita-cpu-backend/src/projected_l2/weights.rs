//! Stage 2 weight tables of a projected-L2 level.
//!
//! The relation sumcheck proves `Σ_x ω₀ + ω₁·W̃ + ω₂·W̃(W̃+1) = c_in` over the
//! level's `2^ν` domain. Square set `σ` adds `ρ_σ·χ_σ` to `ω₂` and `−ρ_σ·χ_σ`
//! to `ω₁`; part `j` adds the product `ρ_{Π,j}·χ_{P_j}·v_j` to `ω₁`, with
//! `v_j = Π_jᵀλ_j`. The verifier evaluates `χ̃_{P_j}` and `ṽ_j` separately,
//! so the prover keeps them as two tables of a degree-3 product.

use super::runs;
use akita_error::AkitaError;
use akita_params::ProjectedL2Shape;
use akita_projection::transpose::PreparedTranspose;
use akita_projection::Projection;
use jolt_field::solinas::parallel::*;
use jolt_field::Field;

/// Cells per worker task of [`add_square_set_weights`].
const WEIGHT_CHUNK: usize = 1 << 13;

/// Add `Σ_σ coefficients[σ]·χ_σ(x)` to `out[x − start]` for every `x` in
/// `start..start + out.len()`, with `χ_σ` the indicator of square set `σ`.
///
/// With `coefficients[σ] = ρ_σ` this adds the square terms' quadratic weight,
/// and with `−ρ_σ` their linear weight. Into a zero table, with
/// `coefficients[σ] = 1` exactly when `σ` lies in part `j`, it writes the
/// part's indicator `χ_{P_j}`, since a part is the union of its sets.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidInput`] when `coefficients` does not have one
/// entry per square set or the window overflows `usize`.
pub fn add_square_set_weights<E: Field>(
    shape: &ProjectedL2Shape,
    coefficients: &[E],
    start: usize,
    out: &mut [E],
) -> Result<(), AkitaError> {
    if coefficients.len() != shape.square_sets().len() {
        return Err(AkitaError::InvalidInput(format!(
            "{} weight coefficients for {} square sets",
            coefficients.len(),
            shape.square_sets().len()
        )));
    }
    start
        .checked_add(out.len())
        .ok_or_else(|| AkitaError::InvalidInput("square-set weight window overflows".into()))?;
    let terms: Vec<_> = shape
        .square_set_cells()
        .zip(coefficients)
        .filter(|(_, coefficient)| !coefficient.is_zero())
        .collect();
    cfg_chunks_mut!(out, WEIGHT_CHUNK)
        .enumerate()
        .for_each(|(chunk, weights)| {
            let chunk_start = start + chunk * WEIGHT_CHUNK;
            for (set, &coefficient) in &terms {
                for run in runs(set, chunk_start..chunk_start + weights.len()) {
                    for weight in &mut weights[run.start - chunk_start..run.end - chunk_start] {
                        *weight += coefficient;
                    }
                }
            }
        });
    Ok(())
}

/// Fill `out` with `(Πᵀλ)[start..start + out.len()]` for the sampled
/// `projection`, without materializing `Π`.
///
/// `Πᵀλ` is linear in `λ`, so a caller folds the term's batching coefficient
/// `ρ_{Π,j}` into `lambda`. Workers take whole blocks of `2^ν / r_top` cells,
/// `r_top` the top layer's radix, so each contracts the upper layers once per
/// block and rebuilds its layer-0 tables once per fiber.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidSetup`] when the characteristic of `E` is not
/// the plan's modulus, and [`AkitaError::InvalidSize`] when `lambda` does not
/// have one entry per image coordinate or the window ends past the domain.
pub fn fill_projection_transpose<E: Field + 'static>(
    projection: &Projection,
    lambda: &[E],
    start: usize,
    out: &mut [E],
) -> Result<(), AkitaError> {
    let plan = projection.plan();
    let domain_len = plan.domain_len();
    let end = start
        .checked_add(out.len())
        .filter(|&end| end <= domain_len)
        .ok_or(AkitaError::InvalidSize {
            expected: domain_len,
            actual: start.saturating_add(out.len()),
        })?;
    let prepared = PreparedTranspose::new(projection, lambda)?;
    let top_radix = plan.radices().last().copied().unwrap_or(1);
    let block = (domain_len / top_radix.max(1)).max(1);
    let mut slabs = Vec::with_capacity((end - start).div_ceil(block) + 1);
    let mut rest = out;
    let mut slab_start = start;
    while !rest.is_empty() {
        let len = (block - slab_start % block).min(rest.len());
        let (slab, tail) = rest.split_at_mut(len);
        slabs.push((slab_start, slab));
        rest = tail;
        slab_start += len;
    }
    #[cfg(feature = "parallel")]
    {
        slabs.into_par_iter().try_for_each_init(
            || prepared.evaluator(),
            |evaluator, (slab_start, slab)| evaluator.eval_slab(slab_start, slab),
        )
    }
    #[cfg(not(feature = "parallel"))]
    {
        let mut evaluator = prepared.evaluator();
        slabs
            .into_iter()
            .try_for_each(|(slab_start, slab)| evaluator.eval_slab(slab_start, slab))
    }
}
