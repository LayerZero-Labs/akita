//! Stage 2 weight tables of a projected-L2 level.
//!
//! The relation sumcheck proves `Σ_x ω₀ + ω₁·W̃ + ω₂·W̃(W̃+1) = c_in` over the
//! level's `2^ν` domain. Square set `σ` adds `ρ_σ·χ_σ` to `ω₂` and `−ρ_σ·χ_σ`
//! to `ω₁`; part `j` adds the product `ρ_{Π,j}·χ̃_{P_j}·ṽ_j` to `ω̃₁`, with
//! `v_j = Π_jᵀλ_j`.
//!
//! The product's factors are multilinear extensions taken separately, but
//! wherever a pair of bound cells lies wholly inside `P_j`, `χ̃_{P_j} = 1`
//! and the product equals the extension of `χ_{P_j}·v_j`; wholly outside,
//! both vanish. The prover therefore adds `ρ_{Π,j}·v_j` on `P_j` to its
//! dense linear table ([`add_projection_weights`]) and corrects the few
//! pairs that straddle a boundary of `P_j`
//! ([`ProjectionBoundary`](super::ProjectionBoundary)). The round messages
//! are those of the two-table product.

use super::PartCells;
use akita_error::AkitaError;
use akita_params::ProjectedL2Shape;
use akita_projection::transpose::{PreparedTranspose, TransposeEvaluator};
use akita_projection::Projection;
use jolt_field::solinas::parallel::*;
use jolt_field::Field;
use std::borrow::Borrow;

/// Cells per worker task of [`add_square_set_weights`].
const WEIGHT_CHUNK: usize = 1 << 13;

/// Add `Σ_σ coefficients[σ]·χ_σ(x)` to `out[x − start]` for every `x` in
/// `start..start + out.len()`, with `χ_σ` the indicator of square set `σ`.
///
/// With `coefficients[σ] = ρ_σ` this adds the square-set terms' quadratic
/// weight, and with `−ρ_σ` their linear weight.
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
                for run in set.runs(chunk_start..chunk_start + weights.len()) {
                    for weight in &mut weights[run.start - chunk_start..run.end - chunk_start] {
                        *weight += coefficient;
                    }
                }
            }
        });
    Ok(())
}

/// Add `(Πᵀλ)[x]` to `out[x − start]` for every cell `x` of `part` in the
/// window `start..start + out.len()`, for the projection and `λ` of
/// `prepared`.
///
/// This adds the merged form `χ_{P_j}·v_j` of a part's Stage 2 product term
/// to a dense linear-weight table: `Πᵀλ` is linear in `λ`, so a caller folds
/// `ρ_{Π,j}` into `λ`. The merged table differs from the product of the
/// separate multilinear extensions only on pairs that straddle a boundary
/// of `P_j`, which [`ProjectionBoundary`](super::ProjectionBoundary)
/// corrects. Workers take whole top-layer blocks through
/// [`add_projection_window`], so each contracts the upper layers once per
/// block, and no cell outside `P_j` is evaluated.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidInput`] when the part and the projection
/// have different domains, and [`AkitaError::InvalidSize`] when the window
/// ends past the domain.
pub fn add_projection_weights<E: Field + 'static, P: Borrow<Projection> + Sync>(
    prepared: &PreparedTranspose<E, P>,
    part: &PartCells,
    start: usize,
    out: &mut [E],
) -> Result<(), AkitaError> {
    let block = prepared.top_block_len();
    let mut slabs = Vec::with_capacity(out.len().div_ceil(block) + 1);
    let mut rest = out;
    let mut slab_start = start;
    while !rest.is_empty() {
        let len = (block - slab_start % block).min(rest.len());
        let (slab, tail) = rest.split_at_mut(len);
        if part.overlaps(slab_start..slab_start + len) {
            slabs.push((slab_start, slab));
        }
        rest = tail;
        slab_start += len;
    }
    let add = |evaluator: &mut TransposeEvaluator<E, &Projection>,
               (slab_start, slab): (usize, &mut [E])| {
        add_projection_window(evaluator, part, slab_start, slab)
    };
    #[cfg(feature = "parallel")]
    {
        slabs
            .into_par_iter()
            .try_for_each_init(|| prepared.evaluator(), add)
    }
    #[cfg(not(feature = "parallel"))]
    {
        let mut evaluator = prepared.evaluator();
        slabs
            .into_iter()
            .try_for_each(|slab| add(&mut evaluator, slab))
    }
}

/// [`add_projection_weights`] on one worker, through its `evaluator`.
///
/// An evaluator keeps the upper layers' contraction of the last top-layer
/// block it read, so a worker that adds consecutive windows of one block
/// contracts them once.
///
/// # Errors
///
/// As [`add_projection_weights`].
pub fn add_projection_window<E: Field + 'static, P: Borrow<Projection>>(
    evaluator: &mut TransposeEvaluator<E, P>,
    part: &PartCells,
    start: usize,
    out: &mut [E],
) -> Result<(), AkitaError> {
    let domain_len = evaluator.projection().plan().domain_len();
    if part.domain_len() != domain_len {
        return Err(AkitaError::InvalidInput(format!(
            "a part of a {}-cell domain under a {domain_len}-cell projection",
            part.domain_len()
        )));
    }
    let end = start
        .checked_add(out.len())
        .filter(|&end| end <= domain_len)
        .ok_or(AkitaError::InvalidSize {
            expected: domain_len,
            actual: start.saturating_add(out.len()),
        })?;
    part.within(start..end).try_for_each(|run| {
        let cells = &mut out[run.start - start..run.end - start];
        evaluator.add_slab(run.start, cells)
    })
}
