//! Stage 2 terms of the projected L2 norm check (#538).
//!
//! A projected-L2 level proves, inside the Stage 2 relation sumcheck, that each
//! square set `σ` has squared norm `S_σ` and that each part `P_j` projects to
//! its image `y_j` under `Π_j`:
//!
//! ```text
//! Σ_σ ρ_σ·(Σ_{i ∈ σ} w_i² − S_σ) + Σ_j ρ_{Π,j}·(⟨Π_jᵀλ_j, w|_{P_j}⟩ − ⟨λ_j, y_j⟩) = 0,
//! ```
//!
//! with `w² = w(w + 1) − w`. Both sides form these terms from the same
//! transcript values through [`ProjectedL2Terms::new`]; the verifier evaluates
//! their weights at the Stage 2 point through [`NormCheckTerms::weights_at`].

use super::relation_sumcheck::{NormCheckTerms, RelationSumcheckWeights};
use crate::ProjectedL2Message;
use akita_error::AkitaError;
use akita_params::{ProjectedL2Shape, SquareSetCells};
use akita_projection::{eval_transpose_at_point, ProjectionPlan};
use jolt_field::Field;

/// The Stage 2 term of one square set `σ`: `−ρ_σ·χ̃_σ` in `ω₁`, `ρ_σ·χ̃_σ` in
/// `ω₂`, and `ρ_σ·S_σ` in the input claim.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectedSquareTerm<E> {
    cells: SquareSetCells,
    part: usize,
    square_sum: E,
    batching: E,
}

/// The Stage 2 term of one part `P_j`: `ρ_{Π,j}·χ̃_{P_j}·ṽ_j` in `ω₁`, with
/// `v_j = Π_jᵀλ_j` over the full `2^ν` domain, and `ρ_{Π,j}·⟨λ_j, y_j⟩` in the
/// input claim. `χ̃_{P_j}` is the sum of the indicators of the part's square
/// sets, which partition it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectionTerm<E> {
    plan: ProjectionPlan,
    seed: [u8; 32],
    lambda: Vec<E>,
    image_claim: E,
    batching: E,
}

/// The Stage 2 terms of one projected-L2 level.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectedL2Terms<E> {
    squares: Vec<ProjectedSquareTerm<E>>,
    projection: Vec<ProjectionTerm<E>>,
}

impl<E> ProjectedSquareTerm<E> {
    /// The batching coefficient `ρ_σ`.
    pub const fn batching(&self) -> &E {
        &self.batching
    }
}

impl<E> ProjectionTerm<E> {
    /// The image challenges `λ_j`.
    pub fn lambda(&self) -> &[E] {
        &self.lambda
    }

    /// The batching coefficient `ρ_{Π,j}`.
    pub const fn batching(&self) -> &E {
        &self.batching
    }
}

impl<E> ProjectedL2Terms<E> {
    /// The square terms, in square-set order.
    pub fn squares(&self) -> &[ProjectedSquareTerm<E>] {
        &self.squares
    }

    /// The projection terms, in part order.
    pub fn projections(&self) -> &[ProjectionTerm<E>] {
        &self.projection
    }
}

impl<E: Field> ProjectedL2Terms<E> {
    /// Form the level's terms from its shape and transcript values: one seed
    /// and one image per part, one square sum per square set, the challenges
    /// `λ_j` of each part `j` in part order, as many as its output count
    /// `o_j`, and the batching coefficients, every `ρ_σ` in square-set order
    /// and then every `ρ_{Π,j}` in part order. Integers enter through their
    /// canonical embedding.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidInput`] when a count differs from the
    /// shape's, and the error of [`ProjectedL2Shape::projection_plan`].
    pub fn new(
        shape: &ProjectedL2Shape,
        seeds: &[[u8; 32]],
        message: &ProjectedL2Message,
        lambda: &[E],
        batching: &[E],
    ) -> Result<Self, AkitaError> {
        let square_count = shape.square_sets().len();
        if seeds.len() != shape.parts().len()
            || message.images.len() != shape.parts().len()
            || message.square_sums.len() != square_count
            || lambda.len() != shape.image_challenges()
            || batching.len() != shape.stage2_batching_coefficients()
        {
            return Err(AkitaError::InvalidInput(
                "projected L2 terms do not match the level's shape".into(),
            ));
        }
        let (square_batching, projection_batching) = batching.split_at(square_count);
        let squares = shape
            .square_set_cells()
            .zip(shape.square_sets())
            .zip(message.square_sums.iter().zip(square_batching))
            .map(
                |((cells, set), (&square_sum, &batching))| ProjectedSquareTerm {
                    cells,
                    part: set.part(),
                    square_sum: E::from_u128(square_sum),
                    batching,
                },
            )
            .collect();
        let mut lambda = lambda;
        let projection = shape
            .parts()
            .iter()
            .enumerate()
            .zip(seeds.iter().zip(&message.images))
            .zip(projection_batching)
            .map(|(((part, part_shape), (&seed, image)), &batching)| {
                let (part_lambda, rest) = lambda
                    .split_at_checked(part_shape.outputs())
                    .ok_or_else(|| {
                        AkitaError::InvalidInput(
                            "projected L2 challenges do not match the parts' outputs".into(),
                        )
                    })?;
                lambda = rest;
                if image.y.len() != part_lambda.len() {
                    return Err(AkitaError::InvalidInput(
                        "projected L2 image does not match its part".into(),
                    ));
                }
                Ok(ProjectionTerm {
                    plan: shape.projection_plan(part)?,
                    seed,
                    lambda: part_lambda.to_vec(),
                    image_claim: part_lambda
                        .iter()
                        .zip(&image.y)
                        .map(|(&challenge, &coordinate)| challenge * E::from_i64(coordinate))
                        .sum(),
                    batching,
                })
            })
            .collect::<Result<Vec<_>, AkitaError>>()?;
        Ok(Self {
            squares,
            projection,
        })
    }

    /// The terms as the level's Stage 2 norm-check terms, in any claim type
    /// `V`: their share of the input claim is public.
    pub fn norm_check<V>(&self) -> NormCheckTerms<'_, E, V> {
        NormCheckTerms::ProjectedL2 {
            squares: &self.squares,
            projection: &self.projection,
        }
    }
}

/// The square and projection terms' weights at `point`.
pub(super) fn weights_at<E: Field + 'static>(
    squares: &[ProjectedSquareTerm<E>],
    projection: &[ProjectionTerm<E>],
    point: &[E],
) -> Result<RelationSumcheckWeights<E>, AkitaError> {
    let mut part_indicators = vec![E::zero(); projection.len()];
    let mut weights = RelationSumcheckWeights::linear(E::zero());
    for square in squares {
        let indicator = square.cells.indicator_at(point)?;
        *part_indicators.get_mut(square.part).ok_or_else(|| {
            AkitaError::InvalidInput("a projected L2 square set names no part".into())
        })? += indicator;
        let weight = square.batching * indicator;
        weights.linear -= weight;
        weights.quadratic += weight;
    }
    for (term, part_indicator) in projection.iter().zip(part_indicators) {
        let transpose = eval_transpose_at_point(&term.plan, term.seed, &term.lambda, point)?;
        weights.linear += term.batching * part_indicator * transpose;
    }
    Ok(weights)
}

/// The square and projection terms' share of the Stage 2 input claim.
pub(super) fn claim<E: Field>(
    squares: &[ProjectedSquareTerm<E>],
    projection: &[ProjectionTerm<E>],
) -> E {
    squares
        .iter()
        .map(|square| square.batching * square.square_sum)
        .chain(
            projection
                .iter()
                .map(|term| term.batching * term.image_claim),
        )
        .sum()
}

#[cfg(test)]
#[path = "projected_l2_terms/tests.rs"]
mod tests;
