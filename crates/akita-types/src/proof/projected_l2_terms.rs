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
//! with `w² = w(w + 1) − w`. A level that shifts its response by `T` adds
//! `Σ_k ρ_{L,k}·(Σ_{i ∈ Z_k} w_i − L_k)` for the linear sums `L_k` of its
//! planes `Z_k`, and its relation reads the response planes through the
//! public weight `−T·μ_Z·ω_Z^rec`, with `μ_Z = (Σ_k B^k)⁻¹`; a shifted
//! opening or inner-image segment `g` adds its own `−T_g·μ_g·ω_g^rec`
//! (`specs/projected-l2-norm-check.md`, Protocol: shifts and flip bits).
//! Both sides form these terms from the same transcript values through
//! [`ProjectedL2Terms::new`]; the verifier evaluates their weights at the
//! Stage 2 point through [`NormCheckTerms::weights_at`].

use super::relation_sumcheck::{NormCheckTerms, RelationSumcheckWeights, SegmentShiftScales};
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

/// The Stage 2 term of one response plane's linear sum `L_k` on a shifted
/// level: `ρ_{L,k}·χ̃_{Z,k}` in `ω₁` and `ρ_{L,k}·L_k` in the input claim.
/// The plane's one square set holds its cells (shift rules).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinearSumTerm<E> {
    cells: SquareSetCells,
    linear_sum: E,
    batching: E,
}

/// The Stage 2 terms of one projected-L2 level.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectedL2Terms<E> {
    squares: Vec<ProjectedSquareTerm<E>>,
    projection: Vec<ProjectionTerm<E>>,
    linear_sums: Vec<LinearSumTerm<E>>,
    shift_scales: SegmentShiftScales<E>,
    compression_flip: Option<bool>,
}

/// The public shifts a projected-L2 level's Stage 2 reads, each present
/// exactly when the level's shape has it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProjectedL2LevelShifts<E> {
    /// `T`, the response shift, from the level's shift message.
    pub response: Option<i128>,
    /// `T_E`, from the level's opening payload.
    pub opening: Option<E>,
    /// `T_T`, from the predecessor's shift message.
    pub inner_image: Option<E>,
    /// `f`, the compression flip bit, from the level's shift message.
    pub compression_flip: Option<bool>,
}

impl<E> ProjectedL2LevelShifts<E> {
    fn match_shape(&self, shape: &ProjectedL2Shape) -> bool {
        self.response.is_some() == shape.response_shift().is_some()
            && self.opening.is_some() == shape.opening_shift().is_some()
            && self.inner_image.is_some() == shape.inner_image_shift().is_some()
            && self.compression_flip.is_some() == shape.compression_flip()
    }
}

/// `−T·w⁻¹` for a shift `T` and the residue `w` of its segment's plane
/// weight sum.
fn shift_scale<E: Field>(shift: E, weight_sum: u128) -> Result<E, AkitaError> {
    let inverse = E::from_u128(weight_sum).inverse().ok_or_else(|| {
        AkitaError::InvalidSetup("a shifted segment's plane weights sum to zero".into())
    })?;
    Ok(-(shift * inverse))
}

impl<E> LinearSumTerm<E> {
    /// The plane's cells.
    pub const fn cells(&self) -> &SquareSetCells {
        &self.cells
    }

    /// The batching coefficient `ρ_{L,k}`.
    pub const fn batching(&self) -> &E {
        &self.batching
    }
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

    /// The linear-sum terms, in plane order; empty on a level that shifts
    /// nothing.
    pub fn linear_sums(&self) -> &[LinearSumTerm<E>] {
        &self.linear_sums
    }

    /// `−T·μ_Z`, the factor of the relation's weight on the response cells
    /// `ω_Z^rec` in the public weight `ω₀`; `None` on a level that shifts
    /// nothing.
    pub const fn response_shift_scale(&self) -> Option<&E> {
        self.shift_scales.response.as_ref()
    }

    /// `−T_g·μ_g` of every shifted segment.
    pub const fn shift_scales(&self) -> &SegmentShiftScales<E> {
        &self.shift_scales
    }

    /// The compression flip bit `f`; `None` on a level without one.
    pub const fn compression_flip(&self) -> Option<bool> {
        self.compression_flip
    }
}

impl<E: Field> ProjectedL2Terms<E> {
    /// Form the level's terms from its shape and transcript values: one seed
    /// and one image per part, one square sum per square set, the level's
    /// public shifts, on a shifted level one linear sum per plane, the challenges
    /// `λ_j` of each part `j` in part order, as many as its output count
    /// `o_j`, and the batching coefficients, every `ρ_σ` in square-set order,
    /// then every `ρ_{Π,j}` in part order, then every `ρ_{L,k}` in plane
    /// order. Integers enter through their canonical embedding.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidInput`] when a count differs from the
    /// shape's or the shifts do not match the level's,
    /// [`AkitaError::InvalidSetup`] when a shifted segment's plane weight sum
    /// is zero in `E`, which the level's checks rule out modulo `q`, and the
    /// error of
    /// [`ProjectedL2Shape::projection_plan`].
    pub fn new(
        shape: &ProjectedL2Shape,
        seeds: &[[u8; 32]],
        message: &ProjectedL2Message,
        shifts: &ProjectedL2LevelShifts<E>,
        lambda: &[E],
        batching: &[E],
    ) -> Result<Self, AkitaError> {
        let square_count = shape.square_sets().len();
        let plane_count = shape
            .response_shift()
            .map_or(0, |response| response.linear_sum_bounds().len());
        if seeds.len() != shape.parts().len()
            || message.images.len() != shape.parts().len()
            || message.square_sums.len() != square_count
            || message.linear_sums.len() != plane_count
            || !shifts.match_shape(shape)
            || lambda.len() != shape.image_challenges()
            || batching.len() != shape.stage2_batching_coefficients()
        {
            return Err(AkitaError::InvalidInput(
                "projected L2 terms do not match the level's shape".into(),
            ));
        }
        let (square_batching, rest) = batching.split_at(square_count);
        let (projection_batching, linear_batching) = rest.split_at(shape.parts().len());
        let linear_sums = message
            .linear_sums
            .iter()
            .zip(linear_batching)
            .enumerate()
            .map(|(plane, (&linear_sum, &batching))| {
                let cells = shape
                    .square_set_cells()
                    .find(|cells| {
                        matches!(cells, SquareSetCells::Plane { plane: named, .. }
                            if *named == plane)
                    })
                    .ok_or_else(|| {
                        AkitaError::InvalidInput(
                            "a shifted response plane has no square set".into(),
                        )
                    })?;
                Ok(LinearSumTerm {
                    cells,
                    linear_sum: E::from_i128(linear_sum),
                    batching,
                })
            })
            .collect::<Result<Vec<_>, AkitaError>>()?;
        let shift_scales = SegmentShiftScales {
            response: shape
                .response_shift()
                .zip(shifts.response)
                .map(|(response, shift)| shift_scale(E::from_i128(shift), response.weight_sum()))
                .transpose()?,
            opening: shape
                .opening_shift()
                .zip(shifts.opening)
                .map(|(segment, shift)| shift_scale(shift, segment.weight_residue()))
                .transpose()?,
            inner_image: shape
                .inner_image_shift()
                .zip(shifts.inner_image)
                .map(|(segment, shift)| shift_scale(shift, segment.weight_residue()))
                .transpose()?,
        };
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
            linear_sums,
            shift_scales,
            compression_flip: shifts.compression_flip,
        })
    }

    /// The terms as the level's Stage 2 norm-check terms, in any claim type
    /// `V`: their share of the input claim is public.
    pub fn norm_check<V>(&self) -> NormCheckTerms<'_, E, V> {
        NormCheckTerms::ProjectedL2 {
            squares: &self.squares,
            projection: &self.projection,
            linear_sums: &self.linear_sums,
        }
    }
}

/// The square, projection and linear-sum terms' weights at `point`.
pub(super) fn weights_at<E: Field + 'static>(
    squares: &[ProjectedSquareTerm<E>],
    projection: &[ProjectionTerm<E>],
    linear_sums: &[LinearSumTerm<E>],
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
    for term in linear_sums {
        weights.linear += term.batching * term.cells.indicator_at(point)?;
    }
    Ok(weights)
}

/// The square, projection and linear-sum terms' share of the Stage 2 input
/// claim.
pub(super) fn claim<E: Field>(
    squares: &[ProjectedSquareTerm<E>],
    projection: &[ProjectionTerm<E>],
    linear_sums: &[LinearSumTerm<E>],
) -> E {
    squares
        .iter()
        .map(|square| square.batching * square.square_sum)
        .chain(
            projection
                .iter()
                .map(|term| term.batching * term.image_claim),
        )
        .chain(
            linear_sums
                .iter()
                .map(|term| term.batching * term.linear_sum),
        )
        .sum()
}

#[cfg(test)]
#[path = "projected_l2_terms/tests.rs"]
mod tests;
