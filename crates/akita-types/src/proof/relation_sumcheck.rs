//! Terms of the Stage 2 relation sumcheck in accumulator form.
//!
//! Stage 2 proves `Σ_x ω₀(x) + ω₁(x)·w(x) + ω₂(x)·w(x)(w(x)+1) = c_in` over
//! the flat witness address `x`: a public weight `ω₀`, a linear weight `ω₁`
//! and a quadratic weight `ω₂`. A term that squares `w` fits as well, because
//! `w² = w(w+1) − w`. The prover's and the verifier's Stage 2 term sets list
//! the terms a fold runs; the terms both sides share live here.

#[cfg(feature = "projected-l2")]
use super::projected_l2_terms::{LinearSumTerm, PartImageTerm, SquareSetTerm};
use super::relation_range_image::batch_l2_virtual_evaluations;
use crate::PhysicalResponsePlan;
use akita_algebra::eq_poly::EqPolynomial;
use akita_algebra::offset_eq::{eval_boolean_pair_tensor_families, EqPairTensorFamily};
use akita_error::AkitaError;
use jolt_field::{Field, Ring};
use std::ops::{Add, AddAssign};

/// The Stage 2 weights at one point: `public` (`ω₀`) is added as is,
/// `linear` (`ω₁`) multiplies the witness evaluation `w`, and `quadratic`
/// (`ω₂`) multiplies `w(w+1)`.
///
/// Only a projected-L2 level adds to `public`: its segment shifts
/// (`ProjectedL2Terms::shift_scales`) and its compression flip bit, which
/// also negates the compression digits' share of `linear`
/// (`ProjectedL2Terms::compression_flip`), both with the `projected-l2`
/// feature.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RelationSumcheckWeights<E> {
    /// Public weight `ω₀`.
    pub public: E,
    /// Weight `ω₁` of `w`.
    pub linear: E,
    /// Weight `ω₂` of `w(w+1)`.
    pub quadratic: E,
}

impl<E: Field> RelationSumcheckWeights<E> {
    /// A term that only multiplies `w`.
    pub fn linear(weight: E) -> Self {
        Self {
            public: E::zero(),
            linear: weight,
            quadratic: E::zero(),
        }
    }

    /// A term that only multiplies `w(w+1)`.
    pub fn quadratic(weight: E) -> Self {
        Self {
            public: E::zero(),
            linear: E::zero(),
            quadratic: weight,
        }
    }

    /// The Stage 2 output claim `ω₀ + ω₁·w + ω₂·w(w+1)` at the witness
    /// evaluation `w`.
    pub fn output_claim(&self, witness_evaluation: E) -> E {
        self.public
            + witness_evaluation * (self.linear + self.quadratic * (witness_evaluation + E::one()))
    }
}

impl<E: Field> Add for RelationSumcheckWeights<E> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self {
            public: self.public + rhs.public,
            linear: self.linear + rhs.linear,
            quadratic: self.quadratic + rhs.quadratic,
        }
    }
}

impl<E: Field> AddAssign for RelationSumcheckWeights<E> {
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

/// `−T_g·μ_g` of each segment `g` a projected-L2 level shifts, the scale of
/// its relation weight share `ω_g^rec` in the public weight `ω₀`; `None` for
/// a segment the level does not shift (`specs/projected-l2-norm-check.md`,
/// Protocol: shifts and flip bits).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SegmentShiftScales<E> {
    /// The response digits `ẑ`, `μ_Z = (Σ_k B^k)⁻¹`.
    pub response: Option<E>,
    /// The opening digits `ê`, `μ_E = (Σ_k b_E^k)⁻¹`.
    pub opening: Option<E>,
    /// The inner-image digits `t̂`, `μ_T = (Σ_k b_T^k)⁻¹`.
    pub inner_image: Option<E>,
}

impl<E> SegmentShiftScales<E> {
    /// Whether the level shifts no segment.
    pub const fn is_none(&self) -> bool {
        self.response.is_none() && self.opening.is_none() && self.inner_image.is_none()
    }
}

/// The Stage 2 terms of a fold's norm check.
///
/// Each prover backend compiles the variant it supports where it matches this
/// enum; the verifier evaluates every variant in [`Self::weights_at`]. The
/// degree-3 round loop and the other Stage 2 terms are shared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormCheckTerms<'a, E, V = E> {
    /// Stage 1 checked every witness digit against the digit range and left
    /// the range image `s₁ = Σ_x eq(r₁, x)·w(x)(w(x)+1)` at its final point
    /// `r₁`. Stage 2 binds `s₁` to the committed witness, batched by `γ`.
    DigitRange {
        /// Stage 1's final point `r₁`.
        point: &'a [E],
        /// The range image `s₁`; a verifier holds it as its claim type.
        range_image_evaluation: V,
        /// Stage 2 batching coefficient `γ`.
        batching: E,
    },
    /// The projected L2 norm check (#538): the square sets' exact square sums
    /// and the parts' images, both public, so the terms' share of the input
    /// claim is a public constant ([`crate::ProjectedL2Terms`]).
    #[cfg(feature = "projected-l2")]
    ProjectedL2 {
        /// One term per square set, in the shape's order.
        square_sets: &'a [SquareSetTerm<E>],
        /// One term per part, in the shape's order.
        part_images: &'a [PartImageTerm<E>],
        /// One term per response plane of a shifted level, in plane order.
        linear_sums: &'a [LinearSumTerm<E>],
    },
}

impl<'a, E: Field, V> NormCheckTerms<'a, E, V> {
    /// The digit-range terms: Stage 1's final point `r₁`, the range image
    /// `s₁` and its batching coefficient `γ`; `None` for another norm check's
    /// terms.
    pub const fn digit_range(&self) -> Option<(&'a [E], &V, E)> {
        match self {
            Self::DigitRange {
                point,
                range_image_evaluation,
                batching,
            } => Some((point, range_image_evaluation, *batching)),
            #[cfg(feature = "projected-l2")]
            Self::ProjectedL2 { .. } => None,
        }
    }

    /// The terms' weights at the Stage 2 point `point`.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSize`] when `point` and the terms'
    /// equality point differ in length, and the error of a projected-L2
    /// indicator or transpose evaluation.
    pub fn weights_at(&self, point: &[E]) -> Result<RelationSumcheckWeights<E>, AkitaError>
    where
        E: 'static,
    {
        match self {
            Self::DigitRange {
                point: stage1_point,
                batching,
                ..
            } => Ok(RelationSumcheckWeights::quadratic(
                *batching * EqPolynomial::mle(stage1_point, point)?,
            )),
            #[cfg(feature = "projected-l2")]
            Self::ProjectedL2 {
                square_sets,
                part_images,
                linear_sums,
            } => {
                super::projected_l2_terms::weights_at(square_sets, part_images, linear_sums, point)
            }
        }
    }

    /// The terms' share of the Stage 2 input claim in a claim algebra:
    /// `scale(s₁, γ)` for the digit-range terms, whose `s₁` the claim type
    /// holds, and `constant(c)` for terms whose share `c` is public.
    pub fn claim_with<C>(
        &self,
        scale: impl FnOnce(&V, E) -> C,
        #[cfg_attr(
            not(feature = "projected-l2"),
            expect(
                unused_variables,
                reason = "only projected-L2 terms claim a public share"
            )
        )]
        constant: impl FnOnce(E) -> C,
    ) -> C {
        match self {
            Self::DigitRange {
                range_image_evaluation,
                batching,
                ..
            } => scale(range_image_evaluation, *batching),
            #[cfg(feature = "projected-l2")]
            Self::ProjectedL2 {
                square_sets,
                part_images,
                linear_sums,
            } => constant(super::projected_l2_terms::claim(
                square_sets,
                part_images,
                linear_sums,
            )),
        }
    }
}

impl<E: Field> NormCheckTerms<'_, E> {
    /// The terms' share of the Stage 2 input claim.
    pub fn claim(&self) -> E {
        self.claim_with(|value, batching| batching * *value, |claim| claim)
    }
}

/// The Stage 2 term that ties a physical L2 norm proof to the committed
/// witness digits.
///
/// Stage 1's fused norm sumcheck leaves the virtual response or limb
/// evaluations `E_i` at its final point `r₁`. Stage 2 proves
/// `Σ_i η^{i+1}·E_i = Σ_x w(x)·T(x)`, where `T` recomposes the committed
/// response digits at `r₁` ([`PhysicalResponsePlan::virtualization_families`]).
/// The batching starts at `η`, not at one, so that the other Stage 2 terms
/// own the constant coefficient.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResponseNormTerm<E: Field> {
    plan: PhysicalResponsePlan,
    point: Vec<E>,
    families: Vec<EqPairTensorFamily<E>>,
    claim: E,
}

impl<E: Field + Ring> ResponseNormTerm<E> {
    /// Batch the virtual evaluations Stage 1 left at `point` by `eta`.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSize`] when the evaluation count differs
    /// from the plan's virtual table count.
    pub fn new(
        plan: PhysicalResponsePlan,
        point: Vec<E>,
        eta: E,
        virtual_evaluations: &[E],
    ) -> Result<Self, AkitaError> {
        let (claim, batching) = batch_l2_virtual_evaluations(eta, virtual_evaluations);
        let families = plan.virtualization_families(&batching)?;
        Ok(Self {
            plan,
            point,
            families,
            claim,
        })
    }

    /// The schedule's physical response map.
    pub fn plan(&self) -> &PhysicalResponsePlan {
        &self.plan
    }

    /// Stage 1's final point `r₁`.
    pub fn point(&self) -> &[E] {
        &self.point
    }

    /// The batched recomposition weights, as equality families over the
    /// witness address and `r₁`.
    pub fn families(&self) -> &[EqPairTensorFamily<E>] {
        &self.families
    }

    /// The term's share of the Stage 2 input claim.
    pub fn claim(&self) -> E {
        self.claim
    }

    /// The term's weights at the Stage 2 point `point`.
    ///
    /// # Errors
    ///
    /// Returns an error when `point` does not fit the families' address space.
    pub fn weights_at(&self, point: &[E]) -> Result<RelationSumcheckWeights<E>, AkitaError> {
        Ok(RelationSumcheckWeights::linear(
            eval_boolean_pair_tensor_families::<_, false, false>(
                point,
                &self.point,
                &self.families,
            )?,
        ))
    }
}
