//! Public mathematical requests for backend-owned Stage 2 compilation.
use akita_error::AkitaError;
use akita_types::{
    EvaluationTraceGroupParameters, EvaluationTraceInputs, FpExtEncoding, NormCheckTerms,
    ResponseNormTerm,
};
use jolt_field::{CanonicalEncoding, ExtField, Field, Ring};

/// Extension seam: backend compilation of a typed relation request.
///
/// Tracking issue: <https://github.com/LayerZero-Labs/akita/issues/285>.
/// Each request kind names its public mathematical inputs. The implementation
/// owns the compiled representation consumed by its shared Stage 2 engine.
pub trait RelationCompiler<Request> {
    type Output;

    fn compile_relation(&self, request: Request) -> Result<Self::Output, AkitaError>;
}

/// The public relation and challenge history defining its setup contribution.
pub struct RelationWeightRequest<'a, F: Field, E: Field> {
    pub relation: &'a akita_types::RingRelationInstance<F>,
    pub parameters: &'a akita_params::CommittedGroupParams,
    pub alpha: E,
    pub tau1: &'a [E],
    pub claim_coefficients: &'a [E],
    pub opening_source_len: usize,
    pub opening_ring_dimension: usize,
    pub relation_plan: &'a akita_types::RelationRangeImagePlan,
    pub groups: &'a [crate::backend::PreparedRelationGroupPublic<F, E>],
}

/// Public evaluation-trace parameters; contains no witness or CPU tables.
pub struct EvaluationTraceDescription<'a, E: Field> {
    pub group_parameters: Vec<EvaluationTraceGroupParameters<E>>,
    pub digit_witness_domain: akita_params::FlatBooleanDomain,
    pub relation_coefficient_block_len: usize,
    pub witness_layout: &'a akita_params::WitnessLayout,
    pub level_params: &'a akita_params::CommittedGroupParams,
    pub opening_batch: &'a akita_params::OpeningClaimsLayout,
    pub claim_coefficients: &'a [E],
}

impl<'a, E: Field> EvaluationTraceDescription<'a, E> {
    #[allow(clippy::too_many_arguments)]
    pub fn try_new<F>(
        digit_witness_domain: akita_params::FlatBooleanDomain,
        relation_coefficient_block_len: usize,
        witness_layout: &'a akita_params::WitnessLayout,
        level_params: &'a akita_params::CommittedGroupParams,
        opening_batch: &'a akita_params::OpeningClaimsLayout,
        prepared_points: &[akita_types::PreparedOpeningPoint<F, E>],
        claim_coefficients: &'a [E],
        basis: akita_params::BasisMode,
    ) -> Result<Self, AkitaError>
    where
        F: Field + CanonicalEncoding + Ring,
        E: FpExtEncoding<F> + ExtField<F> + Ring,
    {
        let group_parameters =
            akita_types::prepare_evaluation_trace_group_parameters(&EvaluationTraceInputs {
                digit_witness_domain,
                relation_coefficient_block_len,
                witness_layout,
                level_params,
                opening_batch,
                prepared_points,
                claim_coefficients,
                basis,
            })?;
        Ok(Self {
            group_parameters,
            digit_witness_domain,
            relation_coefficient_block_len,
            witness_layout,
            level_params,
            opening_batch,
            claim_coefficients,
        })
    }
}

/// Semantic opening contributions compiled by the selected Stage 2 backend.
pub enum Stage2OpeningDescription<'a, E: Field> {
    EvaluationTrace {
        trace: EvaluationTraceDescription<'a, E>,
        output_scale: E,
    },
    /// One ring-switch authority for both relation weights and linear terms.
    CoefficientPacking {
        semantics: akita_types::CoefficientPackingBatchSemantics<'a, E>,
        /// Prover tables for each semantic group, in `semantics.groups()` order.
        tables: Vec<&'a akita_types::SubringCoefficientPackingTables<E>>,
    },
}

/// The Stage 2 terms a backend compiles into one session.
///
/// Each term is one summand of the accumulator form
/// `Σ_x ω₀(x) + ω₁(x)·w(x) + ω₂(x)·w(x)(w(x)+1)` (see
/// [`RelationSumcheckWeights`](akita_types::RelationSumcheckWeights)), given by
/// the sources of its weights and its share of the input claim. No term here
/// has a public weight `ω₀`. A term the fold does not run is `None`, so no
/// claim outlives its weights. The relation request compiles the ring
/// relation, compressed RHS rows included, and its plan fixes the session
/// geometry. Only the fold orchestration builds this value.
///
/// Extension seam: projected L2 norm check (#538). A shift `T_g` of a witness segment
/// `g` adds `−T_g·μ_g·ω_g^rec` to `ω₀`, where `ω_g^rec` is the part of `ω₁`
/// through which consumers read `g` in recomposed form (the relation, opening
/// and response-norm weights on `g`'s cells) and `μ_g = (Σ_k w_{g,k})⁻¹`
/// inverts the sum of `g`'s digit-plane weights. The compression flip bit `f`
/// rescales the compression rows' weight `ω_C` by `(1 − 2f)` in `ω₁` and adds
/// `−f·ω_C` to `ω₀`. The relation request compiles `ω_C` with the ring
/// relation, so both corrections are one new field here.
pub struct RelationSumcheckTerms<'a, F: Field, E: Field> {
    pub(crate) norm_check: NormCheckInputs<'a, E>,
    pub(crate) relation: RelationWeightRequest<'a, F, E>,
    pub(crate) relation_claim: E,
    pub(crate) opening: Stage2OpeningDescription<'a, E>,
    pub(crate) opening_claim: E,
    pub(crate) response_norm: Option<ResponseNormTerm<E>>,
    pub(crate) compression_binary: Option<CompressionBinaryTerm<'a, E>>,
}

/// A level's Stage 2 norm-check inputs.
#[derive(Clone, Copy)]
pub enum NormCheckInputs<'a, E: Field> {
    /// A digit-range level's range image: Stage 1's final point `r₁`, the
    /// range image `s₁` and its batching coefficient `γ`.
    RangeImage {
        point: &'a [E],
        range_image_evaluation: E,
        batching: E,
    },
    /// A projected-L2 level's terms.
    #[cfg(feature = "projected-l2")]
    ProjectedL2(ProjectedL2NormCheckInputs<'a, E>),
}

/// A projected-L2 level's Stage 2 terms with the shape they were formed from
/// and the projections the level's parts were sampled with, in part order.
#[cfg(feature = "projected-l2")]
#[derive(Clone, Copy)]
pub struct ProjectedL2NormCheckInputs<'a, E> {
    pub shape: &'a akita_params::ProjectedL2Shape,
    pub terms: &'a akita_types::ProjectedL2Terms<E>,
    pub projections: &'a [akita_projection::Projection],
}

impl<'a, E: Field> NormCheckInputs<'a, E> {
    /// The terms as the shared Stage 2 norm-check terms.
    pub fn terms(&self) -> NormCheckTerms<'a, E> {
        match *self {
            Self::RangeImage {
                point,
                range_image_evaluation,
                batching,
            } => NormCheckTerms::RangeImage {
                point,
                range_image_evaluation,
                batching,
            },
            #[cfg(feature = "projected-l2")]
            Self::ProjectedL2(projected) => projected.terms.norm_check(),
        }
    }
}

/// The compressed payload's check that every compression digit lies in
/// `{-1, 0}`: `Σ_x ρ·1_I(x)·eq(r, x)·w(x)(w(x)+1) = 0`, with the support `I`
/// fixed by the relation's witness layout. Its input claim is zero.
#[derive(Clone, Copy, Debug)]
pub struct CompressionBinaryTerm<'a, E> {
    /// Equality point `r`: Stage 1's final point on a digit-range level, the
    /// `Tau0Point` draw `τ_C` on a projected-L2 level.
    pub point: &'a [E],
    /// Batching coefficient `ρ`.
    pub batching: E,
}

impl<'a, F: Field, E: Field> RelationSumcheckTerms<'a, F, E> {
    pub fn norm_check(&self) -> NormCheckTerms<'a, E> {
        self.norm_check.terms()
    }
    /// A projected-L2 level's norm-check inputs; `None` on a digit-range
    /// level.
    #[cfg(feature = "projected-l2")]
    pub fn projected_l2(&self) -> Option<ProjectedL2NormCheckInputs<'a, E>> {
        match self.norm_check {
            NormCheckInputs::ProjectedL2(projected) => Some(projected),
            NormCheckInputs::RangeImage { .. } => None,
        }
    }
    pub fn relation(&self) -> &RelationWeightRequest<'a, F, E> {
        &self.relation
    }
    pub fn opening(&self) -> &Stage2OpeningDescription<'a, E> {
        &self.opening
    }
    pub fn into_opening(self) -> Stage2OpeningDescription<'a, E> {
        self.opening
    }
    pub fn response_norm(&self) -> Option<&ResponseNormTerm<E>> {
        self.response_norm.as_ref()
    }
    pub fn compression_binary(&self) -> Option<CompressionBinaryTerm<'a, E>> {
        self.compression_binary
    }
    /// Whether the committed compression digits `y'` stand for
    /// `y = −y' − 1`: a projected-L2 level's flip bit `f = 1`.
    pub fn compression_flipped(&self) -> bool {
        match self.norm_check {
            NormCheckInputs::RangeImage { .. } => false,
            #[cfg(feature = "projected-l2")]
            NormCheckInputs::ProjectedL2(projected) => {
                projected.terms.compression_flip() == Some(true)
            }
        }
    }

    /// The claims of the terms that only weight `w`: the relation, the
    /// opening and the response norm.
    pub fn linear_claim(&self) -> E {
        self.relation_claim
            + self.opening_claim
            + self
                .response_norm
                .as_ref()
                .map_or_else(E::zero, ResponseNormTerm::claim)
    }

    /// The Stage 2 input claim. The compression binary check claims zero.
    pub fn input_claim(&self) -> E {
        self.norm_check().claim() + self.linear_claim()
    }
}

/// Root rows compiled at the shared ring-switch point, before the fused Stage 2.
/// The caller fixes the successor commitment before sampling these weights.
#[cfg(feature = "binary")]
pub struct NativeRootRelationRequest<'a, E: Field> {
    pub relation: &'a akita_types::native_root_relation::NativeRootRelation<E>,
    pub alpha: E,
    pub row_weights: &'a [E],
    pub padding_weights: &'a [E],
}
