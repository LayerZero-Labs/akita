//! Stage 2 of a projected-L2 level (#538).
//!
//! The sumcheck proves `Σ_x ω₀(x) + ω₁(x)·w(x) + ω₂(x)·w(x)(w(x)+1)` over
//! the level's `2^ν` cells, with the boundary corrections below:
//!
//! - `ω₀`, on a level that shifts a segment `g` by `T_g`: `−T_g·μ_g`
//!   ([`akita_types::ProjectedL2Terms::shift_scales`]) times the weights that
//!   read `g` recomposed: on `ẑ` the relation and opening weights on its
//!   cells, on `ê` the consistency rows' (the packed E events under
//!   coefficient packing) and the opening's, on `t̂` the inner rows'
//!   ([`CompiledStage2Weights::recomposed_et`]); under a flip bit `f = 1`,
//!   `−ω_C` on the compression digits;
//! - `ω₁`: the relation, opening and compression-relation weights, the
//!   compression digits' under a flip bit `f = 1` negated, each
//!   square set's `−ρ_σ·χ_σ`, each part's merged projection weights
//!   `χ_{P_j}·Π_jᵀ(ρ_{Π,j}·λ_j)`, and on a shifted level each plane's
//!   `ρ_{L,k}·χ_{Z,k}`;
//! - `ω₂`: each square set's `ρ_σ·χ_σ` and, on a compressed level, the
//!   compression check's `ρ_C·ẽq(τ_C, x)` on its support.
//!
//! The prover keeps `L = ω₁ + ω₂` dense, in which the square sets' weights
//! cancel, and `ω₂` as runs ([`quadratic`]): the summand is
//! `ω₀ + L·w + ω₂·w²` ([`rounds`]). Every table is zero past the cells
//! that any of its terms or the witness reach, so each table stops there.
//!
//! The merged projection weights differ from the product `χ̃_{P_j}·ṽ_j` the
//! verifier evaluates only on pairs that straddle a boundary of `P_j`;
//! [`ProjectionBoundary`] supplies the difference each round and at the end.
//! Round 0 fills each window of `L` and `ω₀` and sums the window while it
//! is in cache. The first bind needs `r₀`, which the round-0 message fixes,
//! so it cannot share that pass; every later bind gathers the next round's
//! sums in its own pass. The witness stays in its store until the second
//! bind, which folds four stored cells into each cell of its table.

mod quadratic;
mod rounds;

use super::relation_range_image::{PreparedCompressionBinaryTerm, PreparedProverLinearTerms};
use crate::opaque::relation_weights::{RecomposedSegments, RelationWeightFactorization};
use crate::opaque::{CompiledStage2Weights, RelationWeightDescription};
use crate::projected_l2::{
    add_projection_window, add_square_set_weights, PartCells, ProjectionBoundary, FILL_WINDOW,
};
use crate::sources::witness_coeffs::{CoeffKernel, CoeffView, WitnessCoeffs};
use akita_algebra::{scale, scale_add, PairFold};
use akita_error::AkitaError;
use akita_params::{ProjectedL2Shape, SquareSetCells};
use akita_projection::transpose::{PreparedTranspose, TransposeEvaluator};
use akita_projection::Projection;
use akita_prover::backend::ProjectedL2NormCheckInputs;
use akita_sumcheck::fold_small_pair;
use jolt_field::solinas::parallel::*;
use jolt_field::{Field, Fold, Ring, Unreduced};
use jolt_poly::UnivariatePoly;
use quadratic::{QuadraticPairs, QuadraticRuns};
use rounds::{bind_and_sum, compact_pair_sums, BindOutputs, CompactFold, DenseSums, FieldFold};
use std::ops::Range;
use std::sync::Arc;

/// A level's table over its first `len` cells, zero past them. `values`
/// pads `len` to a multiple of four with zeros, so a bind reads whole
/// pairs of pairs; `spare` is the previous level's allocation. The first
/// level's domain has at least four cells, so its first bind reads whole
/// pairs of pairs too; the last two levels' padding lies past their one-
/// and two-cell domains, and only the last bind reads it, as the zeros it
/// holds.
struct Table<E> {
    values: Vec<E>,
    spare: Vec<E>,
    len: usize,
}

/// `len` zeros on huge pages where the host grants them, written by every
/// worker so that the first touch of the table's pages is spread across
/// them.
fn zeros<E: Field>(len: usize) -> Vec<E> {
    let mut values = Vec::with_capacity(len);
    crate::huge_pages::advise(values.spare_capacity_mut());
    #[cfg(feature = "parallel")]
    values.par_extend((0..len).into_par_iter().map(|_| E::zero()));
    #[cfg(not(feature = "parallel"))]
    values.extend((0..len).map(|_| E::zero()));
    values
}

/// The cells of a table of `len` cells that a bind computes: its cells up
/// to an even count.
const fn computed_cells(len: usize) -> usize {
    len.next_multiple_of(2)
}

/// The cells a table of `len` cells holds: a multiple of four, so that a
/// bind reads whole pairs of pairs, zero past [`computed_cells`].
const fn padded_cells(len: usize) -> usize {
    len.next_multiple_of(4)
}

impl<E: Field> Table<E> {
    fn new(values: Vec<E>, len: usize) -> Self {
        Self {
            values,
            spare: Vec::new(),
            len,
        }
    }

    /// The cells of the next level's table.
    const fn next_len(&self) -> usize {
        self.len.div_ceil(2)
    }

    /// `values` cut to the cells of a table of `len` cells, zero past the
    /// cells a bind computes; `values` holds at least that many.
    fn pad(values: &mut Vec<E>, len: usize) {
        values.truncate(padded_cells(len));
        values[computed_cells(len)..].fill(E::zero());
    }

    /// The next level's table, in the spare allocation when it fits.
    fn next(&mut self) -> Table<E> {
        let len = self.next_len();
        let mut values = std::mem::take(&mut self.spare);
        if values.len() < padded_cells(len) {
            values = zeros(padded_cells(len));
        }
        Self::pad(&mut values, len);
        Table::new(values, len)
    }

    /// The cells a bind computes of a next level from [`Self::next`].
    fn computed(&mut self) -> &mut [E] {
        &mut self.values[..computed_cells(self.len)]
    }

    /// The cells a bind computes of the next level in place, over this
    /// table's first cells.
    fn halved_cells(&self) -> usize {
        computed_cells(self.next_len())
    }

    /// Install the next level that a bind wrote over this table's first
    /// [`Self::halved_cells`] cells.
    fn halve(&mut self) {
        let len = self.next_len();
        Self::pad(&mut self.values, len);
        self.len = len;
    }

    /// Install the next level from [`Self::next`].
    fn advance(&mut self, next: Table<E>) {
        self.spare = std::mem::replace(&mut self.values, next.values);
        self.len = next.len;
    }

    fn terminal(&self) -> E {
        self.values.first().copied().unwrap_or_else(E::zero)
    }
}

/// The witness: its coefficient store until the second bind, with the
/// first challenge once it is bound, then the bound field table over as
/// many cells as `L`.
enum Stage2Witness<E> {
    Compact {
        coeffs: WitnessCoeffs,
        first: Option<E>,
    },
    Bound(Table<E>),
}

/// The sumcheck prover of a projected-L2 level's Stage 2.
pub(crate) struct ProjectedRelationProver<E: Field + 'static> {
    input_claim: E,
    num_vars: usize,
    witness: Stage2Witness<E>,
    /// `L = ω₁ + ω₂`.
    linear: Table<E>,
    /// `ω₀`, on a level that shifts a segment or carries sparse public
    /// weights.
    public: Option<Table<E>>,
    /// `ω₂`'s pairs for the current round.
    quadratic_pairs: QuadraticPairs<E>,
    /// `ω₂` at the bound point, once every variable is bound.
    quadratic_terminal: E,
    boundaries: Vec<ProjectionBoundary<E, Arc<Projection>>>,
    /// The dense part of the current round's message.
    sums: DenseSums<E>,
    bound: usize,
}

impl<E> ProjectedRelationProver<E>
where
    E: Field + Ring + Unreduced + Fold + 'static,
{
    /// The prover over `domain_len` cells for a witness store, the level's
    /// compiled relation weights and opening terms, and its norm-check
    /// terms; `input_claim` is the Stage 2 input claim.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::Internal`] when the inputs disagree on the
    /// domain or carry a response-norm term, which a projected-L2 level
    /// does not draw.
    pub(crate) fn new(
        witness: WitnessCoeffs,
        domain_len: usize,
        weights: CompiledStage2Weights<E>,
        opening: PreparedProverLinearTerms<E>,
        projected: ProjectedL2NormCheckInputs<'_, E>,
        input_claim: E,
    ) -> Result<Self, AkitaError> {
        let shape = projected.shape;
        if domain_len < 4
            || !domain_len.is_power_of_two()
            || shape.domain_vars() != domain_len.trailing_zeros() as usize
            || witness.len() > domain_len
        {
            return Err(AkitaError::Internal(
                "projected L2 Stage 2 domain differs from its shape or witness".into(),
            ));
        }
        let CompiledStage2Weights {
            response_norm,
            ordinary,
            linear: mut sparse_linear,
            public: mut sparse_public,
            recomposed_et,
            binary,
        } = weights;
        if response_norm.is_some() {
            return Err(AkitaError::Internal(
                "a projected L2 level has no response-norm term".into(),
            ));
        }
        let (reduced, relation) = match ordinary {
            RelationWeightDescription::ReducedEvaluations { evaluations, .. } => {
                if evaluations.len() != domain_len {
                    return Err(AkitaError::Internal(
                        "reduced relation weights differ from the Stage 2 domain".into(),
                    ));
                }
                (Some(evaluations), None)
            }
            RelationWeightDescription::QuotientFactored(factored) => {
                if factored
                    .common_alpha_factor()
                    .len()
                    .checked_mul(factored.relation_lane_weights().len())
                    != Some(domain_len)
                {
                    return Err(AkitaError::Internal(
                        "factored relation weights differ from the Stage 2 domain".into(),
                    ));
                }
                (None, Some(factored))
            }
        };
        sparse_linear.sort_unstable_by_key(|&(index, _)| index);
        sparse_public.sort_unstable_by_key(|&(index, _)| index);
        let binary = binary
            .map(|binary| binary_weights(&binary, domain_len))
            .transpose()?
            .unwrap_or_default();
        if [&sparse_linear, &sparse_public, &binary]
            .iter()
            .any(|weights| {
                weights
                    .last()
                    .is_some_and(|&(index, _)| index >= domain_len)
            })
        {
            return Err(AkitaError::Internal(
                "sparse Stage 2 weights exceed the domain".into(),
            ));
        }
        let prepare = tracing::info_span!("projected_stage2_prepare").entered();
        let fill = Stage2Fill::new(
            shape,
            relation,
            recomposed_et,
            opening,
            Stage2Sparse {
                linear: sparse_linear,
                binary,
                public: sparse_public,
            },
            projected,
        )?;
        let quadratic_pairs = fill.quadratic().pairs();
        let public_len = fill
            .public_extent()
            .map(|len| padded_cells(len).min(domain_len));
        let len = padded_cells(
            fill.linear_extent(reduced.as_deref())
                .max(witness.len())
                .max(public_len.unwrap_or(0)),
        )
        .min(domain_len);
        let mut linear = match reduced {
            Some(mut evaluations) => {
                evaluations.truncate(len);
                evaluations
            }
            None => zeros(len),
        };
        let mut public = public_len.map(zeros);
        drop(prepare);
        let sums = tracing::info_span!(
            "projected_stage2_fill",
            cells = len,
            parts = fill.parts.len()
        )
        .in_scope(|| {
            witness.dispatch(RoundZeroFill {
                fill: &fill,
                linear: &mut linear,
                public: public.as_deref_mut(),
                quadratic: &quadratic_pairs,
            })
        })?;
        let boundaries = fill
            .parts
            .iter()
            .map(|(prepared, part)| ProjectionBoundary::new(prepared, part))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            input_claim,
            num_vars: shape.domain_vars(),
            witness: Stage2Witness::Compact {
                coeffs: witness,
                first: None,
            },
            linear: Table::new(linear, len),
            public: public
                .zip(public_len)
                .map(|(values, len)| Table::new(values, len)),
            quadratic_pairs,
            quadratic_terminal: E::zero(),
            boundaries,
            sums,
            bound: 0,
        })
    }

    pub(crate) const fn num_rounds(&self) -> usize {
        self.num_vars
    }

    pub(crate) const fn input_claim(&self) -> E {
        self.input_claim
    }

    /// The current round's message, of degree at most 3.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidInput`] after the last round.
    pub(crate) fn round_polynomial(
        &mut self,
        previous_claim: E,
    ) -> Result<UnivariatePoly<E>, AkitaError> {
        if self.bound == self.num_vars {
            return Err(AkitaError::InvalidInput(
                "projected L2 Stage 2 has no round left".into(),
            ));
        }
        let corrections = self.correction_evaluations();
        let DenseSums {
            constant,
            quadratic,
            cubic,
        } = self.sums;
        // The claim is the message's sum at 0 and 1; it fixes the dense
        // part's linear coefficient.
        let at_one = previous_claim - constant - corrections[0] - corrections[1];
        let linear = at_one - constant - quadratic - cubic;
        let dense = |t: E| constant + t * (linear + t * (quadratic + t * cubic));
        let evaluations = [0, 2, 3].map(|t| dense(E::from_u64(t as u64)) + corrections[t]);
        Ok(UnivariatePoly::from_evals_and_hint(
            previous_claim,
            &evaluations,
        ))
    }

    /// Bind the lowest unbound variable to `challenge`, and gather the
    /// next round's sums in the same pass.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidInput`] after the last round, and the
    /// error of a boundary's bind.
    pub(crate) fn bind(&mut self, challenge: E) -> Result<(), AkitaError> {
        if self.bound == self.num_vars {
            return Err(AkitaError::InvalidInput(
                "projected L2 Stage 2 has no variable left".into(),
            ));
        }
        let _span = tracing::info_span!("projected_stage2_bind", cells = self.linear.len).entered();
        let quadratic = self.quadratic_pairs.bind(challenge);
        let last = self.bound + 1 == self.num_vars;
        let quadratic_pairs = if last {
            QuadraticPairs::default()
        } else {
            quadratic.pairs()
        };
        let next = (!last).then_some(&quadratic_pairs);
        let (linear_cells, next_len) = (self.linear.halved_cells(), self.linear.next_len());
        let mut public_out = self.public.as_mut().map(Table::next);
        let public_in = self.public.as_ref().map(|public| public.values.as_slice());
        let (sums, table) = match &mut self.witness {
            // The first bind leaves the witness in its store unless this is
            // the last round; the second writes the table.
            Stage2Witness::Compact { coeffs, first } => {
                let (first_challenge, second) = match *first {
                    Some(bound) => (bound, Some(challenge)),
                    None => (challenge, None),
                };
                let mut witness_out = (second.is_some() || last)
                    .then(|| Table::new(zeros(padded_cells(next_len)), next_len));
                let sums = coeffs.dispatch(CompactBind {
                    linear: &mut self.linear.values,
                    public: public_in,
                    first: first_challenge,
                    second,
                    outputs: BindOutputs {
                        witness: witness_out.as_mut().map(Table::computed),
                        linear: linear_cells,
                        public: public_out.as_mut().map(Table::computed),
                    },
                    next,
                })?;
                *first = Some(first_challenge);
                (sums, witness_out)
            }
            Stage2Witness::Bound(witness) => {
                let mut witness_out = witness.next();
                let sums = bind_and_sum(
                    &FieldFold {
                        values: &witness.values,
                        fold: PairFold::new(challenge),
                    },
                    &mut self.linear.values,
                    public_in,
                    challenge,
                    BindOutputs {
                        witness: Some(witness_out.computed()),
                        linear: linear_cells,
                        public: public_out.as_mut().map(Table::computed),
                    },
                    next,
                )?;
                witness.advance(witness_out);
                (sums, None)
            }
        };
        if let Some(table) = table {
            self.witness = Stage2Witness::Bound(table);
        }
        self.linear.halve();
        if let (Some(public), Some(next)) = (&mut self.public, public_out) {
            public.advance(next);
        }
        if last {
            self.quadratic_terminal = quadratic.first();
        }
        self.quadratic_pairs = quadratic_pairs;
        self.sums = sums;
        for boundary in &mut self.boundaries {
            boundary.bind(challenge)?;
        }
        self.bound += 1;
        Ok(())
    }

    /// Errors before the last round.
    fn check_finished(&self) -> Result<(), AkitaError> {
        if self.bound == self.num_vars {
            Ok(())
        } else {
            Err(AkitaError::InvalidInput(
                "projected L2 Stage 2 read before its last round".into(),
            ))
        }
    }

    /// The witness at the bound point.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidInput`] before the last round.
    pub(crate) fn final_w_eval(&self) -> Result<E, AkitaError> {
        self.check_finished()?;
        match &self.witness {
            Stage2Witness::Bound(witness) => Ok(witness.terminal()),
            Stage2Witness::Compact { .. } => Err(AkitaError::InvalidInput(
                "projected L2 Stage 2 read before its last round".into(),
            )),
        }
    }

    /// `ω₀ + w·(L + Σ_j corrections_j + ω₂·w)` at the bound point, the value
    /// the last round's message must take there.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidInput`] before the last round.
    pub(crate) fn expected_final_claim(&self) -> Result<E, AkitaError> {
        let w = self.final_w_eval()?;
        let corrections = self
            .boundaries
            .iter()
            .map(ProjectionBoundary::final_correction)
            .sum::<Result<E, _>>()?;
        let public = self.public.as_ref().map_or_else(E::zero, Table::terminal);
        Ok(public + w * (self.linear.terminal() + corrections + self.quadratic_terminal * w))
    }

    /// The boundary corrections' share of the current round's message at
    /// `0, 1, 2, 3`.
    fn correction_evaluations(&self) -> [E; 4] {
        let mut sums = [E::zero(); 4];
        for pair in self.boundaries.iter().flat_map(ProjectionBoundary::pairs) {
            let [w0, w1] = match &self.witness {
                Stage2Witness::Compact {
                    coeffs,
                    first: None,
                } => coeffs
                    .dispatch(CellPair(pair.pair))
                    .map(|cell| E::from_i64(i64::from(cell))),
                Stage2Witness::Compact {
                    coeffs,
                    first: Some(first),
                } => coeffs.dispatch(FirstBoundPair {
                    pair: pair.pair,
                    first: *first,
                }),
                Stage2Witness::Bound(witness) => [2 * pair.pair, 2 * pair.pair + 1]
                    .map(|cell| witness.values.get(cell).copied().unwrap_or_else(E::zero)),
            };
            for (sum, t) in sums.iter_mut().zip(0u64..) {
                let t = E::from_u64(t);
                *sum += pair.correction(t) * (w0 + t * (w1 - w0));
            }
        }
        sums
    }
}

/// `ẽq(τ_C, x)·ρ_C` at each cell `x` of the compression check's support, in
/// increasing order.
fn binary_weights<E: Field + Ring>(
    binary: &PreparedCompressionBinaryTerm<E>,
    domain_len: usize,
) -> Result<Vec<(usize, E)>, AkitaError> {
    let (indices, equality) = binary.support_equality(domain_len)?;
    Ok(indices
        .into_iter()
        .zip(equality)
        .map(|(index, value)| (index, binary.batching * value))
        .collect())
}

/// The sources of `L`, `ω₀` and `ω₂`; `L` and `ω₀` are written one window
/// at a time.
struct Stage2Fill<'a, E: Field + 'static> {
    shape: &'a ProjectedL2Shape,
    /// Factored relation weights, written into `ω₁`; `None` when `ω₁`
    /// starts as the reduced relation table.
    relation: Option<RelationWeightFactorization<E>>,
    /// The recomposed `ê` and `t̂` weights on their shifted cells, in lanes
    /// under `relation`'s common alpha factor or one per cell under the
    /// reduced relation table, on a level that shifts either.
    recomposed_et: Option<RecomposedSegments<E>>,
    opening: PreparedProverLinearTerms<E>,
    /// Sparse `ω₁` weights, by increasing cell.
    sparse_linear: Vec<(usize, E)>,
    /// The compression check's `ω₂` weights, by increasing cell, which `L`
    /// carries as well.
    binary: Vec<(usize, E)>,
    /// Sparse `ω₀` weights, by increasing cell.
    sparse_public: Vec<(usize, E)>,
    /// `L`'s weight on each square set: a shifted level's linear-sum
    /// batching `ρ_{L,k}` on plane `k`, zero elsewhere, since `ω₁`'s
    /// `−ρ_σ` cancels `ω₂`'s `ρ_σ`.
    square_linear: Vec<E>,
    /// `ρ_σ` in square-set order.
    square_quadratic: Vec<E>,
    /// Each part's transpose under `ρ_{Π,j}·λ_j`, with its cells.
    parts: Vec<(PreparedTranspose<E, Arc<Projection>>, PartCells)>,
    /// The response cells and `−T·μ_Z`, on a level that shifts its response.
    response_shift: Option<(Range<usize>, E)>,
    /// The opening cells and `−T_E·μ_E`, on a level that shifts `ê`.
    opening_shift: Option<(Range<usize>, E)>,
    /// The inner-image cells and `−T_T·μ_T`, on a level that shifts `t̂`.
    inner_image_shift: Option<(Range<usize>, E)>,
}

/// A level's sparse `ω₁`, compression-check and `ω₀` weights, each by
/// increasing cell.
struct Stage2Sparse<E> {
    linear: Vec<(usize, E)>,
    binary: Vec<(usize, E)>,
    public: Vec<(usize, E)>,
}

impl<'a, E: Field + Fold + 'static> Stage2Fill<'a, E> {
    fn new(
        shape: &'a ProjectedL2Shape,
        relation: Option<RelationWeightFactorization<E>>,
        recomposed_et: Option<RecomposedSegments<E>>,
        opening: PreparedProverLinearTerms<E>,
        sparse: Stage2Sparse<E>,
        projected: ProjectedL2NormCheckInputs<'_, E>,
    ) -> Result<Self, AkitaError> {
        let terms = projected.terms;
        if projected.projections.len() != terms.part_images().len()
            || terms.part_images().len() != shape.parts().len()
            || terms.square_sets().len() != shape.square_sets().len()
        {
            return Err(AkitaError::Internal(
                "projected L2 Stage 2 terms differ from the level's shape".into(),
            ));
        }
        let square_quadratic: Vec<E> = terms
            .square_sets()
            .iter()
            .map(|term| *term.batching())
            .collect();
        let mut square_linear = vec![E::zero(); square_quadratic.len()];
        // A shifted level's planes are one square set each (shift rules).
        for term in terms.linear_sums() {
            let set = shape
                .square_set_cells()
                .position(|cells| cells == *term.cells())
                .ok_or_else(|| {
                    AkitaError::Internal("a linear-sum plane is no square set".into())
                })?;
            square_linear[set] += *term.batching();
        }
        let scales = terms.shift_scales();
        let segment_shift = |segment: Option<&akita_params::FieldSegmentShift>,
                             scale: Option<E>| {
            match (segment, scale) {
                (Some(segment), Some(scale)) => Ok(Some((segment.span(), scale))),
                (None, None) => Ok(None),
                _ => Err(AkitaError::Internal(
                    "a segment shift differs from the level's shape".into(),
                )),
            }
        };
        let opening_shift = segment_shift(shape.opening_shift(), scales.opening)?;
        let inner_image_shift = segment_shift(shape.inner_image_shift(), scales.inner_image)?;
        let shifts_et = opening_shift.is_some() || inner_image_shift.is_some();
        let lanes_match = recomposed_et.as_ref().is_none_or(|segments| {
            segments.lane_len()
                == relation
                    .as_ref()
                    .map_or(1, |relation| relation.common_alpha_factor().len())
        });
        if shifts_et != recomposed_et.is_some() || !lanes_match {
            return Err(AkitaError::Internal(
                "recomposed relation lanes differ from the level's segment shifts".into(),
            ));
        }
        let response_shift = scales
            .response
            .map(|scale| {
                let span = shape
                    .square_set_cells()
                    .find_map(|cells| match cells {
                        SquareSetCells::Plane { span, .. } => Some(span),
                        SquareSetCells::Interval(_) => None,
                    })
                    .ok_or_else(|| {
                        AkitaError::Internal("a shifted response has no plane".into())
                    })?;
                Ok::<_, AkitaError>((span, scale))
            })
            .transpose()?;
        let parts = projected
            .projections
            .iter()
            .zip(terms.part_images())
            .enumerate()
            .map(|(part, (projection, term))| {
                let scaled: Vec<E> = term
                    .lambda()
                    .iter()
                    .map(|&challenge| challenge * *term.batching())
                    .collect();
                Ok((
                    PreparedTranspose::new(Arc::new(projection.clone()), &scaled)?,
                    PartCells::new(shape, part)?,
                ))
            })
            .collect::<Result<_, AkitaError>>()?;
        Ok(Self {
            shape,
            relation,
            recomposed_et,
            opening,
            sparse_linear: sparse.linear,
            binary: sparse.binary,
            sparse_public: sparse.public,
            square_linear,
            square_quadratic,
            parts,
            response_shift,
            opening_shift,
            inner_image_shift,
        })
    }

    /// `ω₂`: each square set's `ρ_σ` on its runs, and the compression
    /// check's weights.
    fn quadratic(&self) -> QuadraticRuns<E> {
        let domain = 0..1usize << self.shape.domain_vars();
        let runs: Vec<(Range<usize>, E)> = self
            .shape
            .square_set_cells()
            .zip(&self.square_quadratic)
            .filter(|(_, rho)| !rho.is_zero())
            .flat_map(|(cells, &rho)| {
                cells
                    .runs(domain.clone())
                    .map(move |run| (run, rho))
                    .collect::<Vec<_>>()
            })
            .collect();
        QuadraticRuns::new(&runs, &self.binary)
    }

    /// The cells past which every term of `L` vanishes, for the reduced
    /// relation table when the level has one. Every term [`Self::window`]
    /// adds to `L` must reach no further than this extent.
    fn linear_extent(&self, reduced: Option<&[E]>) -> usize {
        let relation = match (&self.relation, reduced) {
            (Some(relation), _) => {
                let lanes = relation.relation_lane_weights();
                lanes
                    .iter()
                    .rposition(|lane| !lane.is_zero())
                    .map_or(0, |lane| (lane + 1) * relation.common_alpha_factor().len())
            }
            (None, Some(reduced)) => reduced
                .iter()
                .rposition(|weight| !weight.is_zero())
                .map_or(0, |cell| cell + 1),
            (None, None) => 0,
        };
        let sparse = [&self.sparse_linear, &self.binary]
            .into_iter()
            .filter_map(|weights| weights.last().map(|&(cell, _)| cell + 1));
        let sets = self
            .shape
            .square_set_cells()
            .zip(&self.square_linear)
            .filter(|(_, weight)| !weight.is_zero())
            .map(|(cells, _)| cells.runs(0..usize::MAX).last().map_or(0, |run| run.end));
        let parts = self
            .parts
            .iter()
            .filter_map(|(_, part)| part.runs().last().map(|run| run.end));
        sparse
            .chain(sets)
            .chain(parts)
            .fold(relation.max(self.opening.cell_extent()), usize::max)
    }

    /// The cells past which `ω₀` vanishes, on a level that has `ω₀`.
    fn public_extent(&self) -> Option<usize> {
        let spans = [
            &self.response_shift,
            &self.opening_shift,
            &self.inner_image_shift,
        ]
        .into_iter()
        .flatten()
        .map(|(span, _)| span.end);
        let sparse = self.sparse_public.last().map(|&(cell, _)| cell + 1);
        spans.chain(sparse).max()
    }

    /// Write `L` on the cells `start..start + linear.len()` into `linear`,
    /// which holds the reduced relation table or zero there, and with
    /// `public` write `ω₀` on the same cells into that zeroed window. `ω₀`
    /// reads the relation and opening weights on the response cells
    /// before the other terms of `L` are added: the compression weights read
    /// other cells, and the norm-check terms read the digits.
    fn window(
        &self,
        start: usize,
        linear: &mut [E],
        public: Option<&mut [E]>,
        evaluators: &mut [TransposeEvaluator<E, &Projection>],
    ) -> Result<(), AkitaError> {
        let end = start + linear.len();
        let within = |span: &Range<usize>| span.start.max(start)..span.end.min(end);
        if let Some(relation) = &self.relation {
            let alpha = relation.common_alpha_factor();
            let lanes = relation.relation_lane_weights();
            for (lane, run) in lane_runs(start..end, alpha.len()) {
                let slots = &mut linear[run.start - start..run.end - start];
                let first = run.start % alpha.len();
                scale(lanes[lane], &alpha[first..first + slots.len()], slots);
            }
        }
        // The opening reads `ê` recomposed, and under coefficient packing its
        // consistency term reads `ẑ`.
        let opening = (public.is_some()
            && (self.response_shift.is_some() || self.opening_shift.is_some()))
        .then(|| {
            let mut weights = vec![E::zero(); linear.len()];
            self.opening.add_window(start, &mut weights);
            weights
        });
        if let Some(public) = public {
            if let (Some((span, factor)), Some(weights)) = (&self.response_shift, &opening) {
                // `within` is reversed, so empty, for a window past the span.
                let cells = within(span);
                if !cells.is_empty() {
                    let cells = cells.start - start..cells.end - start;
                    let public = &mut public[cells.clone()];
                    scale(*factor, &linear[cells.clone()], public);
                    scale_add(*factor, &weights[cells], public);
                }
            }
            let recomposed = |public: &mut [E], (span, scale): &(Range<usize>, E)| {
                let Some(segments) = &self.recomposed_et else {
                    return Ok(());
                };
                for (_, run) in lane_runs(within(span), segments.lane_len()) {
                    let lane = segments.lane(run.start).ok_or_else(|| {
                        AkitaError::Internal("a shifted cell has no recomposed weight".into())
                    })?;
                    let (weight, slots) = (
                        *scale * lane,
                        &mut public[run.start - start..run.end - start],
                    );
                    match &self.relation {
                        Some(relation) => {
                            let alpha = relation.common_alpha_factor();
                            for (slot, &alpha) in
                                slots.iter_mut().zip(&alpha[run.start % alpha.len()..])
                            {
                                *slot += weight * alpha;
                            }
                        }
                        None => {
                            for slot in slots {
                                *slot += weight;
                            }
                        }
                    }
                }
                Ok::<_, AkitaError>(())
            };
            if let Some(shift) = &self.inner_image_shift {
                recomposed(public, shift)?;
            }
            if let (Some(shift @ (span, scale)), Some(weights)) = (&self.opening_shift, &opening) {
                recomposed(public, shift)?;
                for cell in within(span) {
                    public[cell - start] += *scale * weights[cell - start];
                }
            }
            add_sparse(&self.sparse_public, start, public);
        }
        match opening {
            Some(weights) => {
                for (slot, weight) in linear.iter_mut().zip(weights) {
                    *slot += weight;
                }
            }
            None => self.opening.add_window(start, linear),
        }
        add_sparse(&self.sparse_linear, start, linear);
        add_sparse(&self.binary, start, linear);
        add_square_set_weights(self.shape, &self.square_linear, start, linear)?;
        for ((_, part), evaluator) in self.parts.iter().zip(evaluators) {
            add_projection_window(evaluator, part, start, linear)?;
        }
        Ok(())
    }
}

/// The nonempty runs of `cells` inside one lane of `lane_len` cells, each
/// with its lane; none when `cells` is empty or reversed.
fn lane_runs(cells: Range<usize>, lane_len: usize) -> impl Iterator<Item = (usize, Range<usize>)> {
    let lane_len = lane_len.max(1);
    let lanes = cells.start / lane_len..cells.end.div_ceil(lane_len);
    lanes
        .map(move |lane| {
            let run = (lane * lane_len).max(cells.start)..((lane + 1) * lane_len).min(cells.end);
            (lane, run)
        })
        .filter(|(_, run)| !run.is_empty())
}

/// Add the sparse weights on the cells `start..start + out.len()` to `out`.
fn add_sparse<E: Field>(weights: &[(usize, E)], start: usize, out: &mut [E]) {
    let from = weights.partition_point(|&(cell, _)| cell < start);
    for &(cell, weight) in &weights[from..] {
        let Some(slot) = out.get_mut(cell - start) else {
            break;
        };
        *slot += weight;
    }
}

/// One fill Rayon job's cell and witness buffers and transpose evaluators.
type FillScratch<'p, C, E> = (Vec<C>, Vec<i32>, Vec<TransposeEvaluator<E, &'p Projection>>);

/// The round-0 fill: writes every window of `L` and `ω₀` and sums the
/// window's pairs against the witness store while it is in cache.
struct RoundZeroFill<'f, 'a, E: Field + 'static> {
    fill: &'f Stage2Fill<'a, E>,
    linear: &'f mut [E],
    public: Option<&'f mut [E]>,
    quadratic: &'f QuadraticPairs<E>,
}

impl<E: Field + Unreduced + Fold + 'static> CoeffKernel for RoundZeroFill<'_, '_, E> {
    type Output = Result<DenseSums<E>, AkitaError>;

    fn run<S: CoeffView>(self, view: S) -> Self::Output {
        let fill = self.fill;
        let quadratic = self.quadratic;
        // One cell buffer, one `i32` witness buffer and one transpose
        // evaluator per part for each Rayon job, reused across the job's
        // windows: they are consecutive, so its evaluators contract each
        // top-layer block once.
        let scratch = || {
            (
                vec![S::Coeff::default(); FILL_WINDOW],
                vec![0i32; FILL_WINDOW],
                fill.parts
                    .iter()
                    .map(|(prepared, _)| prepared.evaluator())
                    .collect::<Vec<_>>(),
            )
        };
        let window_sums =
            |(cells, witness, evaluators): &mut FillScratch<'_, S::Coeff, E>,
             (window, (linear, mut public)): (usize, (&mut [E], Option<&mut [E]>))| {
                let start = window * FILL_WINDOW;
                fill.window(start, linear, public.as_deref_mut(), evaluators)?;
                // A window past the witness reads no cell: the store refuses a
                // read that starts past its end.
                let live = view.len().saturating_sub(start).min(linear.len());
                if live > 0 {
                    view.read_range(start, &mut cells[..live])?;
                }
                let witness = &mut witness[..linear.len()];
                for (value, &cell) in witness.iter_mut().zip(&cells[..live]) {
                    *value = cell.into();
                }
                witness[live..].fill(0);
                let pairs = start / 2..(start + linear.len()) / 2;
                let mut sums = compact_pair_sums(witness, linear, pairs, quadratic);
                if let Some(public) = public {
                    sums.constant += public.iter().step_by(2).copied().sum::<E>();
                }
                Ok(sums)
            };
        let windows_count = self.linear.len().div_ceil(FILL_WINDOW);
        let public_windows: Vec<Option<&mut [E]>> = match self.public {
            Some(public) => public
                .chunks_mut(FILL_WINDOW)
                .map(Some)
                .chain(std::iter::repeat_with(|| None))
                .take(windows_count)
                .collect(),
            None => (0..windows_count).map(|_| None).collect(),
        };
        let windows = cfg_chunks_mut!(self.linear, FILL_WINDOW)
            .zip(cfg_into_iter!(public_windows))
            .enumerate();
        #[cfg(feature = "parallel")]
        let partials = windows
            .map_init(scratch, window_sums)
            .collect::<Result<Vec<_>, AkitaError>>()?;
        #[cfg(not(feature = "parallel"))]
        let partials = {
            let mut buffers = scratch();
            windows
                .map(|window| window_sums(&mut buffers, window))
                .collect::<Result<Vec<_>, AkitaError>>()?
        };
        Ok(partials
            .into_iter()
            .fold(DenseSums::zero(), |left, right| left + right))
    }
}

/// The first or second bind, from the witness store.
struct CompactBind<'k, E> {
    linear: &'k mut [E],
    public: Option<&'k [E]>,
    first: E,
    /// The challenge of the second bind, after the first at `first`.
    second: Option<E>,
    outputs: BindOutputs<'k, E>,
    next: Option<&'k QuadraticPairs<E>>,
}

impl<E: Field + Ring + Unreduced + Fold + 'static> CoeffKernel for CompactBind<'_, E> {
    type Output = Result<DenseSums<E>, AkitaError>;

    fn run<S: CoeffView>(self, view: S) -> Self::Output {
        let (fold, challenge) = match self.second {
            Some(second) => (CompactFold::second(view, self.first, second), second),
            None => (CompactFold::new(view, self.first), self.first),
        };
        bind_and_sum(
            &fold,
            self.linear,
            self.public,
            challenge,
            self.outputs,
            self.next,
        )
    }
}

/// The first-bound cells of pair `pair`: each the first fold of two stored
/// cells at `first`, zero past the store.
struct FirstBoundPair<E> {
    pair: usize,
    first: E,
}

impl<E: Field + Ring + Unreduced> CoeffKernel for FirstBoundPair<E> {
    type Output = [E; 2];

    fn run<S: CoeffView>(self, view: S) -> [E; 2] {
        let stored = |index: usize| view.get(index).map_or(0, Into::into);
        [2 * self.pair, 2 * self.pair + 1]
            .map(|cell| fold_small_pair(stored(2 * cell), stored(2 * cell + 1), self.first))
    }
}

/// The two cells of pair `pair`, zero past the store.
struct CellPair(usize);

impl CoeffKernel for CellPair {
    type Output = [i32; 2];

    fn run<S: CoeffView>(self, view: S) -> [i32; 2] {
        [2 * self.0, 2 * self.0 + 1].map(|index| view.get(index).map_or(0, Into::into))
    }
}

#[cfg(test)]
#[path = "projected_relation/tests.rs"]
mod tests;
