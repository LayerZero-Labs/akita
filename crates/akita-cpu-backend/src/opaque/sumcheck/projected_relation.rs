//! Stage 2 of a projected-L2 level (#538).
//!
//! The sumcheck proves `Σ_x ω₀(x) + ω₁(x)·w(x) + ω₂(x)·w(x)(w(x)+1)` over
//! dense tables, with the boundary corrections below:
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
//! The merged projection weights differ from the product `χ̃_{P_j}·ṽ_j` the
//! verifier evaluates only on pairs that straddle a boundary of `P_j`;
//! [`ProjectionBoundary`] supplies the difference each round and at the end.
//! Round 0 fills each window of both tables and sums the window while it is
//! in cache. The first bind needs `r₀`, which the round-0 message fixes, so
//! it cannot share that pass.

use super::relation_range_image::{
    PreparedCompressionBinaryTerm, PreparedProverLinearTerms, ProductSum,
};
use crate::opaque::relation_weights::{RecomposedSegments, RelationWeightFactorization};
use crate::opaque::{CompiledStage2Weights, RelationWeightDescription};
use crate::projected_l2::{
    add_projection_weights, add_square_set_weights, PartCells, ProjectionBoundary,
};
use crate::sources::witness_coeffs::{CoeffKernel, CoeffView, WitnessCoeffs};
use akita_algebra::poly::fold_evals_with_spare;
use akita_error::AkitaError;
use akita_params::{ProjectedL2Shape, SquareSetCells};
use akita_projection::transpose::PreparedTranspose;
use akita_projection::Projection;
use akita_prover::backend::ProjectedL2NormCheckInputs;
use jolt_field::solinas::parallel::*;
use jolt_field::{Field, Fold, Ring, Unreduced};
use jolt_poly::UnivariatePoly;
use std::ops::Range;
use std::sync::Arc;

/// Cells per window of the round-0 fill.
const FILL_WINDOW: usize = 1 << 13;

/// Pairs per task of a later round.
const ROUND_TASK_PAIRS: usize = 1 << 12;

/// A table bound one variable per round, reusing one spare allocation.
struct BoundTable<E> {
    values: Vec<E>,
    spare: Vec<E>,
}

impl<E: Field + Fold> BoundTable<E> {
    fn new(values: Vec<E>) -> Self {
        Self {
            values,
            spare: Vec::new(),
        }
    }

    fn bind(&mut self, challenge: E) {
        fold_evals_with_spare(&mut self.values, &mut self.spare, challenge);
    }

    fn terminal(&self) -> Result<E, AkitaError> {
        match self.values.as_slice() {
            [value] => Ok(*value),
            _ => Err(AkitaError::InvalidInput(
                "projected L2 Stage 2 read before its last round".into(),
            )),
        }
    }
}

/// The witness: its coefficient store until the first bind, then the bound
/// field table.
enum Stage2Witness<E> {
    Compact(WitnessCoeffs),
    Bound(BoundTable<E>),
}

/// The sumcheck prover of a projected-L2 level's Stage 2.
pub(crate) struct ProjectedRelationProver<E: Field + 'static> {
    input_claim: E,
    num_vars: usize,
    witness: Stage2Witness<E>,
    linear: BoundTable<E>,
    quadratic: BoundTable<E>,
    /// `ω₀`, on a level that shifts its response.
    public: Option<BoundTable<E>>,
    boundaries: Vec<ProjectionBoundary<E, Arc<Projection>>>,
    /// The dense part of round 0's message at `0, 2, 3`, summed by the fill.
    round_zero: Option<[E; 3]>,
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
        if domain_len < 2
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
            public: sparse_public,
            recomposed_et,
            binary,
        } = weights;
        if response_norm.is_some() {
            return Err(AkitaError::Internal(
                "a projected L2 level has no response-norm term".into(),
            ));
        }
        let (linear, relation) = match ordinary {
            RelationWeightDescription::ReducedEvaluations { evaluations, .. } => {
                if evaluations.len() != domain_len {
                    return Err(AkitaError::Internal(
                        "reduced relation weights differ from the Stage 2 domain".into(),
                    ));
                }
                (evaluations, None)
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
                (vec![E::zero(); domain_len], Some(factored))
            }
        };
        sparse_linear.sort_unstable_by_key(|&(index, _)| index);
        let binary = binary
            .map(|binary| binary_weights(&binary, domain_len))
            .transpose()?
            .unwrap_or_default();
        if [&sparse_linear, &sparse_public].iter().any(|weights| {
            weights
                .last()
                .is_some_and(|&(index, _)| index >= domain_len)
        }) {
            return Err(AkitaError::Internal(
                "sparse Stage 2 weights exceed the domain".into(),
            ));
        }
        let fill = Stage2Fill::new(
            shape,
            relation,
            recomposed_et,
            opening,
            Stage2Sparse {
                linear: sparse_linear,
                quadratic: binary,
                public: sparse_public,
            },
            projected,
        )?;
        let mut linear = linear;
        let mut quadratic = vec![E::zero(); domain_len];
        let mut public = (fill.response_shift.is_some()
            || fill.opening_shift.is_some()
            || fill.inner_image_shift.is_some()
            || !fill.sparse_public.is_empty())
        .then(|| vec![E::zero(); domain_len]);
        let round_zero = witness.dispatch(RoundZeroFill {
            fill: &fill,
            linear: &mut linear,
            quadratic: &mut quadratic,
            public: public.as_deref_mut(),
        })?;
        let boundaries = fill
            .parts
            .iter()
            .map(|(prepared, part)| ProjectionBoundary::new(prepared, part))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            input_claim,
            num_vars: shape.domain_vars(),
            witness: Stage2Witness::Compact(witness),
            linear: BoundTable::new(linear),
            quadratic: BoundTable::new(quadratic),
            public: public.map(BoundTable::new),
            boundaries,
            round_zero: Some(round_zero),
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
        let dense = match self.round_zero.take() {
            Some(sums) => sums,
            None => match &self.witness {
                Stage2Witness::Bound(witness) => round_sums(
                    &witness.values,
                    &self.linear.values,
                    &self.quadratic.values,
                    self.public.as_ref().map(|public| public.values.as_slice()),
                ),
                Stage2Witness::Compact(_) => {
                    return Err(AkitaError::Internal(
                        "projected L2 Stage 2 lost its round-0 sums".into(),
                    ))
                }
            },
        };
        let corrections = self.correction_sums();
        let evaluations: [E; 3] = std::array::from_fn(|t| dense[t] + corrections[t]);
        Ok(UnivariatePoly::from_evals_and_hint(
            previous_claim,
            &evaluations,
        ))
    }

    /// Bind the lowest unbound variable to `challenge`.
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
        self.round_zero = None;
        match &mut self.witness {
            Stage2Witness::Compact(coeffs) => {
                let mut values = coeffs.dispatch(FirstBind(challenge));
                values.resize(self.linear.values.len() / 2, E::zero());
                self.witness = Stage2Witness::Bound(BoundTable::new(values));
            }
            Stage2Witness::Bound(witness) => witness.bind(challenge),
        }
        self.linear.bind(challenge);
        self.quadratic.bind(challenge);
        if let Some(public) = &mut self.public {
            public.bind(challenge);
        }
        for boundary in &mut self.boundaries {
            boundary.bind(challenge)?;
        }
        self.bound += 1;
        Ok(())
    }

    /// The witness at the bound point.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidInput`] before the last round.
    pub(crate) fn final_w_eval(&self) -> Result<E, AkitaError> {
        match &self.witness {
            Stage2Witness::Bound(witness) => witness.terminal(),
            Stage2Witness::Compact(_) => Err(AkitaError::InvalidInput(
                "projected L2 Stage 2 read before its last round".into(),
            )),
        }
    }

    /// `ω₀ + w·(ω₁ + Σ_j corrections_j + ω₂·(w + 1))` at the bound point,
    /// the value the last round's message must take there.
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
        let public = self
            .public
            .as_ref()
            .map_or(Ok(E::zero()), BoundTable::terminal)?;
        Ok(public
            + w * (self.linear.terminal()?
                + corrections
                + self.quadratic.terminal()? * (w + E::one())))
    }

    /// The boundary corrections' share of the current round's message at
    /// `0, 2, 3`.
    fn correction_sums(&self) -> [E; 3] {
        let mut sums = [E::zero(); 3];
        for pair in self.boundaries.iter().flat_map(ProjectionBoundary::pairs) {
            let [w0, w1] = match &self.witness {
                Stage2Witness::Compact(coeffs) => coeffs
                    .dispatch(CellPair(pair.pair))
                    .map(|cell| E::from_i64(i64::from(cell))),
                Stage2Witness::Bound(witness) => [
                    witness.values[2 * pair.pair],
                    witness.values[2 * pair.pair + 1],
                ],
            };
            for (sum, t) in sums.iter_mut().zip([0u64, 2, 3]) {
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

/// The sources of both tables, written one window at a time.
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
    /// Sparse `ω₂` weights, by increasing cell.
    sparse_quadratic: Vec<(usize, E)>,
    /// Sparse `ω₀` weights, by increasing cell.
    sparse_public: Vec<(usize, E)>,
    /// `−ρ_σ` and `ρ_σ` in square-set order.
    square_linear: Vec<E>,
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

/// A level's sparse `ω₁`, `ω₂` and `ω₀` weights, each by increasing cell.
struct Stage2Sparse<E> {
    linear: Vec<(usize, E)>,
    quadratic: Vec<(usize, E)>,
    public: Vec<(usize, E)>,
}

impl<'a, E: Field + 'static> Stage2Fill<'a, E> {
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
        let mut square_linear: Vec<E> = square_quadratic.iter().map(|&rho| -rho).collect();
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
            sparse_quadratic: sparse.quadratic,
            sparse_public: sparse.public,
            square_linear,
            square_quadratic,
            parts,
            response_shift,
            opening_shift,
            inner_image_shift,
        })
    }

    /// Write the tables' values on the cells `start..start + linear.len()`
    /// into windows that hold the reduced relation table (`ω₁`) or zero.
    /// `ω₀` reads the relation and opening weights on the response cells
    /// before the other `ω₁` terms are added: the compression weights read
    /// other cells, and the norm-check terms read the digits.
    fn window(
        &self,
        start: usize,
        linear: &mut [E],
        quadratic: &mut [E],
        public: Option<&mut [E]>,
    ) -> Result<(), AkitaError> {
        let end = start + linear.len();
        let within = |span: &Range<usize>| span.start.max(start)..span.end.min(end);
        if let Some(relation) = &self.relation {
            let alpha = relation.common_alpha_factor();
            let lanes = relation.relation_lane_weights();
            for (cell, slot) in (start..).zip(linear.iter_mut()) {
                *slot = lanes[cell / alpha.len()] * alpha[cell % alpha.len()];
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
            if let (Some((span, scale)), Some(weights)) = (&self.response_shift, &opening) {
                for cell in within(span) {
                    public[cell - start] = *scale * (linear[cell - start] + weights[cell - start]);
                }
            }
            let recomposed = |public: &mut [E], (span, scale): &(Range<usize>, E)| {
                let Some(segments) = &self.recomposed_et else {
                    return Ok(());
                };
                for cell in within(span) {
                    let lane = segments.lane(cell).ok_or_else(|| {
                        AkitaError::Internal("a shifted cell has no recomposed weight".into())
                    })?;
                    let weight = match &self.relation {
                        Some(relation) => {
                            let alpha = relation.common_alpha_factor();
                            lane * alpha[cell % alpha.len()]
                        }
                        None => lane,
                    };
                    public[cell - start] += *scale * weight;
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
        add_square_set_weights(self.shape, &self.square_linear, start, linear)?;
        for (prepared, part) in &self.parts {
            add_projection_weights(prepared, part, start, linear)?;
        }
        add_square_set_weights(self.shape, &self.square_quadratic, start, quadratic)?;
        add_sparse(&self.sparse_quadratic, start, quadratic);
        Ok(())
    }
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

/// `Σ_pairs ω₀(t) + w(t)·(ω₁(t) + ω₂(t)·(w(t) + 1))` at `t = 0, 2, 3`, each
/// table linear in `t` on a pair.
fn pair_sums<E: Field + Unreduced>(
    witness: &[E],
    linear: &[E],
    quadratic: &[E],
    public: Option<&[E]>,
) -> [E; 3] {
    let mut sums = [ProductSum::<E>::zero(); 3];
    let one = E::one();
    for ((w, l), q) in witness
        .chunks_exact(2)
        .zip(linear.chunks_exact(2))
        .zip(quadratic.chunks_exact(2))
    {
        let (dw, dl, dq) = (w[1] - w[0], l[1] - l[0], q[1] - q[0]);
        let (w2, l2, q2) = (w[1] + dw, l[1] + dl, q[1] + dq);
        let (w3, l3, q3) = (w2 + dw, l2 + dl, q2 + dq);
        sums[0].add(w[0], l[0] + q[0] * (w[0] + one));
        sums[1].add(w2, l2 + q2 * (w2 + one));
        sums[2].add(w3, l3 + q3 * (w3 + one));
    }
    let mut sums = sums.map(ProductSum::finish);
    if let Some(public) = public {
        for p in public.chunks_exact(2) {
            let dp = p[1] - p[0];
            let p2 = p[1] + dp;
            sums[0] += p[0];
            sums[1] += p2;
            sums[2] += p2 + dp;
        }
    }
    sums
}

/// [`pair_sums`] over whole bound tables, in parallel tasks.
fn round_sums<E: Field + Unreduced>(
    witness: &[E],
    linear: &[E],
    quadratic: &[E],
    public: Option<&[E]>,
) -> [E; 3] {
    let task = 2 * ROUND_TASK_PAIRS;
    cfg_chunks!(witness, task)
        .zip(cfg_chunks!(linear, task))
        .zip(cfg_chunks!(quadratic, task))
        .enumerate()
        .map(|(index, ((w, l), q))| {
            let public = public.map(|public| &public[index * task..index * task + w.len()]);
            pair_sums(w, l, q, public)
        })
        .collect::<Vec<_>>()
        .into_iter()
        .fold([E::zero(); 3], |left, right| {
            std::array::from_fn(|t| left[t] + right[t])
        })
}

/// The round-0 fill: writes every window of both tables and sums the
/// window's pairs against the witness store while it is in cache.
struct RoundZeroFill<'f, 'a, E: Field + 'static> {
    fill: &'f Stage2Fill<'a, E>,
    linear: &'f mut [E],
    quadratic: &'f mut [E],
    public: Option<&'f mut [E]>,
}

/// One fill window of the tables `ω₁`, `ω₂` and, on a shifted level, `ω₀`.
struct WindowTables<'w, E> {
    linear: &'w mut [E],
    quadratic: &'w mut [E],
    public: Option<&'w mut [E]>,
}

impl<E: Field + Unreduced + 'static> CoeffKernel for RoundZeroFill<'_, '_, E> {
    type Output = Result<[E; 3], AkitaError>;

    fn run<S: CoeffView>(self, view: S) -> Self::Output {
        let fill = self.fill;
        // One cell and witness buffer per worker, reused across its windows.
        let scratch = || {
            (
                vec![S::Coeff::default(); FILL_WINDOW],
                vec![E::zero(); FILL_WINDOW],
            )
        };
        let window_sums =
            |(cells, witness): &mut (Vec<S::Coeff>, Vec<E>),
             (window, tables): (usize, WindowTables<'_, E>)| {
                let WindowTables {
                    linear,
                    quadratic,
                    mut public,
                } = tables;
                let start = window * FILL_WINDOW;
                fill.window(start, linear, quadratic, public.as_deref_mut())?;
                // A window past the witness reads no cell: the store refuses
                // a read that starts past its end.
                let live = view.len().saturating_sub(start).min(linear.len());
                if live > 0 {
                    view.read_range(start, &mut cells[..live])?;
                }
                let witness = &mut witness[..linear.len()];
                for (value, &cell) in witness.iter_mut().zip(&cells[..live]) {
                    let cell: i32 = cell.into();
                    *value = E::from_i64(i64::from(cell));
                }
                witness[live..].fill(E::zero());
                Ok(pair_sums(witness, linear, quadratic, public.as_deref()))
            };
        let windows_count = self.linear.len().div_ceil(FILL_WINDOW);
        let public_windows: Vec<Option<&mut [E]>> = match self.public {
            Some(public) => public.chunks_mut(FILL_WINDOW).map(Some).collect(),
            None => (0..windows_count).map(|_| None).collect(),
        };
        let windows = cfg_chunks_mut!(self.linear, FILL_WINDOW)
            .zip(cfg_chunks_mut!(self.quadratic, FILL_WINDOW))
            .zip(cfg_into_iter!(public_windows))
            .map(|((linear, quadratic), public)| WindowTables {
                linear,
                quadratic,
                public,
            })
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
        Ok(partials.into_iter().fold([E::zero(); 3], |left, right| {
            std::array::from_fn(|t| left[t] + right[t])
        }))
    }
}

/// The store's first bind at `r`.
struct FirstBind<E>(E);

impl<E: Field + Unreduced> CoeffKernel for FirstBind<E> {
    type Output = Vec<E>;

    fn run<S: CoeffView>(self, view: S) -> Vec<E> {
        view.first_bind(self.0)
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
