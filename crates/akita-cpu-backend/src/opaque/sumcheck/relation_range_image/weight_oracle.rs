//! Typed relation-weight states at the ring-switch and Stage-2 boundaries.

use crate::opaque::relation_weights::RelationWeightFactorization;
use akita_algebra::poly::{fold_evals_with_spare, release_fold_spare};
use akita_error::AkitaError;
use jolt_field::Field;

/// Complete padded relation weights for a quotient-free Stage-2 instance.
pub(crate) struct DenseRelationWeights<E: Field> {
    evaluations: Vec<E>,
    /// Empty allocation that the next pooled fold of `evaluations` writes
    /// into.
    spare: Vec<E>,
    live_len: usize,
}

impl<E: Field> DenseRelationWeights<E> {
    pub(crate) fn new(evaluations: Vec<E>, live_len: usize) -> Result<Self, AkitaError> {
        if evaluations.is_empty()
            || !evaluations.len().is_power_of_two()
            || live_len == 0
            || live_len > evaluations.len()
        {
            return Err(AkitaError::Internal(format!(
                "dense relation table shape or live length: expected {}, actual {live_len}",
                evaluations.len(),
            )));
        }
        Ok(Self {
            evaluations,
            spare: Vec::new(),
            live_len,
        })
    }

    pub(crate) fn evaluations(&self) -> &[E] {
        &self.evaluations
    }

    pub(crate) fn take_evaluations(&mut self) -> Vec<E> {
        release_fold_spare(&mut self.evaluations, &mut self.spare);
        std::mem::take(&mut self.evaluations)
    }

    pub(crate) const fn live_len(&self) -> usize {
        self.live_len
    }

    pub(crate) fn bind(&mut self, challenge: E)
    where
        E: jolt_field::Fold,
    {
        fold_evals_with_spare(&mut self.evaluations, &mut self.spare, challenge);
        self.live_len = self.live_len.div_ceil(2);
    }

    pub(crate) fn terminal_weight(&self) -> Result<E, AkitaError> {
        if self.live_len == 1 {
            if let [weight] = self.evaluations.as_slice() {
                return Ok(*weight);
            }
        }
        Err(AkitaError::Internal(
            "terminal dense relation weights are not fully folded".into(),
        ))
    }
}

/// Complete relation weights kept in a caller's structured form.
///
/// Stage 2 reads the pair `(q(left), q(left + 1))` in each coefficient round
/// and binds the lowest live variable after it. At the lane transition the
/// oracle hands over its folded dense table. Every value must equal the
/// corresponding entry of the dense table folded by the same challenges.
pub(crate) trait StructuredRelationWeights<E: Field>: Send + Sync {
    /// Length of the current, partially bound table.
    fn len(&self) -> usize;
    /// Weights at the even address `left` and its neighbour.
    fn pair(&self, left: usize) -> (E, E);
    /// Bind the lowest live variable to `challenge`.
    fn bind(&mut self, challenge: E);
    /// Take the current table in dense form, leaving the oracle empty.
    fn take_dense(&mut self) -> Vec<E>;
}

/// Canonical primary relation-weight state owned and folded by Stage 2.
pub(crate) enum RelationWeightOracle<E: Field> {
    QuotientFactored(RelationWeightFactorization<E>),
    ReducedDense(DenseRelationWeights<E>),
    #[cfg_attr(not(any(test, feature = "binary")), allow(dead_code))]
    Structured(Box<dyn StructuredRelationWeights<E>>),
}

#[cfg(test)]
mod tests {
    use super::DenseRelationWeights;
    use jolt_field::{Prime64Offset59 as F, Ring};

    /// A table large enough to fold on the pool is bound round after round
    /// between its two retained allocations and equals a table folded into
    /// a new vector every round, down to the terminal weight.
    #[test]
    fn dense_weights_bound_between_two_tables_match_a_new_table_each_round() {
        let len = 1usize << 15;
        let mut reference = (0..len)
            .map(|index| F::from_u64(index as u64 * 31 + 5))
            .collect::<Vec<_>>();
        let mut weights = DenseRelationWeights::new(reference.clone(), len).unwrap();
        let mut round = 0u64;
        while reference.len() > 1 {
            let challenge = F::from_u64(77 + round);
            reference = reference
                .chunks_exact(2)
                .map(|pair| pair[0] + challenge * (pair[1] - pair[0]))
                .collect();

            weights.bind(challenge);

            assert_eq!(weights.evaluations(), reference.as_slice(), "round {round}");
            assert_eq!(weights.live_len(), reference.len(), "round {round}");
            round += 1;
        }
        assert_eq!(weights.terminal_weight().unwrap(), reference[0]);
        assert_eq!(weights.take_evaluations(), reference);
    }
}
