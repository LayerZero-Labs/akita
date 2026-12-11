//! Shared sumcheck proof shapes over [`jolt_sumcheck::single::SumcheckShape`].

use akita_error::{checked, AkitaError};
use jolt_field::{CanonicalEncoding, ExtField, Field, Prime128Offset275};

/// Maximum number of rounds accepted in one Akita sumcheck invocation.
///
/// A multilinear sumcheck over `n` variables has domain size `2^n`, so this cap
/// is far above any realizable protocol instance while bounding challenge-vector
/// storage across all field sizes before replay touches a channel.
pub const MAX_SUMCHECK_ROUNDS: usize = 1 << 20;

/// Maximum univariate degree bound accepted in one Akita sumcheck invocation.
///
/// Akita sumchecks have low constant degree (at most around 16), so this cap is
/// far above any realizable protocol instance while bounding per-round wire
/// storage and encoded record sizes across all field sizes before replay
/// touches a channel.
pub const MAX_SUMCHECK_DEGREE: usize = 1 << 16;

/// Pre-reserved challenge and reusable round-wire buffers for one sumcheck
/// invocation.
#[derive(Debug)]
pub struct SumcheckBuffers<E> {
    /// Challenge storage reserved for `num_rounds` elements.
    pub challenges: Vec<E>,
    /// Reusable round wire buffer reserved for `degree_bound` elements when
    /// there is at least one round.
    pub round_wire: Vec<E>,
}

/// Checked public fixed grammar of one sumcheck invocation.
///
/// Wraps [`jolt_sumcheck::single::SumcheckShape`] so every caller-supplied
/// shape satisfies Akita's `u32` round-index and bounded-allocation invariants
/// before entering verifier or prover replay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SumcheckShape(jolt_sumcheck::single::SumcheckShape);

impl SumcheckShape {
    /// Construct a checked [`SumcheckShape`] compatible with Akita's `u32`
    /// transcript round indices and bounded challenge and round-wire storage.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when `degree_bound == 0`,
    /// `degree_bound` exceeds [`MAX_SUMCHECK_DEGREE`], `num_rounds` exceeds
    /// `u32` or [`MAX_SUMCHECK_ROUNDS`], or the shape dimensions overflow.
    pub fn new(num_rounds: usize, degree_bound: usize) -> Result<Self, AkitaError> {
        if degree_bound == 0
            || degree_bound > MAX_SUMCHECK_DEGREE
            || u32::try_from(num_rounds).is_err()
            || num_rounds > MAX_SUMCHECK_ROUNDS
            || checked::product([num_rounds, degree_bound]).is_none()
            || degree_bound.checked_add(1).is_none()
        {
            return Err(AkitaError::InvalidSetup(
                "invalid native sumcheck shape".into(),
            ));
        }
        let inner = jolt_sumcheck::single::SumcheckShape::new::<Prime128Offset275>(
            num_rounds,
            degree_bound,
        )
        .map_err(|_| AkitaError::InvalidSetup("invalid native sumcheck shape".into()))?;
        Ok(Self(inner))
    }

    /// Number of proof rounds.
    #[must_use]
    pub fn num_rounds(self) -> usize {
        self.0.num_rounds()
    }

    /// Fixed extension coefficients emitted in each round body.
    #[must_use]
    pub fn degree_bound(self) -> usize {
        self.0.degree_bound()
    }

    /// Underlying Jolt sumcheck shape.
    #[must_use]
    pub const fn as_jolt(self) -> jolt_sumcheck::single::SumcheckShape {
        self.0
    }

    /// Verify that an instance's declared round count and degree bound match
    /// this public shape.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when either dimension disagrees.
    pub fn validate_instance(
        self,
        num_rounds: usize,
        degree_bound: usize,
    ) -> Result<(), AkitaError> {
        if self.num_rounds() != num_rounds || self.degree_bound() != degree_bound {
            return Err(AkitaError::InvalidSetup(
                "native sumcheck instance disagrees with its public shape".into(),
            ));
        }
        Ok(())
    }

    /// Verify that an equality-factored sumcheck has a non-empty equality point
    /// matching this shape's round count.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when `equality_point_len` disagrees
    /// with `self.num_rounds()`, or [`AkitaError::InvalidSize`] when both are
    /// zero.
    pub fn validate_eq_factored_len(self, equality_point_len: usize) -> Result<(), AkitaError> {
        if equality_point_len != self.num_rounds() {
            return Err(AkitaError::InvalidSetup(
                "equality-factored sumcheck equality point length disagrees with its public shape"
                    .into(),
            ));
        }
        if self.num_rounds() == 0 {
            return Err(AkitaError::InvalidSize {
                expected: 1,
                actual: 0,
            });
        }
        Ok(())
    }

    /// Validate field-specific encoded wire sizes and fallibly reserve exact
    /// capacity for the challenge vector (`num_rounds`) and, when there is at
    /// least one round, a reusable round wire buffer (`degree_bound`).
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when encoded atom/byte counts
    /// overflow or when either exact buffer reservation fails.
    pub fn try_alloc_buffers<F, E>(self) -> Result<SumcheckBuffers<E>, AkitaError>
    where
        F: Field + CanonicalEncoding,
        E: ExtField<F>,
    {
        let num_rounds = self.num_rounds();
        let degree_bound = self.degree_bound();
        let round_atoms = checked::product([degree_bound, E::DEGREE])
            .filter(|&count| u64::try_from(count).is_ok())
            .ok_or_else(|| {
                AkitaError::InvalidSetup("sumcheck round atom count overflows".into())
            })?;
        let round_bytes = checked::product([round_atoms, F::NUM_BYTES])
            .filter(|&bytes| u64::try_from(bytes).is_ok())
            .ok_or_else(|| {
                AkitaError::InvalidSetup("sumcheck round encoded byte size overflows".into())
            })?;
        if checked::product([num_rounds, round_bytes])
            .and_then(|bytes| u64::try_from(bytes).ok())
            .is_none()
        {
            return Err(AkitaError::InvalidSetup(
                "sumcheck total encoded byte size overflows".into(),
            ));
        }
        let challenges = try_alloc_sumcheck_vec::<E>(num_rounds)?;
        let round_wire = if num_rounds == 0 {
            Vec::new()
        } else {
            try_alloc_sumcheck_vec::<E>(degree_bound)?
        };
        Ok(SumcheckBuffers {
            challenges,
            round_wire,
        })
    }
}

/// Fallibly check element byte capacity and reserve exact storage for `len`
/// sumcheck field elements.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidSetup`] when `len * size_of::<E>()` exceeds
/// `isize::MAX` or the reservation fails.
pub fn try_alloc_sumcheck_vec<E>(len: usize) -> Result<Vec<E>, AkitaError> {
    let fits_isize = checked::product([len, core::mem::size_of::<E>()])
        .is_some_and(|bytes| isize::try_from(bytes).is_ok());
    if !fits_isize {
        return Err(AkitaError::InvalidSetup(
            "sumcheck buffer byte capacity overflow".into(),
        ));
    }
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| AkitaError::InvalidSetup("sumcheck buffer allocation failed".into()))?;
    Ok(values)
}

/// Shape context for deserializing a standard sumcheck proof.
///
/// Each entry is the number of serialized coefficients in the corresponding
/// compressed round polynomial.
pub type SumcheckProofShape = Vec<usize>;

/// Shape context for deserializing an eq-factored sumcheck proof:
/// `(num_rounds, q_degree)`.
pub type EqFactoredSumcheckProofShape = (usize, usize);

/// Construct a sumcheck shape for proofs whose rounds all use the same compact
/// coefficient count.
pub fn uniform_sumcheck_shape(num_rounds: usize, degree: usize) -> SumcheckProofShape {
    vec![degree; num_rounds]
}

#[cfg(test)]
mod tests {
    use super::{Prime128Offset275 as F, SumcheckShape, MAX_SUMCHECK_DEGREE};

    #[test]
    fn zero_round_sumcheck_has_no_round_wire_capacity() {
        for degree in [3, MAX_SUMCHECK_DEGREE] {
            let buffers = SumcheckShape::new(0, degree)
                .unwrap()
                .try_alloc_buffers::<F, F>()
                .unwrap();
            assert_eq!(buffers.round_wire.capacity(), 0);
        }
    }
}
