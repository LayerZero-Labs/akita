//! A common public interface to the relation weights of every root kind.

use super::{PreparedRelationGroups, RelationMatrixEvaluator};
use akita_error::AkitaError;
use akita_types::{AkitaExpandedSetup, FpExtEncoding, SegmentShiftScales};
use jolt_field::{CanonicalEncoding, ExtField, Field, MulBaseUnreduced};

/// Extension seam: relation weights at a Stage 2 point, including groups
/// with different native polynomial identities.
/// <https://github.com/LayerZero-Labs/akita/issues/285>
///
/// No verifier Stage 2 dispatches through this trait. The ordinary Stage 2
/// reads [`RelationMatrixEvaluator`] directly, so that it can leave a level's
/// setup scan to the one pass after the last level, and a binary root
/// checks its [`akita_types::native_root_relation::NativeRootWeights`] in its
/// own Stage 2. The trait gives those weights, and their mixed combination,
/// one interface for code that checks an oracle against the verifier's.
///
/// Implementations derive weights from the fixed statement and public
/// challenges. `setup_claim`, when present, is authenticated by Stage 3.
/// Witness values must never determine these weights.
pub trait Stage2RelationWeights<F: Field, E: Field>: Sync {
    fn evaluate(
        &self,
        point: &[E],
        setup: &AkitaExpandedSetup<F>,
        alpha: E,
        setup_claim: Option<E>,
    ) -> Result<E, AkitaError>;

    fn is_reduced_evaluation(&self) -> bool;

    /// [`Self::evaluate`] without a setup claim, with the public weight
    /// `Σ_g s_g·ω_g^rec(point)` of the segments `g` a projected-L2 level
    /// shifts, `s_g` from `scales`
    /// ([`RelationMatrixEvaluator::eval_flat_at_point_with_shifts`]).
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::UnsupportedSchedule`] for weights that do not
    /// separate the segments' shares, as the default does.
    fn evaluate_with_shifts(
        &self,
        _point: &[E],
        _setup: &AkitaExpandedSetup<F>,
        _alpha: E,
        _scales: &SegmentShiftScales<E>,
    ) -> Result<(E, E), AkitaError> {
        Err(AkitaError::UnsupportedSchedule(
            "relation weights without the shifted segments' shares".into(),
        ))
    }
}

impl<F, E> Stage2RelationWeights<F, E> for RelationMatrixEvaluator<E>
where
    F: Field + CanonicalEncoding,
    E: FpExtEncoding<F> + ExtField<F> + MulBaseUnreduced<F>,
{
    fn evaluate(
        &self,
        point: &[E],
        setup: &AkitaExpandedSetup<F>,
        alpha: E,
        setup_claim: Option<E>,
    ) -> Result<E, AkitaError> {
        match setup_claim {
            Some(claim) => self.eval_flat_at_point_with_deferred_setup::<F>(point, alpha, claim),
            None => self.eval_flat_at_point::<F>(point, setup, alpha),
        }
    }

    fn is_reduced_evaluation(&self) -> bool {
        matches!(self.groups, PreparedRelationGroups::ReducedEvaluation(_))
    }

    fn evaluate_with_shifts(
        &self,
        point: &[E],
        setup: &AkitaExpandedSetup<F>,
        alpha: E,
        scales: &SegmentShiftScales<E>,
    ) -> Result<(E, E), AkitaError> {
        self.eval_flat_at_point_with_shifts::<F>(point, setup, alpha, scales)
    }
}
