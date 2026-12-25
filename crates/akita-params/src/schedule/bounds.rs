//! Honest-prover magnitude bounds of a fold schedule.

use akita_error::AkitaError;

use super::{CommittedSourceEncoding, FoldSchedule};
use crate::{
    balanced_signed_digit_abs_bound, CommittedGroupParams, GroupOpenPhaseParams, OpeningMethod,
};

/// Worst-case magnitudes an honest prover reaches in one nonterminal fold.
///
/// Completeness only. A prover backend sizes its integer storage from these
/// values. No soundness argument may read them: they do not constrain a
/// dishonest prover, and nothing the verifier checks depends on them.
///
/// Extension seam: projected L2 norm check (#538). A fold whose witness is bounded by
/// a norm check instead of a digit range reports its coefficient bound here,
/// and the backends keep reading this one type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HonestMagnitudes {
    /// Every coefficient `c` of the witness this fold emits satisfies
    /// `-coeff_abs <= c < coeff_abs`.
    pub coeff_abs: u64,
    /// Largest absolute coefficient of a fold response of this fold, before
    /// the response is accepted or rejected.
    ///
    /// A group's response is `z = sum c_{p,b} * s_{p,b}` over its polynomials
    /// `p` and live blocks `b`, with sparse challenges `c` and source rows
    /// `s`. Each coefficient of a product `c * s` is at most
    /// `||c||_1 * ||s||_inf`, so `||z||_inf` is at most the source coefficient
    /// bound times the polynomial count, the live block count and the
    /// challenge L1 norm. The bound is attained when every source coefficient
    /// sits at the negative end of its range and the challenge signs align.
    pub fold_response_abs: u64,
}

fn overflow() -> AkitaError {
    AkitaError::InvalidSetup("honest fold magnitude overflows u64".into())
}

fn response_abs(
    source_coeff_abs: u64,
    num_polynomials: usize,
    live_blocks: usize,
    challenge_l1: usize,
) -> Result<u64, AkitaError> {
    [num_polynomials, live_blocks, challenge_l1]
        .into_iter()
        .try_fold(source_coeff_abs, |bound, factor| {
            bound.checked_mul(u64::try_from(factor).ok()?)
        })
        .ok_or_else(overflow)
}

/// Coefficient bound of the committed source a fold reads, given the bound of
/// the witness its predecessor emitted.
///
/// The tensor subfield projection writes each committed coefficient as the sum
/// or the difference of at most two witness coefficients (see
/// `akita_types::pack_tensor_base_lift_i8_digits`).
fn consumed_coeff_abs(
    encoding: CommittedSourceEncoding,
    witness_coeff_abs: u64,
) -> Result<u64, AkitaError> {
    match encoding {
        CommittedSourceEncoding::CanonicalCoefficientTable => Ok(witness_coeff_abs),
        CommittedSourceEncoding::TensorSubfieldProjection { .. } => {
            witness_coeff_abs.checked_mul(2).ok_or_else(overflow)
        }
    }
}

impl CommittedGroupParams {
    /// Bound `B` such that every coefficient `c` of the witness this fold
    /// emits satisfies `-B <= c < B`: the balanced range of
    /// [`Self::witness_log_basis`].
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when the basis has no signed-digit
    /// kernel.
    pub fn witness_coeff_abs(&self) -> Result<u64, AkitaError> {
        balanced_signed_digit_abs_bound(self.witness_log_basis()).ok_or_else(|| {
            AkitaError::InvalidSetup("witness log basis has no signed-digit kernel".into())
        })
    }

    /// Honest magnitudes of this fold.
    ///
    /// `predecessor_coeff_abs` is the [`HonestMagnitudes::coeff_abs`] of the
    /// fold whose witness this fold's own group commits, and `None` at the
    /// root, whose groups all commit balanced digits of their inner basis. A
    /// setup prefix is such a group at every level.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when an inner basis has no
    /// signed-digit kernel or a bound overflows `u64`.
    pub fn honest_magnitudes(
        &self,
        predecessor_coeff_abs: Option<u64>,
    ) -> Result<HonestMagnitudes, AkitaError> {
        let balanced = |group: &GroupOpenPhaseParams| {
            balanced_signed_digit_abs_bound(group.profile.inner.digits.log_basis).ok_or_else(|| {
                AkitaError::InvalidSetup("inner log basis has no signed-digit kernel".into())
            })
        };
        let group_response_abs = |group: &GroupOpenPhaseParams, source_coeff_abs: u64| {
            response_abs(
                source_coeff_abs,
                group.profile.group.num_polynomials(),
                group.profile.blocks.live_blocks,
                group.challenge_l1_mass(),
            )
        };
        let own = self.own_group();
        let own_source_coeff_abs = match predecessor_coeff_abs {
            Some(witness_coeff_abs) => consumed_coeff_abs(self.source_encoding, witness_coeff_abs)?,
            None => balanced(own)?,
        };
        let mut fold_response_abs = group_response_abs(own, own_source_coeff_abs)?;
        for group in self.preceding_group_iter() {
            fold_response_abs = fold_response_abs.max(group_response_abs(group, balanced(group)?)?);
        }
        Ok(HonestMagnitudes {
            coeff_abs: self.witness_coeff_abs()?,
            fold_response_abs,
        })
    }
}

impl FoldSchedule {
    /// Reject a schedule in which an honest fold response can exceed
    /// `capacity` in absolute value.
    ///
    /// A prover backend calls this with the width of the integers in which it
    /// accumulates a fold response. This is not part of
    /// [`Self::validate_structure`]: the verifier carries no such integer, so
    /// the capacity of one backend must not decide which schedules verify.
    ///
    /// `extension_degree` selects the source encoding of the terminal fold,
    /// which the schedule does not store.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::UnsupportedSchedule`] naming the first fold over
    /// capacity, or the error of [`CommittedGroupParams::honest_magnitudes`].
    pub fn validate_fold_response_capacity(
        &self,
        extension_degree: usize,
        capacity: u64,
    ) -> Result<(), AkitaError> {
        let over_capacity = |fold: &str, fold_response_abs: u64| {
            AkitaError::UnsupportedSchedule(format!(
                "{fold}: an honest fold response can reach {fold_response_abs} in absolute \
                 value, above the prover backend's capacity {capacity}"
            ))
        };
        let mut magnitudes = self.root.params.honest_magnitudes(None)?;
        if magnitudes.fold_response_abs > capacity {
            return Err(over_capacity("root fold", magnitudes.fold_response_abs));
        }
        for (index, fold) in self.recursive_folds.iter().enumerate() {
            magnitudes = fold.params.honest_magnitudes(Some(magnitudes.coeff_abs))?;
            if magnitudes.fold_response_abs > capacity {
                return Err(over_capacity(
                    &format!("recursive fold {index}"),
                    magnitudes.fold_response_abs,
                ));
            }
        }
        let terminal_source = consumed_coeff_abs(
            CommittedSourceEncoding::for_producer(
                OpeningMethod::EvaluationTrace,
                extension_degree,
                self.terminal.d_a(),
                0,
                false,
            ),
            magnitudes.coeff_abs,
        )?;
        let terminal = response_abs(
            terminal_source,
            1,
            self.terminal.blocks.live_blocks,
            self.terminal.fold_challenge_config.l1_norm(),
        )?;
        if terminal > capacity {
            return Err(over_capacity("terminal fold", terminal));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use akita_challenges::FoldChallengeDistribution;

    use super::*;
    use crate::test_fixtures::sample_level_params;
    use crate::PolynomialGroupLayout;

    /// The widest shipped root: 16-bit inner digits, 2048 live blocks, one
    /// polynomial, challenge L1 norm 31.
    fn widest_shipped_root() -> CommittedGroupParams {
        let mut params = sample_level_params();
        let own = params.own_group_mut();
        own.profile.inner.digits.log_basis = 16;
        own.profile.blocks.live_blocks = 2048;
        own.profile.group = PolynomialGroupLayout::new(20, 1);
        own.opening.fold_challenge_config = FoldChallengeDistribution::pm1_only(31);
        params
    }

    #[test]
    fn root_response_is_digit_bound_times_blocks_polynomials_and_challenge_l1() {
        let mut params = widest_shipped_root();
        let magnitudes = params.honest_magnitudes(None).unwrap();
        assert_eq!(magnitudes.fold_response_abs, 32_768 * 2048 * 31);
        assert_eq!(magnitudes.coeff_abs, 4, "sample level emits base-8 digits");

        params.own_group_mut().profile.group = PolynomialGroupLayout::new(20, 3);
        assert_eq!(
            params.honest_magnitudes(None).unwrap().fold_response_abs,
            32_768 * 2048 * 31 * 3
        );
    }

    #[test]
    fn recursive_response_reads_the_predecessor_witness_bound() {
        let mut params = widest_shipped_root();
        assert_eq!(
            params
                .honest_magnitudes(Some(32))
                .unwrap()
                .fold_response_abs,
            32 * 2048 * 31
        );
        params.source_encoding = CommittedSourceEncoding::TensorSubfieldProjection {
            extension_degree: 2,
        };
        assert_eq!(
            params
                .honest_magnitudes(Some(32))
                .unwrap()
                .fold_response_abs,
            2 * 32 * 2048 * 31
        );
    }
}
