//! The pool-exhaustion limit of a schedule with projected-L2 levels
//! (`specs/projected-l2-norm-check.md`, Architecture: pool-exhaustion limit).
//!
//! A projected-L2 level and the terminal retry their fold attempt from the next
//! nonce, at most `FOLD_RESPONSE_ATTEMPTS` times. An attempt succeeds with
//! probability at least `(1 − 1/t) − Σ_j 2^-a_j − δ_pool − δ_other`
//! (Completeness: fold attempt), and the schedule's failure target needs
//! `p_req(n_L)` per attempt, so the per-attempt losses must sum to at most the
//! margin `m(n_L) = (1 − 1/t) − p_req(n_L)`. `δ_pool` sums the exhaustion
//! bounds of the level's filtered draws, and `δ_other` is zero.

mod attempt_margin_table;

use akita_error::AkitaError;

#[cfg(feature = "projected-l2")]
use super::fold_response::nonterminal_fold_label;
#[cfg(feature = "projected-l2")]
use super::FoldSchedule;
use crate::{CommittedGroupParams, TerminalFoldParams};
use attempt_margin_table::ATTEMPT_MARGIN;

// `AttemptMargin::horizon` searches the table by bisection, and the planner
// bounds the margin of every schedule longer than `n` fold levels by `m(n)`.
const _: () = {
    let mut rest: &[u64] = &ATTEMPT_MARGIN;
    while let [margin, tail @ ..] = rest {
        if let [next, ..] = tail {
            assert!(*next <= *margin);
        }
        rest = tail;
    }
};

/// The margin `m(n_L)` of the pool-exhaustion limit at a schedule of `n_L` fold
/// levels, in units of `2^-64`, rounded down. It falls as `n_L` grows, since
/// `p_req(n_L)` rises.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttemptMargin(u128);

impl AttemptMargin {
    /// `m(num_fold_levels)`; `None` past the margin table.
    #[must_use]
    pub fn at(num_fold_levels: usize) -> Option<Self> {
        num_fold_levels
            .checked_sub(1)
            .and_then(|index| ATTEMPT_MARGIN.get(index))
            .map(|&margin| Self(u128::from(margin)))
    }

    /// Whether a fold attempt losing `loss` (in units of `2^-64`) to pool
    /// exhaustion and image aborts fits the margin.
    #[must_use]
    pub const fn admits(self, loss: u128) -> bool {
        loss <= self.0
    }

    /// The largest fold-level count whose margin admits `loss`, `0` when
    /// none. The margin falls as the count grows, so it admits `loss` at
    /// exactly the counts from 1 to this one.
    #[must_use]
    pub fn horizon(loss: u128) -> usize {
        ATTEMPT_MARGIN.partition_point(|&margin| loss <= u128::from(margin))
    }
}

/// `2^-bits` in units of `2^-64`, rounded up.
#[cfg(feature = "projected-l2")]
fn abort_bound(bits: u32) -> u128 {
    64u32.checked_sub(bits).map_or(1, |shift| 1u128 << shift)
}

impl CommittedGroupParams {
    /// The per-attempt loss of this fold as a projected-L2 level, in units of
    /// `2^-64`: the exhaustion bounds of the draws of the groups it opens, and
    /// `2^-a_j` for each of its parts. `None` when a draw has no exhaustion
    /// bound (`akita_challenges::FoldChallengeFamily::exhaustion_bound`): its
    /// message exceeds the sampler's limit or its count is past its
    /// certificate row's pool-exhaustion table.
    ///
    /// # Errors
    ///
    /// [`AkitaError::UnsupportedSchedule`] for any fold without the
    /// `projected-l2` feature, under which no fold runs the check, and
    /// [`AkitaError::InvalidSetup`] when a challenge count overflows or a
    /// group has no draw.
    pub fn projected_attempt_loss(&self) -> Result<Option<u128>, AkitaError> {
        #[cfg(not(feature = "projected-l2"))]
        return Err(without_projected_l2());
        #[cfg(feature = "projected-l2")]
        {
            let rule = self.fold_challenge_rule();
            let mut loss = self
                .projected_l2
                .iter()
                .flat_map(|stored| &stored.parts)
                .map(|part| abort_bound(part.honest_abort_bits))
                .sum::<u128>();
            for group in self.groups() {
                let count = group
                    .profile
                    .group
                    .num_polynomials()
                    .checked_mul(group.num_live_blocks())
                    .ok_or_else(|| {
                        AkitaError::InvalidSetup("fold challenge count overflow".into())
                    })?;
                let Some(bound) = group.fold_challenge_family(rule)?.exhaustion_bound(count)?
                else {
                    return Ok(None);
                };
                loss += u128::from(bound);
            }
            Ok(Some(loss))
        }
    }
}

impl TerminalFoldParams {
    /// The per-attempt loss of the terminal fold, in units of `2^-64`: the
    /// exhaustion bound of its draw under `rule`
    /// ([`crate::FoldSchedule::terminal_fold_challenge_rule`]) over its live
    /// blocks, `None` when the draw has none, as for
    /// [`CommittedGroupParams::projected_attempt_loss`].
    ///
    /// # Errors
    ///
    /// As for [`CommittedGroupParams::projected_attempt_loss`], and the errors
    /// of [`TerminalFoldParams::fold_challenge_family`].
    #[cfg_attr(
        not(feature = "projected-l2"),
        expect(unused_variables, reason = "only the exhaustion bound reads the rule")
    )]
    pub fn attempt_loss(&self, rule: crate::FoldChallengeRule) -> Result<Option<u128>, AkitaError> {
        #[cfg(not(feature = "projected-l2"))]
        return Err(without_projected_l2());
        #[cfg(feature = "projected-l2")]
        Ok(self
            .fold_challenge_family(rule)?
            .exhaustion_bound(self.blocks.live_blocks)?
            .map(u128::from))
    }
}

#[cfg(not(feature = "projected-l2"))]
fn without_projected_l2() -> AkitaError {
    AkitaError::UnsupportedSchedule(
        "the pool-exhaustion limit needs the `projected-l2` feature".into(),
    )
}

#[cfg(feature = "projected-l2")]
impl FoldSchedule {
    /// Checks the pool-exhaustion limit of a schedule with a projected-L2
    /// level: at each projected-L2 fold and at the terminal, the per-attempt
    /// loss is at most `m(n_L)` at the schedule's `n_L` fold levels.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] naming the first fold whose loss
    /// exceeds the margin, [`AkitaError::UnsupportedSchedule`] naming the
    /// first fold with a draw that has no exhaustion bound
    /// ([`akita_challenges::FoldChallengeFamily::exhaustion_bound`]), the
    /// errors of the losses, and an error when the schedule has more fold
    /// levels than the margin table.
    pub(crate) fn validate_pool_exhaustion_limit(&self) -> Result<(), AkitaError> {
        let margin = AttemptMargin::at(self.num_fold_levels()).ok_or_else(|| {
            AkitaError::InvalidSetup(format!(
                "no attempt margin at {} fold levels",
                self.num_fold_levels()
            ))
        })?;
        let check = |fold: &str, loss: Option<u128>| {
            let loss = loss.ok_or_else(|| {
                AkitaError::UnsupportedSchedule(format!(
                    "{fold}: a draw has no exhaustion bound within the completeness margin or \
                     its message exceeds the sampler's limit"
                ))
            })?;
            if margin.admits(loss) {
                return Ok(());
            }
            Err(AkitaError::InvalidSetup(format!(
                "{fold}: a fold attempt loses {loss}·2^-64 to pool exhaustion and image \
                 aborts, above the margin {}·2^-64 at {} fold levels",
                margin.0,
                self.num_fold_levels()
            )))
        };
        let folds = std::iter::once(&self.root.params)
            .chain(self.recursive_folds.iter().map(|fold| &fold.params));
        for (level, params) in folds.enumerate() {
            if params.projected_l2.is_some() {
                check(
                    &nonterminal_fold_label(level),
                    params.projected_attempt_loss()?,
                )?;
            }
        }
        check(
            "terminal fold",
            self.terminal
                .attempt_loss(self.terminal_fold_challenge_rule())?,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A loss fits the margin at exactly the fold-level counts up to its
    /// horizon.
    #[test]
    fn the_margin_admits_a_loss_up_to_its_horizon() {
        for &margin in &ATTEMPT_MARGIN {
            let margin = u128::from(margin);
            for loss in [0, margin - 1, margin, margin + 1] {
                let horizon = AttemptMargin::horizon(loss);
                for num_fold_levels in 1..=ATTEMPT_MARGIN.len() + 1 {
                    assert_eq!(
                        AttemptMargin::at(num_fold_levels).is_some_and(|m| m.admits(loss)),
                        num_fold_levels <= horizon,
                    );
                }
            }
        }
    }
}
