//! The run-out limit of a schedule with projected-L2 levels
//! (`specs/projected-l2-norm-check.md`, Architecture: run-out limit).
//!
//! A projected-L2 level and the terminal retry their fold attempt from the
//! next nonce, at most `FOLD_RESPONSE_ATTEMPTS` times. An attempt succeeds
//! with probability at least `(1 − 1/t) − Σ_j 2^-a_j − δ_pool − δ_other`
//! (Completeness: fold attempt), and the schedule's failure target needs
//! `p_req(n_L)` per attempt, so the per-attempt losses must sum to at most the
//! margin `m(n_L) = (1 − 1/t) − p_req(n_L)`. `δ_pool` sums the run-out bounds
//! of the level's filtered draws, and `δ_other` is zero.

mod attempt_margin_table;

use akita_error::AkitaError;

use super::FoldSchedule;
use crate::CommittedGroupParams;
use attempt_margin_table::ATTEMPT_MARGIN;

/// `m(num_fold_levels)` in units of `2^-64`, rounded down.
fn attempt_margin(num_fold_levels: usize) -> Result<u128, AkitaError> {
    num_fold_levels
        .checked_sub(1)
        .and_then(|index| ATTEMPT_MARGIN.get(index))
        .map(|&margin| u128::from(margin))
        .ok_or_else(|| {
            AkitaError::InvalidSetup(format!(
                "no attempt margin at {num_fold_levels} fold levels"
            ))
        })
}

/// `2^-bits` in units of `2^-64`, rounded up.
fn abort_bound(bits: u32) -> u128 {
    64u32.checked_sub(bits).map_or(1, |shift| 1u128 << shift)
}

/// The per-attempt loss of a projected-L2 fold, in units of `2^-64`: the
/// run-out bounds of the draws of the groups it opens, and `2^-a_j` for each
/// of its parts.
fn projected_level_loss(params: &CommittedGroupParams) -> Result<u128, AkitaError> {
    let rule = params.fold_challenge_rule();
    let mut loss = params
        .projected_l2
        .iter()
        .flat_map(|stored| &stored.parts)
        .map(|part| abort_bound(part.honest_abort_bits))
        .sum::<u128>();
    for group in params.groups() {
        let count = group
            .profile
            .group
            .num_polynomials()
            .checked_mul(group.num_live_blocks())
            .ok_or_else(|| AkitaError::InvalidSetup("fold challenge count overflow".into()))?;
        loss += u128::from(group.fold_challenge_family(rule)?.run_out_bound(count)?);
    }
    Ok(loss)
}

impl FoldSchedule {
    /// Checks the run-out limit of a schedule with a projected-L2 level: at
    /// each projected-L2 fold and at the terminal, the per-attempt loss is at
    /// most `m(n_L)` at the schedule's `n_L` fold levels.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] naming the first fold whose loss
    /// exceeds the margin, the errors of the draws' run-out bounds
    /// ([`akita_challenges::FoldChallengeFamily::run_out_bound`]), and an
    /// error when the schedule has more fold levels than the margin table.
    pub(crate) fn validate_run_out_limit(&self) -> Result<(), AkitaError> {
        let margin = attempt_margin(self.num_fold_levels())?;
        let over = |fold: &str, loss: u128| {
            AkitaError::InvalidSetup(format!(
                "{fold}: a fold attempt loses {loss}·2^-64 to run-out and image aborts, above \
                 the margin {margin}·2^-64 at {} fold levels",
                self.num_fold_levels()
            ))
        };
        let folds = std::iter::once(&self.root.params)
            .chain(self.recursive_folds.iter().map(|fold| &fold.params));
        for (level, params) in folds.enumerate() {
            if params.projected_l2.is_none() {
                continue;
            }
            let loss = projected_level_loss(params)?;
            if loss > margin {
                return Err(over(
                    &match level.checked_sub(1) {
                        None => "root fold".to_string(),
                        Some(index) => format!("recursive fold {index}"),
                    },
                    loss,
                ));
            }
        }
        let terminal = u128::from(
            self.terminal
                .fold_challenge_family()?
                .run_out_bound(self.terminal.blocks.live_blocks)?,
        );
        if terminal > margin {
            return Err(over("terminal fold", terminal));
        }
        Ok(())
    }
}
