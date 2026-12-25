//! Tail bound on the response coefficients of a fold on the provable axes.

use akita_params::FOLD_RESPONSE_ATTEMPTS;

use crate::model::{Family, Model, SHIPPED_MARKOV};
use crate::proj::{HONEST_ABORT_BITS, MAX_SPLIT_LOG2};

/// Bound on the largest response coefficient on the provable axes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum CoefficientBound {
    /// `min(blocks * kappa_1 * |s|_inf, sqrt(cap))`, for every challenge.
    Deterministic,
    /// A tail bound over the challenge signs, sharing each fold attempt's failure with the
    /// Markov event so that the grind of one level fails with probability at most
    /// `2^level_failure_log2` over `FOLD_RESPONSE_ATTEMPTS` attempts. `filter_by_symmetry`
    /// drops the `1/alpha` variance inflation of a filtered family: exact for a predicate
    /// invariant under rotation and the Galois group (the true-norm predicate), not proven
    /// for the runtime fixed-point predicate, which may differ in a band of width `h/2^48`.
    Tail {
        level_failure_log2: f64,
        filter_by_symmetry: bool,
    },
}

/// Grinds one proof can have: every fold level the search may place, and the terminal.
pub(crate) const MAX_GRINDS: f64 = 11.0;
/// Honest-prover failure target per proof, in bits.
pub(crate) const PROOF_FAILURE_BITS: f64 = 128.0;
/// Smallest per-attempt share of the coefficient tail; below it the Markov margin rises.
const MIN_TAIL_SHARE: f64 = 1.0 / 4096.0;

impl CoefficientBound {
    /// Tail bound for an honest-prover failure of at most `2^-proof_bits` per proof, union
    /// bounded over `MAX_GRINDS` grinds.
    pub(crate) fn per_proof(proof_bits: f64) -> Self {
        Self::Tail {
            level_failure_log2: -(proof_bits + MAX_GRINDS.log2()),
            filter_by_symmetry: false,
        }
    }

    /// Per-attempt success the grind of one level needs.
    pub(crate) fn required_success(level_failure_log2: f64) -> f64 {
        1.0 - (level_failure_log2 / f64::from(FOLD_RESPONSE_ATTEMPTS)).exp2()
    }

    /// Markov margin of the response cap: the shipped one, raised when it leaves the tail
    /// less than `MIN_TAIL_SHARE` per attempt.
    pub(crate) fn markov(self) -> f64 {
        match self {
            Self::Deterministic => SHIPPED_MARKOV,
            Self::Tail {
                level_failure_log2, ..
            } => SHIPPED_MARKOV
                .max(1.0 / (1.0 - Self::required_success(level_failure_log2) - MIN_TAIL_SHARE)),
        }
    }

    pub(crate) fn label(self) -> String {
        match self {
            Self::Deterministic => " cells=deterministic".into(),
            Self::Tail {
                level_failure_log2,
                filter_by_symmetry,
            } => format!(
                " coef=tail(level 2^{level_failure_log2:.1}{})",
                if filter_by_symmetry {
                    ", filter by symmetry"
                } else {
                    ""
                }
            ),
        }
    }
}

/// The response coefficient bound of one fold and how it was reached.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CoefficientTail {
    /// `blocks * kappa_1 * |s|_inf`.
    pub(crate) worst: f64,
    /// The tail bound `tau`, when the axis asks for one and the attempt leaves room.
    pub(crate) tail: Option<f64>,
    /// `tau / sqrt(V)` with `V = blocks * kappa_2^2 * |s|_inf^2`.
    pub(crate) multiplier: Option<f64>,
    /// Per-attempt failure share of the tail.
    pub(crate) share: Option<f64>,
}

impl CoefficientTail {
    pub(crate) fn bound(&self, cap: f64) -> f64 {
        self.tail
            .map_or(self.worst, |tail| tail.min(self.worst))
            .min(cap.sqrt())
    }
}

impl Model {
    /// What one fold attempt of a schedule with `levels` capped fold acceptances may lose
    /// to the challenge pool's run-out (the per-attempt completeness margin):
    /// `(1 - 1/t) - p_req(levels) - aborts`, with no other per-attempt event. The search
    /// passes `MAX_GRINDS`; the margin only shrinks with the count, so a draw admitted there
    /// is admitted at its schedule's own count.
    pub(crate) fn attempt_slack(&self, levels: f64) -> f64 {
        1.0 - 1.0 / self.axes.caps.response_margin()
            - CoefficientBound::required_success(-(PROOF_FAILURE_BITS + levels.log2()))
            - projection_abort()
    }

    /// Bound on every coefficient of `z = sum_b c_b s_b` over `coefficients` coefficients.
    ///
    /// Signs are drawn as independent uniform bits given the positions
    /// (`akita-challenges` `sampler/stream.rs`). Unfiltered, Hoeffding over the signs gives
    /// `|z_i| <= tau` except with probability `2 exp(-tau^2 / 2V)`. A filter conditions every
    /// block's challenge on acceptance, which would cost `1/alpha` per block on a joint
    /// event; per block instead, each term `Y_b = (c_b s_b)_i` stays independent across
    /// blocks, symmetric (the predicate is invariant under `c -> -c`), at most
    /// `kappa_1 |s|_inf`, and of second moment at most `kappa_2^2 |s|_inf^2 / alpha`, so
    /// Bernstein applies. Union over the coefficients; the tail takes the attempt's success
    /// the Markov cap leaves over what the level's failure target requires.
    pub(crate) fn coefficient_tail(
        &self,
        family: &Family,
        blocks: usize,
        source_cell_bound: f64,
        coefficients: usize,
    ) -> CoefficientTail {
        let worst = blocks as f64 * family.kappa1 * source_cell_bound;
        let CoefficientBound::Tail {
            level_failure_log2,
            filter_by_symmetry,
        } = self.axes.coefficients
        else {
            return CoefficientTail {
                worst,
                tail: None,
                multiplier: None,
                share: None,
            };
        };
        let share = 1.0
            - 1.0 / self.axes.caps.response_margin()
            - CoefficientBound::required_success(level_failure_log2)
            - projection_abort()
            - family.draw.map_or(0.0, |draw| draw.run_out);
        if share <= 0.0 {
            return CoefficientTail {
                worst,
                tail: None,
                multiplier: None,
                share: None,
            };
        }
        let log_terms = (2.0 * coefficients as f64 / share).ln();
        let range = family.kappa1 * source_cell_bound;
        let variance = blocks as f64 * family.kappa2_sq * source_cell_bound.powi(2);
        let bounded_terms = range * (2.0 * blocks as f64 * log_terms).sqrt();
        let tail = if family.acceptance >= 1.0 {
            (2.0 * variance * log_terms).sqrt()
        } else {
            let linear = range * log_terms / 3.0;
            let inflation = if filter_by_symmetry {
                1.0
            } else {
                1.0 / family.acceptance
            };
            linear + (linear * linear + 2.0 * log_terms * variance * inflation).sqrt()
        }
        .min(bounded_terms);
        CoefficientTail {
            worst,
            tail: Some(tail),
            multiplier: Some(tail / variance.sqrt()),
            share: Some(share),
        }
    }
}

/// Every projection part of a level aborts with probability at most `2^-HONEST_ABORT_BITS`
/// in the same attempt; a level has at most `3 * 2^MAX_SPLIT_LOG2` parts.
fn projection_abort() -> f64 {
    f64::from(3u32 << MAX_SPLIT_LOG2) * (-f64::from(HONEST_ABORT_BITS)).exp2()
}
