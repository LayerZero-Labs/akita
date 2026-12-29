//! Extension seam: projected L2 norm check (#538). The projected-L2 forms one
//! schedule search offers, resolved from the policy's placement.

use akita_params::{
    ChallengeFilter, CommitmentPayloadMode, CommitmentRingDims, CommittedGroupParams,
    OpeningMethod, ProjectedL2Levels, ProjectedResponseDigits,
};

/// The response digits an every-level search offers at each level: the
/// direct route, and splits around those of the projected-L2 study's
/// recommended schedules for the dense fp128 and fp64 and the one-hot fp128
/// shapes, whose recursive levels store `δ = 2` digits of radix `2^5` or
/// `2^6`, whose roots store `δ = 4` digits of radix `2^6`, and whose fp64
/// shape stores one level in `δ = 4` digits of radix `2^2`. Each response
/// digits offered multiplies the search states of every later level, whose
/// witness bounds it sets.
const EVERY_LEVEL_RESPONSE_DIGITS: [ProjectedResponseDigits; 7] = [
    ProjectedResponseDigits::Direct,
    ProjectedResponseDigits::DigitNorm {
        fold_digits: 2,
        log_basis: 4,
    },
    ProjectedResponseDigits::DigitNorm {
        fold_digits: 2,
        log_basis: 5,
    },
    ProjectedResponseDigits::DigitNorm {
        fold_digits: 2,
        log_basis: 6,
    },
    ProjectedResponseDigits::DigitNorm {
        fold_digits: 4,
        log_basis: 2,
    },
    ProjectedResponseDigits::DigitNorm {
        fold_digits: 4,
        log_basis: 5,
    },
    ProjectedResponseDigits::DigitNorm {
        fold_digits: 4,
        log_basis: 6,
    },
];

/// The projected-L2 forms one schedule search offers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProjectedL2Offer {
    /// [`ProjectedL2Levels::At`]: one level, in one response digits, at
    /// every split of the level.
    At {
        fold_level: usize,
        response_digits: ProjectedResponseDigits,
    },
    /// [`ProjectedL2Levels::Every`]: the response digits of
    /// [`EVERY_LEVEL_RESPONSE_DIGITS`] at every split of each level, at every
    /// fold level, the root included, at any number of levels of a schedule.
    Every,
}

impl ProjectedL2Offer {
    /// The offer of `levels`.
    pub(crate) const fn placed(levels: ProjectedL2Levels) -> Self {
        match levels {
            ProjectedL2Levels::At {
                fold_level,
                response_digits,
            } => Self::At {
                fold_level,
                response_digits,
            },
            ProjectedL2Levels::Every => Self::Every,
        }
    }

    /// Whether the offer names `fold_level`.
    pub(crate) fn offers_at(self, fold_level: usize) -> bool {
        match self {
            Self::At {
                fold_level: placed, ..
            } => placed == fold_level,
            Self::Every => true,
        }
    }

    /// Whether a level after a projected-L2 level may be one too.
    pub(crate) const fn chains(self) -> bool {
        matches!(self, Self::Every)
    }

    /// The response digits offered at `fold_level`.
    pub(crate) fn response_digits_at(self, fold_level: usize) -> Vec<ProjectedResponseDigits> {
        match self {
            Self::At {
                fold_level: placed,
                response_digits,
            } if placed == fold_level => vec![response_digits],
            Self::At { .. } => Vec::new(),
            Self::Every => EVERY_LEVEL_RESPONSE_DIGITS.to_vec(),
        }
    }
}

/// Extension seam: projected L2 norm check (#538). The opening a replayed
/// level takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplayOpening {
    EvaluationTrace,
    /// Coefficient packing over a challenge subring of this dimension.
    CoefficientPacking(usize),
    /// Any opening the level offers.
    Any,
}

/// Extension seam: projected L2 norm check (#538). One level of a schedule
/// an every-level search replays: the projected-L2 form the level must take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplayLevel {
    pub log_basis_open: u32,
    /// The inner radix, when the replay names one.
    pub log_basis_inner: Option<u32>,
    pub response_digits: ProjectedResponseDigits,
    pub dimensions: CommitmentRingDims,
    /// The split's positions per block, when the replay names one.
    pub positions_per_block: Option<usize>,
    pub opening: ReplayOpening,
    pub challenge_filter: ChallengeFilter,
    pub payload_mode: CommitmentPayloadMode,
    /// The digits the opening digits `ê` and the inner-image digits `t̂`
    /// store, when the replay names them: a shifted segment past its
    /// canonical depth stores a carry plane.
    pub field_digits: Option<FieldDigits>,
}

/// Extension seam: projected L2 norm check (#538). The stored depths of a
/// replayed level's field segments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldDigits {
    pub opening: usize,
    pub inner_image: usize,
}

impl ReplayLevel {
    fn admits(&self, params: &CommittedGroupParams) -> bool {
        let Some(stored) = params.projected_l2.as_ref() else {
            return false;
        };
        let response_digits = match self.response_digits {
            ProjectedResponseDigits::Direct => params.num_digits_fold() == 1,
            ProjectedResponseDigits::DigitNorm {
                fold_digits,
                log_basis,
            } => params.num_digits_fold() == fold_digits && stored.response_log_basis == log_basis,
        };
        let opening = match (self.opening, params.opening_method()) {
            (ReplayOpening::Any, _)
            | (ReplayOpening::EvaluationTrace, OpeningMethod::EvaluationTrace) => true,
            (
                ReplayOpening::CoefficientPacking(dimension),
                OpeningMethod::SubringCoefficientPacking {
                    challenge_subring_dimension,
                },
            ) => dimension == challenge_subring_dimension,
            _ => false,
        };
        response_digits
            && opening
            && params.open().digits.log_basis == self.log_basis_open
            && self
                .log_basis_inner
                .is_none_or(|log_basis| params.inner().digits.log_basis == log_basis)
            && params.role_dims() == self.dimensions
            && self
                .positions_per_block
                .is_none_or(|positions| params.blocks().positions_per_block == positions)
            && stored.challenge_filter == self.challenge_filter
            && params.payload_mode == self.payload_mode
            && self.field_digits.is_none_or(|digits| {
                params.open().digits.num_digits == digits.opening
                    && params.outer().digits.num_digits == digits.inner_image
            })
    }
}

/// Extension seam: projected L2 norm check (#538). The root of a replayed
/// schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplayRoot {
    /// The root takes the replay's first level.
    Replayed,
    /// The root takes any L∞ form.
    Linf,
}

/// Extension seam: projected L2 norm check (#538). A schedule an every-level
/// search replays, level by level from the root. With a terminal ring
/// dimension, the terminal follows the last replayed level on that A ring;
/// without one, the levels after them are searched.
#[derive(Clone, Copy, Debug)]
pub struct ProjectedL2Replay<'a> {
    pub root: ReplayRoot,
    pub levels: &'a [ReplayLevel],
    pub terminal_ring_dimension: Option<usize>,
}

impl ProjectedL2Replay<'_> {
    /// Whether fold level `level` may take the fold `params`.
    pub(crate) fn admits_fold(&self, level: usize, params: &CommittedGroupParams) -> bool {
        if level == 0 && self.root == ReplayRoot::Linf {
            return params.projected_l2.is_none();
        }
        self.levels
            .get(level)
            .map_or(self.terminal_ring_dimension.is_none(), |replayed| {
                replayed.admits(params)
            })
    }

    /// The rings fold level `level` takes: a replayed level's own, and the
    /// terminal's A ring after the last one, its B and D no wider than A or
    /// `ceiling`'s. `None` at an L∞ root and past them, where the policy's
    /// domain is searched.
    pub(crate) fn dimensions_at(
        &self,
        level: usize,
        ceiling: CommitmentRingDims,
    ) -> Option<CommitmentRingDims> {
        if level == 0 && self.root == ReplayRoot::Linf {
            return None;
        }
        match self.levels.get(level) {
            Some(replayed) => Some(replayed.dimensions),
            None => self
                .terminal_ring_dimension
                .filter(|_| level == self.levels.len())
                .map(|inner| CommitmentRingDims {
                    inner,
                    outer: ceiling.d_b().min(inner),
                    opening: ceiling.d_d().min(inner),
                }),
        }
    }

    /// Whether fold level `level` may take the terminal `params`.
    pub(crate) fn admits_terminal(&self, level: usize, params: &CommittedGroupParams) -> bool {
        match self.terminal_ring_dimension {
            Some(dimension) => level == self.levels.len() && params.d_a() == dimension,
            None => level >= self.levels.len(),
        }
    }
}
