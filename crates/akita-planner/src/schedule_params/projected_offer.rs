//! Extension seam: projected L2 norm check (#538). The projected-L2 forms one
//! schedule search offers, resolved from the policy's placement.

use akita_params::{
    ChallengeFilter, CommitmentPayloadMode, CommitmentRingDims, CommittedGroupParams,
    OpeningMethod, ProjectedL2Levels, ProjectedResponseDigits, RingRelationMode,
};

/// The response digits an every-level search offers at each level: the
/// direct route, and splits around those of the projected-L2 study's
/// recommended schedules for the dense fp128 and fp64 and the one-hot fp128
/// shapes, whose recursive levels store `δ = 2` digits of radix `2^5` or
/// `2^6`, whose roots store `δ = 4` digits of radix `2^6`, and whose fp64
/// shape stores one level in `δ = 4` digits of radix `2^2`. Offering every
/// split of [`ProjectedResponseDigits::full_search`] at every level is
/// exact but not tractable: its search states multiply with each level's
/// witness bounds.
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

/// One split of a projected-L2 level: its opening radix, ring dimensions,
/// positions per block and relation mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ProjectedSplit {
    pub(crate) log_basis_open: u32,
    pub(crate) dimensions: CommitmentRingDims,
    pub(crate) positions_per_block: usize,
    pub(crate) relation_mode: RingRelationMode,
}

impl ProjectedSplit {
    /// The split of the level `params` plans.
    #[cfg(any(test, feature = "catalog-gen"))]
    pub(crate) fn of(params: &CommittedGroupParams) -> Self {
        Self {
            log_basis_open: params.open().digits.log_basis,
            dimensions: params.role_dims(),
            positions_per_block: params.blocks().positions_per_block,
            relation_mode: params.ring_relation_mode,
        }
    }
}

/// The splits a level's projected-L2 forms take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProjectedSplits {
    /// Every split the level searches, in each relation mode.
    Every,
    /// One split, in its relation mode.
    Only(ProjectedSplit),
}

/// One projected-L2 form a guided search offers: a fold level, the response
/// digits at it and the splits it takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GuidedForm {
    pub(crate) fold_level: usize,
    pub(crate) response_digits: ProjectedResponseDigits,
    pub(crate) splits: ProjectedSplits,
}

/// The projected-L2 forms one schedule search offers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProjectedL2Offer<'a> {
    /// [`ProjectedL2Levels::At`]: one level, in one response digits, at
    /// every split of the level.
    At {
        fold_level: usize,
        response_digits: ProjectedResponseDigits,
    },
    /// [`ProjectedL2Levels::Full`]: every fold level but the root, in every
    /// response digits of [`ProjectedResponseDigits::full_search`], at
    /// every split of each level.
    Full,
    /// [`ProjectedL2Levels::Guided`]: the forms the planner's priors give
    /// the shape.
    Guided(&'a [GuidedForm]),
    /// [`ProjectedL2Levels::Every`]: the response digits of
    /// [`EVERY_LEVEL_RESPONSE_DIGITS`] at every split of each level, at every
    /// fold level, the root included, at any number of levels of a schedule.
    Every,
}

impl ProjectedL2Offer<'static> {
    /// The offer of a placement at one level or of the full search; `None`
    /// for a guided placement, whose forms the planner resolves for each
    /// shape, and for an every-level placement, which the planner searches
    /// within the setup of the schedule planned without it.
    pub(crate) const fn placed(levels: ProjectedL2Levels) -> Option<Self> {
        match levels {
            ProjectedL2Levels::At {
                fold_level,
                response_digits,
            } => Some(Self::At {
                fold_level,
                response_digits,
            }),
            ProjectedL2Levels::Full => Some(Self::Full),
            ProjectedL2Levels::Guided | ProjectedL2Levels::Every => None,
        }
    }
}

impl ProjectedL2Offer<'_> {
    /// Whether the offer names `fold_level`.
    pub(crate) fn offers_at(self, fold_level: usize) -> bool {
        match self {
            Self::At {
                fold_level: placed, ..
            } => placed == fold_level,
            Self::Full => fold_level != 0,
            Self::Every => true,
            Self::Guided(forms) => forms.iter().any(|form| form.fold_level == fold_level),
        }
    }

    /// Whether a level after a projected-L2 level may be one too.
    pub(crate) const fn chains(self) -> bool {
        matches!(self, Self::Every)
    }

    /// The deepest fold level the offer names; `None` for an offer at every
    /// fold level.
    pub(crate) fn deepest_level(self) -> Option<usize> {
        match self {
            Self::At { fold_level, .. } => Some(fold_level),
            Self::Full | Self::Every => None,
            Self::Guided(forms) => forms.iter().map(|form| form.fold_level).max(),
        }
    }

    /// The response digits and splits offered at `fold_level`.
    pub(crate) fn forms_at(
        self,
        fold_level: usize,
    ) -> Vec<(ProjectedResponseDigits, ProjectedSplits)> {
        match self {
            Self::At {
                fold_level: placed,
                response_digits,
            } if placed == fold_level => vec![(response_digits, ProjectedSplits::Every)],
            Self::At { .. } => Vec::new(),
            Self::Full if fold_level == 0 => Vec::new(),
            Self::Full => ProjectedResponseDigits::full_search()
                .map(|response_digits| (response_digits, ProjectedSplits::Every))
                .collect(),
            Self::Every => EVERY_LEVEL_RESPONSE_DIGITS
                .iter()
                .map(|&response_digits| (response_digits, ProjectedSplits::Every))
                .collect(),
            Self::Guided(forms) => forms
                .iter()
                .filter(|form| form.fold_level == fold_level)
                .map(|form| (form.response_digits, form.splits))
                .collect(),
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
