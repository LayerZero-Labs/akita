//! Extension seam: projected L2 norm check (#538). The projected-L2 forms one
//! schedule search offers, resolved from the policy's placement.

#[cfg(any(test, feature = "catalog-gen"))]
use akita_params::CommittedGroupParams;
use akita_params::{
    CommitmentRingDims, ProjectedL2Levels, ProjectedResponseDigits, RingRelationMode,
};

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

/// The splits a level's projected-L2 forms take, each from an L∞ form of the
/// level that contributes its split and relation mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProjectedSplits {
    /// The level's best L∞ forms without a source moment.
    BestLinf,
    /// Every L∞ form of the level.
    Every,
    /// The L∞ forms of the level at one split.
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
    /// [`ProjectedL2Levels::At`]: one level, in one response digits, from
    /// the level's best L∞ forms.
    At {
        fold_level: usize,
        response_digits: ProjectedResponseDigits,
    },
    /// [`ProjectedL2Levels::Full`]: every fold level but the root, in every
    /// response digits of [`ProjectedResponseDigits::full_search`], from
    /// every L∞ form.
    Full,
    /// [`ProjectedL2Levels::Guided`]: the forms the planner's priors give
    /// the shape.
    Guided(&'a [GuidedForm]),
    /// [`ProjectedL2Levels::Every`]: every response digits of
    /// [`Self::Full`] from the splits of each level's best L∞ forms, at every
    /// fold level, the root included, at any number of levels of a
    /// schedule.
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
            } if placed == fold_level => vec![(response_digits, ProjectedSplits::BestLinf)],
            Self::At { .. } => Vec::new(),
            Self::Full if fold_level == 0 => Vec::new(),
            Self::Full => ProjectedResponseDigits::full_search()
                .map(|response_digits| (response_digits, ProjectedSplits::Every))
                .collect(),
            Self::Every => ProjectedResponseDigits::full_search()
                .map(|response_digits| (response_digits, ProjectedSplits::BestLinf))
                .collect(),
            Self::Guided(forms) => forms
                .iter()
                .filter(|form| form.fold_level == fold_level)
                .map(|form| (form.response_digits, form.splits))
                .collect(),
        }
    }
}
