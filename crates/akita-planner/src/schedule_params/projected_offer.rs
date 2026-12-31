//! Extension seam: projected L2 norm check (#538). The projected-L2 forms one
//! schedule search offers, resolved from the policy's placement.

use akita_params::{
    ChallengeFilter, CommitmentPayloadMode, CommitmentRingDims, CommittedGroupParams,
    OpeningMethod, ProjectedL2Levels, ProjectedResponseDigits,
};

/// The projected-L2 forms one schedule search offers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProjectedL2Offer {
    /// [`ProjectedL2Levels::At`]: one level, in one response digits, at
    /// every split of the level.
    At {
        fold_level: usize,
        response_digits: ProjectedResponseDigits,
    },
    /// [`ProjectedL2Levels::Every`]: every fold level below `fold_levels`,
    /// the root included, in each response digits of
    /// [`ProjectedL2Levels::EVERY_LEVEL_RESPONSE_DIGITS`] at every split of
    /// the level, at any number of levels of a schedule; a level that reads
    /// balanced digits, below `entry_levels` alone. A `rounded` offer is the
    /// every-level search's: it rounds each projected-L2 witness's bounds up
    /// (`ProjectedSource::rounded_up`) and keeps a level's forms by the
    /// heuristics of `suffix_dp::prune`, and the planner sizes the shape it
    /// selects again under an exact offer.
    Every {
        fold_levels: usize,
        entry_levels: usize,
        rounded: bool,
    },
}

impl ProjectedL2Offer {
    /// [`ProjectedL2Levels::Every`] at every fold level a schedule plans.
    pub(crate) const EVERY_LEVEL: Self = Self::Every {
        fold_levels: akita_schedules::planner_support::MAX_RECURSION_DEPTH,
        entry_levels: akita_schedules::planner_support::MAX_RECURSION_DEPTH,
        rounded: false,
    };

    /// Whether the offer is the every-level search's rounded one.
    pub(crate) const fn rounded(self) -> bool {
        matches!(self, Self::Every { rounded: true, .. })
    }

    /// Whether a level at `fold_level` that reads balanced digits, and so
    /// starts a chain of projected-L2 levels, takes the offer's forms.
    pub(crate) const fn starts_chain_at(self, fold_level: usize) -> bool {
        match self {
            Self::At { .. } => true,
            Self::Every { entry_levels, .. } => fold_level < entry_levels,
        }
    }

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
            ProjectedL2Levels::Every => Self::EVERY_LEVEL,
        }
    }

    /// Whether the offer names `fold_level`.
    pub(crate) fn offers_at(self, fold_level: usize) -> bool {
        match self {
            Self::At {
                fold_level: placed, ..
            } => placed == fold_level,
            Self::Every { fold_levels, .. } => fold_level < fold_levels,
        }
    }

    /// Whether a level after a projected-L2 level may be one too.
    pub(crate) const fn chains(self) -> bool {
        matches!(self, Self::Every { .. })
    }

    /// The response digits offered at `fold_level`.
    pub(crate) fn response_digits_at(self, fold_level: usize) -> Vec<ProjectedResponseDigits> {
        match self {
            Self::At {
                fold_level: placed,
                response_digits,
            } if placed == fold_level => vec![response_digits],
            Self::At { .. } => Vec::new(),
            Self::Every { fold_levels, .. } if fold_level < fold_levels => {
                ProjectedL2Levels::EVERY_LEVEL_RESPONSE_DIGITS.to_vec()
            }
            Self::Every { .. } => Vec::new(),
        }
    }
}

/// Extension seam: projected L2 norm check (#538). The opening a replayed
/// level takes.
#[cfg_attr(
    not(feature = "catalog-gen"),
    expect(
        unreachable_pub,
        dead_code,
        reason = "only the catalog-gen replay entry point exports a replay and opens it at any \
                  opening"
    )
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplayOpening {
    EvaluationTrace,
    /// Coefficient packing over a challenge subring of this dimension.
    CoefficientPacking(usize),
    /// Any opening the level offers.
    Any,
}

/// Extension seam: projected L2 norm check (#538). One level of a schedule
/// an every-level search replays: the form the level must take, projected-L2
/// in `response_digits` and drawn under `challenge_filter` (either filter
/// when `None`), or a digit-range
/// form when `response_digits` is `None`.
#[cfg_attr(
    not(feature = "catalog-gen"),
    expect(
        unreachable_pub,
        reason = "only the catalog-gen replay entry point exports a replay"
    )
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplayLevel {
    pub log_basis_open: u32,
    /// The inner radix, when the replay names one.
    pub log_basis_inner: Option<u32>,
    pub response_digits: Option<ProjectedResponseDigits>,
    pub dimensions: CommitmentRingDims,
    /// The split's positions per block, when the replay names one.
    pub positions_per_block: Option<usize>,
    pub opening: ReplayOpening,
    pub challenge_filter: Option<ChallengeFilter>,
    pub payload_mode: CommitmentPayloadMode,
}

impl ReplayLevel {
    /// The level `params` takes, with its radices, rings, split, opening and
    /// payload, under either challenge filter.
    pub(crate) fn of(params: &CommittedGroupParams) -> Self {
        let projected = params.projected_l2.as_ref();
        Self {
            log_basis_open: params.open().digits.log_basis,
            log_basis_inner: Some(params.inner().digits.log_basis),
            response_digits: projected.map(|stored| match params.num_digits_fold() {
                1 => ProjectedResponseDigits::Direct,
                fold_digits => ProjectedResponseDigits::DigitNorm {
                    fold_digits,
                    log_basis: stored.response_log_basis,
                },
            }),
            dimensions: params.role_dims(),
            positions_per_block: Some(params.blocks().positions_per_block),
            opening: match params.opening_method() {
                OpeningMethod::EvaluationTrace => ReplayOpening::EvaluationTrace,
                OpeningMethod::SubringCoefficientPacking {
                    challenge_subring_dimension,
                } => ReplayOpening::CoefficientPacking(challenge_subring_dimension),
            },
            challenge_filter: None,
            payload_mode: params.payload_mode,
        }
    }

    fn admits(&self, params: &CommittedGroupParams) -> bool {
        let form = match (self.response_digits, params.projected_l2.as_ref()) {
            (None, None) => true,
            (Some(response_digits), Some(stored)) => {
                self.challenge_filter
                    .is_none_or(|filter| stored.challenge_filter == filter)
                    && match response_digits {
                        ProjectedResponseDigits::Direct => params.num_digits_fold() == 1,
                        ProjectedResponseDigits::DigitNorm {
                            fold_digits,
                            log_basis,
                        } => {
                            params.num_digits_fold() == fold_digits
                                && stored.response_log_basis == log_basis
                        }
                    }
            }
            _ => false,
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
        form && opening
            && params.open().digits.log_basis == self.log_basis_open
            && self
                .log_basis_inner
                .is_none_or(|log_basis| params.inner().digits.log_basis == log_basis)
            && params.role_dims() == self.dimensions
            && self
                .positions_per_block
                .is_none_or(|positions| params.blocks().positions_per_block == positions)
            && params.payload_mode == self.payload_mode
    }
}

/// Extension seam: projected L2 norm check (#538). The root of a replayed
/// schedule.
#[cfg_attr(
    not(feature = "catalog-gen"),
    expect(
        unreachable_pub,
        dead_code,
        reason = "only the catalog-gen replay entry point builds and exports a replay"
    )
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplayRoot {
    /// The root takes the replay's first level.
    Replayed,
    /// The root takes any L∞ form.
    Linf,
    /// The root takes exactly the root the policy plans for the key without
    /// its placement, on its rings: the digit-range root a shipped preset's
    /// schedule takes. Every other root candidate is dropped before its
    /// suffix is searched.
    PolicyRoot,
}

/// Extension seam: projected L2 norm check (#538). A schedule an every-level
/// search replays, level by level. Under [`ReplayRoot::Replayed`],
/// `levels[i]` names fold level `i`; under the other roots the root is not
/// replayed and `levels[i]` names fold level `i + 1`. With a terminal ring
/// dimension, the terminal follows the last replayed level on that A ring;
/// without one, the levels after them are searched.
#[cfg_attr(
    not(feature = "catalog-gen"),
    expect(
        unreachable_pub,
        dead_code,
        reason = "only the catalog-gen replay entry point builds and exports a replay"
    )
)]
#[derive(Clone, Copy, Debug)]
pub struct ProjectedL2Replay<'a> {
    pub root: ReplayRoot,
    pub levels: &'a [ReplayLevel],
    pub terminal_ring_dimension: Option<usize>,
}

/// The root of a replay, with [`ReplayRoot::PolicyRoot`] resolved to the root
/// the policy plans ([`crate::find_schedule_replaying`]).
#[cfg_attr(
    not(feature = "catalog-gen"),
    expect(
        dead_code,
        reason = "only the catalog-gen replay entry point resolves a replay after an L∞ or a \
                  policy root"
    )
)]
#[derive(Clone, Copy, Debug)]
pub(crate) enum ResolvedRoot<'a> {
    /// [`ReplayRoot::Replayed`].
    Replayed,
    /// [`ReplayRoot::Linf`].
    Linf,
    /// [`ReplayRoot::PolicyRoot`]: the root the policy plans for the key
    /// without its placement.
    Policy(&'a CommittedGroupParams),
}

/// A [`ProjectedL2Replay`] with its root resolved.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ResolvedReplay<'a> {
    pub(crate) root: ResolvedRoot<'a>,
    pub(crate) levels: &'a [ReplayLevel],
    pub(crate) terminal_ring_dimension: Option<usize>,
}

impl ResolvedReplay<'_> {
    /// The replayed level of fold level `level`, `None` at a root the replay
    /// does not replay and past the last replayed level.
    fn replayed_level(&self, level: usize) -> Option<&ReplayLevel> {
        match self.root {
            ResolvedRoot::Replayed => self.levels.get(level),
            ResolvedRoot::Linf | ResolvedRoot::Policy(_) => level
                .checked_sub(1)
                .and_then(|level| self.levels.get(level)),
        }
    }

    /// The fold levels the replay fixes, the root included: the terminal's
    /// fold level.
    fn fixed_levels(&self) -> usize {
        match self.root {
            ResolvedRoot::Replayed => self.levels.len(),
            ResolvedRoot::Linf | ResolvedRoot::Policy(_) => self.levels.len() + 1,
        }
    }

    /// Whether fold level `level` may take the fold `params`.
    pub(crate) fn admits_fold(&self, level: usize, params: &CommittedGroupParams) -> bool {
        if level == 0 {
            match self.root {
                ResolvedRoot::Linf => return params.projected_l2.is_none(),
                ResolvedRoot::Policy(root) => return root == params,
                ResolvedRoot::Replayed => {}
            }
        }
        self.replayed_level(level)
            .map_or(self.terminal_ring_dimension.is_none(), |replayed| {
                replayed.admits(params)
            })
    }

    /// The rings fold level `level` takes: the policy root's or a replayed
    /// level's own, and the terminal's A ring after the last one, its B and D
    /// no wider than A or `ceiling`'s. `None` at an L∞ root and past them,
    /// where the policy's domain is searched.
    pub(crate) fn dimensions_at(
        &self,
        level: usize,
        ceiling: CommitmentRingDims,
    ) -> Option<CommitmentRingDims> {
        if level == 0 {
            match self.root {
                ResolvedRoot::Linf => return None,
                ResolvedRoot::Policy(root) => return Some(root.role_dims()),
                ResolvedRoot::Replayed => {}
            }
        }
        match self.replayed_level(level) {
            Some(replayed) => Some(replayed.dimensions),
            None => self
                .terminal_ring_dimension
                .filter(|_| level == self.fixed_levels())
                .map(|inner| CommitmentRingDims {
                    inner,
                    outer: ceiling.d_b().min(inner),
                    opening: ceiling.d_d().min(inner),
                }),
        }
    }

    /// Whether fold level `level` may take the terminal `params`.
    pub(crate) fn admits_terminal(&self, level: usize, params: &CommittedGroupParams) -> bool {
        let fixed = self.fixed_levels();
        match self.terminal_ring_dimension {
            Some(dimension) => level == fixed && params.d_a() == dimension,
            None => level >= fixed,
        }
    }
}
