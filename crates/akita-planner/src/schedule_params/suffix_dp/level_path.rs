//! Extension seam: projected L2 norm check (#538). The beam search an
//! every-level placement plans with, one level at a time
//! ([`EveryLevelBeam`]).

use std::cell::RefCell;

use akita_error::AkitaError;
use akita_params::{CommitmentRingDims, CommittedGroupParams, GadgetDigits, OpeningMethod};

use akita_schedules::planner_support::MAX_RECURSION_DEPTH;

use super::{
    complete_root_is_skipped, derive_selected_suffix_schedule, score_per_contracted_bit,
    CompleteObjectiveBound, FoldCandidate, QuerySearch, ScheduleMemo, ScheduleMemoKey, SuffixCtx,
    SuffixState,
};
use crate::schedule_params::{
    select_scored_complete_candidate, CompleteScheduleScore, ScheduleCandidate,
};

/// The partial schedules the beam keeps at each depth. On
/// `an_every_level_placement_never_worsens_the_objective` at `2^12` with the
/// test's placement, a width of 1 plans 67,966 bytes and widths of 4 to 32
/// plan 67,961; the fp128 dense figures at [`CHILDREN_PER_NODE`] are at
/// this width.
const BEAM_WIDTH: usize = 8;

/// The most children of one partial schedule the beam completes, those
/// first in rollout key ([`ListedFold::rollout_key`]). The roots are not
/// capped: each root's edge bound bounds every schedule it starts, so the
/// beam completes only the roots the best schedule found does not rule out
/// (`complete_root_is_skipped`). For `2^26` fp128 dense coefficients under
/// an every-level placement of ring-32 B and D and opening radices `2^3` to
/// `2^8`, `find_schedule` plans 64,264 model bytes in 867 s single-threaded
/// with a cap of 64 and 65,788 in 582 s with 32, and does not finish in 30
/// minutes without a cap.
const CHILDREN_PER_NODE: usize = 64;

/// What a search pinned to a [`LevelPath`] does at the level after its folds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PathSearch {
    /// List the folds the level offers, pricing none of them.
    ListNext,
    /// Complete the path: a level reading an L∞ witness takes L∞ levels and
    /// the terminal, and a level reading a projected-L2 witness the terminal
    /// or the first of its projected-L2 forms, over every opening radix,
    /// whose suffix completes, in order of exact score per contracted bit
    /// (`score_per_contracted_bit`).
    Complete,
}

/// A fold a [`PathSearch::ListNext`] search found at the level after the
/// path's folds: the candidate, the state that offered it, its opening
/// radix, and the lower bound of its direct edge
/// (`direct_edge_lower_bound`), which at the root bounds every complete
/// schedule it starts.
#[derive(Clone)]
pub(super) struct ListedFold {
    pub(super) state: ScheduleMemoKey,
    pub(super) open_log_basis: u32,
    pub(super) edge_lower_bound: CompleteObjectiveBound,
    pub(super) candidate: FoldCandidate,
}

impl ListedFold {
    /// The exact score of the fold's edge bound per bit it contracts its
    /// witness by, the order a rollout prices forms in
    /// (`score_per_contracted_bit`).
    fn rollout_key(&self) -> u128 {
        score_per_contracted_bit(
            self.edge_lower_bound.exact_score(),
            self.state.current_witness_len,
            self.candidate.next_witness_len,
        )
    }
}

/// A schedule prefix a search is pinned to: each level below `folds.len()`
/// takes its fold of `folds` at the state that listed it, and the level
/// after them follows [`PathSearch`]. Past the path, what a level offers
/// depends on its state alone, so a [`PathSearch::Complete`] search keeps
/// its suffixes in the memo every path's completion shares.
pub(crate) struct LevelPath<'a> {
    folds: &'a [ListedFold],
    search: PathSearch,
    listed: RefCell<Vec<ListedFold>>,
}

impl<'a> LevelPath<'a> {
    const fn new(folds: &'a [ListedFold], search: PathSearch) -> Self {
        Self {
            folds,
            search,
            listed: RefCell::new(Vec::new()),
        }
    }

    const fn next_level(&self) -> usize {
        self.folds.len()
    }

    /// The fold `level` takes, below the path's end.
    pub(super) fn pinned_fold(&self, level: usize) -> Option<&'a ListedFold> {
        self.folds.get(level)
    }

    /// Whether `state` offers projected-L2 forms: on the path, at the level
    /// a [`PathSearch::ListNext`] search lists, and past the path of a
    /// [`PathSearch::Complete`] search where `state` reads a projected-L2
    /// witness.
    pub(super) fn offers_projected_at(&self, state: SuffixState<'_>) -> bool {
        match self.search {
            PathSearch::ListNext => state.level <= self.next_level(),
            PathSearch::Complete => {
                state.level < self.next_level() || state.projected_source().is_some()
            }
        }
    }

    /// Whether the search completes the path at `level`: past the path of a
    /// [`PathSearch::Complete`] search, where a level may take the terminal
    /// and keeps its suffix in the memo.
    pub(super) fn completes_at(&self, level: usize) -> bool {
        level >= self.next_level() && self.search == PathSearch::Complete
    }

    /// Whether the search lists `level`'s folds instead of pricing them.
    pub(super) fn lists_at(&self, level: usize) -> bool {
        level == self.next_level() && self.search == PathSearch::ListNext
    }

    /// Record a fold a [`PathSearch::ListNext`] search found.
    pub(super) fn record(&self, fold: ListedFold) {
        self.listed.borrow_mut().push(fold);
    }

    fn into_listed(self) -> Vec<ListedFold> {
        self.listed.into_inner()
    }
}

/// What sets a fold's shape apart in the beam: its inner and opening
/// radices, its response or fold digits, its ring dimensions and its opening
/// method. The beam keeps the best partial schedule of each path shape, so
/// forms that differ only in what the shape omits, such as their ranks,
/// blocks or shifts, do not crowd out other shapes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FoldShape {
    inner_log_basis: u32,
    opening_log_basis: u32,
    response_digits: Option<GadgetDigits>,
    fold_digits: usize,
    rings: CommitmentRingDims,
    opening: OpeningMethod,
}

impl FoldShape {
    fn of(params: &CommittedGroupParams) -> Self {
        Self {
            inner_log_basis: params.inner().digits.log_basis,
            opening_log_basis: params.open().digits.log_basis,
            response_digits: params.projected_response_digits(),
            fold_digits: params.num_digits_fold(),
            rings: params.role_dims(),
            opening: params.opening_method(),
        }
    }
}

/// A partial schedule of the beam: a fold appended to its parent's path.
struct PathNode {
    parent: Option<usize>,
    fold: ListedFold,
}

impl PathNode {
    /// Whether the node may take a place in the beam: a root does, and so
    /// does a later fold whose next witness is shorter than the one it reads.
    /// A fold that lengthens its witness brings its path no nearer the
    /// terminal, so the beam spends no place on extending it; its completion
    /// still competes for the result.
    const fn extends(&self) -> bool {
        self.parent.is_none()
            || self.fold.candidate.next_witness_len < self.fold.state.current_witness_len
    }
}

/// The every-level beam search: at each depth it keeps the [`BEAM_WIDTH`]
/// partial schedules whose completions ([`PathSearch::Complete`]) score
/// best, one of each path shape ([`FoldShape`]), and extends each by the
/// [`CHILDREN_PER_NODE`] folds its next level offers first in rollout key.
/// A root whose lower bound rules it out against the best schedule found is
/// not completed (`complete_root_is_skipped`). Every completion competes for
/// the result, so the search returns the best schedule any path reached,
/// including those through a fold that takes no place in the beam
/// ([`PathNode::extends`]).
pub(crate) struct EveryLevelBeam<'c, 'a> {
    ctx: &'c SuffixCtx<'a>,
    initial_state: SuffixState<'a>,
    query_prefix_count: u64,
    memo: ScheduleMemo,
    nodes: Vec<PathNode>,
    best: Option<(CompleteScheduleScore, ScheduleCandidate)>,
}

impl<'c, 'a> EveryLevelBeam<'c, 'a> {
    pub(crate) fn new(
        ctx: &'c SuffixCtx<'a>,
        initial_state: SuffixState<'a>,
        query_prefix_count: u64,
    ) -> Self {
        Self {
            ctx,
            initial_state,
            query_prefix_count,
            memo: ScheduleMemo::new(),
            nodes: Vec::new(),
            best: None,
        }
    }

    /// The best complete schedule the beam reaches.
    ///
    /// # Errors
    ///
    /// Returns the errors of the suffix searches it runs.
    pub(crate) fn search(mut self) -> Result<Option<ScheduleCandidate>, AkitaError> {
        let mut beam = vec![None];
        for _ in 0..=MAX_RECURSION_DEPTH {
            let mut scored = Vec::new();
            for &node in &beam {
                for child in self.listed(node)? {
                    if self.is_skipped(child) {
                        continue;
                    }
                    if let Some(score) = self.completed(child)? {
                        if self.nodes[child].extends() {
                            scored.push((score, child));
                        }
                    }
                }
            }
            if scored.is_empty() {
                break;
            }
            scored.sort_by(|left, right| left.0.cmp(&right.0));
            let mut shapes = Vec::new();
            beam = Vec::new();
            for (_, node) in scored {
                let shape = self.shape(node);
                if !shapes.contains(&shape) {
                    shapes.push(shape);
                    beam.push(Some(node));
                    if beam.len() == BEAM_WIDTH {
                        break;
                    }
                }
            }
        }
        Ok(self.best.map(|(_, candidate)| candidate))
    }

    /// The shape of `node`'s path: each fold's [`FoldShape`].
    fn shape(&self, node: usize) -> Vec<FoldShape> {
        let mut shape = Vec::new();
        let mut current = Some(node);
        while let Some(index) = current {
            let PathNode { parent, fold, .. } = &self.nodes[index];
            shape.push(FoldShape::of(&fold.candidate.params));
            current = *parent;
        }
        shape
    }

    fn path(&self, node: Option<usize>) -> Vec<ListedFold> {
        let mut folds = Vec::new();
        let mut current = node;
        while let Some(index) = current {
            let node = &self.nodes[index];
            folds.push(node.fold.clone());
            current = node.parent;
        }
        folds.reverse();
        folds
    }

    fn run(
        &mut self,
        path: &LevelPath<'_>,
    ) -> Result<Option<(CompleteScheduleScore, ScheduleCandidate)>, AkitaError> {
        let ctx = SuffixCtx {
            level_path: Some(path),
            ..*self.ctx
        };
        let suffix = derive_selected_suffix_schedule(
            &ctx,
            &mut self.memo,
            self.initial_state,
            0,
            QuerySearch::Root(self.query_prefix_count),
        )?;
        Ok(select_scored_complete_candidate(
            ctx.policy,
            suffix.setup_candidates(),
            ctx.diagnostics,
        )?
        .map(|(score, candidate)| (score, candidate.clone())))
    }

    /// Whether no schedule `node` starts beats the best one found: it is a
    /// root whose lower bound is skipped against it
    /// (`complete_root_is_skipped`).
    fn is_skipped(&self, node: usize) -> bool {
        let PathNode { parent, fold, .. } = &self.nodes[node];
        parent.is_none()
            && self.best.as_ref().is_some_and(|(_, best)| {
                complete_root_is_skipped(self.ctx.policy, fold.edge_lower_bound, best.metrics())
            })
    }

    /// The roots, in order of their edges' lower bounds, or the
    /// [`CHILDREN_PER_NODE`] children of `node` first in rollout key
    /// ([`ListedFold::rollout_key`]); ties in the order the level offers
    /// them.
    fn listed(&mut self, node: Option<usize>) -> Result<Vec<usize>, AkitaError> {
        let folds = self.path(node);
        let path = LevelPath::new(&folds, PathSearch::ListNext);
        self.run(&path)?;
        let mut listed = path.into_listed();
        if node.is_some() {
            listed.sort_by_key(ListedFold::rollout_key);
            listed.truncate(CHILDREN_PER_NODE);
        } else {
            listed.sort_by_key(|fold| fold.edge_lower_bound);
        }
        let first = self.nodes.len();
        self.nodes.extend(
            listed
                .into_iter()
                .map(|fold| PathNode { parent: node, fold }),
        );
        Ok((first..self.nodes.len()).collect())
    }

    /// The score of `node`'s best completion ([`PathSearch::Complete`]),
    /// which competes for the beam's result.
    fn completed(&mut self, node: usize) -> Result<Option<CompleteScheduleScore>, AkitaError> {
        let folds = self.path(Some(node));
        Ok(self
            .run(&LevelPath::new(&folds, PathSearch::Complete))?
            .map(|(score, candidate)| {
                if self.best.as_ref().is_none_or(|(best, _)| score < *best) {
                    self.best = Some((score.clone(), candidate));
                }
                score
            }))
    }
}
