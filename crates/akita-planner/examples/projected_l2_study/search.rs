//! Search over fold schedules under the projected L2 norm check.
//!
//! Dynamic programme over fold levels. A partial schedule is a committed witness
//! `(cells, energy)` with the cost paid so far. A witness with no more cells and no more
//! energy can run any continuation of a larger one at the same cost (pad with zeros, keep
//! the looser caps), so a partial schedule is dropped when another one dominates it at a
//! cost at most `cost_slack` bytes higher: at most `cost_slack` bytes lost per level. To
//! bound memory, only the cheapest partial schedule per `(cells, energy, cell bound)` cell of a
//! log grid enters the comparison. The `-grid2` rows rerun with the grid twice as fine in
//! every direction and half the slack. Under a scan budget the direct scans paid so far are
//! one more coordinate of the partial schedule, of its dominance and of its grid cell.

use std::time::{Duration, Instant};

use crate::hash::FxHashMap;
use crate::model::{
    Axes, CatalogPins, Choice, DrawChoice, Family, Geometry, KeptPrefix, Level, LevelPin, Model,
    RootPin, Storage, Terminal, TerminalWire, Witness,
};
use crate::proj::ProjectionCache;
use crate::setup::LevelShape;

/// Ring dimensions of the Euclidean width table, then the catalog's widest root ring.
const INNER_RING_DIMENSIONS: [usize; 5] = [64, 128, 256, 512, 1024];
/// The widest inner ring a searched level may take without `Axes::root_ring_1024`.
const EUCLIDEAN_MAX_RING: usize = 512;
const CHALLENGE_SUBRINGS: [usize; 4] = [64, 128, 256, 512];
const TERMINAL_RING_DIMENSIONS: [usize; 4] = [64, 128, 256, 512];
const DIGIT_LOG_BASES: [u32; 12] = [2, 3, 4, 5, 6, 8, 10, 12, 15, 16, 20, 24];
/// The production planner's largest projected-L2 opening digit base (`MAX_I8_LOG_BASIS`).
const PLANNER_MAX_LOG_BASIS: u32 = 8;
const MAX_BLOCKS: usize = 2048;
/// The root level splits the committed source, which can be `2^40` coefficients: it may
/// use more and larger blocks than a recursive level.
const MAX_ROOT_BLOCKS: usize = 1 << 15;
const MAX_ROOT_LOG_POSITIONS: u32 = 20;
const MAX_LOG_POSITIONS: u32 = 16;
const MAX_TERMINAL_BLOCKS: usize = 128;
/// Levels below this index must use coefficient packing and compressed payloads, as in
/// the shipped protocol.
const PACKED_PREFIX_LEVELS: usize = 2;
/// Grid cells per octave of the direct scans paid so far, under a scan budget.
const SCAN_CELLS_PER_OCTAVE: f64 = 2.0;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Objective {
    /// Bytes charged per next-witness cell.
    pub(crate) bytes_per_cell: f64,
    /// Bytes charged per millisecond of modelled verifier time.
    pub(crate) bytes_per_ms: f64,
}

impl Objective {
    pub(crate) const BYTES: Self = Self {
        bytes_per_cell: 0.0,
        bytes_per_ms: 0.0,
    };
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Grid {
    pub(crate) cells_per_octave: f64,
    pub(crate) energy_per_octave: f64,
    pub(crate) cell_bound_per_octave: f64,
    pub(crate) max_levels: usize,
    /// Bytes one level may lose to dominance pruning.
    pub(crate) cost_slack: f64,
    /// Search the opening digit base apart from the inner-image digit base.
    pub(crate) untied_opening_basis: bool,
}

impl Grid {
    pub(crate) const DEFAULT: Self = Self {
        cells_per_octave: 16.0,
        energy_per_octave: 8.0,
        cell_bound_per_octave: 8.0,
        max_levels: 10,
        cost_slack: 24.0,
        untied_opening_basis: false,
    };

    /// The default grid for `axes`. With storage width decoupled, the cell bound does not
    /// decide the accumulator width or the stored-cell fit, so two cells per octave keep
    /// the search within its slack (the `+1-grid2` rows check it); a proved fit needs eight.
    pub(crate) fn for_axes(axes: &Axes) -> Self {
        match axes.storage {
            Storage::Proved => Self::DEFAULT,
            Storage::Fallback => Self {
                cell_bound_per_octave: 2.0,
                ..Self::DEFAULT
            },
        }
    }

    pub(crate) fn doubled(self) -> Self {
        Self {
            cells_per_octave: 2.0 * self.cells_per_octave,
            energy_per_octave: 2.0 * self.energy_per_octave,
            cell_bound_per_octave: 2.0 * self.cell_bound_per_octave,
            cost_slack: 0.5 * self.cost_slack,
            ..self
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Plan {
    pub(crate) prefix: Option<KeptPrefix>,
    /// The source the first searched level folds.
    pub(crate) root: RootSource,
    pub(crate) levels: Vec<Level>,
    pub(crate) terminal: Terminal,
}

/// A source the first searched level may fold, with the inner digit base of its digits
/// when it is the committed root split into several digits.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RootSource {
    pub(crate) witness: Witness,
    pub(crate) inner_log_basis: Option<u32>,
}

impl Plan {
    pub(crate) fn bytes(&self) -> usize {
        self.prefix.map_or(0, |prefix| prefix.bytes)
            + self.levels.iter().map(Level::bytes).sum::<usize>()
            + self.terminal.bytes()
    }

    pub(crate) fn witness_cells(&self) -> usize {
        self.prefix.map_or(0, |prefix| prefix.cells)
            + self
                .levels
                .iter()
                .map(|level| level.output.cells)
                .sum::<usize>()
    }

    pub(crate) fn verifier_ms(&self) -> f64 {
        self.levels.iter().map(|level| level.verifier_ms).sum()
    }

    pub(crate) fn projections(&self) -> usize {
        self.levels.iter().map(|level| level.projections).sum()
    }

    /// The draws of the schedule in order, the terminal last.
    pub(crate) fn families(&self) -> impl Iterator<Item = &Family> {
        self.levels
            .iter()
            .map(|level| &level.family)
            .chain(std::iter::once(&self.terminal.family))
    }

    /// This schedule's choices rebuilt from `root` under `model` with draw `flip` (the
    /// terminal at `levels.len()`) unfiltered on the production shell; `None` when the
    /// rebuilt schedule leaves the model.
    fn flipped(&self, model: &Model, cache: &mut ProjectionCache, flip: usize) -> Option<Self> {
        let first = model.prefix.map_or(0, |prefix| prefix.levels);
        let mut source = self.root.witness;
        let mut levels = Vec::with_capacity(self.levels.len());
        for (position, (index, level)) in (first..).zip(&self.levels).enumerate() {
            let geometry = Geometry {
                draw: if position == flip {
                    DrawChoice::Unfiltered
                } else {
                    level.geometry.draw
                },
                ..level.geometry
            };
            let response = model
                .response_candidates(&source, &geometry)
                .into_iter()
                .find(|option| {
                    option.route == level.response.route
                        && option.planes == level.response.planes
                        && option.log_basis == level.response.log_basis
                })?;
            let choice = Choice {
                geometry,
                response,
                log_basis_t: level.log_basis_t,
                log_basis_e: level.log_basis_e,
                compressed: level.compressed,
            };
            let rebuilt = model.level(cache, index, &source, &choice)?;
            source = rebuilt.output;
            levels.push(rebuilt);
        }
        let terminal = model.terminal(
            &source,
            self.terminal.d_a,
            self.terminal.positions,
            if flip == self.levels.len() {
                DrawChoice::Unfiltered
            } else {
                self.terminal.draw
            },
            model.terminal_wire(),
        )?;
        Some(Self {
            prefix: self.prefix,
            root: self.root,
            levels,
            terminal,
        })
    }

    /// What each filtered draw buys, in draw order (the terminal last); `None` for an
    /// unfiltered draw.
    pub(crate) fn filter_gains(
        &self,
        model: &Model,
        cache: &mut ProjectionCache,
    ) -> Vec<Option<FilterGain>> {
        (0..=self.levels.len())
            .map(|flip| {
                self.families()
                    .nth(flip)
                    .filter(|family| family.filtered())?;
                Some(match self.flipped(model, cache, flip) {
                    Some(plan) => FilterGain::Bytes(plan.bytes() as i64 - self.bytes() as i64),
                    None => FilterGain::Required,
                })
            })
            .collect()
    }
}

/// What a filtered draw buys against the same schedule with that one draw unfiltered.
#[derive(Clone, Copy, Debug)]
pub(crate) enum FilterGain {
    /// Bytes saved: positive for a fired rank rule, which changes nothing downstream.
    Bytes(i64),
    /// No unfiltered draw admits the schedule's other choices.
    Required,
}

struct Node {
    parent: Option<usize>,
    level: Level,
}

#[derive(Clone, Copy)]
pub(crate) struct State {
    witness: Witness,
    cost: f64,
    /// Direct verifier scans of the searched levels so far; 0 without a scan budget.
    scan: usize,
    node: Option<usize>,
    /// Index of the root source this partial schedule started from.
    root: usize,
    raw_started: bool,
    /// An evaluation-trace level has run: no later level may pack, since the ring
    /// relation phase only moves from quotient lift to reduced evaluation
    /// (`ring_relation_mode.rs`).
    packing_ended: bool,
}

/// Grid cell of a partial schedule: payload and packing restrictions, priced relation
/// rounds, and the log-grid cells of its cell count, energy, cell bound and scans paid.
type GridKey = (bool, bool, usize, i64, i64, i64, i64);

/// The cheapest candidate per grid cell, with the level that reached it. Its node is
/// recorded only once it survives dominance pruning, which bounds memory by the kept
/// frontiers.
type Frontier = FxHashMap<GridKey, (State, Node)>;

/// Partial schedules already expanded at a depth `>= PACKED_PREFIX_LEVELS`.
///
/// From that depth on a fold does not depend on its depth: `geometries`, `digit_bases` and
/// the payload modes read the index only below `PACKED_PREFIX_LEVELS` or at 0, and
/// `Model::level` and `Model::terminal` only at 0. An archived state expanded at depth `i`
/// with no more cells, energy, cell bound, scans paid or priced rounds, the same
/// restrictions, and a cost in the same `cost_slack` tier or a lower one than a candidate for
/// depth `j > i` has at least as many levels left. So every continuation of the candidate, terminal
/// included, is also a continuation of the archived state at no higher cost, which the
/// search has already explored; the candidate is dropped under the same rule as
/// `undominated`. A query reads the candidate's grid cell and the seven cells one step
/// lower in cells, energy and cell bound; a dominating state outside them is missed, which
/// costs only speed.
#[derive(Default)]
struct Archive {
    cells: FxHashMap<GridKey, Vec<State>>,
}

impl Archive {
    fn insert(&mut self, key: GridKey, state: State) {
        self.cells.entry(key).or_default().push(state);
    }

    fn dominates(&self, key: GridKey, candidate: &State, cost_slack: f64) -> bool {
        let tier = |state: &State| (state.cost / cost_slack).floor() as i64;
        let (raw_started, packing_ended, rounds, cells, energy, cell_bound, scan) = key;
        (0..8).any(|step: i64| {
            let neighbour = (
                raw_started,
                packing_ended,
                rounds,
                cells - (step & 1),
                energy - ((step >> 1) & 1),
                cell_bound - ((step >> 2) & 1),
                scan,
            );
            self.cells.get(&neighbour).is_some_and(|archived| {
                archived.iter().any(|other| {
                    other.witness.cells <= candidate.witness.cells
                        && other.witness.energy <= candidate.witness.energy
                        && other.witness.cell_bound <= candidate.witness.cell_bound
                        && other.scan <= candidate.scan
                        && tier(other) <= tier(candidate)
                })
            })
        })
    }
}

fn powers_of_two(range: std::ops::RangeInclusive<u32>) -> impl Iterator<Item = usize> {
    range.map(|log2| 1usize << log2)
}

pub(crate) struct Search<'a> {
    pub(crate) model: &'a Model,
    pub(crate) objective: Objective,
    pub(crate) grid: Grid,
    /// The search gives up, with no plan, once this passes.
    pub(crate) deadline: Option<Instant>,
    /// Threads that expand one level's partial schedules.
    pub(crate) threads: usize,
}

/// Result of one search.
pub(crate) struct Searched {
    pub(crate) plan: Option<Plan>,
    /// Partial schedules kept per level.
    pub(crate) kept: Vec<usize>,
    pub(crate) timed_out: bool,
    pub(crate) phases: Phases,
}

/// Wall time per search phase, and the levels priced while expanding.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Phases {
    /// Cheapest terminal for every frontier state (one thread).
    pub(crate) terminals: Duration,
    /// Enumerating and pricing every next level (`Search::threads` threads).
    pub(crate) expansion: Duration,
    /// Archive and grid dominance.
    pub(crate) dominance: Duration,
    pub(crate) levels_priced: usize,
}

impl Search<'_> {
    fn axes(&self) -> &Axes {
        &self.model.axes
    }

    fn level_cost(&self, level: &Level) -> f64 {
        level.bytes() as f64
            + self.objective.bytes_per_cell * level.output.cells as f64
            + self.objective.bytes_per_ms * level.verifier_ms
    }

    fn geometries(&self, index: usize, state: &State) -> Vec<Geometry> {
        let source = &state.witness;
        let extension = self.model.field.claim_ext_degree;
        let mut geometries = Vec::new();
        let frozen = self
            .model
            .frozen_root
            .filter(|_| index == 0)
            .map(|frozen| frozen.geometry);
        let pin = self.pin(index);
        if self.model.pins.is_some() && pin.is_none() {
            return geometries;
        }
        for d_a in INNER_RING_DIMENSIONS {
            if frozen.is_some_and(|frozen| frozen.d_a != d_a)
                || pin.is_some_and(|pin| pin.d_a != d_a)
            {
                continue;
            }
            let pinned_wide = pin.is_some() || frozen.is_some();
            let root_wide = index == 0 && self.axes().root_ring_1024;
            if d_a > EUCLIDEAN_MAX_RING && !pinned_wide && !root_wide {
                continue;
            }
            let mut methods: Vec<Option<usize>> = CHALLENGE_SUBRINGS
                .iter()
                .filter(|&&subring| d_a.is_multiple_of(extension * subring))
                .map(|&subring| Some(subring))
                .collect();
            if state.packing_ended {
                methods.clear();
            }
            if index >= PACKED_PREFIX_LEVELS {
                methods.push(None);
            }
            let (max_log_positions, max_blocks) = if index == 0 {
                (MAX_ROOT_LOG_POSITIONS, MAX_ROOT_BLOCKS)
            } else {
                (MAX_LOG_POSITIONS, MAX_BLOCKS)
            };
            for positions in powers_of_two(0..=max_log_positions) {
                if frozen.is_some_and(|frozen| frozen.positions != positions)
                    || pin.is_some_and(|pin| pin.positions != positions)
                {
                    continue;
                }
                let blocks = source.cells.div_ceil(positions * d_a);
                if !(2..=max_blocks).contains(&blocks) {
                    continue;
                }
                for &subring in &methods {
                    if pin.is_some_and(|pin| pin.subring != subring) {
                        continue;
                    }
                    let ruled = Geometry {
                        d_a,
                        subring,
                        positions,
                        draw: DrawChoice::RankRule,
                    };
                    geometries.push(ruled);
                    if self.model.unfiltered_priced_apart(&ruled) {
                        geometries.push(Geometry {
                            draw: DrawChoice::Unfiltered,
                            ..ruled
                        });
                    }
                    if self.model.filter_shell_offered(&ruled) {
                        geometries.push(Geometry {
                            draw: DrawChoice::FilterShell,
                            ..ruled
                        });
                    }
                }
            }
        }
        geometries
    }

    /// The catalog's shape of level `index`, on a row that keeps catalog shapes.
    fn pin(&self, index: usize) -> Option<LevelPin> {
        self.model
            .pins
            .as_ref()
            .and_then(|pins| pins.levels.get(index).copied())
    }

    /// `(inner-image, opening)` digit bases of one level.
    fn digit_bases(&self, index: usize) -> Vec<(u32, u32)> {
        if let Some(pin) = self.pin(index) {
            return vec![(pin.log_basis_t, pin.log_basis_e)];
        }
        let allowed: Vec<u32> = DIGIT_LOG_BASES
            .into_iter()
            .filter(|&log_basis| log_basis <= self.axes().cells.digit_log_basis)
            .filter(|&log_basis| !self.axes().planner_offers || log_basis <= PLANNER_MAX_LOG_BASIS)
            .collect();
        let inner_image = match self.model.frozen_root.filter(|_| index == 0) {
            Some(frozen) => vec![frozen.log_basis_t],
            None => allowed.clone(),
        };
        inner_image
            .into_iter()
            .flat_map(|log_basis_t| {
                if self.grid.untied_opening_basis {
                    allowed.iter().map(|&e| (log_basis_t, e)).collect()
                } else {
                    vec![(
                        log_basis_t,
                        log_basis_t.min(self.axes().cells.digit_log_basis),
                    )]
                }
            })
            .collect()
    }

    /// Every admissible fold of `state`'s witness at `index`.
    pub(crate) fn for_each_level(
        &self,
        cache: &mut ProjectionCache,
        index: usize,
        state: &State,
        mut visit: impl FnMut(Level),
    ) {
        let bases = self.digit_bases(index);
        let payload_modes: &[bool] = match self.pin(index) {
            Some(pin) if pin.compressed => &[true],
            Some(_) => &[false],
            None if index < PACKED_PREFIX_LEVELS => &[true],
            None if state.raw_started => &[false],
            None => &[true, false],
        };
        for geometry in self.geometries(index, state) {
            for response in self.model.response_options(&state.witness, &geometry) {
                for &digit_bases in &bases {
                    for &compressed in payload_modes {
                        let choice = Choice {
                            geometry,
                            response,
                            log_basis_t: digit_bases.0,
                            log_basis_e: digit_bases.1,
                            compressed,
                        };
                        if let Some(level) = self.model.level(cache, index, &state.witness, &choice)
                        {
                            visit(level);
                        }
                    }
                }
            }
        }
    }

    fn expand(
        &self,
        cache: &mut ProjectionCache,
        index: usize,
        state: &State,
        next: &mut Frontier,
    ) -> usize {
        let mut priced = 0;
        self.for_each_level(cache, index, state, |level| {
            priced += 1;
            let compressed = level.compressed;
            let geometry = level.geometry;
            let cost = state.cost + self.level_cost(&level);
            let scan = match self.model.scan_budget {
                Some(budget) => {
                    let Some(scan) = LevelShape::of(&level, state.witness.commit_digits)
                        .active(self.model.field.claim_ext_degree)
                        .ok()
                        .map(|scan| state.scan + scan)
                        .filter(|&scan| scan <= budget)
                    else {
                        return;
                    };
                    scan
                }
                None => 0,
            };
            let candidate = State {
                witness: level.output,
                cost,
                scan,
                node: None,
                root: state.root,
                raw_started: state.raw_started || !compressed,
                packing_ended: state.packing_ended || geometry.subring.is_none(),
            };
            let key = self.grid_key(&candidate);
            if next.get(&key).is_some_and(|(kept, _)| kept.cost <= cost) {
                return;
            }
            next.insert(
                key,
                (
                    candidate,
                    Node {
                        parent: state.node,
                        level,
                    },
                ),
            );
        });
        priced
    }

    fn grid_key(&self, state: &State) -> GridKey {
        let witness = &state.witness;
        (
            state.raw_started,
            state.packing_ended,
            self.priced_rounds(witness),
            ((witness.cells as f64).log2() * self.grid.cells_per_octave).ceil() as i64,
            (witness.energy.log2() * self.grid.energy_per_octave).ceil() as i64,
            (witness.cell_bound.log2() * self.grid.cell_bound_per_octave).ceil() as i64,
            if state.scan == 0 {
                0
            } else {
                ((state.scan as f64).log2() * SCAN_CELLS_PER_OCTAVE).ceil() as i64
            },
        )
    }

    /// Relation rounds of the level that produced `witness`, where the next level prices
    /// them (the extension-opening reduction of a field with extension claims), else 0.
    fn priced_rounds(&self, witness: &Witness) -> usize {
        if self.model.field.claim_ext_degree > 1 {
            witness.rounds
        } else {
            0
        }
    }

    /// The cheapest terminal of `witness`: at the catalog's terminal shape when the
    /// levels are pinned and that shape admits one (a catalog terminal whose i16 fit is
    /// only modelled may fail the proved fit), else over the whole terminal grid.
    pub(crate) fn best_terminal(&self, witness: &Witness, wire: TerminalWire) -> Option<Terminal> {
        self.model
            .pins
            .as_ref()
            .and_then(|pins| self.terminal_over(witness, wire, Some(pins)))
            .or_else(|| self.terminal_over(witness, wire, None))
    }

    fn terminal_over(
        &self,
        witness: &Witness,
        wire: TerminalWire,
        pins: Option<&CatalogPins>,
    ) -> Option<Terminal> {
        let mut best: Option<Terminal> = None;
        for d_a in TERMINAL_RING_DIMENSIONS {
            if pins.is_some_and(|pins| pins.terminal_d_a != d_a) {
                continue;
            }
            for positions in powers_of_two(0..=14) {
                if pins.is_some_and(|pins| pins.terminal_positions != positions) {
                    continue;
                }
                let blocks = witness.cells.div_ceil(positions * d_a);
                if !(2..=MAX_TERMINAL_BLOCKS).contains(&blocks) {
                    continue;
                }
                // The production shell first, so the filter's shell must strictly lower the
                // bytes to win.
                for draw in [
                    DrawChoice::RankRule,
                    DrawChoice::Unfiltered,
                    DrawChoice::FilterShell,
                ] {
                    let geometry = Geometry {
                        d_a,
                        subring: None,
                        positions,
                        draw,
                    };
                    if draw == DrawChoice::Unfiltered
                        && !self.model.unfiltered_priced_apart(&geometry)
                    {
                        continue;
                    }
                    let Some(terminal) = self.model.terminal(witness, d_a, positions, draw, wire)
                    else {
                        continue;
                    };
                    if best
                        .as_ref()
                        .is_none_or(|best| terminal.bytes() < best.bytes())
                    {
                        best = Some(terminal);
                    }
                }
            }
        }
        best
    }

    /// Expand every live state, split over one projection cache per thread, and keep the
    /// cheapest candidate per grid cell, with the number of levels priced. `None` once the
    /// deadline passes.
    fn expand_all(
        &self,
        caches: &mut [ProjectionCache],
        index: usize,
        live: &[State],
    ) -> Option<(Frontier, usize)> {
        let chunk = live.len().div_ceil(caches.len()).max(1);
        let parts: Vec<Option<(Frontier, usize)>> = std::thread::scope(|scope| {
            let handles: Vec<_> = caches
                .iter_mut()
                .zip(live.chunks(chunk))
                .map(|(cache, states)| {
                    scope.spawn(move || {
                        let mut next = Frontier::default();
                        let mut priced = 0;
                        for state in states {
                            if self
                                .deadline
                                .is_some_and(|deadline| Instant::now() > deadline)
                            {
                                return None;
                            }
                            priced += self.expand(cache, index, state, &mut next);
                        }
                        Some((next, priced))
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().ok().flatten())
                .collect()
        });
        let mut merged = Frontier::default();
        let mut priced = 0;
        for part in parts {
            let (part, part_priced) = part?;
            priced += part_priced;
            for (key, candidate) in part {
                if merged
                    .get(&key)
                    .is_none_or(|(kept, _)| candidate.0.cost < kept.cost)
                {
                    merged.insert(key, candidate);
                }
            }
        }
        Some((merged, priced))
    }

    /// Cheapest schedule from any of the root sources, with the number of partial
    /// schedules kept per level.
    pub(crate) fn run(&self, roots: &[RootSource]) -> Searched {
        let mut caches: Vec<ProjectionCache> = (0..self.threads.max(1))
            .map(|_| ProjectionCache::new(self.model.field.modulus))
            .collect();
        let mut nodes: Vec<Node> = Vec::new();
        let prefix = self.model.prefix;
        let mut frontier: Vec<State> = roots
            .iter()
            .enumerate()
            .map(|(root, source)| State {
                witness: source.witness,
                cost: 0.0,
                scan: 0,
                node: None,
                root,
                raw_started: prefix.is_some_and(|prefix| prefix.raw_started),
                packing_ended: prefix.is_some_and(|prefix| prefix.packing_ended),
            })
            .collect();
        let mut best: Option<(f64, State, Terminal)> = None;
        let mut kept = Vec::new();
        let mut archive = Archive::default();
        let mut phases = Phases::default();
        let first = self.model.prefix.map_or(0, |prefix| prefix.levels);
        let pinned_levels = self.model.pins.as_ref().map(|pins| pins.levels.len());
        let max_levels = pinned_levels.unwrap_or(self.grid.max_levels);
        for index in first..=max_levels {
            if index > 0 && pinned_levels.is_none_or(|levels| levels == index) {
                let started = Instant::now();
                for state in &frontier {
                    let Some(terminal) =
                        self.best_terminal(&state.witness, self.model.terminal_wire())
                    else {
                        continue;
                    };
                    let cost = state.cost + terminal.bytes() as f64;
                    if best.as_ref().is_none_or(|best| cost < best.0) {
                        best = Some((cost, *state, terminal));
                    }
                }
                phases.terminals += started.elapsed();
            }
            if index == max_levels {
                break;
            }
            // A partial schedule already costlier than a complete one cannot win.
            let live: Vec<State> = frontier
                .iter()
                .filter(|state| best.as_ref().is_none_or(|best| state.cost < best.0))
                .copied()
                .collect();
            let started = Instant::now();
            // Pinned shapes depend on the depth, which the archive's argument excludes.
            let archived = index >= PACKED_PREFIX_LEVELS && self.model.pins.is_none();
            if archived {
                for state in &live {
                    archive.insert(self.grid_key(state), *state);
                }
            }
            phases.dominance += started.elapsed();
            let started = Instant::now();
            let Some((mut next, priced)) = self.expand_all(&mut caches, index, &live) else {
                return Searched {
                    plan: None,
                    kept,
                    timed_out: true,
                    phases,
                };
            };
            phases.expansion += started.elapsed();
            phases.levels_priced += priced;
            let started = Instant::now();
            if index + 1 >= PACKED_PREFIX_LEVELS && self.model.pins.is_none() {
                next.retain(|&key, (state, _)| {
                    !archive.dominates(key, state, self.grid.cost_slack)
                });
            }
            frontier = undominated(
                next.into_values().collect(),
                self.grid.cost_slack,
                |state| self.priced_rounds(&state.witness),
            )
            .into_iter()
            .map(|(state, node)| {
                nodes.push(node);
                State {
                    node: Some(nodes.len() - 1),
                    ..state
                }
            })
            .collect();
            phases.dominance += started.elapsed();
            kept.push(frontier.len());
            if frontier.is_empty() {
                break;
            }
        }
        let plan = best.map(|(_, state, terminal)| {
            let mut node = state.node;
            let mut levels = Vec::new();
            while let Some(index) = node {
                levels.push(nodes[index].level);
                node = nodes[index].parent;
            }
            levels.reverse();
            Plan {
                prefix: self.model.prefix,
                root: roots[state.root],
                levels,
                terminal,
            }
        });
        Searched {
            plan,
            kept,
            timed_out: false,
            phases,
        }
    }
}

impl State {
    /// The state after `levels` have produced `witness`, at no cost.
    pub(crate) fn after(witness: Witness, levels: &[Level]) -> Self {
        Self {
            witness,
            cost: 0.0,
            scan: 0,
            node: None,
            root: 0,
            raw_started: levels.iter().any(|level| !level.compressed),
            packing_ended: levels.iter().any(|level| level.geometry.subring.is_none()),
        }
    }
}

/// Drop every partial schedule that another one dominates: no more cells, no more energy,
/// no larger cell bound, no more scans paid, no more priced relation rounds, no payload
/// restriction the other lacks, and a cost in the same `cost_slack`-wide tier or a lower one. The dominating
/// schedule can run the same continuation, so each level loses at most `cost_slack` bytes.
fn undominated(
    mut states: Vec<(State, Node)>,
    cost_slack: f64,
    rounds: impl Fn(&State) -> usize,
) -> Vec<(State, Node)> {
    let tier = |state: &State| (state.cost / cost_slack).floor() as i64;
    states.sort_by(|(a, _), (b, _)| {
        (tier(a), a.witness.cells)
            .cmp(&(tier(b), b.witness.cells))
            .then(a.witness.energy.total_cmp(&b.witness.energy))
    });
    let mut kept: Vec<(State, Node)> = Vec::new();
    for (state, node) in states {
        let dominated = kept.iter().any(|(other, _)| {
            other.witness.cells <= state.witness.cells
                && other.witness.energy <= state.witness.energy
                && other.witness.cell_bound <= state.witness.cell_bound
                && other.scan <= state.scan
                && rounds(other) <= rounds(&state)
                && (!other.raw_started || state.raw_started)
                && (!other.packing_ended || state.packing_ended)
        });
        if !dominated {
            kept.push((state, node));
        }
    }
    kept
}

/// Root inner digit bases the search may use: the shipped one, or with
/// `Axes::root_basis_searched` production's range for the source (`InnerBasisSource`).
pub(crate) fn root_log_bases(axes: &Axes, shipped: u32, range: (u32, u32)) -> Vec<u32> {
    match axes.root {
        RootPin::Frozen => vec![shipped],
        RootPin::InnerBasis | RootPin::InnerBasisNoShift | RootPin::InnerBasisSetupRandom
            if axes.root_basis_searched =>
        {
            (range.0..=range.1).collect()
        }
        RootPin::InnerBasis | RootPin::InnerBasisNoShift | RootPin::InnerBasisSetupRandom => {
            vec![shipped]
        }
    }
}
