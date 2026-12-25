//! Search over fold schedules under the projected L2 norm check.
//!
//! Dynamic programme over fold levels. A partial schedule is a committed witness
//! `(cells, energy)` with the cost paid so far. A witness with no more cells and no more
//! energy can run any continuation of a larger one at the same cost (pad with zeros, keep
//! the looser caps), so a partial schedule is dropped when another one dominates it at a
//! cost at most `cost_slack` bytes higher: at most `cost_slack` bytes lost per level. To
//! bound memory, only the cheapest partial schedule per `(cells, energy, cell bound)` cell of a
//! log grid enters the comparison. The `-grid2` rows rerun with the grid twice as fine in
//! every direction and half the slack.

use std::collections::HashMap;
use std::time::Instant;

use crate::model::{
    Axes, Choice, Geometry, KeptPrefix, Level, Model, RootPin, Storage, Terminal, TerminalWire,
    Witness,
};
use crate::proj::ProjectionCache;

/// Ring dimensions of the Euclidean width table (spec P1).
const INNER_RING_DIMENSIONS: [usize; 4] = [64, 128, 256, 512];
const CHALLENGE_SUBRINGS: [usize; 4] = [64, 128, 256, 512];
const TERMINAL_RING_DIMENSIONS: [usize; 4] = [64, 128, 256, 512];
const DIGIT_LOG_BASES: [u32; 12] = [2, 3, 4, 5, 6, 8, 10, 12, 15, 16, 20, 24];
const MAX_BLOCKS: usize = 2048;
const MAX_TERMINAL_BLOCKS: usize = 128;
/// Levels below this index must use coefficient packing and compressed payloads, as in
/// the shipped protocol.
const PACKED_PREFIX_LEVELS: usize = 2;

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

    /// The default grid for `axes`. With storage width decoupled, the cell bound no longer
    /// decides the accumulator width or the stored-cell fit, so two cells per octave keep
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
    pub(crate) levels: Vec<Level>,
    pub(crate) terminal: Terminal,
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
}

struct Node {
    parent: Option<usize>,
    level: Level,
}

#[derive(Clone, Copy)]
pub(crate) struct State {
    witness: Witness,
    cost: f64,
    node: Option<usize>,
    raw_started: bool,
    /// An evaluation-trace level has run: no later level may pack, since the ring
    /// relation phase only moves from quotient lift to reduced evaluation
    /// (`ring_relation_mode.rs`).
    packing_ended: bool,
}

/// The cheapest candidate per grid cell, with the level that reached it. Its node is
/// recorded only once it survives dominance pruning, which bounds memory by the kept
/// frontiers.
type Frontier = HashMap<(bool, bool, usize, i64, i64, i64), (State, Node)>;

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
        for d_a in INNER_RING_DIMENSIONS {
            if frozen.is_some_and(|frozen| frozen.d_a != d_a) {
                continue;
            }
            let mut methods: Vec<Option<usize>> = CHALLENGE_SUBRINGS
                .iter()
                .filter(|&&subring| d_a.is_multiple_of(extension * subring))
                .map(|&subring| Some(subring))
                .collect();
            if !self.axes().packed_in_mode || state.packing_ended {
                methods.clear();
            }
            if index >= PACKED_PREFIX_LEVELS {
                methods.push(None);
            }
            for positions in powers_of_two(0..=16) {
                if frozen.is_some_and(|frozen| frozen.positions != positions) {
                    continue;
                }
                let blocks = source.cells.div_ceil(positions * d_a);
                if !(2..=MAX_BLOCKS).contains(&blocks) {
                    continue;
                }
                geometries.extend(methods.iter().map(|&subring| Geometry {
                    d_a,
                    subring,
                    positions,
                }));
            }
        }
        geometries
    }

    /// `(inner-image, opening)` digit bases of one level.
    fn digit_bases(&self, index: usize) -> Vec<(u32, u32)> {
        let allowed: Vec<u32> = DIGIT_LOG_BASES
            .into_iter()
            .filter(|&log_basis| log_basis <= self.axes().cells.digit_log_basis)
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
        let payload_modes: &[bool] = if index < PACKED_PREFIX_LEVELS {
            &[true]
        } else if state.raw_started {
            &[false]
        } else {
            &[true, false]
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
    ) {
        self.for_each_level(cache, index, state, |level| {
            let compressed = level.compressed;
            let geometry = level.geometry;
            let cost = state.cost + self.level_cost(&level);
            let raw_started = state.raw_started || !compressed;
            let packing_ended = state.packing_ended || geometry.subring.is_none();
            let key = (
                raw_started,
                packing_ended,
                self.priced_rounds(&level.output),
                ((level.output.cells as f64).log2() * self.grid.cells_per_octave).ceil() as i64,
                (level.output.energy.log2() * self.grid.energy_per_octave).ceil() as i64,
                (level.output.cell_bound.log2() * self.grid.cell_bound_per_octave).ceil() as i64,
            );
            if next.get(&key).is_some_and(|(kept, _)| kept.cost <= cost) {
                return;
            }
            next.insert(
                key,
                (
                    State {
                        witness: level.output,
                        cost,
                        node: None,
                        raw_started,
                        packing_ended,
                    },
                    Node {
                        parent: state.node,
                        level,
                    },
                ),
            );
        });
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

    pub(crate) fn best_terminal(&self, witness: &Witness, wire: TerminalWire) -> Option<Terminal> {
        let mut best: Option<Terminal> = None;
        for d_a in TERMINAL_RING_DIMENSIONS {
            for positions in powers_of_two(0..=14) {
                let blocks = witness.cells.div_ceil(positions * d_a);
                if !(2..=MAX_TERMINAL_BLOCKS).contains(&blocks) {
                    continue;
                }
                let Some(terminal) = self.model.terminal(witness, d_a, positions, wire) else {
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
        best
    }

    /// Expand every live state, split over one projection cache per thread, and keep the
    /// cheapest candidate per grid cell. `None` once the deadline passes.
    fn expand_all(
        &self,
        caches: &mut [ProjectionCache],
        index: usize,
        live: &[State],
    ) -> Option<Frontier> {
        let chunk = live.len().div_ceil(caches.len()).max(1);
        let parts: Vec<Option<Frontier>> = std::thread::scope(|scope| {
            let handles: Vec<_> = caches
                .iter_mut()
                .zip(live.chunks(chunk))
                .map(|(cache, states)| {
                    scope.spawn(move || {
                        let mut next = Frontier::new();
                        for state in states {
                            if self
                                .deadline
                                .is_some_and(|deadline| Instant::now() > deadline)
                            {
                                return None;
                            }
                            self.expand(cache, index, state, &mut next);
                        }
                        Some(next)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().ok().flatten())
                .collect()
        });
        let mut merged = Frontier::new();
        for part in parts {
            for (key, candidate) in part? {
                if merged
                    .get(&key)
                    .is_none_or(|(kept, _)| candidate.0.cost < kept.cost)
                {
                    merged.insert(key, candidate);
                }
            }
        }
        Some(merged)
    }

    /// Cheapest schedule from any of the root sources, with the number of partial
    /// schedules kept per level.
    pub(crate) fn run(&self, roots: &[Witness]) -> Searched {
        let mut caches: Vec<ProjectionCache> = (0..self.threads.max(1))
            .map(|_| ProjectionCache::new(self.model.field.modulus))
            .collect();
        let mut nodes: Vec<Node> = Vec::new();
        let mut frontier: Vec<State> = roots
            .iter()
            .map(|&witness| State {
                witness,
                cost: 0.0,
                node: None,
                raw_started: false,
                packing_ended: false,
            })
            .collect();
        let mut best: Option<(f64, Option<usize>, Terminal)> = None;
        let mut kept = Vec::new();
        let first = self.model.prefix.map_or(0, |prefix| prefix.levels);
        for index in first..=self.grid.max_levels {
            if index > 0 {
                for state in &frontier {
                    let Some(terminal) =
                        self.best_terminal(&state.witness, self.model.terminal_wire())
                    else {
                        continue;
                    };
                    let cost = state.cost + terminal.bytes() as f64;
                    if best.as_ref().is_none_or(|best| cost < best.0) {
                        best = Some((cost, state.node, terminal));
                    }
                }
            }
            if index == self.grid.max_levels {
                break;
            }
            // A partial schedule already costlier than a complete one cannot win.
            let live: Vec<State> = frontier
                .iter()
                .filter(|state| best.as_ref().is_none_or(|best| state.cost < best.0))
                .copied()
                .collect();
            let Some(next) = self.expand_all(&mut caches, index, &live) else {
                return Searched {
                    plan: None,
                    kept,
                    timed_out: true,
                };
            };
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
            kept.push(frontier.len());
            if frontier.is_empty() {
                break;
            }
        }
        let plan = best.map(|(_, mut node, terminal)| {
            let mut levels = Vec::new();
            while let Some(index) = node {
                levels.push(nodes[index].level);
                node = nodes[index].parent;
            }
            levels.reverse();
            Plan {
                prefix: self.model.prefix,
                levels,
                terminal,
            }
        });
        Searched {
            plan,
            kept,
            timed_out: false,
        }
    }
}

impl State {
    /// The state after `levels` have produced `witness`, at no cost.
    pub(crate) fn after(witness: Witness, levels: &[Level]) -> Self {
        Self {
            witness,
            cost: 0.0,
            node: None,
            raw_started: levels.iter().any(|level| !level.compressed),
            packing_ended: levels.iter().any(|level| level.geometry.subring.is_none()),
        }
    }
}

/// Drop every partial schedule that another one dominates: no more cells, no more energy,
/// no larger cell bound, no more priced relation rounds, no payload restriction the other
/// lacks, and a cost in the same `cost_slack`-wide tier or a lower one. The dominating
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

/// Root inner digit bases the search may use.
pub(crate) fn root_log_bases(root: RootPin, shipped: u32) -> Vec<u32> {
    match root {
        RootPin::Frozen
        | RootPin::InnerBasis
        | RootPin::InnerBasisNoShift
        | RootPin::InnerBasisSetupRandom => vec![shipped],
    }
}
