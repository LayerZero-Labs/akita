//! Projection image bytes and lift slack from the real `akita_projection` plan selector.

use crate::hash::FxHashMap;
use akita_projection::{ProjectionPlan, TOPOLOGY_2L_4X_43_40, TOPOLOGY_3L_4X_43_43_40};

use crate::model::ceil_log2;

/// Honest-abort tier requested from the selector.
/// The prover moves to the next fold nonce on an abort, so the lowest tier suffices.
pub(crate) const HONEST_ABORT_BITS: u32 = 40;
/// Domain limits of `ProjectionPlan::select_for_modulus`.
pub(crate) const MIN_NU: u32 = 10;
pub(crate) const MAX_NU: u32 = 26;
const MAX_LOG2_CELL: u32 = 31;
/// Resolution of the cached norm bound, in steps per bit. The bound is rounded up.
const NORM_STEPS_PER_BIT: f64 = 4.0;
/// Measured transpose-evaluation time of one projection, by layer count.
const PROJECTION_MS_TWO_LAYERS: f64 = 0.26;
const PROJECTION_MS_THREE_LAYERS: f64 = 0.75;
/// Largest split of one projected group, `2^MAX_SPLIT_LOG2` parts.
pub(crate) const MAX_SPLIT_LOG2: u32 = 12;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Projection {
    pub(crate) bytes: usize,
    pub(crate) layers: usize,
    pub(crate) outputs: usize,
    pub(crate) elem_bits: u32,
    pub(crate) topology: &'static str,
    /// `log2(Q_z / H)`: the lift room the projection consumes.
    pub(crate) log2_slack: f64,
}

/// Why no plan exists for a request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProjectionLimit {
    /// More than `2^26` projected cells.
    Domain,
    /// A cell bound above `2^31`.
    CellWidth,
    /// The selector rejected the request: lift room or the deterministic `i64` bound, or
    /// it returned a fallback topology (spec D10 admits only the two certified ones).
    Selector,
}

pub(crate) struct ProjectionCache {
    modulus: u128,
    plans: FxHashMap<(u32, u32, u32), Result<Projection, ProjectionLimit>>,
}

fn describe(plan: &ProjectionPlan) -> Projection {
    Projection {
        // The image alone: spec O-4 sends no `sum_sq_z` field.
        bytes: (plan.num_outputs() * plan.elem_bits() as usize).div_ceil(8),
        layers: plan.num_layers(),
        outputs: plan.num_outputs(),
        elem_bits: plan.elem_bits(),
        topology: plan.topology().name,
        log2_slack: (plan.q_z_upper() as f64).log2() - (plan.h_z_bound() as f64).log2(),
    }
}

/// Selector call at exact arguments.
pub(crate) fn select(
    modulus: u128,
    nu: u32,
    log2_norm_sq: f64,
    log2_cell: u32,
) -> Result<Projection, ProjectionLimit> {
    if nu > MAX_NU {
        return Err(ProjectionLimit::Domain);
    }
    if log2_cell > MAX_LOG2_CELL {
        return Err(ProjectionLimit::CellWidth);
    }
    if log2_norm_sq >= 127.0 {
        return Err(ProjectionLimit::Selector);
    }
    let norm_sq = (log2_norm_sq.exp2().ceil() as u128).max(1);
    ProjectionPlan::select_for_modulus(
        modulus,
        nu.max(MIN_NU),
        norm_sq,
        1u64 << log2_cell,
        HONEST_ABORT_BITS,
    )
    .map_err(|_| ProjectionLimit::Selector)
    .and_then(|plan| {
        let name = plan.topology().name;
        if name == TOPOLOGY_3L_4X_43_43_40.name || name == TOPOLOGY_2L_4X_43_40.name {
            Ok(describe(&plan))
        } else {
            Err(ProjectionLimit::Selector)
        }
    })
}

impl ProjectionCache {
    pub(crate) fn new(modulus: u128) -> Self {
        Self {
            modulus,
            plans: FxHashMap::default(),
        }
    }

    /// Plan for `2^nu` cells of squared norm at most `2^log2_norm_sq` and absolute value
    /// at most `2^log2_cell`. The norm is rounded up to the cache resolution.
    pub(crate) fn plan(
        &mut self,
        nu: u32,
        log2_norm_sq: f64,
        log2_cell: u32,
    ) -> Result<Projection, ProjectionLimit> {
        let step = (log2_norm_sq.max(0.0) * NORM_STEPS_PER_BIT).ceil();
        let key = (nu.max(MIN_NU), step as u32, log2_cell);
        let modulus = self.modulus;
        *self
            .plans
            .entry(key)
            .or_insert_with(|| select(modulus, nu, step / NORM_STEPS_PER_BIT, log2_cell))
    }
}

/// One segment of the projected vector `[z | e | t]` with its lift budget terms.
pub(crate) struct ProjectedSegment {
    pub(crate) cells: usize,
    /// Budget that splits with the cells, and its per-cell worst case summed: the budget of
    /// `1/k` of the cells is `min(lift_split, lift_split_worst / k)`, since a shift bounds a
    /// whole plane, not a part of it.
    pub(crate) lift_split: f64,
    pub(crate) lift_split_worst: f64,
    /// Budget that does not split: a part may carry all of it.
    pub(crate) lift_fixed: f64,
    pub(crate) cell_bound: f64,
}

/// Images of one level's projections.
pub(crate) struct ProjectionCost {
    pub(crate) bytes: usize,
    pub(crate) count: usize,
    pub(crate) widest: Projection,
    pub(crate) ms: f64,
    /// Why one joint projection was not possible, when it was not.
    pub(crate) joint_limit: Option<ProjectionLimit>,
}

fn cell_log2(bound: f64) -> u32 {
    bound.max(1.0).log2().ceil() as u32
}

fn projection_ms(plan: &Projection) -> f64 {
    if plan.layers <= 2 {
        PROJECTION_MS_TWO_LAYERS
    } else {
        PROJECTION_MS_THREE_LAYERS
    }
}

/// One group of segments projected together, split into `2^j` equal parts for the
/// smallest `j` the selector accepts.
fn project_group(
    cache: &mut ProjectionCache,
    group: &[ProjectedSegment],
) -> Result<(usize, usize, Projection), ProjectionLimit> {
    let cells: usize = group.iter().map(|segment| segment.cells).sum();
    let fixed: f64 = group.iter().map(|segment| segment.lift_fixed).sum();
    let cell = group
        .iter()
        .map(|segment| cell_log2(segment.cell_bound))
        .max()
        .unwrap_or(0);
    let mut limit = ProjectionLimit::Selector;
    for parts_log2 in 0..=MAX_SPLIT_LOG2 {
        let parts = 1usize << parts_log2;
        let nu = ceil_log2(cells.div_ceil(parts));
        let split: f64 = group
            .iter()
            .map(|segment| {
                segment
                    .lift_split
                    .min(segment.lift_split_worst / parts as f64)
            })
            .sum();
        let lift = split + fixed;
        // A cell never exceeds the norm of the part it lies in.
        let cell = cell.min((lift.max(1.0).log2() / 2.0).ceil() as u32);
        match cache.plan(nu, lift.max(1.0).log2(), cell) {
            Ok(plan) => return Ok((plan.bytes * parts, parts, plan)),
            Err(reason) => limit = reason,
        }
    }
    Err(limit)
}

/// Cheapest grouping of the three segments into projections: joint, `z | e,t` or
/// `z | e | t`, each group split as little as the selector allows.
pub(crate) fn project(
    cache: &mut ProjectionCache,
    segments: [ProjectedSegment; 3],
) -> Result<ProjectionCost, ProjectionLimit> {
    let joint = project_group(cache, &segments);
    if let Ok((bytes, 1, plan)) = joint {
        return Ok(ProjectionCost {
            bytes,
            count: 1,
            widest: plan,
            ms: projection_ms(&plan),
            joint_limit: None,
        });
    }
    let joint_limit = {
        let cells: usize = segments.iter().map(|segment| segment.cells).sum();
        let lift: f64 = segments
            .iter()
            .map(|segment| segment.lift_split + segment.lift_fixed)
            .sum();
        let cell = segments
            .iter()
            .map(|segment| cell_log2(segment.cell_bound))
            .max()
            .unwrap_or(0);
        cache
            .plan(ceil_log2(cells), lift.max(1.0).log2(), cell)
            .err()
    };
    let [z, e, t] = segments;
    let mut best: Option<ProjectionCost> = joint.ok().map(|(bytes, count, plan)| ProjectionCost {
        bytes,
        count,
        widest: plan,
        ms: projection_ms(&plan) * count as f64,
        joint_limit,
    });
    // Groupings tried besides the joint one: `z | e,t` and `z | e | t`.
    let z_group = project_group(cache, std::slice::from_ref(&z));
    let e_group = project_group(cache, std::slice::from_ref(&e));
    let t_group = project_group(cache, std::slice::from_ref(&t));
    let et_group = project_group(cache, &[e, t]);
    let candidates = [
        z_group.and_then(|z| et_group.map(|et| vec![z, et])),
        z_group.and_then(|z| e_group.and_then(|e| t_group.map(|t| vec![z, e, t]))),
    ];
    for groups in candidates.into_iter().flatten() {
        let bytes = groups.iter().map(|group| group.0).sum();
        if best.as_ref().is_some_and(|best| best.bytes <= bytes) {
            continue;
        }
        let widest = groups
            .iter()
            .map(|group| group.2)
            .max_by_key(|plan| plan.bytes)
            .ok_or(ProjectionLimit::Selector)?;
        best = Some(ProjectionCost {
            bytes,
            count: groups.iter().map(|group| group.1).sum(),
            widest,
            ms: groups
                .iter()
                .map(|group| projection_ms(&group.2) * group.1 as f64)
                .sum(),
            joint_limit,
        });
    }
    best.ok_or(joint_limit.unwrap_or(ProjectionLimit::Selector))
}

pub(crate) fn print_table(label: &str, modulus: u128) {
    println!("## Projection plans, {label} (real selector, honest abort 2^-{HONEST_ABORT_BITS})");
    println!(
        "nu | log2 H | log2 cell | topology layers outputs elem_bits | image bytes | log2 slack"
    );
    for nu in [10u32, 14, 18, 22, 26] {
        for log2_norm in [20.0f64, 30.0, 40.0, 46.0, 50.0, 60.0, 80.0, 100.0, 112.0] {
            for log2_cell in [5u32, 15, 24, 31] {
                if f64::from(2 * log2_cell) > log2_norm {
                    continue;
                }
                match select(modulus, nu, log2_norm, log2_cell) {
                    Ok(plan) => println!(
                        "{nu} | {log2_norm} | {log2_cell} | {} {} {} {} | {} | {:.2}",
                        plan.topology,
                        plan.layers,
                        plan.outputs,
                        plan.elem_bits,
                        plan.bytes,
                        plan.log2_slack
                    ),
                    Err(limit) => println!("{nu} | {log2_norm} | {log2_cell} | none ({limit:?})"),
                }
            }
        }
    }
}
