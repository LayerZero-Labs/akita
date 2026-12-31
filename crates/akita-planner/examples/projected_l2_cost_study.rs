//! Extension seam: projected L2 norm check (#538). A cost study of the
//! projected-L2 schedule set: replays variants of each set row's shape
//! through the planner ([`find_schedule_replaying`]) and its audit, and
//! reports the proof bytes of the smallest schedule under a cap on the
//! verifier's setup reads per level, a 16-bit root inner radix, or both.
//!
//! ```text
//! cargo run --release -p akita-planner --features catalog-gen,projected-l2 \
//!     --example projected_l2_cost_study -- <dense|onehot|fp64> <constraint> [threads]
//! ```
//!
//! `constraint` is one of `shipped`, `root16`, `reads1`, `reads2`, `reads4`,
//! `equal-ratio`, `root16-reads1`, `root16-reads2`, `root16-reads4`. A
//! `readsN` cap holds each level's setup reads (`d·rank·width` of A, B and D)
//! to `N` times the catalog row's at the same fold level (a level past the
//! catalog's last to that last level's), and the terminal's to `N` times the
//! catalog terminal's; `equal-ratio` refuses every projected
//! reduced-evaluation level whose B or D ring differs from its A ring;
//! `root16` asks for a root inner radix of `2^16`. Every candidate keeps the
//! catalog row's setup field elements or fewer and passes the trusted-catalog
//! audit.
//!
//! The search is a local one from the shipped shape, not the every-level
//! planner search. Candidates are scored by how far they break the
//! constraint, then by modelled proof bytes. Seed shapes come first (B and D
//! at the A ring on evaluation-trace levels for `equal-ratio`, a `2^16` root
//! on A rings 512 and 1024 for `root16`); then each sweep tries every
//! single-attribute change (A ring with positions holding A's width, B and D
//! rings, positions per block ×¼ to ×4, opening radix `2^3` to `2^8`,
//! response digits, opening, and the root's inner radix) of the levels that
//! break the constraint and their neighbours, or of every level once the
//! best candidate satisfies it, for at most `MAX_SWEEPS` sweeps. Set
//! `AKITA_STUDY_SEEDS_ONLY` to stop after the seeds.
//!
//! On the current prover capacity a `2^16` root is refused: its witness cells
//! leave the `I16` store and its fold response the `i32` accumulator. The
//! `root16` rows were planned with the capacity raised to `I32` cells and
//! `i64` responses (`studies/projected-l2-cost/wide-capacity.patch`), which
//! changes no byte model.
#![expect(clippy::print_stdout, reason = "the example prints its report")]

use std::sync::Mutex;

use akita_config::proof_optimized::projected_l2::{
    Fp128DenseProjectedL2, Fp128OneHotProjectedL2, Fp64DenseProjectedL2,
};
use akita_config::proof_optimized::{fp128, fp64};
use akita_config::{policy_of, CommitmentConfig, TrustedScheduleCatalog};
use akita_params::{
    ChunkedWitnessCfg, CommitmentRingDims, CommittedGroupBatchProfile, CommittedGroupParams,
    FoldSchedule, GroupCommitPhaseParams, PolynomialGroupLayout, ProjectedResponseDigits,
    RingRelationMode, ScheduleLookupKey,
};
use akita_planner::generated_families::projected_l2::{
    DENSE_LEVELS, FP64_DENSE_LEVELS, ONE_HOT_LEVELS,
};
use akita_planner::{
    find_schedule_replaying, ProjectedL2Replay, ReplayLevel, ReplayOpening, ReplayRoot,
};
use akita_schedules::ValidatedScheduleCatalog;
use serde_json::{json, Value};

const CHUNKING: ChunkedWitnessCfg = ChunkedWitnessCfg::default_non_chunked();
const MAX_SWEEPS: usize = 4;

/// One level's setup geometry: `(d, rank, width)` of A, B and D.
#[derive(Clone, Copy, Debug)]
struct Matrices {
    a: (usize, usize, usize),
    b: (usize, usize, usize),
    d: (usize, usize, usize),
}

impl Matrices {
    fn of(params: &CommittedGroupParams) -> Self {
        let a = params.inner().matrix;
        let b = params.outer().matrix;
        let d = params.open_matrix;
        Self {
            a: (a.ring_dimension(), a.output_rank(), a.input_width()),
            b: (b.ring_dimension(), b.output_rank(), b.input_width()),
            d: (d.ring_dimension(), d.output_rank(), d.input_width()),
        }
    }

    fn reads(self) -> usize {
        [self.a, self.b, self.d]
            .iter()
            .map(|(d, rank, width)| d * rank * width)
            .sum()
    }
}

/// Setup reads per fold level and of the terminal, and the root's digit
/// coefficients.
struct Reads {
    levels: Vec<usize>,
    terminal: usize,
}

fn reads(schedule: &FoldSchedule) -> Reads {
    let terminal = schedule.terminal.inner.matrix;
    Reads {
        levels: std::iter::once(&schedule.root)
            .chain(&schedule.recursive_folds)
            .map(|fold| Matrices::of(&fold.params).reads())
            .collect(),
        terminal: terminal.ring_dimension() * terminal.output_rank() * terminal.input_width(),
    }
}

fn root_digit_coefficients(schedule: &FoldSchedule, num_vars: usize) -> usize {
    (1usize << num_vars) * schedule.root.params.inner().digits.num_digits
}

fn level_report(params: &CommittedGroupParams) -> Value {
    let m = Matrices::of(params);
    let fold = params.projected_response_digits();
    json!({
        "route": if params.projected_l2.is_some() { "projected-l2" } else { "linf" },
        "A": m.a, "B": m.b, "D": m.d,
        "inner": [params.inner().digits.log_basis, params.inner().digits.num_digits],
        "open": [params.open().digits.log_basis, params.open().digits.num_digits],
        "outer": [params.outer().digits.log_basis, params.outer().digits.num_digits],
        "fold": fold.map_or([params.open().digits.log_basis as usize, params.num_digits_fold()],
            |d| [d.log_basis as usize, d.num_digits]),
        "opening": format!("{:?}", params.opening_method()),
        "relation": format!("{:?}", params.ring_relation_mode),
        "payload": format!("{:?}", params.payload_mode),
        "positions": params.blocks().positions_per_block,
        "reads": m.reads(),
    })
}

fn schedule_report(schedule: &FoldSchedule, num_vars: usize) -> Value {
    let r = reads(schedule);
    let terminal = schedule.terminal.inner.matrix;
    json!({
        "levels": std::iter::once(&schedule.root)
            .chain(&schedule.recursive_folds)
            .map(|fold| level_report(&fold.params))
            .collect::<Vec<_>>(),
        "terminal": {"A": [terminal.ring_dimension(), terminal.output_rank(), terminal.input_width()],
            "reads": r.terminal},
        "reads_total": r.levels.iter().sum::<usize>() + r.terminal,
        "root_digit_coefficients": root_digit_coefficients(schedule, num_vars),
    })
}

/// A planned candidate.
#[derive(Clone)]
struct Planned {
    levels: Vec<ReplayLevel>,
    schedule: FoldSchedule,
    proof_bytes: usize,
    setup_fields: usize,
}

/// The study row: its family, key, shipped shape, root and catalog row.
trait Row {
    type Cfg: CommitmentConfig;
    type Base: CommitmentConfig;
    const NUM_VARS: usize;
    const ROOT: ReplayRoot;
    fn shipped() -> Vec<ReplayLevel>;
}

struct Dense;
impl Row for Dense {
    type Cfg = Fp128DenseProjectedL2;
    type Base = fp128::Dense;
    const NUM_VARS: usize = 26;
    const ROOT: ReplayRoot = ReplayRoot::Replayed;
    fn shipped() -> Vec<ReplayLevel> {
        DENSE_LEVELS.to_vec()
    }
}

struct OneHot;
impl Row for OneHot {
    type Cfg = Fp128OneHotProjectedL2;
    type Base = fp128::OneHot;
    const NUM_VARS: usize = 30;
    const ROOT: ReplayRoot = ReplayRoot::Replayed;
    fn shipped() -> Vec<ReplayLevel> {
        ONE_HOT_LEVELS.to_vec()
    }
}

struct Fp64;
impl Row for Fp64 {
    type Cfg = Fp64DenseProjectedL2;
    type Base = fp64::Dense;
    const NUM_VARS: usize = 26;
    const ROOT: ReplayRoot = ReplayRoot::PolicyRoot;
    fn shipped() -> Vec<ReplayLevel> {
        FP64_DENSE_LEVELS.to_vec()
    }
}

fn key<R: Row>() -> ScheduleLookupKey {
    ScheduleLookupKey::single(PolynomialGroupLayout::singleton(R::NUM_VARS))
}

fn plan<R: Row>(levels: &[ReplayLevel]) -> Result<Planned, String> {
    let policy = policy_of::<R::Cfg>(CHUNKING);
    let key = key::<R>();
    let source = R::Cfg::committed_source_contract().map_err(|e| format!("{e:?}"))?;
    let replay = ProjectedL2Replay {
        root: R::ROOT,
        levels,
        terminal_ring_dimension: Some(64),
    };
    let (planned, objective) = find_schedule_replaying(
        &key,
        source,
        &policy,
        R::Cfg::ring_challenge_config,
        &replay,
    )
    .map_err(|e| format!("{e:?}"))?;
    let final_group =
        GroupCommitPhaseParams::try_from_params(key.final_group, &planned.schedule.root.params)
            .map_err(|e| format!("{e:?}"))?;
    ValidatedScheduleCatalog::try_new(
        R::Cfg::schedule_family_name(),
        [(
            CommittedGroupBatchProfile {
                final_group,
                precommitteds: key.precommitteds.clone(),
            },
            planned.schedule.clone(),
        )],
        &policy,
        R::Cfg::ring_challenge_config,
    )
    .map_err(|e| format!("audit: {e:?}"))?;
    Ok(Planned {
        levels: levels.to_vec(),
        schedule: planned.schedule,
        proof_bytes: objective.proof_bytes,
        setup_fields: objective.setup_field_elements,
    })
}

/// The catalog row of `R`'s base preset at `R`'s key.
fn catalog_row<R: Row>() -> Result<FoldSchedule, String> {
    let path = format!(
        "{}/../../artifacts/schedules/{}.aks",
        env!("CARGO_MANIFEST_DIR"),
        R::Base::schedule_family_name()
    );
    let bytes = std::fs::read(&path).map_err(|e| format!("{path}: {e}"))?;
    let catalog = TrustedScheduleCatalog::<R::Base>::from_artifact_bytes(&bytes, CHUNKING)
        .map_err(|e| format!("{e:?}"))?;
    let row = catalog
        .resolve_key(&key::<R>())
        .map_err(|e| format!("{e:?}"))?;
    Ok(row.schedule().clone())
}

/// What a candidate must satisfy.
#[derive(Clone, Copy)]
struct Constraint {
    root16: bool,
    reads_factor: Option<usize>,
    equal_ratio: bool,
}

fn parse(name: &str) -> Result<Constraint, String> {
    let (root16, rest) = match name.strip_prefix("root16") {
        Some(rest) => (true, rest.trim_start_matches('-')),
        None => (false, name),
    };
    let mut c = Constraint {
        root16,
        reads_factor: None,
        equal_ratio: false,
    };
    match rest {
        "" | "shipped" => {}
        "reads1" => c.reads_factor = Some(1),
        "reads2" => c.reads_factor = Some(2),
        "reads4" => c.reads_factor = Some(4),
        "equal-ratio" => c.equal_ratio = true,
        other => return Err(format!("constraint {other}")),
    }
    Ok(c)
}

/// How far `planned` is from satisfying `c`, `0` when it does: the setup
/// reads above each cap, the setup above the catalog's, and a unit for a
/// root under radix `2^16` or an unequal-ratio reduced level.
fn violation(c: Constraint, planned: &Planned, catalog: &Reads, setup_cap: usize) -> usize {
    let mut excess = planned.setup_fields.saturating_sub(setup_cap);
    let root = &planned.schedule.root.params;
    if c.root16 && root.inner().digits.log_basis < 16 && root.inner().digits.num_digits > 1 {
        excess += 1 << 40;
    }
    if let Some(factor) = c.reads_factor {
        let r = reads(&planned.schedule);
        let last = *catalog.levels.last().unwrap_or(&0);
        for (index, level) in r.levels.iter().enumerate() {
            let cap = catalog.levels.get(index).copied().unwrap_or(last);
            excess += level.saturating_sub(factor * cap);
        }
        excess += r.terminal.saturating_sub(factor * catalog.terminal);
    }
    if c.equal_ratio {
        for fold in std::iter::once(&planned.schedule.root).chain(&planned.schedule.recursive_folds)
        {
            let p = &fold.params;
            let dims = p.role_dims();
            if p.projected_l2.is_some()
                && p.ring_relation_mode == RingRelationMode::ReducedEvaluation
                && (dims.d_b() != dims.d_a() || dims.d_d() != dims.d_a())
            {
                excess += 1 << 30;
            }
        }
    }
    excess
}

/// The fold levels (the root at 0, the terminal at the end) that break a
/// per-level part of `c`.
fn violating_levels(c: Constraint, planned: &Planned, catalog: &Reads) -> Vec<usize> {
    let r = reads(&planned.schedule);
    let mut out = Vec::new();
    if c.root16
        && violation(
            Constraint {
                reads_factor: None,
                equal_ratio: false,
                ..c
            },
            planned,
            catalog,
            usize::MAX,
        ) > 0
    {
        out.push(0);
    }
    if let Some(factor) = c.reads_factor {
        let last = *catalog.levels.last().unwrap_or(&0);
        for (index, level) in r.levels.iter().enumerate() {
            if *level > factor * catalog.levels.get(index).copied().unwrap_or(last) {
                out.push(index);
            }
        }
        if r.terminal > factor * catalog.terminal {
            out.push(r.levels.len());
        }
    }
    if c.equal_ratio {
        for (index, fold) in std::iter::once(&planned.schedule.root)
            .chain(&planned.schedule.recursive_folds)
            .enumerate()
        {
            let p = &fold.params;
            let dims = p.role_dims();
            if p.projected_l2.is_some()
                && p.ring_relation_mode == RingRelationMode::ReducedEvaluation
                && (dims.d_b() != dims.d_a() || dims.d_d() != dims.d_a())
            {
                out.push(index);
            }
        }
    }
    out
}

/// Every single-attribute change of level `index` of `levels`.
fn variants(
    levels: &[ReplayLevel],
    index: usize,
    root_replayed: bool,
    root16: bool,
) -> Vec<Vec<ReplayLevel>> {
    let base = levels[index];
    let mut out = Vec::new();
    let mut push = |level: ReplayLevel| {
        let mut next = levels.to_vec();
        next[index] = level;
        out.push(next);
    };
    let dims = base.dimensions;
    for inner in [64, 128, 256, 512, 1024] {
        if inner != dims.inner {
            let positions = base.positions_per_block.unwrap_or(256) * dims.inner / inner;
            if positions >= 16 {
                push(ReplayLevel {
                    dimensions: CommitmentRingDims {
                        inner,
                        outer: dims.outer.min(inner),
                        opening: dims.opening.min(inner),
                    },
                    positions_per_block: Some(positions),
                    opening: match base.opening {
                        ReplayOpening::CoefficientPacking(s) => {
                            ReplayOpening::CoefficientPacking(s.min(inner))
                        }
                        other => other,
                    },
                    ..base
                });
            }
        }
    }
    for outer in [32, 64, 128] {
        if outer != dims.outer && outer <= dims.inner {
            push(ReplayLevel {
                dimensions: CommitmentRingDims { outer, ..dims },
                ..base
            });
        }
    }
    for opening in [32, 64, 128] {
        if opening != dims.opening && opening <= dims.inner {
            push(ReplayLevel {
                dimensions: CommitmentRingDims { opening, ..dims },
                ..base
            });
        }
    }
    for both in [32, 64, 128] {
        if (both != dims.outer || both != dims.opening) && both <= dims.inner {
            push(ReplayLevel {
                dimensions: CommitmentRingDims {
                    outer: both,
                    opening: both,
                    ..dims
                },
                ..base
            });
        }
    }
    if let Some(positions) = base.positions_per_block {
        for factor in [4usize, 2] {
            push(ReplayLevel {
                positions_per_block: Some(positions * factor),
                ..base
            });
            if positions / factor >= 16 {
                push(ReplayLevel {
                    positions_per_block: Some(positions / factor),
                    ..base
                });
            }
        }
    }
    for open in 3..=8 {
        if open != base.log_basis_open {
            push(ReplayLevel {
                log_basis_open: open,
                ..base
            });
        }
    }
    let responses = [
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
            log_basis: 4,
        },
        ProjectedResponseDigits::DigitNorm {
            fold_digits: 4,
            log_basis: 5,
        },
    ];
    for response in responses {
        if response != base.response_digits {
            push(ReplayLevel {
                response_digits: response,
                ..base
            });
        }
    }
    let openings = [
        ReplayOpening::EvaluationTrace,
        ReplayOpening::CoefficientPacking(64),
        ReplayOpening::CoefficientPacking(128),
    ];
    for opening in openings {
        if opening != base.opening {
            push(ReplayLevel { opening, ..base });
        }
    }
    if index == 0 && root_replayed {
        let inners: &[u32] = if root16 { &[16] } else { &[6, 8, 10, 12, 16] };
        for &inner in inners {
            if Some(inner) != base.log_basis_inner {
                push(ReplayLevel {
                    log_basis_inner: Some(inner),
                    ..base
                });
                for d_a in [512usize, 1024] {
                    let positions = base.positions_per_block.unwrap_or(256) * dims.inner / d_a;
                    for scale in [1usize, 2] {
                        push(ReplayLevel {
                            log_basis_inner: Some(inner),
                            dimensions: CommitmentRingDims { inner: d_a, ..dims },
                            positions_per_block: Some(positions * scale),
                            ..base
                        });
                    }
                }
            }
        }
    }
    out
}

/// Starting shapes for `c`: under `equal_ratio`, B and D at the A ring on
/// every evaluation-trace level; under `root16`, the root's inner radix at
/// `2^16` on A rings 512 and 1024 with the positions that hold its width.
fn seeds(levels: &[ReplayLevel], c: Constraint, root_replayed: bool) -> Vec<Vec<ReplayLevel>> {
    let mut out = Vec::new();
    if c.equal_ratio {
        let mut next = levels.to_vec();
        for level in &mut next {
            if level.opening == ReplayOpening::EvaluationTrace {
                let inner = level.dimensions.inner.min(128);
                level.dimensions = CommitmentRingDims {
                    inner,
                    outer: inner,
                    opening: inner,
                };
            }
        }
        out.push(next);
    }
    if c.root16 && root_replayed {
        let root = levels[0];
        for (inner, positions) in [
            (1024, 256),
            (1024, 128),
            (512, 512),
            (512, 256),
            (1024, 512),
        ] {
            let mut next = levels.to_vec();
            next[0] = ReplayLevel {
                log_basis_inner: Some(16),
                dimensions: CommitmentRingDims {
                    inner,
                    ..root.dimensions
                },
                positions_per_block: Some(positions),
                ..root
            };
            out.push(next);
        }
    }
    out
}

fn run<R: Row>(constraint_name: &str, threads: usize) -> Result<Value, String> {
    let constraint = parse(constraint_name)?;
    let catalog = catalog_row::<R>()?;
    let catalog_reads = reads(&catalog);
    let (setup_cap, catalog_bytes) = catalog_snapshot::<R>()?;
    let shipped = plan::<R>(&R::shipped())?;
    let started = std::time::Instant::now();
    let score = |planned: &Planned| {
        (
            violation(constraint, planned, &catalog_reads, setup_cap),
            planned.proof_bytes,
        )
    };
    let mut seen = std::collections::BTreeSet::new();
    seen.insert(format!("{:?}", R::shipped()));
    let mut evaluated = 0usize;
    let mut refused = 0usize;
    let mut best = shipped.clone();
    let root_replayed = matches!(R::ROOT, ReplayRoot::Replayed);
    let offset = usize::from(!root_replayed);
    let seeds = seeds(&best.levels, constraint, root_replayed);
    let seeds: Vec<_> = seeds
        .into_iter()
        .filter(|levels| seen.insert(format!("{levels:?}")))
        .collect();
    for planned in evaluate_all::<R>(&seeds, threads, &mut evaluated, &mut refused) {
        if score(&planned) < score(&best) {
            best = planned;
        }
    }
    eprintln!("[{constraint_name}] seeds: best {:?}", score(&best));
    if std::env::var_os("AKITA_STUDY_SEEDS_ONLY").is_some() {
        return Ok(json!({"seeds_best": score(&best)}));
    }
    let mut full_sweeps = 0;
    for sweep in 0..MAX_SWEEPS {
        let mut improved = false;
        let levels = best.levels.len();
        let violating = violating_levels(constraint, &best, &catalog_reads);
        let indices: Vec<usize> = if violating.is_empty() {
            full_sweeps += 1;
            if full_sweeps > 1 {
                break;
            }
            (0..levels).collect()
        } else {
            let mut indices: Vec<usize> = violating
                .iter()
                .flat_map(|&fold| {
                    let replayed = fold.checked_sub(offset).map(|i| i.min(levels - 1));
                    replayed
                        .into_iter()
                        .flat_map(|i| [i.saturating_sub(1), i, (i + 1).min(levels - 1)])
                })
                .collect();
            indices.sort_unstable();
            indices.dedup();
            indices
        };
        for index in indices {
            let candidates: Vec<_> =
                variants(&best.levels, index, root_replayed, constraint.root16)
                    .into_iter()
                    .filter(|levels| seen.insert(format!("{levels:?}")))
                    .collect();
            for planned in evaluate_all::<R>(&candidates, threads, &mut evaluated, &mut refused) {
                if score(&planned) < score(&best) {
                    best = planned;
                    improved = true;
                }
            }
            eprintln!(
                "[{constraint_name}] sweep {sweep} level {index}: best {:?} after {evaluated} replays ({refused} refused), {:.0} s",
                score(&best),
                started.elapsed().as_secs_f64()
            );
        }
        if !improved {
            break;
        }
    }
    let closest = (score(&best).0 > 0).then(|| {
        json!({
            "violation": score(&best).0,
            "proof_bytes": best.proof_bytes,
            "setup": best.setup_fields,
            "replay": format!("{:?}", best.levels),
            "schedule": schedule_report(&best.schedule, R::NUM_VARS),
        })
    });
    let best = (score(&best).0 == 0).then_some(best);
    let shipped_bytes = shipped.proof_bytes;
    Ok(json!({
        "family": R::Cfg::schedule_family_name(),
        "constraint": constraint_name,
        "replays": evaluated,
        "refused": refused,
        "seconds": started.elapsed().as_secs_f64(),
        "setup_cap": setup_cap,
        "catalog": {"proof_bytes": catalog_bytes, "setup": setup_cap,
            "schedule": schedule_report(&catalog, R::NUM_VARS)},
        "shipped": {"proof_bytes": shipped_bytes, "setup": shipped.setup_fields,
            "schedule": schedule_report(&shipped.schedule, R::NUM_VARS)},
        "closest": closest,
        "best": best.map(|b| json!({
            "proof_bytes": b.proof_bytes,
            "vs_shipped": b.proof_bytes as f64 / shipped_bytes as f64 - 1.0,
            "vs_catalog": b.proof_bytes as f64 / catalog_bytes as f64 - 1.0,
            "setup": b.setup_fields,
            "replay": format!("{:?}", b.levels),
            "schedule": schedule_report(&b.schedule, R::NUM_VARS),
        })),
    }))
}

/// The catalog row's setup field elements and modelled proof bytes, from the
/// catalog snapshot.
fn catalog_snapshot<R: Row>() -> Result<(usize, usize), String> {
    let path = format!(
        "{}/../../artifacts/schedule-catalog.tsv",
        env!("CARGO_MANIFEST_DIR")
    );
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
    let logical = format!("final={}:1;precommitted=", R::NUM_VARS);
    text.lines()
        .map(|line| line.split('\t').collect::<Vec<_>>())
        .find(|cols| {
            cols.first() == Some(&R::Base::schedule_family_name())
                && cols.get(1) == Some(&logical.as_str())
        })
        .and_then(|cols| Some((cols.get(3)?.parse().ok()?, cols.get(5)?.parse().ok()?)))
        .ok_or_else(|| "no catalog row".into())
}

fn evaluate_all<R: Row>(
    candidates: &[Vec<ReplayLevel>],
    threads: usize,
    evaluated: &mut usize,
    refused: &mut usize,
) -> Vec<Planned> {
    let next = Mutex::new(0usize);
    let results = Mutex::new(Vec::new());
    let failures = Mutex::new(0usize);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| loop {
                let index = {
                    let mut next = next.lock().unwrap();
                    let index = *next;
                    *next += 1;
                    index
                };
                let Some(levels) = candidates.get(index) else {
                    break;
                };
                let started = std::time::Instant::now();
                match plan::<R>(levels) {
                    Ok(planned) => {
                        eprintln!(
                            "  replay {:.1} s: {} bytes",
                            started.elapsed().as_secs_f64(),
                            planned.proof_bytes
                        );
                        results.lock().unwrap().push(planned);
                    }
                    Err(error) => {
                        eprintln!(
                            "  replay {:.1} s: refused {}",
                            started.elapsed().as_secs_f64(),
                            error.chars().take(120).collect::<String>()
                        );
                        *failures.lock().unwrap() += 1;
                    }
                }
            });
        }
    });
    *evaluated += candidates.len();
    *refused += failures.into_inner().unwrap();
    results.into_inner().unwrap()
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let row = args
        .next()
        .ok_or("usage: <dense|onehot|fp64> <constraint> [threads]")?;
    let constraint = args.next().unwrap_or_else(|| "shipped".into());
    let threads: usize = args
        .next()
        .map_or(Ok(2), |t| t.parse())
        .map_err(|_| "threads")?;
    let report = match row.as_str() {
        "dense" => run::<Dense>(&constraint, threads)?,
        "onehot" => run::<OneHot>(&constraint, threads)?,
        "fp64" => run::<Fp64>(&constraint, threads)?,
        other => return Err(format!("row {other}")),
    };
    println!("{report}");
    Ok(())
}
