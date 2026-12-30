//! Offline parameter study for the projected L2 norm check
//! (`specs/projected-l2-norm-check.md`): proof bytes, next-witness cells, projections and
//! sumchecks of fold schedules searched under that mode, beside the catalog schedules.
//!
//! ```text
//! cargo run --release -p akita-planner --features catalog-security \
//!     --example projected_l2_study -- [baseline|tables|calibrate|study|probe|json-catalog] [case]
//! cargo run ... -- terminal-sweep <case label> <waterfall step> <output.json> <level spec>...
//! cargo run ... -- setup-floor <case> [waterfall step]
//! cargo run ... -- setup-score <shapes file>
//! ```
//!
//! A case is `<fp128|fp64>-<dense|onehot|bits>-<num_vars>`; with none, the run covers
//! `DEFAULT_CASES`. The baseline is the shipped catalog row, or with `STUDY_BASELINE_DIR` set
//! the production generator's schedule for the case's key (see `baseline::load`).
//!
//! A setup-capped row caps the root's first-direct setup capacity and the schedule's
//! setup prefix (`SetupAccount`) at the baseline's, or both at `2^STUDY_SETUP_CAP_LOG2`
//! when that is set. `STUDY_FIRST_DIRECT_CAP_LOG2` then sets the first-direct cap alone, and
//! `STUDY_SETUP_FIELDS_UNCAPPED` drops the setup-prefix cap, which production's selection
//! objective does not impose. It is the planner's choice under the cap: the cheapest of a
//! searched root and the catalog's first `k` digit-range levels kept in front of searched
//! levels.
//! `STUDY_COMPRESSION_INPUT_BYTES` sizes a compressed-image cap above production's.
//!
//! `study` runs the waterfall of `waterfall()`, or the groups named in `STUDY_GROUP`
//! (comma-separated), `STUDY_THREADS` rows at a time, each search on
//! `STUDY_SEARCH_THREADS` threads; `STUDY_ROW_SECONDS` caps one row. With `STUDY_JSON_DIR` set, every row
//! also writes `<case>.<row>.json` there, and `json-catalog` writes `<case>.catalog.json`
//! (`<case>.catalog-proof-first.json` under `STUDY_CATALOG_OBJECTIVE=proof-first`).
//!
//! `setup-floor` lists the root folds of a waterfall step with the smallest first-direct
//! setup capacity; `setup-score` prices the setup of schedules described one per line
//! (`setup::score`).

mod baseline;
mod calibrate;
mod caps;
mod hash;
mod json;
mod model;
mod pool;
mod proj;
mod report;
mod search;
mod setup;
mod sis;
mod sweep;
mod tail;

use std::convert::identity;
use std::error::Error;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use akita_params::FOLD_RESPONSE_ATTEMPTS;
use akita_projection::{Q128_MODULUS, Q64_MODULUS};
use akita_sis_estimator::akita::AkitaModulusProfileId;

use baseline::{Baseline, BaselineLevel, Case, DEFAULT_CASES};
use model::{
    Axes, Caps, CatalogPins, CatalogPrefix, CellCap, DrawChoice, FrozenRoot, Geometry, KeptPrefix,
    LevelPin, Model, OpNorm, RootPin, Storage, VerifierCap, Witness, ZRoute, SHIPPED_MARKOV,
};
use proj::ProjectionCache;
use search::{root_log_bases, Grid, Objective, Plan, RootSource, Search, Searched};
use tail::{CoefficientBound, MAX_GRINDS, PROOF_FAILURE_BITS};

type StudyError = Box<dyn Error>;

fn build_model(baseline: &Baseline, axes: Axes) -> Result<Model, StudyError> {
    let env_log2 = |name: &str| {
        std::env::var(name)
            .ok()
            .and_then(|log2| log2.parse::<u32>().ok())
            .map(|log2| 1usize << log2)
    };
    let caps = axes.setup_capped.then(|| {
        let (first_direct, setup_fields) = match env_log2("STUDY_SETUP_CAP_LOG2") {
            Some(cap) => (cap, cap),
            None => (
                baseline.setup.first_direct_capacity,
                baseline.setup.setup_fields,
            ),
        };
        (
            env_log2("STUDY_FIRST_DIRECT_CAP_LOG2").unwrap_or(first_direct),
            std::env::var_os("STUDY_SETUP_FIELDS_UNCAPPED")
                .is_none()
                .then_some(setup_fields),
        )
    });
    let field = calibrate::field_model(baseline)?;
    let sis = sis::SisTable::build(field.estimator_profile);
    let root = &baseline.levels[0];
    let frozen_root = (axes.root == RootPin::Frozen && axes.prefix == CatalogPrefix::None)
        .then_some(FrozenRoot {
            geometry: Geometry {
                d_a: root.d_a,
                subring: root.subring,
                positions: root.positions_per_block,
                draw: DrawChoice::RankRule,
            },
            n_a: root.n_a,
            n_b: root.n_b,
            d_b: root.d_b,
            slices: root.outer_slices,
            log_basis_t: root.outer_log_basis,
            range_proof_bytes: root.stage1_bytes + root.stage1_nonce_bytes,
        });
    let kept = &baseline.levels[..kept_levels(baseline, &axes)?];
    let prefix = (!kept.is_empty()).then(|| KeptPrefix {
        levels: kept.len(),
        bytes: kept.iter().map(BaselineLevel::total_bytes).sum::<usize>()
            - kept.last().map_or(0, |level| level.next_payload_bytes),
        cells: kept.iter().map(|level| level.output_len).sum(),
        packing_ended: axes.prefix == CatalogPrefix::PackedLevels
            || kept.iter().any(|level| level.subring.is_none()),
        raw_started: kept.iter().any(|level| !level.compressed),
    });
    let pins = axes.catalog_shapes.then(|| CatalogPins {
        levels: baseline
            .levels
            .iter()
            .map(|level| LevelPin {
                d_a: level.d_a,
                subring: level.subring,
                positions: level.positions_per_block,
                d_b: level.d_b,
                d_d: level.d_d,
                slices: level.outer_slices,
                log_basis_t: level.outer_log_basis,
                log_basis_e: level.open_log_basis,
                compressed: level.compressed,
            })
            .collect(),
        terminal_d_a: baseline.terminal.d_a,
        terminal_positions: baseline.terminal.positions_per_block,
    });
    Ok(Model {
        prefix,
        field,
        sis,
        axes,
        frozen_root,
        setup_cap: caps.map(|(first_direct, _)| first_direct),
        setup_fields_cap: caps.and_then(|(_, setup_fields)| setup_fields),
        scan_budget: (axes.verifier_cap == Some(VerifierCap::ScanTotal)).then(|| {
            let scans = &baseline.setup.scans;
            scans
                .iter()
                .sum::<usize>()
                .saturating_sub(scans[..kept.len()].iter().sum())
        }),
        resident_cap: (axes.verifier_cap == Some(VerifierCap::Resident))
            .then(|| baseline.setup.verifier_reused()),
        sis_profile: baseline.sis_profile,
        pins,
    })
}

/// Leading coefficient-packing levels of the catalog schedule, kept as shipped on the rows
/// that leave packed levels out of the mode.
fn packed_levels(baseline: &Baseline) -> usize {
    baseline
        .levels
        .iter()
        .take_while(|level| level.subring.is_some())
        .count()
}

/// Leading digit-range levels of the catalog schedule: the most a row may keep on that
/// check.
fn digit_range_levels(baseline: &Baseline) -> usize {
    baseline
        .levels
        .iter()
        .take_while(|level| level.digit_range())
        .count()
}

/// Catalog levels `axes` keeps in front of the searched levels.
fn kept_levels(baseline: &Baseline, axes: &Axes) -> Result<usize, StudyError> {
    match axes.prefix {
        CatalogPrefix::None => Ok(0),
        CatalogPrefix::PackedLevels => Ok(packed_levels(baseline)),
        CatalogPrefix::DigitRange(levels) if levels <= digit_range_levels(baseline) => Ok(levels),
        CatalogPrefix::DigitRange(levels) => Err(format!(
            "{} has {} leading digit-range levels, not {levels}",
            baseline.case.label(),
            digit_range_levels(baseline)
        )
        .into()),
    }
}

fn root_sources(baseline: &Baseline, axes: &Axes) -> Result<Vec<RootSource>, StudyError> {
    let kept = kept_levels(baseline, axes)?;
    if let Some(last) = kept.checked_sub(1) {
        let last = &baseline.levels[last];
        let digit = |log_basis: u32| (f64::from(log_basis).exp2() / 2.0).powi(2);
        // Every digit the catalog's range proofs check is at most half its base.
        let energy = if axes.caps == Caps::Typical {
            calibrate::shipped_energy(baseline, kept)
        } else {
            axes.caps.tensor_packing(baseline.claim_ext_degree)
                * ((last.z_len + last.e_len + last.quotient_len + last.other_len) as f64
                    * digit(last.open_log_basis)
                    + last.t_len as f64 * digit(last.outer_log_basis)
                    + last.compression_len as f64)
        };
        let digit_bound = f64::from(last.open_log_basis.max(last.outer_log_basis)).exp2() / 2.0;
        return Ok(vec![RootSource {
            witness: Witness {
                cells: last.output_len,
                energy,
                cell_bound: calibrate::field_model(baseline)?.packed_cell() * digit_bound,
                commit_digits: 1,
                rounds: last.rounds,
            },
            inner_log_basis: None,
        }]);
    }
    let cells = 1usize << baseline.case.num_vars;
    let shipped = &baseline.levels[0];
    if baseline.case.one_hot() {
        return Ok(vec![RootSource {
            witness: Witness {
                cells,
                energy: calibrate::root_energy(baseline, axes.caps, 1, 1),
                cell_bound: 1.0,
                commit_digits: 1,
                rounds: 0,
            },
            inner_log_basis: None,
        }]);
    }
    // The source digits are fixed at commitment time: their shift is part of the root
    // commitment, or absent when the root commitment carries none.
    let caps = if axes.root.unshifted() {
        axes.caps.without_shift()
    } else {
        axes.caps
    };
    let source_bits = baseline.case.source_bits(baseline.field_bits);
    let roots = root_log_bases(axes, shipped.inner_log_basis, baseline.root_basis_range)
        .into_iter()
        .map(|log_basis| {
            let digits = source_bits.div_ceil(log_basis) as usize;
            RootSource {
                witness: Witness {
                    cells,
                    energy: calibrate::root_energy(baseline, caps, log_basis, digits),
                    cell_bound: caps.field_cell_bound(source_bits, log_basis),
                    commit_digits: digits,
                    rounds: 0,
                },
                inner_log_basis: Some(log_basis),
            }
        })
        .collect();
    Ok(roots)
}

struct Run {
    case: usize,
    axes: Axes,
    objective: Objective,
    grid: Grid,
    group: &'static str,
}

struct Outcome {
    plan: Option<Plan>,
    text: String,
}

fn execute(baseline: &Baseline, run: &Run) -> Result<Outcome, StudyError> {
    let started = Instant::now();
    let deadline = std::env::var("STUDY_ROW_SECONDS")
        .ok()
        .and_then(|seconds| seconds.parse::<u64>().ok())
        .map(|seconds| started + Duration::from_secs(seconds));
    let threads = std::env::var("STUDY_SEARCH_THREADS")
        .ok()
        .and_then(|threads| threads.parse::<usize>().ok())
        .unwrap_or(1);
    // A capped row with a named prefix keeps that prefix; otherwise it takes the cheapest.
    let candidates: Vec<Axes> = if run.axes.setup_capped && run.axes.prefix == CatalogPrefix::None {
        std::iter::once(CatalogPrefix::None)
            .chain((1..=digit_range_levels(baseline)).map(CatalogPrefix::DigitRange))
            .map(|prefix| Axes { prefix, ..run.axes })
            .collect()
    } else {
        vec![run.axes]
    };
    let mut chosen: Option<(Model, Searched)> = None;
    let mut tried = Vec::new();
    for axes in candidates {
        let model = build_model(baseline, axes)?;
        let mut searched = Search {
            model: &model,
            objective: run.objective,
            grid: run.grid,
            deadline,
            threads,
        }
        .run(&root_sources(baseline, &axes)?);
        // The search holds its own levels to the caps; the kept catalog levels are fixed, so
        // only the whole schedule's setup shows whether a prefix meets them.
        let capped = model.setup_cap.is_some()
            || model.setup_fields_cap.is_some()
            || axes.verifier_cap.is_some();
        if let (true, Some(plan)) = (capped, &searched.plan) {
            let account = setup::plan(baseline, &model, plan)?;
            let within = model
                .setup_cap
                .is_none_or(|cap| account.first_direct_capacity <= cap)
                && model
                    .setup_fields_cap
                    .is_none_or(|cap| account.setup_fields <= cap)
                && match axes.verifier_cap {
                    None => true,
                    Some(VerifierCap::ScanTotal) => {
                        account.scans.iter().sum::<usize>() <= baseline.setup.scans.iter().sum()
                    }
                    Some(VerifierCap::Resident) => {
                        account.verifier_reused() <= baseline.setup.verifier_reused()
                    }
                };
            if !within {
                searched.plan = None;
            }
        }
        tried.push(format!(
            "{:?}: {}",
            axes.prefix,
            searched
                .plan
                .as_ref()
                .map_or("no schedule".to_string(), |plan| plan.bytes().to_string())
        ));
        let better = match (&chosen, &searched.plan) {
            (None, _) => true,
            (Some((_, best)), Some(plan)) => best
                .plan
                .as_ref()
                .is_none_or(|best| plan.bytes() < best.bytes()),
            (Some(_), None) => false,
        };
        if better {
            chosen = Some((model, searched));
        }
    }
    let (
        model,
        Searched {
            plan,
            kept,
            timed_out,
            phases,
        },
    ) = chosen.ok_or("no candidate prefix")?;
    let axes = model.axes;
    let searched = started.elapsed();
    let mut cache = ProjectionCache::new(model.field.modulus);
    if let (Some(plan), Ok(directory)) = (&plan, std::env::var("STUDY_JSON_DIR")) {
        let meta = json::RowMeta {
            row: run.group,
            label: match definition(run.group) {
                Some(definition) => format!("{definition} | {}", axes.label()),
                None => axes.label(),
            },
            provable: Some(axes.caps != Caps::Typical),
            status: status(run.group),
        };
        json::write_atomic(
            &std::path::Path::new(&directory).join(format!(
                "{}.{}.json",
                baseline.case.label(),
                run.group
            )),
            &json::plan_row(&meta, baseline, &model, &mut cache, plan),
        )?;
    }
    let mut text = format!(
        "### {} | {} | {} | objective bytes + {}*cells + {}*ms | grid {}x{} slack {}{} | kept {:?} | search {:.1}s (terminals {:.1}s, expansion {:.1}s, dominance {:.1}s; {} levels priced) | {:.1}s\n{}\n",
        baseline.case.label(),
        run.group,
        axes.label(),
        run.objective.bytes_per_cell,
        run.objective.bytes_per_ms,
        run.grid.cells_per_octave,
        run.grid.energy_per_octave,
        run.grid.cost_slack,
        if run.grid.untied_opening_basis {
            " untied opening basis"
        } else {
            ""
        },
        kept,
        searched.as_secs_f64(),
        phases.terminals.as_secs_f64(),
        phases.expansion.as_secs_f64(),
        phases.dominance.as_secs_f64(),
        phases.levels_priced,
        started.elapsed().as_secs_f64(),
        if timed_out {
            "not run: the row passed its time cap (STUDY_ROW_SECONDS)".to_string()
        } else {
            report::summary(baseline, plan.as_ref())
        },
    );
    if tried.len() > 1 {
        text.push_str(&format!("prefixes tried | {}\n", tried.join(" | ")));
    }
    if let Some(plan) = &plan {
        text.push_str(&match setup::plan(baseline, &model, plan) {
            Ok(account) => format!(
                "setup | {} | baseline {}\n",
                account.label(),
                baseline.setup.label()
            ),
            Err(error) => format!("setup | error: {error}\n"),
        });
        text.push_str(&report::plan(baseline, &model, plan));
    }
    eprintln!("{text}");
    Ok(Outcome { plan, text })
}

/// Print the root folds of `axes` with the smallest first-direct setup capacity.
fn setup_floor(baseline: &Baseline, axes: Axes) -> Result<(), StudyError> {
    let model = build_model(baseline, axes)?;
    let search = Search {
        model: &model,
        objective: Objective::BYTES,
        grid: Grid::for_axes(&axes),
        deadline: None,
        threads: 1,
    };
    let mut cache = ProjectionCache::new(model.field.modulus);
    let mut found: Vec<(usize, String)> = Vec::new();
    for root in root_sources(baseline, &axes)? {
        let state = search::State::after(root.witness, &[]);
        search.for_each_level(&mut cache, 0, &state, |level| {
            let shape = setup::LevelShape {
                d_a: level.geometry.d_a,
                d_b: level.d_b,
                d_d: level.d_d,
                n_a: level.n_a,
                n_b: level.n_b,
                n_d: level.n_d,
                positions: level.geometry.positions,
                commit_digits: root.witness.commit_digits,
                blocks: level.blocks,
                slices: 1,
                digits_t: level.digits_t,
                digits_e: level.digits_e,
                subring: level.geometry.subring,
                compressed: level.compressed,
            };
            let best = model
                .slice_options(0, &shape)
                .into_iter()
                .map(|(slices, active)| (active, slices))
                .min();
            if let Some((active, slices)) = best {
                found.push((
                    active,
                    format!(
                        "2^{:.2} | dA {} sub {:?} pos {} blocks {} digits {} | nA {} nB {} nD {} slices {} | t digits {} e digits {} | A coll 2^{:.1} | bytes {}",
                        (active as f64).log2(),
                        level.geometry.d_a,
                        level.geometry.subring,
                        level.geometry.positions,
                        level.blocks,
                        root.witness.commit_digits,
                        level.n_a,
                        level.n_b,
                        level.n_d,
                        slices,
                        level.digits_t,
                        level.digits_e,
                        level.log2_a_collision,
                        level.bytes(),
                    ),
                ));
            }
        });
    }
    found.sort_by_key(|(active, _)| *active);
    found.dedup_by(|a, b| a.1 == b.1);
    println!(
        "## setup floor {} ({} root folds; baseline first-direct 2^{:.0})",
        baseline.case.label(),
        found.len(),
        (baseline.setup.first_direct_capacity as f64).log2()
    );
    for (_, line) in found.iter().take(12) {
        println!("{line}");
    }
    Ok(())
}

fn execute_all(baselines: &[Baseline], runs: &[Run]) -> Result<Vec<Outcome>, StudyError> {
    let threads = std::env::var("STUDY_THREADS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(3);
    let next = AtomicUsize::new(0);
    let outcomes: Mutex<Vec<Option<Result<Outcome, String>>>> =
        Mutex::new(runs.iter().map(|_| None).collect());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| loop {
                let index = next.fetch_add(1, Ordering::Relaxed);
                let Some(run) = runs.get(index) else {
                    break;
                };
                let outcome = execute(&baselines[run.case], run).map_err(|error| error.to_string());
                if let Ok(mut slots) = outcomes.lock() {
                    slots[index] = Some(outcome);
                }
            });
        }
    });
    outcomes
        .into_inner()
        .map_err(|_| "a study worker panicked")?
        .into_iter()
        .map(|slot| slot.ok_or("missing outcome")?.map_err(StudyError::from))
        .collect()
}

/// Row A of the waterfall, `specs/projected-l2-norm-check.md` as written: worst-case caps
/// with the scalar shift on the `z` planes only, the code's filters under the rank rule,
/// 8-bit cells with every honest cell and the fold accumulator proved to fit, the
/// terminal's i16 fit proved, and deterministic coefficient bounds.
fn spec_as_written() -> Axes {
    let coefficients = CoefficientBound::Deterministic;
    Axes {
        caps: Caps::Shifted {
            markov: coefficients.markov(),
            fields: false,
        },
        opnorm: OpNorm::Code,
        z_route: None,
        root: RootPin::InnerBasisNoShift,
        cells: CellCap::I8,
        storage: Storage::Proved,
        coefficients,
        prefix: CatalogPrefix::None,
        terminal_escape: false,
        outer_ring_32: false,
        rice_searched: false,
        level0_e_shift: false,
        i16_cells_only: false,
        setup_capped: false,
        verifier_cap: None,
        root_ring_1024: false,
        root_basis_searched: false,
        catalog_shapes: false,
        planner_offers: false,
    }
}

/// Row A, then one lever at a time and cumulatively (except `+4`, see `definition`), then
/// the heuristic typical axis at `+5`'s settings.
fn waterfall() -> Vec<(&'static str, Axes)> {
    let spec = spec_as_written();
    let wide_cells = Axes {
        cells: CellCap::I16,
        ..spec
    };
    let fallback = Axes {
        storage: Storage::Fallback,
        ..wide_cells
    };
    let escape = Axes {
        terminal_escape: true,
        ..fallback
    };
    let field_shift = Axes {
        caps: Caps::Shifted {
            markov: spec.coefficients.markov(),
            fields: true,
        },
        ..escape
    };
    let root_shift = Axes {
        root: RootPin::InnerBasis,
        ..field_shift
    };
    // The root shift (+4) is not in the stack: +5 builds on +3, and +4 stays an
    // alternative beside it.
    let filtered = Axes {
        opnorm: OpNorm::Planned,
        ..field_shift
    };
    let small_outer = Axes {
        outer_ring_32: true,
        ..filtered
    };
    let typical = Axes {
        caps: Caps::Typical,
        coefficients: CoefficientBound::Deterministic,
        terminal_escape: false,
        ..filtered
    };
    vec![
        ("A", spec),
        ("A-i16", wide_cells),
        ("+1", fallback),
        ("+2", escape),
        ("+3", field_shift),
        ("+4", root_shift),
        ("+5", filtered),
        ("+6", small_outer),
        (
            "+6+root",
            Axes {
                root: RootPin::InnerBasis,
                ..small_outer
            },
        ),
        (
            "+7",
            Axes {
                rice_searched: true,
                ..small_outer
            },
        ),
        (
            "+7+e0",
            Axes {
                rice_searched: true,
                level0_e_shift: true,
                ..small_outer
            },
        ),
        (
            "+5-no-i32",
            Axes {
                i16_cells_only: true,
                ..filtered
            },
        ),
        (
            "+6-no-i32",
            Axes {
                i16_cells_only: true,
                ..small_outer
            },
        ),
        (
            "+7-no-i32",
            Axes {
                rice_searched: true,
                i16_cells_only: true,
                ..small_outer
            },
        ),
        (
            "+7+e0-no-i32",
            Axes {
                rice_searched: true,
                level0_e_shift: true,
                i16_cells_only: true,
                ..small_outer
            },
        ),
        (
            "A+6",
            Axes {
                outer_ring_32: true,
                ..spec
            },
        ),
        (
            "recommended+6",
            Axes {
                outer_ring_32: true,
                ..fallback
            },
        ),
        ("typical", typical),
    ]
}

/// How a waterfall row is built from the others, where that is not "the previous row plus
/// one lever".
fn definition(group: &str) -> Option<&'static str> {
    match group {
        "+4" => Some("+4 = +3 + root shift (alternative; not adopted, not in +5/+6)"),
        "A+2" => Some("A+2 = A + terminal width as a schedule constant"),
        _ if group.starts_with("A-kept") || group.starts_with("+7-kept") => Some(
            "the row before -kept with the catalog's first k digit-range levels kept as shipped",
        ),
        "+5" => Some("+5 = +3 + evaluation-trace 256/512 filters (root unshifted)"),
        "+6" => Some("+6 = +5 + B,D ring 32"),
        "+6+root" => Some("+6+root = +6 + root shift (ablation)"),
        "+7" => Some("+7 = +6 + terminal Rice width k* = argmin P(k)"),
        "+7+e0" => Some("+7+e0 = +7 + fixed-lift shift of level 0's e-hat"),
        "A-capped" | "+7-capped" => Some(
            "the row's cheapest schedule with first-direct setup capacity and setup prefix at most the baseline's: a searched root (B slices, a ring-1024 root A and production's root inner bases allowed) or the catalog's first k digit-range levels kept",
        ),
        "+7-capped-proved" => Some("+7-capped without +1: every stored cell proved to fit"),
        "+7-capped-code-filters" => Some(
            "+7-capped without +5: no evaluation-trace filter at 256 or 512",
        ),
        "+7-capped-kept1" => Some("+7-capped with the catalog's root kept as shipped"),
        "+7-capped-planner-kept1" => Some(
            "+7-capped-planner with the catalog's root kept as shipped",
        ),
        "+7-capped-planner" => Some(
            "+7-capped with every level limited to the production planner's offers: digit bases at most 2^8 and its every-level response digits",
        ),
        "+7-capped-planner-scan" => Some(
            "+7-capped-planner with the verifier's setup scan total at most the baseline's",
        ),
        "+7-capped-scan" => Some(
            "+7-capped with the verifier's setup scan total at most the baseline's",
        ),
        "+7-capped-resident" => Some(
            "+7-capped with the verifier's resident setup prefix at most the baseline's",
        ),
        "A-catalog-shapes" => Some(
            "A at the catalog's shapes level by level, the catalog's root kept as shipped",
        ),
        "+5-no-i32" | "+6-no-i32" | "+7-no-i32" | "+7+e0-no-i32" => {
            Some("the row without -no-i32, every recursive witness in I16 cells")
        }
        _ => None,
    }
}

/// Standing of a row's levers: the JSON `status` field.
fn status(group: &str) -> &'static str {
    match group {
        "A" | "A-i16" | "A-grid2" | "A-untied" | "A-packed-kept" | "A-capped"
        | "A-catalog-shapes" => "spec",
        _ if group.starts_with("A-kept") => "spec",
        _ if group.starts_with("+7-kept") => "adopted",
        "+1" | "+1-grid2" | "+2" | "+3" | "+5" | "+5-grid2" | "+6" | "+7" | "+7-capped"
        | "+5-no-i32" | "+6-no-i32" | "+7-no-i32" | "recommended" => "adopted",
        "typical" | "typical-i8" => "heuristic",
        "+4" => "not-adopted",
        "+6+root" | "+7-capped-proved" | "+7-capped-code-filters" => "ablation",
        "+7-capped-scan"
        | "+7-capped-resident"
        | "+7-capped-kept1"
        | "+7-capped-planner"
        | "+7-capped-planner-kept1"
        | "+7-capped-planner-scan" => "sensitivity",
        "+7+e0" | "+6-untied" | "+5-packed-kept" | "A+6" | "recommended+6" => "proposed",
        _ => "sensitivity",
    }
}

/// Rows keeping the catalog's first `k` digit-range levels, `k = 1, 2, ...`.
const A_KEPT: [&str; 6] = [
    "A-kept1", "A-kept2", "A-kept3", "A-kept4", "A-kept5", "A-kept6",
];
const RECOMMENDED_KEPT: [&str; 6] = [
    "+7-kept1", "+7-kept2", "+7-kept3", "+7-kept4", "+7-kept5", "+7-kept6",
];

/// Every run of one case, which keeps at most `kept_max` catalog levels. `study` runs the
/// waterfall unless `STUDY_GROUP` names groups.
fn study_runs(case: usize, kept_max: usize) -> Vec<Run> {
    let mut runs = Vec::new();
    let mut push = |group: &'static str, axes: Axes, refine: fn(Grid) -> Grid| {
        runs.push(Run {
            case,
            axes,
            objective: Objective::BYTES,
            grid: refine(Grid::for_axes(&axes)),
            group,
        });
    };
    let steps = waterfall();
    let step = |name: &str| {
        steps
            .iter()
            .find(|(step, _)| *step == name)
            .map(|(_, axes)| *axes)
    };
    for &(name, axes) in &steps {
        push(name, axes, identity);
    }
    let (Some(spec), Some(field_shift), Some(all)) = (step("A"), step("+3"), step("+5")) else {
        return runs;
    };
    // Search checks: a grid twice as fine with half the slack, and the opening digit base
    // searched apart from the inner-image one.
    push("A-grid2", spec, Grid::doubled);
    // Setup: the root's first-direct capacity capped at the baseline's, with B slices and
    // a ring-1024 root A available to meet it; and A at the catalog's exact shapes.
    let capped = |axes: Axes| Axes {
        setup_capped: true,
        root_ring_1024: true,
        root_basis_searched: true,
        ..axes
    };
    push("A-capped", capped(spec), identity);
    if let Some(stack) = step("+7") {
        push("+7-capped", capped(stack), identity);
        // The capped stack without +1, and without +5's filters: the levers' marginal
        // bytes at the top of the capped stack.
        push(
            "+7-capped-proved",
            Axes {
                storage: Storage::Proved,
                ..capped(stack)
            },
            identity,
        );
        push(
            "+7-capped-code-filters",
            Axes {
                opnorm: OpNorm::Code,
                ..capped(stack)
            },
            identity,
        );
        // The capped stack with the catalog's root kept as shipped, and with a searched
        // projected-L2 root and levels limited to the production planner's offers.
        push(
            "+7-capped-kept1",
            Axes {
                prefix: CatalogPrefix::DigitRange(1),
                ..capped(stack)
            },
            identity,
        );
        push(
            "+7-capped-planner",
            Axes {
                planner_offers: true,
                ..capped(stack)
            },
            identity,
        );
        push(
            "+7-capped-planner-kept1",
            Axes {
                prefix: CatalogPrefix::DigitRange(1),
                planner_offers: true,
                ..capped(stack)
            },
            identity,
        );
        // What holding the verifier's setup reads at the catalog's costs.
        push(
            "+7-capped-scan",
            Axes {
                verifier_cap: Some(VerifierCap::ScanTotal),
                ..capped(stack)
            },
            identity,
        );
        push(
            "+7-capped-resident",
            Axes {
                verifier_cap: Some(VerifierCap::Resident),
                ..capped(stack)
            },
            identity,
        );
        push(
            "+7-capped-planner-scan",
            Axes {
                planner_offers: true,
                verifier_cap: Some(VerifierCap::ScanTotal),
                ..capped(stack)
            },
            identity,
        );
    }
    // The catalog's root is kept as shipped: its A collision exceeds the Euclidean
    // table's largest bucket, so no projected-L2 root has the catalog's shape.
    push(
        "A-catalog-shapes",
        Axes {
            catalog_shapes: true,
            prefix: CatalogPrefix::DigitRange(1),
            ..spec
        },
        identity,
    );
    if let Some(decoupled) = step("+1") {
        push("+1-grid2", decoupled, Grid::doubled);
    }
    push("+5-grid2", all, Grid::doubled);
    push("A-untied", spec, |grid| Grid {
        untied_opening_basis: true,
        ..grid
    });
    if let Some(stack) = step("+6") {
        push("+6-untied", stack, |grid| Grid {
            untied_opening_basis: true,
            ..grid
        });
    }
    push(
        "typical-i8",
        Axes {
            cells: CellCap::I8,
            storage: Storage::Proved,
            ..step("typical").unwrap_or(all)
        },
        identity,
    );
    let tail = CoefficientBound::per_proof(PROOF_FAILURE_BITS);
    let CoefficientBound::Tail {
        level_failure_log2, ..
    } = tail
    else {
        return runs;
    };
    // The tail-bounded cell rule (`rows-tail/`), at A, +3 and +5.
    for (group, axes) in [("A-tail", spec), ("+3-tail", field_shift), ("+5-tail", all)] {
        let caps = Caps::Shifted {
            markov: tail.markov(),
            fields: matches!(axes.caps, Caps::Shifted { fields: true, .. }),
        };
        push(
            group,
            Axes {
                caps,
                coefficients: tail,
                ..axes
            },
            identity,
        );
    }
    let shipped = CoefficientBound::Tail {
        level_failure_log2: f64::from(FOLD_RESPONSE_ATTEMPTS) * (1.0 / SHIPPED_MARKOV).log2(),
        filter_by_symmetry: false,
    };
    let by_symmetry = CoefficientBound::Tail {
        level_failure_log2,
        filter_by_symmetry: true,
    };
    for (group, coefficients) in [("tail-level", shipped), ("tail-symmetry", by_symmetry)] {
        let caps = Caps::Shifted {
            markov: coefficients.markov(),
            fields: true,
        };
        push(
            group,
            Axes {
                caps,
                coefficients,
                ..all
            },
            identity,
        );
    }
    for (group, root) in [
        ("root-setup-random", RootPin::InnerBasisSetupRandom),
        ("root-frozen", RootPin::Frozen),
    ] {
        push(
            group,
            Axes {
                root,
                ..field_shift
            },
            identity,
        );
    }
    for (group, route) in [
        ("z-direct", ZRoute::Direct),
        ("z-triangle", ZRoute::Triangle),
    ] {
        let z_route = Some(route);
        push(group, Axes { z_route, ..all }, identity);
    }
    let prefix = CatalogPrefix::PackedLevels;
    push("A-packed-kept", Axes { prefix, ..spec }, identity);
    push("+5-packed-kept", Axes { prefix, ..all }, identity);
    // Per-level opt-in: the catalog's first `k` digit-range levels kept, projected L2 after.
    if let Some(recommended) = step("+7") {
        for (k, (spec_group, recommended_group)) in
            (1..=kept_max).zip(A_KEPT.into_iter().zip(RECOMMENDED_KEPT))
        {
            let prefix = CatalogPrefix::DigitRange(k);
            push(spec_group, Axes { prefix, ..spec }, identity);
            push(
                recommended_group,
                Axes {
                    prefix,
                    ..recommended
                },
                identity,
            );
        }
    }
    push(
        "A+2",
        Axes {
            terminal_escape: true,
            ..spec
        },
        identity,
    );
    runs
}

/// Per level of the cheapest tail-bounded run: the enforced `|z|^2` cap of the rigorous
/// chain beside the expected `|z|^2` of the honest witness on the same schedule (replayed
/// on the typical axis), and the coefficient bound the tail gives against the worst case.
fn print_slack(baseline: &Baseline, runs: &[Run], outcomes: &[Outcome]) -> Result<(), StudyError> {
    let Some((run, plan)) = runs
        .iter()
        .zip(outcomes)
        .filter(|(run, _)| run.axes.coefficients != CoefficientBound::Deterministic)
        .filter_map(|(run, outcome)| Some((run, outcome.plan.as_ref()?)))
        .min_by_key(|(_, plan)| plan.bytes())
    else {
        return Ok(());
    };
    let rigorous = build_model(baseline, run.axes)?;
    let typical = build_model(
        baseline,
        Axes {
            caps: Caps::Typical,
            coefficients: CoefficientBound::Deterministic,
            ..run.axes
        },
    )?;
    let root = plan.root.witness;
    let Some(typical_root) = root_sources(baseline, &typical.axes)?
        .into_iter()
        .find(|source| source.inner_log_basis == plan.root.inner_log_basis)
        .map(|source| source.witness)
    else {
        return Ok(());
    };
    let mut cache = ProjectionCache::new(rigorous.field.modulus);
    let sources = rigorous.replay(&mut cache, &root, &plan.levels);
    let expected = typical.replay(&mut cache, &typical_root, &plan.levels);
    let (Some(sources), Some(expected)) = (sources, expected) else {
        println!(
            "## slack {}: the schedule does not replay",
            baseline.case.label()
        );
        return Ok(());
    };
    let CoefficientBound::Tail {
        level_failure_log2, ..
    } = run.axes.coefficients
    else {
        return Ok(());
    };
    println!(
        "## slack {} | {} | {} B | per-attempt success required {:.5}, Markov leaves {:.5}",
        baseline.case.label(),
        run.axes.label(),
        plan.bytes(),
        CoefficientBound::required_success(level_failure_log2),
        1.0 - 1.0 / run.axes.caps.response_margin(),
    );
    println!(
        "lvl | log2 enforced |z|^2 cap | log2 typical E|z|^2 | slack bits | log2 |s|inf | log2 worst coef | log2 tail coef | tau/sqrt(V) | tail share"
    );
    let terminal = &plan.terminal;
    let rows = plan
        .levels
        .iter()
        .map(|level| {
            (
                level.family,
                level.blocks,
                level.geometry.positions * level.geometry.d_a,
                level.response.response_cap.log2(),
            )
        })
        .chain(std::iter::once((
            terminal.family,
            terminal.blocks,
            terminal.positions * terminal.d_a,
            terminal.log2_response_cap,
        )));
    for (index, ((family, blocks, ring_cells, log2_cap), (source, typical_source))) in
        rows.zip(sources.iter().zip(&expected)).enumerate()
    {
        let coefficients = ring_cells * source.commit_digits;
        let tail = rigorous.coefficient_tail(&family, blocks, source.cell_bound, coefficients);
        let log2_expected = (family.kappa2_sq * typical_source.energy).log2();
        println!(
            "{} | {log2_cap:.2} | {log2_expected:.2} | {:.2} | {:.2} | {:.2} | {} | {} | {}",
            if index == plan.levels.len() {
                "T".to_string()
            } else {
                format!("L{index}")
            },
            log2_cap - log2_expected,
            source.cell_bound.log2(),
            tail.worst.log2(),
            tail.tail
                .map_or("-".into(), |tau| format!("{:.2}", tau.log2())),
            tail.multiplier
                .map_or("-".into(), |multiplier| format!("{multiplier:.2}")),
            tail.share.map_or("-".into(), |share| format!("{share:.5}")),
        );
    }
    Ok(())
}

fn study(baselines: &[Baseline], selected: &[usize]) -> Result<(), StudyError> {
    let groups: Option<Vec<String>> = std::env::var("STUDY_GROUP")
        .ok()
        .map(|groups| groups.split(',').map(str::to_string).collect());
    let steps: Vec<&str> = waterfall().into_iter().map(|(step, _)| step).collect();
    for &case in selected {
        let baseline = &baselines[case];
        let runs: Vec<Run> = study_runs(case, digit_range_levels(baseline))
            .into_iter()
            .filter(|run| match &groups {
                Some(groups) => groups.iter().any(|group| group == run.group),
                None => steps.contains(&run.group),
            })
            .collect();
        let outcomes = execute_all(baselines, &runs)?;
        println!("## results {}", baseline.case.label());
        for (run, outcome) in runs.iter().zip(&outcomes) {
            println!(
                "{} | {} | grid {}x{} slack {}{} | {}",
                run.group,
                run.axes.label(),
                run.grid.cells_per_octave,
                run.grid.energy_per_octave,
                run.grid.cost_slack,
                if run.grid.untied_opening_basis {
                    " untied opening basis"
                } else {
                    ""
                },
                report::summary(baseline, outcome.plan.as_ref())
            );
        }
        print_slack(baseline, &runs, &outcomes)?;
        println!("## details {}", baseline.case.label());
        for outcome in &outcomes {
            println!("{}", outcome.text);
        }
    }
    Ok(())
}

fn main() -> Result<(), StudyError> {
    let mut arguments = std::env::args().skip(1);
    let mode = arguments.next().unwrap_or_else(|| "study".to_string());
    let case_filter = arguments.next();
    if mode == "setup-score" {
        return setup::score(&case_filter.ok_or("setup-score needs a shapes file")?);
    }
    let cases: Vec<Case> = match &case_filter {
        Some(label) => vec![label.parse()?],
        None => DEFAULT_CASES.to_vec(),
    };
    let baselines = cases
        .into_iter()
        .map(baseline::load)
        .collect::<Result<Vec<_>, _>>()?;
    let selected: Vec<usize> = (0..baselines.len()).collect();
    match mode.as_str() {
        "baseline" => {
            for &case in &selected {
                baseline::print(&baselines[case]);
            }
        }
        "tables" => {
            sis::SisTable::build(AkitaModulusProfileId::Q128Offset6A23801F).print("128-bit field");
            sis::SisTable::build(AkitaModulusProfileId::Q64Offset59).print("64-bit field");
            proj::print_table("128-bit field", Q128_MODULUS);
            proj::print_table("64-bit field", Q64_MODULUS);
        }
        "calibrate" => {
            for &case in &selected {
                calibrate::print(&baselines[case], &calibrate::field_model(&baselines[case])?)?;
            }
        }
        "probe" => {
            // `probe <case> [waterfall step] [kept] [cells-per-octave energy-per-octave
            // cost-slack cell-bound-per-octave]`
            let mut axes = spec_as_written();
            let mut knobs: Vec<f64> = Vec::new();
            for argument in arguments {
                if let Some((_, step)) = waterfall().into_iter().find(|(step, _)| *step == argument)
                {
                    axes = step;
                } else if argument == "kept" {
                    axes.prefix = CatalogPrefix::PackedLevels;
                } else {
                    knobs.push(argument.parse()?);
                }
            }
            let mut grid = Grid::for_axes(&axes);
            if let [cells, energy, slack, cell_bound] = knobs[..] {
                grid.cells_per_octave = cells;
                grid.energy_per_octave = energy;
                grid.cost_slack = slack;
                grid.cell_bound_per_octave = cell_bound;
            }
            for &case in &selected {
                let run = Run {
                    case,
                    axes,
                    objective: Objective::BYTES,
                    grid,
                    group: "probe",
                };
                println!("{}", execute(&baselines[case], &run)?.text);
            }
        }
        "study" => study(&baselines, &selected)?,
        "setup-floor" => {
            let step = arguments.next().unwrap_or_else(|| "A-capped".to_string());
            let axes = study_runs(0, 0)
                .into_iter()
                .find(|run| run.group == step)
                .map(|run| run.axes)
                .ok_or_else(|| format!("unknown row {step}"))?;
            for &case in &selected {
                setup_floor(
                    &baselines[case],
                    Axes {
                        setup_capped: false,
                        ..axes
                    },
                )?;
            }
        }
        "pool-check" => {
            let &[case, ..] = &selected[..] else {
                return Err("pool-check needs a case".into());
            };
            let model = build_model(&baselines[case], spec_as_written())?;
            print!("{}", pool::check(model.attempt_slack(MAX_GRINDS)));
        }
        "terminal-sweep" => {
            // `terminal-sweep <case> <waterfall step> <output.json> <level spec>...`, level
            // specs as `sweep::LevelSpec` documents.
            let (Some(step), Some(output)) = (arguments.next(), arguments.next()) else {
                return Err("terminal-sweep needs a waterfall step and an output path".into());
            };
            let axes = waterfall()
                .into_iter()
                .find(|(name, _)| *name == step)
                .map(|(_, axes)| axes)
                .ok_or_else(|| format!("no waterfall step `{step}`"))?;
            let specs: Vec<String> = arguments.collect();
            let &[case] = &selected[..] else {
                return Err("terminal-sweep needs exactly one case".into());
            };
            let baseline = &baselines[case];
            let model = build_model(baseline, axes)?;
            let search = Search {
                model: &model,
                objective: Objective::BYTES,
                grid: Grid::for_axes(&axes),
                deadline: None,
                threads: 1,
            };
            let roots = root_sources(baseline, &axes)?;
            let root = roots.first().ok_or("no root source")?;
            let sweep = sweep::terminal_sweep(
                &search,
                &root.witness,
                &specs,
                vec![
                    ("case", format!("{:?}", baseline.case.label())),
                    ("schedule_row", format!("{step:?}")),
                    ("label", format!("{:?}", axes.label())),
                ],
            )?;
            json::write_atomic(std::path::Path::new(&output), &sweep)?;
        }
        "json-catalog" => {
            let directory = std::env::var("STUDY_JSON_DIR")?;
            for &case in &selected {
                let baseline = &baselines[case];
                json::write_atomic(
                    &std::path::Path::new(&directory).join(format!(
                        "{}.{}.json",
                        baseline.case.label(),
                        json::catalog_row_name(baseline)
                    )),
                    &json::catalog_row(baseline),
                )?;
            }
        }
        other => return Err(format!("unknown mode {other}").into()),
    }
    Ok(())
}
