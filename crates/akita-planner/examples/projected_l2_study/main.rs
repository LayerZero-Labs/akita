//! Offline parameter study for the projected L2 norm check
//! (`specs/projected-l2-norm-check.md`): proof bytes, next-witness cells, projections and
//! sumchecks of fold schedules searched under that mode, beside the catalog schedules.
//!
//! ```text
//! cargo run --release -p akita-planner --features catalog-security \
//!     --example projected_l2_study -- [baseline|tables|calibrate|study|probe] [case label]
//! ```

mod baseline;
mod calibrate;
mod model;
mod proj;
mod report;
mod search;
mod sis;
mod tail;

use std::error::Error;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use akita_params::FOLD_RESPONSE_ATTEMPTS;
use akita_projection::{Q128_MODULUS, Q64_MODULUS};
use akita_sis_estimator::akita::AkitaModulusProfileId;

use baseline::{Baseline, BaselineLevel};
use model::{
    Axes, Caps, CellCap, FrozenRoot, Geometry, KeptPrefix, Model, OpNorm, RootPin, Witness, ZRoute,
    SHIPPED_MARKOV,
};
use proj::ProjectionCache;
use search::{root_log_bases, Grid, Objective, Plan, Search};
use tail::CoefficientBound;

type StudyError = Box<dyn Error>;

const CELL_CAPS: [CellCap; 3] = [CellCap::TODAY, CellCap::I16, CellCap::I32];

fn build_model(baseline: &Baseline, axes: Axes) -> Result<Model, StudyError> {
    let field = calibrate::field_model(baseline)?;
    let sis = sis::SisTable::build(field.estimator_profile);
    let root = &baseline.levels[0];
    let frozen_root = (axes.root == RootPin::Frozen && axes.packed_in_mode).then_some(FrozenRoot {
        geometry: Geometry {
            d_a: root.d_a,
            subring: root.subring,
            positions: root.positions_per_block,
        },
        n_a: root.n_a,
        n_b: root.n_b,
        d_b: root.d_b,
        slices: root.outer_slices,
        log_basis_t: root.outer_log_basis,
        range_proof_bytes: root.stage1_bytes + root.stage1_nonce_bytes,
    });
    let prefix = (!axes.packed_in_mode).then(|| {
        let kept = &baseline.levels[..packed_levels(baseline)];
        KeptPrefix {
            levels: kept.len(),
            bytes: kept.iter().map(BaselineLevel::total_bytes).sum::<usize>()
                - kept.last().map_or(0, |level| level.next_payload_bytes),
            cells: kept.iter().map(|level| level.output_len).sum(),
        }
    });
    Ok(Model {
        prefix,
        field,
        sis,
        axes,
        frozen_root,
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

fn root_sources(baseline: &Baseline, axes: &Axes) -> Vec<Witness> {
    let kept = packed_levels(baseline);
    if let Some(last) = kept.checked_sub(1).filter(|_| !axes.packed_in_mode) {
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
        return vec![Witness {
            cells: last.output_len,
            energy,
            cell_bound: f64::from(last.open_log_basis.max(last.outer_log_basis)).exp2() / 2.0,
            commit_digits: 1,
            rounds: last.rounds,
        }];
    }
    let cells = 1usize << baseline.case.num_vars;
    let shipped = &baseline.levels[0];
    if baseline.case.one_hot() {
        return vec![Witness {
            cells,
            energy: calibrate::root_energy(baseline, axes.caps, 1, 1),
            cell_bound: 1.0,
            commit_digits: 1,
            rounds: 0,
        }];
    }
    // The source digits are fixed at commitment time: their shift is part of the root
    // commitment, or absent when the root commitment carries none.
    let caps = if axes.root.unshifted() {
        axes.caps.without_shift()
    } else {
        axes.caps
    };
    root_log_bases(axes.root, shipped.inner_log_basis)
        .into_iter()
        .map(|log_basis| {
            let digits = baseline.field_bits.div_ceil(log_basis) as usize;
            Witness {
                cells,
                energy: calibrate::root_energy(baseline, caps, log_basis, digits),
                cell_bound: caps.field_cell_bound(baseline.field_bits, log_basis),
                commit_digits: digits,
                rounds: 0,
            }
        })
        .collect()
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
    let model = build_model(baseline, run.axes)?;
    let search = Search {
        model: &model,
        objective: run.objective,
        grid: run.grid,
    };
    let (plan, kept) = search.run(&root_sources(baseline, &run.axes));
    let mut text = format!(
        "### {} | {} | {} | objective bytes + {}*cells + {}*ms | grid {}x{} slack {}{} | kept {:?} | {:.1}s\n{}\n",
        baseline.case.label,
        run.group,
        run.axes.label(),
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
        started.elapsed().as_secs_f64(),
        report::summary(baseline, plan.as_ref()),
    );
    if let Some(plan) = &plan {
        text.push_str(&report::plan(baseline, &model, plan));
    }
    eprintln!("{text}");
    Ok(Outcome { plan, text })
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

fn reference(cells: CellCap) -> Axes {
    Axes {
        caps: Caps::Typical,
        opnorm: OpNorm::Planned,
        z_route: None,
        root: RootPin::InnerBasis,
        cells,
        bucketed: false,
        coefficients: CoefficientBound::Deterministic,
        packed_in_mode: true,
        terminal_i16: false,
    }
}

const SHIFTED: Caps = Caps::Shifted {
    markov: SHIPPED_MARKOV,
};

/// Honest-prover failure per proof that the rigorous coefficient tail is built for.
const PROOF_FAILURE_BITS: f64 = 128.0;

/// Provable+shift with the response coefficients bounded by their tail for the per-proof
/// target: the rigorous axis of the study.
fn rigorous(cells: CellCap) -> Axes {
    let coefficients = CoefficientBound::per_proof(PROOF_FAILURE_BITS);
    Axes {
        caps: Caps::Shifted {
            markov: coefficients.markov(),
        },
        coefficients,
        ..reference(cells)
    }
}

fn study_runs(case: usize) -> Vec<Run> {
    let mut runs = Vec::new();
    let mut push = |group: &'static str, axes: Axes, objective: Objective| {
        runs.push(Run {
            case,
            axes,
            objective,
            grid: Grid::DEFAULT,
            group,
        });
    };
    for cells in CELL_CAPS {
        let shifted = Axes {
            caps: SHIFTED,
            ..reference(cells)
        };
        for axes in [reference(cells), shifted, rigorous(cells)] {
            push("core", axes, Objective::BYTES);
        }
    }
    let base = rigorous(CellCap::TODAY);
    let CoefficientBound::Tail {
        level_failure_log2, ..
    } = base.coefficients
    else {
        return runs;
    };
    let today = CoefficientBound::Tail {
        level_failure_log2: f64::from(FOLD_RESPONSE_ATTEMPTS) * (1.0 / SHIPPED_MARKOV).log2(),
        filter_by_symmetry: false,
    };
    let by_symmetry = CoefficientBound::Tail {
        level_failure_log2,
        filter_by_symmetry: true,
    };
    for coefficients in [today, by_symmetry] {
        let caps = Caps::Shifted {
            markov: coefficients.markov(),
        };
        push(
            "tail",
            Axes {
                caps,
                coefficients,
                ..base
            },
            Objective::BYTES,
        );
    }
    let caps = Caps::Provable {
        markov: SHIPPED_MARKOV,
    };
    push(
        "caps",
        Axes {
            caps,
            ..reference(CellCap::TODAY)
        },
        Objective::BYTES,
    );
    let opnorm = OpNorm::Research;
    push("operator-norm", Axes { opnorm, ..base }, Objective::BYTES);
    for route in [ZRoute::Direct, ZRoute::Triangle, ZRoute::LimbGram] {
        let z_route = Some(route);
        push("z-route", Axes { z_route, ..base }, Objective::BYTES);
    }
    for root in [
        RootPin::InnerBasisNoShift,
        RootPin::Frozen,
        RootPin::InnerBasisSetupRandom,
    ] {
        push("root", Axes { root, ..base }, Objective::BYTES);
    }
    // Storage width out of plane selection (cells up to 2^15 and 2^24), with the terminal
    // held to the verifier's i16 decode; the core rows give the escape variant.
    for cells in CELL_CAPS {
        let axes = Axes {
            caps: SHIFTED,
            terminal_i16: true,
            ..reference(cells)
        };
        push("width", axes, Objective::BYTES);
    }
    for base in [reference(CellCap::TODAY), base] {
        let opnorm = OpNorm::AsDrawnToday;
        push("operator-norm", Axes { opnorm, ..base }, Objective::BYTES);
        let bucketed = true;
        push("sis-buckets", Axes { bucketed, ..base }, Objective::BYTES);
        for bytes_per_cell in [1.0 / 4096.0, 1.0 / 1024.0] {
            let objective = Objective {
                bytes_per_cell,
                bytes_per_ms: 0.0,
            };
            push("objective-cells", base, objective);
        }
        for bytes_per_ms in [500.0, 2000.0] {
            let objective = Objective {
                bytes_per_cell: 0.0,
                bytes_per_ms,
            };
            push("objective-verifier", base, objective);
        }
    }
    let packed_in_mode = false;
    for axes in [
        reference(CellCap::TODAY),
        Axes {
            caps: SHIFTED,
            ..reference(CellCap::TODAY)
        },
        rigorous(CellCap::TODAY),
        reference(CellCap::I32),
        rigorous(CellCap::I32),
    ] {
        let axes = Axes {
            packed_in_mode,
            ..axes
        };
        push("packed-kept", axes, Objective::BYTES);
    }
    runs
}

/// Per level of the cheapest tail-bounded run: the enforced `|z|^2` cap of the rigorous
/// chain beside the expected `|z|^2` of the honest witness on the same schedule (replayed
/// on the typical axis), and the coefficient bound the tail gives against the worst case.
fn print_slack(baseline: &Baseline, runs: &[Run], outcomes: &[Outcome]) -> Result<(), StudyError> {
    let Some((run, plan)) = runs
        .iter()
        .zip(outcomes)
        .filter(|(run, _)| {
            run.group == "core" && run.axes.coefficients != CoefficientBound::Deterministic
        })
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
    let (Some(root), Some(typical_root)) = (
        root_sources(baseline, &run.axes).first().copied(),
        root_sources(baseline, &typical.axes).first().copied(),
    ) else {
        return Ok(());
    };
    let mut cache = ProjectionCache::new(rigorous.field.modulus);
    let sources = rigorous.replay(&mut cache, &root, &plan.levels);
    let expected = typical.replay(&mut cache, &typical_root, &plan.levels);
    let (Some(sources), Some(expected)) = (sources, expected) else {
        println!(
            "## slack {}: the schedule does not replay",
            baseline.case.label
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
        baseline.case.label,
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

/// Two-dimensional Pareto fronts, bytes against next-witness cells and bytes against the
/// verifier model, over the runs of one caps axis with the shipped filters and root.
fn print_pareto(baseline: &Baseline, runs: &[Run], outcomes: &[Outcome]) {
    for base in [reference(CellCap::TODAY), rigorous(CellCap::TODAY)] {
        let points: Vec<(usize, f64, f64, String)> = runs
            .iter()
            .zip(outcomes)
            .filter_map(|(run, outcome)| {
                let plan = outcome.plan.as_ref()?;
                (run.axes.caps == base.caps
                    && run.axes.coefficients == base.coefficients
                    && run.axes.opnorm == OpNorm::Planned
                    && run.axes.root == RootPin::InnerBasis
                    && run.axes.packed_in_mode
                    && !run.axes.bucketed)
                    .then(|| {
                        (
                            plan.bytes(),
                            plan.witness_cells() as f64,
                            plan.verifier_ms(),
                            format!(
                                "{} z={} objective cells*{} ms*{}",
                                run.axes.cells.label(),
                                run.axes.z_route.map_or("free", ZRoute::label),
                                run.objective.bytes_per_cell,
                                run.objective.bytes_per_ms
                            ),
                        )
                    })
            })
            .collect();
        for (name, pick) in [
            (
                "next-witness cells",
                (|point| point.1) as fn(&(usize, f64, f64, String)) -> f64,
            ),
            ("verifier model ms", |point| point.2),
        ] {
            println!(
                "## Pareto front {} {}: bytes | {name} | run (catalog {} B, {} cells)",
                baseline.case.label,
                base.label(),
                baseline.case.catalog_bytes,
                baseline.witness_cells()
            );
            let mut front: Vec<&(usize, f64, f64, String)> = points
                .iter()
                .filter(|point| {
                    !points.iter().any(|other| {
                        other.0 <= point.0
                            && pick(other) <= pick(point)
                            && (other.0 < point.0 || pick(other) < pick(point))
                    })
                })
                .collect();
            front.sort_by_key(|point| point.0);
            front.dedup_by(|a, b| a.0 == b.0 && pick(a) == pick(b));
            for point in front {
                println!("{} | {:.2} | {}", point.0, pick(point), point.3);
            }
        }
    }
}

fn study(baselines: &[Baseline], selected: &[usize]) -> Result<(), StudyError> {
    for &case in selected {
        let baseline = &baselines[case];
        let group = std::env::var("STUDY_GROUP").ok();
        let runs: Vec<Run> = study_runs(case)
            .into_iter()
            .filter(|run| group.as_deref().is_none_or(|group| run.group == group))
            .collect();
        let outcomes = execute_all(baselines, &runs)?;
        println!("## results {}", baseline.case.label);
        for (run, outcome) in runs.iter().zip(&outcomes) {
            println!(
                "{} | {} | cells*{} ms*{} | {}",
                run.group,
                run.axes.label(),
                run.objective.bytes_per_cell,
                run.objective.bytes_per_ms,
                report::summary(baseline, outcome.plan.as_ref())
            );
        }
        print_pareto(baseline, &runs, &outcomes);
        print_slack(baseline, &runs, &outcomes)?;

        // Search checks on the typical and rigorous core rows: a grid twice as fine in cells,
        // energy and cell bound with half the cost slack, and the opening digit base searched
        // apart from the inner-image one.
        let checked = |cells: &'static [CellCap]| {
            runs.iter().filter(move |run| {
                run.group == "core"
                    && (run.axes.caps == Caps::Typical
                        || run.axes.coefficients != CoefficientBound::Deterministic)
                    && cells.contains(&run.axes.cells)
            })
        };
        let fine: Vec<Run> = checked(&[CellCap::TODAY, CellCap::I32])
            .map(|run| Run {
                grid: run.grid.doubled(),
                ..*run
            })
            .chain(checked(&[CellCap::TODAY]).map(|run| Run {
                grid: Grid {
                    untied_opening_basis: true,
                    ..run.grid
                },
                ..*run
            }))
            .collect();
        let fine_outcomes = execute_all(baselines, &fine)?;
        println!("## search checks {}", baseline.case.label);
        for (run, fine_outcome) in fine.iter().zip(&fine_outcomes) {
            let coarse = runs
                .iter()
                .zip(&outcomes)
                .find(|(other, _)| {
                    other.group == run.group
                        && other.axes.label() == run.axes.label()
                        && other.objective.bytes_per_cell == run.objective.bytes_per_cell
                        && other.objective.bytes_per_ms == run.objective.bytes_per_ms
                })
                .and_then(|(_, outcome)| outcome.plan.as_ref())
                .map(Plan::bytes);
            println!(
                "{} | reference search: {:?} bytes | {}: {:?} bytes",
                run.axes.label(),
                coarse,
                if run.grid.untied_opening_basis {
                    "opening basis untied"
                } else {
                    "grid doubled"
                },
                fine_outcome.plan.as_ref().map(Plan::bytes)
            );
        }
        println!("## details {}", baseline.case.label);
        for outcome in outcomes.iter().chain(&fine_outcomes) {
            println!("{}", outcome.text);
        }
    }
    Ok(())
}

fn main() -> Result<(), StudyError> {
    let mut arguments = std::env::args().skip(1);
    let mode = arguments.next().unwrap_or_else(|| "study".to_string());
    let case_filter = arguments.next();
    let baselines = baseline::CASES
        .iter()
        .map(|&case| baseline::load(case))
        .collect::<Result<Vec<_>, _>>()?;
    let selected: Vec<usize> = baselines
        .iter()
        .enumerate()
        .filter(|(_, baseline)| {
            case_filter
                .as_deref()
                .is_none_or(|label| baseline.case.label == label)
        })
        .map(|(index, _)| index)
        .collect();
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
            // `probe <case> [typical|rigorous] [kept] [cells-per-octave energy-per-octave cost-slack]`
            let mut grid = Grid::DEFAULT;
            let mut axes = reference(CellCap::TODAY);
            let mut knobs: Vec<f64> = Vec::new();
            for argument in arguments {
                match argument.as_str() {
                    "typical" => {}
                    "rigorous" => axes = rigorous(CellCap::TODAY),
                    "kept" => axes.packed_in_mode = false,
                    other => knobs.push(other.parse()?),
                }
            }
            if let [cells, energy, slack] = knobs[..] {
                grid.cells_per_octave = cells;
                grid.energy_per_octave = energy;
                grid.cost_slack = slack;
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
        other => return Err(format!("unknown mode {other}").into()),
    }
    Ok(())
}
