//! Offline parameter study for the projected L2 norm check.
//!
//! ```text
//! cargo run --release -p akita-planner --features catalog-security \
//!     --example projected_l2_study -- [baseline|tables|calibrate|study] [case label]
//! ```

mod baseline;
mod calibrate;
mod model;
mod proj;
mod report;
mod search;
mod sis;

use std::error::Error;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use akita_projection::{Q128_MODULUS, Q64_MODULUS};
use akita_sis_estimator::akita::AkitaModulusProfileId;

use baseline::Baseline;
use model::{
    Axes, Caps, CellCap, FrozenRoot, Geometry, Model, RootPin, Witness, ZRoute, SHIPPED_MARKOV,
};
use search::{root_log_bases, Grid, Objective, Plan, Search};

type StudyError = Box<dyn Error>;

const CELL_CAPS: [CellCap; 3] = [CellCap::TODAY, CellCap::I16, CellCap::I32];

fn build_model(baseline: &Baseline, axes: Axes) -> Result<Model, StudyError> {
    let field = calibrate::field_model(baseline)?;
    let sis = sis::SisTable::build(field.estimator_profile);
    let root = &baseline.levels[0];
    let frozen_root = (axes.root == RootPin::Frozen).then_some(FrozenRoot {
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
    Ok(Model {
        field,
        sis,
        axes,
        frozen_root,
    })
}

fn root_sources(baseline: &Baseline, axes: &Axes) -> Vec<Witness> {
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
    root_log_bases(axes.root, shipped.inner_log_basis)
        .into_iter()
        .map(|log_basis| {
            let digits = baseline.field_bits.div_ceil(log_basis) as usize;
            Witness {
                cells,
                energy: calibrate::root_energy(baseline, axes.caps, log_basis, digits),
                cell_bound: f64::from(log_basis - 1).exp2(),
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
    eprintln!("{}", text.lines().take(2).collect::<Vec<_>>().join(" || "));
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
        research_filter: false,
        z_route: None,
        root: RootPin::InnerBasis,
        cells,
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
    let shifted = Caps::Shifted {
        markov: SHIPPED_MARKOV,
    };
    for cells in CELL_CAPS {
        let base = reference(cells);
        push("reference", base, Objective::BYTES);
        push(
            "caps",
            Axes {
                caps: shifted,
                ..base
            },
            Objective::BYTES,
        );
    }
    let base = reference(CellCap::TODAY);
    push(
        "caps",
        Axes {
            caps: Caps::Provable {
                markov: SHIPPED_MARKOV,
            },
            ..base
        },
        Objective::BYTES,
    );
    // Sensitivity of the provable row to the Markov margin, and the dither footnote.
    for caps in [
        Caps::Shifted { markov: 2.0 },
        Caps::Dithered {
            markov: SHIPPED_MARKOV,
        },
    ] {
        push("caps-sensitivity", Axes { caps, ..base }, Objective::BYTES);
    }
    for caps in [Caps::Typical, shifted] {
        push(
            "operator-norm",
            Axes {
                research_filter: true,
                caps,
                ..base
            },
            Objective::BYTES,
        );
        for route in [ZRoute::Direct, ZRoute::Triangle, ZRoute::LimbGram] {
            push(
                "z-route",
                Axes {
                    z_route: Some(route),
                    caps,
                    ..base
                },
                Objective::BYTES,
            );
        }
        for root in [RootPin::Frozen, RootPin::Free] {
            push("root", Axes { root, caps, ..base }, Objective::BYTES);
        }
    }
    for cells in [CellCap::TODAY, CellCap::I16] {
        push(
            "objective-cells",
            reference(cells),
            Objective {
                bytes_per_cell: 1.0 / 2048.0,
                bytes_per_ms: 0.0,
            },
        );
    }
    push(
        "objective-verifier",
        base,
        Objective {
            bytes_per_cell: 0.0,
            bytes_per_ms: 2000.0,
        },
    );
    runs
}

fn print_pareto(baseline: &Baseline, runs: &[Run], outcomes: &[Outcome]) {
    println!(
        "## Pareto front {} (bytes, next-witness cells, verifier model ms) over every run of the case",
        baseline.case.label
    );
    let points: Vec<(usize, usize, f64, String)> = runs
        .iter()
        .zip(outcomes)
        .filter_map(|(run, outcome)| {
            let plan = outcome.plan.as_ref()?;
            (run.axes.caps == Caps::Typical
                && !run.axes.research_filter
                && run.axes.root == RootPin::InnerBasis)
                .then(|| {
                    (
                        plan.bytes(),
                        plan.witness_cells(),
                        plan.verifier_ms(),
                        format!(
                            "{} z={} obj cells {} ms {}",
                            run.axes.cells.label(),
                            run.axes.z_route.map_or("free", ZRoute::label),
                            run.objective.bytes_per_cell,
                            run.objective.bytes_per_ms
                        ),
                    )
                })
        })
        .collect();
    println!(
        "catalog | {} | {} | (range proofs, no projection)",
        baseline.case.catalog_bytes,
        baseline.witness_cells()
    );
    for (index, point) in points.iter().enumerate() {
        let dominated = points.iter().enumerate().any(|(other_index, other)| {
            other_index != index
                && other.0 <= point.0
                && other.1 <= point.1
                && other.2 <= point.2
                && (other.0 < point.0 || other.1 < point.1 || other.2 < point.2)
        });
        if !dominated {
            println!("{} | {} | {:.2} | {}", point.0, point.1, point.2, point.3);
        }
    }
}

fn study(baselines: &[Baseline], selected: &[usize]) -> Result<(), StudyError> {
    for &case in selected {
        let baseline = &baselines[case];
        let runs = study_runs(case);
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

        // Search checks on the reference and caps rows: a grid twice as fine in both
        // directions, and the opening digit base searched apart from the inner-image one.
        let checked = |cells: &'static [CellCap]| {
            runs.iter().filter(move |run| {
                matches!(run.group, "reference" | "caps")
                    && !matches!(run.axes.caps, Caps::Provable { .. })
                    && cells.contains(&run.axes.cells)
            })
        };
        let fine: Vec<Run> = checked(&[CellCap::TODAY, CellCap::I16])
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
            // `probe <case> [cells-per-octave energy-per-octave cost-slack]`
            let mut grid = Grid::DEFAULT;
            let knobs: Vec<f64> = arguments
                .map(|argument| argument.parse())
                .collect::<Result<_, _>>()?;
            if let [cells, energy, slack] = knobs[..] {
                grid.cells_per_octave = cells;
                grid.energy_per_octave = energy;
                grid.cost_slack = slack;
            }
            for &case in &selected {
                let run = Run {
                    case,
                    axes: reference(CellCap::TODAY),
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
