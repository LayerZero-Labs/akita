//! Extension seam: projected L2 norm check (#538). The planner's projected-L2
//! priors (`src/projected_l2_priors/table.rs`): plan each shape without a
//! placement, with the full search within that schedule's setup field
//! elements, and guided by the priors; render the table from those plans;
//! or replan the table's shapes and compare.
//!
//! ```text
//! cargo run --release -p akita-planner --features catalog-gen,akita-params/projected-l2 \
//!     --example projected_l2_priors -- --out DIR --timeout-secs 3600 \
//!     [--field fp128,fp64] [--source dense,onehot] [--nv 10,11,12,13,14,15,16] \
//!     [--policies opted_out,budgeted_full,guided,full]
//! cargo run ... --example projected_l2_priors -- --render DIR
//! cargo run ... --example projected_l2_priors -- --check --timeout-secs 3600 [--max-nv 16]
//! ```
//!
//! Policies: `opted_out`, the configuration's policy without a placement;
//! `budgeted_full`, the full search ([`ProjectedL2Levels::Full`]) within the
//! opted-out schedule's setup field elements, which measures a prior;
//! `guided` ([`ProjectedL2Levels::Guided`]); and `full`, the full search
//! without a budget, which no other step reads. Each policy of each shape
//! plans in a process of its own, killed at `--timeout-secs`.
//! `DIR/<field>_<source>_<nv>.json` holds one row per shape with an entry
//! per policy, written as each finishes; a rerun skips every entry already
//! there, except one that timed out under a shorter timeout.
//!
//! `--render DIR` writes the table from the `budgeted_full` entries of the
//! table's shapes (every field, source and `--nv` default). `--check` replans
//! the table's shapes up to `--max-nv` variables and fails unless each
//! replanned entry is in the checked-in table as rendered.

use akita_config::{policy_of, proof_optimized, CommitmentConfig};
use akita_params::{
    digest_descriptor_bytes, ChunkedWitnessCfg, PolynomialGroupLayout, ProjectedL2Levels,
    ProjectedL2Placement, ScheduleLookupKey,
};
use akita_planner::{
    find_schedule_with_objective, projected_l2_guidance, render_projected_l2_prior,
    render_projected_l2_priors, PlannerPolicy, GUIDED_OUTER_OPENING_RING_DIMS,
};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const FIELDS: [&str; 2] = ["fp128", "fp64"];
const SOURCES: [&str; 2] = ["dense", "onehot"];
/// The sizes the table measures.
const NUM_VARS: [usize; 7] = [10, 11, 12, 13, 14, 15, 16];
const POLICIES: [&str; 3] = ["opted_out", "budgeted_full", "guided"];

struct Shape {
    field: String,
    source: String,
    num_vars: usize,
}

impl Shape {
    fn file_name(&self) -> String {
        format!("{}_{}_{}.json", self.field, self.source, self.num_vars)
    }

    fn args(&self) -> [String; 6] {
        [
            "--field".into(),
            self.field.clone(),
            "--source".into(),
            self.source.clone(),
            "--nv".into(),
            self.num_vars.to_string(),
        ]
    }
}

/// The value after `flag`, split at commas, or `default` without one.
fn list_arg(args: &[String], flag: &str, default: &[&str]) -> Vec<String> {
    args.iter()
        .position(|arg| arg == flag)
        .and_then(|index| args.get(index + 1))
        .map_or_else(
            || default.iter().map(|value| (*value).to_string()).collect(),
            |values| values.split(',').map(str::to_string).collect(),
        )
}

fn one_arg(args: &[String], flag: &str) -> Result<String, String> {
    list_arg(args, flag, &[])
        .pop()
        .ok_or_else(|| format!("{flag} is required"))
}

/// The table's shapes: every field and source at every size of `num_vars`.
fn table_shapes(num_vars: impl Iterator<Item = usize> + Clone) -> Vec<Shape> {
    FIELDS
        .iter()
        .flat_map(|field| SOURCES.iter().map(move |source| (field, source)))
        .flat_map(|(field, source)| {
            num_vars.clone().map(move |num_vars| Shape {
                field: (*field).to_string(),
                source: (*source).to_string(),
                num_vars,
            })
        })
        .collect()
}

/// The process's peak resident set, in bytes.
fn peak_rss_bytes() -> u64 {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
    // SAFETY: `getrusage` writes one `rusage` through the pointer, which
    // points to a zeroed `rusage` this frame owns.
    let status = unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) };
    if status != 0 {
        return 0;
    }
    // SAFETY: `getrusage` returned 0, so it initialized `usage`.
    let max_rss = u64::try_from(unsafe { usage.assume_init() }.ru_maxrss).unwrap_or(0);
    // Linux reports kibibytes, macOS bytes.
    if cfg!(target_os = "macos") {
        max_rss
    } else {
        max_rss.saturating_mul(1024)
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Plan `num_vars` under `Cfg`'s policy with `levels` placed, within
/// `setup_budget` setup field elements when given, and describe the
/// selected schedule; a `budgeted_full` entry carries its table entry.
fn plan<Cfg: CommitmentConfig>(
    num_vars: usize,
    levels: Option<ProjectedL2Levels>,
    setup_budget: Option<usize>,
) -> Result<Value, String> {
    let error = |error: akita_error::AkitaError| format!("{error:?}");
    let mut policy: PlannerPolicy = policy_of::<Cfg>(ChunkedWitnessCfg::default_non_chunked());
    policy.setup_field_budget = setup_budget;
    if let Some(levels) = levels {
        let placement = ProjectedL2Placement {
            levels,
            outer_opening_ring_dims: GUIDED_OUTER_OPENING_RING_DIMS,
            opening_basis_range: (3, 6),
        };
        placement
            .validate(policy.sis_modulus_profile, policy.sis_table_digest)
            .map_err(error)?;
        policy.projected_l2 = Some(placement);
    }
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(num_vars));
    let source = Cfg::committed_source_contract().map_err(error)?;
    let start = Instant::now();
    let (planned, objective) =
        find_schedule_with_objective(&key, source, &[], &policy, Cfg::ring_challenge_config)
            .map_err(error)?;
    let secs = start.elapsed().as_secs_f64();
    let schedule = &planned.schedule;
    let projected_levels: Vec<Value> = std::iter::once(&schedule.root)
        .chain(&schedule.recursive_folds)
        .enumerate()
        .filter_map(|(fold_level, fold)| {
            let digits = fold.params.projected_response_digits()?;
            Some(json!({
                "fold_level": fold_level,
                "fold_digits": digits.num_digits,
                "log_basis": digits.log_basis,
                "log_basis_open": fold.params.open().digits.log_basis,
                "dimensions": format!("{:?}", fold.params.role_dims()),
                "positions_per_block": fold.params.blocks().positions_per_block,
                "relation_mode": format!("{:?}", fold.params.ring_relation_mode),
                "opening_method": format!("{:?}", fold.params.opening_method()),
                "num_chunks": fold.params.witness_chunk.num_chunks,
                "payload_mode": format!("{:?}", fold.params.payload_mode),
            }))
        })
        .collect();
    let mut entry = json!({
        "status": "ok",
        "secs": secs,
        "peak_rss_bytes": peak_rss_bytes(),
        "proof_bytes": objective.proof_bytes,
        "first_direct_setup_capacity": objective.first_direct_setup_capacity,
        "setup_field_elements": objective.setup_field_elements,
        "exact_score": objective.exact_score.to_string(),
        "descriptor_digest": hex(&digest_descriptor_bytes(&schedule.canonical_descriptor_bytes())),
        "projected_levels": projected_levels,
        "fold_dimensions": std::iter::once(&schedule.root)
            .chain(&schedule.recursive_folds)
            .map(|fold| format!("{:?}", fold.params.role_dims()))
            .collect::<Vec<_>>(),
    });
    match (levels, setup_budget) {
        (Some(ProjectedL2Levels::Full), Some(_)) => {
            entry["prior"] = json!(render_projected_l2_prior(
                &policy, source, num_vars, &planned, &objective
            )
            .map_err(error)?);
        }
        (Some(ProjectedL2Levels::Guided), _) => {
            entry["rule"] = json!(projected_l2_guidance(&policy, source, num_vars).map_err(error)?);
        }
        _ => {}
    }
    Ok(entry)
}

/// The worker: plan one shape under one policy and print its entry.
fn work(args: &[String]) -> Result<(), String> {
    let num_vars: usize = one_arg(args, "--nv")?
        .parse()
        .map_err(|error| format!("--nv: {error}"))?;
    let (levels, setup_budget) = match one_arg(args, "--policy")?.as_str() {
        "opted_out" => (None, None),
        "full" => (Some(ProjectedL2Levels::Full), None),
        "guided" => (Some(ProjectedL2Levels::Guided), None),
        "budgeted_full" => (
            Some(ProjectedL2Levels::Full),
            Some(
                one_arg(args, "--setup-budget")?
                    .parse()
                    .map_err(|error| format!("--setup-budget: {error}"))?,
            ),
        ),
        policy => return Err(format!("unknown policy {policy}")),
    };
    let entry = match (
        one_arg(args, "--field")?.as_str(),
        one_arg(args, "--source")?.as_str(),
    ) {
        ("fp128", "dense") => plan::<proof_optimized::fp128::Dense>(num_vars, levels, setup_budget),
        ("fp128", "onehot") => {
            plan::<proof_optimized::fp128::OneHot>(num_vars, levels, setup_budget)
        }
        ("fp64", "dense") => plan::<proof_optimized::fp64::Dense>(num_vars, levels, setup_budget),
        ("fp64", "onehot") => plan::<proof_optimized::fp64::OneHot>(num_vars, levels, setup_budget),
        (field, source) => return Err(format!("no {field} {source} config")),
    }
    .unwrap_or_else(|error| json!({ "status": "error", "error": error }));
    println!("{entry}");
    Ok(())
}

/// Whether `entry` stands under `timeout`: a finished entry, or one that
/// timed out at a timeout at least as long.
fn is_settled(entry: Option<&Value>, timeout: Duration) -> bool {
    entry.is_some_and(|entry| match entry["status"].as_str() {
        Some("timed_out") => entry["timeout_secs"]
            .as_u64()
            .is_some_and(|secs| secs >= timeout.as_secs()),
        Some(_) => true,
        None => false,
    })
}

/// Run the worker for `shape` under `policy`, with `extra` arguments, killing
/// it at `timeout`.
fn run_worker(
    shape: &Shape,
    policy: &str,
    extra: &[String],
    timeout: Duration,
) -> Result<Value, String> {
    let mut child = Command::new(std::env::current_exe().map_err(|error| error.to_string())?)
        .arg("--worker")
        .args(shape.args())
        .args(["--policy", policy])
        .args(extra)
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|error| error.to_string())?;
    let start = Instant::now();
    loop {
        if child
            .try_wait()
            .map_err(|error| error.to_string())?
            .is_some()
        {
            break;
        }
        if start.elapsed() >= timeout {
            child.kill().map_err(|error| error.to_string())?;
            child.wait().map_err(|error| error.to_string())?;
            return Ok(json!({ "status": "timed_out", "timeout_secs": timeout.as_secs() }));
        }
        std::thread::sleep(Duration::from_secs(1));
    }
    let output = child
        .wait_with_output()
        .map_err(|error| error.to_string())?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    match stdout.lines().last().map(serde_json::from_str::<Value>) {
        Some(Ok(entry)) if output.status.success() => Ok(entry),
        _ => Ok(json!({
            "status": "error",
            "error": format!("worker exited with {}", output.status),
            "secs": start.elapsed().as_secs_f64(),
        })),
    }
}

/// The worker arguments `policy` needs beyond the shape: the opted-out
/// setup of `row` for `budgeted_full`. `None` when `row` lacks it.
fn policy_args(policy: &str, row: &Map<String, Value>) -> Option<Vec<String>> {
    match policy {
        "budgeted_full" => row
            .get("opted_out")
            .and_then(|entry| entry["setup_field_elements"].as_u64())
            .map(|budget| vec!["--setup-budget".into(), budget.to_string()]),
        _ => Some(Vec::new()),
    }
}

fn git_head() -> String {
    Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|output| output.status.success())
        .and_then(|output| String::from_utf8(output.stdout).ok())
        .map_or_else(|| "unknown".to_string(), |head| head.trim().to_string())
}

fn read_row(path: &Path) -> Map<String, Value> {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        .and_then(|row| row.as_object().cloned())
        .unwrap_or_default()
}

fn timeout_arg(args: &[String]) -> Result<Duration, String> {
    Ok(Duration::from_secs(
        one_arg(args, "--timeout-secs")?
            .parse()
            .map_err(|error| format!("--timeout-secs: {error}"))?,
    ))
}

/// The driver: run every pending entry of every shape the arguments name.
fn drive(args: &[String]) -> Result<(), String> {
    let out = PathBuf::from(one_arg(args, "--out")?);
    let timeout = timeout_arg(args)?;
    std::fs::create_dir_all(&out).map_err(|error| error.to_string())?;
    let num_vars_default: Vec<String> = NUM_VARS.iter().map(usize::to_string).collect();
    let num_vars_default: Vec<&str> = num_vars_default.iter().map(String::as_str).collect();
    let policies = list_arg(args, "--policies", &POLICIES);
    let commit = git_head();
    for field in list_arg(args, "--field", &FIELDS) {
        for source in list_arg(args, "--source", &SOURCES) {
            for num_vars in list_arg(args, "--nv", &num_vars_default) {
                let shape = Shape {
                    field: field.clone(),
                    source: source.clone(),
                    num_vars: num_vars
                        .parse()
                        .map_err(|error| format!("--nv {num_vars}: {error}"))?,
                };
                let path = out.join(shape.file_name());
                let mut row = read_row(&path);
                for policy in &policies {
                    if is_settled(row.get(policy.as_str()), timeout) {
                        continue;
                    }
                    let Some(extra) = policy_args(policy, &row) else {
                        eprintln!("{} {policy}: no opted-out setup", shape.file_name());
                        continue;
                    };
                    let entry = run_worker(&shape, policy, &extra, timeout)?;
                    eprintln!("{} {policy}: {entry}", shape.file_name());
                    row.insert("field".into(), json!(shape.field));
                    row.insert("source".into(), json!(shape.source));
                    row.insert("nv".into(), json!(shape.num_vars));
                    row.insert("commit".into(), json!(commit));
                    row.insert(policy.clone(), entry);
                    let text = serde_json::to_string_pretty(&row).map_err(|e| e.to_string())?;
                    std::fs::write(&path, text + "\n").map_err(|error| error.to_string())?;
                }
            }
        }
    }
    Ok(())
}

fn table_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src/projected_l2_priors/table.rs")
}

/// Write the table from the `budgeted_full` entries of the rows in `--render`.
fn render(args: &[String]) -> Result<(), String> {
    let rows = PathBuf::from(one_arg(args, "--render")?);
    let mut entries = Vec::new();
    for shape in table_shapes(NUM_VARS.into_iter()) {
        let row = read_row(&rows.join(shape.file_name()));
        let entry = row.get("budgeted_full").unwrap_or(&Value::Null);
        match entry["prior"].as_str() {
            Some(prior) => entries.push(prior.to_string()),
            None => entries.push(format!(
                "    // {} variables, {} {}: reference not measured: {}\n",
                shape.num_vars,
                shape.field,
                shape.source,
                unmeasured_reason(entry)
            )),
        }
    }
    std::fs::write(table_path(), render_projected_l2_priors(&entries))
        .map_err(|error| error.to_string())
}

/// Why a shape's budgeted full search left no reference, from its row entry.
fn unmeasured_reason(entry: &Value) -> String {
    match entry["status"].as_str() {
        Some("timed_out") => format!(
            "timed out at {} min",
            entry["timeout_secs"].as_u64().unwrap_or_default() / 60
        ),
        Some("error") => format!(
            "{} after {:.0} s",
            entry["error"].as_str().unwrap_or("failed"),
            entry["secs"].as_f64().unwrap_or_default()
        ),
        _ => "not run".into(),
    }
}

/// Replan the table's shapes up to `--max-nv` and compare each entry with
/// the checked-in table.
fn check(args: &[String]) -> Result<(), String> {
    let timeout = timeout_arg(args)?;
    let max_num_vars = list_arg(args, "--max-nv", &[])
        .pop()
        .map_or(Ok(usize::MAX), |value| value.parse())
        .map_err(|error| format!("--max-nv: {error}"))?;
    let table = std::fs::read_to_string(table_path()).map_err(|error| error.to_string())?;
    let mut failures = Vec::new();
    for shape in table_shapes(NUM_VARS.into_iter().filter(|&nv| nv <= max_num_vars)) {
        let mut row = Map::new();
        for policy in ["opted_out", "budgeted_full"] {
            let extra = policy_args(policy, &row).unwrap_or_default();
            row.insert(policy.into(), run_worker(&shape, policy, &extra, timeout)?);
        }
        match row["budgeted_full"]["prior"].as_str() {
            Some(prior) if table.contains(prior) => eprintln!("{}: ok", shape.file_name()),
            Some(_) => failures.push(format!("{}: differs from the table", shape.file_name())),
            None => failures.push(format!("{}: {}", shape.file_name(), row["budgeted_full"])),
        }
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("\n"))
    }
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|arg| arg == "--worker") {
        work(&args)
    } else if args.iter().any(|arg| arg == "--render") {
        render(&args)
    } else if args.iter().any(|arg| arg == "--check") {
        check(&args)
    } else {
        drive(&args)
    }
}
