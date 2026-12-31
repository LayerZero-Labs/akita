//! Extension seam: projected L2 norm check (#538). Replays a projected-L2
//! study row through the planner and prints, per level, the planner's form
//! and bytes beside the row's, and whether the planned schedule passes the
//! trusted-catalog audit; or runs the every-level search of a projected-L2
//! set family.
//!
//! ```text
//! cargo run --release -p akita-planner --features catalog-gen,projected-l2 \
//!     --example projected_l2_replay -- <study.json> [row] [--linf-root] [--prefix <levels>]
//! cargo run --release -p akita-planner --features catalog-gen,projected-l2 \
//!     --example projected_l2_replay -- --search <fp128-dense|fp128-onehot|fp64-dense> <num_vars>
//! ```
//!
//! `study.json` is a study output (`fp128-dense-26.json`, `fp128-onehot-30.json`
//! or `fp64-dense-26.json`); `row` defaults to `recommended`. `--linf-root`
//! replaces the replayed root with the planner's best L∞ root, and the row's
//! root entry is not replayed. `--prefix k` replays the first `k` levels and
//! searches the rest, which finds the first level the planner refuses.
//!
//! `--search` plans the key `num_vars` of the projected-L2 set family of that
//! shape (`Fp128DenseProjectedL2`, `Fp128OneHotProjectedL2` or
//! `Fp64DenseProjectedL2`) with `find_schedule`, which runs its every-level
//! search, and prints the search's seconds, the planned bytes, setup and
//! levels, and whether the schedule passes the trusted-catalog audit.
#![expect(clippy::print_stdout, reason = "the example prints its report")]

use std::collections::BTreeSet;

use akita_config::proof_optimized::projected_l2::{
    Fp128DenseProjectedL2, Fp128OneHotProjectedL2, Fp64DenseProjectedL2,
};
use akita_config::{policy_of, proof_optimized, CommitmentConfig};
use akita_params::{
    ChallengeFilter, ChunkedWitnessCfg, CommitmentPayloadMode, CommitmentRingDims,
    CommittedGroupBatchProfile, GroupCommitPhaseParams, PlannedFoldSchedule, PolynomialGroupLayout,
    ProjectedL2Levels, ProjectedL2Placement, ProjectedResponseDigits, ScheduleLookupKey,
    SisTableDigest, TerminalResponsePolicyId,
};
use akita_planner::{
    find_schedule, find_schedule_replaying, PlannerPolicy, ProjectedL2Replay, ReplayForm,
    ReplayLevel, ReplayOpening, ReplayRoot,
};
use akita_schedules::ValidatedScheduleCatalog;
use serde_json::{json, Value};

struct Options {
    row: String,
    root: ReplayRoot,
    prefix: Option<usize>,
}

fn usize_at(value: &Value, path: &[&str]) -> Result<usize, String> {
    path.iter()
        .try_fold(value, |value, key| value.get(key))
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| format!("missing {path:?}"))
}

fn u32_at(value: &Value, path: &[&str]) -> Result<Option<u32>, String> {
    let Some(value) = path.iter().try_fold(value, |value, key| value.get(key)) else {
        return Err(format!("missing {path:?}"));
    };
    if value.is_null() {
        return Ok(None);
    }
    value
        .as_u64()
        .and_then(|value| u32::try_from(value).ok())
        .map(Some)
        .ok_or_else(|| format!("{path:?} is not a radix"))
}

/// The planner's form for one study level, and what of the level it cannot
/// express.
fn replay_level(level: &Value) -> Result<(ReplayLevel, Vec<String>), String> {
    let mut unexpressed = Vec::new();
    if level.get("norm_route").and_then(Value::as_str) != Some("projected-l2") {
        return Err(format!("level route {:?}", level.get("norm_route")));
    }
    let log_basis_open = u32_at(level, &["log_basis", "open"])?.ok_or("no opening radix")?;
    let fold_digits = usize_at(level, &["digits", "z"])?;
    let response_digits = match fold_digits {
        1 => ProjectedResponseDigits::Direct,
        _ => ProjectedResponseDigits::DigitNorm {
            fold_digits,
            log_basis: u32_at(level, &["log_basis", "response"])?.ok_or("no response radix")?,
        },
    };
    let opening = match level.get("packing").and_then(Value::as_str) {
        Some("coefficient") => {
            ReplayOpening::CoefficientPacking(usize_at(level, &["ring_dims", "challenge"])?)
        }
        // A non-root evaluation-trace level over an extension field commits
        // its source by the tensor subfield projection
        // (`CommittedSourceEncoding::for_producer`), the study's tensor packing.
        Some("none" | "tensor") => ReplayOpening::EvaluationTrace,
        other => {
            unexpressed.push(format!("packing {other:?}"));
            ReplayOpening::Any
        }
    };
    let challenge_filter = if level
        .pointer("/challenge/filtered")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        ChallengeFilter::Certified
    } else {
        ChallengeFilter::Unfiltered
    };
    let payload_mode = match level.get("commitment").and_then(Value::as_str) {
        Some("raw") => CommitmentPayloadMode::Raw,
        _ => CommitmentPayloadMode::Compressed,
    };
    Ok((
        ReplayLevel {
            log_basis_open,
            log_basis_inner: u32_at(level, &["log_basis", "inner"])?,
            form: ReplayForm::Projected {
                response_digits,
                challenge_filter: Some(challenge_filter),
            },
            dimensions: CommitmentRingDims {
                inner: usize_at(level, &["ring_dims", "A"])?,
                outer: usize_at(level, &["ring_dims", "B"])?,
                opening: usize_at(level, &["ring_dims", "D"])?,
            },
            positions_per_block: Some(usize_at(level, &["positions"])?),
            opening,
            payload_mode,
        },
        unexpressed,
    ))
}

fn level_bytes(planned: &PlannedFoldSchedule) -> Vec<usize> {
    let estimate = &planned.estimate;
    std::iter::once(
        estimate.estimated_root_direct_payload_bytes + estimate.estimated_root_stage3_payload_bytes,
    )
    .chain(
        estimate
            .estimated_recursive_direct_payload_bytes
            .iter()
            .zip(&estimate.estimated_recursive_stage3_payload_bytes)
            .map(|(direct, stage3)| direct + stage3),
    )
    .collect()
}

fn planned_levels(planned: &PlannedFoldSchedule) -> Vec<Value> {
    let bytes = level_bytes(planned);
    std::iter::once(&planned.schedule.root)
        .chain(&planned.schedule.recursive_folds)
        .enumerate()
        .map(|(index, fold)| {
            let params = &fold.params;
            let digits = params.projected_response_digits();
            let dims = params.role_dims();
            json!({
                "route": if digits.is_some() { "projected-l2" } else { "linf" },
                "log_basis": [params.inner().digits.log_basis, params.open().digits.log_basis, digits.map(|d| d.log_basis)],
                "z": digits.map_or(params.num_digits_fold(), |d| d.num_digits),
                "rings": [dims.inner, dims.outer, dims.opening],
                "ranks": [params.inner().matrix.output_rank(), params.outer().matrix.output_rank(), params.open().matrix.output_rank()],
                "opening": format!("{:?}", params.opening_method()),
                "filter": format!("{:?}", params.projected_l2.as_ref().map(|p| p.challenge_filter)),
                "payload": format!("{:?}", params.payload_mode),
                "positions_per_block": params.blocks().positions_per_block,
                "bytes": bytes.get(index),
                "acceptance_cap": params.projected_l2.as_ref().map(|p| p.response_acceptance_cap.to_string()),
                "challenge_l2_sq": params.fold_challenge_config().challenge_l2_sq_max().to_string(),
                "shifts": format!("{:?}", params.projected_l2.as_ref().map(|p| p.shifts)),
                "witness_abs": planned.schedule.witness_coeff_abs(index).ok().map(|bound| bound.abs()),
            })
        })
        .collect()
}

fn study_level(level: &Value) -> Value {
    json!({
        "route": level.get("norm_route"),
        "log_basis": [level.pointer("/log_basis/inner"), level.pointer("/log_basis/open"), level.pointer("/log_basis/response")],
        "z": level.pointer("/digits/z"),
        "rings": [level.pointer("/ring_dims/A"), level.pointer("/ring_dims/B"), level.pointer("/ring_dims/D")],
        "ranks": [level.pointer("/ranks/A"), level.pointer("/ranks/B"), level.pointer("/ranks/D")],
        "packing": level.get("packing"),
        "filtered": level.pointer("/challenge/filtered"),
        "payload": level.get("commitment"),
        "positions": level.get("positions"),
        "bytes": level.pointer("/bytes/total"),
    })
}

fn replay<Cfg: CommitmentConfig>(
    num_vars: usize,
    row: &Value,
    options: &Options,
) -> Result<Value, String> {
    let study_levels = row
        .get("levels")
        .and_then(Value::as_array)
        .ok_or("row has no levels")?;
    let mut levels = Vec::new();
    let mut unexpressed = Vec::new();
    let root_unread = options.root != ReplayRoot::Replayed;
    for (index, level) in study_levels.iter().enumerate() {
        if index == 0 && root_unread {
            continue;
        }
        let (replayed, missing) = replay_level(level)?;
        levels.push(replayed);
        unexpressed.extend(
            missing
                .into_iter()
                .map(|missing| format!("level {index}: {missing}")),
        );
    }
    let mut policy: PlannerPolicy = policy_of::<Cfg>(ChunkedWitnessCfg::default_non_chunked());
    policy.terminal_response_policy = TerminalResponsePolicyId::I32CellsSearchedRiceV1;
    let outer_opening: BTreeSet<usize> = levels
        .iter()
        .flat_map(|level| [level.dimensions.outer, level.dimensions.opening])
        .collect();
    if outer_opening.contains(&32) {
        let widen = |dims: &'static [usize]| -> &'static [usize] {
            let widened: BTreeSet<usize> = dims.iter().copied().chain([32]).collect();
            Vec::leak(widened.into_iter().collect())
        };
        let schedule = &mut policy.ring_dimension_schedule;
        schedule.potential_b_dimensions = widen(schedule.potential_b_dimensions);
        schedule.potential_d_dimensions = widen(schedule.potential_d_dimensions);
        policy.sis_table_digest = policy.ring_dimension_schedule.sis_table_digest();
        // A build without the ring-32 table keeps the current one.
        if policy.sis_table_digest == SisTableDigest::CURRENT {
            return Err("ring 32 needs the ring-32 SIS table".into());
        }
    }
    let opening_range = levels
        .iter()
        .map(|level| level.log_basis_open)
        .fold(policy.opening_basis_range, |(min, max), open| {
            (min.min(open), max.max(open))
        });
    let placement = ProjectedL2Placement {
        levels: ProjectedL2Levels::Every,
        outer_opening_ring_dims: Vec::leak(outer_opening.into_iter().collect()),
        opening_basis_range: opening_range,
    };
    placement
        .validate(policy.sis_modulus_profile, policy.sis_table_digest)
        .map_err(|error| format!("placement: {error:?}"))?;
    policy.projected_l2 = Some(placement);
    let terminal_ring_dimension = match options.prefix {
        Some(prefix) => {
            levels.truncate(prefix);
            None
        }
        None => Some(usize_at(row, &["terminal", "ring_dims", "A"])?),
    };
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(num_vars));
    let source = Cfg::committed_source_contract().map_err(|error| format!("{error:?}"))?;
    let replay = ProjectedL2Replay {
        root: options.root,
        levels: &levels,
        terminal_ring_dimension,
    };
    let started = std::time::Instant::now();
    let planned =
        find_schedule_replaying(&key, source, &policy, Cfg::ring_challenge_config, &replay);
    let seconds = started.elapsed().as_secs_f64();
    let study: Vec<Value> = study_levels.iter().map(study_level).collect();
    Ok(match planned {
        Ok((planned, objective)) => {
            let estimate = &planned.estimate;
            json!({
                "status": "planned",
                "audit": audit::<Cfg>(&key, &planned, &policy),
                "seconds": seconds,
                "unexpressed": unexpressed,
                "model_bytes": estimate.estimated_proof_payload_bytes().map_err(|error| format!("{error:?}"))?,
                "objective_bytes": objective.proof_bytes,
                "study_bytes": row.get("total_bytes"),
                "terminal_bytes": estimate.estimated_terminal_direct_payload_bytes
                    + estimate.estimated_terminal_response_payload_bytes,
                "study_terminal_bytes": row.pointer("/terminal/total"),
                "terminal_rank": planned.schedule.terminal.inner.matrix.output_rank(),
                "study_terminal_rank": row.pointer("/terminal/ranks/A"),
                "setup_field_elements": estimate.estimated_num_setup_field_elements,
                "levels": planned_levels(&planned),
                "study_levels": study,
            })
        }
        Err(error) => json!({
            "status": "refused",
            "seconds": seconds,
            "unexpressed": unexpressed,
            "error": format!("{error:?}"),
            "study_levels": study,
        }),
    })
}

/// Whether `planned` passes the trusted-catalog audit under `policy`.
fn audit<Cfg: CommitmentConfig>(
    key: &ScheduleLookupKey,
    planned: &PlannedFoldSchedule,
    policy: &PlannerPolicy,
) -> String {
    GroupCommitPhaseParams::try_from_params(key.final_group, &planned.schedule.root.params)
        .and_then(|final_group| {
            ValidatedScheduleCatalog::try_new(
                Cfg::schedule_family_name(),
                [(
                    CommittedGroupBatchProfile {
                        final_group,
                        precommitteds: key.precommitteds.clone(),
                    },
                    planned.schedule.clone(),
                )],
                policy,
                Cfg::ring_challenge_config,
            )
        })
        .map_or_else(|error| format!("{error:?}"), |_| "passed".into())
}

/// The every-level search of `Cfg`'s key `num_vars`.
fn search<Cfg: CommitmentConfig>(num_vars: usize) -> Result<Value, String> {
    let policy = policy_of::<Cfg>(ChunkedWitnessCfg::default_non_chunked());
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(num_vars));
    let source = Cfg::committed_source_contract().map_err(|error| format!("{error:?}"))?;
    let started = std::time::Instant::now();
    let planned = find_schedule(&key, source, &[], &policy, Cfg::ring_challenge_config)
        .map_err(|error| format!("{error:?}"))?;
    let seconds = started.elapsed().as_secs_f64();
    let estimate = &planned.estimate;
    Ok(json!({
        "family": Cfg::schedule_family_name(),
        "num_vars": num_vars,
        "seconds": seconds,
        "audit": audit::<Cfg>(&key, &planned, &policy),
        "proof_bytes": estimate.estimated_proof_payload_bytes().map_err(|error| format!("{error:?}"))?,
        "setup_field_elements": estimate.estimated_num_setup_field_elements,
        "first_direct_setup_field_len": estimate.first_direct_setup_field_len,
        "levels": planned_levels(&planned),
    }))
}

const USAGE: &str = "usage: projected_l2_replay <study.json> [row] [--linf-root] [--prefix k] \
                     | --search <fp128-dense|fp128-onehot|fp64-dense> <num_vars>";

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or(USAGE)?;
    if path == "--search" {
        let shape = args.next().ok_or(USAGE)?;
        let num_vars: usize = args
            .next()
            .and_then(|num_vars| num_vars.parse().ok())
            .ok_or(USAGE)?;
        let report = match shape.as_str() {
            "fp128-dense" => search::<Fp128DenseProjectedL2>(num_vars)?,
            "fp128-onehot" => search::<Fp128OneHotProjectedL2>(num_vars)?,
            "fp64-dense" => search::<Fp64DenseProjectedL2>(num_vars)?,
            other => return Err(format!("shape {other}")),
        };
        println!("{report}");
        return Ok(());
    }
    let mut options = Options {
        row: "recommended".into(),
        root: ReplayRoot::Replayed,
        prefix: None,
    };
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--linf-root" => options.root = ReplayRoot::Linf,
            "--prefix" => {
                options.prefix = Some(
                    args.next()
                        .and_then(|prefix| prefix.parse().ok())
                        .ok_or("--prefix takes a level count")?,
                );
            }
            row => options.row = row.into(),
        }
    }
    let text = std::fs::read_to_string(&path).map_err(|error| format!("{path}: {error}"))?;
    let rows: Vec<Value> =
        serde_json::from_str(&text).map_err(|error| format!("{path}: {error}"))?;
    let row = rows
        .iter()
        .find(|row| row.get("row").and_then(Value::as_str) == Some(options.row.as_str()))
        .ok_or_else(|| format!("no row {}", options.row))?;
    let case = row
        .get("case")
        .and_then(Value::as_str)
        .ok_or("row has no case")?;
    let (shape, num_vars) = case.rsplit_once('-').ok_or("case has no size")?;
    let num_vars: usize = num_vars.parse().map_err(|_| format!("case {case}"))?;
    let report = match shape {
        "fp128-dense" => replay::<proof_optimized::fp128::Dense>(num_vars, row, &options)?,
        "fp128-onehot" => replay::<proof_optimized::fp128::OneHot>(num_vars, row, &options)?,
        "fp64-dense" => replay::<proof_optimized::fp64::Dense>(num_vars, row, &options)?,
        other => return Err(format!("shape {other}")),
    };
    println!(
        "{}",
        json!({"case": case, "row": options.row, "root": format!("{:?}", options.root), "prefix": options.prefix, "report": report})
    );
    Ok(())
}
