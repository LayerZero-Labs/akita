//! Machine-readable schedules: one JSON object per row, for the report artifact.
//! Field definitions: `README.md` beside the JSON output.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use akita_schedules::SelectionPolicyId;

use crate::baseline::{Baseline, BaselineLevel};
use crate::model::{DrawChoice, Family, Geometry, Level, Model, RankRule, Witness};
use crate::pool::{Draw, PoolSizing};
use crate::proj::ProjectionCache;
use crate::search::{FilterGain, Plan};
use crate::setup::{self, SetupAccount};
use crate::sis;
use crate::tail::CoefficientBound;
use crate::StudyError;

pub(crate) fn text(value: &str) -> String {
    let mut out = String::from("\"");
    for character in value.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            character if u32::from(character) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", u32::from(character));
            }
            character => out.push(character),
        }
    }
    out.push('"');
    out
}

pub(crate) fn number(value: f64) -> String {
    if value.is_finite() {
        format!("{value:.3}")
    } else {
        "null".into()
    }
}

fn optional(value: Option<String>) -> String {
    value.unwrap_or_else(|| "null".into())
}

pub(crate) fn object(fields: &[(&str, String)]) -> String {
    let body: Vec<String> = fields
        .iter()
        .map(|(key, value)| format!("{}:{value}", text(key)))
        .collect();
    format!("{{{}}}", body.join(","))
}

/// `(w1, w2)` of a challenge drawn from `{0, +-1, +-2}`: `kappa_1 = w1 + 2 w2`,
/// `kappa_2^2 = w1 + 4 w2`.
fn shell(kappa1: f64, kappa2_sq: f64) -> String {
    let pm2 = (kappa2_sq - kappa1) / 2.0;
    text(&format!("({:.0},{:.0})", kappa1 - 2.0 * pm2, pm2))
}

fn packing(subring: Option<usize>, extension_degree: usize) -> String {
    text(if subring.is_some() {
        "coefficient"
    } else if extension_degree > 1 {
        "tensor"
    } else {
        "none"
    })
}

fn segments(
    z: usize,
    e: usize,
    t: usize,
    quotient: usize,
    compression: usize,
    total: usize,
) -> String {
    let named = z + e + t + quotient + compression;
    object(&[
        ("z", z.to_string()),
        ("e", e.to_string()),
        ("t", t.to_string()),
        ("quotient", quotient.to_string()),
        ("compression", compression.to_string()),
        ("pad", total.saturating_sub(named).to_string()),
    ])
}

/// Row-level metadata shared by catalog and searched rows.
pub(crate) struct RowMeta<'a> {
    pub(crate) row: &'a str,
    pub(crate) label: String,
    pub(crate) provable: Option<bool>,
    pub(crate) status: &'a str,
}

fn header(
    meta: &RowMeta,
    baseline: &Baseline,
    total: usize,
    cells: usize,
    setup: Result<SetupAccount, String>,
) -> Vec<(&'static str, String)> {
    vec![
        ("row", text(meta.row)),
        ("label", text(&meta.label)),
        (
            "provable",
            optional(meta.provable.map(|value| value.to_string())),
        ),
        ("status", text(meta.status)),
        ("case", text(&baseline.case.label())),
        ("total_bytes", total.to_string()),
        (
            "vs_catalog_bytes",
            (total as i64 - baseline.catalog_bytes as i64).to_string(),
        ),
        ("catalog_bytes", baseline.catalog_bytes.to_string()),
        (
            "shipped_catalog_bytes",
            optional(baseline.shipped_bytes.map(|bytes| bytes.to_string())),
        ),
        ("next_witness_cells_total", cells.to_string()),
        (
            "setup",
            setup.map_or_else(
                |error| object(&[("error", text(&error))]),
                |setup| setup.json(),
            ),
        ),
        ("catalog_setup", baseline.setup.json()),
    ]
}

fn catalog_level(baseline: &Baseline, index: usize, level: &BaselineLevel) -> String {
    let challenge_bytes = baseline.challenge_field_bits as usize / 8;
    let kappa1 = level.challenge.l1_norm() as f64;
    let kappa2_sq = level.challenge.challenge_l2_sq_max() as f64;
    let linf = level
        .a_route
        .strip_prefix("Linf<=")
        .map(|bound| bound.to_string());
    object(&[
        ("index", index.to_string()),
        (
            "witness",
            object(&[
                ("ring_elems", (level.input_len / level.d_a).to_string()),
                ("field_coeffs", level.input_len.to_string()),
            ]),
        ),
        (
            "next_witness",
            object(&[
                ("field_coeffs", level.output_len.to_string()),
                (
                    "segments",
                    segments(
                        level.z_len,
                        level.e_len,
                        level.t_len,
                        level.quotient_len,
                        level.compression_len,
                        level.output_len,
                    ),
                ),
            ]),
        ),
        (
            "ring_dims",
            object(&[
                ("A", level.d_a.to_string()),
                ("B", level.d_b.to_string()),
                ("D", level.d_d.to_string()),
                ("challenge", level.subring.unwrap_or(level.d_a).to_string()),
            ]),
        ),
        (
            "ranks",
            object(&[
                ("A", level.n_a.to_string()),
                ("B", level.n_b.to_string()),
                ("D", level.n_d.to_string()),
            ]),
        ),
        ("q_bits", baseline.field_bits.to_string()),
        (
            "log_basis",
            object(&[
                ("inner", level.inner_log_basis.to_string()),
                ("open", level.open_log_basis.to_string()),
                ("outer", level.outer_log_basis.to_string()),
                ("response", level.open_log_basis.to_string()),
            ]),
        ),
        (
            "digits",
            object(&[
                ("inner", level.inner_digits.to_string()),
                ("z", level.fold_digits.to_string()),
                ("e", level.open_digits.to_string()),
                ("t", level.outer_digits.to_string()),
            ]),
        ),
        ("blocks", level.live_blocks.to_string()),
        ("slices", level.outer_slices.to_string()),
        ("positions", level.positions_per_block.to_string()),
        ("chunks", level.chunks.to_string()),
        (
            "claims",
            (level.evaluation_bytes / challenge_bytes).to_string(),
        ),
        ("packing", packing(level.subring, baseline.claim_ext_degree)),
        (
            "challenge",
            object(&[
                ("shell", shell(kappa1, kappa2_sq)),
                ("kappa1", number(kappa1)),
                ("kappa2_sq", number(kappa2_sq)),
                ("Gamma", "null".into()),
                ("filtered", "null".into()),
            ]),
        ),
        (
            "norm_route",
            text(if level.digit_range() {
                "linf-range"
            } else {
                "selective-l2"
            }),
        ),
        ("a_route", text(&level.a_route)),
        ("lift", "null".into()),
        (
            "caps",
            object(&[
                ("z_linf", optional(linf)),
                ("S_max", "null".into()),
                (
                    "Z2_sq",
                    optional(level.response_l2_sq_cap.map(|cap| cap.to_string())),
                ),
            ]),
        ),
        (
            "commitment",
            text(if level.compressed {
                "compressed"
            } else {
                "raw"
            }),
        ),
        ("sis_bits", "null".into()),
        ("nonce_bits", "null".into()),
        (
            "bytes",
            object(&[
                (
                    "commitments",
                    (level.opening_payload_bytes + level.next_payload_bytes).to_string(),
                ),
                ("stage1_range", level.stage1_bytes.to_string()),
                ("stage2", level.stage2_bytes.to_string()),
                ("projection_image", "0".into()),
                ("norm_sums", "0".into()),
                ("nonce", level.nonce_bytes.to_string()),
                (
                    "other",
                    (level.evaluation_bytes + level.eor_bytes + level.stage3_bytes).to_string(),
                ),
                ("total", level.total_bytes().to_string()),
            ]),
        ),
    ])
}

/// The shipped schedule, exactly as `baseline::load` reproduces it from the catalog
/// artifact.
/// `catalog`, or `catalog-proof-first` for a schedule selected with cost before setup.
pub(crate) fn catalog_row_name(baseline: &Baseline) -> &'static str {
    match baseline.selection {
        SelectionPolicyId::MinExactProofAndWorkThenFirstDirectSetupStudy => "catalog-proof-first",
        SelectionPolicyId::MinFirstDirectSetupThenExactProofAndWorkV5
        | SelectionPolicyId::MinPaddedSetupEnvelopeThenFirstDirectThenExactProofAndWorkV6 => {
            "catalog"
        }
    }
}

pub(crate) fn catalog_row(baseline: &Baseline) -> String {
    let meta = RowMeta {
        row: catalog_row_name(baseline),
        label: format!("production schedule ({})", baseline.origin),
        provable: None,
        status: "shipped",
    };
    let levels: Vec<String> = baseline
        .levels
        .iter()
        .enumerate()
        .map(|(index, level)| catalog_level(baseline, index, level))
        .collect();
    let terminal = &baseline.terminal;
    let field_bytes = baseline.field_bits as usize / 8;
    let mut fields = header(
        &meta,
        baseline,
        baseline.total_bytes(),
        baseline.witness_cells(),
        Ok(baseline.setup.clone()),
    );
    fields.push(("source_artifact", text(&baseline.origin)));
    fields.push(("levels", format!("[{}]", levels.join(","))));
    fields.push((
        "terminal",
        object(&[
            ("ring_dims", object(&[("A", terminal.d_a.to_string())])),
            ("ranks", object(&[("A", terminal.n_a.to_string())])),
            ("blocks", terminal.live_blocks.to_string()),
            ("positions", terminal.positions_per_block.to_string()),
            (
                "z",
                object(&[
                    ("coeffs", terminal.z_coords.to_string()),
                    ("bytes", terminal.z_bytes.to_string()),
                    (
                        "encoding",
                        text(&format!(
                            "golomb-rice low_bits={}",
                            terminal.z_rice_low_bits
                        )),
                    ),
                ]),
            ),
            (
                "e",
                object(&[
                    ("coeffs", (terminal.e_bytes / field_bytes).to_string()),
                    ("bytes", terminal.e_bytes.to_string()),
                ]),
            ),
            (
                "t",
                object(&[
                    ("coeffs", (terminal.t_bytes / field_bytes).to_string()),
                    ("bytes", terminal.t_bytes.to_string()),
                ]),
            ),
            ("framing", terminal.framing_bytes.to_string()),
            ("eor", terminal.eor_bytes.to_string()),
            ("nonce", terminal.nonce_bytes.to_string()),
            (
                "Z2_sq",
                optional(terminal.response_l2_sq_cap.map(|cap| cap.to_string())),
            ),
            ("i16_fit", text("modelled")),
            ("total", terminal.total_bytes().to_string()),
        ]),
    ));
    object(&fields)
}

fn challenge(family: &Family) -> String {
    object(&[
        ("shell", shell(family.kappa1, family.kappa2_sq)),
        ("kappa1", number(family.kappa1)),
        ("kappa2_sq", number(family.kappa2_sq)),
        ("Gamma", number(family.gamma)),
        ("filtered", family.filtered().to_string()),
        ("certified_acceptance", number(family.acceptance)),
        (
            "filter_not_selected_by_code",
            family.beyond_code.to_string(),
        ),
        (
            "draw",
            family.draw.as_ref().map_or_else(|| "null".into(), draw),
        ),
    ])
}

fn draw(draw: &Draw) -> String {
    object(&[
        ("family", text(draw.family.label())),
        ("count", draw.count.to_string()),
        ("symmetrized", "true".into()),
        (
            "symmetrization_bits",
            draw.symmetrization_bits().to_string(),
        ),
        (
            "pool",
            text(match draw.sizing {
                PoolSizing::Code => "code",
                PoolSizing::Sized => "sized",
            }),
        ),
        ("candidates", draw.candidates.to_string()),
        (
            "expected_candidates",
            format!("{:.1}", draw.expected_candidates()),
        ),
        (
            "expected_operator_norm_checks",
            format!("{:.1}", draw.expected_operator_norm_checks()),
        ),
        ("log2_run_out", number(draw.log2_run_out)),
        (
            "code_candidates",
            optional(draw.code_candidates.map(|pool| pool.to_string())),
        ),
        ("code_log2_run_out", number(draw.code_log2_run_out)),
    ])
}

/// The draw that needs the largest pool, with its level (`None` for the terminal).
fn largest_draw(plan: &Plan, first: usize) -> String {
    let draws = (first..)
        .zip(&plan.levels)
        .filter_map(|(index, level)| level.family.draw.map(|draw| (Some(index), draw)))
        .chain(plan.terminal.family.draw.map(|draw| (None, draw)));
    draws.max_by_key(|(_, draw)| draw.candidates).map_or_else(
        || "null".into(),
        |(index, found)| {
            object(&[
                ("level", optional(index.map(|index| index.to_string()))),
                ("draw", draw(&found)),
            ])
        },
    )
}

fn bits(model: &Model, dimension: usize, rank: usize, cells: usize, log2: f64) -> String {
    optional(
        sis::bits(
            model.field.estimator_profile,
            dimension,
            rank,
            (cells / dimension).max(1) as u64,
            log2,
        )
        .map(number),
    )
}

/// The store a witness takes from its deterministic cell bound: packed signed digits up
/// to 8 bits, I16, or I32.
fn store(bound: f64) -> &'static str {
    if bound <= f64::from(i8::MAX) {
        "packed"
    } else if bound <= f64::from(i16::MAX) {
        "i16"
    } else {
        "i32"
    }
}

/// What a level needs beyond the packed-digit kernels to consume a source of `store`: a
/// wide witness reaches only engines with a kernel for it. No
/// projected-L2 level opens a Stage-1 session and the binary root reads only the committed
/// root, so no wide store reaches the Stage-1 digit range, the compact quotient prefix or
/// the binary root.
fn needs(store: &str, subring: Option<usize>, extension_degree: usize) -> Vec<&'static str> {
    let mut needs = Vec::new();
    if store == "i32" {
        needs.push("I32 witness cells");
    }
    if store == "i16" || store == "i32" {
        if subring.is_some() {
            needs.push("I16 coefficient-packing kernel");
        } else if extension_degree > 1 {
            needs.push("I16 tensor-packing kernel");
        }
    }
    needs
}

/// The store of a level's source: the root is the committed witness, read through the
/// root's own path rather than a recursive witness store.
fn source_store(index: usize, source: &Witness) -> &'static str {
    if index == 0 {
        "root"
    } else {
        store(source.cell_bound)
    }
}

fn strings(values: &[&str]) -> String {
    format!(
        "[{}]",
        values
            .iter()
            .map(|value| text(value))
            .collect::<Vec<_>>()
            .join(",")
    )
}

/// Per-attempt completeness of one capped fold acceptance at the schedule's level count:
/// the margin left after aborts and pool run-out, and the largest true `beta` it would
/// tolerate with `beta = 0` in the cap: `t * (1 - p_req - aborts - run_out) - 1`. Signed
/// Galois symmetrization makes a filtered draw's response mean exact, so `beta` is 0 and
/// the tolerance is informational.
fn completeness(model: &Model, levels: f64, family: &Family) -> (f64, String) {
    let margin = model.attempt_slack(levels) - family.draw.map_or(0.0, |draw| draw.run_out);
    let beta = model.axes.caps.response_margin() * margin;
    (
        beta,
        object(&[
            ("margin_left", format!("{margin:.6e}")),
            ("beta_tolerated", format!("{beta:.6e}")),
        ]),
    )
}

fn searched_level(
    model: &Model,
    index: usize,
    source: &Witness,
    level: &Level,
    root_inner: Option<u32>,
    levels: f64,
    gain: Option<FilterGain>,
) -> String {
    let response = &level.response;
    let source_store = source_store(index, source);
    let commitment_basis = (source.commit_digits > 1).then_some(root_inner).flatten();
    object(&[
        ("index", index.to_string()),
        (
            "witness",
            object(&[
                (
                    "ring_elems",
                    (source.cells / level.geometry.d_a).to_string(),
                ),
                ("field_coeffs", source.cells.to_string()),
            ]),
        ),
        (
            "next_witness",
            object(&[
                ("field_coeffs", level.output.cells.to_string()),
                (
                    "segments",
                    segments(
                        level.z_cells,
                        level.e_cells,
                        level.t_cells,
                        level.quotient_cells,
                        level.compression_cells,
                        level.output.cells,
                    ),
                ),
            ]),
        ),
        (
            "ring_dims",
            object(&[
                ("A", level.geometry.d_a.to_string()),
                ("B", level.d_b.to_string()),
                ("D", level.d_d.to_string()),
                (
                    "challenge",
                    level
                        .geometry
                        .subring
                        .unwrap_or(level.geometry.d_a)
                        .to_string(),
                ),
            ]),
        ),
        (
            "ranks",
            object(&[
                ("A", level.n_a.to_string()),
                ("B", level.n_b.to_string()),
                ("D", level.n_d.to_string()),
            ]),
        ),
        ("q_bits", model.field.bits.to_string()),
        (
            "log_basis",
            object(&[
                (
                    "inner",
                    optional(commitment_basis.map(|basis| basis.to_string())),
                ),
                ("open", level.log_basis_e.to_string()),
                ("outer", level.log_basis_t.to_string()),
                (
                    "response",
                    optional((response.planes > 1).then(|| response.log_basis.to_string())),
                ),
            ]),
        ),
        (
            "digits",
            object(&[
                ("inner", source.commit_digits.to_string()),
                ("z", response.planes.to_string()),
                ("e", level.digits_e.to_string()),
                ("t", level.digits_t.to_string()),
            ]),
        ),
        ("blocks", level.blocks.to_string()),
        ("slices", level.slices.to_string()),
        ("positions", level.geometry.positions.to_string()),
        ("chunks", "1".into()),
        ("claims", "1".into()),
        (
            "packing",
            packing(level.geometry.subring, model.field.claim_ext_degree),
        ),
        ("challenge", challenge(&level.family)),
        ("filter_gain_bytes", filter_gain(gain)),
        ("rank_rule", rank_rule(level.rank_rule)),
        ("completeness", completeness(model, levels, &level.family).1),
        ("source_store", text(source_store)),
        (
            "needs",
            strings(&needs(
                source_store,
                level.geometry.subring,
                model.field.claim_ext_degree,
            )),
        ),
        ("norm_route", text("projected-l2")),
        (
            "lift",
            object(&[
                ("route", text(response.route.label())),
                ("H_bits", number(level.log2_lift)),
                (
                    "Q_bits",
                    number(level.log2_lift + level.projection.log2_slack),
                ),
                ("projections", level.projections.to_string()),
                ("topology", text(level.projection.topology)),
                ("elem_bits", level.projection.elem_bits.to_string()),
            ]),
        ),
        (
            "caps",
            object(&[
                ("z_linf", number(response.cell_bound.ceil())),
                ("S_max", number(source.energy)),
                ("Z2_sq", number(response.response_cap)),
                ("log2_S_max", number(source.energy.log2())),
                ("log2_Z2_sq", number(response.response_cap.log2())),
            ]),
        ),
        (
            "commitment",
            text(if level.compressed {
                "compressed"
            } else {
                "raw"
            }),
        ),
        (
            "log2_collision_sq",
            object(&[
                ("A", number(level.log2_a_collision)),
                ("B", number(level.log2_b_collision)),
                ("D", number(level.log2_d_collision)),
            ]),
        ),
        (
            "sis_bits",
            object(&[
                (
                    "A",
                    bits(
                        model,
                        level.geometry.d_a,
                        level.n_a,
                        level.z_cells / response.planes,
                        level.log2_a_collision,
                    ),
                ),
                (
                    "B",
                    bits(
                        model,
                        level.d_b,
                        level.n_b,
                        level.t_cells,
                        level.log2_b_collision,
                    ),
                ),
                (
                    "D",
                    bits(
                        model,
                        level.d_d,
                        level.n_d,
                        level.e_cells,
                        level.log2_d_collision,
                    ),
                ),
            ]),
        ),
        ("nonce_bits", "null".into()),
        (
            "bytes",
            object(&[
                (
                    "commitments",
                    (level.payload_d_bytes + level.payload_b_bytes).to_string(),
                ),
                ("stage1_range", level.range_proof_bytes.to_string()),
                ("stage2", level.stage2_bytes.to_string()),
                ("projection_image", level.projection_bytes.to_string()),
                ("norm_sums", level.norm_sum_bytes.to_string()),
                ("nonce", level.nonce_bytes.to_string()),
                (
                    "other",
                    (level.evaluation_bytes + level.eor_bytes).to_string(),
                ),
                ("total", level.bytes().to_string()),
            ]),
        ),
    ])
}

/// The rank rule's two A ranks at a draw a same-shell filter is offered for; `null` elsewhere.
fn rank_rule(rule: Option<RankRule>) -> String {
    rule.map_or_else(
        || "null".into(),
        |rule| {
            object(&[
                (
                    "n_a_filtered",
                    optional(rule.filtered_n_a.map(|n| n.to_string())),
                ),
                (
                    "n_a_unfiltered",
                    optional(rule.unfiltered_n_a.map(|n| n.to_string())),
                ),
                ("pool_admits", rule.admitted.to_string()),
                ("fired", rule.fired().to_string()),
            ])
        },
    )
}

/// What a filtered draw buys against the same schedule with it unfiltered; `null` for an
/// unfiltered draw.
fn filter_gain(gain: Option<FilterGain>) -> String {
    match gain {
        None => "null".into(),
        Some(FilterGain::Bytes(bytes)) => bytes.to_string(),
        Some(FilterGain::Required) => text("required"),
    }
}

pub(crate) fn plan_row(
    meta: &RowMeta,
    baseline: &Baseline,
    model: &Model,
    cache: &mut ProjectionCache,
    plan: &Plan,
) -> String {
    let gains = plan.filter_gains(model, cache);
    let first = plan.prefix.map_or(0, |prefix| prefix.levels);
    let root = &plan.root.witness;
    let root_inner = plan.root.inner_log_basis;
    let sources = std::iter::once(root).chain(plan.levels.iter().map(|level| &level.output));
    let mut levels: Vec<String> = baseline.levels[..first]
        .iter()
        .enumerate()
        .map(|(index, level)| catalog_level(baseline, index, level))
        .collect();
    let schedule_levels = (first + plan.levels.len() + 1) as f64;
    levels.extend(
        (first..)
            .zip(sources.clone().zip(&plan.levels).zip(&gains))
            .map(|(index, ((source, level), &gain))| {
                searched_level(
                    model,
                    index,
                    source,
                    level,
                    root_inner,
                    schedule_levels,
                    gain,
                )
            }),
    );
    let mut row_needs: Vec<&str> = (first..)
        .zip(sources.clone().zip(&plan.levels))
        .flat_map(|(index, (source, level))| {
            needs(
                source_store(index, source),
                level.geometry.subring,
                model.field.claim_ext_degree,
            )
        })
        .collect();
    let terminal_source = sources.clone().last().copied().unwrap_or(*root);
    let terminal_store = source_store(first + plan.levels.len(), &terminal_source);
    if terminal_store == "i32" {
        row_needs.push("I32 witness cells");
    }
    let labels: Vec<String> = (first..)
        .take(plan.levels.len())
        .map(|index| format!("L{index}"))
        .chain(std::iter::once("T".to_string()))
        .collect();
    let filtered: Vec<(&String, &Family, Option<FilterGain>)> = labels
        .iter()
        .zip(plan.families())
        .zip(&gains)
        .filter(|((_, family), _)| family.filtered())
        .map(|((label, family), &gain)| (label, family, gain))
        .collect();
    if filtered.iter().any(|(_, family, _)| family.beyond_code) {
        row_needs.push("evaluation-trace 256/512 filter");
    }
    let rules: Vec<RankRule> = plan
        .levels
        .iter()
        .map(|level| level.rank_rule)
        .chain(std::iter::once(plan.terminal.rank_rule))
        .flatten()
        .collect();
    row_needs.sort_unstable();
    row_needs.dedup();
    let min_beta = filtered
        .iter()
        .map(|(_, family, _)| completeness(model, schedule_levels, family).0)
        .min_by(f64::total_cmp);
    let gain_total: i64 = filtered
        .iter()
        .filter_map(|(_, _, gain)| match gain {
            Some(FilterGain::Bytes(bytes)) => Some(*bytes),
            _ => None,
        })
        .sum();
    let terminal = &plan.terminal;
    let field_bytes = model.field.bytes;
    let i16_fit = if model.axes.caps == crate::model::Caps::Typical {
        "modelled"
    } else if model.axes.terminal_escape {
        "escape"
    } else {
        "proved"
    };
    let setup = setup::plan(baseline, model, plan).map_err(|error| error.to_string());
    let mut fields = header(meta, baseline, plan.bytes(), plan.witness_cells(), setup);
    fields.push(("pool_run_out_enforced", "true".into()));
    fields.push((
        "cell_bound",
        text(match model.axes.coefficients {
            _ if model.axes.caps.is_typical() => "modelled",
            CoefficientBound::Deterministic => "deterministic",
            CoefficientBound::Tail { .. } => "tail",
        }),
    ));
    fields.push(("schedule_levels", schedule_levels.to_string()));
    fields.push((
        "attempt_slack",
        format!("{:.6e}", model.attempt_slack(schedule_levels)),
    ));
    fields.push(("beta_assumed", "0".into()));
    fields.push((
        "beta_basis",
        text(if filtered.is_empty() {
            "unfiltered"
        } else {
            "symmetrized"
        }),
    ));
    fields.push((
        "i32_witness_cells_allowed",
        (!model.axes.i16_cells_only).to_string(),
    ));
    fields.push((
        "min_beta_tolerated",
        optional(min_beta.map(|beta| format!("{beta:.6e}"))),
    ));
    fields.push((
        "filtered_draws",
        format!(
            "[{}]",
            filtered
                .iter()
                .map(|(label, family, gain)| object(&[
                    ("draw", text(label)),
                    (
                        "family",
                        text(family.draw.map_or("", |draw| draw.family.label())),
                    ),
                    ("filter_gain_bytes", filter_gain(*gain)),
                ]))
                .collect::<Vec<_>>()
                .join(",")
        ),
    ));
    fields.push(("filter_gain_bytes_total", gain_total.to_string()));
    fields.push((
        "symmetrization_bits_total",
        filtered
            .iter()
            .filter_map(|(_, family, _)| family.draw.map(|draw| draw.symmetrization_bits()))
            .sum::<usize>()
            .to_string(),
    ));
    // Draws that want a filter the pool run-out limit refuses at the code's pool lengths. An
    // ET-64 draw on the production shell whose filter shell the limit refuses is listed too,
    // though the search does not say whether that shell would have won.
    let terminal_geometry = Geometry {
        d_a: terminal.d_a,
        subring: None,
        positions: terminal.positions,
        draw: terminal.draw,
    };
    let blocked: Vec<String> = labels
        .iter()
        .zip(
            plan.levels
                .iter()
                .map(|level| (level.geometry, level.blocks, level.rank_rule))
                .chain(std::iter::once((
                    terminal_geometry,
                    terminal.blocks,
                    terminal.rank_rule,
                ))),
        )
        .filter_map(|(label, (geometry, blocks, rule))| {
            if rule.is_some_and(|rule| rule.wanted() && !rule.admitted) {
                return Some(text(&format!("{label}: rank rule, W={blocks}")));
            }
            (geometry.draw == DrawChoice::RankRule
                && model.filter_shell_admitted(&geometry, blocks) == Some(false))
            .then(|| text(&format!("{label}: ET-64 filter shell, W={blocks}")))
        })
        .collect();
    fields.push(("pool_run_out_blocked", format!("[{}]", blocked.join(","))));
    fields.push(("rank_rule_draws", rules.len().to_string()));
    fields.push((
        "rank_rule_fired",
        rules.iter().filter(|rule| rule.fired()).count().to_string(),
    ));
    fields.push((
        "filter_shell_draws",
        plan.levels
            .iter()
            .map(|level| level.geometry.draw)
            .chain(std::iter::once(plan.terminal.draw))
            .filter(|&draw| draw == DrawChoice::FilterShell)
            .count()
            .to_string(),
    ));
    fields.push(("needs", strings(&row_needs)));
    fields.push(("largest_pool", largest_draw(plan, first)));
    fields.push(("projections_total", plan.projections().to_string()));
    fields.push(("sumchecks_total", plan.levels.len().to_string()));
    fields.push(("levels", format!("[{}]", levels.join(","))));
    fields.push((
        "terminal",
        object(&[
            ("ring_dims", object(&[("A", terminal.d_a.to_string())])),
            ("ranks", object(&[("A", terminal.n_a.to_string())])),
            ("blocks", terminal.blocks.to_string()),
            ("positions", terminal.positions.to_string()),
            ("challenge", challenge(&terminal.family)),
            (
                "filter_gain_bytes",
                filter_gain(gains.last().copied().flatten()),
            ),
            ("rank_rule", rank_rule(terminal.rank_rule)),
            (
                "completeness",
                completeness(model, schedule_levels, &terminal.family).1,
            ),
            ("source_store", text(terminal_store)),
            (
                "z",
                object(&[
                    ("coeffs", (terminal.positions * terminal.d_a).to_string()),
                    ("bytes", terminal.z_bytes.to_string()),
                    (
                        "encoding",
                        text(&format!(
                            "golomb-rice low_bits={}{}{}",
                            terminal.rice_low_bits,
                            if model.axes.rice_searched {
                                " (searched)"
                            } else {
                                ""
                            },
                            if model.axes.caps == crate::model::Caps::Typical {
                                ", scheduled budget"
                            } else {
                                ", L2 planner bound"
                            }
                        )),
                    ),
                    ("rice_search_saving", terminal.best_rice_saving.to_string()),
                ]),
            ),
            (
                "e",
                object(&[
                    ("coeffs", (terminal.e_bytes / field_bytes).to_string()),
                    ("bytes", terminal.e_bytes.to_string()),
                ]),
            ),
            (
                "t",
                object(&[
                    ("coeffs", (terminal.t_bytes / field_bytes).to_string()),
                    ("bytes", terminal.t_bytes.to_string()),
                ]),
            ),
            ("framing", terminal.framing_bytes.to_string()),
            ("eor", terminal.eor_bytes.to_string()),
            ("nonce", terminal.nonce_bytes.to_string()),
            ("log2_Z2_sq", number(terminal.log2_response_cap)),
            ("log2_collision_sq_A", number(terminal.log2_a_collision)),
            ("coefficient_bound", number(terminal.coefficient_bound)),
            ("i16_fit", text(i16_fit)),
            ("total", terminal.bytes().to_string()),
        ]),
    ));
    object(&fields)
}

/// Write `contents` to `path` through a temporary file, so a reader never sees a partial
/// file.
pub(crate) fn write_atomic(path: &Path, contents: &str) -> Result<(), StudyError> {
    let temporary = path.with_extension("tmp");
    fs::write(&temporary, contents)?;
    fs::rename(&temporary, path)?;
    Ok(())
}
