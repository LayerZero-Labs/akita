//! Machine-readable schedules: one JSON object per row, for the study's report artifact.
//! Field definitions: `README.md` beside the JSON output.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::baseline::{Baseline, BaselineLevel};
use crate::model::{Family, Level, Model, Witness, ZRoute};
use crate::pool::{Draw, PoolSizing};
use crate::search::Plan;
use crate::sis;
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
) -> Vec<(&'static str, String)> {
    vec![
        ("row", text(meta.row)),
        ("label", text(&meta.label)),
        (
            "provable",
            optional(meta.provable.map(|value| value.to_string())),
        ),
        ("status", text(meta.status)),
        ("case", text(baseline.case.label)),
        ("total_bytes", total.to_string()),
        (
            "vs_catalog_bytes",
            (total as i64 - baseline.case.catalog_bytes as i64).to_string(),
        ),
        ("next_witness_cells_total", cells.to_string()),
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
            text(if level.a_route.starts_with("Linf") {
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
pub(crate) fn catalog_row(baseline: &Baseline, artifact: &str) -> String {
    let meta = RowMeta {
        row: "catalog",
        label: format!("shipped catalog schedule ({artifact})"),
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
    );
    fields.push(("source_artifact", text(artifact)));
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
        ("filtered", (family.gamma < family.kappa1).to_string()),
        ("certified_acceptance", number(family.acceptance)),
        (
            "filter_not_selected_by_code_today",
            family.research_filter.to_string(),
        ),
        ("unfiltered_by_d26", family.unfiltered_by_d26.to_string()),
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
        (
            "pool",
            text(match draw.sizing {
                PoolSizing::Code => "code",
                PoolSizing::Sized => "sized",
            }),
        ),
        ("candidates", draw.candidates.to_string()),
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

fn searched_level(
    model: &Model,
    index: usize,
    source: &Witness,
    level: &Level,
    root_inner: Option<u32>,
) -> String {
    let response = &level.response;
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
        ("positions", level.geometry.positions.to_string()),
        ("chunks", "1".into()),
        ("claims", "1".into()),
        (
            "packing",
            packing(level.geometry.subring, model.field.claim_ext_degree),
        ),
        ("challenge", challenge(&level.family)),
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
                ("limb_gram", level.limb_gram_bytes.to_string()),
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

/// One searched schedule. `root` is the source its first level folds.
pub(crate) fn plan_row(
    meta: &RowMeta,
    baseline: &Baseline,
    model: &Model,
    root: &Witness,
    plan: &Plan,
) -> String {
    let first = plan.prefix.map_or(0, |prefix| prefix.levels);
    let root_inner = baseline.levels.first().map(|level| level.inner_log_basis);
    let sources = std::iter::once(root).chain(plan.levels.iter().map(|level| &level.output));
    let mut levels: Vec<String> = baseline.levels[..first]
        .iter()
        .enumerate()
        .map(|(index, level)| catalog_level(baseline, index, level))
        .collect();
    levels.extend(
        (first..)
            .zip(sources.clone().zip(&plan.levels))
            .map(|(index, (source, level))| {
                searched_level(model, index, source, level, root_inner)
            }),
    );
    let terminal = &plan.terminal;
    let field_bytes = model.field.bytes;
    let i16_fit = if model.axes.caps == crate::model::Caps::Typical {
        "modelled"
    } else if model.axes.terminal_escape {
        "escape"
    } else {
        "proved"
    };
    let mut fields = header(meta, baseline, plan.bytes(), plan.witness_cells());
    fields.push(("d26_enforced", "true".into()));
    fields.push(("attempt_slack", number(model.attempt_slack())));
    fields.push(("largest_pool", largest_draw(plan, first)));
    fields.push(("projections_total", plan.projections().to_string()));
    fields.push((
        "sumchecks_total",
        plan.levels
            .iter()
            .map(|level| 1 + usize::from(level.response.route == ZRoute::LimbGram))
            .sum::<usize>()
            .to_string(),
    ));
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
