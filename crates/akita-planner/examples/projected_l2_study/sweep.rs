//! Terminal composition around the last fold of a searched schedule: the cheapest terminal
//! under each coefficient-bound limit after that fold (b), after one more fold (c), and
//! instead of it (d). Every option is priced by the search's own level and terminal
//! formulas and admissibility rules.

use crate::json::{number, object, text};
use crate::model::{
    Choice, DrawChoice, Geometry, Level, Model, Terminal, TerminalWire, Witness, ZRoute,
};
use crate::proj::ProjectionCache;
use crate::search::{Search, State};
use crate::StudyError;

/// Wider decodes of option (b), as log2 of the coefficient bound.
const WIDE_LIMIT_BITS: [u32; 4] = [16, 17, 18, 20];

/// One fold of the schedule to replay, written
/// `d_a/subring/positions/route/planes/log_basis/log_basis_t/log_basis_e/compressed/shell`,
/// with `subring` 0 for the evaluation-trace method, `compressed` 0 or 1, and `shell` 1 to
/// draw from the filter's own shell (`DrawChoice::FilterShell`), 2 to draw the production
/// shell unfiltered (`DrawChoice::Unfiltered`), 0 for the rank rule.
struct LevelSpec {
    geometry: Geometry,
    route: ZRoute,
    planes: usize,
    log_basis: u32,
    log_basis_t: u32,
    log_basis_e: u32,
    compressed: bool,
}

impl LevelSpec {
    fn parse(spec: &str) -> Result<Self, StudyError> {
        let fields: Vec<&str> = spec.split('/').collect();
        let [d_a, subring, positions, route, planes, log_basis, log_basis_t, log_basis_e, compressed, shell] =
            fields[..]
        else {
            return Err(format!("level spec `{spec}` does not have ten fields").into());
        };
        let subring: usize = subring.parse()?;
        Ok(Self {
            geometry: Geometry {
                d_a: d_a.parse()?,
                subring: (subring != 0).then_some(subring),
                positions: positions.parse()?,
                draw: match shell {
                    "1" => DrawChoice::FilterShell,
                    "2" => DrawChoice::Unfiltered,
                    _ => DrawChoice::RankRule,
                },
            },
            route: match route {
                "a" => ZRoute::Direct,
                "b" => ZRoute::Triangle,
                _ => return Err(format!("unknown z route `{route}`").into()),
            },
            planes: planes.parse()?,
            log_basis: log_basis.parse()?,
            log_basis_t: log_basis_t.parse()?,
            log_basis_e: log_basis_e.parse()?,
            compressed: compressed == "1",
        })
    }
}

/// Replays `specs` from `root`, then writes the sweep as one JSON object.
pub(crate) fn terminal_sweep(
    search: &Search,
    root: &Witness,
    specs: &[String],
    header: Vec<(&str, String)>,
) -> Result<String, StudyError> {
    let model = search.model;
    let mut cache = ProjectionCache::new(model.field.modulus);
    let first = model.prefix.map_or(0, |prefix| prefix.levels);
    let mut levels: Vec<Level> = Vec::new();
    let mut source = *root;
    for (index, spec) in (first..).zip(specs) {
        let spec = LevelSpec::parse(spec)?;
        let response = model
            .response_candidates(&source, &spec.geometry)
            .into_iter()
            .find(|option| {
                option.route == spec.route
                    && option.planes == spec.planes
                    && option.log_basis == spec.log_basis
            })
            .ok_or_else(|| format!("level {index}: no response matches the spec"))?;
        let choice = Choice {
            geometry: spec.geometry,
            response,
            log_basis_t: spec.log_basis_t,
            log_basis_e: spec.log_basis_e,
            compressed: spec.compressed,
        };
        let level = model
            .level(&mut cache, index, &source, &choice)
            .ok_or_else(|| format!("level {index}: the model rejects the replayed fold"))?;
        source = level.output;
        levels.push(level);
    }
    let Some((last, earlier)) = levels.split_last() else {
        return Err("the schedule has no fold level".into());
    };
    let earlier_bytes: usize = earlier.iter().map(Level::bytes).sum();
    let last_bytes = last.bytes();
    let terminal_input = last.output;
    let replayed = search
        .best_terminal(&terminal_input, model.terminal_wire())
        .ok_or("the replayed schedule has no terminal")?;

    let mut options = Vec::new();
    let baseline = search.best_terminal(&terminal_input, TerminalWire::I16);
    let baseline_total = baseline
        .as_ref()
        .map(|terminal| earlier_bytes + last_bytes + terminal.bytes());
    // `kept_last`: whether the schedule's last fold runs (options a-c) or is dropped (d).
    let mut push = |name: &str,
                    limit_bits: u32,
                    terminal: Option<&Terminal>,
                    extra: Option<&Level>,
                    kept_last: bool| {
        let extra_bytes = extra.map_or(0, Level::bytes);
        let last_bytes = if kept_last { last_bytes } else { 0 };
        let total =
            terminal.map(|terminal| earlier_bytes + last_bytes + extra_bytes + terminal.bytes());
        options.push(object(&[
            ("option", text(name)),
            ("limit_log2", limit_bits.to_string()),
            ("decode", text(if limit_bits > 15 { "i32" } else { "i16" })),
            (
                "terminal",
                terminal.map_or_else(|| "null".into(), |terminal| terminal_json(model, terminal)),
            ),
            (
                "extra_level",
                extra.map_or_else(|| "null".into(), level_json),
            ),
            ("last_level_bytes", last_bytes.to_string()),
            ("extra_level_bytes", extra_bytes.to_string()),
            (
                "last_plus_extra_plus_terminal",
                terminal.map_or_else(
                    || "null".into(),
                    |terminal| (last_bytes + extra_bytes + terminal.bytes()).to_string(),
                ),
            ),
            (
                "schedule_total",
                total.map_or_else(|| "null".into(), |total| total.to_string()),
            ),
            (
                "delta_vs_a",
                match (total, baseline_total) {
                    (Some(total), Some(baseline)) => (total as i64 - baseline as i64).to_string(),
                    _ => "null".into(),
                },
            ),
        ]));
    };
    let wide = |bits: u32| TerminalWire {
        limit: f64::from(bits).exp2() - 1.0,
    };
    push("a", 15, baseline.as_ref(), None, true);
    for bits in WIDE_LIMIT_BITS {
        let terminal = search.best_terminal(&terminal_input, wide(bits));
        push("b", bits, terminal.as_ref(), None, true);
    }
    let before_last = earlier.last().map_or(*root, |level| level.output);
    for (bits, wire) in std::iter::once((15, TerminalWire::I16))
        .chain(WIDE_LIMIT_BITS.into_iter().map(|bits| (bits, wide(bits))))
    {
        let terminal = search.best_terminal(&before_last, wire);
        push("d", bits, terminal.as_ref(), None, false);
    }
    let state = State::after(terminal_input, &levels);
    let mut extra: Vec<Level> = Vec::new();
    search.for_each_level(&mut cache, first + levels.len(), &state, |level| {
        extra.push(level);
    });
    for (bits, wire) in std::iter::once((15, TerminalWire::I16))
        .chain(WIDE_LIMIT_BITS.into_iter().map(|bits| (bits, wide(bits))))
    {
        let folded = extra
            .iter()
            .filter_map(|level| {
                let terminal = search.best_terminal(&level.output, wire)?;
                Some((level.bytes() + terminal.bytes(), level, terminal))
            })
            .min_by_key(|(cost, ..)| *cost);
        match folded {
            Some((_, level, terminal)) => push("c", bits, Some(&terminal), Some(level), true),
            None => push("c", bits, None, None, true),
        }
    }

    let mut fields = header;
    fields.extend([
        ("levels", levels.len().to_string()),
        (
            "replayed_total",
            (earlier_bytes + last_bytes + replayed.bytes()).to_string(),
        ),
        ("earlier_levels_bytes", earlier_bytes.to_string()),
        (
            "terminal_input",
            object(&[
                ("cells", terminal_input.cells.to_string()),
                ("log2_energy", number(terminal_input.energy.log2())),
                ("cell_bound", number(terminal_input.cell_bound)),
            ]),
        ),
        ("options", format!("[{}]", options.join(","))),
    ]);
    Ok(object(&fields))
}

fn terminal_json(model: &Model, terminal: &Terminal) -> String {
    let field_bytes = model.field.bytes;
    let z_coeffs = terminal.positions * terminal.d_a;
    object(&[
        ("d_a", terminal.d_a.to_string()),
        ("rank_A", terminal.n_a.to_string()),
        ("blocks", terminal.blocks.to_string()),
        ("positions", terminal.positions.to_string()),
        ("kappa1", number(terminal.family.kappa1)),
        ("coefficient_bound", number(terminal.coefficient_bound)),
        ("log2_Z2_sq", number(terminal.log2_response_cap)),
        ("log2_collision_sq_A", number(terminal.log2_a_collision)),
        ("z_coeffs", z_coeffs.to_string()),
        ("z_bytes", terminal.z_bytes.to_string()),
        (
            "z_bits_per_coeff",
            number(8.0 * terminal.z_bytes as f64 / z_coeffs as f64),
        ),
        ("rice_low_bits", terminal.rice_low_bits.to_string()),
        ("t_coeffs", (terminal.t_bytes / field_bytes).to_string()),
        ("t_bytes", terminal.t_bytes.to_string()),
        ("e_coeffs", (terminal.e_bytes / field_bytes).to_string()),
        ("e_bytes", terminal.e_bytes.to_string()),
        ("framing", terminal.framing_bytes.to_string()),
        ("eor", terminal.eor_bytes.to_string()),
        ("nonce", terminal.nonce_bytes.to_string()),
        ("total", terminal.bytes().to_string()),
    ])
}

fn level_json(level: &Level) -> String {
    object(&[
        ("d_a", level.geometry.d_a.to_string()),
        (
            "subring",
            level
                .geometry
                .subring
                .map_or_else(|| "null".into(), |subring| subring.to_string()),
        ),
        ("positions", level.geometry.positions.to_string()),
        ("blocks", level.blocks.to_string()),
        ("route", text(level.response.route.label())),
        ("z_planes", level.response.planes.to_string()),
        ("z_log_basis", level.response.log_basis.to_string()),
        ("rank_A", level.n_a.to_string()),
        ("B", text(&format!("{}@{}", level.n_b, level.d_b))),
        ("D", text(&format!("{}@{}", level.n_d, level.d_d))),
        (
            "commitment",
            text(if level.compressed {
                "compressed"
            } else {
                "raw"
            }),
        ),
        ("output_cells", level.output.cells.to_string()),
        ("bytes", level.bytes().to_string()),
    ])
}
