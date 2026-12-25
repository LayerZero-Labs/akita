//! Text rendering of searched schedules.

use std::fmt::Write as _;

use crate::baseline::Baseline;
use crate::model::{Level, Model, ZRoute, OUTER_RING_DIMENSION};
use crate::proj::ProjectionLimit;
use crate::search::Plan;
use crate::sis;

fn method(level: &Level) -> String {
    level
        .geometry
        .subring
        .map_or("ET".to_string(), |subring| format!("PACK/{subring}"))
}

fn response(level: &Level) -> String {
    match level.response.route {
        ZRoute::Direct => "a:1 plane".to_string(),
        route => format!(
            "{}:2^{}x{}",
            route.label(),
            level.response.log_basis,
            level.response.planes
        ),
    }
}

/// Estimator bits of one instance at its exact width.
fn exact_bits(model: &Model, dimension: usize, rank: usize, cells: usize, log2: f64) -> String {
    sis::bits(
        model.field.estimator_profile,
        dimension,
        rank,
        (cells / dimension).max(1) as u64,
        log2,
    )
    .map_or("rejected".to_string(), |bits| {
        if bits.is_infinite() {
            "inf".to_string()
        } else {
            format!("{bits:.1}")
        }
    })
}

/// What stops each level from being cheaper.
fn binding(model: &Model, index: usize, level: &Level) -> String {
    let mut notes = Vec::new();
    let a_rank = level.n_a * level.geometry.d_a;
    let headroom = model.sis.threshold(a_rank) - level.log2_a_collision;
    if model.frozen_root.is_some() && index == 0 {
        notes.push(format!(
            "A frozen (headroom {headroom:.1} bits); B frozen, priced L-infinity as shipped with its range proof (the B column is its Euclidean price)"
        ));
    } else if level.n_a == 1 {
        notes.push(format!("A at rank 1 (headroom {headroom:.1} bits)"));
    } else {
        notes.push(format!("A SIS rank (headroom {headroom:.1} bits)"));
    }
    let cells = model.axes.cells;
    if level.log_basis_t == cells.digit_log_basis {
        notes.push("digit base at storage cap".to_string());
    }
    if level.response.planes > 1 && level.response.log_basis + 1 >= cells.response_bits {
        notes.push("response base at storage cap".to_string());
    }
    match level.joint_limit {
        Some(ProjectionLimit::Domain) => notes.push("projection domain nu<=26".to_string()),
        Some(ProjectionLimit::CellWidth) => notes.push("projection cell width".to_string()),
        Some(ProjectionLimit::Selector) => notes.push("lift budget".to_string()),
        None => {}
    }
    if model.field.bits == 64 && level.output.cell_bound > f64::from(1u32 << 18) {
        notes.push("cells above 2^18: limb splitting on the 64-bit field".to_string());
    }
    let modulus_bits = f64::from(model.field.bits);
    let lift_room = modulus_bits - level.log2_lift - level.projection.log2_slack;
    notes.push(format!("lift room {lift_room:.1} bits"));
    let outer =
        |rank: usize, log2: f64| model.sis.threshold(rank * OUTER_RING_DIMENSION) >= log2.ceil();
    let bucket_ok = model.sis.threshold(a_rank) >= level.log2_a_collision.ceil()
        && (model.frozen_root.is_some() && index == 0 || outer(level.n_b, level.log2_b_collision))
        && outer(level.n_d, level.log2_d_collision);
    if !bucket_ok {
        notes.push("a rank fails at the power-of-two bucket".to_string());
    }
    notes.join("; ")
}

pub(crate) fn plan(baseline: &Baseline, model: &Model, plan: &Plan) -> String {
    let mut out = String::new();
    let field = &model.field;
    let _ = writeln!(out, "lvl | method dA | blocks x positions | nA nB nD | response digits(t,e) payload | family k2^2 gamma | Z E T quotient compression = cells | rounds");
    let first = plan.prefix.map_or(0, |prefix| prefix.levels);
    if let Some(prefix) = plan.prefix {
        let _ = writeln!(
            out,
            "L0-L{} | catalog levels kept (coefficient packing, L-inf range proofs) | {} bytes | {} cells",
            prefix.levels - 1,
            prefix.bytes,
            prefix.cells
        );
    }
    for (index, level) in (first..).zip(&plan.levels) {
        let _ = writeln!(
            out,
            "L{index} | {} {} | {} x {} | {} {} {} | {} 2^{}x{},2^{}x{} {} | {} {:.1}{} | {} {} {} {} {} = {} | {}",
            method(level),
            level.geometry.d_a,
            level.blocks,
            level.geometry.positions,
            level.n_a,
            level.n_b,
            level.n_d,
            response(level),
            level.log_basis_t,
            level.digits_t,
            level.log_basis_e,
            level.digits_e,
            if level.compressed { "compressed" } else { "raw" },
            level.family.kappa2_sq,
            level.family.gamma,
            if level.family.research_filter { " RES" } else { "" },
            level.z_cells,
            level.e_cells,
            level.t_cells,
            level.quotient_cells,
            level.compression_cells,
            level.output.cells,
            level.rounds,
        );
    }
    let terminal = &plan.terminal;
    let _ =
        writeln!(
        out,
        "T  | ET {} | {} x {} | {} - - | clear, rice low bits {} | {} {:.1}{} | log2 cap {:.2}{}",
        terminal.d_a,
        terminal.blocks,
        terminal.positions,
        terminal.n_a,
        terminal.rice_low_bits,
        terminal.family.kappa2_sq,
        terminal.family.gamma,
        if terminal.family.research_filter { " RES" } else { "" },
        terminal.log2_response_cap,
        if terminal.exceeds_i16 {
            " | RESPONSE BOUND EXCEEDS the verifier's i16 decode"
        } else {
            ""
        },
    );
    let _ = writeln!(out, "lvl | opening_payload outer_payload projection norm_sums range_proof limb_gram stage2 evaluation eor nonces | total (baseline) | projections topology elem_bits | verifier ms");
    for (index, level) in (first..).zip(&plan.levels) {
        let _ = writeln!(
            out,
            "L{index} | {} {} {} {} {} {} {} {} {} {} | {} ({}) | {} x {} {}b | {:.2}",
            level.payload_d_bytes,
            level.payload_b_bytes,
            level.projection_bytes,
            level.norm_sum_bytes,
            level.range_proof_bytes,
            level.limb_gram_bytes,
            level.stage2_bytes,
            level.evaluation_bytes,
            level.eor_bytes,
            level.nonce_bytes,
            level.bytes(),
            baseline
                .levels
                .get(index)
                .map_or("-".to_string(), |shipped| shipped.total_bytes().to_string()),
            level.projections,
            level.projection.topology,
            level.projection.elem_bits,
            level.verifier_ms,
        );
    }
    let shipped = &baseline.terminal;
    let _ = writeln!(
        out,
        "T  | t={} e={} z={} framing={} eor={} nonces={} | {} ({}; shipped t={} e={} z={}) | a searched Rice width would save {}",
        terminal.t_bytes,
        terminal.e_bytes,
        terminal.z_bytes,
        terminal.framing_bytes,
        terminal.eor_bytes,
        terminal.nonce_bytes,
        terminal.bytes(),
        shipped.total_bytes(),
        shipped.t_bytes,
        shipped.e_bytes,
        shipped.z_bytes,
        terminal.best_rice_saving,
    );
    let _ = writeln!(out, "lvl | log2 collision^2 A B D | estimator bits at exact widths A B D | log2 lift H, slack | binding");
    for (index, level) in (first..).zip(&plan.levels) {
        let slices = model
            .frozen_root
            .filter(|_| index == 0)
            .map_or(1, |frozen| frozen.slices);
        let _ = writeln!(
            out,
            "L{index} | {:.1} {:.1} {:.1} | {} {} {} | {:.1}, {:.1} | {}",
            level.log2_a_collision,
            level.log2_b_collision,
            level.log2_d_collision,
            exact_bits(
                model,
                level.geometry.d_a,
                level.n_a,
                level.z_cells / level.response.planes,
                level.log2_a_collision
            ),
            exact_bits(
                model,
                level.d_b,
                level.n_b,
                level.t_cells / slices,
                level.log2_b_collision - (slices as f64).log2()
            ),
            exact_bits(
                model,
                OUTER_RING_DIMENSION,
                level.n_d,
                level.e_cells,
                level.log2_d_collision
            ),
            level.log2_lift,
            level.projection.log2_slack,
            binding(model, index, level),
        );
    }
    let terminal_headroom =
        model.sis.threshold(terminal.n_a * terminal.d_a) - terminal.log2_a_collision;
    let _ = writeln!(
        out,
        "T  | {:.1} - - | {} - - | terminal A headroom {:.1} bits{}",
        terminal.log2_a_collision,
        exact_bits(
            model,
            terminal.d_a,
            terminal.n_a,
            terminal.positions * terminal.d_a,
            terminal.log2_a_collision
        ),
        terminal_headroom,
        if model.sis.threshold(terminal.n_a * terminal.d_a) < terminal.log2_a_collision.ceil() {
            "; the rank fails at the power-of-two bucket"
        } else {
            ""
        },
    );
    let sumchecks: usize = plan
        .levels
        .iter()
        .map(|level| 1 + usize::from(level.response.route == ZRoute::LimbGram))
        .sum();
    let _ = writeln!(
        out,
        "sum | bytes={} (catalog {}, {:+}) | next-witness cells={} (catalog {}) | projections={} | sumchecks={} (degree 3 relation{}) | verifier model {:.2} ms | field {} bits",
        plan.bytes(),
        baseline.case.catalog_bytes,
        plan.bytes() as i64 - baseline.case.catalog_bytes as i64,
        plan.witness_cells(),
        baseline.witness_cells(),
        plan.projections(),
        sumchecks,
        if sumchecks > plan.levels.len() {
            ", degree 2 limb-Gram"
        } else {
            ""
        },
        plan.verifier_ms(),
        field.bits,
    );
    out
}

/// One line per run for the axis tables.
pub(crate) fn summary(baseline: &Baseline, plan: Option<&Plan>) -> String {
    let Some(plan) = plan else {
        return "no schedule".to_string();
    };
    let terminal = &plan.terminal;
    let fold_bytes: usize = plan.levels.iter().map(Level::bytes).sum();
    let max_blocks = plan
        .levels
        .iter()
        .map(|level| level.blocks)
        .max()
        .unwrap_or(0);
    format!(
        "{} bytes ({:+}) | {}folds {} in {} levels (max blocks {}), terminal {} (d={} nA={} {}x{}; t={} e={} z={}){} | cells {} | projections {} | {:.2} ms",
        plan.bytes(),
        plan.bytes() as i64 - baseline.case.catalog_bytes as i64,
        plan.prefix.map_or(String::new(), |prefix| format!(
            "catalog packed L0-L{} {} + ",
            prefix.levels - 1,
            prefix.bytes
        )),
        fold_bytes,
        plan.levels.len(),
        max_blocks,
        terminal.bytes(),
        terminal.d_a,
        terminal.n_a,
        terminal.blocks,
        terminal.positions,
        terminal.t_bytes,
        terminal.e_bytes,
        terminal.z_bytes,
        if terminal.exceeds_i16 { " >i16" } else { "" },
        plan.witness_cells(),
        plan.projections(),
        plan.verifier_ms(),
    )
}
