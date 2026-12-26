//! Calibration of the model against the shipped schedules.
//!
//! Every formula the projected L2 norm check keeps is evaluated on the shipped shapes and
//! compared with the bytes and witness lengths the production code reports.

use crate::baseline::{Baseline, BaselineLevel};
use crate::model::{
    filter_family, terminal_fixed_nonce_bytes, terminal_response_bytes, Caps, FieldModel, OpNorm,
    Shape, TERMINAL_FRAMING_BYTES, TYPICAL_MARGIN,
};
use crate::StudyError;

pub(crate) fn field_model(baseline: &Baseline) -> Result<FieldModel, StudyError> {
    FieldModel::new(
        baseline.field_bits,
        baseline.challenge_field_bits,
        baseline.claim_ext_degree,
        baseline.grinding_order,
    )
}

fn partial_width(baseline: &Baseline, level: &BaselineLevel) -> usize {
    level
        .subring
        .map_or(level.d_a, |subring| baseline.claim_ext_degree * subring)
}

pub(crate) fn shipped_shape(baseline: &Baseline, level: &BaselineLevel) -> Shape {
    Shape {
        blocks: level.live_blocks,
        positions: level.positions_per_block,
        commit_digits: level.inner_digits,
        d_a: level.d_a,
        partial_width: partial_width(baseline, level),
        quotient_lift: level.quotient_lift,
        n_a: level.n_a,
        b_image: level.n_b * level.outer_slices * level.d_b,
        d_image: level.n_d * level.d_d,
        digits_t: level.outer_digits,
        digits_e: level.open_digits,
        response_planes: level.fold_digits,
        compressed: level.compressed,
    }
}

#[derive(Default)]
struct Residual {
    real: usize,
    model: usize,
    worst: usize,
}

impl Residual {
    fn add(&mut self, real: usize, model: usize) {
        self.real += real;
        self.model += model;
        self.worst = self.worst.max(real.abs_diff(model));
    }

    fn print(&self, name: &str) {
        let percent = if self.real == 0 {
            0.0
        } else {
            100.0 * (self.model as f64 - self.real as f64) / self.real as f64
        };
        println!(
            "{name} | {} | {} | {} | {percent:+.3}%",
            self.real, self.model, self.worst
        );
    }
}

/// Root source energy: the unit entries of a one-hot source, or the digits of a dense
/// source under `caps` (uniform on the typical axis; the committed polynomial is arbitrary,
/// so a provable axis takes the worst case unless the root commitment carries a shift).
pub(crate) fn root_energy(baseline: &Baseline, caps: Caps, log_basis: u32, digits: usize) -> f64 {
    let cells = (1u64 << baseline.case.num_vars) as f64;
    if baseline.case.one_hot() {
        return cells / akita_params::sis::DEFAULT_UNIT_ONEHOT_SOURCE_CHUNK_SIZE as f64;
    }
    caps.field_digits(
        baseline.case.source_bits(baseline.field_bits),
        log_basis,
        cells * digits as f64,
    )
    .energy
}

/// Typical-axis energy model run along the shipped schedule, against the caps the shipped
/// selective-L2 levels enforce.
/// Typical-axis source energy of the shipped schedule after its first `levels` levels.
pub(crate) fn shipped_energy(baseline: &Baseline, levels: usize) -> f64 {
    let first = &baseline.levels[0];
    let mut energy = root_energy(
        baseline,
        Caps::Typical,
        first.inner_log_basis,
        first.inner_digits,
    );
    for level in baseline.levels.iter().take(levels) {
        let expected = level.challenge.challenge_l2_sq_max() as f64 * energy;
        let basis = f64::from(level.open_log_basis).exp2();
        let digit = basis * basis / 12.0;
        let plane = (level.z_len / level.fold_digits) as f64;
        let top_scale = basis.powi(level.fold_digits as i32 - 1);
        energy = Caps::Typical.tensor_packing(baseline.claim_ext_degree)
            * ((level.fold_digits - 1) as f64 * plane * digit
                + expected / (top_scale * top_scale)
                + plane / 12.0
                + (level.e_len + level.t_len + level.quotient_len) as f64 * digit
                + level.compression_len as f64 * 0.5);
    }
    energy
}

fn print_energy(baseline: &Baseline) {
    println!("### energy model on the shipped schedule (typical axis; informational)");
    println!("lvl | model log2 E|s|^2 | model log2 cap = 1.07*kappa2^2*E | shipped log2 cap");
    for (index, level) in baseline.levels.iter().enumerate() {
        let energy = shipped_energy(baseline, index);
        let expected = level.challenge.challenge_l2_sq_max() as f64 * energy;
        println!(
            "L{index} | {:.2} | {:.2} | {}",
            energy.log2(),
            (TYPICAL_MARGIN * expected).log2(),
            level
                .response_l2_sq_cap
                .map_or("-".to_string(), |cap| format!("{:.2}", (cap as f64).log2())),
        );
    }
    let energy = shipped_energy(baseline, baseline.levels.len());
    let terminal = &baseline.terminal;
    println!(
        "T | {:.2} | {:.2} | {}",
        energy.log2(),
        (TYPICAL_MARGIN * terminal.challenge.challenge_l2_sq_max() as f64 * energy).log2(),
        terminal
            .response_l2_sq_cap
            .map_or("-".to_string(), |cap| format!("{:.2}", (cap as f64).log2())),
    );
}

pub(crate) fn print(baseline: &Baseline, field: &FieldModel) -> Result<(), StudyError> {
    println!("## calibration {}", baseline.case.label());
    println!(
        "component | production | model on shipped shapes | worst level residual | total residual"
    );
    let names = [
        "z cells",
        "e cells",
        "t cells",
        "quotient cells",
        "compression cells",
        "relation rounds",
        "opening payload bytes",
        "outer payload bytes",
        "stage 2 bytes",
        "evaluation bytes",
        "extension-opening bytes",
        "nonce bytes outside stage 1",
    ];
    let mut residuals: Vec<Residual> = names.iter().map(|_| Residual::default()).collect();
    let mut predecessor_rounds = 0usize;
    for (index, level) in baseline.levels.iter().enumerate() {
        let shape = shipped_shape(baseline, level);
        let cells = field
            .cells(&shape)
            .ok_or("shipped shape outside the model")?;
        let total = cells.z + cells.e + cells.t + cells.quotient + cells.compression;
        let rounds = total.next_power_of_two().trailing_zeros() as usize;
        let (eor, eor_nonces) = if level.subring.is_none() {
            field.extension_opening_reduction(predecessor_rounds)
        } else {
            (0, 0)
        };
        let pairs = [
            (level.z_len, cells.z),
            (level.e_len, cells.e),
            (level.t_len, cells.t),
            (level.quotient_len, cells.quotient),
            (level.compression_len, cells.compression),
            (level.rounds, rounds),
            (
                level.opening_payload_bytes,
                field
                    .payload_bytes(shape.d_image, level.compressed)
                    .ok_or("opening image outside the compression chain")?,
            ),
            (
                index
                    .checked_sub(1)
                    .map_or(0, |previous| baseline.levels[previous].next_payload_bytes),
                if index == 0 {
                    0
                } else {
                    field
                        .payload_bytes(shape.b_image, level.compressed)
                        .ok_or("outer image outside the compression chain")?
                },
            ),
            (level.stage2_bytes, field.stage2_bytes(rounds)),
            (level.evaluation_bytes, field.challenge_bytes),
            (level.eor_bytes, eor),
            (
                level.nonce_bytes - level.stage1_nonce_bytes,
                field.level_fixed_nonce_bytes(
                    level.d_a,
                    level.live_blocks,
                    rounds,
                    level.compressed,
                ) + eor_nonces,
            ),
        ];
        for (residual, (real, model)) in residuals.iter_mut().zip(pairs) {
            residual.add(real, model);
        }
        predecessor_rounds = level.rounds;
    }
    for (name, residual) in names.iter().zip(&residuals) {
        residual.print(name);
    }

    let terminal = &baseline.terminal;
    let (t_bytes, e_bytes) = field
        .terminal_clear_bytes(terminal.live_blocks, terminal.n_a, terminal.d_a)
        .ok_or("terminal without blocks")?;
    let cap = terminal
        .response_l2_sq_cap
        .ok_or("shipped terminal has no L2 cap")?;
    let response =
        terminal_response_bytes(terminal.z_coords, cap).ok_or("terminal response bytes")?;
    let (eor, eor_nonces) = field.extension_opening_reduction(predecessor_rounds);
    for (name, real, model) in [
        ("terminal t bytes", terminal.t_bytes, t_bytes),
        ("terminal e bytes", terminal.e_bytes, e_bytes),
        ("terminal z bytes", terminal.z_bytes, response.bytes),
        (
            "terminal framing bytes",
            terminal.framing_bytes,
            TERMINAL_FRAMING_BYTES,
        ),
        ("terminal extension-opening bytes", terminal.eor_bytes, eor),
        (
            "terminal nonce bytes",
            terminal.nonce_bytes,
            terminal_fixed_nonce_bytes(terminal.live_blocks) + eor_nonces,
        ),
    ] {
        let mut residual = Residual::default();
        residual.add(real, model);
        residual.print(name);
    }
    println!(
        "terminal z: production low bits {} (scheduled budget {} bytes); model low bits {}; L2 planner bound at its best low bits {}: {} bytes",
        terminal.z_rice_low_bits,
        terminal.z_scheduled_bytes,
        response.low_bits,
        response.best_low_bits,
        response.best_bytes
    );
    let l2_family =
        filter_family(terminal.d_a, OpNorm::Code, false).ok_or("no terminal challenge family")?;
    println!(
        "terminal family: kappa2^2={} kappa1={} gamma={}",
        l2_family.kappa2_sq, l2_family.kappa1, l2_family.gamma
    );
    print_energy(baseline);
    Ok(())
}
