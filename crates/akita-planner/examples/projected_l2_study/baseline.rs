//! Exact level-by-level description of a shipped schedule.
//!
//! Every number here comes from the production formulas: the catalog row, the
//! witness layout, the per-level proof layout, the terminal response estimate
//! and the transcript grinding plan. Nothing is modelled.

use std::fs;
use std::path::PathBuf;

use akita_challenges::FoldChallengeDistribution;
use akita_params::{
    derive_transcript_grinding_plan_from_public_shape, extension_opening_reduction_level_bytes,
    field_bytes, nonterminal_level_layout, terminal_response_planner_bytes, ChallengeFieldOrder,
    CommitmentPayloadMode, CommittedGroupParams, FoldSchedule, FoldSuccessor, GrindingSite,
    InnerCommitSecurityRoute, OpeningMethod, PolynomialGroupLayout, RelationQuotientPlan,
    RelationWitnessGeometry, RingRelationMode, ScheduleLookupKey, SumcheckProtocol, WitnessLayout,
    SCHEDULE_ARTIFACT_SET, TERMINAL_BLOCK_DIGEST_BYTES,
};
use akita_planner::generated_families::ALL_GENERATED_FAMILIES;
use akita_schedules::planner_support::nonterminal_level_payload_bytes;
use akita_schedules::{
    expanded_schedule_proof_estimate_bytes, PlannerPolicy, ValidatedScheduleCatalog,
};

use crate::StudyError;

/// One opening shape of the study.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Case {
    pub(crate) label: &'static str,
    pub(crate) family: &'static str,
    pub(crate) num_vars: usize,
    pub(crate) catalog_bytes: usize,
}

impl Case {
    /// The committed source is unit one-hot rather than dense field elements.
    pub(crate) fn one_hot(&self) -> bool {
        self.family.ends_with("onehot")
    }
}

pub(crate) const CASES: &[Case] = &[
    Case {
        label: "fp128-dense-26",
        family: "fp128_dense",
        num_vars: 26,
        catalog_bytes: 77_707,
    },
    Case {
        label: "fp128-onehot-30",
        family: "fp128_onehot",
        num_vars: 30,
        catalog_bytes: 76_321,
    },
    Case {
        label: "fp64-dense-26",
        family: "fp64_dense",
        num_vars: 26,
        catalog_bytes: 75_062,
    },
];

/// Shape and exact bytes of one shipped non-terminal level.
#[derive(Clone, Debug)]
pub(crate) struct BaselineLevel {
    pub(crate) d_a: usize,
    pub(crate) d_b: usize,
    pub(crate) d_d: usize,
    pub(crate) n_a: usize,
    pub(crate) n_b: usize,
    pub(crate) n_d: usize,
    pub(crate) width_a: usize,
    pub(crate) width_b: usize,
    pub(crate) width_d: usize,
    pub(crate) live_blocks: usize,
    pub(crate) positions_per_block: usize,
    pub(crate) inner_log_basis: u32,
    pub(crate) inner_digits: usize,
    pub(crate) outer_log_basis: u32,
    pub(crate) outer_digits: usize,
    pub(crate) open_log_basis: u32,
    pub(crate) open_digits: usize,
    pub(crate) fold_digits: usize,
    /// Challenge subring of coefficient packing, `None` for the evaluation-trace method.
    pub(crate) subring: Option<usize>,
    pub(crate) quotient_lift: bool,
    pub(crate) compressed: bool,
    pub(crate) challenge: FoldChallengeDistribution,
    pub(crate) a_route: String,
    /// Enforced response cap of the shipped selective-L2 route, where the level uses it.
    pub(crate) response_l2_sq_cap: Option<u128>,
    pub(crate) input_len: usize,
    pub(crate) output_len: usize,
    pub(crate) z_len: usize,
    pub(crate) e_len: usize,
    pub(crate) t_len: usize,
    pub(crate) quotient_len: usize,
    pub(crate) compression_len: usize,
    pub(crate) other_len: usize,
    pub(crate) rounds: usize,
    pub(crate) stage1_shape: String,
    pub(crate) opening_payload_bytes: usize,
    pub(crate) stage1_bytes: usize,
    pub(crate) stage2_bytes: usize,
    pub(crate) next_payload_bytes: usize,
    pub(crate) evaluation_bytes: usize,
    pub(crate) eor_bytes: usize,
    pub(crate) stage3_bytes: usize,
    pub(crate) nonce_bytes: usize,
    pub(crate) stage1_nonce_bytes: usize,
    pub(crate) outer_slices: usize,
    pub(crate) chunks: usize,
}

impl BaselineLevel {
    /// The level checks its digits with a range proof and keys A by an L-infinity bound.
    pub(crate) fn digit_range(&self) -> bool {
        self.a_route.starts_with("Linf")
    }

    pub(crate) fn total_bytes(&self) -> usize {
        self.opening_payload_bytes
            + self.stage1_bytes
            + self.stage2_bytes
            + self.next_payload_bytes
            + self.evaluation_bytes
            + self.eor_bytes
            + self.stage3_bytes
            + self.nonce_bytes
    }
}

/// Shape and exact bytes of the shipped terminal level.
#[derive(Clone, Debug)]
pub(crate) struct BaselineTerminal {
    pub(crate) d_a: usize,
    pub(crate) n_a: usize,
    pub(crate) live_blocks: usize,
    pub(crate) positions_per_block: usize,
    pub(crate) inner_log_basis: u32,
    pub(crate) input_len: usize,
    pub(crate) z_coords: usize,
    pub(crate) z_rice_low_bits: u32,
    pub(crate) z_scheduled_bytes: usize,
    pub(crate) response_l2_sq_cap: Option<u128>,
    pub(crate) challenge: FoldChallengeDistribution,
    pub(crate) t_bytes: usize,
    pub(crate) e_bytes: usize,
    pub(crate) z_bytes: usize,
    pub(crate) framing_bytes: usize,
    pub(crate) eor_bytes: usize,
    pub(crate) nonce_bytes: usize,
}

impl BaselineTerminal {
    pub(crate) fn total_bytes(&self) -> usize {
        self.t_bytes
            + self.e_bytes
            + self.z_bytes
            + self.framing_bytes
            + self.eor_bytes
            + self.nonce_bytes
    }
}

/// A shipped schedule with its exact per-level description.
pub(crate) struct Baseline {
    pub(crate) case: Case,
    pub(crate) claim_ext_degree: usize,
    pub(crate) grinding_order: ChallengeFieldOrder,
    pub(crate) field_bits: u32,
    pub(crate) challenge_field_bits: u32,
    pub(crate) levels: Vec<BaselineLevel>,
    pub(crate) terminal: BaselineTerminal,
}

impl Baseline {
    pub(crate) fn total_bytes(&self) -> usize {
        self.levels
            .iter()
            .map(BaselineLevel::total_bytes)
            .sum::<usize>()
            + self.terminal.total_bytes()
    }

    pub(crate) fn witness_cells(&self) -> usize {
        self.levels.iter().map(|level| level.output_len).sum()
    }
}

fn a_route_label(route: InnerCommitSecurityRoute) -> String {
    match route {
        InnerCommitSecurityRoute::Linf(key) => format!("Linf<={}", key.coeff_linf_bound),
        InnerCommitSecurityRoute::L2 {
            table_key,
            response_l2_sq_cap,
            ..
        } => format!(
            "L2 cap=2^{:.2} coll=2^{:.0}",
            (response_l2_sq_cap as f64).log2(),
            (table_key.collision_l2_sq as f64).log2()
        ),
        InnerCommitSecurityRoute::LinfSmallModulus { .. } => "small-modulus".to_string(),
    }
}

/// Nonce bytes of one level: `(all sites, the Stage 1 range and norm sites)`.
fn level_nonce_bytes(
    plan: &akita_params::GrindingPlan,
    level: usize,
) -> Result<(usize, usize), StudyError> {
    let (mut total, mut stage1) = (0usize, 0usize);
    for run in plan.runs() {
        if run.site().level() as usize != level {
            continue;
        }
        let bytes = run.nonce_max_bytes()?;
        total += bytes;
        if matches!(
            run.site(),
            GrindingSite::SumcheckRound {
                protocol: SumcheckProtocol::Stage1 | SumcheckProtocol::PhysicalL2,
                ..
            } | GrindingSite::Stage1InterstageBatch { .. }
                | GrindingSite::L2SubclaimBatch { .. }
                | GrindingSite::L2NormMerge { .. }
                | GrindingSite::L2VirtualBatch { .. }
        ) {
            stage1 += bytes;
        }
    }
    Ok((total, stage1))
}

fn describe_level(
    policy: &PlannerPolicy,
    params: &CommittedGroupParams,
    opening_layout: &akita_params::OpeningClaimsLayout,
    successor: FoldSuccessor<'_>,
    input_len: usize,
    output_len: usize,
    (nonce_bytes, stage1_nonce_bytes): (usize, usize),
) -> Result<BaselineLevel, StudyError> {
    let field_bits = policy.decomposition.field_bits();
    let challenge_field_bits = policy.challenge_field_bits()?;
    let payload =
        nonterminal_level_payload_bytes(policy, params, opening_layout, successor, output_len)?;
    let next_outer_payload = match successor {
        FoldSuccessor::Recursive(next) => Some(next),
        FoldSuccessor::Terminal(_) => None,
    };
    let layout = nonterminal_level_layout(
        field_bits,
        challenge_field_bits,
        params,
        payload.relation_geometry,
        next_outer_payload,
    )?;
    let base = field_bytes(field_bits);
    let challenge = field_bytes(challenge_field_bits);
    let opening_payload_bytes = layout.opening_payload_coeffs() * base;
    let stage2 = layout.stage2_sumcheck();
    let stage2_bytes = stage2.num_rounds() * stage2.degree_bound() * challenge;
    let next_payload_bytes = layout.next_outer_payload_coeffs() * base;
    let evaluation_bytes = challenge;
    let mut stage1_shape = layout
        .stage1_stages()
        .map(|stage| {
            format!(
                "{}r*deg{}+{}c",
                stage.sumcheck_proof.0, stage.sumcheck_proof.1, stage.child_claims
            )
        })
        .collect::<Vec<_>>()
        .join(" ");
    if let Some(norm) = layout.stage1_norm() {
        stage1_shape.push_str(&format!(
            " norm[{}sub+{}virt]",
            norm.subclaims, norm.virtual_evaluations
        ));
    }
    let direct_fixed = layout.encoded_len()?;
    let stage1_bytes =
        direct_fixed - opening_payload_bytes - stage2_bytes - next_payload_bytes - evaluation_bytes;
    let eor_bytes = payload.direct - direct_fixed;

    let relation_geometry =
        RelationWitnessGeometry::for_level(params, opening_layout, policy.claim_ext_degree)?;
    let witness = WitnessLayout::new(
        params,
        opening_layout,
        &relation_geometry,
        params.witness_chunk.num_chunks,
        RelationQuotientPlan::for_field_bits(params, field_bits)?,
    )?;
    let (mut z_len, mut e_len, mut t_len) = (0usize, 0usize, 0usize);
    for unit in witness.units() {
        z_len += unit.z_range().len();
        e_len += unit.e_range().len();
        t_len += unit.t_range().len();
    }
    let quotient_len: usize = witness
        .r_rows()
        .iter()
        .map(|row| row.range().len())
        .sum::<usize>()
        + witness
            .integer_quotient_rows()
            .iter()
            .map(|row| row.range().len())
            .sum::<usize>();
    let compression_len: usize = witness
        .compression_layers()
        .iter()
        .map(|layer| {
            layer
                .f_spans()
                .iter()
                .map(|(_, span)| span.range().len())
                .sum::<usize>()
                + layer.h_span().range().len()
        })
        .sum();
    let live = witness.live_coeff_len();
    if live != output_len {
        return Err(format!("witness layout length {live} != scheduled {output_len}").into());
    }
    let dims = params.role_dims();
    let inner = params.inner();
    let outer = params.outer();
    let open = params.open();
    let blocks = params.blocks();
    Ok(BaselineLevel {
        d_a: dims.inner,
        d_b: dims.outer,
        d_d: dims.opening,
        n_a: inner.matrix.output_rank(),
        n_b: outer.matrix.output_rank(),
        n_d: open.matrix.output_rank(),
        width_a: inner.matrix.input_width(),
        width_b: outer.matrix.input_width(),
        width_d: open.matrix.input_width(),
        live_blocks: blocks.live_blocks,
        positions_per_block: blocks.positions_per_block,
        inner_log_basis: inner.digits.log_basis,
        inner_digits: inner.digits.num_digits,
        outer_log_basis: outer.digits.log_basis,
        outer_digits: outer.digits.num_digits,
        open_log_basis: open.digits.log_basis,
        open_digits: open.digits.num_digits,
        fold_digits: params.num_digits_fold(),
        subring: match params.opening_method() {
            OpeningMethod::SubringCoefficientPacking {
                challenge_subring_dimension,
            } => Some(challenge_subring_dimension),
            OpeningMethod::EvaluationTrace => None,
        },
        quotient_lift: matches!(params.ring_relation_mode, RingRelationMode::QuotientLift),
        compressed: matches!(params.payload_mode, CommitmentPayloadMode::Compressed),
        challenge: params.fold_challenge_config(),
        a_route: a_route_label(inner.matrix.security_route()),
        response_l2_sq_cap: match inner.matrix.security_route() {
            InnerCommitSecurityRoute::L2 {
                response_l2_sq_cap, ..
            } => Some(response_l2_sq_cap),
            InnerCommitSecurityRoute::Linf(_)
            | InnerCommitSecurityRoute::LinfSmallModulus { .. } => None,
        },
        input_len,
        output_len,
        z_len,
        e_len,
        t_len,
        quotient_len,
        compression_len,
        other_len: output_len - z_len - e_len - t_len - quotient_len - compression_len,
        rounds: stage2.num_rounds(),
        stage1_shape,
        opening_payload_bytes,
        stage1_bytes,
        stage2_bytes,
        next_payload_bytes,
        evaluation_bytes,
        eor_bytes,
        stage3_bytes: payload.stage3,
        nonce_bytes,
        stage1_nonce_bytes,
        outer_slices: params.outer_slice_count().get(),
        chunks: params.witness_chunk.num_chunks,
    })
}

fn describe(
    case: Case,
    policy: PlannerPolicy,
    key: &ScheduleLookupKey,
    schedule: &FoldSchedule,
) -> Result<Baseline, StudyError> {
    let field_bits = policy.decomposition.field_bits();
    let challenge_field_bits = policy.challenge_field_bits()?;
    let plan = derive_transcript_grinding_plan_from_public_shape(
        schedule,
        &key.opening_layout()?,
        policy.transcript_grinding_order()?,
        policy.claim_ext_degree,
        None,
    )?;
    let nonterminal = schedule.recursive_folds.len() + 1;
    let mut levels = Vec::with_capacity(nonterminal);
    let mut predecessor_rounds = None;
    for level in 0..nonterminal {
        let fold = if level == 0 {
            &schedule.root
        } else {
            &schedule.recursive_folds[level - 1]
        };
        let opening_layout = match predecessor_rounds {
            None => key.opening_layout()?,
            Some(rounds) => fold
                .params
                .opening_layout_for_final_group(PolynomialGroupLayout::singleton(rounds))?,
        };
        let successor = schedule.recursive_folds.get(level).map_or_else(
            || FoldSuccessor::Terminal(&schedule.terminal),
            |next| FoldSuccessor::Recursive(&next.params),
        );
        let described = describe_level(
            &policy,
            &fold.params,
            &opening_layout,
            successor,
            fold.input_witness_len,
            fold.output_witness_len,
            level_nonce_bytes(&plan, level)?,
        )?;
        predecessor_rounds = Some(described.rounds);
        levels.push(described);
    }
    let terminal_rounds = predecessor_rounds.ok_or("schedule has no fold")?;
    let terminal = &schedule.terminal;
    let [group] = terminal.response_shape.layout.groups.as_slice() else {
        return Err("terminal response is not one group".into());
    };
    let base = field_bytes(field_bits);
    let planner_bytes = terminal_response_planner_bytes(
        field_bits,
        &terminal.response_shape,
        terminal.response_l2_sq_cap(),
    )?;
    let t_bytes = group.t_field_elems * base;
    let e_bytes = group.e_field_elems * base;
    let framing_bytes = 4 + TERMINAL_BLOCK_DIGEST_BYTES;
    let baseline_terminal = BaselineTerminal {
        d_a: terminal.d_a(),
        n_a: terminal.inner.matrix.output_rank(),
        live_blocks: terminal.blocks.live_blocks,
        positions_per_block: terminal.blocks.positions_per_block,
        inner_log_basis: terminal.inner.digits.log_basis,
        input_len: terminal.input_witness_len,
        z_coords: group.z_coords,
        z_rice_low_bits: group.z_rice_low_bits,
        z_scheduled_bytes: group.z_payload_bytes,
        response_l2_sq_cap: terminal.response_l2_sq_cap(),
        challenge: terminal.fold_challenge_config,
        t_bytes,
        e_bytes,
        z_bytes: planner_bytes - t_bytes - e_bytes - framing_bytes,
        framing_bytes,
        eor_bytes: extension_opening_reduction_level_bytes(
            challenge_field_bits,
            policy.claim_ext_degree,
            PolynomialGroupLayout::singleton(terminal_rounds),
        )?,
        nonce_bytes: level_nonce_bytes(&plan, nonterminal)?.0,
    };
    let estimate_bytes = expanded_schedule_proof_estimate_bytes(key, schedule, &policy)?;
    let baseline = Baseline {
        case,
        claim_ext_degree: policy.claim_ext_degree,
        grinding_order: policy.transcript_grinding_order()?,
        field_bits,
        challenge_field_bits,
        levels,
        terminal: baseline_terminal,
    };
    let attributed_nonces: usize = baseline
        .levels
        .iter()
        .map(|level| level.nonce_bytes)
        .sum::<usize>()
        + baseline.terminal.nonce_bytes;
    if attributed_nonces != plan.nonce_max_bytes() {
        return Err(format!(
            "nonce attribution {attributed_nonces} != plan total {}",
            plan.nonce_max_bytes()
        )
        .into());
    }
    if baseline.total_bytes() != estimate_bytes {
        return Err(format!(
            "component sum {} != production estimate {estimate_bytes}",
            baseline.total_bytes()
        )
        .into());
    }
    if estimate_bytes != case.catalog_bytes {
        return Err(format!(
            "production estimate {estimate_bytes} != catalog {}",
            case.catalog_bytes
        )
        .into());
    }
    Ok(baseline)
}

/// Load the shipped schedule of `case` and describe it with production code.
/// Catalog artifact of a case, relative to the repository root.
pub(crate) fn artifact(case: Case) -> String {
    format!("artifacts/{SCHEDULE_ARTIFACT_SET}/{}.aks", case.family)
}

pub(crate) fn load(case: Case) -> Result<Baseline, StudyError> {
    let family = ALL_GENERATED_FAMILIES
        .iter()
        .find(|family| family.family_name() == case.family)
        .ok_or_else(|| format!("unknown schedule family {}", case.family))?;
    let policy = (family.policy)();
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(artifact(case));
    let bytes = fs::read(&path).map_err(|error| format!("read {}: {error}", path.display()))?;
    let catalog = ValidatedScheduleCatalog::from_artifact_bytes(
        &bytes,
        case.family,
        &policy,
        family.ring_challenge_config,
    )?;
    for resolved in catalog.rows() {
        let profiles = resolved.profiles();
        if profiles.final_group.group.num_vars() != case.num_vars
            || profiles.final_group.group.num_polynomials() != 1
            || !profiles.precommitteds.is_empty()
        {
            continue;
        }
        let key = ScheduleLookupKey {
            root_accumulated_setup_prefix_len: 0,
            final_group: profiles.final_group.group,
            precommitteds: profiles.precommitteds.clone(),
        };
        return describe(case, policy, &key, resolved.schedule());
    }
    Err(format!(
        "{} has no single-polynomial row at {} variables",
        case.family, case.num_vars
    )
    .into())
}

fn challenge_label(challenge: FoldChallengeDistribution) -> String {
    format!("{challenge:?}")
        .replace("SignedSparse(SparseChallengeConfig { count_pm1: ", "pm1=")
        .replace(", count_pm2: ", " pm2=")
        .replace(" })", "")
}

/// Print the baseline tables of one case.
pub(crate) fn print(baseline: &Baseline) {
    let case = baseline.case;
    println!(
        "## baseline {}  ({} nv={}, base field {} bits, challenge field {} bits)",
        case.label, case.family, case.num_vars, baseline.field_bits, baseline.challenge_field_bits
    );
    println!("### shapes");
    println!("lvl | dA dB dD | nA nB nD | blocks x positions | inner(b,d) outer(b,d) open(b,d) fold_d | method relation payload | A route | challenge");
    for (index, level) in baseline.levels.iter().enumerate() {
        println!(
            "L{index} | {} {} {} | {} {} {} | {} x {} | (2^{},{}) (2^{},{}) (2^{},{}) {} | {} {} {} | {} | {}",
            level.d_a, level.d_b, level.d_d,
            level.n_a, level.n_b, level.n_d,
            level.live_blocks, level.positions_per_block,
            level.inner_log_basis, level.inner_digits,
            level.outer_log_basis, level.outer_digits,
            level.open_log_basis, level.open_digits,
            level.fold_digits,
            if level.subring.is_some() { "PACK" } else { "ET" },
            if level.quotient_lift { "quotient" } else { "reduced" },
            if level.compressed { "compressed" } else { "raw" },
            level.a_route,
            challenge_label(level.challenge),
        );
    }
    let terminal = &baseline.terminal;
    println!(
        "T  | {} - - | {} - - | {} x {} | (2^{},1) - - - | ET - clear | {} | {}",
        terminal.d_a,
        terminal.n_a,
        terminal.live_blocks,
        terminal.positions_per_block,
        terminal.inner_log_basis,
        terminal.response_l2_sq_cap.map_or_else(
            || "Linf".to_string(),
            |cap| format!("L2 cap=2^{:.2}", (cap as f64).log2())
        ),
        challenge_label(terminal.challenge),
    );
    println!("### matrix widths (ring elements) and witness segments (field coefficients)");
    println!("lvl | wA wB wD | input -> output | Z E T quotient compression other | rounds");
    for (index, level) in baseline.levels.iter().enumerate() {
        println!(
            "L{index} | {} {} {} | {} -> {} | {} {} {} {} {} {} | {}",
            level.width_a,
            level.width_b,
            level.width_d,
            level.input_len,
            level.output_len,
            level.z_len,
            level.e_len,
            level.t_len,
            level.quotient_len,
            level.compression_len,
            level.other_len,
            level.rounds,
        );
    }
    println!(
        "T  | - - - | {} -> clear | z_coords={} rice_low_bits={} scheduled_z_bytes={}",
        terminal.input_len, terminal.z_coords, terminal.z_rice_low_bits, terminal.z_scheduled_bytes
    );
    println!("### bytes");
    println!("lvl | opening_payload stage1 stage2 next_payload evaluation eor stage3 nonces | total | stage1 shape");
    for (index, level) in baseline.levels.iter().enumerate() {
        println!(
            "L{index} | {} {} {} {} {} {} {} {} | {} | {}",
            level.opening_payload_bytes,
            level.stage1_bytes,
            level.stage2_bytes,
            level.next_payload_bytes,
            level.evaluation_bytes,
            level.eor_bytes,
            level.stage3_bytes,
            level.nonce_bytes,
            level.total_bytes(),
            level.stage1_shape,
        );
    }
    println!(
        "T  | t={} e={} z={} framing={} eor={} nonces={} | {}",
        terminal.t_bytes,
        terminal.e_bytes,
        terminal.z_bytes,
        terminal.framing_bytes,
        terminal.eor_bytes,
        terminal.nonce_bytes,
        terminal.total_bytes(),
    );
    let sum = |pick: fn(&BaselineLevel) -> usize| baseline.levels.iter().map(pick).sum::<usize>();
    println!(
        "sum | payloads={} stage1={} stage2={} evaluations={} eor={} stage3={} nonces={} terminal_t={} terminal_e={} terminal_z={} | total={} catalog={} | next-witness cells={}",
        sum(|level| level.opening_payload_bytes + level.next_payload_bytes),
        sum(|level| level.stage1_bytes),
        sum(|level| level.stage2_bytes),
        sum(|level| level.evaluation_bytes),
        sum(|level| level.eor_bytes) + terminal.eor_bytes,
        sum(|level| level.stage3_bytes),
        sum(|level| level.nonce_bytes) + terminal.nonce_bytes,
        terminal.t_bytes,
        terminal.e_bytes,
        terminal.z_bytes + terminal.framing_bytes,
        baseline.total_bytes(),
        case.catalog_bytes,
        baseline.witness_cells(),
    );
    println!();
}
