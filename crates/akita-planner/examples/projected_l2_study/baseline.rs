//! Exact level-by-level description of a shipped schedule.
//!
//! Every number here comes from the production formulas: the catalog row, the
//! witness layout, the per-level proof layout, the terminal response estimate
//! and the transcript grinding plan. Nothing is modelled.

use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use akita_challenges::FoldChallengeDistribution;
use akita_params::sis::{CommittedSourceClass, CommittedSourceContract, SisModulusProfileId};
use akita_params::{
    derive_transcript_grinding_plan_from_public_shape, extension_opening_reduction_level_bytes,
    field_bytes, nonterminal_level_layout, terminal_response_planner_bytes, ChallengeFieldOrder,
    CommitmentPayloadMode, CommittedGroupParams, FoldSchedule, FoldSuccessor, GrindingSite,
    InnerCommitSecurityRoute, OpeningMethod, PolynomialGroupLayout, RelationQuotientPlan,
    RelationWitnessGeometry, RingRelationMode, ScheduleLookupKey, SumcheckProtocol, WitnessLayout,
    SCHEDULE_ARTIFACT_SET, TERMINAL_BLOCK_DIGEST_BYTES,
};
use akita_planner::emit::{
    publish_artifact_outputs, render_schedule_artifact_outputs_with_validation,
    MaterializationDiagnostics,
};
use akita_planner::generated_families::{empty_emit_spec, GeneratedFamily, ALL_GENERATED_FAMILIES};
use akita_planner::InnerBasisSource;
use akita_schedules::planner_support::nonterminal_level_payload_bytes;
use akita_schedules::ChunkedWitnessCfg;
use akita_schedules::{
    expanded_schedule_proof_estimate_bytes, PlannerPolicy, SelectionPolicyId,
    ValidatedScheduleCatalog,
};

use crate::setup::{self, LevelShape, SetupAccount, TerminalShape};
use crate::StudyError;

/// Base field of a case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CaseField {
    Fp128,
    Fp64,
}

/// Committed source of a case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Source {
    /// Arbitrary field elements.
    Dense,
    /// Unit one-hot: one hot position per `DEFAULT_UNIT_ONEHOT_SOURCE_CHUNK_SIZE` coefficients.
    OneHot,
    /// `{0, 1}` coefficients with no one-hot condition: the dense family's policy with a
    /// `CommittedSourceClass::Bits` producer (`‖s‖∞ = 1`, `‖s‖² ≤ n`, one digit plane).
    Bits,
}

/// `log_commit_bound` of a bits source: one digit plane.
pub(crate) const BITS_LOG_COMMIT_BOUND: u32 = 1;

/// One opening shape of the study: a single polynomial of `num_vars` variables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Case {
    pub(crate) field: CaseField,
    pub(crate) source: Source,
    pub(crate) num_vars: usize,
}

impl Case {
    /// The committed source is unit one-hot rather than dense field elements.
    pub(crate) fn one_hot(&self) -> bool {
        self.source == Source::OneHot
    }

    /// Production schedule family that plans this case.
    pub(crate) fn family(&self) -> &'static str {
        match (self.field, self.source) {
            (CaseField::Fp128, Source::Dense | Source::Bits) => "fp128_dense",
            (CaseField::Fp128, Source::OneHot) => "fp128_onehot",
            (CaseField::Fp64, Source::Dense | Source::Bits) => "fp64_dense",
            (CaseField::Fp64, Source::OneHot) => "fp64_onehot",
        }
    }

    pub(crate) fn label(&self) -> String {
        let field = match self.field {
            CaseField::Fp128 => "fp128",
            CaseField::Fp64 => "fp64",
        };
        let source = match self.source {
            Source::Dense => "dense",
            Source::OneHot => "onehot",
            Source::Bits => "bits",
        };
        format!("{field}-{source}-{}", self.num_vars)
    }

    /// The family's planner policy, with the committed-source bound of a bits source.
    fn policy(&self, family: &GeneratedFamily) -> PlannerPolicy {
        let mut policy = (family.policy)();
        if self.source == Source::Bits {
            let field_bits = policy.decomposition.field_bits();
            policy.decomposition.log_commit_bound = BITS_LOG_COMMIT_BOUND;
            policy.decomposition.log_open_bound = Some(field_bits);
        }
        policy
    }

    /// The family's committed-source contract, with the bound of a bits source.
    fn source_contract(
        &self,
        family: &GeneratedFamily,
        policy: &PlannerPolicy,
    ) -> Result<CommittedSourceContract, StudyError> {
        Ok(match self.source {
            Source::Bits => {
                CommittedSourceContract::try_new(CommittedSourceClass::Bits, policy.decomposition)?
            }
            Source::Dense | Source::OneHot => (family.source_contract)()?,
        })
    }

    /// The root's A-basis source as production's planner reads the case's producer
    /// (`schedule_params::root_inner_basis_source`).
    pub(crate) fn root_basis_source(&self, policy: &PlannerPolicy) -> InnerBasisSource {
        match self.source {
            Source::OneHot => InnerBasisSource::UnitOneHot,
            Source::Dense | Source::Bits => InnerBasisSource::RawCoefficients {
                log_bound: policy.decomposition.log_commit_bound,
            },
        }
    }

    /// Bit width of one committed source coefficient, as the root's digit model reads it:
    /// a bits source has one plane with `|s_i| <= 1`.
    pub(crate) fn source_bits(&self, field_bits: u32) -> u32 {
        match self.source {
            Source::Bits => BITS_LOG_COMMIT_BOUND,
            Source::Dense | Source::OneHot => field_bits,
        }
    }
}

impl FromStr for Case {
    type Err = StudyError;

    /// `<fp128|fp64>-<dense|onehot|bits>-<num_vars>`, as `Case::label` writes it.
    fn from_str(label: &str) -> Result<Self, StudyError> {
        let parts: Vec<&str> = label.split('-').collect();
        let [field, source, num_vars] = parts.as_slice() else {
            return Err(format!("case {label}: expected <field>-<source>-<num_vars>").into());
        };
        let field = match *field {
            "fp128" => CaseField::Fp128,
            "fp64" => CaseField::Fp64,
            other => return Err(format!("case {label}: unknown field {other}").into()),
        };
        let source = match *source {
            "dense" => Source::Dense,
            "onehot" => Source::OneHot,
            "bits" => Source::Bits,
            other => return Err(format!("case {label}: unknown source {other}").into()),
        };
        let num_vars = num_vars
            .parse()
            .map_err(|error| format!("case {label}: num_vars: {error}"))?;
        Ok(Self {
            field,
            source,
            num_vars,
        })
    }
}

/// The cases a run covers when it names none.
pub(crate) const DEFAULT_CASES: &[Case] = &[
    Case {
        field: CaseField::Fp128,
        source: Source::Dense,
        num_vars: 26,
    },
    Case {
        field: CaseField::Fp128,
        source: Source::OneHot,
        num_vars: 30,
    },
    Case {
        field: CaseField::Fp64,
        source: Source::Dense,
        num_vars: 26,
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
    pub(crate) fn shape(&self) -> LevelShape {
        LevelShape {
            d_a: self.d_a,
            d_b: self.d_b,
            d_d: self.d_d,
            n_a: self.n_a,
            n_b: self.n_b,
            n_d: self.n_d,
            positions: self.positions_per_block,
            commit_digits: self.inner_digits,
            blocks: self.live_blocks,
            slices: self.outer_slices,
            digits_t: self.outer_digits,
            digits_e: self.open_digits,
            subring: self.subring,
            compressed: self.compressed,
        }
    }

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
    pub(crate) width_a: usize,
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
    /// Production proof estimate of the baseline row.
    pub(crate) catalog_bytes: usize,
    /// The shipped catalog row's estimate for the same key, where the catalog has one.
    pub(crate) shipped_bytes: Option<usize>,
    /// Artifact the baseline row was read from.
    pub(crate) origin: String,
    pub(crate) claim_ext_degree: usize,
    pub(crate) grinding_order: ChallengeFieldOrder,
    pub(crate) field_bits: u32,
    pub(crate) challenge_field_bits: u32,
    pub(crate) levels: Vec<BaselineLevel>,
    pub(crate) terminal: BaselineTerminal,
    pub(crate) sis_profile: SisModulusProfileId,
    /// Setup of the baseline schedule, by the production functions on its `FoldSchedule`.
    pub(crate) setup: SetupAccount,
    /// Production's root inner digit-base domain for the case's source.
    pub(crate) root_basis_range: (u32, u32),
    /// The objective the schedule was selected under.
    pub(crate) selection: SelectionPolicyId,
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
        width_a: terminal.inner.matrix.input_width(),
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
    let shapes: Vec<LevelShape> = levels.iter().map(BaselineLevel::shape).collect();
    for (index, (level, shape)) in levels.iter().zip(&shapes).enumerate() {
        let widths = (shape.b_width()?, shape.d_width(policy.claim_ext_degree)?);
        if widths != (level.width_b, level.width_d) {
            return Err(format!(
                "L{index}: rebuilt B/D widths {widths:?} != scheduled ({}, {})",
                level.width_b, level.width_d
            )
            .into());
        }
    }
    let setup = setup::catalog(key, schedule, &shapes[0], policy.claim_ext_degree)?;
    let rebuilt = setup::searched(
        policy.sis_modulus_profile,
        policy.claim_ext_degree,
        &shapes,
        TerminalShape {
            d_a: baseline_terminal.d_a,
            n_a: baseline_terminal.n_a,
            width: baseline_terminal.width_a,
        },
    )?;
    if rebuilt != setup {
        return Err(format!(
            "setup rebuilt from shapes ({}) != production ({})",
            rebuilt.label(),
            setup.label()
        )
        .into());
    }
    let baseline = Baseline {
        case,
        catalog_bytes: estimate_bytes,
        shipped_bytes: None,
        origin: String::new(),
        claim_ext_degree: policy.claim_ext_degree,
        grinding_order: policy.transcript_grinding_order()?,
        field_bits,
        challenge_field_bits,
        levels,
        terminal: baseline_terminal,
        sis_profile: policy.sis_modulus_profile,
        setup,
        root_basis_range: case.root_basis_source(&policy).search_range(&policy)?,
        selection: policy.selection_policy,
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
    Ok(baseline)
}

/// Production's modulus profile and claim extension degree of `case`'s policy.
pub(crate) fn sizing(case: Case) -> Result<(SisModulusProfileId, usize), StudyError> {
    let family = ALL_GENERATED_FAMILIES
        .iter()
        .find(|family| family.family_name() == case.family())
        .ok_or_else(|| format!("unknown schedule family {}", case.family()))?;
    let policy = case.policy(family);
    Ok((policy.sis_modulus_profile, policy.claim_ext_degree))
}

/// Catalog artifact of a case, relative to the repository root.
pub(crate) fn artifact(case: Case) -> String {
    format!("artifacts/{SCHEDULE_ARTIFACT_SET}/{}.aks", case.family())
}

/// The baseline schedule of `case`, described with production code. With
/// `STUDY_BASELINE_DIR` set it is the production generator's schedule for the case's key,
/// planned once into `<dir>/<label>/`; otherwise the shipped catalog row. Either way
/// `shipped_bytes` carries the shipped row's estimate where the catalog has one.
///
/// `STUDY_CATALOG_OBJECTIVE=proof-first` plans the generator's schedule with exact
/// proof-and-work cost ranked before setup
/// (`SelectionPolicyId::MinExactProofAndWorkThenFirstDirectSetupStudy`); it needs
/// `STUDY_BASELINE_DIR`.
pub(crate) fn load(case: Case) -> Result<Baseline, StudyError> {
    let family = ALL_GENERATED_FAMILIES
        .iter()
        .find(|family| family.family_name() == case.family())
        .ok_or_else(|| format!("unknown schedule family {}", case.family()))?;
    let policy = case.policy(family);
    let proof_first = match std::env::var("STUDY_CATALOG_OBJECTIVE").as_deref() {
        Ok("proof-first") => true,
        Ok(other) => return Err(format!("unknown catalog objective {other}").into()),
        Err(_) => false,
    };
    let shipped = match case.source {
        Source::Bits => None,
        Source::Dense | Source::OneHot => {
            let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../..")
                .join(artifact(case));
            row(case, family, &policy, &path)?.map(|baseline| Baseline {
                origin: artifact(case),
                ..baseline
            })
        }
    };
    let Ok(directory) = std::env::var("STUDY_BASELINE_DIR") else {
        if proof_first {
            return Err("a proof-first catalog needs STUDY_BASELINE_DIR".into());
        }
        let mut baseline = shipped.ok_or_else(|| {
            format!(
                "{} has no shipped row; set STUDY_BASELINE_DIR to plan it",
                case.label()
            )
        })?;
        baseline.shipped_bytes = Some(baseline.catalog_bytes);
        return Ok(baseline);
    };
    let policy = PlannerPolicy {
        selection_policy: if proof_first {
            SelectionPolicyId::MinExactProofAndWorkThenFirstDirectSetupStudy
        } else {
            policy.selection_policy
        },
        ..policy
    };
    let path = generated(case, family, &policy, Path::new(&directory))?;
    let mut baseline = row(case, family, &policy, &path)?
        .ok_or_else(|| format!("{} lacks the row of {}", path.display(), case.label()))?;
    baseline.shipped_bytes = shipped.map(|shipped| shipped.catalog_bytes);
    Ok(baseline)
}

/// The single-polynomial row of `case` in the artifact at `path`, if it has one.
fn row(
    case: Case,
    family: &GeneratedFamily,
    policy: &PlannerPolicy,
    path: &Path,
) -> Result<Option<Baseline>, StudyError> {
    let bytes = fs::read(path).map_err(|error| format!("read {}: {error}", path.display()))?;
    let catalog = ValidatedScheduleCatalog::from_artifact_bytes(
        &bytes,
        case.family(),
        policy,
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
        let mut baseline = describe(case, *policy, &key, resolved.schedule())?;
        baseline.origin = path.display().to_string();
        return Ok(Some(baseline));
    }
    Ok(None)
}

/// Plan `case` alone with the production generator into `directory/<label>/`, unless an
/// earlier run already did, and return the artifact's path.
fn generated(
    case: Case,
    family: &GeneratedFamily,
    policy: &PlannerPolicy,
    directory: &Path,
) -> Result<PathBuf, StudyError> {
    let output = directory.join(case.label());
    let path = output.join(format!("{}.aks", case.family()));
    if path.exists() {
        return Ok(path);
    }
    let mut spec = empty_emit_spec(family, ChunkedWitnessCfg::default_non_chunked(), output)?;
    spec.policy.decomposition = policy.decomposition;
    spec.policy.selection_policy = policy.selection_policy;
    spec.source_contract = case.source_contract(family, &spec.policy)?;
    spec.keys = vec![PolynomialGroupLayout::new(case.num_vars, 1)];
    let outputs = render_schedule_artifact_outputs_with_validation(
        &[spec],
        MaterializationDiagnostics {
            row_progress: true,
            planner_cost: false,
        },
        |_, _| Ok(()),
    )?;
    fs::create_dir_all(path.parent().ok_or("artifact path has no parent")?)
        .map_err(|error| format!("create {}: {error}", path.display()))?;
    publish_artifact_outputs(outputs)?;
    Ok(path)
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
        case.label(),
        case.family(),
        case.num_vars,
        baseline.field_bits,
        baseline.challenge_field_bits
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
        "sum | payloads={} stage1={} stage2={} evaluations={} eor={} stage3={} nonces={} terminal_t={} terminal_e={} terminal_z={} | total={} shipped={} | next-witness cells={}",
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
        baseline
            .shipped_bytes
            .map_or_else(|| "none".to_string(), |bytes| bytes.to_string()),
        baseline.witness_cells(),
    );
    println!("setup | {}", baseline.setup.label());
    println!();
}
