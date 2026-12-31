//! Ordinary suffix planning from an explicitly selected native-root transition.

use crate::schedule_params::{
    derive_selected_suffix_schedule, select_complete_candidate, ProjectedL2Offer, QuerySearch,
    RelationModeFilter, RelationTraversalOrder, ScheduleCandidate, ScheduleMemo, SetupFieldBudget,
    SuffixCtx, SuffixState, SuffixTopology, WORK_ELEMENTS_PER_OBJECTIVE_BYTE,
};
use crate::PlannerPolicy;
use akita_challenges::FoldChallengeDistribution;
use akita_error::AkitaError;
use akita_params::{
    CommitmentPayloadPhase, FoldParams, FoldSchedule, GrindingSite, OpeningClaimsLayout,
    PolynomialGroupLayout, ProjectedL2Levels, RingRelationPhase, TerminalFoldParams,
};
pub use akita_schedules::native_root::NativeRootTransition;
use akita_schedules::ResolvedScheduleRow;

/// Plan the ordinary suffix from the native root's exact live span and typed A prefix.
///
/// The seed supplies only an already audited ordinary root commitment/profile
/// carrier. Its ordinary output and suffix are replaced. This is experimental
/// trusted admission, not a native-root security assertion or an artifact row.
/// No ordinary root search is used to approximate the native witness size.
pub fn find_native_root_schedule(
    seed: &ResolvedScheduleRow,
    transition: NativeRootTransition,
    policy: &PlannerPolicy,
    ring_challenge_config: impl Fn(usize) -> Result<FoldChallengeDistribution, AkitaError>,
) -> Result<FoldSchedule, AkitaError> {
    // Below a direct-setup transition no one schedule is planned: see
    // `find_direct_setup_native_root_frontier`.
    let Some(natural_len) = transition.setup_prefix_natural_cells() else {
        return Err(AkitaError::UnsupportedSchedule(
            "native root planning requires a typed A prefix transition".into(),
        ));
    };
    akita_schedules::validate_policy(policy)?;
    if !policy.recursive_setup_planning || policy.chunks_at_level(1) != 1 {
        return Err(AkitaError::UnsupportedSchedule(
            "native root requires a single-chunk recursive typed A prefix".into(),
        ));
    }
    let candidates = native_root_suffix_candidates(
        seed,
        transition,
        SuffixTopology::SetupPrefixed { natural_len },
        policy,
        &ring_challenge_config,
    )?;
    let best = select_complete_candidate(policy, &candidates, None)?.ok_or_else(|| {
        AkitaError::UnsupportedSchedule(
            "no ordinary suffix admits the exact native root transition".into(),
        )
    })?;
    let mut schedule = native_root_schedule(seed, transition.physical_cells(), best);
    schedule.fix_terminal_coeff_width(policy.terminal_response_policy, policy.claim_ext_degree)?;
    transition.resolve(seed.profiles().clone(), schedule.clone(), policy)?;
    Ok(schedule)
}

/// The level-1 state below a native root whose first successor consumes no
/// setup prefix: the phases of the typed-prefix state, without the prefix.
const DIRECT_SETUP_TOPOLOGY: SuffixTopology = SuffixTopology::Direct {
    payload_phase: CommitmentPayloadPhase::CompressedPrefix,
    relation_phase: RingRelationPhase::QuotientPrefix,
};

/// The largest proof-of-work step of a schedule's folds below its root.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SuffixWorkStep {
    /// Proof-of-work target in bits.
    pub bits: u8,
    /// The first site of the grinding plan with that target.
    pub site: GrindingSite,
}

/// One schedule that the suffix search retains below a direct-setup native
/// root, beside the values the planner compares schedules by.
///
/// Every `suffix_` value counts the recursive folds and the terminal. The
/// root's own messages, queries, work steps and matrices are in none of them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DirectSetupFrontierRow {
    /// The schedule, assembled around the seed's root carrier, with the
    /// terminal cell width the policy fixes. When the width cannot be fixed
    /// the terminal keeps its derived `I16` cells and `audit` holds the
    /// refusal.
    pub schedule: FoldSchedule,
    /// Planner proof bytes.
    pub suffix_proof_bytes: usize,
    /// Planner work elements.
    pub suffix_work_elements: u128,
    /// The planner's exact score: `suffix_proof_bytes` times `2^18`, plus
    /// `suffix_work_elements`.
    pub suffix_exact_score: u128,
    /// Setup field elements the suffix needs, in the planner's count.
    pub suffix_setup_field_elements: usize,
    /// Expanded transcript queries.
    pub suffix_query_count: u64,
    /// The terminal cell width, the direct-setup transition's audit of the
    /// schedule, then the grinding plan of its public shape: the largest
    /// suffix work step, or the refusal.
    pub audit: Result<SuffixWorkStep, String>,
}

/// The caller's bounds for [`DirectSetupFrontier::select`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectSetupLimits {
    /// Largest admitted [`DirectSetupFrontierRow::suffix_setup_field_elements`].
    /// A caller whose setup matrix also serves other catalogs passes their
    /// need, so that the selected row does not enlarge the matrix.
    pub max_suffix_setup_field_elements: usize,
    /// Largest admitted proof-of-work target of a suffix step, in bits.
    pub max_work_bits: u8,
}

/// The first test of [`DirectSetupFrontier::select`] that refused a row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirectSetupRefusal {
    /// The schedule has no recursive fold below the root.
    NoRecursiveFold,
    /// The suffix alone reaches the transcript query limit.
    QueryLimit,
    /// The audit refused the schedule; the row's `audit` holds the text.
    Audit,
    /// The suffix needs more setup than the caller's bound.
    SetupNeed,
    /// A suffix work step exceeds the caller's bound; the row's `audit` holds it.
    WorkStep,
}

/// The verdicts of [`DirectSetupFrontier::select`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DirectSetupSelection {
    /// One verdict per row of the frontier, in the frontier's order.
    pub verdicts: Vec<Result<(), DirectSetupRefusal>>,
}

impl DirectSetupSelection {
    /// Positions in the frontier of the admitted rows, in the frontier's order.
    pub fn admitted(&self) -> impl Iterator<Item = usize> + '_ {
        self.verdicts
            .iter()
            .enumerate()
            .filter_map(|(rank, verdict)| verdict.is_ok().then_some(rank))
    }

    /// Position in the frontier of the selected row: the first admitted one.
    pub fn selected(&self) -> Option<usize> {
        self.admitted().next()
    }
}

/// The schedules the suffix search retains below a direct-setup native root.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DirectSetupFrontier {
    rows: Vec<DirectSetupFrontierRow>,
}

impl DirectSetupFrontier {
    /// Every retained schedule, in increasing order of exact score, then
    /// proof bytes, then the schedule's canonical descriptor bytes. The
    /// descriptor encodes every schedule field that proving or verification
    /// reads, so two rows tie only when they agree in all of those.
    pub fn rows(&self) -> &[DirectSetupFrontierRow] {
        &self.rows
    }

    /// Judge every retained schedule by one public rule and select the first
    /// admitted row of [`Self::rows`].
    ///
    /// A row is admitted when it passes four tests, tried in this order:
    /// it has a recursive fold and its suffix is below the transcript query
    /// limit; it passed the direct-setup transition audit; its suffix setup
    /// need is within `limits`; and no grinding run of its folds below the
    /// root has a proof-of-work target above `limits`.
    ///
    /// The selected row is the minimum over the retained frontier, which the
    /// search's pruning may make larger than the constrained optimum. The
    /// search drops a schedule for one of no worse score and setup envelope
    /// in the same parent-visible class; it compares neither a work step nor
    /// the caller's setup bound, so the schedule it kept may fail a test that
    /// the dropped one passes.
    ///
    /// The last test does not see the root. A native root replaces the root's
    /// runs of the plan by its own, which depend on the claims it opens, and
    /// the caller owes that check on the plan of its claims.
    pub fn select(&self, limits: DirectSetupLimits) -> DirectSetupSelection {
        DirectSetupSelection {
            verdicts: self.rows.iter().map(|row| row.verdict(limits)).collect(),
        }
    }
}

impl DirectSetupFrontierRow {
    fn verdict(&self, limits: DirectSetupLimits) -> Result<(), DirectSetupRefusal> {
        if self.schedule.recursive_folds.is_empty() {
            return Err(DirectSetupRefusal::NoRecursiveFold);
        }
        if self.suffix_query_count >= akita_params::TRANSCRIPT_GRINDING_QUERY_LIMIT {
            return Err(DirectSetupRefusal::QueryLimit);
        }
        let Ok(largest) = &self.audit else {
            return Err(DirectSetupRefusal::Audit);
        };
        if self.suffix_setup_field_elements > limits.max_suffix_setup_field_elements {
            return Err(DirectSetupRefusal::SetupNeed);
        }
        if largest.bits > limits.max_work_bits {
            return Err(DirectSetupRefusal::WorkStep);
        }
        Ok(())
    }
}

/// Plan the ordinary suffixes below a native root whose first successor
/// consumes no setup prefix, and return every schedule the search retains.
///
/// The search is the one [`find_native_root_schedule`] runs, started in the
/// state an ordinary root hands to a direct successor: level 1, the root's
/// live span, its digit basis, and no incoming prefix. Each retained suffix
/// is assembled around the seed's root carrier and audited under
/// `transition`. The planner policy's own selection objective is not applied:
/// it ranks setup capacity first, which a direct-setup root does not share.
/// [`DirectSetupFrontier::select`] holds the rule for this transition.
///
/// A returned row is planned, not admitted. Catalog admission is
/// [`NativeRootTransition::resolve`], and the binary root's prover and
/// verifier audit the row against the claims they open.
///
/// # Errors
///
/// Returns an error when `transition` declares a typed A prefix, when the
/// policy or the seed is refused before the search, or when the search fails.
/// A search that retains nothing returns no row.
pub fn find_direct_setup_native_root_frontier(
    seed: &ResolvedScheduleRow,
    transition: NativeRootTransition,
    policy: &PlannerPolicy,
    ring_challenge_config: impl Fn(usize) -> Result<FoldChallengeDistribution, AkitaError>,
) -> Result<DirectSetupFrontier, AkitaError> {
    if transition.setup_prefix_natural_cells().is_some() {
        return Err(AkitaError::UnsupportedSchedule(
            "direct-setup planning requires a transition without a typed A prefix".into(),
        ));
    }
    akita_schedules::validate_policy(policy)?;
    if policy.chunks_at_level(1) != 1 {
        return Err(AkitaError::UnsupportedSchedule(
            "native root requires a single-chunk first successor".into(),
        ));
    }
    let candidates = native_root_suffix_candidates(
        seed,
        transition,
        DIRECT_SETUP_TOPOLOGY,
        policy,
        &ring_challenge_config,
    )?;
    let root_layout = seed.profiles().opening_layout()?;
    let mut rows = Vec::with_capacity(candidates.len());
    for candidate in &candidates {
        let mut schedule = native_root_schedule(seed, transition.physical_cells(), candidate);
        let audit = schedule
            .fix_terminal_coeff_width(policy.terminal_response_policy, policy.claim_ext_degree)
            .and_then(|()| transition.resolve(seed.profiles().clone(), schedule.clone(), policy))
            .and_then(|_| largest_suffix_work_step(&schedule, &root_layout, policy))
            .map_err(|refusal| refusal.to_string());
        let suffix_proof_bytes = candidate.cost.proof_bytes();
        let suffix_exact_score = candidate.cost.exact_score();
        let suffix_work_elements = suffix_exact_score
            .checked_sub(suffix_proof_bytes as u128 * WORK_ELEMENTS_PER_OBJECTIVE_BYTE)
            .ok_or_else(|| {
                AkitaError::InvalidSetup("native root suffix score is below its byte term".into())
            })?;
        rows.push(DirectSetupFrontierRow {
            suffix_proof_bytes,
            suffix_work_elements,
            suffix_exact_score,
            suffix_setup_field_elements: candidate.setup_field_elements,
            suffix_query_count: candidate.cost.expanded_query_count(),
            audit,
            schedule,
        });
    }
    rows.sort_by_cached_key(|row| {
        (
            row.suffix_exact_score,
            row.suffix_proof_bytes,
            row.schedule.canonical_descriptor_bytes(),
        )
    });
    Ok(DirectSetupFrontier { rows })
}

/// The largest work step among the grinding runs of `schedule` below its
/// root.
///
/// The runs are those of the plan derived from the schedule's public shape. A
/// native root keeps them unchanged at every level after its own and replaces
/// the root's, which are therefore skipped.
fn largest_suffix_work_step(
    schedule: &FoldSchedule,
    root_layout: &OpeningClaimsLayout,
    policy: &PlannerPolicy,
) -> Result<SuffixWorkStep, AkitaError> {
    let challenge_order = policy.transcript_grinding_order()?;
    let plan = akita_params::derive_transcript_grinding_plan_from_public_shape(
        schedule,
        root_layout,
        challenge_order,
        policy.claim_ext_degree,
        None,
    )?;
    let mut largest: Option<SuffixWorkStep> = None;
    for run in plan.runs() {
        if run.site().level() == 0 {
            continue;
        }
        let bits = run.grind_bits();
        if largest.is_none_or(|step| bits > step.bits) {
            largest = Some(SuffixWorkStep {
                bits,
                site: run.site(),
            });
        }
    }
    largest.ok_or_else(|| AkitaError::InvalidSetup("native root suffix has no work step".into()))
}

/// Search the ordinary suffix below a native root from the level-1 state of
/// `topology`, and return the candidates of the projection that state is read
/// through.
fn native_root_suffix_candidates(
    seed: &ResolvedScheduleRow,
    transition: NativeRootTransition,
    topology: SuffixTopology,
    policy: &PlannerPolicy,
    ring_challenge_config: &dyn Fn(usize) -> Result<FoldChallengeDistribution, AkitaError>,
) -> Result<Vec<ScheduleCandidate>, AkitaError> {
    // Re-audit the seed against the chosen policy before retaining its profile.
    ResolvedScheduleRow::try_new(seed.profiles().clone(), seed.schedule().clone(), policy)?;
    let setup_field_budget = policy.setup_field_budget.map(SetupFieldBudget::new);
    // Under an every-level placement every fold level, the root included,
    // takes a projected-L2 form, planned by the rounded search and its exact
    // replay (`find_schedule_in_relation_order`). This suffix search runs
    // neither, after a native root that is not projected-L2.
    let projected_l2_offer = match policy.projected_l2.map(|placement| placement.levels) {
        None => None,
        Some(ProjectedL2Levels::Every) => {
            return Err(AkitaError::UnsupportedSchedule(
                "native-root suffix planning under an every-level projected-L2 placement".into(),
            ))
        }
        Some(levels) => Some(ProjectedL2Offer::placed(levels)),
    };
    let ctx = SuffixCtx {
        policy,
        challenge_order: policy.transcript_grinding_order()?,
        diagnostics: None,
        ring_challenge_config,
        key: PolynomialGroupLayout::singleton(0),
        setup_field_budget: setup_field_budget.as_ref(),
        root_lookup_key: None,
        root_main_constraint: None,
        adaptation_guide: None,
        root_setup_mode: None,
        root_source_contract: None,
        precommitted_source_contracts: &[],
        level_zero_is_root: true,
        relation_traversal_order: RelationTraversalOrder::Canonical,
        relation_mode_filter: RelationModeFilter::All,
        projected_l2_route: crate::schedule_params::ProjectedL2Route::Offered,
        projected_l2_offer,
        projected_l2_replay: None,
    };
    let state = SuffixState {
        level: 1,
        current_witness_len: transition.physical_cells(),
        input_chunks: None,
        current_lb: transition.log_digit_bound(),
        projected: None,
        source_moment: if policy.selective_l2_response_model_enabled() {
            // Each base-eight balanced digit has magnitude at most four.
            // Start from its worst-case energy, rather than assuming a
            // distribution for the native root's emitted digits.
            let energy = (transition.physical_cells() as u128)
                .checked_mul(16)
                .ok_or_else(|| AkitaError::InvalidSetup("native source energy overflow".into()))?;
            Some(
                crate::response_model::SourceMomentEstimate::from_moments(energy, 16_000_000)
                    .ok_or_else(|| {
                        AkitaError::InvalidSetup("native source moment overflow".into())
                    })?,
            )
        } else {
            None
        },
        dimension_ceiling: seed.schedule().root.params.role_dims(),
        topology,
    };
    let mut memo = ScheduleMemo::new();
    let suffix = derive_selected_suffix_schedule(&ctx, &mut memo, state, 0, QuerySearch::Root(0))?;
    // A state with an incoming prefix is read through its setup projection.
    // A direct state below the root retains its payload projection alone.
    Ok(if topology.incoming_setup_prefix().is_some() {
        suffix.setup_candidates().cloned().collect()
    } else {
        suffix.payload_candidates().cloned().collect()
    })
}

/// A candidate suffix around the seed's root carrier, whose output becomes
/// the native root's live span. The terminal keeps the `I16` cells its shape
/// derived; callers fix the policy's width
/// ([`FoldSchedule::fix_terminal_coeff_width`]).
fn native_root_schedule(
    seed: &ResolvedScheduleRow,
    physical_cells: usize,
    candidate: &ScheduleCandidate,
) -> FoldSchedule {
    let mut root = seed.schedule().root.clone();
    root.output_witness_len = physical_cells;
    FoldSchedule {
        // A native root accounts for its own setup and never batches setup.
        root_accumulated_setup_prefix_len: 0,
        root,
        recursive_folds: candidate
            .folds
            .to_vec()
            .into_iter()
            .map(|fold| FoldParams {
                params: (*fold.params).clone(),
                input_witness_len: fold.input_witness_len,
                output_witness_len: fold.output_witness_len,
            })
            .collect(),
        terminal: TerminalFoldParams {
            response_shape: candidate.terminal.response_shape.clone(),
            input_witness_len: candidate.terminal.input_witness_len,
            ..candidate.terminal.params.clone()
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use akita_config::{
        proof_optimized::fp128::Dense, CommitmentConfig, RecursiveCommitmentConfig,
    };
    use akita_params::{
        ChallengeFilter, ChunkedWitnessCfg, CommittedGroupParams, GroupOpenPhaseParams,
        ProjectedL2Params, ProjectedShifts, SetupContributionMode,
    };
    use akita_schedules::ValidatedScheduleCatalog;

    type Config = RecursiveCommitmentConfig<Dense>;

    fn base_eight_prefix_catalog() -> akita_config::TrustedScheduleCatalog<Config> {
        akita_config::test_support::workspace_schedule_catalog::<Config>(
            ChunkedWitnessCfg::default_non_chunked(),
        )
        .unwrap()
    }

    fn base_eight_rows(
        ordinary: &akita_config::TrustedScheduleCatalog<Config>,
        with_prefix: bool,
    ) -> impl Iterator<Item = &ResolvedScheduleRow> {
        ordinary.catalog().rows().filter(move |row| {
            row.schedule().recursive_folds.first().is_some_and(|step| {
                step.params.setup_prefix().is_some() == with_prefix
                    && step.params.inner().digits.log_basis == 3
            })
        })
    }

    fn base_eight_row(
        ordinary: &akita_config::TrustedScheduleCatalog<Config>,
        with_prefix: bool,
    ) -> &ResolvedScheduleRow {
        base_eight_rows(ordinary, with_prefix)
            .next()
            .expect("checked-in recursive family has base-eight edges with and without prefix")
    }

    /// The base-eight row of least root output, to keep a search small.
    fn smallest_base_eight_row(
        ordinary: &akita_config::TrustedScheduleCatalog<Config>,
        with_prefix: bool,
    ) -> &ResolvedScheduleRow {
        base_eight_rows(ordinary, with_prefix)
            .min_by_key(|row| row.schedule().root.output_witness_len)
            .expect("checked-in recursive family has base-eight edges with and without prefix")
    }

    const PERMISSIVE: DirectSetupLimits = DirectSetupLimits {
        max_suffix_setup_field_elements: usize::MAX,
        max_work_bits: u8::MAX,
    };

    /// The frontier below the smallest base-eight row without a setup prefix,
    /// planned from that row's own root output.
    fn search_frontier() -> DirectSetupFrontier {
        let ordinary = base_eight_prefix_catalog();
        let seed = smallest_base_eight_row(&ordinary, false);
        find_direct_setup_native_root_frontier(
            seed,
            direct_setup(seed.schedule().root.output_witness_len),
            ordinary.catalog().policy(),
            Config::ring_challenge_config,
        )
        .unwrap()
    }

    /// [`search_frontier`], searched once for every test that reads it.
    fn frontier() -> &'static DirectSetupFrontier {
        static FRONTIER: std::sync::LazyLock<DirectSetupFrontier> =
            std::sync::LazyLock::new(search_frontier);
        &FRONTIER
    }

    /// Least value of `read` over the rows that passed the audit.
    fn least_audited<T: Ord>(
        frontier: &DirectSetupFrontier,
        read: impl Fn(&DirectSetupFrontierRow, SuffixWorkStep) -> T,
    ) -> T {
        frontier
            .rows()
            .iter()
            .filter_map(|row| row.audit.as_ref().ok().map(|step| read(row, *step)))
            .min()
            .expect("the fixture frontier has an audited row")
    }

    /// `schedule` with the first successor rebuilt around its edited groups.
    fn with_successor_groups(
        schedule: &FoldSchedule,
        edit: impl FnOnce(&mut Vec<GroupOpenPhaseParams>),
    ) -> FoldSchedule {
        let original = &schedule.recursive_folds[0].params;
        let mut groups = original.groups().to_vec();
        edit(&mut groups);
        let mut changed = schedule.clone();
        changed.recursive_folds[0].params = CommittedGroupParams::try_new(
            groups,
            original.open_matrix,
            original.payload_mode,
            original.ring_relation_mode,
            original.source_encoding,
            original.witness_chunk,
        )
        .unwrap();
        changed
    }

    fn direct_setup(physical_cells: usize) -> NativeRootTransition {
        NativeRootTransition::new_direct_setup(physical_cells, 3).unwrap()
    }

    /// An inner matrix of an admitted small-modulus cell.
    fn small_modulus_inner_matrix() -> akita_params::sis::InnerCommitMatrixParams {
        use akita_params::sis::{
            sis_table_key_for_linf_bound, InnerCommitMatrixParams, SisMatrixRole,
            SisModulusProfileId, SisTableDigest, SmallCommitPrime, DEFAULT_SIS_SECURITY_POLICY,
        };
        let key = sis_table_key_for_linf_bound(
            DEFAULT_SIS_SECURITY_POLICY,
            SisTableDigest::CURRENT,
            SisModulusProfileId::Q64Offset59,
            SisMatrixRole::Inner,
            512,
            835_380,
        )
        .expect("table key");
        let prime = SmallCommitPrime::try_new(8_404_993).expect("prime");
        InnerCommitMatrixParams::try_new_small_modulus(key, 4_096, prime, 4).expect("admitted cell")
    }

    /// The text of the refusal of `schedule` under `transition`.
    fn refusal(
        row: &ResolvedScheduleRow,
        schedule: FoldSchedule,
        transition: NativeRootTransition,
        policy: &PlannerPolicy,
    ) -> String {
        transition
            .resolve(row.profiles().clone(), schedule, policy)
            .unwrap_err()
            .to_string()
    }

    fn leb128(mut value: usize) -> Vec<u8> {
        let mut bytes = Vec::new();
        loop {
            let low = (value & 0x7f) as u8;
            value >>= 7;
            if value == 0 {
                bytes.push(low);
                return bytes;
            }
            bytes.push(low | 0x80);
        }
    }

    fn replace_once(bytes: &[u8], from: &[u8], to: &[u8]) -> Vec<u8> {
        let hits = (0..=bytes.len() - from.len())
            .filter(|&start| bytes[start..].starts_with(from))
            .collect::<Vec<_>>();
        assert_eq!(hits.len(), 1, "patched encoding must be unambiguous");
        [&bytes[..hits[0]], to, &bytes[hits[0] + from.len()..]].concat()
    }

    #[test]
    fn native_only_transition_requires_explicit_admission() {
        let ordinary = base_eight_prefix_catalog();
        let row = base_eight_row(&ordinary, true);
        let policy = ordinary.catalog().policy();
        let schedule = row.schedule().clone();
        let prefix = schedule.recursive_folds[0].params.setup_prefix().unwrap();
        // Only native admission accepts a root output that the ordinary root
        // does not plan, even when the first successor consumes it exactly.
        let mut native = schedule.clone();
        native.root.output_witness_len += 64;
        native.recursive_folds[0].input_witness_len += 64;
        let transition = NativeRootTransition::new(
            native.root.output_witness_len,
            3,
            prefix.setup_natural_len.unwrap(),
        )
        .unwrap();

        let rejection =
            ResolvedScheduleRow::try_new(row.profiles().clone(), native.clone(), policy)
                .unwrap_err()
                .to_string();
        let catalog_rejection = ValidatedScheduleCatalog::try_new(
            "native_admission_fixture",
            [(row.profiles().clone(), native.clone())],
            policy,
            Config::ring_challenge_config,
        )
        .unwrap_err();
        assert_eq!(catalog_rejection.to_string(), rejection);
        let admitted = ValidatedScheduleCatalog::try_new_native_root(
            "native_admission_fixture",
            [],
            [(row.profiles().clone(), native.clone(), transition)],
            policy,
            Config::ring_challenge_config,
        )
        .unwrap();
        let native_row = admitted.rows().next().unwrap();
        assert_eq!(native_row.schedule(), &native);
        assert!(admitted.to_artifact_bytes().is_err());
        assert!(admitted
            .to_verifier_view(&[native_row.selection()])
            .is_err());

        // Carry the native row in an otherwise canonical ordinary verifier
        // view. Postcard writes struct fields in order with LEB128 lengths, so
        // only the row identity, root tail, and first successor input change.
        let seed = ValidatedScheduleCatalog::try_new(
            "native_admission_fixture",
            [(row.profiles().clone(), schedule.clone())],
            policy,
            Config::ring_challenge_config,
        )
        .unwrap();
        let view = seed.to_verifier_view(&[row.selection()]).unwrap();
        ValidatedScheduleCatalog::from_verifier_view(
            &view,
            "native_admission_fixture",
            policy,
            Config::ring_challenge_config,
        )
        .unwrap();
        let folds = leb128(schedule.recursive_folds.len());
        let root_tail = |output| {
            [
                leb128(schedule.root.input_witness_len),
                leb128(output),
                folds.clone(),
            ]
            .concat()
        };
        let successor_head = |input| {
            [
                leb128(input),
                leb128(schedule.recursive_folds[0].output_witness_len),
            ]
            .concat()
        };
        let view = replace_once(
            &view,
            row.selection().row_digest.as_bytes(),
            native_row.selection().row_digest.as_bytes(),
        );
        let view = replace_once(
            &view,
            &root_tail(schedule.root.output_witness_len),
            &root_tail(native.root.output_witness_len),
        );
        let view = replace_once(
            &view,
            &successor_head(schedule.recursive_folds[0].input_witness_len),
            &successor_head(native.recursive_folds[0].input_witness_len),
        );
        // The view decodes to the native row and fails the same ordinary check.
        let view_rejection = ValidatedScheduleCatalog::from_verifier_view(
            &view,
            "native_admission_fixture",
            policy,
            Config::ring_challenge_config,
        )
        .unwrap_err();
        assert_eq!(view_rejection.to_string(), rejection);
    }

    #[test]
    fn native_admission_rejects_changed_transition_and_cannot_export_ordinary_artifacts() {
        let ordinary = base_eight_prefix_catalog();
        let row = base_eight_row(&ordinary, true);
        let schedule = row.schedule().clone();
        let policy = ordinary.catalog().policy();
        let prefix = schedule.recursive_folds[0].params.setup_prefix().unwrap();
        let transition = NativeRootTransition::new(
            schedule.root.output_witness_len,
            3,
            prefix.setup_natural_len.unwrap(),
        )
        .unwrap();
        let admitted = ValidatedScheduleCatalog::try_new_native_root(
            "native_admission_fixture",
            [],
            [(row.profiles().clone(), schedule.clone(), transition)],
            policy,
            Config::ring_challenge_config,
        )
        .unwrap();
        assert!(admitted.to_artifact_bytes().is_err());
        let selection = admitted.rows().next().unwrap().selection();
        assert!(admitted.to_verifier_view(&[selection]).is_err());

        let mut changed_output = schedule.clone();
        changed_output.root.output_witness_len += 64;
        let mut changed_input = schedule.clone();
        changed_input.recursive_folds[0].input_witness_len += 64;
        let mut changed_prefix = schedule.clone();
        let mut prefix = *prefix;
        let halved = transition.setup_prefix_natural_cells().unwrap() / 2;
        prefix.setup_natural_len = Some(halved);
        changed_prefix.recursive_folds[0]
            .params
            .set_setup_prefix(Some(prefix))
            .unwrap();
        let changed_digits = with_successor_groups(&schedule, |groups| {
            groups.last_mut().unwrap().profile.inner.digits.log_basis = 4;
        });
        for changed in [
            changed_output,
            changed_input,
            changed_prefix,
            changed_digits,
        ] {
            assert!(transition
                .resolve(row.profiles().clone(), changed, policy)
                .is_err());
        }
        assert!(NativeRootTransition::new(
            transition.physical_cells() + 64,
            3,
            transition.setup_prefix_natural_cells().unwrap(),
        )
        .unwrap()
        .resolve(row.profiles().clone(), schedule, policy)
        .is_err());
    }

    #[test]
    fn direct_setup_admission_refuses_a_successor_with_a_setup_prefix() {
        let ordinary = base_eight_prefix_catalog();
        let policy = ordinary.catalog().policy();
        let row = base_eight_row(&ordinary, true);
        let schedule = row.schedule().clone();
        let transition = direct_setup(schedule.root.output_witness_len);
        let refused = refusal(row, schedule, transition, policy);
        assert!(
            refused.contains("requires a successor without a setup prefix"),
            "{refused}"
        );
    }

    #[test]
    fn typed_admission_refuses_a_successor_without_a_setup_prefix() {
        let ordinary = base_eight_prefix_catalog();
        let policy = ordinary.catalog().policy();
        let row = base_eight_row(&ordinary, false);
        let schedule = row.schedule().clone();
        let cells = schedule.root.output_witness_len;
        let typed = NativeRootTransition::new(cells, 3, 1 << 20).unwrap();
        let refused = refusal(row, schedule, typed, policy);
        assert!(
            refused.contains("requires a typed A prefix successor"),
            "{refused}"
        );
    }

    #[test]
    fn direct_setup_admission_refuses_an_adopted_group() {
        let ordinary = base_eight_prefix_catalog();
        let policy = ordinary.catalog().policy();
        let row = base_eight_row(&ordinary, false);
        // The successor's own group a second time, as a group it adopts.
        let adopting = with_successor_groups(row.schedule(), |groups| {
            let own = groups[0];
            groups.insert(0, own);
        });
        let successor = &adopting.recursive_folds[0].params;
        assert!(successor.setup_prefix().is_none());
        assert_eq!(successor.precommitted_groups().len(), 1);
        let transition = direct_setup(adopting.root.output_witness_len);
        let refused = refusal(row, adopting, transition, policy);
        assert!(
            refused.contains("cannot consume precommitted groups"),
            "{refused}"
        );
    }

    #[test]
    fn direct_setup_admission_refuses_another_digit_basis() {
        let ordinary = base_eight_prefix_catalog();
        let policy = ordinary.catalog().policy();
        let row = base_eight_row(&ordinary, false);
        let base_sixteen = with_successor_groups(row.schedule(), |groups| {
            groups.last_mut().unwrap().profile.inner.digits.log_basis = 4;
        });
        let cells = base_sixteen.root.output_witness_len;
        assert!(NativeRootTransition::new_direct_setup(cells, 4).is_err());
        let refused = refusal(row, base_sixteen, direct_setup(cells), policy);
        assert!(
            refused.contains("exact digit, prefix, or ownership geometry"),
            "{refused}"
        );
    }

    /// The row audit called alone, as the root's gate calls it, with no other
    /// admission check behind it. The first successor's input length is one
    /// of its conditions, compared with the trusted span.
    #[test]
    fn native_row_audit_alone_refuses_each_changed_condition_by_name() {
        let ordinary = base_eight_prefix_catalog();
        let schedule = base_eight_row(&ordinary, false).schedule();
        let cells = schedule.root.output_witness_len;
        let direct = |row: &FoldSchedule| row.audit_native_root(cells, 3, None);

        let mut no_fold = schedule.clone();
        no_fold.recursive_folds.clear();
        let mut moved_output = schedule.clone();
        moved_output.root.output_witness_len += 64;
        let mut root_prefix = schedule.clone();
        root_prefix.root_accumulated_setup_prefix_len = 1 << 10;
        let mut moved_input = schedule.clone();
        moved_input.recursive_folds[0].input_witness_len += 64;
        let base_sixteen = with_successor_groups(schedule, |groups| {
            groups.last_mut().unwrap().profile.inner.digits.log_basis = 4;
        });
        let adopting = with_successor_groups(schedule, |groups| {
            let own = groups[0];
            groups.insert(0, own);
        });
        // The root's own group with its inner matrix taken modulo a small
        // prime, in an admitted cell: degree 512, width 4,096, rank 4.
        let mut small_modulus_root = schedule.clone();
        small_modulus_root
            .root
            .params
            .own_group_mut()
            .profile
            .inner
            .matrix = small_modulus_inner_matrix();
        let mut projected_root = schedule.clone();
        projected_root.root.params.projected_l2 = Some(ProjectedL2Params {
            response_acceptance_cap: 1,
            response_log_basis: 2,
            parts: Vec::new(),
            pieces: Vec::new(),
            challenge_filter: ChallengeFilter::Unfiltered,
            shifts: ProjectedShifts::default(),
            root_source_coeff_abs: None,
        });
        let mut narrow_root = schedule.clone();
        let own = narrow_root.root.params.own_group_mut();
        own.opening.log_basis_open = 2;
        own.profile.outer.digits.log_basis = 2;
        for (changed, condition) in [
            (
                small_modulus_root,
                "trusted geometry: root small-modulus group",
            ),
            (
                projected_root,
                "trusted geometry: root projected L2 norm check",
            ),
            (narrow_root, "trusted geometry: root witness basis"),
            (no_fold, "trusted geometry: no recursive fold"),
            (moved_output, "trusted geometry: root output length"),
            (root_prefix, "trusted geometry: root setup prefix"),
            (moved_input, "ownership geometry: input length"),
            (base_sixteen, "ownership geometry: digit basis"),
            (adopting, "ownership geometry: adopted group"),
        ] {
            let refused = direct(&changed).unwrap_err().to_string();
            assert!(refused.contains(condition), "{condition}: {refused}");
        }
        // Another live span refuses the unchanged row, which its own passes.
        let other_span = schedule.audit_native_root(cells + 64, 3, None);
        let refused = other_span.unwrap_err().to_string();
        assert!(refused.contains("root output length"), "{refused}");
        direct(schedule).unwrap();

        // A row with a setup prefix is no direct setup row, and passes as the
        // typed row of its own prefix length only when its input is unmoved.
        let prefixed = base_eight_row(&ordinary, true).schedule();
        let cells = prefixed.root.output_witness_len;
        let prefix = prefixed.recursive_folds[0].params.setup_prefix().unwrap();
        let natural_cells = prefix.setup_natural_len;
        let refused = prefixed.audit_native_root(cells, 3, None).unwrap_err();
        let refused = refused.to_string();
        assert!(
            refused.contains("requires a successor without a setup prefix"),
            "{refused}"
        );
        let mut moved_input = prefixed.clone();
        moved_input.recursive_folds[0].input_witness_len += 64;
        let refused = moved_input.audit_native_root(cells, 3, natural_cells);
        let refused = refused.unwrap_err().to_string();
        assert!(refused.contains("input length"), "{refused}");
        let typed = prefixed.audit_native_root(cells, 3, natural_cells);
        typed.unwrap();
    }

    #[test]
    fn direct_setup_admission_accepts_a_base_eight_successor_without_a_setup_prefix() {
        let ordinary = base_eight_prefix_catalog();
        let policy = ordinary.catalog().policy();
        let row = base_eight_row(&ordinary, false);
        let schedule = row.schedule().clone();
        let cells = schedule.root.output_witness_len;
        let transition = direct_setup(cells);
        let admitted = ValidatedScheduleCatalog::try_new_native_root(
            "native_admission_fixture",
            [],
            [(row.profiles().clone(), schedule.clone(), transition)],
            policy,
            Config::ring_challenge_config,
        )
        .unwrap();
        let native_row = admitted.rows().next().unwrap();
        assert_eq!(native_row.schedule(), &schedule);
        let successor = &native_row.schedule().recursive_folds[0];
        assert_eq!(
            successor.predecessor_setup_contribution_mode(),
            SetupContributionMode::Direct
        );
        // As every native row, it is no ordinary artifact row.
        assert!(admitted.to_artifact_bytes().is_err());
        assert!(admitted
            .to_verifier_view(&[native_row.selection()])
            .is_err());
        // The trusted live span still binds the root output.
        let moved = refusal(row, schedule, direct_setup(cells + 64), policy);
        assert!(moved.contains("trusted geometry"), "{moved}");
    }

    #[test]
    fn native_admission_refuses_a_projected_root() {
        let ordinary = base_eight_prefix_catalog();
        let policy = ordinary.catalog().policy();
        let row = base_eight_row(&ordinary, false);
        let mut schedule = row.schedule().clone();
        let cells = schedule.root.output_witness_len;
        schedule.root.params.projected_l2 = Some(ProjectedL2Params {
            response_acceptance_cap: 1,
            response_log_basis: 2,
            parts: Vec::new(),
            pieces: Vec::new(),
            challenge_filter: ChallengeFilter::Unfiltered,
            shifts: ProjectedShifts::default(),
            root_source_coeff_abs: None,
        });
        // The row audit refuses the root's stored form before the native-root
        // condition that `audit_native_root` also states: the form prices B
        // at a Euclidean bound, and the Euclidean table has no row at the
        // root's B ring dimension and modulus.
        let refused = ValidatedScheduleCatalog::try_new_native_root(
            "native_admission_fixture",
            [],
            [(row.profiles().clone(), schedule, direct_setup(cells))],
            policy,
            Config::ring_challenge_config,
        )
        .unwrap_err();
        let AkitaError::InvalidSetup(message) = &refused else {
            panic!("{refused:?}");
        };
        assert!(
            message.contains("root final group")
                && message.contains("accepted envelope has no SIS row"),
            "{message}"
        );
    }

    #[test]
    fn typed_prefix_planning_refuses_a_direct_setup_transition() {
        let ordinary = base_eight_prefix_catalog();
        let row = base_eight_row(&ordinary, false);
        let refused = find_native_root_schedule(
            row,
            direct_setup(row.schedule().root.output_witness_len),
            ordinary.catalog().policy(),
            Config::ring_challenge_config,
        )
        .unwrap_err();
        assert!(
            matches!(refused, AkitaError::UnsupportedSchedule(_)),
            "{refused}"
        );
    }

    #[test]
    fn direct_setup_planning_refuses_a_typed_prefix_transition() {
        let ordinary = base_eight_prefix_catalog();
        let row = base_eight_row(&ordinary, true);
        let schedule = row.schedule();
        let prefix = schedule.recursive_folds[0].params.setup_prefix().unwrap();
        let typed = NativeRootTransition::new(
            schedule.root.output_witness_len,
            3,
            prefix.setup_natural_len.unwrap(),
        )
        .unwrap();
        let refused = find_direct_setup_native_root_frontier(
            row,
            typed,
            ordinary.catalog().policy(),
            Config::ring_challenge_config,
        )
        .unwrap_err();
        assert!(
            matches!(refused, AkitaError::UnsupportedSchedule(_)),
            "{refused}"
        );
    }

    #[test]
    fn direct_setup_selection_refuses_rows_without_a_recursive_fold() {
        let no_fold = Err(DirectSetupRefusal::NoRecursiveFold);
        let empty = DirectSetupFrontier { rows: Vec::new() };
        assert_eq!(empty.select(PERMISSIVE).selected(), None);

        // A terminal that the search retained beside the folded suffixes.
        let searched = frontier();
        let verdicts = searched.select(PERMISSIVE).verdicts;
        for (row, verdict) in searched.rows().iter().zip(&verdicts) {
            let cut = row.schedule.recursive_folds.is_empty();
            assert_eq!(cut, *verdict == no_fold);
        }

        // The same frontier with every suffix cut down to its terminal.
        let mut terminal_only = searched.clone();
        for row in &mut terminal_only.rows {
            row.schedule.recursive_folds.clear();
        }
        let selection = terminal_only.select(PERMISSIVE);
        assert!(!selection.verdicts.is_empty());
        for verdict in &selection.verdicts {
            assert_eq!(*verdict, no_fold);
        }
        assert_eq!(selection.selected(), None);
    }

    #[test]
    fn direct_setup_selection_refuses_every_row_above_the_work_step_limit() {
        let searched = frontier();
        let least = least_audited(searched, |_, step| step.bits);
        assert!(least > 0);
        let below = DirectSetupLimits {
            max_work_bits: least - 1,
            ..PERMISSIVE
        };
        let selection = searched.select(below);
        assert_eq!(selection.selected(), None);
        let work_step = Err(DirectSetupRefusal::WorkStep);
        assert!(selection.verdicts.contains(&work_step));
        // At the least step of the frontier a row is admitted again.
        let at = DirectSetupLimits {
            max_work_bits: least,
            ..PERMISSIVE
        };
        assert!(searched.select(at).selected().is_some());
    }

    #[test]
    fn direct_setup_selection_refuses_every_row_above_the_setup_bound() {
        let searched = frontier();
        let least = least_audited(searched, |row, _| row.suffix_setup_field_elements);
        let below = DirectSetupLimits {
            max_suffix_setup_field_elements: least - 1,
            ..PERMISSIVE
        };
        let selection = searched.select(below);
        assert_eq!(selection.selected(), None);
        let setup_need = Err(DirectSetupRefusal::SetupNeed);
        assert!(selection.verdicts.contains(&setup_need));
        // At the least need of the frontier a row is admitted again.
        let at = DirectSetupLimits {
            max_suffix_setup_field_elements: least,
            ..PERMISSIVE
        };
        assert!(searched.select(at).selected().is_some());
    }

    #[test]
    fn direct_setup_selection_reports_the_first_refusing_test() {
        use DirectSetupRefusal::{Audit, NoRecursiveFold, QueryLimit, SetupNeed, WorkStep};
        let searched = frontier();
        let rank = searched.select(PERMISSIVE).selected().unwrap();
        let admitted = &searched.rows()[rank];
        assert_eq!(admitted.verdict(PERMISSIVE), Ok(()));
        let work_only = DirectSetupLimits {
            max_work_bits: 0,
            ..PERMISSIVE
        };
        assert_eq!(admitted.verdict(work_only), Err(WorkStep));
        let nothing = DirectSetupLimits {
            max_suffix_setup_field_elements: 0,
            max_work_bits: 0,
        };
        assert_eq!(admitted.verdict(nothing), Err(SetupNeed));

        // Each earlier test hides the later ones.
        let mut row = admitted.clone();
        row.audit = Err("refused".into());
        assert_eq!(row.verdict(nothing), Err(Audit));
        row.suffix_query_count = akita_params::TRANSCRIPT_GRINDING_QUERY_LIMIT;
        assert_eq!(row.verdict(nothing), Err(QueryLimit));
        row.schedule.recursive_folds.clear();
        assert_eq!(row.verdict(nothing), Err(NoRecursiveFold));
    }

    #[test]
    fn direct_setup_frontier_and_selection_are_deterministic() {
        let first = frontier();
        let second = search_frontier();
        assert_eq!(*first, second);
        assert_eq!(first.select(PERMISSIVE), second.select(PERMISSIVE));
        let descriptor = |searched: &DirectSetupFrontier| {
            let rank = searched.select(PERMISSIVE).selected().unwrap();
            searched.rows()[rank].schedule.canonical_descriptor_bytes()
        };
        assert_eq!(descriptor(first), descriptor(&second));

        // The order is strict: it leaves no choice to the search's iteration.
        let keys: Vec<_> = first
            .rows()
            .iter()
            .map(|row| {
                (
                    row.suffix_exact_score,
                    row.suffix_proof_bytes,
                    row.schedule.canonical_descriptor_bytes(),
                )
            })
            .collect();
        assert!(keys.windows(2).all(|pair| pair[0] < pair[1]));
    }

    #[test]
    fn direct_setup_selection_passes_catalog_admission() {
        let ordinary = base_eight_prefix_catalog();
        let policy = ordinary.catalog().policy();
        let seed = smallest_base_eight_row(&ordinary, false);
        let profiles = seed.profiles().clone();
        let cells = seed.schedule().root.output_witness_len;
        let transition = direct_setup(cells);
        let searched = frontier();
        let selection = searched.select(PERMISSIVE);
        let rank = selection.selected().unwrap();
        // The selected row is the least of the order that no test refuses.
        assert!(selection.verdicts[..rank].iter().all(Result::is_err));
        let schedule = searched.rows()[rank].schedule.clone();
        assert_eq!(schedule.root.output_witness_len, cells);
        let successor = &schedule.recursive_folds[0];
        assert_eq!(successor.input_witness_len, cells);
        assert_eq!(
            successor.predecessor_setup_contribution_mode(),
            SetupContributionMode::Direct
        );
        let admitted = ValidatedScheduleCatalog::try_new_native_root(
            "native_admission_fixture",
            [],
            [(profiles, schedule.clone(), transition)],
            policy,
            Config::ring_challenge_config,
        )
        .unwrap();
        assert_eq!(admitted.rows().next().unwrap().schedule(), &schedule);
        // The typed transition refuses the row it did not plan.
        let typed = NativeRootTransition::new(cells, 3, 1 << 20).unwrap();
        let refused = refusal(seed, schedule, typed, policy);
        assert!(
            refused.contains("requires a typed A prefix successor"),
            "{refused}"
        );
    }

    #[test]
    fn typed_prefix_planning_plans_one_schedule_twice() {
        let ordinary = base_eight_prefix_catalog();
        let policy = ordinary.catalog().policy();
        let seed = smallest_base_eight_row(&ordinary, true);
        let cells = seed.schedule().root.output_witness_len;
        let prefix = seed.schedule().recursive_folds[0].params.setup_prefix();
        let natural_len = prefix.unwrap().setup_natural_len.unwrap();
        let transition = NativeRootTransition::new(cells, 3, natural_len).unwrap();
        let plan = || {
            find_native_root_schedule(seed, transition, policy, Config::ring_challenge_config)
                .unwrap()
        };
        let schedule = plan();
        assert_eq!(schedule, plan());
        assert_eq!(schedule.root.output_witness_len, cells);
        let planned = schedule.recursive_folds[0].params.setup_prefix().unwrap();
        assert_eq!(planned.setup_natural_len, Some(natural_len));
    }
}
