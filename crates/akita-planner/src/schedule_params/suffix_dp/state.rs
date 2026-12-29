use super::*;

/// Result of the suffix DP at one state. Each selection objective retains the
/// candidates its parent needs because proof-size and setup-envelope pricing
/// depend on the child's first step:
///
/// - setup and payload winners keyed by the parent-visible first fold. Direct
///   states store only payload winners; prefix/root states share each key
///   between both projections. The setup projection is lexicographically best
///   by first direct setup scan and then proof payload. The payload projection
///   is the smallest-payload schedule used after an earlier direct edge has
///   fixed the setup-size objective.
pub(crate) struct SuffixResult {
    pub(super) payload_only: BTreeMap<ParentObservableKey, Vec<ScheduleCandidate>>,
    pub(super) setup_and_payload: BTreeMap<ParentObservableKey, frontier::ObjectiveChoices>,
    /// The largest setup field elements the search of this state and of
    /// every state below it compared, or would compare, with a setup
    /// budget, and of every candidate it offers its parent. A search under
    /// any budget at least this large repeats that search exactly
    /// ([`ScheduleMemo::reusable_under`]).
    pub(super) largest_setup_field_elements: usize,
}

impl SuffixResult {
    pub(crate) fn payload_candidates(&self) -> impl Iterator<Item = &ScheduleCandidate> {
        self.payload_only.values().flatten().chain(
            self.setup_and_payload
                .values()
                .flat_map(frontier::ObjectiveChoices::payload_candidates),
        )
    }

    pub(crate) fn setup_candidates(&self) -> impl Iterator<Item = &ScheduleCandidate> {
        self.setup_and_payload
            .values()
            .flat_map(frontier::ObjectiveChoices::setup_candidates)
    }
}

/// Exact successor geometry visible to a parent fold.
///
/// The parent prices the child's commitment and optional Stage-3 setup-prefix
/// payloads, and uses its grinding geometry and source-block width to price
/// the parent fold. Other matrix and opening choices remain part of the full
/// schedule for the canonical tie-break, but cannot affect the parent edge price.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct ParentObservableKey {
    outer_payload_bytes: usize,
    setup_prefix_payload_bytes: usize,
    grinding_successor: GrindingSuccessorKey,
    /// Successor source-block coefficient width used to align multi-chunk
    /// predecessor bodies. Retained policy-wide whenever multi-chunk folds
    /// are enabled, including states whose predecessor has already contracted.
    source_block_len: Option<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum GrindingSuccessorKey {
    Recursive {
        d_a: usize,
        opening_vars: usize,
        stage3_rounds: usize,
    },
    Terminal {
        d_a: usize,
        opening_vars: usize,
        live_blocks: u64,
        /// `log2` size of the terminal challenge set that prices the
        /// terminal fold proof of work.
        challenge_set_bits: u32,
    },
}

impl ParentObservableKey {
    pub(super) fn new(
        policy: &PlannerPolicy,
        recursive: Option<&akita_params::CommittedGroupParams>,
        terminal: Option<&CandidateTerminalResponse>,
    ) -> Result<Self, AkitaError> {
        if recursive.is_some() == terminal.is_some() {
            return Err(AkitaError::InvalidSetup(
                "parent key requires exactly one successor".into(),
            ));
        }
        let Some(first) = recursive else {
            let CandidateTerminalResponse {
                params: terminal,
                fold_cost,
                ..
            } = terminal.ok_or_else(|| {
                AkitaError::InvalidSetup("parent key is missing its terminal successor".into())
            })?;
            return Ok(Self {
                source_block_len: (policy.chunks_at_level(0) > 1)
                    .then(|| akita_params::FoldSuccessor::Terminal(terminal).source_block_len())
                    .transpose()?,
                outer_payload_bytes: 0,
                setup_prefix_payload_bytes: 0,
                grinding_successor: GrindingSuccessorKey::Terminal {
                    d_a: terminal.d_a(),
                    opening_vars: terminal.recursive_opening_num_vars()?,
                    live_blocks: u64::try_from(terminal.blocks.live_blocks).map_err(|_| {
                        AkitaError::InvalidSetup(
                            "terminal live-block count exceeds grinding query width".into(),
                        )
                    })?,
                    challenge_set_bits: fold_cost.challenge_set_bits(),
                },
            });
        };
        let payload = first.outer_payload_geometry()?;
        let outer_payload_bytes = payload
            .transmitted_coefficients()
            .checked_mul(akita_params::layout::proof_size::field_bytes(
                policy.decomposition.field_bits(),
            ))
            .ok_or_else(|| AkitaError::InvalidSetup("outer payload byte count overflow".into()))?;
        Ok(Self {
            source_block_len: (policy.chunks_at_level(0) > 1)
                .then(|| akita_params::FoldSuccessor::Recursive(first).source_block_len())
                .transpose()?,
            outer_payload_bytes,
            setup_prefix_payload_bytes:
                akita_schedules::planner_support::stage3_payload_bytes_for_successor(
                    policy,
                    akita_params::FoldSuccessor::Recursive(first),
                )?,
            grinding_successor: GrindingSuccessorKey::Recursive {
                d_a: first.d_a(),
                opening_vars: first.recursive_opening_num_vars()?,
                stage3_rounds: first
                    .setup_prefix()
                    .map_or(0, |prefix| prefix.profile.group.num_vars()),
            },
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct ScheduleMemoKey {
    pub(super) level: usize,
    pub(super) current_witness_len: usize,
    /// Immutable producer geometry, shared with child states and eviction keys.
    pub(super) input_chunks: Option<Arc<akita_params::WitnessChunkShape>>,
    pub(super) current_lb: u32,
    pub(super) projected: Option<ProjectedAncestor>,
    pub(super) source_moment: Option<crate::response_model::SourceMomentEstimate>,
    pub(super) d_a: usize,
    pub(super) d_b: usize,
    pub(super) d_d: usize,
    pub(super) topology: SuffixTopology,
}

impl ScheduleMemoKey {
    const fn is_direct(&self) -> bool {
        self.topology.incoming_setup_prefix().is_none()
    }
}

pub(crate) struct ScheduleMemo {
    entries: HashMap<ScheduleMemoKey, MemoEntry>,
    direct_insertion_order: VecDeque<ScheduleMemoKey>,
    prefixed_insertion_order: VecDeque<ScheduleMemoKey>,
    pub(super) setup_prefixes: SetupPrefixSearchCache,
}

pub(super) struct MemoEntry {
    pub(super) result: Arc<SuffixResult>,
    pub(super) referenced: bool,
}

// Completed frontier entries omit construction-only descriptors and share
// incoming ownership shapes between the map, eviction queue, and child states.
const MAX_SUFFIX_SEARCH_CACHE_ENTRIES: usize = 524_288;
// Prefix layouts create a much wider stream of one-off states than ordinary
// suffixes. Separate quotas keep that stream from evicting direct states while
// preserving a hard bound on the completed exact-DP cache.
const MAX_DIRECT_SUFFIX_CACHE_ENTRIES: usize = 393_216;
const MAX_PREFIXED_SUFFIX_CACHE_ENTRIES: usize =
    MAX_SUFFIX_SEARCH_CACHE_ENTRIES - MAX_DIRECT_SUFFIX_CACHE_ENTRIES;
const MAX_SECOND_CHANCE_PROBES: usize = 16;

#[cfg(test)]
#[test]
#[ignore = "manual peak-RSS measurement with both cache quotas saturated"]
fn memo_cache_pressure() {
    let multi = std::env::var_os("AKITA_MEMO_MULTI_CHUNK").is_some();
    let mut memo = ScheduleMemo::new();
    let result = empty_suffix_result();
    for (topology, capacity) in [
        (
            SuffixTopology::Direct {
                payload_phase: akita_params::CommitmentPayloadPhase::CompressedPrefix,
                relation_phase: RingRelationPhase::QuotientPrefix,
            },
            MAX_DIRECT_SUFFIX_CACHE_ENTRIES,
        ),
        (
            SuffixTopology::SetupPrefixed { natural_len: 64 },
            MAX_PREFIXED_SUFFIX_CACHE_ENTRIES,
        ),
    ] {
        for index in 0..capacity + 1 {
            // Give every multi-chunk state its own allocation: even without
            // sharing between sibling states, map/deque copies share the shape.
            let input_chunks = multi.then(|| {
                let mut body_lengths = [64; akita_params::MAX_WITNESS_CHUNKS];
                body_lengths[0] += index;
                Arc::new(akita_params::WitnessChunkShape {
                    body_lengths,
                    num_chunks: 8,
                    tail: akita_params::WitnessTailShape::from_len(5),
                })
            });
            memo.insert(
                ScheduleMemoKey {
                    level: 1,
                    current_witness_len: 1024 + index,
                    input_chunks,
                    current_lb: 3,
                    projected: None,
                    source_moment: None,
                    d_a: 64,
                    d_b: 64,
                    d_d: 64,
                    topology,
                },
                Arc::clone(&result),
                None,
            );
        }
    }
    assert_eq!(memo.len(), MAX_SUFFIX_SEARCH_CACHE_ENTRIES);
    eprintln!(
        "multi={multi}, memo_entries={}, key_bytes={}",
        memo.len(),
        std::mem::size_of::<ScheduleMemoKey>()
    );
}

pub(super) fn evict_suffix_entry(
    entries: &mut HashMap<ScheduleMemoKey, MemoEntry>,
    insertion_order: &mut VecDeque<ScheduleMemoKey>,
) {
    let mut probes = 0;
    while let Some(evicted) = insertion_order.pop_front() {
        let recently_referenced = probes < MAX_SECOND_CHANCE_PROBES
            && entries.get_mut(&evicted).is_some_and(|entry| {
                let referenced = entry.referenced;
                entry.referenced = false;
                referenced
            });
        if recently_referenced {
            insertion_order.push_back(evicted);
            probes += 1;
        } else {
            entries.remove(&evicted);
            break;
        }
    }
}

impl ScheduleMemo {
    pub(crate) fn new() -> Self {
        Self {
            entries: HashMap::new(),
            direct_insertion_order: VecDeque::new(),
            prefixed_insertion_order: VecDeque::new(),
            setup_prefixes: SetupPrefixSearchCache::default(),
        }
    }

    /// The entries of this memo that a search under `setup_field_budget`,
    /// offering projected-L2 forms at no level past `deepest_offered_level`,
    /// would repeat exactly, in a fresh memo: those of states without a
    /// projected-L2 ancestor past that level, whose candidates the offer and
    /// a placement's rings leave alone, and whose
    /// [`SuffixResult::largest_setup_field_elements`] fits the budget, so
    /// that the budget admits every edge this memo's search admitted below
    /// them and rejects every edge it rejected (this memo's budget being at
    /// least as large).
    pub(crate) fn reusable_under(
        self,
        setup_field_budget: usize,
        deepest_offered_level: usize,
    ) -> Self {
        let mut entries = self.entries;
        entries.retain(|key, entry| {
            key.projected.is_none()
                && key.level > deepest_offered_level
                && entry.result.largest_setup_field_elements <= setup_field_budget
        });
        let kept = |order: VecDeque<ScheduleMemoKey>| -> VecDeque<ScheduleMemoKey> {
            order
                .into_iter()
                .filter(|key| entries.contains_key(key))
                .collect()
        };
        Self {
            direct_insertion_order: kept(self.direct_insertion_order),
            prefixed_insertion_order: kept(self.prefixed_insertion_order),
            entries,
            setup_prefixes: SetupPrefixSearchCache::default(),
        }
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    pub(super) fn contains(&self, key: &ScheduleMemoKey) -> bool {
        self.entries.contains_key(key)
    }

    pub(super) fn get(&mut self, key: &ScheduleMemoKey) -> Option<&Arc<SuffixResult>> {
        self.entries.get_mut(key).map(|entry| {
            entry.referenced = true;
            &entry.result
        })
    }

    pub(super) fn insert(
        &mut self,
        key: ScheduleMemoKey,
        result: Arc<SuffixResult>,
        diagnostics: Option<&crate::diagnostics::PlannerDiagnostics>,
    ) {
        if let Entry::Occupied(mut existing) = self.entries.entry(key.clone()) {
            existing.insert(MemoEntry {
                result,
                referenced: true,
            });
            return;
        }
        let (insertion_order, capacity) = if key.is_direct() {
            (
                &mut self.direct_insertion_order,
                MAX_DIRECT_SUFFIX_CACHE_ENTRIES,
            )
        } else {
            (
                &mut self.prefixed_insertion_order,
                MAX_PREFIXED_SUFFIX_CACHE_ENTRIES,
            )
        };
        if insertion_order.len() >= capacity {
            evict_suffix_entry(&mut self.entries, insertion_order);
        }
        insertion_order.push_back(key.clone());
        self.entries.insert(
            key,
            MemoEntry {
                result,
                referenced: false,
            },
        );
        if let Some(diagnostics) = diagnostics {
            diagnostics.record_memo_occupancy(
                self.entries.len(),
                self.direct_insertion_order.len(),
                self.prefixed_insertion_order.len(),
            );
        }
    }

    pub(crate) fn setup_prefix_cache_diagnostics(&self) -> (usize, usize) {
        self.setup_prefixes.diagnostics()
    }
}

pub(super) fn empty_suffix_result() -> Arc<SuffixResult> {
    Arc::new(SuffixResult {
        payload_only: BTreeMap::new(),
        setup_and_payload: BTreeMap::new(),
        largest_setup_field_elements: 0,
    })
}

/// Upper bound on a schedule's total setup field elements for one search.
///
/// Every rejection records its setup size, so a caller whose search found
/// nothing can learn the smallest size it excluded.
pub(crate) struct SetupFieldBudget {
    limit: usize,
    min_rejected: std::cell::Cell<Option<usize>>,
}

impl SetupFieldBudget {
    pub(crate) const fn new(limit: usize) -> Self {
        Self {
            limit,
            min_rejected: std::cell::Cell::new(None),
        }
    }

    /// Whether `setup_field_elements` fits, recording it when it does not.
    pub(crate) fn admits(&self, setup_field_elements: usize) -> bool {
        if setup_field_elements <= self.limit {
            return true;
        }
        self.min_rejected.set(Some(
            self.min_rejected
                .get()
                .map_or(setup_field_elements, |min| min.min(setup_field_elements)),
        ));
        false
    }

    /// Smallest setup size this budget rejected, if any.
    pub(crate) fn min_rejected(&self) -> Option<usize> {
        self.min_rejected.get()
    }
}

/// DP-invariant inputs for the suffix search.
///
/// Values that remain constant across the whole recursion are carried in one
/// context value rather than as per-call arguments.
#[derive(Clone, Copy)]
pub(crate) struct SuffixCtx<'a> {
    pub(crate) policy: &'a PlannerPolicy,
    pub(crate) challenge_order: akita_params::ChallengeFieldOrder,
    pub(crate) diagnostics: Option<&'a crate::diagnostics::PlannerDiagnostics>,
    pub(crate) ring_challenge_config:
        &'a dyn Fn(usize) -> Result<akita_challenges::FoldChallengeDistribution, AkitaError>,
    pub(crate) key: PolynomialGroupLayout,
    pub(crate) setup_field_budget: Option<&'a SetupFieldBudget>,
    pub(crate) root_lookup_key: Option<&'a ScheduleLookupKey>,
    /// Optional exact main-group root selected by an earlier scalar plan.
    ///
    /// Adapted grouped planning keeps this root's own A/B geometry and opening
    /// plan, while allowing the fold-owned shared D matrix and every successor
    /// level to be rebuilt for the added groups.
    pub(crate) root_main_constraint: Option<&'a CommittedGroupParams>,
    /// Approved scalar schedule whose structural suffix choices guide adapted
    /// planning. All length-, rank-, and security-derived values are rebuilt.
    pub(crate) adaptation_guide: Option<&'a akita_params::FoldSchedule>,
    /// Extension seam: restrict a caller-selected root setup edge without
    /// changing canonical planning; <https://github.com/LayerZero-Labs/akita/issues/285>.
    pub(crate) root_setup_mode: Option<akita_params::SetupContributionMode>,
    pub(crate) root_source_contract: Option<akita_params::sis::CommittedSourceContract>,
    pub(crate) precommitted_source_contracts: &'a [akita_params::sis::CommittedSourceContract],
    pub(crate) level_zero_is_root: bool,
    pub(crate) relation_traversal_order: RelationTraversalOrder,
    pub(crate) relation_mode_filter: RelationModeFilter,
    pub(crate) projected_l2_route: super::super::ProjectedL2Route,
    /// Extension seam: projected L2 norm check (#538). The projected-L2
    /// forms the search offers; `None` without a placement.
    pub(crate) projected_l2_offer: Option<super::super::ProjectedL2Offer<'a>>,
    /// Extension seam: projected L2 norm check (#538). The schedule the
    /// search replays, whose forms alone each level takes.
    pub(crate) projected_l2_replay: Option<&'a super::super::ProjectedL2Replay<'a>>,
}

#[derive(Clone, Copy)]
pub(crate) struct SuffixState<'a> {
    pub(crate) level: usize,
    pub(crate) current_witness_len: usize,
    pub(crate) input_chunks: Option<&'a Arc<akita_params::WitnessChunkShape>>,
    pub(crate) current_lb: u32,
    /// Extension seam: projected L2 norm check (#538). The projected-L2 level
    /// before this one, if any.
    pub(crate) projected: Option<ProjectedAncestor>,
    pub(crate) source_moment: Option<crate::response_model::SourceMomentEstimate>,
    pub(crate) dimension_ceiling: CommitmentRingDims,
    pub(crate) topology: SuffixTopology,
}

/// Extension seam: projected L2 norm check (#538). What the projected-L2
/// levels of a schedule leave the levels after them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ProjectedAncestor {
    /// The witness this level reads when the fold before it is the
    /// projected-L2 level; `None` further on, where the witness is balanced
    /// digits of `current_lb`.
    pub(crate) source: Option<ProjectedSource>,
    /// The largest fold-level count whose pool-exhaustion margin admits
    /// every projected-L2 level's per-attempt loss
    /// ([`akita_params::AttemptMargin::horizon`] of
    /// [`CommittedGroupParams::projected_attempt_loss`]). The levels after it
    /// read the loss only through this count, so states whose losses share
    /// it share one memo entry. A count past `MAX_RECURSION_DEPTH + 1`, the
    /// most fold levels a search plans, admits the same suffixes, so the
    /// count is capped there. The level prune still compares projected-L2
    /// forms at their exact loss (`prune::level_candidates`).
    pub(crate) horizon: usize,
}

/// Extension seam: projected L2 norm check (#538). The witness a
/// projected-L2 level emits, as the level after it reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ProjectedSource {
    /// The closed bound of its cells ([`CommittedGroupParams::witness_coeff_abs`]),
    /// which can exceed the balanced range of `current_lb`, the basis the
    /// level commits it in as one digit.
    pub(crate) abs: u64,
    /// `E_w`, the bound on its squared norm
    /// ([`akita_params::CheckedFoldLevel::projected_witness_energy`]), which prices a
    /// terminal reading it.
    pub(crate) energy: u128,
    /// `E_h`, a bound on its squared norm on an honest accepted attempt
    /// ([`akita_params::CheckedFoldLevel::projected_honest_witness_energy`]),
    /// which sizes the source energy and response floor of a fold reading
    /// it.
    pub(crate) honest_energy: u128,
}

impl ProjectedSource {
    /// The source of cell bound `abs`, energy `energy` and honest energy
    /// `honest_energy`, the bound and the honest energy rounded up to their
    /// grids: four significant bits, so within an eighth above the exact
    /// value, and a cell bound of the form `j·2^e − 1`, whose grid holds
    /// every `2^k − 1` a storage width admits. A level planned for a looser
    /// source admits the exact one at the same cost, so sources in one grid
    /// cell share one memo entry, as in the study's search
    /// (`specs/projected-l2-norm-check.md`, Placement). The energy stays
    /// exact: a terminal reading the source prices A at the acceptance cap of
    /// exactly that energy, which the audit recomputes from the schedule.
    fn at_grid(abs: u64, energy: u128, honest_energy: u128) -> Self {
        let abs_grid = |value: u64| {
            let shift = (u64::BITS - (value + 1).leading_zeros()).saturating_sub(4);
            ((value + 1).div_ceil(1 << shift) << shift) - 1
        };
        let energy_grid = |value: u128| {
            let shift = (u128::BITS - value.leading_zeros()).saturating_sub(4);
            value.div_ceil(1 << shift).saturating_mul(1 << shift)
        };
        Self {
            abs: abs_grid(abs),
            energy,
            honest_energy: energy_grid(honest_energy),
        }
    }
}

/// Extension seam: projected L2 norm check (#538). The witness a terminal
/// reads after a state whose projected-L2 source is `source`, as
/// [`akita_params::FoldSchedule::terminal_source`] derives it from the
/// schedule.
pub(super) const fn terminal_source(
    source: Option<ProjectedSource>,
) -> akita_params::TerminalSource {
    match source {
        Some(_) => akita_params::TerminalSource::ProjectedL2,
        None => akita_params::TerminalSource::DigitRange,
    }
}

/// Complete suffix topology. Prefix-bearing states cannot also carry raw
/// payload or reduced-relation phases.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum SuffixTopology {
    Direct {
        payload_phase: akita_params::CommitmentPayloadPhase,
        relation_phase: RingRelationPhase,
    },
    SetupPrefixed {
        natural_len: usize,
    },
}

impl SuffixTopology {
    #[must_use]
    pub(crate) const fn incoming_setup_prefix(self) -> Option<usize> {
        match self {
            Self::Direct { .. } => None,
            Self::SetupPrefixed { natural_len } => Some(natural_len),
        }
    }

    #[must_use]
    pub(crate) const fn payload_phase(self) -> akita_params::CommitmentPayloadPhase {
        match self {
            Self::Direct { payload_phase, .. } => payload_phase,
            Self::SetupPrefixed { .. } => akita_params::CommitmentPayloadPhase::CompressedPrefix,
        }
    }

    pub(crate) fn relation_domain(
        self,
        absolute_level: usize,
        witness_chunk: akita_params::ChunkedWitnessCfg,
        opening: akita_params::OpeningMethod,
        diagnostics: Option<&crate::diagnostics::PlannerDiagnostics>,
    ) -> Result<RelationSearchDomain, AkitaError> {
        let (relation_phase, consumes_setup_prefix) = match self {
            Self::Direct { relation_phase, .. } => (relation_phase, false),
            Self::SetupPrefixed { .. } => (RingRelationPhase::QuotientPrefix, true),
        };
        RelationSearchDomain::for_topology(
            relation_phase,
            absolute_level,
            witness_chunk,
            RelationCandidateTopology::new(consumes_setup_prefix, opening),
            diagnostics,
        )
    }

    #[must_use]
    pub(crate) const fn relation_phase(self) -> RingRelationPhase {
        match self {
            Self::Direct { relation_phase, .. } => relation_phase,
            Self::SetupPrefixed { .. } => RingRelationPhase::QuotientPrefix,
        }
    }

    #[must_use]
    pub(crate) const fn direct_successor(
        self,
        payload_mode: akita_params::CommitmentPayloadMode,
        transition: akita_params::RingRelationMode,
    ) -> Self {
        Self::Direct {
            payload_phase: self.payload_phase().after(payload_mode),
            relation_phase: self.relation_phase().after(transition),
        }
    }

    #[must_use]
    pub(crate) const fn offloaded_successor(
        transition: akita_params::RingRelationMode,
        payload_mode: akita_params::CommitmentPayloadMode,
        natural_len: usize,
    ) -> Option<Self> {
        if !transition.is_reduced_evaluation() && payload_mode.is_compressed() {
            Some(Self::SetupPrefixed { natural_len })
        } else {
            None
        }
    }
}

impl SuffixState<'_> {
    /// The witness the fold at this state reads, which only a projected-L2
    /// level reads ([`FoldPredecessor`]): the closed bound of a projected-L2
    /// producer, otherwise balanced digits of `current_lb`, and
    /// [`FoldPredecessor::Unplanned`] for a basis with no signed-digit
    /// kernel, which a projected-L2 level refuses.
    pub(super) fn predecessor(self, level_zero_is_root: bool) -> FoldPredecessor {
        if level_zero_is_root && self.level == 0 {
            return FoldPredecessor::Root;
        }
        if let Some(source) = self.projected_source() {
            return FoldPredecessor::Level(akita_params::WitnessCoeffBound::Closed(source.abs));
        }
        akita_params::balanced_signed_digit_abs_bound(self.current_lb)
            .map_or(FoldPredecessor::Unplanned, |abs| {
                FoldPredecessor::Level(akita_params::WitnessCoeffBound::HalfOpen(abs))
            })
    }

    /// Extension seam: projected L2 norm check (#538). The witness this
    /// level reads when the fold before it is a projected-L2 level
    /// ([`ProjectedAncestor::source`]).
    pub(super) fn projected_source(self) -> Option<ProjectedSource> {
        self.projected.and_then(|ancestor| ancestor.source)
    }

    /// Extension seam: projected L2 norm check (#538). The projected-L2
    /// ancestor of the level after a fold planned from this state at
    /// `params`, checked as `checked_level`: `params` itself when it is a
    /// projected-L2 level, with the witness it emits and the horizon of every
    /// projected-L2 level so far; otherwise this state's ancestor, whose
    /// witness the next level no longer reads.
    pub(super) fn successor_projected(
        self,
        level_zero_is_root: bool,
        params: &CommittedGroupParams,
        checked_level: &akita_params::CheckedFoldLevel,
    ) -> Result<Option<ProjectedAncestor>, AkitaError> {
        if params.projected_l2.is_none() {
            return Ok(self.projected.map(|ancestor| ProjectedAncestor {
                source: None,
                ..ancestor
            }));
        }
        let predecessor = self.predecessor(level_zero_is_root);
        let predecessor_abs = match predecessor {
            FoldPredecessor::Root => None,
            FoldPredecessor::Level(bound) => Some(bound.abs()),
            FoldPredecessor::Unplanned => {
                return Err(AkitaError::Internal(
                    "a projected-L2 fold without a planned predecessor".into(),
                ))
            }
        };
        let missing =
            || AkitaError::Internal("a projected-L2 fold without its witness energy".into());
        let energy = checked_level
            .projected_witness_energy()
            .ok_or_else(missing)?;
        let honest_energy = checked_level
            .projected_honest_witness_energy()
            .ok_or_else(missing)?;
        Ok(Some(ProjectedAncestor {
            source: Some(ProjectedSource::at_grid(
                params.witness_coeff_abs(predecessor_abs)?.abs(),
                energy,
                honest_energy,
            )),
            horizon: self
                .projected
                .map_or(usize::MAX, |ancestor| ancestor.horizon)
                .min(akita_params::AttemptMargin::horizon(
                    params.projected_attempt_loss()?,
                ))
                .min(MAX_RECURSION_DEPTH + 1),
        }))
    }

    pub(super) fn memo_key(self, policy: &PlannerPolicy) -> ScheduleMemoKey {
        let domain = policy.ring_dimension_schedule;
        let memo_dimensions = if self.level >= domain.num_search_levels {
            // Extension seam: projected L2 norm check (#538). A narrow B or D
            // ceiling stays in the key.
            crate::schedule_params::suffix_ceiling(domain.suffix_dimensions, self.dimension_ceiling)
                .unwrap_or(self.dimension_ceiling)
        } else {
            self.dimension_ceiling
        };
        ScheduleMemoKey {
            level: self.level,
            current_witness_len: self.current_witness_len,
            input_chunks: self.input_chunks.cloned(),
            current_lb: self.current_lb,
            projected: self.projected,
            source_moment: self.source_moment,
            d_a: memo_dimensions.d_a(),
            d_b: memo_dimensions.d_b(),
            d_d: memo_dimensions.d_d(),
            topology: self.topology,
        }
    }
}
