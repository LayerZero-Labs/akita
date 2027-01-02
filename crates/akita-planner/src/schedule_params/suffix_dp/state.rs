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

/// The parent prices its own opening and the terminal's reduction or collapse.
/// A recursive successor prices its own opening in its suffix.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct ParentObservableKey {
    d_a: usize,
    opening_vars: usize,
    source_block_len: Option<usize>,
    successor: GrindingSuccessorKey,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum GrindingSuccessorKey {
    Terminal(akita_params::OpeningMethod),
    Recursive {
        outer_payload_bytes: usize,
        setup_prefix_payload_bytes: usize,
        stage3_rounds: usize,
    },
}

impl ParentObservableKey {
    pub(super) fn new(
        policy: &PlannerPolicy,
        level: usize,
        successor: akita_params::FoldSuccessor<'_>,
    ) -> Result<Self, AkitaError> {
        // Only a multi-chunk predecessor pads its bodies to this width.
        // The first single-chunk consumer still follows a multi-chunk fold.
        let source_block_len = level
            .checked_sub(1)
            .is_some_and(|parent| policy.chunks_at_level(parent) > 1)
            .then(|| successor.source_block_len())
            .transpose()?;
        let grinding = match successor {
            akita_params::FoldSuccessor::Terminal(terminal) => {
                GrindingSuccessorKey::Terminal(terminal.opening_method)
            }
            akita_params::FoldSuccessor::Recursive(first) => {
                let outer_payload_bytes = first
                    .outer_payload_geometry()?
                    .transmitted_coefficients()
                    .checked_mul(akita_params::layout::proof_size::field_bytes(
                        policy.decomposition.field_bits(),
                    ))
                    .ok_or_else(|| {
                        AkitaError::InvalidSetup("outer payload byte count overflow".into())
                    })?;
                GrindingSuccessorKey::Recursive {
                    outer_payload_bytes,
                    setup_prefix_payload_bytes:
                        akita_schedules::planner_support::stage3_payload_bytes_for_successor(
                            policy, successor,
                        )?,
                    stage3_rounds: first
                        .setup_prefix()
                        .map_or(0, |prefix| prefix.profile.group.num_vars()),
                }
            }
        };
        Ok(Self {
            d_a: successor.ring_dimension(),
            opening_vars: successor.recursive_opening_num_vars()?,
            source_block_len,
            successor: grinding,
        })
    }
}

/// Inputs shared by all consumers. Each memo entry stores a frontier keyed
/// by the successor geometry visible to the parent.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct ScheduleMemoKey {
    pub(super) level: usize,
    pub(super) current_witness_len: usize,
    /// Immutable producer geometry, shared with child states and eviction keys.
    pub(super) input_chunks: Option<Arc<akita_params::WitnessChunkShape>>,
    pub(super) current_lb: u32,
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

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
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
        &'a dyn Fn(usize) -> Result<akita_challenges::SparseChallengeConfig, AkitaError>,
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
    pub(crate) root_source_contract: Option<akita_params::sis::CommittedSourceContract>,
    pub(crate) precommitted_source_contracts: &'a [akita_params::sis::CommittedSourceContract],
    pub(crate) level_zero_is_root: bool,
    pub(crate) relation_traversal_order: RelationTraversalOrder,
    pub(crate) relation_mode_filter: RelationModeFilter,
}

impl SuffixCtx<'_> {
    pub(super) fn requires_fold_at(&self, level: usize) -> bool {
        level == 1
            && self
                .root_lookup_key
                .is_some_and(|key| !key.precommitteds.is_empty())
    }
}

#[derive(Clone, Copy)]
pub(crate) struct SuffixState<'a> {
    pub(crate) level: usize,
    pub(crate) current_witness_len: usize,
    pub(crate) input_chunks: Option<&'a Arc<akita_params::WitnessChunkShape>>,
    pub(crate) current_lb: u32,
    pub(crate) source_moment: Option<crate::response_model::SourceMomentEstimate>,
    pub(crate) dimension_ceiling: CommitmentRingDims,
    pub(crate) topology: SuffixTopology,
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
    pub(super) fn memo_key(self, policy: &PlannerPolicy) -> ScheduleMemoKey {
        let domain = policy.ring_dimension_schedule;
        let memo_dimensions = if self.level >= domain.num_search_levels {
            crate::schedule_params::suffix_dimension_ceiling(
                domain.suffix_dimensions,
                self.dimension_ceiling,
            )
            .map_or(self.dimension_ceiling, CommitmentRingDims::uniform)
        } else {
            self.dimension_ceiling
        };
        ScheduleMemoKey {
            level: self.level,
            current_witness_len: self.current_witness_len,
            input_chunks: self.input_chunks.cloned(),
            current_lb: self.current_lb,
            source_moment: self.source_moment,
            d_a: memo_dimensions.d_a(),
            d_b: memo_dimensions.d_b(),
            d_d: memo_dimensions.d_d(),
            topology: self.topology,
        }
    }
}
