use akita_error::AkitaError;
use akita_params::{RelationCandidateTopology, RingRelationMode, RingRelationPhase};

/// Canonical reason an otherwise-considered reduced transition is ineligible.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReducedTransitionRejection {
    MultiChunkFold,
    IncomingSetupPrefix,
    OutgoingSetupOffload,
}

/// Non-empty legal relation domain for one recursive fold topology.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RelationSearchDomain {
    QuotientOnly,
    ReducedOnly,
    QuotientAndReduced,
}

/// Candidate traversal only; it must not affect the exact selected schedule.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum RelationTraversalOrder {
    #[default]
    Canonical,
    #[cfg(all(test, feature = "catalog-gen"))]
    Reversed,
}

/// Restrictions on the production candidate search.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RelationModeFilter {
    #[default]
    All,
    /// Exclude evaluation trace from every fold and the terminal.
    PackingOnly,
    /// Require a terminal at a particular depth, still subject to admission.
    #[cfg(feature = "test-support")]
    ForceTerminal {
        level: usize,
        opening_method: akita_params::OpeningMethod,
        route: akita_challenges::PackingChallengeRoute,
        d_a: usize,
    },
    #[cfg(feature = "test-support")]
    QuotientOnly,
    /// Require an emitted fold at this absolute level. An L2 guide waives
    /// only the rank comparison. The planner still derives every matrix.
    #[cfg(feature = "test-support")]
    ForceFold {
        level: usize,
        opening_method: akita_params::OpeningMethod,
        ring_relation_mode: RingRelationMode,
        route: akita_challenges::PackingChallengeRoute,
        d_a: usize,
    },
}

impl RelationSearchDomain {
    pub(crate) fn filtered(self, filter: RelationModeFilter) -> Result<Self, AkitaError> {
        match (self, filter) {
            (domain, RelationModeFilter::All | RelationModeFilter::PackingOnly) => Ok(domain),
            #[cfg(feature = "test-support")]
            (
                domain,
                RelationModeFilter::ForceFold { .. } | RelationModeFilter::ForceTerminal { .. },
            ) => Ok(domain),
            #[cfg(feature = "test-support")]
            (Self::QuotientOnly | Self::QuotientAndReduced, RelationModeFilter::QuotientOnly) => {
                Ok(Self::QuotientOnly)
            }
            #[cfg(feature = "test-support")]
            (Self::ReducedOnly, RelationModeFilter::QuotientOnly) => Err(AkitaError::InvalidSetup(
                "quotient-only search reached a reduced-only suffix".into(),
            )),
        }
    }
    #[must_use]
    pub(crate) const fn transitions(self) -> &'static [RingRelationMode] {
        match self {
            Self::QuotientOnly => &[RingRelationMode::QuotientLift],
            Self::ReducedOnly => &[RingRelationMode::ReducedEvaluation],
            Self::QuotientAndReduced => &[
                RingRelationMode::QuotientLift,
                RingRelationMode::ReducedEvaluation,
            ],
        }
    }

    #[must_use]
    pub(crate) const fn transitions_in(
        self,
        _order: RelationTraversalOrder,
    ) -> &'static [RingRelationMode] {
        #[cfg(all(test, feature = "catalog-gen"))]
        if matches!(
            (self, _order),
            (Self::QuotientAndReduced, RelationTraversalOrder::Reversed)
        ) {
            return &[
                RingRelationMode::ReducedEvaluation,
                RingRelationMode::QuotientLift,
            ];
        }
        self.transitions()
    }

    #[must_use]
    pub(crate) const fn has_multiple_modes(self) -> bool {
        matches!(self, Self::QuotientAndReduced)
    }

    /// Whether this fold domain admits the complete typed transition.
    #[must_use]
    pub(crate) fn admits(self, transition: RingRelationMode) -> bool {
        self.transitions().contains(&transition)
    }

    #[must_use]
    pub(crate) const fn including_terminal_quotient(self) -> Self {
        match self {
            Self::ReducedOnly | Self::QuotientAndReduced => Self::QuotientAndReduced,
            Self::QuotientOnly => Self::QuotientOnly,
        }
    }

    pub(crate) const fn for_mode(mode: RingRelationMode) -> Self {
        match mode {
            RingRelationMode::QuotientLift => Self::QuotientOnly,
            RingRelationMode::ReducedEvaluation => Self::ReducedOnly,
        }
    }
}

impl RelationSearchDomain {
    /// Enumerate the complete legal transition domain for one fold topology.
    pub(crate) fn for_topology(
        phase: RingRelationPhase,
        absolute_level: usize,
        witness_chunk: akita_params::ChunkedWitnessCfg,
        topology: RelationCandidateTopology,
        diagnostics: Option<&crate::diagnostics::PlannerDiagnostics>,
    ) -> Result<RelationSearchDomain, AkitaError> {
        if matches!(phase, RingRelationPhase::QuotientPrefix) {
            if witness_chunk.num_chunks > 1 {
                if let Some(diagnostics) = diagnostics {
                    diagnostics
                        .record_reduced_rejection(ReducedTransitionRejection::MultiChunkFold);
                }
            }
            if topology.consumes_setup_prefix() {
                if let Some(diagnostics) = diagnostics {
                    diagnostics
                        .record_reduced_rejection(ReducedTransitionRejection::IncomingSetupPrefix);
                }
            }
        }
        let domain = match phase.candidate_modes(absolute_level, witness_chunk, topology) {
            [RingRelationMode::QuotientLift, RingRelationMode::ReducedEvaluation] => Self::QuotientAndReduced,
            [RingRelationMode::QuotientLift] => Self::QuotientOnly,
            [RingRelationMode::ReducedEvaluation] => Self::ReducedOnly,
            _ => return Err(AkitaError::InvalidSetup("reduced-evaluation suffix requires a single-chunk setup-direct fold after the required packing prefix".into())),
        };
        if let Some(diagnostics) = diagnostics {
            diagnostics.record_relation_domain(domain);
        }
        Ok(domain)
    }
}
