use super::*;
use akita_challenges::{FoldChallengeFamily, PackingChallengeRoute};

/// Checked opening geometry considered by one planner candidate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PlannerOpeningCandidate {
    EvaluationTrace {
        challenge_config: SparseChallengeConfig,
    },
    SubringCoefficientPacking {
        geometry: akita_params::SubringCoefficientPackingGeometry,
        challenge_config: SparseChallengeConfig,
    },
}

impl PlannerOpeningCandidate {
    /// Preserve the historical full-ring EvaluationTrace candidate.
    pub(crate) fn evaluation_trace(challenge_config: SparseChallengeConfig) -> Self {
        Self::EvaluationTrace { challenge_config }
    }

    /// Enumerate the fixed production packing domain for one role tuple.
    pub(crate) fn coefficient_packing_domain(
        extension_degree: usize,
        dimensions: CommitmentRingDims,
    ) -> Result<Vec<Self>, AkitaError> {
        let mut candidates = Vec::new();
        for &challenge_subring_dimension in akita_challenges::PRODUCTION_FOLD_CHALLENGE_RING_DIMS {
            if let Some(candidate) = Self::coefficient_packing(
                extension_degree,
                dimensions,
                challenge_subring_dimension,
            )? {
                candidates.push(candidate);
            }
        }
        Ok(candidates)
    }

    /// Admit one coefficient-packing candidate before SIS lookup or sizing.
    pub(crate) fn coefficient_packing(
        extension_degree: usize,
        dimensions: CommitmentRingDims,
        challenge_subring_dimension: usize,
    ) -> Result<Option<Self>, AkitaError> {
        dimensions.validate_role_projection()?;
        let Some(geometry) = akita_params::SubringCoefficientPackingGeometry::try_admit(
            extension_degree,
            dimensions.d_a(),
            challenge_subring_dimension,
        )?
        else {
            return Ok(None);
        };
        let family = FoldChallengeFamily::for_packing_route(
            challenge_subring_dimension,
            PackingChallengeRoute::Linf,
        )?;
        Ok(Some(Self::SubringCoefficientPacking {
            geometry,
            challenge_config: family.config(),
        }))
    }

    pub(crate) const fn method(self) -> akita_params::OpeningMethod {
        match self {
            Self::EvaluationTrace { .. } => akita_params::OpeningMethod::EvaluationTrace,
            Self::SubringCoefficientPacking { geometry, .. } => {
                akita_params::OpeningMethod::SubringCoefficientPacking {
                    challenge_subring_dimension: geometry.challenge_subring_dimension(),
                }
            }
        }
    }

    pub(crate) const fn challenge_config(self) -> SparseChallengeConfig {
        match self {
            Self::EvaluationTrace { challenge_config }
            | Self::SubringCoefficientPacking {
                challenge_config, ..
            } => challenge_config,
        }
    }

    pub(crate) const fn challenge_dimension(self, ambient_dimension: usize) -> usize {
        match self {
            Self::EvaluationTrace { .. } => ambient_dimension,
            Self::SubringCoefficientPacking { geometry, .. } => {
                geometry.challenge_subring_dimension()
            }
        }
    }

    /// Resolve the L2 shell at the native challenge dimension for folds and terminals.
    pub(crate) fn selective_l2_config(
        method: akita_params::OpeningMethod,
        d_a: usize,
    ) -> Option<(SparseChallengeConfig, Option<usize>)> {
        match method {
            akita_params::OpeningMethod::EvaluationTrace => {
                Some((akita_challenges::selective_l2_challenge_config(d_a)?, None))
            }
            akita_params::OpeningMethod::SubringCoefficientPacking {
                challenge_subring_dimension: s,
            } => {
                let family =
                    FoldChallengeFamily::for_packing_route(s, PackingChallengeRoute::L2).ok()?;
                Some((family.config(), Some(s)))
            }
        }
    }

    /// Keep the seed geometry when pricing the fold comparator and L2 matrix.
    pub(super) fn selective_l2(mut self, d_a: usize) -> Option<(Self, Option<usize>)> {
        let (config, s) = Self::selective_l2_config(self.method(), d_a)?;
        match &mut self {
            Self::EvaluationTrace { challenge_config }
            | Self::SubringCoefficientPacking {
                challenge_config, ..
            } => *challenge_config = config,
        }
        Some((self, s))
    }

    pub(crate) const fn is_coefficient_packing(self) -> bool {
        matches!(self, Self::SubringCoefficientPacking { .. })
    }

    pub(crate) fn validate_for(
        self,
        extension_degree: usize,
        dimensions: CommitmentRingDims,
    ) -> Result<(), AkitaError> {
        let Self::SubringCoefficientPacking { geometry, .. } = self else {
            self.challenge_config()
                .validate_for_ring_dim(dimensions.d_a())
                .map_err(|reason| AkitaError::InvalidSetup(reason.to_string()))?;
            return Ok(());
        };
        let expected = Self::coefficient_packing(
            extension_degree,
            dimensions,
            geometry.challenge_subring_dimension(),
        )?
        .ok_or_else(|| {
            AkitaError::InvalidSetup(
                "planner coefficient-packing geometry is incompatible with the role dimensions"
                    .into(),
            )
        })?;
        if self != expected {
            return Err(AkitaError::InvalidSetup(
                "planner opening candidate disagrees with its checked geometry".into(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packing_candidate_admission_uses_registered_geometry() {
        let admitted = PlannerOpeningCandidate::coefficient_packing(
            2,
            CommitmentRingDims {
                inner: 256,
                outer: 128,
                opening: 64,
            },
            64,
        )
        .expect("valid packing request")
        .expect("registered quadratic packing geometry");
        assert_eq!(
            admitted.method(),
            akita_params::OpeningMethod::SubringCoefficientPacking {
                challenge_subring_dimension: 64
            }
        );
        assert_eq!(
            admitted.challenge_config(),
            SparseChallengeConfig::production_for_ring_dim(64).unwrap()
        );
        assert!(admitted.is_coefficient_packing());

        assert!(PlannerOpeningCandidate::coefficient_packing(
            2,
            CommitmentRingDims::uniform(256),
            32
        )
        .is_err());
        assert!(PlannerOpeningCandidate::coefficient_packing(
            4,
            CommitmentRingDims::uniform(128),
            64
        )
        .unwrap()
        .is_some());
        assert!(PlannerOpeningCandidate::coefficient_packing(
            4,
            CommitmentRingDims::uniform(128),
            256
        )
        .unwrap()
        .is_none());
        assert!(PlannerOpeningCandidate::coefficient_packing(
            2,
            CommitmentRingDims {
                inner: 256,
                outer: 128,
                opening: 256,
            },
            64
        )
        .unwrap()
        .is_some());
    }

    #[test]
    fn packing_domain_is_exact_for_each_extension_degree() {
        let dimensions = CommitmentRingDims {
            inner: 256,
            outer: 128,
            opening: 64,
        };
        for extension_degree in [1, 2, 4] {
            let actual =
                PlannerOpeningCandidate::coefficient_packing_domain(extension_degree, dimensions)
                    .unwrap()
                    .into_iter()
                    .map(|candidate| match candidate.method() {
                        akita_params::OpeningMethod::SubringCoefficientPacking {
                            challenge_subring_dimension,
                        } => challenge_subring_dimension,
                        akita_params::OpeningMethod::EvaluationTrace => unreachable!(),
                    })
                    .collect::<Vec<_>>();
            assert_eq!(actual, [64, 128, 256]);
        }
    }

    #[test]
    fn evaluation_trace_rejects_an_unaudited_challenge_family() {
        let candidate =
            PlannerOpeningCandidate::evaluation_trace(SparseChallengeConfig::pm1_only(0));
        assert!(candidate
            .validate_for(1, CommitmentRingDims::uniform(256))
            .is_err());
    }
}
