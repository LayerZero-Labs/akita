//! Canonical method-aware fold-challenge dispatch shared by prover and verifier.

use akita_challenges::{Challenges, FoldChallengeDrawDomain, FoldDraw};
use akita_error::AkitaError;
use jolt_field::{ExtField, Field};

use crate::CoefficientPackingChallenges;
use akita_params::SubringCoefficientPackingGeometry;

/// Runtime value carried by one of Akita's two opening methods.
///
/// The schedule chooses an [`OpeningMethod`](akita_params::OpeningMethod); this family preserves that same
/// method distinction while each protocol stage supplies its own payloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OpeningFamily<Trace, Packing> {
    /// Value belonging to the full-A evaluation-trace method.
    EvaluationTrace(Trace),
    /// Value belonging to subring coefficient packing.
    SubringCoefficientPacking(Packing),
}

/// One sampled fold challenge with its method-specific algebraic views.
pub type GroupFoldChallenges = OpeningFamily<Challenges, CoefficientPackingChallenges>;

impl OpeningFamily<Challenges, CoefficientPackingChallenges> {
    /// Bind a draw to the scheduled matrix, embedding a packing draw once.
    pub fn from_sample(
        family: akita_challenges::FoldChallengeFamily,
        matrix: &akita_params::InnerCommitMatrixParams,
        degree: usize,
        sample: Challenges,
    ) -> Result<Self, AkitaError> {
        match family.domain() {
            FoldChallengeDrawDomain::EvaluationTrace => Ok(Self::EvaluationTrace(sample)),
            FoldChallengeDrawDomain::SubringCoefficientPacking {
                challenge_subring_dimension,
            } => {
                let geometry = SubringCoefficientPackingGeometry::try_new(
                    degree,
                    matrix.ring_dimension(),
                    challenge_subring_dimension,
                )?;
                Ok(Self::SubringCoefficientPacking(
                    CoefficientPackingChallenges::new(
                        matrix.security_route().into(),
                        geometry,
                        sample,
                    )?,
                ))
            }
        }
    }

    /// The original transcript draw, before any subring embedding.
    pub const fn canonical(&self) -> &Challenges {
        match self {
            Self::EvaluationTrace(challenges) => challenges,
            Self::SubringCoefficientPacking(challenges) => challenges.canonical(),
        }
    }

    /// Challenges acting in the committed group's ambient A ring.
    #[must_use]
    pub const fn ambient_a(&self) -> &Challenges {
        match self {
            Self::EvaluationTrace(challenges) => challenges,
            Self::SubringCoefficientPacking(challenges) => challenges.ambient_a(),
        }
    }
}

/// Draw one authenticated group's fold challenges under its scheduled opening
/// method and certified A-security route.
///
/// Returns `None` when the group's operator-norm pool runs out; see
/// [`FoldDraw::draw_fold_challenges`].
pub fn draw_group_fold_challenges<F, E, D>(
    draw: &mut D,
    params: &akita_params::GroupOpenPhaseParams,
    num_claims: usize,
) -> Result<Option<GroupFoldChallenges>, AkitaError>
where
    F: Field,
    E: ExtField<F>,
    D: FoldDraw,
{
    let family = params.fold_challenge_family()?;
    draw.draw_fold_challenges(&family, params.num_live_blocks(), num_claims)?
        .map(|sample| {
            GroupFoldChallenges::from_sample(
                family,
                params.inner_commit_matrix_params(),
                E::DEGREE,
                sample,
            )
        })
        .transpose()
}
