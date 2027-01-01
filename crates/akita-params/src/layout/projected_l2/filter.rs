//! The fold-challenge filter a projected-L2 level, or a terminal reading its
//! witness, stores, and the rule every level's fold challenges are drawn
//! under.

use crate::{CommittedGroupParams, GroupOpenPhaseParams, OpeningMethod};
#[cfg(feature = "projected-l2")]
use akita_challenges::FoldChallengeSymmetry;
use akita_challenges::{
    FoldChallengeDistribution, FoldChallengeDrawDomain, FoldChallengeFamily, OperatorNormRejection,
};
use akita_error::AkitaError;

/// The fold-challenge family a projected-L2 level draws at its draw dimension
/// (`d_A`, or the packing subring's `s`), and a terminal reading its witness
/// draws at `d_A`.
///
/// A filtered draw costs prover and verifier more, so a schedule chooses it per
/// level, only where it lowers the proof size. Both branches of
/// [`crate::GroupOpenPhaseParams::fold_challenge_family`] read the choice on a
/// projected-L2 level; any other level keeps the selective-L2 rule. A
/// terminal stores its choice on its response group
/// ([`crate::TailSegmentLayout::challenge_filter`]), which
/// [`crate::TerminalFoldParams::fold_challenge_rule`] reads when it reads a
/// projected-L2 witness. The choice also fixes the shell, which the stored
/// challenge config must match ([`Self::check_config`],
/// [`Self::check_draw`]).
///
/// Variants are append-only.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
pub enum ChallengeFilter {
    /// Every challenge of the production family of the draw dimension.
    #[default]
    Unfiltered,
    /// The challenges that the certificate row of the stored family at the
    /// draw dimension accepts. At 128 that family is the production one; an
    /// evaluation-trace draw at 64 swaps to the certified (31, 11) shell. No
    /// other dimension has a certificate row.
    Certified,
}

impl ChallengeFilter {
    pub(crate) fn is_unfiltered(&self) -> bool {
        *self == Self::Unfiltered
    }

    /// The choice's byte in a schedule descriptor.
    pub(crate) const fn descriptor_byte(self) -> u8 {
        match self {
            Self::Unfiltered => 0,
            Self::Certified => 1,
        }
    }

    /// The operator-norm rejection a draw of `config` at `ring_d` applies
    /// under this choice.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] for a certified choice without a
    /// certificate row for `config` at `ring_d`, and
    /// [`AkitaError::UnsupportedSchedule`] for one without the `projected-l2`
    /// feature.
    #[cfg_attr(
        not(feature = "projected-l2"),
        expect(unused_variables, reason = "only the certificate lookup reads them")
    )]
    pub(crate) fn rejection(
        self,
        config: &FoldChallengeDistribution,
        ring_d: usize,
    ) -> Result<Option<OperatorNormRejection>, AkitaError> {
        match self {
            Self::Unfiltered => Ok(None),
            #[cfg(feature = "projected-l2")]
            Self::Certified => certified_rejection(config, ring_d)
                .map(Some)
                .ok_or_else(|| {
                    AkitaError::InvalidSetup(format!(
                        "certified challenge filter without a certificate row for {config:?} at \
                         ring dimension {ring_d}"
                    ))
                }),
            #[cfg(not(feature = "projected-l2"))]
            Self::Certified => Err(AkitaError::UnsupportedSchedule(
                "certified challenge filter requires the projected-l2 feature".into(),
            )),
        }
    }

    /// The evaluation-trace family a projected-L2 level, or a terminal reading
    /// its witness, draws of `config` at `ring_d` under this choice: filtered
    /// by its certificate row ([`Self::rejection`]) and then symmetrized by
    /// signed automorphisms (`FoldChallengeSymmetry::SignedAutomorphism`) for
    /// the norm check's response mean, or unfiltered.
    ///
    /// # Errors
    ///
    /// As for [`Self::rejection`], and [`FoldChallengeFamily::new`]'s.
    pub(crate) fn evaluation_trace_family(
        self,
        config: FoldChallengeDistribution,
        ring_d: usize,
    ) -> Result<FoldChallengeFamily, AkitaError> {
        let rejection = self.rejection(&config, ring_d)?;
        let family = FoldChallengeFamily::new(
            FoldChallengeDrawDomain::EvaluationTrace,
            ring_d,
            config,
            rejection,
        )?;
        #[cfg(feature = "projected-l2")]
        if rejection.is_some() {
            return family.with_symmetry(FoldChallengeSymmetry::SignedAutomorphism);
        }
        Ok(family)
    }

    /// Check that `group`'s stored challenge config is the shell this choice
    /// draws at the group's draw dimension (`d_A`, or the packing subring's
    /// `s`): the production family when unfiltered, a family with a
    /// certificate row there when certified.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] for any other config.
    pub fn check_config(self, group: &GroupOpenPhaseParams) -> Result<(), AkitaError> {
        self.check_draw(&group.fold_challenge_config(), draw_dimension(group))
    }

    /// Whether [`Self::check_config`] admits `group`, without building its
    /// refusal.
    #[must_use]
    pub fn admits_config(self, group: &GroupOpenPhaseParams) -> bool {
        self.draws(&group.fold_challenge_config(), draw_dimension(group))
    }

    /// Check that `config` is the shell this choice draws at
    /// `draw_dimension`, as [`Self::check_config`] does for a group.
    ///
    /// # Errors
    ///
    /// As for [`Self::check_config`].
    pub fn check_draw(
        self,
        config: &FoldChallengeDistribution,
        draw_dimension: usize,
    ) -> Result<(), AkitaError> {
        if self.draws(config, draw_dimension) {
            return Ok(());
        }
        if self == Self::Unfiltered {
            return Err(AkitaError::InvalidSetup(format!(
                "an unfiltered draw of {config:?}, not the production family at ring \
                 dimension {draw_dimension}"
            )));
        }
        self.rejection(config, draw_dimension).map(|_| ())
    }

    /// Whether this choice draws `config` at `draw_dimension`, the condition
    /// [`Self::check_draw`] checks, without building its refusal.
    #[must_use]
    pub fn draws(self, config: &FoldChallengeDistribution, draw_dimension: usize) -> bool {
        match self {
            Self::Unfiltered => config.is_production_for_ring_dim(draw_dimension),
            Self::Certified => certified_rejection(config, draw_dimension).is_some(),
        }
    }
}

/// The certificate row a certified draw of `config` at `ring_d` filters by;
/// `None` without one, and in a build without the `projected-l2` feature.
#[cfg_attr(
    not(feature = "projected-l2"),
    expect(unused_variables, reason = "only the certificate lookup reads them")
)]
fn certified_rejection(
    config: &FoldChallengeDistribution,
    ring_d: usize,
) -> Option<OperatorNormRejection> {
    #[cfg(feature = "projected-l2")]
    {
        config.projected_l2_operator_norm_rejection(ring_d)
    }
    #[cfg(not(feature = "projected-l2"))]
    {
        None
    }
}

/// The dimension `group`'s fold challenges are drawn at: `d_A`, or the
/// packing subring's `s`.
fn draw_dimension(group: &GroupOpenPhaseParams) -> usize {
    match group.opening_method() {
        OpeningMethod::EvaluationTrace => group.inner_commit_matrix_params().ring_dimension(),
        OpeningMethod::SubringCoefficientPacking {
            challenge_subring_dimension,
        } => challenge_subring_dimension,
    }
}

/// The rule a level's fold challenges are drawn under. Callers pass the rule
/// of the level whose group they draw, [`CommittedGroupParams::fold_challenge_rule`].
///
/// [`CommittedGroupParams::fold_challenge_rule`]: crate::CommittedGroupParams::fold_challenge_rule
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FoldChallengeRule {
    /// A digit-range level. An evaluation-trace group filters exactly when
    /// its A route is L2 and its family has a selective-L2 certificate row; a
    /// packed group on an L2 route draws its subring's certified filter
    /// whenever the table has one.
    SelectiveL2,
    /// A projected-L2 level: its stored filter choice.
    ProjectedL2(ChallengeFilter),
}

/// The witness a terminal fold reads, which
/// [`crate::FoldSchedule::terminal_source`] derives from the schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerminalSource {
    /// The balanced digits of a fold without the projected L2 norm check.
    DigitRange,
    /// The witness of a projected-L2 level, bounded by its square sets.
    ProjectedL2,
}

impl TerminalSource {
    /// The witness a terminal reads after `producer`, its last nonterminal
    /// fold: a projected-L2 witness exactly when `producer` runs the check.
    #[must_use]
    pub const fn reading(producer: &CommittedGroupParams) -> Self {
        match producer.projected_l2 {
            Some(_) => Self::ProjectedL2,
            None => Self::DigitRange,
        }
    }
}
