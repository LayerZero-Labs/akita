//! Public proof shape and header-stripped proof-byte formula for one fold
//! level, shared by the prover, the verifier, the transcript grinding plan,
//! the offline planner DP, the schedule selector, and profiling tooling.
//!
//! [`FoldProofShape::derive`] derives the fixed-width proof grammar of an
//! ordinary (non-binary) non-terminal fold level for the verifier, the
//! grinding plan and the byte formula: its commitment payload lengths, the
//! shape of its norm check (Stage 1 or the projected L2 norm check) and of
//! its Stage 2 sumcheck. [`FoldProofShape::encoded_len`] prices it. Outside
//! the shape:
//!
//! - a binary root's level 0, which builds its own Stage 1 (from
//!   `BINARY_ROOT_LOG_DIGIT_BOUND` in `akita-types`) and Stage 2;
//! - the Stage 3 setup-product sumcheck, priced by
//!   [`stage3_setup_product_bytes`];
//! - the extension-opening reduction;
//! - nonce messages, priced by the canonical grinding plan.
//!
//! The compact-entry walker that sums a whole proof (`schedule_from_entry`)
//! lives in `akita-planner`, next to the schedule-table representation it
//! consumes.

use crate::layout::digit_range::DigitRangeRouteShape;
use crate::layout::field_bytes;
use crate::layout::projected_l2::{self, ProjectedL2Shape};
use crate::{
    CommitmentPayloadGeometry, CommitmentPayloadMode, CommittedGroupParams, DigitRangePlan,
    FoldPredecessor, FoldSuccessor, InnerCommitSecurityRoute, OpeningClaimsLayout,
    RelationAddressGeometry,
};
use akita_error::AkitaError;
use akita_sumcheck::SumcheckShape;

fn compressed_unipoly_bytes(degree: usize, elem_bytes: usize) -> usize {
    degree * elem_bytes
}

fn sumcheck_bytes(rounds: usize, degree: usize, elem_bytes: usize) -> usize {
    rounds * compressed_unipoly_bytes(degree, elem_bytes)
}

fn stage1_proof_bytes(shape: DigitRangeRouteShape, elem_bytes: usize) -> Result<usize, AkitaError> {
    let stages_bytes = shape
        .stages()
        .map(|stage| {
            sumcheck_bytes(stage.sumcheck_proof.0, stage.sumcheck_proof.1, elem_bytes)
                + stage.child_claims * elem_bytes
        })
        .sum::<usize>();
    let norm_bytes = shape.norm.map_or(0, |norm| {
        16 + (norm.subclaims + norm.virtual_evaluations) * elem_bytes
            + norm.rounds * norm.degree * elem_bytes
    });
    // The ordinary final range evaluation remains outside the optional norm
    // payload. The fused standard leaf shape accounts for the one additional
    // stored coefficient in every selected L2 leaf round.
    Ok(stages_bytes + elem_bytes + norm_bytes)
}

/// The norm check one level runs, chosen only in [`FoldProofShape::derive`].
///
/// Variants are append-only.
#[derive(Clone, Debug, PartialEq, Eq)]
#[expect(
    clippy::large_enum_variant,
    reason = "one norm check per fold level's shape, never held in bulk"
)]
pub(crate) enum NormCheck {
    /// The Stage 1 digit-range proof; on the selective-L2 route
    /// ([`crate::InnerCommitSecurityRoute::L2`]) the exact response-norm
    /// sumcheck is fused into its leaf.
    DigitRange(DigitRangeRouteShape),
    /// The projected L2 norm check (#538), on a level whose parameters carry
    /// its stored form.
    ProjectedL2(ProjectedL2Shape),
}

/// A commitment image sent as base-field atoms of its modulus profile's field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PayloadShape {
    field_bits: u32,
    geometry: CommitmentPayloadGeometry,
}

/// Public proof shape of one ordinary (non-binary) non-terminal fold level:
/// the commitment payloads it carries and the shape of each Stage 1 and
/// Stage 2 sumcheck.
///
/// The verifier, the transcript grinding plan and [`Self::encoded_len`] learn
/// this shape only from [`Self::derive`] or its second half
/// [`CheckedFoldLevel::proof_shape`]: the grinding plan walks it, the
/// verifier receives both payloads at the lengths it fixes and replays Stage 1
/// and Stage 2 from it, and [`Self::encoded_len`] prices it. The prover runs
/// Stage 1 from it, but still sends the opening payload at
/// `rhs_layout().opening_payload_geometry()`, checks its incoming payload at
/// `outer_payload_geometry()` and runs Stage 2 without it; those are the same
/// parameter functions `derive` calls. A binary root's level 0, Stage 3 and the extension-opening
/// reduction are outside it. The shape does not depend on the field: element
/// widths enter only the byte count and [`Self::validate_base_field_bits`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FoldProofShape {
    opening_payload: PayloadShape,
    norm_check: NormCheck,
    stage2_sumcheck: SumcheckShape,
    next_outer_payload: Option<PayloadShape>,
    next_witness_evaluations: usize,
}

/// The part of one ordinary non-terminal fold level's proof shape that does
/// not read its successor: its opening payload and its norm check before the
/// Stage-2 round count `ν`, after every check [`FoldProofShape::derive`] runs
/// there. [`Self::proof_shape`] completes it at one successor, so a planner
/// pricing a level against many successors checks it once.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckedFoldLevel {
    opening_payload: PayloadShape,
    norm_check: CheckedNormCheck,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum CheckedNormCheck {
    DigitRange {
        plan: DigitRangePlan,
        route: InnerCommitSecurityRoute,
    },
    ProjectedL2(Box<projected_l2::CheckedLevel>),
}

impl CheckedFoldLevel {
    /// Check `lp` as a non-terminal fold level whose opening batch is
    /// `opening_batch`, folding the witness of `predecessor`: the checks
    /// [`FoldProofShape::derive`] runs before it reads the successor. A
    /// projected-L2 level runs every level check but those of the projection
    /// domain and of each part's plan, which read `ν`; only it reads
    /// `predecessor`, and it refuses [`FoldPredecessor::Unplanned`].
    ///
    /// # Errors
    ///
    /// Returns an error when the opening digit basis has no digit-range
    /// topology, the opening payload geometry is invalid or overflows, or a
    /// projected-L2 level fails an admissibility check, has no planned
    /// predecessor or is checked without the `projected-l2` feature.
    pub fn new(
        lp: &CommittedGroupParams,
        opening_batch: &OpeningClaimsLayout,
        extension_degree: usize,
        predecessor: FoldPredecessor,
    ) -> Result<Self, AkitaError> {
        let norm_check = match &lp.projected_l2 {
            None => {
                let basis = 1usize
                    .checked_shl(lp.open().digits.log_basis)
                    .ok_or_else(|| {
                        AkitaError::InvalidSetup("digit-range basis exceeds usize".into())
                    })?;
                CheckedNormCheck::DigitRange {
                    plan: DigitRangePlan::new(basis)?,
                    route: lp.inner().matrix.security_route(),
                }
            }
            Some(stored) => CheckedNormCheck::ProjectedL2(Box::new(projected_l2::check_level(
                lp,
                stored,
                opening_batch,
                extension_degree,
                predecessor.witness_coeff_abs()?,
            )?)),
        };
        Ok(Self {
            opening_payload: PayloadShape {
                field_bits: lp.open().matrix.sis_modulus_profile().field_bits(),
                geometry: lp.opening_payload_geometry()?,
            },
            norm_check,
        })
    }

    /// `E_w`, a bound on the squared norm of the witness this projected-L2
    /// level emits, for every honest accepted attempt: the caps of its square
    /// sets, which the verifier enforces and which partition `I_Z`, `I_E` and
    /// `I_T`, plus `X²` for each other live cell at the level's witness bound
    /// `X` ([`CommittedGroupParams::witness_coeff_abs`]). The fold reading
    /// that witness derives its source energy `E_s` from it (`E_w` doubled
    /// under the tensor subfield projection). `None` on a digit-range level.
    #[must_use]
    pub fn projected_witness_energy(&self) -> Option<u128> {
        match &self.norm_check {
            CheckedNormCheck::DigitRange { .. } => None,
            CheckedNormCheck::ProjectedL2(level) => Some(level.witness_energy()),
        }
    }

    /// `E_h`, a bound on the squared norm of the witness this projected-L2
    /// level emits on an accepted attempt of its honest prover, for
    /// completeness only: the caps of its square sets; for each
    /// relation-quotient digit, the square of the balanced digit bound of
    /// [`CommittedGroupParams::witness_log_basis`], which holds the balanced
    /// digits of the opening radix the prover writes there; one for each
    /// compression digit, in `{−1, 0}`; nothing for alignment, which the
    /// prover writes as zero; and `X²` for each other live cell, `X` the
    /// witness bound ([`CommittedGroupParams::witness_coeff_abs`]). The
    /// verifier enforces none of the bounds outside the square sets except
    /// the compression digits' `{−1, 0}`, so `E_h` binds no cheating prover.
    /// It bounds the energy of the source a fold reading this witness commits
    /// ([`CommittedGroupParams::honest_source_energy`] of
    /// [`crate::HonestSource::ProjectedL2`]); the terminal's acceptance cap
    /// reads [`Self::projected_witness_energy`]. `None` on a digit-range
    /// level.
    #[must_use]
    pub fn projected_honest_witness_energy(&self) -> Option<u128> {
        match &self.norm_check {
            CheckedNormCheck::DigitRange { .. } => None,
            CheckedNormCheck::ProjectedL2(level) => Some(level.honest_witness_energy()),
        }
    }

    /// Whether the projection plans this projected-L2 level at the Stage-2
    /// round count `relation_geometry` fixes: `false` exactly when the
    /// projection has no plan at that round count, a domain outside its range
    /// or a part with no lift budget or only a fallback topology there.
    ///
    /// # Errors
    ///
    /// [`AkitaError::InvalidSetup`] when the witness exceeds the domain, and
    /// [`AkitaError::Internal`] on a digit-range level.
    pub fn projected_l2_plans_at(
        &self,
        relation_geometry: RelationAddressGeometry,
    ) -> Result<bool, AkitaError> {
        match &self.norm_check {
            CheckedNormCheck::DigitRange { .. } => Err(AkitaError::Internal(
                "a digit-range level has no projection plan".into(),
            )),
            CheckedNormCheck::ProjectedL2(level) => {
                level.has_plan(relation_geometry.relation_point_variable_count())
            }
        }
    }

    /// Whether the level may precede `successor`. A successor that consumes
    /// a setup prefix gives this level a Stage 3 setup claim, which speaks of
    /// the whole setup term, while a level that shifts `ẑ`, `ê` or `t̂`
    /// evaluates its segments' shares of the relation weight from its own
    /// setup scan (`specs/projected-l2-norm-check.md`, shift rules), so such
    /// a level precedes no successor with a setup prefix.
    /// [`Self::proof_shape`] refuses any other successor.
    #[must_use]
    pub fn precedes(&self, successor: FoldSuccessor<'_>) -> bool {
        let shifts_a_segment = match &self.norm_check {
            CheckedNormCheck::DigitRange { .. } => false,
            CheckedNormCheck::ProjectedL2(level) => level.shifts_a_segment(),
        };
        match successor {
            FoldSuccessor::Recursive(next_lp) => {
                !shifts_a_segment || next_lp.setup_prefix().is_none()
            }
            FoldSuccessor::Terminal(_) => true,
        }
    }

    /// The level's proof shape before the successor `relation_geometry` and
    /// `next_outer_payload` describe, as [`FoldProofShape::derive`] gives it.
    ///
    /// # Errors
    ///
    /// Returns an error when the selected L2 norm geometry is invalid, the
    /// successor payload geometry is invalid or overflows, or a projected-L2
    /// level has no plan at the round count (`AkitaError::UnsupportedSchedule`)
    /// or a witness longer than its domain, and
    /// [`AkitaError::UnsupportedSchedule`] when a level that shifts a segment
    /// precedes a successor that consumes a setup prefix, and
    /// [`AkitaError::InvalidSetup`] when a digit-range level precedes a
    /// successor that shifts its inner-image digits.
    pub fn proof_shape(
        &self,
        relation_geometry: RelationAddressGeometry,
        next_outer_payload: Option<&CommittedGroupParams>,
    ) -> Result<FoldProofShape, AkitaError> {
        let rounds = relation_geometry.relation_point_variable_count();
        // The successor's `T_T` rides in this level's shift message, which
        // only a projected-L2 level sends.
        let successor_inner_image_shift = next_outer_payload
            .and_then(|next_lp| next_lp.projected_l2.as_ref())
            .is_some_and(|next| next.shifts.inner_image);
        let norm_check = match &self.norm_check {
            CheckedNormCheck::DigitRange { .. } if successor_inner_image_shift => {
                return Err(AkitaError::InvalidSetup(
                    "a level shifts its inner-image digits after a digit-range level".into(),
                ))
            }
            CheckedNormCheck::DigitRange { plan, route } => {
                NormCheck::DigitRange(plan.route_shape(rounds, *route)?)
            }
            CheckedNormCheck::ProjectedL2(level) => {
                NormCheck::ProjectedL2(level.resolve(rounds, successor_inner_image_shift)?)
            }
        };
        if let Some(next_lp) = next_outer_payload {
            if !self.precedes(FoldSuccessor::Recursive(next_lp)) {
                return Err(AkitaError::UnsupportedSchedule(
                    "a shifted projected L2 segment before a recursive setup contribution".into(),
                ));
            }
        }
        let next_outer_payload = next_outer_payload
            .map(|next_lp| {
                Ok::<_, AkitaError>(PayloadShape {
                    field_bits: next_lp.outer().matrix.sis_modulus_profile().field_bits(),
                    geometry: next_lp.outer_payload_geometry()?,
                })
            })
            .transpose()?;
        Ok(FoldProofShape {
            opening_payload: self.opening_payload,
            norm_check,
            stage2_sumcheck: SumcheckShape::new(rounds, 3)?,
            next_outer_payload,
            next_witness_evaluations: 1,
        })
    }
}

impl FoldProofShape {
    /// Derive the proof shape of one non-terminal fold level.
    ///
    /// `relation_geometry` fixes the round count of Stage 1 and Stage 2. A
    /// level whose parameters carry a projected-L2 stored form runs that norm
    /// check, after its admissibility checks; `opening_batch` and
    /// `extension_degree` locate its witness segments, and `predecessor`, the
    /// fold whose witness this level folds, bounds its cells. Only a
    /// projected-L2 level reads `predecessor`, and it refuses
    /// [`FoldPredecessor::Unplanned`].
    /// `next_outer_payload` holds the successor's parameters for an
    /// intermediate outer-payload binding, which sends the successor's
    /// compressed outer payload. It is `None` for an edge into the suffix
    /// terminal, which reuses the terminal proof's inner `t` state and sends no
    /// duplicate payload.
    ///
    /// The shape is not checked against a field. Every run-time caller must
    /// call [`Self::validate_base_field_bits`] with its base field width after
    /// `derive`; [`Self::encoded_len`] calls it itself.
    ///
    /// `derive` is [`CheckedFoldLevel::new`] followed by
    /// [`CheckedFoldLevel::proof_shape`].
    ///
    /// # Errors
    ///
    /// Returns an error when the opening digit basis has no digit-range
    /// topology, the selected L2 norm geometry is invalid, a commitment
    /// payload geometry is invalid or overflows, or a projected-L2 level fails
    /// an admissibility check, has no planned predecessor or is derived
    /// without the `projected-l2` feature, and
    /// [`AkitaError::UnsupportedSchedule`] when a level that shifts a
    /// segment precedes a successor that consumes a setup prefix, and
    /// [`AkitaError::InvalidSetup`] when a digit-range level precedes a
    /// successor that shifts its inner-image digits.
    pub fn derive(
        lp: &CommittedGroupParams,
        opening_batch: &OpeningClaimsLayout,
        extension_degree: usize,
        relation_geometry: RelationAddressGeometry,
        predecessor: FoldPredecessor,
        next_outer_payload: Option<&CommittedGroupParams>,
    ) -> Result<Self, AkitaError> {
        CheckedFoldLevel::new(lp, opening_batch, extension_degree, predecessor)?
            .proof_shape(relation_geometry, next_outer_payload)
    }

    /// Check that this level's commitment payloads are encoded over a base
    /// field of `base_field_bits` bits.
    ///
    /// # Errors
    ///
    /// Returns an error when the modulus profile of the opening payload or of
    /// the successor payload has another field width.
    pub fn validate_base_field_bits(&self, base_field_bits: u32) -> Result<(), AkitaError> {
        if base_field_bits != self.opening_payload.field_bits {
            return Err(AkitaError::InvalidSetup(
                "opening payload profile disagrees with the base field width".into(),
            ));
        }
        if self
            .next_outer_payload
            .is_some_and(|payload| payload.field_bits != base_field_bits)
        {
            return Err(AkitaError::InvalidSetup(
                "successor payload profile disagrees with the base field width".into(),
            ));
        }
        Ok(())
    }

    /// Wire geometry of the opening payload.
    #[must_use]
    pub const fn opening_payload_geometry(&self) -> CommitmentPayloadGeometry {
        self.opening_payload.geometry
    }

    /// Topology of the Stage 1 digit-range proof.
    ///
    /// A prover built without the projected L2 norm check calls this after a
    /// level's fold response and before its successor witness, so it refuses
    /// a projected-L2 level there. The verifier and a prover with the check
    /// branch on [`Self::projected_l2`] and read this plan only on a
    /// digit-range level.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::UnsupportedSchedule`] on a projected-L2 level.
    pub fn digit_range_plan(&self) -> Result<DigitRangePlan, AkitaError> {
        match &self.norm_check {
            NormCheck::DigitRange(shape) => Ok(shape.plan()),
            NormCheck::ProjectedL2(_) => Err(AkitaError::UnsupportedSchedule(
                "the prover has no projected L2 norm-check engine".into(),
            )),
        }
    }

    /// The level's projected-L2 shape, or `None` on a digit-range level.
    #[must_use]
    pub const fn projected_l2(&self) -> Option<&ProjectedL2Shape> {
        match &self.norm_check {
            NormCheck::DigitRange(_) => None,
            NormCheck::ProjectedL2(shape) => Some(shape),
        }
    }

    pub(crate) const fn norm_check(&self) -> &NormCheck {
        &self.norm_check
    }

    /// Whether the level draws a point at its `Tau0Point` site: a digit-range
    /// level draws its Stage 1 equality point there, and a projected-L2 level,
    /// which has no Stage 1, draws its compression point `τ_C` there when its
    /// payload is compressed and nothing otherwise.
    #[must_use]
    pub const fn draws_tau0_point(&self, payload_mode: CommitmentPayloadMode) -> bool {
        match self.norm_check {
            NormCheck::DigitRange(_) => true,
            NormCheck::ProjectedL2(_) => payload_mode.is_compressed(),
        }
    }

    /// Fixed Stage-2 sumcheck shape.
    #[must_use]
    pub const fn stage2_sumcheck(&self) -> SumcheckShape {
        self.stage2_sumcheck
    }

    /// Fixed base-field atom count in an ordinary recursive successor payload.
    #[must_use]
    pub fn next_outer_payload_coeffs(&self) -> usize {
        self.next_outer_payload
            .map_or(0, |payload| payload.geometry.transmitted_coefficients())
    }

    /// Maximum fixed-width bytes emitted by this level.
    ///
    /// Compressed D and B images serialize as fixed-size payloads of
    /// `base_field_bits`-bit atoms. Sumcheck objects and scalar evaluations
    /// serialize over the `challenge_field_bits`-bit challenge field, which may
    /// be a non-trivial extension of the base field for small-prime
    /// configurations.
    ///
    /// This prices the **direct-mode** folded payload only
    /// (`SetupContributionMode::Direct`): the range-image and opening payloads,
    /// the stage-1 range-check tree, the fused stage-2 sumcheck, and the
    /// next-level witness binding plus its evaluation. It deliberately
    /// **excludes** the optional recursive stage-3 setup-product sumcheck
    /// (`SetupContributionMode::Recursive`), whose per-level overhead is priced
    /// separately by [`stage3_setup_product_bytes`]. The planner adds that
    /// exact payload when the selected successor consumes an incoming setup
    /// prefix. Variable-width nonce and terminal-response messages are owned by
    /// their separate layouts.
    ///
    /// # Errors
    ///
    /// Returns an error when [`Self::validate_base_field_bits`] fails or a byte
    /// count overflows.
    pub fn encoded_len(
        &self,
        base_field_bits: u32,
        challenge_field_bits: u32,
    ) -> Result<usize, AkitaError> {
        self.validate_base_field_bits(base_field_bits)?;
        let base_field_bytes = field_bytes(base_field_bits);
        let challenge_field_bytes = field_bytes(challenge_field_bits);
        let opening_payload_bytes = akita_error::checked::product([
            self.opening_payload.geometry.transmitted_coefficients(),
            base_field_bytes,
        ])
        .ok_or_else(|| AkitaError::InvalidSetup("opening payload size overflow".into()))?;
        let norm_check_bytes = match &self.norm_check {
            NormCheck::DigitRange(shape) => stage1_proof_bytes(*shape, challenge_field_bytes)?,
            // `T_E`, the shift message and the absorbed message; no Stage 1
            // and no range image.
            NormCheck::ProjectedL2(shape) => shape
                .opening_shift_bytes(base_field_bytes)
                .checked_add(shape.shift_message_bytes(base_field_bytes))
                .and_then(|bytes| bytes.checked_add(shape.message_bytes()))
                .ok_or_else(|| AkitaError::InvalidSetup("projected L2 message overflow".into()))?,
        };
        let stage2_bytes = sumcheck_bytes(
            self.stage2_sumcheck.num_rounds(),
            self.stage2_sumcheck.degree_bound(),
            challenge_field_bytes,
        );
        let next_witness_bytes =
            akita_error::checked::product([self.next_outer_payload_coeffs(), base_field_bytes])
                .ok_or_else(|| {
                    AkitaError::InvalidSetup("next witness payload size overflow".into())
                })?;
        let next_witness_evaluation_bytes =
            akita_error::checked::product([self.next_witness_evaluations, challenge_field_bytes])
                .ok_or_else(|| {
                AkitaError::InvalidSetup("next witness evaluation size overflow".into())
            })?;
        akita_error::checked::sum([
            opening_payload_bytes,
            norm_check_bytes,
            stage2_bytes,
            next_witness_bytes,
            next_witness_evaluation_bytes,
        ])
        .ok_or_else(|| AkitaError::InvalidSetup("native level byte size overflow".into()))
    }
}

/// Header-stripped byte size of the recursive-mode stage-3 setup-product
/// sumcheck payload (`SetupSumcheckProof`) for one non-terminal fold level.
///
/// This is the proof-size overhead that `SetupContributionMode::Recursive`
/// adds on top of the direct-mode payload priced by
/// [`FoldProofShape::encoded_len`]. It is added to the direct fold payload
/// before the planner compares direct and offloaded successor edges.
///
/// The payload is the setup claim and carried setup-prefix opening, followed by
/// a degree-[`crate::SETUP_SUMCHECK_DEGREE`] product sumcheck over the setup
/// domain (`log2(D) + log2(next_pow2(setup_ring_len))` rounds).
///
/// `ring_dimension` and the next-power-of-two of `setup_ring_len` must be
/// powers of two; this offline helper is not on the verifier path.
pub fn stage3_setup_product_bytes(
    challenge_field_bits: u32,
    ring_dimension: usize,
    setup_ring_len: usize,
) -> usize {
    let challenge_elem_bytes = field_bytes(challenge_field_bits);
    let ring_bits = ring_dimension.trailing_zeros() as usize;
    let lambda_bits = setup_ring_len.next_power_of_two().trailing_zeros() as usize;
    let rounds = ring_bits + lambda_bits;
    // Claimed setup contribution + carried setup-prefix opening + degree-2
    // setup-product sumcheck rounds.
    2 * challenge_elem_bytes
        + sumcheck_bytes(rounds, crate::SETUP_SUMCHECK_DEGREE, challenge_elem_bytes)
}
