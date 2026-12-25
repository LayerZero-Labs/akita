//! Public proof shape and header-stripped proof-byte formula for one fold
//! level, shared by the prover, the verifier, the transcript grinding plan,
//! the offline planner DP, the schedule selector, and profiling tooling.
//!
//! [`FoldProofShape::derive`] is the single source of truth for the per-level
//! proof grammar: which messages a non-terminal level carries and the shape of
//! its Stage 1 and Stage 2 sumchecks. [`FoldProofShape::encoded_len`] prices it.
//! The compact-entry walker that sums a whole proof (`schedule_from_entry`)
//! lives in `akita-planner`, next to the schedule-table representation it
//! consumes. Nonce messages are priced independently by the canonical grinding
//! plan and are not attributed to this fixed-width level shape.

use crate::layout::digit_range::DigitRangeRouteShape;
use crate::layout::field_bytes;
use crate::{CommittedGroupParams, DigitRangePlan, RelationAddressGeometry};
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

/// A commitment image sent as base-field atoms of its modulus profile's field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PayloadShape {
    field_bits: u32,
    coeffs: usize,
}

/// Public proof shape of one non-terminal fold level: the messages it carries
/// and the shape of each Stage 1 and Stage 2 sumcheck.
///
/// [`Self::derive`] is the only place that reads a level's parameters to learn
/// this shape. The transcript grinding plan walks it, the prover and the
/// verifier run Stage 1 from it, the verifier checks its payload lengths and
/// Stage 2 against it, and [`Self::encoded_len`] prices it. The shape does not
/// depend on the field: element widths enter only the byte count.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FoldProofShape {
    opening_payload: PayloadShape,
    /// Extension seam: projected L2 norm check (#538). The norm check this
    /// level runs in Stage 1, chosen only in [`Self::derive`]. Every level
    /// runs the digit-range proof; on the selective-L2 route
    /// ([`crate::InnerCommitSecurityRoute::L2`]) the exact response-norm
    /// sumcheck is fused into its leaf.
    stage1: DigitRangeRouteShape,
    stage2_sumcheck: SumcheckShape,
    next_outer_payload: Option<PayloadShape>,
    next_witness_evaluations: usize,
}

impl FoldProofShape {
    /// Derive the proof shape of one non-terminal fold level.
    ///
    /// `relation_geometry` fixes the round count of Stage 1 and Stage 2.
    /// `next_outer_payload` holds the successor's parameters for an
    /// intermediate outer-payload binding, which sends the successor's
    /// compressed outer payload. It is `None` for an edge into the suffix
    /// terminal, which reuses the terminal proof's inner `t` state and sends no
    /// duplicate payload.
    ///
    /// # Errors
    ///
    /// Returns an error when the opening digit basis has no digit-range
    /// topology, the selected L2 norm geometry is invalid, or a commitment
    /// payload geometry is invalid or overflows.
    pub fn derive(
        lp: &CommittedGroupParams,
        relation_geometry: RelationAddressGeometry,
        next_outer_payload: Option<&CommittedGroupParams>,
    ) -> Result<Self, AkitaError> {
        let rounds = relation_geometry.relation_point_variable_count();
        let basis = 1usize
            .checked_shl(lp.open().digits.log_basis)
            .ok_or_else(|| AkitaError::InvalidSetup("digit-range basis exceeds usize".into()))?;
        let stage1 =
            DigitRangePlan::new(basis)?.route_shape(rounds, lp.inner().matrix.security_route())?;
        let next_outer_payload = next_outer_payload
            .map(|next_lp| {
                Ok::<_, AkitaError>(PayloadShape {
                    field_bits: next_lp.outer().matrix.sis_modulus_profile().field_bits(),
                    coeffs: next_lp.outer_payload_geometry()?.transmitted_coefficients(),
                })
            })
            .transpose()?;
        Ok(Self {
            opening_payload: PayloadShape {
                field_bits: lp.open().matrix.sis_modulus_profile().field_bits(),
                coeffs: lp.opening_payload_geometry()?.transmitted_coefficients(),
            },
            stage1,
            stage2_sumcheck: SumcheckShape::new(rounds, 3)?,
            next_outer_payload,
            next_witness_evaluations: 1,
        })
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

    /// Fixed base-field atom count in the opening payload.
    #[must_use]
    pub const fn opening_payload_coeffs(&self) -> usize {
        self.opening_payload.coeffs
    }

    /// Topology of the Stage 1 digit-range proof.
    #[must_use]
    pub const fn digit_range_plan(&self) -> DigitRangePlan {
        self.stage1.plan()
    }

    pub(crate) const fn stage1(&self) -> DigitRangeRouteShape {
        self.stage1
    }

    /// Fixed Stage-2 sumcheck shape.
    #[must_use]
    pub const fn stage2_sumcheck(&self) -> SumcheckShape {
        self.stage2_sumcheck
    }

    /// Fixed base-field atom count in an ordinary recursive successor payload.
    #[must_use]
    pub fn next_outer_payload_coeffs(&self) -> usize {
        self.next_outer_payload.map_or(0, |payload| payload.coeffs)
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
        let opening_payload_bytes =
            akita_error::checked::product([self.opening_payload.coeffs, base_field_bytes])
                .ok_or_else(|| AkitaError::InvalidSetup("opening payload size overflow".into()))?;
        let stage1_bytes = stage1_proof_bytes(self.stage1, challenge_field_bytes)?;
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
            stage1_bytes,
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
