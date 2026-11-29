//! Public outgoing layout and direct relation assembly for a binary root.

use akita_error::{checked, AkitaError};
use akita_params::binary_setup::BinaryFieldProfile;
use akita_params::{RelationPolynomial, RelationRowGeometry};
use jolt_field::Field;

use super::{
    binary_scalar_geometry, BinaryEvaluationBounds, BinaryEvaluationSegments, BinaryResidualBounds,
    BinaryScalarChallengeSource, BinarySourceDescriptor, BinaryTerminalClaim,
};
use crate::native_root_relation::NativeRootWeights;

#[path = "root_projection_weights.rs"]
pub(super) mod projection_weights;
use crate::root_repacking::{RootCoefficientRepacking, RootRepackingSegment};
pub use projection_weights::{binary_direct_a_weights, BinaryAOperand, PreparedBinaryA};
pub(crate) use projection_weights::{DirectAWeights, ImageWeights};

/// One public layout shared by A, parity, value, range and successor checks.
///
/// Its word segments are response, image, U, parity carry and value carry.
/// Response elements are polynomial-major ring rows; images are
/// A-owner-major ([`BinarySourceDescriptor::a_owners`]), then column, then A
/// row. Selected prime and ordinary segments follow. P64 appends the
/// coefficient quotient segment last, with one degree-648 element per A owner
/// and A row.
/// The descriptor fixes the lane layout of every segment.
/// All later coefficient maps address this plan; enlarging its domain preserves
/// every live address and adds padding cells that no root row reads. Honest
/// construction writes zero there; the range check, the successor's
/// authentication and its norm checks bound whatever the prover commits.
#[derive(Clone, Debug)]
pub struct BinaryRootWitnessPlan {
    descriptor: BinarySourceDescriptor,
    rank: usize,
    pub(super) repacking: RootCoefficientRepacking,
    projection_bounds: BinaryResidualBounds,
    field_profile: BinaryFieldProfile,
    pub(super) word: bool,
    pub(super) prime_planes: usize,
}

impl BinaryRootWitnessPlan {
    /// Compile a selected field and view layout, without admitting a runtime root.
    /// Quotients follow every selected source segment; they are never part of D.
    /// Roots above `2^26` carriers or of several A blocks admit only the
    /// evidenced identity ([`super::admit_large_root_identity`]).
    pub fn for_profile(
        descriptor: &BinarySourceDescriptor,
        rank: usize,
        destination_ring_dimension: usize,
        field_profile: BinaryFieldProfile,
        word: bool,
        prime_planes: usize,
    ) -> Result<Self, AkitaError> {
        if rank == 0 {
            return Err(AkitaError::InvalidSetup(
                "binary root matrix has zero rank".into(),
            ));
        }
        if prime_planes
            > checked::product([
                descriptor.polynomials().len(),
                field_profile.extension_degree(),
            ])
            .ok_or(AkitaError::InvalidProof)?
            || !prime_planes.is_multiple_of(field_profile.extension_degree())
            || (!word && prime_planes == 0)
        {
            return Err(AkitaError::InvalidInput(
                "invalid binary plane selection".into(),
            ));
        }
        super::admit_large_root_identity(descriptor, field_profile, word, prime_planes, false)?;
        let columns = descriptor.index_map().columns();
        let scalar_rows = checked::exact_div(descriptor.index_map().padded_carriers(), columns)
            .ok_or(AkitaError::InvalidProof)?;
        let ring_rows = checked::exact_div(scalar_rows, 4).ok_or(AkitaError::InvalidProof)?;
        let owners = descriptor.polynomials().len();
        // The A identity runs per A owner (polynomial and A block) over the
        // block's ring rows; the claim side stays per polynomial.
        let a_owners = descriptor.a_owners();
        let projection_bounds = BinaryResidualBounds::for_profile(
            descriptor.index_map().a_block_rows(),
            columns,
            rank,
            a_owners,
            field_profile,
            super::binary_projection_max_bytes(ring_rows),
        )?;
        let evaluation =
            BinaryEvaluationBounds::new(scalar_rows, columns, field_profile.modulus())?;
        let ring = RelationRowGeometry::for_polynomial(
            RelationPolynomial::minus_trinomial(648)?,
            1,
            1024,
        )?;
        let scalar = binary_scalar_geometry()?;
        let mut segments = vec![
            RootRepackingSegment {
                geometry: ring,
                elements: checked::product([owners, ring_rows]).ok_or(AkitaError::InvalidProof)?,
                digits: 4,
            },
            RootRepackingSegment {
                geometry: ring,
                elements: checked::product([a_owners, columns, rank])
                    .ok_or(AkitaError::InvalidProof)?,
                digits: 8,
            },
        ];
        if word {
            segments.extend([
                RootRepackingSegment {
                    geometry: scalar,
                    elements: checked::product([owners, columns])
                        .ok_or(AkitaError::InvalidProof)?,
                    digits: 1,
                },
                RootRepackingSegment {
                    geometry: scalar,
                    elements: owners,
                    digits: evaluation.parity_carry_digits,
                },
                RootRepackingSegment {
                    geometry: scalar,
                    elements: owners,
                    digits: evaluation.value_carry_digits,
                },
            ]);
        }
        if prime_planes > 0 {
            segments.push(RootRepackingSegment {
                geometry: scalar,
                elements: checked::product([prime_planes, columns])
                    .ok_or(AkitaError::InvalidProof)?,
                digits: field_profile.prime_plane_digits(),
            });
        }
        if let Some(bounds) = projection_bounds.quotient() {
            segments.push(RootRepackingSegment {
                geometry: ring,
                elements: checked::product([a_owners, rank]).ok_or(AkitaError::InvalidProof)?,
                digits: bounds.digits,
            });
        }
        Ok(Self {
            descriptor: descriptor.clone(),
            rank,
            projection_bounds,
            field_profile,
            word,
            prime_planes,
            repacking: RootCoefficientRepacking::new_with_layout(
                segments,
                destination_ring_dimension,
                descriptor.root_lane_layout(),
            )?,
        })
    }

    pub fn field_profile(&self) -> BinaryFieldProfile {
        self.field_profile
    }

    pub fn quotient_segment(&self) -> Option<usize> {
        self.projection_bounds
            .quotient()
            .map(|_| self.repacking.segments().len() - 1)
    }

    /// Independent coefficient coordinates, or the frozen seven P128 projections.
    pub fn coefficient_batch_count(&self) -> Result<usize, AkitaError> {
        if self.quotient_segment().is_some() {
            checked::product([self.projection_bounds.residual_rows(), 648])
                .ok_or(AkitaError::InvalidProof)
        } else {
            Ok(super::BINARY_PROJECTION_COUNT)
        }
    }

    /// Counts shared by singleton and roster accounting. B and D ranks come
    /// from the selected commitment manifest, independently for each role.
    pub fn row_counts(
        &self,
        b_rows: usize,
        d_rows: usize,
    ) -> Result<super::BinaryRootRowCounts, AkitaError> {
        if !(1..=5).contains(&b_rows) || !(1..=5).contains(&d_rows) {
            return Err(AkitaError::InvalidInput(
                "invalid binary authentication rank".into(),
            ));
        }
        Ok(super::BinaryRootRowCounts {
            coefficients: self.coefficient_batch_count()?,
            word: if self.word { 2 } else { 0 },
            prime: checked::exact_div(self.prime_planes, self.field_profile.extension_degree())
                .and_then(|claims| checked::product([2, claims]))
                .ok_or(AkitaError::InvalidProof)?,
            b: b_rows,
            d: d_rows,
        })
    }

    pub fn projection_bounds(&self) -> &BinaryResidualBounds {
        &self.projection_bounds
    }

    pub fn descriptor(&self) -> &BinarySourceDescriptor {
        &self.descriptor
    }
    pub fn rank(&self) -> usize {
        self.rank
    }
    pub fn repacking(&self) -> &RootCoefficientRepacking {
        &self.repacking
    }

    pub fn with_domain_len(mut self, domain_len: usize) -> Result<Self, AkitaError> {
        self.repacking = self.repacking.with_domain_len(domain_len)?;
        Ok(self)
    }

    /// This root's coefficient map `base` addresses up a common table of
    /// `domain_len` addresses: one slot of a grouped root
    /// ([`RootCoefficientRepacking::rebased`]).
    pub fn rebased(mut self, base: usize, domain_len: usize) -> Result<Self, AkitaError> {
        if self.prime_planes != 0 || !self.word || self.repacking.base() != 0 {
            return Err(AkitaError::InvalidInput(
                "a grouped slot is a word-only root at address zero".into(),
            ));
        }
        self.repacking = self.repacking.rebased(base, domain_len)?;
        Ok(self)
    }

    /// Append one admitted ordinary source's complete commitment preimage
    /// before selecting the common outgoing coefficient domain.
    pub fn with_ordinary(
        mut self,
        ordinary: &super::OrdinaryNativeRootPlan,
    ) -> Result<Self, AkitaError> {
        super::admit_large_root_identity(
            &self.descriptor,
            self.field_profile,
            self.word,
            self.prime_planes,
            true,
        )?;
        let first = self
            .quotient_segment()
            .unwrap_or(self.repacking.segments().len());
        if ordinary
            .profile()
            .inner
            .matrix
            .sis_modulus_profile()
            .modulus()
            != self.field_profile.modulus()
        {
            return Err(AkitaError::InvalidSetup(
                "mixed root field profile mismatch".into(),
            ));
        }
        if ordinary.first_segment != first {
            return Err(AkitaError::InvalidProof);
        }
        let mut segments = self.repacking.segments().to_vec();
        segments
            .try_reserve_exact(ordinary.segments().len())
            .map_err(|_| AkitaError::InvalidProof)?;
        let quotient = self.quotient_segment().and_then(|_| segments.pop());
        segments.extend_from_slice(ordinary.segments());
        segments.extend(quotient);
        self.repacking = RootCoefficientRepacking::new_with_layout(
            segments,
            self.repacking.destination_ring_dimension(),
            self.repacking.layout(),
        )?;
        Ok(self)
    }

    /// Assemble all binary identities after outgoing commitment and batching.
    /// B/D and any ordinary-group identities join these same linear weights.
    #[allow(clippy::too_many_arguments)]
    pub fn relation_weights<E: Field>(
        &self,
        claim: Option<&BinaryTerminalClaim>,
        matrix: Option<BinaryAOperand<'_, E>>,
        challenges: &impl BinaryScalarChallengeSource,
        alpha: E,
        rho: &[[E; 648]],
        terminal_batches: impl AsRef<[E]>,
    ) -> Result<NativeRootWeights<E>, AkitaError> {
        let challenges = challenges.prepare(&self.descriptor)?;
        let a = binary_direct_a_weights(self, matrix, challenges.as_ref(), rho)?;
        let Some(claim) = claim else {
            if !terminal_batches.as_ref().is_empty() {
                return Err(AkitaError::InvalidProof);
            }
            return Ok(a);
        };
        let terminal = claim.relation_weights(
            &self.descriptor,
            &self.repacking,
            BinaryEvaluationSegments {
                response: 0,
                partials: 2,
                parity_carry: 3,
                value_carry: 4,
            },
            challenges.as_ref(),
            alpha,
            terminal_batches
                .as_ref()
                .try_into()
                .map_err(|_| AkitaError::InvalidProof)?,
            self.field_profile.modulus(),
        )?;
        NativeRootWeights::merge(self.repacking.domain_len(), [a, terminal], E::zero())
    }
}

#[cfg(test)]
#[path = "root_plan_tests.rs"]
mod tests;
