//! Ajtai-commitment key sizing: exact SIS profiles, role-specific matrix
//! parameter types, secure-rank lookup, and coefficient-`L∞` target resolution.
//!
//! This is the single home for "given a width and a rounded-up coefficient
//! bound at a security floor, what is the minimum SIS-secure module rank, and what audited
//! commit-matrix parameters does it yield". The generated SIS-floor tables it consults
//! live in the private sibling module `super::generated_sis_table`.

use akita_error::AkitaError;

#[cfg(test)]
use super::generated_sis_table::SIS_TABLE_DIGEST;
use super::l2_table::{min_secure_l2_rank, SisL2TableKey};
use super::norm_bound::ScheduleSisBound;
use super::physical_l2::{InnerCommitSecurityRoute, PhysicalL2NormProofShape};
use super::small_modulus::{small_modulus_min_rank, InnerCommitModulus, SmallCommitPrime};
use crate::descriptor_bytes::{push_u128, push_usize, sis_modulus_profile_tag};

mod table;
pub use table::{
    ceil_supported_linf_bound, min_secure_rank, sis_table_key_for_linf_bound, ScalarCutoff,
    SisMatrixRole, SisModulusProfileId, SisSecurityPolicyId, SisTableDigest, SisTableKey,
    DEFAULT_SIS_SECURITY_POLICY, SUPPORTED_SIS_SECURITY_POLICIES,
};

#[derive(Debug, Clone, Copy)]
struct AuditedCommitMatrixFields {
    output_rank: usize,
    input_width: usize,
    sis_table_key: SisTableKey,
}

#[allow(clippy::too_many_arguments)]
fn audit_commit_matrix_fields(
    expected_role: SisMatrixRole,
    policy: SisSecurityPolicyId,
    table_digest: SisTableDigest,
    sis_modulus_profile: SisModulusProfileId,
    output_rank: usize,
    input_width: usize,
    coeff_linf_bound: u128,
    ring_dimension: usize,
) -> Result<AuditedCommitMatrixFields, AkitaError> {
    if output_rank == 0 || input_width == 0 {
        return Err(AkitaError::InvalidSetup(format!(
            "{} matrix requires nonzero output_rank and input_width",
            expected_role.name()
        )));
    }
    let ring_dimension = u32::try_from(ring_dimension).map_err(|_| {
        AkitaError::InvalidSetup(format!(
            "{} matrix ring dimension exceeds u32",
            expected_role.name()
        ))
    })?;
    let input_width_u64 = u64::try_from(input_width).map_err(|_| {
        AkitaError::InvalidSetup(format!(
            "{} matrix input width exceeds u64",
            expected_role.name()
        ))
    })?;
    let key = sis_table_key_for_linf_bound(
        policy,
        table_digest,
        sis_modulus_profile,
        expected_role,
        ring_dimension,
        coeff_linf_bound,
    )
    .ok_or_else(|| {
        AkitaError::InvalidSetup(format!(
            "{} matrix has no audited SIS table key for policy={} profile={sis_modulus_profile:?} d={ring_dimension} coeff_linf_bound={coeff_linf_bound}",
            expected_role.name(),
            policy.name()
        ))
    })?;
    let floor = min_secure_rank(key, input_width_u64).ok_or_else(|| {
        AkitaError::InvalidSetup(format!(
            "{} matrix has no audited SIS rank for input_width={input_width}",
            expected_role.name()
        ))
    })?;
    if output_rank < floor {
        return Err(AkitaError::InvalidSetup(format!(
            "{} matrix output_rank {output_rank} is below SIS floor {floor}",
            expected_role.name()
        )));
    }
    Ok(AuditedCommitMatrixFields {
        output_rank,
        input_width,
        sis_table_key: key,
    })
}

fn min_rank_commit_matrix_fields(
    expected_role: SisMatrixRole,
    key: SisTableKey,
    input_width: usize,
) -> Result<AuditedCommitMatrixFields, AkitaError> {
    if key.role != expected_role || input_width == 0 {
        return Err(AkitaError::InvalidSetup(format!(
            "{} matrix has mismatched role or zero input_width",
            expected_role.name()
        )));
    }
    let input_width_u64 = u64::try_from(input_width).map_err(|_| {
        AkitaError::InvalidSetup(format!(
            "{} matrix input width exceeds u64",
            expected_role.name()
        ))
    })?;
    let output_rank = min_secure_rank(key, input_width_u64).ok_or_else(|| {
        AkitaError::InvalidSetup(format!(
            "{} matrix has no audited SIS rank for input_width={input_width}",
            expected_role.name()
        ))
    })?;
    Ok(AuditedCommitMatrixFields {
        output_rank,
        input_width,
        sis_table_key: key,
    })
}

/// Parameters for the inner commitment matrix (A).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub struct InnerCommitMatrixParams {
    pub(crate) output_rank: usize,
    pub(crate) input_width: usize,
    pub(crate) security_route: InnerCommitSecurityRoute,
}

fn validate_l2_response_shape(
    table_key: SisL2TableKey,
    input_width: usize,
    norm_proof_shape: PhysicalL2NormProofShape,
) -> Result<(), AkitaError> {
    norm_proof_shape.validate()?;
    let physical_response_len = input_width
        .checked_mul(table_key.ring_dimension as usize)
        .ok_or_else(|| AkitaError::InvalidSetup("L2 physical response length overflow".into()))?;
    if norm_proof_shape.physical_response_len() != physical_response_len {
        return Err(AkitaError::InvalidSetup(format!(
            "L2 norm shape response length {} does not match A matrix physical length {physical_response_len}",
            norm_proof_shape.physical_response_len()
        )));
    }
    Ok(())
}

/// Domain tag of the small-modulus route in an A-matrix descriptor.
const SMALL_MODULUS_ROUTE_DESCRIPTOR_TAG: &[u8] = b"akita-small-modulus-route-v1";

/// Check one small-modulus A route: the key is a canonical A-role key of the
/// generated table, the prime is valid and has a transform at the key's ring
/// dimension, and the rank is at least the rank of an admitted cell.
fn validate_small_modulus_route(
    key: SisTableKey,
    input_width: usize,
    prime: SmallCommitPrime,
    output_rank: usize,
) -> Result<(), AkitaError> {
    if key.role != SisMatrixRole::Inner || output_rank == 0 || input_width == 0 {
        return Err(AkitaError::InvalidSetup(
            "small-modulus A matrix requires an Inner key and nonzero rank and width".into(),
        ));
    }
    // The lifted rows are checked over the 64-bit field, and the admitted
    // rank cells and the no-wrap bound are stated for that field only.
    if key.modulus_profile != SisModulusProfileId::Q64Offset59 {
        return Err(AkitaError::InvalidSetup(
            "small-modulus A matrix requires the 64-bit field profile".into(),
        ));
    }
    let prime = SmallCommitPrime::try_new(prime.modulus())?;
    let canonical = sis_table_key_for_linf_bound(
        key.policy,
        key.table_digest,
        key.modulus_profile,
        SisMatrixRole::Inner,
        key.ring_dimension,
        key.coeff_linf_bound,
    );
    if canonical != Some(key) {
        return Err(AkitaError::InvalidSetup(
            "small-modulus A matrix table key is not canonical".into(),
        ));
    }
    if !prime.supports_ring_dimension(key.ring_dimension as usize) {
        return Err(AkitaError::InvalidSetup(format!(
            "small commitment modulus {} has no transform at ring dimension {}",
            prime.modulus(),
            key.ring_dimension
        )));
    }
    let width = u64::try_from(input_width)
        .map_err(|_| AkitaError::InvalidSetup("A matrix input width exceeds u64".into()))?;
    let floor = small_modulus_min_rank(prime, key.ring_dimension, key.coeff_linf_bound, width)
        .ok_or_else(|| {
            AkitaError::InvalidSetup(format!(
                "no admitted small-modulus cell for modulus={} d={} coeff_linf_bound={} input_width={input_width} output_rank={output_rank}",
                prime.modulus(),
                key.ring_dimension,
                key.coeff_linf_bound
            ))
        })?;
    if output_rank < floor {
        return Err(AkitaError::InvalidSetup(format!(
            "small-modulus A matrix output_rank {output_rank} is below the admitted rank {floor} for modulus={} d={} coeff_linf_bound={} input_width={input_width}",
            prime.modulus(),
            key.ring_dimension,
            key.coeff_linf_bound
        )));
    }
    Ok(())
}

impl InnerCommitMatrixParams {
    /// Construct an A matrix taken modulo a small prime.
    ///
    /// `key` carries the bound bucket, the ring dimension, the policy and the
    /// table digest; its modulus profile is the field's. `output_rank` is
    /// chosen by the caller and must be at least the rank of an admitted
    /// cell ([`small_modulus_min_rank`]).
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when `key` is not a canonical
    /// A-role key of the 64-bit field profile, when the prime is invalid or
    /// has no transform at the key's ring dimension, when no cell admits the
    /// shape, or when the rank is below the cell's.
    pub fn try_new_small_modulus(
        key: SisTableKey,
        input_width: usize,
        prime: SmallCommitPrime,
        output_rank: usize,
    ) -> Result<Self, AkitaError> {
        validate_small_modulus_route(key, input_width, prime, output_rank)?;
        Ok(Self {
            output_rank,
            input_width,
            security_route: InnerCommitSecurityRoute::LinfSmallModulus { key, prime },
        })
    }

    /// Modulus of this matrix: the field, or the small prime of its route.
    #[must_use]
    pub const fn commit_modulus(&self) -> InnerCommitModulus {
        match self.security_route {
            InnerCommitSecurityRoute::Linf(_) | InnerCommitSecurityRoute::L2 { .. } => {
                InnerCommitModulus::Field
            }
            InnerCommitSecurityRoute::LinfSmallModulus { prime, .. } => {
                InnerCommitModulus::SmallPrime(prime)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        policy: SisSecurityPolicyId,
        table_digest: SisTableDigest,
        sis_modulus_profile: SisModulusProfileId,
        output_rank: usize,
        input_width: usize,
        coeff_linf_bound: u128,
        ring_dimension: usize,
    ) -> Result<Self, AkitaError> {
        let fields = audit_commit_matrix_fields(
            SisMatrixRole::Inner,
            policy,
            table_digest,
            sis_modulus_profile,
            output_rank,
            input_width,
            coeff_linf_bound,
            ring_dimension,
        )?;
        Ok(Self {
            output_rank: fields.output_rank,
            input_width: fields.input_width,
            security_route: InnerCommitSecurityRoute::Linf(fields.sis_table_key),
        })
    }

    pub fn try_new_with_min_rank(key: SisTableKey, input_width: usize) -> Result<Self, AkitaError> {
        let fields = min_rank_commit_matrix_fields(SisMatrixRole::Inner, key, input_width)?;
        Ok(Self {
            output_rank: fields.output_rank,
            input_width: fields.input_width,
            security_route: InnerCommitSecurityRoute::Linf(fields.sis_table_key),
        })
    }

    /// Construct the minimum-rank A matrix for one checked Euclidean route.
    pub fn try_new_l2_with_min_rank(
        table_key: SisL2TableKey,
        input_width: usize,
        response_l2_sq_cap: u128,
        norm_proof_shape: PhysicalL2NormProofShape,
    ) -> Result<Self, AkitaError> {
        if input_width == 0 || response_l2_sq_cap == 0 {
            return Err(AkitaError::InvalidSetup(
                "L2 A matrix requires nonzero width and response cap".into(),
            ));
        }
        validate_l2_response_shape(table_key, input_width, norm_proof_shape)?;
        let width = u64::try_from(input_width)
            .map_err(|_| AkitaError::InvalidSetup("A matrix input width exceeds u64".into()))?;
        let output_rank = min_secure_l2_rank(table_key, width).ok_or_else(|| {
            AkitaError::InvalidSetup("A matrix has no audited L2 SIS rank".into())
        })?;
        Ok(Self {
            output_rank,
            input_width,
            security_route: InnerCommitSecurityRoute::L2 {
                table_key,
                response_l2_sq_cap,
                norm_proof_shape,
            },
        })
    }

    /// Rebuild this matrix for a layout-derived width while preserving its route.
    pub fn try_with_input_width(self, input_width: usize) -> Result<Self, AkitaError> {
        match self.security_route {
            InnerCommitSecurityRoute::Linf(key) => {
                if key.coeff_linf_bound == 0 {
                    return Ok(Self::new_unchecked(
                        key.policy,
                        key.table_digest,
                        key.modulus_profile,
                        self.output_rank,
                        input_width,
                        key.coeff_linf_bound,
                        key.ring_dimension as usize,
                    ));
                }
                Self::try_new(
                    key.policy,
                    key.table_digest,
                    key.modulus_profile,
                    self.output_rank,
                    input_width,
                    key.coeff_linf_bound,
                    key.ring_dimension as usize,
                )
            }
            InnerCommitSecurityRoute::L2 {
                table_key,
                response_l2_sq_cap,
                norm_proof_shape,
            } => {
                let width = u64::try_from(input_width).map_err(|_| {
                    AkitaError::InvalidSetup("A matrix input width exceeds u64".into())
                })?;
                let floor = min_secure_l2_rank(table_key, width).ok_or_else(|| {
                    AkitaError::InvalidSetup("A matrix has no audited L2 SIS rank".into())
                })?;
                if self.output_rank < floor {
                    return Err(AkitaError::InvalidSetup(format!(
                        "A matrix output_rank {} is below L2 SIS floor {floor}",
                        self.output_rank
                    )));
                }
                let out = Self {
                    output_rank: self.output_rank,
                    input_width,
                    security_route: InnerCommitSecurityRoute::L2 {
                        table_key,
                        response_l2_sq_cap,
                        norm_proof_shape,
                    },
                };
                out.validate()?;
                Ok(out)
            }
            InnerCommitSecurityRoute::LinfSmallModulus { key, prime } => {
                Self::try_new_small_modulus(key, input_width, prime, self.output_rank)
            }
        }
    }

    /// Re-audit the selected route against its generated table and rank floor.
    pub fn validate(&self) -> Result<(), AkitaError> {
        match self.security_route {
            InnerCommitSecurityRoute::Linf(key) => {
                let fields = audit_commit_matrix_fields(
                    SisMatrixRole::Inner,
                    key.policy,
                    key.table_digest,
                    key.modulus_profile,
                    self.output_rank,
                    self.input_width,
                    key.coeff_linf_bound,
                    key.ring_dimension as usize,
                )?;
                if fields.sis_table_key != key {
                    return Err(AkitaError::InvalidSetup(
                        "A matrix L-infinity table key is not canonical".into(),
                    ));
                }
            }
            InnerCommitSecurityRoute::L2 {
                table_key,
                response_l2_sq_cap,
                norm_proof_shape,
            } => {
                validate_l2_response_shape(table_key, self.input_width, norm_proof_shape)?;
                let width = u64::try_from(self.input_width).map_err(|_| {
                    AkitaError::InvalidSetup("A matrix input width exceeds u64".into())
                })?;
                if response_l2_sq_cap == 0
                    || min_secure_l2_rank(table_key, width)
                        .is_none_or(|rank| rank > self.output_rank)
                {
                    return Err(AkitaError::InvalidSetup(
                        "A matrix L2 route is below its audited SIS floor".into(),
                    ));
                }
            }
            InnerCommitSecurityRoute::LinfSmallModulus { key, prime } => {
                // The checks of the constructor, repeated.
                validate_small_modulus_route(key, self.input_width, prime, self.output_rank)?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub const fn new_unchecked(
        policy: SisSecurityPolicyId,
        table_digest: SisTableDigest,
        sis_modulus_profile: SisModulusProfileId,
        output_rank: usize,
        input_width: usize,
        coeff_linf_bound: u128,
        ring_dimension: usize,
    ) -> Self {
        Self {
            output_rank,
            input_width,
            security_route: InnerCommitSecurityRoute::Linf(SisTableKey {
                policy,
                table_digest,
                modulus_profile: sis_modulus_profile,
                role: SisMatrixRole::Inner,
                ring_dimension: ring_dimension as u32,
                coeff_linf_bound,
            }),
        }
    }

    #[must_use]
    pub const fn output_rank(&self) -> usize {
        self.output_rank
    }

    #[must_use]
    pub const fn input_width(&self) -> usize {
        self.input_width
    }

    #[must_use]
    pub const fn security_route(&self) -> InnerCommitSecurityRoute {
        self.security_route
    }

    #[must_use]
    pub const fn security_policy(&self) -> SisSecurityPolicyId {
        self.security_route.policy()
    }

    #[must_use]
    pub const fn sis_modulus_profile(&self) -> SisModulusProfileId {
        self.security_route.modulus_profile()
    }

    #[must_use]
    pub const fn ring_dimension(&self) -> usize {
        self.security_route.ring_dimension() as usize
    }

    /// Input dimension after expanding module coordinates into ring coefficients.
    #[must_use]
    pub fn raw_input_dimension(&self) -> Option<usize> {
        self.input_width.checked_mul(self.ring_dimension())
    }

    /// Output dimension after expanding module coordinates into ring coefficients.
    #[must_use]
    pub fn raw_output_dimension(&self) -> Option<usize> {
        self.output_rank.checked_mul(self.ring_dimension())
    }

    #[must_use]
    pub const fn sis_table_key(&self) -> Option<SisTableKey> {
        match self.security_route {
            InnerCommitSecurityRoute::Linf(key)
            | InnerCommitSecurityRoute::LinfSmallModulus { key, .. } => Some(key),
            InnerCommitSecurityRoute::L2 { .. } => None,
        }
    }

    #[must_use]
    pub const fn coeff_linf_bound(&self) -> Option<u128> {
        match self.security_route {
            InnerCommitSecurityRoute::Linf(key)
            | InnerCommitSecurityRoute::LinfSmallModulus { key, .. } => Some(key.coeff_linf_bound),
            InnerCommitSecurityRoute::L2 { .. } => None,
        }
    }

    pub(crate) fn append_descriptor_bytes(&self, bytes: &mut Vec<u8>) {
        bytes.push(sis_modulus_profile_tag(self.sis_modulus_profile()));
        bytes.push(self.security_policy().tag());
        bytes.push(SisMatrixRole::Inner.tag());
        match self.security_route {
            InnerCommitSecurityRoute::Linf(key) => {
                bytes.extend_from_slice(&key.table_digest.0);
                bytes.extend_from_slice(&key.ring_dimension.to_le_bytes());
                push_usize(bytes, self.output_rank);
                push_usize(bytes, self.input_width);
                push_u128(bytes, key.coeff_linf_bound);
            }
            InnerCommitSecurityRoute::L2 {
                table_key,
                response_l2_sq_cap,
                norm_proof_shape,
            } => {
                bytes.extend_from_slice(b"akita-l2-route-v1");
                bytes.extend_from_slice(&table_key.table_digest.0);
                bytes.extend_from_slice(&table_key.ring_dimension.to_le_bytes());
                push_usize(bytes, self.output_rank);
                push_usize(bytes, self.input_width);
                push_u128(bytes, table_key.collision_l2_sq);
                push_u128(bytes, response_l2_sq_cap);
                norm_proof_shape.append_descriptor_bytes(bytes);
            }
            InnerCommitSecurityRoute::LinfSmallModulus { key, prime } => {
                bytes.extend_from_slice(SMALL_MODULUS_ROUTE_DESCRIPTOR_TAG);
                bytes.extend_from_slice(&key.table_digest.0);
                bytes.extend_from_slice(&key.ring_dimension.to_le_bytes());
                push_usize(bytes, self.output_rank);
                push_usize(bytes, self.input_width);
                push_u128(bytes, key.coeff_linf_bound);
                bytes.extend_from_slice(&prime.modulus().to_le_bytes());
            }
        }
    }
}

mod sealed {
    /// Prevents downstream crates from inventing a table-keyed matrix role.
    pub trait Sealed {}
}

/// A commitment-matrix role whose identity is a [`SisKey`].
///
/// Only the B and D roles qualify. The A role carries an
/// [`InnerCommitSecurityRoute`] instead, so its `sis_table_key` and
/// `coeff_linf_bound` are optional and its `validate` branches on the route;
/// forcing it into this generic would reintroduce exactly the `Option`-shaped
/// tag that the parameter-consolidation plan rejects. What the three roles share
/// is the audit code, which they already do:
/// `audit_commit_matrix_fields` and `min_rank_commit_matrix_fields` serve all
/// three.
pub trait MatrixRole: sealed::Sealed {
    /// The protocol role this marker stands for.
    const ROLE: SisMatrixRole;
}

/// The key a B or D matrix's rank is audited against.
///
/// Consumers that rebuild, re-rank, compare or report a B or D matrix go
/// through [`Self::priced_bound`] and the [`CommitMatrix`] accessors.
/// [`CommitMatrix::sis_table_key`] stays fallible for the readers that need a
/// coefficient-`L∞` key: the setup-prefix wire codec, and the
/// precommitted-profile codec outside its `projected-l2` Euclidean form,
/// refuse a Euclidean key with a typed error.
///
/// Variants are append-only: the serde form names each kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SisKey {
    /// Generated coefficient-`L∞` table row.
    Linf(SisTableKey),
    /// Generated Euclidean table row. Only a projected-L2 level prices its B
    /// and D matrices this way (#538); the level's admissibility checks require
    /// it there.
    L2(SisL2TableKey),
}

impl SisKey {
    /// The collision this key is priced for: the largest collision its rank
    /// is audited to bind.
    #[must_use]
    pub const fn priced_bound(self) -> ScheduleSisBound {
        match self {
            Self::Linf(key) => ScheduleSisBound::Linf(key.coeff_linf_bound),
            Self::L2(key) => ScheduleSisBound::L2Squared(key.collision_l2_sq),
        }
    }
}

/// Marker for the outer commitment matrix (B).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub struct Outer;

/// Marker for the opening commitment matrix (D).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub struct Open;

impl sealed::Sealed for Outer {}
impl sealed::Sealed for Open {}

impl MatrixRole for Outer {
    const ROLE: SisMatrixRole = SisMatrixRole::Outer;
}

impl MatrixRole for Open {
    const ROLE: SisMatrixRole = SisMatrixRole::Open;
}

/// One audited B or D Ajtai matrix identity.
///
/// Replaces two byte-identical macro expansions. The role moves from the type
/// *name* into a type *parameter*, so the ~170 lines of constructors, accessors,
/// validation, and encoding exist once instead of twice.
///
/// This does not change what the type system enforces. The macro already emitted
/// two distinct structs, so a B matrix could never be passed where a D matrix was
/// required; `CommitMatrix<Outer>` and `CommitMatrix<Open>` are equally
/// distinct. What changes is that the shared behaviour has one definition, and
/// that [`MatrixRole`] is sealed, so the set of table-keyed roles cannot grow
/// outside this module.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct CommitMatrix<R: MatrixRole> {
    pub(crate) output_rank: usize,
    pub(crate) input_width: usize,
    #[serde(rename = "sis_table_key", with = "commit_matrix_key_wire")]
    key: SisKey,
    role: core::marker::PhantomData<R>,
}

/// Serde form of [`CommitMatrix`]'s key.
///
/// A coefficient-`L∞` key is written as the bare [`SisTableKey`] under the
/// field name `sis_table_key`, the form of a key stored directly in that
/// field. A Euclidean key is written in text formats as
/// `{"L2": <SisL2TableKey>}` under the same field name. Binary formats carry
/// no tag, so they write a Euclidean key as the bare [`SisL2TableKey`], whose
/// table digest, the second field of either form, tells the two apart: a
/// Euclidean key is written only under [`SisL2TableDigest::CURRENT`], and a
/// coefficient-`L∞` key only under another digest.
///
/// The discriminator is the build's [`SisL2TableDigest::CURRENT`], so a binary
/// form written under an earlier Euclidean table would read its Euclidean keys
/// as coefficient-`L∞` keys. A new table therefore comes with a new verifier
/// view version (`akita_schedules`' `AKSCVFY` magic), whose reader refuses
/// earlier views as an unsupported version before decoding any key.
mod commit_matrix_key_wire {
    use super::{SisKey, SisL2TableKey, SisTableKey};
    use crate::sis::{SisL2TableDigest, SisModulusProfileId, SisSecurityPolicyId, SisTableDigest};
    use serde::de::value::MapAccessDeserializer;
    use serde::de::{
        DeserializeSeed, Error as _, IgnoredAny, IntoDeserializer, MapAccess, SeqAccess, Visitor,
    };
    use serde::ser::{Error as _, SerializeMap};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use std::fmt;

    /// The one field of a Euclidean key's text form. A coefficient-`L∞` key
    /// keeps its field-by-field form, none of whose fields has this name.
    const L2_FIELD: &str = "L2";

    /// Fields of the longer, coefficient-`L∞`, binary form.
    const BINARY_FIELDS: usize = 6;

    pub(super) fn serialize<S: Serializer>(key: &SisKey, serializer: S) -> Result<S::Ok, S::Error> {
        let text = serializer.is_human_readable();
        match *key {
            SisKey::Linf(key) if !text && key.table_digest.0 == SisL2TableDigest::CURRENT.0 => Err(
                S::Error::custom("a coefficient-L-infinity key under the Euclidean table's digest"),
            ),
            SisKey::Linf(key) => key.serialize(serializer),
            SisKey::L2(key) if text => {
                let mut map = serializer.serialize_map(Some(1))?;
                map.serialize_entry(L2_FIELD, &key)?;
                map.end()
            }
            SisKey::L2(key) if key.table_digest == SisL2TableDigest::CURRENT => {
                key.serialize(serializer)
            }
            SisKey::L2(_) => Err(S::Error::custom(
                "binary schedule encoding carries Euclidean keys of the current table only",
            )),
        }
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<SisKey, D::Error> {
        if deserializer.is_human_readable() {
            deserializer.deserialize_map(KeyVisitor)
        } else {
            deserializer.deserialize_tuple(BINARY_FIELDS, BinaryKeyVisitor)
        }
    }

    struct BinaryKeyVisitor;

    impl<'de> Visitor<'de> for BinaryKeyVisitor {
        type Value = SisKey;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a coefficient-L-infinity or a Euclidean table key")
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<SisKey, A::Error> {
            let policy: SisSecurityPolicyId = next(&mut seq, 0)?;
            let digest: [u8; 32] = next(&mut seq, 1)?;
            let modulus_profile: SisModulusProfileId = next(&mut seq, 2)?;
            if digest == SisL2TableDigest::CURRENT.0 {
                return Ok(SisKey::L2(SisL2TableKey {
                    policy,
                    table_digest: SisL2TableDigest(digest),
                    modulus_profile,
                    ring_dimension: next(&mut seq, 3)?,
                    collision_l2_sq: next(&mut seq, 4)?,
                }));
            }
            Ok(SisKey::Linf(SisTableKey {
                policy,
                table_digest: SisTableDigest(digest),
                modulus_profile,
                role: next(&mut seq, 3)?,
                ring_dimension: next(&mut seq, 4)?,
                coeff_linf_bound: next(&mut seq, 5)?,
            }))
        }
    }

    fn next<'de, A: SeqAccess<'de>, T: Deserialize<'de>>(
        seq: &mut A,
        index: usize,
    ) -> Result<T, A::Error> {
        seq.next_element()?
            .ok_or_else(|| A::Error::invalid_length(index, &"a table key"))
    }

    struct KeyVisitor;

    impl<'de> Visitor<'de> for KeyVisitor {
        type Value = SisKey;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a coefficient-L-infinity or a Euclidean table key")
        }

        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<SisKey, A::Error> {
            let Some(first) = map.next_key::<String>()? else {
                return Err(A::Error::invalid_length(0, &self));
            };
            if first != L2_FIELD {
                return SisTableKey::deserialize(MapAccessDeserializer::new(ReplayFirstKey {
                    first: Some(first),
                    map,
                }))
                .map(SisKey::Linf);
            }
            let key = map.next_value::<SisL2TableKey>()?;
            if map.next_key::<IgnoredAny>()?.is_some() {
                return Err(A::Error::custom("a Euclidean key has one field"));
            }
            Ok(SisKey::L2(key))
        }
    }

    /// The map a key was read from, with its first key, already consumed,
    /// handed out again.
    struct ReplayFirstKey<A> {
        first: Option<String>,
        map: A,
    }

    impl<'de, A: MapAccess<'de>> MapAccess<'de> for ReplayFirstKey<A> {
        type Error = A::Error;

        fn next_key_seed<K: DeserializeSeed<'de>>(
            &mut self,
            seed: K,
        ) -> Result<Option<K::Value>, A::Error> {
            match self.first.take() {
                Some(first) => seed.deserialize(first.into_deserializer()).map(Some),
                None => self.map.next_key_seed(seed),
            }
        }

        fn next_value_seed<V: DeserializeSeed<'de>>(
            &mut self,
            seed: V,
        ) -> Result<V::Value, A::Error> {
            self.map.next_value_seed(seed)
        }
    }
}

/// Parameters for the outer commitment matrix (B).
///
/// Kept as a permanent alias: the name documents the protocol role at every
/// signature and at each generated static-table construction site.
pub type OuterCommitMatrixParams = CommitMatrix<Outer>;

/// Parameters for the opening commitment matrix (D).
///
/// Kept as a permanent alias, for the same reason as
/// [`OuterCommitMatrixParams`].
pub type OpenCommitMatrixParams = CommitMatrix<Open>;

impl<R: MatrixRole> crate::layout::geometry::sealed_matrix::Sealed for CommitMatrix<R> {}

impl crate::layout::geometry::sealed_matrix::Sealed for InnerCommitMatrixParams {}

impl<R: MatrixRole> crate::layout::geometry::MatrixDescriptorBytes for CommitMatrix<R> {
    fn append_descriptor_bytes(&self, bytes: &mut Vec<u8>) {
        Self::append_descriptor_bytes(self, bytes);
    }
}

impl crate::layout::geometry::MatrixDescriptorBytes for InnerCommitMatrixParams {
    fn append_descriptor_bytes(&self, bytes: &mut Vec<u8>) {
        Self::append_descriptor_bytes(self, bytes);
    }
}

impl<R: MatrixRole> CommitMatrix<R> {
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        policy: SisSecurityPolicyId,
        table_digest: SisTableDigest,
        sis_modulus_profile: SisModulusProfileId,
        output_rank: usize,
        input_width: usize,
        coeff_linf_bound: u128,
        ring_dimension: usize,
    ) -> Result<Self, AkitaError> {
        let fields = audit_commit_matrix_fields(
            R::ROLE,
            policy,
            table_digest,
            sis_modulus_profile,
            output_rank,
            input_width,
            coeff_linf_bound,
            ring_dimension,
        )?;
        Ok(Self::from_audited(fields))
    }

    pub fn try_new_with_min_rank(key: SisTableKey, input_width: usize) -> Result<Self, AkitaError> {
        // `min_rank_commit_matrix_fields` rejects `key.role != R::ROLE`, so a
        // caller cannot smuggle another role's key into this slot.
        let fields = min_rank_commit_matrix_fields(R::ROLE, key, input_width)?;
        Ok(Self::from_audited(fields))
    }

    /// The minimum-rank matrix of width `input_width` priced by a Euclidean
    /// table key.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when the Euclidean table has no
    /// audited rank for `input_width` under `key`.
    pub fn try_new_l2_with_min_rank(
        key: SisL2TableKey,
        input_width: usize,
    ) -> Result<Self, AkitaError> {
        let output_rank = l2_min_rank(R::ROLE, key, input_width)?;
        Ok(Self {
            output_rank,
            input_width,
            key: SisKey::L2(key),
            role: core::marker::PhantomData,
        })
    }

    /// The minimum-rank matrix of width `input_width` under this matrix's key.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when the key's table has no audited
    /// rank for `input_width`, or when the key's role is not `R`'s.
    pub fn try_with_min_rank(self, input_width: usize) -> Result<Self, AkitaError> {
        match self.key {
            SisKey::Linf(key) => Self::try_new_with_min_rank(key, input_width),
            SisKey::L2(key) => Self::try_new_l2_with_min_rank(key, input_width),
        }
    }

    /// This matrix at width `input_width`, with its key and rank unchanged.
    ///
    /// The rank is not audited at the new width; [`Self::validate`] audits it.
    #[must_use]
    pub fn with_input_width(self, input_width: usize) -> Self {
        Self {
            input_width,
            ..self
        }
    }

    #[inline]
    fn from_audited(fields: AuditedCommitMatrixFields) -> Self {
        Self {
            output_rank: fields.output_rank,
            input_width: fields.input_width,
            key: SisKey::Linf(fields.sis_table_key),
            role: core::marker::PhantomData,
        }
    }

    /// Re-audit all security-sensitive matrix fields against the
    /// canonical SIS table and rank floor.
    pub fn validate(&self) -> Result<(), AkitaError> {
        match self.key {
            SisKey::Linf(key) => {
                let fields = audit_commit_matrix_fields(
                    R::ROLE,
                    key.policy,
                    key.table_digest,
                    key.modulus_profile,
                    self.output_rank,
                    self.input_width,
                    key.coeff_linf_bound,
                    key.ring_dimension as usize,
                )?;
                if fields.sis_table_key != key {
                    return Err(AkitaError::InvalidSetup(format!(
                        "{} matrix SIS table key is not canonical",
                        R::ROLE.name()
                    )));
                }
            }
            SisKey::L2(key) => {
                if l2_min_rank(R::ROLE, key, self.input_width)? > self.output_rank {
                    return Err(AkitaError::InvalidSetup(format!(
                        "{} matrix is below its audited Euclidean SIS floor",
                        R::ROLE.name()
                    )));
                }
            }
        }
        Ok(())
    }

    /// Assemble a matrix identity without auditing it.
    ///
    /// `const` so offline generators and fixed test fixtures can construct it
    /// position. `PhantomData` is zero-sized and `const`-constructible, so the
    /// emitted literals keep the shape the emitter already writes.
    #[allow(clippy::too_many_arguments)]
    pub const fn new_unchecked(
        policy: SisSecurityPolicyId,
        table_digest: SisTableDigest,
        sis_modulus_profile: SisModulusProfileId,
        output_rank: usize,
        input_width: usize,
        coeff_linf_bound: u128,
        ring_dimension: usize,
    ) -> Self {
        Self {
            output_rank,
            input_width,
            key: SisKey::Linf(SisTableKey {
                policy,
                table_digest,
                modulus_profile: sis_modulus_profile,
                role: R::ROLE,
                ring_dimension: ring_dimension as u32,
                coeff_linf_bound,
            }),
            role: core::marker::PhantomData,
        }
    }

    #[inline]
    pub fn output_rank(&self) -> usize {
        self.output_rank
    }

    #[inline]
    pub fn input_width(&self) -> usize {
        self.input_width
    }

    #[inline]
    pub fn security_policy(&self) -> SisSecurityPolicyId {
        match self.key {
            SisKey::Linf(key) => key.policy,
            SisKey::L2(key) => key.policy,
        }
    }

    /// The key this matrix's rank is audited against.
    #[inline]
    pub fn security_key(&self) -> SisKey {
        self.key
    }

    #[inline]
    pub fn sis_modulus_profile(&self) -> SisModulusProfileId {
        match self.key {
            SisKey::Linf(key) => key.modulus_profile,
            SisKey::L2(key) => key.modulus_profile,
        }
    }

    /// The coefficient-`L∞` table key of this matrix.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when the matrix is priced by a key
    /// of another kind, so a reader that needs a coefficient-`L∞` key refuses
    /// such a matrix instead of reading it as an `L∞`-priced one.
    #[inline]
    pub fn sis_table_key(&self) -> Result<SisTableKey, AkitaError> {
        match self.key {
            SisKey::Linf(key) => Ok(key),
            SisKey::L2(_) => Err(AkitaError::InvalidSetup(format!(
                "{} matrix is priced by a Euclidean key, not a coefficient-L-infinity key",
                R::ROLE.name()
            ))),
        }
    }

    #[inline]
    pub fn ring_dimension(&self) -> usize {
        match self.key {
            SisKey::Linf(key) => key.ring_dimension as usize,
            SisKey::L2(key) => key.ring_dimension as usize,
        }
    }

    /// Input dimension after expanding module coordinates into raw ring coefficients.
    #[inline]
    pub fn raw_input_dimension(&self) -> Option<usize> {
        self.input_width.checked_mul(self.ring_dimension())
    }

    /// Output dimension after expanding module coordinates into raw ring coefficients.
    #[inline]
    pub fn raw_output_dimension(&self) -> Option<usize> {
        self.output_rank.checked_mul(self.ring_dimension())
    }

    /// Byte-identical to the two macro expansions it replaces.
    pub(crate) fn append_descriptor_bytes(&self, bytes: &mut Vec<u8>) {
        match self.key {
            SisKey::Linf(key) => {
                bytes.push(sis_modulus_profile_tag(key.modulus_profile));
                bytes.push(key.policy.tag());
                bytes.push(key.role.tag());
                bytes.extend_from_slice(&key.table_digest.0);
                bytes.extend_from_slice(&key.ring_dimension.to_le_bytes());
                push_usize(bytes, self.output_rank);
                push_usize(bytes, self.input_width);
                push_u128(bytes, key.coeff_linf_bound);
            }
            SisKey::L2(key) => {
                bytes.push(sis_modulus_profile_tag(key.modulus_profile));
                bytes.push(key.policy.tag());
                bytes.push(R::ROLE.tag());
                bytes.extend_from_slice(L2_KEY_DESCRIPTOR_TAG);
                bytes.extend_from_slice(&key.table_digest.0);
                bytes.extend_from_slice(&key.ring_dimension.to_le_bytes());
                push_usize(bytes, self.output_rank);
                push_usize(bytes, self.input_width);
                push_u128(bytes, key.collision_l2_sq);
            }
        }
    }
}

/// Domain tag of a Euclidean key in a B or D matrix descriptor. The
/// coefficient-`L∞` form has its 32-byte table digest in this position, so
/// the two forms stay apart as long as no audited coefficient-`L∞` table
/// digest begins with these bytes; [`SisTableDigest::CURRENT`] does not.
const L2_KEY_DESCRIPTOR_TAG: &[u8] = b"akita-l2-key-v1";

/// Least audited rank of a B or D matrix of width `input_width` under the
/// Euclidean table key `key`.
fn l2_min_rank(
    role: SisMatrixRole,
    key: SisL2TableKey,
    input_width: usize,
) -> Result<usize, AkitaError> {
    u64::try_from(input_width)
        .ok()
        .and_then(|width| min_secure_l2_rank(key, width))
        .ok_or_else(|| {
            AkitaError::InvalidSetup(format!(
                "{} matrix has no audited Euclidean SIS rank at width {input_width}",
                role.name()
            ))
        })
}

#[cfg(test)]
#[path = "ajtai_key/artifact_tests.rs"]
mod artifact_tests;

#[cfg(test)]
#[path = "ajtai_key_tests.rs"]
mod l2_tests;

#[cfg(test)]
mod commit_matrix_tests {
    use super::*;

    /// The generated tables build these in `static` position, so the constructor
    /// must stay usable in a const context with the `PhantomData` field present.
    const STATIC_OUTER: OuterCommitMatrixParams = OuterCommitMatrixParams::new_unchecked(
        DEFAULT_SIS_SECURITY_POLICY,
        SisTableDigest::CURRENT,
        SisModulusProfileId::Q128Offset6A23801F,
        64,
        128,
        7,
        64,
    );

    #[test]
    fn role_markers_stamp_their_protocol_role() {
        assert_eq!(<Outer as MatrixRole>::ROLE, SisMatrixRole::Outer);
        assert_eq!(<Open as MatrixRole>::ROLE, SisMatrixRole::Open);
        assert_eq!(
            STATIC_OUTER.sis_table_key().unwrap().role,
            SisMatrixRole::Outer
        );
    }

    #[test]
    fn const_construction_is_zero_sized_in_the_role_parameter() {
        // `PhantomData` must not widen the value: a role-parameterised matrix has
        // to stay the same size as the untagged fields it carries, or the
        // generated tables grow for nothing.
        assert_eq!(
            core::mem::size_of::<OuterCommitMatrixParams>(),
            core::mem::size_of::<OpenCommitMatrixParams>()
        );
        assert_eq!(core::mem::size_of::<Outer>(), 0);
        assert_eq!(core::mem::size_of::<Open>(), 0);
    }

    #[test]
    fn min_rank_construction_rejects_another_roles_key() {
        // The D slot must not accept a B-role table key. This is the check the
        // sealed role parameter makes unambiguous.
        let outer_key = STATIC_OUTER.sis_table_key().unwrap();
        assert!(OpenCommitMatrixParams::try_new_with_min_rank(outer_key, 128).is_err());
        assert!(OuterCommitMatrixParams::try_new_with_min_rank(outer_key, 128).is_ok());
    }

    #[test]
    fn descriptor_bytes_carry_the_role_tag() {
        // The role tag is part of the descriptor, so two roles with otherwise
        // identical fields must not encode alike.
        let open = OpenCommitMatrixParams::new_unchecked(
            DEFAULT_SIS_SECURITY_POLICY,
            SisTableDigest::CURRENT,
            SisModulusProfileId::Q128Offset6A23801F,
            64,
            128,
            7,
            64,
        );
        let mut outer_bytes = Vec::new();
        STATIC_OUTER.append_descriptor_bytes(&mut outer_bytes);
        let mut open_bytes = Vec::new();
        open.append_descriptor_bytes(&mut open_bytes);
        assert_eq!(outer_bytes.len(), open_bytes.len());
        assert_ne!(outer_bytes, open_bytes);
    }

    #[test]
    fn small_modulus_route_refuses_a_key_of_another_field_profile() {
        // An A-role key of the 128-bit profile. The profile is checked before
        // the key is looked up in the generated table, so the key need not be
        // a canonical one.
        let key = InnerCommitMatrixParams::new_unchecked(
            DEFAULT_SIS_SECURITY_POLICY,
            SisTableDigest::CURRENT,
            SisModulusProfileId::Q128Offset6A23801F,
            4,
            128,
            7,
            64,
        )
        .sis_table_key()
        .expect("L infinity key");
        assert_eq!(key.role, SisMatrixRole::Inner);
        let prime = crate::sis::SmallCommitPrime::try_new(8_404_993).expect("prime");

        let error = validate_small_modulus_route(key, 128, prime, 4)
            .expect_err("a key of another field profile");
        assert!(matches!(
            &error,
            AkitaError::InvalidSetup(message) if message.contains("64-bit field profile")
        ));
        assert!(matches!(
            InnerCommitMatrixParams::try_new_small_modulus(key, 128, prime, 4),
            Err(AkitaError::InvalidSetup(_))
        ));
    }
}
