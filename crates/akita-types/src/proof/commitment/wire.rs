//! Extension seam: commitment-kind validation and wire dispatch.
//!
//! Tracking issue: <https://github.com/LayerZero-Labs/akita/issues/285>.
//! Ordinary commitments retain their existing version-led encoding.

use super::{Commitment, CommittedGroup, CommittedGroupKind};
use crate::proof::MAX_UNTRUSTED_COMMITMENT_COEFFICIENTS;
#[cfg(feature = "projected-l2")]
use akita_params::sis::SisKey;
use akita_params::sis::{
    InnerCommitMatrixParams, OuterCommitMatrixParams, ScheduleSisBound, SisMatrixRole,
    SisModulusProfileId, SisSecurityPolicyId, SisTableDigest, SisTableKey, SmallCommitPrime,
};
use akita_params::{CommitmentSliceCount, GroupCommitPhaseParams, PolynomialGroupLayout};
use akita_serialization::{
    AkitaDeserialize, AkitaSerialize, Compress, SerializationError, Valid, Validate,
};
use akita_transcript::CommitmentDigest;
use jolt_field::{CanonicalEncoding, Field};
use std::io::{Read, Write};

type MatrixFields = (
    SisSecurityPolicyId,
    SisTableDigest,
    SisModulusProfileId,
    usize,
    usize,
    u128,
    usize,
);

/// A matrix, outer log basis and digit count, and B matrix of a profile.
type ProfileMatrices = (InnerCommitMatrixParams, u32, usize, OuterCommitMatrixParams);

/// First byte of a profile whose inner matrix is taken modulo a small prime.
///
/// A profile whose inner matrix is over the field starts with
/// [`GroupCommitPhaseParams::VERSION`]. The high bit keeps this byte apart
/// from that version; the assertion below keeps it apart from the binary kind
/// tag as well.
const SMALL_PRIME_PROFILE_TAG: u8 = GroupCommitPhaseParams::VERSION | 0x80;

/// First byte of a profile whose A or B matrix is priced on the Euclidean
/// table. Both matrices follow in the schedule artifact's binary encoding,
/// each after its length as a `u32`.
#[cfg(feature = "projected-l2")]
const EUCLIDEAN_PROFILE_TAG: u8 = GroupCommitPhaseParams::VERSION | 0x40;

const _: () = assert!(
    SMALL_PRIME_PROFILE_TAG != GroupCommitPhaseParams::VERSION && SMALL_PRIME_PROFILE_TAG != 255
);

#[cfg(feature = "projected-l2")]
const _: () = assert!(
    EUCLIDEAN_PROFILE_TAG != GroupCommitPhaseParams::VERSION
        && EUCLIDEAN_PROFILE_TAG != SMALL_PRIME_PROFILE_TAG
        && EUCLIDEAN_PROFILE_TAG != 255
);

/// Encoded bytes of the prime of a small-modulus inner matrix.
const SMALL_PRIME_SIZE: usize = 4;

/// Encoded bytes of a coefficient-`L∞` matrix: three tags, the table digest,
/// the ring dimension, the rank, the width and the coefficient bound.
const LINF_MATRIX_SIZE: usize = 1 + 1 + 1 + 32 + 4 + 8 + 8 + 16;

/// Encoded bytes of a profile outside its matrices and prime: the first byte,
/// the group layout, the block triple, the slice count and both digit pairs.
const PROFILE_FIELDS_SIZE: usize = 1 + 2 * 8 + 3 * 8 + 8 + 2 * (4 + 8);

/// Longest encoding of one matrix the Euclidean form reads.
#[cfg(feature = "projected-l2")]
const MAX_EUCLIDEAN_MATRIX_BYTES: u32 = 256;

/// How a profile's matrices are written, chosen by their security routes.
enum ProfileForm {
    /// Both matrices on coefficient-`L∞` keys, A over the field or modulo
    /// `small_prime`.
    Linf {
        inner: SisTableKey,
        outer: SisTableKey,
        small_prime: Option<SmallCommitPrime>,
    },
    /// A or B on a Euclidean key: the artifact encodings of both matrices.
    #[cfg(feature = "projected-l2")]
    Euclidean { inner: Vec<u8>, outer: Vec<u8> },
}

impl ProfileForm {
    fn of(profile: &GroupCommitPhaseParams) -> Result<Self, SerializationError> {
        let inner = profile.inner.matrix.sis_table_key();
        #[cfg(feature = "projected-l2")]
        if inner.is_none() || matches!(profile.outer.matrix.security_key(), SisKey::L2(_)) {
            if profile
                .inner
                .matrix
                .commit_modulus()
                .small_prime()
                .is_some()
            {
                return Err(SerializationError::InvalidData(
                    "a small-modulus A matrix has no Euclidean profile form".into(),
                ));
            }
            return Ok(Self::Euclidean {
                inner: euclidean::encode(&profile.inner.matrix)?,
                outer: euclidean::encode(&profile.outer.matrix)?,
            });
        }
        let inner = inner.ok_or_else(|| {
            SerializationError::InvalidData(
                "precommitted group cannot use an L2 A security route".into(),
            )
        })?;
        let outer = profile
            .outer
            .matrix
            .sis_table_key()
            .map_err(|err| SerializationError::InvalidData(err.to_string()))?;
        Ok(Self::Linf {
            inner,
            outer,
            small_prime: profile.inner.matrix.commit_modulus().small_prime(),
        })
    }

    /// The first byte of `profile` in this form. Only the field form carries
    /// a version other than [`GroupCommitPhaseParams::VERSION`].
    fn first_byte(&self, profile: &GroupCommitPhaseParams) -> Result<u8, SerializationError> {
        let tag = match self {
            Self::Linf {
                small_prime: None, ..
            } => return Ok(profile.version),
            Self::Linf {
                small_prime: Some(_),
                ..
            } => SMALL_PRIME_PROFILE_TAG,
            #[cfg(feature = "projected-l2")]
            Self::Euclidean { .. } => EUCLIDEAN_PROFILE_TAG,
        };
        if profile.version != GroupCommitPhaseParams::VERSION {
            return Err(SerializationError::InvalidData(format!(
                "unknown committed-group profile version {}",
                profile.version
            )));
        }
        Ok(tag)
    }

    fn encoded_size(&self) -> usize {
        match self {
            Self::Linf { small_prime, .. } => {
                PROFILE_FIELDS_SIZE
                    + 2 * LINF_MATRIX_SIZE
                    + small_prime.map_or(0, |_| SMALL_PRIME_SIZE)
            }
            #[cfg(feature = "projected-l2")]
            Self::Euclidean { inner, outer } => {
                PROFILE_FIELDS_SIZE + 2 * size_of::<u32>() + inner.len() + outer.len()
            }
        }
    }
}

/// The Euclidean profile form's matrices, in the schedule artifact's binary
/// encoding of [`InnerCommitMatrixParams`] and [`OuterCommitMatrixParams`].
#[cfg(feature = "projected-l2")]
mod euclidean {
    use super::MAX_EUCLIDEAN_MATRIX_BYTES;
    use akita_serialization::{
        AkitaDeserialize, AkitaSerialize, Compress, SerializationError, Validate,
    };
    use std::io::{Read, Write};

    pub(super) fn encode<T: serde::Serialize>(matrix: &T) -> Result<Vec<u8>, SerializationError> {
        postcard::to_allocvec(matrix)
            .map_err(|err| SerializationError::InvalidData(err.to_string()))
    }

    pub(super) fn write<W: Write>(writer: &mut W, bytes: &[u8]) -> Result<(), SerializationError> {
        u32::try_from(bytes.len())
            .map_err(|_| {
                SerializationError::InvalidData("committed-group matrix exceeds u32".into())
            })?
            .serialize_with_mode(&mut *writer, Compress::No)?;
        writer.write_all(bytes)?;
        Ok(())
    }

    /// Read one matrix and refuse any encoding other than the one
    /// [`encode`] writes for the value read. The caller validates the
    /// matrix.
    pub(super) fn read<T, R>(reader: &mut R) -> Result<T, SerializationError>
    where
        T: serde::Serialize + serde::de::DeserializeOwned,
        R: Read,
    {
        let len = u32::deserialize_with_mode(&mut *reader, Compress::No, Validate::Yes, &())?;
        if len > MAX_EUCLIDEAN_MATRIX_BYTES {
            return Err(SerializationError::InvalidData(format!(
                "committed-group matrix of {len} bytes exceeds {MAX_EUCLIDEAN_MATRIX_BYTES}"
            )));
        }
        let len = usize::try_from(len).map_err(|_| {
            SerializationError::InvalidData("committed-group matrix length exceeds usize".into())
        })?;
        let mut bytes = vec![0u8; len];
        reader.read_exact(&mut bytes)?;
        let matrix: T = postcard::from_bytes(&bytes)
            .map_err(|err| SerializationError::InvalidData(err.to_string()))?;
        if encode(&matrix)? != bytes {
            return Err(SerializationError::InvalidData(
                "committed-group matrix encoding is not canonical".into(),
            ));
        }
        Ok(matrix)
    }
}

/// Reject a profile whose A or B matrix names a SIS modulus profile other than
/// the modulus of `F`.
///
/// `GroupCommitPhaseParams::validate_frozen_precommit` compares bit widths,
/// which two profiles can share.
fn check_exact_field_modulus<F: Field + CanonicalEncoding>(
    profile: &GroupCommitPhaseParams,
) -> Result<(), SerializationError> {
    let field_modulus = akita_params::field_modulus::<F>()
        .map_err(|err| SerializationError::InvalidData(err.to_string()))?;
    for matrix_profile in [
        profile.inner.matrix.sis_modulus_profile(),
        profile.outer.matrix.sis_modulus_profile(),
    ] {
        if !matrix_profile.matches_modulus(field_modulus) {
            return Err(SerializationError::InvalidData(
                "committed-group SIS modulus profile does not match the field".into(),
            ));
        }
    }
    Ok(())
}

/// Write the canonical encoding of a committed-group profile.
///
/// A profile whose inner matrix is over the field starts with its version
/// byte. A profile whose inner matrix is taken modulo a small prime starts
/// with [`SMALL_PRIME_PROFILE_TAG`] and carries the prime as a `u32` directly
/// after the inner matrix's coefficient bound; every other field is the same
/// in both forms. With `projected-l2`, a profile whose A or B matrix is priced
/// on the Euclidean table starts with `EUCLIDEAN_PROFILE_TAG` and carries both
/// matrices in the schedule artifact's encoding in place of their fixed
/// fields.
///
/// # Errors
///
/// Returns [`SerializationError::InvalidData`] when a matrix is priced on the
/// Euclidean table and the build has no Euclidean form, or its A matrix is
/// taken modulo a small prime; when an integer exceeds `u64`; or when a
/// profile in a tagged form does not have the version
/// [`GroupCommitPhaseParams::VERSION`].
pub(crate) fn serialize_profile<W: Write>(
    profile: &GroupCommitPhaseParams,
    mut writer: W,
) -> Result<(), SerializationError> {
    fn write_usize<W: Write>(writer: &mut W, value: usize) -> Result<(), SerializationError> {
        u64::try_from(value)
            .map_err(|_| {
                SerializationError::InvalidData("committed-group integer exceeds u64".to_string())
            })?
            .serialize_with_mode(writer, Compress::No)
    }

    let form = ProfileForm::of(profile)?;
    form.first_byte(profile)?
        .serialize_with_mode(&mut writer, Compress::No)?;
    write_usize(&mut writer, profile.group.num_vars())?;
    write_usize(&mut writer, profile.group.num_polynomials())?;
    for value in [
        profile.blocks.live_ring_elements_per_claim,
        profile.blocks.positions_per_block,
        profile.blocks.live_blocks,
    ] {
        write_usize(&mut writer, value)?;
    }
    write_usize(&mut writer, profile.outer_slice_count.get())?;
    profile
        .inner
        .digits
        .log_basis
        .serialize_with_mode(&mut writer, Compress::No)?;
    write_usize(&mut writer, profile.inner.digits.num_digits)?;
    let (inner_table_key, outer_table_key, small_prime) = match form {
        ProfileForm::Linf {
            inner,
            outer,
            small_prime,
        } => (inner, outer, small_prime),
        #[cfg(feature = "projected-l2")]
        ProfileForm::Euclidean { inner, outer } => {
            euclidean::write(&mut writer, &inner)?;
            profile
                .outer
                .digits
                .log_basis
                .serialize_with_mode(&mut writer, Compress::No)?;
            write_usize(&mut writer, profile.outer.digits.num_digits)?;
            return euclidean::write(&mut writer, &outer);
        }
    };
    for matrix in [inner_table_key, outer_table_key] {
        matrix
            .modulus_profile
            .tag()
            .serialize_with_mode(&mut writer, Compress::No)?;
        matrix
            .policy
            .tag()
            .serialize_with_mode(&mut writer, Compress::No)?;
        matrix
            .role
            .tag()
            .serialize_with_mode(&mut writer, Compress::No)?;
        writer.write_all(&matrix.table_digest.0)?;
        matrix
            .ring_dimension
            .serialize_with_mode(&mut writer, Compress::No)?;
        let params = if matrix.role == SisMatrixRole::Inner {
            (
                profile.inner.matrix.output_rank(),
                profile.inner.matrix.input_width(),
            )
        } else {
            (
                profile.outer.matrix.output_rank(),
                profile.outer.matrix.input_width(),
            )
        };
        write_usize(&mut writer, params.0)?;
        write_usize(&mut writer, params.1)?;
        matrix
            .coeff_linf_bound
            .serialize_with_mode(&mut writer, Compress::No)?;
        if matrix.role == SisMatrixRole::Inner {
            if let Some(prime) = small_prime {
                prime
                    .modulus()
                    .serialize_with_mode(&mut writer, Compress::No)?;
            }
            profile
                .outer
                .digits
                .log_basis
                .serialize_with_mode(&mut writer, Compress::No)?;
            write_usize(&mut writer, profile.outer.digits.num_digits)?;
        }
    }
    Ok(())
}

/// Read and validate the canonical encoding of a committed-group profile.
///
/// The first byte selects the form: [`GroupCommitPhaseParams::VERSION`] for an
/// inner matrix over the field, [`SMALL_PRIME_PROFILE_TAG`] for an inner
/// matrix taken modulo a small prime, whose prime follows the inner matrix's
/// coefficient bound, and, with `projected-l2`, `EUCLIDEAN_PROFILE_TAG` for an
/// A or B matrix priced on the Euclidean table. The profile returned has the
/// version [`GroupCommitPhaseParams::VERSION`] in every form.
///
/// # Errors
///
/// Returns an error when the input ends early. Returns
/// [`SerializationError::InvalidData`] for any other first byte, for an
/// unknown tag or a matrix role out of place, for a matrix that its SIS table
/// does not admit or whose coefficient bound is not its table's bound, for a
/// small-prime form whose prime, table key, rank or width the small-modulus
/// route does not admit, for a Euclidean form whose matrix encoding is not
/// the canonical one or whose matrices have a coefficient-`L∞` form, for a
/// profile that is not a valid frozen profile, and for a modulus profile
/// other than the modulus of `F`.
fn deserialize_profile<F: Field + CanonicalEncoding, R: Read>(
    mut reader: R,
) -> Result<GroupCommitPhaseParams, SerializationError> {
    fn read_u64<R: Read>(reader: &mut R) -> Result<u64, SerializationError> {
        u64::deserialize_with_mode(reader, Compress::No, Validate::Yes, &())
    }
    fn read_usize<R: Read>(reader: &mut R) -> Result<usize, SerializationError> {
        usize::try_from(read_u64(reader)?).map_err(|_| {
            SerializationError::InvalidData("committed-group integer exceeds usize".to_string())
        })
    }

    fn read_matrix_fields<R: Read>(
        reader: &mut R,
        expected_role: SisMatrixRole,
    ) -> Result<MatrixFields, SerializationError> {
        let modulus_tag =
            u8::deserialize_with_mode(&mut *reader, Compress::No, Validate::Yes, &())?;
        let policy_tag = u8::deserialize_with_mode(&mut *reader, Compress::No, Validate::Yes, &())?;
        let role_tag = u8::deserialize_with_mode(&mut *reader, Compress::No, Validate::Yes, &())?;
        let modulus_profile = SisModulusProfileId::from_tag(modulus_tag).ok_or_else(|| {
            SerializationError::InvalidData("unknown SIS modulus-profile tag".into())
        })?;
        let policy = SisSecurityPolicyId::from_tag(policy_tag).ok_or_else(|| {
            SerializationError::InvalidData("unknown SIS security-policy tag".into())
        })?;
        let role = SisMatrixRole::from_tag(role_tag)
            .ok_or_else(|| SerializationError::InvalidData("unknown SIS matrix-role tag".into()))?;
        if role != expected_role {
            return Err(SerializationError::InvalidData(
                "committed-group matrix role mismatch".into(),
            ));
        }
        let mut digest = [0u8; 32];
        reader.read_exact(&mut digest)?;
        let ring_dimension =
            u32::deserialize_with_mode(&mut *reader, Compress::No, Validate::Yes, &())? as usize;
        let output_rank = read_usize(reader)?;
        let input_width = read_usize(reader)?;
        let coeff_linf_bound =
            u128::deserialize_with_mode(&mut *reader, Compress::No, Validate::Yes, &())?;
        Ok((
            policy,
            SisTableDigest(digest),
            modulus_profile,
            output_rank,
            input_width,
            coeff_linf_bound,
            ring_dimension,
        ))
    }

    /// The A matrix, the outer digits and the B matrix of a coefficient-`L∞`
    /// form, A over the field or, with `has_small_prime`, modulo the prime
    /// that follows its coefficient bound.
    fn read_linf_matrices<R: Read>(
        reader: &mut R,
        has_small_prime: bool,
    ) -> Result<ProfileMatrices, SerializationError> {
        let (a_policy, a_digest, a_modulus, n_a, a_width, a_coeff_linf_bound, inner_ring_dimension) =
            read_matrix_fields(reader, SisMatrixRole::Inner)?;
        let inner_commit_matrix = if has_small_prime {
            let modulus =
                u32::deserialize_with_mode(&mut *reader, Compress::No, Validate::Yes, &())?;
            let prime = SmallCommitPrime::try_new(modulus)
                .map_err(|err| SerializationError::InvalidData(err.to_string()))?;
            let ring_dimension = u32::try_from(inner_ring_dimension).map_err(|_| {
                SerializationError::InvalidData(
                    "committed-group A ring dimension exceeds u32".into(),
                )
            })?;
            // The constructor refuses a key that is not its table's own row, a
            // prime, rank or width outside every admitted cell, and a build
            // without small-modulus groups.
            InnerCommitMatrixParams::try_new_small_modulus(
                SisTableKey {
                    policy: a_policy,
                    table_digest: a_digest,
                    modulus_profile: a_modulus,
                    role: SisMatrixRole::Inner,
                    ring_dimension,
                    coeff_linf_bound: a_coeff_linf_bound,
                },
                a_width,
                prime,
                n_a,
            )
            .map_err(|err| SerializationError::InvalidData(err.to_string()))?
        } else {
            InnerCommitMatrixParams::try_new(
                a_policy,
                a_digest,
                a_modulus,
                n_a,
                a_width,
                a_coeff_linf_bound,
                inner_ring_dimension,
            )
            .map_err(|err| SerializationError::InvalidData(err.to_string()))?
        };
        // `try_new` resolves a bound to its audited table row and stores that
        // row's bound, so only the row's own bound is a canonical encoding.
        if inner_commit_matrix.coeff_linf_bound() != Some(a_coeff_linf_bound) {
            return Err(SerializationError::InvalidData(
                "committed-group A coefficient bound is not its SIS table's bound".into(),
            ));
        }
        let log_basis_outer =
            u32::deserialize_with_mode(&mut *reader, Compress::No, Validate::Yes, &())?;
        let num_digits_outer = read_usize(reader)?;
        let (b_policy, b_digest, b_modulus, n_b, b_width, b_coeff_linf_bound, outer_ring_dimension) =
            read_matrix_fields(reader, SisMatrixRole::Outer)?;
        let outer_commit_matrix = OuterCommitMatrixParams::try_new(
            b_policy,
            b_digest,
            b_modulus,
            n_b,
            b_width,
            b_coeff_linf_bound,
            outer_ring_dimension,
        )
        .map_err(|err| SerializationError::InvalidData(err.to_string()))?;
        if outer_commit_matrix.security_key().priced_bound()
            != ScheduleSisBound::Linf(b_coeff_linf_bound)
        {
            return Err(SerializationError::InvalidData(
                "committed-group B coefficient bound is not its SIS table's bound".into(),
            ));
        }
        Ok((
            inner_commit_matrix,
            log_basis_outer,
            num_digits_outer,
            outer_commit_matrix,
        ))
    }

    /// The A matrix, the outer digits and the B matrix of the Euclidean
    /// form, each matrix re-audited. A profile with both matrices on
    /// coefficient-`L∞` keys has its own form and is refused here.
    #[cfg(feature = "projected-l2")]
    fn read_euclidean_matrices<R: Read>(
        reader: &mut R,
    ) -> Result<ProfileMatrices, SerializationError> {
        let inner: InnerCommitMatrixParams = euclidean::read(reader)?;
        inner
            .validate()
            .map_err(|err| SerializationError::InvalidData(err.to_string()))?;
        let log_basis_outer =
            u32::deserialize_with_mode(&mut *reader, Compress::No, Validate::Yes, &())?;
        let num_digits_outer = read_usize(reader)?;
        let outer: OuterCommitMatrixParams = euclidean::read(reader)?;
        outer
            .validate()
            .map_err(|err| SerializationError::InvalidData(err.to_string()))?;
        if inner.commit_modulus().small_prime().is_some() {
            return Err(SerializationError::InvalidData(
                "a small-modulus A matrix has no Euclidean profile form".into(),
            ));
        }
        if inner.sis_table_key().is_some() && !matches!(outer.security_key(), SisKey::L2(_)) {
            return Err(SerializationError::InvalidData(
                "a profile on coefficient-L-infinity keys has no Euclidean form".into(),
            ));
        }
        Ok((inner, log_basis_outer, num_digits_outer, outer))
    }

    enum Form {
        Linf {
            has_small_prime: bool,
        },
        #[cfg(feature = "projected-l2")]
        Euclidean,
    }

    let first_byte = u8::deserialize_with_mode(&mut reader, Compress::No, Validate::Yes, &())?;
    let form = match first_byte {
        GroupCommitPhaseParams::VERSION => Form::Linf {
            has_small_prime: false,
        },
        SMALL_PRIME_PROFILE_TAG => Form::Linf {
            has_small_prime: true,
        },
        #[cfg(feature = "projected-l2")]
        EUCLIDEAN_PROFILE_TAG => Form::Euclidean,
        _ => {
            return Err(SerializationError::InvalidData(format!(
                "unknown committed-group profile version {first_byte}"
            )));
        }
    };
    let version = GroupCommitPhaseParams::VERSION;
    let num_vars = read_usize(&mut reader)?;
    let num_polynomials = read_usize(&mut reader)?;
    let group = PolynomialGroupLayout::new(num_vars, num_polynomials);
    let num_live_ring_elements_per_claim = read_usize(&mut reader)?;
    let num_positions_per_block = read_usize(&mut reader)?;
    let num_live_blocks = read_usize(&mut reader)?;
    let outer_slice_count = CommitmentSliceCount::try_new(read_usize(&mut reader)?)
        .map_err(|err| SerializationError::InvalidData(err.to_string()))?;
    let log_basis_inner =
        u32::deserialize_with_mode(&mut reader, Compress::No, Validate::Yes, &())?;
    let num_digits_inner = read_usize(&mut reader)?;
    let (inner_commit_matrix, log_basis_outer, num_digits_outer, outer_commit_matrix) = match form {
        Form::Linf { has_small_prime } => read_linf_matrices(&mut reader, has_small_prime)?,
        #[cfg(feature = "projected-l2")]
        Form::Euclidean => read_euclidean_matrices(&mut reader)?,
    };

    let message_b_width = akita_params::CommitmentSliceGeometry::try_new(
        outer_slice_count,
        num_live_blocks,
        group.num_polynomials(),
        inner_commit_matrix.output_rank(),
        num_digits_outer,
        inner_commit_matrix.ring_dimension(),
        outer_commit_matrix.ring_dimension(),
    )
    .map_err(|err| SerializationError::InvalidData(err.to_string()))?
    .message_input_width();
    let blinding_cols = outer_commit_matrix
        .input_width()
        .checked_sub(message_b_width)
        .ok_or_else(|| {
            SerializationError::InvalidData(
                "committed-group B matrix width is smaller than message slice width".into(),
            )
        })?;

    let descriptor = GroupCommitPhaseParams {
        blinding_cols,
        version,
        group,

        blocks: akita_params::BlockGeometry::new(
            num_live_ring_elements_per_claim,
            num_positions_per_block,
            num_live_blocks,
        ),

        outer_slice_count,
        inner: akita_params::RoleParams::new(
            akita_params::GadgetDigits::new(log_basis_inner, num_digits_inner),
            inner_commit_matrix,
        ),
        outer: akita_params::RoleParams::new(
            akita_params::GadgetDigits::new(log_basis_outer, num_digits_outer),
            outer_commit_matrix,
        ),
    };
    let field_bits = F::MODULUS_BITS;
    descriptor
        .validate_frozen_precommit(field_bits)
        .map_err(|err| SerializationError::InvalidData(err.to_string()))?;
    check_exact_field_modulus::<F>(&descriptor)?;
    Ok(descriptor)
}

pub(super) fn check_group<F: Field + CanonicalEncoding + Valid>(
    profile: &GroupCommitPhaseParams,
    commitment: &Commitment<F>,
    kind: &CommittedGroupKind,
) -> Result<(), SerializationError> {
    profile
        .validate_frozen_precommit(F::MODULUS_BITS)
        .map_err(|err| SerializationError::InvalidData(err.to_string()))?;
    check_exact_field_modulus::<F>(profile)?;
    commitment.check()?;
    let expected_coeffs = match kind {
        CommittedGroupKind::Ordinary => profile
            .outer_compression_plan()
            .map_err(|error| SerializationError::InvalidData(error.to_string()))?
            .terminal_coefficients(),
        #[cfg(feature = "binary")]
        CommittedGroupKind::Binary(manifest) => {
            manifest
                .validate_carrier(profile)
                .map_err(|error| SerializationError::InvalidData(error.to_string()))?;
            manifest
                .payload_coefficients()
                .map_err(|error| SerializationError::InvalidData(error.to_string()))?
        }
    };
    if commitment.rows().coeff_len() != expected_coeffs {
        return Err(SerializationError::InvalidData(
            "committed-group rows do not match the frozen descriptor".to_string(),
        ));
    }
    Ok(())
}

/// Write the kind header, the profile and then the rows: the canonical group
/// encoding. Ordinary groups have no kind header.
fn write_group<F: Field + AkitaSerialize, W: Write>(
    profile: &GroupCommitPhaseParams,
    commitment: &Commitment<F>,
    kind: &CommittedGroupKind,
    mut writer: W,
    compress: Compress,
) -> Result<(), SerializationError> {
    match kind {
        CommittedGroupKind::Ordinary => {}
        #[cfg(feature = "binary")]
        CommittedGroupKind::Binary(manifest) => {
            let bytes = manifest.canonical_bytes();
            let len = u32::try_from(bytes.len()).map_err(|_| {
                SerializationError::InvalidData("binary commitment manifest exceeds u32".into())
            })?;
            255u8.serialize_with_mode(&mut writer, Compress::No)?;
            len.serialize_with_mode(&mut writer, Compress::No)?;
            writer.write_all(&bytes)?;
        }
    }
    serialize_profile(profile, &mut writer)?;
    commitment.serialize_with_mode(&mut writer, compress)
}

impl<F: Field + CanonicalEncoding + Valid + AkitaSerialize> CommittedGroup<F> {
    /// Check a group of any kind and compute its digest over the canonical
    /// uncompressed encoding.
    pub(super) fn with_kind(
        profile: GroupCommitPhaseParams,
        commitment: Commitment<F>,
        kind: CommittedGroupKind,
    ) -> Result<Self, SerializationError> {
        check_group(&profile, &commitment, &kind)?;
        let mut bytes = Vec::new();
        write_group(&profile, &commitment, &kind, &mut bytes, Compress::No)?;
        Ok(Self {
            profile,
            commitment,
            kind,
            digest: CommitmentDigest::of_canonical_bytes(&bytes),
        })
    }
}

impl<F: Field + CanonicalEncoding + Valid> Valid for CommittedGroup<F> {
    fn check(&self) -> Result<(), SerializationError> {
        check_group(&self.profile, &self.commitment, &self.kind)
    }
}

impl<F: Field + CanonicalEncoding + Valid + AkitaSerialize> AkitaSerialize for CommittedGroup<F> {
    fn serialize_with_mode<W: Write>(
        &self,
        writer: W,
        compress: Compress,
    ) -> Result<(), SerializationError> {
        self.check()?;
        write_group(
            &self.profile,
            &self.commitment,
            &self.kind,
            writer,
            compress,
        )
    }

    fn serialized_size(&self, compress: Compress) -> usize {
        // A checked group has an encodable profile.
        let Ok(form) = ProfileForm::of(&self.profile) else {
            return usize::MAX;
        };
        let ordinary_size = form.encoded_size() + self.commitment.serialized_size(compress);
        match &self.kind {
            CommittedGroupKind::Ordinary => ordinary_size,
            #[cfg(feature = "binary")]
            CommittedGroupKind::Binary(manifest) => {
                akita_error::checked::sum([ordinary_size, 5, manifest.canonical_bytes().len()])
                    .unwrap_or(usize::MAX)
            }
        }
    }
}

impl<F> AkitaDeserialize for CommittedGroup<F>
where
    F: Field + CanonicalEncoding + Valid + AkitaSerialize + AkitaDeserialize<Context = ()>,
{
    type Context = ();

    fn deserialize_with_mode<R: Read>(
        mut reader: R,
        compress: Compress,
        validate: Validate,
        _ctx: &(),
    ) -> Result<Self, SerializationError> {
        let (kind, descriptor) = deserialize_kind_and_profile::<F, _>(&mut reader)?;
        let num_coeffs = match &kind {
            CommittedGroupKind::Ordinary => descriptor
                .outer_compression_plan()
                .map_err(|error| SerializationError::InvalidData(error.to_string()))?
                .terminal_coefficients(),
            #[cfg(feature = "binary")]
            CommittedGroupKind::Binary(manifest) => {
                manifest
                    .validate_carrier(&descriptor)
                    .map_err(|error| SerializationError::InvalidData(error.to_string()))?;
                manifest
                    .payload_coefficients()
                    .map_err(|error| SerializationError::InvalidData(error.to_string()))?
            }
        };
        if num_coeffs > MAX_UNTRUSTED_COMMITMENT_COEFFICIENTS {
            return Err(SerializationError::InvalidData(format!(
                "committed-group coefficient count {num_coeffs} exceeds allocation cap \
                 {MAX_UNTRUSTED_COMMITMENT_COEFFICIENTS}"
            )));
        }
        // Binary manifests bind canonical base residues. Reducing an unchecked
        // residue here would accept several wire encodings of the same payload.
        #[cfg(feature = "binary")]
        let validate = match &kind {
            CommittedGroupKind::Binary(_) => Validate::Yes,
            CommittedGroupKind::Ordinary => validate,
        };
        let commitment =
            Commitment::deserialize_with_mode(&mut reader, compress, validate, &num_coeffs)?;
        // The group is checked and its digest computed from the decoded
        // value, whatever `validate` asks for.
        Self::with_kind(descriptor, commitment, kind)
    }
}

fn deserialize_kind_and_profile<F: Field + CanonicalEncoding, R: Read>(
    mut reader: R,
) -> Result<(CommittedGroupKind, GroupCommitPhaseParams), SerializationError> {
    let tag = u8::deserialize_with_mode(&mut reader, Compress::No, Validate::Yes, &())?;
    match tag {
        #[cfg(feature = "binary")]
        255 => {
            use crate::binary::{
                BinaryCommittedGroupManifest, MAX_BINARY_COMMITTED_MANIFEST_BYTES,
            };
            let len = u32::deserialize_with_mode(&mut reader, Compress::No, Validate::Yes, &())?;
            let len = usize::try_from(len).map_err(|_| {
                SerializationError::InvalidData(
                    "binary commitment manifest length exceeds usize".into(),
                )
            })?;
            if len > MAX_BINARY_COMMITTED_MANIFEST_BYTES {
                return Err(SerializationError::InvalidData(
                    "binary commitment manifest exceeds cap".into(),
                ));
            }
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(len).map_err(|_| {
                SerializationError::InvalidData(
                    "binary commitment manifest allocation failed".into(),
                )
            })?;
            bytes.resize(len, 0);
            reader.read_exact(&mut bytes)?;
            let manifest = BinaryCommittedGroupManifest::from_bytes(&bytes)?;
            let profile = deserialize_profile::<F, _>(&mut reader)?;
            Ok((CommittedGroupKind::Binary(manifest), profile))
        }
        _ => {
            let prefixed = std::io::Cursor::new([tag]).chain(reader);
            Ok((
                CommittedGroupKind::Ordinary,
                deserialize_profile::<F, _>(prefixed)?,
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use akita_params::sis::DEFAULT_SIS_SECURITY_POLICY;
    use akita_params::CommitmentSliceGeometry;
    use jolt_field::Prime64Offset59;

    type F = Prime64Offset59;

    const TEST_PRIME: u32 = 8_404_993;
    const INNER_RING_DIMENSION: u32 = 512;
    const INNER_COEFF_LINF_BOUND: u128 = 835_380;
    const INNER_RANK: usize = 4;
    /// With [`INNER_DIGITS`] this gives the inner width 4,096, the width of
    /// the rank cell that admits [`INNER_COEFF_LINF_BOUND`].
    const POSITIONS_PER_BLOCK: usize = 1_024;
    const INNER_DIGITS: usize = 4;
    /// Variables of one block of [`POSITIONS_PER_BLOCK`] ring elements of
    /// dimension [`INNER_RING_DIMENSION`].
    const GROUP_NUM_VARS: usize = 19;
    const OUTER_RING_DIMENSION: u32 = 64;
    const OUTER_LOG_BASIS: u32 = 3;

    /// Bytes of one matrix: three tags, the table digest, the ring dimension,
    /// the rank, the width and the coefficient bound.
    const MATRIX_SIZE: usize = 3 + 32 + 4 + 8 + 8 + 16;
    /// Version, group layout, block triple, slice count and inner digits.
    const INNER_MATRIX_OFFSET: usize = 1 + 2 * 8 + 3 * 8 + 8 + 4 + 8;
    const INNER_RANK_OFFSET: usize = INNER_MATRIX_OFFSET + 3 + 32 + 4;
    const PRIME_OFFSET: usize = INNER_MATRIX_OFFSET + MATRIX_SIZE;
    const FIELD_PROFILE_SIZE: usize = PRIME_OFFSET + 4 + 8 + MATRIX_SIZE;

    const FIELD_PROFILE_HEX: &str = concat!(
        "0413000000000000000100000000000000000400000000000000040000000000",
        "0001000000000000000100000000000000030000000400000000000000020201",
        "e5a6bf870b9209a9c510a2510ccb756ee5479d811e3aa9eb355acd42e9074779",
        "000200000400000000000000001000000000000034bf0c000000000000000000",
        "00000000030000000800000000000000020202e5a6bf870b9209a9c510a2510c",
        "cb756ee5479d811e3aa9eb355acd42e907477940000000010000000000000000",
        "0100000000000007000000000000000000000000000000",
    );

    fn inner_key() -> SisTableKey {
        SisTableKey {
            policy: DEFAULT_SIS_SECURITY_POLICY,
            table_digest: SisTableDigest::CURRENT,
            modulus_profile: SisModulusProfileId::Q64Offset59,
            role: SisMatrixRole::Inner,
            ring_dimension: INNER_RING_DIMENSION,
            coeff_linf_bound: INNER_COEFF_LINF_BOUND,
        }
    }

    fn test_prime() -> SmallCommitPrime {
        SmallCommitPrime::try_new(TEST_PRIME).expect("test prime")
    }

    /// One nv19 group over the 64-bit field around `inner`, with the outer
    /// digit depth of the test prime.
    fn profile_around(inner: InnerCommitMatrixParams) -> GroupCommitPhaseParams {
        profile_with(inner, |outer_width| {
            OuterCommitMatrixParams::try_new_with_min_rank(
                SisTableKey {
                    policy: DEFAULT_SIS_SECURITY_POLICY,
                    table_digest: SisTableDigest::CURRENT,
                    modulus_profile: SisModulusProfileId::Q64Offset59,
                    role: SisMatrixRole::Outer,
                    ring_dimension: OUTER_RING_DIMENSION,
                    coeff_linf_bound: 7,
                },
                outer_width,
            )
            .expect("audited B profile")
        })
    }

    /// [`profile_around`] with B built by `outer` over its input width.
    fn profile_with(
        inner: InnerCommitMatrixParams,
        outer: impl FnOnce(usize) -> OuterCommitMatrixParams,
    ) -> GroupCommitPhaseParams {
        let outer_digits = akita_params::GadgetDigits::new(
            OUTER_LOG_BASIS,
            akita_params::small_modulus_outer_depth(test_prime(), OUTER_LOG_BASIS),
        );
        let outer_width = CommitmentSliceGeometry::try_new(
            CommitmentSliceCount::ONE,
            1,
            1,
            inner.output_rank(),
            outer_digits.num_digits,
            inner.ring_dimension(),
            OUTER_RING_DIMENSION as usize,
        )
        .expect("slice geometry")
        .physical_input_width();
        let outer = outer(outer_width);
        GroupCommitPhaseParams {
            blinding_cols: 0,
            version: GroupCommitPhaseParams::VERSION,
            group: PolynomialGroupLayout::new(GROUP_NUM_VARS, 1),
            blocks: akita_params::BlockGeometry::new(POSITIONS_PER_BLOCK, POSITIONS_PER_BLOCK, 1),
            outer_slice_count: CommitmentSliceCount::ONE,
            inner: akita_params::RoleParams::new(
                akita_params::GadgetDigits::new(3, INNER_DIGITS),
                inner,
            ),
            outer: akita_params::RoleParams::new(outer_digits, outer),
        }
    }

    /// The group whose inner matrix is the field matrix of [`inner_key`].
    fn field_profile() -> GroupCommitPhaseParams {
        let key = inner_key();
        profile_around(
            InnerCommitMatrixParams::try_new(
                key.policy,
                key.table_digest,
                key.modulus_profile,
                INNER_RANK,
                POSITIONS_PER_BLOCK * INNER_DIGITS,
                key.coeff_linf_bound,
                key.ring_dimension as usize,
            )
            .expect("audited A profile"),
        )
    }

    /// The group whose inner matrix is the matrix of [`inner_key`] modulo the
    /// test prime, at the same rank and width as [`field_profile`].
    fn small_prime_profile() -> GroupCommitPhaseParams {
        profile_around(
            InnerCommitMatrixParams::try_new_small_modulus(
                inner_key(),
                POSITIONS_PER_BLOCK * INNER_DIGITS,
                test_prime(),
                INNER_RANK,
            )
            .expect("admitted small-modulus A profile"),
        )
    }

    fn profile_bytes(profile: &GroupCommitPhaseParams) -> Vec<u8> {
        let mut bytes = Vec::new();
        serialize_profile(profile, &mut bytes).expect("serialize profile");
        bytes
    }

    fn decode(bytes: &[u8]) -> Result<GroupCommitPhaseParams, SerializationError> {
        deserialize_profile::<F, _>(bytes)
    }

    /// The small-prime form of a field profile's bytes: the tag in the first
    /// byte and `modulus` after the inner matrix.
    fn small_prime_form(field_bytes: &[u8], modulus: u32) -> Vec<u8> {
        let mut bytes = vec![SMALL_PRIME_PROFILE_TAG];
        bytes.extend_from_slice(&field_bytes[1..PRIME_OFFSET]);
        bytes.extend_from_slice(&modulus.to_le_bytes());
        bytes.extend_from_slice(&field_bytes[PRIME_OFFSET..]);
        bytes
    }

    fn refusal(bytes: &[u8]) -> String {
        match decode(bytes) {
            Err(SerializationError::InvalidData(message)) => message,
            other => panic!("expected an invalid-data refusal, got {other:?}"),
        }
    }

    #[test]
    fn field_profile_bytes_are_version_led_and_carry_no_prime() {
        let profile = field_profile();
        let bytes = profile_bytes(&profile);
        assert_eq!(bytes[0], GroupCommitPhaseParams::VERSION);
        assert_ne!(bytes[0], SMALL_PRIME_PROFILE_TAG);
        assert_eq!(bytes.len(), FIELD_PROFILE_SIZE);
        assert_eq!(
            bytes[INNER_RANK_OFFSET..INNER_RANK_OFFSET + 8],
            (INNER_RANK as u64).to_le_bytes()
        );
        assert_eq!(
            bytes[PRIME_OFFSET..PRIME_OFFSET + 4],
            OUTER_LOG_BASIS.to_le_bytes()
        );
        let decoded = decode(&bytes).expect("decode field profile");
        assert_eq!(decoded, profile);
        assert_eq!(profile_bytes(&decoded), bytes);
    }

    /// The field profile's bytes, in every build.
    #[test]
    fn field_profile_bytes_are_pinned() {
        let hex = profile_bytes(&field_profile())
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        assert_eq!(hex, FIELD_PROFILE_HEX);
    }

    #[test]
    fn small_prime_form_decodes_to_the_small_prime_profile() {
        let bytes = small_prime_form(&profile_bytes(&field_profile()), TEST_PRIME);
        let decoded = decode(&bytes).expect("decode small-prime profile");
        assert_eq!(decoded, small_prime_profile());
        assert_eq!(decoded.version, GroupCommitPhaseParams::VERSION);
        assert_eq!(
            decoded
                .inner
                .matrix
                .commit_modulus()
                .small_prime()
                .map(SmallCommitPrime::modulus),
            Some(TEST_PRIME)
        );
        assert_eq!(profile_bytes(&decoded), bytes);
    }

    #[test]
    fn small_prime_profile_round_trips_and_differs_from_the_field_profile_by_its_prime() {
        let small = small_prime_profile();
        let field = field_profile();
        assert_ne!(small, field);
        let small_bytes = profile_bytes(&small);
        let field_bytes = profile_bytes(&field);
        assert_eq!(decode(&small_bytes).expect("decode"), small);
        assert_ne!(small_bytes, field_bytes);
        assert_eq!(small_bytes.len(), field_bytes.len() + SMALL_PRIME_SIZE);
        assert_eq!(small_bytes, small_prime_form(&field_bytes, TEST_PRIME));
        assert_eq!(decode(&field_bytes).expect("decode"), field);
    }

    #[test]
    fn small_prime_form_refuses_what_the_small_modulus_route_does_not_admit() {
        let field_bytes = profile_bytes(&field_profile());

        // A prime with a transform at the ring dimension and no rank cell.
        let message = refusal(&small_prime_form(&field_bytes, 8_380_417));
        let expected = "no admitted small-modulus cell";
        assert!(message.contains(expected), "{message}");

        // An odd composite and an even modulus.
        let message = refusal(&small_prime_form(&field_bytes, 8_404_995));
        let expected = "is not prime";
        assert!(message.contains(expected), "{message}");
        let message = refusal(&small_prime_form(&field_bytes, 8_404_994));
        let expected = "odd prime";
        assert!(message.contains(expected), "{message}");

        // A rank below the rank of the admitted cell.
        let mut low_rank = small_prime_form(&field_bytes, TEST_PRIME);
        low_rank[INNER_RANK_OFFSET..INNER_RANK_OFFSET + 8].copy_from_slice(&2u64.to_le_bytes());
        let message = refusal(&low_rank);
        let expected = "below the admitted rank";
        assert!(message.contains(expected), "{message}");

        // The tag without a prime, and the version byte before a prime.
        let mut tag_only = field_bytes.clone();
        tag_only[0] = SMALL_PRIME_PROFILE_TAG;
        assert!(decode(&tag_only).is_err());
        let mut version_led = small_prime_form(&field_bytes, TEST_PRIME);
        version_led[0] = GroupCommitPhaseParams::VERSION;
        assert!(decode(&version_led).is_err());

        // Input that ends at the tag, inside the prime, and after the prime.
        let complete = small_prime_form(&field_bytes, TEST_PRIME);
        for len in [1, PRIME_OFFSET, PRIME_OFFSET + 2, PRIME_OFFSET + 4] {
            assert!(decode(&complete[..len]).is_err(), "length {len}");
        }

        // A neighbour of the tag is no profile form.
        let mut unknown = complete;
        unknown[0] = SMALL_PRIME_PROFILE_TAG + 1;
        assert!(refusal(&unknown).contains("unknown committed-group profile version"));
    }

    #[test]
    fn small_prime_group_has_its_own_bytes_size_and_digest() {
        use crate::proof::RingVec;
        use jolt_field::Ring;

        let small_profile = small_prime_profile();
        let payload_coefficients = small_profile
            .outer_compression_plan()
            .expect("compression plan")
            .terminal_coefficients();
        let coefficients = (0..payload_coefficients)
            .map(|index| F::from_u64(index as u64 * 7 + 1))
            .collect::<Vec<_>>();
        let commitment = Commitment::new(RingVec::from_coeffs(coefficients));
        let small = CommittedGroup::new(small_profile, commitment.clone()).expect("small group");
        let field = CommittedGroup::new(field_profile(), commitment).expect("field group");

        let encode = |group: &CommittedGroup<F>| {
            let mut bytes = Vec::new();
            group
                .serialize_with_mode(&mut bytes, Compress::No)
                .expect("serialize committed group");
            bytes
        };
        let small_bytes = encode(&small);
        let field_bytes = encode(&field);
        assert_eq!(small_bytes.len(), small.serialized_size(Compress::No));
        assert_eq!(field_bytes.len(), field.serialized_size(Compress::No));
        assert_eq!(small_bytes.len(), field_bytes.len() + SMALL_PRIME_SIZE);
        assert_ne!(small_bytes, field_bytes);
        assert_ne!(small.digest(), field.digest());
        assert_eq!(
            *small.digest(),
            CommitmentDigest::of_canonical_bytes(&small_bytes)
        );

        let decoded = CommittedGroup::<F>::deserialize_with_mode(
            small_bytes.as_slice(),
            Compress::No,
            Validate::Yes,
            &(),
        )
        .expect("deserialize committed group");
        assert_eq!(decoded, small);
        assert_eq!(decoded.digest(), small.digest());
    }

    #[cfg(not(feature = "projected-l2"))]
    #[test]
    fn a_build_without_projected_l2_refuses_the_euclidean_tag() {
        let mut bytes = profile_bytes(&field_profile());
        bytes[0] = GroupCommitPhaseParams::VERSION | 0x40;
        assert!(refusal(&bytes).contains("unknown committed-group profile version"));
    }

    #[cfg(feature = "projected-l2")]
    mod euclidean_form {
        use super::*;
        use akita_params::sis::{
            sis_l2_table_key_for_collision_sq, PhysicalL2NormProofShape, SisL2TableDigest,
        };

        fn key(ring_dimension: u32, collision_l2_sq: u128) -> akita_params::sis::SisL2TableKey {
            sis_l2_table_key_for_collision_sq(
                DEFAULT_SIS_SECURITY_POLICY,
                SisL2TableDigest::CURRENT,
                SisModulusProfileId::Q64Offset59,
                ring_dimension,
                collision_l2_sq,
            )
            .expect("Euclidean table key")
        }

        /// A on a Euclidean key over the width of [`field_profile`]'s A.
        fn inner() -> InnerCommitMatrixParams {
            let width = POSITIONS_PER_BLOCK * INNER_DIGITS;
            InnerCommitMatrixParams::try_new_l2_with_min_rank(
                key(INNER_RING_DIMENSION, 1 << 40),
                width,
                1 << 30,
                PhysicalL2NormProofShape::Direct {
                    physical_response_len: width * INNER_RING_DIMENSION as usize,
                },
            )
            .expect("audited Euclidean A")
        }

        fn a_only() -> GroupCommitPhaseParams {
            profile_around(inner())
        }

        fn a_and_b() -> GroupCommitPhaseParams {
            profile_with(inner(), |outer_width| {
                OuterCommitMatrixParams::try_new_l2_with_min_rank(
                    key(OUTER_RING_DIMENSION, 1 << 30),
                    outer_width,
                )
                .expect("audited Euclidean B")
            })
        }

        fn assert_round_trips(profile: &GroupCommitPhaseParams) {
            let bytes = profile_bytes(profile);
            assert_eq!(bytes[0], EUCLIDEAN_PROFILE_TAG);
            let decoded = decode(&bytes).expect("decode Euclidean profile");
            assert_eq!(&decoded, profile);
            assert_eq!(profile_bytes(&decoded), bytes);
        }

        #[test]
        fn a_profile_with_a_euclidean_a_round_trips() {
            let profile = a_only();
            assert!(matches!(
                profile.outer.matrix.security_key(),
                akita_params::sis::SisKey::Linf(_)
            ));
            assert_round_trips(&profile);
        }

        #[test]
        fn a_group_with_euclidean_a_and_b_round_trips_with_its_size_and_digest() {
            use crate::proof::RingVec;
            use jolt_field::Ring;

            let profile = a_and_b();
            assert_round_trips(&profile);
            let payload_coefficients = profile
                .outer_compression_plan()
                .expect("compression plan")
                .terminal_coefficients();
            let coefficients = (0..payload_coefficients)
                .map(|index| F::from_u64(index as u64 * 5 + 3))
                .collect::<Vec<_>>();
            let group =
                CommittedGroup::new(profile, Commitment::new(RingVec::from_coeffs(coefficients)))
                    .expect("Euclidean group");
            let mut bytes = Vec::new();
            group
                .serialize_with_mode(&mut bytes, Compress::No)
                .expect("serialize committed group");
            assert_eq!(bytes.len(), group.serialized_size(Compress::No));
            assert_eq!(
                *group.digest(),
                CommitmentDigest::of_canonical_bytes(&bytes)
            );
            let decoded = CommittedGroup::<F>::deserialize_with_mode(
                bytes.as_slice(),
                Compress::No,
                Validate::Yes,
                &(),
            )
            .expect("deserialize committed group");
            assert_eq!(decoded, group);
        }

        /// A profile has one encoding: the Euclidean tag before two
        /// coefficient-`L∞` matrices, and a matrix encoding with bytes
        /// after its value, are refused.
        #[test]
        fn the_euclidean_form_refuses_a_second_encoding() {
            let field = field_profile();
            let mut linf = vec![EUCLIDEAN_PROFILE_TAG];
            linf.extend_from_slice(&profile_bytes(&field)[1..INNER_MATRIX_OFFSET]);
            let inner = euclidean::encode(&field.inner.matrix).expect("encode A");
            let outer = euclidean::encode(&field.outer.matrix).expect("encode B");
            euclidean::write(&mut linf, &inner).expect("write A");
            linf.extend_from_slice(&OUTER_LOG_BASIS.to_le_bytes());
            linf.extend_from_slice(&(field.outer.digits.num_digits as u64).to_le_bytes());
            euclidean::write(&mut linf, &outer).expect("write B");
            assert!(refusal(&linf).contains("has no Euclidean form"));

            let bytes = profile_bytes(&a_only());
            let len_at = INNER_MATRIX_OFFSET;
            let len = u32::from_le_bytes(bytes[len_at..len_at + 4].try_into().unwrap()) as usize;
            let mut padded = bytes[..len_at].to_vec();
            padded.extend_from_slice(&(len as u32 + 1).to_le_bytes());
            padded.extend_from_slice(&bytes[len_at + 4..len_at + 4 + len]);
            padded.push(0);
            padded.extend_from_slice(&bytes[len_at + 4 + len..]);
            assert!(refusal(&padded).contains("not canonical"));
        }
    }
}
