//! Field and matrix parameters shared by Whiteout setup, proving, and verification.

use akita_params::SisModulusProfileId;
use jolt_field::{
    CanonicalEncoding, Ext2, ExtField, Field, Prime128Offset6A23801F, Prime64Offset59,
};

mod sealed {
    pub trait Sealed {}
}

/// Certified base field, claim field, and commitment dimensions for Whiteout.
pub trait AkitaZkProfile: sealed::Sealed + Copy {
    type Setup<Pcs>;
    type Field: Field + CanonicalEncoding;
    type ExtField: ExtField<Self::Field>;
    const MODULUS_PROFILE: SisModulusProfileId;
    const MODULUS_U128: u128 = Self::MODULUS_PROFILE.modulus();
    const EXT_DEGREE: usize;
    const CRT_NUM_PRIMES: usize;
    const COMPRESSION_D1: usize;
    const COMPRESSION_D2: usize;
    const FIRST_MSG_RING_DIM: usize;
    const FIRST_MSG_SLICES: usize;
    const FIRST_MSG_RANK: usize = 2;
    const PAD_DIGITS_PER_BASE: usize = Self::MODULUS_PROFILE.field_bits().div_ceil(4) as usize;
}

/// Q128 commitments and base-field claims.
#[derive(Clone, Copy, Debug, Default)]
pub struct Q128Profile;
impl sealed::Sealed for Q128Profile {}
impl AkitaZkProfile for Q128Profile {
    type Setup<Pcs> = crate::backend::ProfileSetup<
        Self::Field,
        Self::ExtField,
        Pcs,
        128,
        32,
        16,
        6,
        { Self::FIRST_MSG_SLICES },
    >;
    type Field = Prime128Offset6A23801F;
    type ExtField = Prime128Offset6A23801F;
    const MODULUS_PROFILE: SisModulusProfileId = SisModulusProfileId::Q128Offset6A23801F;
    const EXT_DEGREE: usize = 1;
    const CRT_NUM_PRIMES: usize = 6;
    const COMPRESSION_D1: usize = 32;
    const COMPRESSION_D2: usize = 16;
    const FIRST_MSG_RING_DIM: usize = 128;
    const FIRST_MSG_SLICES: usize = 8;
}

/// Q64 commitments and quadratic-extension claims.
#[derive(Clone, Copy, Debug, Default)]
pub struct Q64Ext2Profile;
impl sealed::Sealed for Q64Ext2Profile {}
impl AkitaZkProfile for Q64Ext2Profile {
    type Setup<Pcs> = crate::backend::ProfileSetup<
        Self::Field,
        Self::ExtField,
        Pcs,
        64,
        64,
        32,
        4,
        { Self::FIRST_MSG_SLICES },
    >;
    type Field = Prime64Offset59;
    type ExtField = Ext2<Prime64Offset59>;
    const MODULUS_PROFILE: SisModulusProfileId = SisModulusProfileId::Q64Offset59;
    const EXT_DEGREE: usize = 2;
    const CRT_NUM_PRIMES: usize = 4;
    const COMPRESSION_D1: usize = 64;
    const COMPRESSION_D2: usize = 32;
    const FIRST_MSG_RING_DIM: usize = 64;
    const FIRST_MSG_SLICES: usize = 8;
}
