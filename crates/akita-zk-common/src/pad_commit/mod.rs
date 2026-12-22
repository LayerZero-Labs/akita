//! Statistically hiding pad commitment (`A_p`), hidden cross-term row (`L`),
//! and 2-level negative-binary Ajtai compression (`ImageCompression` / `ImageCompressor`).
//!
//! Layout of the pad segment of `s` in commitment order:
//! - `dig(p_reg)`: balanced base-16 digits (`[-8, 7]`, 32 digits per claim scalar, ordered by base-field coordinate, stored contiguously and zero-padded to whole `R_{d_p}` ring columns).
//! - `const_ops`: for each scalar product operand pad in `layout.operand_pads`,
//!   32 stride-aligned `R_64` constant digit polynomials (`64 * 32 = 2048` cells,
//!   exact multiple of `d_p ∈ {128, 256, 512}`), so operand evaluation on the pad segment of `s` commutes with
//!   multiplication by `c`. Its coefficient at `X^r` vanishes for `1 <= r < 64`.
//! - `dig(g)`: balanced base-16 digits of the uniform zero-constant-term mask
//!   `g ∈ R_64` (`ct(g) = 0`, `64 * 32 = 2048` digits stored as 32 stride-aligned
//!   `R_64` digit planes so mask recomposition commutes with multiplication by `c`).
//! - `r_p`: uniform balanced base-16 LHL hiding blinding sized via
//!   [`akita_params::zk::blinding_cols_for`] with [`akita_params::zk::HiddenRows::StrideZero`]
//!   so the pad image `t_p` and the cross-term `L r_p` are jointly statistically hidden (`<= 2^-128`).

use akita_algebra::{
    tables::{q128_primes, Q128_NUM_PRIMES},
    CrtNttParamSet, CyclotomicCrtNtt,
};
use akita_algebra::{CanonicalEncoding, CyclotomicRing, Field};
use akita_error::AkitaError;
use akita_params::zk::{
    blinding_cols_for, AkitaZkL2Plan, DigitAlphabet, HiddenImage, HiddenRows, BLINDING_LOG_BASIS,
    MIN_RESIDUAL_SIGMA_BINDING_RANK,
};
use akita_params::{CompressionMapPlan, SisModulusProfileId};
use akita_types::zk::ImageCompression;
use akita_types::{AkitaExpandedSetup, AkitaSetupSeed};
use alloc::sync::Arc;
use alloc::{format, vec, vec::Vec};
use jolt_zk::masking::{PadIndex, PadLayout, PadPayload, ZkError};
use serde::{Deserialize, Serialize};
use spongefish::Encoding;

/// Challenge ring dimension for the zero-constant-term mask `g ∈ R_64` and cross-term `L`.
pub const CHALLENGE_RING_DIM: usize = 64;

/// Balanced radix-16 digits per claim scalar (32 for Q128 or two blocks of 16 for Q64).
pub const PAD_DIGITS_PER_FIELD_ELEMENT: usize = 32;

/// First-level binary compression ring dimension for `Q128Offset6A23801F`.
pub const COMPRESSION_D1: usize = 32;

/// Second-level (terminal) binary compression ring dimension for `Q128Offset6A23801F`.
pub const COMPRESSION_D2: usize = 16;

/// Terminal compressed commitment length in `Fp128` elements (`16 * 16 = 256` bytes).
pub const COMPRESSED_PAYLOAD_LEN: usize = COMPRESSION_D2;

mod adjoint;
pub use adjoint::{
    eval_ring_mat_transpose, eval_ring_mat_transpose_mle_le, eval_ring_mat_transpose_ntt,
    MatrixWeight, RingAdjointKernel,
};
mod commitment;
pub use commitment::AkitaZkPadCommitment;
mod compression;
pub(crate) use compression::compression_matrix_elements;
pub use compression::TwoLevelBinaryCompression;
#[doc(hidden)]
pub mod matrix;
pub use matrix::PreparedMatrix;
use matrix::{PadMatrixFixed, PadMatrixImpl};
mod setup;
pub use setup::{PadCommitmentParams, PadCommitmentSetup, PadSlotLocation};
