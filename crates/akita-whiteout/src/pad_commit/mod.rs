//! Statistically hiding pad commitment (`A_p`), hidden cross-term row (`L`),
//! and 2-level negative-binary Ajtai compression (`ImageCompression` / `ImageCompressor`).
//!
//! Layout of the pad commitment witness vector `s_p = (dig(p_reg) || const_ops || dig(g) || r_p)`:
//! - `dig(p_reg)`: balanced base-16 digits (`[-8, 7]`, 32 digits per regular `Fp128`
//!   pad scalar, stored contiguously and zero-padded to whole `R_{d_p}` ring columns).
//! - `const_ops`: for each scalar product operand pad in `layout.operand_pads`,
//!   32 stride-aligned `R_64` constant digit polynomials (`64 * 32 = 2048` cells,
//!   exact multiple of `d_p ∈ {128, 256, 512}`), so `P_x(c(Y^s) · s_p) = c(X) · P_x(s_p)`
//!   and `ct(X^{-r} P_x(s_p)) = 0` for `1 <= r < 64`.
//! - `dig(g)`: balanced base-16 digits of the uniform zero-constant-term mask
//!   `g ∈ R_64` (`ct(g) = 0`, `64 * 32 = 2048` digits stored as 32 stride-aligned
//!   `R_64` digit planes so `g(c(Y^s) · s_p) = c(X) · g(s_p)` in `R_64`).
//! - `r_p`: uniform balanced base-16 LHL hiding salt sized via
//!   [`akita_params::whiteout::hiding_randomness_columns`] with [`HiddenRows::StrideZero`]
//!   so `(A_p s_p, L r_p)` is jointly statistically hidden (`<= 2^-128`).

#[cfg(feature = "prover")]
use akita_algebra::balanced_decompose_coefficients_pow2_i8_into_ct;
#[cfg(feature = "prover")]
use akita_algebra::ring::cyclotomic::BalancedDecomposePow2Params;
use akita_algebra::{
    tables::{q128_primes, Q128_NUM_PRIMES},
    CanonicalEncoding, CrtNttParamSet, CyclotomicCrtNtt, CyclotomicRing, Field,
};
#[cfg(feature = "prover")]
use akita_constant_time::run_secret;
use akita_error::AkitaError;
use akita_params::whiteout::{
    hiding_randomness_columns, DigitAlphabet, HiddenImage, HiddenRows, WhiteoutL2Plan,
    MIN_RESIDUAL_SIGMA_BINDING_RANK, RESIDUAL_RANDOMNESS_LOG_BASIS,
};
use akita_params::{CompressionMapPlan, SisModulusProfileId};
use akita_types::zk::{CompressedImage, ImageCompression, ImageCompressor};
#[cfg(feature = "prover")]
use alloc::boxed::Box;
use alloc::{format, vec, vec::Vec};
#[cfg(feature = "prover")]
use jolt_transcript::ProverTranscript;
use jolt_transcript::Transcript as JoltTranscript;
use jolt_transcript::VerifierTranscript;
#[cfg(feature = "prover")]
use jolt_zk::masking::CommittedPads;
use jolt_zk::masking::{CommittedPadsView, PadIndex, PadLayout, PadPayload, ZkError};
#[cfg(feature = "prover")]
use rand_core::{CryptoRng, RngCore};
use serde::{Deserialize, Serialize};
use shake::digest::{ExtendableOutput, Update, XofReader};
use shake::Shake256;
use spongefish::Encoding;

/// Challenge ring dimension for the zero-constant-term mask `g ∈ R_64` and cross-term `L`.
pub const CHALLENGE_RING_DIM: usize = 64;

/// Balanced base-16 digits per 128-bit field element (`16^32 = 2^128 > q`).
pub const PAD_DIGITS_PER_SCALAR: usize = 32;

/// First-level binary compression ring dimension for `Q128Offset6A23801F`.
pub const COMPRESSION_D1: usize = 32;

/// Second-level (terminal) binary compression ring dimension for `Q128Offset6A23801F`.
pub const COMPRESSION_D2: usize = 16;

/// Terminal compressed commitment length in `Fp128` elements (`16 * 16 = 256` bytes).
pub const COMPRESSED_PAYLOAD_LEN: usize = COMPRESSION_D2;

/// Domain tag for deterministic derivation of `A_p` and `A_{p,extra}`.
const PAD_MATRIX_DOMAIN_TAG: &[u8] = b"akita.whiteout.pad_matrix.v1";
/// Deterministically sample `count` uniform field elements from a SHAKE256 XOF
/// reader via unbiased rejection sampling.
fn sample_uniform_fields_xof<F: Field + CanonicalEncoding>(
    reader: &mut impl XofReader,
    count: usize,
) -> Result<Vec<F>, AkitaError> {
    let modulus = (-F::one())
        .to_u128_checked()
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| AkitaError::InvalidSetup("field modulus exceeds u128".into()))?;
    let mut out = Vec::with_capacity(count);
    let mut buf = [0u8; 16];
    while out.len() < count {
        reader.read(&mut buf);
        let raw = u128::from_le_bytes(buf);
        if raw < modulus {
            let elem = F::from_u128_reduced(raw);
            out.push(elem);
        }
    }
    Ok(out)
}

mod compression;
pub use compression::TwoLevelBinaryCompression;
mod setup;
pub use setup::{PadCommitmentParams, PadCommitmentSetup, PadSlotLocation};
mod adjoint;
pub(crate) use adjoint::{eval_ring_mat_transpose_mle_le, eval_ring_mat_transpose_ntt};
mod matrix;
#[cfg(feature = "prover")]
pub(crate) use matrix::{apply_ring_matrix, prepare_ring_matrix};
use matrix::{PadMatrixFixed, PadMatrixImpl};
mod opening;
#[cfg(feature = "prover")]
pub use opening::{
    commit_pad_payload, commit_pads, CommittedPadOutput, CommittedPadPayloadOutput, PadOpening,
};
pub use opening::{receive_pad_commitment, receive_pad_payload, WhiteoutPadCommitment};
#[cfg(all(test, feature = "prover"))]
mod tests;
