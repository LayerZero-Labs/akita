//! Prover operations for Akita ZK pad commit.

use akita_algebra::balanced_decompose_coefficients_pow2_i8_into_ct;
use akita_algebra::ring::cyclotomic::BalancedDecomposePow2Params;
use akita_algebra::{CanonicalEncoding, Field};
use akita_algebra::{CrtNttParamSet, CyclotomicCrtNtt};
use akita_constant_time::run_secret;
use akita_error::AkitaError;
use akita_types::zk::CompressedImage;
use akita_zk_common::pad_commit::*;
use alloc::boxed::Box;
use alloc::{vec, vec::Vec};
use jolt_transcript::ProverTranscript;
use jolt_transcript::Transcript as JoltTranscript;
use jolt_zk::masking::CommittedPads;
use jolt_zk::masking::{PadLayout, PadPayload, ZkError};
use rand_core::{CryptoRng, RngCore};
use spongefish::Encoding;
mod opening;
use akita_zk_common::pad_commit::matrix::{PadMatrixFixed, PadMatrixImpl};
pub use opening::*;
mod compression;
mod ntt;
pub use compression::compress_image;
pub(crate) use ntt::apply_ring_matrix;
pub use ntt::CrtNttCoordinates;
mod prepared;
pub use prepared::{apply_a_p, apply_l};
