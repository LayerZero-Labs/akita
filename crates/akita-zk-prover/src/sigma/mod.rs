//! Prover operations for Akita ZK sigma.

use crate::error::AkitaZkProverError;
use crate::gaussian::rej1_decide_with_stats_ct;
use crate::pad_commit::{apply_ring_matrix, PadOpening, PreparedCompression, ProverPad};
use akita_algebra::{CanonicalEncoding, CyclotomicRing, Field};
use akita_challenges::sample_challenge_ct;
use akita_challenges::SparseChallenge;
use akita_error::AkitaError;
use akita_types::zk::ImageCompressor;
use akita_zk_common::pad_commit::PAD_DIGITS_PER_FIELD_ELEMENT;
use akita_zk_common::pad_commit::{PadCommitmentSetup, PadSlotLocation, CHALLENGE_RING_DIM};
use akita_zk_common::sigma::residual::matrix::{ResidualMatrixFixed, ResidualMatrixImpl};
use akita_zk_common::sigma::*;
use alloc::{format, vec, vec::Vec};
use jolt_transcript::FieldTranscript;
use jolt_transcript::{ChallengeCodec, ProverTranscript};
use jolt_zk::masking::{PadIndex, ResidualRelation, ZkError};
use rand_core::{CryptoRng, RngCore};
use spongefish::Encoding;
use zeroize::Zeroizing;
mod residual;
pub use residual::{ProverResidual, ResidualWitness};
pub(crate) mod ring;
use ring::add_unreduced_r64_poly_mul;
pub use ring::{encode_negative_binary_bit_major, mul_r64_challenge_on_rd_i8};
mod quadratic;
use quadratic::eval_lambda_tot_r64;
pub(crate) use quadratic::{eval_pair_xy_r64, eval_residual_mle_r64_i32, PadRingValues};
mod prover;
#[doc(hidden)]
pub use prover::apply_linear_map_n_i32;
pub use prover::{
    prove_sigma, prove_sigma_transport, SigmaProverOutput, SigmaTimings, TransportSigmaProverOutput,
};
