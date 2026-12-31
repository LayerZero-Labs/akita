//! Extension seam: projected L2 norm check (#538). The families of the
//! projected-L2 schedule set ([`super::ScheduleArtifactSet::ProjectedL2`]) and
//! the level-by-level shapes their rows replay.
//!
//! The every-level search, a heuristic one, does not yet plan these rows as
//! small as these shapes, so each row is planned by replaying its shape
//! through the planner and its audit
//! ([`crate::find_schedule_replaying`]) under its family's policy: every
//! replayed fold takes its projected-L2 form, and the terminal follows the
//! last replayed level on `d_A = 64`. The tables are the one copy of these
//! shapes; the set's artifacts are what the end-to-end tests prove.

use super::{explicit_precommitted_group, no_grouped_requests, GeneratedFamily, ReplayedRow};
use crate::{ProjectedL2Replay, ReplayLevel, ReplayOpening, ReplayRoot};
use akita_config::proof_optimized::projected_l2::{
    Fp128DenseProjectedL2, Fp128OneHotProjectedL2, Fp64DenseProjectedL2,
};
use akita_config::{policy_of, CommitmentConfig};
use akita_params::{
    ChallengeFilter, ChunkedWitnessCfg, CommitmentPayloadMode, CommitmentRingDims,
    PolynomialGroupLayout, ProjectedResponseDigits,
};
use std::any::TypeId;
use ChallengeFilter::{Certified, Unfiltered};
use CommitmentPayloadMode::{Compressed, Raw};
use ProjectedResponseDigits::Direct;
use ReplayOpening::{CoefficientPacking as Packed, EvaluationTrace as Trace};

/// `d_A`, `d_B` and `d_D`.
const fn rings_of(inner: usize, outer: usize, opening: usize) -> CommitmentRingDims {
    CommitmentRingDims {
        inner,
        outer,
        opening,
    }
}

/// One replayed level: its opening radix, response digits, rings, positions
/// per block, opening, filter and payload.
const fn level_on(
    log_basis_open: u32,
    response_digits: ProjectedResponseDigits,
    dimensions: CommitmentRingDims,
    positions_per_block: usize,
    opening: ReplayOpening,
    challenge_filter: ChallengeFilter,
    payload_mode: CommitmentPayloadMode,
) -> ReplayLevel {
    ReplayLevel {
        log_basis_open,
        log_basis_inner: None,
        response_digits: Some(response_digits),
        dimensions,
        positions_per_block: Some(positions_per_block),
        opening,
        challenge_filter: Some(challenge_filter),
        payload_mode,
    }
}

const fn digit_norm(fold_digits: usize, log_basis: u32) -> ProjectedResponseDigits {
    ProjectedResponseDigits::DigitNorm {
        fold_digits,
        log_basis,
    }
}

/// The 128-bit dense shape at `2^26`, from the root: a packed projected-L2
/// root over 4 B slices, inner radix `2^8`, four response digits of radix
/// `2^5`. Its row's family is
/// [`Fp128DenseProjectedL2`], and its bytes and setup are in the set's
/// snapshot (`artifacts/schedule-catalog-projected-l2.tsv`).
pub const DENSE_LEVELS: [ReplayLevel; 6] = [
    ReplayLevel {
        log_basis_inner: Some(8),
        ..level_on(
            4,
            digit_norm(4, 5),
            rings_of(512, 128, 128),
            256,
            Packed(128),
            Certified,
            Compressed,
        )
    },
    level_on(
        5,
        digit_norm(2, 5),
        rings_of(64, 64, 32),
        4096,
        Packed(64),
        Unfiltered,
        Compressed,
    ),
    level_on(
        5,
        digit_norm(2, 5),
        rings_of(64, 32, 32),
        1024,
        Trace,
        Certified,
        Compressed,
    ),
    level_on(
        5,
        digit_norm(2, 5),
        rings_of(64, 32, 32),
        512,
        Trace,
        Certified,
        Compressed,
    ),
    level_on(
        4,
        digit_norm(2, 5),
        rings_of(64, 32, 32),
        512,
        Trace,
        Certified,
        Compressed,
    ),
    level_on(
        8,
        Direct,
        rings_of(128, 32, 32),
        256,
        Trace,
        Unfiltered,
        Raw,
    ),
];

/// The 128-bit one-hot shape at `2^30`, from the root: a packed `Direct`
/// projected-L2 root over 512 blocks and 2 B slices, whose stored unit
/// source bound holds its response cells at `512·31 = 15,872`. Its row's
/// family is [`Fp128OneHotProjectedL2`], and its bytes and setup are in the
/// set's snapshot.
pub const ONE_HOT_LEVELS: [ReplayLevel; 5] = [
    level_on(
        5,
        Direct,
        rings_of(256, 128, 128),
        8192,
        Packed(128),
        Certified,
        Compressed,
    ),
    level_on(
        5,
        digit_norm(2, 6),
        rings_of(128, 32, 32),
        2048,
        Packed(128),
        Unfiltered,
        Compressed,
    ),
    level_on(
        5,
        digit_norm(2, 5),
        rings_of(128, 32, 32),
        512,
        Trace,
        Certified,
        Compressed,
    ),
    level_on(
        4,
        digit_norm(2, 5),
        rings_of(64, 32, 32),
        512,
        Trace,
        Certified,
        Compressed,
    ),
    level_on(8, Direct, rings_of(64, 32, 32), 512, Trace, Certified, Raw),
];

/// The 64-bit dense shape at `2^26` from fold 1, after the root its policy
/// plans without a placement ([`ReplayRoot::PolicyRoot`]). Its row's family
/// is [`Fp64DenseProjectedL2`], and its bytes and setup are in the set's
/// snapshot.
pub const FP64_DENSE_LEVELS: [ReplayLevel; 6] = [
    level_on(
        4,
        digit_norm(2, 5),
        rings_of(512, 256, 64),
        1024,
        Packed(128),
        Unfiltered,
        Compressed,
    ),
    level_on(
        4,
        digit_norm(2, 4),
        rings_of(256, 64, 64),
        512,
        Packed(128),
        Certified,
        Compressed,
    ),
    level_on(
        5,
        digit_norm(2, 5),
        rings_of(128, 64, 64),
        512,
        Trace,
        Certified,
        Compressed,
    ),
    level_on(
        6,
        digit_norm(2, 5),
        rings_of(64, 32, 32),
        512,
        Trace,
        Certified,
        Raw,
    ),
    level_on(
        6,
        digit_norm(2, 5),
        rings_of(64, 32, 32),
        256,
        Trace,
        Certified,
        Raw,
    ),
    level_on(
        6,
        digit_norm(2, 5),
        rings_of(64, 32, 32),
        256,
        Trace,
        Certified,
        Raw,
    ),
];

/// The replay of `levels` after `root`, the terminal on `d_A = 64`.
const fn replay(root: ReplayRoot, levels: &'static [ReplayLevel]) -> ProjectedL2Replay<'static> {
    ProjectedL2Replay {
        root,
        levels,
        terminal_ring_dimension: Some(64),
    }
}

/// The replay of [`DENSE_LEVELS`] from the root.
pub const DENSE_REPLAY: ProjectedL2Replay<'static> = replay(ReplayRoot::Replayed, &DENSE_LEVELS);

/// The replay of [`ONE_HOT_LEVELS`] from the root.
pub const ONE_HOT_REPLAY: ProjectedL2Replay<'static> =
    replay(ReplayRoot::Replayed, &ONE_HOT_LEVELS);

/// The replay of [`FP64_DENSE_LEVELS`] after the policy's root.
pub const FP64_DENSE_REPLAY: ProjectedL2Replay<'static> =
    replay(ReplayRoot::PolicyRoot, &FP64_DENSE_LEVELS);

const DENSE_KEY: PolynomialGroupLayout = PolynomialGroupLayout::singleton(26);
const ONE_HOT_KEY: PolynomialGroupLayout = PolynomialGroupLayout::singleton(30);

const DENSE_ROWS: &[ReplayedRow] = &[ReplayedRow {
    key: DENSE_KEY,
    replay: DENSE_REPLAY,
}];

const ONE_HOT_ROWS: &[ReplayedRow] = &[ReplayedRow {
    key: ONE_HOT_KEY,
    replay: ONE_HOT_REPLAY,
}];

const FP64_DENSE_ROWS: &[ReplayedRow] = &[ReplayedRow {
    key: DENSE_KEY,
    replay: FP64_DENSE_REPLAY,
}];

/// Every family of the projected-L2 schedule set, each row replayed. Each is
/// generated without `dev-protocol`, priced for the current wire format.
pub const PROJECTED_L2_GENERATED_FAMILIES: &[GeneratedFamily] = &[
    family_row!(
        &[DENSE_KEY],
        Fp128DenseProjectedL2,
        no_grouped_requests,
        ChunkedWitnessCfg::default_non_chunked(),
        replayed_rows = DENSE_ROWS
    ),
    family_row!(
        &[ONE_HOT_KEY],
        Fp128OneHotProjectedL2,
        no_grouped_requests,
        ChunkedWitnessCfg::default_non_chunked(),
        replayed_rows = ONE_HOT_ROWS
    ),
    family_row!(
        &[DENSE_KEY],
        Fp64DenseProjectedL2,
        no_grouped_requests,
        ChunkedWitnessCfg::default_non_chunked(),
        replayed_rows = FP64_DENSE_ROWS
    ),
];
