//! Extension seam: projected L2 norm check (#538). The families of the
//! projected-L2 schedule set ([`super::ScheduleArtifactSet::ProjectedL2`]) and
//! the level-by-level shapes their rows replay.
//!
//! The every-level search does not yet finish at these sizes, so each row is
//! planned by replaying its shape through the planner and its audit
//! ([`crate::find_schedule_replaying`]): every fold takes the replayed
//! projected-L2 form, at the family's policy, and the terminal follows the
//! last replayed level on `d_A = 64`. The tables are the one copy of these
//! shapes; the end-to-end tests that prove them read them from here.

use super::{explicit_precommitted_group, no_grouped_requests, GeneratedFamily, ReplayedRow};
use crate::{ProjectedL2Replay, ReplayLevel, ReplayOpening, ReplayRoot};
use akita_config::proof_optimized::projected_l2::{Fp128DenseProjectedL2, Fp128OneHotProjectedL2};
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

/// `d_A = d_A`, `d_B = d_D = 32`.
const fn rings(d_a: usize) -> CommitmentRingDims {
    CommitmentRingDims {
        inner: d_a,
        outer: 32,
        opening: 32,
    }
}

/// One replayed level: its opening radix, response digits, ring dimension
/// of A, positions per block, opening, filter and payload.
const fn level(
    log_basis_open: u32,
    response_digits: ProjectedResponseDigits,
    d_a: usize,
    positions_per_block: usize,
    opening: ReplayOpening,
    challenge_filter: ChallengeFilter,
    payload_mode: CommitmentPayloadMode,
) -> ReplayLevel {
    ReplayLevel {
        log_basis_open,
        log_basis_inner: None,
        response_digits,
        dimensions: rings(d_a),
        positions_per_block: Some(positions_per_block),
        opening,
        challenge_filter,
        payload_mode,
    }
}

const fn digit_norm(fold_digits: usize, log_basis: u32) -> ProjectedResponseDigits {
    ProjectedResponseDigits::DigitNorm {
        fold_digits,
        log_basis,
    }
}

/// The 128-bit dense schedule at `2^26`: a packed root of four response
/// digits, a packed fold 1, two evaluation-trace folds, a `Direct` fold 4
/// opened at `2^8`, and a fold 5 that lengthens the witness before the
/// terminal.
pub const DENSE_LEVELS: [ReplayLevel; 6] = [
    ReplayLevel {
        log_basis_inner: Some(16),
        ..level(
            5,
            digit_norm(4, 6),
            128,
            2048,
            Packed(128),
            Certified,
            Compressed,
        )
    },
    level(
        5,
        digit_norm(2, 6),
        64,
        4096,
        Packed(64),
        Unfiltered,
        Compressed,
    ),
    level(5, digit_norm(2, 5), 64, 1024, Trace, Certified, Compressed),
    level(5, digit_norm(2, 5), 64, 512, Trace, Certified, Compressed),
    level(8, Direct, 64, 512, Trace, Certified, Raw),
    level(4, digit_norm(2, 6), 64, 256, Trace, Certified, Raw),
];

/// The 128-bit one-hot schedule at `2^30`: a packed `Direct` root, a packed
/// fold 1, two evaluation-trace folds and a `Direct` fold 4 opened at `2^8`,
/// whose witness the terminal reads.
pub const ONE_HOT_LEVELS: [ReplayLevel; 5] = [
    level(4, Direct, 128, 32768, Packed(128), Certified, Compressed),
    level(
        5,
        digit_norm(2, 5),
        128,
        2048,
        Packed(128),
        Unfiltered,
        Compressed,
    ),
    level(5, digit_norm(2, 5), 128, 512, Trace, Certified, Compressed),
    level(4, digit_norm(2, 5), 64, 512, Trace, Certified, Compressed),
    level(8, Direct, 64, 512, Trace, Certified, Raw),
];

/// The replay of `levels` from the root, the terminal on `d_A = 64`.
const fn replay(levels: &'static [ReplayLevel]) -> ProjectedL2Replay<'static> {
    ProjectedL2Replay {
        root: ReplayRoot::Replayed,
        levels,
        terminal_ring_dimension: Some(64),
    }
}

/// The replay of [`DENSE_LEVELS`].
pub const DENSE_REPLAY: ProjectedL2Replay<'static> = replay(&DENSE_LEVELS);

/// The replay of [`ONE_HOT_LEVELS`].
pub const ONE_HOT_REPLAY: ProjectedL2Replay<'static> = replay(&ONE_HOT_LEVELS);

const DENSE_KEY: PolynomialGroupLayout = PolynomialGroupLayout::singleton(26);
const ONE_HOT_KEY: PolynomialGroupLayout = PolynomialGroupLayout::singleton(30);

const DENSE_ROWS: &[ReplayedRow] = &[ReplayedRow {
    key: DENSE_KEY,
    replay: DENSE_REPLAY,
    pinned_root: None,
}];

const ONE_HOT_ROWS: &[ReplayedRow] = &[ReplayedRow {
    key: ONE_HOT_KEY,
    replay: ONE_HOT_REPLAY,
    pinned_root: None,
}];

/// Every family of the projected-L2 schedule set, each row replayed. Each
/// is generated without `dev-protocol`, priced for the current wire format.
/// A family enters the set with its replay table; the 64-bit dense family
/// ([`akita_config::proof_optimized::projected_l2::Fp64DenseProjectedL2`])
/// has none yet.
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
];
