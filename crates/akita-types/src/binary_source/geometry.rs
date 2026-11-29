//! Column geometry of the single-group P128 binary root.
//!
//! A geometry is the column count `C` of the binary index map for `N` carriers;
//! it fixes `m = N / (4C)` ring rows of the q24 matrix A. Two catalog
//! identities exist so that both can be planned, proved and compared:
//!
//! - [`BinaryRootColumnPolicy::LEGACY`] (`Fixed(256)`, label `c256`): `C = 256`
//!   at every size, hence `m = N / 1024` (up to `m = 65536` at `N = 2^26`).
//!   Proof bytes and catalog rows of the c256 geometry are unchanged. Other
//!   fixed counts (`c512`, `c1024`) exist for measurements.
//! - [`BinaryRootColumnPolicy::WideColumnsV1`]: `C = max(256, N / 2^15)` up to
//!   `C = 1024`, hence `m = min(N / 1024, 8192)` up to `N = 2^25`, then
//!   `m = N / 4096`: 16384, 32768 and 65536 at `N = 2^26, 2^27, 2^28`, and
//!   up to `m = 2^20` at `N = 2^32`. Sizes up to `2^23` carriers keep the
//!   legacy layout.
//!
//! A column of `m` ring rows is split into A blocks of `a_block_rows` rows
//! and the same A is applied to every block
//! (`specs/binary-source-block-rows.md`). The default is one block up to
//! `m = 65536` and blocks of 65536 rows above it. Any split other than one
//! block per column is admitted only for the evidenced geometries of
//! [`BINARY_EVIDENCED_A_BLOCKS`] (default blocks at `2^29..2^32` and a few
//! narrower planner candidates), for the evidenced identity only
//! ([`admit_large_root_identity`]).
//!
//! Each policy has a dense counterpart with the same column rule whose root
//! lanes are stored in interleaved runs ([`RootLaneLayout::InterleavedRuns`])
//! from [`BINARY_DENSE_LANES_MIN_LOG_CARRIERS`] carriers on: `c{C}-dense` and
//! `wide-c-dense-v1`. Below that size the native-root suffix search admits no
//! first fold for the smaller interleaved witness, so a dense policy keeps the
//! padded-stride layout there. The layout is part of the source descriptor,
//! so a dense geometry at or above the threshold is a distinct transcript
//! identity, and every dense label is a distinct catalog identity.
//!
//! [`BinaryRootColumnPolicy::admit`] checks a geometry against the certified
//! envelope (`specs/binary-source-wide-columns.md`): the certified q24 widths,
//! the evidenced A blocks, integer carry lifts, the column-challenge work and
//! the honest response tail. It is planning admission; the security argument
//! lives in that spec and in the wide-column analysis, not in this function.
//!
//! Above [`BINARY_ROOT_ANY_IDENTITY_MAX_LOG_CARRIERS`], and for every source
//! of several A blocks, only the identity with security evidence is admitted:
//! `wide-c-v1` columns ([`BinaryRootColumnPolicy::columns`]) and one P128
//! polynomial with a word claim, no prime planes and no ordinary group, on
//! padded-stride lanes ([`admit_large_root_identity`], checked by every root
//! witness plan). Every source descriptor admits its A blocks
//! ([`BinaryIndexMap::admit_a_blocks`]).

use super::{
    binary_projection_max_bytes, BinaryEvaluationBounds, BinaryIndexMap, BinaryResidualBounds,
    BinarySourceDescriptor, RootLaneLayout, BINARY_A_BLOCK_RING_ROWS, BINARY_A_MIN_BLOCK_RING_ROWS,
    BINARY_EVIDENCED_A_BLOCKS, BINARY_RESPONSE_INTERVAL,
};
use akita_challenges::FoldChallengeDistribution;
use akita_error::{checked, AkitaError};
use akita_params::binary_setup::{BinaryFieldProfile, BINARY_SETUP_P};
use akita_params::GrindingRun;

/// Smallest and largest carrier counts (`log2 N`) of the planned binary roots.
/// Up to `2^28` a column is one A block of at most 65536 ring rows; above it
/// A is applied per block (`specs/binary-source-block-rows.md`), with eleven
/// parity carry digits at `2^29..2^31`, twelve at `2^32`, and thirteen-byte
/// projections. `2^32` carriers is the largest size with security evidence.
pub const BINARY_ROOT_LOG_CARRIERS: (usize, usize) = (18, 32);
/// Largest carrier count (`log2 N`) admitted for every column policy, claim
/// shape and field profile. The larger roots of [`BINARY_ROOT_LOG_CARRIERS`]
/// (`2^27..2^32`) are admitted only for the identity their security evidence
/// covers (`specs/evidence/binary-source-wide-columns/` and
/// `specs/evidence/binary-source-block-rows/`): `wide-c-v1` with one P128
/// binary polynomial and a word claim ([`admit_large_root_identity`]).
pub const BINARY_ROOT_ANY_IDENTITY_MAX_LOG_CARRIERS: usize = 26;
/// Ring rows the wide-column policy holds while it widens the matrix.
pub const BINARY_WIDE_COLUMNS_RING_ROWS: usize = 8192;
/// Widest admitted root: fold counters, column work, response tail and the
/// certified B/D widths all hold at `C = 1024`, and the response tail does not
/// hold at `C = 2048` with four response digits.
pub const BINARY_WIDE_COLUMNS_MAX: usize = 1024;
/// Largest admitted column-challenge work, in bits (`C = 1024`).
pub const BINARY_ROOT_MAX_COLUMN_WORK_BITS: u8 = 2;
/// Smallest carrier count (`log2 N`) at which a dense policy interleaves its
/// root lanes. Below it the padded-stride witness is kept: the first suffix
/// fold must contract, and its output (about 7.1M cells at `2^18` and 9.6M
/// at `2^20`, set by the typed setup prefix) exceeds the interleaved witness.
pub const BINARY_DENSE_LANES_MIN_LOG_CARRIERS: usize = 22;
/// Guaranteed support entropy of the weight-46 root family, floored.
const ROOT_FAMILY_SET_BITS: u32 = 136;

/// Column policy of the single-group binary root, named by its catalog label.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BinaryRootColumnPolicy {
    /// The same column count at every size (label `c{C}`).
    Fixed(usize),
    /// `C = max(256, N / 2^15)` up to 1024 (label `wide-c-v1`).
    WideColumnsV1,
    /// The columns of `Fixed(C)` with interleaved root lanes (label
    /// `c{C}-dense`).
    FixedDense(usize),
    /// The columns of `WideColumnsV1` with interleaved root lanes (label
    /// `wide-c-dense-v1`).
    WideColumnsDenseV1,
}

/// Label suffix of the dense counterpart of a fixed column count.
const DENSE_SUFFIX: &str = "-dense";

impl BinaryRootColumnPolicy {
    /// The c256 geometry, `C = 256` at every size.
    pub const LEGACY: Self = Self::Fixed(256);

    /// Stable catalog label.
    pub fn label(self) -> String {
        match self {
            Self::Fixed(columns) => format!("c{columns}"),
            Self::WideColumnsV1 => "wide-c-v1".to_owned(),
            Self::FixedDense(columns) => format!("c{columns}{DENSE_SUFFIX}"),
            Self::WideColumnsDenseV1 => "wide-c-dense-v1".to_owned(),
        }
    }

    /// Parse a catalog label.
    pub fn from_label(label: &str) -> Result<Self, AkitaError> {
        let unknown =
            || AkitaError::InvalidInput(format!("unknown binary root column policy {label}"));
        match label {
            "wide-c-v1" => return Ok(Self::WideColumnsV1),
            "wide-c-dense-v1" => return Ok(Self::WideColumnsDenseV1),
            _ => {}
        }
        let (fixed, dense) = match label.strip_suffix(DENSE_SUFFIX) {
            Some(fixed) => (fixed, true),
            None => (label, false),
        };
        let columns: usize = fixed
            .strip_prefix('c')
            .filter(|digits| !digits.starts_with('0'))
            .and_then(|digits| digits.parse().ok())
            .ok_or_else(unknown)?;
        if !columns.is_power_of_two() || !(256..=BINARY_WIDE_COLUMNS_MAX).contains(&columns) {
            return Err(unknown());
        }
        Ok(if dense {
            Self::FixedDense(columns)
        } else {
            Self::Fixed(columns)
        })
    }

    /// Lane layout of the root's outgoing digit table for `2^log_carriers`
    /// carriers under this policy. Dense policies interleave from
    /// [`BINARY_DENSE_LANES_MIN_LOG_CARRIERS`] on.
    pub fn lane_layout(self, log_carriers: usize) -> RootLaneLayout {
        match self {
            Self::FixedDense(_) | Self::WideColumnsDenseV1
                if log_carriers >= BINARY_DENSE_LANES_MIN_LOG_CARRIERS =>
            {
                RootLaneLayout::InterleavedRuns
            }
            _ => RootLaneLayout::PaddedStride,
        }
    }

    /// The padded-stride policy with the same column rule.
    pub fn column_rule(self) -> Self {
        match self {
            Self::FixedDense(columns) => Self::Fixed(columns),
            Self::WideColumnsDenseV1 => Self::WideColumnsV1,
            padded => padded,
        }
    }

    /// Column count for `2^log_carriers` carriers. Above
    /// [`BINARY_ROOT_ANY_IDENTITY_MAX_LOG_CARRIERS`] only `wide-c-v1` has
    /// security evidence, so every other policy (`c512`, `c1024`, the dense
    /// labels) fails there.
    pub fn columns(self, log_carriers: usize) -> Result<usize, AkitaError> {
        let (low, high) = BINARY_ROOT_LOG_CARRIERS;
        if !(low..=high).contains(&log_carriers) {
            return Err(AkitaError::InvalidInput(format!(
                "binary root carriers 2^{log_carriers} outside 2^{low}..2^{high}"
            )));
        }
        if log_carriers > BINARY_ROOT_ANY_IDENTITY_MAX_LOG_CARRIERS && self != Self::WideColumnsV1 {
            return Err(AkitaError::InvalidInput(format!(
                "{} has no security evidence at 2^{log_carriers} carriers: only wide-c-v1 is \
                 admitted above 2^{BINARY_ROOT_ANY_IDENTITY_MAX_LOG_CARRIERS}",
                self.label()
            )));
        }
        Ok(match self.column_rule() {
            Self::Fixed(columns) | Self::FixedDense(columns) => columns,
            Self::WideColumnsV1 | Self::WideColumnsDenseV1 => {
                // m = N / (4C) <= 8192 exactly when C >= N / 2^15.
                let rows = BINARY_WIDE_COLUMNS_RING_ROWS * 4;
                let wide = checked::pow2(log_carriers)
                    .and_then(|carriers| carriers.checked_div(rows))
                    .ok_or(AkitaError::InvalidProof)?;
                wide.clamp(256, BINARY_WIDE_COLUMNS_MAX)
            }
        })
    }

    /// Admit `columns` for `2^log_carriers` carriers under this policy, with
    /// the default A blocks ([`default_a_block_rows`]).
    pub fn admit(
        self,
        log_carriers: usize,
        columns: usize,
    ) -> Result<BinaryRootColumnAdmission, AkitaError> {
        let carriers = checked::pow2(log_carriers).ok_or(AkitaError::InvalidProof)?;
        let ring_rows = checked::product([4, columns])
            .and_then(|block| carriers.checked_div(block))
            .ok_or(AkitaError::InvalidProof)?;
        self.admit_with_a_block_rows(log_carriers, columns, default_a_block_rows(ring_rows))
    }

    /// Admit `columns` and A blocks of `a_block_rows` ring rows for
    /// `2^log_carriers` carriers under this policy.
    pub fn admit_with_a_block_rows(
        self,
        log_carriers: usize,
        columns: usize,
        a_block_rows: usize,
    ) -> Result<BinaryRootColumnAdmission, AkitaError> {
        if columns != self.columns(log_carriers)? {
            return Err(AkitaError::InvalidInput(format!(
                "{} admits {} columns at 2^{log_carriers} carriers, not {columns}",
                self.label(),
                self.columns(log_carriers)?
            )));
        }
        let ring_rows = checked::pow2(log_carriers)
            .zip(checked::product([4, columns]))
            .and_then(|(carriers, block)| carriers.checked_div(block))
            .ok_or(AkitaError::InvalidProof)?;
        // The evidenced splits are wide-c-v1's (padded-stride lanes); every
        // other policy keeps its default blocks.
        if self != Self::WideColumnsV1 && a_block_rows != default_a_block_rows(ring_rows) {
            return Err(AkitaError::InvalidInput(format!(
                "{} has no evidenced A block split",
                self.label()
            )));
        }
        BinaryRootColumnAdmission::new(log_carriers, columns, a_block_rows)
    }
}

/// Default A block width of a column of `ring_rows` rows: the whole column up
/// to [`BINARY_A_BLOCK_RING_ROWS`], blocks of that width above it.
pub fn default_a_block_rows(ring_rows: usize) -> usize {
    ring_rows.min(BINARY_A_BLOCK_RING_ROWS)
}

/// A root geometry: a column policy and, when the planner chooses one, the A
/// block width in ring rows (label `{policy}-a{rows}`, e.g. `wide-c-v1-a4096`).
/// Without a width the default blocks apply ([`default_a_block_rows`]) and
/// the label is the policy's own, so every existing catalog identity keeps
/// its label.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BinaryRootGeometry {
    pub policy: BinaryRootColumnPolicy,
    pub a_block_rows: Option<usize>,
}

/// Separator of the A block width in a geometry label.
const A_BLOCK_LABEL: &str = "-a";

impl From<BinaryRootColumnPolicy> for BinaryRootGeometry {
    fn from(policy: BinaryRootColumnPolicy) -> Self {
        Self {
            policy,
            a_block_rows: None,
        }
    }
}

impl BinaryRootGeometry {
    /// The c256 geometry with its single A block.
    pub const LEGACY: Self = Self {
        policy: BinaryRootColumnPolicy::LEGACY,
        a_block_rows: None,
    };

    /// The same columns with A blocks of `rows` ring rows.
    #[must_use]
    pub fn with_a_block_rows(self, rows: usize) -> Self {
        Self {
            a_block_rows: Some(rows),
            ..self
        }
    }

    /// Stable catalog label.
    pub fn label(self) -> String {
        match self.a_block_rows {
            None => self.policy.label(),
            Some(rows) => format!("{}{A_BLOCK_LABEL}{rows}", self.policy.label()),
        }
    }

    /// Parse a catalog label; the block width is a power of two written
    /// without leading zeros.
    pub fn from_label(label: &str) -> Result<Self, AkitaError> {
        if let Some((policy, rows)) = label.rsplit_once(A_BLOCK_LABEL) {
            let rows: usize = Some(rows)
                .filter(|digits| !digits.starts_with('0'))
                .and_then(|digits| digits.parse().ok())
                .filter(|rows: &usize| rows.is_power_of_two())
                .ok_or_else(|| {
                    AkitaError::InvalidInput(format!("unknown binary root geometry {label}"))
                })?;
            let policy = BinaryRootColumnPolicy::from_label(policy)?;
            return Ok(Self::from(policy).with_a_block_rows(rows));
        }
        BinaryRootColumnPolicy::from_label(label).map(Self::from)
    }

    /// Column count for `2^log_carriers` carriers.
    pub fn columns(self, log_carriers: usize) -> Result<usize, AkitaError> {
        self.policy.columns(log_carriers)
    }

    /// Lane layout of the root's outgoing digit table.
    pub fn lane_layout(self, log_carriers: usize) -> RootLaneLayout {
        self.policy.lane_layout(log_carriers)
    }

    /// A block width for `columns` columns at `2^log_carriers` carriers: the
    /// chosen width, else the default.
    pub fn a_block_rows(self, log_carriers: usize, columns: usize) -> Result<usize, AkitaError> {
        let ring_rows = checked::pow2(log_carriers)
            .zip(checked::product([4, columns]))
            .and_then(|(carriers, block)| carriers.checked_div(block))
            .ok_or(AkitaError::InvalidProof)?;
        Ok(self
            .a_block_rows
            .unwrap_or_else(|| default_a_block_rows(ring_rows)))
    }

    /// The planner's A block candidates for `2^log_carriers` carriers: this
    /// policy's default blocks first, then every other admitted width for
    /// these columns, widest first: the whole column when it is one A block
    /// and not the default, and the widths of [`BINARY_EVIDENCED_A_BLOCKS`].
    /// The candidates are exactly the admitted widths: the root B width grows
    /// with the block count and is certified only up to a rank-two width,
    /// and each width has its own binding instance, so a width enters only
    /// with its evidence. Each candidate is admitted before it is returned.
    pub fn block_candidates(self, log_carriers: usize) -> Result<Vec<Self>, AkitaError> {
        let policy = Self::from(self.policy);
        let columns = policy.columns(log_carriers)?;
        let default = policy.a_block_rows(log_carriers, columns)?;
        policy.admit(log_carriers, columns)?;
        let ring_rows = checked::pow2(log_carriers)
            .zip(checked::product([4, columns]))
            .and_then(|(carriers, block)| carriers.checked_div(block))
            .ok_or(AkitaError::InvalidProof)?;
        let evidenced = self.policy == BinaryRootColumnPolicy::WideColumnsV1;
        let mut others = BINARY_EVIDENCED_A_BLOCKS
            .iter()
            .filter(|row| evidenced && row.log_carriers == log_carriers && row.columns == columns)
            .map(|row| row.a_block_rows)
            .chain((ring_rows <= BINARY_A_BLOCK_RING_ROWS).then_some(ring_rows))
            .filter(|&rows| rows != default)
            .collect::<Vec<_>>();
        others.sort_unstable_by(|a, b| b.cmp(a));
        others.dedup();
        let mut candidates = vec![policy];
        for rows in others {
            let candidate = policy.with_a_block_rows(rows);
            candidate.admit(log_carriers, columns)?;
            candidates.push(candidate);
        }
        Ok(candidates)
    }

    /// The planner's geometry for `2^log_carriers` carriers: the candidate
    /// ([`Self::block_candidates`]) with the least measured prover time
    /// ([`BINARY_A_BLOCK_COSTS`]), the lower peak memory breaking ties;
    /// the default blocks when no candidate of this size was measured. The
    /// owner's criterion for the PCS geometry is the best measured
    /// performance at each trace size; every candidate carries its own
    /// security evidence, so the choice is a performance decision only.
    pub fn planned(self, log_carriers: usize) -> Result<Self, AkitaError> {
        let columns = self.columns(log_carriers)?;
        let mut best: Option<(BinaryABlockCost, Self)> = None;
        for candidate in self.block_candidates(log_carriers)? {
            let rows = candidate.a_block_rows(log_carriers, columns)?;
            let Some(cost) = BinaryABlockCost::measured(log_carriers, columns, rows) else {
                continue;
            };
            let better = best.is_none_or(|(least, _)| {
                (cost.prover_ms, cost.peak_rss_mib) < (least.prover_ms, least.peak_rss_mib)
            });
            if better {
                best = Some((cost, candidate));
            }
        }
        Ok(best.map_or(Self::from(self.policy), |(_, candidate)| candidate))
    }

    /// Admit `columns` and this geometry's A blocks for `2^log_carriers`
    /// carriers.
    pub fn admit(
        self,
        log_carriers: usize,
        columns: usize,
    ) -> Result<BinaryRootColumnAdmission, AkitaError> {
        self.policy.admit_with_a_block_rows(
            log_carriers,
            columns,
            self.a_block_rows(log_carriers, columns)?,
        )
    }
}

/// Measured cost of one admitted geometry: `binary_source_full_size`,
/// `binary-claim`, prove phase on a 16-thread x86-64 host
/// (`RAYON_NUM_THREADS=16`, `transcript-blake2b`, catalogs cached), median of
/// two or three runs (the development measurements, "Measured A
/// block widths").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BinaryABlockCost {
    pub log_carriers: usize,
    pub columns: usize,
    pub a_block_rows: usize,
    /// Akita prover work of one proof, in milliseconds: the commitment
    /// (including A) and the opening, the per-proof phases a prover with a
    /// prepared key pays (a downstream prover's commit and opening timings).
    pub prover_ms: u32,
    /// Peak resident memory of the prove process, in MiB.
    pub peak_rss_mib: u32,
}

impl BinaryABlockCost {
    /// The measured cost of A blocks of `a_block_rows` rows for `columns`
    /// columns at `2^log_carriers` carriers, if measured.
    pub fn measured(log_carriers: usize, columns: usize, a_block_rows: usize) -> Option<Self> {
        BINARY_A_BLOCK_COSTS.iter().copied().find(|cost| {
            cost.log_carriers == log_carriers
                && cost.columns == columns
                && cost.a_block_rows == a_block_rows
        })
    }
}

const fn cost(
    log_carriers: usize,
    a_block_rows: usize,
    prover_ms: u32,
    peak_rss_mib: u32,
) -> BinaryABlockCost {
    BinaryABlockCost {
        log_carriers,
        columns: 1024,
        a_block_rows,
        prover_ms,
        peak_rss_mib,
    }
}

/// Measured costs of the `wide-c-v1` candidates of `2^26..2^30` carriers
/// (every admitted width there; `2^31` and `2^32` have one admitted width
/// and were not measured). The narrower blocks shorten the cold typed-prefix
/// preparation (key setup, not counted here) but lengthen the opening from
/// `2^29` on; only at `2^28` do 32768-row blocks win on prover time and
/// memory.
pub const BINARY_A_BLOCK_COSTS: &[BinaryABlockCost] = &[
    cost(26, 16_384, 3_215, 6_590),
    cost(26, 8_192, 3_920, 9_751),
    cost(27, 32_768, 5_685, 12_166),
    cost(27, 16_384, 5_775, 11_994),
    cost(28, 65_536, 10_100, 21_749),
    cost(28, 32_768, 9_590, 16_606),
    cost(28, 16_384, 10_450, 21_626),
    cost(29, 65_536, 17_490, 30_760),
    cost(29, 32_768, 17_890, 30_747),
    cost(30, 65_536, 31_960, 49_364),
    cost(30, 32_768, 32_750, 57_970),
];

/// Admit the claim identity of a root of more than
/// `2^BINARY_ROOT_ANY_IDENTITY_MAX_LOG_CARRIERS` carriers or of more than one
/// A block, and every other root unchanged.
///
/// The security evidence of the `2^27..2^32` rows and of every row of
/// [`BINARY_EVIDENCED_A_BLOCKS`] (catalogs, every SIS and Fiat-Shamir
/// instance, real proofs) covers one downstream identity only: `binary-claim` on
/// `wide-c-v1`, i.e. one P128 binary polynomial with a word claim, no prime
/// planes and no ordinary group, `C = 1024` columns and padded-stride root
/// lanes. Every other identity of those sizes, and every other identity with
/// several A blocks, fails closed (`specs/binary-source-wide-columns.md`,
/// "Admitted identities"). Test-only block fixtures
/// ([`BinaryIndexMap::is_test_block_fixture`]) are exempt.
pub fn admit_large_root_identity(
    descriptor: &BinarySourceDescriptor,
    field_profile: BinaryFieldProfile,
    word: bool,
    prime_planes: usize,
    ordinary: bool,
) -> Result<(), AkitaError> {
    let index = descriptor.index_map();
    // Padded carrier counts are powers of two (`BinaryIndexMap::new`).
    let log_carriers = index.padded_carriers().trailing_zeros() as usize;
    let blocks = index.a_blocks() > 1 && !index.is_test_block_fixture();
    if log_carriers <= BINARY_ROOT_ANY_IDENTITY_MAX_LOG_CARRIERS && !blocks {
        return Ok(());
    }
    let evidenced = BinaryRootColumnPolicy::WideColumnsV1.columns(log_carriers)? == index.columns()
        && descriptor.root_lane_layout() == RootLaneLayout::PaddedStride
        && descriptor.polynomials().len() == 1
        && field_profile == BinaryFieldProfile::P128
        && word
        && prime_planes == 0
        && !ordinary;
    if !evidenced {
        return Err(AkitaError::InvalidSetup(format!(
            "binary root of 2^{log_carriers} carriers and {} A blocks: above \
             2^{BINARY_ROOT_ANY_IDENTITY_MAX_LOG_CARRIERS} carriers and with several A blocks only \
             one P128 polynomial with a word claim on wide-c-v1 padded-stride columns has \
             security evidence",
            index.a_blocks()
        )));
    }
    Ok(())
}

/// Checked geometry quantities of one admitted root.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BinaryRootColumnAdmission {
    pub log_carriers: usize,
    pub columns: usize,
    /// `m = N / (4C)`, the ring rows of one column.
    pub ring_rows: usize,
    /// Ring rows of one A block: the width of the q24 matrix A.
    pub a_block_rows: usize,
    /// A blocks per column, `m / a_block_rows`.
    pub a_blocks: usize,
    /// Signed bytes of one exact-lift projection message (12 or 13).
    pub projection_bytes: usize,
    /// Work bits of the root column challenges: `C / 2^(136 + g) <= 2^-128`.
    pub column_work_bits: u8,
    /// Carry depths and integer no-wrap bounds.
    pub bounds: BinaryEvaluationBounds,
    /// `log2` of the per-attempt probability that an honest response leaves
    /// the four-digit interval (sub-Gaussian bound, see [`honest_response_tail_log2`]).
    pub response_tail_log2: f64,
}

impl BinaryRootColumnAdmission {
    fn new(log_carriers: usize, columns: usize, a_block_rows: usize) -> Result<Self, AkitaError> {
        let bad = |why: &str| {
            AkitaError::InvalidSetup(format!(
                "binary root geometry 2^{log_carriers} carriers, C = {columns}: {why}"
            ))
        };
        if !columns.is_power_of_two() || !(256..=BINARY_WIDE_COLUMNS_MAX).contains(&columns) {
            return Err(bad("columns outside 256..1024"));
        }
        let carriers = checked::pow2(log_carriers).ok_or_else(|| bad("carrier overflow"))?;
        let scalar_rows =
            checked::exact_div(carriers, columns).ok_or_else(|| bad("rows overflow"))?;
        let ring_rows = checked::exact_div(scalar_rows, 4).ok_or_else(|| bad("rows overflow"))?;
        // A within the certified q24 widths, and one block per column of at
        // most 65536 rows or an evidenced split: the check every source
        // descriptor makes.
        if !(BINARY_A_MIN_BLOCK_RING_ROWS..=BINARY_A_BLOCK_RING_ROWS).contains(&a_block_rows) {
            return Err(bad(
                "A block rows outside the certified q24 widths 256..65536",
            ));
        }
        BinaryIndexMap::new(128, carriers, carriers, columns)
            .and_then(|index| index.with_a_block_rows(a_block_rows))
            .map_err(|_| bad("A blocks are neither one per column nor an evidenced split"))?;
        let a_blocks = ring_rows / a_block_rows;
        let bounds = BinaryEvaluationBounds::new(scalar_rows, columns, BINARY_SETUP_P)?;
        // Seven projections over the residual rows of every block (one
        // polynomial): `2 U_J < P`, twelve bytes up to one A block per
        // column, at most thirteen for block rows.
        let projection_bytes = BinaryResidualBounds::with_max_projection_bytes(
            a_block_rows,
            columns,
            3,
            a_blocks,
            BINARY_SETUP_P,
            binary_projection_max_bytes(ring_rows),
        )
        .map_err(|_| bad("projection lift 2 U_J < P or its message width fails"))?
        .projection_bytes();
        let column_work_bits =
            GrindingRun::fold_challenge_work(0, columns as u64, ROOT_FAMILY_SET_BITS)?.grind_bits();
        if column_work_bits > BINARY_ROOT_MAX_COLUMN_WORK_BITS {
            return Err(bad("column-challenge work above two bits"));
        }
        let response_tail_log2 = honest_response_tail_log2(scalar_rows, columns)?;
        if response_tail_log2 > -1.0 {
            return Err(bad(
                "honest response leaves the four-digit interval too often",
            ));
        }
        Ok(Self {
            log_carriers,
            columns,
            ring_rows,
            a_block_rows,
            a_blocks,
            projection_bytes,
            column_work_bits,
            bounds,
            response_tail_log2,
        })
    }
}

/// `log2` of a union bound on the per-attempt probability that some honest
/// response coefficient leaves `[-2340, 1755]`.
///
/// Coefficient `i` of row `r` is `sum_b sum_t s_t a_t` over the at most `w = 46`
/// support terms `t` of each column challenge, with signs `s_t` uniform and
/// independent given the supports (`Shake256V1` sign rule) and
/// `a_t = sum_d r_d bit(d - pos_t)` over the unreduced degrees `d` that reduce
/// onto `i` modulo `Y^162 + Y^81 + 1`. Every `a_t` lies in `{-1, 0, 1}`
/// (checked exhaustively by `scripts/binary_source_checks.py`), so Hoeffding
/// gives `Pr[|z_i| >= t] <= 2 exp(-t^2 / (2 w C))` for every source word.
/// The bound below unions this over `162 M` coefficients at `t = 1755`.
pub fn honest_response_tail_log2(scalar_rows: usize, columns: usize) -> Result<f64, AkitaError> {
    let weight = FoldChallengeDistribution::BinaryRoot.weight();
    let coefficients = checked::product([2, 162, scalar_rows])
        .ok_or_else(|| AkitaError::InvalidSetup("response coefficient overflow".into()))?;
    let variance = checked::product([weight, columns])
        .ok_or_else(|| AkitaError::InvalidSetup("response variance overflow".into()))?;
    let threshold = f64::from(BINARY_RESPONSE_INTERVAL.1.min(-BINARY_RESPONSE_INTERVAL.0));
    Ok((coefficients as f64).log2()
        - threshold * threshold / (2.0 * variance as f64 * std::f64::consts::LN_2))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary_source::{
        BINARY_PARITY_CARRY_DIGITS, BINARY_VALUE_CARRY_DIGITS, BINARY_WIDE_PARITY_CARRY_DIGITS,
        BINARY_WIDE_VALUE_CARRY_DIGITS,
    };

    #[test]
    fn labels_round_trip() {
        for policy in [
            BinaryRootColumnPolicy::LEGACY,
            BinaryRootColumnPolicy::Fixed(512),
            BinaryRootColumnPolicy::Fixed(1024),
            BinaryRootColumnPolicy::WideColumnsV1,
            BinaryRootColumnPolicy::FixedDense(256),
            BinaryRootColumnPolicy::FixedDense(1024),
            BinaryRootColumnPolicy::WideColumnsDenseV1,
        ] {
            assert_eq!(
                BinaryRootColumnPolicy::from_label(&policy.label()).unwrap(),
                policy
            );
        }
        assert_eq!(BinaryRootColumnPolicy::LEGACY.label(), "c256");
        assert_eq!(
            BinaryRootColumnPolicy::FixedDense(256).label(),
            "c256-dense"
        );
        assert_eq!(
            BinaryRootColumnPolicy::WideColumnsDenseV1.label(),
            "wide-c-dense-v1"
        );
        for label in [
            "wide",
            "c",
            "c0256",
            "c384",
            "c128",
            "c2048",
            "c256x",
            "c256-dense-dense",
            "c-dense",
            "c128-dense",
            "wide-c-v1-dense",
            "-dense",
        ] {
            assert!(
                BinaryRootColumnPolicy::from_label(label).is_err(),
                "{label}"
            );
        }
    }

    #[test]
    fn dense_policies_keep_their_column_rule_and_change_only_the_layout() {
        for (padded, dense) in [
            (
                BinaryRootColumnPolicy::LEGACY,
                BinaryRootColumnPolicy::FixedDense(256),
            ),
            (
                BinaryRootColumnPolicy::Fixed(512),
                BinaryRootColumnPolicy::FixedDense(512),
            ),
            (
                BinaryRootColumnPolicy::WideColumnsV1,
                BinaryRootColumnPolicy::WideColumnsDenseV1,
            ),
        ] {
            assert_eq!(dense.column_rule(), padded);
            assert_eq!(padded.column_rule(), padded);
            for log in [10, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28] {
                assert_eq!(padded.lane_layout(log), RootLaneLayout::PaddedStride);
                assert_eq!(
                    dense.lane_layout(log),
                    if log >= BINARY_DENSE_LANES_MIN_LOG_CARRIERS {
                        RootLaneLayout::InterleavedRuns
                    } else {
                        RootLaneLayout::PaddedStride
                    },
                    "{log}"
                );
            }
            for log in 18..=BINARY_ROOT_ANY_IDENTITY_MAX_LOG_CARRIERS {
                assert_eq!(dense.columns(log).ok(), padded.columns(log).ok(), "{log}");
                if let Ok(columns) = padded.columns(log) {
                    assert_eq!(
                        dense.admit(log, columns).ok(),
                        padded.admit(log, columns).ok()
                    );
                }
            }
        }
    }

    #[test]
    fn only_wide_c_v1_is_admitted_above_two_to_the_twenty_six() {
        use BinaryRootColumnPolicy::{Fixed, FixedDense, WideColumnsDenseV1, WideColumnsV1};
        assert_eq!(BINARY_ROOT_ANY_IDENTITY_MAX_LOG_CARRIERS, 26);
        for log in [27, 28, 29, 32] {
            assert_eq!(WideColumnsV1.columns(log).unwrap(), 1024);
            assert!(WideColumnsV1.admit(log, 1024).is_ok());
            // c512 at 2^27 (m = 65536) and c1024 pass the geometry arithmetic,
            // but only wide-c-v1 has security evidence: the others fail closed.
            let blocks = |columns: usize| default_a_block_rows((1usize << log) / (4 * columns));
            assert!(BinaryRootColumnAdmission::new(log, 1024, blocks(1024)).is_ok());
            if log == 27 {
                assert!(BinaryRootColumnAdmission::new(log, 512, blocks(512)).is_ok());
            }
            for policy in [
                Fixed(256),
                Fixed(512),
                Fixed(1024),
                FixedDense(256),
                FixedDense(512),
                FixedDense(1024),
                WideColumnsDenseV1,
            ] {
                assert!(policy.columns(log).is_err(), "{} 2^{log}", policy.label());
                for columns in [256, 512, 1024] {
                    assert!(policy.admit(log, columns).is_err(), "{}", policy.label());
                }
            }
        }
        // Up to 2^26 every policy keeps its columns.
        assert_eq!(Fixed(512).columns(26).unwrap(), 512);
        assert!(Fixed(512).admit(26, 512).is_ok());
        assert!(Fixed(1024).admit(26, 1024).is_ok());
        assert!(WideColumnsDenseV1.admit(26, 1024).is_ok());
    }

    #[test]
    fn wide_policy_holds_eight_thousand_ring_rows_up_to_one_thousand_columns() {
        let expected = [
            // log N, C, m, work bits, parity digits, value digits
            (
                18,
                256,
                256,
                0,
                BINARY_PARITY_CARRY_DIGITS,
                BINARY_VALUE_CARRY_DIGITS,
            ),
            (
                21,
                256,
                2048,
                0,
                BINARY_PARITY_CARRY_DIGITS,
                BINARY_VALUE_CARRY_DIGITS,
            ),
            (
                23,
                256,
                8192,
                0,
                BINARY_PARITY_CARRY_DIGITS,
                BINARY_VALUE_CARRY_DIGITS,
            ),
            (
                24,
                512,
                8192,
                1,
                BINARY_PARITY_CARRY_DIGITS,
                BINARY_WIDE_VALUE_CARRY_DIGITS,
            ),
            (
                25,
                1024,
                8192,
                2,
                BINARY_PARITY_CARRY_DIGITS,
                BINARY_WIDE_VALUE_CARRY_DIGITS,
            ),
            (
                26,
                1024,
                16384,
                2,
                BINARY_WIDE_PARITY_CARRY_DIGITS,
                BINARY_WIDE_VALUE_CARRY_DIGITS,
            ),
            (
                27,
                1024,
                32768,
                2,
                BINARY_WIDE_PARITY_CARRY_DIGITS,
                BINARY_WIDE_VALUE_CARRY_DIGITS,
            ),
            (
                28,
                1024,
                65536,
                2,
                BINARY_WIDE_PARITY_CARRY_DIGITS,
                BINARY_WIDE_VALUE_CARRY_DIGITS,
            ),
        ];
        for (log, columns, rows, work, parity, value) in expected {
            let policy = BinaryRootColumnPolicy::WideColumnsV1;
            assert_eq!(policy.columns(log).unwrap(), columns);
            let admitted = policy.admit(log, columns).unwrap();
            assert_eq!(admitted.ring_rows, rows);
            assert_eq!((admitted.a_block_rows, admitted.a_blocks), (rows, 1));
            assert_eq!(admitted.projection_bytes, 12);
            assert_eq!(admitted.column_work_bits, work);
            assert_eq!(admitted.bounds.parity_carry_digits, parity);
            assert_eq!(admitted.bounds.value_carry_digits, value);
            assert!(admitted.response_tail_log2 < -20.0, "{log} {columns}");
        }
        for log in [17, 33] {
            assert!(BinaryRootColumnPolicy::WideColumnsV1.columns(log).is_err());
        }
    }

    /// Every admitted candidate of `2^26..2^30` has a measured cost, and the
    /// planner picks the least prover time: 32768-row blocks at `2^28`, the
    /// default blocks at every other size (including the unmeasured `2^31`
    /// and `2^32`, which have one candidate).
    #[test]
    fn planner_picks_the_least_measured_prover_time() {
        let wide = BinaryRootGeometry::from(BinaryRootColumnPolicy::WideColumnsV1);
        for log in 26..=30 {
            for candidate in wide.block_candidates(log).unwrap() {
                let rows = candidate.a_block_rows(log, 1024).unwrap();
                assert!(
                    BinaryABlockCost::measured(log, 1024, rows).is_some(),
                    "2^{log} {rows}"
                );
            }
        }
        for cost in BINARY_A_BLOCK_COSTS {
            assert!(wide
                .block_candidates(cost.log_carriers)
                .unwrap()
                .iter()
                .any(|candidate| candidate
                    .a_block_rows(cost.log_carriers, cost.columns)
                    .unwrap()
                    == cost.a_block_rows));
        }
        for log in 18..=32 {
            let planned = wide.planned(log).unwrap();
            let expected = if log == 28 {
                wide.with_a_block_rows(32_768)
            } else {
                wide
            };
            assert_eq!(planned, expected, "2^{log}");
        }
        // Policies without evidenced splits keep their default.
        assert_eq!(
            BinaryRootGeometry::LEGACY.planned(24).unwrap(),
            BinaryRootGeometry::LEGACY
        );
    }

    #[test]
    fn geometry_labels_carry_the_planner_block_width() {
        let wide = BinaryRootGeometry::from(BinaryRootColumnPolicy::WideColumnsV1);
        assert_eq!(wide.label(), "wide-c-v1");
        assert_eq!(BinaryRootGeometry::from_label("wide-c-v1").unwrap(), wide);
        let narrow = wide.with_a_block_rows(8192);
        assert_eq!(narrow.label(), "wide-c-v1-a8192");
        assert_eq!(
            BinaryRootGeometry::from_label("wide-c-v1-a8192").unwrap(),
            narrow
        );
        let dense = BinaryRootGeometry::from_label("c256-dense-a2048").unwrap();
        assert_eq!(dense.policy, BinaryRootColumnPolicy::FixedDense(256));
        assert_eq!(dense.a_block_rows, Some(2048));
        for label in [
            "wide-c-v1-a",
            "wide-c-v1-a0",
            "wide-c-v1-a04096",
            "wide-c-v1-a3000",
        ] {
            assert!(BinaryRootGeometry::from_label(label).is_err(), "{label}");
        }
        assert_eq!(wide.a_block_rows(26, 1024).unwrap(), 16_384);
        assert_eq!(wide.a_block_rows(30, 1024).unwrap(), 65_536);
        assert_eq!(narrow.admit(26, 1024).unwrap().a_blocks, 2);
        assert_eq!(wide.admit(26, 1024).unwrap().a_blocks, 1);
        assert!(narrow.admit(20, 256).is_err());
        assert!(wide.with_a_block_rows(4096).admit(26, 1024).is_err());
        // Planner candidates: the default, then the evidenced narrower widths
        // of the size, widest first; nothing else.
        let rows = |log| {
            wide.block_candidates(log)
                .unwrap()
                .iter()
                .map(|candidate| candidate.a_block_rows)
                .collect::<Vec<_>>()
        };
        for log in (18..=25).chain(31..=32) {
            assert_eq!(rows(log), vec![None], "2^{log}");
        }
        assert_eq!(rows(26), vec![None, Some(8192)]);
        assert_eq!(rows(27), vec![None, Some(16_384)]);
        assert_eq!(rows(28), vec![None, Some(32_768), Some(16_384)]);
        assert_eq!(rows(29), vec![None, Some(32_768)]);
        assert_eq!(rows(30), vec![None, Some(32_768)]);
        // Fixed and dense policies have no evidenced split.
        for policy in [
            BinaryRootColumnPolicy::LEGACY,
            BinaryRootColumnPolicy::WideColumnsDenseV1,
        ] {
            for log in 18..=26 {
                let candidates = BinaryRootGeometry::from(policy)
                    .block_candidates(log)
                    .unwrap();
                assert_eq!(candidates.len(), 1, "{} 2^{log}", policy.label());
            }
        }
    }

    #[test]
    fn wide_policy_applies_a_per_block_above_two_hundred_million_carriers() {
        // log N, m, blocks, parity digits, response tail ceiling
        // (scripts/binary_source_checks.py, `block_rows`).
        for (log, rows, blocks, parity, tail) in [
            (29, 131_072, 2, 11, -19.8),
            (30, 262_144, 4, 11, -18.8),
            (31, 524_288, 8, 11, -17.8),
            (32, 1_048_576, 16, 12, -16.8),
        ] {
            let policy = BinaryRootColumnPolicy::WideColumnsV1;
            assert_eq!(policy.columns(log).unwrap(), 1024);
            let admitted = policy.admit(log, 1024).unwrap();
            assert_eq!(admitted.ring_rows, rows);
            assert_eq!(admitted.a_block_rows, BINARY_A_BLOCK_RING_ROWS);
            assert_eq!(admitted.a_blocks, blocks);
            assert_eq!(admitted.projection_bytes, 13);
            assert_eq!(admitted.column_work_bits, 2);
            assert_eq!(admitted.bounds.parity_carry_digits, parity);
            assert_eq!(
                admitted.bounds.value_carry_digits,
                BINARY_WIDE_VALUE_CARRY_DIGITS
            );
            assert!(admitted.response_tail_log2 < tail, "{log}");
        }
        // The evidenced narrower blocks are admitted, with twelve-byte
        // projections up to 2^28 and thirteen above; every other width,
        // including the certified q24 widths without evidence, is not.
        let policy = BinaryRootColumnPolicy::WideColumnsV1;
        for (log, rows, blocks, bytes) in [
            (26, 8192, 2, 12),
            (27, 16_384, 2, 12),
            (28, 32_768, 2, 12),
            (28, 16_384, 4, 12),
            (29, 32_768, 4, 13),
            (30, 32_768, 8, 13),
        ] {
            let narrow = policy.admit_with_a_block_rows(log, 1024, rows).unwrap();
            assert_eq!((narrow.a_blocks, narrow.projection_bytes), (blocks, bytes));
        }
        for rows in [256, 4096] {
            assert!(policy.admit_with_a_block_rows(26, 1024, rows).is_err());
        }
        // The whole column is one block, not a split.
        assert_eq!(
            policy
                .admit_with_a_block_rows(26, 1024, 16_384)
                .unwrap()
                .a_blocks,
            1
        );
        // Only wide-c-v1 (padded-stride lanes) has evidenced splits.
        for other in [
            BinaryRootColumnPolicy::WideColumnsDenseV1,
            BinaryRootColumnPolicy::Fixed(1024),
        ] {
            assert!(other.admit_with_a_block_rows(26, 1024, 8192).is_err());
            assert!(other.admit_with_a_block_rows(26, 1024, 16_384).is_ok());
        }
        for rows in [128, 256, 4096, 8192, 3 * 4096, 32_768 + 1, 131_072] {
            assert!(
                policy.admit_with_a_block_rows(28, 1024, rows).is_err(),
                "{rows}"
            );
        }
        for log in 29..=32 {
            for rows in [256, 1024, 8192, 16_384] {
                assert!(
                    policy.admit_with_a_block_rows(log, 1024, rows).is_err(),
                    "2^{log} {rows}"
                );
            }
        }
        // 0.07 bits of margin at 2^32 with 32768 rows: not admitted.
        assert!(policy.admit_with_a_block_rows(32, 1024, 32_768).is_err());
        assert!(policy.admit_with_a_block_rows(31, 1024, 32_768).is_err());
        assert!(policy.admit_with_a_block_rows(26, 1024, 32_768).is_err());
    }

    #[test]
    fn legacy_policy_keeps_two_hundred_fifty_six_columns() {
        for log in 18..=26 {
            let admitted = BinaryRootColumnPolicy::LEGACY.admit(log, 256).unwrap();
            assert_eq!(admitted.ring_rows, 1 << (log - 10));
            assert_eq!(admitted.column_work_bits, 0);
            assert_eq!(
                admitted.bounds.value_carry_digits,
                BINARY_VALUE_CARRY_DIGITS
            );
        }
        assert!(BinaryRootColumnPolicy::LEGACY.admit(24, 512).is_err());
        // A fixed wider count is admitted where m stays within 256..65536.
        assert!(BinaryRootColumnPolicy::Fixed(512).admit(23, 512).is_ok());
        assert!(BinaryRootColumnPolicy::Fixed(1024).admit(19, 1024).is_err());
        assert!(BinaryRootColumnPolicy::WideColumnsV1
            .admit(24, 256)
            .is_err());
    }

    #[test]
    fn two_thousand_columns_fail_the_response_tail() {
        // C = 2048 at m = 8192: the union bound exceeds one half per attempt.
        assert!(honest_response_tail_log2(32_768, 2048).unwrap() > -1.0);
        assert!(BinaryRootColumnAdmission::new(26, 2048, 8192).is_err());
        // C = 1024 keeps it below 2^-20 up to m = 65536 (2^28 carriers).
        assert!(honest_response_tail_log2(65_536, 1024).unwrap() < -20.0);
        assert!(honest_response_tail_log2(1 << 18, 1024).unwrap() < -20.0);
    }
}
