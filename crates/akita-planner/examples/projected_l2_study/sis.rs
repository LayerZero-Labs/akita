//! Euclidean Module-SIS pricing by direct estimator calls.
//!
//! No shipped width table is consulted: every decision is `akita_sis_estimator::estimate`
//! under the catalog's Euclidean profile, against the catalog's target.

use akita_sis_estimator::akita::{scalar_sis_from_ring_euclidean, AkitaModulusProfileId};
use akita_sis_estimator::euclidean_width_table::DEFAULT_EUCLIDEAN_TARGET_BITS;
use akita_sis_estimator::{estimate, CostValue, EstimateConfig};

/// Scalar rank step of the threshold table. Every searched `rank * ring_dimension` is a
/// multiple of it.
pub(crate) const RANK_STEP: usize = 32;
/// Largest scalar rank the threshold table covers.
const MAX_SCALAR_RANK: usize = 64 * 160;
/// Largest scalar rank priced at ring dimension 32.
const MAX_RING_32_SCALAR_RANK: usize = 1024;
/// Scalar width at which the thresholds are computed. The estimator optimizes the attack
/// sub-dimension, so a wider instance is never harder; every instance the search prices is
/// narrower than this, which makes the table conservative. [`bits`] re-prices the reported
/// schedules at their exact widths.
const TABLE_SCALAR_WIDTH: u64 = 1 << 26;
/// Resolution of the threshold search, in bits of collision norm squared.
const THRESHOLD_STEP: f64 = 1.0 / 32.0;
/// `scalar_sis_from_ring_euclidean` takes the squared collision norm as `u128`.
pub(crate) const MAX_LOG2_COLLISION_SQ: f64 = 127.0;

/// Security in bits of one Euclidean instance, `None` when the estimator rejects the
/// parameters (for example a collision norm at or above the modulus).
pub(crate) fn bits(
    profile: AkitaModulusProfileId,
    ring_dimension: usize,
    rank: usize,
    width: u64,
    log2_collision_sq: f64,
) -> Option<f64> {
    let collision = collision_sq(log2_collision_sq)?;
    let params = scalar_sis_from_ring_euclidean(
        profile,
        u32::try_from(ring_dimension).ok()?,
        u32::try_from(rank).ok()?,
        width,
        collision,
    )
    .ok()?;
    match estimate(&params, &EstimateConfig::akita_euclidean_table())
        .ok()?
        .rop
    {
        CostValue::Infinity => Some(f64::INFINITY),
        CostValue::ProvenAboveTarget(cost) | CostValue::Finite(cost) => Some(cost.log2),
    }
}

fn collision_sq(log2_collision_sq: f64) -> Option<u128> {
    if !(0.0..=MAX_LOG2_COLLISION_SQ).contains(&log2_collision_sq) {
        return None;
    }
    // Round up, so a priced instance is never easier than the requested one.
    Some(log2_collision_sq.exp2().ceil() as u128)
}

fn secure(profile: AkitaModulusProfileId, scalar_rank: usize, log2_collision_sq: f64) -> bool {
    // Ring dimension 64 wherever it divides the rank, 32 (outer and opening matrices
    // only) otherwise.
    let ring_dimension = if scalar_rank.is_multiple_of(64) {
        64
    } else {
        32
    };
    bits(
        profile,
        ring_dimension,
        scalar_rank / ring_dimension,
        TABLE_SCALAR_WIDTH / ring_dimension as u64,
        log2_collision_sq,
    )
    .is_some_and(|bits| bits >= DEFAULT_EUCLIDEAN_TARGET_BITS)
}

/// For each scalar rank, the largest `log2(collision norm squared)` that still meets the
/// target at [`TABLE_SCALAR_WIDTH`].
pub(crate) struct SisTable {
    /// `thresholds[j]` belongs to scalar rank `(j + 1) * RANK_STEP`; negative infinity when
    /// no collision norm is admitted.
    thresholds: Vec<f64>,
}

impl SisTable {
    pub(crate) fn build(profile: AkitaModulusProfileId) -> Self {
        let thresholds = (1..=MAX_SCALAR_RANK / RANK_STEP)
            .map(|multiple| {
                let rank = multiple * RANK_STEP;
                // Ring dimension 32 serves only the small outer and opening ranks.
                if !rank.is_multiple_of(64) && rank > MAX_RING_32_SCALAR_RANK
                    || !secure(profile, rank, 0.0)
                {
                    return f64::NEG_INFINITY;
                }
                let (mut low, mut high) = (0.0f64, MAX_LOG2_COLLISION_SQ);
                if secure(profile, rank, high) {
                    return high;
                }
                while high - low > THRESHOLD_STEP {
                    let middle = 0.5 * (low + high);
                    if secure(profile, rank, middle) {
                        low = middle;
                    } else {
                        high = middle;
                    }
                }
                low
            })
            .collect();
        Self { thresholds }
    }

    /// Largest admitted `log2(collision norm squared)` at one scalar rank.
    pub(crate) fn threshold(&self, scalar_rank: usize) -> f64 {
        self.thresholds
            .get(scalar_rank / RANK_STEP - 1)
            .copied()
            .unwrap_or(f64::NEG_INFINITY)
    }

    /// Smallest module rank over `ring_dimension` that admits the collision norm, `None`
    /// when the table's largest rank does not.
    pub(crate) fn min_rank(&self, ring_dimension: usize, log2_collision_sq: f64) -> Option<usize> {
        let step = ring_dimension / RANK_STEP;
        (1..=self.thresholds.len() / step)
            .find(|rank| self.thresholds[rank * step - 1] >= log2_collision_sq)
    }

    pub(crate) fn print(&self, label: &str) {
        println!("## Euclidean SIS thresholds, {label} (direct estimator, target {DEFAULT_EUCLIDEAN_TARGET_BITS:.0} bits)");
        println!("scalar rank n*d | max log2(collision norm^2)");
        for (index, threshold) in self.thresholds.iter().enumerate() {
            let rank = (index + 1) * RANK_STEP;
            if rank <= 1024 || rank.is_power_of_two() {
                println!("{rank:>6} | {threshold:.2}");
            }
        }
    }
}
