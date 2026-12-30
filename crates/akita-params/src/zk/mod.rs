//! Whiteout configuration, hiding randomness and response sizing.
//!
//! [`AkitaZkConfig`] validates the public choices and sets the residual rank
//! floors. [`blinding_cols_for`] sizes the hiding randomness, [`transport`]
//! computes the Gaussian response width and its caps, and [`AkitaZkL2Plan`]
//! sizes the response and checks the ranks for the supplied layout.

mod hiding;
pub mod l2_plan;
mod level;
mod residual;
mod schedule;
pub mod transport;

pub use hiding::{
    blinding_cols_for, eval_blinding_cols, image_blinding_cols, outer_blinding_cols, DigitAlphabet,
    HiddenImage, HiddenRows,
};
pub use l2_plan::{AkitaZkL2Input, AkitaZkL2Plan, DEFAULT_PROJECTION_HONEST_ABORT_BITS};
pub use level::{masked_digit_fold_sizing, ZkLevel};
pub use residual::ResidualGeometry;
pub use schedule::{AdmittedZkSchedule, ZkOpeningSchedule, MASKED_LOG_BASIS};

use akita_error::AkitaError;

use crate::sis::sigma_binding::{sigma_binding_min_rank_for_digits, sigma_binding_radius};
use crate::sis::{FoldFailureTarget, SisModulusProfileId};

/// Base-two logarithm of the residual commitment's hiding alphabet (radix 16).
pub const BLINDING_LOG_BASIS: u32 = 4;

/// Minimum supported zero-knowledge cut level (3 masked levels `0..=2`).
const MIN_ZK_CUT_LEVEL: u32 = 2;

/// Maximum supported zero-knowledge cut level (8 masked levels `0..=7`).
const MAX_ZK_CUT_LEVEL: u32 = 7;

/// Default cut level (4 masked levels `0..=3`).
const DEFAULT_ZK_CUT_LEVEL: u32 = 3;

/// Default balanced radix-16 Σ-response digit count.
const DEFAULT_RESPONSE_DIGITS: u32 = 7;

/// Default residual ring dimension `d`.
const DEFAULT_RESIDUAL_RING_DIMENSION: usize = 128;

/// Minimum Module-SIS output rank enforced on residual Σ-binding matrices
/// (`A_res` and `[B_a | B′_a]`), preventing degenerate rank-1 Ring-SIS at
/// `d = 512` on narrow widths.
pub const MIN_RESIDUAL_SIGMA_BINDING_RANK: usize = 2;

/// Target one-shot fold failure security level in bits (`2^-136`).
const ZK_FOLD_SECURITY_BITS: u32 = 136;

/// Response sizes that a residual rank floor covers before the pad layout is
/// known, and the collision bucket that covers them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ResidualResponseRange {
    /// Signed bit width of every response coefficient (`β∞ < 2^(coeff_bits − 1)`).
    coeff_bits: u32,
    /// Base-two logarithm of the longest response (`N ≤ 2^max_log_len`).
    max_log_len: u32,
    /// Squared Euclidean collision bound `(8 × 192)² H_z` of the largest
    /// response in the range, rounded up to a power of two.
    collision_sq: u128,
}

/// Q64 floor: a signed 19-bit response with `N ≤ 2^20`, for either `D`.
const Q64_RESIDUAL_RESPONSE: ResidualResponseRange = ResidualResponseRange {
    coeff_bits: 19,
    max_log_len: 20,
    collision_sq: 1 << 71,
};

/// Q128 floor at `D = 7` and `d ∈ {128, 256}`: a signed 20-bit response with
/// `N ≤ 2^27`.
const Q128_RESIDUAL_RESPONSE: ResidualResponseRange = ResidualResponseRange {
    coeff_bits: 20,
    max_log_len: 27,
    collision_sq: 1 << 80,
};

impl ResidualResponseRange {
    fn check(
        self,
        profile: SisModulusProfileId,
        n_z: usize,
        z_linf_bound: u32,
    ) -> Result<(), AkitaError> {
        let max_len = 1usize << self.max_log_len;
        let max_coeff = (1u32 << (self.coeff_bits - 1)) - 1;
        if n_z > max_len || z_linf_bound > max_coeff {
            return Err(AkitaError::InvalidSetup(format!(
                "{} residual response (N {n_z}, coefficient cap {z_linf_bound}) exceeds the \
                 signed {}-bit, N <= 2^{} range that its Σ-binding rank floor covers",
                profile.name(),
                self.coeff_bits,
                self.max_log_len,
            )));
        }
        Ok(())
    }
}

/// Whether a Whiteout claim over `modulus` with extension `degree` is
/// supported: Q128 base-field claims and Q64 quadratic-extension claims.
fn supported_claim_field(modulus: SisModulusProfileId, degree: usize) -> bool {
    matches!(
        (modulus, degree),
        (SisModulusProfileId::Q128Offset6A23801F, 1) | (SisModulusProfileId::Q64Offset59, 2)
    )
}

// Compile-time check that every validated `response_digits` value has a defined radius.
const _: () = {
    assert!(sigma_binding_radius(7).is_some());
    assert!(sigma_binding_radius(8).is_some());
};

/// Tunable, validated zero-knowledge configuration for Whiteout.
///
/// Every constructor and `serde::Deserialize` path validates all fields, so an
/// invalid configuration cannot be instantiated or deserialized.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "AkitaZkConfigEncoding")]
pub struct AkitaZkConfig {
    cut_level: u32,
    response_digits: u32,
    residual_ring_dimension: usize,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct AkitaZkConfigEncoding {
    cut_level: u32,
    response_digits: u32,
    residual_ring_dimension: usize,
}

impl TryFrom<AkitaZkConfigEncoding> for AkitaZkConfig {
    type Error = AkitaError;

    fn try_from(raw: AkitaZkConfigEncoding) -> Result<Self, Self::Error> {
        Self::new(
            raw.cut_level,
            raw.response_digits,
            raw.residual_ring_dimension,
        )
    }
}

impl Default for AkitaZkConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl AkitaZkConfig {
    /// Default Whiteout configuration (`cut_level = 3, D = 7, d = 128`).
    pub const DEFAULT: Self = Self {
        cut_level: DEFAULT_ZK_CUT_LEVEL,
        response_digits: DEFAULT_RESPONSE_DIGITS,
        residual_ring_dimension: DEFAULT_RESIDUAL_RING_DIMENSION,
    };

    /// Construct a validated [`AkitaZkConfig`].
    ///
    /// Admits `cut_level ∈ 2..=7`, `response_digits ∈ {7, 8}`,
    /// and `residual_ring_dimension ∈ {128, 256, 512}`.
    pub fn new(
        cut_level: u32,
        response_digits: u32,
        residual_ring_dimension: usize,
    ) -> Result<Self, AkitaError> {
        if !(MIN_ZK_CUT_LEVEL..=MAX_ZK_CUT_LEVEL).contains(&cut_level) {
            return Err(AkitaError::InvalidSetup(format!(
                "Akita ZK cut_level {cut_level} is outside {MIN_ZK_CUT_LEVEL}..={MAX_ZK_CUT_LEVEL}"
            )));
        }
        if !matches!(response_digits, 7 | 8) {
            return Err(AkitaError::InvalidSetup(format!(
                "Akita ZK response_digits {response_digits} must be 7 or 8"
            )));
        }
        if !matches!(residual_ring_dimension, 128 | 256 | 512) {
            return Err(AkitaError::InvalidSetup(format!(
                "Akita ZK residual_ring_dimension {residual_ring_dimension} must be 128, 256, or 512"
            )));
        }
        Ok(Self {
            cut_level,
            response_digits,
            residual_ring_dimension,
        })
    }

    /// Last masked fold level (`0..=cut_level`).
    #[must_use]
    pub const fn cut_level(&self) -> u32 {
        self.cut_level
    }

    /// Balanced radix-16 Σ-response digit count `D` (`7` or `8`).
    #[must_use]
    pub const fn response_digits(&self) -> u32 {
        self.response_digits
    }

    /// Residual ring dimension `d` (`128`, `256`, or `512`).
    #[must_use]
    pub const fn residual_ring_dimension(&self) -> usize {
        self.residual_ring_dimension
    }

    /// Number of masked levels (`cut_level + 1`).
    const fn masked_level_count(&self) -> u32 {
        self.cut_level + 1
    }

    /// Whether fold `target_level` is allowed to consume an incoming setup
    /// prefix under this Whiteout configuration.
    ///
    /// Neither the root (`0`), the cut level (`cut_level`), nor the residual
    /// level after the cut (`cut_level + 1`) may consume a setup prefix: the
    /// cut level cannot inject an offloaded prefix into the residual witness
    /// `w_k`, and the residual level cannot force the cut level to run Stage 3.
    #[must_use]
    pub const fn allows_setup_prefix_at(&self, target_level: usize) -> bool {
        let cut = self.cut_level as usize;
        target_level > 0 && target_level != cut && target_level != cut + 1
    }

    /// Response range that the residual rank floor at `(profile, d)` covers,
    /// or `None` where the floor comes from the coefficient-bound table.
    const fn residual_response_range(
        &self,
        profile: SisModulusProfileId,
        d: usize,
    ) -> Option<ResidualResponseRange> {
        match (profile, self.response_digits, d) {
            (SisModulusProfileId::Q64Offset59, _, _) => Some(Q64_RESIDUAL_RESPONSE),
            (SisModulusProfileId::Q128Offset6A23801F, 7, 128 | 256) => Some(Q128_RESIDUAL_RESPONSE),
            _ => None,
        }
    }

    /// Schedule rank floor for a residual commitment matrix (`A_res` or
    /// `[B_a | B′_a]`). The absolute minimum of two excludes rank-one
    /// Ring-SIS at narrow widths.
    ///
    /// Before the pad layout is known, Q64 and Q128 at `D = 7`, `d ∈ {128,
    /// 256}` size the rank for every response in a fixed range (see
    /// [`Self::check_residual_response`]). The floor is a search starting
    /// point: setup must certify both ranks for the actual collision bound
    /// once the pad layout is known.
    #[must_use]
    pub fn residual_sigma_binding_min_rank(
        &self,
        profile: SisModulusProfileId,
        d: usize,
        width: usize,
    ) -> Option<usize> {
        use crate::sis::{
            min_secure_l2_rank, sis_l2_table_key_for_collision_sq, SisL2TableDigest,
            DEFAULT_SIS_SECURITY_POLICY,
        };
        let Some(range) = self.residual_response_range(profile, d) else {
            let rank = sigma_binding_min_rank_for_digits(profile, d, width, self.response_digits)?;
            return Some(rank.max(MIN_RESIDUAL_SIGMA_BINDING_RANK));
        };
        let key = sis_l2_table_key_for_collision_sq(
            DEFAULT_SIS_SECURITY_POLICY,
            SisL2TableDigest::CURRENT,
            profile,
            u32::try_from(d).ok()?,
            range.collision_sq,
        )?;
        let rank = min_secure_l2_rank(key, u64::try_from(width).ok()?)?;
        Some(rank.max(MIN_RESIDUAL_SIGMA_BINDING_RANK))
    }

    /// Check that a residual response sized at setup lies in the range that
    /// [`Self::residual_sigma_binding_min_rank`] covered for `(profile, d)`.
    ///
    /// A response outside the range can still be sound: soundness comes from
    /// certifying the committed ranks against the actual collision bound.
    /// Call this when that certification fails, to say whether the response
    /// outgrew the floor's range.
    ///
    /// Q64 covers a signed 19-bit response with `N ≤ 2^20`. Q128 at `D = 7`
    /// and `d ∈ {128, 256}` covers a signed 20-bit response with
    /// `N ≤ 2^27`. Other configurations take their floor from the
    /// coefficient-bound table and accept any response.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] naming the range when `n_z` or
    /// `z_linf_bound` exceeds it.
    pub fn check_residual_response(
        &self,
        profile: SisModulusProfileId,
        d: usize,
        n_z: usize,
        z_linf_bound: u32,
    ) -> Result<(), AkitaError> {
        match self.residual_response_range(profile, d) {
            Some(range) => range.check(profile, n_z, z_linf_bound),
            None => Ok(()),
        }
    }

    /// One-shot fold failure target covering `(cut_level + 1) * witness_groups`
    /// masked folds at 136 bits of security (`ZK_FOLD_SECURITY_BITS`).
    pub fn one_shot_fold_target(
        &self,
        witness_groups: usize,
    ) -> Result<FoldFailureTarget, AkitaError> {
        if witness_groups == 0 {
            return Err(AkitaError::InvalidSetup(
                "one-shot fold target requires at least one witness group".into(),
            ));
        }
        let witness_groups_u32 = u32::try_from(witness_groups).map_err(|_| {
            AkitaError::InvalidSetup("witness_groups exceeds u32 for one-shot fold target".into())
        })?;
        let masked_folds = self
            .masked_level_count()
            .checked_mul(witness_groups_u32)
            .ok_or_else(|| {
                AkitaError::InvalidSetup("masked_folds overflow for one-shot fold target".into())
            })?;
        Ok(FoldFailureTarget::OneShot {
            security_bits: ZK_FOLD_SECURITY_BITS,
            masked_folds,
        })
    }
}

#[cfg(test)]
mod config_tests;
#[cfg(test)]
mod tests;
