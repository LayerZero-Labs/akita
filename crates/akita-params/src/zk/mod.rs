//! Whiteout configuration, hiding randomness and response sizing.
//!
//! [`AkitaZkConfig`] validates the public choices. [`AkitaZkL2Plan`] sizes
//! the response and checks the ranks for the supplied layout.

mod hiding;
pub mod l2_plan;
mod residual;
mod schedule;
pub mod transport;

pub use hiding::{
    blinding_cols_for, eval_blinding_cols, outer_blinding_cols, DigitAlphabet, HiddenImage,
    HiddenRows, HIDING_SECURITY_BITS,
};
pub use l2_plan::{AkitaZkL2Input, AkitaZkL2Plan, DEFAULT_PROJECTION_HONEST_ABORT_BITS};
pub use residual::ResidualGeometry;
pub use schedule::{
    witness_group_count, AdmittedZkSchedule, MaskedFoldSizing, ZkOpeningSchedule, MASKED_LOG_BASIS,
};

use akita_error::AkitaError;

use crate::sis::{
    sigma_binding_min_rank_for_digits, sigma_binding_radius, FoldFailureTarget, SisModulusProfileId,
};

/// Base-two logarithm of the residual commitment's hiding alphabet (radix 16).
pub const BLINDING_LOG_BASIS: u32 = 4;

/// Minimum supported zero-knowledge cut level (3 masked levels `0..=2`).
pub const MIN_ZK_CUT_LEVEL: u32 = 2;

/// Maximum supported zero-knowledge cut level (8 masked levels `0..=7`).
pub const MAX_ZK_CUT_LEVEL: u32 = 7;

/// Default cut level (4 masked levels `0..=3`).
pub const DEFAULT_ZK_CUT_LEVEL: u32 = 3;

/// Default balanced radix-16 Σ-response digit count.
pub const DEFAULT_RESPONSE_DIGITS: u32 = 7;

/// Default residual ring dimension `d`.
pub const DEFAULT_RESIDUAL_RING_DIMENSION: usize = 128;

/// Minimum Module-SIS output rank enforced on residual Σ-binding matrices
/// (`A_res` and `[B_a | B′_a]`), preventing degenerate rank-1 Ring-SIS at
/// `d = 512` on narrow widths.
pub const MIN_RESIDUAL_SIGMA_BINDING_RANK: usize = 2;

/// Target one-shot fold failure security level in bits (`2^-136`).
pub const ZK_FOLD_SECURITY_BITS: u32 = 136;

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
    #[must_use]
    pub const fn masked_level_count(&self) -> u32 {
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

    /// Radius in the Q128 schedule’s digit-based rank table. The response
    /// planner independently certifies the actual Euclidean collision radius.
    #[must_use]
    pub const fn sigma_binding_radius(&self) -> u128 {
        match sigma_binding_radius(self.response_digits) {
            Some(radius) => radius,
            None => 0,
        }
    }

    /// Minimum certified 1-based Module-SIS rank for a Σ-binding matrix of ring
    /// dimension `d` and module width `width` at this configuration's digit count.
    #[must_use]
    pub fn sigma_binding_min_rank(
        &self,
        profile: SisModulusProfileId,
        d: usize,
        width: usize,
    ) -> Option<usize> {
        sigma_binding_min_rank_for_digits(profile, d, width, self.response_digits)
    }

    /// Schedule rank floor for a residual commitment matrix (`A_res` or
    /// `[B_a | B′_a]`). The absolute minimum of two excludes rank-one
    /// Ring-SIS at narrow widths. Setup must separately certify both
    /// ranks for the actual collision bound once the pad layout is known.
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
        // Before pad replay, size the usual transport profiles for a signed
        // 19-bit response at N <= 2^20 (Q64) or 20 bits at N <= 2^27 (Q128).
        // These are search floors only. For every profile, including larger
        // boxes, setup independently checks 1536² H_z with the actual widths.
        let collision_sq = match (profile, self.response_digits, d) {
            (SisModulusProfileId::Q64Offset59, _, _) => 1u128 << 71,
            (SisModulusProfileId::Q128Offset6A23801F, 7, 128 | 256) => 1u128 << 80,
            _ => {
                let rank = self.sigma_binding_min_rank(profile, d, width)?;
                return Some(rank.max(MIN_RESIDUAL_SIGMA_BINDING_RANK));
            }
        };
        let key = sis_l2_table_key_for_collision_sq(
            DEFAULT_SIS_SECURITY_POLICY,
            SisL2TableDigest::CURRENT,
            profile,
            u32::try_from(d).ok()?,
            collision_sq,
        )?;
        let rank = min_secure_l2_rank(key, u64::try_from(width).ok()?)?;
        Some(rank.max(MIN_RESIDUAL_SIGMA_BINDING_RANK))
    }

    /// One-shot fold failure target covering `(cut_level + 1) * witness_groups`
    /// masked folds at [`ZK_FOLD_SECURITY_BITS`] bits of security.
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
