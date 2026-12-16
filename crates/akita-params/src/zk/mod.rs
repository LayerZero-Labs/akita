//! Validated zero-knowledge (Whiteout) configuration, opening schedules,
//! hiding-randomness sizing, and residual commitment geometry.
//!
//! Extension seam: zero knowledge (akita#120). Holds the tunable Phase 1
//! operating point ([`AkitaZkConfig`]), schedule admission
//! ([`ZkOpeningSchedule`]), leftover-hash-lemma randomness sizing
//! ([`blinding_cols_for`]), and residual geometry
//! ([`ResidualGeometry`]) without pulling any prover or RNG dependencies into
//! `akita-params`.

mod hiding;
pub mod l2_plan;
mod residual;
mod schedule;

pub use hiding::{
    blinding_cols_for, eval_blinding_cols, outer_blinding_cols, DigitAlphabet, HiddenImage,
    HiddenRows, HIDING_SECURITY_BITS,
};
pub use l2_plan::{
    AkitaZkL2Input, AkitaZkL2Plan, DEFAULT_BOX_CAP_FAILURE_BITS, DEFAULT_CHALLENGE_OP_NORM,
    DEFAULT_PROJECTION_HONEST_ABORT_BITS, DEFAULT_WEAK_OPENING_FACTOR,
};
pub use residual::ResidualGeometry;
pub use schedule::{
    witness_group_count, AdmittedZkSchedule, MaskedFoldSizing, ZkOpeningSchedule,
    BLINDING_LOG_BASIS, MASKED_LOG_BASIS,
};

use akita_error::AkitaError;

use crate::sis::{
    sigma_binding_min_rank_for_digits, sigma_binding_radius, FoldFailureTarget, SisModulusProfileId,
};

/// Minimum supported zero-knowledge cut level (3 masked levels `0..=2`).
pub const MIN_ZK_CUT_LEVEL: u32 = 2;

/// Maximum supported zero-knowledge cut level (8 masked levels `0..=7`).
pub const MAX_ZK_CUT_LEVEL: u32 = 7;

/// Default locked Phase 1 cut level (4 masked levels `0..=3`).
pub const DEFAULT_ZK_CUT_LEVEL: u32 = 3;

/// Default locked Phase 1 balanced radix-16 Σ-response digit count.
pub const DEFAULT_RESPONSE_DIGITS: u32 = 7;

/// Minimum supported Rej1 scaling factor `α`.
pub const MIN_REJ1_ALPHA: u32 = 1;

/// Maximum supported Rej1 scaling factor `α`.
pub const MAX_REJ1_ALPHA: u32 = 4096;

/// Default locked Phase 1 Rej1 scaling factor `α`.
pub const DEFAULT_REJ1_ALPHA: u32 = 80;

/// Default locked Phase 1 residual ring dimension `d`.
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
    rej1_alpha: u32,
    residual_ring_dimension: usize,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct AkitaZkConfigEncoding {
    cut_level: u32,
    response_digits: u32,
    rej1_alpha: u32,
    residual_ring_dimension: usize,
}

impl TryFrom<AkitaZkConfigEncoding> for AkitaZkConfig {
    type Error = AkitaError;

    fn try_from(raw: AkitaZkConfigEncoding) -> Result<Self, Self::Error> {
        Self::new(
            raw.cut_level,
            raw.response_digits,
            raw.rej1_alpha,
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
    /// Locked Phase 1 default operating point (`cut_level = 3, D = 7, α = 80, d = 128`).
    pub const DEFAULT: Self = Self {
        cut_level: DEFAULT_ZK_CUT_LEVEL,
        response_digits: DEFAULT_RESPONSE_DIGITS,
        rej1_alpha: DEFAULT_REJ1_ALPHA,
        residual_ring_dimension: DEFAULT_RESIDUAL_RING_DIMENSION,
    };

    /// Construct a validated [`AkitaZkConfig`].
    ///
    /// Admits `cut_level ∈ 2..=7`, `response_digits ∈ {7, 8}`,
    /// `rej1_alpha ∈ 1..=4096`, and `residual_ring_dimension ∈ {128, 256, 512}`.
    pub fn new(
        cut_level: u32,
        response_digits: u32,
        rej1_alpha: u32,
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
        if !(MIN_REJ1_ALPHA..=MAX_REJ1_ALPHA).contains(&rej1_alpha) {
            return Err(AkitaError::InvalidSetup(format!(
                "Akita ZK rej1_alpha {rej1_alpha} is outside {MIN_REJ1_ALPHA}..={MAX_REJ1_ALPHA}"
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
            rej1_alpha,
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

    /// Rejection-sampling scaling parameter `α` (`1..=4096`).
    #[must_use]
    pub const fn rej1_alpha(&self) -> u32 {
        self.rej1_alpha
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

    /// Exact Σ-binding collision radius `4 * Γ_Δ * B(D)` for this configuration.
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

    /// Minimum Module-SIS rank the schedule requires of a residual commitment
    /// matrix (`A_res` or `[B_a | B′_a]`), floored at
    /// [`MIN_RESIDUAL_SIGMA_BINDING_RANK`] (`2`) so `d = 512` keeps Module-SIS
    /// rank `>= 2` instead of collapsing to rank-1 Ring-SIS on narrow widths.
    ///
    /// On `Q64Offset59` this is the ℓ₂-table rank at
    /// `DEFAULT_WEAK_OPENING_FACTOR² * (q - 1)`, which covers every admitted
    /// plan there. On every other profile it is the digit-table rank
    /// ([`Self::sigma_binding_min_rank`]), whose radius `4 * Γ_Δ * B(D)` presumes
    /// a `D`-digit response. No verifier check enforces that digit range (the
    /// verifier checks `‖z‖₂² <= H_z`), so there this value is a planning floor:
    /// the planner sizes the residual ranks with it, and the binding certificate
    /// is the ℓ₂ check of `AkitaZkSetup::new` against the plan's `H_z`.
    #[must_use]
    pub fn residual_sigma_binding_min_rank(
        &self,
        profile: SisModulusProfileId,
        d: usize,
        width: usize,
    ) -> Option<usize> {
        let rank = if profile == SisModulusProfileId::Q64Offset59 {
            use crate::sis::{
                min_secure_l2_rank, sis_l2_table_key_for_collision_sq, SisL2TableDigest,
                DEFAULT_SIS_SECURITY_POLICY,
            };
            // The schedule precedes the response plan. Every admitted single-limb
            // plan proves H_z < q, so this bucket covers every such plan.
            let bound = u128::from(DEFAULT_WEAK_OPENING_FACTOR).pow(2) * (profile.modulus() - 1);
            let key = sis_l2_table_key_for_collision_sq(
                DEFAULT_SIS_SECURITY_POLICY,
                SisL2TableDigest::CURRENT,
                profile,
                u32::try_from(d).ok()?,
                bound,
            )?;
            min_secure_l2_rank(key, u64::try_from(width).ok()?)?
        } else {
            self.sigma_binding_min_rank(profile, d, width)?
        };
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
mod tests {
    use super::*;

    #[test]
    fn default_matches_locked_phase1_operating_point() {
        let cfg = AkitaZkConfig::default();
        assert_eq!(cfg, AkitaZkConfig::DEFAULT);
        assert_eq!(cfg.cut_level(), 3);
        assert_eq!(cfg.response_digits(), 7);
        assert_eq!(cfg.rej1_alpha(), 80);
        assert_eq!(cfg.residual_ring_dimension(), 128);
        assert_eq!(cfg.masked_level_count(), 4);
        assert_eq!(cfg.sigma_binding_radius(), 60_702_204_224);
        assert_eq!(
            cfg.one_shot_fold_target(1).unwrap(),
            FoldFailureTarget::OneShot {
                security_bits: ZK_FOLD_SECURITY_BITS,
                masked_folds: 4,
            }
        );

        let json = serde_json::to_string(&cfg).unwrap();
        let roundtrip: AkitaZkConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(roundtrip, cfg);
    }

    #[test]
    fn valid_non_default_tuning_points_succeed() {
        let cfg = AkitaZkConfig::new(2, 8, 512, 256).unwrap();
        assert_eq!(cfg.cut_level(), 2);
        assert_eq!(cfg.response_digits(), 8);
        assert_eq!(cfg.rej1_alpha(), 512);
        assert_eq!(cfg.residual_ring_dimension(), 256);
        assert_eq!(cfg.masked_level_count(), 3);
        assert_eq!(cfg.sigma_binding_radius(), 971_235_270_976);
        assert_eq!(
            cfg.one_shot_fold_target(3).unwrap(),
            FoldFailureTarget::OneShot {
                security_bits: ZK_FOLD_SECURITY_BITS,
                masked_folds: 9,
            }
        );
        assert_eq!(
            cfg.sigma_binding_min_rank(SisModulusProfileId::Q128Offset6A23801F, 256, 613),
            Some(4)
        );
        assert_eq!(
            AkitaZkConfig::DEFAULT.sigma_binding_min_rank(
                SisModulusProfileId::Q128Offset6A23801F,
                128,
                6_149
            ),
            Some(7)
        );

        // Boundary alpha values and d = 512 are accepted.
        assert!(AkitaZkConfig::new(2, 7, 1, 128).is_ok());
        assert!(AkitaZkConfig::new(3, 8, 4096, 256).is_ok());

        let cfg_512_d7 = AkitaZkConfig::new(3, 7, 80, 512).unwrap();
        assert_eq!(cfg_512_d7.residual_ring_dimension(), 512);
        // Raw table gives rank 1 at narrow width 4, while residual rank enforces >= 2.
        assert_eq!(
            cfg_512_d7.sigma_binding_min_rank(SisModulusProfileId::Q128Offset6A23801F, 512, 4),
            Some(1)
        );
        assert_eq!(
            cfg_512_d7.residual_sigma_binding_min_rank(
                SisModulusProfileId::Q128Offset6A23801F,
                512,
                4
            ),
            Some(2)
        );
        assert_eq!(
            cfg_512_d7.residual_sigma_binding_min_rank(
                SisModulusProfileId::Q128Offset6A23801F,
                512,
                157_102
            ),
            Some(2)
        );
        assert_eq!(
            cfg_512_d7.residual_sigma_binding_min_rank(
                SisModulusProfileId::Q128Offset6A23801F,
                512,
                157_103
            ),
            Some(3)
        );

        let cfg_512_d8 = AkitaZkConfig::new(2, 8, 512, 512).unwrap();
        assert_eq!(cfg_512_d8.residual_ring_dimension(), 512);
        assert_eq!(
            cfg_512_d8.sigma_binding_min_rank(SisModulusProfileId::Q128Offset6A23801F, 512, 3),
            Some(1)
        );
        assert_eq!(
            cfg_512_d8.residual_sigma_binding_min_rank(
                SisModulusProfileId::Q128Offset6A23801F,
                512,
                3
            ),
            Some(2)
        );
        assert_eq!(
            cfg_512_d8.residual_sigma_binding_min_rank(
                SisModulusProfileId::Q128Offset6A23801F,
                512,
                306
            ),
            Some(2)
        );
        assert_eq!(
            cfg_512_d8.residual_sigma_binding_min_rank(
                SisModulusProfileId::Q128Offset6A23801F,
                512,
                307
            ),
            Some(3)
        );

        for sample in [cfg, cfg_512_d7, cfg_512_d8] {
            let json = serde_json::to_string(&sample).unwrap();
            let roundtrip: AkitaZkConfig = serde_json::from_str(&json).unwrap();
            assert_eq!(roundtrip, sample);
        }
    }

    #[test]
    fn invalid_values_are_rejected_by_constructor_and_serde() {
        let cases = [
            // Invalid cut levels below and above the supported interval.
            (0, 7, 80, 128),
            (1, 7, 80, 128),
            (MAX_ZK_CUT_LEVEL + 1, 7, 80, 128),
            // Invalid response_digits: 0, 6, 9
            (3, 0, 80, 128),
            (3, 6, 80, 128),
            (3, 9, 80, 128),
            // Invalid rej1_alpha: 0, 4097
            (3, 7, 0, 128),
            (3, 7, 4097, 128),
            // Invalid residual_ring_dimension: 64, 1024
            (3, 7, 80, 64),
            (3, 7, 80, 1024),
        ];

        for (cut_level, response_digits, rej1_alpha, residual_ring_dimension) in cases {
            assert!(
                AkitaZkConfig::new(
                    cut_level,
                    response_digits,
                    rej1_alpha,
                    residual_ring_dimension,
                )
                .is_err(),
                "constructor accepted invalid ({cut_level}, {response_digits}, {rej1_alpha}, {residual_ring_dimension})"
            );

            let json = format!(
                r#"{{"cut_level":{cut_level},"response_digits":{response_digits},"rej1_alpha":{rej1_alpha},"residual_ring_dimension":{residual_ring_dimension}}}"#
            );
            assert!(
                serde_json::from_str::<AkitaZkConfig>(&json).is_err(),
                "serde accepted invalid {json}"
            );
        }
    }

    #[test]
    fn cut_three_and_four_price_every_masked_fold_for_sweep_parameters() {
        for cut in [3, 4] {
            for alpha in [24, 32, 80] {
                for d in [128, 256] {
                    let cfg = AkitaZkConfig::new(cut, 7, alpha, d).unwrap();
                    assert_eq!(cfg.masked_level_count(), cut + 1);
                    assert_eq!(
                        cfg.one_shot_fold_target(2).unwrap(),
                        FoldFailureTarget::OneShot {
                            security_bits: ZK_FOLD_SECURITY_BITS,
                            masked_folds: 2 * (cut + 1),
                        },
                    );
                }
            }
        }
    }

    #[test]
    fn one_shot_fold_target_validates_witness_groups_and_computes_product() {
        let default_cfg = AkitaZkConfig::DEFAULT;
        assert!(default_cfg.one_shot_fold_target(0).is_err());
        assert_eq!(
            default_cfg.one_shot_fold_target(5).unwrap(),
            FoldFailureTarget::OneShot {
                security_bits: ZK_FOLD_SECURITY_BITS,
                masked_folds: 20,
            }
        );

        let cut2 = AkitaZkConfig::new(2, 7, 80, 128).unwrap();
        assert!(cut2.one_shot_fold_target(0).is_err());
        assert_eq!(
            cut2.one_shot_fold_target(4).unwrap(),
            FoldFailureTarget::OneShot {
                security_bits: ZK_FOLD_SECURITY_BITS,
                masked_folds: 12,
            }
        );

        // Overflow on `masked_level_count * witness_groups` is rejected.
        assert!(default_cfg
            .one_shot_fold_target((u32::MAX / 4) as usize + 1)
            .is_err());
    }

    #[test]
    fn allows_setup_prefix_at_forbids_root_cut_and_cut_successor() {
        let cut2 = AkitaZkConfig::new(2, 7, 80, 128).unwrap();
        assert!(!cut2.allows_setup_prefix_at(0));
        assert!(cut2.allows_setup_prefix_at(1));
        assert!(!cut2.allows_setup_prefix_at(2));
        assert!(!cut2.allows_setup_prefix_at(3));
        assert!(cut2.allows_setup_prefix_at(4));

        let cut3 = AkitaZkConfig::DEFAULT;
        assert!(!cut3.allows_setup_prefix_at(0));
        assert!(cut3.allows_setup_prefix_at(1));
        assert!(cut3.allows_setup_prefix_at(2));
        assert!(!cut3.allows_setup_prefix_at(3));
        assert!(!cut3.allows_setup_prefix_at(4));
        assert!(cut3.allows_setup_prefix_at(5));
    }
}
