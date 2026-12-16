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
    check_transport_mod5_crt_range, transport_mod5_scale_k, AkitaZkL2Input, AkitaZkL2Plan,
    AkitaZkTransportL2Plan, DEFAULT_BOX_CAP_FAILURE_BITS, DEFAULT_CHALLENGE_OP_NORM,
    DEFAULT_PROJECTION_HONEST_ABORT_BITS, DEFAULT_WEAK_OPENING_FACTOR,
    TRANSPORT_MOD5_CRT_HALF_MODULUS, TRANSPORT_MOD5_SIGMA_U, TRANSPORT_MOD5_WEAK_OPENING_FACTOR,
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

/// Terminal $\Sigma$-protocol response sampler mode.
///
/// Defaults to [`SigmaSamplerMode::Rej1`]. Selecting
/// [`SigmaSamplerMode::TransportMod5`] enables the flagged mod-5 $R_{64}$
/// iterative transport sampler (candidate C1) and binds it into schedule
/// descriptors, manifests (`AKZKMD03`), and tail digests.
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    Hash,
    PartialOrd,
    Ord,
    serde::Serialize,
    serde::Deserialize,
)]
pub enum SigmaSamplerMode {
    /// Stock one-sided `Rej1` sampler with sparse `(31, 11)` $R_{64}$ challenge.
    #[default]
    Rej1,
    /// Mod-5 two-step-size iterative transport sampler on $R_{64}$ with clear $z_u \in [-22, 21]^{64}$.
    TransportMod5,
}

impl SigmaSamplerMode {
    /// Whether this is the default `Rej1` mode.
    #[must_use]
    pub const fn is_rej1(&self) -> bool {
        matches!(self, Self::Rej1)
    }

    /// Canonical 1-byte tag used in descriptors and binary manifests.
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::Rej1 => 0,
            Self::TransportMod5 => 1,
        }
    }

    /// Decode a canonical 1-byte tag.
    #[must_use]
    pub const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::Rej1),
            1 => Some(Self::TransportMod5),
            _ => None,
        }
    }

    /// Weak-opening collision multiplier `4 * Gamma_Delta`.
    #[must_use]
    pub const fn weak_opening_factor(self) -> u64 {
        match self {
            Self::Rej1 => DEFAULT_WEAK_OPENING_FACTOR,
            Self::TransportMod5 => TRANSPORT_MOD5_WEAK_OPENING_FACTOR,
        }
    }
}

/// Tunable, validated zero-knowledge configuration for Whiteout.
///
/// Every constructor and `serde::Deserialize` path validates all fields, so an
/// invalid configuration cannot be instantiated or deserialized.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(into = "AkitaZkConfigEncoding", try_from = "AkitaZkConfigEncoding")]
pub struct AkitaZkConfig {
    cut_level: u32,
    response_digits: u32,
    rej1_alpha: u32,
    residual_ring_dimension: usize,
    sampler_mode: SigmaSamplerMode,
}

/// Bit position of the sampler mode tag inside the serialized `rej1_alpha` word.
const ENCODED_SAMPLER_MODE_SHIFT: u32 = 24;
/// Mask of the acceptance parameter inside the serialized `rej1_alpha` word.
const ENCODED_REJ1_ALPHA_MASK: u32 = (1 << ENCODED_SAMPLER_MODE_SHIFT) - 1;
// The acceptance parameter never reaches the tag byte.
const _: () = assert!(MAX_REJ1_ALPHA <= ENCODED_REJ1_ALPHA_MASK);

/// Serialized form of [`AkitaZkConfig`], used in both directions.
///
/// It has exactly four fields in every sampler mode, so codecs that are not
/// self-describing (the binary verifier catalog view) read back what they wrote.
/// The serialized `rej1_alpha` word carries the acceptance parameter in its low
/// 24 bits and the [`SigmaSamplerMode`] tag in its high byte. `Rej1` has tag 0,
/// so a default-mode configuration serializes to the same bytes as before the
/// sampler mode existed. An unknown tag is rejected on decode.
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct AkitaZkConfigEncoding {
    cut_level: u32,
    response_digits: u32,
    rej1_alpha: u32,
    residual_ring_dimension: usize,
}

impl From<AkitaZkConfig> for AkitaZkConfigEncoding {
    fn from(cfg: AkitaZkConfig) -> Self {
        Self {
            cut_level: cfg.cut_level,
            response_digits: cfg.response_digits,
            rej1_alpha: cfg.rej1_alpha
                | (u32::from(cfg.sampler_mode.tag()) << ENCODED_SAMPLER_MODE_SHIFT),
            residual_ring_dimension: cfg.residual_ring_dimension,
        }
    }
}

impl TryFrom<AkitaZkConfigEncoding> for AkitaZkConfig {
    type Error = AkitaError;

    fn try_from(raw: AkitaZkConfigEncoding) -> Result<Self, Self::Error> {
        let [tag, ..] = raw.rej1_alpha.to_be_bytes();
        let sampler_mode = SigmaSamplerMode::from_tag(tag).ok_or_else(|| {
            AkitaError::InvalidSetup(format!(
                "Akita ZK encoded rej1_alpha word carries unknown sampler mode tag {tag}"
            ))
        })?;
        Self::new_with_sampler(
            raw.cut_level,
            raw.response_digits,
            raw.rej1_alpha & ENCODED_REJ1_ALPHA_MASK,
            raw.residual_ring_dimension,
            sampler_mode,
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
        sampler_mode: SigmaSamplerMode::Rej1,
    };

    /// Construct a validated [`AkitaZkConfig`] using the default [`SigmaSamplerMode::Rej1`].
    ///
    /// Admits `cut_level ∈ 2..=7`, `response_digits ∈ {7, 8}`,
    /// `rej1_alpha ∈ 1..=4096`, and `residual_ring_dimension ∈ {128, 256, 512}`.
    pub fn new(
        cut_level: u32,
        response_digits: u32,
        rej1_alpha: u32,
        residual_ring_dimension: usize,
    ) -> Result<Self, AkitaError> {
        Self::new_with_sampler(
            cut_level,
            response_digits,
            rej1_alpha,
            residual_ring_dimension,
            SigmaSamplerMode::Rej1,
        )
    }

    /// Construct a validated [`AkitaZkConfig`] with an explicit [`SigmaSamplerMode`].
    pub fn new_with_sampler(
        cut_level: u32,
        response_digits: u32,
        rej1_alpha: u32,
        residual_ring_dimension: usize,
        sampler_mode: SigmaSamplerMode,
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
            sampler_mode,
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

    /// Selected terminal $\Sigma$-protocol sampler mode.
    #[must_use]
    pub const fn sampler_mode(&self) -> SigmaSamplerMode {
        self.sampler_mode
    }

    /// Weak-opening collision multiplier `4 * Gamma_Delta` for this mode.
    #[must_use]
    pub const fn weak_opening_factor(&self) -> u64 {
        self.sampler_mode.weak_opening_factor()
    }

    /// Largest completion response digit box `B` admitted for
    /// `self.response_digits()` and `self.sampler_mode()`:
    /// `floor(sigma_binding_radius(D) / weak_opening_factor)`, with the
    /// coefficientwise ($\ell_\infty$) table radius. This cap is an additional,
    /// conservative admission condition on the selected catalog row. It is not a
    /// bound on the extracted response: the verifier enforces the exact Euclidean
    /// bound on the response, and binding of the tail matrices at that radius is
    /// certified at setup against the Euclidean table with the mode's
    /// weak-opening factor (`akita-zk-common/src/backend/setup.rs`).
    #[must_use]
    pub const fn max_certified_response_box(&self) -> u128 {
        self.sigma_binding_radius() / (self.weak_opening_factor() as u128)
    }

    /// Return whether a completion preset whose balanced-digit box is
    /// `certified_box_abs_max` passes the digit-box admission condition
    /// `weak_opening_factor * B <= sigma_binding_radius(D)` (coefficientwise
    /// table radius). A conservative filter on the catalog row, not a bound on
    /// the extracted response and not a step of the soundness argument.
    #[must_use]
    pub const fn admits_certified_response_box(&self, certified_box_abs_max: u128) -> bool {
        match certified_box_abs_max.checked_mul(self.weak_opening_factor() as u128) {
            Some(radius) => radius <= self.sigma_binding_radius(),
            None => false,
        }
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

    /// Minimum certified Module-SIS rank for a residual Σ-binding commitment
    /// matrix (`A_res` or `[B_a | B′_a]`), floored at
    /// [`MIN_RESIDUAL_SIGMA_BINDING_RANK`] (`2`) so `d = 512` keeps Module-SIS
    /// rank `>= 2` instead of collapsing to rank-1 Ring-SIS on narrow widths.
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
            let bound = u128::from(self.sampler_mode.weak_opening_factor()).pow(2)
                * (profile.modulus() - 1);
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

    /// The four serialized fields of the configuration before the sampler mode existed.
    #[derive(serde::Serialize)]
    struct FourFieldEncoding {
        cut_level: u32,
        response_digits: u32,
        rej1_alpha: u32,
        residual_ring_dimension: usize,
    }

    fn four_fields(rej1_alpha: u32) -> String {
        serde_json::to_string(&FourFieldEncoding {
            cut_level: 3,
            response_digits: 7,
            rej1_alpha,
            residual_ring_dimension: 256,
        })
        .unwrap()
    }

    #[test]
    fn default_mode_serializes_as_the_four_field_encoding() {
        let cfg = AkitaZkConfig::new(3, 7, 32, 256).unwrap();
        assert_eq!(serde_json::to_string(&cfg).unwrap(), four_fields(32));
    }

    #[test]
    fn transport_mode_rides_in_the_high_byte_of_the_alpha_word() {
        let cfg = AkitaZkConfig::new_with_sampler(3, 7, 32, 256, SigmaSamplerMode::TransportMod5)
            .unwrap();
        let json = serde_json::to_string(&cfg).unwrap();
        assert_eq!(json, four_fields(32 | (1 << 24)));
        let decoded: AkitaZkConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, cfg);
        assert_eq!(decoded.rej1_alpha(), 32);
        assert_eq!(decoded.sampler_mode(), SigmaSamplerMode::TransportMod5);
    }

    #[test]
    fn unknown_mode_tag_and_extra_field_are_rejected() {
        let unknown_tag = four_fields(32 | (2 << 24));
        assert!(serde_json::from_str::<AkitaZkConfig>(&unknown_tag).is_err());
        let extra_field = r#"{"cut_level":3,"response_digits":7,"rej1_alpha":32,"residual_ring_dimension":256,"sampler_mode":"TransportMod5"}"#;
        assert!(serde_json::from_str::<AkitaZkConfig>(extra_field).is_err());
    }

    #[test]
    fn sampler_mode_default_off_and_s1_certified_box_bounds() {
        let default_cfg = AkitaZkConfig::new(3, 7, 32, 256).unwrap();
        assert_eq!(default_cfg.sampler_mode(), SigmaSamplerMode::Rej1);
        assert_eq!(
            default_cfg.weak_opening_factor(),
            DEFAULT_WEAK_OPENING_FACTOR
        );
        // Default JSON has no sampler_mode field so existing configs stay byte-identical.
        let json = serde_json::to_string(&default_cfg).unwrap();
        assert!(!json.contains("sampler_mode"));
        let decoded: AkitaZkConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, default_cfg);

        let transport_cfg =
            AkitaZkConfig::new_with_sampler(3, 7, 32, 256, SigmaSamplerMode::TransportMod5)
                .unwrap();
        // Transport JSON carries the mode inside the alpha word, with no extra field, and round-trips.
        let json = serde_json::to_string(&transport_cfg).unwrap();
        assert!(!json.contains("sampler_mode"));
        let decoded: AkitaZkConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, transport_cfg);
        assert_eq!(transport_cfg.weak_opening_factor(), 3520);
        assert_eq!(transport_cfg.max_certified_response_box(), 17_244_944);
        // Z20..Z23 at lb=8 (n=3) have certified box 8,421,504 -> admitted.
        assert!(
            transport_cfg.admits_certified_response_box(crate::sis::balanced_digit_abs_max(8, 3))
        );
        // Z24 at lb=4 (n=7 due to symmetric centering) has certified box 143,165,576 -> rejected.
        assert!(
            !transport_cfg.admits_certified_response_box(crate::sis::balanced_digit_abs_max(4, 7))
        );
        // Z24 at lb=5 (n=5, tightest lb in 3..=16) has certified box 17,318,416 -> rejected.
        assert!(
            !transport_cfg.admits_certified_response_box(crate::sis::balanced_digit_abs_max(5, 5))
        );
    }
}
