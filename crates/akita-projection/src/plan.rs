//! Exact-rational pre-certified projection plans over `Q128Offset6A23801F`.
//!
//! [`ProjectionPlan::select`] chooses a pre-certified structured ternary
//! projection topology for any power-of-two domain `2^nu_z` (`nu_z ∈ 10..=26`)
//! and arbitrary `(h_z_bound, z_abs_cap, honest_abort_bits)` in **O(1)** time,
//! verifying every exact-rational soundness and deterministic `i64`
//! non-overflow invariant before admitting the plan:
//!
//! 1. **Honest cap:** `C_z = ceil(H_z * M_num / 2^32)` from pre-certified
//!    moment bounds at `honest_abort_bits ∈ 1..=129`.
//! 2. **Integer lift (`Q_z < q`):** `Q_z = ceil((C_z + 1) * 2^64 / rho_lb_num) < q`,
//!    where `rho_lb_num / 2^64 <= rho_exact` is a strict lower bound on the
//!    certified `fastbool-params` rational `rho`.
//! 3. **Lemma A (`2 * (tau_{i+1} - 1) < tau_i`):** exact strict inequality
//!    across all stages with minimal `tau_i = (2 * floor(sqrt(C_z)) + 1) * 2^(L - i)`.
//! 4. **Lemma B (`fan_in_i * (tau_i - 1) <= (q - 1) / 2`):** exact modular
//!    non-wraparound across every layer.
//! 5. **Comparison-chain non-clipping:** `9 * C_z < q^2` and
//!    `9 * Q_z * peak <= q^2` using exact `U256` arithmetic.
//! 6. **Deterministic `i64` non-overflow:** starting from `|z_a| <= z_abs_cap`,
//!    `det_l = z_abs_cap * prod_{j < l} (c_in_j * radix_j) <= i64::MAX` at every
//!    layer `l = 1..=L`.
//!
//! The construction and exact-rational `fastbool-params` certifier come from
//! Quang Dao's [FastBool]. [Projection Certificates] formalizes the
//! construction's soundness and completeness proofs in Lean.
//!
//! [FastBool]: https://github.com/quangvdao/fast-bool
//! [Projection Certificates]: https://github.com/quangvdao/projection-certificates

use akita_error::AkitaError;
use serde::{Deserialize, Serialize};

use crate::arith::U256;

/// Production Akita 128-bit prime `Q128Offset6A23801F = 2^128 - 0x6a23801f`.
pub const Q128_MODULUS: u128 = u128::MAX - 0x6A23_801E;

/// Half-modulus `(Q128_MODULUS - 1) / 2` for centered integer lifts.
pub const HALF_Q128: u128 = (Q128_MODULUS - 1) / 2;

/// Minimum supported log2 domain size (`2^10 = 1,024`).
pub const MIN_NU_Z: u32 = 10;

/// Maximum supported log2 domain size (`2^26 = 67,108,864`).
pub const MAX_NU_Z: u32 = 26;

/// Minimum `nu_z` that uses the primary 3-layer topology `FB 4g × (43, 43, 40)`.
pub const THREE_LAYER_MIN_NU_Z: u32 = 14;

/// Maximum number of layers in any certified topology.
pub const MAX_LAYERS: usize = 3;

/// Certified soundness floor in bits (`<= 2^-136.039` for 3L, `<= 2^-136.058` for 2L).
pub const CERTIFIED_SOUNDNESS_BITS: u32 = 136;

/// Maximum supported honest-abort security level in bits (`2^-129`).
pub const MAX_HONEST_ABORT_BITS: u32 = 129;

/// Denominator shift (`2^64`) for pre-certified `rho` lower bounds.
pub const RHO_LB_SHIFT: u32 = 64;

/// Denominator shift (`2^32`) for pre-certified honest-cap multipliers.
pub const CAP_MULT_SHIFT: u32 = 32;

/// Pre-certified honest-cap multiplier tier `(abort_bits, moment_order_p, mult_num)`
/// where `(mult_num / 2^32)^p >= g * 2^abort_bits * prod_i (c_i / 2)_p`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HonestCapTier {
    /// Certified honest-abort probability bound `2^-abort_bits`.
    pub abort_bits: u32,
    /// Moment order `p` that minimizes the Markov cap bound.
    pub moment_order: u32,
    /// Numerator of the conservative rational multiplier `mult_num / 2^32`.
    pub mult_num: u128,
}

/// Static exact-rational certificate metadata for a structured ternary topology.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CertifiedTopology {
    /// Human-readable topology name.
    pub name: &'static str,
    /// Certificate digest emitted by `fastbool-params certify`.
    pub certificate_hash: &'static str,
    /// Number of independent groups `g`.
    pub groups: usize,
    /// Number of layers `L` (`2` or `3`).
    pub num_layers: usize,
    /// Output channel widths per layer (`widths[..num_layers]`).
    pub widths: [usize; MAX_LAYERS],
    /// Exact grid exponent `e` in `rho_exact = (1/1024)^L * (33/32)^e`.
    pub rho_grid_exponent: u32,
    /// Conservative lower-bound numerator `rho_lb = rho_lb_num / 2^64 <= rho_exact`.
    pub rho_lb_num: u128,
    /// Certified soundness floor in bits.
    pub soundness_bits: u32,
    /// Exact numerator of `peak = max_k prod_{j < k} (121 * width_j / 500)`.
    pub comparison_peak_num: u128,
    /// Exact denominator of `peak`.
    pub comparison_peak_den: u128,
    /// Sorted honest-cap multiplier tiers (ascending by `abort_bits`).
    pub honest_tiers: &'static [HonestCapTier],
}

/// Exact-rational honest-cap tiers for 3-layer `FB 4g × (43, 43, 40)`.
const THREE_LAYER_TIERS: &[HonestCapTier] = &[
    HonestCapTier {
        abort_bits: 40,
        moment_order: 27,
        mult_num: 456_451_947_108_476,
    },
    HonestCapTier {
        abort_bits: 64,
        moment_order: 36,
        mult_num: 776_323_059_970_315,
    },
    HonestCapTier {
        abort_bits: 80,
        moment_order: 42,
        mult_num: 1_033_061_247_539_865,
    },
    HonestCapTier {
        abort_bits: 128,
        moment_order: 57,
        mult_num: 2_030_074_128_612_032,
    },
    HonestCapTier {
        abort_bits: 129,
        moment_order: 58,
        mult_num: 2_054_617_581_090_480,
    },
];

/// Exact-rational honest-cap tiers for 2-layer `FB 4g × (43, 40)`.
const TWO_LAYER_TIERS: &[HonestCapTier] = &[
    HonestCapTier {
        abort_bits: 40,
        moment_order: 35,
        mult_num: 13_016_445_601_829,
    },
    HonestCapTier {
        abort_bits: 64,
        moment_order: 47,
        mult_num: 19_566_030_814_941,
    },
    HonestCapTier {
        abort_bits: 80,
        moment_order: 55,
        mult_num: 24_313_246_733_535,
    },
    HonestCapTier {
        abort_bits: 128,
        moment_order: 77,
        mult_num: 40_430_542_550_388,
    },
    HonestCapTier {
        abort_bits: 129,
        moment_order: 77,
        mult_num: 40_796_137_772_823,
    },
];

/// Primary 3-layer topology `FB 4g × (43, 43, 40)` for `nu_z ∈ 14..=26`.
///
/// Certified by `fastbool-params certify --groups 4 --widths 43,43,40`:
/// - `rho_exact = (1/1024)^3 * (33/32)^767 ≈ 16.56756354678`
/// - `soundness <= 2^-136.039457` (zero PoW bits required on `seed_Pi`)
/// - `peak = (121*43/500)^2 * (121*40/500) = 131_024_651_560 / 125_000_000`
pub const TOPOLOGY_3L_4X_43_43_40: CertifiedTopology = CertifiedTopology {
    name: "FB 4g x (43, 43, 40)",
    certificate_hash: "f0737abc72ed49c37946",
    groups: 4,
    num_layers: 3,
    widths: [43, 43, 40],
    rho_grid_exponent: 767,
    rho_lb_num: 305_617_604_672_382_441_787,
    soundness_bits: CERTIFIED_SOUNDNESS_BITS,
    comparison_peak_num: 131_024_651_560,
    comparison_peak_den: 125_000_000,
    honest_tiers: THREE_LAYER_TIERS,
};

/// Small-domain 2-layer topology `FB 4g × (43, 40)` for `nu_z ∈ 10..=13`.
///
/// Certified by `fastbool-params certify --groups 4 --widths 43,40`:
/// - `rho_exact = (1/1024)^2 * (33/32)^476 ≈ 2.19101720722`
/// - `soundness <= 2^-136.058088` (zero PoW bits required on `seed_Pi`)
/// - `peak = (121*43/500) * (121*40/500) = 25_182_520 / 250_000`
pub const TOPOLOGY_2L_4X_43_40: CertifiedTopology = CertifiedTopology {
    name: "FB 4g x (43, 40)",
    certificate_hash: "674909441219c29aa3ad",
    groups: 4,
    num_layers: 2,
    widths: [43, 40, 0],
    rho_grid_exponent: 476,
    rho_lb_num: 40_417_133_682_737_454_730,
    soundness_bits: CERTIFIED_SOUNDNESS_BITS,
    comparison_peak_num: 25_182_520,
    comparison_peak_den: 250_000,
    honest_tiers: TWO_LAYER_TIERS,
};

mod certificate;

impl CertifiedTopology {
    /// Active layer widths (`&self.widths[..self.num_layers]`).
    #[inline]
    #[must_use]
    pub fn active_widths(&self) -> &[usize] {
        &self.widths[..self.num_layers]
    }

    /// Look up the tightest certified honest-cap tier with `tier.abort_bits >= requested_bits`.
    #[must_use]
    pub fn honest_tier(&self, requested_bits: u32) -> Option<HonestCapTier> {
        if requested_bits == 0 {
            return None;
        }
        self.honest_tiers
            .iter()
            .copied()
            .find(|tier| tier.abort_bits >= requested_bits)
    }
}

/// Validated, pre-certified structured ternary projection plan.
///
/// Constructed exclusively by [`ProjectionPlan::select`] (and validated on
/// deserialization), so every instance is guaranteed to satisfy exact-rational
/// 136-bit lift soundness over `Q128Offset6A23801F` and deterministic `i64`
/// non-overflow at every layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(into = "ProjectionPlanWire", try_from = "ProjectionPlanWire")]
pub struct ProjectionPlan {
    nu_z: u32,
    groups: usize,
    num_layers: usize,
    widths: [usize; MAX_LAYERS],
    radices: [usize; MAX_LAYERS],
    h_z_bound: u128,
    z_abs_cap: u64,
    honest_abort_bits: u32,
    certified_abort_bits: u32,
    c_z_cap: u128,
    m_cap: u64,
    q_z_upper: u128,
    soundness_bits: u32,
    elem_bits: u32,
    b_z_bits: u32,
    layer_det_abs_bounds: [i64; MAX_LAYERS],
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProjectionPlanWire {
    nu_z: u32,
    h_z_bound: u128,
    z_abs_cap: u64,
    honest_abort_bits: u32,
}

impl From<ProjectionPlan> for ProjectionPlanWire {
    fn from(plan: ProjectionPlan) -> Self {
        Self {
            nu_z: plan.nu_z,
            h_z_bound: plan.h_z_bound,
            z_abs_cap: plan.z_abs_cap,
            honest_abort_bits: plan.honest_abort_bits,
        }
    }
}

impl TryFrom<ProjectionPlanWire> for ProjectionPlan {
    type Error = AkitaError;

    fn try_from(wire: ProjectionPlanWire) -> Result<Self, Self::Error> {
        Self::select(
            wire.nu_z,
            wire.h_z_bound,
            wire.z_abs_cap,
            wire.honest_abort_bits,
        )
    }
}

impl ProjectionPlan {
    /// Select and certify a [`ProjectionPlan`] in **O(1)** time.
    ///
    /// Uses 3-layer `FB 4g × (43, 43, 40)` with radices `[2^(nu_z - 12), 64, 64]`
    /// for `nu_z ∈ 14..=26`, and 2-layer `FB 4g × (43, 40)` with radices
    /// `[2^(nu_z - 6), 64]` for `nu_z ∈ 10..=13`.
    ///
    /// The three-layer first-stage radix is `r_0 = 2^(nu_z - 12) <= 2^14 <= 2^15`.
    /// The two-layer radix is at most `2^7`. Both satisfy FastBool's
    /// `DEFAULT_MAX_FIRST_EXP = 15` cap, which bounds layer-0 fan-in and helps
    /// keep verification under a millisecond. Layer-0 forward prefixes use
    /// `i64` because Akita projects general `i32` coordinates. FastBool's
    /// Boolean inputs permit `i16` prefixes.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] if:
    /// - `nu_z` is outside `10..=26`,
    /// - `h_z_bound == 0` or `h_z_bound >= Q128_MODULUS`,
    /// - `honest_abort_bits` is outside `1..=129`,
    /// - `Q_z = ceil((C_z + 1) / rho_lb) >= Q128_MODULUS`,
    /// - any exact-rational Lemma A, Lemma B, `9 * C_z < q^2`, or
    ///   comparison-chain non-clipping inequality fails, or
    /// - any layer's deterministic worst-case bound exceeds `i64::MAX`.
    pub fn select(
        nu_z: u32,
        h_z_bound: u128,
        z_abs_cap: u64,
        honest_abort_bits: u32,
    ) -> Result<Self, AkitaError> {
        if !(MIN_NU_Z..=MAX_NU_Z).contains(&nu_z) {
            return Err(AkitaError::InvalidSetup(format!(
                "projection nu_z {nu_z} is outside supported range {MIN_NU_Z}..={MAX_NU_Z}"
            )));
        }
        if h_z_bound == 0 || h_z_bound >= Q128_MODULUS {
            return Err(AkitaError::InvalidSetup(format!(
                "projection h_z_bound {h_z_bound} must lie in 1..Q128_MODULUS"
            )));
        }
        if z_abs_cap > (1u64 << 31) {
            return Err(AkitaError::InvalidSetup(format!(
                "projection z_abs_cap {z_abs_cap} exceeds i32 magnitude ceiling 2^31"
            )));
        }

        let (topology, radices) = if nu_z >= THREE_LAYER_MIN_NU_Z {
            (&TOPOLOGY_3L_4X_43_43_40, [1usize << (nu_z - 12), 64, 64])
        } else {
            (&TOPOLOGY_2L_4X_43_40, [1usize << (nu_z - 6), 64, 0])
        };

        certificate::validate(topology, nu_z >= THREE_LAYER_MIN_NU_Z)?;

        let tier = topology.honest_tier(honest_abort_bits).ok_or_else(|| {
            AkitaError::InvalidSetup(format!(
                "projection honest_abort_bits {honest_abort_bits} is outside 1..={MAX_HONEST_ABORT_BITS}"
            ))
        })?;

        // 1. Honest per-group squared-norm cap C_z = ceil(H_z * M_num / 2^32).
        let c_z_cap = U256::mul_div_ceil_u128(h_z_bound, tier.mult_num, 1u128 << CAP_MULT_SHIFT)
            .ok_or_else(|| {
                AkitaError::InvalidSetup("projection honest cap C_z overflows u128".into())
            })?;

        // 2. Integer lift bound Q_z <= ceil((C_z + 1) * 2^64 / rho_lb_num) < q.
        let c_z_plus_one = c_z_cap
            .checked_add(1)
            .ok_or_else(|| AkitaError::InvalidSetup("projection C_z + 1 overflows u128".into()))?;
        let q_z_upper = U256::checked_shl_u128(c_z_plus_one, RHO_LB_SHIFT)
            .and_then(|num| num.div_ceil_to_u128(topology.rho_lb_num))
            .ok_or_else(|| {
                AkitaError::InvalidSetup("projection lift bound Q_z overflows u128".into())
            })?;
        if q_z_upper >= Q128_MODULUS {
            return Err(AkitaError::InvalidSetup(format!(
                "projection integer lift fails: Q_z upper bound {q_z_upper} >= q ({Q128_MODULUS})"
            )));
        }

        // 3. Per-coordinate bound m_cap = floor(sqrt(C_z)), must fit in i64 so
        //    every verified y_{g,j} fits in i64 cleanly.
        let m_cap_u128 = c_z_cap.isqrt();
        if m_cap_u128 > i64::MAX as u128 {
            return Err(AkitaError::InvalidSetup(format!(
                "projection coordinate cap floor(sqrt(C_z)) = {m_cap_u128} exceeds i64::MAX"
            )));
        }
        let m_cap = m_cap_u128 as u64;

        // 4. Lemma A and Lemma B inequalities across all layers.
        let l = topology.num_layers;
        let base_tau = 2u128
            .checked_mul(m_cap_u128)
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| AkitaError::InvalidSetup("projection tau base overflows".into()))?;
        let mut tau = [0u128; MAX_LAYERS + 1];
        for (i, slot) in tau.iter_mut().enumerate().take(l + 1) {
            *slot = base_tau
                .checked_shl((l - i) as u32)
                .ok_or_else(|| AkitaError::InvalidSetup("projection tau_i overflows".into()))?;
        }

        let mut c_in = 1usize;
        let mut det = u128::from(z_abs_cap);
        let mut layer_det_abs_bounds = [0i64; MAX_LAYERS];

        for i in 0..l {
            let fan_in = c_in.checked_mul(radices[i]).ok_or_else(|| {
                AkitaError::InvalidSetup("projection fan-in overflows usize".into())
            })?;
            // Lemma A: 2 * (tau[i+1] - 1) < tau[i]
            let lemma_a_lhs = 2u128
                .checked_mul(tau[i + 1].saturating_sub(1))
                .ok_or_else(|| AkitaError::InvalidSetup("projection Lemma A overflows".into()))?;
            if lemma_a_lhs >= tau[i] {
                return Err(AkitaError::InvalidSetup(format!(
                    "projection Lemma A fails at layer {i}"
                )));
            }
            // Lemma B: fan_in * (tau[i] - 1) <= HALF_Q128
            let lemma_b_lhs = (fan_in as u128)
                .checked_mul(tau[i].saturating_sub(1))
                .ok_or_else(|| AkitaError::InvalidSetup("projection Lemma B overflows".into()))?;
            if lemma_b_lhs > HALF_Q128 {
                return Err(AkitaError::InvalidSetup(format!(
                    "projection Lemma B fails at layer {i}: {lemma_b_lhs} > {HALF_Q128}"
                )));
            }
            // Deterministic i64 non-overflow: det_{i+1} = det_i * fan_in <= i64::MAX
            det = det.checked_mul(fan_in as u128).ok_or_else(|| {
                AkitaError::InvalidSetup(format!(
                    "projection deterministic bound overflows u128 at layer {i}"
                ))
            })?;
            if det > i64::MAX as u128 {
                return Err(AkitaError::InvalidSetup(format!(
                    "projection deterministic i64 bound exceeded at layer {i}: {det} > i64::MAX"
                )));
            }
            layer_det_abs_bounds[i] = det as i64;
            c_in = topology.widths[i];
        }

        // 5. 9 * C_z < q^2 and 9 * Q_z * peak <= q^2 (exact U256).
        let q_sq = U256::mul_u128(Q128_MODULUS, Q128_MODULUS);
        let nine_c_z = U256::mul_u128(9, c_z_cap);
        if nine_c_z >= q_sq {
            return Err(AkitaError::InvalidSetup(
                "projection fails 9 * C_z < q^2".into(),
            ));
        }
        // Check ceil(9 * Q_z * peak_num / peak_den) <= q^2.
        // Note: 9 * peak_num < 2^41 and Q_z < q < 2^128, so 9 * Q_z * peak_num < 2^169 fits in U256.
        let nine_peak_num = 9u128
            .checked_mul(topology.comparison_peak_num)
            .ok_or_else(|| {
                AkitaError::InvalidSetup("projection comparison peak overflows".into())
            })?;
        let clip_prod = U256::mul_u128(q_z_upper, nine_peak_num);
        let (clip_q, clip_r) = clip_prod.div_rem_u128(topology.comparison_peak_den);
        let clip_ceil = if clip_r == 0 {
            clip_q
        } else {
            let (lo, carry) = clip_q.lo.overflowing_add(1);
            U256 {
                hi: clip_q.hi + u128::from(carry),
                lo,
            }
        };
        if clip_ceil > q_sq {
            return Err(AkitaError::InvalidSetup(
                "projection fails ComparisonChainNeverClips (9 * Q_z * peak <= q^2)".into(),
            ));
        }

        // 6. Minimal canonical bit widths for packing y_Pi and B_z.
        //    y_{g,j} in [-m_cap, +m_cap] -> u = y + m_cap in 0..=(2 * m_cap) (range size 2 * m_cap + 1).
        let elem_range = 2u128 * m_cap_u128 + 1;
        let elem_bits = u128::BITS - elem_range.leading_zeros();
        let b_z_bits = (u128::BITS - h_z_bound.leading_zeros()).max(1);

        Ok(Self {
            nu_z,
            groups: topology.groups,
            num_layers: topology.num_layers,
            widths: topology.widths,
            radices,
            h_z_bound,
            z_abs_cap,
            honest_abort_bits,
            certified_abort_bits: tier.abort_bits,
            c_z_cap,
            m_cap,
            q_z_upper,
            soundness_bits: topology.soundness_bits,
            elem_bits,
            b_z_bits,
            layer_det_abs_bounds,
        })
    }

    /// Log2 domain size `nu_z` (`domain_len() == 1 << nu_z`).
    #[inline]
    #[must_use]
    pub const fn nu_z(&self) -> u32 {
        self.nu_z
    }

    /// Power-of-two domain length `2^nu_z`.
    #[inline]
    #[must_use]
    pub const fn domain_len(&self) -> usize {
        1usize << self.nu_z
    }

    /// Number of independent projection groups (`4`).
    #[inline]
    #[must_use]
    pub const fn groups(&self) -> usize {
        self.groups
    }

    /// Number of layers (`2` for `nu_z ∈ 10..=13`, `3` for `nu_z ∈ 14..=26`).
    #[inline]
    #[must_use]
    pub const fn num_layers(&self) -> usize {
        self.num_layers
    }

    /// Active output channel widths per layer.
    #[inline]
    #[must_use]
    pub fn widths(&self) -> &[usize] {
        &self.widths[..self.num_layers]
    }

    /// Active address radices per layer (product equals `2^nu_z`).
    #[inline]
    #[must_use]
    pub fn radices(&self) -> &[usize] {
        &self.radices[..self.num_layers]
    }

    /// Number of output coordinates per group (`widths[num_layers - 1] = 40`).
    #[inline]
    #[must_use]
    pub const fn group_outputs(&self) -> usize {
        self.widths[self.num_layers - 1]
    }

    /// Total number of output coordinates (`groups * group_outputs = 160`).
    #[inline]
    #[must_use]
    pub const fn num_outputs(&self) -> usize {
        self.groups * self.group_outputs()
    }

    /// Admitted squared L2 norm bound `H_z` on `z`.
    #[inline]
    #[must_use]
    pub const fn h_z_bound(&self) -> u128 {
        self.h_z_bound
    }

    /// Deterministic coordinate magnitude cap `|z_a| <= z_abs_cap`.
    #[inline]
    #[must_use]
    pub const fn z_abs_cap(&self) -> u64 {
        self.z_abs_cap
    }

    /// Requested honest-abort security bits.
    #[inline]
    #[must_use]
    pub const fn honest_abort_bits(&self) -> u32 {
        self.honest_abort_bits
    }

    /// Certified honest-abort security tier used to size `c_z_cap` (`>= honest_abort_bits`).
    #[inline]
    #[must_use]
    pub const fn certified_abort_bits(&self) -> u32 {
        self.certified_abort_bits
    }

    /// Certified per-group squared-norm cap `C_z`.
    #[inline]
    #[must_use]
    pub const fn c_z_cap(&self) -> u128 {
        self.c_z_cap
    }

    /// Certified per-coordinate magnitude cap `floor(sqrt(C_z))`.
    #[inline]
    #[must_use]
    pub const fn m_cap(&self) -> u64 {
        self.m_cap
    }

    /// Conservative integer upper bound on `Q_z = (C_z + 1) / rho` (always `< Q128_MODULUS`).
    #[inline]
    #[must_use]
    pub const fn q_z_upper(&self) -> u128 {
        self.q_z_upper
    }

    /// Certified soundness floor in bits (`136`).
    #[inline]
    #[must_use]
    pub const fn soundness_bits(&self) -> u32 {
        self.soundness_bits
    }

    /// Minimal canonical bit width per signed `y_{g,j}` coordinate.
    #[inline]
    #[must_use]
    pub const fn elem_bits(&self) -> u32 {
        self.elem_bits
    }

    /// Minimal canonical bit width for `b_z ∈ 0..=H_z`.
    #[inline]
    #[must_use]
    pub const fn b_z_bits(&self) -> u32 {
        self.b_z_bits
    }

    /// Exact total packed bit count for `(y_Pi, B_z)`.
    #[inline]
    #[must_use]
    pub const fn packed_response_bits(&self) -> usize {
        self.num_outputs() * (self.elem_bits as usize) + (self.b_z_bits as usize)
    }

    /// Exact canonical packed byte length for `(y_Pi, B_z)`.
    #[inline]
    #[must_use]
    pub const fn packed_response_bytes(&self) -> usize {
        self.packed_response_bits().div_ceil(8)
    }

    /// Deterministic worst-case magnitude bound `det_l <= i64::MAX` after each layer.
    #[inline]
    #[must_use]
    pub fn layer_det_abs_bounds(&self) -> &[i64] {
        &self.layer_det_abs_bounds[..self.num_layers]
    }

    /// Static certified topology metadata selected for this plan.
    #[inline]
    #[must_use]
    pub const fn topology(&self) -> &'static CertifiedTopology {
        if self.num_layers == 3 {
            &TOPOLOGY_3L_4X_43_43_40
        } else {
            &TOPOLOGY_2L_4X_43_40
        }
    }
}

#[cfg(test)]
mod tests;
