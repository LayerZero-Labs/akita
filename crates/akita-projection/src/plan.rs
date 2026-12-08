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

use alloc::format;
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
            (
                &TOPOLOGY_3L_4X_43_43_40,
                [1usize << (nu_z - 12), 64, 64],
            )
        } else {
            (&TOPOLOGY_2L_4X_43_40, [1usize << (nu_z - 6), 64, 0])
        };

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
        let c_z_plus_one = c_z_cap.checked_add(1).ok_or_else(|| {
            AkitaError::InvalidSetup("projection C_z + 1 overflows u128".into())
        })?;
        let q_z_upper =
            U256::checked_shl_u128(c_z_plus_one, RHO_LB_SHIFT)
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
mod tests {
    use super::*;

    #[test]
    fn headline_operating_points_certify_cleanly() {
        // Table 4A headline operating points from whiteout-l2-option-a-params.md:
        // 1. T24, k=3, a=32, full: nu_z=22, log2(H_z)~67.02, z_max~72.1M
        let p_k3_a32 = ProjectionPlan::select(22, 1u128 << 67, 73_000_000, 40).unwrap();
        assert_eq!(p_k3_a32.num_layers(), 3);
        assert_eq!(p_k3_a32.radices(), &[1024, 64, 64]);
        assert_eq!(p_k3_a32.widths(), &[43, 43, 40]);
        assert_eq!(p_k3_a32.num_outputs(), 160);
        assert!(p_k3_a32.q_z_upper() < Q128_MODULUS);
        // Check 2^-129 abort tier too.
        let p_k3_a32_129 = ProjectionPlan::select(22, 1u128 << 67, 73_000_000, 129).unwrap();
        assert!(p_k3_a32_129.c_z_cap() > p_k3_a32.c_z_cap());
        assert!(p_k3_a32_129.q_z_upper() < Q128_MODULUS);

        // 2. T24, k=2, a=32, full: nu_z=24, log2(H_z)~69.65, z_max~112.6M
        let p_k2_a32 = ProjectionPlan::select(24, 1u128 << 70, 113_000_000, 40).unwrap();
        assert_eq!(p_k2_a32.radices(), &[4096, 64, 64]);
        assert!(p_k2_a32.q_z_upper() < Q128_MODULUS);
        assert!(p_k2_a32.layer_det_abs_bounds()[2] > 0);

        // 3. T24, k=2, a=80, full: nu_z=24, log2(H_z)~72.30, z_max~281.6M
        let p_k2_a80 = ProjectionPlan::select(24, 1u128 << 73, 282_000_000, 129).unwrap();
        assert!(p_k2_a80.q_z_upper() < Q128_MODULUS);
        assert!(p_k2_a80.layer_det_abs_bounds()[2] > 0);

        // 4. All small and large domains nu_z in 10..=26 work with reasonable bounds.
        for nu_z in MIN_NU_Z..=MAX_NU_Z {
            let plan = ProjectionPlan::select(nu_z, 1u128 << 50, 1_000_000, 40).unwrap();
            assert_eq!(plan.domain_len(), 1usize << nu_z);
            let prod: usize = plan.radices().iter().product();
            assert_eq!(prod, 1usize << nu_z);
            if nu_z < THREE_LAYER_MIN_NU_Z {
                assert_eq!(plan.num_layers(), 2);
            } else {
                assert_eq!(plan.num_layers(), 3);
            }
        }
    }

    #[test]
    fn rejects_invalid_inputs_and_overflow_conditions() {
        // Out-of-range nu_z
        assert!(matches!(
            ProjectionPlan::select(9, 1 << 40, 1000, 40),
            Err(AkitaError::InvalidSetup(_))
        ));
        assert!(matches!(
            ProjectionPlan::select(27, 1 << 40, 1000, 40),
            Err(AkitaError::InvalidSetup(_))
        ));
        // Invalid h_z_bound
        assert!(matches!(
            ProjectionPlan::select(14, 0, 1000, 40),
            Err(AkitaError::InvalidSetup(_))
        ));
        assert!(matches!(
            ProjectionPlan::select(14, Q128_MODULUS, 1000, 40),
            Err(AkitaError::InvalidSetup(_))
        ));
        // Invalid honest_abort_bits
        assert!(matches!(
            ProjectionPlan::select(14, 1 << 40, 1000, 0),
            Err(AkitaError::InvalidSetup(_))
        ));
        assert!(matches!(
            ProjectionPlan::select(14, 1 << 40, 1000, 130),
            Err(AkitaError::InvalidSetup(_))
        ));
        // Q_z >= q fails closed
        assert!(matches!(
            ProjectionPlan::select(22, 1u128 << 120, 1000, 40),
            Err(AkitaError::InvalidSetup(msg)) if msg.contains("Q_z") || msg.contains("C_z")
        ));
        // Deterministic i64 overflow fails closed:
        // At nu_z = 24, total fan-in product = 4096 * (43 * 64) * (43 * 64) = 31_020_744_704.
        // With z_abs_cap = 350_000_000, product exceeds i64::MAX (~9.22e18).
        assert!(matches!(
            ProjectionPlan::select(24, 1u128 << 70, 350_000_000, 40),
            Err(AkitaError::InvalidSetup(msg)) if msg.contains("deterministic i64")
        ));
    }

    #[test]
    fn exact_rational_constants_verified_by_big_integer_arithmetic() {
        // Verify rho_lb_num / 2^64 <= (1/1024)^L * (33/32)^e directly via exact
        // multiprecision (base-10^9 limbs) multiplication!
        fn mul_small(digits: &mut alloc::vec::Vec<u64>, factor: u64) {
            const BASE: u64 = 1_000_000_000;
            let mut carry = 0u128;
            for d in digits.iter_mut() {
                let v = u128::from(*d) * u128::from(factor) + carry;
                *d = (v % u128::from(BASE)) as u64;
                carry = v / u128::from(BASE);
            }
            while carry > 0 {
                digits.push((carry % u128::from(BASE)) as u64);
                carry /= u128::from(BASE);
            }
        }
        fn from_u128(mut v: u128) -> alloc::vec::Vec<u64> {
            const BASE: u128 = 1_000_000_000;
            let mut out = alloc::vec::Vec::new();
            while v > 0 {
                out.push((v % BASE) as u64);
                v /= BASE;
            }
            if out.is_empty() {
                out.push(0);
            }
            out
        }
        fn cmp_big(a: &[u64], b: &[u64]) -> core::cmp::Ordering {
            a.len()
                .cmp(&b.len())
                .then_with(|| a.iter().rev().cmp(b.iter().rev()))
        }

        for topo in [&TOPOLOGY_3L_4X_43_43_40, &TOPOLOGY_2L_4X_43_40] {
            // Check rho_lb_num * 1024^L * 32^e <= 2^64 * 33^e
            // and (rho_lb_num + 1) * 1024^L * 32^e > 2^64 * 33^e (tight floor!).
            let mut lhs_lo = from_u128(topo.rho_lb_num);
            let mut lhs_hi = from_u128(topo.rho_lb_num + 1);
            for _ in 0..topo.num_layers {
                mul_small(&mut lhs_lo, 1024);
                mul_small(&mut lhs_hi, 1024);
            }
            for _ in 0..topo.rho_grid_exponent {
                mul_small(&mut lhs_lo, 32);
                mul_small(&mut lhs_hi, 32);
            }
            let mut rhs = from_u128(1u128 << RHO_LB_SHIFT);
            for _ in 0..topo.rho_grid_exponent {
                mul_small(&mut rhs, 33);
            }
            assert_ne!(
                cmp_big(&lhs_lo, &rhs),
                core::cmp::Ordering::Greater,
                "{}: rho_lb_num exceeds exact rho",
                topo.name
            );
            assert_eq!(
                cmp_big(&lhs_hi, &rhs),
                core::cmp::Ordering::Greater,
                "{}: rho_lb_num is not tight floor",
                topo.name
            );

            // Check every honest cap tier:
            // (mult_num)^p * 2^(p * L) >= groups * 2^(abort_bits + 32 * p) * prod_i prod_{j=0}^{p-1} (w_i + 2*j)
            for tier in topo.honest_tiers {
                let p = tier.moment_order;
                // Compute lhs = mult_num^p via big mul by splitting into 30-bit chunks? Easier: mul_u128!
                fn mul_big(a: &[u64], b: &[u64]) -> alloc::vec::Vec<u64> {
                    const BASE: u128 = 1_000_000_000;
                    let mut out = alloc::vec![0u64; a.len() + b.len()];
                    for (i, &da) in a.iter().enumerate() {
                        let mut carry = 0u128;
                        for (j, &db) in b.iter().enumerate() {
                            let cur = u128::from(out[i + j])
                                + u128::from(da) * u128::from(db)
                                + carry;
                            out[i + j] = (cur % BASE) as u64;
                            carry = cur / BASE;
                        }
                        let mut k = i + b.len();
                        while carry > 0 {
                            if k == out.len() {
                                out.push(0);
                            }
                            let cur = u128::from(out[k]) + carry;
                            out[k] = (cur % BASE) as u64;
                            carry = cur / BASE;
                            k += 1;
                        }
                    }
                    while out.len() > 1 && *out.last().unwrap() == 0 {
                        out.pop();
                    }
                    out
                }
                fn pow_big(base: u128, mut exp: u32) -> alloc::vec::Vec<u64> {
                    let mut acc = from_u128(1);
                    let mut cur = from_u128(base);
                    while exp > 0 {
                        if exp & 1 == 1 {
                            acc = mul_big(&acc, &cur);
                        }
                        exp >>= 1;
                        if exp > 0 {
                            cur = mul_big(&cur, &cur);
                        }
                    }
                    acc
                }
                let lhs = pow_big(tier.mult_num, p);
                let lhs_prev = pow_big(tier.mult_num - 1, p);
                let extra_lhs_bits = p * (topo.num_layers as u32);
                let extra_rhs_bits = tier.abort_bits + CAP_MULT_SHIFT * p;
                let mut rhs = from_u128(topo.groups as u128);
                for &w in topo.active_widths() {
                    for j in 0..p {
                        mul_small(&mut rhs, (w as u64) + 2 * u64::from(j));
                    }
                }
                let net_rhs_shift = extra_rhs_bits - extra_lhs_bits;
                for _ in 0..(net_rhs_shift / 30) {
                    mul_small(&mut rhs, 1 << 30);
                }
                if !net_rhs_shift.is_multiple_of(30) {
                    mul_small(&mut rhs, 1 << (net_rhs_shift % 30));
                }
                assert_ne!(
                    cmp_big(&lhs, &rhs),
                    core::cmp::Ordering::Less,
                    "{} tier {}: mult_num too small",
                    topo.name,
                    tier.abort_bits
                );
                assert_eq!(
                    cmp_big(&lhs_prev, &rhs),
                    core::cmp::Ordering::Less,
                    "{} tier {}: mult_num not tight ceiling",
                    topo.name,
                    tier.abort_bits
                );
            }
        }
    }
}
