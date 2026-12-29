//! Exact-rational pre-certified projection plans over Akita's Q64 and Q128 primes.
//!
//! [`ProjectionPlan::select_for_modulus`] chooses a pre-certified structured ternary
//! projection topology for any power-of-two domain `2^nu_z` (`nu_z ∈ 10..=30`)
//! and bounds `(h_z_bound, z_abs_cap, honest_abort_bits)`;
//! [`ProjectionPlan::select_with_layout`] chooses one of a named
//! [`ProjectionLayout`], up to `nu_z = 34` at modulus `Q128` on four layers. Either selection
//! verifies every exact-rational soundness and deterministic `i64`
//! non-overflow invariant before admitting the plan:
//!
//! 1. **Honest cap:** `C_z = ceil(H_z * M_num / 2^32)` from pre-certified
//!    moment bounds at `honest_abort_bits ∈ 1..=129`.
//! 2. **Integer lift:** `Q_z = ceil((C_z + 1) * 2^64 / rho_lb_num)` must satisfy
//!    `Q_z < q` and `2^nu_z * Q_z < (q - Q_z)^2`. The fraction
//!    `rho_lb_num / 2^64` is a lower bound on the certified `rho`.
//! 3. **Lemma A (`2 * (tau_{i+1} - 1) < tau_i`):** exact strict inequality
//!    across all stages with minimal `tau_i = (2 * floor(sqrt(C_z)) + 1) * 2^(L - i)`.
//! 4. **Lemma B (`fan_in_i * (tau_i - 1) <= (q - 1) / 2`):** exact modular
//!    non-wraparound across every layer.
//! 5. **Comparison-chain non-clipping:** `9 * C_z < q^2` and
//!    `9 * Q_z * peak <= q^2` using exact `U256` arithmetic. These are
//!    hypotheses of FastBool's clipped-energy argument; Whiteout's Lemma B.1,
//!    which certifies every topology here, does not use them. The integer-lift
//!    check implies both for every pinned topology at both moduli:
//!    `C_z < rho * Q_z`, and `9 * rho` and `9 * peak` stay below `2^18 < q`.
//! 6. **Deterministic `i64` non-overflow:** starting from `|z_a| <= z_abs_cap`,
//!    `det_l = z_abs_cap * prod_{j < l} (c_in_j * radix_j) <= i64::MAX` at every
//!    layer `l = 1..=L`.
//!
//! The construction and exact-rational `fastbool-params` certifier come from
//! Quang Dao's [FastBool]. [Projection Certificates] formalizes the
//! construction's soundness and completeness proofs in Lean.
//! `scripts/projection_certificates/` checks every pinned topology against
//! Whiteout's per-group bound in exact arithmetic.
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

/// Production Akita 64-bit prime `Q64Offset59 = 2^64 - 59`.
pub const Q64_MODULUS: u128 = (1u128 << 64) - 59;

/// Half-modulus `(Q64_MODULUS - 1) / 2` for centered integer lifts.
pub const HALF_Q64: u128 = (Q64_MODULUS - 1) / 2;

/// Minimum supported log2 domain size (`2^10 = 1,024`).
pub const MIN_NU_Z: u32 = 10;

/// Maximum supported log2 domain size (`2^30 = 1,073,741,824`).
pub const MAX_NU_Z: u32 = 30;

/// Minimum `nu_z` that uses the primary 3-layer topology `FB 4g × (43, 43, 40)`.
pub const THREE_LAYER_MIN_NU_Z: u32 = 14;

/// Maximum `nu_z` of a [`ProjectionLayout::FourLayer`] plan
/// (`2^34 = 17,179,869,184`).
pub const FOUR_LAYER_MAX_NU_Z: u32 = 34;

/// Number of groups of every topology of [`ProjectionLayout::TwelveGroup`].
const TWELVE_GROUPS: usize = 12;

/// Largest `nu_z` at which a Q128 plan keeps its fixed radices
/// ([`ProjectionPlan::radices_for`]). The radices feed
/// [`TernaryCore::layer_key`](crate::core::TernaryCore::layer_key), so
/// changing them up to this changes proof bytes.
const Q128_FIXED_RADICES_MAX_NU_Z: u32 = 26;

/// Largest `nu_z` at which a Q64 plan falls back from the primary topology.
/// Past it only the primary three-layer topology plans: a two-layer
/// fallback's upper radix reaches `2^(nu_z - 15)`, and `4 x (56, 56, 56)`
/// reaches `[32768, 256, 128]` at `nu_z = 30`, outgrowing the storage bounds
/// of [`crate::transpose`] and [`crate::forward`]; one cap keeps the rule
/// simple.
const FALLBACK_MAX_NU_Z: u32 = 26;

/// Maximum number of layers in any certified topology.
pub const MAX_LAYERS: usize = 6;

/// Certified soundness floor in bits for every admitted topology: Whiteout's
/// per-group bound (Lemma B.1, collapse term included), checked exactly by
/// `scripts/projection_certificates/topology_bound.py`. The primary
/// four-layer, three-layer and two-layer bounds are `2^-143.01`, `2^-143.06`
/// and `2^-143.21` under Aerie's scalar constant (`K = 21/40`, `t = 3`), and
/// the six topologies of the twelve-group layout reach `2^-136.73` to
/// `2^-138.57` under the same constant; the fallbacks reach `2^-136.14` to
/// `2^-145.10` under `K = 681/1250`, `t = 25123/10000`, which
/// `scripts/projection_certificates/scalar_bound.py` proves.
pub const CERTIFIED_SOUNDNESS_BITS: u32 = 136;

/// Maximum supported honest-abort security level in bits (`2^-129`).
pub const MAX_HONEST_ABORT_BITS: u32 = 129;

/// Denominator shift (`2^64`) for pre-certified `rho` lower bounds.
pub const RHO_LB_SHIFT: u32 = 64;

/// Denominator shift (`2^32`) for pre-certified honest-cap multipliers.
pub const CAP_MULT_SHIFT: u32 = 32;

/// Pre-certified honest-cap multiplier tier `(abort_bits, moment_order_p, mult_num)`
/// where `(mult_num / 2^32)^p >= g * 2^abort_bits * prod_i (c_i / 2)_p`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HonestCapTier {
    /// Certified honest-abort probability bound `2^-abort_bits`.
    pub abort_bits: u32,
    /// Moment order `p` that minimizes the Markov cap bound.
    pub moment_order: u32,
    /// Numerator of the conservative rational multiplier `mult_num / 2^32`.
    pub mult_num: u128,
}

/// Static exact-rational certificate metadata for a structured ternary topology.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CertifiedTopology {
    /// Human-readable topology name.
    pub name: &'static str,
    /// Short digest identifying the pinned certificate.
    pub certificate_hash: &'static str,
    /// Number of independent groups `g`.
    pub groups: usize,
    /// Number of layers `L` (`2..=MAX_LAYERS`).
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

mod certificate;
mod topologies;

pub use topologies::{
    TOPOLOGY_2L_12X_15_14, TOPOLOGY_2L_2X_128_128, TOPOLOGY_2L_4X_43_40, TOPOLOGY_2L_4X_64_64,
    TOPOLOGY_3L_12X_15_16_14, TOPOLOGY_3L_4X_43_43_40, TOPOLOGY_3L_4X_56_56_56,
    TOPOLOGY_4L_12X_15_18_18_14, TOPOLOGY_4L_12X_15_22_22_14, TOPOLOGY_4L_4X_43_43_43_40,
    TOPOLOGY_5L_12X_15_18_18_18_14, TOPOLOGY_6L_12X_15_22_22_22_22_14,
};
use topologies::{TOPOLOGY_2L_1X_384_384, TOPOLOGY_2L_1X_512_512};

/// The topologies `select_for_modulus` tries, in order, for `nu_z` below
/// [`THREE_LAYER_MIN_NU_Z`]; each after the first only at modulus `Q64`.
const TOPOLOGIES_BELOW_THREE_LAYER_MIN_NU_Z: [&CertifiedTopology; 5] = [
    &TOPOLOGY_2L_4X_43_40,
    &TOPOLOGY_2L_4X_64_64,
    &TOPOLOGY_2L_2X_128_128,
    &TOPOLOGY_2L_1X_384_384,
    &TOPOLOGY_2L_1X_512_512,
];

/// The topologies `select_for_modulus` tries, in order, from
/// [`THREE_LAYER_MIN_NU_Z`]; each after the first only at modulus `Q64`.
const TOPOLOGIES_FROM_THREE_LAYER_MIN_NU_Z: [&CertifiedTopology; 6] = [
    &TOPOLOGY_3L_4X_43_43_40,
    &TOPOLOGY_3L_4X_56_56_56,
    &TOPOLOGY_2L_4X_64_64,
    &TOPOLOGY_2L_2X_128_128,
    &TOPOLOGY_2L_1X_384_384,
    &TOPOLOGY_2L_1X_512_512,
];

/// The topologies [`ProjectionLayout::TwelveGroup`] tries, in order, at
/// `nu_z` from each bound on: deeper topologies first, then the four-layer
/// topologies, whose lift headroom is larger.
const TWELVE_GROUP_TOPOLOGIES: [(u32, &[&CertifiedTopology]); 5] = [
    (MIN_NU_Z, &[&TOPOLOGY_2L_12X_15_14]),
    (14, &[&TOPOLOGY_3L_12X_15_16_14]),
    (
        18,
        &[&TOPOLOGY_4L_12X_15_18_18_14, &TOPOLOGY_4L_12X_15_22_22_14],
    ),
    (
        22,
        &[
            &TOPOLOGY_5L_12X_15_18_18_18_14,
            &TOPOLOGY_4L_12X_15_18_18_14,
            &TOPOLOGY_4L_12X_15_22_22_14,
        ],
    ),
    (
        26,
        &[
            &TOPOLOGY_6L_12X_15_22_22_22_22_14,
            &TOPOLOGY_5L_12X_15_18_18_18_14,
            &TOPOLOGY_4L_12X_15_18_18_14,
            &TOPOLOGY_4L_12X_15_22_22_14,
        ],
    ),
];

const fn all_hold(topologies: &[&CertifiedTopology]) -> bool {
    let mut rest = topologies;
    while let [topology, tail @ ..] = rest {
        if !certificate::holds(topology) {
            return false;
        }
        rest = tail;
    }
    true
}

// Selection certifies only the topologies of these lists, so their
// certificates are checked once, here, at compile time.
const _: () = {
    assert!(all_hold(&TOPOLOGIES_BELOW_THREE_LAYER_MIN_NU_Z));
    assert!(all_hold(&TOPOLOGIES_FROM_THREE_LAYER_MIN_NU_Z));
    assert!(all_hold(&[&TOPOLOGY_4L_4X_43_43_43_40]));
    let mut bands: &[(u32, &[&CertifiedTopology])] = &TWELVE_GROUP_TOPOLOGIES;
    while let [(_, topologies), tail @ ..] = bands {
        assert!(all_hold(topologies));
        bands = tail;
    }
};

/// A family of certified topologies: the projections a plan may use.
///
/// The layout and the plan inputs determine the plan. A stored plan that
/// names no layout uses [`Self::FourGroup`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ProjectionLayout {
    /// The four-group primaries `4 × (43, 40)` and `4 × (43, 43, 40)`; at
    /// modulus `Q64` up to `nu_z = 26`, the wider fallbacks when a primary
    /// admits no plan. [`ProjectionPlan::select_for_modulus`] selects this
    /// layout.
    #[default]
    FourGroup,
    /// The four-layer primary `4 × (43, 43, 43, 40)` at modulus `Q128`, up
    /// to [`FOUR_LAYER_MAX_NU_Z`].
    FourLayer,
    /// The twelve-group topologies `12 × (15, ..., 14)` of two to six
    /// layers. Their narrow layers stream fewer selector bytes at the
    /// verifier, and their larger `Q_z / H_z` admits less energy at modulus
    /// `Q64`.
    TwelveGroup,
}

impl ProjectionLayout {
    /// The layout `topology` belongs to.
    #[must_use]
    pub const fn of(topology: &CertifiedTopology) -> Self {
        if topology.groups == TWELVE_GROUPS {
            Self::TwelveGroup
        } else if topology.num_layers == 4 {
            Self::FourLayer
        } else {
            Self::FourGroup
        }
    }

    /// Whether this is the layout a stored plan without a layout uses.
    #[must_use]
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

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
/// Selection and deserialization certify 136-bit lift soundness for the
/// plan's modulus and deterministic `i64` non-overflow at every layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(into = "ProjectionPlanWire", try_from = "ProjectionPlanWire")]
pub struct ProjectionPlan {
    modulus: u128,
    nu_z: u32,
    topology: &'static CertifiedTopology,
    radices: [usize; MAX_LAYERS],
    h_z_bound: u128,
    z_abs_cap: u64,
    honest_abort_bits: u32,
    certified_abort_bits: u32,
    c_z_cap: u128,
    m_cap: u64,
    q_z_upper: u128,
    elem_bits: u32,
    sum_sq_z_bits: u32,
    layer_det_abs_bounds: [i64; MAX_LAYERS],
}

/// Wire schema in serialization order: modulus (`u128`), domain exponent
/// (`u32`), honest squared norm bound (`u128`), box cap (`u64`), honest
/// abort bits (`u32`) and, for a layout other than
/// [`ProjectionLayout::FourGroup`], the layout. Deserialization validates
/// the inputs and rederives the topology, radices, and all certified bounds.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProjectionPlanWire {
    modulus: u128,
    nu_z: u32,
    h_z_bound: u128,
    z_abs_cap: u64,
    honest_abort_bits: u32,
    #[serde(default, skip_serializing_if = "ProjectionLayout::is_default")]
    layout: ProjectionLayout,
}

impl From<ProjectionPlan> for ProjectionPlanWire {
    fn from(plan: ProjectionPlan) -> Self {
        Self {
            modulus: plan.modulus,
            nu_z: plan.nu_z,
            h_z_bound: plan.h_z_bound,
            z_abs_cap: plan.z_abs_cap,
            honest_abort_bits: plan.honest_abort_bits,
            layout: plan.layout(),
        }
    }
}

impl TryFrom<ProjectionPlanWire> for ProjectionPlan {
    type Error = AkitaError;

    fn try_from(wire: ProjectionPlanWire) -> Result<Self, Self::Error> {
        Self::select_with_layout(
            wire.layout,
            wire.modulus,
            wire.nu_z,
            wire.h_z_bound,
            wire.z_abs_cap,
            wire.honest_abort_bits,
        )
    }
}

impl ProjectionPlan {
    /// Select the [`Q128_MODULUS`] plan ([`Self::select_for_modulus`]).
    ///
    /// # Errors
    ///
    /// See [`Self::select_for_modulus`].
    pub fn select(
        nu_z: u32,
        h_z_bound: u128,
        z_abs_cap: u64,
        honest_abort_bits: u32,
    ) -> Result<Self, AkitaError> {
        Self::select_for_modulus(Q128_MODULUS, nu_z, h_z_bound, z_abs_cap, honest_abort_bits)
    }

    /// Check the inputs of [`Self::select_for_modulus`] other than the domain
    /// exponent `nu_z`. Inputs that pass leave `select_for_modulus` only the
    /// domain range and the plan search to refuse.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] for an unsupported modulus, a
    /// bound `h_z_bound` outside `1..modulus`, a cap `z_abs_cap` above `2^31`,
    /// or `honest_abort_bits` outside `1..=MAX_HONEST_ABORT_BITS`.
    pub fn check_inputs(
        modulus: u128,
        h_z_bound: u128,
        z_abs_cap: u64,
        honest_abort_bits: u32,
    ) -> Result<(), AkitaError> {
        if !matches!(modulus, Q64_MODULUS | Q128_MODULUS) {
            return Err(AkitaError::InvalidSetup(format!(
                "unsupported projection modulus {modulus}"
            )));
        }
        if h_z_bound == 0 || h_z_bound >= modulus {
            return Err(AkitaError::InvalidSetup(format!(
                "projection h_z_bound {h_z_bound} must lie in 1..{modulus}"
            )));
        }
        if z_abs_cap > (1u64 << 31) {
            return Err(AkitaError::InvalidSetup(format!(
                "projection z_abs_cap {z_abs_cap} exceeds i32 magnitude ceiling 2^31"
            )));
        }
        if !(1..=MAX_HONEST_ABORT_BITS).contains(&honest_abort_bits) {
            return Err(AkitaError::InvalidSetup(format!(
                "projection honest_abort_bits {honest_abort_bits} is outside 1..={MAX_HONEST_ABORT_BITS}"
            )));
        }
        Ok(())
    }

    /// Select and certify a plan for [`Q64_MODULUS`] or [`Q128_MODULUS`].
    ///
    /// Q128 uses either `(43, 40)` or `(43, 43, 40)` according to the domain
    /// size. Up to `nu_z = 26`, Q64 tries the eligible topologies in
    /// verifier-work order; past it, only `(43, 43, 40)`.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] for an unsupported modulus,
    /// invalid domain exponent or bounds, or when no candidate satisfies
    /// the integer lift, layer bounds, and comparison-chain checks.
    pub fn select_for_modulus(
        modulus: u128,
        nu_z: u32,
        h_z_bound: u128,
        z_abs_cap: u64,
        honest_abort_bits: u32,
    ) -> Result<Self, AkitaError> {
        Self::check_inputs(modulus, h_z_bound, z_abs_cap, honest_abort_bits)?;
        if !(MIN_NU_Z..=MAX_NU_Z).contains(&nu_z) {
            return Err(AkitaError::InvalidSetup(format!(
                "projection nu_z {nu_z} is outside supported range {MIN_NU_Z}..={MAX_NU_Z}"
            )));
        }

        let (primary, fallbacks): (_, &[_]) = if nu_z < THREE_LAYER_MIN_NU_Z {
            let [primary, fallbacks @ ..] = &TOPOLOGIES_BELOW_THREE_LAYER_MIN_NU_Z;
            (*primary, fallbacks)
        } else {
            let [primary, fallbacks @ ..] = &TOPOLOGIES_FROM_THREE_LAYER_MIN_NU_Z;
            (*primary, fallbacks)
        };

        let certify = |topology| {
            Self::certify(
                topology,
                modulus,
                nu_z,
                h_z_bound,
                z_abs_cap,
                honest_abort_bits,
            )
        };
        let mut plan = certify(primary);
        if modulus == Q64_MODULUS && nu_z <= FALLBACK_MAX_NU_Z {
            for &topology in fallbacks {
                if plan.is_ok() {
                    break;
                }
                plan = certify(topology);
            }
        }
        plan
    }

    /// Select and certify a plan of `layout` for [`Q64_MODULUS`] or
    /// [`Q128_MODULUS`].
    ///
    /// [`ProjectionLayout::FourGroup`] returns the plan of
    /// [`Self::select_for_modulus`]. [`ProjectionLayout::FourLayer`] covers
    /// `nu_z ∈ MIN_NU_Z..=FOUR_LAYER_MAX_NU_Z` at modulus `Q128`, on the
    /// radices of [`balanced_radices`]. [`ProjectionLayout::TwelveGroup`] covers `nu_z ∈ MIN_NU_Z..=MAX_NU_Z`
    /// at both moduli; it tries its topologies for `nu_z` in order, each on
    /// the radices that minimize the selector bytes the verifier streams
    /// ([`verifier_radices`]).
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] for an unsupported modulus,
    /// invalid domain exponent or bounds, or when no topology of `layout`
    /// satisfies the integer lift, layer bounds, and comparison-chain checks.
    pub fn select_with_layout(
        layout: ProjectionLayout,
        modulus: u128,
        nu_z: u32,
        h_z_bound: u128,
        z_abs_cap: u64,
        honest_abort_bits: u32,
    ) -> Result<Self, AkitaError> {
        let max_nu_z = match layout {
            ProjectionLayout::FourGroup => {
                return Self::select_for_modulus(
                    modulus,
                    nu_z,
                    h_z_bound,
                    z_abs_cap,
                    honest_abort_bits,
                );
            }
            ProjectionLayout::FourLayer => FOUR_LAYER_MAX_NU_Z,
            ProjectionLayout::TwelveGroup => MAX_NU_Z,
        };
        Self::check_inputs(modulus, h_z_bound, z_abs_cap, honest_abort_bits)?;
        if layout == ProjectionLayout::FourLayer && modulus != Q128_MODULUS {
            return Err(AkitaError::InvalidSetup(format!(
                "projection {layout:?} layout plans at modulus {Q128_MODULUS} only"
            )));
        }
        if !(MIN_NU_Z..=max_nu_z).contains(&nu_z) {
            return Err(AkitaError::InvalidSetup(format!(
                "projection nu_z {nu_z} is outside the {layout:?} layout's range {MIN_NU_Z}..={max_nu_z}"
            )));
        }
        let candidates: &[&'static CertifiedTopology] = match layout {
            ProjectionLayout::FourGroup | ProjectionLayout::FourLayer => {
                &[&TOPOLOGY_4L_4X_43_43_43_40]
            }
            ProjectionLayout::TwelveGroup => TWELVE_GROUP_TOPOLOGIES
                .iter()
                .rev()
                .find(|(min_nu_z, _)| nu_z >= *min_nu_z)
                .map_or(&[], |(_, topologies)| *topologies),
        };
        let mut plan = Err(AkitaError::InvalidSetup(format!(
            "projection {layout:?} layout has no topology at nu_z {nu_z}"
        )));
        for &topology in candidates {
            plan = Self::certify(
                topology,
                modulus,
                nu_z,
                h_z_bound,
                z_abs_cap,
                honest_abort_bits,
            );
            if plan.is_ok() {
                break;
            }
        }
        plan
    }

    /// Certify a plan of `topology` at `modulus` over `2^nu_z`, on the
    /// radices of [`Self::radices_for`].
    pub(crate) fn certify(
        topology: &'static CertifiedTopology,
        modulus: u128,
        nu_z: u32,
        h_z_bound: u128,
        z_abs_cap: u64,
        honest_abort_bits: u32,
    ) -> Result<Self, AkitaError> {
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
        let q_z_upper =
            U256::mul_div_ceil_u128(c_z_plus_one, 1u128 << RHO_LB_SHIFT, topology.rho_lb_num)
                .ok_or_else(|| {
                    AkitaError::InvalidSetup("projection lift bound Q_z overflows u128".into())
                })?;
        let lift_gap = modulus.checked_sub(q_z_upper).ok_or_else(|| {
            AkitaError::InvalidSetup(format!(
                "projection integer lift fails: Q_z upper bound {q_z_upper} exceeds q ({modulus})"
            ))
        })?;
        if U256::mul_u128(1u128 << nu_z, q_z_upper) >= U256::mul_u128(lift_gap, lift_gap) {
            return Err(AkitaError::InvalidSetup(
                "projection integer lift fails: require Q_z < q and 2^nu_z * Q_z < (q - Q_z)^2"
                    .into(),
            ));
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

        // 4. Lemma A fixes the tau schedule. Lemma B then gives a maximum
        // radix at each layer, since fan_in_i = c_in * radix_i.
        let l = topology.num_layers;
        let base_tau = 2 * m_cap_u128 + 1;
        let half_modulus = (modulus - 1) / 2;
        let mut radix_limits = [0; MAX_LAYERS];
        let mut c_in = 1u128;
        for (i, (&width, limit)) in topology
            .active_widths()
            .iter()
            .zip(&mut radix_limits)
            .enumerate()
        {
            // base_tau fits in u64 and the depth is at most MAX_LAYERS.
            let next_tau = base_tau << (l - i - 1);
            let tau = base_tau << (l - i);
            if 2 * (next_tau - 1) >= tau {
                return Err(AkitaError::InvalidSetup(format!(
                    "projection Lemma A fails at layer {i}"
                )));
            }
            *limit = half_modulus / (c_in * (tau - 1));
            c_in = width as u128;
        }

        let radices =
            Self::radices_for(topology, modulus, nu_z, radix_limits).ok_or_else(|| {
                AkitaError::InvalidSetup("projection Lemma B admits no radix split".into())
            })?;

        let mut c_in = 1;
        let mut det = u128::from(z_abs_cap);
        let mut layer_det_abs_bounds = [0i64; MAX_LAYERS];
        for (i, ((&width, &radix), bound)) in topology
            .active_widths()
            .iter()
            .zip(&radices)
            .zip(&mut layer_det_abs_bounds)
            .enumerate()
        {
            let fan_in = c_in * radix as u128;
            // Deterministic i64 non-overflow: det_{i+1} = det_i * fan_in <= i64::MAX
            det = det.checked_mul(fan_in).ok_or_else(|| {
                AkitaError::InvalidSetup(format!(
                    "projection deterministic bound overflows u128 at layer {i}"
                ))
            })?;
            if det > i64::MAX as u128 {
                return Err(AkitaError::InvalidSetup(format!(
                    "projection deterministic i64 bound exceeded at layer {i}: {det} > i64::MAX"
                )));
            }
            *bound = det as i64;
            c_in = width as u128;
        }

        // 5. 9 * C_z < q^2 and 9 * Q_z * peak <= q^2 (exact U256).
        let q_sq = U256::mul_u128(modulus, modulus);
        let nine_c_z = U256::mul_u128(9, c_z_cap);
        if nine_c_z >= q_sq {
            return Err(AkitaError::InvalidSetup(
                "projection fails 9 * C_z < q^2".into(),
            ));
        }
        // Divide by the peak denominator to compare without multiplying q^2.
        let clip_prod = U256::mul_u128(q_z_upper, 9 * topology.comparison_peak_num);
        let (clip_q, clip_r) = clip_prod.div_rem_u128(topology.comparison_peak_den);
        if clip_q > q_sq || (clip_q == q_sq && clip_r != 0) {
            return Err(AkitaError::InvalidSetup(
                "projection fails ComparisonChainNeverClips (9 * Q_z * peak <= q^2)".into(),
            ));
        }

        // 6. Minimal canonical bit widths for packing y_Pi and B_z.
        //    y_{g,j} in [-m_cap, +m_cap] -> u = y + m_cap in 0..=(2 * m_cap) (range size 2 * m_cap + 1).
        let elem_range = 2u128 * m_cap_u128 + 1;
        let elem_bits = u128::BITS - elem_range.leading_zeros();
        let sum_sq_z_bits = (u128::BITS - h_z_bound.leading_zeros()).max(1);

        Ok(Self {
            modulus,
            nu_z,
            topology,
            radices,
            h_z_bound,
            z_abs_cap,
            honest_abort_bits,
            certified_abort_bits: tier.abort_bits,
            c_z_cap,
            m_cap,
            q_z_upper,
            elem_bits,
            sum_sq_z_bits,
            layer_det_abs_bounds,
        })
    }

    /// The radices of a plan of `topology` at `modulus` over `2^nu_z` whose
    /// Lemma B radix limits are `limits`. A twelve-group topology takes
    /// [`verifier_radices`]. Otherwise, up to
    /// [`Q128_FIXED_RADICES_MAX_NU_Z`], Q128 keeps the fixed radices
    /// `[2^(nu_z - 12), 64, 64]`, or `[2^(nu_z - 6), 64]` on two layers;
    /// otherwise, and on four layers, [`balanced_radices`] searches for the radices that minimize
    /// sampled coefficients plus retained prefix entries, so that the
    /// verifier's transpose evaluation does not grow with a first radix of
    /// `2^(nu_z - 12)`. `None` when no split fits `limits`.
    fn radices_for(
        topology: &CertifiedTopology,
        modulus: u128,
        nu_z: u32,
        limits: [u128; MAX_LAYERS],
    ) -> Option<[usize; MAX_LAYERS]> {
        if ProjectionLayout::of(topology) == ProjectionLayout::TwelveGroup {
            return verifier_radices(topology, nu_z, limits);
        }
        let radices = match topology.num_layers {
            _ if modulus == Q64_MODULUS || nu_z > Q128_FIXED_RADICES_MAX_NU_Z => {
                return balanced_radices(topology, nu_z, limits);
            }
            3 => [1usize << (nu_z - 12), 64, 64, 0, 0, 0],
            2 => [1usize << (nu_z - 6), 64, 0, 0, 0, 0],
            _ => return balanced_radices(topology, nu_z, limits),
        };
        radices_fit(radices, limits).then_some(radices)
    }

    /// Prime modulus used to certify the integer lifts.
    #[inline]
    #[must_use]
    pub const fn modulus(&self) -> u128 {
        self.modulus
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

    /// Number of independent projection groups.
    #[inline]
    #[must_use]
    pub const fn groups(&self) -> usize {
        self.topology.groups
    }

    /// Number of active layers.
    #[inline]
    #[must_use]
    pub const fn num_layers(&self) -> usize {
        self.topology.num_layers
    }

    /// Active output channel widths per layer.
    #[inline]
    #[must_use]
    pub fn widths(&self) -> &[usize] {
        self.topology.active_widths()
    }

    /// Active address radices per layer (product equals `2^nu_z`).
    #[inline]
    #[must_use]
    pub fn radices(&self) -> &[usize] {
        &self.radices[..self.num_layers()]
    }

    /// Number of output coordinates per group.
    #[inline]
    #[must_use]
    pub const fn group_outputs(&self) -> usize {
        self.topology.widths[self.num_layers() - 1]
    }

    /// Total number of output coordinates across all groups.
    #[inline]
    #[must_use]
    pub const fn num_outputs(&self) -> usize {
        self.groups() * self.group_outputs()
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

    /// Conservative integer upper bound on `Q_z = (C_z + 1) / rho` (always `< modulus`).
    #[inline]
    #[must_use]
    pub const fn q_z_upper(&self) -> u128 {
        self.q_z_upper
    }

    /// Certified soundness floor in bits (`136`).
    #[inline]
    #[must_use]
    pub const fn soundness_bits(&self) -> u32 {
        self.topology.soundness_bits
    }

    /// Minimal canonical bit width per signed `y_{g,j}` coordinate.
    #[inline]
    #[must_use]
    pub const fn elem_bits(&self) -> u32 {
        self.elem_bits
    }

    /// Minimal canonical bit width for `sum_sq_z ∈ 0..=H_z`.
    #[inline]
    #[must_use]
    pub const fn sum_sq_z_bits(&self) -> u32 {
        self.sum_sq_z_bits
    }

    /// Exact total packed bit count for `(y_Pi, B_z)`.
    #[inline]
    #[must_use]
    pub const fn packed_response_bits(&self) -> usize {
        self.packed_image_bits() + (self.sum_sq_z_bits as usize)
    }

    /// Exact packed bit count for the image `y_Pi` alone.
    #[inline]
    #[must_use]
    pub const fn packed_image_bits(&self) -> usize {
        self.num_outputs() * (self.elem_bits as usize)
    }

    /// Exact canonical packed byte length for the image `y_Pi` alone.
    #[inline]
    #[must_use]
    pub const fn packed_image_bytes(&self) -> usize {
        self.packed_image_bits().div_ceil(8)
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
        &self.layer_det_abs_bounds[..self.num_layers()]
    }

    /// The layout of this plan's topology.
    #[inline]
    #[must_use]
    pub const fn layout(&self) -> ProjectionLayout {
        ProjectionLayout::of(self.topology)
    }

    /// Static certified topology metadata selected for this plan.
    #[inline]
    #[must_use]
    pub const fn topology(&self) -> &'static CertifiedTopology {
        self.topology
    }
}

fn radices_fit(radices: [usize; MAX_LAYERS], limits: [u128; MAX_LAYERS]) -> bool {
    radices
        .into_iter()
        .zip(limits)
        .all(|(radix, limit)| radix as u128 <= limit)
}

/// Largest first-layer exponent of any plan: every first radix is at most
/// `2^15 = 32,768`.
const MAX_FIRST_EXPONENT: u32 = 15;

/// The radices `2^e_i` of the splits `e` of `nu_z` into `layers` positive
/// exponents with `e_0 <= 15` that fit `limits`, passed to `visit` in turn.
fn visit_splits(
    layers: usize,
    nu_z: u32,
    limits: [u128; MAX_LAYERS],
    visit: &mut impl FnMut([usize; MAX_LAYERS]),
) {
    fn extend(
        layer: usize,
        layers: usize,
        remaining: u32,
        radices: &mut [usize; MAX_LAYERS],
        limits: &[u128; MAX_LAYERS],
        visit: &mut impl FnMut([usize; MAX_LAYERS]),
    ) {
        let Some(&limit) = limits.get(layer) else {
            return;
        };
        // Leave one bit for each layer above this one.
        let upper_layers = (layers - layer - 1) as u32;
        let (min, max) = if upper_layers == 0 {
            (remaining, remaining)
        } else if layer == 0 {
            (
                1,
                remaining
                    .saturating_sub(upper_layers)
                    .min(MAX_FIRST_EXPONENT),
            )
        } else {
            (1, remaining.saturating_sub(upper_layers))
        };
        for exponent in min.max(1)..=max {
            let radix = 1usize << exponent;
            if radix as u128 > limit {
                break;
            }
            radices[layer] = radix;
            if upper_layers == 0 {
                visit(*radices);
            } else {
                extend(
                    layer + 1,
                    layers,
                    remaining - exponent,
                    radices,
                    limits,
                    visit,
                );
            }
        }
        radices[layer] = 0;
    }
    if (2..=MAX_LAYERS).contains(&layers) {
        extend(0, layers, nu_z, &mut [0; MAX_LAYERS], &limits, visit);
    }
}

/// The split of `nu_z` that minimizes `(V + S, V, S, P, radices)` in the
/// dense160 cost model, over the splits of [`visit_splits`]: `V` counts the
/// sampled coefficients, `S` the retained prefix entries and `P` the
/// prefix-sum work of the prover's forward pass.
fn balanced_radices(
    topology: &CertifiedTopology,
    nu_z: u32,
    limits: [u128; MAX_LAYERS],
) -> Option<[usize; MAX_LAYERS]> {
    let widths = topology.widths.map(|width| width as u64);
    let g = topology.groups as u64;
    let mut best = None;
    visit_splits(topology.num_layers, nu_z, limits, &mut |radices| {
        let d0 = radices[0] as u64;
        let (mut v, mut s, mut p) = (g * widths[0] * d0, 0, d0 - 1);
        let mut upper = (1u64 << nu_z) / d0;
        for layer in 1..topology.num_layers {
            let d = radices[layer] as u64;
            let (c_in, c_out) = (widths[layer - 1], widths[layer]);
            v += g * c_in * c_out * d;
            s += g * c_in * upper;
            p += (g * c_in * (d - 1)).min(d - 1 + g * c_in * c_out);
            upper /= d;
        }
        let score = (v + s, v, s, p, radices);
        if best.is_none_or(|best| score < best) {
            best = Some(score);
        }
    });
    best.map(|(_, _, _, _, radices)| radices)
}

/// The split of `nu_z` that minimizes `(32·B + S, B, V, S, radices)` over
/// the splits of [`visit_splits`]: `B = Σ_i g·ceil(c_i / 4)·c_{i-1}·d_i`
/// counts the selector bytes the verifier streams (`c_{-1} = 1`), `V` the
/// sampled coefficients and `S` the retained prefix entries of the prover's
/// forward pass.
fn verifier_radices(
    topology: &CertifiedTopology,
    nu_z: u32,
    limits: [u128; MAX_LAYERS],
) -> Option<[usize; MAX_LAYERS]> {
    let widths = topology.widths.map(|width| width as u128);
    let g = topology.groups as u128;
    let mut best = None;
    visit_splits(topology.num_layers, nu_z, limits, &mut |radices| {
        let (mut bytes, mut v, mut s) = (0, 0, 0);
        let mut c_in = 1;
        let mut upper = 1u128 << nu_z;
        for layer in 0..topology.num_layers {
            let d = radices[layer] as u128;
            let c_out = widths[layer];
            bytes += g * c_out.div_ceil(4) * c_in * d;
            v += g * c_in * c_out * d;
            if layer > 0 {
                s += g * c_in * upper;
            }
            upper /= d;
            c_in = c_out;
        }
        let score = (32 * bytes + s, bytes, v, s, radices);
        if best.is_none_or(|best| score < best) {
            best = Some(score);
        }
    });
    best.map(|(_, _, _, _, radices)| radices)
}

#[cfg(test)]
mod tests;
