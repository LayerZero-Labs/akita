//! O(1) planner seam for Whiteout Option A ($\ell_2$ response check +
//! structured ternary projection).
//!
//! [`WhiteoutL2Plan::select`] solves the exact fixed-point loop coupling:
//! 1. Leftover-hash-lemma hiding columns ([`hiding_randomness_columns`]),
//! 2. Euclidean $\ell_2$ Module-SIS rank selection from Akita's generated
//!    169-bit ADPS16 table (`generated_l2_sis_table/q128.rs`), enforcing
//!    `rank >= MIN_RESIDUAL_SIGMA_BINDING_RANK` (`2`) and choosing between
//!    `d = 256` and `d = 512` (or an explicitly requested `d ∈ {128, 256, 512}`),
//! 3. Common Gaussian width `σ = α · Γ_op · ||s_priv||_2`,
//! 4. Laurent–Massart `2^-128` $\chi^2$ tail cap `H_z`,
//! 5. High-probability Gaussian box cap `L_box` on `|z_a|`, and
//! 6. Pre-certified exact-rational [`ProjectionPlan`] selection in O(1) time.

use akita_error::AkitaError;
use akita_projection::{ProjectionPlan, MIN_NU_Z};

use super::{
    hiding_randomness_columns, DigitAlphabet, HiddenImage, HiddenRows, MAX_REJ1_ALPHA,
    MIN_REJ1_ALPHA, MIN_RESIDUAL_SIGMA_BINDING_RANK, RESIDUAL_RANDOMNESS_LOG_BASIS,
};
use crate::sis::{
    min_secure_l2_rank, sis_l2_table_key_for_collision_sq, SisL2TableDigest, SisL2TableKey,
    SisModulusProfileId, DEFAULT_SIS_SECURITY_POLICY,
};

/// Default challenge operator norm `Γ_op = 18` for the `R_64` `(31, 11)` challenge.
pub const DEFAULT_CHALLENGE_OP_NORM: u64 = 18;

/// Default weak-opening $\ell_2$ collision multiplier `4 * Γ_Δ = 144` (`Γ_Δ = 2 * Γ_op = 36`).
pub const DEFAULT_WEAK_OPENING_FACTOR: u64 = 144;

/// Default honest-abort security bits for the structured projection cap (`2^-40`).
pub const DEFAULT_PROJECTION_HONEST_ABORT_BITS: u32 = 40;

/// Default union-bound failure probability bits for the honest Gaussian box cap (`2^-40`).
pub const DEFAULT_BOX_CAP_FAILURE_BITS: u32 = 40;

/// Maximum fixed-point iterations for coupling LHL salts, `H_z`, and $\ell_2$ MSIS ranks.
const MAX_FIXED_POINT_ITERS: usize = 16;

/// Laurent–Massart $\chi^2$ tail parameter `t = 128 * ln(2)`.
const LAURENT_MASSART_T_CHI: f64 = 128.0 * core::f64::consts::LN_2;

/// Input specification for [`WhiteoutL2Plan::select`].
///
/// Parameterizes an arbitrary residual witness layout without hardcoding any
/// specific proof system or trace size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WhiteoutL2Input {
    /// Modulus profile (currently [`SisModulusProfileId::Q128Offset6A23801F`]).
    pub modulus: SisModulusProfileId,
    /// Rej1 Gaussian scaling factor `α ∈ 1..=4096`.
    pub rej1_alpha: u32,
    /// Optional explicit residual ring dimension (`Some(128 | 256 | 512)`), or
    /// `None` to automatically select the best feasible dimension from `{256, 512}`.
    pub ring_dimension: Option<usize>,
    /// Number of private residual witness coordinates `N_w_priv`.
    pub residual_witness_priv_len: usize,
    /// Number of public residual witness coordinates `N_w_pub` (`0` when no setup prefix enters the cut).
    pub residual_witness_pub_len: usize,
    /// Coordinate magnitude bound `B_w` on residual witness entries (`|w_i| <= B_w`).
    pub residual_witness_abs_bound: u64,
    /// Number of residual witness blocks committed by `A_a`.
    pub residual_block_count: usize,
    /// Scalar cells per residual witness block (`columns * d_A` of `A_a`).
    pub residual_block_cells: usize,
    /// Number of public residual witness blocks (`0` when no setup prefix enters the cut).
    pub residual_pub_block_count: usize,
    /// Minimum scalar inner rows required by the source level (floor on `rank_A * d`).
    pub min_inner_rows: usize,
    /// Number of outer commitment slices `S_B` (typically `1`).
    pub outer_slices: usize,
    /// Outer gadget digits per field element (`32` for balanced radix-16 over Q128).
    pub outer_digits: usize,
    /// Magnitude bound `B_outer` on outer gadget digits (`8` for balanced radix-16).
    pub outer_digit_abs_bound: u64,
    /// Number of pad cells (`P_reg * 32`).
    pub pad_cells: usize,
    /// Number of constant-operand cells (`n_prod * 16 * 64`).
    pub const_ops_cells: usize,
    /// Squared Euclidean norm bound on the constant-operand segment.
    pub const_ops_l2_sq: u128,
    /// Challenge operator norm bound `Γ_op` (`18` for `R_64` `(31, 11)`).
    pub challenge_op_norm: u64,
    /// Weak-opening collision factor `4 * Γ_Δ` (`144` for `R_64` `(31, 11)`).
    pub weak_opening_factor: u64,
    /// Honest-abort security bits for the structured projection cap (`1..=129`).
    pub projection_honest_abort_bits: u32,
    /// Union-bound failure bits for the honest Gaussian box cap `L_box` (`1..=128`).
    pub box_cap_failure_bits: u32,
}

/// Complete, certified O(1) Whiteout Option A $\ell_2$ plan.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WhiteoutL2Plan {
    /// Selected residual ring dimension `d ∈ {128, 256, 512}`.
    pub ring_dimension: usize,
    /// Certified 169-bit $\ell_2$ Module-SIS output rank for `A_a` (`>= 2`).
    pub rank_a: usize,
    /// Certified 169-bit $\ell_2$ Module-SIS output rank for `B_a` (`>= 2`).
    pub rank_b: usize,
    /// Certified 169-bit $\ell_2$ Module-SIS output rank for `A_p` (`>= 2`).
    pub rank_p: usize,
    /// LHL hiding randomness columns per outer slice of `B_a`.
    pub anchor_salt_columns: usize,
    /// LHL hiding randomness columns of `A_p` (hiding `A_p` image plus 64-coeff row `L`).
    pub pad_salt_columns: usize,
    /// Total private scalar coordinates `N_priv` in `[z]`.
    pub n_priv: usize,
    /// Total public scalar coordinates `N_pub` in `[z]`.
    pub n_pub: usize,
    /// Total active scalar coordinates `N_z = N_priv + N_pub` in `[z]`.
    pub n_z: usize,
    /// Common Gaussian standard deviation `σ = α · Γ_op · ||s_priv||_2`.
    pub gaussian_sigma: f64,
    /// Laurent–Massart `2^-128` $\chi^2$ squared-norm cap `H_z` (including public term).
    pub h_z_bound: u128,
    /// Weak-opening Euclidean squared collision norm `(4 * Γ_Δ)^2 * H_z`.
    pub collision_l2_sq: u128,
    /// Generated 169-bit Euclidean SIS table key used to certify `(rank_a, rank_b, rank_p)`.
    pub sis_l2_key: SisL2TableKey,
    /// High-probability Gaussian box cap `L_box = ceil(tau * sigma)` on `|z_a|`.
    pub l_box_cap: u64,
    /// Pre-certified exact-rational structured ternary projection plan.
    pub projection: ProjectionPlan,
}

impl WhiteoutL2Plan {
    /// Solve the coupled LHL + $\ell_2$ MSIS + Gaussian + projection fixed point
    /// in **O(1)** time.
    ///
    /// When `input.ring_dimension` is `None`, evaluates `d ∈ {256, 512}` and
    /// picks the feasible plan minimizing `(total_scalar_rows, n_z, ring_dimension)`.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] if the input parameters are invalid,
    /// the Euclidean collision norm exceeds the generated 169-bit table, the
    /// box cap exceeds `i32` range, or the exact-rational projection certificate
    /// fails.
    pub fn select(input: &WhiteoutL2Input) -> Result<Self, AkitaError> {
        validate_input(input)?;

        if let Some(d) = input.ring_dimension {
            return solve_for_dimension(input, d);
        }

        let mut best: Option<Self> = None;
        let mut last_err: Option<AkitaError> = None;
        for d in [256usize, 512usize] {
            match solve_for_dimension(input, d) {
                Ok(cand) => {
                    let better = match best {
                        None => true,
                        Some(cur) => cand.selection_key() < cur.selection_key(),
                    };
                    if better {
                        best = Some(cand);
                    }
                }
                Err(err) => {
                    last_err = Some(err);
                }
            }
        }
        best.ok_or_else(|| {
            last_err.unwrap_or_else(|| {
                AkitaError::InvalidSetup("no feasible residual ring dimension in {256, 512}".into())
            })
        })
    }

    /// Total scalar rows across `(A_a, B_a, A_p)`.
    #[inline]
    #[must_use]
    pub const fn total_scalar_rows(&self) -> usize {
        (self.rank_a + self.rank_b + self.rank_p) * self.ring_dimension
    }

    #[inline]
    const fn selection_key(&self) -> (usize, usize, usize) {
        (self.total_scalar_rows(), self.n_z, self.ring_dimension)
    }
}

fn validate_input(input: &WhiteoutL2Input) -> Result<(), AkitaError> {
    if input.modulus != SisModulusProfileId::Q128Offset6A23801F {
        return Err(AkitaError::InvalidSetup(format!(
            "whiteout L2 plan requires Q128Offset6A23801F, got {}",
            input.modulus.name()
        )));
    }
    if !(MIN_REJ1_ALPHA..=MAX_REJ1_ALPHA).contains(&input.rej1_alpha) {
        return Err(AkitaError::InvalidSetup(format!(
            "whiteout L2 rej1_alpha {} is outside {MIN_REJ1_ALPHA}..={MAX_REJ1_ALPHA}",
            input.rej1_alpha
        )));
    }
    if let Some(d) = input.ring_dimension {
        if !matches!(d, 128 | 256 | 512) {
            return Err(AkitaError::InvalidSetup(format!(
                "whiteout L2 ring_dimension {d} must be 128, 256, or 512"
            )));
        }
    }
    if input.residual_witness_priv_len == 0
        || input.residual_block_count == 0
        || input.residual_block_cells == 0
        || input.outer_slices == 0
        || input.outer_digits == 0
    {
        return Err(AkitaError::InvalidSetup(
            "whiteout L2 plan requires positive witness, block, slice, and digit counts".into(),
        ));
    }
    if input.residual_pub_block_count > input.residual_block_count {
        return Err(AkitaError::InvalidSetup(
            "whiteout L2 public block count exceeds total block count".into(),
        ));
    }
    if input.challenge_op_norm == 0 || input.weak_opening_factor == 0 {
        return Err(AkitaError::InvalidSetup(
            "whiteout L2 challenge_op_norm and weak_opening_factor must be nonzero".into(),
        ));
    }
    if !(1..=128).contains(&input.box_cap_failure_bits) {
        return Err(AkitaError::InvalidSetup(format!(
            "whiteout L2 box_cap_failure_bits {} is outside 1..=128",
            input.box_cap_failure_bits
        )));
    }
    Ok(())
}

fn solve_for_dimension(input: &WhiteoutL2Input, d: usize) -> Result<WhiteoutL2Plan, AkitaError> {
    let alphabet = DigitAlphabet {
        log_basis: RESIDUAL_RANDOMNESS_LOG_BASIS,
    };
    let min_rank_a = input
        .min_inner_rows
        .div_ceil(d)
        .max(MIN_RESIDUAL_SIGMA_BINDING_RANK);
    let mut rank_a = min_rank_a;
    let mut rank_b = MIN_RESIDUAL_SIGMA_BINDING_RANK;
    let mut rank_p = MIN_RESIDUAL_SIGMA_BINDING_RANK;

    let overflow = || AkitaError::InvalidSetup("whiteout L2 plan arithmetic overflow".into());

    let mut converged = false;
    let mut final_state = None;

    for _ in 0..MAX_FIXED_POINT_ITERS {
        let anchor_salt_columns = hiding_randomness_columns(
            HiddenImage {
                rows: rank_b,
                ring_dim: d,
                modulus: input.modulus,
                hidden: HiddenRows::None,
            },
            alphabet,
        )?;
        let pad_salt_columns = hiding_randomness_columns(
            HiddenImage {
                rows: rank_p,
                ring_dim: d,
                modulus: input.modulus,
                hidden: HiddenRows::StrideZero,
            },
            alphabet,
        )?;

        let a_salt_cells = input
            .outer_slices
            .checked_mul(anchor_salt_columns)
            .and_then(|v| v.checked_mul(d))
            .ok_or_else(overflow)?;
        let p_salt_cells = pad_salt_columns.checked_mul(d).ok_or_else(overflow)?;

        let rows_a = rank_a.checked_mul(d).ok_or_else(overflow)?;
        let t_cells = input
            .residual_block_count
            .checked_mul(rows_a)
            .and_then(|v| v.checked_mul(input.outer_digits))
            .ok_or_else(overflow)?;
        let t_pub = input
            .residual_pub_block_count
            .checked_mul(rows_a)
            .and_then(|v| v.checked_mul(input.outer_digits))
            .ok_or_else(overflow)?;
        let t_priv = t_cells - t_pub;

        let n_priv = input
            .residual_witness_priv_len
            .checked_add(t_priv)
            .and_then(|v| v.checked_add(a_salt_cells))
            .and_then(|v| v.checked_add(input.pad_cells))
            .and_then(|v| v.checked_add(input.const_ops_cells))
            .and_then(|v| v.checked_add(p_salt_cells))
            .ok_or_else(overflow)?;
        let n_pub = input
            .residual_witness_pub_len
            .checked_add(t_pub)
            .ok_or_else(overflow)?;
        let n_z = n_priv.checked_add(n_pub).ok_or_else(overflow)?;

        // Exact integer squared-norm bound on private witness s_priv.
        let b_w_sq = u128::from(input.residual_witness_abs_bound)
            .checked_mul(u128::from(input.residual_witness_abs_bound))
            .ok_or_else(overflow)?;
        let b_out_sq = u128::from(input.outer_digit_abs_bound)
            .checked_mul(u128::from(input.outer_digit_abs_bound))
            .ok_or_else(overflow)?;
        let b_salt_sq: u128 = 64; // balanced radix-16 half-range = 8 -> 8^2 = 64

        let w_priv_sq = (input.residual_witness_priv_len as u128)
            .checked_mul(b_w_sq)
            .ok_or_else(overflow)?;
        let t_priv_sq = (t_priv as u128)
            .checked_mul(b_out_sq)
            .ok_or_else(overflow)?;
        let salt_and_pad_cells = (a_salt_cells as u128)
            .checked_add(input.pad_cells as u128)
            .and_then(|v| v.checked_add(p_salt_cells as u128))
            .ok_or_else(overflow)?;
        let salt_and_pad_sq = salt_and_pad_cells
            .checked_mul(b_salt_sq)
            .ok_or_else(overflow)?;
        let s_priv_l2_sq = w_priv_sq
            .checked_add(t_priv_sq)
            .and_then(|v| v.checked_add(salt_and_pad_sq))
            .and_then(|v| v.checked_add(input.const_ops_l2_sq))
            .ok_or_else(overflow)?;

        let gamma_sq = u128::from(input.challenge_op_norm)
            .checked_mul(u128::from(input.challenge_op_norm))
            .ok_or_else(overflow)?;
        let w_pub_sq = (input.residual_witness_pub_len as u128)
            .checked_mul(b_w_sq)
            .ok_or_else(overflow)?;
        let t_pub_sq = (t_pub as u128)
            .checked_mul(b_out_sq)
            .ok_or_else(overflow)?;
        let pub_l2_sq = w_pub_sq
            .checked_add(t_pub_sq)
            .and_then(|v| v.checked_mul(gamma_sq))
            .ok_or_else(overflow)?;

        // Common Gaussian width sigma = alpha * Gamma_op * sqrt(s_priv_l2_sq)
        // and Laurent-Massart 2^-128 chi^2 cap H_z.
        let n_priv_f = n_priv as f64;
        let sigma =
            f64::from(input.rej1_alpha) * (input.challenge_op_norm as f64) * (s_priv_l2_sq as f64).sqrt();
        let chi_mult =
            1.0 + 2.0 * (LAURENT_MASSART_T_CHI / n_priv_f).sqrt() + 2.0 * (LAURENT_MASSART_T_CHI / n_priv_f);
        // Apply a tiny conservative 1 + 1e-12 factor before ceil to guard against f64 rounding down.
        let h_z_priv_f = (chi_mult * n_priv_f * sigma * sigma * (1.0 + 1e-12)).ceil();
        if !h_z_priv_f.is_finite() || h_z_priv_f <= 0.0 || h_z_priv_f >= (u128::MAX as f64) {
            return Err(AkitaError::InvalidSetup(
                "whiteout L2 Laurent-Massart H_z overflows u128".into(),
            ));
        }
        let h_z_bound = (h_z_priv_f as u128)
            .checked_add(pub_l2_sq)
            .ok_or_else(overflow)?;

        let weak_sq = u128::from(input.weak_opening_factor)
            .checked_mul(u128::from(input.weak_opening_factor))
            .ok_or_else(overflow)?;
        let collision_l2_sq = weak_sq.checked_mul(h_z_bound).ok_or_else(overflow)?;

        let sis_l2_key = sis_l2_table_key_for_collision_sq(
            DEFAULT_SIS_SECURITY_POLICY,
            SisL2TableDigest::CURRENT,
            input.modulus,
            d as u32,
            collision_l2_sq,
        )
        .ok_or_else(|| {
            AkitaError::InvalidSetup(format!(
                "whiteout L2 collision_l2_sq {collision_l2_sq} at d={d} exceeds generated 169-bit L2 SIS table"
            ))
        })?;

        let width_a = input.residual_block_cells.div_ceil(d) as u64;
        let per_slice = input.residual_block_count.div_ceil(input.outer_slices);
        let b_cells = per_slice
            .checked_mul(rows_a)
            .and_then(|v| v.checked_mul(input.outer_digits))
            .and_then(|v| v.checked_add(a_salt_cells))
            .ok_or_else(overflow)?;
        let p_cells = input
            .pad_cells
            .checked_add(input.const_ops_cells)
            .and_then(|v| v.checked_add(p_salt_cells))
            .ok_or_else(overflow)?;
        let width_b = b_cells.div_ceil(d) as u64;
        let width_p = p_cells.div_ceil(d) as u64;

        let new_rank_a = min_secure_l2_rank(sis_l2_key, width_a)
            .ok_or_else(|| {
                AkitaError::InvalidSetup(format!(
                    "no 169-bit L2 SIS rank for A_a width {width_a} at d={d}"
                ))
            })?
            .max(min_rank_a);
        let new_rank_b = min_secure_l2_rank(sis_l2_key, width_b)
            .ok_or_else(|| {
                AkitaError::InvalidSetup(format!(
                    "no 169-bit L2 SIS rank for B_a width {width_b} at d={d}"
                ))
            })?
            .max(MIN_RESIDUAL_SIGMA_BINDING_RANK);
        let new_rank_p = min_secure_l2_rank(sis_l2_key, width_p)
            .ok_or_else(|| {
                AkitaError::InvalidSetup(format!(
                    "no 169-bit L2 SIS rank for A_p width {width_p} at d={d}"
                ))
            })?
            .max(MIN_RESIDUAL_SIGMA_BINDING_RANK);

        if (new_rank_a, new_rank_b, new_rank_p) == (rank_a, rank_b, rank_p) {
            converged = true;
            final_state = Some((
                anchor_salt_columns,
                pad_salt_columns,
                n_priv,
                n_pub,
                n_z,
                sigma,
                h_z_bound,
                collision_l2_sq,
                sis_l2_key,
            ));
            break;
        }
        rank_a = new_rank_a;
        rank_b = new_rank_b;
        rank_p = new_rank_p;
    }

    if !converged {
        return Err(AkitaError::InvalidSetup(format!(
            "whiteout L2 fixed-point did not converge within {MAX_FIXED_POINT_ITERS} iterations at d={d}"
        )));
    }
    let (
        anchor_salt_columns,
        pad_salt_columns,
        n_priv,
        n_pub,
        n_z,
        gaussian_sigma,
        h_z_bound,
        collision_l2_sq,
        sis_l2_key,
    ) = final_state.ok_or_else(|| {
        AkitaError::Internal("converged whiteout L2 fixed-point missing state".into())
    })?;

    // Honest Gaussian box cap: L_box = ceil(sigma * sqrt(2 * ln(2 * N_priv * 2^b_box))).
    let ln_arg = (2.0 * (n_priv as f64)).ln()
        + f64::from(input.box_cap_failure_bits) * core::f64::consts::LN_2;
    let tau_box = (2.0 * ln_arg).sqrt();
    let l_box_f = (tau_box * gaussian_sigma * (1.0 + 1e-12)).ceil();
    if !l_box_f.is_finite() || l_box_f <= 0.0 || l_box_f > (i32::MAX as f64) {
        return Err(AkitaError::InvalidSetup(format!(
            "whiteout L2 Gaussian box cap {l_box_f} exceeds raw i32 range"
        )));
    }
    let l_box_cap = l_box_f as u64;

    // Power-of-two projection domain size nu_z = max(MIN_NU_Z, ceil(log2(n_z))).
    let nu_z = if n_z <= 1 {
        MIN_NU_Z
    } else {
        (usize::BITS - (n_z - 1).leading_zeros()).max(MIN_NU_Z)
    };
    let projection = ProjectionPlan::select(
        nu_z,
        h_z_bound,
        l_box_cap,
        input.projection_honest_abort_bits,
    )?;

    Ok(WhiteoutL2Plan {
        ring_dimension: d,
        rank_a,
        rank_b,
        rank_p,
        anchor_salt_columns,
        pad_salt_columns,
        n_priv,
        n_pub,
        n_z,
        gaussian_sigma,
        h_z_bound,
        collision_l2_sq,
        sis_l2_key,
        l_box_cap,
        projection,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Headline operating-point input approximating `T = 2^24, k = 3` from
    /// `whiteout-l2-option-a-params.md` Table 1A.
    fn headline_k3_input(alpha: u32, ring_dimension: Option<usize>) -> WhiteoutL2Input {
        WhiteoutL2Input {
            modulus: SisModulusProfileId::Q128Offset6A23801F,
            rej1_alpha: alpha,
            ring_dimension,
            residual_witness_priv_len: 1_736_324,
            residual_witness_pub_len: 0,
            residual_witness_abs_bound: 8,
            residual_block_count: 13,
            residual_block_cells: 131_072,
            residual_pub_block_count: 0,
            min_inner_rows: 256,
            outer_slices: 1,
            outer_digits: 32,
            outer_digit_abs_bound: 8,
            pad_cells: 24_576,
            const_ops_cells: 16 * 16 * 64,
            const_ops_l2_sq: 16 * 16 * 128 * 128,
            challenge_op_norm: DEFAULT_CHALLENGE_OP_NORM,
            weak_opening_factor: DEFAULT_WEAK_OPENING_FACTOR,
            projection_honest_abort_bits: DEFAULT_PROJECTION_HONEST_ABORT_BITS,
            box_cap_failure_bits: DEFAULT_BOX_CAP_FAILURE_BITS,
        }
    }

    #[test]
    fn auto_dimension_selects_d256_for_headline_k3_points() {
        // alpha = 16 -> 3 x R_256 (768 rows beats 2 x R_512 = 1024 rows)
        let plan16 = WhiteoutL2Plan::select(&headline_k3_input(16, None)).unwrap();
        assert_eq!(plan16.ring_dimension, 256);
        assert_eq!((plan16.rank_a, plan16.rank_b, plan16.rank_p), (3, 3, 3));
        assert_eq!(plan16.anchor_salt_columns, 97);
        assert_eq!(plan16.pad_salt_columns, 105);
        assert_eq!(plan16.projection.nu_z(), 22);
        assert_eq!(plan16.projection.num_layers(), 3);
        assert!(plan16.l_box_cap < 50_000_000);

        // alpha = 32 -> 4 x R_256 (ties 2 x R_512 on 1024 rows, wins on smaller n_z and d)
        let plan32 = WhiteoutL2Plan::select(&headline_k3_input(32, None)).unwrap();
        assert_eq!(plan32.ring_dimension, 256);
        assert_eq!((plan32.rank_a, plan32.rank_b, plan32.rank_p), (4, 4, 4));
        assert_eq!(plan32.anchor_salt_columns, 129);
        assert_eq!(plan32.pad_salt_columns, 137);
        assert_eq!(plan32.projection.nu_z(), 22);
        assert!(plan32.l_box_cap < 100_000_000);

        // Explicit d = 512 enforces MIN_RESIDUAL_SIGMA_BINDING_RANK >= 2 -> 2 x R_512
        let plan512 = WhiteoutL2Plan::select(&headline_k3_input(32, Some(512))).unwrap();
        assert_eq!(plan512.ring_dimension, 512);
        assert_eq!((plan512.rank_a, plan512.rank_b, plan512.rank_p), (2, 2, 2));
        assert_eq!(plan512.anchor_salt_columns, 65);
        assert_eq!(plan512.pad_salt_columns, 69);
        assert_eq!(plan512.projection.nu_z(), 22);

        // Explicit d = 128 also works (7 x R_128 at alpha = 32).
        let plan128 = WhiteoutL2Plan::select(&headline_k3_input(32, Some(128))).unwrap();
        assert_eq!(plan128.ring_dimension, 128);
        assert!(plan128.rank_a >= 6 && plan128.rank_b >= 6 && plan128.rank_p >= 6);
    }

    #[test]
    fn small_synthetic_instance_selects_valid_plan() {
        let input = WhiteoutL2Input {
            modulus: SisModulusProfileId::Q128Offset6A23801F,
            rej1_alpha: 16,
            ring_dimension: None,
            residual_witness_priv_len: 1024,
            residual_witness_pub_len: 0,
            residual_witness_abs_bound: 8,
            residual_block_count: 1,
            residual_block_cells: 1024,
            residual_pub_block_count: 0,
            min_inner_rows: 256,
            outer_slices: 1,
            outer_digits: 32,
            outer_digit_abs_bound: 8,
            pad_cells: 1024,
            const_ops_cells: 1024,
            const_ops_l2_sq: 16 * 128 * 128,
            challenge_op_norm: DEFAULT_CHALLENGE_OP_NORM,
            weak_opening_factor: DEFAULT_WEAK_OPENING_FACTOR,
            projection_honest_abort_bits: 129,
            box_cap_failure_bits: 40,
        };
        let plan = WhiteoutL2Plan::select(&input).unwrap();
        assert!(matches!(plan.ring_dimension, 256 | 512));
        assert!(plan.rank_a >= MIN_RESIDUAL_SIGMA_BINDING_RANK);
        assert!(plan.rank_b >= MIN_RESIDUAL_SIGMA_BINDING_RANK);
        assert!(plan.rank_p >= MIN_RESIDUAL_SIGMA_BINDING_RANK);
        assert!(plan.n_z <= plan.projection.domain_len());
    }

    #[test]
    fn rejects_invalid_modulus_dimension_and_excessive_alpha() {
        let mut bad_mod = headline_k3_input(16, None);
        bad_mod.modulus = SisModulusProfileId::Q64Offset59;
        assert!(matches!(
            WhiteoutL2Plan::select(&bad_mod),
            Err(AkitaError::InvalidSetup(_))
        ));

        let bad_dim = headline_k3_input(16, Some(64));
        assert!(matches!(
            WhiteoutL2Plan::select(&bad_dim),
            Err(AkitaError::InvalidSetup(_))
        ));

        // Huge alpha blows past the 2^84 L2 SIS table ceiling and fails closed.
        let huge_alpha = headline_k3_input(2048, None);
        assert!(matches!(
            WhiteoutL2Plan::select(&huge_alpha),
            Err(AkitaError::InvalidSetup(_))
        ));
    }
}
