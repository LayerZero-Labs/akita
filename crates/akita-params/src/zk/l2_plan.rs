//! O(1) planner seam for the $\ell_2$ response check with structured ternary projection.
//!
//! [`AkitaZkL2Plan::select`] solves the exact fixed-point loop coupling:
//! 1. Leftover-hash-lemma hiding columns ([`blinding_cols_for`]),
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
    blinding_cols_for, DigitAlphabet, HiddenImage, HiddenRows, BLINDING_LOG_BASIS, MAX_REJ1_ALPHA,
    MIN_REJ1_ALPHA, MIN_RESIDUAL_SIGMA_BINDING_RANK,
};
use crate::sis::{
    min_secure_l2_rank, sis_l2_table_key_for_collision_sq, SisL2TableDigest, SisL2TableKey,
    SisModulusProfileId, DEFAULT_SIS_SECURITY_POLICY,
};

/// Default challenge operator norm `Γ_op = 18` for the `R_64` `(31, 11)` challenge.
pub const DEFAULT_CHALLENGE_OP_NORM: u64 = 18;

/// Default weak-opening $\ell_2$ collision multiplier `4 * Γ_Δ = 144` (`Γ_Δ = 2 * Γ_op = 36`).
pub const DEFAULT_WEAK_OPENING_FACTOR: u64 = 144;

/// Mod-5 transport weak-opening collision multiplier `4 * Γ_Δ = 4 * 880 = 3520`.
pub const TRANSPORT_MOD5_WEAK_OPENING_FACTOR: u64 = 3_520;

/// Mod-5 transport head Gaussian standard deviation `\sigma_u = 4.5 = 9/2`.
pub const TRANSPORT_MOD5_SIGMA_U: f64 = 4.5;

/// Half-modulus `(p_1 * p_2 - 1) / 2` for the two-prime 31-bit CRT-NTT
/// (`p_1 = 2_147_483_137`, `p_2 = 2_147_479_937`, `p_1 * p_2 = 4_611_676_951_753_322_369`).
pub const TRANSPORT_MOD5_CRT_HALF_MODULUS: u128 = 2_305_838_475_876_661_184;

/// Maximum `l_box_cap` admitted by S1 certified transport completion presets
/// (`CompletionZ23Transport`, signed 23-bit source: `|z_i| <= 2^22 - 1 = 4_194_303`).
pub const TRANSPORT_MOD5_MAX_L_BOX: u64 = (1u64 << 22) - 1;

/// Default honest-abort security bits for the structured projection cap (`2^-40`).
pub const DEFAULT_PROJECTION_HONEST_ABORT_BITS: u32 = 40;

/// Default union-bound failure probability bits for the honest Gaussian box cap (`2^-40`).
pub const DEFAULT_BOX_CAP_FAILURE_BITS: u32 = 40;

/// Maximum fixed-point iterations for coupling blinding widths, `H_z`, and $\ell_2$ MSIS ranks.
const MAX_FIXED_POINT_ITERS: usize = 16;

/// Laurent–Massart $\chi^2$ tail parameter `t = 128 * ln(2)`.
const LAURENT_MASSART_T_CHI: f64 = 128.0 * core::f64::consts::LN_2;

/// Input specification for [`AkitaZkL2Plan::select`].
///
/// Parameterizes an arbitrary residual witness layout without hardcoding any
/// specific proof system or trace size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AkitaZkL2Input {
    /// Base-field modulus profile.
    pub modulus: SisModulusProfileId,
    /// Number of base-field coordinates in a claim.
    pub claim_extension_degree: usize,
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
    /// Number of residual witness blocks committed by `A_res`.
    pub residual_block_count: usize,
    /// Scalar cells per residual witness block (`columns * d_A` of `A_res`).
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
    pub operand_pad_cells: usize,
    /// Squared Euclidean norm bound on the constant-operand segment.
    pub operand_pad_l2_sq: u128,
    /// Challenge operator norm bound `Γ_op` (`18` for `R_64` `(31, 11)`).
    pub challenge_op_norm: u64,
    /// Weak-opening collision factor `4 * Γ_Δ` (`144` for `R_64` `(31, 11)`).
    pub weak_opening_factor: u64,
    /// Honest-abort security bits for the structured projection cap (`1..=129`).
    pub projection_honest_abort_bits: u32,
    /// Union-bound failure bits for the honest Gaussian box cap `L_box` (`1..=128`).
    pub box_cap_failure_bits: u32,
}

/// Certified $\ell_2$ response plan selected in constant time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AkitaZkL2Plan {
    /// Rejection scale used to derive the common Gaussian width and response bounds.
    pub rej1_alpha: u32,
    /// Selected residual ring dimension `d ∈ {128, 256, 512}`.
    pub ring_dimension: usize,
    /// Certified 169-bit $\ell_2$ Module-SIS output rank for `A_res` (`>= 2`).
    pub inner_rank: usize,
    /// Certified 169-bit $\ell_2$ Module-SIS output rank for `B_res` (`>= 2`).
    pub outer_rank: usize,
    /// Certified 169-bit $\ell_2$ Module-SIS output rank for `A_p` (`>= 2`).
    pub rank_p: usize,
    /// LHL hiding randomness columns per outer slice of `B_res`.
    pub residual_blinding_cols: usize,
    /// LHL hiding randomness columns of `A_p` (hiding `A_p` image plus 64-coeff row `L`).
    pub pad_blinding_cols: usize,
    /// Total private scalar coordinates `N_priv` in `[z]`.
    pub n_priv: usize,
    /// Total public scalar coordinates `N_pub` in `[z]`.
    pub n_pub: usize,
    /// Total active scalar coordinates `N_z = N_priv + N_pub` in `[z]`.
    pub n_z: usize,
    /// Common Gaussian standard deviation `σ = α · Γ_op · ||s_priv||_2`.
    pub gaussian_sigma: f64,
    /// Laurent–Massart `2^-128` private squared-norm cap.
    pub h_priv_bound: u128,
    /// Deterministic squared-norm allowance for the public response.
    pub h_pub_bound: u128,
    /// Total squared-norm cap `H_z = H_priv + H_pub`.
    pub h_z_bound: u128,
    /// Weak-opening Euclidean squared collision norm `(4 * Γ_Δ)^2 * H_z`.
    pub collision_l2_sq: u128,
    /// Generated 169-bit Euclidean SIS table key used to certify `(inner_rank, outer_rank, rank_p)`.
    pub sis_l2_key: SisL2TableKey,
    /// High-probability Gaussian box cap `L_box = ceil(tau * sigma)` on `|z_a|`.
    pub l_box_cap: u64,
    /// Pre-certified exact-rational structured ternary projection plan.
    pub projection: ProjectionPlan,
}

impl AkitaZkL2Plan {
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
    pub fn select(input: &AkitaZkL2Input) -> Result<Self, AkitaError> {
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
        (self.inner_rank + self.outer_rank + self.rank_p) * self.ring_dimension
    }

    #[inline]
    const fn selection_key(&self) -> (usize, usize, usize) {
        (self.total_scalar_rows(), self.n_z, self.ring_dimension)
    }
}

pub(super) fn supported_claim_field(modulus: SisModulusProfileId, degree: usize) -> bool {
    matches!(
        (modulus, degree),
        (SisModulusProfileId::Q128Offset6A23801F, 1) | (SisModulusProfileId::Q64Offset59, 2)
    )
}

fn validate_input(input: &AkitaZkL2Input) -> Result<(), AkitaError> {
    if !supported_claim_field(input.modulus, input.claim_extension_degree) {
        return Err(AkitaError::InvalidSetup(format!(
            "unsupported Akita ZK L2 claim degree {} for {}",
            input.claim_extension_degree,
            input.modulus.name()
        )));
    }
    if !(MIN_REJ1_ALPHA..=MAX_REJ1_ALPHA).contains(&input.rej1_alpha) {
        return Err(AkitaError::InvalidSetup(format!(
            "Akita ZK L2 rej1_alpha {} is outside {MIN_REJ1_ALPHA}..={MAX_REJ1_ALPHA}",
            input.rej1_alpha
        )));
    }
    if let Some(d) = input.ring_dimension {
        if !matches!(d, 128 | 256 | 512) {
            return Err(AkitaError::InvalidSetup(format!(
                "Akita ZK L2 ring_dimension {d} must be 128, 256, or 512"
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
            "Akita ZK L2 plan requires positive witness, block, slice, and digit counts".into(),
        ));
    }
    if input.residual_pub_block_count > input.residual_block_count {
        return Err(AkitaError::InvalidSetup(
            "Akita ZK L2 public block count exceeds total block count".into(),
        ));
    }
    if input.challenge_op_norm == 0 || input.weak_opening_factor == 0 {
        return Err(AkitaError::InvalidSetup(
            "Akita ZK L2 challenge_op_norm and weak_opening_factor must be nonzero".into(),
        ));
    }
    if !(1..=128).contains(&input.box_cap_failure_bits) {
        return Err(AkitaError::InvalidSetup(format!(
            "Akita ZK L2 box_cap_failure_bits {} is outside 1..=128",
            input.box_cap_failure_bits
        )));
    }
    Ok(())
}

fn solve_for_dimension(input: &AkitaZkL2Input, d: usize) -> Result<AkitaZkL2Plan, AkitaError> {
    let alphabet = DigitAlphabet {
        log_basis: BLINDING_LOG_BASIS,
    };
    let min_inner_rank = input
        .min_inner_rows
        .div_ceil(d)
        .max(MIN_RESIDUAL_SIGMA_BINDING_RANK);
    let mut inner_rank = min_inner_rank;
    let mut outer_rank = MIN_RESIDUAL_SIGMA_BINDING_RANK;
    let mut rank_p = MIN_RESIDUAL_SIGMA_BINDING_RANK;

    let overflow = || AkitaError::InvalidSetup("Akita ZK L2 plan arithmetic overflow".into());

    let mut converged = false;
    let mut final_state = None;

    for _ in 0..MAX_FIXED_POINT_ITERS {
        let residual_blinding_cols = blinding_cols_for(
            HiddenImage {
                rows: outer_rank,
                ring_dim: d,
                modulus: input.modulus,
                hidden: HiddenRows::None,
            },
            alphabet,
        )?;
        let pad_blinding_cols = blinding_cols_for(
            HiddenImage {
                rows: rank_p,
                ring_dim: d,
                modulus: input.modulus,
                hidden: HiddenRows::StrideZero(input.claim_extension_degree),
            },
            alphabet,
        )?;

        let a_blinding_cells = input
            .outer_slices
            .checked_mul(residual_blinding_cols)
            .and_then(|v| v.checked_mul(d))
            .ok_or_else(overflow)?;
        let p_blinding_cells = pad_blinding_cols.checked_mul(d).ok_or_else(overflow)?;

        let rows_a = inner_rank.checked_mul(d).ok_or_else(overflow)?;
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
            .and_then(|v| v.checked_add(a_blinding_cells))
            .and_then(|v| v.checked_add(input.pad_cells))
            .and_then(|v| v.checked_add(input.operand_pad_cells))
            .and_then(|v| v.checked_add(p_blinding_cells))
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
        let b_blinding_sq: u128 = 64; // balanced radix-16 half-range = 8 -> 8^2 = 64

        let w_priv_sq = (input.residual_witness_priv_len as u128)
            .checked_mul(b_w_sq)
            .ok_or_else(overflow)?;
        let t_priv_sq = (t_priv as u128)
            .checked_mul(b_out_sq)
            .ok_or_else(overflow)?;
        let blinding_and_pad_cells = (a_blinding_cells as u128)
            .checked_add(input.pad_cells as u128)
            .and_then(|v| v.checked_add(p_blinding_cells as u128))
            .ok_or_else(overflow)?;
        let blinding_and_pad_sq = blinding_and_pad_cells
            .checked_mul(b_blinding_sq)
            .ok_or_else(overflow)?;
        let s_priv_l2_sq = w_priv_sq
            .checked_add(t_priv_sq)
            .and_then(|v| v.checked_add(blinding_and_pad_sq))
            .and_then(|v| v.checked_add(input.operand_pad_l2_sq))
            .ok_or_else(overflow)?;

        let gamma_sq = u128::from(input.challenge_op_norm)
            .checked_mul(u128::from(input.challenge_op_norm))
            .ok_or_else(overflow)?;
        let w_pub_sq = (input.residual_witness_pub_len as u128)
            .checked_mul(b_w_sq)
            .ok_or_else(overflow)?;
        let t_pub_sq = (t_pub as u128).checked_mul(b_out_sq).ok_or_else(overflow)?;
        let pub_l2_sq = w_pub_sq
            .checked_add(t_pub_sq)
            .and_then(|v| v.checked_mul(gamma_sq))
            .ok_or_else(overflow)?;

        // Common Gaussian width sigma = alpha * Gamma_op * sqrt(s_priv_l2_sq)
        // and Laurent-Massart 2^-128 chi^2 cap H_z.
        let n_priv_f = n_priv as f64;
        let sigma = f64::from(input.rej1_alpha)
            * (input.challenge_op_norm as f64)
            * (s_priv_l2_sq as f64).sqrt();
        let chi_mult = 1.0
            + 2.0 * (LAURENT_MASSART_T_CHI / n_priv_f).sqrt()
            + 2.0 * (LAURENT_MASSART_T_CHI / n_priv_f);
        // Apply a tiny conservative 1 + 1e-12 factor before ceil to guard against f64 rounding down.
        let h_z_priv_f = (chi_mult * n_priv_f * sigma * sigma * (1.0 + 1e-12)).ceil();
        if !h_z_priv_f.is_finite() || h_z_priv_f <= 0.0 || h_z_priv_f >= (u128::MAX as f64) {
            return Err(AkitaError::InvalidSetup(
                "Akita ZK L2 Laurent-Massart H_z overflows u128".into(),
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
                "Akita ZK L2 collision_l2_sq {collision_l2_sq} at d={d} exceeds generated 169-bit L2 SIS table"
            ))
        })?;

        let width_a = input.residual_block_cells.div_ceil(d) as u64;
        let per_slice = input.residual_block_count.div_ceil(input.outer_slices);
        let b_cells = per_slice
            .checked_mul(rows_a)
            .and_then(|v| v.checked_mul(input.outer_digits))
            .and_then(|v| v.checked_add(a_blinding_cells))
            .ok_or_else(overflow)?;
        let p_cells = input
            .pad_cells
            .checked_add(input.operand_pad_cells)
            .and_then(|v| v.checked_add(p_blinding_cells))
            .ok_or_else(overflow)?;
        let width_b = b_cells.div_ceil(d) as u64;
        let width_p = p_cells.div_ceil(d) as u64;

        let new_inner_rank = min_secure_l2_rank(sis_l2_key, width_a)
            .ok_or_else(|| {
                AkitaError::InvalidSetup(format!(
                    "no 169-bit L2 SIS rank for A_a width {width_a} at d={d}"
                ))
            })?
            .max(min_inner_rank);
        let new_outer_rank = min_secure_l2_rank(sis_l2_key, width_b)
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

        if (new_inner_rank, new_outer_rank, new_rank_p) == (inner_rank, outer_rank, rank_p) {
            converged = true;
            final_state = Some((
                residual_blinding_cols,
                pad_blinding_cols,
                n_priv,
                n_pub,
                n_z,
                sigma,
                h_z_priv_f as u128,
                pub_l2_sq,
                h_z_bound,
                collision_l2_sq,
                sis_l2_key,
            ));
            break;
        }
        inner_rank = new_inner_rank;
        outer_rank = new_outer_rank;
        rank_p = new_rank_p;
    }

    if !converged {
        return Err(AkitaError::InvalidSetup(format!(
            "Akita ZK L2 fixed-point did not converge within {MAX_FIXED_POINT_ITERS} iterations at d={d}"
        )));
    }
    let (
        residual_blinding_cols,
        pad_blinding_cols,
        n_priv,
        n_pub,
        n_z,
        gaussian_sigma,
        h_priv_bound,
        h_pub_bound,
        h_z_bound,
        collision_l2_sq,
        sis_l2_key,
    ) = final_state.ok_or_else(|| {
        AkitaError::Internal("converged Akita ZK L2 fixed-point missing state".into())
    })?;

    let l_box_cap = gaussian_box_cap(gaussian_sigma, n_priv, input.box_cap_failure_bits)?;

    // Power-of-two projection domain size nu_z = max(MIN_NU_Z, ceil(log2(n_z))).
    let nu_z = if n_z <= 1 {
        MIN_NU_Z
    } else {
        (usize::BITS - (n_z - 1).leading_zeros()).max(MIN_NU_Z)
    };
    let projection = ProjectionPlan::select_for_modulus(
        input.modulus.modulus(),
        nu_z,
        h_z_bound,
        l_box_cap,
        input.projection_honest_abort_bits,
    )?;

    Ok(AkitaZkL2Plan {
        rej1_alpha: input.rej1_alpha,
        ring_dimension: d,
        inner_rank,
        outer_rank,
        rank_p,
        residual_blinding_cols,
        pad_blinding_cols,
        n_priv,
        n_pub,
        n_z,
        gaussian_sigma,
        h_priv_bound,
        h_pub_bound,
        h_z_bound,
        collision_l2_sq,
        sis_l2_key,
        l_box_cap,
        projection,
    })
}

#[cfg(test)]
mod tests;

/// Exact integer scaling factor `k = ceil((13/9) * sqrt(s_priv_l2_sq))` (>= 1)
/// guaranteeing `t = (2/81) * (1 + ||s||_2^2 / k^2) <= 500 / 13689 = t_max`.
pub fn transport_mod5_scale_k(s_priv_l2_sq: u128) -> Result<u64, AkitaError> {
    if s_priv_l2_sq == 0 {
        return Ok(1);
    }
    let rhs = 169u128
        .checked_mul(s_priv_l2_sq)
        .ok_or_else(|| AkitaError::InvalidSetup("transport scale k overflow".into()))?;
    let k_sq_min = rhs.div_ceil(81);
    let mut k = k_sq_min.isqrt();
    while k.checked_mul(k).and_then(|sq| sq.checked_mul(81)) < Some(rhs) {
        k = k
            .checked_add(1)
            .ok_or_else(|| AkitaError::InvalidSetup("transport scale k overflow".into()))?;
    }
    let k = u64::try_from(k.max(1))
        .map_err(|_| AkitaError::InvalidSetup("transport scale k exceeds u64".into()))?;
    // Guarantee sigma = 4.5 * k is exact in binary64 and <= MAX_GAUSSIAN_SIGMA (2^26).
    if 9u128 * u128::from(k) > 2u128 * (1u128 << 26) {
        return Err(AkitaError::InvalidSetup(
            "transport sigma = 4.5 * k exceeds MAX_GAUSSIAN_SIGMA".into(),
        ));
    }
    Ok(k)
}

/// Fix 3 range assertion: prove `|A_k| <= 32 * sigma * sqrt(n_priv) * sqrt(s_priv_l2_sq)`
/// stays strictly below `(p_1 * p_2 - 1) / 2` with a conservative safety margin,
/// preventing any silent wrap in the two-prime CRT-NTT correlation.
pub fn check_transport_mod5_crt_range(
    sigma: f64,
    n_priv: usize,
    s_priv_l2_sq: u128,
) -> Result<(), AkitaError> {
    if !sigma.is_finite() || sigma <= 0.0 || n_priv == 0 {
        return Err(AkitaError::InvalidSetup(
            "invalid transport CRT range inputs".into(),
        ));
    }
    // Upper-bound Cauchy-Schwarz: max_i |y_i| <= 32 * sigma (tail-cut sampler),
    // so ||y||_2 <= 32 * sigma * sqrt(n_priv) and |<y, X^k s>| <= ||y||_2 * ||s||_2.
    // All 64 transport steps have magnitude <= 4, and each moves a correlation by
    // at most 4 * ||s||_2^2: +256 * s_priv_l2_sq. The head term k^2 * z_u[j] with
    // |z_u[j]| <= 22 and k = sigma / 4.5 is added as well, so the bound also
    // covers a_j = k^2 * z_u[j] + <y, X^j s> if it is ever lifted through the CRT.
    let scale_k = sigma / TRANSPORT_MOD5_SIGMA_U;
    let bound = 32.0 * sigma * (n_priv as f64).sqrt() * (s_priv_l2_sq as f64).sqrt()
        + 256.0 * (s_priv_l2_sq as f64)
        + 22.0 * scale_k * scale_k;
    let safe_limit = (TRANSPORT_MOD5_CRT_HALF_MODULUS as f64) / (1.0 + 1e-6);
    if !bound.is_finite() || bound >= safe_limit {
        return Err(AkitaError::InvalidSetup(format!(
            "transport CRT correlation bound {bound:.3e} reaches two-prime limit {safe_limit:.3e}"
        )));
    }
    Ok(())
}

/// Certified $\ell_2$ response plan for candidate C1 (`SigmaSamplerMode::TransportMod5`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AkitaZkTransportL2Plan {
    /// Underlying certified $\ell_2$ plan (`gaussian_sigma = 4.5 * scale_k`, `n_pub == 0`).
    pub base: AkitaZkL2Plan,
    /// Exact integer scaling factor `k = ceil((13/9) * sqrt(s_priv_l2_sq_bound))`.
    pub scale_k: u64,
    /// Deterministic upper bound `S_priv` on `||s_priv||_2^2` enforced before the attempt loop.
    pub s_priv_l2_sq_bound: u128,
    /// Weak-opening factor `3520 = 4 * 880`.
    pub weak_opening_factor: u64,
}

impl AkitaZkTransportL2Plan {
    /// Solve the coupled LHL + $\ell_2$ MSIS + transport Gaussian + projection fixed point.
    ///
    /// Enforces Fix 2 (`n_pub == 0`), Fix 3 (two-prime CRT correlation range),
    /// 169-bit $\ell_2$ SIS table admission at factor `3520`, and S1 box admission
    /// (`l_box_cap <= TRANSPORT_MOD5_MAX_L_BOX`).
    pub fn select(input: &AkitaZkL2Input) -> Result<Self, AkitaError> {
        validate_input(input)?;
        // Fix 2: transport mode admits no public response coordinates.
        if input.residual_witness_pub_len != 0 || input.residual_pub_block_count != 0 {
            return Err(AkitaError::InvalidSetup(
                "TransportMod5 requires n_pub == 0 (no public residual coordinates)".into(),
            ));
        }
        if input.weak_opening_factor != TRANSPORT_MOD5_WEAK_OPENING_FACTOR {
            return Err(AkitaError::InvalidSetup(format!(
                "TransportMod5 requires weak_opening_factor == {TRANSPORT_MOD5_WEAK_OPENING_FACTOR}, got {}",
                input.weak_opening_factor
            )));
        }
        if let Some(d) = input.ring_dimension {
            return solve_transport_for_dimension(input, d);
        }
        let mut best: Option<Self> = None;
        let mut last_err: Option<AkitaError> = None;
        for d in [256usize, 512usize] {
            match solve_transport_for_dimension(input, d) {
                Ok(cand) => {
                    let better = match best {
                        None => true,
                        Some(cur) => cand.base.selection_key() < cur.base.selection_key(),
                    };
                    if better {
                        best = Some(cand);
                    }
                }
                Err(err) => last_err = Some(err),
            }
        }
        best.ok_or_else(|| {
            last_err.unwrap_or_else(|| {
                AkitaError::InvalidSetup(
                    "no feasible transport ring dimension in {256, 512}".into(),
                )
            })
        })
    }
}

fn solve_transport_for_dimension(
    input: &AkitaZkL2Input,
    d: usize,
) -> Result<AkitaZkTransportL2Plan, AkitaError> {
    let alphabet = DigitAlphabet {
        log_basis: BLINDING_LOG_BASIS,
    };
    let min_inner_rank = input
        .min_inner_rows
        .div_ceil(d)
        .max(MIN_RESIDUAL_SIGMA_BINDING_RANK);
    let mut inner_rank = min_inner_rank;
    let mut outer_rank = MIN_RESIDUAL_SIGMA_BINDING_RANK;
    let mut rank_p = MIN_RESIDUAL_SIGMA_BINDING_RANK;

    let overflow = || AkitaError::InvalidSetup("Akita ZK transport L2 plan overflow".into());
    let mut final_state = None;

    for _ in 0..MAX_FIXED_POINT_ITERS {
        let residual_blinding_cols = blinding_cols_for(
            HiddenImage {
                rows: outer_rank,
                ring_dim: d,
                modulus: input.modulus,
                hidden: HiddenRows::None,
            },
            alphabet,
        )?;
        let pad_blinding_cols = blinding_cols_for(
            HiddenImage {
                rows: rank_p,
                ring_dim: d,
                modulus: input.modulus,
                hidden: HiddenRows::StrideZero(input.claim_extension_degree),
            },
            alphabet,
        )?;
        let a_blinding_cells = input
            .outer_slices
            .checked_mul(residual_blinding_cols)
            .and_then(|v| v.checked_mul(d))
            .ok_or_else(overflow)?;
        let p_blinding_cells = pad_blinding_cols.checked_mul(d).ok_or_else(overflow)?;
        let rows_a = inner_rank.checked_mul(d).ok_or_else(overflow)?;
        let t_priv = input
            .residual_block_count
            .checked_mul(rows_a)
            .and_then(|v| v.checked_mul(input.outer_digits))
            .ok_or_else(overflow)?;
        let n_priv = input
            .residual_witness_priv_len
            .checked_add(t_priv)
            .and_then(|v| v.checked_add(a_blinding_cells))
            .and_then(|v| v.checked_add(input.pad_cells))
            .and_then(|v| v.checked_add(input.operand_pad_cells))
            .and_then(|v| v.checked_add(p_blinding_cells))
            .ok_or_else(overflow)?;

        let b_w_sq = u128::from(input.residual_witness_abs_bound)
            .checked_mul(u128::from(input.residual_witness_abs_bound))
            .ok_or_else(overflow)?;
        let b_out_sq = u128::from(input.outer_digit_abs_bound)
            .checked_mul(u128::from(input.outer_digit_abs_bound))
            .ok_or_else(overflow)?;
        let b_blinding_sq: u128 = 64;
        let w_priv_sq = (input.residual_witness_priv_len as u128)
            .checked_mul(b_w_sq)
            .ok_or_else(overflow)?;
        let t_priv_sq = (t_priv as u128)
            .checked_mul(b_out_sq)
            .ok_or_else(overflow)?;
        let blinding_and_pad_sq = (a_blinding_cells as u128)
            .checked_add(input.pad_cells as u128)
            .and_then(|v| v.checked_add(p_blinding_cells as u128))
            .and_then(|v| v.checked_mul(b_blinding_sq))
            .ok_or_else(overflow)?;
        let s_priv_l2_sq = w_priv_sq
            .checked_add(t_priv_sq)
            .and_then(|v| v.checked_add(blinding_and_pad_sq))
            .and_then(|v| v.checked_add(input.operand_pad_l2_sq))
            .ok_or_else(overflow)?;

        let scale_k = transport_mod5_scale_k(s_priv_l2_sq)?;
        let sigma = TRANSPORT_MOD5_SIGMA_U * (scale_k as f64);
        check_transport_mod5_crt_range(sigma, n_priv, s_priv_l2_sq)?;

        let n_priv_f = n_priv as f64;
        let chi_mult = 1.0
            + 2.0 * (LAURENT_MASSART_T_CHI / n_priv_f).sqrt()
            + 2.0 * (LAURENT_MASSART_T_CHI / n_priv_f);
        let h_z_priv_f = (chi_mult * n_priv_f * sigma * sigma * (1.0 + 1e-12)).ceil();
        if !h_z_priv_f.is_finite() || h_z_priv_f <= 0.0 || h_z_priv_f >= (u128::MAX as f64) {
            return Err(AkitaError::InvalidSetup(
                "Akita ZK transport Laurent-Massart H_z overflows u128".into(),
            ));
        }
        let h_z_bound = h_z_priv_f as u128;
        let weak_sq = u128::from(TRANSPORT_MOD5_WEAK_OPENING_FACTOR)
            .checked_mul(u128::from(TRANSPORT_MOD5_WEAK_OPENING_FACTOR))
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
                "transport collision_l2_sq {collision_l2_sq} at d={d} exceeds 169-bit L2 SIS table"
            ))
        })?;

        let width_a = input.residual_block_cells.div_ceil(d) as u64;
        let per_slice = input.residual_block_count.div_ceil(input.outer_slices);
        let b_cells = per_slice
            .checked_mul(rows_a)
            .and_then(|v| v.checked_mul(input.outer_digits))
            .and_then(|v| v.checked_add(a_blinding_cells))
            .ok_or_else(overflow)?;
        let p_cells = input
            .pad_cells
            .checked_add(input.operand_pad_cells)
            .and_then(|v| v.checked_add(p_blinding_cells))
            .ok_or_else(overflow)?;
        let width_b = b_cells.div_ceil(d) as u64;
        let width_p = p_cells.div_ceil(d) as u64;

        let new_inner_rank = min_secure_l2_rank(sis_l2_key, width_a)
            .ok_or_else(|| {
                AkitaError::InvalidSetup(format!("no L2 SIS rank for A_a width {width_a}"))
            })?
            .max(min_inner_rank);
        let new_outer_rank = min_secure_l2_rank(sis_l2_key, width_b)
            .ok_or_else(|| {
                AkitaError::InvalidSetup(format!("no L2 SIS rank for B_a width {width_b}"))
            })?
            .max(MIN_RESIDUAL_SIGMA_BINDING_RANK);
        let new_rank_p = min_secure_l2_rank(sis_l2_key, width_p)
            .ok_or_else(|| {
                AkitaError::InvalidSetup(format!("no L2 SIS rank for A_p width {width_p}"))
            })?
            .max(MIN_RESIDUAL_SIGMA_BINDING_RANK);

        if (new_inner_rank, new_outer_rank, new_rank_p) == (inner_rank, outer_rank, rank_p) {
            final_state = Some((
                residual_blinding_cols,
                pad_blinding_cols,
                n_priv,
                s_priv_l2_sq,
                scale_k,
                sigma,
                h_z_bound,
                collision_l2_sq,
                sis_l2_key,
            ));
            break;
        }
        inner_rank = new_inner_rank;
        outer_rank = new_outer_rank;
        rank_p = new_rank_p;
    }

    let (
        residual_blinding_cols,
        pad_blinding_cols,
        n_priv,
        s_priv_l2_sq_bound,
        scale_k,
        gaussian_sigma,
        h_z_bound,
        collision_l2_sq,
        sis_l2_key,
    ) = final_state.ok_or_else(|| {
        AkitaError::InvalidSetup(format!(
            "transport L2 fixed-point did not converge within {MAX_FIXED_POINT_ITERS} iterations"
        ))
    })?;

    let l_box_cap = gaussian_box_cap(gaussian_sigma, n_priv, input.box_cap_failure_bits)?;
    if l_box_cap > TRANSPORT_MOD5_MAX_L_BOX {
        return Err(AkitaError::InvalidSetup(format!(
            "transport l_box_cap {l_box_cap} exceeds S1 certified Z23Transport limit {TRANSPORT_MOD5_MAX_L_BOX}"
        )));
    }
    let nu_z = if n_priv <= 1 {
        MIN_NU_Z
    } else {
        (usize::BITS - (n_priv - 1).leading_zeros()).max(MIN_NU_Z)
    };
    let projection = ProjectionPlan::select_for_modulus(
        input.modulus.modulus(),
        nu_z,
        h_z_bound,
        l_box_cap,
        input.projection_honest_abort_bits,
    )?;

    Ok(AkitaZkTransportL2Plan {
        base: AkitaZkL2Plan {
            rej1_alpha: input.rej1_alpha,
            ring_dimension: d,
            inner_rank,
            outer_rank,
            rank_p,
            residual_blinding_cols,
            pad_blinding_cols,
            n_priv,
            n_pub: 0,
            n_z: n_priv,
            gaussian_sigma,
            h_priv_bound: h_z_bound,
            h_pub_bound: 0,
            h_z_bound,
            collision_l2_sq,
            sis_l2_key,
            l_box_cap,
            projection,
        },
        scale_k,
        s_priv_l2_sq_bound,
        weak_opening_factor: TRANSPORT_MOD5_WEAK_OPENING_FACTOR,
    })
}

/// Upper bound on `sigma * sqrt(2 * ln(2 * n_priv * 2^failure_bits))`.
///
/// Computes the bound from the exact binary64 width and the rational
/// upper bound ln(2) < 355/512, using only integer arithmetic.
///
/// # Errors
///
/// Returns an error for an unsupported width, empty private witness,
/// arithmetic overflow, or a cap that reaches the i16 limb limit.
pub fn gaussian_box_cap(sigma: f64, n_priv: usize, failure_bits: u32) -> Result<u64, AkitaError> {
    let invalid_cap =
        || AkitaError::InvalidSetup("Gaussian box cap must be positive and < 2^30".into());
    let bits = sigma.to_bits();
    let exp = (bits >> 52) as i32;
    if n_priv == 0 || !(1..=1050).contains(&exp) || sigma > MAX_GAUSSIAN_SIGMA {
        return Err(invalid_cap());
    }
    // ceil(log2(2*n_priv)), without overflowing when doubling n_priv.
    let log2 = 1 + usize::BITS - (n_priv - 1).leading_zeros();
    let tail_bits = u128::from(log2) + u128::from(failure_bits);
    let mantissa = u128::from((1 << 52) | (bits & ((1 << 52) - 1)));
    // ln(2) = 2*atanh(1/3). Three series terms plus a geometric
    // bound on the remaining positive terms give ln(2) < 355/512.
    let numerator = (mantissa * mantissa)
        .checked_mul(355 * tail_bits)
        .ok_or_else(invalid_cap)?;
    let shift = (8 + 2 * (1075 - exp)) as u32;
    let square = if shift >= 128 {
        1
    } else {
        (numerator >> shift) + u128::from(numerator.trailing_zeros() < shift)
    };
    let floor = square.isqrt();
    let cap = floor + u128::from(floor * floor != square);
    if cap >= 1 << 30 {
        return Err(invalid_cap());
    }
    Ok(cap as u64)
}

/// Maximum Gaussian width compatible with the i32 sampler's tail budget.
pub const MAX_GAUSSIAN_SIGMA: f64 = (1u64 << 26) as f64;
