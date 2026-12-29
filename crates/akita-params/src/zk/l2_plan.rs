//! Joint selection of hiding columns, Gaussian response bounds, Euclidean
//! Module-SIS ranks and the structured projection. The ranks determine the
//! witness length, which in turn determines the collision radius.

use akita_error::{checked, AkitaError};
use akita_projection::{ProjectionPlan, MIN_NU_Z};

use super::transport::{
    gaussian_width, z_l2_sq_bound, z_linf_bound, MAX_TRANSPORT_COORDINATES, MAX_TRANSPORT_SIGMA,
    MAX_WITNESS_COEFF, MIN_TRANSPORT_SIGMA, WEAK_OPENING_FACTOR,
};
use super::{
    blinding_cols_for, supported_claim_field, AkitaZkConfig, DigitAlphabet, HiddenImage,
    HiddenRows, BLINDING_LOG_BASIS, MIN_RESIDUAL_SIGMA_BINDING_RANK,
};
use crate::sis::{
    min_secure_l2_rank, sis_l2_table_key_for_collision_sq, SisL2TableDigest, SisL2TableKey,
    SisModulusProfileId, DEFAULT_SIS_SECURITY_POLICY,
};

/// Default honest-abort security bits for the structured projection cap.
pub const DEFAULT_PROJECTION_HONEST_ABORT_BITS: u32 = 40;

const MAX_FIXED_POINT_ITERS: usize = 16;

/// Width and caps for the full response, including public coordinates.
///
/// The fields are private so that only [`Self::new`] can produce them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResponseBounds {
    modulus: u128,
    n_z: usize,
    sigma: u32,
    z_l2_sq_bound: u128,
    z_linf_bound: u32,
}

impl ResponseBounds {
    /// Derive the transport parameters from the public upper bound `B²` on
    /// the witness norm squared. Reject sizes outside the sampler’s integer
    /// ranges and caps that do not lift uniquely from the base field.
    pub fn new(modulus: u128, n_z: usize, b_sq: u128) -> Result<Self, AkitaError> {
        let invalid = || {
            AkitaError::InvalidSetup(
                "Gaussian transport width or cap exceeds its integer range".into(),
            )
        };
        if !(1..=MAX_TRANSPORT_COORDINATES).contains(&n_z) {
            return Err(AkitaError::InvalidSetup(format!(
                "Gaussian transport length {n_z} is outside 1..={MAX_TRANSPORT_COORDINATES}"
            )));
        }
        let sigma = gaussian_width(b_sq)
            .filter(|&width| (MIN_TRANSPORT_SIGMA..=MAX_TRANSPORT_SIGMA).contains(&width))
            .ok_or_else(invalid)?;
        let z_l2_sq_bound = z_l2_sq_bound(sigma, n_z).ok_or_else(invalid)?;
        if z_l2_sq_bound >= modulus {
            return Err(AkitaError::InvalidSetup(format!(
                "response cap H_z={z_l2_sq_bound} must be below modulus {modulus}"
            )));
        }
        let z_linf_bound = z_linf_bound(sigma, n_z)
            .filter(|&bound| bound < 1 << 31)
            .ok_or_else(invalid)?;
        Ok(Self {
            modulus,
            n_z,
            sigma,
            z_l2_sq_bound,
            z_linf_bound,
        })
    }

    /// Size the response of a fixed public layout (spec A8):
    /// `B² = W w² + T t² + R × 8²`, where `R` counts the radix-16 blinding
    /// and pad digits that can be nonzero. The width never depends on
    /// observed digits.
    pub fn for_layout(modulus: u128, layout: &ResponseLayout) -> Result<Self, AkitaError> {
        let term = |count: usize, bound: u64| (count as u128).checked_mul(u128::from(bound).pow(2));
        let radix_bound = 1u64 << (BLINDING_LOG_BASIS - 1);
        let b_sq = term(layout.witness_digits, layout.witness_abs_bound)
            .zip(term(layout.outer_digits, layout.outer_digit_abs_bound))
            .and_then(|(w, t)| w.checked_add(t))
            .zip(term(layout.radix_digits, radix_bound))
            .and_then(|(wt, r)| wt.checked_add(r))
            .ok_or_else(|| AkitaError::InvalidSetup("response norm bound overflow".into()))?;
        Self::new(modulus, layout.n_z, b_sq)
    }

    /// Gaussian standard deviation `σ = ⌈4 B⌉`.
    #[must_use]
    pub const fn sigma(&self) -> u32 {
        self.sigma
    }

    /// Squared Euclidean cap `H_z < q`.
    #[must_use]
    pub const fn z_l2_sq_bound(&self) -> u128 {
        self.z_l2_sq_bound
    }

    /// Coordinate cap `β_∞`.
    #[must_use]
    pub const fn z_linf_bound(&self) -> u32 {
        self.z_linf_bound
    }

    /// Certify projection on the smallest supported domain covering `N`.
    pub fn projection(&self, honest_abort_bits: u32) -> Result<ProjectionPlan, AkitaError> {
        let nu_z = checked::ceil_log2(self.n_z)
            .ok_or_else(|| AkitaError::InvalidSetup("invalid response domain size".into()))?
            as u32;
        ProjectionPlan::select_for_modulus(
            self.modulus,
            nu_z.max(MIN_NU_Z),
            self.z_l2_sq_bound,
            u64::from(self.z_linf_bound),
            honest_abort_bits,
        )
    }
}

/// Public counts of a fixed response layout (spec A8).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResponseLayout {
    /// Witness digits before final block padding (`W`).
    pub witness_digits: usize,
    /// Magnitude bound `w` on witness digits.
    pub witness_abs_bound: u64,
    /// Outer gadget digits (`T`).
    pub outer_digits: usize,
    /// Magnitude bound `t` on outer gadget digits.
    pub outer_digit_abs_bound: u64,
    /// Radix-16 blinding and pad digits that can be nonzero.
    pub radix_digits: usize,
    /// Response length `N`, including zero padding and forced zeros.
    pub n_z: usize,
}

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
    /// Optional explicit residual ring dimension (`Some(128 | 256 | 512)`), or
    /// `None` to automatically select the best feasible dimension from `{256, 512}`.
    pub ring_dimension: Option<usize>,
    /// Padded length of the residual witness, including any public coordinates.
    pub residual_witness_len: usize,
    /// Coordinate magnitude bound `B_w` on residual witness entries (`|w_i| <= B_w`).
    pub residual_witness_abs_bound: u64,
    /// Number of residual witness blocks committed by `A_res`.
    pub residual_block_count: usize,
    /// Scalar cells per residual witness block (`columns * d_A` of `A_res`).
    pub residual_block_cells: usize,
    /// Minimum scalar inner rows required by the source level (floor on `rank_A * d`).
    pub min_inner_rows: usize,
    /// Number of outer commitment slices `S_B` (typically `1`).
    pub outer_slices: usize,
    /// Outer gadget digits per field element (`32` for balanced radix-16 over Q128).
    pub outer_digits: usize,
    /// Magnitude bound `B_outer` on outer gadget digits (`8` for balanced radix-16).
    pub outer_digit_abs_bound: u64,
    /// Regular pads, mask and padding, in balanced radix-16 cells.
    pub pad_cells: usize,
    /// Coordinates of the constant-operand segment, including the forced zeros.
    pub operand_pad_cells: usize,
    /// Honest-abort security bits for the structured projection cap (`1..=129`).
    pub projection_honest_abort_bits: u32,
}

/// Certified Euclidean response plan for the residual and pad commitments.
///
/// The fields are private so that only the planner can produce a plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AkitaZkL2Plan {
    ring_dimension: usize,
    inner_rank: usize,
    outer_rank: usize,
    rank_p: usize,
    residual_blinding_cols: usize,
    pad_blinding_cols: usize,
    n_z: usize,
    sigma: u32,
    z_l2_sq_bound: u128,
    z_linf_bound: u32,
    collision_l2_sq: u128,
    sis_l2_key: SisL2TableKey,
    projection: ProjectionPlan,
}

impl AkitaZkL2Plan {
    /// Recompute the hiding columns and response bounds until the required
    /// ranks stabilize, then certify the projection for that response.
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
            return solve_for_dimension(input, d, None);
        }

        let mut best: Option<Self> = None;
        let mut errors = Vec::new();
        for d in [256usize, 512usize] {
            match solve_for_dimension(input, d, None) {
                Ok(cand) => {
                    if best
                        .as_ref()
                        .is_none_or(|cur| cand.selection_key() < cur.selection_key())
                    {
                        best = Some(cand);
                    }
                }
                Err(err) => errors.push(format!("d={d}: {err}")),
            }
        }
        best.ok_or_else(|| {
            AkitaError::InvalidSetup(format!(
                "no feasible residual ring dimension in {{256, 512}} ({})",
                errors.join("; ")
            ))
        })
    }

    /// Price a fixed residual commitment. The padded witness length must equal
    /// the block count times the cells per block. Count zero padding in the response
    /// length and SIS widths, but only live witness and pad digits in B².
    /// `pad_digits` includes the mask and operand constants, excluding blinding.
    /// The committed ranks must cover the resulting collision bound. When they
    /// do not, the error names the range that `config`'s residual rank floor
    /// covers if the response lies outside it
    /// ([`AkitaZkConfig::check_residual_response`]).
    pub fn select_for_residual(
        config: AkitaZkConfig,
        input: &AkitaZkL2Input,
        witness_len: usize,
        pad_digits: usize,
        outer_rank: usize,
    ) -> Result<Self, AkitaError> {
        validate_input(input)?;
        let invalid = || AkitaError::InvalidSetup("invalid committed residual geometry".into());
        let d = input.ring_dimension.ok_or_else(invalid)?;
        let capacity = checked::product([input.residual_block_count, input.residual_block_cells])
            .ok_or_else(invalid)?;
        let max_digits = input
            .pad_cells
            .checked_add(input.operand_pad_cells / 64)
            .ok_or_else(invalid)?;
        if input.residual_witness_len != capacity
            || !(1..=capacity).contains(&witness_len)
            || pad_digits > max_digits
            || outer_rank < MIN_RESIDUAL_SIGMA_BINDING_RANK
            || !input.min_inner_rows.is_multiple_of(d)
        {
            return Err(invalid());
        }
        let layout = CommittedLayout {
            witness_len,
            pad_digits,
            outer_rank,
        };
        let plan = solve_for_dimension(input, d, Some(layout))?;
        if plan.inner_rank != input.min_inner_rows / d || plan.outer_rank != outer_rank {
            config.check_residual_response(input.modulus, d, plan.n_z, plan.z_linf_bound)?;
            return Err(AkitaError::InvalidSetup(
                "committed residual ranks do not cover the transport collision bound".into(),
            ));
        }
        Ok(plan)
    }

    /// Selected residual ring dimension `d ∈ {128, 256, 512}`.
    #[must_use]
    pub const fn ring_dimension(&self) -> usize {
        self.ring_dimension
    }

    /// Certified Euclidean Module-SIS output rank of `A_res` (at least 2).
    #[must_use]
    pub const fn inner_rank(&self) -> usize {
        self.inner_rank
    }

    /// Certified Euclidean Module-SIS output rank of `B_res` (at least 2).
    #[must_use]
    pub const fn outer_rank(&self) -> usize {
        self.outer_rank
    }

    /// Certified Euclidean Module-SIS output rank of `A_p` (at least 2).
    #[must_use]
    pub const fn rank_p(&self) -> usize {
        self.rank_p
    }

    /// Hiding columns per outer slice of `B_res`.
    #[must_use]
    pub const fn residual_blinding_cols(&self) -> usize {
        self.residual_blinding_cols
    }

    /// Columns hiding the pad image and one 64-coefficient row per claim coordinate.
    #[must_use]
    pub const fn pad_blinding_cols(&self) -> usize {
        self.pad_blinding_cols
    }

    /// Full response length, including public coordinates and zero padding.
    #[must_use]
    pub const fn n_z(&self) -> usize {
        self.n_z
    }

    /// Gaussian standard deviation `σ = ⌈4 B⌉`.
    #[must_use]
    pub const fn sigma(&self) -> u32 {
        self.sigma
    }

    /// Squared Euclidean cap `H_z < q`.
    #[must_use]
    pub const fn z_l2_sq_bound(&self) -> u128 {
        self.z_l2_sq_bound
    }

    /// Coordinate cap `β_∞`.
    #[must_use]
    pub const fn z_linf_bound(&self) -> u32 {
        self.z_linf_bound
    }

    /// Squared collision bound `WEAK_OPENING_FACTOR² × H_z` for the full response.
    #[must_use]
    pub const fn collision_l2_sq(&self) -> u128 {
        self.collision_l2_sq
    }

    /// Euclidean SIS table key that certifies the three ranks.
    #[must_use]
    pub const fn sis_l2_key(&self) -> SisL2TableKey {
        self.sis_l2_key
    }

    /// Certified structured projection for the response.
    #[must_use]
    pub const fn projection(&self) -> ProjectionPlan {
        self.projection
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

fn validate_input(input: &AkitaZkL2Input) -> Result<(), AkitaError> {
    if !supported_claim_field(input.modulus, input.claim_extension_degree) {
        return Err(AkitaError::InvalidSetup(format!(
            "unsupported Akita ZK L2 claim degree {} for {}",
            input.claim_extension_degree,
            input.modulus.name()
        )));
    }
    if let Some(d) = input.ring_dimension {
        if !matches!(d, 128 | 256 | 512) {
            return Err(AkitaError::InvalidSetup(format!(
                "Akita ZK L2 ring_dimension {d} must be 128, 256, or 512"
            )));
        }
    }
    if input.residual_witness_len == 0
        || input.residual_block_count == 0
        || input.residual_block_cells == 0
        || input.outer_slices == 0
        || input.outer_digits == 0
    {
        return Err(AkitaError::InvalidSetup(
            "Akita ZK L2 plan requires positive witness, block, slice, and digit counts".into(),
        ));
    }
    let max = u64::from(MAX_WITNESS_COEFF);
    if !(1..=max).contains(&input.residual_witness_abs_bound)
        || !(1..=max).contains(&input.outer_digit_abs_bound)
    {
        return Err(AkitaError::InvalidSetup(format!(
            "transport witness and outer digit bounds must be in 1..={max}"
        )));
    }
    if !input.operand_pad_cells.is_multiple_of(64) {
        return Err(AkitaError::InvalidSetup(
            "constant operands must occupy whole 64-coefficient polynomials".into(),
        ));
    }
    Ok(())
}

struct CommittedLayout {
    witness_len: usize,
    pad_digits: usize,
    outer_rank: usize,
}

fn solve_for_dimension(
    input: &AkitaZkL2Input,
    d: usize,
    layout: Option<CommittedLayout>,
) -> Result<AkitaZkL2Plan, AkitaError> {
    let alphabet = DigitAlphabet {
        log_basis: BLINDING_LOG_BASIS,
    };
    let min_inner_rank = input
        .min_inner_rows
        .div_ceil(d)
        .max(MIN_RESIDUAL_SIGMA_BINDING_RANK);
    let mut inner_rank = min_inner_rank;
    let min_outer_rank = layout
        .as_ref()
        .map_or(MIN_RESIDUAL_SIGMA_BINDING_RANK, |l| l.outer_rank);
    let mut outer_rank = min_outer_rank;
    let mut rank_p = MIN_RESIDUAL_SIGMA_BINDING_RANK;

    let overflow = || AkitaError::InvalidSetup("Akita ZK L2 plan arithmetic overflow".into());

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

        let a_blinding_cells = checked::product([input.outer_slices, residual_blinding_cols, d])
            .ok_or_else(overflow)?;
        let p_blinding_cells = pad_blinding_cols.checked_mul(d).ok_or_else(overflow)?;
        let rows_a = inner_rank.checked_mul(d).ok_or_else(overflow)?;
        let t_cells = checked::product([input.residual_block_count, rows_a, input.outer_digits])
            .ok_or_else(overflow)?;
        let radix_cells = checked::sum([a_blinding_cells, input.pad_cells, p_blinding_cells])
            .ok_or_else(overflow)?;
        let n_z = checked::sum([
            input.residual_witness_len,
            t_cells,
            radix_cells,
            input.operand_pad_cells,
        ])
        .ok_or_else(overflow)?;

        // Only the constant coefficient of each operand polynomial can be
        // nonzero. All 64 coefficients still receive a Gaussian start.
        let (witness_len, live_radix_cells) = match &layout {
            Some(l) => (
                l.witness_len,
                checked::sum([a_blinding_cells, l.pad_digits, p_blinding_cells]),
            ),
            None => (
                input.residual_witness_len,
                radix_cells.checked_add(input.operand_pad_cells / 64),
            ),
        };
        let bounds = ResponseBounds::for_layout(
            input.modulus.modulus(),
            &ResponseLayout {
                witness_digits: witness_len,
                witness_abs_bound: input.residual_witness_abs_bound,
                outer_digits: t_cells,
                outer_digit_abs_bound: input.outer_digit_abs_bound,
                radix_digits: live_radix_cells.ok_or_else(overflow)?,
                n_z,
            },
        )?;
        let collision_l2_sq = u128::from(WEAK_OPENING_FACTOR)
            .pow(2)
            .checked_mul(bounds.z_l2_sq_bound)
            .ok_or_else(overflow)?;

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

        // Each outer slice of B_res commits its own blocks' digits and its
        // own hiding columns.
        let width_a = input.residual_block_cells.div_ceil(d) as u64;
        let per_slice = input.residual_block_count.div_ceil(input.outer_slices);
        let b_cells = checked::product([per_slice, rows_a, input.outer_digits])
            .and_then(|v| v.checked_add(residual_blinding_cols.checked_mul(d)?))
            .ok_or_else(overflow)?;
        let p_cells = checked::sum([input.pad_cells, input.operand_pad_cells, p_blinding_cells])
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
            .max(min_outer_rank);
        let new_rank_p = min_secure_l2_rank(sis_l2_key, width_p)
            .ok_or_else(|| {
                AkitaError::InvalidSetup(format!(
                    "no 169-bit L2 SIS rank for A_p width {width_p} at d={d}"
                ))
            })?
            .max(MIN_RESIDUAL_SIGMA_BINDING_RANK);

        if (new_inner_rank, new_outer_rank, new_rank_p) == (inner_rank, outer_rank, rank_p) {
            return Ok(AkitaZkL2Plan {
                ring_dimension: d,
                inner_rank,
                outer_rank,
                rank_p,
                residual_blinding_cols,
                pad_blinding_cols,
                n_z,
                sigma: bounds.sigma,
                z_l2_sq_bound: bounds.z_l2_sq_bound,
                z_linf_bound: bounds.z_linf_bound,
                collision_l2_sq,
                sis_l2_key,
                projection: bounds.projection(input.projection_honest_abort_bits)?,
            });
        }
        inner_rank = new_inner_rank;
        outer_rank = new_outer_rank;
        rank_p = new_rank_p;
    }

    Err(AkitaError::InvalidSetup(format!(
        "Akita ZK L2 fixed-point did not converge within {MAX_FIXED_POINT_ITERS} iterations at d={d}"
    )))
}

#[cfg(test)]
mod tests;
