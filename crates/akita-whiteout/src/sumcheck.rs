//! Product sumcheck and single fused `nu`-round degree-3 sumcheck for Whiteout Option A.
//!
//! ## Bit-Order Convention (Akita Little-Endian)
//!
//! Consistent with [`akita_projection::eval_transpose_at_point`] and
//! [`akita_algebra::EqPolynomial`], all multilinear evaluation points
//! `r = [r_0, r_1, ..., r_{nu - 1}]` use **little-endian** bit order:
//! `r[0]` binds bit `0` (LSB) and `r[nu - 1]` binds bit `nu - 1` (MSB).
//!
//! ## Compile-Time Verifier Transcript Discipline
//!
//! Both [`verify_product_sumcheck`] and [`verify_fused_sumcheck`] require
//! `T: FieldTranscript<F> + CheckedTranscript`, rejecting
//! [`jolt_transcript::ShapeTranscript`] at compile time.

use akita_error::AkitaError;
use akita_projection::{eval_transpose_at_point, ProjectionPlan};
#[cfg(feature = "prover")]
use akita_projection::{Projection, TransposeEvaluator};
use jolt_field::{CanonicalEncoding, Field};
#[cfg(feature = "prover")]
use jolt_transcript::ProverTranscript;
use jolt_transcript::{CheckedTranscript, FieldTranscript};
#[cfg(all(feature = "prover", feature = "parallel"))]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use spongefish::Encoding;

/// Default local 128-bit work policy PoW bits per degree-2 product sumcheck round.
pub const PRODUCT_SUMCHECK_POW_BITS: u32 = 2;

/// Default local 128-bit work policy PoW bits per degree-3 fused sumcheck round.
pub const FUSED_SUMCHECK_POW_BITS: u32 = 2;

/// Maximum admitted product sumcheck variable count (`n_prod <= 1024`).
pub const MAX_PRODUCT_SUMCHECK_VARS: usize = 10;

/// Maximum admitted fused sumcheck variable count (`nu <= 27`).
pub const MAX_FUSED_SUMCHECK_VARS: usize = 27;

/// Cache-sized pair slab (`16,384` pairs = `32,768` entries) for Round-0 streaming
/// evaluation of `(Pi^T lambda)` with zero `O(2^nu_z)` allocation.
#[cfg(feature = "prover")]
const SLAB_PAIRS: usize = 1 << 14;

/// Parallelism cutoff for folded rounds `1..nu`.
#[cfg(all(feature = "prover", feature = "parallel"))]
const PARALLEL_PAIR_THRESHOLD: usize = 4096;

/// Evaluate the little-endian equality polynomial `eq_LE(a, b) = prod_k ((1 - a_k)(1 - b_k) + a_k b_k)`.
#[must_use]
pub fn eq_eval_le<F: Field>(a: &[F], b: &[F]) -> F {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = F::one();
    for (&ai, &bi) in a.iter().zip(b.iter()) {
        let term = (F::one() - ai) * (F::one() - bi) + ai * bi;
        acc *= term;
    }
    acc
}

/// Build the little-endian equality table `table[idx] = eq_LE(point, idx)` of length `1 << point.len()`.
#[must_use]
pub fn eq_table_le<F: Field>(point: &[F]) -> Vec<F> {
    let n = 1usize << point.len();
    let mut table = vec![F::zero(); n];
    table[0] = F::one();
    for (k, &rk) in point.iter().enumerate() {
        let half = 1usize << k;
        for i in 0..half {
            let v = table[i];
            let hi = v * rk;
            table[i] = v - hi;
            table[i + half] = hi;
        }
    }
    table
}

/// Evaluate the multilinear extension of the canonical zero-padding indicator
/// `1_{j in [active_len, 2^num_vars)} * eq_LE(tau, j)` at `r` in `O(num_vars)` field operations:
///
/// ```text
/// sum_{j = active_len}^{2^num_vars - 1} eq_LE(tau, j) * eq_LE(r, j)
/// ```
///
/// Uses exact dyadic decomposition of `[active_len, 2^num_vars)` from MSB to LSB.
#[must_use]
pub fn eval_suffix_eq_mle<F: Field>(
    num_vars: usize,
    active_len: usize,
    tau: &[F],
    r: &[F],
) -> F {
    debug_assert_eq!(tau.len(), num_vars);
    debug_assert_eq!(r.len(), num_vars);
    let domain = 1usize << num_vars;
    if active_len >= domain {
        return F::zero();
    }
    // Precompute suffix_prod[b] = prod_{i=0}^{b-1} ((1 - tau[i])(1 - r[i]) + tau[i] r[i]).
    let mut suffix_prod = Vec::with_capacity(num_vars + 1);
    suffix_prod.push(F::one());
    for i in 0..num_vars {
        let factor = (F::one() - tau[i]) * (F::one() - r[i]) + tau[i] * r[i];
        suffix_prod.push(*suffix_prod.last().unwrap() * factor);
    }
    if active_len == 0 {
        return suffix_prod[num_vars];
    }

    let mut total = F::zero();
    let mut prefix = F::one();
    for b in (0..num_vars).rev() {
        let bit_is_one = ((active_len >> b) & 1) == 1;
        let eq0 = (F::one() - tau[b]) * (F::one() - r[b]);
        let eq1 = tau[b] * r[b];
        if bit_is_one {
            // Matching active_len's prefix requires bit b = 1; bit b = 0 is < active_len.
            prefix *= eq1;
        } else {
            // Setting bit b = 1 makes all 2^b lower indices strictly >= active_len.
            total += prefix * eq1 * suffix_prod[b];
            prefix *= eq0;
        }
    }
    // Finally include the exact boundary index j == active_len.
    total + prefix
}

/// Split-equality table representing `eq_LE(point, idx) = lo[idx & mask] * hi[idx >> lo_bits]`
/// using `O(2^{n/2})` memory (never `O(2^n)`).
#[cfg(feature = "prover")]
struct SplitEqLe<F: Field> {
    lo_bits: usize,
    lo_mask: usize,
    lo: Vec<F>,
    hi: Vec<F>,
}

#[cfg(feature = "prover")]
impl<F: Field> SplitEqLe<F> {
    fn new(point: &[F]) -> Self {
        let lo_bits = point.len() / 2;
        let lo = eq_table_le(&point[..lo_bits]);
        let hi = eq_table_le(&point[lo_bits..]);
        Self {
            lo_bits,
            lo_mask: (1usize << lo_bits) - 1,
            lo,
            hi,
        }
    }

    #[inline(always)]
    fn eval(&self, idx: usize) -> F {
        self.lo[idx & self.lo_mask] * self.hi[idx >> self.lo_bits]
    }
}

/// Evaluate a degree-2 compressed round polynomial `[c0, c2]` (omitting `c1`) at `r`
/// given `g(0) + g(1) = claim`.
#[inline]
fn eval_deg2_compressed<F: Field>(claim: F, coeffs: [F; 2], r: F) -> F {
    let [c0, c2] = coeffs;
    let c1 = claim - c0 - c0 - c2;
    c0 + r * (c1 + r * c2)
}

/// Interpolate degree-3 monomial coefficients `[c0, c2, c3]` (omitting `c1`) from
/// evaluations `(y0, y1, y2, y3) = (g(0), g(1), g(2), g(3))`.
#[cfg(feature = "prover")]
#[inline]
fn interpolate_deg3_omitting_linear<F: Field>(y0: F, y1: F, y2: F, y3: F) -> [F; 3] {
    let d2 = y2 - y1 - y1 + y0;
    let three_y2 = y2 + y2 + y2;
    let three_y1 = y1 + y1 + y1;
    let d3 = y3 - three_y2 + three_y1 - y0;
    let inv2 = F::from_u64(2).inverse().expect("odd prime has inverse of 2");
    let inv6 = F::from_u64(6).inverse().expect("odd prime has inverse of 6");
    let c3 = d3 * inv6;
    let c2 = (d2 - d3) * inv2;
    [y0, c2, c3]
}

/// Evaluate a degree-3 compressed round polynomial `[c0, c2, c3]` (omitting `c1`) at `r`
/// given `g(0) + g(1) = claim`.
#[inline]
fn eval_deg3_compressed<F: Field>(claim: F, coeffs: [F; 3], r: F) -> F {
    let [c0, c2, c3] = coeffs;
    let c1 = claim - c0 - c0 - c2 - c3;
    c0 + r * (c1 + r * (c2 + r * c3))
}

// ============================================================================
// Part A: Small Degree-2 Product Sumcheck
// ============================================================================

/// Serialized proof of the degree-2 product sumcheck
/// `sum_{j=0}^{2^a - 1} mu_j (X_j * Y_j - Z_j) = C_prod`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProductSumcheckProof<F> {
    /// Compressed degree-2 round polynomials `[c0, c2]` (omitting `c1`), length `a`.
    pub round_polys: Vec<[F; 2]>,
    /// Per-round public PoW nonces (`None` when `pow_bits == 0`), length `a`.
    pub round_nonces: Vec<Option<u64>>,
    /// Terminal evaluation `u_eval = sum_j eq_LE(r_prod, j) * mu_j * X_j`.
    pub u_eval: F,
    /// Terminal evaluation `w_eval = sum_j eq_LE(r_prod, j) * Y_j`.
    pub w_eval: F,
    /// Terminal evaluation `v_eval = sum_j eq_LE(r_prod, j) * mu_j * Z_j`.
    pub v_eval: F,
}

/// Verified terminal claims returned by [`verify_product_sumcheck`] (and [`prove_product_sumcheck`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProductSumcheckVerification<F> {
    /// Terminal challenge point `r_prod` in Akita little-endian bit order (length `a`).
    pub r_prod: Vec<F>,
    /// Claimed affine evaluation `sum_j eq_LE(r_prod, j) * mu_j * X_j`.
    pub u_eval: F,
    /// Claimed affine evaluation `sum_j eq_LE(r_prod, j) * Y_j`.
    pub w_eval: F,
    /// Claimed affine evaluation `sum_j eq_LE(r_prod, j) * mu_j * Z_j`.
    pub v_eval: F,
}

/// Prove `sum_{j=0}^{2^num_vars - 1} mu_j * (X_j * Y_j - Z_j) = claim` via an
/// `a`-round degree-2 sumcheck with per-round PoW grinding (`pow_bits`).
///
/// Inputs `mu`, `x`, `y`, `z` must have equal length `<= 2^num_vars` (zero-padded
/// to `2^num_vars`). Returns the proof and its terminal affine claims `(r_prod, u_eval, w_eval, v_eval)`.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidSetup`] on shape violation, [`AkitaError::InvalidInput`]
/// if the witness contradicts `claim`, or [`AkitaError::InvalidProof`] on transcript failure.
#[cfg(feature = "prover")]
#[allow(clippy::too_many_arguments)]
pub fn prove_product_sumcheck<F, T>(
    num_vars: usize,
    mu: &[F],
    x: &[F],
    y: &[F],
    z: &[F],
    claim: F,
    pow_bits: u32,
    transcript: &mut T,
) -> Result<(ProductSumcheckProof<F>, ProductSumcheckVerification<F>), AkitaError>
where
    F: Field + CanonicalEncoding + Encoding,
    T: FieldTranscript<F> + ProverTranscript,
{
    if num_vars > MAX_PRODUCT_SUMCHECK_VARS {
        return Err(AkitaError::InvalidSetup(format!(
            "product sumcheck num_vars {num_vars} exceeds max {MAX_PRODUCT_SUMCHECK_VARS}"
        )));
    }
    let domain = 1usize << num_vars;
    if mu.len() != x.len() || x.len() != y.len() || y.len() != z.len() || x.len() > domain {
        return Err(AkitaError::InvalidSize {
            expected: domain,
            actual: x.len(),
        });
    }

    // Fold mu into U_j = mu_j * X_j and V_j = mu_j * Z_j so U*W - V has degree 2.
    let mut u = vec![F::zero(); domain];
    let mut w = vec![F::zero(); domain];
    let mut v = vec![F::zero(); domain];
    for i in 0..x.len() {
        u[i] = mu[i] * x[i];
        w[i] = y[i];
        v[i] = mu[i] * z[i];
    }

    let check_sum = (0..domain).fold(F::zero(), |acc, i| acc + u[i] * w[i] - v[i]);
    if check_sum != claim {
        return Err(AkitaError::InvalidInput(
            "product sumcheck witness does not match input claim".into(),
        ));
    }

    transcript.append_values(&[claim]);

    let mut cur_claim = claim;
    let mut round_polys = Vec::with_capacity(num_vars);
    let mut round_nonces = Vec::with_capacity(num_vars);
    let mut r_prod = Vec::with_capacity(num_vars);

    for _round in 0..num_vars {
        let half = u.len() / 2;
        let mut c0 = F::zero();
        let mut g1 = F::zero();
        let mut c2 = F::zero();
        for i in 0..half {
            let u0 = u[2 * i];
            let u1 = u[2 * i + 1];
            let w0 = w[2 * i];
            let w1 = w[2 * i + 1];
            let v0 = v[2 * i];
            let v1 = v[2 * i + 1];
            c0 += u0 * w0 - v0;
            g1 += u1 * w1 - v1;
            c2 += (u1 - u0) * (w1 - w0);
        }
        if c0 + g1 != cur_claim {
            return Err(AkitaError::InvalidInput(
                "product sumcheck round polynomial disagrees with running claim".into(),
            ));
        }

        let coeffs = [c0, c2];
        transcript.append_values(&coeffs);
        let nonce = transcript
            .public_grind(pow_bits)
            .map_err(|_| AkitaError::InvalidProof)?;
        let r_k = transcript.challenge().map_err(|_| AkitaError::InvalidProof)?;

        cur_claim = eval_deg2_compressed(cur_claim, coeffs, r_k);
        round_polys.push(coeffs);
        round_nonces.push(nonce);
        r_prod.push(r_k);

        for i in 0..half {
            u[i] = u[2 * i] + r_k * (u[2 * i + 1] - u[2 * i]);
            w[i] = w[2 * i] + r_k * (w[2 * i + 1] - w[2 * i]);
            v[i] = v[2 * i] + r_k * (v[2 * i + 1] - v[2 * i]);
        }
        u.truncate(half);
        w.truncate(half);
        v.truncate(half);
    }

    let u_eval = u[0];
    let w_eval = w[0];
    let v_eval = v[0];
    debug_assert_eq!(u_eval * w_eval - v_eval, cur_claim);
    transcript.append_values(&[u_eval, w_eval, v_eval]);

    let proof = ProductSumcheckProof {
        round_polys,
        round_nonces,
        u_eval,
        w_eval,
        v_eval,
    };
    let verification = ProductSumcheckVerification {
        r_prod,
        u_eval,
        w_eval,
        v_eval,
    };
    Ok((proof, verification))
}

/// Verify the degree-2 product sumcheck proof over a [`CheckedTranscript`].
///
/// Rejects [`jolt_transcript::ShapeTranscript`] at compile time:
///
/// ```compile_fail,E0277
/// use akita_whiteout::sumcheck::{verify_product_sumcheck, ProductSumcheckProof};
/// use jolt_field::{Prime128Offset6A23801F as F, Zero};
/// use jolt_transcript::{Keccak, ShapeTranscript};
///
/// fn reject_shape(proof: &ProductSumcheckProof<F>, tr: &mut ShapeTranscript<Keccak>) {
///     let _ = verify_product_sumcheck(2, F::zero(), 2, proof, tr);
/// }
/// ```
///
/// # Errors
///
/// Returns [`AkitaError::InvalidProof`] on round-count mismatch, PoW verification
/// failure, transcript error, or terminal identity failure.
pub fn verify_product_sumcheck<F, T>(
    num_vars: usize,
    claim: F,
    pow_bits: u32,
    proof: &ProductSumcheckProof<F>,
    transcript: &mut T,
) -> Result<ProductSumcheckVerification<F>, AkitaError>
where
    F: Field + CanonicalEncoding + Encoding,
    T: FieldTranscript<F> + CheckedTranscript,
{
    if num_vars > MAX_PRODUCT_SUMCHECK_VARS {
        return Err(AkitaError::InvalidSetup(format!(
            "product sumcheck num_vars {num_vars} exceeds max {MAX_PRODUCT_SUMCHECK_VARS}"
        )));
    }
    if proof.round_polys.len() != num_vars || proof.round_nonces.len() != num_vars {
        return Err(AkitaError::InvalidProof);
    }

    transcript.append_values(&[claim]);

    let mut cur_claim = claim;
    let mut r_prod = Vec::with_capacity(num_vars);
    for round in 0..num_vars {
        let coeffs = proof.round_polys[round];
        transcript.append_values(&coeffs);
        transcript
            .check_public_grind(pow_bits, proof.round_nonces[round])
            .map_err(|_| AkitaError::InvalidProof)?;
        let r_k = transcript.challenge().map_err(|_| AkitaError::InvalidProof)?;
        cur_claim = eval_deg2_compressed(cur_claim, coeffs, r_k);
        r_prod.push(r_k);
    }

    transcript.append_values(&[proof.u_eval, proof.w_eval, proof.v_eval]);
    if proof.u_eval * proof.w_eval - proof.v_eval != cur_claim {
        return Err(AkitaError::InvalidProof);
    }

    Ok(ProductSumcheckVerification {
        r_prod,
        u_eval: proof.u_eval,
        w_eval: proof.w_eval,
        v_eval: proof.v_eval,
    })
}

// ============================================================================
// Part B: Single Fused nu-Round Degree-3 Sumcheck
// ============================================================================

/// Public statement for the single fused `nu`-round degree-3 sumcheck
/// (`nu = max(nu_z, nu_aux)`):
///
/// ```text
/// B_z + <lambda, y_Pi> + gamma_lin * b_eta
///   = sum_{x in {0,1}^nu} [
///       Z~(x) * (Z~(x) + (Pi^T lambda)~(x))
///       + gamma_lin * (A_z~(x) * Z~(x) + A_aux~(x) * Aux~(x))
///       + zeta * eq_aux(tau_aux, x) * Aux~(x) * (Aux~(x) + 1)
///     ]
/// ```
///
/// where `A_z` includes `(1 - tau_grp) * 1_{j >= N_z} * eq_LE(tau_pad[..nu_z], j)`
/// and `A_aux` includes `tau_grp * 1_{j >= N_aux} * eq_LE(tau_pad[..nu_aux], j)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FusedSumcheckInstance<F> {
    /// Certified structured ternary projection plan (`nu_z = projection_plan.nu_z()`).
    pub projection_plan: ProjectionPlan,
    /// Public 32-byte seed defining `Pi`.
    pub seed_pi: [u8; 32],
    /// Active length `N_z <= 2^nu_z` of Group 0 (`[z]`); indices `[N_z, 2^nu_z)` are zero-checked.
    pub active_z_len: usize,
    /// Log2 padded domain length `nu_aux >= 1` of Group 1 (`[aux]`).
    pub nu_aux: usize,
    /// Active length `N_aux <= 2^nu_aux` of Group 1 (`[aux]`); indices `[N_aux, 2^nu_aux)` are zero-checked.
    pub active_aux_len: usize,
    /// Claimed exact squared Euclidean norm `B_z = ||z||_2^2 < q`.
    pub b_z: u128,
    /// Claimed clear structured projection output `y_Pi = Pi z` (length `projection_plan.num_outputs()`).
    pub y_pi: Vec<i64>,
    /// Batched affine linear target `b_eta`.
    pub b_eta: F,
    /// Projection batching weights `lambda` (length `projection_plan.num_outputs()`).
    pub lambda: Vec<F>,
    /// Group-separator challenge `tau_grp` distinguishing Group 0 vs Group 1 zero-padding.
    pub tau_grp: F,
    /// Padding equality point `tau_pad` (length `nu = max(nu_z, nu_aux)`, little-endian).
    pub tau_pad: Vec<F>,
    /// Binary auxiliary check point `tau_aux` (length `nu_aux`, little-endian).
    pub tau_aux: Vec<F>,
    /// Mixing scalar `gamma_lin` for affine + padding constraints.
    pub gamma_lin: F,
    /// Mixing scalar `zeta` for binary `Aux * (Aux + 1) = 0` constraints.
    pub zeta: F,
    /// Local PoW bits per degree-3 round (default [`FUSED_SUMCHECK_POW_BITS`] = 2).
    pub pow_bits_per_round: u32,
}

impl<F: Field + CanonicalEncoding> FusedSumcheckInstance<F> {
    /// Domain exponent `nu_z` of Group 0 (`[z]`).
    #[inline]
    #[must_use]
    pub const fn nu_z(&self) -> usize {
        self.projection_plan.nu_z() as usize
    }

    /// Fused sumcheck round count `nu = max(nu_z, nu_aux)`.
    #[inline]
    #[must_use]
    pub fn nu(&self) -> usize {
        self.nu_z().max(self.nu_aux)
    }

    /// Validate all public shape invariants before allocating any tables.
    pub fn validate(&self) -> Result<(), AkitaError> {
        let nu_z = self.nu_z();
        let nu_aux = self.nu_aux;
        let nu = self.nu();
        if nu_aux == 0 || nu > MAX_FUSED_SUMCHECK_VARS {
            return Err(AkitaError::InvalidSetup(format!(
                "invalid fused sumcheck dimensions: nu_z={nu_z}, nu_aux={nu_aux}"
            )));
        }
        let dom_z = 1usize << nu_z;
        let dom_aux = 1usize << nu_aux;
        if self.active_z_len > dom_z || self.active_aux_len > dom_aux {
            return Err(AkitaError::InvalidSetup(
                "active witness length exceeds power-of-two domain".into(),
            ));
        }
        let m_pi = self.projection_plan.num_outputs();
        if self.y_pi.len() != m_pi || self.lambda.len() != m_pi {
            return Err(AkitaError::InvalidSize {
                expected: m_pi,
                actual: self.y_pi.len().min(self.lambda.len()),
            });
        }
        if self.tau_pad.len() != nu {
            return Err(AkitaError::InvalidPointDimension {
                expected: nu,
                actual: self.tau_pad.len(),
            });
        }
        if self.tau_aux.len() != nu_aux {
            return Err(AkitaError::InvalidPointDimension {
                expected: nu_aux,
                actual: self.tau_aux.len(),
            });
        }
        let modulus = (-F::one())
            .to_u128_checked()
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| AkitaError::InvalidSetup("field modulus exceeds u128".into()))?;
        if self.b_z >= modulus {
            return Err(AkitaError::InvalidProof);
        }
        Ok(())
    }

    /// Initial fused sumcheck claim `B_z + <lambda, y_Pi> + gamma_lin * b_eta`.
    #[must_use]
    pub fn input_claim(&self) -> F {
        let proj_dot = self
            .lambda
            .iter()
            .zip(self.y_pi.iter())
            .fold(F::zero(), |acc, (&l, &y)| acc + l * F::from_i64(y));
        F::from_u128_reduced(self.b_z) + proj_dot + self.gamma_lin * self.b_eta
    }
}

/// Serialized proof of the single fused `nu`-round degree-3 sumcheck.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FusedSumcheckProof<F> {
    /// Compressed degree-3 round polynomials `[c0, c2, c3]` (omitting `c1`), length `nu`.
    pub round_polys: Vec<[F; 3]>,
    /// Per-round public PoW nonces (`None` when `pow_bits_per_round == 0`), length `nu`.
    pub round_nonces: Vec<Option<u64>>,
    /// Terminal opening claim `v_z = Z(r_z)` for Group 0.
    pub v_z: F,
    /// Terminal opening claim `v_aux = Aux(r_aux)` for Group 1.
    pub v_aux: F,
}

/// Verified terminal opening claims emitted by [`verify_fused_sumcheck`] (and [`prove_fused_sumcheck`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FusedSumcheckVerification<F> {
    /// Full `nu`-coordinate sumcheck challenge point `r` (little-endian).
    pub r_full: Vec<F>,
    /// Group 0 (`[z]`) opening point `r_z = r[..nu_z]` (little-endian).
    pub r_z: Vec<F>,
    /// Group 0 (`[z]`) claimed evaluation `v_z = Z(r_z)`.
    pub v_z: F,
    /// Group 1 (`[aux]`) opening point `r_aux = r[..nu_aux]` (little-endian).
    pub r_aux: Vec<F>,
    /// Group 1 (`[aux]`) claimed evaluation `v_aux = Aux(r_aux)`.
    pub v_aux: F,
}

/// Helper: evaluate `s_aux` contribution at `t = 0, 1, 2, 3` for a folded `(aux0, aux1, laux0, laux1)`
/// pair with base equality weight `e_base` (pulling `(1 - tau_k), tau_k, (2*tau_k - 1), (3*tau_k - 2)`
/// outside the loop!).
#[cfg(feature = "prover")]
#[inline(always)]
fn eval_aux_pair_t0123<F: Field>(
    aux0: F,
    aux1: F,
    laux0: F,
    laux1: F,
    e_base: F,
) -> ([F; 4], [F; 4]) {
    let d_aux = aux1 - aux0;
    let d_laux = laux1 - laux0;
    let aux2 = aux1 + d_aux;
    let aux3 = aux2 + d_aux;
    let laux2 = laux1 + d_laux;
    let laux3 = laux2 + d_laux;

    let lin = [laux0 * aux0, laux1 * aux1, laux2 * aux2, laux3 * aux3];
    let bin = [
        e_base * aux0 * (aux0 + F::one()),
        e_base * aux1 * (aux1 + F::one()),
        e_base * aux2 * (aux2 + F::one()),
        e_base * aux3 * (aux3 + F::one()),
    ];
    (lin, bin)
}

/// Combine linear `[t0..t3]` and `tau_k`-unweighted binary `[t0..t3]` sums into total `[t0..t3]`.
#[cfg(feature = "prover")]
#[inline]
fn combine_aux_sums_with_tau<F: Field>(lin: [F; 4], bin_unweighted: [F; 4], tau_k: F) -> [F; 4] {
    let one = F::one();
    let e0 = one - tau_k;
    let e1 = tau_k;
    let d_e = e1 - e0;
    let e2 = e1 + d_e;
    let e3 = e2 + d_e;
    [
        lin[0] + e0 * bin_unweighted[0],
        lin[1] + e1 * bin_unweighted[1],
        lin[2] + e2 * bin_unweighted[2],
        lin[3] + e3 * bin_unweighted[3],
    ]
}

/// Prove the single fused `nu`-round degree-3 sumcheck using multi-threaded
/// streaming [`TransposeEvaluator::eval_slab`] in Round 0 (zero `O(2^nu_z)`
/// allocation for `Pi^T lambda`).
///
/// Slice lengths `z.len()`, `a_z_lin.len()` may be any value `<= 2^nu_z` (entries
/// past the slice end are implicitly `0`); similarly `aux.len()`, `a_aux_lin.len()`
/// may be `<= 2^nu_aux`. Passing slices longer than `active_z_len` / `active_aux_len`
/// lets negative tests populate padding slots directly.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidSetup`] on shape violation, [`AkitaError::InvalidInput`]
/// if the witness violates the initial or intermediate claim, or
/// [`AkitaError::InvalidProof`] on transcript failure.
#[cfg(feature = "prover")]
pub fn prove_fused_sumcheck<F, T>(
    instance: &FusedSumcheckInstance<F>,
    z: &[i32],
    aux: &[i8],
    a_z_lin: &[F],
    a_aux_lin: &[F],
    transcript: &mut T,
) -> Result<(FusedSumcheckProof<F>, FusedSumcheckVerification<F>), AkitaError>
where
    F: Field + CanonicalEncoding + Encoding,
    T: FieldTranscript<F> + ProverTranscript,
{
    instance.validate()?;
    let nu_z = instance.nu_z();
    let nu_aux = instance.nu_aux;
    let nu = instance.nu();
    let dom_z = 1usize << nu_z;
    let dom_aux = 1usize << nu_aux;

    if z.len() > dom_z || a_z_lin.len() > dom_z || aux.len() > dom_aux || a_aux_lin.len() > dom_aux
    {
        return Err(AkitaError::InvalidSize {
            expected: dom_z.max(dom_aux),
            actual: z
                .len()
                .max(a_z_lin.len())
                .max(aux.len())
                .max(a_aux_lin.len()),
        });
    }

    let initial_claim = instance.input_claim();
    transcript.append_values(&[initial_claim]);

    let projection = Projection::sample(instance.projection_plan, instance.seed_pi);
    let pad_z_scale = F::one() - instance.tau_grp;
    let pad_aux_scale = instance.tau_grp;
    let split_pad_z = SplitEqLe::new(&instance.tau_pad[..nu_z]);
    let split_pad_aux = SplitEqLe::new(&instance.tau_pad[..nu_aux]);
    let gamma_lin = instance.gamma_lin;
    let active_z_len = instance.active_z_len;
    let active_aux_len = instance.active_aux_len;

    // Inline closures for raw A_z(idx) and A_aux(idx) including canonical zero-padding checks.
    let eval_az_raw = |idx: usize| -> F {
        let mut val = if idx < a_z_lin.len() {
            a_z_lin[idx]
        } else {
            F::zero()
        };
        if idx >= active_z_len {
            val += pad_z_scale * split_pad_z.eval(idx);
        }
        val
    };
    let eval_aaux_raw = |idx: usize| -> F {
        let mut val = if idx < a_aux_lin.len() {
            a_aux_lin[idx]
        } else {
            F::zero()
        };
        if idx >= active_aux_len {
            val += pad_aux_scale * split_pad_aux.eval(idx);
        }
        val
    };

    // ------------------------------------------------------------------------
    // Round 0 Pass 1: Streaming evaluation of g_0(0..=3), zero O(2^nu_z) alloc!
    // ------------------------------------------------------------------------
    let half_z = dom_z / 2;
    let num_z_slabs = half_z.div_ceil(SLAB_PAIRS);

    let eval_z_slab_r0 = |eval: &mut TransposeEvaluator<F>,
                          pi_buf: &mut [F],
                          slab_idx: usize|
     -> Result<[F; 3], AkitaError> {
        let pair_start = slab_idx * SLAB_PAIRS;
        let pair_end = (pair_start + SLAB_PAIRS).min(half_z);
        let pairs = pair_end - pair_start;
        let elem_start = pair_start * 2;
        if elem_start >= z.len() {
            // Every entry in this slab has z == 0, so Z(t) * (Z(t) + L_z(t)) == 0 identically.
            return Ok([F::zero(); 3]);
        }
        let elem_len = pairs * 2;

        eval.eval_slab(elem_start, &mut pi_buf[..elem_len])?;

        // Accumulate pure integer Z(t)^2 terms in u128 (zero field muls!) and
        // Z(t) * L_z(t) terms in F.
        let mut zsq0 = 0u128;
        let mut zsq1 = 0u128;
        let mut zsq2 = 0u128;
        let mut zl0 = F::zero();
        let mut zl1 = F::zero();
        let mut zl2 = F::zero();

        for local in 0..pairs {
            let idx0 = elem_start + 2 * local;
            let idx1 = idx0 + 1;
            let z0_i = if idx0 < z.len() { i64::from(z[idx0]) } else { 0 };
            let z1_i = if idx1 < z.len() { i64::from(z[idx1]) } else { 0 };
            if z0_i == 0 && z1_i == 0 {
                continue;
            }
            let z2_i = 2 * z1_i - z0_i;

            zsq0 += (z0_i * z0_i) as u128;
            zsq1 += (z1_i * z1_i) as u128;
            zsq2 += (z2_i * z2_i) as u128;

            let az0 = eval_az_raw(idx0);
            let az1 = eval_az_raw(idx1);
            let l0 = if az0.is_zero() {
                pi_buf[2 * local]
            } else {
                pi_buf[2 * local] + gamma_lin * az0
            };
            let l1 = if az1.is_zero() {
                pi_buf[2 * local + 1]
            } else {
                pi_buf[2 * local + 1] + gamma_lin * az1
            };
            let l2 = l1 + l1 - l0;

            if z0_i != 0 {
                zl0 += F::from_i64(z0_i) * l0;
            }
            if z1_i != 0 {
                zl1 += F::from_i64(z1_i) * l1;
            }
            if z2_i != 0 {
                zl2 += F::from_i64(z2_i) * l2;
            }
        }
        Ok([
            F::from_u128_reduced(zsq0) + zl0,
            F::from_u128_reduced(zsq1) + zl1,
            F::from_u128_reduced(zsq2) + zl2,
        ])
    };

    #[cfg(feature = "parallel")]
    let z_r0: [F; 3] = (0..num_z_slabs)
        .into_par_iter()
        .map_init(
            || {
                let eval = TransposeEvaluator::new(projection.clone(), &instance.lambda)
                    .expect("validated projection and lambda");
                let pi_buf = vec![F::zero(); 2 * SLAB_PAIRS];
                (eval, pi_buf)
            },
            |(eval, pi_buf), slab_idx| eval_z_slab_r0(eval, pi_buf, slab_idx),
        )
        .try_reduce(
            || [F::zero(); 3],
            |a, b| Ok([a[0] + b[0], a[1] + b[1], a[2] + b[2]]),
        )?;

    #[cfg(not(feature = "parallel"))]
    let z_r0: [F; 3] = {
        let mut eval = TransposeEvaluator::new(projection.clone(), &instance.lambda)?;
        let mut pi_buf = vec![F::zero(); 2 * SLAB_PAIRS];
        let mut acc = [F::zero(); 3];
        for slab_idx in 0..num_z_slabs {
            let s = eval_z_slab_r0(&mut eval, &mut pi_buf, slab_idx)?;
            acc[0] += s[0];
            acc[1] += s[1];
            acc[2] += s[2];
        }
        acc
    };

    // Z part has degree 2, so g_z(3) = 3*g_z(2) - 3*g_z(1) + g_z(0).
    let z_r0_t3 = (z_r0[2] + z_r0[2] + z_r0[2]) - (z_r0[1] + z_r0[1] + z_r0[1]) + z_r0[0];

    // Round 0 Aux part over 0..half_aux (using SplitEqLe for tau_aux[1..]).
    let half_aux = dom_aux / 2;
    let split_eq_aux_r0 = SplitEqLe::new(&instance.tau_aux[1..nu_aux]);
    let eq_scale_init = instance.zeta;

    let eval_aux_pair_r0 = |pair: usize| -> ([F; 4], [F; 4]) {
        let idx0 = 2 * pair;
        let idx1 = idx0 + 1;
        let a0_i = if idx0 < aux.len() { i64::from(aux[idx0]) } else { 0 };
        let a1_i = if idx1 < aux.len() { i64::from(aux[idx1]) } else { 0 };
        let a2_i = 2 * a1_i - a0_i;
        let a3_i = 3 * a1_i - 2 * a0_i;

        let la0 = gamma_lin * eval_aaux_raw(idx0);
        let la1 = gamma_lin * eval_aaux_raw(idx1);
        let d_la = la1 - la0;
        let la2 = la1 + d_la;
        let la3 = la2 + d_la;

        let lin = [
            if a0_i == 0 { F::zero() } else { F::from_i64(a0_i) * la0 },
            if a1_i == 0 { F::zero() } else { F::from_i64(a1_i) * la1 },
            if a2_i == 0 { F::zero() } else { F::from_i64(a2_i) * la2 },
            if a3_i == 0 { F::zero() } else { F::from_i64(a3_i) * la3 },
        ];

        let e_base = eq_scale_init * split_eq_aux_r0.eval(pair);
        let q0 = a0_i * (a0_i + 1);
        let q1 = a1_i * (a1_i + 1);
        let q2 = a2_i * (a2_i + 1);
        let q3 = a3_i * (a3_i + 1);
        let bin = [
            if q0 == 0 { F::zero() } else { F::from_i64(q0) * e_base },
            if q1 == 0 { F::zero() } else { F::from_i64(q1) * e_base },
            if q2 == 0 { F::zero() } else { F::from_i64(q2) * e_base },
            if q3 == 0 { F::zero() } else { F::from_i64(q3) * e_base },
        ];
        (lin, bin)
    };

    #[cfg(feature = "parallel")]
    let (aux_lin_r0, aux_bin_r0) = if half_aux >= PARALLEL_PAIR_THRESHOLD {
        (0..half_aux)
            .into_par_iter()
            .fold(
                || ([F::zero(); 4], [F::zero(); 4]),
                |(mut lin_acc, mut bin_acc), p| {
                    let (l, b) = eval_aux_pair_r0(p);
                    for j in 0..4 {
                        lin_acc[j] += l[j];
                        bin_acc[j] += b[j];
                    }
                    (lin_acc, bin_acc)
                },
            )
            .reduce(
                || ([F::zero(); 4], [F::zero(); 4]),
                |(la, ba), (lb, bb)| {
                    (
                        [la[0] + lb[0], la[1] + lb[1], la[2] + lb[2], la[3] + lb[3]],
                        [ba[0] + bb[0], ba[1] + bb[1], ba[2] + bb[2], ba[3] + bb[3]],
                    )
                },
            )
    } else {
        let mut lin_acc = [F::zero(); 4];
        let mut bin_acc = [F::zero(); 4];
        for p in 0..half_aux {
            let (l, b) = eval_aux_pair_r0(p);
            for j in 0..4 {
                lin_acc[j] += l[j];
                bin_acc[j] += b[j];
            }
        }
        (lin_acc, bin_acc)
    };

    #[cfg(not(feature = "parallel"))]
    let (aux_lin_r0, aux_bin_r0) = {
        let mut lin_acc = [F::zero(); 4];
        let mut bin_acc = [F::zero(); 4];
        for p in 0..half_aux {
            let (l, b) = eval_aux_pair_r0(p);
            for j in 0..4 {
                lin_acc[j] += l[j];
                bin_acc[j] += b[j];
            }
        }
        (lin_acc, bin_acc)
    };

    let aux_r0 = combine_aux_sums_with_tau(aux_lin_r0, aux_bin_r0, instance.tau_aux[0]);
    let y0 = z_r0[0] + aux_r0[0];
    let y1 = z_r0[1] + aux_r0[1];
    let y2 = z_r0[2] + aux_r0[2];
    let y3 = z_r0_t3 + aux_r0[3];

    if y0 + y1 != initial_claim {
        return Err(AkitaError::InvalidInput(
            "fused sumcheck round-0 polynomial does not match initial claim".into(),
        ));
    }

    let mut round_polys = Vec::with_capacity(nu);
    let mut round_nonces = Vec::with_capacity(nu);
    let mut r_full = Vec::with_capacity(nu);

    let coeffs0 = interpolate_deg3_omitting_linear(y0, y1, y2, y3);
    transcript.append_values(&coeffs0);
    let nonce0 = transcript
        .public_grind(instance.pow_bits_per_round)
        .map_err(|_| AkitaError::InvalidProof)?;
    let r0 = transcript.challenge().map_err(|_| AkitaError::InvalidProof)?;

    let mut cur_claim = eval_deg3_compressed(initial_claim, coeffs0, r0);
    round_polys.push(coeffs0);
    round_nonces.push(nonce0);
    r_full.push(r0);

    // ------------------------------------------------------------------------
    // Round 0 Pass 2: Streaming fold into 2^{nu_z - 1} and 2^{nu_aux - 1} arrays!
    // ------------------------------------------------------------------------
    let mut z_f = vec![F::zero(); half_z];
    let mut lz_f = vec![F::zero(); half_z];

    let fold_z_slab = |eval: &mut TransposeEvaluator<F>,
                       pi_buf: &mut [F],
                       slab_idx: usize,
                       z_dst: &mut [F],
                       lz_dst: &mut [F]|
     -> Result<(), AkitaError> {
        let pair_start = slab_idx * SLAB_PAIRS;
        let pairs = z_dst.len();
        let elem_start = pair_start * 2;
        let elem_len = pairs * 2;
        eval.eval_slab(elem_start, &mut pi_buf[..elem_len])?;

        for local in 0..pairs {
            let idx0 = elem_start + 2 * local;
            let idx1 = idx0 + 1;
            let z0_i = if idx0 < z.len() { i64::from(z[idx0]) } else { 0 };
            let z1_i = if idx1 < z.len() { i64::from(z[idx1]) } else { 0 };
            z_dst[local] = if z0_i == 0 && z1_i == 0 {
                F::zero()
            } else {
                F::from_i64(z0_i) + r0 * F::from_i64(z1_i - z0_i)
            };

            let az0 = eval_az_raw(idx0);
            let az1 = eval_az_raw(idx1);
            let l0 = if az0.is_zero() {
                pi_buf[2 * local]
            } else {
                pi_buf[2 * local] + gamma_lin * az0
            };
            let l1 = if az1.is_zero() {
                pi_buf[2 * local + 1]
            } else {
                pi_buf[2 * local + 1] + gamma_lin * az1
            };
            lz_dst[local] = l0 + r0 * (l1 - l0);
        }
        Ok(())
    };

    #[cfg(feature = "parallel")]
    {
        z_f.par_chunks_mut(SLAB_PAIRS)
            .zip(lz_f.par_chunks_mut(SLAB_PAIRS))
            .enumerate()
            .try_for_each_init(
                || {
                    let eval = TransposeEvaluator::new(projection.clone(), &instance.lambda)
                        .expect("validated projection and lambda");
                    let pi_buf = vec![F::zero(); 2 * SLAB_PAIRS];
                    (eval, pi_buf)
                },
                |(eval, pi_buf), (slab_idx, (z_dst, lz_dst))| {
                    fold_z_slab(eval, pi_buf, slab_idx, z_dst, lz_dst)
                },
            )?;
    }
    #[cfg(not(feature = "parallel"))]
    {
        let mut eval = TransposeEvaluator::new(projection.clone(), &instance.lambda)?;
        let mut pi_buf = vec![F::zero(); 2 * SLAB_PAIRS];
        for (slab_idx, (z_dst, lz_dst)) in z_f
            .chunks_mut(SLAB_PAIRS)
            .zip(lz_f.chunks_mut(SLAB_PAIRS))
            .enumerate()
        {
            fold_z_slab(&mut eval, &mut pi_buf, slab_idx, z_dst, lz_dst)?;
        }
    }

    let mut aux_f = vec![F::zero(); half_aux];
    let mut laux_f = vec![F::zero(); half_aux];
    #[cfg(feature = "parallel")]
    if half_aux >= PARALLEL_PAIR_THRESHOLD {
        aux_f
            .par_iter_mut()
            .zip(laux_f.par_iter_mut())
            .enumerate()
            .for_each(|(p, (ad, lad))| {
                let idx0 = 2 * p;
                let idx1 = idx0 + 1;
                let a0_i = if idx0 < aux.len() { i64::from(aux[idx0]) } else { 0 };
                let a1_i = if idx1 < aux.len() { i64::from(aux[idx1]) } else { 0 };
                *ad = F::from_i64(a0_i) + r0 * F::from_i64(a1_i - a0_i);

                let la0 = gamma_lin * eval_aaux_raw(idx0);
                let la1 = gamma_lin * eval_aaux_raw(idx1);
                *lad = la0 + r0 * (la1 - la0);
            });
    } else {
        for p in 0..half_aux {
            let idx0 = 2 * p;
            let idx1 = idx0 + 1;
            let a0_i = if idx0 < aux.len() { i64::from(aux[idx0]) } else { 0 };
            let a1_i = if idx1 < aux.len() { i64::from(aux[idx1]) } else { 0 };
            aux_f[p] = F::from_i64(a0_i) + r0 * F::from_i64(a1_i - a0_i);

            let la0 = gamma_lin * eval_aaux_raw(idx0);
            let la1 = gamma_lin * eval_aaux_raw(idx1);
            laux_f[p] = la0 + r0 * (la1 - la0);
        }
    }
    #[cfg(not(feature = "parallel"))]
    for p in 0..half_aux {
        let idx0 = 2 * p;
        let idx1 = idx0 + 1;
        let a0_i = if idx0 < aux.len() { i64::from(aux[idx0]) } else { 0 };
        let a1_i = if idx1 < aux.len() { i64::from(aux[idx1]) } else { 0 };
        aux_f[p] = F::from_i64(a0_i) + r0 * F::from_i64(a1_i - a0_i);

        let la0 = gamma_lin * eval_aaux_raw(idx0);
        let la1 = gamma_lin * eval_aaux_raw(idx1);
        laux_f[p] = la0 + r0 * (la1 - la0);
    }

    let mut eq_scale = eq_scale_init
        * ((F::one() - instance.tau_aux[0]) * (F::one() - r0) + instance.tau_aux[0] * r0);

    // Capture unextended v_z / v_aux right when their respective domain finishes folding.
    let mut v_z_opt = if nu_z == 1 { Some(z_f[0]) } else { None };
    let mut v_aux_opt = if nu_aux == 1 { Some(aux_f[0]) } else { None };

    // ------------------------------------------------------------------------
    // Rounds 1..nu: Parallel folded sumcheck over shrinking tables
    // ------------------------------------------------------------------------
    for round in 1..nu {
        // Z-part contribution at t = 0, 1, 2, 3.
        let z_evals: [F; 4] = if round < nu_z {
            let half = z_f.len() / 2;
            let z_pair_fn = |p: usize| -> [F; 3] {
                let z0 = z_f[2 * p];
                let z1 = z_f[2 * p + 1];
                let z2 = z1 + z1 - z0;
                let l0 = lz_f[2 * p];
                let l1 = lz_f[2 * p + 1];
                let l2 = l1 + l1 - l0;
                [z0 * (z0 + l0), z1 * (z1 + l1), z2 * (z2 + l2)]
            };

            #[cfg(feature = "parallel")]
            let s = if half >= PARALLEL_PAIR_THRESHOLD {
                (0..half)
                    .into_par_iter()
                    .fold(
                        || [F::zero(); 3],
                        |mut acc, p| {
                            let v = z_pair_fn(p);
                            acc[0] += v[0];
                            acc[1] += v[1];
                            acc[2] += v[2];
                            acc
                        },
                    )
                    .reduce(
                        || [F::zero(); 3],
                        |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
                    )
            } else {
                let mut acc = [F::zero(); 3];
                for p in 0..half {
                    let v = z_pair_fn(p);
                    acc[0] += v[0];
                    acc[1] += v[1];
                    acc[2] += v[2];
                }
                acc
            };

            #[cfg(not(feature = "parallel"))]
            let s = {
                let mut acc = [F::zero(); 3];
                for p in 0..half {
                    let v = z_pair_fn(p);
                    acc[0] += v[0];
                    acc[1] += v[1];
                    acc[2] += v[2];
                }
                acc
            };

            let t3 = (s[2] + s[2] + s[2]) - (s[1] + s[1] + s[1]) + s[0];
            [s[0], s[1], s[2], t3]
        } else {
            // Zero-extended high bit: Z~(t) = (1 - t) * z_cur, L_z~(t) = (1 - t) * lz_cur
            // on the unique surviving high assignment (0, ..., 0).
            let val = z_f[0] * (z_f[0] + lz_f[0]);
            let four_val = val + val + val + val;
            [val, F::zero(), val, four_val]
        };

        // Aux-part contribution at t = 0, 1, 2, 3.
        let aux_evals: [F; 4] = if round < nu_aux {
            let half = aux_f.len() / 2;
            let split_eq = SplitEqLe::new(&instance.tau_aux[round + 1..nu_aux]);
            let aux_pair_fn = |p: usize| -> ([F; 4], [F; 4]) {
                let e_base = eq_scale * split_eq.eval(p);
                eval_aux_pair_t0123(
                    aux_f[2 * p],
                    aux_f[2 * p + 1],
                    laux_f[2 * p],
                    laux_f[2 * p + 1],
                    e_base,
                )
            };

            #[cfg(feature = "parallel")]
            let (lin, bin) = if half >= PARALLEL_PAIR_THRESHOLD {
                (0..half)
                    .into_par_iter()
                    .fold(
                        || ([F::zero(); 4], [F::zero(); 4]),
                        |(mut la, mut ba), p| {
                            let (l, b) = aux_pair_fn(p);
                            for j in 0..4 {
                                la[j] += l[j];
                                ba[j] += b[j];
                            }
                            (la, ba)
                        },
                    )
                    .reduce(
                        || ([F::zero(); 4], [F::zero(); 4]),
                        |(la, ba), (lb, bb)| {
                            (
                                [la[0] + lb[0], la[1] + lb[1], la[2] + lb[2], la[3] + lb[3]],
                                [ba[0] + bb[0], ba[1] + bb[1], ba[2] + bb[2], ba[3] + bb[3]],
                            )
                        },
                    )
            } else {
                let mut la = [F::zero(); 4];
                let mut ba = [F::zero(); 4];
                for p in 0..half {
                    let (l, b) = aux_pair_fn(p);
                    for j in 0..4 {
                        la[j] += l[j];
                        ba[j] += b[j];
                    }
                }
                (la, ba)
            };

            #[cfg(not(feature = "parallel"))]
            let (lin, bin) = {
                let mut la = [F::zero(); 4];
                let mut ba = [F::zero(); 4];
                for p in 0..half {
                    let (l, b) = aux_pair_fn(p);
                    for j in 0..4 {
                        la[j] += l[j];
                        ba[j] += b[j];
                    }
                }
                (la, ba)
            };

            combine_aux_sums_with_tau(lin, bin, instance.tau_aux[round])
        } else {
            // Zero-extended high bit: Aux~(t) = (1 - t) * aux_cur, L_aux~(t) = (1 - t) * laux_cur,
            // eq_aux(t) = eq_scale (constant across high bits).
            let a = aux_f[0];
            let la = laux_f[0];
            let eval_at = |one_minus_t: F| -> F {
                let at = one_minus_t * a;
                let lat = one_minus_t * la;
                lat * at + eq_scale * at * (at + F::one())
            };
            [
                eval_at(F::one()),
                F::zero(),
                eval_at(-F::one()),
                eval_at(-F::from_u64(2)),
            ]
        };

        let y0 = z_evals[0] + aux_evals[0];
        let y1 = z_evals[1] + aux_evals[1];
        let y2 = z_evals[2] + aux_evals[2];
        let y3 = z_evals[3] + aux_evals[3];

        if y0 + y1 != cur_claim {
            return Err(AkitaError::InvalidInput(
                "fused sumcheck round polynomial disagrees with running claim".into(),
            ));
        }

        let coeffs = interpolate_deg3_omitting_linear(y0, y1, y2, y3);
        transcript.append_values(&coeffs);
        let nonce = transcript
            .public_grind(instance.pow_bits_per_round)
            .map_err(|_| AkitaError::InvalidProof)?;
        let r_k = transcript.challenge().map_err(|_| AkitaError::InvalidProof)?;

        cur_claim = eval_deg3_compressed(cur_claim, coeffs, r_k);
        round_polys.push(coeffs);
        round_nonces.push(nonce);
        r_full.push(r_k);

        // Fold Group 0 state.
        if round < nu_z {
            let half = z_f.len() / 2;
            #[cfg(feature = "parallel")]
            if half >= PARALLEL_PAIR_THRESHOLD {
                let mut next_z = vec![F::zero(); half];
                let mut next_lz = vec![F::zero(); half];
                next_z
                    .par_iter_mut()
                    .zip(next_lz.par_iter_mut())
                    .enumerate()
                    .for_each(|(i, (zd, lzd))| {
                        *zd = z_f[2 * i] + r_k * (z_f[2 * i + 1] - z_f[2 * i]);
                        *lzd = lz_f[2 * i] + r_k * (lz_f[2 * i + 1] - lz_f[2 * i]);
                    });
                z_f = next_z;
                lz_f = next_lz;
            } else {
                for i in 0..half {
                    z_f[i] = z_f[2 * i] + r_k * (z_f[2 * i + 1] - z_f[2 * i]);
                    lz_f[i] = lz_f[2 * i] + r_k * (lz_f[2 * i + 1] - lz_f[2 * i]);
                }
                z_f.truncate(half);
                lz_f.truncate(half);
            }
            #[cfg(not(feature = "parallel"))]
            {
                for i in 0..half {
                    z_f[i] = z_f[2 * i] + r_k * (z_f[2 * i + 1] - z_f[2 * i]);
                    lz_f[i] = lz_f[2 * i] + r_k * (lz_f[2 * i + 1] - lz_f[2 * i]);
                }
                z_f.truncate(half);
                lz_f.truncate(half);
            }
            if round + 1 == nu_z {
                v_z_opt = Some(z_f[0]);
            }
        } else {
            let factor = F::one() - r_k;
            z_f[0] *= factor;
            lz_f[0] *= factor;
        }

        // Fold Group 1 state.
        if round < nu_aux {
            let half = aux_f.len() / 2;
            #[cfg(feature = "parallel")]
            if half >= PARALLEL_PAIR_THRESHOLD {
                let mut next_aux = vec![F::zero(); half];
                let mut next_laux = vec![F::zero(); half];
                next_aux
                    .par_iter_mut()
                    .zip(next_laux.par_iter_mut())
                    .enumerate()
                    .for_each(|(i, (ad, lad))| {
                        *ad = aux_f[2 * i] + r_k * (aux_f[2 * i + 1] - aux_f[2 * i]);
                        *lad = laux_f[2 * i] + r_k * (laux_f[2 * i + 1] - laux_f[2 * i]);
                    });
                aux_f = next_aux;
                laux_f = next_laux;
            } else {
                for i in 0..half {
                    aux_f[i] = aux_f[2 * i] + r_k * (aux_f[2 * i + 1] - aux_f[2 * i]);
                    laux_f[i] = laux_f[2 * i] + r_k * (laux_f[2 * i + 1] - laux_f[2 * i]);
                }
                aux_f.truncate(half);
                laux_f.truncate(half);
            }
            #[cfg(not(feature = "parallel"))]
            {
                for i in 0..half {
                    aux_f[i] = aux_f[2 * i] + r_k * (aux_f[2 * i + 1] - aux_f[2 * i]);
                    laux_f[i] = laux_f[2 * i] + r_k * (laux_f[2 * i + 1] - laux_f[2 * i]);
                }
                aux_f.truncate(half);
                laux_f.truncate(half);
            }
            eq_scale *= (F::one() - instance.tau_aux[round]) * (F::one() - r_k)
                + instance.tau_aux[round] * r_k;
            if round + 1 == nu_aux {
                v_aux_opt = Some(aux_f[0]);
            }
        } else {
            let factor = F::one() - r_k;
            aux_f[0] *= factor;
            laux_f[0] *= factor;
        }
    }

    let v_z = v_z_opt.ok_or_else(|| AkitaError::Internal("missing terminal v_z".into()))?;
    let v_aux = v_aux_opt.ok_or_else(|| AkitaError::Internal("missing terminal v_aux".into()))?;
    transcript.append_values(&[v_z, v_aux]);

    // Sanity check terminal identity against cur_claim.
    let expected_terminal = z_f[0] * (z_f[0] + lz_f[0])
        + laux_f[0] * aux_f[0]
        + eq_scale * aux_f[0] * (aux_f[0] + F::one());
    if expected_terminal != cur_claim {
        return Err(AkitaError::InvalidInput(
            "fused sumcheck terminal evaluation disagrees with final claim".into(),
        ));
    }

    let proof = FusedSumcheckProof {
        round_polys,
        round_nonces,
        v_z,
        v_aux,
    };
    let verification = FusedSumcheckVerification {
        r_z: r_full[..nu_z].to_vec(),
        r_aux: r_full[..nu_aux].to_vec(),
        r_full,
        v_z,
        v_aux,
    };
    Ok((proof, verification))
}

/// Verify the single fused `nu`-round degree-3 sumcheck over a [`CheckedTranscript`].
///
/// Replays all `nu` rounds, evaluates `(Pi^T lambda)(r_z)` via
/// [`akita_projection::eval_transpose_at_point`], adds the `O(nu)` canonical
/// zero-padding terms to `eval_linear_weights(r_z, r_aux)`, verifies the
/// terminal identity, and returns the two terminal opening claims `(r_z, v_z)`
/// and `(r_aux, v_aux)`.
///
/// Rejects [`jolt_transcript::ShapeTranscript`] at compile time:
///
/// ```compile_fail,E0277
/// use akita_whiteout::sumcheck::{
///     verify_fused_sumcheck, FusedSumcheckInstance, FusedSumcheckProof,
/// };
/// use jolt_field::{Prime128Offset6A23801F as F, Zero};
/// use jolt_transcript::{Keccak, ShapeTranscript};
///
/// fn reject_shape(
///     inst: &FusedSumcheckInstance<F>,
///     proof: &FusedSumcheckProof<F>,
///     tr: &mut ShapeTranscript<Keccak>,
/// ) {
///     let _ = verify_fused_sumcheck(inst, proof, tr, |_, _| Ok((F::zero(), F::zero())));
/// }
/// ```
///
/// # Errors
///
/// Returns [`AkitaError::InvalidProof`] on proof shape mismatch, PoW failure,
/// transcript error, or terminal identity failure.
pub fn verify_fused_sumcheck<F, T, E>(
    instance: &FusedSumcheckInstance<F>,
    proof: &FusedSumcheckProof<F>,
    transcript: &mut T,
    eval_linear_weights: E,
) -> Result<FusedSumcheckVerification<F>, AkitaError>
where
    F: Field + CanonicalEncoding + Encoding,
    T: FieldTranscript<F> + CheckedTranscript,
    E: FnOnce(&[F], &[F]) -> Result<(F, F), AkitaError>,
{
    instance.validate()?;
    let nu_z = instance.nu_z();
    let nu_aux = instance.nu_aux;
    let nu = instance.nu();

    if proof.round_polys.len() != nu || proof.round_nonces.len() != nu {
        return Err(AkitaError::InvalidProof);
    }

    let initial_claim = instance.input_claim();
    transcript.append_values(&[initial_claim]);

    let mut cur_claim = initial_claim;
    let mut r_full = Vec::with_capacity(nu);
    for round in 0..nu {
        let coeffs = proof.round_polys[round];
        transcript.append_values(&coeffs);
        transcript
            .check_public_grind(instance.pow_bits_per_round, proof.round_nonces[round])
            .map_err(|_| AkitaError::InvalidProof)?;
        let r_k = transcript.challenge().map_err(|_| AkitaError::InvalidProof)?;
        cur_claim = eval_deg3_compressed(cur_claim, coeffs, r_k);
        r_full.push(r_k);
    }

    transcript.append_values(&[proof.v_z, proof.v_aux]);

    let r_z = &r_full[..nu_z];
    let r_aux = &r_full[..nu_aux];

    let z_hi_factor = r_full[nu_z..]
        .iter()
        .fold(F::one(), |acc, &rk| acc * (F::one() - rk));
    let aux_hi_factor = r_full[nu_aux..]
        .iter()
        .fold(F::one(), |acc, &rk| acc * (F::one() - rk));

    let z_tilde = z_hi_factor * proof.v_z;
    let aux_tilde = aux_hi_factor * proof.v_aux;

    let pi_at_rz = eval_transpose_at_point(
        &instance.projection_plan,
        instance.seed_pi,
        &instance.lambda,
        r_z,
    )?;
    let pi_tilde = z_hi_factor * pi_at_rz;

    let (a_z_lin_at_rz, a_aux_lin_at_raux) = eval_linear_weights(r_z, r_aux)?;
    let a_z_pad = (F::one() - instance.tau_grp)
        * eval_suffix_eq_mle(nu_z, instance.active_z_len, &instance.tau_pad[..nu_z], r_z);
    let a_aux_pad = instance.tau_grp
        * eval_suffix_eq_mle(
            nu_aux,
            instance.active_aux_len,
            &instance.tau_pad[..nu_aux],
            r_aux,
        );

    let a_z_tilde = z_hi_factor * (a_z_lin_at_rz + a_z_pad);
    let a_aux_tilde = aux_hi_factor * (a_aux_lin_at_raux + a_aux_pad);
    let eq_aux_at_raux = eq_eval_le(&instance.tau_aux, r_aux);

    let expected = z_tilde * (z_tilde + pi_tilde)
        + instance.gamma_lin * (a_z_tilde * z_tilde + a_aux_tilde * aux_tilde)
        + instance.zeta * eq_aux_at_raux * aux_tilde * (aux_tilde + F::one());

    if expected != cur_claim {
        return Err(AkitaError::InvalidProof);
    }

    Ok(FusedSumcheckVerification {
        r_z: r_z.to_vec(),
        r_aux: r_aux.to_vec(),
        r_full,
        v_z: proof.v_z,
        v_aux: proof.v_aux,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use akita_algebra::poly::multilinear_eval;
    use akita_projection::ProjectionPlan;
    use akita_transcript::{new_prover_channel, new_verifier_channel};
    use jolt_field::{One, Prime128Offset6A23801F as F, Ring, Zero};
    use rand_chacha::ChaCha20Rng;
    use rand_core::{RngCore, SeedableRng};

    #[test]
    fn suffix_eq_mle_matches_brute_force_every_active_len() {
        let num_vars = 6usize;
        let domain = 1usize << num_vars;
        let tau: Vec<F> = (0..num_vars).map(|i| F::from_u64(17 + i as u64 * 13)).collect();
        let r: Vec<F> = (0..num_vars).map(|i| F::from_u64(31 + i as u64 * 29)).collect();
        let eq_tau = eq_table_le(&tau);
        let eq_r = eq_table_le(&r);

        for active_len in 0..=domain {
            let brute: F = (active_len..domain).fold(F::zero(), |acc, j| acc + eq_tau[j] * eq_r[j]);
            let fast = eval_suffix_eq_mle(num_vars, active_len, &tau, &r);
            assert_eq!(fast, brute, "mismatch at active_len={active_len}");
        }
    }

    #[test]
    fn product_sumcheck_completeness_and_tampering() {
        for (num_vars, n_prod) in [(0usize, 1usize), (4, 11), (8, 197)] {
            let mut rng = ChaCha20Rng::from_seed([0x21u8; 32]);
            let mu: Vec<F> = (0..n_prod).map(|_| F::from_u64(rng.next_u64())).collect();
            let x: Vec<F> = (0..n_prod).map(|_| F::from_u64(rng.next_u64())).collect();
            let y: Vec<F> = (0..n_prod).map(|_| F::from_u64(rng.next_u64())).collect();
            let z: Vec<F> = (0..n_prod).map(|_| F::from_u64(rng.next_u64())).collect();
            let claim: F = (0..n_prod)
                .fold(F::zero(), |acc, i| acc + mu[i] * (x[i] * y[i] - z[i]));

            let mut p_tr = new_prover_channel(b"whiteout-prod-sc-test");
            let (proof, p_out) = prove_product_sumcheck(
                num_vars,
                &mu,
                &x,
                &y,
                &z,
                claim,
                PRODUCT_SUMCHECK_POW_BITS,
                &mut p_tr,
            )
            .unwrap();

            let mut v_tr = new_verifier_channel(b"whiteout-prod-sc-test", p_tr.narg_string());
            let v_out = verify_product_sumcheck(
                num_vars,
                claim,
                PRODUCT_SUMCHECK_POW_BITS,
                &proof,
                &mut v_tr,
            )
            .unwrap();
            assert_eq!(v_out, p_out);

            // Check that terminal claims match exact little-endian MLEs.
            let eq_r = eq_table_le(&v_out.r_prod);
            let exp_u: F = (0..n_prod).fold(F::zero(), |a, i| a + eq_r[i] * mu[i] * x[i]);
            let exp_w: F = (0..n_prod).fold(F::zero(), |a, i| a + eq_r[i] * y[i]);
            let exp_v: F = (0..n_prod).fold(F::zero(), |a, i| a + eq_r[i] * mu[i] * z[i]);
            assert_eq!(v_out.u_eval, exp_u);
            assert_eq!(v_out.w_eval, exp_w);
            assert_eq!(v_out.v_eval, exp_v);

            // Tampering claim must reject.
            let mut v_bad = new_verifier_channel(b"whiteout-prod-sc-test", p_tr.narg_string());
            assert_eq!(
                verify_product_sumcheck(
                    num_vars,
                    claim + F::one(),
                    PRODUCT_SUMCHECK_POW_BITS,
                    &proof,
                    &mut v_bad
                ),
                Err(AkitaError::InvalidProof)
            );
        }
    }

    struct FusedFixture {
        instance: FusedSumcheckInstance<F>,
        z: Vec<i32>,
        aux: Vec<i8>,
        a_z_lin: Vec<F>,
        a_aux_lin: Vec<F>,
    }

    fn build_honest_fused_fixture(
        nu_z: u32,
        active_z_len: usize,
        nu_aux: usize,
        active_aux_len: usize,
        seed_byte: u8,
    ) -> FusedFixture {
        let mut rng = ChaCha20Rng::from_seed([seed_byte; 32]);
        let dom_z = 1usize << nu_z;
        let dom_aux = 1usize << nu_aux;

        let mut z = vec![0i32; dom_z];
        for slot in &mut z[..active_z_len] {
            *slot = ((rng.next_u32() % 2001) as i32) - 1000;
        }
        let mut aux = vec![0i8; dom_aux];
        for slot in &mut aux[..active_aux_len] {
            *slot = if (rng.next_u32() & 1) == 1 { -1 } else { 0 };
        }

        let b_z_exact: u128 = z
            .iter()
            .map(|&v| (i64::from(v) * i64::from(v)) as u128)
            .sum();
        let h_z_bound = b_z_exact.max(1 << 30);
        let plan = ProjectionPlan::select(nu_z, h_z_bound, 1000, 40).unwrap();
        let seed_pi = [seed_byte.wrapping_add(1); 32];
        let projection = Projection::sample(plan, seed_pi);
        let (y_pi, b_z) = projection.project_and_l2_sq_i32(&z[..active_z_len]).unwrap();
        assert_eq!(b_z, b_z_exact);

        let mut a_z_lin = vec![F::zero(); dom_z];
        for slot in &mut a_z_lin[..active_z_len] {
            *slot = F::from_u64(rng.next_u64());
        }
        let mut a_aux_lin = vec![F::zero(); dom_aux];
        for slot in &mut a_aux_lin[..active_aux_len] {
            *slot = F::from_u64(rng.next_u64());
        }

        let b_eta = (0..active_z_len)
            .fold(F::zero(), |acc, i| acc + a_z_lin[i] * F::from_i64(i64::from(z[i])))
            + (0..active_aux_len)
                .fold(F::zero(), |acc, i| acc + a_aux_lin[i] * F::from_i64(i64::from(aux[i])));

        let nu = (nu_z as usize).max(nu_aux);
        let lambda: Vec<F> = (0..plan.num_outputs())
            .map(|_| F::from_u64(rng.next_u64()))
            .collect();
        let tau_grp = F::from_u64(rng.next_u64());
        let tau_pad: Vec<F> = (0..nu).map(|_| F::from_u64(rng.next_u64())).collect();
        let tau_aux: Vec<F> = (0..nu_aux).map(|_| F::from_u64(rng.next_u64())).collect();
        let gamma_lin = F::from_u64(rng.next_u64());
        let zeta = F::from_u64(rng.next_u64());

        let instance = FusedSumcheckInstance {
            projection_plan: plan,
            seed_pi,
            active_z_len,
            nu_aux,
            active_aux_len,
            b_z,
            y_pi,
            b_eta,
            lambda,
            tau_grp,
            tau_pad,
            tau_aux,
            gamma_lin,
            zeta,
            pow_bits_per_round: FUSED_SUMCHECK_POW_BITS,
        };
        FusedFixture {
            instance,
            z,
            aux,
            a_z_lin,
            a_aux_lin,
        }
    }

    #[test]
    fn fused_sumcheck_completeness_across_nu_z_and_aux_orderings() {
        // Test nu_aux < nu_z, nu_aux == nu_z, and nu_aux > nu_z with non-power-of-two active lengths!
        let cases = [
            (10u32, 777usize, 8usize, 193usize, 0x11u8),  // nu_aux < nu_z (2-layer)
            (10u32, 901usize, 10usize, 615usize, 0x22u8), // nu_aux == nu_z
            (10u32, 813usize, 12usize, 3001usize, 0x33u8), // nu_aux > nu_z
            (14u32, 11_337usize, 12usize, 3_111usize, 0x44u8), // 3-layer, nu_aux < nu_z
            (16u32, 51_234usize, 14usize, 12_345usize, 0x55u8), // 3-layer, nu_z = 16
        ];

        for (nu_z, active_z, nu_aux, active_aux, seed) in cases {
            let FusedFixture {
                instance,
                z,
                aux,
                a_z_lin,
                a_aux_lin,
            } = build_honest_fused_fixture(nu_z, active_z, nu_aux, active_aux, seed);

            let mut p_tr = new_prover_channel(b"whiteout-fused-sc-test");
            let (proof, p_ver) =
                prove_fused_sumcheck(&instance, &z, &aux, &a_z_lin, &a_aux_lin, &mut p_tr).unwrap();
            assert_eq!(proof.round_polys.len(), instance.nu());

            let mut v_tr = new_verifier_channel(b"whiteout-fused-sc-test", p_tr.narg_string());
            let v_ver = verify_fused_sumcheck(&instance, &proof, &mut v_tr, |r_z, r_aux| {
                let az = multilinear_eval(&a_z_lin, r_z)?;
                let aaux = multilinear_eval(&a_aux_lin, r_aux)?;
                Ok((az, aaux))
            })
            .unwrap();
            assert_eq!(v_ver, p_ver);

            // Check that v_z == Z(r_z) and v_aux == Aux(r_aux) in little-endian bit order.
            let z_field: Vec<F> = z.iter().map(|&v| F::from_i64(i64::from(v))).collect();
            let aux_field: Vec<F> = aux.iter().map(|&v| F::from_i64(i64::from(v))).collect();
            assert_eq!(v_ver.v_z, multilinear_eval(&z_field, &v_ver.r_z).unwrap());
            assert_eq!(
                v_ver.v_aux,
                multilinear_eval(&aux_field, &v_ver.r_aux).unwrap()
            );
        }
    }

    #[test]
    fn fused_sumcheck_negative_tampering_checks() {
        let FusedFixture {
            instance,
            z,
            aux,
            a_z_lin,
            a_aux_lin,
        } = build_honest_fused_fixture(10, 777, 9, 311, 0x66);

        // (1) Flip 1 active entry of z -> prover rejects immediately on round 0 claim mismatch.
        let mut z_flip = z.clone();
        z_flip[42] += 1;
        let mut p_tr1 = new_prover_channel(b"whiteout-tamper-1");
        assert!(
            prove_fused_sumcheck(&instance, &z_flip, &aux, &a_z_lin, &a_aux_lin, &mut p_tr1)
                .is_err()
        );

        // (2) Put a nonzero entry in z padding [active_z_len..2^nu_z) -> fails!
        let mut z_pad_bad = z.clone();
        z_pad_bad[instance.active_z_len + 5] = 1;
        // Even if the cheater updates B_z and y_Pi to match the padded z, the canonical
        // zero-padding check inside A_z catches the nonzero padding entry!
        let proj = Projection::sample(instance.projection_plan, instance.seed_pi);
        let (y_pi_bad, b_z_bad) = proj.project_and_l2_sq_i32(&z_pad_bad).unwrap();
        let mut inst_pad_bad = instance.clone();
        inst_pad_bad.y_pi = y_pi_bad;
        inst_pad_bad.b_z = b_z_bad;
        let mut p_tr2 = new_prover_channel(b"whiteout-tamper-2");
        assert!(prove_fused_sumcheck(
            &inst_pad_bad,
            &z_pad_bad,
            &aux,
            &a_z_lin,
            &a_aux_lin,
            &mut p_tr2
        )
        .is_err());

        // (3) Put a non-binary value (+1 or 2) in aux -> fails even if b_eta is updated!
        for bad_val in [1i8, 2i8] {
            let mut aux_bad = aux.clone();
            let old = aux_bad[17];
            aux_bad[17] = bad_val;
            let mut inst_aux_bad = instance.clone();
            inst_aux_bad.b_eta +=
                a_aux_lin[17] * F::from_i64(i64::from(bad_val) - i64::from(old));
            let mut p_tr3 = new_prover_channel(b"whiteout-tamper-3");
            assert!(prove_fused_sumcheck(
                &inst_aux_bad,
                &z,
                &aux_bad,
                &a_z_lin,
                &a_aux_lin,
                &mut p_tr3
            )
            .is_err());
        }

        // Produce one valid proof for verifier-side tampering checks (4), (5), (6).
        let mut p_tr = new_prover_channel(b"whiteout-tamper-v");
        let (proof, _) =
            prove_fused_sumcheck(&instance, &z, &aux, &a_z_lin, &a_aux_lin, &mut p_tr).unwrap();

        // (4) Tamper B_z by 1 -> verifier rejects!
        let mut inst_bz = instance.clone();
        inst_bz.b_z += 1;
        let mut v_tr4 = new_verifier_channel(b"whiteout-tamper-v", p_tr.narg_string());
        assert_eq!(
            verify_fused_sumcheck(&inst_bz, &proof, &mut v_tr4, |r_z, r_aux| {
                Ok((
                    multilinear_eval(&a_z_lin, r_z)?,
                    multilinear_eval(&a_aux_lin, r_aux)?,
                ))
            }),
            Err(AkitaError::InvalidProof)
        );

        // (5) Tamper 1 coordinate of y_Pi -> verifier rejects!
        let mut inst_ypi = instance.clone();
        inst_ypi.y_pi[3] += 1;
        let mut v_tr5 = new_verifier_channel(b"whiteout-tamper-v", p_tr.narg_string());
        assert_eq!(
            verify_fused_sumcheck(&inst_ypi, &proof, &mut v_tr5, |r_z, r_aux| {
                Ok((
                    multilinear_eval(&a_z_lin, r_z)?,
                    multilinear_eval(&a_aux_lin, r_aux)?,
                ))
            }),
            Err(AkitaError::InvalidProof)
        );

        // (6) Tamper 1 round polynomial -> verifier rejects!
        let mut proof_bad = proof.clone();
        proof_bad.round_polys[2][0] += F::one();
        let mut v_tr6 = new_verifier_channel(b"whiteout-tamper-v", p_tr.narg_string());
        assert_eq!(
            verify_fused_sumcheck(&instance, &proof_bad, &mut v_tr6, |r_z, r_aux| {
                Ok((
                    multilinear_eval(&a_z_lin, r_z)?,
                    multilinear_eval(&a_aux_lin, r_aux)?,
                ))
            }),
            Err(AkitaError::InvalidProof)
        );
    }

    #[test]
    #[ignore = "M4 Max release timing benchmark for gaussian + rej1 + fused sumcheck at nu_z = 22 and 24"]
    fn bench_phase2a_m4_max_timings() {
        use crate::gaussian::{rej1_decide_with_stats_ct, sample_gaussian_i32_vec};
        use std::time::Instant;

        for (label, nu_z, active_z, nu_aux, active_aux) in [
            ("k=3 (nu_z=22, 2.88M active)", 22u32, 2_880_000usize, 20usize, 760_000usize),
            ("k=2 (nu_z=24, 13.49M active)", 24u32, 13_490_000usize, 20usize, 910_000usize),
        ] {
            let mut rng = ChaCha20Rng::from_seed([0xabu8; 32]);
            let sigma = 1.55 * ((1u64 << 19) as f64); // ~812K, typical alpha=32 scale

            let t0 = Instant::now();
            let y = sample_gaussian_i32_vec(active_z, sigma, &mut rng).unwrap();
            let dt_gauss = t0.elapsed();

            let shift_v = vec![10i32; active_z];
            let z: Vec<i32> = y.iter().zip(&shift_v).map(|(&yi, &vi)| yi + vi).collect();
            let h_priv = ((sigma * sigma) * (active_z as f64) * 2.0) as u128;
            let l_box = (12.0 * sigma) as u32;

            let t1 = Instant::now();
            let outcome =
                rej1_decide_with_stats_ct(&z, &shift_v, sigma, 32.0, 12.0, h_priv, l_box, &mut rng)
                    .unwrap();
            let dt_rej1 = t1.elapsed();

            let plan = ProjectionPlan::select(nu_z, h_priv, u64::from(l_box), 40).unwrap();
            let seed_pi = [0xcd; 32];
            let projection = Projection::sample(plan, seed_pi);

            let t2 = Instant::now();
            let (y_pi, b_z) = projection.project_and_l2_sq_i32(&z).unwrap();
            let dt_proj = t2.elapsed();

            let aux: Vec<i8> = (0..active_aux).map(|i| if i % 2 == 0 { -1 } else { 0 }).collect();
            // Sparse/empty linear weights for pure fused sumcheck timing (zero-padding + projection + L2 + binary active).
            let a_z_lin: Vec<F> = Vec::new();
            let a_aux_lin: Vec<F> = Vec::new();

            let nu = (nu_z as usize).max(nu_aux);
            let lambda: Vec<F> = (0..plan.num_outputs())
                .map(|i| F::from_u64(i as u64 + 1))
                .collect();
            let instance = FusedSumcheckInstance {
                projection_plan: plan,
                seed_pi,
                active_z_len: active_z,
                nu_aux,
                active_aux_len: active_aux,
                b_z,
                y_pi,
                b_eta: F::zero(),
                lambda,
                tau_grp: F::from_u64(7),
                tau_pad: (0..nu).map(|i| F::from_u64(100 + i as u64)).collect(),
                tau_aux: (0..nu_aux).map(|i| F::from_u64(200 + i as u64)).collect(),
                gamma_lin: F::from_u64(13),
                zeta: F::from_u64(19),
                pow_bits_per_round: FUSED_SUMCHECK_POW_BITS,
            };

            let mut p_tr = new_prover_channel(b"whiteout-bench-fused");
            let t3 = Instant::now();
            let (proof, _) =
                prove_fused_sumcheck(&instance, &z, &aux, &a_z_lin, &a_aux_lin, &mut p_tr).unwrap();
            let dt_sc_prove = t3.elapsed();

            let mut v_tr = new_verifier_channel(b"whiteout-bench-fused", p_tr.narg_string());
            let t4 = Instant::now();
            let _ = verify_fused_sumcheck(&instance, &proof, &mut v_tr, |_, _| {
                Ok((F::zero(), F::zero()))
            })
            .unwrap();
            let dt_sc_verify = t4.elapsed();

            println!(
                "[{label}] gauss={:.2}ms  rej1={:.2}ms (acc={})  proj={:.2}ms  fused_sc_prove={:.2}ms  fused_sc_verify={:.3}ms",
                dt_gauss.as_secs_f64() * 1e3,
                dt_rej1.as_secs_f64() * 1e3,
                outcome.accepted,
                dt_proj.as_secs_f64() * 1e3,
                dt_sc_prove.as_secs_f64() * 1e3,
                dt_sc_verify.as_secs_f64() * 1e3,
            );
        }
    }
}
