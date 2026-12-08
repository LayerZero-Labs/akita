use super::*;

/// Default Rayon chunk size for parallel `Rej1` inner-product/norm pass.
#[cfg(feature = "parallel")]
const REJ1_CHUNK_LEN: usize = 1 << 15;

/// Public parameters and outcome statistics from [`rej1_decide_with_stats_ct`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rej1Outcome {
    /// Whether the candidate response was accepted by `Rej1` and the public region `B`.
    pub accepted: bool,
    /// Exact squared Euclidean norm `||z_priv||_2^2`.
    pub norm_z_sq: u128,
    /// Exact infinity norm `max_i |z_priv[i]|`.
    pub max_abs_z: u32,
}

/// Normalize a positive public `f64` value `val` into `(mantissa: u64, shift: u32)`
/// such that `val ≈ mantissa * 2^{-shift}` with `mantissa ∈ [2^63, 2^64)` (full 53-bit
/// `f64` precision with zero underflow even for `sigma ~ 2^28`).
fn normalize_public_f64(val: f64) -> Result<(u64, u32), WhiteoutProverError> {
    if !val.is_finite() || val <= 0.0 {
        return Err(WhiteoutProverError::InvalidParameters(format!(
            "expected positive finite value, got {val}"
        )));
    }
    let bits = val.to_bits();
    let exp_biased = ((bits >> 52) & 0x7ff) as i32;
    if exp_biased == 0 {
        return Err(WhiteoutProverError::InvalidParameters(
            "subnormal positive value in Rej1".into(),
        ));
    }
    let exp = exp_biased - 1023; // val = (1 + frac) * 2^exp
    let sig53 = (1u64 << 52) | (bits & ((1u64 << 52) - 1));
    // Shift left by 11 so sig64 is in [2^63, 2^64): val = sig64 * 2^{exp - 63}.
    let sig64 = sig53 << 11;
    let shift_signed = 63 - exp;
    if !(0..=180).contains(&shift_signed) {
        return Err(WhiteoutProverError::InvalidParameters(format!(
            "public scale exponent out of range: shift={shift_signed}"
        )));
    }
    Ok((sig64, shift_signed as u32))
}

/// Exact 128×64 -> Q64 scaled product: computes `floor(a * mant * 2^{64 - shift})`,
/// clamping at `128 * 2^64` (well above `MAX_EXP_NEG_X_Q64`) in constant time.
///
/// `shift` is a **public** parameter derived solely from `sigma`.
#[inline]
const fn scale_u128_to_q64_public_shift(a: u128, mant: u64, shift: u32) -> u128 {
    let a_lo = a as u64;
    let a_hi = (a >> 64) as u64;
    let m = mant as u128;
    let p_lo = (a_lo as u128) * m;
    let p_hi = (a_hi as u128) * m + (p_lo >> 64);
    // Exact 192-bit value is (p_hi << 64) | (p_lo & u64::MAX).
    // We want (value << 64) >> shift = value >> (shift - 64) when shift >= 64,
    // or value << (64 - shift) when shift < 64.
    let cap = 128u128 << 64;
    if shift >= 64 {
        let rshift = shift - 64;
        if rshift == 0 {
            let too_big = ct_ge_u128(p_hi, 1u128 << 64);
            let combined = (p_hi << 64) | (p_lo & (u64::MAX as u128));
            let over_cap = too_big | ct_ge_u128(combined, cap);
            ct_select_u128(over_cap, cap, combined)
        } else if rshift < 64 {
            let hi_overflow = ct_ge_u128(p_hi >> rshift, 1u128 << 64);
            let upper = (p_hi >> rshift) << 64;
            let mid = (p_hi & ((1u128 << rshift) - 1)) << (64 - rshift);
            let lower = (p_lo & (u64::MAX as u128)) >> rshift;
            let combined = upper | mid | lower;
            let over_cap = hi_overflow | ct_ge_u128(combined, cap);
            ct_select_u128(over_cap, cap, combined)
        } else if rshift < 192 {
            let s = rshift - 64;
            let combined = if s < 128 { p_hi >> s } else { 0 };
            let over_cap = ct_ge_u128(combined, cap);
            ct_select_u128(over_cap, cap, combined)
        } else {
            0
        }
    } else {
        let lshift = 64 - shift;
        let combined_base = (p_hi << 64) | (p_lo & (u64::MAX as u128));
        let hi_overflow = ct_ge_u128(p_hi, 1u128 << (64 - lshift));
        let shifted = combined_base << lshift;
        let over_cap = hi_overflow | ct_ge_u128(shifted, cap);
        ct_select_u128(over_cap, cap, shifted)
    }
}

/// Constant-time one-sided joint `Rej1` decision returning [`Rej1Outcome`].
///
/// Computes `dot_zv = <z_priv, shift_v>`, `norm_v_sq = ||shift_v||_2^2`,
/// `norm_z_sq = ||z_priv||_2^2`, and `max_abs_z = ||z_priv||_inf` in a single
/// parallel pass inside [`akita_constant_time::run_secret`], checks
/// `norm_z_sq <= h_priv` and `max_abs_z <= l_box`, and evaluates the exact
/// `Rej1` Bernoulli predicate:
///
/// ```text
/// u * M <= exp((-2 <z_priv, shift_v> + ||shift_v||_2^2) / (2 * sigma^2))
/// ```
///
/// where `M = exp(tau_rej / alpha + 1 / (2 * alpha^2))`, using constant-time
/// fixed-point arithmetic with zero secret branches.
///
/// # Errors
///
/// Returns [`WhiteoutProverError::InvalidParameters`] on length mismatch or
/// invalid public parameters (`sigma`, `alpha`, `tau_rej`), or
/// [`WhiteoutProverError::SecretPool`] if the secret-work pool fails to start.
#[allow(clippy::too_many_arguments)]
pub fn rej1_decide_with_stats_ct<R: RngCore + CryptoRng>(
    z_priv: &[i32],
    shift_v: &[i32],
    sigma: f64,
    alpha: f64,
    tau_rej: f64,
    h_priv: u128,
    l_box: u32,
    rng: &mut R,
) -> Result<Rej1Outcome, WhiteoutProverError> {
    if z_priv.len() != shift_v.len() {
        return Err(WhiteoutProverError::InvalidParameters(format!(
            "rej1 length mismatch: z_priv has {}, shift_v has {}",
            z_priv.len(),
            shift_v.len()
        )));
    }
    if !sigma.is_finite() || sigma <= 0.0 {
        return Err(WhiteoutProverError::InvalidParameters(format!(
            "rej1 sigma must be positive and finite, got {sigma}"
        )));
    }
    if !alpha.is_finite() || alpha <= 0.0 {
        return Err(WhiteoutProverError::InvalidParameters(format!(
            "rej1 alpha must be positive and finite, got {alpha}"
        )));
    }
    if !tau_rej.is_finite() || tau_rej <= 0.0 {
        return Err(WhiteoutProverError::InvalidParameters(format!(
            "rej1 tau_rej must be positive and finite, got {tau_rej}"
        )));
    }

    // Public fixed-point parameters computed solely from (sigma, alpha, tau_rej).
    let (inv_mant, inv_shift) = normalize_public_f64(1.0 / (2.0 * sigma * sigma))?;
    let ln_m = tau_rej / alpha + 1.0 / (2.0 * alpha * alpha);
    if !ln_m.is_finite() || ln_m < 0.0 || ln_m >= 64.0 {
        return Err(WhiteoutProverError::InvalidParameters(format!(
            "rej1 ln(M)={ln_m} out of supported range [0, 64)"
        )));
    }
    let ln_m_q64 = (ln_m * (ONE_Q64 as f64)).round() as i128;

    let mut seed = [0u8; 32];
    rng.fill_bytes(&mut seed);

    run_secret(move || {
        // Single parallel pass computing (dot_zv, norm_v_sq, norm_z_sq, max_abs_z).
        let fold_chunk = |(zs, vs): (&[i32], &[i32])| -> (i128, u128, u128, u32) {
            let mut dot = 0i128;
            let mut nv = 0u128;
            let mut nz = 0u128;
            let mut max_abs = 0u32;
            for (&z, &v) in zs.iter().zip(vs.iter()) {
                let z64 = i64::from(z);
                let v64 = i64::from(v);
                dot += i128::from(z64 * v64);
                nv += (v64 * v64) as u128;
                nz += (z64 * z64) as u128;
                max_abs = ct_max_u32(max_abs, z.unsigned_abs());
            }
            (dot, nv, nz, max_abs)
        };

        #[cfg(feature = "parallel")]
        let (dot_zv, norm_v_sq, norm_z_sq, max_abs_z) = z_priv
            .par_chunks(REJ1_CHUNK_LEN)
            .zip(shift_v.par_chunks(REJ1_CHUNK_LEN))
            .map(fold_chunk)
            .reduce(
                || (0i128, 0u128, 0u128, 0u32),
                |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2, ct_max_u32(a.3, b.3)),
            );

        #[cfg(not(feature = "parallel"))]
        let (dot_zv, norm_v_sq, norm_z_sq, max_abs_z) = fold_chunk((z_priv, shift_v));

        // Exponent negation: x = ln(M) + (2 <z, v> - ||v||_2^2) / (2 * sigma^2).
        // Accept with prob min(1, exp(-x)), i.e. 1 when x <= 0 else exp(-x).
        let num: i128 = (dot_zv << 1).wrapping_sub(norm_v_sq as i128);
        let num_neg = ((num >> 127) & 1) as u32;
        let num_abs = num.unsigned_abs();

        let ratio_abs_q64 = scale_u128_to_q64_public_shift(num_abs, inv_mant, inv_shift);
        // Signed ratio in Q64 (clamped in [-128*2^64, +128*2^64], safely inside i128).
        let ratio_pos = ratio_abs_q64 as i128;
        let ratio_signed =
            ct_select_u128(num_neg, ratio_pos.wrapping_neg() as u128, ratio_pos as u128) as i128;
        let x_signed_q64 = ln_m_q64.wrapping_add(ratio_signed);
        let x_is_neg = ((x_signed_q64 >> 127) & 1) as u32;
        let x_pos_q64 = ct_select_u128(x_is_neg, 0, x_signed_q64 as u128);

        let mut local_rng = ChaCha20Rng::from_seed(seed);
        let ber_ok = ber_exp_ct(x_pos_q64, &mut local_rng);
        let norm_ok = ct_le_u128(norm_z_sq, h_priv);
        let box_ok = ct_le_u32(max_abs_z, l_box);
        let accepted = (ber_ok & norm_ok & box_ok) != 0;

        Rej1Outcome {
            accepted,
            norm_z_sq,
            max_abs_z,
        }
    })
    .map_err(|err| WhiteoutProverError::SecretPool(err.to_string()))
}

/// Constant-time one-sided joint `Rej1` decision.
///
/// Convenience wrapper around [`rej1_decide_with_stats_ct`] returning only the
/// acceptance bit.
#[allow(clippy::too_many_arguments)]
pub fn rej1_decide_ct<R: RngCore + CryptoRng>(
    z_priv: &[i32],
    shift_v: &[i32],
    sigma: f64,
    alpha: f64,
    tau_rej: f64,
    h_priv: u128,
    l_box: u32,
    rng: &mut R,
) -> Result<bool, WhiteoutProverError> {
    rej1_decide_with_stats_ct(z_priv, shift_v, sigma, alpha, tau_rej, h_priv, l_box, rng)
        .map(|outcome| outcome.accepted)
}
