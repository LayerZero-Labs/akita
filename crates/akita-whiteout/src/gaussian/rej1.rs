use super::exp_ct::BER_EXP_COIN_BYTES;
use super::fixed::{add, ct_le_u32, ct_max_u32, ln_m_q192, select, sub, ExactInvTwoSigmaSq};
use super::*;
use zeroize::Zeroizing;

/// Default Rayon chunk size for parallel `Rej1` inner-product/norm pass.
#[cfg(feature = "parallel")]
const REJ1_CHUNK_LEN: usize = 1 << 15;

/// Decision and exact candidate norms from [`rej1_decide_with_stats_ct`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rej1Outcome {
    /// Whether the candidate response was accepted by `Rej1` and the public region `B`.
    pub accepted: bool,
    /// Exact squared Euclidean norm `||z_priv||_2^2`.
    pub norm_z_sq: u128,
    /// Exact infinity norm `max_i |z_priv[i]|`.
    pub max_abs_z: u32,
}

/// Constant-time one-sided joint `Rej1` decision returning [`Rej1Outcome`].
///
/// Computes `dot_zv = <z_priv, shift_v>`, `norm_v_sq = ||shift_v||_2^2`,
/// `norm_z_sq = ||z_priv||_2^2`, and `max_abs_z = ||z_priv||_inf` in a single
/// parallel pass inside [`akita_constant_time::run_secret`], checks
/// `norm_z_sq <= h_priv` and `max_abs_z <= l_box`, and approximates the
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
    let inv = ExactInvTwoSigmaSq::from_f64(sigma)?;
    let ln_m = ln_m_q192(alpha, tau_rej)?;
    let mut seed = Zeroizing::new([0u8; 32]);
    rng.fill_bytes(&mut *seed);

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

        let ratio_abs = inv.scale_q192(num_abs);
        let (minus, under) = sub(ln_m, ratio_abs);
        let x = select(
            u64::from(num_neg),
            select(under, [0; 4], minus),
            add(ln_m, ratio_abs),
        );

        let mut local_rng = SecretRng::from_seed(&seed);
        let mut coins = Zeroizing::new([0; BER_EXP_COIN_BYTES]);
        local_rng.fill_bytes(&mut *coins);
        let ber_ok = ber_exp_ct(x, &coins) as u32;
        let norm_ok = 1 ^ h_priv.overflowing_sub(norm_z_sq).1 as u32;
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
