//! Precomputed Montgomery quotients for the x86 `i16` and `i32` transforms.
//!
//! For a constant `w` the quotient is `w * p^{-1} mod 2^k`, with `k` the lane
//! width. With it, the Montgomery product of any `x` by `w` is
//! `hi(x*w) - hi(lo(x*q) * p)`, which equals `mont_mul(x, w)` bit for bit.
//! The low-half product `lo(x*q)` no longer waits on `x*w`, and the `i32`
//! kernels need no `mullo`.

use crate::ntt::prime::{MontCoeff, NttPrime, PrimeWidth};

/// Quotients for the constant tables of `NttTwiddles`, entry for entry, plus
/// canonical `[0, p)` first-pass tables for table-driven `{0, 1}` forward NTTs.
#[derive(Debug, Clone, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct MontQuotients<W: PrimeWidth, const D: usize> {
    /// Quotients of `fwd_twiddles`.
    pub(crate) fwd: [W; D],
    /// Quotients of `inv_twiddles`.
    pub(crate) inv: [W; D],
    /// Quotients of `psi_pows`.
    pub(crate) psi: [W; D],
    /// Quotients of `psi_pows_r2`.
    pub(crate) psi_r2: [W; D],
    /// Quotients of `d_inv_psi_inv`.
    pub(crate) d_inv_psi_inv: [W; D],
    /// Canonical `[0, p)` values of `psi_pows` for quarter 0 of `{0, 1}` Pass 1.
    pub(crate) bit_psi: [W; D],
    /// Canonical `[0, p)` values of `inner * psi_pows` for quarter 1 of `{0, 1}` Pass 1.
    pub(crate) bit_inner_psi: [W; D],
    /// Canonical `[0, p)` values of `+/- outer * psi_pows` (negated in upper
    /// half) for quarter 2 of `{0, 1}` Pass 1.
    pub(crate) bit_outer_psi: [W; D],
    /// Canonical `[0, p)` values of `inner * outer * psi_pows` for quarter 3 of
    /// `{0, 1}` Pass 1.
    pub(crate) bit_inner_outer_psi: [W; D],
    /// Quotient of `d_inv`.
    pub(crate) d_inv: W,
}

impl<W: PrimeWidth, const D: usize> MontQuotients<W, D> {
    /// Derive the quotients of the Montgomery-form tables and the table-driven
    /// `{0, 1}` first-pass tables.
    pub(crate) fn compute(
        prime: NttPrime<W>,
        fwd_twiddles: &[MontCoeff<W>; D],
        inv_twiddles: &[MontCoeff<W>; D],
        psi_pows: &[MontCoeff<W>; D],
        psi_pows_r2: &[W; D],
        d_inv_psi_inv: &[MontCoeff<W>; D],
        d_inv: MontCoeff<W>,
    ) -> Self {
        let quotient = |value: W| value.wrapping_mul(prime.pinv);
        let p = prime.p.to_i64();
        let canonical = |c: MontCoeff<W>| W::from_i64(c.raw().to_i64().rem_euclid(p));
        let canonical_neg = |c: MontCoeff<W>| W::from_i64((-c.raw().to_i64()).rem_euclid(p));

        let bit_psi = psi_pows.map(canonical);
        let mut bit_inner_psi = [W::default(); D];
        let mut bit_outer_psi = [W::default(); D];
        let mut bit_inner_outer_psi = [W::default(); D];
        if D >= 4 {
            let len = D / 2;
            let half = D / 4;
            for j in 0..half {
                let outer0 = fwd_twiddles[len - 1 + j];
                let outer1 = fwd_twiddles[len - 1 + half + j];
                let inner = fwd_twiddles[half - 1 + j];

                let i0 = j;
                let i1 = j + half;
                let i2 = j + len;
                let i3 = j + len + half;

                bit_inner_psi[i0] = canonical(prime.mul(inner, psi_pows[i0]));
                bit_inner_psi[i1] = canonical(prime.mul(inner, psi_pows[i1]));
                bit_inner_psi[i2] = canonical(prime.mul(inner, psi_pows[i2]));
                bit_inner_psi[i3] = canonical(prime.mul(inner, psi_pows[i3]));

                let op0 = prime.mul(outer0, psi_pows[i0]);
                let op1 = prime.mul(outer1, psi_pows[i1]);
                let op2 = prime.mul(outer0, psi_pows[i2]);
                let op3 = prime.mul(outer1, psi_pows[i3]);

                bit_outer_psi[i0] = canonical(op0);
                bit_outer_psi[i1] = canonical(op1);
                bit_outer_psi[i2] = canonical_neg(op2);
                bit_outer_psi[i3] = canonical_neg(op3);

                bit_inner_outer_psi[i0] = canonical(prime.mul(inner, op0));
                bit_inner_outer_psi[i1] = canonical(prime.mul(inner, op1));
                bit_inner_outer_psi[i2] = canonical(prime.mul(inner, op2));
                bit_inner_outer_psi[i3] = canonical(prime.mul(inner, op3));
            }
        }
        Self {
            fwd: fwd_twiddles.map(|w| quotient(w.raw())),
            inv: inv_twiddles.map(|w| quotient(w.raw())),
            psi: psi_pows.map(|w| quotient(w.raw())),
            psi_r2: psi_pows_r2.map(quotient),
            d_inv_psi_inv: d_inv_psi_inv.map(|w| quotient(w.raw())),
            bit_psi,
            bit_inner_psi,
            bit_outer_psi,
            bit_inner_outer_psi,
            d_inv: quotient(d_inv.raw()),
        }
    }
}
