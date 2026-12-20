//! Barrett-form twiddle tables for the NEON transforms.
//!
//! A constant `w` is stored as its centered plain residue (`|w| <= p/2`, not
//! in Montgomery form) together with the quotient
//! `w' = round(w * 2^(R_LOG - 1) / p)`. The NEON kernels multiply by such a
//! constant with `sqrdmulh`, `mul` and `mls`; see `barrett_mul_4x_i32`. A
//! plain multiplier preserves the Montgomery scaling of the other operand.

use crate::ntt::prime::{MontCoeff, NttPrime, PrimeWidth};

/// One constant multiplier with its Barrett quotient.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct BarrettConstant<W: PrimeWidth> {
    pub(crate) value: W,
    pub(crate) quotient: W,
}

impl<W: PrimeWidth> BarrettConstant<W> {
    /// The constant for `value` modulo `p`, given by any representative.
    ///
    /// With `p < 2^31`, a centered value shifted by `R_LOG <= 32` bits stays
    /// below `2^62`.
    pub(crate) fn new(value: i64, p: i64) -> Self {
        let value = value.rem_euclid(p);
        let value = if value > p / 2 { value - p } else { value };
        // round(value * 2^(R_LOG - 1) / p) = floor((2 * value * 2^(R_LOG - 1) + p) / 2p).
        let quotient = ((value << W::R_LOG) + p).div_euclid(2 * p);
        Self {
            value: W::from_i64(value),
            quotient: W::from_i64(quotient),
        }
    }
}

/// `D` constant multipliers with their Barrett quotients, stored as two
/// parallel arrays so four consecutive entries load as one vector each.
#[derive(Debug, Clone, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct BarrettTable<W: PrimeWidth, const D: usize> {
    pub(crate) values: [W; D],
    pub(crate) quotients: [W; D],
}

impl<W: PrimeWidth, const D: usize> BarrettTable<W, D> {
    /// The table whose entry `i` is `entry(i)` modulo `p`, given by any
    /// representative.
    pub(crate) fn from_fn(p: i64, entry: impl Fn(usize) -> i64) -> Self {
        let mut table = Self {
            values: [W::default(); D],
            quotients: [W::default(); D],
        };
        for i in 0..D {
            let constant = BarrettConstant::new(entry(i), p);
            table.values[i] = constant.value;
            table.quotients[i] = constant.quotient;
        }
        table
    }
}

/// Barrett-form tables consumed by the NEON transforms.
///
/// Only `i32` builds these (see `PrimeWidth::NeonTables`); the type is `pub`
/// because it names that public associated type.
#[derive(Debug, Clone, PartialEq, Eq)]
#[repr(C)]
pub struct BarrettTwiddles<W: PrimeWidth, const D: usize> {
    /// Forward stage twiddles, packed like `NttTwiddles::fwd_twiddles`.
    pub(crate) fwd: BarrettTable<W, D>,
    /// Inverse stage twiddles, packed like `NttTwiddles::inv_twiddles`.
    pub(crate) inv: BarrettTable<W, D>,
    /// First negacyclic forward stage with the `psi^i` twist folded in.
    /// Entry `j < D/2` is `psi^j`, and entry `D/2 + j` is `psi^j * w_j`,
    /// where `w_j` is the stage-`D/2` forward twiddle.
    pub(crate) twist: BarrettTable<W, D>,
    /// `twist` scaled by `R`, for plain-integer inputs such as signed
    /// digits. The first stage then also enters Montgomery form.
    pub(crate) twist_digits: BarrettTable<W, D>,
    /// First cyclic forward stage for plain-integer inputs: entry `j < D/2`
    /// is `R`, and entry `D/2 + j` is `R * w_j`. The first stage then also
    /// enters Montgomery form.
    pub(crate) cyclic_digits: BarrettTable<W, D>,
    /// Last negacyclic inverse stage scaling: entry `i` is `D^{-1} psi^{-i}`.
    pub(crate) untwist: BarrettTable<W, D>,
    /// `psi^{D/2}`, a square root of `-1`.
    pub(crate) quarter_root: BarrettConstant<W>,
    /// `D^{-1}`, the last cyclic inverse stage scaling.
    pub(crate) d_inv: BarrettConstant<W>,
    /// Canonical `[0, p)` values of `psi_pows` for quarter 0 of `{0, 1}` Pass 1.
    pub(crate) bit_psi: [W; D],
    /// Canonical `[0, p)` signed values of `+/- inner * psi_pows` for quarter 1
    /// of `{0, 1}` Pass 1 (quarters 1 and 3 pre-negated modulo `p`).
    pub(crate) bit_inner_psi: [W; D],
    /// Canonical `[0, p)` signed values of `+/- outer * psi_pows` for quarter 2
    /// of `{0, 1}` Pass 1 (upper half pre-negated modulo `p`).
    pub(crate) bit_outer_psi: [W; D],
    /// Canonical `[0, p)` signed values of `+/- inner * outer * psi_pows` for
    /// quarter 3 of `{0, 1}` Pass 1 (quarters 1 and 2 pre-negated modulo `p`).
    pub(crate) bit_inner_outer_psi: [W; D],
}

impl<W: PrimeWidth, const D: usize> BarrettTwiddles<W, D> {
    /// Derive the Barrett tables from the Montgomery-form tables.
    pub(crate) fn compute(
        prime: NttPrime<W>,
        fwd_twiddles: &[MontCoeff<W>; D],
        inv_twiddles: &[MontCoeff<W>; D],
        psi_pows: &[MontCoeff<W>; D],
        d_inv_psi_inv: &[MontCoeff<W>; D],
        d_inv: MontCoeff<W>,
    ) -> Self {
        // With p < 2^31, a product of two residues stays below 2^62.
        let p = prime.p.to_i64();
        let plain = |value: MontCoeff<W>| prime.to_canonical(value).to_i64();
        let constant = |value: i64| BarrettConstant::new(value, p);
        let table = |entry: &dyn Fn(usize) -> i64| BarrettTable::from_fn(p, entry);

        let half = D / 2;
        let r = (1i64 << W::R_LOG) % p;
        let stage_twiddle = |j: usize| plain(fwd_twiddles[half - 1 + j]);
        let twist_entry = |i: usize| {
            if i < half {
                plain(psi_pows[i])
            } else if half == 0 {
                1
            } else {
                let j = i - half;
                plain(psi_pows[j]) * stage_twiddle(j) % p
            }
        };
        let cyclic_digits_entry = |i: usize| {
            if i < half || half == 0 {
                r
            } else {
                stage_twiddle(i - half) * r % p
            }
        };

        let canonical = |c: MontCoeff<W>| W::from_i64(c.raw().to_i64().rem_euclid(p));
        let canonical_neg = |c: MontCoeff<W>| W::from_i64((-c.raw().to_i64()).rem_euclid(p));
        let bit_psi = psi_pows.map(canonical);
        let mut bit_inner_psi = [W::default(); D];
        let mut bit_outer_psi = [W::default(); D];
        let mut bit_inner_outer_psi = [W::default(); D];
        if D >= 4 {
            let len = D / 2;
            let quarter = D / 4;
            for j in 0..quarter {
                let outer0 = fwd_twiddles[len - 1 + j];
                let outer1 = fwd_twiddles[len - 1 + quarter + j];
                let inner = fwd_twiddles[quarter - 1 + j];

                let i0 = j;
                let i1 = j + quarter;
                let i2 = j + len;
                let i3 = j + len + quarter;

                bit_inner_psi[i0] = canonical(prime.mul(inner, psi_pows[i0]));
                bit_inner_psi[i1] = canonical_neg(prime.mul(inner, psi_pows[i1]));
                bit_inner_psi[i2] = canonical(prime.mul(inner, psi_pows[i2]));
                bit_inner_psi[i3] = canonical_neg(prime.mul(inner, psi_pows[i3]));

                let op0 = prime.mul(outer0, psi_pows[i0]);
                let op1 = prime.mul(outer1, psi_pows[i1]);
                let op2 = prime.mul(outer0, psi_pows[i2]);
                let op3 = prime.mul(outer1, psi_pows[i3]);

                bit_outer_psi[i0] = canonical(op0);
                bit_outer_psi[i1] = canonical(op1);
                bit_outer_psi[i2] = canonical_neg(op2);
                bit_outer_psi[i3] = canonical_neg(op3);

                bit_inner_outer_psi[i0] = canonical(prime.mul(inner, op0));
                bit_inner_outer_psi[i1] = canonical_neg(prime.mul(inner, op1));
                bit_inner_outer_psi[i2] = canonical_neg(prime.mul(inner, op2));
                bit_inner_outer_psi[i3] = canonical(prime.mul(inner, op3));
            }
        }

        Self {
            fwd: table(&|i| plain(fwd_twiddles[i])),
            inv: table(&|i| plain(inv_twiddles[i])),
            twist: table(&twist_entry),
            twist_digits: table(&|i| twist_entry(i) * r % p),
            cyclic_digits: table(&cyclic_digits_entry),
            untwist: table(&|i| plain(d_inv_psi_inv[i])),
            quarter_root: constant(if D >= 2 { plain(psi_pows[half]) } else { 1 }),
            d_inv: constant(plain(d_inv)),
            bit_psi,
            bit_inner_psi,
            bit_outer_psi,
            bit_inner_outer_psi,
        }
    }
}
