//! The product sums of two tables' pairs, which a round of a sumcheck
//! over `w·l` and `w²` terms gathers from each bound level.
//!
//! Over Fp128 and `Ext2<Fp64>` on AVX-512IFMA hosts, [`pair_product_sums`]
//! multiplies eight pairs at once in radix `2^52` and adds the products
//! without reducing them: each sum keeps one 64-bit column per limb weight
//! and lane, moves its columns to `u128` totals every few hundred pairs, and
//! reduces once. Slice tails and other hosts and fields add
//! [`Unreduced`] products and reduce each sum once. Every path returns the
//! canonical sums, so the result does not depend on the host.

#[cfg(target_arch = "x86_64")]
use super::{as_slice, downcast, ifma_enabled, x86, Ext2Fp64, Fp128};
use jolt_field::{Field, Unreduced, Zero};

/// Product sums over the pairs of two tables `w` and `l`, where pair `i` is
/// cells `2i` (even) and `2i + 1` (odd) and `Δ` is `odd − even`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PairProductSums<E> {
    /// `Σ l_even·w_even`.
    pub constant: E,
    /// `Σ Δl·Δw`.
    pub slope: E,
    /// `Σ w_even²`, or zero without squares.
    pub square: E,
    /// `Σ Δw²`, or zero without squares.
    pub slope_square: E,
}

/// The [`PairProductSums`] of the pairs of `w` and `l`, with the squares of
/// `w` when `squares` is set.
///
/// # Panics
///
/// Panics when `w` and `l` differ in length or hold an odd count of cells.
#[must_use]
pub fn pair_product_sums<E: Field + Unreduced + 'static>(
    w: &[E],
    l: &[E],
    squares: bool,
) -> PairProductSums<E> {
    assert!(
        w.len() == l.len() && w.len().is_multiple_of(2),
        "pair sums need two tables of the same even length"
    );
    let (vector, done) = vector_sums(w, l, squares);
    let tail = scalar_sums(&w[done..], &l[done..], squares);
    PairProductSums {
        constant: vector.constant + tail.constant,
        slope: vector.slope + tail.slope,
        square: vector.square + tail.square,
        slope_square: vector.slope_square + tail.slope_square,
    }
}

/// The sums of the cells the IFMA52 kernel covers, and their count: zero
/// cells where it does not run.
fn vector_sums<E: Field + 'static>(w: &[E], l: &[E], squares: bool) -> (PairProductSums<E>, usize) {
    let none = (zero_sums(), 0);
    let done = w.len() / 16 * 16;
    #[cfg(target_arch = "x86_64")]
    if done > 0 && ifma_enabled() {
        if let (Some(w), Some(l)) = (as_slice::<E, Fp128>(w), as_slice::<E, Fp128>(l)) {
            // SAFETY: `ifma_enabled` checked AVX-512F, AVX-512DQ and
            // AVX-512IFMA.
            let totals = unsafe {
                if squares {
                    x86::fp128_pair_sums::<true>(w, l)
                } else {
                    x86::fp128_pair_sums::<false>(w, l)
                }
            };
            return (from_array(totals.map(fp128_from_columns)), done);
        }
        if let (Some(w), Some(l)) = (as_slice::<E, Ext2Fp64>(w), as_slice::<E, Ext2Fp64>(l)) {
            // SAFETY: as above.
            let totals = unsafe {
                if squares {
                    x86::ext2_fp64_pair_sums::<true>(w, l)
                } else {
                    x86::ext2_fp64_pair_sums::<false>(w, l)
                }
            };
            return (from_array(totals.map(ext2_fp64_from_columns)), done);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (l, squares, done);
    none
}

fn zero_sums<E: Field>() -> PairProductSums<E> {
    PairProductSums {
        constant: E::zero(),
        slope: E::zero(),
        square: E::zero(),
        slope_square: E::zero(),
    }
}

/// `[constant, slope, square, slope_square]` of field `T` as sums over `E`,
/// which is `T`.
#[cfg(target_arch = "x86_64")]
fn from_array<T: 'static, E: 'static>(sums: [T; 4]) -> PairProductSums<E> {
    let [constant, slope, square, slope_square] = sums.map(downcast::<T, E>);
    PairProductSums {
        constant,
        slope,
        square,
        slope_square,
    }
}

/// The sums of `w` and `l` through [`Unreduced`] products, one reduction
/// per sum.
pub(super) fn scalar_sums<E: Field + Unreduced>(
    w: &[E],
    l: &[E],
    squares: bool,
) -> PairProductSums<E> {
    let mut sums = [E::Product::zero(); 4];
    for (w, l) in w.chunks_exact(2).zip(l.chunks_exact(2)) {
        let dw = w[1] - w[0];
        sums[0] += l[0].mul_unreduced(w[0]);
        sums[1] += (l[1] - l[0]).mul_unreduced(dw);
        if squares {
            sums[2] += w[0].mul_unreduced(w[0]);
            sums[3] += dw.mul_unreduced(dw);
        }
    }
    let [constant, slope, square, slope_square] = sums.map(E::reduce_product);
    PairProductSums {
        constant,
        slope,
        square,
        slope_square,
    }
}

/// `Σ columns[k]·2^(52 k)` as little-endian 64-bit limbs.
///
/// The value is a sum of products: for `n` products of two canonical
/// elements below `2^b`, it is below `n·2^(2b)`, within the limbs the
/// callers give.
#[cfg(target_arch = "x86_64")]
fn from_radix52<const N: usize, const L: usize>(columns: [u128; N]) -> [u64; L] {
    let mut limbs = [0u64; L];
    for (k, column) in columns.into_iter().enumerate() {
        let (index, shift) = ((52 * k) / 64, (52 * k) % 64);
        // `column·2^shift` as three limbs from `index`.
        let parts = if shift == 0 {
            [column as u64, (column >> 64) as u64, 0]
        } else {
            [
                (column as u64) << shift,
                (column >> (64 - shift)) as u64,
                (column >> (128 - shift)) as u64,
            ]
        };
        let mut carry = 0u128;
        for (limb, part) in limbs[index..]
            .iter_mut()
            .zip(parts.into_iter().chain([0; L]))
        {
            let sum = u128::from(*limb) + u128::from(part) + carry;
            *limb = sum as u64;
            carry = sum >> 64;
        }
        debug_assert_eq!(carry, 0);
    }
    limbs
}

/// The Fp128 value of radix-`2^52` column totals.
#[cfg(target_arch = "x86_64")]
fn fp128_from_columns(columns: [u128; 5]) -> Fp128 {
    let [l0, l1, l2, l3, l4, l5] = from_radix52::<5, 6>(columns);
    debug_assert_eq!(l5, 0);
    Fp128::reduce_product(jolt_field::Fp128ProductAccum([
        l0.into(),
        l1.into(),
        l2.into(),
        u128::from(l3) | (u128::from(l4) << 64),
    ]))
}

/// The `Ext2<Fp64>` value of the column totals of its base products
/// `[x0·y0, x1·y1, x0·y1 + x1·y0]`: `x0·y0 + NR·x1·y1 + (x0·y1 + x1·y0)·u`.
#[cfg(target_arch = "x86_64")]
fn ext2_fp64_from_columns(products: [[u128; 3]; 3]) -> Ext2Fp64 {
    use jolt_field::{One, Prime64Offset59};
    let [real, nr, cross] = products.map(|columns| {
        let [l0, l1, l2, l3] = from_radix52::<3, 4>(columns);
        debug_assert_eq!(l3, 0);
        Prime64Offset59::reduce_product(jolt_field::Fp64ProductAccum([
            l0.into(),
            u128::from(l1) | (u128::from(l2) << 64),
        ]))
    });
    let zero = Prime64Offset59::zero();
    // `u·(nr·u) = NR·nr`.
    Ext2Fp64::new(real, cross)
        + Ext2Fp64::new(zero, nr) * Ext2Fp64::new(zero, Prime64Offset59::one())
}
