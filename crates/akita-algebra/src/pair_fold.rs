//! The fold of a sumcheck table's pairs at a challenge.
//!
//! Binding one variable of a multilinear table maps each pair of cells
//! `(even, odd)` to `even + r·(odd − even)`. [`PairFold`] is that map for one
//! challenge `r`, for a single pair and over a slice of pairs.
//!
//! Over the 128-bit field `p = 2^128 − 0x6a23801f` it uses a kernel of its
//! own, because [`Fold::fold_one`]'s subtraction, product and addition each
//! reduce there:
//!
//! - on x86-64 hosts with AVX-512IFMA, [`PairFold::fold_pairs`] folds eight
//!   pairs at once in radix `2^52`;
//! - elsewhere (scalar, AVX2, NEON hosts), and for single pairs and slice
//!   tails, it computes `(1 − r)·even + r·odd` as two unreduced products and
//!   one reduction.
//!
//! Over `Ext2<Fp64>` (`p = 2^64 − 59`) on AVX-512IFMA hosts,
//! [`PairFold::fold_pairs`] folds eight pairs at once through the fold
//! matrix of the challenge, and single pairs and slice tails keep
//! [`Fold::fold_one`].
//!
//! Every other field keeps [`Fold::fold_one`]. Every path returns the
//! canonical element, so the result does not depend on the host.
//!
//! [`pair_product_sums`] gathers the product sums a round reads from the
//! pairs of two bound tables `w` and `l`: `Σ l_even·w_even`, `Σ Δl·Δw` and,
//! optionally, `Σ w_even²` and `Σ Δw²`. Over Fp128 and `Ext2<Fp64>` on
//! AVX-512IFMA hosts it multiplies eight pairs at once in radix `2^52` and
//! adds the products unreduced, reducing each sum once; slice tails, other
//! hosts and other fields add [`Unreduced`] products. Every path returns the
//! canonical sums.

use core::any::TypeId;
#[cfg(target_arch = "x86_64")]
use jolt_field::Prime64Offset59;
use jolt_field::{Fold, Prime128Offset6A23801F, Unreduced};

mod sums;
#[cfg(target_arch = "x86_64")]
mod x86;

pub use sums::{pair_product_sums, PairProductSums};

type Fp128 = Prime128Offset6A23801F;
#[cfg(target_arch = "x86_64")]
type Ext2Fp64 = jolt_field::Ext2<Prime64Offset59>;

/// The fold of pairs at one challenge `r`: `even + r·(odd − even)`.
#[derive(Clone, Copy)]
pub struct PairFold<E: Fold> {
    ctx: E::Ctx,
    kernel: Kernel,
}

#[derive(Clone, Copy)]
enum Kernel {
    /// [`Fold::fold_one`].
    Generic,
    /// The Fp128 fold `(1 − r)·even + r·odd`, with the IFMA52 challenge
    /// when the host runs the vector kernel.
    Fp128 {
        low: Fp128,
        high: Fp128,
        #[cfg(target_arch = "x86_64")]
        ifma: Option<x86::Challenge>,
    },
    /// The IFMA52 `Ext2<Fp64>` fold on hosts that run it; single pairs and
    /// slice tails keep [`Fold::fold_one`].
    #[cfg(target_arch = "x86_64")]
    Ext2Fp64(x86::Ext2Fp64Matrix),
}

impl<E: Fold + 'static> PairFold<E> {
    /// The fold at `challenge`.
    #[must_use]
    pub fn new(challenge: E) -> Self {
        let kernel = match as_fp128(&challenge) {
            Some(&high) => Kernel::Fp128 {
                low: <Fp128 as jolt_field::One>::one() - high,
                high,
                #[cfg(target_arch = "x86_64")]
                ifma: ifma_enabled().then(|| x86::Challenge::new(high)),
            },
            None => Self::ext2_fp64_kernel(&challenge),
        };
        Self {
            ctx: E::precompute(challenge),
            kernel,
        }
    }

    /// The IFMA52 kernel of an `Ext2<Fp64>` challenge on hosts that run it,
    /// with its [`x86::Ext2Fp64Matrix`], and [`Kernel::Generic`] otherwise.
    /// jolt's `Fold::precompute` holds the same matrix (`FoldMatrixFp64`),
    /// in a field this crate cannot read.
    fn ext2_fp64_kernel(challenge: &E) -> Kernel {
        #[cfg(target_arch = "x86_64")]
        if let Some(&r) = (challenge as &dyn core::any::Any).downcast_ref::<Ext2Fp64>() {
            if ifma_enabled() {
                let zero = <Prime64Offset59 as jolt_field::Zero>::zero();
                let one = <Prime64Offset59 as jolt_field::One>::one();
                let nr_r1 = (r * Ext2Fp64::new(zero, one)).coeffs[0];
                let [r0, r1] = r.coeffs.map(|coeff| coeff.to_limbs());
                return Kernel::Ext2Fp64(x86::Ext2Fp64Matrix::new([
                    [r0, nr_r1.to_limbs()],
                    [r1, r0],
                ]));
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = challenge;
        Kernel::Generic
    }

    /// `even + r·(odd − even)`.
    #[inline(always)]
    pub fn fold(&self, even: E, odd: E) -> E {
        match self.kernel {
            Kernel::Generic => E::fold_one(&self.ctx, even, odd),
            #[cfg(target_arch = "x86_64")]
            Kernel::Ext2Fp64(_) => E::fold_one(&self.ctx, even, odd),
            Kernel::Fp128 { low, high, .. } => {
                let (Some(&even), Some(&odd)) = (as_fp128(&even), as_fp128(&odd)) else {
                    unreachable!("the Fp128 kernel folds Fp128 pairs")
                };
                downcast(fp128_fold(low, high, even, odd))
            }
        }
    }

    /// `out[i]` is the fold of `input[2i]` and `input[2i + 1]`.
    ///
    /// # Panics
    ///
    /// Panics when `input` holds fewer than `2 * out.len()` cells.
    #[inline]
    pub fn fold_pairs(&self, input: &[E], out: &mut [E]) {
        let input = &input[..2 * out.len()];
        match self.kernel {
            Kernel::Generic => {
                for (slot, pair) in out.iter_mut().zip(input.chunks_exact(2)) {
                    *slot = E::fold_one(&self.ctx, pair[0], pair[1]);
                }
            }
            #[cfg(target_arch = "x86_64")]
            Kernel::Ext2Fp64(matrix) => {
                let (Some(fp_input), Some(fp_out)) = (
                    as_slice::<E, Ext2Fp64>(input),
                    as_slice_mut::<E, Ext2Fp64>(out),
                ) else {
                    unreachable!("the Ext2<Fp64> kernel folds Ext2<Fp64> pairs")
                };
                // SAFETY: the kernel exists only on hosts that run AVX-512F,
                // AVX-512DQ and AVX-512IFMA ([`ifma_enabled`]), and the
                // reslice above gives `input.len() == 2 * out.len()`.
                let left = unsafe { x86::fold_pairs_ext2_fp64(&matrix, fp_input, fp_out) }.len();
                let done = out.len() - left;
                for (slot, pair) in out[done..]
                    .iter_mut()
                    .zip(input[2 * done..].chunks_exact(2))
                {
                    *slot = E::fold_one(&self.ctx, pair[0], pair[1]);
                }
            }
            Kernel::Fp128 {
                low,
                high,
                #[cfg(target_arch = "x86_64")]
                ifma,
            } => {
                let (Some(input), Some(out)) =
                    (as_slice::<E, Fp128>(input), as_slice_mut::<E, Fp128>(out))
                else {
                    unreachable!("the Fp128 kernel folds Fp128 pairs")
                };
                #[cfg(target_arch = "x86_64")]
                let left = match ifma {
                    // SAFETY: `ifma` exists only on hosts that run AVX-512F,
                    // AVX-512DQ and AVX-512IFMA ([`ifma_enabled`]), and the
                    // reslice above gives `input.len() == 2 * out.len()`.
                    Some(challenge) => unsafe { x86::fold_pairs(&challenge, input, out) }.len(),
                    None => out.len(),
                };
                #[cfg(not(target_arch = "x86_64"))]
                let left = out.len();
                let done = out.len() - left;
                for (slot, pair) in out[done..]
                    .iter_mut()
                    .zip(input[2 * done..].chunks_exact(2))
                {
                    *slot = fp128_fold(low, high, pair[0], pair[1]);
                }
            }
        }
    }
}

/// Whether [`PairFold`] runs the IFMA52 kernel: the host runs it and x86
/// SIMD is not switched off ([`crate::ntt::ifma52::ifma52_enabled`]), read
/// once per process.
#[cfg(target_arch = "x86_64")]
fn ifma_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(crate::ntt::ifma52::ifma52_enabled)
}

/// `low·even + high·odd` with one reduction.
#[inline(always)]
fn fp128_fold(low: Fp128, high: Fp128, even: Fp128, odd: Fp128) -> Fp128 {
    Fp128::reduce_product(low.mul_unreduced(even) + high.mul_unreduced(odd))
}

#[inline(always)]
fn as_fp128<E: 'static>(value: &E) -> Option<&Fp128> {
    (value as &dyn core::any::Any).downcast_ref()
}

/// `value` as an `E`, which is `T`.
#[inline(always)]
fn downcast<T: 'static, E: 'static>(value: T) -> E {
    let mut value = Some(value);
    let Some(value) = (&mut value as &mut dyn core::any::Any)
        .downcast_mut::<Option<E>>()
        .and_then(Option::take)
    else {
        unreachable!("a field kernel returns its own field")
    };
    value
}

/// `values` as a slice of `T` when `E` is `T`.
#[inline(always)]
fn as_slice<E: 'static, T: 'static>(values: &[E]) -> Option<&[T]> {
    (TypeId::of::<E>() == TypeId::of::<T>()).then(|| {
        // SAFETY: `E` is `T`, so the cast changes no layout.
        unsafe { core::slice::from_raw_parts(values.as_ptr().cast(), values.len()) }
    })
}

/// `values` as a mutable slice of `T` when `E` is `T`.
#[inline(always)]
fn as_slice_mut<E: 'static, T: 'static>(values: &mut [E]) -> Option<&mut [T]> {
    (TypeId::of::<E>() == TypeId::of::<T>()).then(|| {
        // SAFETY: `E` is `T`, so the cast changes no layout.
        unsafe { core::slice::from_raw_parts_mut(values.as_mut_ptr().cast(), values.len()) }
    })
}

#[cfg(test)]
#[path = "pair_fold_tests.rs"]
mod tests;
