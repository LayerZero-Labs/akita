//! Signed accumulator reduction helpers.
//!
//! Shared across Akita's CPU sumcheck kernels.

use jolt_field::{Field, Unreduced};

#[inline]
/// Reduce separated positive and negative unreduced accumulators into one field
/// element.
pub(crate) fn reduce_signed_accum<E: Field + Unreduced>(
    pos: E::SmallProduct,
    neg: E::SmallProduct,
) -> E {
    E::reduce_small_product(pos) - E::reduce_small_product(neg)
}
