//! Dense polynomial storage, optionally omitting a zero suffix.
//!
//! [`DensePoly`] stores dense coefficients and exposes opening/tensor views.
//! Commitment representations are selected through `CommitmentSource`.

mod kernels;
mod ops;
mod poly;
#[cfg(test)]
mod tests;
mod views;

pub use poly::DensePoly;

#[cfg(test)]
pub(crate) use kernels::dense_coefficient_packing_partials_with_device;
pub(crate) use kernels::{dense_coefficient_packing_partials, seam_packing_partials};
