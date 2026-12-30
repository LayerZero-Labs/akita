use super::{CyclotomicRing, Field, CHALLENGE_RING_DIM};
use crate::secret::wipe_fields;

pub(super) struct SecretRing<F: Field>(pub CyclotomicRing<F, CHALLENGE_RING_DIM>);

impl<F: Field> Drop for SecretRing<F> {
    fn drop(&mut self) {
        wipe_fields(self.0.coefficients_mut());
    }
}

pub(crate) struct SecretRings<F: Field>(pub(crate) Vec<CyclotomicRing<F, CHALLENGE_RING_DIM>>);

impl<F: Field> Drop for SecretRings<F> {
    fn drop(&mut self) {
        for ring in &mut self.0 {
            wipe_fields(ring.coefficients_mut());
        }
    }
}
