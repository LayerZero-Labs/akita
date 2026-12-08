use akita_algebra::Field;
use core::marker::PhantomData;
use core::ops::{Deref, DerefMut};
use core::sync::atomic::{compiler_fence, Ordering};

/// Lift a signed word without branching on its sign.
pub(crate) fn field_from_i64_ct<F: Field>(value: i64) -> F {
    let biased = (value as u64) ^ (1 << 63);
    F::from_u64(biased) - F::from_u64(1 << 63)
}

pub(crate) fn wipe_fields<F: Field>(values: &mut [F]) {
    for value in values {
        // SAFETY: the reference covers a uniquely borrowed, initialized F.
        unsafe { core::ptr::write_volatile(value, F::zero()) };
    }
    compiler_fence(Ordering::SeqCst);
}

pub(crate) struct SecretFields<F: Field, B: AsMut<[F]>>(B, PhantomData<F>);

impl<F: Field, B: AsMut<[F]>> SecretFields<F, B> {
    pub(crate) fn new(buffer: B) -> Self {
        Self(buffer, PhantomData)
    }
}

impl<F: Field, B: AsMut<[F]>> Deref for SecretFields<F, B> {
    type Target = B;

    fn deref(&self) -> &B {
        &self.0
    }
}

impl<F: Field, B: AsMut<[F]>> DerefMut for SecretFields<F, B> {
    fn deref_mut(&mut self) -> &mut B {
        &mut self.0
    }
}

impl<F: Field, B: AsMut<[F]>> Drop for SecretFields<F, B> {
    fn drop(&mut self) {
        wipe_fields(self.0.as_mut());
    }
}
