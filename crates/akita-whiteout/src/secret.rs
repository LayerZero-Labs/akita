use akita_algebra::Field;
use core::marker::PhantomData;
use core::ops::{Deref, DerefMut};
use core::sync::atomic::{compiler_fence, Ordering};
use jolt_field::Zero;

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

/// Delayed products of field weights and signed integers in [-2^BITS, 2^BITS).
/// The field type is public and fixed at monomorphization. The Fp128 path
/// multiplies the biased integer and subtracts the bias once per accumulator.
pub(crate) struct SmallSignedDot<F: Field, const BITS: u32> {
    limbs: <crate::backend::WhiteoutField as jolt_field::Unreduced>::SmallProduct,
    weight_sum: F,
    reduced: F,
}

impl<F: Field + 'static, const BITS: u32> SmallSignedDot<F, BITS> {
    pub(crate) fn new() -> Self {
        Self {
            limbs: jolt_field::Fp128MulU64Accum::zero(),
            weight_sum: F::zero(),
            reduced: F::zero(),
        }
    }

    #[inline]
    pub(crate) fn add(&mut self, signed: i64, weight: F) {
        use jolt_field::Unreduced;
        if let Some(&w) =
            (&weight as &dyn core::any::Any).downcast_ref::<crate::backend::WhiteoutField>()
        {
            let biased = (signed as u64).wrapping_add(1 << BITS);
            self.limbs += w.mul_u64_unreduced(biased);
            self.weight_sum += weight;
        } else {
            self.reduced = field_from_i64_ct::<F>(signed).mul_add(weight, self.reduced);
        }
    }

    pub(crate) fn reduce(self) -> F {
        use jolt_field::Unreduced;
        let value = crate::backend::WhiteoutField::reduce_small_product(self.limbs);
        if let Some(&v) = (&value as &dyn core::any::Any).downcast_ref::<F>() {
            v - F::from_u64(1 << BITS) * self.weight_sum
        } else {
            self.reduced
        }
    }
}

impl<F: Field, const BITS: u32> Drop for SmallSignedDot<F, BITS> {
    fn drop(&mut self) {
        // SAFETY: both fields are uniquely borrowed and initialized.
        unsafe {
            core::ptr::write_volatile(&mut self.limbs, jolt_field::Fp128MulU64Accum::zero());
            core::ptr::write_volatile(&mut self.reduced, F::zero());
        }
        compiler_fence(Ordering::SeqCst);
    }
}
