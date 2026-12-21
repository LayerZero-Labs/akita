use akita_algebra::Field;
use core::marker::PhantomData;
use core::ops::{Deref, DerefMut};
use core::sync::atomic::{compiler_fence, Ordering};
use jolt_field::Zero;

/// Lift a signed word without branching on its sign.
pub fn field_from_i64_ct<F: Field>(value: i64) -> F {
    let biased = (value as u64) ^ (1 << 63);
    F::from_u64(biased) - F::from_u64(1 << 63)
}

/// Select a field value with a residue mask. The bit is always zero or one.
#[inline]
pub(crate) fn mask_field<F: Field + 'static>(value: F, bit: u64) -> F {
    use core::any::Any;
    use jolt_field::{Ext2, Prime128Offset6A23801F as Q128, Prime64Offset59 as Q64};

    let mask = 0u64.wrapping_sub(bit);
    let value_any = &value as &dyn Any;
    let mut result = F::zero();
    let result_any = &mut result as &mut dyn Any;
    if let (Some(value), Some(out)) = (
        value_any.downcast_ref::<Q128>(),
        result_any.downcast_mut::<Q128>(),
    ) {
        let wide = (u128::from(mask) << 64) | u128::from(mask);
        // SAFETY: the mask retains the whole canonical value or produces zero.
        *out = unsafe { Q128::from_canonical_u128(value.to_canonical_u128() & wide) };
    } else if let (Some(value), Some(out)) = (
        value_any.downcast_ref::<Ext2<Q64>>(),
        result_any.downcast_mut::<Ext2<Q64>>(),
    ) {
        let [c0, c1] = value.coeffs.map(|c| {
            // SAFETY: each canonical coefficient is either retained or set to zero.
            unsafe { Q64::from_canonical_u64(c.to_canonical_u64() & mask) }
        });
        *out = Ext2::new(c0, c1);
    } else {
        return value * F::from_u64(bit);
    }
    result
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
/// Bias each signed coefficient before multiplication and remove the total bias once.
pub(crate) struct SmallSignedDot<F: jolt_field::Unreduced, const BITS: u32> {
    limbs: F::SmallProduct,
    weight_sum: F,
}

impl<F: jolt_field::Unreduced, const BITS: u32> SmallSignedDot<F, BITS> {
    pub(crate) fn new() -> Self {
        Self {
            limbs: F::SmallProduct::zero(),
            weight_sum: F::zero(),
        }
    }

    #[inline]
    pub(crate) fn add(&mut self, signed: i64, weight: F) {
        let biased = (signed as u64).wrapping_add(1 << BITS);
        self.limbs += weight.mul_u64_unreduced(biased);
        self.weight_sum += weight;
    }

    pub(crate) fn reduce(self) -> F {
        F::reduce_small_product(self.limbs) - F::from_u64(1 << BITS) * self.weight_sum
    }
}

impl<F: jolt_field::Unreduced, const BITS: u32> Drop for SmallSignedDot<F, BITS> {
    fn drop(&mut self) {
        // SAFETY: both fields are uniquely borrowed and initialized.
        unsafe {
            core::ptr::write_volatile(&mut self.limbs, F::SmallProduct::zero());
            core::ptr::write_volatile(&mut self.weight_sum, F::zero());
        }
        compiler_fence(Ordering::SeqCst);
    }
}
