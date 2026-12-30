//! Zero-knowledge support shared between the prover crates.
//!
//! Extension seam: zero knowledge (akita#120). [`Secret`] is the one buffer
//! that hiding commitments and secret openings use to wipe prover values.

use crate::RingVec;
use akita_algebra::{CyclotomicCrtNtt, PrimeWidth};
use jolt_field::Field;
use std::collections::TryReserveError;
use std::ops::{Deref, DerefMut};
use zeroize::{DefaultIsZeroes, Zeroize};

/// Storage that [`Secret`] can overwrite with zero bytes.
pub trait Wipe {
    /// What a [`Secret`] lends out. A view has no method that grows or
    /// reallocates the storage, so no unwiped copy of a secret buffer is freed
    /// through it. Replace a secret value by building a new [`Secret`], not by
    /// assigning through the view.
    type View: ?Sized;

    /// Borrow the view.
    fn view(&self) -> &Self::View;

    /// Borrow the view mutably.
    fn view_mut(&mut self) -> &mut Self::View;

    /// Overwrite every byte of the storage, spare capacity included, with
    /// zeros. The storage may be left empty.
    fn wipe(&mut self);
}

/// `Copy` values have no drop glue, so clearing first lets the spare capacity
/// cover the whole allocation. Field types do not implement `Zeroize`, which
/// rules out `zeroize::Zeroizing<Vec<F>>`.
impl<T: Copy> Wipe for Vec<T> {
    type View = [T];

    fn view(&self) -> &[T] {
        self
    }

    fn view_mut(&mut self) -> &mut [T] {
        self
    }

    fn wipe(&mut self) {
        self.clear();
        self.spare_capacity_mut().zeroize();
    }
}

/// The outer buffer holds only row headers; each row wipes its coefficients.
impl<F: Field> Wipe for Vec<RingVec<F>> {
    type View = [RingVec<F>];

    fn view(&self) -> &[RingVec<F>] {
        self
    }

    fn view_mut(&mut self) -> &mut [RingVec<F>] {
        self
    }

    fn wipe(&mut self) {
        self.iter_mut().for_each(Wipe::wipe);
    }
}

/// Transform-domain scratch rows.
impl<W: PrimeWidth, const K: usize, const D: usize> Wipe for Box<[CyclotomicCrtNtt<W, K, D>]> {
    type View = [CyclotomicCrtNtt<W, K, D>];

    fn view(&self) -> &Self::View {
        self
    }

    fn view_mut(&mut self) -> &mut Self::View {
        self
    }

    fn wipe(&mut self) {
        self.iter_mut().for_each(Zeroize::zeroize);
    }
}

/// Implement [`Wipe`] for storage whose own API never grows it. Its view is
/// the value itself.
macro_rules! wipe_in_place {
    ($(impl[$($generics:tt)*] $ty:ty => |$this:ident| $wipe:expr;)*) => {$(
        impl<$($generics)*> $crate::zk::Wipe for $ty {
            type View = Self;

            fn view(&self) -> &Self {
                self
            }

            fn view_mut(&mut self) -> &mut Self {
                self
            }

            fn wipe(&mut self) {
                let $this = self;
                $wipe
            }
        }
    )*};
}
pub(crate) use wipe_in_place;

wipe_in_place! {
    impl[T: DefaultIsZeroes, const N: usize] [T; N] => |this| this.zeroize();
    impl[W: PrimeWidth, const K: usize, const D: usize] CyclotomicCrtNtt<W, K, D>
        => |this| this.zeroize();
}

/// A prover value that may be secret. When it is, the value is overwritten
/// with zeros on drop, on error and unwind exits included.
///
/// Clear values pay no wipe. Clones keep the secrecy of the original. The
/// value is reachable only through its [`Wipe::View`] or
/// [`Secret::into_unwiped`], and a `Vec` grows only through
/// [`Secret::try_reserve_exact`], [`Secret::push`] and
/// [`Secret::extend_from_slice`], which wipe the old buffer.
#[derive(Clone)]
pub struct Secret<T: Wipe> {
    value: T,
    secret: bool,
}

impl<T: Wipe> Secret<T> {
    /// Wrap `value`, wiping it on drop when `secret` is set.
    #[must_use]
    pub fn new(value: T, secret: bool) -> Self {
        Self { value, secret }
    }

    /// Whether the value is wiped on drop.
    #[must_use]
    pub fn is_secret(&self) -> bool {
        self.secret
    }

    /// Wipe the value on drop from now on. Secrecy never decreases.
    pub fn mark_secret(&mut self) {
        self.secret = true;
    }

    /// Give up the wipe and return the value, for a kernel API that returns
    /// plain storage. The receiver must wrap the value again before anything
    /// can fail.
    pub fn into_unwiped(mut self) -> T
    where
        T: Default,
    {
        std::mem::take(&mut self.value)
    }

    /// Turn the value into another wiped value with the same secrecy, for
    /// example secret coefficients into a secret ring vector. A panic in `f`
    /// drops its argument without a wipe.
    pub fn map<U: Wipe>(mut self, f: impl FnOnce(T) -> U) -> Secret<U>
    where
        T: Default,
    {
        let value = std::mem::take(&mut self.value);
        Secret::new(f(value), self.secret)
    }
}

impl<T: Copy> Secret<Vec<T>> {
    /// Move a secret buffer into an allocation of `capacity` values and wipe
    /// the old one.
    fn reallocate(&mut self, capacity: usize) -> Result<(), TryReserveError> {
        let mut next = Vec::new();
        next.try_reserve_exact(capacity)?;
        next.extend_from_slice(&self.value);
        std::mem::replace(&mut self.value, next).wipe();
        Ok(())
    }

    /// [`Vec::try_reserve_exact`]. A secret buffer moves into a new
    /// allocation and wipes the old one.
    pub fn try_reserve_exact(&mut self, additional: usize) -> Result<(), TryReserveError> {
        if !self.secret || self.value.capacity() - self.value.len() >= additional {
            return self.value.try_reserve_exact(additional);
        }
        self.reallocate(self.value.len().saturating_add(additional))
    }

    /// Append `values`. A full secret buffer doubles into a new allocation
    /// and wipes the old one.
    pub fn extend_from_slice(&mut self, values: &[T]) {
        let needed = self.value.len().saturating_add(values.len());
        if self.secret && needed > self.value.capacity() {
            let capacity = needed.max(self.value.capacity().saturating_mul(2)).max(4);
            self.reallocate(capacity)
                .expect("secret buffer allocation failed");
        }
        self.value.extend_from_slice(values);
    }

    /// Append one value.
    pub fn push(&mut self, value: T) {
        self.extend_from_slice(&[value]);
    }
}

impl<F: Field> Secret<Vec<RingVec<F>>> {
    /// Append one row. Rows move by header, so growth copies no coefficient.
    pub fn push(&mut self, row: RingVec<F>) {
        self.value.push(row);
    }
}

impl<T: Wipe> Deref for Secret<T> {
    type Target = T::View;

    fn deref(&self) -> &T::View {
        self.value.view()
    }
}

impl<T: Wipe> DerefMut for Secret<T> {
    fn deref_mut(&mut self) -> &mut T::View {
        self.value.view_mut()
    }
}

impl<T: Wipe + std::fmt::Debug> std::fmt::Debug for Secret<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.secret {
            f.write_str("Secret([REDACTED])")
        } else {
            self.value.fmt(f)
        }
    }
}

impl<T: Wipe> Drop for Secret<T> {
    fn drop(&mut self) {
        if self.secret {
            self.value.wipe();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolt_field::Ring;

    /// Read the whole allocation of `values` after a wipe left it empty.
    fn allocation_bytes<T>(values: &Vec<T>) -> &[u8] {
        // SAFETY: `wipe` initialized every byte of the capacity, and the
        // borrow keeps the allocation alive.
        unsafe {
            std::slice::from_raw_parts(
                values.as_ptr().cast::<u8>(),
                std::mem::size_of::<T>() * values.capacity(),
            )
        }
    }

    #[test]
    fn wipe_zeroes_the_whole_allocation() {
        let mut values = Vec::with_capacity(8);
        values.extend_from_slice(&[7u64, 9, 11]);
        values.wipe();
        assert!(values.is_empty());
        assert!(allocation_bytes(&values).iter().all(|&byte| byte == 0));

        let mut rows = vec![RingVec::from_coeffs(vec![
            jolt_field::Prime32Offset99::from_u64(3);
            4
        ])];
        rows.wipe();
        assert_eq!(rows[0].coeff_len(), 0);
    }

    #[test]
    fn secret_growth_keeps_values_and_policy() {
        let mut secret = Secret::new(Vec::<u32>::new(), true);
        let mut clear = Secret::new(Vec::<u32>::new(), false);
        for value in 0..100u32 {
            secret.push(value);
            clear.push(value);
        }
        secret.extend_from_slice(&[1, 2, 3]);
        secret.try_reserve_exact(1000).unwrap();
        assert!(secret.try_reserve_exact(usize::MAX).is_err());
        assert_eq!(
            &*secret,
            &*clear.clone().map(|mut values| {
                values.extend_from_slice(&[1, 2, 3]);
                values
            })
        );
        assert!(secret.clone().is_secret());
        assert!(!clear.is_secret());
        assert_eq!(format!("{secret:?}"), "Secret([REDACTED])");
        assert_eq!(format!("{clear:?}"), format!("{:?}", &*clear));
    }

    #[test]
    fn only_secret_values_wipe_on_drop_and_unwind() {
        std::thread_local! {
            static WIPES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        }
        struct Probe(());
        impl Wipe for Probe {
            type View = ();

            fn view(&self) -> &() {
                &self.0
            }

            fn view_mut(&mut self) -> &mut () {
                &mut self.0
            }

            fn wipe(&mut self) {
                WIPES.set(WIPES.get() + 1);
            }
        }

        drop(Secret::new(Probe(()), false));
        assert_eq!(WIPES.get(), 0);
        drop(Secret::new(Probe(()), true));
        assert_eq!(WIPES.get(), 1);
        let mut cleared = Secret::new(Probe(()), false);
        cleared.mark_secret();
        drop(cleared);
        assert_eq!(WIPES.get(), 2);
        let unwound = std::panic::catch_unwind(|| {
            let _live = Secret::new(Probe(()), true);
            panic!("unwind past a live secret");
        });
        assert!(unwound.is_err());
        assert_eq!(WIPES.get(), 3);
    }
}
