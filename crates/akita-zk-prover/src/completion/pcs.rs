use alloc::{sync::Arc, vec::Vec};
use core::ops::{Deref, DerefMut};
use zeroize::{Zeroize, Zeroizing};

/// Signed witness coordinates shared with an opening backend.
#[derive(Clone)]
pub struct SharedCompletionCoordinates<T: Zeroize>(Arc<Zeroizing<Vec<T>>>);

impl<T: Zeroize> SharedCompletionCoordinates<T> {
    /// Transfer shared ownership to a backend that retains the source.
    pub fn into_shared(self) -> Arc<Zeroizing<Vec<T>>> {
        self.0
    }
}

impl<T: Zeroize> From<Zeroizing<Vec<T>>> for SharedCompletionCoordinates<T> {
    fn from(values: Zeroizing<Vec<T>>) -> Self {
        Self(Arc::new(values))
    }
}

impl<T: Zeroize> From<Vec<T>> for SharedCompletionCoordinates<T> {
    fn from(values: Vec<T>) -> Self {
        Self::from(Zeroizing::new(values))
    }
}

impl<T: Zeroize + Clone> From<SharedCompletionCoordinates<T>> for Vec<T> {
    fn from(values: SharedCompletionCoordinates<T>) -> Self {
        match Arc::try_unwrap(values.0) {
            Ok(mut values) => core::mem::take(&mut *values),
            Err(values) => values.to_vec(),
        }
    }
}

impl<T: Zeroize> Deref for SharedCompletionCoordinates<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        self.0.as_slice()
    }
}

impl<T: Zeroize + Clone> DerefMut for SharedCompletionCoordinates<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        Arc::make_mut(&mut self.0).as_mut_slice()
    }
}
