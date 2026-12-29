//! Zero-knowledge support shared between the prover crates.
//!
//! Extension seam: zero knowledge (akita#120). This module holds the secret
//! buffer that hiding commitments and secret openings use to wipe field values.

/// Heap buffer of secret `Copy` field values whose entire backing capacity is
/// overwritten with zero bytes on drop (and before freeing on growth).
///
/// `zeroize::Zeroizing<Vec<T>>` requires `T: Zeroize`, which generic
/// `jolt_field::Field` types do not implement. Clearing the `Vec` and zeroizing
/// `spare_capacity_mut()` wipes every byte of the allocation without that bound.
#[cfg(feature = "prover")]
pub struct SecretFieldVec<T: Copy> {
    values: Vec<T>,
}

#[cfg(feature = "prover")]
impl<T: Copy> SecretFieldVec<T> {
    /// Allocate an empty buffer with space for `capacity` elements.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            values: Vec::with_capacity(capacity),
        }
    }

    /// Wrap an existing `Vec<T>` so its backing storage wipes on drop.
    #[must_use]
    pub fn from_vec(values: Vec<T>) -> Self {
        Self { values }
    }

    /// Append one secret element, wiping any old buffer if growth reallocates.
    pub fn push(&mut self, value: T) {
        use zeroize::Zeroize;
        if self.values.len() == self.values.capacity() {
            let new_cap = self.values.capacity().saturating_mul(2).max(4);
            let mut next = Vec::with_capacity(new_cap);
            next.extend_from_slice(&self.values);
            let mut old = std::mem::replace(&mut self.values, next);
            old.clear();
            old.spare_capacity_mut().zeroize();
        }
        self.values.push(value);
    }

    /// Borrow the stored secret elements as a slice.
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        &self.values
    }

    /// Number of stored elements.
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether the buffer is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

#[cfg(feature = "prover")]
impl<T: Copy> std::ops::Deref for SecretFieldVec<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        &self.values
    }
}

#[cfg(feature = "prover")]
impl<T: Copy> AsRef<[T]> for SecretFieldVec<T> {
    fn as_ref(&self) -> &[T] {
        &self.values
    }
}

#[cfg(feature = "prover")]
impl<T: Copy> std::fmt::Debug for SecretFieldVec<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SecretFieldVec([REDACTED])")
    }
}

#[cfg(feature = "prover")]
impl<T: Copy> Drop for SecretFieldVec<T> {
    fn drop(&mut self) {
        use zeroize::Zeroize;
        self.values.clear();
        self.values.spare_capacity_mut().zeroize();
    }
}
