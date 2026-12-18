//! Owned page-aligned buffers that a compute device can map without a copy.

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::any::Any;
use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::mem::{align_of, size_of};
use std::ops::Deref;
use std::ptr::{copy_nonoverlapping, drop_in_place, slice_from_raw_parts_mut, NonNull};
use std::sync::OnceLock;

/// Extension seam: external compute devices (a16z/jolt#2604).
///
/// Alignment and size granularity of [`PageAlignedBuffer`]: the 16 KiB page
/// of Apple silicon, a multiple of every smaller page size.
pub const PAGE_ALIGN_BYTES: usize = 16_384;

/// Extension seam: external compute devices (a16z/jolt#2604).
///
/// Owned, zero-initialized storage for `len` values whose allocation starts on
/// a [`PAGE_ALIGN_BYTES`] boundary and spans [`Self::backing_bytes`], a whole
/// number of such pages. Bytes past the values are zero.
///
/// [`Self::device_cache`] holds at most one device-owned view of the pages.
/// [`Self::as_mut_slice`] empties it before handing out mutable access, and
/// dropping the buffer drops it before the pages are freed, so a cached view
/// never sees a mutation or outlives the memory it maps.
pub struct PageAlignedBuffer<T> {
    device_cache: OnceLock<Box<dyn Any + Send + Sync>>,
    ptr: NonNull<T>,
    len: usize,
    layout: Layout,
}

// SAFETY: the buffer uniquely owns its allocation, as `Vec<T>` does.
unsafe impl<T: Send> Send for PageAlignedBuffer<T> {}
// SAFETY: shared access yields only `&[T]` and the `Send + Sync` cache cell.
unsafe impl<T: Sync> Sync for PageAlignedBuffer<T> {}

impl<T: Debug> Debug for PageAlignedBuffer<T> {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        <[T] as Debug>::fmt(self, f)
    }
}

impl<T> PageAlignedBuffer<T> {
    /// Zeroed pages for `len` values; `None` when they would be empty or the
    /// layout or allocation fails.
    fn allocate_zeroed(len: usize) -> Option<(NonNull<T>, Layout)> {
        let used_bytes = len.checked_mul(size_of::<T>()).filter(|&bytes| bytes > 0)?;
        let backing_bytes = used_bytes.checked_next_multiple_of(PAGE_ALIGN_BYTES)?;
        let layout =
            Layout::from_size_align(backing_bytes, PAGE_ALIGN_BYTES.max(align_of::<T>())).ok()?;
        // SAFETY: `layout` has a nonzero size and a power-of-two alignment.
        let ptr = NonNull::new(unsafe { alloc_zeroed(layout) }.cast::<T>())?;
        Some((ptr, layout))
    }

    /// `len` zero values; `None` as for [`Self::from_slice`].
    ///
    /// # Safety
    ///
    /// The all-zero bit pattern must be a valid `T`.
    pub(crate) unsafe fn zeroed(len: usize) -> Option<Self> {
        let (ptr, layout) = Self::allocate_zeroed(len)?;
        Some(Self {
            device_cache: OnceLock::new(),
            ptr,
            len,
            layout,
        })
    }

    /// Copy `src` into a new buffer; `None` when `src` occupies no bytes or the
    /// allocation fails.
    pub fn from_slice(src: &[T]) -> Option<Self>
    where
        T: Copy,
    {
        let (ptr, layout) = Self::allocate_zeroed(src.len())?;
        // SAFETY: the fresh allocation holds `src.len()` values and is
        // disjoint from `src`.
        unsafe { copy_nonoverlapping(src.as_ptr(), ptr.as_ptr(), src.len()) };
        Some(Self {
            device_cache: OnceLock::new(),
            ptr,
            len: src.len(),
            layout,
        })
    }

    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: `ptr` holds `len` initialized values that live as long as `self`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// Mutable access after dropping any cached device view.
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        drop(self.device_cache.take());
        // SAFETY: `ptr` holds `len` initialized values uniquely borrowed by `&mut self`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    /// Size of the allocation: the used bytes rounded up to whole pages.
    #[must_use]
    pub const fn backing_bytes(&self) -> usize {
        self.layout.size()
    }

    #[must_use]
    pub fn device_cache(&self) -> &OnceLock<Box<dyn Any + Send + Sync>> {
        &self.device_cache
    }
}

impl PageAlignedBuffer<u8> {
    #[must_use]
    pub fn zeroed_u8(len: usize) -> Option<Self> {
        // SAFETY: zero is a valid `u8`.
        unsafe { Self::zeroed(len) }
    }
}

impl<T> Deref for PageAlignedBuffer<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T> Drop for PageAlignedBuffer<T> {
    fn drop(&mut self) {
        // Field drops run after this body frees the pages, so release the
        // device view here first.
        drop(self.device_cache.take());
        // SAFETY: `ptr` holds `len` initialized values allocated with `layout`;
        // they are dropped once and the allocation is freed once.
        unsafe {
            drop_in_place(slice_from_raw_parts_mut(self.ptr.as_ptr(), self.len));
            dealloc(self.ptr.as_ptr().cast::<u8>(), self.layout);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    struct DropFlag(Arc<AtomicBool>);

    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    #[test]
    fn device_cache_is_dropped_on_as_mut_slice_and_drop() {
        let mut buf = PageAlignedBuffer::zeroed_u8(64).expect("page-aligned allocation");
        let mutated_flag = Arc::new(AtomicBool::new(false));
        buf.device_cache()
            .set(Box::new(DropFlag(Arc::clone(&mutated_flag))))
            .expect("empty cache");
        assert!(!mutated_flag.load(Ordering::SeqCst));

        buf.as_mut_slice()[0] = 7;
        assert!(mutated_flag.load(Ordering::SeqCst));
        assert!(buf.device_cache().get().is_none());

        let dropped_flag = Arc::new(AtomicBool::new(false));
        buf.device_cache()
            .set(Box::new(DropFlag(Arc::clone(&dropped_flag))))
            .expect("cache cleared by as_mut_slice");
        drop(buf);
        assert!(dropped_flag.load(Ordering::SeqCst));
    }
}
