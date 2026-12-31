//! Transparent huge pages for large prover buffers.
//!
//! A table that spans hundreds of MiB walks the TLB on every 4 KiB page,
//! and the hardware prefetchers stop at each page boundary. Linux backs an
//! anonymous mapping with 2 MiB pages when transparent huge pages are
//! `always`, or when they are `madvise` (the common default) and the mapping
//! asks for them. [`advise`] asks for them on a buffer before its first
//! touch; it changes no contents and is a no-op elsewhere, below one huge
//! page, and when the kernel refuses (THP `never` or not built in).

use std::mem::MaybeUninit;

/// The size of one transparent huge page on x86-64 and AArch64 with 4 KiB
/// base pages.
#[cfg(target_os = "linux")]
const HUGE_PAGE: usize = 2 << 20;

/// The base page size `madvise` aligns to.
#[cfg(target_os = "linux")]
const BASE_PAGE: usize = 4 << 10;

/// Ask the kernel to back the whole base pages of `buffer` with transparent
/// huge pages from their first touch on.
pub(crate) fn advise<T>(buffer: &mut [MaybeUninit<T>]) {
    #[cfg(target_os = "linux")]
    {
        let bytes = size_of_val(buffer);
        if bytes < HUGE_PAGE {
            return;
        }
        let start = buffer.as_mut_ptr() as usize;
        let Some(first) = start.checked_next_multiple_of(BASE_PAGE) else {
            return;
        };
        let end = (start + bytes) / BASE_PAGE * BASE_PAGE;
        if end <= first {
            return;
        }
        // SAFETY: `first..end` lies inside `buffer`, whose pages this process
        // owns, and is base-page aligned. `MADV_HUGEPAGE` only changes how
        // the kernel backs those pages: it neither reads nor writes them nor
        // changes their contents or protection. A kernel that refuses the
        // advice returns an error, which leaves the mapping as it was.
        let _ =
            unsafe { libc::madvise(first as *mut libc::c_void, end - first, libc::MADV_HUGEPAGE) };
    }
    #[cfg(not(target_os = "linux"))]
    let _ = buffer;
}
