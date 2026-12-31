//! Transparent huge pages for large prover buffers.
//!
//! A table that spans hundreds of MiB walks the TLB page by page, and the
//! hardware prefetchers stop at each page boundary. Linux backs an anonymous
//! mapping with huge pages when transparent huge pages are `always`, or when
//! they are `madvise` (the common default) and the mapping asks for them.
//! [`advise`] asks for them on a buffer before its first touch. It changes
//! no contents. It does nothing off Linux or below one huge page; under THP
//! `never` the kernel accepts the advice and keeps base pages, and a kernel
//! built without THP refuses it, which leaves the mapping as it was.

use std::mem::MaybeUninit;

/// The base page size, from `sysconf(_SC_PAGESIZE)`, read once; `None` when
/// the system does not report a power of two.
#[cfg(target_os = "linux")]
fn base_page() -> Option<usize> {
    static PAGE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *PAGE.get_or_init(|| {
        // SAFETY: `sysconf` reads a system constant and touches no memory of
        // this process.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        usize::try_from(page)
            .ok()
            .filter(|page| page.is_power_of_two())
    })
}

/// The size of one transparent huge page, from
/// `/sys/kernel/mm/transparent_hugepage/hpage_pmd_size`, read once, and
/// 2 MiB when the kernel does not report it. Buffers smaller than this are
/// not worth advising.
#[cfg(target_os = "linux")]
fn huge_page() -> usize {
    static HUGE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *HUGE.get_or_init(|| {
        std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size")
            .ok()
            .and_then(|size| size.trim().parse().ok())
            .unwrap_or(2 << 20)
    })
}

/// Ask the kernel to back the whole base pages inside `buffer` with
/// transparent huge pages from their first touch on.
pub(crate) fn advise<T>(buffer: &mut [MaybeUninit<T>]) {
    #[cfg(target_os = "linux")]
    {
        let bytes = size_of_val(buffer);
        let Some(page) = base_page() else {
            return;
        };
        if bytes < huge_page() {
            return;
        }
        let start = buffer.as_mut_ptr() as usize;
        // The whole base pages inside the buffer: round its start up and its
        // end down to the base page size.
        let Some(first) = start.checked_next_multiple_of(page) else {
            return;
        };
        let end = (start + bytes) / page * page;
        if end <= first {
            return;
        }
        // SAFETY: `first..end` lies inside `buffer`, whose memory this process
        // owns, because the start rounds up and the end rounds down, and both
        // are multiples of the system's base page size, as `madvise`
        // requires. `MADV_HUGEPAGE` only changes how the kernel backs those
        // pages: it neither reads nor writes them nor changes their contents
        // or protection. A refused advice leaves the mapping as it was.
        let _ =
            unsafe { libc::madvise(first as *mut libc::c_void, end - first, libc::MADV_HUGEPAGE) };
    }
    #[cfg(not(target_os = "linux"))]
    let _ = buffer;
}
