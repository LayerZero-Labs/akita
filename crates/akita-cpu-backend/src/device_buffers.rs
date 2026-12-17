use std::sync::atomic::{AtomicBool, Ordering};

static DEVICE_SHARED_BUFFERS: AtomicBool = AtomicBool::new(false);

/// Extension seam: external compute devices (a16z/jolt#2604).
///
/// Allocate buffers that a device reads in place as
/// [`akita_types::PageAlignedBuffer`]s: packed signed digits of at least
/// [`akita_types::PAGE_ALIGN_BYTES`] and cyclic setup-matrix NTT caches. Off by
/// default, where every allocation is the CPU backend's ordinary one. The
/// switch applies to buffers allocated after the call; cached setup transforms
/// keep the layout they were built with. Computed values do not depend on it.
pub fn set_device_shared_buffers(enabled: bool) {
    DEVICE_SHARED_BUFFERS.store(enabled, Ordering::Relaxed);
}

pub(crate) fn device_shared_buffers() -> bool {
    DEVICE_SHARED_BUFFERS.load(Ordering::Relaxed)
}
