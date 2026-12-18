use std::sync::atomic::{AtomicBool, Ordering};

static DEVICE_SHARED_BUFFERS: AtomicBool = AtomicBool::new(false);

/// Extension seam: external compute devices (a16z/jolt#2604).
///
/// Allocate buffers that a device reads in place as
/// [`akita_types::PageAlignedBuffer`]s: packed signed digits of at least
/// [`akita_types::PAGE_ALIGN_BYTES`] and cyclic setup-matrix NTT caches. Off by
/// default, where every allocation is the CPU backend's ordinary one. The
/// switch applies to buffers allocated after the call; cached setup transforms
/// keep the layout they were built with. It also selects the schedule that
/// overlaps host work with device work: Stage 2 preparation runs beside Stage
/// 1 and builds its weights, its linear terms and each coefficient-packing
/// group's terms beside each other, opening preparations and fold probes run
/// beside each other across groups, ring-switch preparation decomposes a
/// multi-polynomial group's T beside the copy of its inner rows, and on
/// aarch64 single-row exact `i16` commitments use NEON tiles.
/// Computed values do not depend on it.
pub fn set_device_shared_buffers(enabled: bool) {
    DEVICE_SHARED_BUFFERS.store(enabled, Ordering::Relaxed);
}

pub(crate) fn device_shared_buffers() -> bool {
    DEVICE_SHARED_BUFFERS.load(Ordering::Relaxed)
}

/// Serialize tests that change the process-wide switch and restore it on unwind.
#[cfg(test)]
pub(crate) fn lock_device_shared_buffers(enabled: bool) -> impl Drop {
    use std::sync::{Mutex, MutexGuard};

    static LOCK: Mutex<()> = Mutex::new(());
    struct Guard {
        _lock: MutexGuard<'static, ()>,
        previous: bool,
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            set_device_shared_buffers(self.previous);
        }
    }

    let lock = LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    Guard {
        _lock: lock,
        previous: DEVICE_SHARED_BUFFERS.swap(enabled, Ordering::Relaxed),
    }
}
