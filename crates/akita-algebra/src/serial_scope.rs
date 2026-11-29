//! A per-thread request to run the `cfg_*` parallel kernels serially.
//!
//! Inside a Rayon job, every join waits by running other pool jobs; a short,
//! latency-critical step can then finish only after some unrelated long job
//! does. Callers that know a step is short and on their critical path wrap it
//! in [`serial`]; kernels that honour the request ([`is_serial`]) take their
//! serial branch, which computes the same values in the same order.

use std::cell::Cell;

thread_local! {
    static SERIAL: Cell<bool> = const { Cell::new(false) };
}

/// Run `operation` with this thread's serial request set, restoring the
/// previous request afterwards (also when `operation` unwinds).
pub fn serial<R>(operation: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            SERIAL.with(|flag| flag.set(self.0));
        }
    }
    let _restore = Restore(SERIAL.with(|flag| flag.replace(true)));
    operation()
}

/// Whether the current thread asked for serial kernels.
#[must_use]
pub fn is_serial() -> bool {
    SERIAL.with(Cell::get)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serial_requests_nest_and_restore() {
        assert!(!is_serial());
        let inner = serial(|| {
            assert!(is_serial());
            serial(is_serial)
        });
        assert!(inner);
        assert!(!is_serial());
    }

    #[test]
    fn serial_request_is_restored_after_a_panic() {
        let unwound = std::panic::catch_unwind(|| serial(|| panic!("inside")));
        assert!(unwound.is_err());
        assert!(!is_serial());
    }
}
