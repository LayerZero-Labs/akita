use core::cell::Cell;
use std::time::Instant;

/// Wall time spent in each verification phase, in nanoseconds.
#[derive(Clone, Copy, Debug, Default)]
pub struct AkitaZkVerifyTimingsNs {
    /// Pad commitment ingress and check.
    pub pad_check: u64,
    /// Clear verifier replay of the masked prefix.
    pub masked_prefix: u64,
    /// Sigma transcript and relation checks.
    pub sigma_verify: u64,
    /// Projection-response decoding and bounds.
    pub projection: u64,
    /// Product sumcheck.
    pub product_sumcheck: u64,
    /// Fused sumcheck, including terminal adjoints.
    pub fused_sumcheck: u64,
    /// Shared matrix adjoints (part of the fused sumcheck).
    pub matrix_scan: u64,
    /// Pad-slot adjoints (part of the fused sumcheck).
    pub pad_adjoint_eval: u64,
    /// Clear two-group opening verification.
    pub completion_opening: u64,
}

thread_local! {
    static TIMINGS: Cell<Option<AkitaZkVerifyTimingsNs>> = const { Cell::new(None) };
}

/// Collect per-phase timings on the thread that runs `verify`.
///
/// Start this measurement inside the Rayon pool that will run the verifier.
pub fn measure_verification<T>(verify: impl FnOnce() -> T) -> (T, AkitaZkVerifyTimingsNs) {
    struct Restore(Option<AkitaZkVerifyTimingsNs>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let _ = TIMINGS.try_with(|slot| slot.set(self.0));
        }
    }
    let previous = TIMINGS.with(|slot| slot.replace(Some(AkitaZkVerifyTimingsNs::default())));
    let _restore = Restore(previous);
    let result = verify();
    let timings = TIMINGS.with(Cell::take).unwrap_or_default();
    (result, timings)
}

pub(crate) struct VerifyTimer {
    start: Option<Instant>,
    phase: fn(&mut AkitaZkVerifyTimingsNs) -> &mut u64,
}

impl VerifyTimer {
    pub(crate) fn start(phase: fn(&mut AkitaZkVerifyTimingsNs) -> &mut u64) -> Self {
        let enabled = TIMINGS
            .try_with(|slot| slot.get().is_some())
            .unwrap_or(false);
        Self {
            start: enabled.then(Instant::now),
            phase,
        }
    }
}

impl Drop for VerifyTimer {
    fn drop(&mut self) {
        if let Some(start) = self.start {
            let _ = TIMINGS.try_with(|slot| {
                if let Some(mut timings) = slot.get() {
                    let time = (self.phase)(&mut timings);
                    *time = time.saturating_add(start.elapsed().as_nanos() as u64);
                    slot.set(Some(timings));
                }
            });
        }
    }
}
