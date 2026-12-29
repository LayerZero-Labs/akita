//! Phase timings for benchmarks. Without the `profiling` feature the prover
//! reads no clock and its output carries no timings.

/// Start of a timed phase.
#[derive(Clone, Copy)]
pub(crate) struct Stopwatch(#[cfg(feature = "profiling")] std::time::Instant);

impl Stopwatch {
    #[inline(always)]
    pub(crate) fn start() -> Self {
        Self(
            #[cfg(feature = "profiling")]
            std::time::Instant::now(),
        )
    }

    /// Add the time since [`Stopwatch::start`] to `total`, in nanoseconds.
    #[inline(always)]
    pub(crate) fn add_to(self, total: &mut u64) {
        #[cfg(feature = "profiling")]
        {
            *total += self.0.elapsed().as_nanos() as u64;
        }
        #[cfg(not(feature = "profiling"))]
        let _ = total;
    }
}
