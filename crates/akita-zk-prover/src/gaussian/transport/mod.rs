//! One Gram row per witness, two fused passes per attempt, and 64 scalar moves.

mod passes;
pub(crate) mod start;
mod steps;
#[cfg(test)]
mod tests;

use super::AkitaZkProverError;
use akita_params::zk::transport::{
    MAX_TRANSPORT_COORDINATES, MAX_TRANSPORT_SIGMA, MIN_TRANSPORT_SIGMA,
};
use akita_zk_common::sigma::{ChallengeLift, Label, RingLayout};
use passes::Windows;
use rand_core::RngCore;
use steps::Steps;
use zeroize::Zeroizing;

pub(crate) struct TransportSampler {
    pub(crate) windows: Windows,
    steps: Steps,
}

impl TransportSampler {
    pub(crate) fn new(
        s: &[i8],
        layout: RingLayout,
        sigma: u32,
    ) -> Result<Self, AkitaZkProverError> {
        let invalid = || {
            AkitaZkProverError::InvalidParameters(
                "transport witness or geometry exceeds its public bounds".into(),
            )
        };
        let mut end = 0;
        for (range, d) in &layout.0 {
            if range.start != end
                || range.is_empty()
                || *d == 0
                || !d.is_multiple_of(64)
                || !range.len().is_multiple_of(*d)
            {
                return Err(invalid());
            }
            end = range.end;
        }
        if end != s.len()
            || !(1..=MAX_TRANSPORT_COORDINATES).contains(&end)
            || !(MIN_TRANSPORT_SIGMA..=MAX_TRANSPORT_SIGMA).contains(&sigma)
        {
            return Err(invalid());
        }
        let windows = Windows::new(s, layout);
        let gram = windows.gram();
        // Only disclose invalid inputs. The planner guarantees both
        // conditions for every honest witness, including public digits.
        let bad_digit = s.iter().fold(false, |bad, &x| bad | (x == i8::MIN));
        if bad_digit | (16 * gram[0] > i64::from(sigma).pow(2)) {
            return Err(invalid());
        }
        Ok(Self {
            windows,
            steps: Steps::new(sigma, *gram),
        })
    }

    pub(crate) fn run_steps(
        &self,
        c0: &[i8; 64],
        d: &[i64; 64],
        label: &Label,
        rng: &mut impl RngCore,
    ) -> (Zeroizing<[i8; 64]>, u64) {
        self.steps.run(c0, d, label, rng)
    }
}

/// Combine the two response caps with admission of the lift and all moves.
/// Do every comparison before disclosing the single joint decision.
pub(crate) fn accept(
    survived: u64,
    lift: &ChallengeLift,
    (l2, linf): (u128, u32),
    l2_cap: u128,
    linf_cap: u32,
) -> bool {
    (survived != 0) & lift.is_admissible() & (l2 <= l2_cap) & (linf <= linf_cap)
}
