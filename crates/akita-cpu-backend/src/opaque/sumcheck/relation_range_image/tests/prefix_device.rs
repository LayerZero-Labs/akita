use super::reference::{check_configuration, WeightMode};
use super::*;
use crate::sources::packed_digits::PackedDigitsBacking;
use std::sync::atomic::{AtomicUsize, Ordering};

static INITIAL_SCANS: AtomicUsize = AtomicUsize::new(0);
static NORM_ROUNDS: AtomicUsize = AtomicUsize::new(0);
static LANE_ROUNDS: AtomicUsize = AtomicUsize::new(0);
static GATHERS: AtomicUsize = AtomicUsize::new(0);

/// Schoolbook prefix device following the [`PrefixDevice`] contract.
/// `SCAN` and `LANES` select whether it serves the initial scan and the lane
/// phase or declines them.
struct FakePrefix<const SCAN: bool, const LANES: bool> {
    digits: Vec<i8>,
    coeff_count: usize,
    values: Vec<F>,
    weights: Vec<F>,
}

fn fake_prefix<const SCAN: bool, const LANES: bool>(
    backing: PackedDigitsBacking<'_>,
    live_digits: usize,
    coefficient_bits: usize,
) -> Result<Option<Box<dyn PrefixDevice<F>>>, AkitaError> {
    let digits =
        PackedSignedDigits::import_encoded(live_digits, 3, backing.encoded.to_vec())?.decode();
    Ok(Some(Box::new(FakePrefix::<SCAN, LANES> {
        digits,
        coeff_count: 1 << coefficient_bits,
        values: Vec::new(),
        weights: Vec::new(),
    })))
}

fn field(digit: i8) -> F {
    F::from_i64(i64::from(digit))
}

fn fold(values: &[F], challenge: F) -> Vec<F> {
    values
        .chunks(2)
        .map(|pair| {
            let odd = pair.get(1).copied().unwrap_or_else(F::zero);
            pair[0] + challenge * (odd - pair[0])
        })
        .collect()
}

/// Range-image totals over pairs of `values`, zero past their end.
fn norm_totals(values: &[F], first: &[F], second: &[F]) -> [F; 3] {
    let mut totals = [F::zero(); 3];
    for (pair, entries) in values.chunks(2).enumerate() {
        let w0 = entries[0];
        let dw = entries.get(1).copied().unwrap_or_else(F::zero) - w0;
        let eq = first[pair % first.len()] * second[pair / first.len()];
        totals[0] += eq * w0 * (w0 + F::one());
        totals[1] += eq * dw * (w0 + w0 + F::one());
        totals[2] += eq * dw * dw;
    }
    totals
}

impl<const SCAN: bool, const LANES: bool> PrefixDevice<F> for FakePrefix<SCAN, LANES> {
    fn initial_scan(
        &mut self,
        lane_weights: &[F],
        source_segments: &[PrefixSourceSegment<F>],
        source_block_count: usize,
        eq_low: &[F],
        eq_high: &[F],
        tau2: F,
    ) -> Result<Option<PrefixScanOutput<F>>, AkitaError> {
        if !SCAN {
            return Ok(None);
        }
        INITIAL_SCANS.fetch_add(1, Ordering::Relaxed);
        let cc = self.coeff_count;
        let mut norm_grid = [F::zero(); 9];
        for (quad, digits) in self.digits.chunks_exact(4).enumerate() {
            let [w00, w10, w01, w11] = [0, 1, 2, 3].map(|i| field(digits[i]));
            let pair = quad / 2;
            let side = if quad % 2 == 0 { F::one() - tau2 } else { tau2 };
            let weight = side * eq_low[pair % eq_low.len()] * eq_high[pair / eq_low.len()];
            let rows = [[w00, w10], [w01, w11], [w01 - w00, w11 - w10]];
            for (y, [left, right]) in rows.into_iter().enumerate() {
                for (x, value) in [left, right, right - left].into_iter().enumerate() {
                    let local = if x == 2 || y == 2 {
                        value * value
                    } else {
                        value * (value + F::one())
                    };
                    norm_grid[3 * x + y] += weight * local;
                }
            }
        }
        let alpha_mass = (0..cc)
            .map(|c| {
                lane_weights
                    .iter()
                    .enumerate()
                    .map(|(lane, &weight)| weight * field(self.digits[lane * cc + c]))
                    .sum()
            })
            .collect();
        let mut source_mass = vec![F::zero(); source_block_count * cc];
        for segment in source_segments {
            for offset in 0..segment.lane_count as usize {
                let block = segment.source_block_start as usize + offset;
                let lane = segment.target_lane_start as usize + offset;
                for c in 0..cc {
                    source_mass[block * cc + c] +=
                        segment.factor * field(self.digits[lane * cc + c]);
                }
            }
        }
        Ok(Some(PrefixScanOutput {
            norm_grid,
            alpha_mass,
            source_mass,
        }))
    }

    fn norm_round(
        &mut self,
        lookups: &[F],
        first: &[F],
        second: &[F],
        _needs_linear: bool,
    ) -> Result<[F; 3], AkitaError> {
        NORM_ROUNDS.fetch_add(1, Ordering::Relaxed);
        let class_count = 1 << 12;
        let group = lookups.len() / class_count;
        self.values = self
            .digits
            .chunks_exact(4 * group)
            .map(|quads| {
                quads
                    .chunks_exact(4)
                    .enumerate()
                    .map(|(offset, quad)| {
                        let class = quad.iter().enumerate().fold(0, |class, (i, &digit)| {
                            class | (usize::try_from(digit + 4).unwrap() << (3 * i))
                        });
                        lookups[offset * class_count + class]
                    })
                    .sum()
            })
            .collect();
        Ok(norm_totals(&self.values, first, second))
    }

    fn into_values(self: Box<Self>) -> Result<Vec<F>, AkitaError> {
        Ok(self.values)
    }

    fn bind_last_for_lane(&mut self, challenge: F) -> Result<(), AkitaError> {
        self.values = fold(&self.values, challenge);
        Ok(())
    }

    fn enter_lane_phase(&mut self, weights: &[F]) -> Result<bool, AkitaError> {
        self.weights = weights.to_vec();
        Ok(LANES)
    }

    fn lane_round(
        &mut self,
        challenge: Option<F>,
        first: &[F],
        second: &[F],
        _needs_linear: bool,
    ) -> Result<([F; 3], [F; 2]), AkitaError> {
        LANE_ROUNDS.fetch_add(1, Ordering::Relaxed);
        if let Some(challenge) = challenge {
            self.values = fold(&self.values, challenge);
            self.weights = fold(&self.weights, challenge);
        }
        let weight = |index: usize| self.weights.get(index).copied().unwrap_or_else(F::zero);
        let mut relation = [F::zero(); 2];
        for (pair, entries) in self.values.chunks(2).enumerate() {
            let w1 = entries.get(1).copied().unwrap_or_else(F::zero);
            let (q0, q1) = (weight(2 * pair), weight(2 * pair + 1));
            relation[0] += w1 * q1;
            relation[1] += (w1 - entries[0]) * (q1 - q0);
        }
        Ok((norm_totals(&self.values, first, second), relation))
    }

    fn gather_lane_witness(
        &mut self,
        indices: &[usize],
        out: &mut Vec<F>,
    ) -> Result<(), AkitaError> {
        GATHERS.fetch_add(1, Ordering::Relaxed);
        out.extend(
            indices
                .iter()
                .map(|&index| self.values.get(index).copied().unwrap_or_else(F::zero)),
        );
        Ok(())
    }

    fn into_lane_values(self: Box<Self>) -> Result<(Vec<F>, Vec<F>), AkitaError> {
        Ok((self.values, self.weights))
    }
}

#[test]
fn prefix_device_matches_boolean_hypercube_reference_and_declines_cleanly() {
    let modes: [(PrefixDeviceFactory<F>, bool, bool); 3] = [
        (fake_prefix::<true, true>, true, true),
        (fake_prefix::<false, true>, false, true),
        (fake_prefix::<true, false>, true, false),
    ];
    for (coefficient_bits, live_lanes) in [(6, 19), (6, 32), (6, 5), (7, 19)] {
        for sparse in [false, true] {
            for (factory, scans, lanes) in modes {
                let label = format!(
                    "bits={coefficient_bits}, live={live_lanes}, sparse={sparse}, \
                     scan={scans}, lanes={lanes}"
                );
                for counter in [&INITIAL_SCANS, &NORM_ROUNDS, &LANE_ROUNDS, &GATHERS] {
                    counter.store(0, Ordering::Relaxed);
                }
                check_configuration(
                    coefficient_bits,
                    live_lanes,
                    WeightMode::Prefix,
                    sparse,
                    Some(factory),
                );
                let lane_device = lanes && coefficient_bits == 6 && live_lanes > HOST_LANE_TAIL;
                assert_eq!(
                    INITIAL_SCANS.load(Ordering::Relaxed),
                    usize::from(scans),
                    "{label}"
                );
                assert_eq!(NORM_ROUNDS.load(Ordering::Relaxed), 4, "{label}");
                assert_eq!(
                    LANE_ROUNDS.load(Ordering::Relaxed) > 0,
                    lane_device,
                    "{label}"
                );
                assert_eq!(
                    GATHERS.load(Ordering::Relaxed) > 0,
                    lane_device && sparse,
                    "{label}"
                );
            }
        }
    }
}
