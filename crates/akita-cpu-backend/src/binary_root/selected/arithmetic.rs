//! Exact private arithmetic for the unchanged selected root relation.
//!
//! Paired-root products and class aggregation adapt the existing private
//! `opaque/sumcheck/digit_range` algorithms. This relation evaluates the range
//! polynomial at w(x)*(w(x)+1), not at an MLE of Boolean range images.
use super::{SelectedRootKernel, Witness, P, SELECTED_ROOT_DEGREE};
use akita_algebra::eq_poly::SplitEqEvals;
use akita_error::AkitaError;
use jolt_field::solinas::parallel::*;
use jolt_field::{One, Ring, Zero};

const POINTS: usize = SELECTED_ROOT_DEGREE + 1;
const CLASSES: usize = 16 * 16;

struct Sums {
    free: [P; 4],
    range: [P; POINTS],
}
impl Sums {
    fn zero() -> Self {
        Self {
            free: [P::zero(); 4],
            range: [P::zero(); POINTS],
        }
    }
    #[cfg(feature = "parallel")]
    fn add(&mut self, other: Self) {
        for (a, b) in self.free.iter_mut().zip(other.free) {
            *a += b;
        }
        for (a, b) in self.range.iter_mut().zip(other.range) {
            *a += b;
        }
    }
}

/// Analytic cubic part, with no equality factor on either original term.
fn add_free(out: &mut [P; 4], a: P, b: P, l0: P, l1: P, n0: P, n1: P) {
    let d = b - a;
    let dl = l1 - l0;
    let c0 = l0 * a;
    let c2 = dl * d;
    out[0] += c0;
    out[1] += l1 * b - c0 - c2;
    out[2] += c2;
    if !n0.is_zero() || !n1.is_zero() {
        let dn = n1 - n0;
        let z0 = a * (a + P::one());
        let z2 = d.square();
        let z1 = b * (b + P::one()) - z0 - z2;
        out[0] += n0 * z0;
        out[1] += n0 * z1 + dn * z0;
        out[2] += n0 * z2 + dn * z1;
        out[3] += dn * z2;
    }
}

/// Product roots paired as (w-k)(w+k+1)=w(w+1)-k(k+1).
/// Both products are retained for a genuinely mixed selector.
#[inline]
fn product(z: P, other: P, same_selector: bool) -> P {
    if same_selector && other.is_zero() {
        let mut value = z;
        for k in 1..8 {
            value *= z - P::from_u64(k * (k + 1));
        }
        return value;
    }
    let mut r8 = z;
    for k in 1..4 {
        r8 *= z - P::from_u64(k * (k + 1));
    }
    if same_selector && other == P::one() {
        return r8;
    }
    let mut r16 = r8;
    for k in 4..8 {
        r16 *= z - P::from_u64(k * (k + 1));
    }
    (P::one() - other) * r16 + other * r8
}

fn add_range(out: &mut [P; POINTS], a: P, b: P, equality: P, other: P, mixed: bool, first: bool) {
    let d = b - a;
    let d2 = d.square();
    let mut z = a * (a + P::one());
    let mut step = d * (a + a + P::one()) + d2;
    let second = d2 + d2;
    for (integer, value) in out.iter_mut().enumerate() {
        // Later F(1) follows from the previous checked message and its bound
        // challenge. No inverse by a sampled challenge/equality value is used.
        if first || integer != 1 {
            let selector = if mixed {
                P::from_u64(integer as u64)
            } else {
                other
            };
            *value += equality * product(z, selector, !mixed);
        }
        z += step;
        step += second;
    }
}

struct Histogram {
    // Four original linear/negative weights, then range eq weights for each
    // of the two radix regions. All storage is local to this leased round.
    classes: Box<[[P; 6]; CLASSES]>,
    fallback: Sums,
}
impl Histogram {
    fn zero() -> Self {
        Self {
            classes: Box::new([[P::zero(); 6]; CLASSES]),
            fallback: Sums::zero(),
        }
    }
    #[cfg(feature = "parallel")]
    fn add(&mut self, other: Self) {
        for (a, b) in self.classes.iter_mut().zip(*other.classes) {
            for (a, b) in a.iter_mut().zip(b) {
                *a += b;
            }
        }
        self.fallback.add(other.fallback);
    }
}
fn class(a: i8, b: i8) -> Option<usize> {
    if !(-8..=7).contains(&a) || !(-8..=7).contains(&b) {
        return None;
    }
    Some((i16::from(a) + 8) as usize * 16 + (i16::from(b) + 8) as usize)
}

fn digit_sums(
    kernel: &SelectedRootKernel,
    digits: &[i8],
    remaining: usize,
    split: &SplitEqEvals<P>,
    pairs: usize,
) -> Result<Sums, AkitaError> {
    let inner = split.in_len();
    let blocks = pairs.div_ceil(inner);
    let hist: Result<Histogram, AkitaError> = cfg_fold_reduce!(
        0..blocks,
        || Ok(Histogram::zero()),
        |state: Result<Histogram, AkitaError>, high| {
            let mut state = state?;
            let mut low_weights = [[P::zero(); 2]; CLASSES];
            for low in 0..inner.min(pairs - high * inner) {
                let pair = high * inner + low;
                let left = pair * 2;
                let a = digits.get(left).copied().unwrap_or(0);
                let b = digits.get(left + 1).copied().unwrap_or(0);
                if a == 0 && b == 0 {
                    continue;
                }
                let (l0, l1) = kernel.linear.pair(left)?;
                let (n0, n1) = kernel.negative_binary.pair(left)?;
                let other = if pair >= remaining / 4 { 1 } else { 0 };
                if let Some(index) = class(a, b).filter(|_| remaining != 2) {
                    let row = &mut state.classes[index];
                    row[0] += l0;
                    row[1] += l1;
                    row[2] += n0;
                    row[3] += n1;
                    low_weights[index][other] += split.e_in[low];
                } else {
                    // Invalid class values cannot truncate/index a table.
                    // Preserve their exact relation so the first claim check
                    // rejects a false endpoint, even on malformed witnesses.
                    let a = P::from_i64(i64::from(a));
                    let b = P::from_i64(i64::from(b));
                    add_free(&mut state.fallback.free, a, b, l0, l1, n0, n1);
                    add_range(
                        &mut state.fallback.range,
                        a,
                        b,
                        split.e_in[low] * split.e_out[high],
                        P::from_u64(other as u64),
                        remaining == 2,
                        true,
                    );
                }
            }
            let high_weight = split.e_out[high];
            for (row, low) in state.classes.iter_mut().zip(low_weights) {
                row[4] += high_weight * low[0];
                row[5] += high_weight * low[1];
            }
            Ok(state)
        },
        |a: Result<Histogram, AkitaError>, b: Result<Histogram, AkitaError>| {
            let mut a = a?;
            a.add(b?);
            Ok(a)
        }
    );
    let hist = hist?;
    let mut sums = hist.fallback;
    // At most256 true field polynomials replace per-pair range evaluation;
    // no digit-class assumption survives the subsequent challenge binding.
    for (index, row) in hist.classes.iter().enumerate() {
        if row.iter().all(|v| v.is_zero()) {
            continue;
        }
        let a = P::from_i64((index / 16) as i64 - 8);
        let b = P::from_i64((index % 16) as i64 - 8);
        add_free(&mut sums.free, a, b, row[0], row[1], row[2], row[3]);
        if !row[4].is_zero() {
            add_range(&mut sums.range, a, b, row[4], P::zero(), false, true);
        }
        if !row[5].is_zero() {
            add_range(&mut sums.range, a, b, row[5], P::one(), false, true);
        }
    }
    Ok(sums)
}

fn bound_sums(
    kernel: &SelectedRootKernel,
    remaining: usize,
    split: &SplitEqEvals<P>,
    pairs: usize,
    first: bool,
) -> Result<Sums, AkitaError> {
    let inner = split.in_len();
    let blocks = pairs.div_ceil(inner);
    cfg_fold_reduce!(
        0..blocks,
        || Ok(Sums::zero()),
        |state: Result<Sums, AkitaError>, high| {
            let mut state = state?;
            let mut local = [P::zero(); POINTS];
            for low in 0..inner.min(pairs - high * inner) {
                let pair = high * inner + low;
                let left = pair * 2;
                let a = kernel.witness.get(left);
                let b = kernel.witness.get(left + 1);
                if a.is_zero() && b.is_zero() {
                    continue;
                }
                let (l0, l1) = kernel.linear.pair(left)?;
                let (n0, n1) = kernel.negative_binary.pair(left)?;
                add_free(&mut state.free, a, b, l0, l1, n0, n1);
                let other = if pair >= remaining / 4 {
                    P::one()
                } else {
                    P::zero()
                };
                add_range(
                    &mut local,
                    a,
                    b,
                    split.e_in[low],
                    other,
                    remaining == 2,
                    first,
                );
            }
            for (value, inner) in state.range.iter_mut().zip(local) {
                *value += split.e_out[high] * inner;
            }
            Ok(state)
        },
        |a: Result<Sums, AkitaError>, b: Result<Sums, AkitaError>| {
            let mut a = a?;
            a.add(b?);
            Ok(a)
        }
    )
}

pub(super) fn evaluations(
    kernel: &SelectedRootKernel,
    round: usize,
    claim: P,
) -> Result<[P; POINTS], AkitaError> {
    let mut values = [P::zero(); POINTS];
    if !kernel.zero {
        let remaining = kernel.domain_len >> round;
        let pairs = kernel.witness.len().div_ceil(2).min(remaining / 2);
        let split = SplitEqEvals::new(&kernel.equality_point[round + 1..])?;
        let sums = match &kernel.witness {
            Witness::Digits(digits) => digit_sums(kernel, digits, remaining, &split, pairs)?,
            Witness::Bound(_) => bound_sums(kernel, remaining, &split, pairs, round == 0)?,
        };
        let tau = kernel.equality_point[round];
        let scale = kernel.range_batch * kernel.equality_prefix;
        for (integer, value) in values.iter_mut().enumerate() {
            let x = P::from_u64(integer as u64);
            let q = ((sums.free[3] * x + sums.free[2]) * x + sums.free[1]) * x + sums.free[0];
            let eq = (P::one() - tau) * (P::one() - x) + tau * x;
            *value = q + scale * eq * sums.range[integer];
        }
    }
    if round == 0 {
        if values[0] + values[1] != claim {
            return Err(AkitaError::InvalidProof);
        }
    } else {
        values[1] = claim - values[0];
    }
    Ok(values)
}
