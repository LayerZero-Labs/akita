//! Test-only arithmetic measurement; no production reference selector.
use super::*;
use akita_algebra::eq_poly::EqPolynomial;
use akita_types::native_root_relation::selected_root_integrand;
use std::hint::black_box;
use std::time::Instant;

/// The BASE314 round loop, retained only for a matched arithmetic measurement.
/// Source: binary_root/selected.rs at3142877ff1f26e0b0c92f9af04916f0ed5c8a3bd.
/// It reads the exact same session state before either algorithm binds it.
fn base_round(kernel: &SelectedRootKernel, round: usize) -> UnivariatePoly<P> {
    let mut evaluations = [P::zero(); 19];
    if !kernel.zero {
        let remaining = kernel.domain_len >> round;
        let pairs = kernel.witness.len().div_ceil(2).min(remaining / 2);
        let tail = EqPolynomial::evals_prefix(&kernel.equality_point[round + 1..], pairs).unwrap();
        let tau = kernel.equality_point[round];
        for (pair, equality) in tail.into_iter().enumerate() {
            let left = pair * 2;
            let (w0, w1) = (kernel.witness.get(left), kernel.witness.get(left + 1));
            let (l0, l1) = kernel.linear.pair(left).unwrap();
            let (n0, n1) = kernel.negative_binary.pair(left).unwrap();
            for (integer, value) in evaluations.iter_mut().enumerate() {
                let x = P::from_u64(integer as u64);
                let interpolate = |a: P, b: P| a + (b - a) * x;
                let other = if remaining == 2 {
                    x
                } else if pair >= remaining / 4 {
                    P::one()
                } else {
                    P::zero()
                };
                let eq = kernel.equality_prefix
                    * equality
                    * ((P::one() - tau) * (P::one() - x) + tau * x);
                *value += selected_root_integrand(
                    interpolate(w0, w1),
                    interpolate(l0, l1),
                    interpolate(n0, n1),
                    eq,
                    other,
                    kernel.range_batch,
                );
            }
        }
    }
    UnivariatePoly::from_evals(&evaluations)
}

#[test]
#[ignore = "explicit host-locked arithmetic measurement; not a PCS proof"]
fn matched_base_and_optimized_round_arithmetic() {
    let setup = Instant::now();
    let material = material();
    eprintln!(
        "selected-root-arithmetic-material-seconds:{}",
        setup.elapsed().as_secs_f64()
    );
    for pass in 0..3 {
        let prepare = Instant::now();
        let rounds = 18;
        let size = 1usize << rounds;
        let live = size - 3;
        let digits = (0..live)
            .map(|i| {
                let value = (i * 11) ^ (i >> 4);
                if i < size / 2 {
                    (value % 16) as i8 - 8
                } else {
                    (value % 8) as i8 - 4
                }
            })
            .collect::<Vec<_>>();
        let entries = (0..size)
            .map(|i| (i, P::from_u64((i % 17 + 1) as u64)))
            .collect::<Vec<_>>();
        let claim = entries
            .iter()
            .take(live)
            .zip(&digits)
            .fold(P::zero(), |sum, ((_, l), &w)| {
                sum + *l * P::from_i64(i64::from(w))
            });
        let mut kernel = SelectedRootKernel::new(
            material.clone(),
            digits,
            NativeRootWeights::new(size, entries, claim).unwrap(),
            Vec::new(),
            vec![P::from_u64(3); rounds],
            P::from_u64(17),
        )
        .unwrap();
        eprintln!("selected-root-arithmetic-prepare:pass={pass};seconds={};domain={size};live={live};first-witness-bytes={}",prepare.elapsed().as_secs_f64(),kernel.witness.len());
        let mut baseline_seconds = 0.0;
        let mut optimized_seconds = 0.0;
        let mut bind_seconds = 0.0;
        for round in 0..rounds {
            let (reference, actual, baseline_time, optimized_time) = if pass % 2 == 0 {
                let start = Instant::now();
                let reference = black_box(base_round(&kernel, round));
                let baseline_time = start.elapsed().as_secs_f64();
                let start = Instant::now();
                let actual = black_box(kernel.round_polynomial(round, kernel.claim).unwrap());
                let optimized_time = start.elapsed().as_secs_f64();
                (reference, actual, baseline_time, optimized_time)
            } else {
                let start = Instant::now();
                let actual = black_box(kernel.round_polynomial(round, kernel.claim).unwrap());
                let optimized_time = start.elapsed().as_secs_f64();
                let start = Instant::now();
                let reference = black_box(base_round(&kernel, round));
                let baseline_time = start.elapsed().as_secs_f64();
                (reference, actual, baseline_time, optimized_time)
            };
            assert_eq!(reference.coefficients(), actual.coefficients());
            assert_eq!(actual.coefficients().len(), 19);
            baseline_seconds += baseline_time;
            optimized_seconds += optimized_time;
            let start = Instant::now();
            kernel
                .bind_challenge(round, P::from_u64((round + 5) as u64))
                .unwrap();
            let bind_time = start.elapsed().as_secs_f64();
            bind_seconds += bind_time;
            eprintln!("selected-root-arithmetic-round:pass={pass};round={round};base={baseline_time};optimized={optimized_time};bind={bind_time};bound-witness-bytes={}",kernel.witness.len()*std::mem::size_of::<P>());
        }
        kernel.finish().unwrap();
        black_box(kernel.witness_evaluation().unwrap());
        eprintln!("selected-root-arithmetic-total:pass={pass};base={baseline_seconds};optimized={optimized_seconds};shared-bind={bind_seconds};qualification=test-only-arithmetic-same-state-not-full-PCS;order={}",if pass%2==0 {"BASE-first"} else {"HEAD-first"});
    }
}
