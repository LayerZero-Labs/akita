use super::*;

/// Enclosures `[lo, hi]` at scale `2^56` of the real and imaginary parts of
/// `exp(i pi t / d)` for `t in 0..2d`, from half-angle square roots and
/// interval products. Shares nothing with the predicate's root tables, which
/// come from a Taylor series over an enclosure of `pi`.
fn unit_root_enclosures(d: usize) -> Vec<[i128; 4]> {
    const ONE: i128 = 1 << 56;
    let ceil_sqrt = |x: u128| x.isqrt() + u128::from(x.isqrt().pow(2) != x);
    let mul = |a: (i128, i128), b: (i128, i128)| {
        let products = [a.0 * b.0, a.0 * b.1, a.1 * b.0, a.1 * b.1];
        let lo = products.into_iter().min().unwrap();
        let hi = products.into_iter().max().unwrap();
        (lo, hi)
    };
    // `generators[m]` encloses `exp(i pi / 2^m)`: -1, i, and then
    // `cos(x / 2) = sqrt((1 + cos x) / 2)`, `sin(x / 2) = sqrt((1 - cos x) / 2)`.
    let mut generators = vec![[-ONE, -ONE, 0, 0], [0, 0, ONE, ONE]];
    while 1 << (generators.len() - 1) < d {
        let [cos_lo, cos_hi, _, _] = *generators.last().unwrap();
        let half = |x: i128| (x * ONE) as u128;
        generators.push([
            (half(ONE + cos_lo) / 2).isqrt() as i128,
            ceil_sqrt(half(ONE + cos_hi).div_ceil(2)) as i128,
            (half(ONE - cos_hi) / 2).isqrt() as i128,
            ceil_sqrt(half(ONE - cos_lo).div_ceil(2)) as i128,
        ]);
    }
    let log_d = generators.len() - 1;
    (0..2 * d)
        .map(|t| {
            let mut root = [ONE, ONE, 0, 0];
            for (m, generator) in generators.iter().enumerate() {
                // Bit `log_d - m` of `t` contributes the angle `pi / 2^m`.
                if (t >> (log_d - m)) & 1 == 0 {
                    continue;
                }
                let (re, im) = ((root[0], root[1]), (root[2], root[3]));
                let (g_re, g_im) = ((generator[0], generator[1]), (generator[2], generator[3]));
                let (rr, ii) = (mul(re, g_re), mul(im, g_im));
                let (ri, ir) = (mul(re, g_im), mul(im, g_re));
                root = [
                    (rr.0 - ii.1).div_euclid(ONE),
                    -(ii.0 - rr.1).div_euclid(ONE),
                    (ri.0 + ir.0).div_euclid(ONE),
                    -(-(ri.1 + ir.1)).div_euclid(ONE),
                ];
            }
            root
        })
        .collect()
}

/// Every root-table entry is within the row's `root_coordinate_error_units`
/// of the true coordinate, and every decoded challenge is below the threshold,
/// both judged by enclosures that share no code with the predicate.
#[test]
fn operator_norm_draws_stay_below_the_threshold_under_independent_enclosures() {
    let mut rng = SplitMix(7);
    for (d, config, rejection) in operator_norm_families() {
        let roots = unit_root_enclosures(d);
        let ChallengePolicy::OperatorNorm { table, .. } =
            ChallengePolicy::new(d, &config, Some(rejection)).unwrap()
        else {
            panic!("operator-norm policy expected");
        };
        // Table entries are at scale 2^48 and the enclosures at 2^56.
        let error = i128::from(rejection.root_coordinate_error_units) << 8;
        for (t, root) in roots.iter().enumerate() {
            let (sin, cos) = (std::f64::consts::PI * t as f64 / d as f64).sin_cos();
            let entries = [table.base_cos_i64(t), table.base_sin_i64(t)];
            for ((lo, hi, value), entry) in [(root[0], root[1], cos), (root[2], root[3], sin)]
                .into_iter()
                .zip(entries)
            {
                let value = (value * 2f64.powi(56)) as i128;
                assert!(lo <= hi && hi - lo < 1 << 8, "d = {d}, t = {t}");
                assert!(lo - 64 <= value && value <= hi + 64, "d = {d}, t = {t}");
                let entry = i128::from(entry) << 8;
                assert!(
                    hi - error <= entry && entry <= lo + error,
                    "d = {d}, t = {t}"
                );
            }
        }
        let stream = layout(d, &config, Some(rejection), 48).unwrap();
        let message = rng.message(stream.message_len());
        let threshold_sq = (i128::from(rejection.threshold) << 56).pow(2);
        for challenge in stream.decode(&message).unwrap().unwrap() {
            for k in 0..d {
                let (mut re, mut im) = ((0, 0), (0, 0));
                for (&position, &coeff) in challenge.positions.iter().zip(&challenge.coeffs) {
                    let root = roots[(2 * k + 1) * position as usize % (2 * d)];
                    let coeff = i128::from(coeff);
                    let scaled = |lo: i128, hi: i128| (coeff * lo).min(coeff * hi);
                    re = (
                        re.0 + scaled(root[0], root[1]),
                        re.1 - scaled(-root[0], -root[1]),
                    );
                    im = (
                        im.0 + scaled(root[2], root[3]),
                        im.1 - scaled(-root[2], -root[3]),
                    );
                }
                let upper = |(lo, hi): (i128, i128)| lo.abs().max(hi.abs()).pow(2);
                assert!(
                    upper(re) + upper(im) <= threshold_sq,
                    "d = {d}, frequency {k}: {challenge:?}"
                );
            }
        }
    }
}

/// On uniform shell elements the predicate accepts at least as often as the
/// pool is sized for, and the pool is sized for at least the certified set.
#[test]
fn measured_acceptance_is_above_the_sizing_and_certified_rates() {
    let mut rng = SplitMix(8);
    for row in OPERATOR_NORM_CERTIFICATES {
        let (d, config) = (row.ring_dimension, row.config);
        let shell = SparseChallengeShell::new(d, &config, Some(row.rejection)).unwrap();
        let ChallengePolicy::OperatorNorm { threshold, table } =
            ChallengePolicy::new(d, &config, Some(row.rejection)).unwrap()
        else {
            panic!("operator-norm policy expected");
        };
        let samples = 40_000u32;
        let mut accepted = 0u32;
        let mut slots: Vec<u32> = (0..d as u32).collect();
        for _ in 0..samples {
            for i in 0..config.weight() {
                slots.swap(i, i + (rng.next() % (d - i) as u64) as usize);
            }
            let coeffs: Vec<i8> = (0..config.weight())
                .map(|i| {
                    let magnitude = if i < config.count_pm1 { 1 } else { 2 };
                    if rng.next() & 1 == 0 {
                        magnitude
                    } else {
                        -magnitude
                    }
                })
                .collect();
            accepted += u32::from(
                table
                    .accept_strict_parts(&slots[..config.weight()], &coeffs, u64::from(threshold))
                    .unwrap(),
            );
        }
        let measured = f64::from(accepted) / f64::from(samples);
        let in_range = shell.rank_space as f64 / 2f64.powi(shell.rank_bits as i32);
        let sizing = row.pool.accept.0 as f64 / row.pool.accept.1 as f64 / in_range;
        let certified =
            2f64.powi(row.accepted_set_bits as i32 - shell.candidate_bits as i32) / in_range;
        assert!(certified <= sizing, "d = {d}: {certified} > {sizing}");
        assert!(sizing <= measured, "d = {d}: {sizing} > {measured}");
    }
}
