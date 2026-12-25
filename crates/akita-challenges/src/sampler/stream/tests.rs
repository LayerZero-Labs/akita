use super::*;
use crate::operator_norm::OPERATOR_NORM_CERTIFICATES;
use crate::{D128_SELECTIVE_L2_CHALLENGE_CONFIG, D64_SELECTIVE_L2_CHALLENGE_CONFIG};

struct SplitMix(u64);

impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn message(&mut self, len: usize) -> Vec<u8> {
        (0..len).map(|_| self.next() as u8).collect()
    }
}

/// Lay out `count` challenges of one family.
fn layout(
    ring_d: usize,
    config: &SparseChallengeConfig,
    rejection: Option<OperatorNormRejection>,
    count: usize,
) -> Result<SparseChallengeStream, AkitaError> {
    SparseChallengeShell::new(ring_d, config, rejection)?.stream(count)
}

fn production_families() -> Vec<(usize, SparseChallengeConfig, u32)> {
    [
        (64, 128),
        (128, 129),
        (256, 131),
        (512, 132),
        (1024, 131),
        (2048, 131),
    ]
    .into_iter()
    .map(|(d, bits)| {
        (
            d,
            SparseChallengeConfig::production_for_ring_dim(d).unwrap(),
            bits,
        )
    })
    .collect()
}

fn operator_norm_families() -> Vec<(usize, SparseChallengeConfig, OperatorNormRejection)> {
    OPERATOR_NORM_CERTIFICATES
        .iter()
        .map(|row| (row.ring_dimension, row.config, row.rejection))
        .collect()
}

/// Colexicographic rank of an increasing subset.
fn colex_rank(subset: &[u32]) -> u128 {
    subset
        .iter()
        .enumerate()
        .map(|(i, &c)| binomial(c as usize, i + 1).unwrap())
        .sum()
}

/// Re-encode a decoded challenge as its candidate integer `(signs, rank)`.
fn encode(stream: &SparseChallengeStream, challenge: &SparseChallenge) -> (u128, u128) {
    let a = stream.shell.config.count_pm1;
    let (pm1, pm2) = challenge.positions.split_at(a);
    assert!(pm1.windows(2).all(|w| w[0] < w[1]));
    assert!(pm2.windows(2).all(|w| w[0] < w[1]));
    let pm2_slots = pm2
        .iter()
        .map(|&p| {
            assert!(!pm1.contains(&p));
            p - pm1.iter().filter(|&&q| q < p).count() as u32
        })
        .collect::<Vec<_>>();
    let rank = colex_rank(pm1) + stream.shell.pm1_rank_space * colex_rank(&pm2_slots);
    let signs = challenge
        .coeffs
        .iter()
        .enumerate()
        .map(|(t, &c)| {
            assert_eq!(c.unsigned_abs(), if t < a { 1 } else { 2 });
            u128::from(c < 0) << t
        })
        .sum();
    (signs, rank)
}

fn assert_round_trip(
    stream: &SparseChallengeStream,
    message: &[u8],
    challenges: &[SparseChallenge],
) {
    let weight = stream.shell.config.weight();
    for (index, challenge) in challenges.iter().enumerate() {
        challenge.validate_dyn(stream.shell.ring_d).unwrap();
        let start = index * stream.shell.candidate_bits;
        let (signs, rank) = encode(stream, challenge);
        assert_eq!(signs, read_bits(message, start, weight as u32).unwrap());
        assert_eq!(
            rank,
            read_bits(message, start + weight, stream.shell.rank_bits).unwrap()
        );
    }
}

#[test]
fn unfiltered_widths_match_the_production_ladder() {
    for (d, config, bits) in production_families() {
        let stream = layout(d, &config, None, 3).unwrap();
        assert_eq!(stream.set_bits(), bits, "d = {d}");
        assert_eq!(stream.candidate_bits(), bits as usize, "d = {d}");
        assert_eq!(stream.candidates(), 3);
        assert_eq!(stream.message_len(), (3 * bits as usize).div_ceil(64) * 8);
    }
}

#[test]
fn operator_norm_pools_match_the_specification() {
    let (d64, c64, r64) = (
        64,
        D64_SELECTIVE_L2_CHALLENGE_CONFIG,
        OperatorNormRejection::D64_SELECTIVE_L2,
    );
    let (d128, c128, r128) = (
        128,
        D128_SELECTIVE_L2_CHALLENGE_CONFIG,
        OperatorNormRejection::D128_SELECTIVE_L2,
    );
    for (count, pool, bytes) in [
        (4, 297, 4864),
        (6, 327, 5360),
        (8, 357, 5848),
        (64, 942, 15432),
    ] {
        let stream = layout(d64, &c64, Some(r64), count).unwrap();
        assert_eq!(stream.candidate_bits(), 131);
        assert_eq!(stream.set_bits(), 128);
        assert_eq!(stream.candidates(), pool, "D64 count {count}");
        assert_eq!(stream.message_len(), bytes, "D64 count {count}");
    }
    for (count, pool, bytes) in [(8, 172, 2800), (64, 567, 9216)] {
        let stream = layout(d128, &c128, Some(r128), count).unwrap();
        assert_eq!(stream.candidate_bits(), 130);
        assert_eq!(stream.set_bits(), 128);
        assert_eq!(stream.candidates(), pool, "D128 count {count}");
        assert_eq!(stream.message_len(), bytes, "D128 count {count}");
    }
    let c256 = SparseChallengeConfig::pm1_only(23);
    let r256 = OperatorNormRejection::D256_PROJECTED_L2;
    for (count, pool, bytes) in [(8, 455, 7512), (64, 1151, 18992)] {
        let stream = layout(256, &c256, Some(r256), count).unwrap();
        assert_eq!(stream.candidate_bits(), 132);
        assert_eq!(stream.set_bits(), 129);
        assert_eq!(stream.candidates(), pool, "D256 count {count}");
        assert_eq!(stream.message_len(), bytes, "D256 count {count}");
    }
    let c512 = SparseChallengeConfig::pm1_only(19);
    let r512 = OperatorNormRejection::D512_PROJECTED_L2;
    for (count, pool, bytes) in [(8, 161, 2680), (64, 544, 9048)] {
        let stream = layout(512, &c512, Some(r512), count).unwrap();
        assert_eq!(stream.candidate_bits(), 133);
        assert_eq!(stream.set_bits(), 132);
        assert_eq!(stream.candidates(), pool, "D512 count {count}");
        assert_eq!(stream.message_len(), bytes, "D512 count {count}");
    }
}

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

#[test]
fn unfiltered_decode_inverts_the_rank() {
    let mut rng = SplitMix(1);
    for (d, config, _) in production_families() {
        let stream = layout(d, &config, None, 37).unwrap();
        for _ in 0..8 {
            let message = rng.message(stream.message_len());
            let challenges = stream.decode(&message).unwrap().unwrap();
            assert_eq!(challenges.len(), 37);
            assert_round_trip(&stream, &message, &challenges);
        }
    }
}

#[test]
fn unfiltered_extreme_messages_decode() {
    for (d, config, _) in production_families() {
        let stream = layout(d, &config, None, 5).unwrap();
        for fill in [0x00, 0xff] {
            let message = vec![fill; stream.message_len()];
            let challenges = stream.decode(&message).unwrap().unwrap();
            assert_round_trip(&stream, &message, &challenges);
        }
    }
}

#[test]
fn word_reader_matches_the_little_endian_bit_stream() {
    let message = SplitMix(5).message(40);
    let bit = |i: usize| u128::from((message[i / 8] >> (i % 8)) & 1);
    for offset in 0..=(320 - 128) {
        for width in [0u32, 1, 7, 63, 64, 65, 127, 128] {
            let expected: u128 = (0..width as usize).map(|t| bit(offset + t) << t).sum();
            assert_eq!(
                read_bits(&message, offset, width).unwrap(),
                expected,
                "offset {offset}, width {width}"
            );
        }
    }
    assert!(read_bits(&message, 320 - 64, 65).is_err());
    assert!(read_bits(&message, 0, 129).is_err());
}

#[test]
fn trailing_word_padding_is_ignored() {
    for (d, config, bits) in production_families() {
        let stream = layout(d, &config, None, 3).unwrap();
        let mut message = SplitMix(6).message(stream.message_len());
        let before = stream.decode(&message).unwrap();
        for i in 3 * bits as usize..8 * message.len() {
            message[i / 8] ^= 1 << (i % 8);
        }
        assert_eq!(stream.decode(&message).unwrap(), before, "d = {d}");
    }
}

#[test]
fn decode_rejects_a_wrong_length() {
    let config = SparseChallengeConfig::production_for_ring_dim(64).unwrap();
    let stream = layout(64, &config, None, 4).unwrap();
    assert!(stream.decode(&vec![0; stream.message_len() - 1]).is_err());
    assert!(stream.decode(&vec![0; stream.message_len() + 1]).is_err());
}

#[test]
fn replacing_one_candidate_changes_only_its_challenge() {
    let config = SparseChallengeConfig::production_for_ring_dim(64).unwrap();
    let stream = layout(64, &config, None, 12).unwrap();
    let mut message = SplitMix(2).message(stream.message_len());
    let before = stream.decode(&message).unwrap().unwrap();
    // Candidate 7 occupies bits [7 * 128, 8 * 128), bytes 112..128.
    for byte in &mut message[112..128] {
        *byte ^= 0x5a;
    }
    let after = stream.decode(&message).unwrap().unwrap();
    for index in 0..12 {
        assert_eq!(before[index] == after[index], index != 7, "index {index}");
    }
}

#[test]
fn operator_norm_decode_accepts_only_predicate_challenges() {
    let mut rng = SplitMix(3);
    for ((d, config, rejection), count) in operator_norm_families()
        .into_iter()
        .flat_map(|family| [(family, 6), (family, 900)])
    {
        let stream = layout(d, &config, Some(rejection), count).unwrap();
        #[cfg(feature = "parallel")]
        {
            assert_eq!(stream.parallel(), count == 900 && !capture_enabled());
        }
        let ChallengePolicy::OperatorNorm { threshold, table } =
            ChallengePolicy::new(d, &config, Some(rejection)).unwrap()
        else {
            panic!("operator-norm policy expected");
        };
        for _ in 0..4 {
            let message = rng.message(stream.message_len());
            let challenges = stream.decode(&message).unwrap().unwrap();
            assert_eq!(challenges.len(), count);
            let binomials = BinomialTable::new(d, config.count_pm1.max(config.count_pm2)).unwrap();
            let decoder = CandidateDecoder {
                advice: Advice::Off,
                stream: &stream,
                message: &message,
                binomials: &binomials,
            };
            let expected = (0..stream.candidates())
                .filter_map(|index| decoder.candidate(index).unwrap())
                .filter(|c| {
                    table
                        .accept_strict_parts(&c.positions, &c.coeffs, u64::from(threshold))
                        .unwrap()
                })
                .take(count)
                .collect::<Vec<_>>();
            assert_eq!(challenges, expected);
        }
    }
}

#[test]
fn operator_norm_pool_runs_out_closed() {
    for (d, config, rejection) in operator_norm_families() {
        let stream = layout(d, &config, Some(rejection), 4).unwrap();
        // Every rank field is all ones, above the shell's rank space.
        let message = vec![0xff; stream.message_len()];
        assert_eq!(stream.decode(&message).unwrap(), None);
    }
}

#[test]
fn large_unfiltered_decode_matches_per_candidate_decode() {
    let config = SparseChallengeConfig::production_for_ring_dim(128).unwrap();
    let stream = layout(128, &config, None, 2048).unwrap();
    let message = SplitMix(4).message(stream.message_len());
    let challenges = stream.decode(&message).unwrap().unwrap();
    let binomials = BinomialTable::new(128, 31).unwrap();
    let decoder = CandidateDecoder {
        advice: Advice::Off,
        stream: &stream,
        message: &message,
        binomials: &binomials,
    };
    for (index, challenge) in challenges.iter().enumerate() {
        assert_eq!(Some(challenge.clone()), decoder.candidate(index).unwrap());
    }
}

#[test]
fn unsupported_families_are_setup_errors() {
    let config = SparseChallengeConfig::production_for_ring_dim(64).unwrap();
    assert!(layout(64, &config, None, 0).is_err());
    assert!(layout(4096, &SparseChallengeConfig::pm1_only(8), None, 1).is_err());
    assert!(layout(
        64,
        &config,
        Some(OperatorNormRejection::D64_SELECTIVE_L2),
        1
    )
    .is_err());
}

/// The pool search the closed form replaced: doubling and bisection for the
/// least Chernoff pool, then a linear scan for the least union-bound pool.
fn pool_len_by_scan(count: usize, rates: &PoolRates) -> Result<usize, AkitaError> {
    let overflow = || AkitaError::InvalidSetup("operator-norm pool size overflow".into());
    let (u, v) = rates.accept;
    let (r_num, r_den) = rates.fail_bits;
    let w = u128::try_from(count).map_err(|_| overflow())?;
    let chernoff = |b: u128| -> Option<bool> {
        let bu = b.checked_mul(u)?;
        let wv = w.checked_mul(v)?;
        if bu <= wv {
            return Some(false);
        }
        let gap = bu - wv;
        Some(
            gap.checked_mul(gap)?
                >= POOL_CHERNOFF_SCALE
                    .checked_mul(b)?
                    .checked_mul(u)?
                    .checked_mul(v)?,
        )
    };
    let mut high = w.max(1);
    while !chernoff(high).ok_or_else(overflow)? {
        high = high
            .checked_mul(2)
            .filter(|&b| b <= MAX_POOL_CANDIDATES)
            .ok_or_else(overflow)?;
    }
    let mut low = w;
    while low < high {
        let mid = low + (high - low) / 2;
        if chernoff(mid).ok_or_else(overflow)? {
            high = mid;
        } else {
            low = mid + 1;
        }
    }
    let union = |b: u128| -> Option<bool> {
        let tail = b.checked_sub(w)?.checked_add(1)?;
        let bitlen = u128::from(u128::BITS - b.leading_zeros());
        let rhs = w
            .checked_sub(1)?
            .checked_mul(bitlen)?
            .checked_add(POOL_FAILURE_BITS)?;
        Some(tail.checked_mul(r_num)? >= rhs.checked_mul(r_den)?)
    };
    let pool = (w..high)
        .find(|&b| union(b).unwrap_or(false))
        .unwrap_or(high);
    usize::try_from(pool).map_err(|_| overflow())
}

fn production_pool_rates() -> Vec<PoolRates> {
    OPERATOR_NORM_CERTIFICATES
        .iter()
        .map(|row| row.pool)
        .collect()
}

fn assert_pool_matches_scan(rates: &PoolRates, count: usize) {
    assert_eq!(
        pool_len(count, rates).ok(),
        pool_len_by_scan(count, rates).ok(),
        "count {count}"
    );
}

#[test]
fn closed_form_pool_matches_the_scan() {
    for rates in production_pool_rates() {
        for count in 0..=4096 {
            assert_pool_matches_scan(&rates, count);
        }
        for bits in 12..=20 {
            for count in [(1 << bits) - 1, 1 << bits, (1 << bits) + 1, 3 << (bits - 2)] {
                assert_pool_matches_scan(&rates, count);
            }
        }
        // Both searches reject a count whose doubled pool passes the cap.
        let (mut largest, mut rejected) = (1usize, 1usize << 32);
        while rejected - largest > 1 {
            let mid = largest + (rejected - largest) / 2;
            if pool_len(mid, &rates).is_ok() {
                largest = mid;
            } else {
                rejected = mid;
            }
        }
        assert!(pool_len(largest, &rates).unwrap() as u128 <= MAX_POOL_CANDIDATES);
        for count in [largest + 1, largest + 2, 1 << 32, usize::MAX] {
            assert!(pool_len(count, &rates).is_err(), "count {count}");
            assert_pool_matches_scan(&rates, count);
        }
    }
}

#[test]
#[ignore = "exhaustive over 2^16 counts; about 16 s in release"]
fn closed_form_pool_matches_the_scan_exhaustively() {
    for rates in production_pool_rates() {
        for count in 0..=1 << 16 {
            assert_pool_matches_scan(&rates, count);
        }
    }
}

#[test]
fn checked_subset_positions_have_the_exact_transcript_rank() {
    for (n, k) in [(64, 31), (128, 31), (512, 19), (128, 127)] {
        let table = BinomialTable::new(n, k).unwrap();
        for shift in [0, 1, n - k] {
            let positions = (shift..shift + k).collect::<Vec<_>>();
            let rank = positions
                .iter()
                .enumerate()
                .map(|(i, &p)| binomial(p, i + 1).unwrap())
                .sum::<u128>();
            let mut words = vec![0u64; k.div_ceil(4)];
            for (i, &position) in positions.iter().enumerate() {
                words[i / 4] |= (position as u64) << (16 * (i % 4));
            }
            let mut actual = vec![0u32; k];
            table
                .check_positions(rank, n, &words, 0, &mut actual)
                .unwrap();
            assert_eq!(
                actual.iter().map(|&x| x as usize).collect::<Vec<_>>(),
                positions
            );
            assert!(table
                .check_positions(rank ^ 1, n, &words, 0, &mut actual)
                .is_err());
            assert!(table.check_positions(rank, n, &[], 0, &mut actual).is_err());
            let mut duplicate = words.clone();
            duplicate[0] = (duplicate[0] & !(65535u64 << 16)) | ((duplicate[0] & 65535) << 16);
            assert!(table
                .check_positions(rank, n, &duplicate, 0, &mut actual)
                .is_err());
            let mut outside = words.clone();
            outside[0] = (outside[0] & !65535) | n as u64;
            assert!(table
                .check_positions(rank, n, &outside, 0, &mut actual)
                .is_err());
        }
    }
}

#[path = "hint_tests.rs"]
mod hint_tests;
