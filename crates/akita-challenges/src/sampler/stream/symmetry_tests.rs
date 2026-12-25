use super::*;
use std::f64::consts::PI;

const SIGNED: FoldChallengeSymmetry = FoldChallengeSymmetry::SignedAutomorphism;

/// Every challenge with `a` coefficients ±1 and `b` coefficients ±2 in
/// dimension `d`, in increasing order of the support masks.
fn shell_elements(d: usize, a: usize, b: usize) -> Vec<SparseChallenge> {
    let masks = |weight: u32, avoid: u32| {
        (0u32..1 << d).filter(move |mask| mask.count_ones() == weight && mask & avoid == 0)
    };
    let positions = |mask: u32| (0..d as u32).filter(move |&p| mask >> p & 1 == 1);
    let mut elements = Vec::new();
    for pm1 in masks(a as u32, 0) {
        for pm2 in masks(b as u32, pm1) {
            for signs in 0u32..1 << (a + b) {
                let support: Vec<u32> = positions(pm1).chain(positions(pm2)).collect();
                let coeffs = (0..a + b).map(|i| {
                    let magnitude = if i < a { 1 } else { 2 };
                    if signs >> i & 1 == 1 {
                        -magnitude
                    } else {
                        magnitude
                    }
                });
                elements.push(SparseChallenge {
                    positions: support.into_iter().collect(),
                    coeffs: coeffs.collect(),
                });
            }
        }
    }
    elements
}

fn dense(challenge: &SparseChallenge, d: usize) -> Vec<i64> {
    let mut out = vec![0; d];
    for (&position, &coeff) in challenge.positions.iter().zip(&challenge.coeffs) {
        out[position as usize] = i64::from(coeff);
    }
    out
}

/// `M^T M` for the negacyclic multiplication matrix `M` of `c`, whose column
/// `j` holds the coefficients of `c X^j`.
fn gram(c: &[i64]) -> Vec<i64> {
    let d = c.len();
    let column = |j: usize| (0..d).map(move |i| if i >= j { c[i - j] } else { -c[i + d - j] });
    let mut out = vec![0; d * d];
    for i in 0..d {
        for j in 0..d {
            out[i * d + j] = column(i).zip(column(j)).map(|(x, y)| x * y).sum();
        }
    }
    out
}

/// Exact sums, over an asymmetric base set, of `M^T M` and of the challenge,
/// for the base set itself and for every signed automorphism of it. Scalar
/// `E[M^T M]` is the norm check's response-mean identity for every source.
#[test]
fn signed_automorphisms_make_the_second_moment_scalar_and_the_mean_zero() {
    for (d, a, b) in [(8, 3, 1), (16, 3, 0)] {
        let shell = shell_elements(d, a, b);
        // A prefix in support order, and a predicate that correlates two signs.
        let base: Vec<_> = shell[..shell.len() / 2]
            .iter()
            .filter(|challenge| challenge.coeffs[0] > 0 && challenge.coeffs[1] > 0)
            .collect();
        let n = base.len() as i64;
        let kappa_sq = (a + 4 * b) as i64;
        let (mut base_gram, mut base_sum) = (vec![0; d * d], vec![0; d]);
        let (mut sym_gram, mut sym_sum) = (vec![0; d * d], vec![0; d]);
        for challenge in base {
            let c = dense(challenge, d);
            base_gram
                .iter_mut()
                .zip(gram(&c))
                .for_each(|(x, y)| *x += y);
            base_sum.iter_mut().zip(&c).for_each(|(x, y)| *x += y);
            for exponent in (1..2 * d).step_by(2) {
                for negate in [false, true] {
                    let image = challenge.signed_automorphism(d, exponent, negate).unwrap();
                    let c = dense(&image, d);
                    sym_gram.iter_mut().zip(gram(&c)).for_each(|(x, y)| *x += y);
                    sym_sum.iter_mut().zip(&c).for_each(|(x, y)| *x += y);
                }
            }
        }
        let scalar = |total: i64| {
            (0..d * d)
                .map(|index| if index % (d + 1) == 0 { total } else { 0 })
                .collect::<Vec<_>>()
        };
        assert_eq!(sym_gram, scalar(n * 2 * d as i64 * kappa_sq), "d = {d}");
        assert_eq!(sym_sum, vec![0; d], "d = {d}");
        // The base set breaks both symmetries, so the identity is the map's doing.
        assert_ne!(base_gram, scalar(n * kappa_sq), "d = {d}");
        assert_ne!(base_sum, vec![0; d], "d = {d}");
    }
}

/// `c(ζ_k)` for `ζ_k = exp(i π (2k + 1) / d)`, `k < d`.
fn spectrum(challenge: &SparseChallenge, d: usize) -> Vec<(f64, f64)> {
    (0..d)
        .map(|k| {
            challenge.positions.iter().zip(&challenge.coeffs).fold(
                (0.0, 0.0),
                |(re, im), (&position, &coeff)| {
                    let angle = PI * ((2 * k + 1) * position as usize % (2 * d)) as f64 / d as f64;
                    let coeff = f64::from(coeff);
                    (re + coeff * angle.cos(), im + coeff * angle.sin())
                },
            )
        })
        .collect()
}

/// Whether `image(ζ) = ε source(ζ^J)` at every root for some odd `J` and sign
/// `ε`, judged by evaluation alone.
fn is_signed_galois_image(image: &[(f64, f64)], source: &[(f64, f64)]) -> bool {
    let d = source.len();
    let close = |x: (f64, f64), y: (f64, f64), sign: f64| {
        (x.0 - sign * y.0).abs() < 1e-9 && (x.1 - sign * y.1).abs() < 1e-9
    };
    (1..2 * d).step_by(2).any(|exponent| {
        [1.0, -1.0].into_iter().any(|sign| {
            (0..d).all(|k| {
                close(
                    image[k],
                    source[(exponent * (2 * k + 1) % (2 * d)) / 2],
                    sign,
                )
            })
        })
    })
}

fn operator_norm(spectrum: &[(f64, f64)]) -> f64 {
    spectrum
        .iter()
        .map(|&(re, im)| re.hypot(im))
        .fold(0.0, f64::max)
}

/// A symmetrized message is the family's pool followed by one trailer per
/// challenge, and each challenge is a signed Galois image of the challenge
/// the pool alone decodes to: in the shell, with its operator norm.
#[test]
fn symmetrized_draws_are_signed_galois_images_of_the_pool_draws() {
    let mut rng = SplitMix(11);
    for (d, config, rejection) in operator_norm_families() {
        let pool_shell = SparseChallengeShell::new(d, &config, Some(rejection)).unwrap();
        let shell = pool_shell.with_symmetry(SIGNED).unwrap();
        assert_eq!(shell.symmetry(), SIGNED);
        let trailer = d.trailing_zeros() as usize + 1;
        for count in [1, 8, 64] {
            let pool = pool_shell.stream(count).unwrap();
            let stream = shell.stream(count).unwrap();
            assert_eq!(stream.candidates(), pool.candidates());
            let bits = pool.candidates() * pool.candidate_bits() + count * trailer;
            assert_eq!(stream.message_len(), bits.div_ceil(64) * 8, "D{d}");
        }
        let threshold = f64::from(rejection.threshold);
        let (pool, stream) = (pool_shell.stream(16).unwrap(), shell.stream(16).unwrap());
        let message = rng.message(stream.message_len());
        let drawn = stream.decode(&message).unwrap().unwrap();
        let sources = pool
            .decode(&message[..pool.message_len()])
            .unwrap()
            .unwrap();
        for (challenge, source) in drawn.iter().zip(&sources) {
            challenge.validate_dyn(d).unwrap();
            let magnitudes: Vec<u8> = challenge.coeffs.iter().map(|c| c.unsigned_abs()).collect();
            let expected: Vec<u8> = (0..config.weight())
                .map(|i| if i < config.count_pm1 { 1 } else { 2 })
                .collect();
            assert_eq!(magnitudes, expected, "D{d}");
            let (pm1, pm2) = challenge.positions.split_at(config.count_pm1);
            assert!(pm1.is_sorted() && pm2.is_sorted(), "D{d}");
            let (image, source) = (spectrum(challenge, d), spectrum(source, d));
            assert!(is_signed_galois_image(&image, &source), "D{d}");
            let norm = operator_norm(&image);
            assert!((norm - operator_norm(&source)).abs() < 1e-9, "D{d}");
            assert!(norm < threshold, "D{d}: {norm}");
        }
    }
}

/// Trailer `i` of a symmetrized message, read bit by bit from the bytes at
/// the documented offset `B K + i (log2(d) + 1)`; message bit `n` is bit
/// `n % 8` of byte `n / 8`.
fn trailer(message: &[u8], offset: usize, width: usize) -> usize {
    (0..width)
        .map(|bit| {
            let at = offset + bit;
            usize::from((message[at / 8] >> (at % 8)) & 1) << bit
        })
        .sum()
}

/// Dense `ε σ_J(c)`: the term `c_p X^p` maps to `c_p X^(J p)`, reduced by
/// `X^d = -1` as `X^(q d + r) = (-1)^q X^r`.
fn signed_galois_image(c: &SparseChallenge, d: usize, exponent: usize, negate: bool) -> Vec<i64> {
    let mut out = vec![0; d];
    for (&position, &coeff) in c.positions.iter().zip(&c.coeffs) {
        let power = exponent * position as usize;
        let sign = if (power / d) % 2 == 1 { -1 } else { 1 };
        let sign = if negate { -sign } else { sign };
        out[power % d] += sign * i64::from(coeff);
    }
    out
}

/// Spec vectors for the trailer layout: challenge `i` takes its own trailer,
/// with `ε` in the low bit and `J = 2k + 1` from the rest, at counts whose
/// trailers straddle `u64` words.
#[test]
fn each_challenge_takes_the_signed_automorphism_its_own_trailer_names() {
    let mut rng = SplitMix(12);
    for (d, config, rejection) in operator_norm_families() {
        let pool_shell = SparseChallengeShell::new(d, &config, Some(rejection)).unwrap();
        let shell = pool_shell.with_symmetry(SIGNED).unwrap();
        let width = d.trailing_zeros() as usize + 1;
        for count in [3, 8, 37] {
            let (pool, stream) = (
                pool_shell.stream(count).unwrap(),
                shell.stream(count).unwrap(),
            );
            let message = rng.message(stream.message_len());
            let drawn = stream.decode(&message).unwrap().unwrap();
            let sources = pool
                .decode(&message[..pool.message_len()])
                .unwrap()
                .unwrap();
            let start = pool.candidates() * pool.candidate_bits();
            for (i, (challenge, source)) in drawn.iter().zip(&sources).enumerate() {
                let value = trailer(&message, start + i * width, width);
                let expected = signed_galois_image(source, d, 2 * (value >> 1) + 1, value & 1 == 1);
                assert_eq!(
                    dense(challenge, d),
                    expected,
                    "D{d} count {count} challenge {i}"
                );
            }
        }
    }
}
