use super::{reference::*, *};
use akita_params::{basis_weights, BasisMode};
use jolt_field::{
    Ext2, Fp32, Fp64, FpExt4, FpExt8, Prime32Offset99 as F32, Prime64Offset59 as F64,
};
use rand::{rngs::StdRng, RngCore, SeedableRng};

type E32 = FpExt4<F32>;
type E64 = Ext2<F64>;

fn sample<F: Field, E: ExtField<F>>(rng: &mut StdRng) -> E {
    E::from_base_fn(|_| F::from_u64(rng.next_u64()))
}

fn group<F: Field, E: ExtField<F>>(
    rng: &mut StdRng,
    s: usize,
    rho: usize,
    claims: usize,
) -> Group<F, E> {
    let point =
        [rho.ilog2(), s.ilog2(), 1, 1].map(|bits| (0..bits).map(|_| sample::<F, E>(rng)).collect());
    let gamma = (0..claims).map(|_| sample::<F, E>(rng)).collect();
    let mut row = || (0..s).map(|_| F::from_u64(rng.next_u64())).collect();
    let pairs = (0..claims * 2)
        .map(|_| Pair {
            f: (0..2 * rho).map(|_| row()).collect(),
            c: row(),
        })
        .collect();
    Group {
        point,
        gamma,
        pairs,
    }
}

struct Case<F, E> {
    inputs: Vec<Group<F, E>>,
    fold: Fold<F, E>,
    maps: GaloisCollapse<F, E>,
    mode: BasisMode,
    tau: E,
    alpha: E,
    s: usize,
}

fn cases<F: PseudoMersenne, E: FpExtEncoding<F>>(check: fn(&Case<F, E>)) {
    let mut rng = StdRng::seed_from_u64(0x6105_c011_a95e);
    for mode in [BasisMode::Lagrange, BasisMode::Monomial] {
        for s in [4 * E::DEGREE, 64] {
            let inputs = vec![group(&mut rng, s, 1, 2), group(&mut rng, s, 2, 1)];
            let tau = sample::<F, E>(&mut rng);
            let alpha = sample::<F, E>(&mut rng);
            let fold = Fold::evaluate(&inputs, mode, tau, alpha).unwrap();
            let maps = GaloisCollapse::new(s).unwrap();
            check(&Case {
                inputs,
                fold,
                maps,
                mode,
                tau,
                alpha,
                s,
            });
        }
    }
}

// Each identity runs on exactly the same seeded folds for both profiles.
macro_rules! identity {
    ($name:ident, |$case:ident| $body:block) => {
        #[test]
        fn $name() {
            fn check<F: PseudoMersenne, E: FpExtEncoding<F>>($case: &Case<F, E>) $body
            cases::<F32,E32>(check);
            cases::<F64,E64>(check);
        }
    };
}

#[test]
fn signed_permutations_match_exponentiation() {
    fn check<F: PseudoMersenne, E: FpExtEncoding<F>>() {
        let maps = GaloisCollapse::<F, E>::new(64).unwrap();
        let k = E::DEGREE;
        let mut rng = StdRng::seed_from_u64(991);
        let basis = (0..k).map(|b| E::from_base_fn(|j| F::from_bool(j == b)));
        for x in basis.chain((0..8).map(|_| sample::<F, E>(&mut rng))) {
            for d in (0..k).chain([k, usize::MAX]) {
                assert_eq!(maps.frobenius(x, d).unwrap(), x.frobenius_pow(d));
                assert_eq!(
                    maps.inverse_frobenius(x, d).unwrap(),
                    x.frobenius_inv_pow(d)
                );
            }
        }
    }
    check::<F32, E32>();
    check::<F64, E64>();
    check::<F32, Ext2<F32>>();
    check::<F64, FpExt4<F64>>();
}

identity!(embedding_is_multiplicative, |case| {
    let ring = Ring::<F, E>::new(case.s).unwrap();
    let mut x = vec![F::one(); case.s];
    let mut y = x.clone();
    case.maps.iota(case.tau, &mut x).unwrap();
    case.maps.iota(case.alpha, &mut y).unwrap();
    assert_eq!(x, ring.iota(case.tau));
    assert_eq!(y, ring.iota(case.alpha));
    assert_eq!(mul(&x, &y).unwrap(), ring.iota(case.tau * case.alpha));
});

identity!(trace_adjoint_p1_and_p2, |case| {
    let ring = Ring::<F, E>::new(case.s).unwrap();
    let x = case.tau;
    let inv_k = F::from_u64(E::DEGREE as u64).inverse().unwrap();
    assert_eq!(case.maps.project(&ring.iota(x)).unwrap(), x.mul_base(inv_k));
    for j in 0..case.s {
        let y = ring.monomial(j, false).unwrap();
        assert_eq!(case.maps.project(&y).unwrap(), ring.project(&y).unwrap());
    }
    for pair in case.inputs.iter().flat_map(|g| &g.pairs) {
        let y = &pair.c;
        let p = case.maps.project(y).unwrap();
        assert_eq!(p, ring.project(y).unwrap());
        let xy = mul(&ring.iota(x), y).unwrap();
        assert_eq!(case.maps.project(&xy).unwrap(), x * p);
        let trace: E = (0..E::DEGREE).map(|d| p.frobenius_pow(d)).sum();
        assert_eq!(trace, E::lift_base(y[0]));
    }
});

identity!(weights_commute_with_frobenius, |case| {
    for axis in case.inputs.iter().flat_map(|g| &g.point) {
        let weights = basis_weights(axis, case.mode).unwrap();
        for d in 0..E::DEGREE {
            let point: Vec<_> = axis.iter().map(|x| x.frobenius_pow(d)).collect();
            let conjugated: Vec<_> = weights.iter().map(|x| x.frobenius_pow(d)).collect();
            assert_eq!(conjugated, basis_weights(&point, case.mode).unwrap());
        }
    }
});

identity!(trace_split_and_diagonal_nodes, |case| {
    let fold = &case.fold;
    let mut sum = E::zero();
    for (r, &a) in fold.diagonal.iter().enumerate() {
        assert_eq!(a, h(&fold.matrix, E::from_u64(r as u64)).unwrap());
        sum += a.frobenius_pow(r);
    }
    assert_eq!(sum, fold.v);
    for g in &fold.groups {
        let trace_split: E = g
            .matrix
            .iter()
            .enumerate()
            .map(|(r, row)| row[r].frobenius_pow(r))
            .sum();
        assert_eq!(trace_split, g.v);
    }
});

identity!(honest_message_interpolates_direct_form, |case| {
    let k = E::DEGREE;
    let fold = &case.fold;
    assert_eq!(fold.message.len(), 2 * k - 2);
    let (prefix, extra) = fold.message.split_at(k - 1);
    assert_eq!(prefix, &fold.diagonal[..k - 1]);
    for (n, &value) in (k..2 * k - 1).zip(extra) {
        assert_eq!(value, h(&fold.matrix, E::from_u64(n as u64)).unwrap());
    }
    if k == 2 {
        let m = &fold.matrix;
        assert_eq!(
            extra[0],
            m[0][0] - E::from_u64(2) * (m[0][1] + m[1][0]) + E::from_u64(4) * m[1][1]
        );
    }
    let last = case.maps.last_diagonal(fold.v, prefix).unwrap();
    assert_eq!(last, fold.diagonal[k - 1]);
    let mut values = prefix.to_vec();
    values.push(last);
    values.extend_from_slice(extra);
    let target = case.maps.interpolate(case.tau, &values).unwrap();
    assert_eq!(
        (last, target),
        fold.verify_message(&fold.message, case.tau).unwrap()
    );
    assert_eq!(target, h(&fold.matrix, case.tau).unwrap());
    assert_eq!(target, fold.direct);
    assert_eq!(case.maps.lagrange_weights(case.tau), fold.kappa);
});

identity!(interpolation_at_every_node, |case| {
    let fold = &case.fold;
    let mut values = fold.diagonal.clone();
    values.extend_from_slice(&fold.message[E::DEGREE - 1..]);
    for (n, &value) in values.iter().enumerate() {
        let t = E::from_u64(n as u64);
        assert_eq!(case.maps.interpolate(t, &values).unwrap(), value);
        assert_eq!(
            case.maps.lagrange_weights(t),
            lagrange(E::DEGREE, t).unwrap()
        );
        assert_eq!(fold.verify_message(&fold.message, t).unwrap().1, value);
    }
});

#[test]
fn mixed_dimensions_share_one_message() {
    fn check<F: PseudoMersenne, E: FpExtEncoding<F>>() {
        let mut rng = StdRng::seed_from_u64(79);
        let k = E::DEGREE;
        for mode in [BasisMode::Lagrange, BasisMode::Monomial] {
            let inputs = [
                group::<F, E>(&mut rng, 2 * k, 4, 2),
                group(&mut rng, 64, 1, 1),
            ];
            let alpha = sample::<F, E>(&mut rng);
            let mut message = vec![E::zero(); 2 * k - 2];
            for input in &inputs {
                let single =
                    Fold::evaluate(std::slice::from_ref(input), mode, E::zero(), alpha).unwrap();
                for (total, value) in message.iter_mut().zip(single.message) {
                    *total += value;
                }
            }
            for n in 0..2 * k - 1 {
                let tau = E::from_u64(n as u64);
                let fold = Fold::evaluate(&inputs, mode, tau, alpha).unwrap();
                assert_eq!(fold.message, message);
                assert_eq!(fold.verify_message(&message, tau).unwrap().1, fold.direct);
            }
        }
    }
    check::<F32, E32>();
    check::<F64, E64>();
}

identity!(mutated_message_breaks_direct_form, |case| {
    let fold = &case.fold;
    for i in 0..fold.message.len() {
        let mut message = fold.message.clone();
        message[i] += E::one();
        let (diagonal, extra) = message.split_at(E::DEGREE - 1);
        let last = case.maps.last_diagonal(fold.v, diagonal).unwrap();
        let mut values = diagonal.to_vec();
        values.push(last);
        values.extend_from_slice(extra);
        let bad = case.maps.interpolate(case.tau, &values).unwrap();
        assert_eq!(
            (last, bad),
            fold.verify_message(&message, case.tau).unwrap()
        );
        assert_ne!(bad, fold.direct);
    }
});

identity!(partial_openings_and_t_kappa, |case| {
    for (input, g) in case.inputs.iter().zip(&case.fold.groups) {
        assert_eq!(g.e, g.e_from_p);
        let kappa = &case.fold.kappa;
        let [pack, _, position, _] = &input.point;
        let wp = basis_weights(pack, case.mode).unwrap();
        let wm = basis_weights(position, case.mode).unwrap();
        for (&l, w) in g
            .lambda_star
            .iter()
            .zip(wm.iter().flat_map(|&x| wp.iter().map(move |&a| x * a)))
        {
            assert_eq!(case.maps.t_kappa(w, kappa).unwrap(), l);
        }
        for &x in g.p.iter().flatten() {
            assert_eq!(
                case.maps.t_kappa(x, kappa).unwrap(),
                t_kappa::<F, E>(x, kappa)
            );
        }
        let c = input.pairs[0].c[0];
        let apply = |x| case.maps.t_kappa(x, kappa).unwrap();
        assert_eq!(
            apply(case.tau.mul_base(c) + case.alpha),
            apply(case.tau).mul_base(c) + apply(case.alpha)
        );
    }
});

identity!(scalar_opening_row, |case| {
    let mut total = E::zero();
    for g in &case.fold.groups {
        let mut value = E::zero();
        for (row, opening) in g.scalar_weights.iter().zip(&g.e) {
            for (&weight, &coefficient) in row.iter().zip(opening) {
                value += weight.mul_base(coefficient);
            }
        }
        assert_eq!(value, g.direct);
        total += value;
    }
    assert_eq!(total, case.fold.direct);
});

identity!(omega_is_shifted_tail, |case| {
    let s = case.s;
    let k = E::DEGREE;
    let m = s / (2 * k);
    let ring = Ring::<F, E>::new(s).unwrap();
    for (input, g) in case.inputs.iter().zip(&case.fold.groups) {
        for (r, row) in g.omega.iter().enumerate() {
            let point: Vec<_> = input.point[1]
                .iter()
                .map(|x| x.frobenius_inv_pow(r))
                .collect();
            let tail = basis_weights(&point, case.mode).unwrap();
            for (j, &omega) in row.iter().enumerate() {
                let mut shifted = ring.dual[0] * tail[j];
                for b in 1..k {
                    let offset = b * m;
                    let left = if j < offset {
                        -tail[s + j - offset]
                    } else {
                        tail[j - offset]
                    };
                    let right = if j + offset >= s {
                        -tail[j + offset - s]
                    } else {
                        tail[j + offset]
                    };
                    shifted += ring.dual[b] * (left + right);
                }
                assert_eq!(omega, shifted);
            }
        }
    }
});

identity!(fold_consistency_and_quotient, |case| {
    let s = case.s;
    let ring = Ring::<F, E>::new(s).unwrap();
    for (input, g) in case.inputs.iter().zip(&case.fold.groups) {
        let mut lhs = vec![F::zero(); s];
        let mut rhs = vec![F::zero(); s];
        for (lane, (&weight, z)) in g.lambda_star.iter().zip(&g.z).enumerate() {
            let mut plane = vec![F::zero(); s];
            for pair in &input.pairs {
                for (y, t) in plane.iter_mut().zip(mul(&pair.c, &pair.f[lane]).unwrap()) {
                    *y += t;
                }
            }
            assert_eq!(&plane, z);
            for (y, t) in lhs.iter_mut().zip(mul(&ring.iota(weight), z).unwrap()) {
                *y += t;
            }
        }
        for (pair, e) in input.pairs.iter().zip(&g.e) {
            for (y, t) in rhs.iter_mut().zip(mul(&pair.c, e).unwrap()) {
                *y += t;
            }
        }
        assert_eq!(lhs, rhs);
        assert_eq!(g.quotient.len(), s);
        assert_eq!(g.quotient[s - 1], F::zero());
        assert_eq!(g.difference, g.quotient.repeat(2));
    }
});

identity!(structured_z_weights_and_ring_switch, |case| {
    let k = E::DEGREE;
    let alpha = case.alpha;
    let ring = Ring::<F, E>::new(case.s).unwrap();
    let psi: Vec<E> = (0..k)
        .map(|d| {
            ring.theta
                .iter()
                .zip(&ring.dual)
                .map(|(theta, &dual)| eval(theta, alpha) * dual.frobenius_pow(d))
                .sum()
        })
        .collect();
    let coefficients: Vec<E> = (0..k)
        .map(|d| {
            case.fold
                .kappa
                .iter()
                .enumerate()
                .map(|(r, &w)| psi[(d + r) % k] * w.frobenius_pow(d + r))
                .sum()
        })
        .collect();
    for (input, g) in case.inputs.iter().zip(&case.fold.groups) {
        let [pack, _, position, _] = &input.point;
        let mut structured = vec![E::zero(); g.w_z.len()];
        for (d, &c) in coefficients.iter().enumerate() {
            let weights = |point: &[E]| {
                let conjugated: Vec<_> = point.iter().map(|x| x.frobenius_pow(d)).collect();
                basis_weights(&conjugated, case.mode).unwrap()
            };
            let wp = weights(pack);
            for (x, wx) in weights(position).into_iter().enumerate() {
                for (a, &wa) in wp.iter().enumerate() {
                    structured[x * wp.len() + a] += c * wx * wa;
                }
            }
        }
        assert_eq!(structured, g.w_z);
        let z_term: E = structured
            .iter()
            .zip(&g.z)
            .map(|(&w, z)| w * eval(z, alpha))
            .sum();
        let ce: E = input
            .pairs
            .iter()
            .zip(&g.e)
            .map(|(pair, e)| eval(&pair.c, alpha) * eval(e, alpha))
            .sum();
        let alpha_s = (0..case.s).fold(E::one(), |p, _| p * alpha);
        assert_eq!(ce - z_term, (E::one() + alpha_s) * eval(&g.quotient, alpha));
    }
});

#[test]
fn rejects_bad_hypotheses_and_zero_denominators() {
    for s in [0, 1, 2, 4, 12, 24, usize::MAX] {
        assert!(GaloisCollapse::<F32, E32>::new(s).is_err());
    }
    assert!(GaloisCollapse::<F32, F32>::new(64).is_err());
    assert!(GaloisCollapse::<Fp32<31>, Ext2<Fp32<31>>>::new(64).is_err());
    assert!(GaloisCollapse::<Fp64<253>, Ext2<Fp64<253>>>::new(64).is_err());
    assert!(GaloisCollapse::<Fp32<13>, FpExt8<Fp32<13>>>::new(64).is_err());
    assert!(Nodes::<Fp32<13>>::new(14).is_err());
}

identity!(rejects_wrong_lengths, |case| {
    let k = E::DEGREE;
    let maps = &case.maps;
    for n in [case.s - 1, case.s + 1] {
        let mut y = vec![F::zero(); n];
        assert!(maps.project(&y).is_err());
        assert!(maps.iota(case.tau, &mut y).is_err());
    }
    for n in [k - 1, k + 1] {
        assert!(maps.t_kappa(case.tau, &vec![case.tau; n]).is_err());
        assert!(maps
            .last_diagonal(case.fold.v, &vec![case.tau; n - 1])
            .is_err());
        assert!(maps
            .interpolate(case.tau, &vec![case.tau; n + k - 1])
            .is_err());
        assert!(case
            .fold
            .verify_message(&vec![case.tau; n + k - 2], case.tau)
            .is_err());
    }
    let mut rng = StdRng::seed_from_u64(12);
    let mut input = group::<F, E>(&mut rng, case.s, 2, 1);
    let invalid = |g: &Group<F, E>| {
        Fold::evaluate(std::slice::from_ref(g), case.mode, case.tau, case.alpha).is_err()
    };
    input.pairs[0].f[0].pop();
    assert!(invalid(&input));
    input.pairs[0].f[0].push(F::one());
    input.pairs[0].c.pop();
    assert!(invalid(&input));
    input.pairs[0].c.push(F::one());
    assert!(!invalid(&input));
    input.pairs.pop();
    assert!(invalid(&input));
});
