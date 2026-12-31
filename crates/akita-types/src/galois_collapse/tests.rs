use super::{reference::*, *};
use akita_params::{basis_weights, BasisMode};
use jolt_field::{
    Ext2, ExtField, Field, Fp32, Fp64, FpExt4, FpExt8, Prime32Offset99 as F32,
    Prime64Offset59 as F64, PseudoMersenne,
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
        for (s, rho) in [(2 * E::DEGREE, 4), (4 * E::DEGREE, 2), (64, 2)] {
            let inputs = vec![group(&mut rng, s, 1, 2), group(&mut rng, s, rho, 1)];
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
                assert_eq!(maps.frobenius(x, d), x.frobenius_pow(d));
                assert_eq!(maps.inverse_frobenius(x, d), x.frobenius_inv_pow(d));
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
    let x = ring.iota(case.tau);
    let y = ring.iota(case.alpha);
    assert_eq!(mul(&x, &y).unwrap(), ring.iota(case.tau * case.alpha));
});

identity!(trace_adjoint_p1_and_p2, |case| {
    let ring = Ring::<F, E>::new(case.s).unwrap();
    let x = case.tau;
    for j in 0..case.s {
        let y = ring.monomial(j, false).unwrap();
        let expected = ring
            .theta
            .iter()
            .zip(&ring.dual)
            .map(|(theta, &dual)| dual.mul_base(if j == 0 { theta[0] } else { -theta[case.s - j] }))
            .sum::<E>();
        assert_eq!(expected, ring.project(&y).unwrap());
    }
    for pair in case.inputs.iter().flat_map(|g| &g.pairs) {
        let y = &pair.c;
        let p = ring.project(y).unwrap();
        let xy = mul(&ring.iota(x), y).unwrap();
        assert_eq!(ring.project(&xy).unwrap(), x * p);
        let trace: E = (0..E::DEGREE).map(|d| p.frobenius_pow(d)).sum();
        assert_eq!(trace, E::lift_base(y[0]));
    }
});

identity!(honest_message_interpolates_direct_form, |case| {
    let k = E::DEGREE;
    let fold = &case.fold;
    for g in &fold.groups {
        let trace_split: E = g
            .matrix
            .iter()
            .enumerate()
            .map(|(r, row)| row[r].frobenius_pow(r))
            .sum();
        assert_eq!(trace_split, g.v);
    }
    let (prefix, extra) = fold.message.split_at(k - 1);
    if k == 2 {
        let m = &fold.matrix;
        assert_eq!(
            extra[0],
            m[0][0] - E::from_u64(2) * (m[0][1] + m[1][0]) + E::from_u64(4) * m[1][1]
        );
    }
    let last = case.maps.last_diagonal(fold.v, prefix).unwrap();
    assert_eq!(last, fold.matrix[k - 1][k - 1]);
    let mut values = prefix.to_vec();
    values.push(last);
    values.extend_from_slice(extra);
    let (kappa, target) = case.maps.interpolate(case.tau, &values).unwrap();
    assert_eq!(kappa, fold.kappa);
    assert_eq!(target, h(&fold.matrix, case.tau).unwrap());
    assert_eq!(target, fold.direct);
});

identity!(t_kappa_maps_weights_to_lambda_star, |case| {
    let apply = case.maps.t_kappa(&case.fold.kappa).unwrap();
    for (input, g) in case.inputs.iter().zip(&case.fold.groups) {
        let [pack, _, position, _] = &input.point;
        let wp = basis_weights(pack, case.mode).unwrap();
        let wm = basis_weights(position, case.mode).unwrap();
        for (&l, w) in g
            .lambda_star
            .iter()
            .zip(wm.iter().flat_map(|&x| wp.iter().map(move |&a| x * a)))
        {
            assert_eq!(apply(w), l);
        }
    }
});

identity!(scalar_opening_row, |case| {
    for g in &case.fold.groups {
        let mut value = E::zero();
        for (row, opening) in g.scalar_weights.iter().zip(&g.e) {
            for (&weight, &coefficient) in row.iter().zip(opening) {
                value += weight.mul_base(coefficient);
            }
        }
        assert_eq!(value, g.direct);
    }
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
    for (input, g) in case.inputs.iter().zip(&case.fold.groups) {
        for (lane, z) in g.z.iter().enumerate() {
            let mut plane = vec![F::zero(); s];
            for pair in &input.pairs {
                for (y, t) in plane.iter_mut().zip(mul(&pair.c, &pair.f[lane]).unwrap()) {
                    *y += t;
                }
            }
            assert_eq!(&plane, z);
        }
        assert_eq!(g.difference, g.quotient.repeat(2));
    }
});

identity!(structured_z_weights, |case| {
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
    }
});

#[test]
fn rejects_bad_hypotheses() {
    for s in [0, 1, 2, 4, 12, 24, usize::MAX] {
        assert!(GaloisCollapse::<F32, E32>::new(s).is_err());
    }
    assert!(GaloisCollapse::<F32, F32>::new(64).is_err());
    assert!(GaloisCollapse::<Fp32<31>, Ext2<Fp32<31>>>::new(64).is_err());
    assert!(GaloisCollapse::<Fp64<253>, Ext2<Fp64<253>>>::new(64).is_err());
    assert!(GaloisCollapse::<F32, FpExt8<F32>>::new(64).is_err());
}

identity!(rejects_wrong_lengths, |case| {
    let k = E::DEGREE;
    let maps = &case.maps;
    let ring = Ring::<F, E>::new(case.s).unwrap();
    for n in [case.s - 1, case.s + 1] {
        assert!(ring.project(&vec![F::zero(); n]).is_err());
    }
    for n in [k - 1, k + 1] {
        assert!(maps.t_kappa(&vec![case.tau; n]).is_err());
        assert!(maps
            .last_diagonal(case.fold.v, &vec![case.tau; n - 1])
            .is_err());
        assert!(maps
            .interpolate(case.tau, &vec![case.tau; n + k - 1])
            .is_err());
    }
});
