# D512 operator-norm accepted-support certificate

This directory certifies the production signed weight-19 shell in dimension 512
(`SparseChallengeConfig::pm1_only(19)`, 19 coefficients equal to +1 or -1) for
the strict runtime threshold 11, the filter `OperatorNormRejection::D512_PROJECTED_L2`.
The Rust row exists only with the off-by-default `projected-l2` feature of
`akita-challenges`, and no schedule selects it; see
`crates/akita-challenges/src/operator_norm/projected_l2.rs`.

## What is certified

The shell has `N_raw = C(512, 19) * 2^19`, about `2^132.76`, elements. The q=48
root table has coordinate error at most 4 units, so each frequency's coordinate
error is at most `19 * 4 = 76` units, and the least integer strictly above
`2 sqrt(2) * 76` is `h = 215`. The runtime predicate therefore accepts every
element with `Gamma(c) <= 11 - 215 / 2^48`; the Rust table checks this
containment when it is built. The certificate proves

```
q   = Pr[|c(zeta)|^2 >= (11 - 215/2^48)^2] <= 0.001578540274   (cutoff 0.001594495512)
p0  = Pr[Gamma(c) < 11 - 215/2^48]         >= 1 - 256 q = 0.595893689810
#{c : Gamma(c) < 11 - 215/2^48}            >= N_raw * p0 = 2^132.009923 >= 2^132
```

## Method

`../check_cert.py` states the argument and maps each step to a check line. In
short: the moments `M_0..M_70` of `X = |c(zeta)|^2` come from 12 modular runs of
`../d128/moments_mod.cpp` (a 732-bit CRT modulus against the 709-bit bound
`C(512, 19) * 361^70`) and agree with a 13th prime. The dual polynomial `Q` of
degree 70 satisfies `Q > 0` on `[0, 361]` and `Q > 1` on the tail, both proved
by exact Sturm sequences, so `q = E[Q(X)]` bounds the tail at one frequency.
The odd automorphisms give all 256 frequencies the same law, and the union bound
gives `p0`.

## Where the dual comes from

`dual_poly.interpolation` records 35 nodes `x_1 < ... < x_35`, multiples of
`2^-64`, with 16 below `t = (11 - 215/2^48)^2`. `Q` is the Hermite interpolant
with `Q = 0` and `Q' = 0` at the nodes below `t`, `Q(t) = 1`, and `Q = 1` and
`Q' = 0` at the nodes above `t`; 71 conditions fix degree 70. `../make_cert.py`
explains why this interpolant is a valid dual for any such nodes; floating point
only chose the nodes (roots of the moment kernel polynomial). Each Chebyshev
coefficient is then rounded to a multiple of `2^-256` and `2^-64` is added to
the constant term, which covers the rounding.

`../derive_dual.py` recomputes the interpolant from the recorded nodes in
rational arithmetic, applies the same rounding and shift, and checks that the
result equals the certificate's coefficients. It also evaluates the unrounded
interpolant with its own recurrence and checks all of its conditions exactly. A
reviewer can check the dual this way without floating point and without trusting
the Sturm step.

## Reproduce

From `scripts/operator_norm/`, on 4 cores:

| Step | Command | Time |
|---|---|---|
| moments | `python3 gen_moments.py 512 19 70 d512 1` | 5 min |
| certificate | `python3 make_cert.py 512 19 70 11 132 d512` | 57 s |
| dual from nodes | `python3 derive_dual.py d512/cert_d512_w19_gamma11.json` | 45 s |
| check | `python3 check_cert.py d512/cert_d512_w19_gamma11.json` | 13 s |

`gen_moments.py` needs a C++20 compiler; the other scripts need Python 3 and,
for `make_cert.py` only, `mpmath`. Regenerating the moments and the certificate
reproduces the committed files byte for byte. The certificate is sound provided
the `moments_<prime>.txt` files are outputs of `moments_mod.cpp`;
`../validate_moment_generator.py` compares that generator with exhaustive
enumeration at this ring dimension (weight 2) and on small shells, through
moment 12.

## Not certified

The measured predicate rate, 0.7548 on `2^22` uniform shell elements, is a
Monte Carlo estimate. It sizes the transcript pool and is not part of any
security claim.
