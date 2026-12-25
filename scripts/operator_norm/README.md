# Operator-norm accepted-support certificates

This directory contains exact offline certificates for the sparse challenge
families used by operator-norm rejection sampling.

- `d64/` certifies the selective-L2 shell with 31 magnitude-one and 11
  magnitude-two coefficients for the strict runtime threshold 18.
- `d128/` certifies the production signed weight-31 shell for the strict runtime
  threshold 13.
- `d256/` certifies the production signed weight-23 shell for the strict runtime
  threshold 11.
- `d512/` certifies the production signed weight-19 shell for the strict runtime
  threshold 11.

The runtime predicates use 48-bit fixed-point roots. Each certificate accounts
for the root-table error and proves that a true-norm subset just below the
integer threshold is contained in the strict runtime predicate. The exact
certificates prove that these contained subsets have at least 128 (D64, D128),
129 (D256) and 132 (D512) bits of support. They do not rely on Monte Carlo
data. The selective-L2 route selects the D64 and D128 filters. The D256 and
D512 rows exist in the Rust certificate table only with the off-by-default
`projected-l2` feature of `akita-challenges`; no schedule selects them. They
are for the projected L2 norm check (#538).

Run every checker, the dual derivations and the tamper cases through repository
test discovery:

```bash
python3 -m unittest scripts.tests.test_operator_norm_certificates
```

The D64 and D128 directories keep their own checkers and pipelines; the D128
directory also contains the modular moment generator `moments_mod.cpp` and a
small exhaustive validation of it. Floating point is used only to search for a
candidate dual polynomial. Every checker uses exact rational arithmetic for
every load-bearing inequality.

## Shared scripts for signed-unit shells

The scripts here take the ring dimension, weight, dual degree and threshold as
arguments, so one checker covers D128, D256 and D512.

- `check_cert.py CERT.json` is the checker. Its module documentation states the
  theorem and maps each step of the proof to the check line that supplies it.
  It accepts `d128/cert_d128_w31_gamma13.json` unchanged, and the unit tests
  run it on that certificate as well as on D256 and D512.
- `gen_moments.py D W DEGREE DIRECTORY [JOBS]` runs `d128/moments_mod.cpp` once
  per prime and writes the residue files.
- `make_cert.py D W DEGREE THRESHOLD LAMBDA_BITS DIRECTORY` reconstructs the
  moments, chooses the dual polynomial and writes the certificate. Nothing it
  computes is trusted.
- `derive_dual.py CERT.json` recomputes the dual polynomial from the nodes the
  certificate records, in rational arithmetic, and checks that it equals the
  certificate's coefficients. `dual_poly.py` holds the interpolation that it
  and `make_cert.py` share; `derive_dual.py` also evaluates the unrounded
  polynomial itself and checks every interpolation condition exactly, so a
  fault in `dual_poly.py`'s interpolation cannot reproduce itself. Its final
  rounding step, `round_and_shift`, is still shared. The D128 certificate came
  from a linear program and records no nodes, so this script applies to D256
  and D512.
- `validate_moment_generator.py` compares `d128/moments_mod.cpp` with
  exhaustive enumeration through moment 12 on the shells (d, w) = (256, 2),
  (512, 2), (16, 6), (16, 8), (32, 4) and (64, 3). It takes about a minute
  and is not part of the unit tests.

The unit tests also feed the checker certificates with one field changed, a
larger support claim, a smaller margin, a changed moment, a changed residue, a
negative dual and a dual lowered below zero, and require each to fail at the
check that the change breaks.

## What the checker relies on

- The residue files are outputs of `d128/moments_mod.cpp`. The checker proves
  that the listed moments are the generator's, by the Chinese remainder theorem
  and one extra prime. `validate_moment_generator.py` compares the generator
  with exhaustive enumeration at the certificates' ring dimensions 256 and 512
  (weight 2) and on small shells of weight up to 8, through moment 12; the
  certificates use moments up to 74 at weights 23 and 19, which no enumeration
  reaches. `d128/validate_moment_generator.py` is the original check at d = 8,
  w = 3.
- Every frequency has the law of one frequency, because the odd automorphisms
  `x -> x^j` permute the shell. This is a lemma, stated in `check_cert.py`, not
  a computation.
- The runtime predicate contains the certified true-norm subset. The checker
  recomputes the margin `h` from the table contract (q = 48, error at most 4
  units); when the sampler builds a row's table it checks that the table's
  error is within the contract and that `h^2 > 8 (w * 4)^2`, in
  `OpNormTable::strict_threshold_contains_shrunken_subset`, and refuses the row
  otherwise.
