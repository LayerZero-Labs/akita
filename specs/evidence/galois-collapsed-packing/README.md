# Galois-collapsed packing evidence

Evidence for [`specs/galois-collapsed-packing.md`](../../galois-collapsed-packing.md).

## Identity check

`collapse_check.py` is a slow model of the collapse on small parameters. It
needs only the Python standard library:

```text
python3 specs/evidence/galois-collapsed-packing/collapse_check.py
```

It realises `E` as the degree-`k` subfield of `S = K[Y]/(Y^s + 1)` generated
by `Y^m + Y^-m` with `m = s / (2k)`, and asserts, for random witnesses,
points, and challenges:

- the Frobenius map computed by plain `q`-th powers has order `k`, and it
  acts on the `theta` basis as a signed permutation that fixes `theta_0`;
- the trace-form Gram matrix of the `theta` basis, the closed form of `P` on
  monomials, `P(iota(x) y) = x P(y)`, `Tr(P(y)) = y_0`, and
  `P(iota(x)) = x / k`;
- the closed form of the tail functionals `omega_r`;
- the trace split of the batched claimed value, with one batching
  coefficient per claim, and the coefficient 1 when there is one claim;
- that multiplication by a basis element of `E` has at most two nonzero
  entries per column in the `theta` basis;
- the branch table `M` computed from the definition of the form, against
  its formula through the contractions `D_d`;
- the one-round collapse: `H(t_r) = M[r][r]`; the prover's formula for the
  extra evaluations with prime-field constants; the verifier's derived
  diagonal value; that the interpolated `v*` equals `<lambda*, U*>` with
  `kappa_r = L_r(tau)`; that a challenge equal to a node needs no special
  case; and that a wrong diagonal value passes at no more than `2k - 2` of
  the sampled challenges;
- that the collapsed partial opening computed from the uncollapsed partial
  opening equals the one computed from the witness;
- the scalar opening row with the weights `Omega(i, j)`;
- that the embedded challenge acts on the A ring as the subring challenge
  acts on each residue class;
- the consistency identity in `S`; that the numerator equals
  `(Y^s + 1) Q` over `K[Y]` with the top coordinate of `Q` zero; and the
  quotient's second term computed from the reduced uncollapsed fold product;
- `theta_0(alpha) = 1` and the two-monomial formula for `b >= 1`;
- the signed consistency row at `alpha` with the `k` Frobenius-conjugate
  terms, and both formulas for the coefficients `C_d`.

Each of the following tuples runs with both basis modes and two seeds:

| `q` | `k` | `s` | stride | positions | blocks | claims |
|---|---|---|---|---|---|---|
| 13 | 2 | 8 | 1 | 2 | 2 | 1 |
| 13 | 2 | 8 | 2 | 2 | 4 | 1 |
| 29 | 2 | 16 | 4 | 2 | 2 | 2 |
| 13 | 4 | 8 | 1 | 2 | 2 | 2 |
| 13 | 4 | 16 | 2 | 2 | 2 | 1 |
| 37 | 4 | 16 | 1 | 4 | 2 | 1 |
| 29 | 8 | 16 | 2 | 2 | 2 | 1 |
| 5 | 2 | 8 | 2 | 2 | 2 | 2 |

The model has one group. It does not cover production field sizes, several
groups with different `s`, gadget digits, the D layout, or the transcript.

## D width census

`d_width_census.py` reads `artifacts/schedules/*.aks` of the checked-out
commit and prints one row per nonterminal fold: the D ring dimension, D
rank, and D input width from the artifact and, for packing folds, today's
width formula recomputed from the group fields and the width under the
spec's layout at the same geometry. It needs only the Python standard library:

```text
python3 specs/evidence/galois-collapsed-packing/d_width_census.py > out.tsv
```

`d-width-census-72d0519a4.tsv` is its output on `main` at `72d0519a4`. On
that commit:

| | fp32 | fp64 | fp128 |
|---|---|---|---|
| Packing folds | 38 | 54 | 186 |
| Today's formula differs from the artifact | 0 | 0 | 0 |
| Folds with padding under the collapsed layout | 10 | 11 | 0 |
| D ring columns today, summed | 113,162 | 284,092 | unchanged |
| D ring columns collapsed, summed | 28,332 | 142,152 | unchanged |

No packing fold over an extension field has more than one chunk on that
commit, so the multi-chunk branch of the layout is not exercised by the
census.

## Catalog comparison

Steps 2 and 3 of the spec's Execution section each add five files here,
with the prefix `step2-` or `step3-`: `base.tsv`, `head.tsv`,
`comparison.tsv`, `levels-base.tsv`, and `levels-head.tsv`.

On the base commit, write the catalog snapshot and the level census:

```text
cargo run --release -p akita-planner --features catalog-gen --bin gen_schedule_artifacts -- <output-dir> --catalog-snapshot base.tsv
python3 specs/evidence/galois-collapsed-packing/d_width_census.py > levels-base.tsv
```

On the head commit, write the head snapshot, the comparison against the
base snapshot, and the level census:

```text
cargo run --release -p akita-planner --features catalog-gen --bin gen_schedule_artifacts -- <output-dir> --catalog-snapshot head.tsv --catalog-baseline base.tsv --catalog-report comparison.tsv
python3 specs/evidence/galois-collapsed-packing/d_width_census.py > levels-head.tsv
```

The catalog snapshot's `proof_bytes` is the planner's estimate. The spec's
Performance section lists the columns the comparison must carry and the
measured proof lengths that are reported next to it.
