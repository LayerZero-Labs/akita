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
  coefficient per claim;
- the branch table `M` computed from the definition of the form, against
  its formula through the contractions `D_d`;
- the verifier's collapse recursion, and the coefficients `kappa_r` computed
  from the set bits of `r` against the node updates;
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
| 13 | 8 | 16 | 2 | 2 | 2 | 1 |
| 5 | 2 | 8 | 2 | 2 | 2 | 2 |

The model has one group. It does not cover production field sizes, several
groups with different `s`, gadget digits, the D layout, or the transcript.

## Catalog comparison

The cutover PR adds `base.tsv`, `head.tsv`, and `comparison.tsv` here. On
the base commit, write a snapshot:

```text
cargo run --release -p akita-planner --features catalog-gen --bin gen_schedule_artifacts -- <output-dir> --catalog-snapshot base.tsv
```

On the head commit, write the head snapshot and the comparison against the
base snapshot:

```text
cargo run --release -p akita-planner --features catalog-gen --bin gen_schedule_artifacts -- <output-dir> --catalog-snapshot head.tsv --catalog-baseline base.tsv --catalog-report comparison.tsv
```

The spec's Performance section lists the columns the comparison must carry.
