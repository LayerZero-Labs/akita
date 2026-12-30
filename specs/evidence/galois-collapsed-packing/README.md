# Galois-collapsed packing evidence

Evidence for [`specs/galois-collapsed-packing.md`](../../galois-collapsed-packing.md).

## Identity check

`collapse_check.py` is a slow model of the collapse on small parameters. It
needs only the Python standard library and runs for about three minutes:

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
  case; and that with one wrong diagonal value the interpolant agrees with
  `H` at a challenge exactly when the challenge is one of the other
  `2k - 2` nodes;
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
  terms, and both formulas for the coefficients `C_d`;
- for reduced evaluation: the residue kernel of each basis element
  `iota(theta_b)` at `alpha`; the weights `C_d(j)`, that `C_d(0)` is the
  quotient-lift coefficient `C_d`, and that `C_d(j)` is a power of `alpha`
  times a table entry indexed by `floor(j / m)`; the weight `W_z^red`
  against the residue kernel of `iota(lambda*)`; the reduced consistency
  row with no quotient term; that an altered partial-opening coordinate
  breaks the row unless its kernel value is zero; and the kernel of the
  embedded challenge `c(X^rho)` at ring dimension `rho s`.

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
groups with different `s`, gadget digits, the D layout, the terminal, or
the transcript.

## D width census

`d_width_census.py` reads `artifacts/schedules/*.aks` and
`artifacts/schedule-catalog.tsv` of the checked-out commit and prints one
row per nonterminal fold: the catalog logical key, the D ring dimension, D
rank, and D input width from the artifact and, for packing folds, the D
input width under two layouts at the same geometry:

- `historical`: partial width `k s`, defined only when `d_D` divides `k s`;
- `collapsed`: partial width `s`, with D source units formed inside each
  (chunk, claim) as the spec defines them.

Because the `matches` column says which layout equals the artifact's
width, the same script serves the base commit and the head commit. A value that a
layout does not define is printed as `-`. The script follows
`witness_block_ranges`: the last group of a level that carries
`witness_chunk_ends` uses those ends, and every other group uses the
proportional partition. An artifact stores its rows in row-digest order;
the script takes each row's logical key from the catalog rows of the same
family sorted by `row_digest` and checks the counts.

It needs only the Python standard library:

```text
python3 specs/evidence/galois-collapsed-packing/d_width_census.py > out.tsv
python3 specs/evidence/galois-collapsed-packing/d_width_census.py --self-test
```

The self-test covers inherited chunk ends that differ from the
proportional partition (75 blocks in 8 chunks with two slots per unit: 41
units against 40), a geometry where `d_D` does not divide `k s`, and
padding in a single chunk.

`d-width-census-72d0519a4.tsv` is its output on `main` at `72d0519a4`. On
that commit:

| | fp32 | fp64 | fp128 |
|---|---|---|---|
| Packing folds | 38 | 54 | 186 |
| Artifact width equals the historical layout | 38 | 54 | 186 |
| Artifact width equals the collapsed layout | 0 | 0 | 186 |
| Folds with padding under the collapsed layout | 10 | 11 | 0 |
| Multi-chunk packing folds | 0 | 0 | 80 |
| D ring columns in the artifact, summed | 113,162 | 284,092 | 32,479,331 |
| D ring columns under the collapsed layout, summed | 28,332 | 142,152 | 32,479,331 |

No packing fold over an extension field has more than one chunk on that
commit. The multi-chunk branch of the collapsed layout with `slots > 1` is
exercised only by the self-test.

`--summary` prints, per profile, what the spec's Performance section
quotes: the number of packing folds and of folds with padding, the summed
D ring columns under both layouts, the smallest and largest per-fold ratio
of the two widths, and, for the terminals of each security route, the
A-ring dimension, the live block counts, and the partial-opening payload
that the terminal sends today in base-field elements and bytes. It also
prints the worked example of the spec with its catalog logical key and its
artifact row, level by level.

```text
python3 specs/evidence/galois-collapsed-packing/d_width_census.py --summary
```

`d-width-summary-72d0519a4.txt` is its output on `main` at `72d0519a4`.
The terminal payload there is today's, `(B - 1) d_A` base-field elements
for `B` live blocks. The spec's packing terminal sends `(B - 1) s`.

## Opening-method census

`opening_method_census.py` reads the `policy` column of
`artifacts/schedule-catalog.tsv`. It parses every level, every group
record (`witness=`, `preN=`, `prefix=`), and the terminal record on its
own, and rejects a record with a missing, repeated, or unknown field. It
checks the catalog against one of three formats, which the spec's
"Catalog report" section defines:

| Mode | Catalog | What it requires beyond the format |
|---|---|---|
| `--mode historical` (default) | the base commit | `k s` divides `d_A` at a packing record; every reduced-evaluation fold is an evaluation-trace fold; every packing fold is on the Linf route; the terminal is an evaluation-trace terminal |
| `--mode transition --step N`, `N` in 2 to 5 | after step `N` of the spec | step 2: `k s` divides `d_A`; from step 3: `s` divides `d_A`; from step 4: a packing fold may use reduced evaluation (`quotient=0`) and the L2 route; step 5: the terminal may be a packing terminal and its record carries `s=`. The `src=` and `eor=` fields must match the record's own method |
| `--mode final` | after step 6 | every group and the terminal use packing; no `src=` and no `eor=` field |

`--packing-only`, with `--mode transition`, also fails if any group or
terminal still selects the evaluation trace. The spec requires that check
on the step-5 catalog before step 6 starts. `--catalog PATH` reads another
catalog file.

In historical mode the script prints a summary. Per row it counts the
folds of each opening method and relation mode, sums the fixed message
bytes of the extension opening reduction at nonterminal folds and at the
terminal (the `eor=` fields), and subtracts the largest collapse charge:
one collapse message per fold and one at the terminal (98 bytes at
`k = 4`, 34 at `k = 2`, each with the largest nonce). The summary line
"net bytes saved at unchanged geometry" is that difference. It is not a
net proof-size change: the `eor=` field does not include the reduction's
own grinding nonces, and the planner re-selects every geometry after the
change.

`--grinding-entries` counts those nonces. Per profile it prints how many
grinding-plan entries of the reduction the spec removes (one for the
opening point and one per sum-check round, each with one nonce in the
proof) and how many collapse entries it adds. It counts entries and does
not price their nonce bytes.

```text
python3 specs/evidence/galois-collapsed-packing/opening_method_census.py
python3 specs/evidence/galois-collapsed-packing/opening_method_census.py --rows
python3 specs/evidence/galois-collapsed-packing/opening_method_census.py --grinding-entries
python3 specs/evidence/galois-collapsed-packing/opening_method_census.py --mode transition --step 4
python3 specs/evidence/galois-collapsed-packing/opening_method_census.py --mode transition --step 5 --packing-only
python3 specs/evidence/galois-collapsed-packing/opening_method_census.py --mode final
python3 specs/evidence/galois-collapsed-packing/opening_method_census.py --self-test
```

`opening-method-census-72d0519a4.txt` is the summary and
`opening-method-grinding-entries-72d0519a4.txt` the `--grinding-entries`
output on `main` at `72d0519a4`. On that commit the transition and final
modes reject the catalog, as they must, because it is in the base format.

The self-test builds catalogs in every format and runs accepting and
rejecting fixtures for every mode, including a reduced-evaluation packing
fold, a packing fold on the L2 route, a packing terminal with `s = d_A`
and with `s < d_A`, a leftover `src=` or `eor=` field in final mode, and a
catalog of one step read in the mode of another. The transition and final
modes are tested on these fixtures only, because no catalog of steps 2 to
6 exists yet.

## Removal inventory

`removal_inventory.py` lists the files that step 6 of the spec deletes and
counts their lines at the checked-out commit. Each file has a class:
`whole` (deleted whole), `test` (tests and benchmarks of the removed code,
deleted whole), or `shared` (a file that packing also uses, from which only
the evaluation-trace items leave). It fails if a listed file is missing,
or if a tracked file under `crates/` has a removed module name in its path
and is not listed.

```text
python3 specs/evidence/galois-collapsed-packing/removal_inventory.py
python3 specs/evidence/galois-collapsed-packing/removal_inventory.py --identifiers
python3 specs/evidence/galois-collapsed-packing/removal_inventory.py --check-removed
python3 specs/evidence/galois-collapsed-packing/removal_inventory.py --self-test
```

`--identifiers` counts the removed names in the tracked Rust files under
`crates/`. It splits every identifier into its words, at underscores and
at case changes, and matches a removed name as a whole run of words:
`reorder` and `error` do not match `eor`. `--check-removed` exits with an
error while any removed name is present; the step-6 PR must pass it.

`removal-inventory-72d0519a4.txt` and `removal-identifiers-72d0519a4.tsv`
are the outputs of the first two commands on `main` at `72d0519a4`: 3,816
lines in 10 files deleted whole, 334 lines in 4 test and benchmark files,
and 1,457 lines in the 2 shared files. The script does not split the
shared files, and it does not count branches inside other files.

## Catalog comparison

Steps 2 to 6 of the spec's Execution section each add five files here,
with the prefix `step2-` to `step6-`: `base.tsv`, `head.tsv`,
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
