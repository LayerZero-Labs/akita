# Galois-collapsed packing evidence

Evidence for the four Galois collapse specs:
[`galois-collapse.md`](../../galois-collapse.md),
[`packing-fold-l2-route.md`](../../packing-fold-l2-route.md),
[`packing-terminal.md`](../../packing-terminal.md), and
[`evaluation-trace-removal.md`](../../evaluation-trace-removal.md). Below,
"the spec" means the one of the four that holds the statement.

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

Two columns describe padding under the collapsed layout. `padding` is 1
when some D source unit of the fold has an unused block slot and 0
otherwise. `unused_slots` counts them: the block slots of the D source
units that hold no block, summed over the fold's groups, claims, chunks,
and digits. Each unused slot is `s` zero coordinates of the D source.

It needs only the Python standard library:

```text
python3 specs/evidence/galois-collapsed-packing/d_width_census.py > out.tsv
python3 specs/evidence/galois-collapsed-packing/d_width_census.py --self-test
```

The self-test covers inherited chunk ends that differ from the
proportional partition (75 blocks in 8 chunks with two slots per unit: 41
units against 40), a geometry where `d_D` does not divide `k s`, padding
in a single chunk, and the unused-slot count (the units of a chunk times
the slots per unit, less the unused slots, is the chunk's block count).

`d-width-census-72d0519a4.tsv` is its output on `main` at `72d0519a4`. On
that commit:

| | fp32 | fp64 | fp128 |
|---|---|---|---|
| Packing folds | 38 | 54 | 186 |
| Artifact width equals the historical layout | 38 | 54 | 186 |
| Artifact width equals the collapsed layout | 0 | 0 | 186 |
| Folds with padding under the collapsed layout | 10 | 11 | 0 |
| Unused block slots under the collapsed layout, summed | 148 | 212 | 0 |
| Multi-chunk packing folds | 0 | 0 | 80 |
| D ring columns in the artifact, summed | 113,162 | 284,092 | 32,479,331 |
| D ring columns under the collapsed layout, summed | 28,332 | 142,152 | 32,479,331 |

No packing fold over an extension field has more than one chunk on that
commit. The multi-chunk branch of the collapsed layout with `slots > 1` is
exercised only by the self-test.

`--summary` prints, per profile, what the spec's Performance section
quotes: the number of packing folds and of folds with padding, the summed
unused block slots, the summed D ring columns under both layouts, the smallest and largest per-fold ratio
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
`artifacts/schedule-catalog.tsv` and joins every row to its schedule in
`artifacts/schedules/*.aks`. It parses every level, every group record
(`witness=`, `preN=`, `prefix=`), and the terminal record on its own, and
rejects a record with a missing, repeated, or unknown field.

*The join.* An artifact stores its rows in row-digest order. The script
sorts the catalog rows of each family by `row_digest` and pairs them with
the artifact's rows in order. From the artifact row it reads what the
policy text does not print: per level, the witness lengths, the chunk
count, the number of groups, the fold basis, and the aggregate opening.
It also reads what the policy text does print, to compare the two: per
level the relation mode and the source encoding, per group the opening
method, the subring dimension, the A-ring dimension, and the security
route, and for the terminal the A-ring dimension, the route, and, from
step 5, the opening method.
The aggregate opening has the arity `ceil(log2(in))` for the level's own
witness and each preceding group's own arity. Its claim count is the sum
of the serialized polynomial counts of all the level's groups, the
level's own witness included. `catalog_policy_report` prices the
reduction with one claim for the level's own witness. The two counts
agree wherever the price is not zero: an evaluation-trace level is at
level 2 or later, and a recursive witness group has one polynomial.
Every mode then requires:

- a catalog with at least one row and no repeated `(family, logical_key)`;
- the same families in the catalog and in the artifact directory, and the
  same number of rows per family;
- the artifact `protocol_epoch` of the mode: 6 for the base catalog,
  `N + 5` after step `N` for `N` from 2 to 5, and 11 after step 6. The
  record formats of steps 2, 3, and 4 are the same text, and the epoch is
  what makes each step's mode reject the catalog of another step;
- per level, `in`, `out`, the chunk count, and the number of group records
  equal to the artifact's; the terminal's `input` equal to the artifact's;
  and the `fold_levels` column equal to the number of levels plus one;
- a chunk count of at least one at every level;
- a positive integer polynomial count in every artifact group, and the
  count one in the witness group of every recursive level. The audit's
  traversal (`crates/akita-schedules/src/traversal.rs`) replays a
  recursive witness with one claim and reads the serialized count at the
  root only. An artifact that stores another count there is therefore
  rejected.
  A root witness group keeps its serialized count;
- `eor=` equal to the reduction's price for the aggregate opening of an
  evaluation-trace consumer with `k > 1`, and zero otherwise. The price is
  `16 (claims (k + 1) + 2 (arity - log2 k))` bytes
  (`extension_opening_reduction_proof_bytes`). An fp32 level that opens
  its witness and a setup prefix at arity 18 has two claims and costs 672
  bytes, and not the one-claim 592;
- for a record on the L2 route, the conditions of
  `selective_l2_inner_matrix` on the whole opening occurrence and a
  certified family: level 3 or later, one chunk, one group with one claim
  (no setup prefix, no precommitted group, and one polynomial in the
  witness group, by the serialized count), a fold basis of at least
  8, and a route dimension of 64 or 128. A terminal's level is the number
  of nonterminal levels. An L2 terminal that follows only levels 0 and 1
  is therefore rejected;
- every policy record equal to its artifact group in opening method,
  subring dimension, A-ring dimension, and security route. The `witness=`
  record is compared with the level's last artifact group, and each
  `preN=` or `prefix=` record with the preceding artifact group in the
  same position. The level's `rel=` equals the artifact's relation mode,
  and the witness record's `src=` equals the artifact's source encoding;
- the terminal record equal to the artifact terminal in A-ring dimension
  and route, and from step 5 in opening method and subring dimension.
  Before step 5 the terminal has no `opening_method` field in the
  artifact, and a row that carries one is rejected. From step 5 the field
  is required;
- in final mode, no `source_encoding` field at any artifact level. With
  the comparison above, a final-mode artifact that names
  `EvaluationTrace` at a group or at the terminal is rejected, because
  the final policy format has no such record.

The script counts a row's `EvaluationTrace` records from the artifact's
methods, after this comparison, and not from the policy text. A policy
that prints packing for a schedule that keeps an evaluation-trace fold or
terminal is therefore rejected in every mode and cannot pass
`--packing-only`.

*The formats.* It checks the catalog against one of three formats, which
the script's docstring defines:

| Mode | Catalog | What it requires beyond the format |
|---|---|---|
| `--mode historical` (default) | the base commit | `k s` divides `d_A` at a packing record; every reduced-evaluation fold is an evaluation-trace fold; every packing fold is on the Linf route; the terminal is an evaluation-trace terminal |
| `--mode transition --step N`, `N` in 2 to 5 | after step `N` of the spec | step 2: `k s` divides `d_A`; from step 3: `s` divides `d_A`; from step 4: a packing fold may use reduced evaluation (`quotient=0`) and the L2 route; step 5: the terminal may be a packing terminal and its record carries `s=`. The `src=` field must match the record's own method |
| `--mode final` | after step 6 | every group and the terminal use packing; no `src=` and no `eor=` field |

`--catalog PATH` reads another catalog file and `--schedules DIR` another
artifact directory.

*The step-6 precondition.* `--packing-only`, with `--mode transition`, is
the one acceptance rule for the step-5 catalog before step 6 starts. It
passes exactly when the rows that still have an evaluation-trace record
are the rows of the exception list. `--exceptions FILE` names the list;
without it the list is empty. The checked-in list is
`step6-exceptions.tsv`. It has a header and no row at this revision, and
the step-6 PR adds a row only for a decision a maintainer has recorded.
Its columns:

| Column | Content |
|---|---|
| `family`, `logical_key` | the catalog row |
| `step5_proof_bytes` | the row's `proof_bytes` in the step-5 catalog |
| `forced_packing_proof_bytes` | the planner's proof bytes for the same key when it may select only packing |
| `decision` | where the maintainer recorded the decision, for example the PR comment's URL |

The check fails on a row with an evaluation-trace record that the list
does not name, on a listed row that is not in the catalog or no longer
has an evaluation-trace record, on a `step5_proof_bytes` that differs
from the catalog's `proof_bytes`, on a repeated row, on a size that is
not a number, on an empty `decision`, and on a file whose columns are
not these five.

`--mode final --exceptions FILE` checks the same list against the step-6
catalog. Every listed row must be in that catalog, and its `proof_bytes`
must equal the entry's `forced_packing_proof_bytes`. A difference means
the maintainer decided on a size that step 6 did not produce, and the
check fails.

*The summary.* In historical mode the script prints a summary. Per row it
counts the folds of each opening method and relation mode, sums the fixed
message bytes of the extension opening reduction at nonterminal folds and
at the terminal (the `eor=` fields), and subtracts the largest collapse
charge: one collapse message per fold and one at the terminal (98 bytes
at `k = 4`, 34 at `k = 2`, each with the largest nonce). The summary line
"net bytes saved at unchanged geometry" is that difference. It is not a
net proof-size change: the `eor=` field does not include the reduction's
own grinding nonces, and the planner re-selects every geometry after the
change.

`--grinding-entries` counts those nonces. Per profile it prints how many
grinding-plan entries of the reduction the spec removes (one for the
opening point, one for the claim batch when the opening has several
claims, and one per sum-check round, each with one nonce in the proof)
and how many collapse entries it adds. It counts entries and does not
price their nonce bytes.

`--l2-dimensions` prints the number of A matrices on the L2 route by
profile, kind (nonterminal fold or terminal), and A-ring dimension, and
lists the L2 folds whose dimension is not the most common one of their
profile.

`--witness-polynomials` prints the number of witness groups by profile,
kind (root or recursive level), and serialized polynomial count.

```text
python3 specs/evidence/galois-collapsed-packing/opening_method_census.py
python3 specs/evidence/galois-collapsed-packing/opening_method_census.py --rows
python3 specs/evidence/galois-collapsed-packing/opening_method_census.py --grinding-entries
python3 specs/evidence/galois-collapsed-packing/opening_method_census.py --l2-dimensions
python3 specs/evidence/galois-collapsed-packing/opening_method_census.py --witness-polynomials
python3 specs/evidence/galois-collapsed-packing/opening_method_census.py --mode transition --step 4
python3 specs/evidence/galois-collapsed-packing/opening_method_census.py --mode transition --step 5 --packing-only --exceptions specs/evidence/galois-collapsed-packing/step6-exceptions.tsv
python3 specs/evidence/galois-collapsed-packing/opening_method_census.py --mode final --exceptions specs/evidence/galois-collapsed-packing/step6-exceptions.tsv
python3 specs/evidence/galois-collapsed-packing/opening_method_census.py --self-test
```

`opening-method-census-72d0519a4.txt` is the summary,
`opening-method-grinding-entries-72d0519a4.txt` the `--grinding-entries`
output, `l2-dimensions-72d0519a4.txt` the `--l2-dimensions` output, and
`witness-polynomials-72d0519a4.txt` the `--witness-polynomials` output on
`main` at `72d0519a4`. On that commit 27 root witness groups have two
polynomials (1 on fp32 and 26 on fp128), 7 have four (all on fp128), and
all 593 recursive witness groups have one. No evaluation-trace level of that
catalog opens a setup prefix; every reduction there therefore has one
claim. Every L2 fold of that catalog opens one group: the L2 check above
passes on every row. The L2 A matrices on that commit:

| | fp32 | fp64 | fp128 |
|---|---|---|---|
| L2 folds at `d_A = 64` | 0 | 42 | 196 |
| L2 folds at `d_A = 128` | 24 | 2 | 0 |
| L2 terminals at `d_A = 64` | 0 | 18 | 81 |
| L2 terminals at `d_A = 128` | 15 | 0 | 0 |

The two fp64 folds at `d_A = 128` are the level-3 folds of
`fp64_dense_recursive` at `final=21:1` and `final=25:1`. On that commit the transition and final modes reject the catalog, as they
must: its artifacts carry epoch 6.

The self-test builds catalog rows and matching artifact rows in every
format and runs accepting and rejecting fixtures for every mode. Besides
the format checks (a reduced-evaluation packing fold, a packing fold on
the L2 route, a packing terminal with `s = d_A` and with `s < d_A`, a
leftover `src=` or `eor=` field in final mode) it has these fixtures:

| Fixture | Result |
|---|---|
| Step-5 packing terminal on the L2 route after only levels 0 and 1 | rejected: the terminal's level is 2 |
| The same terminal on the Linf route | accepted |
| A packing level with `chunks=0@0` | rejected |
| A valid step-2 catalog read as step 3 or as step 4 | rejected: artifact epoch 7 |
| Every step's catalog read as each other step | rejected |
| A catalog with a header and no row, under `--packing-only` | rejected |
| fp32 evaluation-trace witness and setup prefix, arity 18, two claims, `eor=592` | rejected |
| The same level with `eor=672` | accepted |
| The same level with a prefix of arity 19 (`eor=704`) or three prefix polynomials (`eor=832`) | accepted |
| An L2 record with fold basis 4, at a fold and at the terminal | rejected |
| An L2 level that also opens a setup prefix (two groups) | rejected |
| A level-3 L2 fold whose sole witness group stores two polynomials: an evaluation-trace fold in historical mode and at steps 2, 4, and 5; a packing fold at steps 4 and 5, under `--packing-only`, and in final mode | rejected |
| A recursive witness group on the Linf route that stores two or four polynomials | rejected |
| A root witness group that stores two or four polynomials | accepted, with the same counts and prices as the one-polynomial row |
| A group whose polynomial count is zero, negative, or not an integer | rejected |
| A witness record whose method, `s`, `d_A`, or route differs from its artifact group | rejected |
| A level whose `rel=` or `src=` differs from the artifact's relation mode or source encoding | rejected |
| A precommitted or setup-prefix record whose method, `s`, or `d_A` differs from its artifact group | rejected |
| An artifact with an unknown method, route, relation mode, or source encoding, or without one of them | rejected |
| A terminal whose `d_A` or route differs from the artifact terminal | rejected |
| Step 4: an artifact terminal that carries `opening_method` | rejected |
| Step 5: a policy with a packing terminal at `s = d_A` whose artifact terminal names `EvaluationTrace`, alone and under `--packing-only` | rejected |
| Step 5: a packing terminal whose artifact `s` differs, an evaluation-trace terminal whose artifact names packing, an artifact terminal with no method | rejected |
| Step 5: a policy that prints packing at every level and at the terminal, paired with a schedule that keeps its evaluation-trace folds and terminal, alone and under `--packing-only` | rejected |
| Final mode: an artifact level that carries `source_encoding`; an artifact witness, setup prefix, or terminal that names `EvaluationTrace` | rejected |
| A level whose `in`, group count, or level count differs from its artifact row | rejected |
| A repeated logical key, a family with no artifact or no catalog row, a wrong `fold_levels`, a repeated row digest | rejected |
| Artifact rows in catalog order and not in digest order | rejected |
| `--packing-only` with one evaluation-trace row and no exception | rejected |
| The same with that row listed and the right `step5_proof_bytes` | accepted |
| An exception with wrong bytes, no decision, a size that is not a number, a repeated row, or a row with no evaluation-trace record | rejected |
| Final mode with a listed row whose `forced_packing_proof_bytes` equals the catalog's `proof_bytes` | accepted |
| Final mode with a listed row whose predicted size differs, a listed row that is not in the catalog, or a repeated row | rejected |

The transition and final modes are tested on these fixtures only, because
no catalog of steps 2 to 6 exists yet.

## Response model rules

`response_model_rules.py` restates the integer formulas of
`crates/akita-planner/src/response_model.rs` that the spec's source-moment
rule and diagnostics rule use: `round_moment_up` (seven significant bits,
rounded upward), the tensor transform of `tensor_packed_moments`, and the
frozen cap of `response_l2_sq_cap`, which is `ceil(206 M c / 195)` for a
modeled mean source energy `M` and a squared challenge mass `c`. Without
an option it reads the constants from the Rust file and fails if they
differ from its own.

```text
python3 specs/evidence/galois-collapsed-packing/response_model_rules.py
python3 specs/evidence/galois-collapsed-packing/response_model_rules.py --self-test
```

It checks three statements of the spec:

- *Rounding order.* `main` accumulates the logical components of a
  recursive witness, applies the tensor transform, and rounds once. The
  spec keeps rounded logical components in the search state, and an
  evaluation-trace consumer with `k > 1` applies the transform and rounds
  again. A logical energy of 129 at `k = 4` gives 226 on `main` and 228
  under the spec. Over the logical energies below `2^18` and `k` in 2 and
  4, the spec's value is never below `main`'s for the same logical
  energy, and the largest ratio is 58/57. The script compares single
  values at one consumer and claims no ordering across different
  predecessor states. At `k = 1`, and for the local peak at every `k`, the two orders
  agree. Without the consumer's second rounding the value can fall below
  `main`'s (logical energy 100 at `k = 4`: 175 against 176).
- *Modeled energy from the cap.* `M = floor(195 cap / (206 c))` for every
  `M` below `2^18` and `c` in 71, 75, and 31, the squared masses of the
  certified challenge families.
- *Envelope decision.* The rule `100 S > 103 M` on integers. For
  `M = 133`, `S = 137`, `c = 31` the cap is 4,356 and the rule holds
  (13,700 against 13,699), while the ratio computed from the cap without
  recovering `M` is 1.029976.

`response-model-rules-72d0519a4.txt` is its output on `main` at
`72d0519a4`. The script models single values. It does not model the
planner's search, the Linf cap, or a measured response.

## Benchmark statistic

`benchmark_statistic_check.py` loads `scripts/profile_bench_report.py` of
the checked-out commit, combines three runs whose peak RSS and serialized
proof length are both 100, 120, and 101, and prints what the combined
summary reports for each next to the median, with the number of per-run
values the summary retains.

```text
python3 specs/evidence/galois-collapsed-packing/benchmark_statistic_check.py
python3 specs/evidence/galois-collapsed-packing/benchmark_statistic_check.py --self-test
```

`benchmark-statistic-72d0519a4.txt` is its output on `main` at
`72d0519a4`: the median is 101, the combined summary reports 120 for the
RSS (the maximum) and 100 for the proof length (the first run), and it
retains the RSS of every run and the proof length of none. The spec's
benchmark rule decides from medians and therefore requires a review
report that retains both per run. The self-test covers the base
behavior and the required one on stand-in functions. The script reads
the ordinary combined summary and not the review report. Its output
therefore records the base report's behavior and can stay as it is after
step 2. The step-2 PR's own reporting test reads the review report and
checks both medians, the retained samples, and the maximum RSS of the
ordinary report.

## Removal inventory

`removal_inventory.py` lists the files that step 6 of the spec deletes and
counts their lines at the checked-out commit. Each file has a class:
`whole` (deleted whole), `test` (tests and benchmarks of the removed code,
deleted whole), or `shared` (a file that packing also uses, from which only
the evaluation-trace items leave). Step 6 renames each shared file after
`PreparedProverLinearTerms`, which stays:

| Shared file under `crates/akita-cpu-backend/src/opaque/sumcheck/relation_range_image/` | After step 6 |
|---|---|
| `evaluation_trace.rs` | `prepared_linear_terms.rs` |
| `evaluation_trace/tests.rs` | `prepared_linear_terms/tests.rs` |

*Scope.* Every mode reads the tracked Rust files of the whole repository:
the crates, the fuzz targets under `fuzz/`, the profiling harnesses under
`profile/`, and any other tracked `*.rs` file. It reads no other file
type; the doc guardrails check the Book and the specs for dead symbols.

The inventory fails if a listed file is missing, if a tracked Rust file
has a removed module name in its path and is not listed, or if a rename
target already exists.

```text
python3 specs/evidence/galois-collapsed-packing/removal_inventory.py
python3 specs/evidence/galois-collapsed-packing/removal_inventory.py --identifiers
python3 specs/evidence/galois-collapsed-packing/removal_inventory.py --check-removed
python3 specs/evidence/galois-collapsed-packing/removal_inventory.py --self-test
```

`--identifiers` counts the removed names in the tracked Rust files. It
splits every identifier into its words, at underscores and at case
changes, and matches a removed name as a whole run of words: `reorder`
and `error` do not match `eor`. On `72d0519a4` the names also occur
outside `crates/`: `fuzz/src/targets/challenges.rs` uses
`FoldChallengeDrawDomain::EvaluationTrace`, and
`profile/akita-recursion/glue/src/wire/tests.rs` uses
`GroupOpeningPlan::evaluation_trace`.

`--check-removed` is the check the step-6 PR must pass. It fails unless
all of these hold: no removed name is left in an identifier; every
`whole` and `test` file is deleted; each shared file is gone from its old
path and its rename target exists; and no tracked Rust file has a removed
module name in its path. The self-test covers each of these failures on
lists of paths, and keeps the tests that a removed name matches whole
words and never a substring.

`removal-inventory-72d0519a4.txt` and `removal-identifiers-72d0519a4.tsv`
are the outputs of the first two commands on `main` at `72d0519a4`: 3,816
lines in 10 files deleted whole, 334 lines in 4 test and benchmark files,
and 1,457 lines in the 2 shared files. The script does not split the
shared files, and it does not count branches inside other files.

## Catalog comparison

Steps 2 to 6 of the four specs each add five files here,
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
