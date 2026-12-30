# Tier-1 proof-size reductions evidence

Evidence for the six proof-size specs. The scripts, their outputs and this
README were written for one long draft that held all six as numbered parts,
and they keep that numbering:

| Part | Spec |
|---|---|
| 1 | [`finer-sis-tables.md`](../../finer-sis-tables.md) |
| 2 | [`extraction-constant.md`](../../extraction-constant.md) |
| 3 | [`euclidean-pricing-of-linf-folds.md`](../../euclidean-pricing-of-linf-folds.md) |
| 4 | [`stride-gadget.md`](../../stride-gadget.md) |
| 5 | [`truncated-terminal-inner-images.md`](../../truncated-terminal-inner-images.md) |
| 6 | [`per-proof-rice-parameter.md`](../../per-proof-rice-parameter.md) |

Below, "the spec" means the spec of the part in question. A numbered
invariant, alternative or precondition refers to the long draft, which is
`specs/tier1-proof-size-optimizations.md` at commit `927b5df6b`; the six
specs state the same rules without those numbers.

Every Python script needs only the standard library and runs from the
repository root. All data is tied to `main` at `72d0519a4`.

The spec labels each number. This folder produces every kind but the last:

| Label | Source |
|---|---|
| census | read from the checked-in artifacts, catalog and SIS tables |
| exact | the SIS estimator, run at the exact bound of a matrix |
| ladder-derived | a rank read from a generated or regenerated table at a ladder key, with the schedule held fixed |
| re-plan | the planner, re-run on the whole catalog with a prototype of the pricing |
| measured | proofs produced by the profile example |
| model | a Python model of the arithmetic or of the response distribution |
| to be measured | not known; the spec says which PR measures it |

To check that every saved output still comes out of its script, run this
from the repository root. It writes nothing and takes about four minutes
(`--skip-model` leaves out the three minutes of `truncation_model.py`):

```text
python3 -I -B specs/evidence/tier1-proof-size-optimizations/check_outputs.py
```

It does not re-run the planner or the SIS estimator. The re-planned
catalogs, the truncation row files, the score lines, the two estimator data
files and the measured Rice sizes are inputs to it; the sections below say
how each was produced. Besides the byte comparison of each output, it pins
41 summary lines that the spec quotes (40 with `--skip-model`), and it runs
`replan/apply_truncation.py --check` on the five truncation variants. That
check covers 581 rows with a Euclidean-route terminal, which the script
truncates and compares with a search over every rank, and 49 rows with an
infinity-route terminal, which it leaves untruncated.

The census, the table structure and the catalog comparisons read the
schedule artifacts, the catalog and the generated SIS tables of a source
tree. By default that is the checkout that holds this folder. After a part
of the spec lands, those inputs differ from `72d0519a4`, and the saved
outputs no longer come out of them. `--root DIR` reads another tree:

```text
git worktree add ../akita-72d0519a4 72d0519a4
python3 -I -B specs/evidence/tier1-proof-size-optimizations/check_outputs.py --root ../akita-72d0519a4
```

## Files

| File | Content |
|---|---|
| `sizing_census.py`, `sizing-census-72d0519a4.tsv` | one row per A matrix of every catalog row |
| `exact-width-rows-72d0519a4.tsv` | estimator widths at bounds that are not table keys |
| `l2-eighth-octave-table-72d0519a4.tsv` | the Euclidean table on the eighth-octave ladder, ring dimensions 64 and 128 |
| `check_outputs.py` | runs every script and compares its output with the saved file |
| `exact_pricing.py`, `exact-pricing-output.txt` | static pricing of every matrix under each part |
| `table_structure_check.py`, `table-structure-output.txt` | structure of the two SIS tables: raw and effective rows, total dimension, key lists of Part 1 |
| `byte_quantities.py`, `byte-quantities-output.txt` | budget, estimate and measured size of the terminal `z` payload, and the estimate under Part 6 |
| `truncation_model.py`, `truncation-model-output.txt` | arithmetic model of Part 5 |
| `extraction_constants_check.py` | arithmetic of Part 2 |
| `stride_gadget_check.py` | exhaustive check of Part 4 |
| `rice_parameter_check.py` | the Rice rule and the canonical parameter of Part 6 |
| `replan/prototype.patch` | the planner prototype, a patch against `72d0519a4` |
| `replan/catalog-*.tsv`, `replan/results.txt` | the re-planned catalogs and their comparison with `main` |
| `replan/compare_catalogs.py`, `replan/schedule_shapes.py` | comparison and shape summary of a re-planned catalog |
| `replan/apply_truncation.py` | subtracts the Part 5 saving from a re-planned catalog |
| `replan/truncation-rows-*.tsv` | per catalog row of a truncation variant: the planned terminal, the planner's `proof_bytes`, and the saving |
| `replan/score-main.txt`, `replan/score-ladder8-stride.txt` | the objective terms of the planner's winner on every row, with every switch off and with the stride |
| `replan/objective_terms.py`, `replan/objective-terms.txt` | compares those terms on the rows that grow under the stride |
| `replan/exact_width_jobs.py`, `replan/l2_table_to_tsv.py` | reproduce the two data files above |
| `replan/rice-measured.txt` | `z` payload sizes of real proofs at each Rice parameter |

## Sizing census

`sizing_census.py` reads every schedule artifact under `artifacts/schedules/`,
the catalog `artifacts/schedule-catalog.tsv`, and the two generated SIS tables
under `crates/akita-params/src/sis/`. It writes one row per A matrix: one per
opening group of every nonterminal fold, and one per terminal.

```text
python3 specs/evidence/tier1-proof-size-optimizations/sizing_census.py \
  > specs/evidence/tier1-proof-size-optimizations/sizing-census-72d0519a4.tsv
```

The table goes to standard output and a summary to standard error. The
checked-in file has 924 matrices on 126 catalog rows. The docstring of the
script defines every column. The column `blocks` is the block count of the
matrix, and `fold_challenges` is `F`, the number of fold challenges of the
fold that folds it, summed over the groups of the fold.

The script asserts two facts about `main` while it runs:

- the rank of every A matrix in the artifacts equals the smallest rank that
  the SIS table lists for the matrix's width at its table key;
- the table key of every Euclidean-route matrix is the next power of two of
  `64 * Gamma^2 * S`, with `S` the response cap of the artifact and `Gamma`
  the operator-norm threshold of its challenge family.

Summary:

| | fp32 | fp64 | fp128 |
|---|---:|---:|---:|
| Nonterminal infinity-route matrices | 72 | 71 | 391 |
| of which the table key is above the exact bound | 0 | 0 | 113 |
| Nonterminal Euclidean-route matrices | 24 | 44 | 196 |
| Nonterminal matrices with at most 8 blocks | 29 | 38 | 200 |
| Nonterminal matrices with `F <= 8` | 28 | 38 | 140 |
| Terminals | 20 | 18 | 88 |
| of which Euclidean route | 15 | 18 | 81 |
| Terminal payloads as a share of `proof_bytes`, min / median / max | 59% / 64% / 98% | 55% / 57% / 72% | 56% / 64% / 96% |
| Terminals whose Rice parameter is not the model's minimizer | 0 of 15 | 18 of 18 | 0 of 81 |
| Model bytes saved at the minimizer, before the header byte of Part 6 | 0 | 289 to 387 | 0 |
| Model bytes of the Rice code above the entropy, scheduled parameter | 168 to 240 | 530 to 604 | 272 to 342 |
| the same at the model's minimizer | 168 to 240 | 217 to 242 | 272 to 342 |

The Rice rows are a model. The model draws each response coordinate from a
centered Gaussian whose variance is the response cap of the artifact, divided
by the planner's two margins (`40/39` and `1.03`) and by the number of
coordinates. The census rounds that variance to three decimals and searches
three parameters on each side of the scheduled one. The model covers the
Euclidean-route terminals only: an infinity-route terminal has no response
cap.

The share row covers every terminal, with `z` at its byte budget.
`byte_quantities.py` gives the share on the Euclidean-route terminals
alone, with `z` at its byte budget (55% to 74%) and as the catalog counts
it (55% to 72%).

## Table structure

`table_structure_check.py` reads the two generated SIS tables under
`crates/akita-params/src/sis/` and the census.

```text
python3 specs/evidence/tier1-proof-size-optimizations/table_structure_check.py \
  > specs/evidence/tier1-proof-size-optimizations/table-structure-output.txt
```

It prints five sections and asserts every figure that Part 1 of the spec
takes from it:

1. the raw rows of both tables, and the cells where a width rises with the
   key or falls with the rank;
2. the effective rows (the suffix maximum over larger keys), the cells they
   raise, the regression fixtures of the spec, and that no catalog matrix
   changes rank under them. The effective rows are monotone in the key and
   not in the rank: the section counts the entries whose effective width
   falls at the next rank (13 on fp32, 27 on fp64, none on fp128, none on
   the Euclidean table) and prints the explicit-rank fixture of the spec
   (fp32, ring dimension 128, key 260046724);
3. the pairs of cells with the same total dimension `rank * d`, and how
   many satisfy `width(2d, r) = floor(width(d, 2r) / 2)`;
4. the key counts and the size of the generated source files, the precision
   of the Euclidean ladder (the largest gap between adjacent keys and the
   largest rounding loss of an integer bound, which differ), and the key
   counts at 4, 8 and 16 keys per octave;
5. the role-A keys of the infinity-norm table today and on the
   quarter-octave ladder of Part 1, per cell, with the count and the SHA-256
   of each key list. It derives them with a port of
   `derive_inner_coeff_linf_bounds`, which it checks against the keys of
   the generated table.

## Byte quantities

`byte_quantities.py` reads the census and `replan/rice-measured.txt`.

```text
python3 specs/evidence/tier1-proof-size-optimizations/byte_quantities.py \
  > specs/evidence/tier1-proof-size-optimizations/byte-quantities-output.txt
```

For every Euclidean-route terminal it computes the byte budget of `z` (the
parser maximum), the estimate that the catalog counts (the smaller of the
budget and the formula `E`), and the estimate under Part 6. It prints, per
field size: the ranges of the three, on how many terminals the catalog
counts the estimate (96 of 114) and on how many the budget (the 18 of
fp64), the change of the estimate under Part 6, the terminal's share of
`proof_bytes` under both countings, and the eight measured payloads. It
pairs each measured payload with the catalog row of its own schedule,
asserts that the budget, the coordinate count and the scheduled parameter
of that row equal the measurement's, and prints the payload next to that
row's budget and estimate. The measured payloads are 1,953 to 1,971 B below
the estimate of their row on fp32, 2,386 to 2,488 B on fp64, where the
estimate is the budget, and 2,256 to 2,282 B on fp128.

## Exact pricing

The generated tables hold the largest secure width at each rank for a ladder
of bounds. To price a matrix at a bound that is not on the ladder, the
prototype adds an estimator example, `exact_width_rows`, that prints the
largest secure width at given bounds and ranks.

```text
python3 specs/evidence/tier1-proof-size-optimizations/replan/exact_width_jobs.py \
  specs/evidence/tier1-proof-size-optimizations/sizing-census-72d0519a4.tsv > jobs.txt
cargo run -p akita-sis-estimator --release --example exact_width_rows -- jobs.txt
```

The first command writes one job for each bound and rank range that
`exact_pricing.py` looks up, and the stride bounds of the twelve direct
terminals, which `exact_pricing.py` does not look up because a direct
terminal has no stride: 1,928 jobs on 1,846 distinct keys (a key is a norm,
a profile, a ring dimension and a bound). The second runs in a
checkout with `replan/prototype.patch` applied and prints the rows of
`exact-width-rows-72d0519a4.tsv`, without a header line. The checked-in file
has the header and every key and rank that the job file names, with a wider
range of ranks on some keys; `check_outputs.py` checks the coverage.

`l2-eighth-octave-table-72d0519a4.tsv` is the Euclidean table regenerated on
the eighth-octave ladder, restricted to ring dimensions 64 and 128. To
reproduce it, apply the patch, regenerate the table, and convert it. The
patched estimator generates sixteen keys per octave, and `--eighth` keeps
every second one:

```text
cargo run -p akita-sis-estimator --release --example euclidean_width_table -- \
  --format rust-split --output crates/akita-params/src/sis/generated_l2_sis_table
python3 specs/evidence/tier1-proof-size-optimizations/replan/l2_table_to_tsv.py . --eighth \
  > specs/evidence/tier1-proof-size-optimizations/l2-eighth-octave-table-72d0519a4.tsv
```

`exact_pricing.py` reads the census and the two data files. It is *static*:
every schedule stays as it is on `main`, and only the price of one A matrix
changes.

```text
python3 specs/evidence/tier1-proof-size-optimizations/exact_pricing.py \
  > specs/evidence/tier1-proof-size-optimizations/exact-pricing-output.txt
```

It prints seven sections; `exact-pricing-output.txt` is its output. Sections
3 and 4 import `table_structure_check.py` for the effective rows and the
ladder keys.

1. Euclidean-route matrices that get a lower rank, for each extraction
   constant, at the exact bound and on ladders of 1, 2, 4 and 8 keys per
   octave, and the same count among matrices with at most 8 blocks and
   among folds with `F <= 8`.
2. Euclidean-route terminals: the best rank, `d_t` and mode of Part 5, and the
   bytes saved, for each constant and ladder.
3. Infinity-route terminals: the bytes Part 5 saves under the six-sigma gate
   of the spec and under the deterministic bound, at the current key of
   each terminal.
4. Infinity-route folds priced on the Euclidean table (Part 3): with the
   threshold of the ring that the fold draws in, with the digits fixed, and
   then together with a sampled set of strides of Part 4. A stride is
   sampled only on a nonterminal fold with a basis of at least 4 and at
   least two digits. A direct terminal is priced from its scheduled cap.
5. Infinity-route matrices at their exact bound, and with an unrestricted
   stride on the folds that can carry one (Parts 1 and 4); and the twelve
   direct terminals sized from their scheduled cap on the keys of `main`.
6. Part 5 admission as four separate results per terminal shape: (a) the
   drop counts `d_t` at which each carry variant meets preconditions 1 to
   4, with unbounded integers; (b) the largest `d_t` at which the checked
   `u128` arithmetic of precondition 6 holds, per constant; (c) the largest
   `d_t` at which the pricing bound has a key; (d) the `d_t` at which the
   scheduled rank is admitted at that key and the width `m + n'`. Then the
   candidate that the search selects per constant, with its caps, bound,
   key and pricing width; the ranks that admit the carry-only variant at
   its smallest `d_t`; the `d_t = 47` cases where the arithmetic passes and
   the table has no key; and for an infinity-route terminal the bounds
   `8 omega tau_T` and `8 omega max(tau_T, R_inf)` at the last admitted
   and the first rejected `d_t`. The search over the ranks for the
   carry-only variant reads the ladder as the spec defines it (eight keys
   per octave in `[2^32, 2^68)` and powers of two outside), not the
   prototype's table.
7. Figures that the spec quotes: the rounding loss of the ladders, the
   Part 3 bounds by ring dimension, the rank frontier, the savings as a
   share of the payloads, and the estimate of `z` under separate caps and
   under one joint cap (Alternative 8 of the spec), both before and after
   the clip at the byte budget.

The sections do not all read the same data, and the spec labels a number by
its section:

| Section | Data |
|---|---|
| 1 | the eighth-octave table (ladder-derived); the exact-bound columns read estimator rows at the exact bound (exact) |
| 2, 7 | the eighth-octave table (ladder-derived) |
| 3 | the infinity-norm table of `main` at the terminal's current key: a static calculation, not a price at an off-grid bound |
| 4 | the eighth-octave table for the Euclidean price, and estimator rows for the infinity-route rank at a stride |
| 5 | estimator rows for the folds, and the table of `main` for the terminals |
| 6 | (a) and (b): integer arithmetic (model). (c) and (d): the eighth-octave table for a Euclidean terminal (ladder-derived) and the infinity-norm table of `main` for an infinity-route terminal (static, current-key) |

Not covered: the rank of a direct terminal at the bound `8 omega tau_T`
itself or on the quarter-octave ladder of Part 1. The estimator rows of
this folder do not include those bounds.

## Planner re-plans

A static count cannot say what the planner does with a cheaper matrix: it may
move the cut-over between routes, change a fold shape, or drop a fold level.
The re-plans run the real planner on all 126 catalog rows with a prototype of
the pricing.

### Prototype

`replan/prototype.patch` applies to `72d0519a4`. It changes pricing only. It
produces no proofs, and the verifier and prover do not implement any part. It
omits the regenerated table files, which the command above produces. Each
part is off unless its environment variable is set. With every variable
unset the patched planner selects, on all 126 rows, a schedule with the
setup capacity, setup size, fold levels and `proof_bytes` of the checked-in
catalog (`replan/score-main.txt`, checked by `replan/objective_terms.py`).
The catalog's `row_digest` column was not compared.

| Variable | Effect |
|---|---|
| `AKITA_PROTO_L2_STEPS=1\|2\|4\|8\|16` | keys per octave of the Euclidean ladder (Part 1) |
| `AKITA_PROTO_EXTRACTION=256_9` | constant `256/9` on every Euclidean-route matrix (Part 2) |
| `AKITA_PROTO_EXTRACTION=terminal_1543_100` | `1543/100` on the terminal, `256/9` on every other matrix |
| `AKITA_PROTO_EXTRACTION=1543_100` | `1543/100` on every Euclidean-route matrix |
| `AKITA_PROTO_STRIDE=1` | the stride gadget on infinity-route folds (Part 4) |
| `AKITA_PROTO_TRUNC=1` | truncated inner images on Euclidean-route terminals (Part 5) |
| `AKITA_PROTO_RICE_DUMP=1` | the decoder of the terminal `z` payload prints the payload size at each Rice parameter |
| `AKITA_PROTO_SCORE_DUMP=1` | the planner prints the objective terms of the winning schedule of each row |

Differences from the design:

- **Ladder.** The prototype puts the ladder at every exponent; the spec
  restricts it to `2^32 <= key < 2^68`. Every Euclidean key that the
  re-planned schedules select lies in that range
  (`replan/schedule_shapes.py`). The restriction therefore does not change
  the result. The prototype's table has sixteen keys per octave, so that one
  build can run every ladder; the spec proposes eight.
- **`1543/100`.** The design allows it on a fold with at most eight challenge
  coordinates. `terminal_1543_100` applies it to the terminal only, which the
  design allows (the terminals have 5 to 7 blocks). `1543_100` applies it
  everywhere, which the design does not allow on the wide folds: 144 of the
  264 Euclidean-route fold matrices of that re-plan have more than eight
  blocks. Its result is an experimental comparison. It is not a result the
  design reaches, and it is not a bound on what the design reaches.
- **Part 5.** The prototype prices truncation at the rank that the planner
  selected for the terminal. It does not search a higher rank with more
  dropped bits; `exact_pricing.py` finds no terminal where that wins. While
  it searches, it prices the carry at 5 bits per coefficient for carry-only
  and 9 for carry-and-wrap, and the residual cap with `isqrt(2nd) + 1` in
  place of `isqrt_ceil(2nd)`. It decides which carry variant is admissible
  from the bit length of `theta`, not from the inequalities of the spec. On
  a Euclidean-route terminal it computes the key from the bound with the
  residual. It does not truncate infinity-route terminals, and it
  therefore raises no infinity-norm key for a residual as the terminal
  search of the spec does. It does not search the extraction constant.
  The planner uses that estimate to choose the schedule, but the
  `proof_bytes` it writes are those of the untruncated wire format.
  `replan/apply_truncation.py` therefore recomputes the saving of each
  chosen terminal with the formulas of the spec (`best_truncation` of
  `exact_pricing.py`, at the planned rank and on the eighth-octave ladder)
  and subtracts it. It passes the planned rank and the planned constant.
  On each of the 581 rows with a Euclidean-route terminal, over the five
  catalogs, it asserts that the search over every rank from 1 to 20 gives
  the same choice. It returns the 49 rows with an infinity-route terminal
  unchanged. The checked-in catalogs of the truncation variants hold the
  result.
- **Part 4.** On an infinity-route fold whose modeled cap selected the
  digit count, the prototype prices the matrix at the smaller of the
  ordinary bound and the stride bound, when the stride bound has a key. No
  candidate keeps the ordinary gadget on such a fold. The design emits both
  alternatives where the stride lowers the rank and applies the
  stored-cap and frozen-commitment rules, which the prototype does not
  have. The stride bound is rounded up to a
  key of today's infinity-norm table, not to the quarter-octave ladder of
  Part 1. With `AKITA_PROTO_STRIDE=1` the function `audit_bound` of the
  schedule audit accepts every comparison that goes through it, not only
  the stride's bound, because the audit of `main` recomputes the bound
  without the stride.
- **Parts 3 and 6** and the finer infinity-norm table are not in the
  prototype.
- No part's grinding cost is priced: not the `F + 1` grinding bits that
  `1543/100` adds on each fold that uses it, and not the dither entry of
  Part 5. The per-matrix constant tag of Part 2 is not priced either.

### Commands

```text
git apply specs/evidence/tier1-proof-size-optimizations/replan/prototype.patch
cargo run -p akita-sis-estimator --release --example euclidean_width_table -- \
  --format rust-split --output crates/akita-params/src/sis/generated_l2_sis_table
cargo build --release -p akita-planner --features catalog-gen --bin gen_schedule_artifacts
AKITA_PROTO_L2_STEPS=8 AKITA_SCHEDULE_GEN_JOBS=6 \
  target/release/gen_schedule_artifacts OUT --row-progress \
  --catalog-baseline artifacts/schedule-catalog.tsv \
  --catalog-report OUT/report.tsv --catalog-snapshot OUT/catalog.tsv
python3 specs/evidence/tier1-proof-size-optimizations/replan/compare_catalogs.py \
  artifacts/schedule-catalog.tsv OUT/catalog.tsv
python3 specs/evidence/tier1-proof-size-optimizations/replan/schedule_shapes.py OUT
```

For a variant with `AKITA_PROTO_TRUNC=1`, compare the catalog that
`apply_truncation.py` writes, with the constant the variant used at the
terminal:

```text
python3 specs/evidence/tier1-proof-size-optimizations/replan/apply_truncation.py \
  OUT 256/9 OUT/catalog-truncated.tsv OUT/truncation-rows.tsv
```

The fourth argument writes one line per catalog row with the planned
terminal, the planner's `proof_bytes` and the saving. Those files are
checked in as `replan/truncation-rows-<variant>.tsv`, because the re-plan's
artifacts are not. `--check` recomputes every saving from such a file,
without planner output, and compares it with the file and with the catalog:

```text
python3 specs/evidence/tier1-proof-size-optimizations/replan/apply_truncation.py \
  --check specs/evidence/tier1-proof-size-optimizations/replan/truncation-rows-ladder8-trunc.tsv \
  specs/evidence/tier1-proof-size-optimizations/replan/catalog-ladder8-trunc.tsv
```

One re-plan of the catalog took 12 to 25 minutes on 5 threads when the
checked-in catalogs were made. No script recorded those times, and the
re-plan's artifacts are not checked in, only its catalog.

The score lines come from the same binary. With `AKITA_PROTO_SCORE_DUMP=1` it
prints one line per catalog row to standard error, starting with `SCORE`.
`replan/score-main.txt` holds those lines of a run with every other switch
off, and `replan/score-ladder8-stride.txt` those of the `ladder8-stride` run.
A score line carries no row key. `replan/objective_terms.py` therefore
compares the lines with the catalog as a multiset of four fields (setup
capacity, setup field elements, fold levels and `proof_bytes`). It does not
pair a line with its row, and it does not compare the work term:

```text
python3 specs/evidence/tier1-proof-size-optimizations/replan/objective_terms.py
```

### Variants

Each checked-in catalog `replan/catalog-<variant>.tsv` is the catalog
snapshot of one re-plan; for a variant with `trunc` it is the output of
`apply_truncation.py`. `replan/results.txt` holds, for each variant, the
output of `compare_catalogs.py` against `artifacts/schedule-catalog.tsv` and
the output of `schedule_shapes.py` on the re-plan's artifacts. The artifacts
themselves are not checked in.

| Variant | Switches |
|---|---|
| `ladder4` | `L2_STEPS=4` |
| `ladder8` | `L2_STEPS=8` |
| `ladder16` | `L2_STEPS=16` |
| `ladder4-c256` | `L2_STEPS=4 EXTRACTION=256_9` |
| `ladder8-c256` | `L2_STEPS=8 EXTRACTION=256_9` |
| `ladder16-c256` | `L2_STEPS=16 EXTRACTION=256_9` |
| `ladder8-trunc` | `L2_STEPS=8 TRUNC=1` |
| `ladder8-stride` | `L2_STEPS=8 STRIDE=1` |
| `ladder8-trunc-stride` | `L2_STEPS=8 TRUNC=1 STRIDE=1` |
| `ladder8-trunc-stride-c256` | `L2_STEPS=8 TRUNC=1 STRIDE=1 EXTRACTION=256_9` |
| `ladder8-trunc-stride-c256-t1543` | `L2_STEPS=8 TRUNC=1 STRIDE=1 EXTRACTION=terminal_1543_100` |
| `ladder8-trunc-stride-c1543` | `L2_STEPS=8 TRUNC=1 STRIDE=1 EXTRACTION=1543_100` |

Each switch name has the prefix `AKITA_PROTO_`.

Change of `proof_bytes`, mean / median / best row:

| Variant | fp32 | fp64 | fp128 | Rows that grew |
|---|---|---|---|---|
| `ladder4` | 0.00% / 0.00% / 0.00% | -0.52% / -0.33% / -3.43% | -0.03% / 0.00% / -2.23% | 0 |
| `ladder8` | 0.00% / 0.00% / 0.00% | -0.54% / -0.33% / -3.43% | -0.16% / 0.00% / -2.23% | 0 |
| `ladder16` | 0.00% / 0.00% / 0.00% | -0.54% / -0.33% / -3.43% | -0.20% / 0.00% / -3.20% | 0 |
| `ladder4-c256` | -2.76% / -3.23% / -5.49% | -3.09% / -2.94% / -3.67% | -0.58% / 0.00% / -6.47% | 0 |
| `ladder8-c256` | -2.76% / -3.23% / -5.49% | -3.32% / -3.00% / -4.94% | -0.58% / 0.00% / -6.47% | 0 |
| `ladder16-c256` | -2.76% / -3.23% / -5.49% | -3.41% / -3.20% / -4.94% | -0.58% / 0.00% / -6.47% | 0 |
| `ladder8-trunc` | -4.56% / -5.77% / -7.17% | -3.29% / -3.29% / -6.46% | -1.34% / -1.37% / -3.38% | 0 |
| `ladder8-stride` | -4.60% / -0.55% / -64.80% | -0.79% / -0.71% / -3.43% | -1.24% / -0.02% / -59.30% | 1 fp32 + 3 fp128 |
| `ladder8-trunc-stride` | -9.17% / -6.61% / -66.85% | -3.55% / -3.65% / -6.46% | -2.42% / -1.44% / -59.83% | 1 fp128 |
| `ladder8-trunc-stride-c256` | -10.95% / -8.68% / -67.49% | -6.68% / -6.50% / -7.96% | -2.89% / -2.01% / -59.92% | 1 fp128 |
| `ladder8-trunc-stride-c256-t1543` | -10.92% / -8.68% / -67.37% | -7.35% / -7.17% / -8.69% | -3.08% / -2.23% / -60.01% | 1 fp128 |
| `ladder8-trunc-stride-c1543` | -11.75% / -9.64% / -68.15% | -9.18% / -9.28% / -11.89% | -3.15% / -2.23% / -60.01% | 1 fp128 |

Notes:

- The `no-growth` figures of `compare_catalogs.py` count a row that grows as
  unchanged, which is what Invariant 4 of the spec does to it.
- Four rows end on `main` in an infinity-route terminal with 22 to 58
  blocks. Three of them carry the large savings of the stride variants:
  `fp32_dense_recursive` at 20 and 24 variables and `fp128_dense_recursive`
  at 20 variables. Two of those get a deeper schedule; the 20-variable fp32
  row keeps its three levels. The fourth, `fp32_dense_recursive` at 22
  variables (39 blocks), keeps its three levels and loses 5,932 B under
  `ladder8-stride` (222,714 B to 216,782 B).
- Four rows grow under `ladder8-stride`, by 1 B, 116 B, 815 B and 2,942 B.
  One row grows in each later variant, `fp128_onehot_recursive_multi_chunk_w2r3`:
  by 1,954 B in `ladder8-trunc-stride`, 1,794 B in
  `ladder8-trunc-stride-c256`, and 1,634 B in
  `ladder8-trunc-stride-c256-t1543` and `ladder8-trunc-stride-c1543`.
  `replan/objective_terms.py` prints the planner's objective terms of each on
  `main` and with the stride. The planner orders schedules by setup capacity,
  then by an exact score of bytes and work, then by bytes. On
  `fp32_dense_recursive` at 28 variables the stride winner has half the setup
  capacity, which ranks before bytes: the planner prefers it by design. On
  the three fp128 rows the setup capacity is equal and the stride winner has
  the larger exact score in the printed terms. The print does not show
  that the schedule of `main` remained a candidate at an unchanged or
  smaller complete score: it omits the padded setup envelope, the stride
  pricing applies to every eligible fold of every candidate, and a rebuilt
  rank changes the geometry of the levels that depend on it. Which
  comparison of the search differs on those three rows was not traced. The
  cause is unresolved until a complete objective trace or a migrated
  candidate shows it; the PR of Part 4 reports it.
- `ladder8-trunc-stride-c1543` is an experimental comparison: the design
  does not allow `1543/100` on a fold with more than eight challenge
  coordinates.

## Truncation model

`truncation_model.py` is an arithmetic model of Part 5. It does not model the
matrix A. Its response trials draw a witness from a rounded Gaussian; the
other trials have no witness. It draws the inner images at random, or sets
them to zero, and defines the left side of the terminal A check as
`sum_b c_b t_b mod q`, which is what an honest response satisfies. As in the
protocol it fixes the inner images and the dither first, and draws fresh fold
challenges at each attempt.

```text
python3 specs/evidence/tier1-proof-size-optimizations/truncation_model.py
```

It takes about three minutes. `truncation-model-output.txt` is its output.
The random draws are seeded, and the output is the same on every run. The
twelve cases are ten Euclidean-route terminals (three fp128 cases with `d_t`
8, 10 and 9, four fp32 cases, two fp64 cases, and one fp128 case with
`d_t = 24`, where only the carry is admissible) and two infinity-route
terminals. Each case has three kinds of trial. None of them is a population
of proofs:

- *residual trials*: 10,000 per Euclidean case and 3,000 per infinity case.
  Each samples the residuals directly, uniform and independent, with no
  inner image and no dither behind them, draws fold challenges, and
  evaluates the gate on `f`;
- *response trials*: 300 per Euclidean case. They share one witness, drawn
  from a rounded Gaussian, and one set of residuals, and they differ in the
  challenges, as the attempts of one proof do. Each evaluates both caps,
  `||z||^2 <= S` and `||f||^2 <= R`;
- *arithmetic trials*: 6 per case. They share one set of inner images and
  one dither and differ in the challenges. Each runs the prover's
  truncation and the verifier's recovery on full-width integers.

The challenges differ by kind of trial. The residual and response trials of
a Euclidean case take theirs from one filtered pool of 1,500 draws per
family, accepted by a floating-point predicate. The residual trials of an
infinity-route case, every arithmetic trial and the trials with zero inner
images draw unfiltered challenges of the family's shell. The rejection
fraction that the script prints is the share of sampled shell candidates
that the predicate rejects while it fills the pool.

On every case it asserts:

- every residual lies in `[-Delta/2, Delta/2)`, also for inner images in the
  top `Delta` values below `q` and for all-zero inner images;
- the identity `Delta (c_last h) + f = Y + q Q` over the integers;
- `|Q| <= Q_cap`, and the carry of each admissible variant is within its cap;
- the verifier's recovery of the last block reproduces the block that the
  prover truncated;
- with the wrap, no other wrap within `2 Q_cap` of the true one, in either
  direction, gives the same right-hand side with a carry within its cap;
- the carry payload, coded with the scheduled Rice parameter, fits the
  per-segment byte budget of the spec, and its mean size is within 10% of
  the planner's estimate;
- a fold challenge is invertible modulo `2^w` exactly when it has an odd
  number of odd coefficients.

It reports the rate at which the gate on the folded residual fails: 13 of
the 100,000 residual trials of the ten Euclidean cases, with 0 to 3
failures per case and a one-sided 95% upper bound of `3.00 * 10^-4` to
`7.75 * 10^-4` per case, and 0 of the 6,000 residual trials of the two
infinity-route cases (upper bound `9.98 * 10^-4` per case). No response
trial fails either cap. Given the residuals of one proof, the mean of
`||f||^2` over the challenges is `kappa * sum ||r_b||^2`; the script
reports that the cap is 14.1 to 17.1 standard deviations of that
conditional mean above its mean, over uniform residuals. That figure is not
a failure rate of the attempts of one proof. It also
reports that all-zero inner images with the dither give `||f||^2` at 1.003
times the model mean, and that residuals at the edge of the range give
2.980 times the mean, above the cap of 1.250 times; the dither is what
keeps an honest proof away from that edge.

## Stride gadget check

`stride_gadget_check.py` checks Part 4 exhaustively for bases 4, 8 and 16,
two and three digits, and every stride from 1 to `b^(digits - 1)`: 364
triples.

```text
python3 specs/evidence/tier1-proof-size-optimizations/stride_gadget_check.py
```

For each triple it asserts that the digit vectors reach exactly the integers
of the interval stated in the spec, that the diameter of that interval equals
the formula of the spec, that the decomposition of the spec returns digits in
range that reconstruct every value of the interval, and that the stride rule
of the spec gives the smallest stride that covers a given cap. It also
asserts that at the ordinary stride `b^(digits - 1)` the decomposition
equals the balanced decomposition by successive division, and it pins the
digit table of the spec's example (`b = 4`, two digits, stride 1), where
the low digit takes every value of its range.

## Extraction constants check

`extraction_constants_check.py` checks the arithmetic behind Part 2. It does
not check the extraction argument.

```text
python3 specs/evidence/tier1-proof-size-optimizations/extraction_constants_check.py
```

It asserts the centering identity on random real vectors, the value
`2 sqrt(k_4 k_4) = 16/3`, the inequality `I_t <= 4t / (t - 1)` for `t` from 4
to 1000, the bound `9 Z^2` on the sum of squared pairwise distances of three
vectors of norm at most `Z`, `sqrt(k_49) (2 + sqrt 3) <= 16/3`,
`max(I_9, (18/8) sqrt 3)^2 <= 15.43`, and the gains of 1.170 and 2.052 bits
of squared norm.

## Rice parameter check

`rice_parameter_check.py` checks two things for Parts 5 and 6.

```text
python3 specs/evidence/tier1-proof-size-optimizations/rice_parameter_check.py
```

- The rule `rice(x)`: for a centered Gaussian of standard deviation `sigma`,
  the Rice parameter with the smallest expected length is the smallest `k`
  with `sigma <= 1.2863 * 2^k`. The script compares the rule with a direct
  search at 80 values of `sigma`, and the integer form of the rule with the
  real form. The constant is the crossover from `k = 6` on; for smaller `k`
  the crossover of the model is lower (`1.2822 * 2^k` at `k = 2`), and at
  the variance 108,434 the rule gives 9 where 8 is shorter by `0.00000393`
  bits per coordinate. The spec defines `rice(x)` by the rule, not by the
  minimum of the model.
- The canonical parameter of Part 6: on 52 sampled responses, the window
  contains the scheduled parameter, exactly one header byte is accepted for
  each response, and the one-pass bit count equals the encoder's length. On
  the census it checks that the window contains the model's minimizer on
  every Euclidean-route terminal, and that the integer rule
  `rice(ceil(3900 S / (4120 N)))` equals that minimizer on all 114 of them.
  The census minimizer rounds the variance to the nearest thousandth (a
  half goes to the even neighbour) and takes the smallest parameter on
  equal costs.
- The admission example of Invariant 1 of the spec: on the terminal of
  `fp32_dense_recursive` at 20 variables, the vector with every coordinate
  `+512` is longer than the budget at the scheduled parameter and fits it
  at the next one.

## Rice measurement

`replan/rice-measured.txt` holds the terminal `z` payload of eight real
proofs at each Rice parameter. The proofs come from `main` at `72d0519a4`
with one change, the print behind `AKITA_PROTO_RICE_DUMP` (the hunk of
`replan/prototype.patch` on `crates/akita-types/src/proof/tail_segments.rs`,
applied alone). The schedules are therefore those of `main`:

```text
cargo build --release -p akita-pcs --example profile --no-default-features \
  --features parallel,profile-ci,transcript-keccak
AKITA_PROTO_RICE_DUMP=1 AKITA_MODE=dense_fp64 AKITA_NUM_VARS=29 \
  target/release/examples/profile 2>&1 | grep '^RICE'
```

The cases are `dense_fp32` at 20 and 30 variables, `onehot_fp32` at 31,
`dense_fp64` at 20 and 29, `onehot_fp64` at 32, and `dense_fp128` at 24 and
28. Each is one proof with the fixed seed of the profile example.
`rice_parameter_check.py` reads the file, asserts that the canonical
parameter of each proof equals the rule `rice(x)` at the measured mean
square, and prints the change in bytes. That change re-encodes the decoded
payload of a proof of `main` (the spec's label "re-encoded"). It is not the
size of a proof generated under the new protocol domain.
