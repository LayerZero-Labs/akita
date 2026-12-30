# Tier-1 proof-size reductions evidence

Evidence for
[`specs/tier1-proof-size-optimizations.md`](../../tier1-proof-size-optimizations.md).
Every script needs only the Python standard library and runs from the
repository root. The census reads checked-in files only. None of the scripts
runs the prover, the verifier, or the planner.

The spec labels each number as a *census* result, a *model* result, or *to be
measured*. This folder produces the first two kinds.

## Sizing census

`sizing_census.py` reads every schedule artifact under `artifacts/schedules/`,
the catalog `artifacts/schedule-catalog.tsv`, and the two generated SIS tables
under `crates/akita-params/src/sis/`. It writes one row per A matrix of every
catalog row: one per opening group of every nonterminal fold, and one per
terminal.

```text
python3 specs/evidence/tier1-proof-size-optimizations/sizing_census.py \
  > specs/evidence/tier1-proof-size-optimizations/sizing-census-72d0519a4.tsv
```

The table goes to standard output and a summary to standard error.
`sizing-census-72d0519a4.tsv` is the output on `main` at `72d0519a4`: 924
matrices on 126 catalog rows. The docstring of the script defines every
column.

The script asserts two facts about `main` while it runs:

- the rank of every A matrix in the artifacts equals the smallest rank that
  the SIS table lists for the matrix's width at its table key;
- the table key of every Euclidean-route matrix is the next power of two of
  `64 * Gamma^2 * S`, with `S` the response cap of the artifact and `Gamma`
  the operator-norm threshold of its challenge family.

Summary on `main` at `72d0519a4`:

| | fp32 | fp64 | fp128 |
|---|---:|---:|---:|
| Nonterminal infinity-norm matrices | 72 | 71 | 391 |
| of which the table key equals the exact bound | 72 | 71 | 278 |
| of which a table row exists for one digit fewer | 72 | 71 | 281 |
| of which the rank is lower at one digit fewer | 38 | 38 | 143 |
| of which a Euclidean table row exists | 39 | 49 | 378 |
| of which the rank is lower under Euclidean pricing | 0 | 0 | 0 |
| Nonterminal Euclidean-route matrices | 24 | 44 | 196 |
| of which the rank is lower at half the key | 5 | 0 | 0 |
| of which the rank is lower at 4/9 of the bound | 5 | 0 | 0 |
| Terminals | 20 | 18 | 88 |
| of which Euclidean route | 15 | 18 | 81 |
| of which the rank is lower at half the key | 11 | 0 | 0 |
| of which the rank is lower at 4/9 of the bound | 11 | 0 | 0 |

The rows "at 4/9 of the bound" keep their counts when the table key is the
largest power of two below 4/9 of the bound instead of the next one above it
(column `rank_floor_4_9`). No finer table changes them.

On fp128, 113 infinity-norm matrices have a table key above their exact bound,
by at most a factor 13.4. For 4 of them the largest table key below the exact
bound gives a lower rank (column `rank_floor_key`), so a finer infinity-norm
table can lower the rank on at most those 4.

Terminal models, Euclidean-route terminals only:

| | fp32 | fp64 | fp128 |
|---|---:|---:|---:|
| Dropped bits `d_t`, constant 64 | 7 or 9 | 7 | 8 |
| Bytes saved by truncation, constant 64 | 3,968 to 4,144 | 1,472 to 1,920 | 992 to 1,248 |
| Share of the catalog's `proof_bytes` | 5.4% to 6.5% | 1.9% to 2.9% | 1.1% to 1.5% |
| Dropped bits `d_t`, constant 256/9 | 8 or 9 | 8 | 9 |
| Bytes saved by truncation, constant 256/9 | 3,968 to 4,816 | 1,728 to 2,240 | 1,152 to 1,440 |
| Terminals whose Rice parameter is not the model optimum | 0 of 15 | 18 of 18 | 0 of 81 |
| Bytes saved at the model optimum | 0 | 289 to 387 | 0 |
| Bytes of the Rice code above the entropy, scheduled parameter | 168 to 240 | 530 to 604 | 272 to 342 |

The truncation rows are a model, not a measurement. The model keeps the rank
of the artifact and takes the largest `d_t` with
`c * Gamma^2 * (S + R) <= max_key`, where `c` is 64 or 256/9, `R` is the
residual cap of the spec, and `max_key` is the largest table key at which the
artifact's rank supports the matrix widened by `rank` columns. It prices the
carry at 5 bits per coefficient without the wrap polynomial and 9 bits with
it; `truncation_model.py` measures 3.99 to 4.82 and 8.32 to 8.33 bits.

The Rice rows are a model too. The model draws each response coordinate from
a centered Gaussian whose variance is the response cap of the artifact,
divided by the planner's two margins (`40/39` and `1.03`) and by the number
of coordinates.

## Truncation model

`truncation_model.py` is an arithmetic model of Part 1 of the spec. It does
not model the matrix A or a witness. It draws the inner images at random, or
sets them to zero, and defines the left side of the terminal A check as
`sum_b c_b t_b mod q`, which is what an honest response satisfies.

```text
python3 specs/evidence/tier1-proof-size-optimizations/truncation_model.py
```

It takes about one minute. It asserts, on the terminal shapes of the catalog:

- every residual lies in `[-Delta/2, Delta/2)`;
- the verifier's recovery of the last block from the carry reproduces the
  block that the prover truncated, with and without the wrap polynomial;
- a fold challenge with an odd number of odd coefficients has an inverse
  modulo `2^w`, and one with an even number has none;
- the carry of the scheduled variant stays within 255 in magnitude (the
  largest observed is 27), and with the wrap polynomial no second pair of
  carry and wrap within that bound passes;
- with zero inner images the squared norm of the residual matches the model
  with the dither and is 2.2 times the model without it;
- the squared norm of the residual exceeds the cap of the spec on at most 1%
  of samples. It exceeds the cap on 1 of 1,500 samples for the fp128 shape and
  on none of 800 (fp64) and 300 (fp32).

It prints the squared norm of the residual over its model mean (0.85 to 1.19
over 12 runs per shape) and the bits per coefficient of the carry.

## Stride gadget check

`stride_gadget_check.py` checks Part 3 of the spec exhaustively for bases 4,
8 and 16, two and three digits, and every stride from 1 to `b^(digits - 1)`:
364 triples.

```text
python3 specs/evidence/tier1-proof-size-optimizations/stride_gadget_check.py
```

For each triple it asserts that the digit vectors reach exactly the integers
of the interval stated in the spec, that the diameter of that interval equals
the formula of the spec, that the decomposition of the spec returns digits in
range that reconstruct every value of the interval, and that the stride rule
of the spec gives the smallest stride that covers a given cap.

## Extraction constants check

`extraction_constants_check.py` checks the arithmetic behind Part 4 of the
spec. It does not check the extraction argument.

```text
python3 specs/evidence/tier1-proof-size-optimizations/extraction_constants_check.py
```

It asserts the centering identity on random real vectors, the value
`2 sqrt(k_4 k_4) = 16/3`, the inequality `I_t <= 4t / (t - 1)` for `t` from 4
to 1000, the bound `9 Z^2` on the sum of squared pairwise distances of three
vectors of norm at most `Z`, and `sqrt(k_49) (2 + sqrt 3) <= 16/3`.

## Rice parameter check

`rice_parameter_check.py` checks the rule of Part 2 of the spec: for a
centered Gaussian of standard deviation `sigma`, the Rice parameter with the
smallest expected length is the smallest `k` with `sigma <= 1.2863 * 2^k`.

```text
python3 specs/evidence/tier1-proof-size-optimizations/rice_parameter_check.py
```

It locates the standard deviation at which `k` and `k + 1` cost the same for
`k` from 2 to 10, and compares the rule against a direct search at 80 values
of `sigma`.
