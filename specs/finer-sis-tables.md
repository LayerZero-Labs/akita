# Spec: Finer SIS tables

| Field         | Value                          |
|---------------|--------------------------------|
| Author(s)     | Quang Dao                      |
| Created       | 2026-12-30                     |
| Status        | proposed                       |
| PR            | [#612](https://github.com/LayerZero-Labs/akita/pull/612) |
| Supersedes    |                                |
| Superseded-by |                                |
| Book-chapter  | how/security.md                |

## Summary

The planner sizes every A matrix by looking up its collision bound in a SIS
table. The Euclidean table has one key per power of two of the squared
collision norm. A bound just above a power of two is therefore priced as if
it were twice as large. On the 378 Euclidean-route matrices of the catalog
the key is 0.32 bits above the bound on average and up to one bit.

This spec puts eight keys in each octave of the Euclidean table, and a
quarter-octave ladder under the infinity-norm table. It adds no security
argument: the existing estimator produces the new rows, and every existing
row stays. A planner prototype that re-planned all 126 catalog rows with the
eighth-octave ladder and nothing else shortened 22 of 88 fp128 rows and 11 of
18 fp64 rows, by up to 2.2% and 3.4%, and lengthened none.

This is the first of six proof-size specs that land as separate PRs
([How the six specs fit together](#how-the-six-specs-fit-together)). Each of
them regenerates the schedule catalog. This spec therefore also holds the
rule they share: a regenerated catalog row may not get longer.

## Intent

### Goal

Make both SIS lookups round a bound up to the next key of a finer ladder,
make them read rows that are monotone in the bound, and make the catalog
generator refuse a regeneration that lengthens a row.

### Invariants

- **The tables only gain keys.** Every key of today's tables is a key of the
  new tables, and its generated row is bit for bit the same. A test compares
  every old row with the new file.
- **A lookup never returns a higher rank than today.** An effective row is
  never narrower than its generated row. On the 924 A matrices of the
  catalog of `72d0519a4` the effective rows alone change no rank.
- **Effective rows are monotone in the key, not in the rank.** Code that
  checks a stored rank must call explicit-rank admission, which reads the
  row of that rank. It must not test "the minimum rank is at most the stored
  rank".
- **One bound for the verifier and for sizing.** The schedule audit
  recomputes each matrix's bound with the function the planner used and
  applies [matrix admission](#matrix-admission).
- **No row gets longer.** For every `(family, logical_key)` of the base
  catalog, the regenerated `proof_bytes` is at most the base value.
  Maintainers have no override.
- **Unchanged.** The estimator, its cost model, the security target and the
  rounding direction of every lookup. A schedule whose matrices keep their
  keys and ranks computes the same witnesses, responses and checks as on
  `main`. Its challenges and proof digests differ, because the table digests
  enter the instance that the transcript absorbs.

### Non-Goals

- Removing the infinity-norm table. The outer and opening matrices and the
  wide early folds of fp32 still need it.

## Evaluation

### Acceptance Criteria

- [ ] Every row of today's tables appears unchanged in the new tables.
- [ ] A test pins the key lists: 287 Euclidean keys on fp32 and 336 on fp64
      and fp128, and the count and hash of the role-A keys of each of the 17
      infinity-norm cells
      ([`table-structure-output.txt`](evidence/tier1-proof-size-optimizations/table-structure-output.txt)).
- [ ] A test checks every cell of both tables: the effective width equals
      the largest generated width at that rank over all keys at or above
      the cell's key. On the Euclidean table it equals the generated width.
- [ ] Explicit-rank admission is one function. The constructors that take a
      rank, the rebuild of a stored schedule and the schedule audit call it,
      and the worked example of [Effective rows](#effective-rows) passes.
- [ ] The audit rejects a fresh matrix whose stored key is not the smallest
      key at or above its bound, and accepts a frozen matrix whose bound is
      below its stored key.
- [ ] On every matrix of the catalog of `72d0519a4` whose key does not
      change, the new lookups return the rank of the old ones.
- [ ] The regenerated catalog contains every row of the base catalog, and no
      row is longer. A CI job checks this against the merge base without
      running the planner. The PR lists each row that kept its previous
      schedule.
- [ ] The PR reports the change of `proof_bytes` per row next to the
      prototype's figure, and the source and compiled size of the tables.

### Testing Strategy

The existing SIS table tests, schedule audit tests and workspace test pass
keep passing. Tests that pin the power-of-two keys, the number of covered
cells, the table digests and the golden proof digests change in the PR. New
tests cover both key functions on each side of every multiplier, the
effective rows, explicit-rank admission, and the generator's choice table
on a small fixture catalog.

### Performance

The prototype patches the planner's pricing and re-plans all 126 catalog
rows. It does not produce proofs. With eight keys per octave and no other
change, 11 of 18 fp64 rows and 22 of 88 fp128 rows get a smaller
`proof_bytes` than on `main`, by up to 3.43% (2,537 B) and 2.23% (1,910 B).
The fp32 rows do not change, and no row grows. Of the changed rows, 5 and 10
get a different number of fold levels
([`replan/results.txt`](evidence/tier1-proof-size-optimizations/replan/results.txt),
variant `ladder8`).

On the schedules of `main` as they are, the ladder changes no rank. The
gain comes from the planner choosing other schedules. With the sibling
specs, which lower bounds by one to two bits, the eighth-octave key gives
the rank of the exact bound on every Euclidean-route matrix but one
([`exact-pricing-output.txt`](evidence/tier1-proof-size-optimizations/exact-pricing-output.txt)).

The quarter-octave infinity ladder is not in the prototype.

## Design

### Architecture

#### Euclidean ladder

```text
key(p, i) = ceil( 2^p * mult_i / 2^40 )     i in {0, ..., 7}
mult_i    = ceil( 2^(40 + i/8) )
```

for `32 <= p < 68`. Outside that interval the keys are the powers of two of
`main`. The lookup `sis_l2_table_key_for_collision_sq`
(`crates/akita-params/src/sis/l2_table.rs`) returns the smallest key that is
at least the bound, and no key for a bound of zero or above the largest. The
fp32 table of `main` ends at `2^63`, and its ladder ends with the eight keys
of exponent 63. The table has 287 keys on fp32 (63 today) and 336 on fp64
and fp128 (84 today).

A key exceeds its bound by at most one eighth of a bit of squared norm. The
dense interval contains every Euclidean-route bound of the catalog (`2^39.5`
to `2^49.3` today). The estimator produces the new rows with the command
that produced today's (`euclidean_width_table` in
`crates/akita-sis-estimator/examples/`), given the ladder keys as bounds.

#### Infinity-norm ladder

A role-A key of the infinity-norm table is a collision bound `4 omega D`.
`omega` is the L1 norm of the challenge family, and `D` is a *response
difference*: the largest difference between two accepted values of one
response coordinate. On `main`, `D = 2^k - 1` for the 20 exponents of
`INNER_RESPONSE_DIFFERENCE_EXPONENTS`, the values a power-of-`b` gadget
reaches. Those keys lose nothing today: none of the 546 infinity-route
matrices of the catalog has a lower rank at its exact bound. They do lose
once the [stride gadget](stride-gadget.md) puts a response difference
between two powers of the base.

This spec replaces the exponent list in `derive_inner_coeff_linf_bounds`
(`crates/akita-params/src/sis/coverage.rs`) by

```text
D(p, i) = ceil( 2^p * mult_i / 2^40 ) - 1     p in {3, ..., 32},  i in {0, 2, 4, 6}
```

and `D_max = 2^33 - 1 = MAX_INNER_RESPONSE_DIFFERENCE`, 121 differences in
all. Because `D(p, 0) = 2^p - 1`, the list contains today's. The generator is
otherwise the function of `main`: it multiplies each `D` by `4 omega` for
every production challenge dimension the cell supports, adds `4 * 53 * D` at
ring dimension 64 for the filtered family, keeps the entries of
`Q128_MULTI_CHUNK_INNER_REFINEMENTS`, and drops bounds above the profile's
maximum. The result is 5,839 role-A keys over 17 cells, in place of 983. The
outer and opening roles keep their seven gadget anchors.

`ceil_supported_linf_bound` rounds a bound up to the next registered one, as
today. A response difference of 6 or more rounds up by at most a quarter of
a bit. The rows come from the `infinity_width_table` command of `AGENTS.md`.

#### Effective rows

A generated row lists, for one key, the largest secure width at each rank
from 1 to `SIS_MAX_MODULE_RANK` (20). The generated rows of the
infinity-norm table of `main` are not monotone: in 1,780 cells the width
rises when the key rises. The Euclidean table has no such cell.

A width that is secure at a bound is secure at every smaller bound, because
a collision within the smaller bound is a collision within the larger one.
The lookups therefore read

```text
effective(key, rank) = max over registered keys k' >= key of generated(k', rank)
```

within one profile and ring dimension. The files keep the generated rows.
One function computes the effective rows when the table loads. They raise
4,643 of the 21,100 cells of today's infinity-norm table and none of the
Euclidean table.

An effective row does not rise with the key. It can still rise and fall with
the rank: on 40 entries of today's table the effective width at one rank is
larger than at the next. Two lookups therefore exist, and they are different
functions.

- **Minimum-rank search.** Take the smallest key at or above the bound, and
  return the smallest rank whose effective width is at least the width asked
  for. This is the search of `main` on the effective row.
- **Explicit-rank admission.** For a rank `n` that the caller gives:
  `1 <= n <= SIS_MAX_MODULE_RANK` and
  `effective(key, n) >= pricing width`. The pricing width is the matrix's
  input width, except where a sibling spec widens it.

Worked example, fp32 at ring dimension 128 and key 260,046,724. The
effective widths at ranks 7 to 13 are 8, 0, 10, 12, 14, 0 and 18. For width
8 the search returns rank 7. A schedule that stores rank 8 is rejected, and
one that stores rank 9 is admitted. On `main` the constructor that takes a
rank compares it with the minimum rank only
(`crates/akita-params/src/sis/ajtai_key.rs`), which would admit rank 8.

#### Matrix admission

The schedule audit, every rebuild of a stored schedule and
`GroupOpenPhaseParams::admit` apply one rule to an A matrix. Each sibling
spec defines the bound of its route and refers here.

A matrix is *fresh* when the schedule that contains it also sizes it. It is
*frozen* when a commitment made earlier fixed its parameters: the root
precommitted groups and the setup prefixes of the recursive levels
(`RootPrecommitted` and `RecursiveSetupPrefix` in
`crates/akita-schedules/src/traversal.rs`). The terminal is always fresh.

| Matrix | Key | Rank |
|---|---|---|
| Fresh | the stored key equals the smallest key at or above the recomputed bound | explicit-rank admission |
| Frozen | the recomputed bound of the consuming fold is at most the stored key; the stored key stays | explicit-rank admission at the stored key |

This PR keeps the bounds of `main` on both existing routes, including the
digit-based bound of an infinity-route terminal.

#### No row gets longer

The planner does not give this by itself. Its objective ranks the setup
capacities and the exact score before `proof_bytes` (`CompleteObjectiveBound`,
`crates/akita-planner/src/schedule_params/objective.rs`), and after a
pricing change it can return a schedule with more bytes. In the prototype's
re-plans up to four rows grow.

For each row, matched by `(family, logical_key)`, the generator therefore
has a limit and two candidates.

- **Limit.** `proof_bytes` of the row in the base catalog. The PR that
  introduces the header byte of the
  [per-proof Rice parameter](per-proof-rice-parameter.md) adds one byte,
  once, for a row whose terminal `z` payload the base catalog counts at its
  budget.
- **M, the migrated schedule.** The generator reads the row's schedule from
  the base artifacts (`--previous-schedules <dir>`) and rebuilds it under
  the new code. It keeps the fold levels, ring dimensions, block split,
  bases, digit counts, opening methods, challenge families and routes. It
  recomputes everything that follows from the tables: keys, ranks, lengths,
  setup sizes, caps, descriptors, the grinding plan and the byte estimate.
  It searches nothing and repairs nothing. If a kept value is no longer
  feasible, or the audit rejects the result, M is invalid.
- **P, the planner's schedule** under the new code.

| M | P | Written |
|---|---|---|
| valid, within the limit | within the limit | the one the objective prefers; M on a tie |
| valid, within the limit | above the limit | M |
| invalid or above the limit | within the limit | P |
| invalid or above the limit | above the limit | nothing: the regeneration fails |

The objective is compared on its numeric components only. A row of the base
catalog for which the planner finds no schedule fails the regeneration. A
row that is new in the PR has no limit, and the generator writes P.

Frozen matrices have two sources, and the migration handles each.

- **Root precommitted group.** Another catalog row planned the commitment.
  The generator chooses M or P for that producer row first, and both
  candidates of the consuming row take the frozen matrix from its result.
- **Recursive setup prefix.** The planner builds it while it plans the
  consuming schedule
  (`crates/akita-planner/src/schedule_params/candidate/setup_prefix.rs`),
  and no catalog row holds it. The migration rebuilds the prefix inside M,
  in level order, from the stored split and digit counts, derives its matrix
  under the new tables, and then admits it as frozen for the consuming fold.

The migration reads artifacts of the current schema and of the base commit's
schema, and rejects anything older. It accepts an artifact only under the
current policy identity or under the exact identity the base commit
computes for the same policy. `SelectionPolicyId`
(`crates/akita-schedules/src/runtime.rs`) gains tags 16 and 17 for the two
existing objectives with this rule, and tags 14 and 15 retire.

CI runs two checks. The drift job regenerates from the PR's own artifacts
and must reproduce them byte for byte. A second job compares the merge
base's catalog with the head's, row by row, and runs no planner.

The migration is new code. `find_adapted_schedule`
(`crates/akita-planner/src/planner.rs`) searches, and the migration must not.

#### Table storage

The ladders have about four and six times the keys of today's tables, whose
source files are 407,427 B (Euclidean) and 317,123 B (infinity norm). The
width at ring dimension `2d` and rank `r` is half the width at `d` and
`2r`, rounded down, on all 6,240 such pairs of the infinity-norm table and
on the 2,397 of 9,240 Euclidean pairs where neither width is at the
estimator's search cap. The files can therefore hold one row per `rank * d`
plus the exceptions, if the expansion reproduces every generated row and the
table digest covers the expanded rows. Maintainers choose in the PR, which
reports the size both ways.

### Alternatives Considered

- **Four keys per octave.** Alone it shortens 1 fp128 row where eight keys
  shorten 22. With the sibling specs it leaves 6 fp32 folds and 2 fp64 folds
  one rank above the rank of their exact bound.
- **Sixteen keys per octave.** Alone it shortens 23 fp128 rows, the best by
  3.20%, and doubles the Euclidean table again. The density is one constant
  of the key function, and a later PR can change it.

## Documentation

`book/src/how/security.md` gains the ladders, the effective rows and the two
lookups. The page that documents `scripts/generate-schedule-artifacts.sh`
gains the byte limit and `--previous-schedules`.
[`specs/selective-l2-fold-security-sizing.md`](selective-l2-fold-security-sizing.md)
gets a note that a Euclidean key is no longer a power of two.

## Execution

One PR to `main`: regenerate both tables, register the new coverage, add the
effective rows, explicit-rank admission, the migration, the limit and the CI
check, and regenerate the artifacts. The table digests, the policy digest
and the golden proof digests change. `PROTOCOL_VERSION` does not.

### How the six specs fit together

| Order | Spec | Needs a security review |
|---|---|---|
| 1 | Finer SIS tables (this spec) | no |
| 2 | [Per-proof Rice parameter](per-proof-rice-parameter.md) | no |
| 3 | [Stride gadget](stride-gadget.md) | no |
| 4 | [Truncated terminal inner images](truncated-terminal-inner-images.md) | yes |
| 5 | [Extraction constant](extraction-constant.md) | yes |
| 6 | [Euclidean pricing of infinity-norm folds](euclidean-pricing-of-linf-folds.md) | only beyond today's Euclidean-route geometry |

Every later spec reads the tables of this one. The two specs that need a
review land only after maintainers accept their review lists.

The prototype re-planned all 126 rows with four of the six together: the
finer tables, the stride gadget, truncated inner images and the constant
`256/9`. Change of `proof_bytes` against `main`:

| Profile | Rows | Median | Mean | Range |
|---|---|---|---|---|
| fp32 | 20 | -8.68% | -10.95% | 0 to -67.49% |
| fp64 | 18 | -6.50% | -6.68% | -5.40% to -7.96% |
| fp128 | 88 | -2.01% | -2.89% | +2.10% to -59.92% |

Three rows that end today in an infinity-route terminal of 22 to 58 blocks
lose 54,418 to 134,500 B each and carry the fp32 and fp128 means. One fp128
row grows by 1,794 B; under the byte limit the generator keeps its previous
schedule or the regeneration fails. The per-proof Rice parameter and the
Euclidean pricing of infinity-norm folds are not in the prototype. On the
schedules of `main`, the Rice parameter lowers the estimate of every
Euclidean-route row by a further 57 to 1,022 B.

The gains overlap. The finer tables, the extraction constant and truncation
all work on the gap between a terminal's collision bound and the largest
bound at which the next lower rank is secure. The fp128 rows gain least
because their terminal sits 4.8 to 5.0 bits above that bound, and the finer
tables and the constant together recover at most about 3 bits. On fp32
adjacent ranks are 3 to 3.25 bits apart, and the same changes lower a rank
there.

### Open points

- The effective-row counts and the 40 rank inversions are counts on today's
  tables. The PR reports them on the regenerated tables.
- The quarter-octave infinity ladder has not been re-planned. The stride
  gadget PR reports, for every infinity-route matrix, the rank at the exact
  bound next to the rank at its key. If more than 5% are lower at the exact
  bound, that PR moves the ladder to eight multipliers.
- The migration is not prototyped. Whether the previous schedule of each of
  the four rows that grow in the prototype passes the audit under the new
  code is not known.
- Why the planner returned a longer schedule on three of those four rows is
  unresolved. They have the same setup capacity as on `main`.
- The source and compiled size of the regenerated tables is not measured.

## References

- [`specs/evidence/tier1-proof-size-optimizations/`](evidence/tier1-proof-size-optimizations/README.md):
  the census, `table_structure_check.py`, the prototype patch and the twelve
  re-planned catalogs.
- [`specs/selective-l2-fold-security-sizing.md`](selective-l2-fold-security-sizing.md):
  the Euclidean route and its table.
