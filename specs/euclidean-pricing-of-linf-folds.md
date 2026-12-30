# Spec: Euclidean pricing of infinity-norm folds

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

On an infinity-route fold the verifier bounds every coordinate of the
response by `Z_inf`. A response of `N` coordinates then has squared
Euclidean norm at most `N * Z_inf^2`, with no further check. This spec adds
a third security route, `L2FromLinf`, that sizes the A matrix on the
Euclidean SIS table against that implied bound. The verifier checks exactly
what it checks on the infinity route. The fold draws its challenges from the
operator-norm-filtered family, because the Euclidean bound needs the
threshold `Gamma`.

The planner selects the route only where it gives a strictly lower rank than
the other routes. On the catalog as it is, with digits fixed, it gives none
at the constants `64` and `256/9` (static calculation on the 258 candidate
matrices). With the [stride gadget](stride-gadget.md), which shrinks
`Z_inf`, a lower rank exists at some sampled stride on 32 fp128 matrices at
`256/9`. At `1543/100` it exists on 13 fp128, 6 fp32 and 2 fp64 matrices
whose fold admits that constant. No re-plan has tried the route, and its
effect on proof bytes is not measured.

## Intent

### Goal

Add the `L2FromLinf` route to `InnerCommitSecurityRoute`, make the route
alone select the challenge family of a fold, and let the planner select the
route per matrix at the geometries the planner policy admits.

### Invariants

- **The verifier's norm checks do not change.** On a nonterminal fold it
  checks the digit range, and on a direct terminal the scheduled coordinate
  cap, as on the infinity route. It checks no Euclidean norm.
- **The priced bound follows from what the verifier checks.** The audit
  recomputes `Z_inf` and `N` from the schedule, and on a fresh matrix the
  stored cap must equal the recomputed `Z_inf`.
- **The route selects the family.** A fold on `L2` or `L2FromLinf` draws
  from the filtered family of its draw dimension, and a fold on the
  infinity route draws from the production family. The audit rejects every
  other pairing.
- **Strict gain.** The planner selects `L2FromLinf` only where its rank is
  strictly lower than the rank of both other routes.
- **Policy gate.** A schedule uses the route only at a geometry the policy
  tag admits. The tag for every geometry is set only after maintainers
  accept items 3 and 10 of the
  [review list](extraction-constant.md#review-list).
- **Off means byte-identical.** With the policy tag 0 the planner emits the
  schedules of the PR before.

### Non-Goals

- A Euclidean norm proof on these folds. The existing `L2` route has one
  and keeps its conditions.
- The route with an unfiltered family. There `Gamma` is the L1 norm (31 to
  53), which lowers no rank on the catalog.
- Ring dimensions above 512. The Euclidean table has no cell for them.

## Evaluation

### Acceptance Criteria

- [ ] With policy tag 1, a proof on a schedule with an `L2FromLinf` fold at
      the geometry of today's Euclidean route verifies.
- [ ] With policy tag 2, proofs verify on a coefficient-packing fold on the
      route, on a fold at level 0, on one at level 1, and on a fold with
      several chunks.
- [ ] The audit rejects the route on a fold whose family is not the
      filtered family of its draw dimension, at a geometry the policy tag
      does not admit, and with a stored cap that differs from the
      recomputed `Z_inf`. Under tag 1 it rejects the route on every packing
      fold.
- [ ] `GroupOpenPhaseParams::admit` accepts a frozen `L2FromLinf` commitment
      for a consuming fold with the filtered family, and rejects it with the
      production family or with a stride below the ordinary gadget.
- [ ] A known-answer test pins the descriptor bytes of the route and the
      version 5 bytes of the commit-phase parameters. A proof made under the
      preceding `PROTOCOL_VERSION` is rejected.
- [ ] Each PR reports the re-plan with the route on, at each allowed
      constant, under the
      [byte limit](finer-sis-tables.md#no-row-gets-longer).
- [ ] Each PR reports the verifier time and the recursion-verifier cycles of
      the filtered draw on a fold that uses the route. The part is accepted
      when the totals stay within 2% of the merge base, or when maintainers
      accept the measured cost against the measured bytes.

### Testing Strategy

Unit tests cover the bound (each term, rounding up, overflow rejected), the
constructor, the canonical derivation, the descriptor round trip and the
family resolver at each draw dimension and route. Audit tests mutate a valid
schedule: wrong family, wrong cap, geometry outside the policy tag, route
byte 2 in a commitment. End-to-end tests are the round trips of the
acceptance criteria. The tests of the existing `L2` route and of the
infinity route keep passing, apart from the fixtures that the version
changes update.

### Performance

All figures are static calculations on the catalog of `72d0519a4`
([`exact-pricing-output.txt`](evidence/tier1-proof-size-optimizations/exact-pricing-output.txt),
section 4). They hold the schedule fixed and price each candidate matrix on
the eighth-octave table. The candidates are the 258 infinity-route matrices
whose draw dimension and ring dimension are both 64 or 128: 190 on fp128,
35 on fp32 and 33 on fp64, including 12 direct terminals.

Matrices with a lower rank on `L2FromLinf`, digits fixed:

| Constant | Matrices |
|---|---|
| `64` | 0 |
| `256/9` | 0 |
| `1543/100` | 25 fp128, 5 fp32, 8 fp64, all on folds with more than eight fold challenges, where that constant is not admitted |

With a stride the bound falls with the square of `Z_inf`. A stride exists on
183, 30 and 33 of the candidates. Matrices where `L2FromLinf` gives a lower
rank than the infinity route at the same stride, at some stride the script
samples:

| Constant | fp128 (of 183) | fp32 (of 30) | fp64 (of 33) |
|---|---|---|---|
| `64` | 0 | 0 | 0 |
| `256/9` | 32, of which 9 on a fold with `F <= 8` | 0 | 0 |
| `1543/100` | 133, of which 13 | 18, of which 6 | 23, of which 2 |

These are opportunities, not selections. The script does not check that the
fold's honest cap allows the sampled stride, does not exclude frozen
matrices, and does not re-plan.

Beyond the 258, 205 infinity-route matrices have ring dimension 256 or 512
and draw at dimension 64 or 128. They are packing folds, which need policy
tag 2. Their bounds lie between `2^34.7` and `2^79.1`, and five of them have
a bound above the dense interval of the table at some constant, where the
keys are powers of two. The evidence has no rank count for them.

Cost: the filtered draw evaluates the operator-norm predicate once per
candidate challenge and rejects about one draw in three at dimension 64 and
one in five at dimension 128 in a sampling model. Early folds have many blocks, and
the prover and the verifier both make the draw. The cost is not measured.

## Design

### Architecture

#### The bound

```text
N         = m * d_A                        m columns of the A matrix
Z_inf     = h * (b/2) * (S_low + g)        nonterminal fold
Z_inf     = the scheduled coordinate cap   direct terminal
S_implied = N * Z_inf^2
collision_l2_sq = ceil( num * Gamma^2 * S_implied / den )
```

`h` is the number of chunks, `b` the fold basis, and `S_low + g` the sum of
the gadget weights: `(b^digits - 1) / (b - 1)` with the ordinary gadget, and
less with a [stride](stride-gadget.md). Because the response is the sum over
the chunks, `h` enters `Z_inf` once and does not enter `N`. On a direct
terminal the verifier checks every coordinate against the scheduled cap
while it decodes the payload (`decode_terminal_z_golomb_payload`,
`crates/akita-types/src/proof/tail_segments.rs`).

`Gamma` is the threshold of the filtered family in the ring where the fold
draws: 18 at draw dimension 64 and 13 at 128. `num / den` is the
[extraction constant](extraction-constant.md) of the matrix. All products
are checked `u128` products, and an overflow rejects the candidate.

Worked example: one chunk, basis 16, three digits, ordinary gadget, 256
columns at ring dimension 64, drawn at dimension 64. `Z_inf = 8 * 273 =
2,184`, `N = 16,384`, `S_implied ≈ 2^36.2`, and at `C = 64` the bound is
`64 * 324 * S_implied ≈ 2^50.5`.

#### The route

`InnerCommitSecurityRoute` (`crates/akita-params/src/sis/physical_l2.rs`)
gains a variant:

```text
L2FromLinf {
    table_key:      SisL2TableKey,       // Euclidean key of collision_l2_sq
    coeff_linf_cap: u128,                // Z_inf
    extraction:     ExtractionConstant,
}
```

It has no response cap and no norm-proof shape. The instance descriptor
writes it under its own domain string, with the fields in this order.

A new constructor builds it,
`InnerCommitMatrixParams::try_new_l2_from_linf_with_min_rank`. A new
canonical function derives it from a candidate's geometry,
`l2_from_linf_inner_matrix` in `crates/akita-schedules/src/candidate.rs`,
next to `selective_l2_inner_matrix`. The planner and the audit both call it.
It does not inherit the conditions of `selective_l2_inner_matrix`. Its own
conditions are:

- the draw dimension has a filtered family: `selective_l2_challenge_config`
  and `selective_l2_operator_norm_rejection` both return a value, which
  today means dimension 64 or 128;
- the policy tag admits the geometry;
- the Euclidean table has a key for the bound and a secure rank at the
  width.

The audit recomputes `Z_inf` and `N` and applies
[matrix admission](finer-sis-tables.md#matrix-admission).

#### The challenge family

| Draw dimension | Infinity route | `L2` and `L2FromLinf` |
|---|---|---|
| 64 | shell `(31, 10)`, no filter | shell `(31, 11)`, operator norm at most 18 |
| 128 | shell `(31, 0)`, no filter | shell `(31, 0)`, operator norm at most 13 |

At dimension 128 both families have the same shell, and only the route says
whether a draw is filtered. The descriptor binds the route.

On `main` two dispatches choose the family, and both change to read the
route through one predicate. `TerminalFoldParams::fold_challenge_family`
(`crates/akita-params/src/schedule.rs`) takes the filtered family when
`response_l2_sq_cap()` returns a value, and an `L2FromLinf` terminal has no
response cap. `GroupOpenPhaseParams::fold_challenge_family`
(`crates/akita-params/src/layout/params/precommitted.rs`) matches on the
`L2` variant only.

**Coefficient-packing folds.** A packing fold draws `c(Y)` in a subring of
dimension `s`, and `c` acts on the matrix ring as `c(X^rho)` with
`rho = d_A / s`. After a permutation of coefficients, multiplication by
`c(X^rho)` is `rho` copies of multiplication by `c(Y)`, so its operator
norm on the matrix ring equals the operator norm of `c` at dimension `s`.
The bound above uses the threshold at `s` with `N = m * d_A`. The packing
consistency relation uses the challenge only as a subring element and does
not change.

On `main`, `FoldChallengeFamily::new`
(`crates/akita-challenges/src/fold_draw.rs`) rejects a rejection policy on a
packing domain. One new resolver in that file replaces the restriction:

```text
enum PackingChallengeRoute { Linf, L2 }

FoldChallengeFamily::for_packing_route(s, route)
  Linf: SparseChallengeConfig::production_for_ring_dim(s), no rejection
  L2:   selective_l2_challenge_config(s) with its operator-norm rejection
  a lookup that returns nothing is an error; there is no fallback
```

`akita-params` maps `L2` and `L2FromLinf` to `L2` in one place, and every
reader of a packing family calls the resolver. The draw, its stream length,
the checked-advice replay and the fold's grinding entry all follow from the
resolved family. The Galois collapse specs
([#611](https://github.com/LayerZero-Labs/akita/pull/611)) need the same
resolver. The PR that lands first adds it.

The filtered shell at dimension 64 has L1 norm 53 and squared L2 norm 75,
against 51 and 71. The planner therefore builds an `L2FromLinf` candidate
with the filtered family from the start: the honest cap, the digit count,
the stride and the grinding plan are computed with it, and then the route is
priced. It does not swap the family of a finished infinity-route candidate.

#### Frozen commitments

A commitment made before the opening and the schedule that opens it hold
different parts of an A matrix.

| Held by | Data |
|---|---|
| the commitment (`GroupCommitPhaseParams`) | the matrix, its route, the table digest and key, and on `L2FromLinf` the coordinate cap and the extraction constant |
| the opening plan of each consuming schedule (`GroupOpeningPlan`) | the opening method, bases, digit counts, stride, chunk count and challenge family |

`GroupOpenPhaseParams::admit` joins them. The consuming fold resolves its
own family from the stored route and its own draw dimension. On an
`L2FromLinf` commitment `admit` requires that filtered family and the
ordinary gadget, applies the frozen row of matrix admission with the
commitment's constant and the consuming fold's `Gamma`, and requires that
the policy tag admits the consuming fold's geometry. One commitment serves
every schedule whose opening plan passes.

On `main` a precommitted matrix must be on the infinity route, and
`GroupCommitPhaseParams::VERSION` is 4 with no encoding for another route.
Policy tag 1 keeps that. The PR that sets tag 2 moves the commit-phase
parameters to version 5, which writes a route byte before the inner matrix
key: 0 for the infinity route, 1 for `L2FromLinf`, every other value
rejected.

#### Policy and selection

The planner policy gains the field `l2_from_linf`, which enters the policy
digest.

| Tag | The route is admitted |
|---|---|
| 0 | nowhere |
| 1 | at the geometry of today's Euclidean route: fold level 3 or later, one claim, one chunk, fold basis at least 8, and an `EvaluationTrace` opening |
| 2 | at every geometry: also the root, levels 1 and 2, several claims or chunks, frozen commitments and packing folds |

Tag 1 applies the Euclidean bound of
[`specs/selective-l2-fold-security-sizing.md`](selective-l2-fold-security-sizing.md)
as it stands: that bound is stated for a response whose norm the verifier
certifies, and the coordinate checks certify `S_implied`. The PR states this
for maintainers to confirm. Tag 2 needs items 3 and 10 of the review list:
the bound at the other geometries, and on a packing fold under the
embedding. Tag 1 names the opening method because a packing fold can also
have `s = d_A`.

On a nonterminal matrix the route is one of up to three that the
[nonterminal selection order](stride-gadget.md#stride-selection) compares: lowest rank, and
on equal ranks the order infinity, `L2`, `L2FromLinf`. At a terminal the
route is a coordinate of the terminal search of
[truncated terminal inner images](truncated-terminal-inner-images.md). A
direct terminal is priced from its scheduled cap, which is at most 32,767. A
fold with several groups chooses per group, and its grinding entry is priced
against the smallest challenge set among them, as today.

### Alternatives Considered

- **Keep the production family and use `Gamma = omega`.** Every candidate
  can then be priced at some rank, and none gets a lower rank (static
  calculation on the 258 candidates).
- **A smaller constant on the infinity-norm route**, in place of a move to
  the Euclidean table. No calculation exists; see the alternatives of the
  [extraction constant](extraction-constant.md#alternatives-considered).

## Documentation

`book/src/how/security.md` gains the route, its bound and the rule that the
route selects the family. `book/src/how/transcript.md` gains the filtered
draw on packing folds.
[`specs/selective-l2-fold-security-sizing.md`](selective-l2-fold-security-sizing.md)
gets a pointer to this spec, and
[`specs/subring-coefficient-packing.md`](subring-coefficient-packing.md) a
note on the resolver.

## Execution

Two PRs to `main`, last in the
[landing order](finer-sis-tables.md#how-the-six-specs-fit-together).

1. **Tags 0 and 1.** The route, its constructor and canonical function, the
   descriptor bytes, the two family dispatches, the policy field, and the
   measured cost of the filtered draw. The audit rejects tag 2 and rejects
   the route on every fold whose opening is not `EvaluationTrace`.
2. **Tag 2**, after maintainers accept items 3 and 10. The packing resolver,
   the root and the frozen commitments, and version 5 of the commit-phase
   parameters.

Each PR advances `PROTOCOL_VERSION`, because the version alone binds the
rejection constants and the meaning of a packing draw. The descriptor
version and the policy digest change in the first.

### Open points

- The route may select nothing at the allowed settings. Without a stride it
  lowers no rank at `64` or `256/9`. Its gain depends on the planner
  combining the filtered family and the stride, which no re-plan has tried.
  The planner prototype does not implement the route.
- The cost of the filtered draw in verifier time and recursion cycles is not
  measured.
- Tag 2 depends on a security review that has not started (items 3 and 10).
- Eight fp64 matrices of ring dimension 128 would reach a lower rank at
  `256/9` with the threshold 13, but their folds draw at dimension 64, where
  it is 18. Seven of them are at fold level 2 with one chunk, where an
  `EvaluationTrace` opening would draw at 128. Whether the planner then
  picks that opening, and whether the schedule is shorter, is unknown.
- If a selected matrix under tag 2 is priced on a power-of-two key above
  the dense interval, that PR extends the interval and regenerates the
  Euclidean rows.

## References

- [`specs/selective-l2-fold-security-sizing.md`](selective-l2-fold-security-sizing.md):
  the Euclidean route, the filtered families and their thresholds.
- [`specs/fold-linf-rejection.md`](fold-linf-rejection.md): the honest cap
  and the digit count of a fold.
- [`specs/subring-coefficient-packing.md`](subring-coefficient-packing.md):
  packing folds and their challenge subring.
- [`specs/evidence/tier1-proof-size-optimizations/`](evidence/tier1-proof-size-optimizations/README.md):
  `exact_pricing.py` and the census.
