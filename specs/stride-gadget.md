# Spec: Stride gadget for the fold response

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

A nonterminal fold sends its response as `L` balanced digits in base `b`. On
the infinity route the A matrix is priced against the largest coordinate those
digits can represent, about `b^L / 2`. The honest response only needs a cap
`tau` from the response model, and `L` is just the smallest digit count that
covers `tau`, so the range between `tau` and `b^L / 2` costs rank and is never
used. This spec replaces the highest digit weight `b^(L-1)` by a smaller public
integer `g`, the *stride*, so that the digits reach just past `tau`. The digit
range and its range check do not change, the collision bound falls with the
reach, and the rank can fall with it. A direct terminal gets the same
treatment: its matrix is priced from the scheduled coordinate cap.

A planner prototype re-planned all 126 catalog rows with the stride and the
eighth-octave ladder of [finer SIS tables](finer-sis-tables.md). 80 rows
change. Three rows that end today in a wide infinity-route terminal lose 54,418
to 129,124 B each, because the planner can afford more fold levels. The median
change is small (-0.55% fp32, -0.71% fp64, -0.02% fp128), and four rows grow.
The change needs no security review. This is the third of six proof-size specs
([how they fit together](finer-sis-tables.md#how-the-six-specs-fit-together)).

## Intent

### Goal

Price an infinity-route fold matrix, and a coordinate-capped terminal matrix,
against the response range the honest prover needs, by making the top digit
weight a scheduled integer.

### Invariants

- The digit range `[-b/2, b/2 - 1]` and the range check are those of `main`.
- The verifier recomposes the response with public weights. With the range
  check this bounds every coordinate by the reach, and pricing reads only the
  reach.
- At `g = b^(L-1)` every byte equals `main`, apart from the new descriptor
  fields.
- A fold keeps the ordinary gadget unless the smaller stride lowers a rank, and
  a matrix that an earlier commitment froze keeps its rank and gadget.
- The acceptance rate of the fold-response search stays at or above the targets
  of `main`: 1/40 per attempt for a group with a modeled cap, 1/8 for a group
  without. `FOLD_RESPONSE_ATTEMPTS` does not change.

### Non-Goals

- A stride on the Euclidean route with a norm proof. That matrix is priced at
  `C Gamma^2 S`, which does not depend on the reach of the digits.
- A stride on any other digit or gadget, for `b < 4` or `L < 2`, or more than
  two strides per group.

## Evaluation

### Acceptance Criteria

- [ ] A proof round trip and a recursive verification pass on a schedule with a
  stride below `b^(L-1)`.
- [ ] At `g = b^(L-1)` the stride code path gives the weights, the
  decomposition and the digit moments of `main`, bit for bit, on every fold of
  the catalog. At a reduced stride the backend decomposition agrees with the
  reference of
  [`stride_gadget_check.py`](evidence/tier1-proof-size-optimizations/stride_gadget_check.py).
- [ ] The audit rejects a stride of zero, above `b^(L-1)`, or strictly between
  `g_min` and `b^(L-1)`; a reduced stride on a group that is not
  stride-eligible; and a stored terminal cap of 0 or 32,768.
- [ ] The planner tests of [Stride selection](#stride-selection) pass,
  including a group whose two alternatives are on different routes.
- [ ] The measured acceptance rate of the fold-response search meets the rule
  of [Acceptance-rate measurement](#acceptance-rate-measurement).
- [ ] The PR reports the prototype's rows again with every audit on and
  explains each difference. No catalog row exceeds its byte limit
  ([No row gets longer](finer-sis-tables.md#no-row-gets-longer)).

### Testing Strategy

Differential tests compare the stride path with `main` at the ordinary stride
and with a direct evaluation of the weights at a reduced one, in every consumer
listed under [Bytes and code](#bytes-and-code). Terminal tests cover the
targets 32,767, 32,768, 65,534 and 65,535.

### Performance

*Opportunity count* (static, exact estimator rows on today's catalog,
[`exact-pricing-output.txt`](evidence/tier1-proof-size-optimizations/exact-pricing-output.txt)).
The rank falls by one at some sampled stride on 174 of 391 nonterminal
infinity-route matrices on fp128, 38 of 72 on fp32 and 38 of 71 on fp64. The
count ignores whether the honest cap allows the stride. On the 12 direct
terminals, priced from the scheduled cap on today's keys, no rank falls.

*Re-planned with the prototype*, stride plus eighth-octave ladder, against
`main`
([`replan/results.txt`](evidence/tier1-proof-size-optimizations/replan/results.txt),
variant `ladder8-stride`):

| Profile | Rows that change | Median | Mean | Rows that grow |
|---|---|---|---|---|
| fp32 | 15 of 20 | -0.55% | -4.60% | 1 |
| fp64 | 16 of 18 | -0.71% | -0.79% | 0 |
| fp128 | 49 of 88 | -0.02% | -1.24% | 3 |

Three rows carry the means: `fp32_dense_recursive` at 24 variables goes from
199,278 B and 3 fold levels to 70,154 B and 7 levels, `fp128_dense_recursive`
at 20 variables from 185,368 B to 75,442 B, and `fp32_dense_recursive` at 20
variables from 311,682 B to 257,264 B. Four rows grow: one fp32 row by 815 B,
where the planner prefers a halved setup capacity, and three fp128 rows by 1,
116 and 2,942 B, for a reason not yet found
([`replan/objective-terms.txt`](evidence/tier1-proof-size-optimizations/replan/objective-terms.txt)).

## Design

### Architecture

#### The gadget

On `main` the `L` digits of a response coordinate have weights
`1, b, ..., b^(L-1)` (`gadget_row_scalars`,
`crates/akita-params/src/layout/digit_math.rs`). For `b >= 4` and `L >= 2` the
new field `top_stride = g`, with `1 <= g <= b^(L-1)`, replaces the highest
weight:

```text
weights = (1, b, ..., b^(L-2), g)
S_low   = 1 + b + ... + b^(L-2)
reach   = [ -(b/2)(S_low + g), (b/2 - 1)(S_low + g) ]
width   = (b^(L-1) - 1) + (b - 1) g            upper end minus lower end
g_min   = clamp( ceil(tau / (b/2 - 1)) - S_low, 1, b^(L-1) )
          valid only when tau <= (b/2 - 1)(S_low + b^(L-1))
```

The digit vectors represent exactly the integers of `reach`: the lower digits
cover `b^(L-1)` consecutive integers, and translates by `g <= b^(L-1)` leave no
gap. `g_min` is the smallest stride whose positive reach covers a cap `tau`;
its function checks the condition before it clamps and returns an error
otherwise. When `g < b^(L-1)` several digit vectors can represent one
coordinate. The protocol does not need uniqueness, because the relation
recomposes with public weights and the range check bounds every digit.

The collision bound of a fold with `h` chunks becomes

```text
infinity route, main:    4 omega (b^L - 1) h
infinity route, stride:  4 omega ((b^(L-1) - 1) + (b - 1) g) h
L2FromLinf:              coordinate bound Z_inf = h (b/2)(S_low + g)
```

The infinity-route bound (`rounded_up_role_a_inf_norm`,
`crates/akita-params/src/sis/norm_bound.rs`) is rounded up to a key of the
[infinity-norm ladder](finer-sis-tables.md#infinity-norm-ladder). The
`L2FromLinf` route of
[Euclidean pricing of infinity-norm folds](euclidean-pricing-of-linf-folds.md)
reads `Z_inf`.

Example: `b = 16`, `L = 2`, `tau = 40`. The ordinary gadget reaches
`[-136, 119]`, width 255. `g_min = ceil(40 / 7) - 1 = 5` reaches `[-48, 42]`,
width 90, and the bound falls by a factor of 2.8.

#### Where the stride applies

`derive_inner_commitment_candidate`
(`crates/akita-planner/src/schedule_params/candidate.rs`) receives the modeled
cap of the response and a universal digit count, and sets `L` to the smaller of
the universal count and `num_digits_for_linf_cap(modeled cap)`. The modeled cap
is *eligible* when its digit count is at most the universal count. A group is
*stride-eligible* when its matrix is fresh, its route is the infinity route or
`L2FromLinf`, `b >= 4`, `L >= 2`, and its modeled cap is eligible. Only such a
group may have `g < b^(L-1)`, with `tau` the modeled cap.

Neither `L` nor the reach determines the modeled cap, so the opening parameters
of a group gain an optional field `modeled_linf_cap`. The planner writes it on
every stride-eligible group it generates, whichever stride it selects. A
schedule migrated from the previous schema has no cap and the ordinary stride
on every group.

The audit does not rerun the response model. With a stored cap `tau` it
requires a stride-eligible group, `tau >= 1`, `num_digits_for_linf_cap(tau)`
equal to the stored `L`, and `top_stride` equal to `b^(L-1)` or `g_min(tau)`.
Without a stored cap it requires `top_stride = b^(L-1)`. No verifier bound
reads the cap; a cap below the model's only lowers the prover's acceptance
rate.

#### Stride selection

For one group of one fold candidate, the candidate builder does this:

1. For each route the group admits, derive the modeled cap and `L` with that
   route's challenge family.
2. Within each route, evaluate the ordinary stride and, on a stride-eligible
   group, `g_min`. At each, take the
   [extraction constant](extraction-constant.md) with the smallest
   `(rank, tag)`. A stride with no admitted rank up to `SIS_MAX_MODULE_RANK` is
   infeasible.
3. Within each route, keep the `g_min` branch only if its rank is strictly
   lower than the ordinary rank of that route, or the ordinary stride is
   infeasible.
4. Across routes, the *ordinary alternative* is the feasible ordinary branch of
   lowest rank, ties in the order infinity, Euclidean, `L2FromLinf`. The
   *minimum-stride alternative* is chosen the same way among the kept `g_min`
   branches, and is emitted only if its rank is strictly lower than the
   ordinary alternative's or there is none. A group contributes at most two
   candidates, possibly on different routes.
5. The search compares complete schedules by the numeric components of the
   objective as on `main` (`CompleteScheduleScore`,
   `crates/akita-planner/src/schedule_params/objective.rs`), then by the list
   of `top_stride` in level and group order, where the larger entry at the
   first difference wins, then by descriptor bytes. On equal numeric components
   the schedule with the ordinary gadget therefore wins.

#### Prover and response model

The prover decomposes a coordinate `z` of the reach as follows, with floors
toward minus infinity:

```text
top  = clamp( floor((z + floor(g/2)) / g), -b/2, b/2 - 1 )
rest = z - g top
if rest >  (b/2 - 1) S_low:  top += 1, rest -= g
if rest < -(b/2) S_low:      top -= 1, rest += g
decompose rest into L - 1 digits as today
```

The backend rejects a fold-response attempt whose extrema leave the
representable interval (`admit_fold_response`,
`crates/akita-cpu-backend/src/opaque/fold.rs`). With a stride that interval is
the reach. The modeled cap is the bound inside which the whole response lies
with probability at least 1/40 per attempt
(`compute_whole_response_normal_quantile`,
`crates/akita-planner/src/response_model.rs`), and the reach covers it, so the
target holds. On `main` the reach is wider than the cap; with the stride the
realized rate can fall toward the target.

`compute_gaussian_response_digit_moments` takes the stride. At the ordinary
stride it is the function of `main`. At a reduced stride the digits are no
longer residues modulo `b`. The moment of digit `j` is then the sum of
`x_j(z)^2` over the integers `z` of the reach within `ceil(8 sigma + 0.5)` of
zero, weighted by the rounded-normal mass
`Phi((z + 1/2)/sigma) - Phi((z - 1/2)/sigma)` normalized over those integers,
where `x_j(z)` is digit `j` of the decomposition above. Energy and peak are
formed from the per-digit moments as on `main`, and the moment cache gains the
stride in its key.

#### Terminal coordinate cap

A direct terminal sends `z` itself and has no stride. On the infinity route and
on `L2FromLinf` the verifier checks every coordinate against a scheduled cap
`tau_T`. `main` sizes the terminal matrix from a digit count and derives the
cap from the matrix (`certified_terminal_response_linf_cap`). This spec starts
from the cap:

1. `tau_family` is the modeled cap of the response, or the unconstrained target
   of `fold_witness_linf_cap` when there is no model, computed with the
   challenge family of the route.
2. `tau_T = min(tau_family, 32767)`, the wire limit
   `TERMINAL_RESPONSE_WIRE_LINF_LIMIT`. A candidate with `tau_T = 0` is
   rejected. A candidate with `tau_T = 32767` is rejected unless the
   unconstrained target is at most 65,534. This is the half-target rule of
   `TerminalFoldParams::try_from_expanded_group`, stated on the stored value so
   that the audit can check it.
3. On the infinity route the matrix is priced at the smallest ladder key
   `K >= 8 omega tau_T`. On `L2FromLinf` it is priced at
   `ceil(C Gamma^2 N tau_T^2)` for `N` coordinates.
4. The scheduled cap and the encoding scale of the `z` payload are `tau_T`.

Outside step 2, the half-target rule and the planner's clip of the modeled cap
to the certified cap no longer apply; both exist because `main` sizes the
matrix first. The audit recomputes steps 2 and 3 from the stored cap. A
Euclidean-route terminal has no coordinate cap, as on `main`.
[Truncated terminal inner images](truncated-terminal-inner-images.md#terminal-search)
holds the search that chooses a terminal's route and rank.

#### Bytes and code

The opening parameters of every group gain `top_stride`, written with
`push_usize` directly after `num_digits_fold`, then the optional
`modeled_linf_cap` as a presence byte and a little-endian `u128`. Both writers
emit them: the instance descriptor
(`crates/akita-params/src/layout/params/descriptor.rs`) and
`GroupOpeningPlan::append_descriptor_bytes`
(`crates/akita-params/src/layout/params/precommitted.rs`). The descriptor
version, the schedule digests and the golden proof digests change. A proof at
the ordinary stride has the bytes and transcript positions of `main`.

One new function returns the fold-response weights from
`(L, log_basis, top_stride)`, and every place that assumes powers of `b` calls
it: `gadget_row_scalars` and `sis/decomposition_digits.rs` in `akita-params`;
the prover's `balanced_decompose_centered_i32_i8_into`
(`crates/akita-cpu-backend/src/opaque/witness_build/finalize.rs`); the
verifier's `geometric_axis`
(`crates/akita-verifier/src/coefficient_packing_relation/compact.rs`); and
`shared_setup_fold_gadget`
(`crates/akita-types/src/setup_contribution/mod.rs`), which builds one gadget
of the largest depth and gives each group a prefix. Weights become per group
there, and two groups share storage only with equal `(L, top_stride)`.

### Alternatives Considered

**Any stride between `g_min` and `b^(L-1)`.** The bound grows with the stride,
so `g_min` gives the lowest rank the cap allows. Intermediate strides only
enlarge the search and the audit's accepted set.

## Documentation

`book/src/how/security.md` gains the stride bound and the terminal cap rule.
The fold chapter describes the weights and the decomposition.

## Execution

One PR to `main`, after [finer SIS tables](finer-sis-tables.md) and
[per-proof Rice parameter](per-proof-rice-parameter.md).

### Acceptance-rate measurement

The search draws one nonce per fold for all its groups
(`crates/akita-prover/src/protocol/fold_grind.rs`), and the target of a fold is
the product of its groups' targets. The PR measures every kind of fold in the
regenerated catalog (modeled, universal or mixed; stride on or off; one group
or several; one chunk or several) on at least 200 proofs each, with seeds fixed
before the run. Each proof gives one observation: whether its first candidate
nonce succeeds. A kind passes when no proof exhausts `FOLD_RESPONSE_ATTEMPTS`
and the one-sided 95% Clopper–Pearson upper bound on the success rate is at
least the target. On a miss the stride does not ship on folds of that kind
until the response model is corrected and the measurement repeated.

### Open points

- The prototype forces the stride wherever it lowers the bound, rounds to
  today's infinity-norm keys, turns off the bound audits and keeps the response
  model of `main`. The PR's rows will differ from its rows.
- Three fp128 rows grow in the re-plan with unchanged setup capacity, and the
  cause is not known.
- The rank of a terminal at the bound `8 omega tau_T` and on the quarter-octave
  ladder is not computed; today's estimator rows do not cover those bounds.
- Not measured: the acceptance rate under a stride, prover time with one
  division per coordinate, and verifier and recursion cost with weights that
  are not powers of `b`.

## References

- [`specs/evidence/tier1-proof-size-optimizations/`](evidence/tier1-proof-size-optimizations/README.md):
  `stride_gadget_check.py`, `exact_pricing.py` and its output, and
  `replan/catalog-ladder8-stride.tsv`.
- [`specs/fold-linf-rejection.md`](fold-linf-rejection.md): the fold-response
  search and its admission.
- Sibling specs: [finer SIS tables](finer-sis-tables.md),
  [extraction constant](extraction-constant.md),
  [Euclidean pricing of infinity-norm folds](euclidean-pricing-of-linf-folds.md),
  [truncated terminal inner images](truncated-terminal-inner-images.md).
