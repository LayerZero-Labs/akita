# Spec: Reduced evaluation and the L2 route for packing folds

| Field         | Value                          |
|---------------|--------------------------------|
| Author(s)     | Quang Dao                      |
| Created       | 2026-12-30                     |
| Status        | proposed                       |
| PR            | [#611](https://github.com/LayerZero-Labs/akita/pull/611) |
| Supersedes    |                                |
| Superseded-by |                                |
| Book-chapter  | book/src/how/proving/ring-relation-checking.md |

This is the second of four specs that make `SubringCoefficientPacking` the
only opening method. It is step 4 of the order in
[`galois-collapse.md`](galois-collapse.md), whose notation it uses.

## Summary

A packing fold today must use the quotient-lift relation and the Linf route
for its A matrix. An `EvaluationTrace` fold can also use reduced evaluation,
which has no relation quotient
([`specs/quotient-free-tail-ring-relations.md`](quotient-free-tail-ring-relations.md)),
and the selective L2 route
([`specs/selective-l2-fold-security-sizing.md`](selective-l2-fold-security-sizing.md)).
Every `EvaluationTrace` fold of the checked-in catalog uses reduced
evaluation, and every L2 A matrix belongs to an `EvaluationTrace` fold or
terminal. Packing cannot replace `EvaluationTrace` until it has both.

This step gives the packing consistency row a reduced form with no quotient,
and lets a packing group take the L2 route with the challenge family that is
certified for its subring dimension `s`. `EvaluationTrace` stays selectable.
A fold that changes from `EvaluationTrace` to packing drops its extension
opening reduction and adds one collapse message
([numbers](evaluation-trace-removal.md#performance)).

## Intent

### Goal

Let a packing fold use `ReducedEvaluation` under the conditions of the
reduced-evaluation spec, and let a packing group use the selective L2 A
route when the opening occurrence is L2-eligible and a certified family
exists for `s`, with one function that decides the challenge family of every
packing group.

### Invariants

- **Reduced row.** The digits that define the reduced consistency residual
  are bound before `alpha` is drawn. A nonzero residual passes with
  probability at most `(s - 1)/|E|`, which the existing `RingSwitchAlpha`
  grinding entry covers.
- **Eligibility for reduced evaluation.** The conditions of the
  reduced-evaluation spec stay: level 2 or later, a single chunk, no incoming
  setup prefix, only setup-direct child edges, and the one-way suffix rule.
  Only the condition "the opening method is `EvaluationTrace`" goes.
- **One family per subring dimension and route.** The Linf route uses the
  production family at `s` with no rejection. The L2 route uses the certified
  L2 family at `s` with its operator-norm rejection. No route falls back to
  the other, and the L1-norm threshold fallback never runs for packing.
- **The schedule is checked, not trusted.** A schedule keeps its stored
  `fold_challenge_config`. Every boundary recomputes the family from `s` and
  the route and rejects a schedule that differs.
- **L2 eligibility covers the whole occurrence.** Candidate proposal,
  schedule validation, the artifact audit, grinding, verification, and guided
  reconstruction enforce the same conditions. A guide can waive the rank
  comparison and nothing else.
- **Dimensions.** Challenge quantities come from `s` and the route; response,
  matrix, and SIS quantities come from `d_A`
  ([table](#which-dimension-each-quantity-uses)).
- **No candidate is lost.** The rule removes no L2 candidate that `main` can
  prove today.
- **No panic.** A verifier that meets an ineligible occurrence, a wrong
  family, or an exhausted rejection filter returns an error.

### Non-Goals

- Reduced evaluation at folds 0 and 1, on multi-chunk folds, or with a setup
  prefix.
- New operator-norm certificates. The L2 route exists for `s` in `{64, 128}`,
  the dimensions certified today.
- The L2 route for an occurrence with several groups, claims, or chunks.

## Evaluation

### Acceptance Criteria

- [ ] The Rust reference model of step 1 computes the reduced consistency row
      densely, and the optimized prover and verifier agree with it on fp32
      and fp64 with `s = d_A` and with `s < d_A`.
- [ ] Forced schedules prove and verify a reduced-evaluation packing fold,
      and a packing fold on the L2 route at each pair `(s, d_A)` of
      `(64, 64)`, `(128, 128)`, `(64, 128)`, and `(128, 256)`, on each
      profile.
- [ ] Schedule validation still rejects a reduced-evaluation packing fold at
      level 0 or 1, with several chunks, or with a setup prefix.
- [ ] Every boundary under [One family per route](#one-family-per-route)
      rejects a schedule whose stored challenge configuration differs from
      the resolved family.
- [ ] Every enforcement point rejects an L2 packing occurrence with two
      groups, two polynomials, two chunks, a setup prefix, a level below 3,
      or a fold basis below 8, also when a guide names L2.
- [ ] The regenerated catalog prints `quotient=0` for reduced packing groups,
      and `opening_method_census.py --mode transition --step 4` passes.
- [ ] Every required response-diagnostics group is complete and inside the
      envelope, or has a recorded maintainer decision.
- [ ] The step rejects the proof, `.aks` artifact, and descriptor of step 3.

### Testing Strategy

Forced schedules carry this step. A test-only planner constraint fixes the
opening method, the relation mode, the A route, and `(s, d_A)` of one level;
the planner builds the rest with its production candidate construction. Each
place that rejects the reduced packing combination today gets a test that
fails at the base commit. The Python model `collapse_check.py` checks the
reduced consistency row on small parameters, and
[`response_model_rules.py`](evidence/galois-collapsed-packing/response_model_rules.py)
checks the integer rules of the response diagnostics.

### Performance

This step saves bytes where the planner turns an `EvaluationTrace` fold into
a packing fold: the fold loses its opening-reduction messages, 0 to 2,624
bytes per fp32 proof and 1,216 to 2,528 per fp64 proof over the nonterminal
folds, and gains one collapse message of at most 98 or 34 bytes. Those are
planner-side numbers at unchanged geometry from `opening_method_census.py`;
the step-4 catalog comparison is the measurement. A reduced packing fold
adds, per group, the kernel of each challenge at dimension `s` and `k` tensor
terms for the `z_hat` weight. Its time is not measured yet.

The L2 A matrices that must keep their route are counted in
[`l2-dimensions-72d0519a4.txt`](evidence/galois-collapsed-packing/l2-dimensions-72d0519a4.txt):

| L2 A matrices (fp32 / fp64 / fp128) | `d_A = 64` | `d_A = 128` |
|---|---|---|
| Folds | 0 / 42 / 196 | 24 / 2 / 0 |
| Terminals | 0 / 18 / 81 | 15 / 0 / 0 |

Each has a packing candidate with `s = d_A` whose challenge family is
today's. That is a statement about the family only.

## Design

### Architecture

#### Reduced consistency row

For a public multiplier `c` in `S` and a private `W` in `S`,

```text
(c W mod (Y^s + 1))(alpha) = sum_(j<s) kappa^S_c(j) w_j,
kappa^S_c(j)               = (c Y^j mod (Y^s + 1))(alpha).
```

`kappa^S_c` is the residue kernel of `c` at native dimension `s`. It is
unrelated to the collapse coefficients `kappa_r`. The consistency identity
`sum_(x,a) iota(lambda*_(x,a)) Z_(x,a) = sum_i c_i e_i` holds in `S`. Under
`ReducedEvaluation` the fold has no packing quotient, and its consistency row
is that identity's reduced difference, evaluated at `alpha`:

```text
  sum_(i,j,l)   kappa^S_(c_i)(j)   G_open[l] e_hat_(i,j,l)
- sum_(x,a,j,l) W_z^red(x, a, j)   G_z[l]    z_hat_(x,a,j,l)  = 0,

W_z^red(x, a, j) = kappa^S_(iota(lambda*_(x,a)))(j)
                 = sum_(d<k) C_d(j) w(sigma^d(r_M), x) w(sigma^d(r_pack), a).
```

It enters Stage 2 with the group's existing consistency coefficient. The
coefficients `C_d(j)` are those of the collapse spec with the constants
`iota(theta_b)(alpha)` replaced by the kernels of `iota(theta_b)`:

```text
C_d(j)     = sum_(r<k) psi_(d+r)(j) sigma^(d+r)(kappa_r),
psi_d(j)   = sum_(b<k) Theta_b(j) sigma^d(theta*_b),
Theta_0(j) = alpha^j,      Theta_b(j) = mu(b m + j) - mu(s - b m + j),
mu(t)      = alpha^t for t < s,   -alpha^(t - s) for s <= t < 2s.
```

Every shift is a multiple of `m = s / (2k)`. With `j = j_lo + m j_hi`,
`C_d(j) = alpha^(j_lo) Gamma_d[j_hi]` for a dense vector `Gamma_d` of length
`2k`. Each of the `k` terms therefore keeps the tensor form of the
quotient-lift weight. For `k = 1` nothing wraps and
`W_z^red(x, a, j) = w(r_M, x) w(r_pack, a) alpha^j`.

The verifier evaluates `kappa^S_(c_i)` with the kernel routine it uses for
the challenge multipliers of the A rows, called at native dimension `s`. A
reduced packing fold therefore needs two kernels per challenge: one at
dimension `s` for `c_i(Y)` and one at dimension `d_A` for `c_i(X^rho)`. The
A, B, D, F, and H rows need nothing new, because `c_i(X^rho)` is an ordinary
element of the A ring.

*Soundness of the row.* Let `R^red` be the difference of the two sides of the
identity, formed from the committed digits, as the representative of degree
below `s`. The next witness commitment binds every digit before `alpha`, and
the row states `R^red(alpha) = 0`. The `RingSwitchAlpha` entry prices degree
`2 d_max - 1` for the largest native dimension of the fold, and `s <= d_A`.

*Witness.* The witness is `[Z | E | T]` per (chunk, group), with the partial
openings laid out as in the collapse spec and no quotient segment
(`RelationQuotientLayout::ReducedEvaluation`). The scalar opening row is
unchanged. There is no other relation quotient either.

*Code that changes.* Nine places reject the combination or leave it out of
the search today: `validate_structure`, `candidate_modes`, the reduced branch
of the verifier's relation builder, `validate_coefficient_packing_group`, the
planner's relation transition, the CPU backend's weight compiler, Stage 2,
and reduced dense path, and `opening_work_domain`. In the suffix search the
packing domain of a state no longer depends on the relation phase:
`ReducedEvaluationSuffix` states call `coefficient_packing_domain` as
`QuotientPrefix` states do.

#### L2 eligibility of a packing group

The operator norm of `c(X^rho)` on the A ring equals that of `c` on `S`,
because the A ring is a direct sum of `rho` copies of `S` as an `S`-module.
The packing spec forbids using this identity to select an L2 route. This
spec lifts that rule. A packing group may use the selective L2 A route when
all of these hold:

1. The opening occurrence is L2-eligible: level 3 or later, exactly one
   group, one polynomial, one chunk, no incoming setup prefix, and a fold
   basis of at least 8.
2. `selective_l2_challenge_config(s)` and
   `selective_l2_operator_norm_rejection(s, config)` both return a value.
   Today that is `s` in `{64, 128}`.
3. The planner's candidate rule admits the candidate, and its norm proof
   shape is valid.

`main` states condition 1 in three places that disagree on a setup prefix:
the planner and the audit accept an L2 fold with one at level 3 or later, and
the prover's fold grinding rejects it. No planner policy reaches that case.
Every recursive witness group of the catalog has one polynomial
([`witness-polynomials-72d0519a4.txt`](evidence/galois-collapsed-packing/witness-polynomials-72d0519a4.txt)),
which is why condition 1 loses nothing.

From this step the conditions are enforced by `selective_l2_inner_matrix`
through `SelectiveL2CandidateGeometry`, by `append_selective_l2_candidates`,
by guided reconstruction, by `validate_structure`, by the schedule audit, and
by L2 fold grinding. The geometry gains a group count and the challenge
dimension `s` (new fields), and its `num_claims` becomes the polynomial count
of the whole occurrence.

#### One family per route

| Route | Family at `s` | Rejection | Shell at 64 | Shell at 128 |
|---|---|---|---|---|
| Linf | `SparseChallengeConfig::production_for_ring_dim(s)` | none | `(31, 10)` | `(31, 0)` |
| L2 | `selective_l2_challenge_config(s)` | `selective_l2_operator_norm_rejection(s, config)`, required | `(31, 11)`, threshold 18 | `(31, 0)`, threshold 13 |

A new resolver in `crates/akita-challenges/src/fold_draw.rs` returns the
family: `FoldChallengeFamily::for_packing_route(s, route)` with the new
`enum PackingChallengeRoute { Linf, L2 }`. `SubringCoefficientPackingGeometry`
loses its `fold_challenge_config` field. These boundaries call the resolver
and compare it with the stored configuration: `FoldChallengeFamily::new`,
`validate_level_opening_execution`, the group's `fold_challenge_family`, the
schedule audit, `validate_schedule_challenge_hooks` (which both artifact
loaders call), `draw_group_fold_challenges`,
`CoefficientPackingChallenges::new`, the planner's candidate, and
`guided_opening`. Grinding prices the family with
`FoldChallengeFamily::set_bits`: the shell entropy on Linf and the certified
exponent on L2.

#### Planner candidate rule

`append_selective_l2_candidates` keeps today's rule. It runs when the policy
enables the selective L2 model, the state has a source moment, the guide does
not name Linf, there is no incoming setup prefix, and the resolver succeeds.
Its seeds are the Linf candidates of the same request, built with the
production configuration at `s`; each contributes its block-index bits and
relation mode. For each seed the planner builds the L2 A matrix under the cap
`source_moment.response_l2_sq_cap(c)`, where `c` is `challenge_l2_sq_max` of
the L2 configuration at `s`. It keeps the L2 candidate only if its A rank is
strictly smaller than the rank of the comparator. The comparator is the
Linf-priced core (`candidate_core`) built with the L2 configuration, as
today. A guide that names L2 waives the rank comparison only.

The planner computes the cap. The audit reads the frozen cap from
`InnerCommitSecurityRoute::L2` and recomputes the threshold, the collision
bound, the SIS key, the rank, the norm proof shape, the family, and the
grinding plan. The L2 SIS table is keyed by profile, ring dimension, and the
power-of-two bucket of the squared collision norm
(`sis_l2_table_key_for_collision_sq`) and needs no new entry.

#### Which dimension each quantity uses

| Quantity | Comes from |
|---|---|
| Challenge configuration, sampler, filter, threshold, set bits | `s` and the route |
| Modeled response cap | the source moments and `challenge_l2_sq_max` at `s` |
| Collision bound | the certified threshold at `s` and the enforced cap |
| Response length, norm proof shape, A width, A rank, SIS ring dimension | `d_A` |

Example: a packing group with `s = 64` at `d_A = 128` uses threshold 18 and
squared mass 75 where an `EvaluationTrace` fold at `d_A = 128` uses 13 and
31, and its SIS instance is still the one at ring dimension 128.

#### Response diagnostics

The response model's 3 percent source envelope was calibrated on today's
routes. Steps 4, 5, and 6 each produce a `response-model-diagnostics` data
set for packing on the L2 route. A group is a tuple of profile, kind (fold,
or terminal from step 5), `s`, and `d_A`. The four pairs of the acceptance
criteria are required on each profile, with every other pair the step's
catalog reaches. The `fold_response_model` event gains the fields
`opening_method` and `challenge_subring_dimension`.

The event reports the observed source energy `S`, the squared challenge mass
`c`, and the frozen cap `ceil(206 M c / 195)`, where `M` is the modeled mean
energy. The report recovers `M = floor(195 * cap / (206 * c))` and counts an
observation as outside the envelope when `100 * S > 103 * M`, in integer
arithmetic. A group needs observations from at least three proofs with
independently drawn witnesses; a group with fewer fails the step. If an
observation is outside the envelope, the step merges only after the model is
recalibrated and the catalog regenerated, or after a maintainer records a
decision that accepts the route as measured.

#### What each component does

- **Prover and verifier:** build the reduced consistency row for packing
  groups, draw fold challenges from the resolved family, and run L2 fold
  grinding for an eligible packing group.
- **Planner:** offers `ReducedEvaluation` and the L2 route for packing folds,
  keeps packing in the reduced suffix, and prices packing work as
  `FoldOnly` in this step.
- **Schedule audit and loaders:** recompute the family and the L2 quantities
  and reject a mismatch.
- **Bytes and versions:** no message changes its encoding. A reduced packing
  fold has no quotient segment in its witness. The step raises the
  [versions and tags](galois-collapse.md#versions) to 11, 9, and `v11`.

#### Security review

A maintainer security review must settle these before approval. The numbers
are those of the series; items 1 to 10 are in the collapse spec.

- **11, reduced consistency row.** `R^red` is fixed before `alpha`, has
  degree at most `s - 1`, and is covered by the existing `RingSwitchAlpha`
  entry; the argument of the reduced-evaluation spec applies with the
  multipliers `c_i` and `iota(lambda*_(x,a))`.
- **12, L2 route.** The operator-norm identity carries the L2 fold argument
  to packing, for `s = d_A` and for `s < d_A`, and each filtered family is a
  subset of its own certified parent shell: `(31, 11)` at 64 and `(31, 0)`
  at 128.
- **15, the families actually selected.** For each L2 shell, including
  `(31, 11)` at 64, the unit-difference premise holds (Lyubashevsky and
  Seiler, reference below), the sampler draws uniformly from the filtered
  set, and the guaranteed set size is the certified exponent. Ordinary
  replay and checked-advice replay resolve the same family.
- **17, L2 parameter consistency.** For folds and terminals, the enforced
  response norm, the challenge policy, the collision bound, the A matrix and
  SIS key, and the set size in the grinding plan describe one route with the
  dimensions of the table above. Every enforcement point checks eligibility
  on the whole occurrence, and a guide's waiver of the rank rule waives no
  eligibility condition.

### Alternatives Considered

- **L2 only at `s = d_A`.** That case needs no new argument, because the
  embedding is the identity. Rejected: the packing spec already proves and
  tests the operator-norm identity for `s < d_A`, and excluding it would only
  shrink the planner's domain.
- **Compare with the production Linf candidate at the same geometry.** That
  comparator is a candidate a schedule could select, which makes the rule
  easy to state. At `s = 128` the two comparators use the same shell; at
  `s = 64` they use `(31, 10)` and `(31, 11)`. Which one admits more L2
  candidates is not established. Not adopted, for continuity: step 4 changes
  the opening method of an L2 fold and not the rule that prunes its
  candidates. A later change may replace the comparator for every fold at
  once.
- **Keep the challenge configuration in the packing geometry and add a second
  geometry for L2.** Every reader would still have to know which of the two
  it holds. Rejected in favour of a geometry that holds dimensions only, with
  one resolver that takes the route.

## Documentation

Step 4 updates `book/src/how/proving/ring-relation-checking.md`, the packing
spec's rule against the L2 route, and the eligibility sections of the
reduced-evaluation and selective-L2 specs.

## Execution

Step 4 is one PR after step 3: the reduced row, the L2 route, the resolver,
the forced-schedule constraint, the diagnostics fields, the versions, the
regenerated catalogs, and the `step4-` comparison and diagnostics report.

### Open points

- Nobody has checked that the planner can build a forced L2 packing schedule
  at each required pair on each profile. The L2 SIS table has rows at ring
  dimensions 32 to 512 on all three profiles, which is necessary and not
  sufficient. If it cannot, the group stays incomplete until a maintainer
  decides.
- It is not established that a packing fold with `s = d_A` keeps the L2
  candidates of the `EvaluationTrace` fold it replaces, or which comparator
  admits more candidates.
- The response energy of a packing fold on the L2 route is not measured.
- Among steps 4 to 6 the Python model covers this reduced row only.
- No part has had a maintainer security review.

## References

- [`galois-collapse.md`](galois-collapse.md),
  [`packing-terminal.md`](packing-terminal.md), and
  [`evaluation-trace-removal.md`](evaluation-trace-removal.md): the other
  three specs of the series.
- [`specs/quotient-free-tail-ring-relations.md`](quotient-free-tail-ring-relations.md)
  and
  [`specs/selective-l2-fold-security-sizing.md`](selective-l2-fold-security-sizing.md):
  the two specs whose eligibility this step widens.
- Lyubashevsky and Seiler, "Short, Invertible Elements in Partially Splitting
  Cyclotomic Rings and Applications to Lattice-Based Zero-Knowledge Proofs",
  for the unit-difference condition.
