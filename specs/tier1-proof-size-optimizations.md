# Spec: Tier-1 proof-size reductions

| Field | Value |
|---|---|
| Author(s) | Quang Dao |
| Created | 2026-12-30 |
| Status | proposed |
| PR | [#612](https://github.com/LayerZero-Labs/akita/pull/612) (this spec); implementation PRs target `main` |
| Supersedes | |
| Superseded-by | |
| Book-chapter | book/src/how/verifying/terminal.md |

The key words **MUST**, **MUST NOT**, **REQUIRED**, **SHOULD**, **SHOULD NOT**,
and **MAY** in this document are to be interpreted as described in BCP 14
([RFC 2119](https://www.rfc-editor.org/rfc/rfc2119),
[RFC 8174](https://www.rfc-editor.org/rfc/rfc8174)) when, and only when, they
appear in all capitals.

*Tier 1* means a change that keeps the structure of the protocol: no new
sumcheck stage, no new commitment, and no hardness assumption other than
Module-SIS. This spec has six parts. Four change how the planner sizes
matrices, and two change the terminal's wire format. All six change the
current protocol and therefore target `main`
([`docs/branches.md`](../docs/branches.md)).

Part 5 amends
[`specs/recompute-last-terminal-block.md`](recompute-last-terminal-block.md),
called *the terminal spec* below. It changes only what it names.

Every number in this spec carries one of these labels:

- **census**: read from the schedule artifacts and SIS tables checked in on
  `main` at `72d0519a4`;
- **exact**: a width that the SIS estimator of `akita-sis-estimator` returned
  at a bound that is not a key of the checked-in tables;
- **ladder-derived**: a rank or a threshold read from the Euclidean table
  regenerated on the eighth-octave ladder of Part 1. It is the value a
  schedule would get under Part 1, and it is not an estimator result at the
  bound itself;
- **re-plan**: the catalog's `proof_bytes` after the planner of `main`
  re-planned all 126 catalog rows with a prototype of the change;
- **measured**: read from proofs that the prover of `main` produced and the
  verifier accepted;
- **model**: computed from a model that the text states;
- **static**: computed on the schedules of `main` with every shape fixed and
  one quantity changed. It is not what a re-plan gives. Where it reads a
  table, the text says which: *ladder-derived* as above, or *current-key*,
  the infinity-norm table of `main` at the keys of `main`;
- **re-encoded**: an existing payload of a measured proof of `main`, encoded
  again by a script under the new format. It is not a proof of the new
  protocol;
- **to be measured**: not known until the part is implemented. Each such
  number has an acceptance rule in
  [Acceptance Criteria](#acceptance-criteria).

A size in bytes is one of three quantities, and the text names which:

- the **parser maximum**: the value of `expanded_schedule_proof_bound`
  (`crates/akita-schedules/src/runtime.rs`), an upper bound on the length of
  a proof that the verifier accepts for a schedule. It counts every message
  at its scheduled maximum, and the terminal `z` payload at its byte budget
  `z_payload_bytes`. It is a scheduled bound: this spec does not show that a
  proof of that length exists;
- the **estimate**: what the planner minimizes and what the catalog column
  `proof_bytes` holds (`expanded_schedule_proof_estimate_bytes`). It equals
  the parser maximum except for `z` on a Euclidean-route terminal with one
  group, where it counts the smaller of the budget and the formula `E` of
  [Notation](#notation);
- the **measured size**: the bytes of one serialized proof.

The parser maximum and the estimate count every fixed message, every digest,
every length prefix and every nonce at its maximum width. A measured proof
writes each nonce in canonical LEB128
(`crates/akita-transcript/src/proof_stream/nonce.rs`), which takes only the
bytes that the value needs. This spec therefore compares a measured payload
with the estimate of the same payload in the proof's own schedule, and
never a whole measured proof with a catalog row. A *re-plan* number is an
estimate. This is the one definition of the three quantities; Part 6 states
how each changes ([Budget and planner](#budget-and-planner)).

The scripts, the prototype patch, and the output behind every number are in
[`specs/evidence/tier1-proof-size-optimizations/`](evidence/tier1-proof-size-optimizations/README.md).

## Summary

Six changes to how Akita sizes matrices and encodes the terminal shorten the
catalog's proofs. A planner prototype re-planned all 126 catalog rows with
Parts 1, 2, 4 and 5 together (the eighth-octave ladder, the constant `256/9`,
the stride gadget and truncated inner images). The change in the catalog's
`proof_bytes`, which is the estimate (re-plan):

| Profile | Rows | Median | Mean | Range |
|---|---|---|---|---|
| fp32 | 20 | -8.68% | -10.95% | 0 to -67.49% |
| fp64 | 18 | -6.50% | -6.68% | -5.40% to -7.96% |
| fp128 | 88 | -2.01% | -2.89% | +2.10% to -59.92% |

With `1543/100` on the terminal as well, the fp64 rows shrink by 6.04% to
8.69% and the fp128 median is -2.23%. Four rows end today in an
infinity-route terminal with 22 to 58 blocks. Three of them are the largest
savers of the re-plan: `fp32_dense_recursive` at 20 and 24 variables and
`fp128_dense_recursive` at 20 variables lose 54 KB to 135 KB each under the
stride gadget. Two of the three get a deeper schedule (three fold levels
become six or seven), and `fp32_dense_recursive` at 20 variables keeps three
levels. The fourth, `fp32_dense_recursive` at 22 variables with 39 blocks,
loses 5,932 B. One fp128 row, `fp128_onehot_recursive_multi_chunk_w2r3`,
grows by 1,794 B in the combined re-plan (`ladder8-trunc-stride-c256`) and
by 1,634 B with `1543/100` on the terminal
(`ladder8-trunc-stride-c256-t1543`); Invariant 4 says what the generator
does on such a row.

Part 6 is not in that re-plan. On the schedules of `main`, with nothing else
changed, it lowers the estimate of every Euclidean-route row by 57 to
1,022 B (static), because the planner then counts `z` at the parameter of
the window that minimizes the formula `E`. What it adds on the re-planned
schedules above is to be measured.

The six parts, with what each gives when the planner re-plans with it:

| Part | Change | Result |
|---|---|---|
| 1 | SIS tables on a ladder with eight keys per octave | alone: 22 of 88 fp128 rows and 11 of 18 fp64 rows shrink, by up to 2.23% and 3.43% (re-plan) |
| 2 | Extraction constant `256/9`, and `1543/100` on narrow folds | with Part 1: fp32 median -3.23%, fp64 -3.00%, and 38 fp128 rows by up to 6.47% (re-plan) |
| 3 | Euclidean pricing of infinity-norm folds | on the checked-in schedules with their digits fixed: no lower rank at `64` or `256/9`. Together with a stride from a sampled set, on the nonterminal folds with `b >= 4` and at least two digits: a lower rank than the infinity route on 32 fp128 fold matrices at `256/9` and on none of fp32 and fp64, and on 133, 18 and 23 (fp128, fp32, fp64) at `1543/100`, of which 21 have `F <= 8` (static, ladder-derived). These count opportunities at the sampled strides, not candidates that pass the eligibility rules of Parts 3 and 4. Not in the prototype; the re-plan is to be measured |
| 4 | Stride gadget for the fold response | with Part 1: the four rows above, and medians of -0.55% on fp32, -0.71% on fp64, -0.02% on fp128 (re-plan) |
| 5 | Truncated terminal inner images | with Part 1: fp32 median -5.77%, fp64 -3.29%, fp128 -1.37% (re-plan) |
| 6 | Per-proof Rice parameter | estimate, on the schedules of `main`: -57 to -378 B on fp32 rows, -900 to -1,022 B on fp64, -480 to -651 B on fp128 (static). The `z` payloads of eight measured proofs of `main`, encoded again with the header: 218 to 265 B shorter on each of three fp64 payloads, one byte longer on five fp32 and fp128 payloads (re-encoded). Proofs of the new protocol: to be measured |

The parts add up less than their sum, because Parts 1, 2 and 5 draw on the
same gap between a matrix's collision bound and the next table threshold.

Parts 2 and 5 rest on security arguments that no one has reviewed. A schedule
MUST NOT select `256/9`, `1543/100` or a nonzero `inner_image_drop_bits`
until maintainers accept the review lists of those parts. Parts 1, 4 and 6
do not depend on that review. Part 3 does not depend on it where the fold has
the geometry of today's Euclidean route, which maintainers confirm in the PR
of Part 3; at every other geometry it waits for items 3 and 10 of the Part 2
list ([Part 3](#part-3-euclidean-pricing-of-infinity-norm-folds)).

The fp128 rows gain least. Their terminal sits 4.8 to 5.0 bits of squared
norm above the largest ladder key at which the next lower rank is secure
(ladder-derived), and Parts 1 and 2 together recover at most about 3 bits.
See [Where the bytes are](#where-the-bytes-are).

## Intent

### Goal

Lower the serialized proof size of the catalog rows, with these limits: no
row's `proof_bytes` rises (Invariant 4), no security target changes, and no
part adds a hardness assumption.

The parts introduce the following. Names that do not exist on `main` are
proposals.

**Part 1, SIS tables on a finer ladder.** The Euclidean table gets eight keys
in each octave of the squared collision norm, in place of one, over the range
of bounds that schedules use. The infinity-norm table gets its role-A bounds
on a quarter-octave ladder of response differences, in every octave from
`2^3` to `2^33`. `sis_l2_table_key_for_collision_sq` and
`ceil_supported_linf_bound` round up to the next key of the finer ladder, and
both read *effective rows*, which are monotone in the bound.

**Part 2, extraction constant.** The planner policy gains a value that selects
the constant of `role_a_collision_l2_sq_for_response_bound`
(`crates/akita-params/src/sis/norm_bound.rs`): `64` as today, `256/9`, or, on
folds with at most eight challenge coordinates, `1543/100`.

**Part 3, Euclidean pricing of infinity-norm folds.** A fold whose response is
bounded only coordinate by coordinate MAY use the operator-norm-filtered
challenge family, and the planner MAY then price its A matrix on the Euclidean
table against the bound that the coordinate bound implies.
`InnerCommitSecurityRoute` gains a variant for this, `L2FromLinf`. On a
coefficient-packing fold the challenge family is the filtered family of the
challenge subring, selected by the route through one resolver.

**Part 4, stride gadget.** The opening parameters of a fold whose A matrix is
priced from the coordinate bound gain a public integer `top_stride`, the
weight `g` of the highest fold-response digit. `g = b^(digits-1)` is today's
gadget.

**Part 5, truncated terminal inner images.** The predecessor of the terminal
sends the top `W - d_t` bits of every coefficient of every sent inner image,
where `W` is the bit length of the modulus. The terminal response gains a
short *carry* payload in one of the two modes, and the verifier accepts the A
check up to a bounded residual. The terminal schedule gains
`inner_image_drop_bits` (the value `d_t`; zero selects today's protocol) and
`inner_image_last_block` (`Recomputed` or `Sent`).

**Part 6, per-proof Rice parameter.** The terminal `z` payload starts with one
byte that names the Rice parameter of that proof. The verifier accepts only
the parameter that gives the shortest payload for the decoded `z`. The
planner counts `z` at the parameter of the window that gives the smallest
estimate.

### Invariants

1. **Off means today's algebra on common inputs, under a new protocol
   domain.** The *off state* is: the constant `64` on every fold, no fold on
   the `L2FromLinf` route, `top_stride = b^(digits-1)` on every group, and
   `inner_image_drop_bits = 0`. This invariant is the one statement of
   compatibility with `main`. Other sections refer to it and do not restate
   it.

   *Same algebra on common admissible inputs.* Fix a schedule that `main`
   and the new code both admit with the same algebraic parameters: ring
   dimensions, ranks, widths, table keys, bases, digit counts, challenge
   families and caps. Fix the same inputs, and script the challenge values
   and the nonce attempts. In the off state the prover and the verifier MUST
   then compute the folded witnesses, responses, commitments, bounds,
   weights and norm checks of `main`, and the message bodies of `main` apart
   from the encodings of the last row below. The new code differs from
   `main` in these places on purpose, and in no other:

   | Difference | Part | Relative to `main` |
   |---|---|---|
   | Key selection | 1 | a bound rounds up to the next key of the finer ladder. A matrix that the planner sizes again can get a key that `main` does not have |
   | Explicit-rank predicate | 1 | a stored rank is admitted by the effective row at that rank ([explicit-rank admission](#effective-rows)). `main` reads the generated row |
   | Terminal cap policy | 4 | a fresh infinity-route terminal takes the smallest key that covers `8 omega tau_T`, in place of the half-target rule ([The terminal](#the-terminal)) |
   | Signed endpoint | 6 | an uncapped terminal accepts the coordinate `-32,768` at every Rice parameter. `main` rejects it at parameter 0 ([Wire format](#wire-format)) |
   | Adaptive Rice admission | 6 | a `z` is admitted when its shortest encoding over the window fits the budget. `main` admits only at the scheduled parameter |
   | Encodings | 2, 4, 5, 6 | the header byte and the Rice parameter of the `z` body; `z_payload_bytes`, one larger; in the descriptor the mode bytes of Part 5, `top_stride` and the modeled cap of Part 4 and the constant tag of Part 2; the table digests; the version constants |

   The sets of admitted responses are therefore not equal, and this
   invariant does not claim that they are. It requires containment: every
   `z` that `main` admits for a schedule MUST be admitted for the same
   schedule in the off state. The new code admits further vectors. An
   example on the terminal of `fp32_dense_recursive` at 20 variables (8,192
   coordinates, cap 1,981, scheduled parameter 8, budget 12,288 B): the
   vector with every coordinate `+512` takes 13,312 B at parameter 8, which
   `main` rejects, and 12,288 B at parameter 9, which with the header is the
   new budget of 12,289 B (census,
   [`rice_parameter_check.py`](evidence/tier1-proof-size-optimizations/rice_parameter_check.py)).

   Each implementation PR keeps three tests in the off state. The
   *equivalence test* runs over every catalog schedule of the base commit
   that the new code admits with unchanged algebraic parameters. It replays
   scripted challenges and nonce attempts through a test transcript and
   compares each derived quantity and each message body with a fixture
   generated at the base commit, apart from the encodings of the table. The
   *containment test* checks, on every terminal shape of the catalog, that
   a response at the largest length `main` admits is admitted, and that the
   example above is admitted here and rejected by the rule of `main`. The
   *event test* compares the transcript event sequence (the site and length
   of every message) with that of the base commit apart from the sites of
   the table.

   *New domain.* The prover and verifier bind the instance descriptor, the
   table digests and the protocol tag before the first challenge
   (`bind_instance`). The challenge values and the proof bytes therefore
   differ from those of `main` once any part lands, also in the off state.
   Under the new domain the prover and verifier MUST produce matching
   transcript events, each wire-format PR replaces the known-answer vectors,
   and the verifier MUST reject a descriptor or a proof of the previous
   version. The known-answer vectors of the new domain are separate from the
   three tests above, which script their challenges.
2. **One bound for the verifier and for sizing.** Each bound that Module-SIS
   sizing reads MUST be the value the verifier enforces: the caps `S` and
   `R` (or `R_inf`) of Part 5 and their sum `J`, the stride `g` of Part 4,
   and the coordinate bound of Part 3. One function derives each of them from
   the schedule, and the planner, the schedule audit, the prover and the
   verifier all call that function. This is the rule of `AGENTS.md` against
   separate certification and pricing bounds.
3. **The tables only gain keys, and lookups read effective rows.** Every key
   of today's tables is a key of the new tables, and its generated row stays
   bit for bit. The generated infinity-norm rows of `main` are not monotone
   (a width rises with the bound in 1,780 cells, census). Monotonicity is
   therefore a property of the *effective rows* that the lookup reads
   ([Effective rows](#effective-rows)), not of the generated rows. An
   effective row never has a smaller width than its generated row, and on the
   Euclidean table the two are equal. A lookup under Part 1 therefore never
   returns a higher rank than today's lookup, and on the 924 matrices of the
   catalog the effective rows alone change no rank (census). A rank that a
   schedule stores is checked by
   [explicit-rank admission](#effective-rows) and not by the lookup.
4. **No row gets longer.** `proof_bytes` here is the estimate that the
   generator recomputes for a schedule under the code of the PR. For every
   row, matched by `(family, logical_key)`, the catalog of the PR's base
   commit fixes a byte limit, and a regenerated catalog MUST show
   `proof_bytes <= limit` on every row.
   [Keeping the previous schedule](#keeping-the-previous-schedule) holds the
   one definition of the limit, of its allowance for the header byte of
   Part 6, of the migrated schedule and of the choice between it and the
   planner's schedule. Maintainers have no override of the limit. A
   regeneration that cannot meet it on some row fails, and the PR changes
   the code until it does.

   The planner's order does not give this by itself. The planner returns the
   candidate with the smallest objective, and `proof_bytes` is not the first
   component of the objective: the setup capacities and the exact score rank
   before it. In the prototype's stride re-plan four rows grow. One of them
   has half the first direct setup capacity of its schedule on `main`, which
   the objective prefers. Three have the same capacity and a larger exact
   score in the printed terms. Why the search returned them is unresolved
   until a complete objective trace or a migrated candidate shows it
   ([Performance](#performance)). The generator therefore builds two
   candidates for every row, the migrated schedule of the base commit and
   the planner's schedule.
5. **Verifier no-panic.** Every new decoding path rejects malformed input
   with `AkitaError` or `SerializationError`. The verifier checks every
   length against a scheduled budget before it allocates, bounds every unary
   run by a scheduled cap, and uses checked arithmetic for every new norm,
   shift and product. The schedule audit rejects a schedule outside the
   domain of [Preconditions](#preconditions) before any proof is read. See
   [`docs/verifier-contract.md`](../docs/verifier-contract.md).
6. **One encoding per accepted proof.** A truncated coefficient is a fixed
   `W - d_t` bits, padding bits are zero, the carry payload of an accepted
   proof is unique, and the Rice parameter of an accepted `z` payload is
   unique.
7. **Completeness.** The *baseline* of a truncated terminal is the same
   schedule under the new code, with the `z` admission of Part 6 and every
   other check, and with only the residual gate of Part 5 disabled. Part 5
   does not change the checks on `z`. The failure rate of the baseline
   therefore does not change. The baseline differs from `main` only as Invariant 1
   lists. An honest terminal attempt that passes the baseline MUST pass the
   gate on the folded residual with probability at least `1 - 10^-3`. In
   the model the gate fails on 13 of 100,000 trials on the Euclidean route,
   each with residuals sampled directly and uniformly (model). The model
   has no population of proofs. The rate on
   real proofs is to be measured, one observation per independently seeded
   proof, and the acceptance criterion uses the same `10^-3` target. A
   rejected attempt is retried by the existing fold-response nonce search.
   The gates imply the carry caps and the carry byte budget, which
   therefore add no failure of their own.
   `FOLD_RESPONSE_ATTEMPTS` does not change. Part 4 keeps, on each modelling
   path, the per-attempt failure target that the path uses today.
8. **Transcript.** The dither of Part 5 is one challenge message at its own
   site and its own zero-cost plan entry, squeezed directly before the
   truncated inner images are absorbed. The truncated inner images are
   absorbed at the site that the full inner images have today, and in the
   `Recomputed` mode the digest at the site of today's digest. The carry
   payload is absorbed at its own site after the `z` payload, and no
   challenge depends on it. With `inner_image_drop_bits = 0` none of the new
   events exists.
9. **Invertible challenge.** In the `Recomputed` mode of Part 5 the schedule
   audit rejects a terminal whose challenge family has an even number of
   coefficients equal to `+1` or `-1`. The verifier also rejects a last fold
   challenge with an even number of odd coefficients.

### Non-Goals

- **Inner images of nonterminal folds.** They are not sent; the outer
  commitment binds them.
- **The `e` blocks.** They stay at full width because the consistency check
  on them is an exact equation.
- **A different entropy code for `z`.** After Part 6 the Rice code is at most
  342 bytes above the entropy of the response model (model). See
  [Alternatives](#alternatives-considered).
- **A second range check for the top digit.** Part 4 gets the same bound from
  the range check that exists.
- **Column counts per block that are not powers of two.** That changes the
  block geometry, the opening-point indexing and the sumcheck domains, and
  needs its own spec.
- **A spectral gate on the terminal response.** A bound on the response
  through its autocorrelation fails for an honest witness that is
  concentrated on one pair of roots of `X^d + 1`, whatever the challenges
  are.
- **Removing the infinity-norm table.** The outer and opening matrices and
  the wide early folds of fp32 still need it.
- **Changes to the SIS estimator or to any security target.** Part 1 adds
  rows that the existing estimator produces.

## Evaluation

### Acceptance Criteria

Each part is accepted on its own. A PR compares a regenerated catalog with
the catalog of its base commit row by row, on `(family, logical_key)`.

Part 1:

- [ ] Every key of today's tables is a key of the new tables with a
  bit-identical generated row.
- [ ] A test pins the key lists: for the Euclidean table the 287 keys of
  fp32 and the 336 keys of fp64 and of fp128, and for each of the 17 role-A
  cells the count and the SHA-256 of
  [`table-structure-output.txt`](evidence/tier1-proof-size-optimizations/table-structure-output.txt).
- [ ] Both lookups read effective rows. A test asserts that, at every rank,
  the effective width does not rise with the key, that it is at least the
  generated width, that it equals the suffix maximum of the generated
  widths, and that it equals the generated width on the Euclidean table.
  The test does not assert monotonicity in the rank, which the
  infinity-norm table does not have. On a fixture of the table of `main`
  it pins the count of entries whose effective width falls at the next
  rank (13 on fp32, 27 on fp64, none on fp128, none on the Euclidean
  table). On the regenerated tables it pins the counts that the PR
  reports (to be measured).
- [ ] The explicit-rank admission of [Effective rows](#effective-rows) is
  one function, used by the constructors, the rebuild of a stored schedule
  and the schedule audit. The fixture of that section (fp32, ring
  dimension 128, key 260046724) passes in the table test and in the
  explicit-rank test.
- [ ] The five fixtures of [Matrix admission](#matrix-admission) pass in
  the audit, in the rebuild and in the migration.
- [ ] A test of the Euclidean lookup covers the lower end of the dense
  interval (the keys next to `2^32`) on every profile. On fp64 and fp128
  it covers the keys next to `2^68` and a bound above `2^68`, which is
  priced on the power-of-two keys. On fp32 it covers the largest key,
  `key(63, 7)`, and a bound above it, where the lookup returns `None`. For
  each profile it covers a ring dimension and a rank that the table does
  not have, where the lookup returns `None`.
- [ ] `crates/akita-pcs/tests/golden_proof_digests.rs` is run and its
  fixtures are updated in the PR. The rule holds for every later PR that
  changes the bytes of a bound instance.
- [ ] `sis_role_cells` and `ceil_supported_linf_bound` cover the new
  infinity-norm bounds, the tests that pin power-of-two keys and the number
  of cells are updated, and the table digests change.
- [ ] On the 924 A matrices of the catalog of `72d0519a4`, the effective
  rows alone change no rank.

Part 2:

- [ ] Maintainers have accepted, in writing in this spec, the items that
  the [review list](#review-list) requires for a constant, and its record
  lists every combination that the shipped policy admits, before the
  allowed-constant mask contains that constant.
- [ ] A test asserts the collision bound under each tag against its
  formula. The schedule audit recomputes the bound from the stored tag and
  rejects a tag outside the allowed set.
- [ ] The tests of [Policy and selection](#policy-and-selection) pass, and
  the byte fixtures and rejections of the policy fields in
  [Serialized layouts](#serialized-layouts).
- [ ] The PR reports prover time and the number of nonce attempts at each
  grinding site.

Part 3:

- [ ] In the PR that adds the route (policy tag 1), a round trip passes on
  a schedule with a fold on the `L2FromLinf` route at the geometry of
  today's Euclidean route. In the PR that sets policy tag 2, round trips
  pass on a coefficient-packing fold on the route, on a fold at absolute
  level 0, on one at absolute level 1, and on a fold with several chunks.
- [ ] The schedule audit rejects that route on a fold whose challenge family
  is not operator-norm filtered, and at a geometry that the policy tag does
  not admit ([Honest caps and selection](#honest-caps-and-selection)).
  Under tag 1 it rejects the route on every packing fold.
- [ ] The tests of the [commitment contract](#commitment-contract) pass,
  with the byte fixtures of version 5 of the commit-phase parameters
  ([Serialized layouts](#serialized-layouts)).
- [ ] The descriptor bytes of the route are pinned by a known-answer test,
  and a proof made under the preceding `PROTOCOL_VERSION` is rejected.
- [ ] The PR reports the re-plan with the route on, for the three constants
  (to be measured), and the verifier time and recursion cycles of the
  filtered draw. The route is accepted under the rule of
  [Measurements every PR reports](#measurements-every-pr-reports).
- [ ] The policy tag for every geometry is set only after maintainers accept
  items 3 and 10 of the Part 2 review list.

Part 4:

- [ ] A round trip passes on a schedule with a stride below `b^(digits-1)`,
  and a recursive verification of such a proof passes.
- [ ] The differential tests of
  [Encoding and consumers](#encoding-and-consumers) pass, including the
  agreement of the backend decomposition with the reference of
  [`stride_gadget_check.py`](evidence/tier1-proof-size-optimizations/stride_gadget_check.py)
  on every stride of a small parameter set.
- [ ] The function that derives the stride returns an error for a cap that
  `L` digits do not cover, and the audit rejects a stride of zero, a stride
  above `b^(L-1)`, and a stride where the stride is off.
- [ ] The audit checks the stored stride and the stored modeled cap as
  [The cap](#the-cap) states, without running the response model, and the
  byte fixtures of the opening parameters pass
  ([Serialized layouts](#serialized-layouts)).
- [ ] The tests of [Stride selection](#stride-selection) pass. They cover
  the nonterminal selection order across constant, route and stride.
- [ ] The tests of [The terminal](#the-terminal) pass, at the targets
  32,767, 32,768, 65,534 and 65,535.
- [ ] The digit moments of the response model are computed as
  [Digit moments](#digit-moments) states. At `g = b^(L-1)` they equal the
  moments of `main` on every fold of the catalog, and the small example of
  that section is pinned.
- [ ] The measured acceptance rate meets the rule of
  [Measurements every PR reports](#measurements-every-pr-reports), with the
  populations, the sample size and the rule on a miss that it states.
- [ ] The PR reports the rows of the prototype's stride re-plan again, with
  every audit on, and explains each difference; and, for every
  infinity-route matrix, the rank at the stride's exact bound next to the
  rank at its key (the 5% rule of Part 1).

Part 5:

- [ ] Maintainers have accepted, in writing in this spec, every item of the
  [review list of Part 5](#binding-argument), and its record lists every
  combination that the shipped value of `inner_image_modes` admits. The
  second PR of Part 5 does not merge before that.
- [ ] A round trip passes on at least one fp32, one fp64 and one fp128
  Euclidean-route schedule and one infinity-route schedule with `d_t > 0`,
  covering both carry variants and the `Sent` mode.
- [ ] Negative tests, none of which panics: a carry or wrap coefficient above
  its segment's cap; a unary run above a segment's quotient cap; a nonzero
  padding bit in the truncated images or in the carry payload; a trailing
  byte; a carry payload longer than its budget; the boundary cases of
  [Gates](#gates); a residual coefficient above `R_inf`; a last block whose
  digest differs; a last fold challenge with an even number of odd
  coefficients; the reserved mode bytes; and a schedule outside each
  precondition.
- [ ] The boundary tests of [Arithmetic](#arithmetic) pass for each field
  and each carry variant the field admits, and the carry vectors at both
  cap endpoints encode within the budget. Every row of the boundary matrix
  of that section gives its stated result, and the tests keep the four
  results of [Preconditions](#preconditions) apart: a drop count where the
  arithmetic passes and the table has no key is rejected by the schedule
  audit and is not a round-trip case.
- [ ] `sis_occurrences`, the catalog security report, the schedule audit and
  every rebuild of a stored schedule read the pricing width and the pricing
  bound of a truncated terminal. The audit fixture of
  [Pricing](#pricing-width-and-bound) passes on each route, with the bound
  of that route.
- [ ] The event sequence and the challenge bytes of one fixed proof are
  pinned on each field in each of the three modes, and a test vector fixes
  the dither bits for one schedule.
- [ ] The grinding plan has the dither entry at its place, the planner cost
  counts it at zero, and a plan with the entry under another kind or with a
  nonzero field is rejected.
- [ ] The completeness rule of [Gates](#gates) holds on its population and
  with its eligible observation: for every (field, route, mode, carry
  variant) that the catalog selects, the one-sided 95% Clopper–Pearson
  upper bound on the failure rate of the gate on `f` is at most `10^-3`,
  and no proof exhausts `FOLD_RESPONSE_ATTEMPTS`.
- [ ] The terminal search of [Planner rule](#planner-rule) is one function.
  Its restricted fixture and its complete fixture pass. The audit
  reconstructs the stored route, rank, constant, drop count and mode from
  the schedule and rejects a stored tuple that the search does not admit.
- [ ] The policy field `inner_image_modes` is 0 in the first PR of Part 5,
  and a schedule with a nonzero drop count is rejected from every source
  under that value.

Part 6:

- [ ] The tests of [Wire format](#wire-format) pass, including the signed
  endpoints of each route, and the schedule audit rejects `k_s > 61`. The
  containment test of Invariant 1 passes.
- [ ] Over at least 20 proofs with distinct witness seeds per mode, on the
  five measured modes and `onehot_fp128`, the `z` payload is never longer
  than under the scheduled parameter plus the header byte. The PR reports
  the mean change, the unpadded bit counts, the schedule identity and that
  each proof verified.
- [ ] The PR reports, per mode, on how many of those proofs the canonical
  parameter differs from the minimizer of the response model. If it differs
  on none, maintainers choose in the PR between the header and
  Alternative 1.
- [ ] The PR reports the estimate change of every row of the regenerated
  catalog next to the static figures of
  [Budget and planner](#budget-and-planner), and explains each difference.

All parts:

- [ ] The CI preflight of `AGENTS.md` and the three Clippy configurations
  pass.
- [ ] The PR is atomic in the sense of
  [What every PR contains](#what-every-pr-contains), and passes the drift
  job, the base-limit check and the workspace test pass at its head commit.
- [ ] Every row of the base catalog is present and within its byte limit
  (Invariant 4). The PR lists every row where the planner's schedule was
  not written, and every row whose migrated schedule failed the audit or
  the limit
  ([Keeping the previous schedule](#keeping-the-previous-schedule)). The
  tests of that section pass.
- [ ] The three off-state tests of Invariant 1 pass on the populations that
  the invariant names.
- [ ] Verifier time, prover time and recursion-verifier cycles are measured
  as [Measurements every PR reports](#measurements-every-pr-reports) says.
  A regression above 2% on any case blocks the PR until maintainers accept
  it in the PR.
- [ ] The version constants advance as the table of
  [What every PR contains](#what-every-pr-contains) says, the versioned tags
  come from the one function of that section, and the known-answer tests of
  [Serialized layouts](#serialized-layouts) pass.
- [ ] Each part that the catalog selects shows at least one positive size
  result, or a recorded maintainer decision.

The profile workloads use fixed seeds
(`crates/akita-pcs/examples/profile/workload/single_group.rs`). The proofs
counted above MUST come from distinct witness seeds. The first implementation
PR that needs them therefore adds a seed input to the profile example.

### Testing Strategy

Existing tests that must keep passing: the workspace test pass of
[`.github/workflows/full-tests.yml`](../.github/workflows/full-tests.yml), in
particular the terminal round-trip and tamper tests, the Golomb-Rice tests in
`crates/akita-params/src/golomb_rice.rs`, the schedule audit of
`akita-schedules`, the grinding-plan tests of
`crates/akita-params/src/transcript_grinding/tests.rs`, and the SIS table
tests of `akita-params`. Tests that pin a value this spec changes (the
power-of-two keys, the cell count, `PROTOCOL_VERSION = 8`) change in the PR
that changes the value.

New tests:

- Part 1: the key-list and effective-row tests of the acceptance criteria;
  the explicit-rank fixture in the table test and in the explicit-rank
  test; the fixtures of [Matrix admission](#matrix-admission); a test of
  both ladder key functions against their definitions on both sides of
  every multiplier; the boundary between the dense interval and the
  power-of-two keys on fp64 and fp128, and the last key on fp32; the
  lookup's `None` cases, per profile; a round trip of the total-dimension
  storage against the per-cell rows, if the PR adopts that storage.
- Part 2: the formula test, the audit test and the tests of
  [Policy and selection](#policy-and-selection).
- Part 3: the route round trips of each policy tag, the audit rejections,
  the descriptor bytes, the resolver's family for each `(s, route)` pair on
  the terminal dispatch and on the nonterminal dispatch, and the tests of
  the commitment contract.
- Part 4: an exhaustive small-parameter test of coverage, diameter and
  decomposition; the feasibility error; the differential tests; the tests
  of [Stride selection](#stride-selection), of [The cap](#the-cap) and of
  [The terminal](#the-terminal); the digit moments.
- Part 5: a unit test of the inverse modulo `2^w` against a product check on
  every challenge family of the catalog; a property test that the verifier's
  recovery of the last block equals the prover's truncation on random inner
  images, for both carry variants, including coefficients in the top `Delta`
  values below `q` and all-zero blocks; the round-trip, negative, boundary
  and transcript tests; a schedule audit test for each precondition and
  for each of the four results of [Preconditions](#preconditions); the
  explicit-rank constructor on a rank above the minimum and on a rank that
  the table does not admit while a lower one is admitted; the two fixtures
  of the terminal search; the pricing audit fixture of each route.
- Part 6: a unit test of the canonical parameter against a direct search,
  with ties; the wire-format tests, with the endpoint `-32,768` on an
  uncapped Euclidean terminal; the containment test of Invariant 1.
- Serialization: the known-answer tests and byte fixtures of
  [Serialized layouts](#serialized-layouts).
- Execution: the generator tests of
  [Keeping the previous schedule](#keeping-the-previous-schedule).
- Off state: the equivalence, containment and event tests of Invariant 1.

Feature combinations: the three Clippy configurations of `AGENTS.md`. No
part adds a Cargo feature.

### Performance

#### Proof size

The planner of `main`, with a prototype of the pricing of Parts 1, 2, 4 and
5, re-planned all 126 catalog rows under twelve settings. Each cell is the
change of `proof_bytes`, the estimate, against the catalog of `main`: mean /
median / best row. All figures are re-plan figures.

| Variant | fp32 (20 rows) | fp64 (18 rows) | fp128 (88 rows) | Rows that grew |
|---|---|---|---|---|
| Part 1, 4 keys per octave | 0 / 0 / 0 | -0.52% / -0.33% / -3.43% | -0.03% / 0 / -2.23% | 0 |
| Part 1, 8 keys per octave | 0 / 0 / 0 | -0.54% / -0.33% / -3.43% | -0.16% / 0 / -2.23% | 0 |
| Part 1, 16 keys per octave | 0 / 0 / 0 | -0.54% / -0.33% / -3.43% | -0.20% / 0 / -3.20% | 0 |
| Part 1 (4 keys) + `256/9` | -2.76% / -3.23% / -5.49% | -3.09% / -2.94% / -3.67% | -0.58% / 0 / -6.47% | 0 |
| Part 1 + `256/9` | -2.76% / -3.23% / -5.49% | -3.32% / -3.00% / -4.94% | -0.58% / 0 / -6.47% | 0 |
| Part 1 (16 keys) + `256/9` | -2.76% / -3.23% / -5.49% | -3.41% / -3.20% / -4.94% | -0.58% / 0 / -6.47% | 0 |
| Part 1 + Part 5 | -4.56% / -5.77% / -7.17% | -3.29% / -3.29% / -6.46% | -1.34% / -1.37% / -3.38% | 0 |
| Part 1 + Part 4 | -4.60% / -0.55% / -64.80% | -0.79% / -0.71% / -3.43% | -1.24% / -0.02% / -59.30% | 1 fp32, 3 fp128 |
| Parts 1, 4, 5 | -9.17% / -6.61% / -66.85% | -3.55% / -3.65% / -6.46% | -2.42% / -1.44% / -59.83% | 1 fp128 |
| Parts 1, 4, 5 + `256/9` | -10.95% / -8.68% / -67.49% | -6.68% / -6.50% / -7.96% | -2.89% / -2.01% / -59.92% | 1 fp128 |
| the same + `1543/100` on the terminal | -10.92% / -8.68% / -67.37% | -7.35% / -7.17% / -8.69% | -3.08% / -2.23% / -60.01% | 1 fp128 |
| Parts 1, 4, 5 + `1543/100` everywhere | -11.75% / -9.64% / -68.15% | -9.18% / -9.28% / -11.89% | -3.15% / -2.23% / -60.01% | 1 fp128 |

Rows without a key count use the eighth-octave Euclidean ladder. The last
row is an experimental comparison, not a result the design reaches and not
a bound on what it reaches: Part 2 allows `1543/100` only on folds with
`F <= 8`, and 144 of the 264 Euclidean-route fold matrices of that re-plan
have more than eight blocks (104 of 194 on fp128, 20 of 32 on fp32, 20 of
38 on fp64). `F` is at least the block count of one matrix, which puts all
144 above `F = 8`.

How to read the table:

- **The rows without Part 2 or Part 5 need no new security argument.** Parts
  1 and 4 alone give the row "Part 1 + Part 4".
- **The means of fp32 and fp128 are dominated by three rows.** Four rows
  end today in an infinity-route terminal of 22 to 58 blocks. The three
  largest savers are `fp32_dense_recursive` at 20 and 24 variables and
  `fp128_dense_recursive` at 20 variables: with the stride gadget they lose
  54 KB to 135 KB. Two of them get a deeper schedule; the 20-variable fp32
  row keeps three levels
  ([Part 4](#part-4-stride-gadget-for-the-fold-response)). The fourth row,
  `fp32_dense_recursive` at 22 variables, loses 5,932 B. The medians
  describe the other rows.
- **Rows that grow.** Four rows grow by 1 B to 2,942 B under Parts 1 and 4
  (`ladder8-stride`). Once Part 5 is on, one row grows,
  `fp128_onehot_recursive_multi_chunk_w2r3`: by 1,954 B under Parts 1, 4
  and 5 (`ladder8-trunc-stride`), by 1,794 B with `256/9`
  (`ladder8-trunc-stride-c256`), and by 1,634 B in the two variants with
  `1543/100` (`ladder8-trunc-stride-c256-t1543` and
  `ladder8-trunc-stride-c1543`). Part 4 gives the printed objective terms
  of the four. Under Invariant 4 such a schedule is above its byte limit.
  The generator then writes the migrated schedule when that schedule
  passes the audit and the limit, and the regeneration fails when it does
  not ([Keeping the previous schedule](#keeping-the-previous-schedule)). A
  regenerated catalog therefore has no growing row. Whether the migrated
  schedule of each of these rows passes is to be measured.
- **fp64 terminals move.** Under `1543/100` on the terminal the planner puts
  all 18 fp64 terminals at ring dimension 128 with rank 3, in place of ring
  dimension 64 with rank 8.

What the prototype leaves out, so that these figures are not yet the
design's figures:

- It does not implement Parts 3 and 6.
- It prices on the unrestricted eighth-octave Euclidean ladder and on
  today's infinity-norm keys. The quarter-octave infinity ladder of Part 1
  is not in it.
- It does not truncate infinity-route terminals. A static calculation on
  the existing schedules, at the current key of each terminal, gives a
  saving of 28 B to 31,964 B there on 9 of the 11 shapes, which cover 10 of
  the 12 rows: 2,916, 28 (two rows), 188, 284, 13,692, 31,964, 8,316, 668
  and 1,004 B, and nothing on two shapes (static, current-key). It is not a
  re-plan, and it does not raise the key as the terminal search of Part 5
  can. On a Euclidean-route terminal the prototype does compute the key
  from the bound with the residual.
- It applies the stride without the selection order of Part 4. On an
  infinity-route fold whose modeled cap selected the digit count, it
  prices the matrix at the smaller of the ordinary bound and the stride
  bound, and no candidate keeps the ordinary gadget there. It does not
  apply the stored-cap and frozen-commitment rules. It rounds the stride
  bound to today's infinity-norm keys, and it turns off every comparison
  of the schedule audit that goes through `audit_bound`.
- It does not price the grinding bits that `1543/100` adds, the dither
  entry, or the per-matrix constant tag.
- For the variants with Part 5 the bytes are the planner's schedule with
  the saving that the formulas of Part 5 give at the planned terminal rank,
  applied after planning (`replan/apply_truncation.py`). The script
  computes at the planned rank and at the planned constant. Over the five
  catalogs with Part 5 it truncates 581 rows with a Euclidean-route
  terminal, and on each it asserts that a search over every rank from 1 to
  20 gives the same choice. It leaves the other 49 rows, which have an
  infinity-route terminal, untruncated, and it does not search the
  constant. The inputs and the result of each row
  are checked in (`replan/truncation-rows-<variant>.tsv`). The carry is
  priced by the estimate of Part 5. Inside the planner the prototype tests
  carry eligibility with an approximation of `theta` by its bit length;
  the script applies the exact preconditions.

The evidence README lists every difference.

The three byte quantities, on the 114 Euclidean-route terminals, which all
have 16,384 coordinates. The parser maximum counts `z` at its budget:
24,576 B on 110 of them and 22,528 B on the four fp32 terminals of rank 7
with 7 blocks. It is a scheduled upper bound, and this spec does not show
that a valid proof reaches it. The estimate counts 21,238 to 22,644 B on
fp32, the budget on fp64 and 23,490 to 23,833 B on fp128: the catalog
counts the formula on 96 of the 114 terminals and the budget on the 18 of
fp64 (census). On eight proofs of
`main` the measured `z` payload is 2,386 to 3,903 B below the budget. Each
payload is below the estimate of the same payload in its own schedule: by
1,953 to 1,971 B on the three fp32 proofs, by 2,386 to 2,488 B on the three
fp64 proofs and by 2,256 to 2,282 B on the two fp128 proofs (measured,
`byte-quantities-output.txt`). These are figures for eight fixed schedules
of `72d0519a4`. They say nothing about the gap after a part of this spec
lands, which is to be measured.

#### Part 6

On the eight measured proofs of `main`, the canonical parameter of the
decoded `z` payload is one above the scheduled parameter on the three fp64
proofs. Re-encoded with the header byte, those payloads are 218, 260 and
265 B shorter. It equals the scheduled parameter on the three fp32 and two
fp128 proofs, whose payloads are one byte longer (re-encoded,
`replan/rice-measured.txt`). These are payloads of proofs of `main`
written again under the new format. The size of a proof generated under
the new protocol domain is to be measured. The response model predicted
287 to 386 B on fp64 after the header byte (model). The estimate of every
Euclidean-route row falls by 57 to 1,022 B
([Budget and planner](#budget-and-planner), static). That figure is
computed on the fixed schedules of `72d0519a4`. It is not a re-plan, and
it is not a reduction on top of the combined re-plan of the table above.

#### Time

No part has an implementation. Prover time, verifier time and recursion
cycles are to be measured. Expected direction: Part 5 adds one challenge
squeeze, bit unpacking, an inverse modulo `2^w` and arithmetic modulo `2^w`
on `n d` coefficients to the terminal check; Part 6 adds one pass over `z`;
Part 3 replaces a plain challenge draw by a filtered one on the folds that
use it, where about one candidate in three is rejected at `s = 64` and one in
five at `s = 128` (model); Part 4 adds a division by the stride per response
coordinate in the prover; Part 2 with `1543/100` adds `F + 1` grinding bits
on the folds that use it; Part 1 changes sizes only. A re-planned schedule
can have a different number of fold levels (20 of 88 fp128 rows in the
combined re-plan), which changes prover and verifier time in either
direction. The acceptance criteria require the measurements.

### Risks

1. **The binding argument of Part 5 is a sketch.** It reduces the truncated
   check to today's check on a wider matrix. No one has reviewed it. If the
   review finds that the wider matrix needs a larger collision bound, `d_t`
   falls by about half a bit for each factor of two in that bound.
2. **The extraction argument of Part 2 is unreviewed.** This spec checked its
   arithmetic only. Parts 1, 4, 5 and 6 do not depend on it, and Part 3
   depends on it only beyond today's Euclidean-route geometry. Without it
   the result is the row "Parts 1, 4, 5" of the performance table in place
   of the row below it: the fp64 median is -3.65% in place of -6.50%. The
   choice of Part 5 on each terminal shape, at `64` and at `256/9`
   (ladder-derived):

   | Terminal shape | At `64` | At `256/9` |
   |---|---|---|
   | fp128, rank 4, 6 blocks | rank 4, `d_t = 8`, 988 B | rank 4, `d_t = 9`, 1,148 B |
   | fp128, rank 4, 7 blocks | rank 4, `d_t = 8`, 1,244 B | rank 4, `d_t = 9`, 1,436 B |
   | fp32, rank 7, 7 blocks | rank 7, `d_t = 7`, 4,252 B | rank 7, `d_t = 8`, 4,924 B |
   | fp32, rank 8, 5 blocks | rank 8, `d_t = 9`, 4,092 B | rank 7, `d_t = 8`, 5,180 B |
   | fp64, rank 8, 5 blocks | rank 8, `d_t = 8`, 1,724 B | rank 8, `d_t = 9`, 1,980 B |
   | fp64, rank 8, 6 blocks | rank 8, `d_t = 8`, 2,236 B | rank 8, `d_t = 9`, 2,556 B |

   On five shapes the constant buys one more dropped bit. On the 5-block
   fp32 terminal it buys a lower rank with one bit less.
3. **The re-plan figures come from a prototype.** The prototype changes the
   planner's pricing only. It does not produce proofs, and
   [Performance](#performance) lists what it leaves out. The three rows that
   lose 54 KB to 135 KB depend on the stride pricing alone, with the stride
   forced and the audit comparisons off. The PR of Part 4 reports those rows
   again under the design.
4. **Recursion cost.** Part 5 adds arithmetic modulo `2^w`, bit unpacking and
   a dither squeeze to the verifier, and Part 3 adds filtered challenge draws
   on early folds. Neither cost is measured.
5. **Part 4 touches every consumer of the power-of-`b` gadget.** The list
   under [Part 4](#part-4-stride-gadget-for-the-fold-response) may be
   incomplete. The differential tests at `g = b^(L-1)` against `main` catch
   a consumer that the list misses only if a test exercises it.
6. **The honest residual of Part 5 is fixed before the nonce search.** If the
   block residuals of one proof are unusually large, every attempt of that
   proof sees them. Given the residuals, the mean of `||f||^2` over the
   challenges is `kappa sum_b ||r_b||^2`. Over uniform residuals that
   conditional mean varies, and the cap `R` is 14.1 to 17.1 of its standard
   deviations above its mean on the ten Euclidean cases. On the two
   infinity-route cases the variance of a coefficient of `f` has a relative
   standard deviation of 0.0241 and 0.0105 over the residuals (model). The
   figures bound how far the residuals of one proof move the mean of
   `||f||^2`. They do not bound the failure rate of one proof's attempts,
   which also depends on the spread of `||f||^2` over the challenges. The
   measurement of the acceptance criteria is over independently seeded
   proofs for this reason.
7. **The gate on `f` fails more often than its name suggested.** In the
   model it fails on 13 of 100,000 trials on the Euclidean route, below the
   `10^-3` target of Invariant 7 with a margin of less than a factor of ten.
   If the measurement on real proofs exceeds the target, the part does not
   pass as specified. The cap `R` then has to be widened, which raises
   `J = S + R` and can lower `d_t`, and the PR reports the new figures.
8. **Part 3 may select nothing at the allowed settings.** On the checked-in
   schedules the route lowers no rank at `64` or `256/9` without a stride
   (ladder-derived). Its gain depends on the planner building candidates
   with the filtered family and the stride together, which no re-plan has
   tried.
9. **Keeping the previous schedule adds a generator input and a migration
   path.** A bug in the migration would silently keep an old schedule. The
   full audit of the migrated schedule, the byte limit, the base-limit
   check of CI against the merge base and the fixed-point check are the
   guards. The limit has no
   override. A planner change that lengthens a row whose migrated schedule
   no longer passes the audit therefore stops the regeneration.

### Verification status

What was checked, and how.
[`check_outputs.py`](evidence/tier1-proof-size-optimizations/check_outputs.py)
runs every script below and compares its output with the saved file:

- **Census and exact pricing.** `sizing_census.py` reads all 924 A matrices
  of the catalog, asserts that each rank is the table's minimum, and records
  for each matrix its block count and the fold-challenge count `F` of its
  fold. `exact_pricing.py` prices every matrix under each part and derives
  the figures of the Notation, Part 3 and Part 5 sections. Its docstring
  names the data behind each section. Sections 1, 2 and 7 read the
  eighth-octave table of the ladder, and the exact-bound columns of section 1
  read estimator rows at the exact bounds. Section 3 reads the infinity-norm
  table of `main` at the current key of each terminal, which makes it a
  static calculation. Section 4 reads the eighth-octave table for the
  Euclidean price and estimator rows for the infinity-route rank at a stride.
  Section 5 reads estimator rows for the folds and the table of `main` for
  the terminals. Sections 4 and 5 sample a stride only on the nonterminal
  folds that can carry one, and they size a direct terminal from its
  scheduled cap. A sampled stride shows an opportunity at that stride. It
  does not show that the fold is eligible under the modeled cap and the
  frozen-commitment rules of the design. Section 6 computes the four
  results of [Preconditions](#preconditions): (a) and (b) are integer
  arithmetic, and (c) and (d) read the ladder of Part 1 for a Euclidean
  terminal and the infinity-norm table of `main` for an infinity-route
  terminal.
- **Table structure.** `table_structure_check.py` checks the counts on the
  generated rows, the effective rows and their fixtures, the explicit-rank
  fixture, the total-dimension pairs, the two ladders, the precision, the
  rounding loss and the key counts of the Euclidean ladder, and the
  rounding loss of the infinity ladder on the interval that Part 1 states.
  It derives the role-A key
  lists from a port of `derive_inner_coeff_linf_bounds` that it checks
  against the generated table.
- **Byte quantities.** `byte_quantities.py` computes the budget, the
  estimate and the Part 6 estimate for every terminal of the census. It
  pairs each of the eight measured payloads with the row of its own
  schedule, asserts that the budget, the coordinate count and the scheduled
  parameter of that row equal the measurement's, and compares the payload
  with that row's estimate.
- **Planner re-plans.** Twelve re-plans of all 126 rows with the prototype
  patch. With every switch off, the 126 score lines that the patched
  planner printed (`replan/score-main.txt`) equal the 126 rows of the
  catalog of `main` as a multiset of four fields: setup capacity, setup
  field elements, fold levels and `proof_bytes`
  (`replan/objective_terms.py`). A score line carries no row key. The check
  therefore does not pair a line with its row, and it does not compare the
  work term. The re-planned artifacts themselves are not checked in, only
  their catalogs and, for the five variants with Part 5, the per-row
  truncation inputs and results. `replan/apply_truncation.py --check`
  recomputes every saving from those inputs: 581 rows with a
  Euclidean-route terminal, truncated and compared with the search over
  every rank, and 49 rows with an infinity-route terminal, left as they
  are. The run time of a re-plan was not recorded by a script.
- **Part 2 arithmetic.** `extraction_constants_check.py` checks the
  inequalities, the gains of 1.170 and 2.052 bits and the nonce lengths of
  the grinding example. It does not check the extraction argument.
- **Part 4.** `stride_gadget_check.py` checks coverage, diameter and
  decomposition exhaustively on 364 triples of base, digits and stride,
  the identity of the decomposition with the ordinary one at the ordinary
  stride, and the digit table of the example of
  [Digit moments](#digit-moments).
- **Part 5.** `truncation_model.py` checks, on twelve cases: the residual
  range and the boundary inputs; the integer identity; the caps; the
  recovery of the last block for both carry variants; that every other wrap
  within the cap is rejected, for every difference up to `2 Q_cap`; the
  payload within the per-segment budget; and the gate on `f`. The gate
  fails on 13 of 100,000 residual trials over the ten Euclidean cases and
  on none of 6,000 over the two infinity-route cases. A residual trial
  samples uniform residuals directly. The six arithmetic trials of a case
  share one set of inner images and one dither, and the 300 response
  trials of a Euclidean case share one witness, drawn from a rounded
  Gaussian, and one set of residuals; both vary only the challenges. The
  residual and response trials of a Euclidean case take their challenges
  from a filtered pool of 1,500 draws per family, accepted by a
  floating-point predicate. The trials of an infinity-route case, the
  arithmetic trials and the zero-image trials draw unfiltered challenges.
  None of these is a population of proofs ([Gates](#gates)).
- **Part 6.** `rice_parameter_check.py` checks the rule at 80 sampled
  values and uniqueness on 52 sampled responses, that the integer rule
  at the model variance is the census minimizer on all 114 Euclidean-route
  terminals, and the admission example of Invariant 1. Eight proofs of
  `main` were measured, and their decoded payloads were re-encoded.
- **Reproduction.** The saved outputs are tied to `72d0519a4`.
  `check_outputs.py --root DIR` reads the artifacts, the catalog and the
  SIS tables of the tree `DIR`, so that the check still runs against the
  pinned base after a part lands. It also asserts 41 summary lines that the
  spec quotes and that the scripts only print.

What was not checked:

- The security arguments of Parts 2 and 5. Their review lists state what a
  maintainer security review must settle.
- Any proof under any part. No part is implemented in the prover or the
  verifier.
- Part 3 in a re-plan, the quarter-octave infinity ladder in a re-plan, and
  the infinity-route case of Part 5 in a re-plan.
- The terminal search over the constant and over the grinding bytes: the
  scripts fix the constant in turn and compare terminal payload bytes.
- The nonterminal selection order of Part 4, the stored modeled cap and
  the frozen-commitment rules: the static stride figures are sampled
  opportunities.
- The rank of a direct terminal at its cap bound `8 omega tau_T` on the
  ladder of Part 1. The estimator rows of this spec do not cover those
  bounds.
- Which comparison of the planner's search differs on the three fp128 rows
  that grow under the prototype's stride pricing. The cause is unresolved.
- The pairing of each score line with its catalog row, and the work term of
  the objective, in the comparison with `main`.
- The migration of a previous schedule, the generator's order over
  producers and consumers, and the base-limit check.
- Time, memory and recursion cost.

## Design

### Architecture

#### Notation

| Symbol | Meaning |
|---|---|
| `q = 2^W - theta` | The modulus. `(W, theta)` is `(32, 99)`, `(64, 59)` or `(128, 0x6A23801F)` |
| `d`, `d_A` | Ring dimension of the A matrix; the ring is `Z_q[X]/(X^d + 1)`. `d_A` is the same value, written so where a second dimension is in play |
| `s` | Dimension of the ring in which a fold draws its challenges. `s = d_A` except on a coefficient-packing fold, where `s` divides `d_A` and the challenge `c(Y)` acts on the matrix ring as `c(X^(d_A/s))` |
| `n`, `m` | Rank and width (columns) of the A matrix |
| `B` | Number of live blocks of the terminal; `last = B - 1` |
| `F` | Number of fold challenges of one fold: the sum over its groups of `num_polynomials * live_blocks` (`fold_challenge_runs`, `crates/akita-params/src/transcript_grinding/plan.rs`). The terminal has `F = B` |
| `s_b`, `t_b = A s_b` | Witness block `b` and its inner image, `n` ring elements |
| `c_b` | Fold challenge of block `b` |
| `kappa`, `omega` | `count_pm1 + 4 count_pm2` and `count_pm1 + 2 count_pm2`: the squared Euclidean norm and the L1 norm of a challenge |
| `Gamma` | Operator-norm threshold of a filtered challenge family in its draw ring: 18 for `(31, 11)` at `s = 64`, 13 for `(31, 0)` at `s = 128` |
| `z = sum_b c_b s_b` | The fold response |
| `S` | `response_l2_sq_cap`, the verifier's bound on the squared Euclidean norm of `z` on the Euclidean route |
| `R`, `R_inf` | Part 5: the verifier's bound on the squared Euclidean norm of the folded residual `f`, or on its largest coefficient |
| `J = S + R` | Part 5: the bound that prices the widened terminal matrix |
| `C` | The extraction constant: `64`, `256/9` or `1543/100` |
| `E(N, S, k)` | The planner's estimate of a `z` payload of `N` coordinates at Rice parameter `k`: `floor((N (k + 1) + ((2 isqrt(N S)) >> k) + 7) / 8)` (`golomb_rice_l2_planner_payload_bytes`) |
| `center_N(x)` | The representative of `x` modulo `N` in `(-N/2, N/2]` |
| `round(x / D)` | `floor((x + D/2) / D)`, with the floor toward minus infinity |
| `isqrt(x)`, `isqrt_ceil(x)` | The largest integer whose square is at most `x`, and the smallest whose square is at least `x` |

Products of ring elements are in `Z[X]/(X^d + 1)` unless a modulus is named.
A decimal value written with `≈` is an approximation; every rule of this
spec is stated on integers, and the integer rule is authoritative.

An A matrix is on one of three routes:

- **Euclidean route** (`InnerCommitSecurityRoute::L2`). The matrix is priced
  on the Euclidean table against `C Gamma^2 S`, and the verifier checks
  `||z||_2^2 <= S`.
- **Infinity route** (`InnerCommitSecurityRoute::Linf`). The matrix is priced
  on the infinity-norm table against a bound on the largest coordinate of a
  collision. The verifier checks the digit range of `z` on a nonterminal
  fold, and a cap on every coordinate of `z` on a direct terminal.
- **`L2FromLinf` route** (Part 3). The verifier checks what it checks on the
  infinity route, and the matrix is priced on the Euclidean table against
  the bound that those checks imply.

The byte quantities *parser maximum*, *estimate* and *measured size* are
defined at the top of this spec.

#### Where the bytes are

The terminal response is 55% to 74% of `proof_bytes` on the Euclidean-route
rows when `z` is counted at its byte budget, and 55% to 72% when `z` is
counted as the catalog counts it (census). It has three payloads. The table
gives one line for each terminal shape of the 114 Euclidean-route rows; `n`
is the rank of the A matrix.

| Profile | Rows | `d`, `n`, blocks | `z` budget | `z` estimate | `t` bytes | `e` bytes | `proof_bytes` |
|---|---|---|---|---|---|---|---|
| fp128 | 80 | 64, 4, 6 | 24,576 | 23,490 to 23,538 | 20,480 | 5,120 | 68,084 to 89,822 |
| fp128 | 1 | 64, 4, 7 | 24,576 | 23,833 | 24,576 | 6,144 | 82,002 |
| fp32 | 11 | 128, 8, 5 | 24,576 | 22,644 | 16,384 | 2,048 | 60,856 to 73,231 |
| fp32 | 4 | 128, 7, 7 | 22,528 | 21,238 | 21,504 | 3,072 | 69,557 to 75,676 |
| fp64 | 15 | 64, 8, 5 | 24,576 | 24,576 | 16,384 | 2,048 | 68,341 to 78,136 |
| fp64 | 3 | 64, 8, 6 | 24,576 | 24,576 | 20,480 | 2,560 | 66,513 to 77,009 |

The `z` estimate column is what the catalog counts: the smaller of the budget
and the formula `E` at the scheduled parameter. That is `E` on 96 of the 114
terminals. On the 18 fp64 terminals `E` is above the budget (24,578 to 24,822
B), and there the catalog counts the budget (census). The other 12 rows have
infinity-route terminals; four of them have 22 to 58 blocks and a `t` section
of 98 KB to 263 KB.

What a change that keeps the protocol's structure can reach in each payload:

- **`z`.** The Rice code is already within 168 to 342 bytes of the entropy of
  the response model on fp128 and fp32, and within 217 to 242 bytes on fp64
  once the parameter is right (model). Part 6 collects what is left. A
  shorter `z` needs a smaller response or fewer coordinates, which is a
  different fold shape.
- **`e`.** The consistency check on the `e` blocks is an exact equation and
  needs every bit.
- **`t`.** It is `(B - 1) n d W` bits: full-width field elements. Two things
  can shrink it: a lower rank `n`, and fewer bits per coefficient (Part 5).

Both ways of shrinking `t` draw on one quantity: the gap between the
collision bound that the terminal must tolerate and the largest bound at
which the table still certifies the rank. The numbers, in bits of squared
norm, read from the eighth-octave ladder (ladder-derived; the true
thresholds lie up to one eighth of a bit above the ladder keys):

| Profile | Largest ladder key at rank `n` | Largest ladder key at rank `n - 1` | Terminal bound at `C = 64` | Above the key of rank `n - 1` |
|---|---|---|---|---|
| fp128, `n = 4` | 46.375 | 40.125 | 44.95 to 45.14 | 4.82 to 5.01 |
| fp32, `n = 8` | 46.375 | 43.375 | 43.48 | 0.11 |
| fp32, `n = 7` | 43.375 | 40.125 | 41.89 | 1.77 |
| fp64, `n = 8` | 46.375 | 43.375 | 45.51 to 45.62 | 2.14 to 2.25 |

What the parts add to that gap. A finer ladder recovers rounding loss: on the
378 Euclidean-route matrices of the catalog the power-of-two key is 0.315
bits above the bound on average and 0.996 bits at most, and the eighth-octave
key is 0.051 bits above on average. Part 1 thus recovers 0.264 bits on
average (census). The constant `256/9` gives 1.17 bits and `1543/100` gives
2.05 bits (Part 2). That is enough for a rank step on fp32, where adjacent
ranks are 3 to 3.25 bits apart. It is not enough on fp128, where they are
6.25 bits apart and the terminal sits 4.8 bits above the next rank.

Truncation uses the same gap in the other direction: the residual of the
dropped bits adds to the collision bound, which limits `d_t` to the bits that
fit under the rank's largest bound. On the eighth-octave ladder that is 8 to
10 bits out of 128 on fp128, 8 or 9 out of 64 on fp64, and 6 to 9 out of 32
on fp32 (ladder-derived). The saving of Part 5, as a share of the `t` section
and of the three payloads together:

| Profile | At the terminal's rank | With a rank step | Share of the three payloads |
|---|---|---|---|
| fp128 | 4.8% to 6.6% of `t` (988 to 1,628 B) | none | 2.0% to 2.9% |
| fp64 | 10.5% to 12.5% of `t` (1,724 to 2,556 B) | none | 4.0% to 5.4% |
| fp32 | 19.8% to 25.0% of `t` (4,092 to 4,924 B) | 28.1% to 31.6% of `t` (5,180 to 6,044 B) | 9.0% to 12.8% |

The fp32 rank steps need a constant of Part 2: rank 8 to 7 on the 5-block
terminal at `256/9`, and rank 7 to 6 on the 7-block terminal at `1543/100`.

Parts 1, 2 and 5 together therefore take about 2% to 3% off the fp128
terminal response. A larger reduction there needs a change of structure:
fewer or narrower inner images, or a different commitment to them. Those are
outside this spec.

The figures above hold each schedule as it is on `main`. The planner is not
bound to that schedule. When a fold matrix becomes cheaper, the planner can
choose other digits, another block count or another number of fold levels,
and the row's bytes then change at every level. The re-plans under
[Performance](#performance) measure this, and they show more than the fixed
schedules do: the eighth-octave ladder changes the rank of no matrix of the
existing schedules at `C = 64`, yet a re-plan with it shrinks 22 fp128 rows
and 11 fp64 rows, by up to 2.2% and 3.4% (re-plan).

#### Part 1: SIS tables on a finer ladder

##### Euclidean table

On `main`, `sis_l2_table_key_for_collision_sq`
(`crates/akita-params/src/sis/l2_table.rs`) rounds the squared collision norm
up to a power of two. A bound just above a power of two is priced as if it
were twice as large.

Part 1 defines the ladder

```text
key(p, i) = ceil( 2^p * mult_i / 2^40 )     i in {0, ..., 7}
mult_i    = ceil( 2^(40 + i/8) )
          = 1099511627776, 1199025932246, 1307547050780, 1425890169699,
            1554944255988, 1695678735019, 1849150772654, 2016513216443
```

for `32 <= p < 68`, and `key(p, 0) = 2^p` alone for every other exponent
between those of `MIN_COLLISION_SQ_BUCKET` and `MAX_COLLISION_SQ_BUCKET`.
The lookup key of a bound is the smallest ladder key that is at least the
bound; a bound of zero or above the largest key has no key, as today. Every
key of today's table is on the ladder. The integer multipliers are the
definition: `(mult_i - 1)^8 < 2^(320 + i) <= mult_i^8`.

Two figures describe the precision of the integer ladder inside the dense
interval, and they differ
([`table-structure-output.txt`](evidence/tier1-proof-size-optimizations/table-structure-output.txt)):

- *Rounding loss.* The key of an integer bound exceeds the bound by at most
  one eighth of a bit plus `1.094 * 10^-12` bits of squared norm. The
  largest loss is at the bound `2^67 + 1`.
- *Key gap.* Two adjacent keys are at most one eighth of a bit plus
  `2.006 * 10^-10` bits apart. The largest gap is at `p = 32`, between the
  keys 4,683,695,048 and 5,107,605,668, where the `ceil` of the key
  function moves a key by the largest fraction.

The rounding loss is the quantity that prices a matrix. The key gap is the
larger of the two because a bound is an integer and lies at least one above
the key below it.

Outside the dense interval the ladder is the one of `main`: the powers of
two `2^1` to `2^31` below it and, on fp64 and fp128, `2^68` to `2^84` above
it. On those two profiles the largest dense key is `key(67, 7)`. A bound
above it and at most `2^68` takes the key `2^68`, and a larger bound takes
the next power of two.

The fp32 table of `main` ends at `2^63`, inside the interval. The fp32
ladder ends with the eight keys of exponent 63. Its largest key is
`key(63, 7) = 16,915,738,899,559,481,344`, about `2^63.875`, and a larger
bound has no key. The seven keys above `2^63` are bounds at which the fp32
table of `main` has no row.

A profile's table has 63 keys on fp32 today (`2^1` to `2^63`) and 84 on
fp64 and fp128. The ladder has 287 keys on fp32 (31 below the interval and
256 in the octaves 32 to 63) and 336 on fp64 and fp128 (31 below, 288 in
the octaves 32 to 67, and 17 from `2^68` to `2^84`) (census).

The dense interval `[2^32, 2^68)` contains every bound of the
Euclidean-route matrices of the catalog, which lie between `2^39.46` and
`2^49.34` at `C = 64` and down to `2^37.40` at `1543/100`. It contains every
Part 3 bound of the 258 matrices with `s` and `d_A` in `{64, 128}`, which
lie between `2^33.63` and `2^66.97` (census). It does not contain every
Part 3 bound of the geometries that policy tag 2 adds: on the 205
infinity-route matrices with ring dimension 256 or 512 the bounds lie
between `2^34.69` and `2^79.05`, and 5 of those matrices have a bound of
`2^68` or more at some constant. Such a bound is priced on the power-of-two
keys above the interval, with a loss of up to one bit. The 66
infinity-route matrices with a larger ring dimension have no Euclidean
cell, on `main` and after Part 1, and `L2FromLinf` is not a candidate for
them (census, section 7 of `exact-pricing-output.txt`). The PR that sets
tag 2 reports the bounds of its regenerated catalog. If a selected
`L2FromLinf` matrix is priced on a power-of-two key above `2^68`, that PR
extends the dense interval upward and regenerates the Euclidean rows.

Boundary tests of the lookup. On every profile: a bound of `2^32 - 1`,
`2^32` and `2^32 + 1` (keys `2^32`, `2^32` and `key(32, 1)`); a bound equal
to the largest key of the profile, and that bound plus one (`None`); and a
ring dimension without a cell (`None`). On fp64 and fp128: a bound equal to
`key(67, 7)`, and that bound plus one (key `2^68`); and a bound of
`2^68 + 1` (key `2^69`). On fp32: a bound of `2^63 + 1` (key `key(63, 1)`),
and a bound equal to `key(63, 7)`, which is the largest key.

A rounding step of one eighth of an octave loses at most 0.125 bits of
squared norm, up to the rounding of the integer multipliers. On the catalog
the eighth-octave key gives the same rank as the exact bound for every
Euclidean-route matrix at `C = 64` and at `1543/100`, and for every matrix
but one fp64 fold at `256/9` (exact). A quarter-octave ladder gives a higher
rank than the exact bound on 6 fp32 folds at `1543/100` and on 2 fp64 folds
at `256/9`, and one bit less truncation in Part 5 on three of the six
terminal shapes. See
[Alternatives](#alternatives-considered).

The ladder matters most where the planner chooses among schedules. Re-planned
with the eighth-octave ladder and nothing else, 22 of 88 fp128 rows and 11 of
18 fp64 rows get shorter, 10 and 5 of them with a different number of fold
levels, and no row gets longer. Re-planned with a quarter-octave ladder, 1
fp128 row and 11 fp64 rows get shorter (re-plan). The fp32 rows do not change
under either ladder alone. Every Euclidean key that a re-planned schedule
selects lies in `[2^32, 2^68)`.

The estimator produces the new rows with the command that produced today's
rows (`euclidean_width_table` in `crates/akita-sis-estimator/examples/`),
given the ladder keys as bounds. Because the estimator is deterministic, the
rows at powers of two do not change.

##### Infinity-norm table

The role-A keys of the infinity-norm table are collision bounds
`4 omega D`, where `D` is a *response difference*: the diameter of the
interval that an accepted response coordinate lies in. On `main`
`derive_inner_coeff_linf_bounds`
(`crates/akita-params/src/sis/coverage.rs`) takes `D = 2^k - 1` for the 20
exponents of `INNER_RESPONSE_DIFFERENCE_EXPONENTS`, which are the values that
a power-of-`b` gadget reaches, and adds the entries of
`Q128_MULTI_CHUNK_INNER_REFINEMENTS`. `ceil_supported_linf_bound` rounds a
bound up to the next registered one.

On the catalog these keys lose nothing at the bound of `main`: none of the
546 infinity-route A matrices has a lower rank at its exact bound, which is
the digit-based bound `4 omega (b^L - 1) h`, than at its key (exact). The
statement covers that bound only. The keys do lose when Part 4 moves a
response difference between two powers of the base, where the registry has
gaps of up to three octaves, and at the terminal bounds of Parts 4 and 5.
Part 1 therefore replaces the exponent list by a quarter-octave ladder of
response differences over every octave:

```text
D(p, i) = ceil( 2^p * mult_i / 2^40 ) - 1     p in {3, ..., 32},  i in {0, 2, 4, 6}
D_max   = 2^33 - 1 = MAX_INNER_RESPONSE_DIFFERENCE
```

That is 121 response differences, starting 7, 9, 11, 13, 15, 19, 22, 26, 31.
Since `D(p, 0) = 2^p - 1`, the list contains every difference of today's
registry. The generator of the keys is otherwise the function of `main`,
applied to this list in this order:

1. For each production challenge dimension `s` (64, 128, 256, 512, 1024,
   2048) that `inner_challenge_mass_supported` admits for the profile and
   ring dimension, take `4 omega_s D` for every `D` of the list, with
   `omega_s` the L1 norm of the production family at `s` (51, 31, 23, 19,
   16, 14).
2. At ring dimension 64, also take `4 * 53 * D`, for the filtered family
   `(31, 11)`.
3. On fp128, also take the entries of `Q128_MULTI_CHUNK_INNER_REFINEMENTS` of
   the ring dimension.
4. Drop every bound above the profile's maximum (268,435,455 on fp32,
   2,199,023,255,551 on fp64, 17,592,186,044,415 on fp128), then sort and
   remove duplicates.

The limit `MAX_INNER_RESPONSE_DIFFERENCE` applies to `D`, before the
multiplication by `4 omega`; the profile maximum applies after it.

The result is 5,839 role-A keys over the 17 supported cells of profile and
ring dimension, in place of 983 (model). Golden values, which the
implementation's tests MUST pin together with the count and the SHA-256 of
the list of every cell
([`table-structure-output.txt`](evidence/tier1-proof-size-optimizations/table-structure-output.txt)):

```text
fp32,  d = 128:  73 keys: 868, 1116, 1364, 1612, 1860, 2356, 2728, 3224, 3844,
                 4712, 5580, 6572, 7812, 9424, 11160, 13268, ...,
                 154624776, 183880840, 218672388, 260046724
fp128, d = 64:  245 keys: 1428, 1484, 1836, 1908, 2244, 2332, 2652, 2756, 3060,
                 3180, 3876, 4028, ...
```

Lookup behaviour does not change: `ceil_supported_linf_bound` returns `None`
for a bound of zero, for a ring dimension outside the role's coverage, and
for a bound above the largest key of the cell; otherwise it returns the
smallest key that is at least the bound. The outer and opening roles keep
their seven gadget anchors.

The implementation changes `INNER_RESPONSE_DIFFERENCE_EXPONENTS` into the
list above, generates the rows of the new keys with the
`infinity_width_table` command of `AGENTS.md`, and updates the table digest
and its provenance record. Two things on `main` pin the old key set and
change in the same PR: the key generator of the estimator example, which
accepts only a complete profile configuration, and the tests that assert the
key set and the count of `sis_role_cells`.

The rounding loss of a response difference `D` is `log2(D' / D)`, where `D'`
is the registered difference that `D` rounds up to. It is at most 0.25 bits
of the bound, which is 0.5 bits of squared norm, for every integer `D` from
6 to `D_max` (model, `table-structure-output.txt`; 6 is the smallest
difference of a stride gadget, at `b = 4`, two digits and `g = 1`). A
difference below 6 rounds up to 7, as on `main`, and can lose up to
`log2(7)` bits. Acceptance rule for a denser ladder: the PR of Part 4
reports, for every infinity-route matrix of the regenerated catalog, the
rank at the stride's exact bound next to the rank at its key. If more than
5% of them have a lower rank at the exact bound, the PR moves the list to
all eight multipliers and regenerates.

##### Effective rows

A generated row is the list of largest secure widths that the estimator
printed for one key, one entry per rank from 1 to `SIS_MAX_MODULE_RANK`
(20). The generated rows of the infinity-norm table of `main` are not
monotone: a width rises when the key rises in 1,780 cells, and falls when
the rank rises in 80 cells (census). Two examples from fp32 at ring
dimension 64: at rank 4 the table has width 8 at key 1,428 and width 11 at
the larger key 1,484; and at key 52,020 it has width 5 at rank 3 and width 0
at rank 4. The Euclidean rows have no such cell.

A width that is secure at a bound is secure at every smaller bound, because
a collision within the smaller bound is a collision within the larger one.
The lookup therefore reads *effective rows*:

```text
effective(key, rank) = max over registered keys k' >= key of raw(k', rank)
```

within one profile and ring dimension, rank by rank. An effective row is
monotone in the key at each rank: the width does not rise when the key
rises. It is not monotone in the rank. On 40 entries of today's
infinity-norm table the effective width at one rank is larger than at the
next rank: 13 on fp32, 27 on fp64 and none on fp128. The Euclidean table
has none (census). These are counts on the tables of `main`. The counts on
the regenerated tables are to be measured: the PR of Part 1 reports them,
pins the counts above on a fixture of the base table, and pins its own
counts on the regenerated file.

Two lookups read the effective rows, and they are different functions.

- *Minimum-rank search.* Take the smallest registered key that is at least
  the bound, then return the smallest rank whose effective width is at
  least the width asked for. This is the first-match rule of `main` on the
  effective row. It does not need monotonicity in the rank.
- *Explicit-rank admission.* For a rank `n'` that the caller gives, with
  the key taken in the same way:

  ```text
  admitted(key, n', pricing_width) :=
      1 <= n' <= SIS_MAX_MODULE_RANK  and  effective(key, n') >= pricing_width
  ```

  The pricing width is the input width `m`, or `m + n'` on a terminal with
  `d_t >= 1` ([Pricing width and bound](#pricing-width-and-bound)). The
  test reads the row of the given rank. It is not the test "the minimum
  rank is at most `n'`": because a row is not monotone in the rank, a rank
  above the minimum can be inadmissible.

The explicit-rank admission is one function. The explicit-rank
constructors, every rebuild of a stored schedule, the migration and the
schedule audit call it. The minimum-rank constructors keep the first-match
search.

Rules:

- The generated files hold the raw rows, and the raw rows of today's keys
  stay bit for bit. A test compares every old raw row with the new file.
- The effective rows are computed by one function when the table is loaded,
  and are not stored. A test checks, for every cell, that the effective
  width is at least the raw width, that it does not rise with the key, and
  that it equals the suffix maximum. Every raised cell is certified by the
  raw cell at the larger key that the maximum takes; the test records that
  key.
- Fixture for the two lookups, fp32 at ring dimension 128 and key
  260,046,724, where the effective widths at ranks 7 to 13 are 8, 0, 10,
  12, 14, 0 and 18. At width 8 the minimum-rank search returns 7, the
  explicit rank 8 is rejected and the explicit rank 9 is admitted. At width
  14 the search returns 11, the explicit rank 12 is rejected and the
  explicit rank 13 is admitted. The table test and the explicit-rank test
  both pin these values.
- On the Euclidean table the effective rows equal the raw rows, on `main`
  and by a test on the regenerated table.
- Regression fixtures, fp32 at ring dimension 64, raw to effective width:
  key 1,428 rank 4: 8 to 11; key 1,484 rank 4: 11 to 11; key 52,020 rank 4:
  0 to 7; key 54,060 rank 4: 7 to 7; key 104,244 rank 4: 0 to 7; key 104,244
  rank 8: 0 to 15.
- The effective rows raise 4,643 of the 21,100 cells of today's
  infinity-norm table (843 on fp32, 2,155 on fp64, 1,645 on fp128). On the
  catalog they change the rank of none of the 546 infinity-route matrices
  and none of the 378 Euclidean-route matrices (census). The PR of Part 1
  repeats this comparison of old and new lookups on every catalog matrix and
  on every pair of registered key and width, and lists every lookup that
  changes.

##### Matrix admission

This subsection is the one rule by which an A matrix of a schedule is
admitted. The schedule audit, every rebuild of a stored schedule, the
migration and `GroupOpenPhaseParams::admit` apply it. Parts 2 to 5 define
the bound of their route and refer here.

A matrix is *fresh* when the schedule that contains it sizes it: the planner
chooses its route, constant, key and rank for the one fold that consumes
it. A matrix is *frozen* when a commitment made under other parameters
fixed them before this schedule opens it. The frozen positions are the root
precommitted groups and the setup prefixes of the recursive levels
(`RootPrecommitted` and `RecursiveSetupPrefix` in
`crates/akita-schedules/src/traversal.rs`). The root final group, the
recursive final groups and the terminal are fresh: one schedule holds their
commit-phase parameters and their opening, and the planner sizes both.

A frozen matrix has a *producer*, the commitment, and one or more
*consumers*, the folds that open it: the root fold for a root precommitted
group, and the recursive fold of its level for a setup prefix. The
[commitment contract](#commitment-contract) lists what each holds. The
chunk count of a consumer is that of the consuming level, and the
decomposition parameters of the commitment and those of an opening are
separate values.

The audit recomputes the bound `beta` of the consuming fold from the
schedule and applies one row. The pricing width is `m`, or `m + n'` on a
terminal with `d_t >= 1`
([Pricing width and bound](#pricing-width-and-bound)).

| Matrix | Bound `beta` | Key rule | Rank rule |
|---|---|---|---|
| Fresh, Euclidean route | `ceil(C Gamma^2 S)`, or `ceil(C Gamma^2 J)` on a terminal with `d_t >= 1` | the stored key MUST equal the smallest ladder key that is at least `beta` | [explicit-rank admission](#effective-rows) at the stored key and the pricing width |
| Fresh, `L2FromLinf` | the same with `S = N Z_inf^2` ([The bound](#the-bound)) | as above | as above |
| Fresh, infinity route | nonterminal fold: `4 omega ((b^(L-1) - 1) + (b - 1) g) h`. Terminal: `8 omega tau_T`, or `8 omega max(tau_T, R_inf)` with `d_t >= 1` | as above, on the infinity-norm table | as above |
| Frozen, infinity route or `L2FromLinf` | the bound of the consuming fold on the stored route, with the stored constant and the consumer's chunk count, digit counts and family | `beta` MUST be at most the stored key. The stored key is kept and is not recomputed | explicit-rank admission at the stored key and the pricing width of the consuming fold |

Further rules for a frozen matrix:

- No consumer changes the stored route, key, rank or constant. On
  `L2FromLinf` the coordinate bound `Z_inf` of the consumer MUST be at most
  the stored `coeff_linf_cap`. The family and gadget conditions are those of
  the [commitment contract](#commitment-contract).
- A frozen commitment with constant tag 2 admits only a consuming fold with
  `F <= 8` ([Policy and selection](#policy-and-selection)), and the loss
  factor of that fold counts the tag. An opening that gives the fold
  `F = 9` is rejected as incompatible with the commitment.
- A commitment cannot be on the Euclidean route with a norm proof, as on
  `main`.

No terminal is frozen. The terminal of `main` is one scalar flat fold with
no preceding group (`derive_terminal` rejects any other shape,
`crates/akita-planner/src/schedule_params/suffix_dp/terminal.rs`), and the
frozen positions above are nonterminal. The audit rejects a terminal at a
frozen position. The terminal rows of the table are therefore always fresh:
`J` and `R_inf` never meet a frozen key, and the terminal search of Part 5
always derives the key from its candidate.

Fixtures, each run through the audit, the rebuild and the migration:

1. a frozen commitment whose consumer has a bound with a smaller ladder key
   than the stored key: admitted, and the stored key is unchanged;
2. two consumers of one frozen commitment with different chunk counts and
   digit counts: each bound is recomputed from the consumer's counts, one
   at most the key and admitted, one above it and rejected;
3. a hand-built terminal at a frozen position, with `d_t >= 1` and `J` (on
   the infinity route `8 omega max(tau_T, R_inf)`) above the frozen key:
   rejected as a frozen terminal; and a fresh terminal with `d_t >= 1`
   whose stored key is the key of `S`: rejected, because the key of `J`
   differs;
4. a frozen `L2FromLinf` commitment with tag 2, opened by a fold with
   `F = 8`, admitted, and by an opening that changes `F` to 9, rejected;
5. a fresh matrix whose stored key is one ladder step above the key of its
   bound: rejected.

##### Storing one row per total dimension

On the infinity-norm table the widths are a function of the total dimension
`rank * d`: for all 6,240 pairs of cells with ring dimensions `d` and `2d`
and ranks `2r` and `r`, the width at `(2d, r)` is `floor(width(d, 2r) / 2)`
(census). On the Euclidean table the same holds for the 2,397 of 9,240 pairs
in which neither width is at the estimator's search cap
`SIS_REQUIRED_MAX_WIDTH` (6,400,000,000,000). In the other 6,843 pairs one
width is at the cap, and halving a capped width does not give the capped
width of the larger ring (census).

The implementation SHOULD store the tables by total dimension, under this
rule:

- For each key and each total dimension, store the width at the smallest
  ring dimension that has a cell of that total dimension. The width at ring
  dimension `2^j` times larger is the stored width divided by `2^j`, rounded
  down.
- A cell whose derived width differs from its generated width is stored
  explicitly. On `main` those are exactly the cells of a pair that touches
  the search cap. A cell that the generator did not produce stays absent.
- The expansion MUST reproduce every raw row of today's tables and every
  freshly generated row bit for bit; a test checks all of them. The table
  digest is computed over the expanded raw rows; the storage form does not
  enter it.

Without this the generated source grows with the key count: the Euclidean
files are 407,427 B today and the infinity-norm files 317,123 B (census),
the Euclidean ladder has about four times the keys and the infinity-norm
ladder about six times. Stored by total dimension, a key has 60 distinct
total dimensions in place of 100 cells on the Euclidean table. The resulting
source and compiled sizes are to be measured; the PR of Part 1 reports both
with and without the compression, and maintainers choose in the PR.

##### What does not change

The estimator, its cost model, the security target, and the direction of
every lookup. A schedule audit that recomputes a key calls the same two
functions as the planner, under the rule of
[Matrix admission](#matrix-admission).

#### Part 2: extraction constant

##### Baseline

[`specs/selective-l2-fold-security-sizing.md`](selective-l2-fold-security-sizing.md)
bounds the collision that the weak-binding extractor returns on the Euclidean
route. The extractor compares two accepted weak openings. Each factor of two
in `8 Gamma sqrt(S)` has one source: the difference of two challenges, the
difference of two responses, and the sum of the two products that clear the
two denominators. The squared bound is `64 Gamma^2 S`
(`role_a_collision_l2_sq_for_response_bound`,
`crates/akita-params/src/sis/norm_bound.rs`).

##### Proposal

The setting is the one of the extraction contract in
[`specs/transcript-grinding.md`](transcript-grinding.md), section "Fold
extraction from accepting children": one fold, its prechallenge commitments
and its shared response nonce are fixed, every challenge of the fold except
one coordinate (one claim and block) is fixed, and each accepting child has
its own complete accepting subtree. Write `u = c - c'` and `v = z - z'` for
two such children that differ at that coordinate. Call the set of accepting
children that differ only at that coordinate a *line*, and call `v / u`
modulo `q` the *slope* of a pair. Two pairs `e = (u_e, v_e)` and
`f = (u_f, v_f)` with different slopes give the nonzero kernel vector
`D_ef = u_f v_e - u_e v_f` of the A matrix, provided the two pairs concern
the same commitment, group and coordinate. The baseline bounds `||D_ef||` by
the triangle inequality for one pair `e` and one pair `f`. The proposal
collects more points on each line and bounds the average of `||D_ef||^2`
over pairs, which is at least the smallest value.

The argument rests on three claims.

1. **Centering identity.** For vectors `a_1, ..., a_s`, the mean of
   `||a_j - a_k||^2` over unordered pairs is
   `k_s (mean ||a_j||^2 - ||mean a_j||^2)` with `k_s = 2s / (s - 1)`.
2. **Two lines with one slope each.** Suppose one line has `s` points, a
   second line has `t` points, the pairs within each line share a slope, and
   the two slopes differ. Average `||u_f v_e||^2` over pairs `e` of the first
   line and `f` of the second, at each root of `X^d + 1`, and apply claim 1
   with the operator bound `Gamma` and the response bound `Z = sqrt(S)`. The
   result is a nonzero collision with
   `||D_ef|| <= 2 sqrt(k_s k_t) Gamma Z`. At `s = t = 4` this is
   `(16/3) Gamma Z`, that is, `C = 256/9`.
3. **One line with two slopes.** If a line of `t >= 3` points has two
   different slopes, a weighted Cauchy-Binet bound on the minors of the
   matrix with rows `(1, c_i, z_i)` gives a nonzero collision of norm at most
   `I_t Gamma Z` with `I_t = sqrt(27 (t - 1) / (2 (t - 2)))`. `I_4 = 4.5`,
   and `I_t <= 4t / (t - 1)` for `t >= 4`. Hence claim 3 never gives a larger
   bound than claim 2 at the same number of points.

**Fewer extractor calls.** Collecting four points at every challenge
coordinate multiplies the extractor's work at every level of the transcript
tree. The proposal keeps two points everywhere except at the one coordinate
where the two openings disagree. There it asks for a third point only when
the first two responses are farther apart than `sqrt(3) Z`. Three vectors of
norm at most `Z` have squared pairwise distances that sum to at most `9 Z^2`.
Hence they are not all pairwise that far apart. The graph of far pairs on any
set of accepted responses is therefore triangle-free, and by Mantel's theorem
it has at most `floor(t^2 / 4)` edges on `t` vertices: at most half of the
ordered pairs drawn independently with replacement are far. A near pair is
combined with one fresh line of 49 points, which gives
`sqrt(k_49) (2 + sqrt(3)) ≈ 5.3326 <= 16/3`.

**Three slopes.** On a fold with `F <= 8` challenges, collecting three
different slopes at one coordinate and nine points per line gives
`max(I_9, (18/8) sqrt(3)) ≈ 3.928`, that is, `C ≈ 15.43`, stored as
`1543/100`. The extractor then tests up to `2^(F+1)` combinations, which
multiplies the knowledge error of that fold by `2^(F+1)`.

##### What was checked

Checked numerically by
[`extraction_constants_check.py`](evidence/tier1-proof-size-optimizations/extraction_constants_check.py)
(model): the centering identity, `2 sqrt(k_4 k_4) = 16/3`, `I_4 = 4.5`,
`I_t <= 4t / (t - 1)` for `t` up to 1000, the bound `9 Z^2` on three vectors,
the value 5.3326, and `max(I_9, (18/8) sqrt(3)) ≈ 3.928`. These are checks of
arithmetic. They do not establish the extractor.

##### Review list

The written proof that maintainers review MUST establish each of these. None
is established here. No schedule selects `256/9` or `1543/100` before
maintainers accept the items that the value needs: items 1 to 10 for
`256/9`, and all of them for `1543/100`.

1. The definition of a slope when `u` is not invertible, and the treatment of
   a line whose pairs have no common slope and no two different slopes.
2. For every comparison of two pairs: the common binding target, group and
   coordinate, the challenge domain, the fixed prefix (commitments, response
   nonce, every other challenge of the fold), and the complete accepting
   descendant tree of each child, as the extraction contract of
   `specs/transcript-grinding.md` states them for the pairwise extractor.
3. That every nonzero difference of two accepted challenges is a unit, for
   each admitted challenge family and for its embedding into the matrix ring
   on a coefficient-packing fold, or a complete treatment of the exceptions.
4. Claim 2, including that the average over pairs is taken over the
   extractor's own sampling distribution, that the points it uses are
   distinct, and that the pair it returns is nonzero.
5. The weight argument behind `I_t` in claim 3.
6. The near-pair procedure: its sampling distribution, what the extractor
   does when an extension fails to give an accepting child, its probability
   of success, and its cost.
7. The expected number of extractor calls, with its derivation. An earlier
   proposal stated 1.504 times the calls of the pairwise extractor. That
   figure is historical: this spec has no derivation of it and does not
   rely on it. The review accepts a figure only with its derivation. The
   derivation covers the whole tree: the product of the branching factors
   over every fold of a schedule, with the arity that this extractor needs
   at each coordinate, and an expected-cost argument for the adaptive calls.
   It separates the challenges that are fixed within the compared line from
   the later transcript groups whose messages change with that coordinate.
   It shows that the product meets the polynomial-time condition that
   `specs/transcript-grinding.md` states for tree extraction (section "Fold
   extraction from accepting children"), for every schedule depth and every
   `F` that a schedule may select.
8. The knowledge error over the complete transcript tree. The extractor asks
   for up to 49 accepting children at one coordinate and chooses its calls
   adaptively, and the accounting of `specs/transcript-grinding.md` prices a
   family of pairs. The accounting MUST be redone for this extractor,
   including the nonce trials of the response search, the later groups of a
   fold whose messages change with the coordinate, and the augmented
   response `(z, f)` of Part 5.
9. The grinding debit of the constant: the loss factor that the fold's
   proof-of-work entry carries for it. The proposal is no added loss for
   `256/9`. If the reviewed debit differs from the proposal, the function
   `extraction_loss_factor` below changes to the reviewed value in the PR
   that enables the constant, and the catalog is regenerated with it.
10. That the Euclidean collision bound holds at every fold geometry where a
    schedule may select the constant. The review states, for each constant
    tag and each policy tag of Part 3, the geometries and the challenge
    families that it admits, over this list: the root fold (level 0), fold
    levels 1 and 2, later levels, the terminal, several claims, several
    chunks, a fold whose groups use different routes or families, a group
    whose matrix a commitment froze
    ([commitment contract](#commitment-contract)), and coefficient-packing
    folds. Today's Euclidean route exists only at fold level 3 and above,
    with one claim and one chunk; Part 3 reaches the other geometries. On a
    packing fold with `s < d_A` the review covers two separate facts: the
    operator norm of an embedded challenge on the matrix ring equals its
    operator norm in the subring, and that norm is at most the threshold
    certified for the family at `s`. It need not equal the threshold.
11. For `1543/100`: the conditions under which the three-slope construction
    returns either consistent openings or a nonzero collision within the
    stated bound, all of them at once.
12. For `1543/100`: the factor `2^(F+1)`, with `F` as defined below, and
    that the fold's proof-of-work entry carries it as `F + 1` added bits.

The review approves combinations, not a constant alone. Its record lists
every supported combination of constant tag, route (Euclidean or
`L2FromLinf` with its policy tag), fold geometry of item 10 and, at a
terminal, truncation mode of Part 5. A schedule selects a constant only in
a combination that the record lists, and the allowed sets of the planner
policy encode exactly those combinations: the allowed-constant mask below,
the `l2_from_linf` tag of Part 3 and the field `inner_image_modes` of
Part 5.

##### Policy and selection

The constants have stable tags, which are never reused:

| Tag | Value `(num, den)` | Name |
|---|---|---|
| 0 | `(64, 1)` | `ExtractionConstant::Pairwise` |
| 1 | `(256, 9)` | `ExtractionConstant::FourPoint` |
| 2 | `(1543, 100)` | `ExtractionConstant::ThreeSlope` |

```text
collision_l2_sq = ceil( num * Gamma^2 * S / den )
```

computed with checked `u128` products; an overflow rejects the candidate.
`role_a_collision_l2_sq_for_response_bound` takes the constant as an
argument and is the only place that computes this bound.

Two things are kept apart:

- **The allowed set** is a field of the planner policy: one byte, the
  *allowed-constant mask*, with bit `i` set when tag `i` may be selected.
  The valid masks are 1 (`{0}`), 3 (`{0, 1}`) and 7 (`{0, 1, 2}`). Every
  other value is rejected where a policy is built or read, including a mask
  without bit 0 and a mask with a bit above 2. The policy digest absorbs
  the mask as a `u64`, zero-extended, like its other integer fields. The
  mask is 1 until maintainers accept the review items, then 3, then 7.
- **The selected value** belongs to one A matrix. The Euclidean route and the
  `L2FromLinf` route of `InnerCommitSecurityRoute` gain the field
  `extraction: ExtractionConstant`. The instance descriptor serializes it as
  one byte, the tag, as the last byte of the route's body
  ([Serialized layouts](#serialized-layouts)). The selection is thereby
  part of the trusted schedule bytes. The
  [version table](#what-every-pr-contains) lists the constants that
  advance.

One rule selects the constant, before and after every review:

- On a nonterminal matrix the planner takes, among the allowed tags that
  the matrix admits, the one with the smallest pair `(rank, tag)`. A larger
  tag is selected only where it gives a strictly lower rank. On equal ranks
  tag 0 wins. The rule is applied once for each route and each stride of
  the matrix, as step 2 of the
  [nonterminal selection order](#stride-selection).
- At a terminal the constant is one coordinate of the candidate of the
  terminal search ([Planner rule](#planner-rule) of Part 5), which compares
  bytes and breaks a tie toward the smaller tag.

A review does not change the rule. It adds a tag to the allowed set. A tag
that lowers no rank and shortens no terminal changes no byte of a schedule,
and it is not selected.

The schedule audit recomputes the bound from the stored tag and rejects a
schedule when the tag is not in the policy's allowed set, when the matrix
fails [Matrix admission](#matrix-admission), or when a rule below fails. It
does not reject a stored tag that is larger than the rule would select,
for the reason given for stored terminal candidates in Part 5.

`F` is the number of fold challenges of the fold that folds the matrix's
blocks, as `fold_challenge_runs` counts it: the sum over the fold's groups
of `num_polynomials * live_blocks`. It is a property of the fold. A fold
with several groups has one `F` and one proof-of-work entry, and the entry
protects every group against the smallest challenge set among them. The
terminal has `F = B`, which is 5 to 7 on the Euclidean-route terminals of
the catalog. The block count of one matrix is at most `F`. The census
records both, and the counts of this spec that concern tag 2 use `F`.
Of the nonterminal matrices of the catalog, 29, 38 and 200 (fp32, fp64,
fp128) have at most 8 blocks, and 28, 38 and 140 have `F <= 8` (census).

Tag 2 is admissible on a matrix only when its fold has `F <= 8`.

The loss factor of the fold's proof-of-work entry is one function:

```text
extraction_loss_factor(tags of the fold's matrices, F):
    F                  when no matrix of the fold has tag 2
    F * 2^(F + 1)      when one does; requires F <= 8
```

`GrindingRun::fold_challenge_work` takes the result as its `loss_factor`
and derives the target and the nonce width from it with the functions it
uses today (`ChallengeFieldOrder::grind_bits`, `pow_nonce_bits`). The
product uses a checked shift and a checked multiplication. The entry's
`challenge_set_bits` and the multiplicities of the fold's challenge-message
runs do not change. The validation of a run already recomputes the target
from the stored loss factor and set size; the schedule audit also
recomputes the loss factor from the descriptor's tags.

The [version table](#what-every-pr-contains) says when
`GRINDING_QUERY_POLICY_REVISION` advances for a constant.

Tests: a fold with `F = 8` and tag 2 is accepted and its entry has the loss
factor `8 * 2^9`; the same fold with `F = 9` is rejected by the planner and
by the audit; a fold of two groups with 4 and 5 challenges is rejected,
although each group has at most 8; a fold whose groups use two challenge
families is priced against the smaller set; a descriptor with tag 3 or with
a tag outside the allowed set is rejected; a schedule whose stored loss
factor does not match its tags is rejected; and a nonterminal matrix whose
rank is the same under tags 0 and 1, with both allowed, gets tag 0, and
gets tag 1 when its rank under tag 1 is lower.

Tag 2 adds `F + 1` grinding bits to the fold that carries it
([Performance](#performance)). The planner prices the grinding plan of
every candidate with the function of `main`
(`transcript_grinding_cost_for_planner_edge`). The wider nonce of that
fold is therefore in the bytes that the planner compares, on a nonterminal
fold and in the terminal search alike. Example (model,
`extraction_constants_check.py`): a terminal with `F = 5` and a challenge set of
128 bits has a target of 3 bits under tags 0 and 1 and of 9 bits under tag
2. With the 7 slack bits of `pow_nonce_bits` the nonce has 10 or 16 bits,
which is 2 or 3 bytes in its LEB128 encoding. Tag 2 costs that terminal
one byte, and it is selected there only when it saves more elsewhere. The
added search time of the prover is measured and reported by the PR
([Measurements every PR reports](#measurements-every-pr-reports)).

Both values are current-protocol policy on `main`, not an opt-in extension:
once selected they change the schedules that every prover and verifier use.

#### Part 3: Euclidean pricing of infinity-norm folds

##### The bound

On an infinity-route fold the verifier bounds every coordinate of the
response. Let `Z_inf` be that bound and `N` the number of coordinates of the
complete response `z`. Then `||z||_2^2 <= N Z_inf^2` with no further check,
and the Euclidean extraction bound applies with the implied cap
`S_implied = N Z_inf^2`:

```text
N           = m * d_A                                 m columns of the A matrix
Z_inf       = h * (b/2) * (S_low + g)                 nonterminal fold
Z_inf       = the scheduled coordinate cap            direct terminal
S_implied   = N * Z_inf^2
collision_l2_sq = ceil( num * Gamma^2 * S_implied / den )
```

`h` is the number of chunks, `b` the fold basis, and `S_low + g` the sum of
the gadget weights (Part 4; `(b^digits - 1) / (b - 1)` without a stride).
Because the response is the sum over the chunks, the chunk count enters
`Z_inf` once and does not enter `N`. A direct terminal has no transmitted
digits: its verifier checks every coordinate of `z` against the scheduled
cap while it decodes the payload (`decode_terminal_z_golomb_payload`,
`crates/akita-types/src/proof/tail_segments.rs`), and that cap is `Z_inf`.
`TerminalFoldParams::validate_terminal_linf_cap` is a different check: it
validates the cap as schedule metadata. The cap of a direct terminal
satisfies `1 <= Z_inf <= 32767` on both coordinate-capped routes
([The terminal](#the-terminal)). All products are checked `u128` products,
and an overflow rejects the candidate.

`Gamma` is the operator-norm threshold of the filtered family in the ring
where the fold draws its challenges: 18 at `s = 64`, 13 at `s = 128`. With
the unfiltered family, `Gamma` would be the L1 norm `omega` (31 to 53 at
these dimensions). On the catalog that prices every one of the 258
infinity-route matrices with `d` in `{64, 128}` at some rank of the ladder
and lowers the rank of none (ladder-derived). Part 3 therefore uses the
filtered families only.

##### The route

`InnerCommitSecurityRoute` gains a third variant:

```text
L2FromLinf {
    table_key:       SisL2TableKey,      // the Euclidean key of collision_l2_sq
    coeff_linf_cap:  u128,               // Z_inf
    extraction:      ExtractionConstant, // Part 2
}
```

It has no response cap and no norm-proof shape, because the verifier checks
no Euclidean norm on this route. On a nonterminal fold the verifier checks
the digit range as on the infinity route, and on a direct terminal the
coordinate cap. The descriptor serializes the variant under its own domain
string `akita-l2-from-linf-route-v1`;
[Serialized layouts](#serialized-layouts) gives the bytes, and the
[version table](#what-every-pr-contains) lists the constants that advance.

One constructor builds it,
`InnerCommitMatrixParams::try_new_l2_from_linf_with_min_rank`, and one
canonical function derives it from a candidate's geometry,
`l2_from_linf_inner_matrix` in `crates/akita-schedules/src/candidate.rs`,
next to `selective_l2_inner_matrix`. The planner and the schedule audit both
call that function. It does not call `selective_l2_inner_matrix` and does
not inherit its conditions (fold level 3 or later, one claim, one chunk,
fold basis at least 8, a response cap, a norm-proof shape). Its own
conditions are:

- the fold's draw dimension `s` has a filtered family
  (`selective_l2_challenge_config(s)` and
  `selective_l2_operator_norm_rejection(s, config)` both return a value;
  today `s` is 64 or 128);
- the policy admits the geometry (below);
- the Euclidean table has a key for the bound and a secure rank at the
  width.

The schedule audit recomputes `Z_inf` and `N` from the schedule and applies
[Matrix admission](#matrix-admission), fresh or frozen. On a fresh matrix
the stored `coeff_linf_cap` MUST equal the recomputed `Z_inf`. The audit
rejects the route on a fold whose challenge family is not the filtered
family of its draw dimension, and it rejects a terminal whose scheduled cap
differs from `coeff_linf_cap`.

##### Commitment contract

A commitment that exists before the opening (the root commitment and every
precommitted group) and the schedule that later opens it hold different
parts of an A matrix: `GroupCommitPhaseParams`
(`crates/akita-params/src/schedule/profiles.rs`) and `GroupOpeningPlan`
(`crates/akita-params/src/layout/params/precommitted.rs`). Parts 3 and 4
keep that split:

| Held by | Data |
|---|---|
| the frozen commitment | the matrix (profile, role, ring dimension, rank, width), its route, the table digest and the key of the route, and on `L2FromLinf` the coordinate cap and the extraction constant |
| the opening plan of each consuming schedule | the opening method, the bases, the digit counts, `top_stride`, the chunk count and the challenge family |

`GroupOpenPhaseParams::admit`, in the same file, is the one place that
joins them. It applies the frozen row of
[Matrix admission](#matrix-admission) to the consuming fold, and it
requires:

- on an infinity-route commitment, the unfiltered family and the ordinary
  gadget `g = b^(L-1)` ([The cap](#the-cap)), as today;
- on an `L2FromLinf` commitment, the filtered family of the consuming
  fold's draw dimension and the ordinary gadget. The bound uses the
  commitment's constant and the `Gamma` of the consuming fold's draw
  dimension;
- that the policy tag admits the geometry of the consuming fold.

One commitment therefore serves every schedule whose opening plan passes
the admission, and two such schedules may differ in their digit counts and
chunk counts.

On `main`, `admit` requires the infinity route for a precommitted matrix,
and the commitment codec (`GroupCommitPhaseParams::VERSION` is 4;
`crates/akita-types/src/proof/commitment.rs`) writes the infinity-norm
table key and has no encoding for another route. Under policy tag 1 that
stays true: the route is admitted at fold level 3 or later only, on
matrices that the schedule commits inside the proof, and no frozen
commitment is on `L2FromLinf`. The PR that sets tag 2 moves the
commit-phase parameters to version 5. Version 5 writes a route byte in
front of the inner matrix key: 0 for the infinity route, 1 for
`L2FromLinf`. It rejects every other byte. A commitment cannot carry the
Euclidean route with a norm proof, and version 5 has no byte for it.
[Serialized layouts](#serialized-layouts) gives the complete byte sequence.

Tests: the fixtures of [Matrix admission](#matrix-admission); an unfiltered
family on an `L2FromLinf` commitment, rejected; a stride below `b^(L-1)` on
a frozen commitment, rejected; a round trip of each route byte of version
5 against a byte fixture written by hand; and a route byte of 2, rejected.

##### The challenge family

The route selects the family, and nothing else does. A fold on the
`L2FromLinf` route draws from the filtered family of its draw dimension,
with the predicate, the stream and the checked-advice replay that
Euclidean-route folds use today:

| Draw dimension | Infinity route | `L2` and `L2FromLinf` routes |
|---|---|---|
| 64 | shell `(31, 10)`, no filter | shell `(31, 11)`, operator norm at most 18 |
| 128 | shell `(31, 0)`, no filter | shell `(31, 0)`, operator norm at most 13 |

At dimension 128 the two families have the same shell, and the shell does not
say whether a draw is filtered. The route does, and the descriptor binds the
route.

*Folds that draw in the matrix ring* (`EvaluationTrace` opening, `s = d_A`)
take the family as the Euclidean route does today. Such a fold exists only
at fold level 2 or later and with one chunk:
`fold_requires_coefficient_packing` (`crates/akita-params/src/schedule.rs`)
turns packing on at levels 0 and 1 and on every fold with several chunks.

Two dispatches choose the family on `main`, and both change. The terminal's
dispatch (`crates/akita-params/src/schedule.rs`) takes the filtered family
when `response_l2_sq_cap()` returns a value. An `L2FromLinf` terminal has
no response cap. The dispatch therefore reads the route instead: `L2` and
`L2FromLinf` take the filtered family, and the infinity route takes the
production family. The dispatch of a nonterminal fold
(`fold_challenge_family`,
`crates/akita-params/src/layout/params/precommitted.rs`) gains the same
case. Both call one predicate on the route.

*Coefficient-packing folds* draw `c(Y)` in a subring of dimension `s`, and
`c` acts on the matrix ring as `c(X^rho)` with `rho = d_A / s`. After a
permutation of coefficients, multiplication by `c(X^rho)` is `rho` copies of
multiplication by `c(Y)`. Hence the operator norm of `c(X^rho)` on the matrix
ring is the operator norm of `c` at dimension `s`. The filtered packing
construction is therefore:

- *Draw ring and shell.* The challenge subring of dimension `s`; the shell
  and the threshold of the table above at `s`. The embedding `Y = X^rho`
  does not change.
- *Threshold in the ambient space.* `Gamma = 18` or `13`, the threshold at
  `s`, used in the bound above with `N = m d_A`.
- *Stream, advice and grinding.* The draw goes through
  `FoldDraw::draw_fold_challenges` with the filtered family: the stream
  length is `FoldChallengeFamily::stream` of that family, checked advice
  replays the same predicate, and the fold's proof-of-work entry is priced
  against `FoldChallengeFamily::set_bits` of that family, which is the
  certified exponent of the filtered set.
- *Packing consistency relation.* The relation uses the challenge only as an
  element of the subring. Because a filtered challenge is still an element of
  the subring with a shell of the same form, the relation and its weights do
  not change. `CoefficientPackingChallenges::new` validates the challenge
  weights against the resolved family in place of the production shell.

On `main`, `FoldChallengeFamily::new`
(`crates/akita-challenges/src/fold_draw.rs`) rejects a rejection policy on a
packing domain, and the packing geometry stores the production shell. Part 3
changes that through one resolver in `fold_draw.rs`:

```text
enum PackingChallengeRoute { Linf, L2 }

FoldChallengeFamily::for_packing_route(s, route)
  Linf: SparseChallengeConfig::production_for_ring_dim(s), no rejection
  L2:   selective_l2_challenge_config(s) with
        selective_l2_operator_norm_rejection(s, config), both required
  a lookup that returns nothing is an error; there is no fallback
```

`crates/akita-params` converts a route to it in one place: `Linf` to `Linf`,
and both `L2` and `L2FromLinf` to `L2`. Every reader of a packing family
calls the resolver with the group's route.
The Galois collapsed-packing spec, which is proposed in its own PR, proposes
the same resolver for the Euclidean route on packing folds. There is one
implementation: the PR that lands first adds the resolver, and the other
uses it. Part 3 does not wait for that spec.

Part 3 is in the `PROTOCOL_VERSION` row of the
[version table](#what-every-pr-contains) for this reason. The
documentation of the constant on `main` says
that the fold draw absorbs no payload: the version alone binds the
operator-norm rejection constants and the meaning of the coefficient-packing
draw domain.

##### Honest caps and selection

The family enters the honest response model: at `s = 64` the filtered shell
has `omega = 53` and `kappa = 75` against 51 and 71. The planner therefore
builds an `L2FromLinf` candidate with the filtered family from the start:
the honest cap, the digit count, the stride of Part 4 and the grinding plan
are all computed with it, and then the route is priced. It does not swap
the family of a finished infinity-route candidate.

Eligibility:

- a matrix that a precommitted group has frozen keeps its route and family;
- a fold with several chunks is eligible, with `h` in `Z_inf`;
- a fold with several groups chooses per group, and its proof-of-work entry
  is priced against the smallest challenge set among the groups, as today;
- the terminal is eligible. With Part 5 on an `L2FromLinf` terminal the
  gates are the Euclidean ones with `S = S_implied`.

Selection among the routes of one nonterminal matrix is step 4 of the
[nonterminal selection order](#stride-selection). By that order
`L2FromLinf` is selected only where its rank is strictly lower than the
rank of both other routes. At a terminal the route is one coordinate of
the candidate of the terminal search ([Planner rule](#planner-rule) of
Part 5), which compares bytes and uses the same order of routes on a tie.

The planner policy gains the field `l2_from_linf`, which enters the policy
digest:

| Tag | Meaning |
|---|---|
| 0 | off: no matrix uses the route |
| 1 | the route is admitted at the geometry of today's Euclidean route: fold level 3 or later, one claim, one chunk, fold basis at least 8, and an `EvaluationTrace` opening, which draws in the matrix ring (`s = d_A`) |
| 2 | the route is admitted at every geometry |

Tag 1 uses the Euclidean bound of
[`specs/selective-l2-fold-security-sizing.md`](selective-l2-fold-security-sizing.md)
as it stands: that bound is stated for a response whose norm the verifier
certifies, and the coordinate checks certify `S_implied`. The PR of Part 3
states this application for maintainers to confirm, and it needs no item of
the Part 2 list. Tag 2 MUST NOT be set before
maintainers accept items 3 and 10 of the
[Part 2 review list](#review-list): that the bound holds at fold levels 0,
1 and 2, where level 0 is the root fold, with several claims, several
chunks and precommitted groups, and on a packing fold with `s < d_A` under
the embedding.

Tag 1 names the opening method, because `s = d_A` alone does not exclude a
coefficient-packing fold: the packing geometry accepts every `s` with
`extension_degree * s` dividing `d_A`
(`crates/akita-params/src/layout/subring_packing_geometry.rs`), which
includes `s = d_A` at extension degree one.

The first PR of Part 3 allows tags 0 and 1 only. Its audit rejects tag 2 in
a policy, and it rejects the route on every fold whose opening is not
`EvaluationTrace`. The filtered packing family of the route, its round
trip, the root and the frozen commitments of the
[commitment contract](#commitment-contract) land with the PR that sets
tag 2.

##### Effect

On the matrices of the catalog as they are, with the fold's digits held
fixed, the eighth-octave ladder and the threshold of the ring that the fold
draws in (ladder-derived):

| Constant | Matrices with a lower rank on `L2FromLinf` |
|---|---|
| `64` | 0 |
| `256/9` | 0 |
| `1543/100` | 25 fp128, 5 fp32, 8 fp64; every one has `F > 8`, where Part 2 does not admit the constant |

The 258 candidates are the infinity-route matrices with `s` and `d_A` in
`{64, 128}`: 190 on fp128, 35 on fp32, 33 on fp64. They include the 12
direct terminals (7 on fp128, 5 on fp32), which are priced from their
scheduled cap. One of the five fp32 matrices of the last line is a direct
terminal, the one with 58 blocks. On 30 of the 258 the fold draws in a
subring (`s = 64`, `d_A = 128`): 10 on fp128 and 20 on fp64.

Eight fp64 matrices with `d_A = 128` would get rank 5 in place of 6 at
`256/9` if their threshold were 13 (ladder-derived). Their folds draw at
`s = 64`, where the threshold is 18. They are of two kinds
(`exact-pricing-output.txt`, section 4):

- One is at fold level 1, where every fold packs. On fp64 the packing
  geometry requires `2 s` to divide `d_A`, and a packing fold that draws at
  `s = 128` therefore needs `256 | d_A`.
- Seven are at fold level 2 with one chunk. `main` permits an
  `EvaluationTrace` opening there, and such a fold draws at `s = d_A = 128`
  with threshold 13. Policy tag 2 admits that geometry.

Which geometry the planner selects for either kind, and whether the
schedule is shorter, is to be measured by the re-plan. This spec does not
claim that either change is necessary.

With the stride of Part 4 the picture changes, because the stride shrinks
`Z_inf` and the Euclidean bound falls with its square. A stride exists only
on a nonterminal fold with `b >= 4` and at least two digits, which leaves
183, 30 and 33 of the candidates. Over the strides that the static script
samples, `L2FromLinf` gives a lower rank than the infinity route gives at
the same stride on the following numbers of matrices. They are
opportunities at sampled strides, not eligible candidates:

| Constant | fp128 (of 183) | fp32 (of 30) | fp64 (of 33) |
|---|---|---|---|
| `64` | 0 | 0 | 0 |
| `256/9` | 32, of which 9 with `F <= 8` | 0 | 0 |
| `1543/100` | 133, of which 13 with `F <= 8` | 18, of which 6 | 23, of which 2 |

These counts say that a rank reduction exists at some sampled stride
(static, ladder-derived, with the infinity-route rank exact). The sample
applies two conditions only, `b >= 4` and at least two digits. It does not
check that the honest cap of the fold allows the stride, it does not apply
the frozen-commitment rule of [Matrix admission](#matrix-admission), which
keeps the ordinary gadget on a frozen matrix, and it keeps the schedule
fixed. Three of the 183 fp128 matrices are at fold level 0. Counted by the
blocks of the one matrix in place of `F`, the fp128 figures are 10 and 14;
the other four do not change.

The planner prototype does not implement the route. Its effect on
`proof_bytes` is to be measured: a lower rank at an early fold shortens the
next witness, and the planner then re-plans the folds after it. The
acceptance criteria require that re-plan in the PR of Part 3.

The filtered draw costs the prover and the verifier one evaluation of the
operator-norm predicate per candidate challenge, and about one draw in three
is rejected at `s = 64` and one in five at `s = 128` (model: 1,500 of 2,249
and 1,500 of 1,898 draws pass the floating-point filter of
`truncation_model.py`). Early folds have many blocks. The cost is to be
measured, and [Acceptance Criteria](#acceptance-criteria) state the limit.

#### Part 4: stride gadget for the fold response

##### Construction

A fold response coordinate is decomposed into `L = digits` balanced digits
in `[-b/2, b/2 - 1]`, with `b = 2^log_basis_open`, and the digit range check
uses that one interval for every digit. The weights are
`1, b, ..., b^(L-1)` (`gadget_row_scalars`,
`crates/akita-params/src/layout/digit_math.rs`).

For `b >= 4` and `L >= 2`, replace only the highest weight by a public
integer `g` with `1 <= g <= b^(L-1)`:

```text
weights = (1, b, ..., b^(L-2), g)
S_low   = 1 + b + ... + b^(L-2)
```

The digit range does not change, and neither does the range check. For
`b < 4` or `L < 2` the stride is off: `g = b^(L-1)`, and the schedule audit
rejects any other value.

The following hold. The script checks them exhaustively for `b` in
{4, 8, 16}, two and three digits, and every `g` (model).

1. The digit vectors reach exactly the integers of
   `[-(b/2)(S_low + g), (b/2 - 1)(S_low + g)]`. The lower digits reach a
   block of `b^(L-1)` consecutive integers, and consecutive translates by
   `g <= b^(L-1)` leave no gap.
2. The diameter of that interval is `(b^(L-1) - 1) + (b - 1) g`, which is
   `b^L - 1` at `g = b^(L-1)`.
3. Decomposition of `z` in the reach: set
   `top = clamp(floor((z + floor(g/2)) / g), -b/2, b/2 - 1)` and
   `rest = z - g top`. If `rest > (b/2 - 1) S_low`, add one to `top` and
   subtract `g` from `rest`; if `rest < -(b/2) S_low`, subtract one from
   `top` and add `g` to `rest`. Decompose `rest` into `L - 1` digits with
   today's balanced decomposition. The floor is toward minus infinity, and
   the division is a checked signed division (`div_euclid` on a type that
   holds `z + g/2`). This costs one division by `g` per coordinate where
   today's decomposition shifts.
4. For a cap `tau`, the smallest stride whose positive reach covers it is
   `g = clamp(ceil(tau / (b/2 - 1)) - S_low, 1, b^(L-1))`. The clamp gives a
   covering stride only when `tau <= (b/2 - 1)(S_low + b^(L-1))`, that is,
   when `L` digits cover `tau` at all. The function that derives the stride
   checks this before it clamps and returns an error otherwise; its caller
   then takes the next larger digit count.

Several digit vectors can represent the same coordinate when `g < b^(L-1)`.
The protocol does not need the representation to be unique. The relation
recomposes the response from its digits with the public weights, and the
range check bounds every digit. Together they bound the recomposed coordinate
by the reach of claim 1, and that reach is the only thing sizing reads. The
prover's decomposition is the one of claim 3, which keeps an honest proof
deterministic.

On `main` the collision bound of an infinity-route A matrix is
`4 omega (b^L - 1) h` for `h` chunks (`rounded_up_role_a_inf_norm`,
`crates/akita-params/src/sis/norm_bound.rs`). With a stride it is
`4 omega ((b^(L-1) - 1) + (b - 1) g) h`, rounded up to a key of the ladder
of Part 1. On the `L2FromLinf` route the stride enters through `Z_inf`
(Part 3).

##### The cap

`derive_inner_commitment_candidate`
(`crates/akita-planner/src/schedule_params/candidate.rs`) receives a
`modeled_linf_cap` and a universal digit count from the honest fold policy.
It sets the digit count to the smaller of the universal count and
`num_digits_for_linf_cap(modeled_linf_cap)`.

The modeled cap is *eligible* when
`num_digits_for_linf_cap(modeled_linf_cap)` is at most the universal count.
A tie counts as eligible: the modeled depth is the selected one. The stride
uses `tau = modeled_linf_cap`, and only when the cap is eligible. Then `L`
digits cover `tau` by construction, and the feasibility check of claim 4
holds. Otherwise the fold keeps `g = b^(L-1)`. A frozen matrix keeps its
rank and its gadget ([Matrix admission](#matrix-admission)). The stride
applies only to fresh matrices.

On `main` the candidate builder consumes the cap and returns the digit
count and the matrix, and nothing stores the cap. Neither the reach nor
the digit count determines it. Part 4 therefore stores it: the opening
parameters of a group gain the optional field `modeled_linf_cap`
([Encoding and consumers](#encoding-and-consumers)). The field is present
exactly on a *stride-eligible* group: a fresh matrix on the infinity route
or on `L2FromLinf`, with `b >= 4`, `L >= 2` and an eligible modeled cap. It
is absent on every other group, and on every group while the stride is
off.

The schedule audit requires, of a group with a stored cap `tau`: the group
is stride-eligible by its matrix, route, basis and digit count; `tau >= 1`;
`num_digits_for_linf_cap(tau)` equals the stored fold digit count `L`; and
`top_stride` is `b^(L-1)` or the `g_min` of claim 4 at `tau`. Of a group
without a stored cap it requires `top_stride = b^(L-1)`. It rejects every
other combination of cap, digit count and stride. The audit does not
re-run the response model. No verifier bound reads the cap: the collision
bound and the digit range read `top_stride`. A stored cap below the model's
would only lower the prover's acceptance rate. The catalog generator
recomputes the model, and the catalog check of CI compares its output with
the checked-in schedules, which pins the stored caps.

A schedule of the previous schema has no stored cap. Its migration
([Keeping the previous schedule](#keeping-the-previous-schedule)) writes
the field as absent and `top_stride = b^(L-1)` on every group. A migrated
schedule therefore keeps the ordinary gadget everywhere.

##### Stride selection

A group that may carry a stride has two strides, and no others:

- *ordinary*: `g = b^(L-1)`, the gadget of `main`;
- *minimum*: `g_min`, the smallest covering stride of claim 4 for
  `tau = modeled_linf_cap`.

A fold on the Euclidean route with a norm proof keeps the ordinary gadget.
Its matrix is priced at `C Gamma^2 S`, which does not depend on the reach
of the digits. A stride therefore cannot lower its rank. The stride applies on
the infinity route and on `L2FromLinf`.

**Nonterminal selection order.** This is the one statement of how the
planner selects the route, the constant and the stride of a nonterminal A
matrix. Parts 2 and 3 define the constants and the routes and refer here.
The terminal has its own search ([Planner rule](#planner-rule)). For one
group of one fold candidate, with its opening method, bases and chunk
count fixed, the candidate builder does the following.

1. *Per route.* For each route that the group admits (the infinity route,
   the Euclidean route with a norm proof where `main` admits it, and
   `L2FromLinf` where its policy tag admits the geometry), it derives the
   modeled cap, the universal digit count and the digit count `L` with the
   challenge family of that route
   ([Honest caps and selection](#honest-caps-and-selection)). The three
   values can differ between routes. A frozen matrix has one route, the
   stored one.
2. *Per stride.* Within each route it evaluates the ordinary stride and,
   on a stride-eligible group ([The cap](#the-cap)), the minimum stride,
   each on its own. At each stride it takes the constant with the smallest
   pair `(rank, tag)` ([Policy and selection](#policy-and-selection)); the
   infinity route has no constant, and its pair is `(rank, 0)`. A stride at
   which no rank from 1 to `SIS_MAX_MODULE_RANK` passes
   [Matrix admission](#matrix-admission) is infeasible, and its rank counts
   as infinite.
3. *Minimum against ordinary.* Within each route it keeps the
   minimum-stride branch only when its rank is strictly lower than the
   ordinary rank of the same route. An infeasible ordinary branch has
   infinite rank: a feasible minimum-stride branch is then kept, and the
   ordinary branch of that route is dropped.
4. *Across routes.* Among the feasible ordinary branches it selects the
   lowest rank, and on equal ranks the first route in the order infinity,
   Euclidean, `L2FromLinf`. That is the group's *ordinary alternative*.
   Among the kept minimum-stride branches it selects by the same rule. That
   is the group's *minimum-stride alternative*, and the builder emits it
   only when its rank is strictly lower than the rank of the ordinary
   alternative, or when there is no ordinary alternative. A group thus
   contributes at most two candidates. The two may be on different routes:
   a route that loses at the ordinary stride can win at the minimum stride.
5. *Complete schedules.* The planner's search compares the complete
   schedules that contain the emitted candidates, in this order: the
   numeric components of the objective, as on `main` (the setup
   capacities, the exact score, the bytes and the legacy tie-break); then
   the *stride vector*, the list of `top_stride` over the folds in level
   order and the groups in group order, compared lexicographically, where
   the schedule with the larger entry at the first difference wins; then
   the canonical descriptor bytes, as on `main`.

The stride vector precedes the descriptor because `CompleteScheduleScore`
(`crates/akita-planner/src/schedule_params/objective.rs`) compares the
descriptor last, and two schedules with different strides always have
different descriptors. A tie-break after the descriptor would never apply.
A fold therefore keeps the ordinary gadget unless the stride lowers a rank
and the numeric objective of the schedule with it is strictly better.

The same comparison applies wherever two schedules are compared:

- *Frontier pruning.* The suffix search prunes a partial schedule only on
  the numeric components, and only when they are strictly worse, as on
  `main`. Where it chooses between two partial schedules with equal
  numeric components, it compares the stride vector of the suffix before
  the descriptor.
- *Migration.* The choice between a migrated schedule and a planned
  schedule has its own rule, which does not use the stride vector or the
  descriptor
  ([Keeping the previous schedule](#keeping-the-previous-schedule)).

The stored `top_stride` is audited as [The cap](#the-cap) states.

Tests: a fold where the minimum stride lowers the rank, with both
alternatives emitted; a fold where it does not, with the ordinary
alternative alone; a route reversal, where the infinity route has the lower
rank at the ordinary stride and `L2FromLinf` has the lower rank at the
minimum stride, with the two alternatives on different routes; a group
whose ordinary stride is infeasible on every route and whose minimum
stride is feasible, with the minimum-stride alternative alone; two
complete schedules with equal numeric components and one different stride,
built so that the descriptor bytes alone would order them the other way,
where the larger stride wins; a fold on the Euclidean route with a norm
proof and a stored stride below `b^(L-1)`, rejected by the audit; a stored
stride between `g_min` and `b^(L-1)`, rejected; and a stored cap whose
digit count differs from the stored `L`, rejected.

The prover rejects a fold-response attempt whose extrema leave the
representable interval (`admit_fold_response`,
`crates/akita-cpu-backend/src/opaque/fold.rs`, with the bounds of
`balanced_digit_representable_bounds`). With a stride, that interval MUST be
the reach of claim 1.

The two modelling paths have different acceptance targets, and the stride
keeps both:

- *Modeled path.* `modeled_linf_cap` is the cap inside which the whole
  response lies with probability at least 1/40 per attempt
  (`compute_whole_response_normal_quantile`,
  `crates/akita-planner/src/response_model.rs`). Because the reach covers the
  cap, the acceptance probability of an attempt stays at least the target.
  Today the reach is wider than the cap. With the stride the realized
  acceptance rate can therefore fall toward the target, and the nonce search
  can take more attempts.
- *Universal path.* A fold without a modeled cap keeps `g = b^(L-1)` and
  its target of 1/8.

##### Digit moments

The response model changes with the stride. On `main`,
`compute_gaussian_response_digit_moments`
(`crates/akita-planner/src/response_model.rs`) does not decompose one
response distribution. For digit plane `j` it evaluates
`rounded_normal_digit_second_moment(sigma / b^j, b)`: the second moment of
the centered residue modulo `b` of a rounded normal variable with standard
deviation `sigma / b^j`. That function returns zero when the deviation is
at most `f64::EPSILON`, the moment of the uniform residue when it is at
least `b`, and otherwise a sum over the integers up to
`ceil(8 sigma + 0.5)`. The energy is the coefficient count times the sum
over the planes at `sigma = sqrt(response_l2_sq / count)`, rounded up with
`checked_ceil_f64`. The peak is a separate value: the largest plane moment
at `sigma = sqrt(peak_response_second_moment_ppm / MOMENT_PPM)`, converted
with `moment_to_ppm`.

With a stride the digits are those of the decomposition of claim 3, and
both the clamp and the correction of that claim matter. The rounded
quotient by `g` is not always the top digit, even where the clamp does not
bind: at `b = 4`, `L = 3`, `g = 15` and `z = 6` the quotient is 0, the
remainder 6 exceeds the positive range 5 of the lower digits, and the
correction gives the top digit 1 and the remainder -9, with digits
`(-1, -2, 1)` from low to high. Where the clamp binds, the remainder takes
what the top digit cannot, and it reaches both ends of the range of the
lower digits, `[-(b/2) S_low, (b/2 - 1) S_low]`. The smallest example,
`b = 4`, `L = 2`, `g = 1`, with reach `[-4, 2]`:

| Coordinate | -4 | -3 | -2 | -1 | 0 | 1 | 2 |
|---|---|---|---|---|---|---|---|
| top digit | -2 | -2 | -2 | -1 | 0 | 1 | 1 |
| low digit | -2 | -1 | 0 | 0 | 0 | 0 | 1 |

The low digit takes all four values of its range, where a window of `g`
values would hold one
([`stride_gadget_check.py`](evidence/tier1-proof-size-optimizations/stride_gadget_check.py)
asserts the table and the example before it).

The function takes the stride. Two rules fix it:

- *Ordinary weights.* At `g = b^(L-1)` it is the function of `main`,
  unchanged: the same plane moments, the same floating-point operations
  and the same result, bit for bit. The definition below is not evaluated
  at the ordinary stride. A test compares the two on every fold of the
  catalog.
- *Reduced stride.* At `g < b^(L-1)` it is the following sum.
  - *Mass.* For a standard deviation `sigma` above `f64::EPSILON`, each
    integer `z` of the reach of claim 1 with `|z| <= ceil(8 sigma + 0.5)`
    has the rounded-normal mass
    `w(z) = Phi((z + 1/2) / sigma) - Phi((z - 1/2) / sigma)`, computed with
    `libm::erfc` as the masses of `main` are. Every other integer has mass
    zero.
  - *Normalization.* `p(z) = w(z) / sum_z w(z)`. The model conditions on
    the reach, because the prover's admission rejects a response outside
    it.
  - *Digits.* `x_0(z), ..., x_(L-1)(z)` are the digits of claim 3, with
    its clamp and its correction.
  - *Per-digit moment.* `m_j = sum_z p(z) x_j(z)^2`.
  - *Energy.* `checked_ceil_f64(count * sum_j m_j)` at
    `sigma = sqrt(response_l2_sq / count)`.
  - *Peak.* `moment_to_ppm(max_j m_j)` at
    `sigma = sqrt(peak_response_second_moment_ppm / MOMENT_PPM)`: the peak
    keeps its own input variance and the conversion of `main`.
  - For `sigma` at most `f64::EPSILON` every moment is zero, as on `main`.

A test compares the reduced-stride function with a reference written
independently: an exhaustive sum over the integers of the reach, on the two
examples above and on every `(b, L, g)` with `b` in `{4, 8}`, `L` in
`{2, 3}` and `g < b^(L-1)`. The script checks the same construction on
`b` in `{4, 8, 16}`: for every stride and three deviations, the second
moment of the coordinate equals the weighted sum of the digit cross
moments (model).

Everything that reads the digit moments is recalculated with the selected
stride: the source moment of the next fold and the terminal admission. Both
moment caches of the response model gain the stride in their keys,
`FIELD_DIGIT_SHAPES` and `GAUSSIAN_RESPONSE_DIGIT_MOMENTS`. A test
evaluates two strides of one basis and digit count on one thread and gets
the two different values.

##### The terminal

This subsection is the one statement of how the coordinate cap of a
terminal is built. A direct terminal has no transmitted fold-response
digits and therefore no stride. On the infinity route and on `L2FromLinf`
its verifier checks every coordinate of `z` against a scheduled cap while
it decodes the payload ([The bound](#the-bound) names the function). On the
infinity route that cap is at most the capacity of the matrix:

```text
certified cap = min( floor(K / (8 omega)), 32767 )
```

for an infinity-route matrix at key `K`
(`certified_terminal_response_linf_cap`; 32,767 is
`TERMINAL_RESPONSE_WIRE_LINF_LIMIT`). On `main` the planner sizes that
matrix from a digit count, at `4 omega (b^L - 1) h`. Part 4 sizes it from
the cap: for the terminal's scheduled coordinate cap `tau_T`, the matrix is
priced at the smallest ladder key `K >= 8 omega tau_T`, and the schedule
audit checks `tau_T <= min(floor(K / (8 omega)), 32767)` as today. The
terminal gains from the quarter-octave ladder of Part 1 in the same way a
fold gains from the stride.

Two rules of `main` meet this sizing, and both exist because `main` sizes
the matrix first and derives the cap from it:

- `TerminalFoldParams::try_from_expanded_group`
  (`crates/akita-params/src/schedule.rs`) rejects a terminal whose certified
  cap is below half of the unconstrained target of `fold_witness_linf_cap`
  (`TERMINAL_RESPONSE_MIN_TARGET_RETAIN_NUM` over
  `TERMINAL_RESPONSE_MIN_TARGET_RETAIN_DEN`, 1/2);
- the planner clips the modeled cap to the certified cap
  (`crates/akita-planner/src/schedule_params/suffix_dp/terminal.rs`).

In the terminal search of [Part 5](#planner-rule) the cap comes first, and
the key follows from it. Every terminal is fresh
([Matrix admission](#matrix-admission)), and the construction below
applies to every terminal.

1. *Per-family target.* For each coordinate-capped route of the search the
   planner computes `tau_family`: the modeled cap of the response, or the
   unconstrained target of `fold_witness_linf_cap` when the planner has no
   model, with the challenge family of that route. The two families differ:
   at dimension 64 the infinity route has `kappa = 71` and `omega = 51`,
   and `L2FromLinf` has `kappa = 75` and `omega = 53`.
2. *Wire range.* `tau_T = min(tau_family, 32767)`. A larger key cannot
   raise a cap above the wire limit. Where the minimum binds, the
   half-target rule of `main` applies to it: the candidate is rejected
   unless `2 * 32767` is at least the unconstrained target. A candidate
   with `tau_T = 0` is rejected. Hence `1 <= tau_T <= 32767` holds before
   any table lookup.
3. *Key.* On the infinity route the matrix is priced at the smallest key
   `K >= 8 omega tau_T`, and the certified cap `floor(K / (8 omega))` is at
   least `tau_T`. On `L2FromLinf` the matrix is priced at
   `ceil(C Gamma^2 N tau_T^2)` with `Z_inf = tau_T`. Part 5 raises the
   bound of either route for a residual
   ([Pricing width and bound](#pricing-width-and-bound)).
4. *Scheduled cap.* The scheduled cap is `tau_T`. The clip of `main` is the
   identity on it, and the planner asserts that. The condition
   `1 <= tau_T <= min(certified cap, 32767)` replaces the half-target rule
   except in step 2: where the modeled cap is below the certified cap,
   `tau_T` is the cap that a terminal of `main` already schedules, and the
   nonce search already meets it.

A terminal on the Euclidean route with a norm proof has no coordinate cap,
as on `main`. Its verifier checks `||z||_2^2 <= S` and accepts every
coordinate of the signed range of the encoding
([Wire format](#wire-format) of Part 6).

The schedule audit recomputes steps 2 to 4 from the stored cap and rejects
a stored cap of 0 or above 32,767 on either coordinate-capped route. Tests:
a target of 32,767, scheduled as it is; a target of 32,768 with an
unconstrained target of at most 65,534, scheduled at 32,767; the same with
an unconstrained target of 65,535, rejected; a stored cap of 32,768,
rejected by the audit; and at dimension 64 the two routes of one terminal,
whose targets differ.

On the 12 direct terminals of the catalog, priced from the scheduled cap on
the keys of `main`, no rank falls, and two fp128 terminals (caps 182 and
196) move from the key 208,692 to the key 104,244 at the same rank
(static, current-key: a lookup on the keys of `main` with the new cap
formula). The rank at the bound `8 omega tau_T` itself, and on the
quarter-octave ladder of Part 1, is to be measured: the estimator rows of
this spec do not cover those bounds.

##### Encoding and consumers

`top_stride` is a field of the opening parameters of each group, on the
opening side of the [commitment contract](#commitment-contract). Two code
paths write those parameters, and both encode the stride with `push_usize`
directly after `num_digits_fold`, for every group, also in the off state:
the instance descriptor
(`crates/akita-params/src/layout/params/descriptor.rs`) and
`GroupOpeningPlan::append_descriptor_bytes`
(`crates/akita-params/src/layout/params/precommitted.rs`). A test compares
the bytes of the two paths on one group. Both paths write the stored cap
of [The cap](#the-cap) directly after `top_stride`: one presence byte, 0
or 1, followed when it is 1 by the cap as a `u128` in little-endian order.
A reader rejects any other presence byte. The commit-phase parameters hold
neither field. The [version table](#what-every-pr-contains) lists
the constants that advance. The schedule
audit rejects `top_stride = 0`, `top_stride > b^(L-1)`, and the
combinations that [The cap](#the-cap) excludes.

One function returns the fold-response weights of a group from
`(L, log_basis, top_stride)`, and every consumer calls it. Power-of-`b`
weights are assumed today in:

- `gadget_row_scalars` and
  `crates/akita-params/src/sis/decomposition_digits.rs`;
- the prover's mask-and-shift decomposition
  (`balanced_decompose_centered_i32_i8_into`,
  `crates/akita-cpu-backend/src/opaque/witness_build/finalize.rs`) and its
  admission interval;
- the verifier's `geometric_axis`
  (`crates/akita-verifier/src/coefficient_packing_relation/compact.rs`);
- the setup contribution. `shared_setup_fold_gadget`
  (`crates/akita-types/src/setup_contribution/mod.rs`) builds one gadget of
  the largest depth, and `plan/prepare.rs` gives each group a prefix of it.
  A group with two digits and stride `g != b` cannot use the prefix of a
  three-digit group, whose second weight is `b`. The weights are therefore
  derived per group, and two groups share storage only when they have the
  same `(L, top_stride)`.

The stride applies to the fold-response gadget only (`num_digits_fold`).

Differential tests compare the stride path at `g = b^(L-1)` with the code
of `main`, and at `g < b^(L-1)` with a direct evaluation of the weights:
groups of different depths in one fold; groups of equal depth and
different strides; the setup contribution; the weights of the
coefficient-packing relation; the backend decomposition against the
reference of claim 3 on every coordinate of the reach for small `b`; and a
recursive verification of a proof whose fold uses a stride.

##### Effect

With an unrestricted stride, the rank falls by one, for some sampled stride
that still has `L` digits, on 174 of 391 nonterminal infinity-route
matrices on fp128, 38 of 72 on fp32 and 38 of 71 on fp64 (static, exact).
Every one of those folds has `b >= 4` and at least two digits. These counts
are opportunities at sampled strides. They do not check that the honest
cap allows the stride or that the matrix is fresh. The 12 direct terminals
have no stride; [The terminal](#the-terminal) gives their figures.

Re-planned with the stride and the eighth-octave ladder, 15 of 20 fp32
rows, 16 of 18 fp64 rows and 49 of 88 fp128 rows change `proof_bytes`. The
medians are -0.55%, -0.71% and -0.02% (re-plan). Four rows end today in an
infinity-route terminal of 22 to 58 blocks. The first three of the table
are the largest savers of the re-plan:

| Row | `main` | Re-planned |
|---|---|---|
| `fp32_dense_recursive`, 24 variables | 199,278 B, 3 fold levels | 70,154 B, 7 levels |
| `fp128_dense_recursive`, 20 variables | 185,368 B, 3 levels | 75,442 B, 6 levels |
| `fp32_dense_recursive`, 20 variables | 311,682 B, 3 levels | 257,264 B, 3 levels |
| `fp32_dense_recursive`, 22 variables | 222,714 B, 3 levels | 216,782 B, 3 levels |

Four rows grow (re-plan). The print of the planner's objective for both
runs is in
[`replan/objective-terms.txt`](evidence/tier1-proof-size-optimizations/replan/objective-terms.txt):

| Row | `proof_bytes` | First direct setup capacity | Exact score |
|---|---|---|---|
| `fp128_onehot_multi_chunk_w8r3`, 32 variables | 83,016 to 83,017 | 8,388,608, unchanged | 22,078,613,312 to 22,080,774,912 |
| `fp128_onehot_recursive_multi_chunk_w8r3` | 84,064 to 84,180 | 4,194,304, unchanged | 22,370,287,232 to 22,402,368,512 |
| `fp128_onehot_recursive_multi_chunk_w2r3` | 85,623 to 88,565 | 2,097,152, unchanged | 22,576,428,736 to 23,348,547,392 |
| `fp32_dense_recursive`, 28 variables | 74,710 to 75,525 | 2,097,152 to 1,048,576 | not the deciding term |

The fp32 row grows because the planner prefers the halved setup capacity,
which ranks before the bytes. The three fp128 rows have the same capacity
and a larger exact score than on `main`. Under the stride every matrix of
the schedule of `main` is priced at the same bound or a smaller one. That
does not show that the schedule of `main` stayed available with the same
or a smaller complete score: the prototype rebuilds the ranks, a lower
rank changes the geometry of every later fold, and the print omits the
padded setup envelope of the recursive policy. Why the search returned
these three rows is unresolved until a complete objective trace or a
migrated candidate shows it. The PR of Part 4 reports that trace for every
row where the planner's schedule is not written ([Keeping the previous
schedule](#keeping-the-previous-schedule)). One of the four rows,
`fp128_onehot_multi_chunk_w8r3`, does not have a recursive setup.

The prototype applies the smallest covering stride to an infinity-route
fold only where the modeled digit count is the selected one, the basis is
at least 4 and the fold has at least two digits, and only where the stride
bound is below the ordinary bound. It rounds the stride bound up to a key
of today's infinity-norm table, and its patch to `audit_bound` turns off every
comparison of a declared bound with a required bound through that helper,
not only the stride's. It also keeps the response model of `main`. The PR
of Part 4 therefore reports the same logical rows with every audit on, the
registry of Part 1, the stride that the honest cap allows and the updated
response model, and explains each difference from the prototype's rows.
Reproducing the prototype's bytes is not a pass condition.

#### Part 5: truncated terminal inner images

##### The terminal today

The terminal spec and
[`book/src/how/verifying/terminal.md`](../book/src/how/verifying/terminal.md)
define the current protocol. The parts of it that Part 5 touches:

- The predecessor fold sends the canonical coefficients of `t_b` for every
  block but the last (`FoldSite::NextWitnessInnerState`), then a 32-byte
  digest of the last block (`FoldSite::NextWitnessInnerStateDigest`), before
  its ring-switch and sumcheck challenges. A coefficient takes `W / 8` bytes.
- The terminal response contains the Golomb-Rice payload of `z`, and the `e`
  and `t` blocks except the last of each.
- The verifier checks the bound on `z` and the A check
  `A z = sum_b c_b t_b`. It computes the last block as
  `c_last^{-1} (A z - sum_{b < last} c_b t_b)` modulo `q` and compares its
  digest with the bound one.
- The planner prices the A matrix at width `m`.

Part 5 applies to a terminal with `inner_image_drop_bits = d_t >= 1`. Let
`Delta = 2^d_t`, `w = W - d_t` and `M = 2^w`, so that `q = Delta M - theta`.
`n` is the rank of the terminal's A matrix and `a = n d` the number of
coefficients of one inner image.

##### Dither

When `d_t >= 1`, both parties draw a *dither* `u[b][i][j]` in `[0, Delta)`
for every block `b` including the last, every row `i < n` and every
coefficient `j < d`:

- The draw is one challenge message at a new transcript site,
  `FoldSite::NextWitnessInnerDither { level }`: stage 4 of the next-witness
  family, which has stages 1 to 3 today. `level` is the level of the
  predecessor fold. The squeeze comes directly before the absorb of
  `NextWitnessInnerState`.
- The message is `ceil(B a d_t / 64)` transcript words. Coefficient
  `(b, i, j)` has index `x = (b n + i) d + j` and takes bits
  `[x d_t, (x + 1) d_t)` of the message read as little-endian 64-bit words.
  This is the bit order of the sparse-message codec. Bits past the last
  coefficient are ignored.
- The grinding plan gains one entry for the message. It cannot be a
  `ProofOfWork` entry: on `main` such an entry needs a positive loss factor,
  and its target is derived from the challenge order. The plan therefore
  gains a kind of its own:

  ```text
  GrindingQueryKind::InnerImageDither
  GrindingSite::InnerImageDither { level }     site family 117, canonical site tag 17
  loss_factor 0, grind_bits 0, nonce_bits 0, multiplicity 1, challenge_set_bits 0
  ```

  Site families 100 to 116 and canonical site tags 0 to 16 are in use.
  `level` is the level of the predecessor fold, as in the transcript site.
  [Serialized layouts](#serialized-layouts) gives the plan bytes of the
  entry. Validation of the run has its own arm, which accepts exactly these
  values. The entry has no nonce, no proof
  bytes and no work check; on replay the verifier squeezes the message and
  nothing else. In the plan of the predecessor level the entry stands after
  the fold queries of that level and before its `RingSwitchAlpha` entry
  (`append_nonterminal`,
  `crates/akita-params/src/transcript_grinding/plan.rs`). The planner's cost
  of the plan counts it at zero bytes and zero work. The revision of the
  query catalog records the new kind
  ([version table](#what-every-pr-contains)).
- With `d_t = 0` there is no site, no plan entry and no squeeze.

No soundness step uses the dither. It makes the residual below nearly
independent of the inner image, which the completeness model needs.

##### Truncation

For each coefficient `t` of each inner image, as a canonical integer in
`[0, q)`, with its dither `u`, the prover computes

```text
g = floor( ((t + u) mod q) / Delta )        0 <= g < M
```

The *sent value* of that coefficient is `v = Delta g + Delta/2 - u` modulo
`q`, and its *residual* is `r = center_q(t - v)`. Write
`(t + u) mod q = Delta g + rho` with `0 <= rho < Delta`. Then
`r = rho - Delta/2`, which lies in `[-Delta/2, Delta/2)` for every `t` and
every `u`.

For `t <= q - Delta` no value of `u` wraps modulo `q`. Then `rho` takes every
value of `[0, Delta)` once as `u` runs over `[0, Delta)`, and `r` is uniform
with second moment `(Delta^2 + 2) / 12`. For the `Delta - 1` values of `t`
above `q - Delta` the residual stays in range but is not uniform: at
`t = q - 1` and `Delta = 2`, both dither values give `r = -1`. Since an
honest inner image is `A s_b` for a public uniform `A`, a coefficient is in
the top `Delta` values with probability about `Delta / q`. The gates below
are derived from the uniform case, and the range `[-Delta/2, Delta/2)` holds
in every case.

The predecessor sends `g_b` for every block that the mode sends, in block,
row, coefficient order. Coefficient number `x` takes bits `[x w, (x + 1) w)`
of the byte string read as a little-endian integer, and the bits after the
last coefficient are zero up to the end of the last byte. The verifier
rejects a nonzero padding bit. Every `w`-bit value is a valid `g`. Because
the schedule fixes the length, the transcript absorbs the bytes without a
length word, as it absorbs the inner images today. The bytes go through the
existing absorb of a byte message, which groups them into words and fills
the last word with zero bytes. The verifier checks the zero bits of the
last byte before the absorb.

##### Modes and their encoding

`inner_image_last_block` selects how the verifier gets the last block:

- **`Recomputed`.** The predecessor sends `g_b` for `b < last`, then the
  32-byte digest of `g_last`, computed by `field_digest` on the values of
  `g_last` as field elements. Each value is below `M < q` and is therefore a
  canonical field element. The terminal response carries a carry payload.
- **`Sent`.** The predecessor sends `g_b` for every block. There is no
  digest, no carry payload and no inverse modulo `2^w`. The recovery of the
  omitted `e` block still uses the inverse of `c_last` modulo `q`, as today.

The terminal bytes that depend on the mode, with `w = W - d_t`:

| Mode | Bytes |
|---|---|
| off | `(B - 1) a W / 8 + 32` |
| `Recomputed` | `ceil((B - 1) a w / 8) + 32 + 4 + carry body` |
| `Sent` | `ceil(B a w / 8)` |

The 32 is the digest, and the 4 is the length of the carry payload on the
wire. The `e` and `z` bytes are the same in the three lines. `Sent` is
shorter than off when `a (W - B d_t) < 256`, for shapes whose sections end
on a byte boundary.

The descriptor stores the choice as two bytes for every terminal,
`(inner_image_drop_bits, inner_image_last_block)`:

| Bytes | Meaning |
|---|---|
| `(0, 0)` | off |
| `(d_t, 0)` | `Recomputed`, `1 <= d_t <= W - 16` |
| `(d_t, 1)` | `Sent`, `1 <= d_t <= W - 16` |

The schedule audit and the descriptor decoder reject `(0, 1)`, a second
byte of 2 or more, and a `d_t` outside the range.

The terminal layout (`TailSegmentLayout`) represents the `t` section by its
logical counts, which are the number of sent blocks (`B - 1` or `B`) and
`a` coefficients of `w` bits each, and by its packed byte length; by the
presence of the digest; and by the carry payload's byte budget, zero in the
`Sent` mode and when Part 5 is off.

The two serializations order the new data as follows.

*Native transcript order*, predecessor then terminal:

1. the dither squeeze at `NextWitnessInnerDither`;
2. the packed `g` bytes at `NextWitnessInnerState`;
3. in the `Recomputed` mode, the digest at `NextWitnessInnerStateDigest`;
4. the predecessor's remaining messages and the terminal's `e` fields and
   `e` digest, as today;
5. the terminal's fold-response nonce, its fold work and the draw of the
   fold challenges, unchanged and in the order of `main`
   (`crates/akita-verifier/src/fold/terminal.rs`). The challenges are drawn
   after the `e` digest and before `z`. They therefore depend on the dither
   and on the packed `g` bytes, and not on the carry;
6. the `z` payload at `TerminalZPayload` (terminal round 3);
7. in the `Recomputed` mode, the carry payload at
   `FoldSite::TerminalCarryPayload { level }`, which is terminal round 4:
   `{ round: 4, ..site(SITE_FAMILY_TERMINAL, level, 0) }`. A new stage in
   round 3 would not do, because `bounded_bytes_sites` overwrites the stage
   with 0 for the length and 1 for the bytes.

*`TerminalResponse::append_wire_segments`*, which serializes `z`, then `e`,
then `t` today: the `z` payloads; then, in the `Recomputed` mode, the carry
payload behind an eight-byte length, written as `usize` like the length of
each `z` payload there (`crates/akita-types/src/proof/tail_segments.rs`);
then `e`; then the packed `t` bytes.

The two framings differ on `main`, and they stay different. In the native
proof stream the carry payload is sent with `send_bounded_bytes`: a
four-byte little-endian length on the wire and one length word in the
transcript, as the `z` payload has. The independent serialization of
`append_wire_segments` writes every length as `usize`, which is eight
bytes. The byte estimate and the parser maximum count the native framing.
No challenge depends on the carry payload.

Tests pin, on each of the three fields, the complete event sequence (site,
kind and length of every message) and the bytes of every challenge of one
fixed proof, in each of the three modes including off.

##### The carry

This subsection and the next two are for the `Recomputed` mode. Write
`h = g_last - M/2`, in `[-M/2, M/2)`, and
`p_last = Delta M/2 + Delta/2 - u_last`, so that the sent value of the last
block is `v_last = Delta h + p_last`. Both parties can compute

```text
Y = center_q( A z - sum_{b < last} c_b v_b - c_last p_last )
```

from the response, the sent blocks, the dither and the challenges. Write
`f = sum_b c_b r_b` for the *folded residual*, a vector of `n` ring elements
with integer coefficients. For an honest response
`A z = sum_b c_b (v_b + r_b)` modulo `q`. Hence there is an integer vector
`Q`, the *wrap*, with

```text
Delta (c_last h) + f = Y + q Q            over the integers.
```

Substituting `q = Delta M - theta` gives an exact division:

```text
c_last h - M Q = (Y - theta Q - f) / Delta.
```

The prover sends a *carry* `k`, in one of two variants:

- **Carry only.** `k = center_M( c_last h - round(Y / Delta) )`. The verifier
  recovers `c_last h = round(Y / Delta) + k` modulo `M`.
- **Carry and wrap.** The prover sends `Q` and
  `k = center_M( c_last h - round((Y - theta Q) / Delta) )`. The verifier
  recovers `c_last h = round((Y - theta Q) / Delta) + k` modulo `M`.

The exact division bounds both. Let `f_max` bound the largest coefficient of
an accepted `f`: `isqrt(R)` on the Euclidean route and `R_inf` on the
infinity route ([Gates](#gates)). Then, for an honest response that passes
the gates:

```text
|Q| <= Q_cap = floor(omega / 2) + 1
carry only:      |k| <= ceil(theta * Q_cap / Delta) + ceil(f_max / Delta) + 1
carry and wrap:  |k| <= ceil(f_max / Delta) + 1
```

The bound on `Q` follows from `|Delta (c_last h)| <= omega Delta M / 2`,
`|f| <= B omega Delta / 2` and `|Y| <= q / 2`, under precondition 2 below.
The right-hand sides of the last two lines are the scheduled cap
`inner_carry_cap` of each variant. They are functions of the schedule and
are not stored.

##### Preconditions

The schedule audit MUST check these for a terminal with `d_t >= 1`, and
reject the schedule otherwise. The verifier runs no arithmetic of Part 5 on
a schedule that fails them. Preconditions 2 to 5 apply to the `Recomputed`
mode only.

1. `1 <= d_t`, `w = W - d_t >= 16`, and the ring dimension `d` is a power of
   two.
2. `omega (theta + B Delta) < q`. This gives the bound on `Q`.
3. For the selected variant: `inner_carry_cap <= 2^15 - 2` and
   `2 inner_carry_cap < 2^w`. The first keeps the carry on the 16-bit
   decoding path of the `z` payload. The second makes the centered carry the
   only representative of its class within the cap.
4. For carry and wrap: `theta >= 2^16 Delta` and
   `2 Q_cap theta + Delta (2 inner_carry_cap + 1) < q`. Together they make
   the pair `(Q, k)` of an accepted proof unique: two values of `Q` move
   `round((Y - theta Q) / Delta)` by more than twice the cap, and the whole
   range of the sum stays below `M`.
5. The challenge family has an odd number of coefficients equal to `+1` or
   `-1`, and every other nonzero coefficient is even.
6. Every scheduled quantity of this part is representable: the checked
   arithmetic of [Arithmetic](#arithmetic) does not overflow. The pricing
   bound of step 6 of the [planner rule](#planner-rule) is one of these
   quantities: `ceil(C Gamma^2 J)` on the Euclidean route and on
   `L2FromLinf`, and `8 omega max(tau_T, R_inf)` on the infinity route.

A variant is *admissible* when preconditions 2 and 3 hold for its cap, and
precondition 4 too for carry and wrap. The variant is derived, not stored:
it is the admissible variant with the smaller planner estimate of the carry
payload (below), and carry only on a tie. A `Recomputed` terminal with no
admissible variant is rejected.

The preconditions are not the whole admission. A terminal with `d_t >= 1`
is admitted when four separate results hold:

- **(a) Carry inequalities.** Preconditions 1 to 4 hold for a carry
  variant. Only the `Recomputed` mode needs this result.
- **(b) Checked arithmetic.** Precondition 6 holds. The limit depends on
  the constant of Part 2, which enters through `num Gamma^2 J`.
- **(c) Table coverage.** The pricing bound is at most the largest key of
  the profile's table.
- **(d) Complete admission.** The explicit-rank admission of
  [Effective rows](#effective-rows) holds at the key of the pricing bound,
  the rank `n'` and the pricing width `m + n'` (step 7 of the
  [planner rule](#planner-rule)). Result (d) implies (c).

`Sent` needs (b) and (d). `Recomputed` needs (a), (b) and (d). The table
gives each result on the terminal shapes of the catalog (model, section 6
of `exact-pricing-output.txt`). Columns (a) use unbounded integers. A cell
with three values gives them for the constants `64`, `256/9` and
`1543/100`, in that order. Column (d) is at the scheduled rank of the
shape, and `Sent` and `Recomputed` have the same range on every shape. The
Euclidean rows of (c) and (d) are on the eighth-octave ladder
(ladder-derived). The infinity-route rows are on the infinity-norm keys of
`main`; the same calculation on the quarter-octave ladder of Part 1 is to
be measured.

| Shapes | (a) carry only | (a) carry and wrap | (b) largest `d_t` | (c) largest `d_t` | (d) admitted `d_t` |
|---|---|---|---|---|---|
| fp32 (`theta = 99`), Euclidean, rank 7, 7 blocks | 1 to 16 | none | 16, 16, 16 | 16, 16, 16 | 1 to 7, 1 to 8, 1 to 8 |
| fp32, Euclidean, rank 8, 5 blocks | 1 to 16 | none | 16, 16, 16 | 16, 16, 16 | 1 to 9, 1 to 10, 1 to 10 |
| fp32, infinity route, five shapes | 1 to 16 | none | 16 | 13 to 15 | 1 to 3 on four shapes, 1 to 4 on the shape with 58 blocks |
| fp64 (`theta = 59`), Euclidean, rank 8, 5 and 6 blocks | 1 to 48 | none | 48, 48, 47 | 27, 28, 28 | 1 to 8, 1 to 9, 1 to 9 |
| fp128 (`theta` about `2^30.7`), Euclidean, rank 4, 6 blocks | 21 to 112 | 1 to 14 | 49, 48, 47 | 27, 28, 29 | 1 to 8, 1 to 9, 1 to 10 |
| fp128, Euclidean, rank 4, 7 blocks | 21 to 112 | 1 to 14 | 49, 48, 47 | 27, 28, 28 | 1 to 8, 1 to 9, 1 to 10 |
| fp128, infinity route, shell `(31, 10)`, rank 5, width 512, 22 blocks | 21 to 112 | 1 to 14 | 57 | 25 | 1 to 4 |
| fp128, infinity route, shell `(31, 10)`, rank 4, width 512, 6 blocks | 21 to 112 | 1 to 14 | 58 | 26 | 1 to 2 |
| fp128, infinity route, shell `(31, 10)`, rank 4, width 256, 6 and 7 blocks | 21 to 112 | 1 to 14 | 58 | 26 | 1 to 3 |
| fp128, infinity route, shell `(31, 10)`, rank 4, width 512, 4 blocks | 21 to 112 | 1 to 14 | 59 | 27 | 1 to 3 |
| fp128, infinity route, shell `(31, 0)` at `d = 128`, rank 2, 4 blocks | 20 to 112 | 1 to 14 | 59 | 28 | 1 to 4 |

The normative rule is the four results, not this table. Results (a) and
(b) alone do not make a drop count selectable: on every shape (d) ends far
below them. On fp128 no carry variant satisfies (a) for `d_t` from 15 to
20 on the shapes with 11 or 10 coefficients of `+-2`, and from 15 to 19 on
the shell `(31, 0)`. At the scheduled rank every admitted `d_t` on fp128 is
at most 10, and the variant there is carry and wrap. The carry-only
variant on fp128 needs `d_t >= 21`, where the residual raises the key. On
the two fp128 Euclidean shapes `d_t = 21` is admitted from rank 10 at `64`
and at `256/9` (keys `2^72` and `2^71`, pricing width 266), and at
`1543/100` from rank 9 on 6 blocks (key `2^69`, pricing width 265) and from
rank 10 on 7 blocks (key `2^70`) (ladder-derived).

The terminal search over every rank selects the candidates below, all in
the `Recomputed` mode (ladder-derived, the "selected" lines of the same
section). Each meets the four results, and each is a fixture of the audit
test with its key and rank:

| Shape | Constant | Rank | `d_t` | Variant | `S` | `R` | Pricing bound | Key | Pricing width |
|---|---|---|---|---|---|---|---|---|---|
| fp128, 6 blocks | `64` | 4 | 8 | carry and wrap | 1,668,080,247 | 855,270,900 | 52,324,209,384,192 | 54,261,719,520,608 (`2^45.625`) | 260 |
| fp128, 6 blocks | `256/9` | 4 | 9 | carry and wrap | 1,668,080,247 | 3,421,005,300 | 46,901,012,401,152 | 49,758,216,191,616 (`2^45.5`) | 260 |
| fp128, 6 blocks | `1543/100` | 4 | 10 | carry and wrap | 1,668,080,247 | 13,683,942,900 | 76,749,676,359,261 | 83,683,011,249,920 (`2^46.25`) | 260 |
| fp64, 5 blocks | `64` | 8 | 8 | carry only | 2,417,093,711 | 1,310,760,000 | 77,300,774,551,296 | 83,683,011,249,920 (`2^46.25`) | 264 |
| fp64, 5 blocks | `256/9` | 8 | 9 | carry only | 2,417,093,711 | 5,242,920,000 | 70,594,686,360,576 | 76,737,659,663,744 (`2^46.125`) | 264 |
| fp64, 5 blocks | `1543/100` | 8 | 9 | carry only | 2,417,093,711 | 5,242,920,000 | 38,294,859,745,677 | 38,368,829,831,872 (`2^45.125`) | 264 |
| fp32, 7 blocks | `64` | 7 | 7 | carry only | 376,929,884 | 316,462,818 | 7,499,735,464,832 | 8,066,052,865,772 (`2^42.875`) | 135 |
| fp32, 7 blocks | `256/9` | 7 | 8 | carry only | 376,929,884 | 1,265,735,394 | 7,896,474,509,711 | 8,066,052,865,772 (`2^42.875`) | 135 |
| fp32, 7 blocks | `1543/100` | 6 | 6 | carry only | 376,929,884 | 68,769,904 | 1,162,237,966,174 | 1,199,025,932,246 (`2^40.125`) | 134 |
| fp32, 5 blocks | `64` | 8 | 9 | carry only | 1,135,350,370 | 4,090,351,420 | 56,521,190,560,640 | 59,172,824,724,928 (`2^45.75`) | 136 |
| fp32, 5 blocks | `256/9` | 7 | 8 | carry only | 1,135,350,370 | 904,096,710 | 9,803,848,718,792 | 10,460,376,406,240 (`2^43.25`) | 135 |
| fp32, 5 blocks | `1543/100` | 7 | 8 | carry only | 1,135,350,370 | 904,096,710 | 5,318,204,967,104 | 5,703,560,678,796 (`2^42.375`) | 135 |

##### Arithmetic

Every quantity is computed as follows, and an overflow or an out-of-range
shift rejects the schedule in the audit or the proof in the verifier.

- `round(x / Delta) = floor((x + Delta/2) / Delta)` for a signed `x`, with
  the floor toward minus infinity: an arithmetic right shift by `d_t` of
  `x + Delta/2`, on a signed type that holds the sum. `Y`, `theta Q` and
  `Y - theta Q` are below `q/2 + theta Q_cap + Delta/2` in magnitude, and a
  signed type of `W + 2` bits is wide enough for them.
- Arithmetic modulo `M = 2^w` (steps 5 and 6 of the verifier, including the
  inverse of `c_last`) uses wrapping multiplication and addition on an
  unsigned type of at least `w` bits, masked to `w` bits after each
  multiply-add. This is exact because `M` divides the modulus of the type. A
  product of two residues needs up to `2w` bits, 240 at `w = 120`. An
  unreduced product in a type of `W + 8` bits is therefore not allowed.
- The ring `(Z / M)[X] / (X^d + 1)` and the unit test of step 6 need `d` to
  be a power of two (precondition 1).
- The truncation does not form `t + u` in a type of `W` bits, where the sum
  can exceed `2^W`. `(t + u) mod q` is `t + u` when `t < q - u`, and
  `t - (q - u)` otherwise. Both values lie in `[0, q)`, and `q - u` is
  positive because `u < Delta < q`.
- `Delta M = 2^W` is never formed. It occurs only in the identity
  `q = Delta M - theta` of the derivation, which no implementation
  evaluates. `Delta M / 2 = 2^(W-1)` fits `W` bits.
- `p_last = 2^(W-1) + Delta/2 - u_last` lies in
  `(2^(W-1) - Delta/2, 2^(W-1) + Delta/2]`. Because
  `Delta/2 <= 2^(W-17)`, it is positive, fits `W` bits and is below `q`.
- A sent value `v = Delta g + Delta/2 - u` is formed from a `w`-bit `g`.
  `Delta g` is at most `2^W - Delta`, which fits `W` bits and can be `q` or
  more when `Delta <= theta`; one conditional subtraction of `q` reduces
  it. `Delta/2 - u` lies in `(-Delta/2, Delta/2]` and is added as a field
  element.
- The prover derives the wrap from the signed numerator
  `Delta (c_last h) + f - Y`. Here `c_last h` is the integer product of
  `c_last` and the centered `h` in `Z[X]/(X^d + 1)`, not its residue modulo
  `M`. The numerator is below `(omega + 2) 2^(W-1)` in magnitude:
  `|Delta (c_last h)| <= omega 2^(W-1)`,
  `|f| <= B omega Delta / 2 < 2^(W-1)` by precondition 2, and
  `|Y| <= q/2 < 2^(W-1)`. A checked signed type of
  `W + bitlen(omega + 2)` bits holds it. On the shapes of the catalog that
  is 134 bits on fp128, 70 on fp64 and 38 on fp32 (model, section 6 of
  `exact-pricing-output.txt`): a 256-bit integer, an `i128` and an `i64`. A
  type of `W + 2` bits does not hold it. For an honest input `q` divides
  the numerator and `|Q| <= Q_cap` ([The carry](#the-carry)); the prover
  checks both and returns an internal error otherwise. The verifier never
  forms the numerator: it reads `Q` from the payload, and `Y - theta Q`
  stays within `W + 2` bits.
- Both sides of the comparison of `rice`, `x * 10^8` and `12863^2 * 4^k`,
  are checked `u128` products. The search over `k` rejects the schedule
  when the right side overflows.
- An implementation may use any representation that gives the same
  integers. The reference of the tests computes every quantity of this
  list in arbitrary-precision integers and compares.
- `Delta^2`, `mean`, `R`, `R_inf`, `J`, the caps and `V` are checked `u128`
  values. The rational collision bound `ceil(num Gamma^2 J / den)` is a
  checked `u128` product followed by one division. Precondition 6 is the
  statement that none of the following reaches `2^128`: `Delta^2 + 2`; the
  product `B kappa a (Delta^2 + 2)` behind `mean`; `4 mean isqrt_ceil(2 a)`;
  `R`; `J = S + R`; `num Gamma^2 J`; on the infinity route
  `3 B kappa (Delta^2 + 2)` and `8 omega max(tau_T, R_inf)`;
  `theta Q_cap + f_max + Delta`, behind the carry cap; and `theta^2 kappa`
  and the two sides of the comparison of `rice`, behind the Rice parameter
  of the carry. `Delta^2` alone ends the domain at `d_t = 63`. Column (b)
  of the table of [Preconditions](#preconditions) gives the domain for
  each constant on the shapes of the catalog. Table coverage and the
  complete admission, columns (c) and (d), end earlier on every shape.
- Byte and bit counts (`B a w`, the carry budget) are checked `usize`
  products, formed before any division by 8.

Boundary tests, for each field and each carry variant that the field
admits: `Y` at both ends of its range, a carry and a wrap at both caps, a
wrap numerator at both ends of its range, `d_t = 1`, the largest admitted
`d_t`, a coefficient `t = q - 1`, a received `g` with `Delta g >= q`, and
an inner image that is zero. The audit test runs the matrix below on the
Euclidean shapes of the catalog and pins the result that rejects. The rank
is the scheduled rank unless the row names another. "Arithmetic passes"
means that results (a) and (b) hold; such a row is an arithmetic test and
a schedule that the audit rejects, and no key exists for it where (c)
fails (model, section 6 of `exact-pricing-output.txt`):

| Shape | Constant | `d_t` | Result |
|---|---|---|---|
| fp32, rank 7, 7 blocks | `64` | 1 and 7 | admitted, carry only |
| fp32, rank 7, 7 blocks | `256/9`, `1543/100` | 8 | admitted, carry only |
| fp32, rank 7, 7 blocks | `64` | 8 | arithmetic passes; rejected by (d) |
| fp32, rank 7, 7 blocks | each | 16 | arithmetic passes and the table has the key; rejected by (d) |
| fp32 | each | 17 | rejected by precondition 1 (`w = 15`) |
| fp64, rank 8, 5 blocks | `64` | 1 and 8 | admitted, carry only |
| fp64, rank 8, 5 blocks | `256/9`, `1543/100` | 9 | admitted, carry only |
| fp64, rank 8, 5 blocks | `64` | 9 | arithmetic passes; rejected by (d) |
| fp64, rank 8, 5 blocks | `1543/100` | 28 | arithmetic passes and the table has the key; rejected by (d) |
| fp64, rank 8, 5 blocks | `1543/100` | 47 | arithmetic passes; the bound `2^120.575` is above the largest key, `2^84`: rejected by (c) |
| fp64 | `1543/100` | 48 | rejected by precondition 6; preconditions 1 to 4 hold |
| fp64 | `64`, `256/9` | 48 | arithmetic passes; rejected by (c) |
| fp64 | each | 49 | rejected by precondition 1 |
| fp128, rank 4, 6 blocks | `64` | 1 and 8 | admitted, carry and wrap; carry only fails precondition 3 |
| fp128, rank 4, 6 blocks | `1543/100` | 10 | admitted, carry and wrap |
| fp128, rank 4, 6 blocks | `1543/100` | 11 and 14 | arithmetic passes for carry and wrap; rejected by (d) |
| fp128, rank 4, 6 blocks | each | 15 and 20 | `Recomputed` rejected by (a): no carry variant; `Sent` rejected by (d) |
| fp128, rank 4, 6 blocks | each | 21 | arithmetic passes for carry only; rejected by (d) |
| fp128, rank 10, 6 blocks | `64` | 21 | admitted, carry only, at the key `2^72` and the pricing width 266 |
| fp128, rank 4, 6 blocks | `1543/100` | 47 | arithmetic passes for carry only; the bound `2^119.959` is above the largest key, `2^84`: rejected by (c) |
| fp128 | `1543/100`; `256/9`; `64` | 48; 49; 50 | rejected by precondition 6; preconditions 1 to 4 hold for carry only |
| fp128 | each | 113 | rejected by precondition 1 |

##### Carry payload

The carry payload is one vector of signed integers in two *segments*: the
`a` coefficients of `k` in row, coefficient order, with magnitude cap
`inner_carry_cap`; then, in the carry-and-wrap variant, the `a`
coefficients of `Q` in the same order, with magnitude cap `Q_cap`. The
existing codec encodes it: zigzag map, then Golomb-Rice with the one
parameter `inner_carry_rice_low_bits` for both segments, with zero padding
to the end of the last byte.

The quotient cap of a segment with magnitude cap `c` is
`(2 c) >> inner_carry_rice_low_bits`, the value of
`golomb_rice_max_quotient_for_cap`: the largest zigzag image is that of
`+c`, which is `2c`. The verifier decodes the segments in order from one
bit stream, each with its own count and quotient cap, and rejects a unary
run above the segment's quotient cap, a nonzero padding bit, a trailing
byte, and a decoded value above the segment's magnitude cap.

The scheduled values are functions of the schedule:

```text
rice(x)                   = smallest k with x * 10^8 <= 12863^2 * 4^k
V                         = ceil((B + 1) kappa / 12) + 1
inner_carry_rice_low_bits = rice(V)                                             carry and wrap
                          = rice(V + ceil(theta^2 kappa / (12 Delta^2)))        carry only
bits(c)                   = ((2 c) >> inner_carry_rice_low_bits) + 1 + inner_carry_rice_low_bits
inner_carry_payload_bytes = ceil( (a * bits(inner_carry_cap) + a * bits(Q_cap)) / 8 )
```

with the `Q_cap` term only in the carry-and-wrap variant. `rice(x)`
approximates the Rice parameter that minimizes the expected length for a
centered Gaussian of variance `x`
([`rice_parameter_check.py`](evidence/tier1-proof-size-optimizations/rice_parameter_check.py);
Part 6 states how close it is). `V` models the variance of a carry
coefficient, and the second term the variance that an unsent wrap adds. The
choice of parameter affects only the length.

The budget is the length of the vector whose every coefficient is at its
positive cap, which is the longest payload that the per-segment checks
accept. A carry within the caps therefore always fits, and a test encodes
the vectors at both cap endpoints. The budget MUST fit the four-byte length
of the framing; the audit rejects a schedule whose budget is not
representable as a `u32`.

The planner *estimates* the carry body at `ceil(a c_est / 8)` bytes, with
`c_est = inner_carry_rice_low_bits + 2` for carry only and
`c_est = 2 inner_carry_rice_low_bits + 3` for carry and wrap. On the twelve
model cases the estimate is 288 to 864 B, the mean payload of the model is
within 10% of it, and the budget is 840 to 8,848 B (model):

| Case | Estimate | Model mean | Budget |
|---|---|---|---|
| fp128, 6 or 7 blocks, `d_t` 8 to 10, carry and wrap | 288 B | 285 to 289 B | 1,376 to 1,440 B |
| fp128, `d_t = 24`, carry only | 320 B | 326 B | 1,024 B |
| fp64, `d_t` 8 or 9, carry only | 320 B | 299 to 306 B | 2,624 to 2,816 B |
| fp32, ranks 6 to 8, `d_t` 6 to 9, carry only | 448 to 512 B | 436 to 506 B | 4,128 to 8,848 B |
| infinity route, fp128 and fp32, `d_t = 4` | 440 and 864 B | 427 and 880 B | 840 and 3,744 B |

##### Verifier

For a terminal with `d_t >= 1` in the `Recomputed` mode the verifier:

1. unpacks `g_b` for `b < last`, rejects a nonzero padding bit, and forms
   the sent values `v_b` with the dither;
2. decodes `z` ([Wire format](#wire-format) of Part 6) and applies the
   checks of the baseline to it ([Invariant 7](#invariants)): the scheduled coordinate
   cap on the infinity route and on `L2FromLinf`; and on the Euclidean
   route, which schedules no coordinate cap, the 16-bit range of the wire
   and `||z||_2^2 <= S`;
3. computes `Y`;
4. decodes the carry payload and applies the caps of its segments;
5. computes `rhs = round((Y - theta Q) / Delta) + k` modulo `M`, with `Q = 0`
   in the carry-only variant;
6. rejects if `c_last` has an even number of odd coefficients; otherwise
   computes `h = c_last^{-1} rhs` in `(Z / M)[X]/(X^d + 1)`, takes the
   representative of each coefficient in `[-M/2, M/2)`, and sets
   `g_last = h + M/2`;
7. rejects unless the digest of `g_last` equals the bound digest;
8. computes `f = center_q( A z - sum_b c_b v_b )` over all blocks and applies
   the gate on `f`.

In the `Sent` mode the verifier runs steps 1, 2 and 8, with every block
unpacked in step 1. The recovery of the last `e` block and the consistency
check do not change in either mode.

A ring element is a unit of `(Z / 2^w)[X]/(X^d + 1)` exactly when it is a
unit modulo 2. Modulo 2 the ring is `F_2[X]/(X + 1)^d`, whose units are the
elements with an odd number of nonzero coefficients, and the inverse of a
unit `c` there is `c^(d-1)`. Newton steps `x <- x (2 - c x)` lift that
inverse to modulus `2^w`, doubling the precision at each step.

##### Gates

The terminal keeps the checks on `z` of its baseline
([Invariant 7](#invariants)) and gains a separate check on `f`. `S` is the terminal's response cap, frozen by the
schedule as today (`TerminalFoldParams::response_l2_sq_cap`).

**Euclidean route.** The verifier rejects unless `||z||_2^2 <= S`, as today
(`crates/akita-verifier/src/terminal/direct.rs`). It then rejects if any
coefficient of `f` exceeds `isqrt(R)` in magnitude, and then unless
`||f||_2^2 <= R`, with a checked sum:

```text
mean = ceil( B * kappa * a * (Delta^2 + 2) / 12 )
R    = mean + ceil( 4 * mean * isqrt_ceil(2 * a) / a )
J    = S + R
```

`f_max = isqrt(R)`. An accepted pair satisfies `||z||^2 + ||f||^2 <= J`, and
`J` is the bound at which the matrix is priced. `mean` is the expected
value of `||f||^2` when the residuals are uniform. The margin is four
standard deviations of a chi-square variable with `a` degrees of freedom.
It is not four standard deviations of `||f||^2`: the coefficients of `f`
share the challenges, which makes the variance of `||f||^2` larger than
that of the chi-square variable. This spec does not derive by how much. In
the model the gate on `f` fails on 13 of 100,000 residual trials over the
ten Euclidean cases (model). The formula for `R` is normative; the name of
its margin is not.

A separate cap on `f` was chosen over one joint check
`||z||^2 + ||f||^2 <= J`. Both are priced at `J`. With separate caps the
verifier's check on `z`, the backend's admission
(`crates/akita-cpu-backend/src/opaque/fold.rs`), the cap that the prover
passes to its nonce search and the planner's estimate of the `z` payload
all keep `S`, and every implementation accepts the same set. The joint
check is listed under [Alternatives
Considered](#alternatives-considered) with its byte cost.

Boundary tests: `||z||^2 = S` is accepted and `S + 1` with `f = 0` is
rejected; `||f||^2 = R` is accepted and `R + 1` is rejected; a response
with `||z||^2 > S` and `||z||^2 + ||f||^2 <= J` is rejected; a coefficient
of `f` at `isqrt(R) + 1` is rejected before the sum.

**`L2FromLinf` route (Part 3).** The checks on `z` are the coordinate cap,
as on the infinity route. The check on `f` and the formulas are those of
the Euclidean route, with `S = S_implied`.

**Infinity route.** The verifier rejects unless every coefficient of `f` is
at most `R_inf` in magnitude:

```text
R_inf = isqrt_ceil( 3 * B * kappa * (Delta^2 + 2) )
```

A coefficient of `f` is a sum of `B` challenge products of independent
residuals and has variance `B kappa (Delta^2 + 2) / 12` in the uniform case.
`R_inf` is six standard deviations of that model. `f_max = R_inf`.

**Retry.** The dither and the block residuals `r_b` are fixed before the
fold-response nonce search. Each attempt of the search draws fresh
challenges, which makes `z` and `f` fresh at each attempt. The prover's
admission predicate for an attempt gains the gate on `f`, evaluated before
the nonce is committed (`crates/akita-prover/src/protocol/fold_grind.rs`). An
attempt that fails it is skipped like one that fails today's bound, and
exhaustion of `FOLD_RESPONSE_ATTEMPTS` is the same error as today. A response
that passes has a carry within the caps and a payload within the budget. The
predicate therefore needs no further condition. The honest prover applies no
filter beyond the verifier's checks.

**What the model shows, and what the implementation must show.** The model
([`truncation_model.py`](evidence/tier1-proof-size-optimizations/truncation_model.py))
is a heuristic for the residuals. It does not run the protocol, and none of
its three populations is a population of proofs:

- *Residual trials*, 10,000 per Euclidean case and 3,000 per infinity-route
  case. Each samples the residuals directly, uniform and independent, with
  no inner image and no dither behind them, and fresh challenges: from the
  pool of the filtered family on the Euclidean cases, and unfiltered on
  the infinity-route cases. The gate
  on `f` fails on 0 to 3 trials per Euclidean case, 13 of 100,000 over the
  ten Euclidean cases, and on none of the 6,000 trials of the two
  infinity-route cases.
- *Response trials*, 300 per Euclidean case. They share one witness, which
  the model draws from a rounded Gaussian, and one set of residuals. They
  differ in the challenges, drawn from the filtered pool, as the attempts
  of one proof do. None fails either check. They are attempts on one
  input, not 300 inputs.
- *Arithmetic trials*, 6 per case. They share one set of inner images and
  one dither and differ in the challenges, which are unfiltered. The check
  of zero inner images also uses unfiltered challenges.

Every filtered challenge of every trial comes from one pool of 1,500 draws
per family, accepted by a floating-point predicate. The fixed-point
predicate and the candidate stream of the real sampler are not modeled. The
fraction of candidates that the model rejects is a fraction of its sampled
shell candidates, not the rejection rate of the sampler's stream.

Given the residuals of one proof, the mean of `||f||^2` over the challenges
is `kappa sum_b ||r_b||^2`. The identity holds for the ideal distribution
that derives it: independent challenges of the unfiltered family, whose
coefficients are uncorrelated. It is not exact for the filtered family, for
the finite pool of the model, or for the challenges that a nonce search
keeps. Over uniform residuals the gate `R` is 14.1 to
17.1 standard deviations of that conditional mean above its mean. The
figure says that the residuals of one proof rarely move the mean of
`||f||^2` near the gate. It is not a bound on the failure rate of the
attempts of one proof.

The PR of Part 5 MUST measure the real event, as follows.

- *Tuples.* One experiment for each (field, route, mode, carry variant)
  that a schedule of the catalog selects. Each tuple has one representative
  schedule, fixed and listed before the run: among the catalog rows of the
  tuple with the largest `d_t`, the row with the fewest variables, and on a
  tie the first by family name and logical key. Every proof of the tuple
  uses that schedule. The result is a result for that schedule, and the
  report lists the other terminal shapes of the tuple, which the experiment
  does not cover.
- *Proofs.* Each proof has its own witness seed and its own transcript
  seed. The seeds and the number of proofs are fixed and listed before the
  run. A run is not extended after its result is seen.
- *The eligible observation.* A proof contributes one observation: its
  first fold-response attempt at the terminal that passes the baseline of
  [Invariant 7](#invariants). The observation is a
  failure when that attempt fails the gate on `f`. `n` is the number of
  proofs with an eligible observation and `x` the number of failures.
- *What is recorded apart.* The later attempts of a proof share its
  residuals. They are recorded as the number of attempts until acceptance
  and the number of them that failed the gate, and they are not added to
  `n` or `x`. A proof that exhausts `FOLD_RESPONSE_ATTEMPTS` is recorded
  apart. Proofs of a witness whose inner images are zero form a population
  of their own, with their own `n` and `x` and the same rule.
- *Rule.* The part passes when, for every tuple and for the zero-witness
  population of every tuple, the one-sided 95% Clopper–Pearson upper bound
  on `x / n` is at most `10^-3`, and no proof exhausts
  `FOLD_RESPONSE_ATTEMPTS`. With `x = 0` this needs `n >= 2,995`; a run
  with `x >= 1` needs more. The report lists `n`, `x` and the separate
  records per tuple.
- *On a miss.* The part does not merge as specified. The cap of the route
  that missed is widened: `R` on the Euclidean route and on `L2FromLinf`,
  `R_inf` on the infinity route (Risk 7). Every figure that depends on the
  widened cap is recomputed: `J`, the pricing bound and its key, the four
  results of [Preconditions](#preconditions), and the carry caps and
  budgets. The experiment is repeated with new seeds, fixed and listed
  before the new run.

##### Binding argument

This subsection separates what is algebra from what the security review
must establish. This spec does not claim the second part.

**Algebra.** Set `A' = [A | -I_n]`, a matrix of width `m + n`, and
`z' = (z, f)`. Steps 2 and 8 of the verifier are the statement

```text
A' z' = sum_b c_b v_b   (mod q)
```

together with a bound on `z'`: `||z'||_2^2 <= J` on the Euclidean route, and
on the infinity route the coordinate cap on `z` and `|f| <= R_inf`. An
honest sent value satisfies `v_b = A' (s_b, r_b)` modulo `q`. The statement
has the form of today's A check with `A'` in place of `A`, the sent values
in place of the inner images, and the bound on `z'` in place of the bound
on `z`.

**Pricing.** The planner prices the terminal's A matrix at width `m + n`:

- on the Euclidean route and the `L2FromLinf` route, on the Euclidean table
  at `C Gamma^2 J`;
- on the infinity route, on the infinity-norm table at the key `K` of
  step 6 of the [planner rule](#planner-rule): the smallest key that is at
  least `8 omega max(tau_T, R_inf)`. Precondition 6 states the same
  inequality for the audit.

The physical matrix, its input width `m`, and the geometry of the response
do not change. Only the pricing width and the pricing bound do.

**Review list of Part 5.** The maintainer review MUST establish each of
these, for both modes, both carry variants, each extraction constant that a
policy allows, and each of the three routes. The routes include a terminal
on `L2FromLinf`, where `S` is `S_implied`, the verifier checks no Euclidean
norm of `z`, and `J = S_implied + R`:

1. Module-SIS for `[A | -I_n]` with `A` uniform is as hard as Module-SIS for
   a uniform matrix with `n` rows and `m + n` columns, at the parameters of
   the tables. This is the reduction to Hermite normal form. The review
   states the exact distribution the reduction needs, how the setup samples
   `A`, the condition on the rank of the block that becomes the identity,
   and the loss.
2. The fold extraction of
   [`specs/transcript-grinding.md`](transcript-grinding.md) (section "Fold
   extraction from accepting children") applies with `A'`, `v_b` and `z'`:
   two accepting children that differ in one challenge give either a weak
   opening `(s_b, r_b)` of `v_b` under `A'` or a collision of `A'`, and the
   collision bound of
   [`specs/selective-l2-fold-security-sizing.md`](selective-l2-fold-security-sizing.md)
   holds for `z'` with `J` in place of `S`.
3. On the infinity route, the exact bound on a coordinate of the difference
   of two accepted `z'`: the review states it for the `z` part and for the
   `f` part, and confirms that the key `K` with
   `8 omega max(tau_T, R_inf) <= K` covers both, in the case where `tau_T`
   is the larger and in the case where `R_inf` is.
4. The weak opening `(s_b, r_b)` of the sent value projects to the source
   opening `s_b` that the unchanged `e` relation and the consistency check
   use.
5. The terminal still authenticates its source for the backward induction of
   that section. The predecessor needs the witness blocks `s_b` to be fixed
   before its ring-switch and sumcheck challenges. Today `t_b` fixes them
   under `A`; with Part 5, `v_b` fixes the pairs `(s_b, r_b)` under `A'`.
   The sent `g_b`, the dither and the digest of `g_last` are the same in
   every accepting child of one fold, and the data that differ between
   children (`z`, `f`, the carry and the wrap) do not enter the induction.
   The review states the exact common prefix of the transcript that fixes
   the dither and the sent values in every terminal child, up to and
   including the absorb of the truncated inner images and, in the
   `Recomputed` mode, of the digest.
6. No other step uses the equation `t_b = A s_b` exactly. Every step that
   reads `S` or the width for this terminal is in the table of
   [Pricing width and bound](#pricing-width-and-bound): the check on `z`,
   the backend admission, the nonce search and the estimate of `z` keep
   `S`, and the pricing reads `J` and the pricing width. The review
   confirms that the table is complete, and that no step prices a truncated
   terminal at `S` or at width `m`.
7. The digest of `g_last` binds the last block as the digest of `t_last`
   does today, with the collision-resistance term that the terminal spec
   already counts. This obligation exists only in the `Recomputed` mode.
   In the `Sent` mode the proof carries the last block and has no digest.
8. The other accepted data determine the carry and the wrap (preconditions 3
   and 4), which therefore give a prover no freedom.
9. The dither needs no grinding: no soundness step uses it.
10. A matrix that several openings or folds use has one binding target.
    The review confirms that every consumer prices it at the same key,
    rank and width ([Matrix admission](#matrix-admission)), and that the
    pricing width `m + n'` of a truncated terminal applies to a matrix
    that no other consumer prices at `m`.
11. The total security accounting of a schedule with Part 5 on, with every
    term above.

The review records the disposition of every item, and it approves
combinations: each supported combination of route, extraction constant,
mode and carry variant. No schedule selects a nonzero drop count before
maintainers accept the list, and the shipped policy allows truncation only
where every combination that its fields admit is approved
([Schedule, audit and versions](#schedule-audit-and-versions)).

##### Pricing width and bound

A truncated terminal has two widths and two bounds. Each reader takes the
one that its purpose needs:

| Quantity | Value | Readers |
|---|---|---|
| physical width `m` | the columns of `A` | the setup expansion of `A`, the length `N = m d` of `z`, the norm-proof geometry, the witness layout, the estimate of `z` |
| pricing width | `m` when `d_t = 0`, `m + n'` otherwise | the matrix constructors, the explicit-rank admission, the schedule audit, every rebuild of a stored schedule including the migration, `sis_occurrences` (`crates/akita-params/src/schedule/sis_occurrences.rs`), and the catalog security report (`crates/akita-planner/examples/catalog_security.rs`) |
| response cap `S` | as on `main` | the verifier's check on `z`, the backend admission, the cap of the nonce search, the estimate of `z`, and the sum `J = S + R` |
| pricing bound | from `S` when `d_t = 0`, from `J` otherwise; on the infinity route the key `K` of the [planner rule](#planner-rule) | the readers of the pricing width |

On `main`, `sis_occurrences` reports the physical width, which is the
pricing width there. With Part 5 it reports the pricing width and the
pricing bound, so that the security report prices what the audit prices.
`InnerCommitMatrixParams` exposes the two widths under two names.

Audit fixture, on each of the three routes: one fresh terminal
([Matrix admission](#matrix-admission)) stored twice, once without
truncation and once with `d_t >= 1`, at the same rank `n'`.

- On the Euclidean route and on `L2FromLinf` the audit accepts the first
  at width `m` and the bound `ceil(C Gamma^2 S)`, and the second only at
  width `m + n'` and the bound `ceil(C Gamma^2 J)`.
- On the infinity route the audit accepts the first at width `m` and the
  key of `8 omega tau_T`, and the second only at width `m + n'` and the key
  of `8 omega max(tau_T, R_inf)`.

On each route the audit rejects a copy of the second whose rank is
admitted at width `m` and not at `m + n'`, and a copy priced at the bound
of the first. `sis_occurrences` and the security report give `m + n'` and
the second bound for the second.

The infinity-route fixture has both cases of the maximum, on two fp128
terminals of the catalog at the keys of `main` (model, section 6 of
`exact-pricing-output.txt`):

| Terminal | `d_t` | `R_inf` | `8 omega max(tau_T, R_inf)` | Key | Effective width at the rank | Pricing width | Result |
|---|---|---|---|---|---|---|---|
| rank 5, width 512, 22 blocks, `tau_T = 1437` | 0 | | 586,296 | 835,380 | 1,391 | 512 | admitted |
| the same | 4 | 1,100 | 586,296 | 835,380 | 1,391 | 517 | admitted: `R_inf <= tau_T`, the key does not change |
| the same | 5 | 2,193 | 894,744 | 1,670,760 | 245 | 517 | rejected by (d) |
| rank 4, width 256, 6 blocks, `tau_T = 182` | 0 | | 74,256 | 104,244 | 2,144 | 256 | admitted |
| the same | 3 | 291 | 118,728 | 208,692 | 388 | 260 | admitted: the residual raises the key |
| the same | 4 | 575 | 234,600 | 417,384 | 58 | 260 | rejected by (d) |

##### Planner rule

One function searches the terminal. It makes three decisions that `main`
makes in separate places: the choice of the route and the clipping
of the cap in
`crates/akita-planner/src/schedule_params/suffix_dp/terminal.rs`, and the
half-target rule of `TerminalFoldParams::try_from_expanded_group`
([The terminal](#the-terminal) of Part 4 says where each of them goes). The
planner calls the function for every terminal candidate of its suffix
search, and the schedule audit calls its admission on a stored terminal.

The physical geometry is an input: the ring dimension `d`, the width `m`,
the block count `B`, the basis, and the response model of the source. A
candidate is a tuple

```text
( route, C, n', d_t, mode )
```

and the search runs in this order.

1. **Caps.** Compute the caps of the response for each route, from the
   challenge family of that route. No later step changes them. `tau_T` is
   the coordinate cap of the infinity route and of `L2FromLinf`, and
   [The terminal](#the-terminal) of Part 4 holds its construction. On the
   Euclidean route `S` is the cap of `main`, `response_l2_sq_cap` of the
   source moment at the filtered family, and there is no coordinate cap.
2. **Routes.** Take each route that the policy and the geometry admit: the
   infinity route; the Euclidean route where `main` admits it; and
   `L2FromLinf` where the policy tag of Part 3 admits the geometry. Every
   terminal matrix is fresh: no commitment freezes a terminal, and the
   audit rejects a terminal at a frozen position
   ([Matrix admission](#matrix-admission)).
3. **Constants.** On the Euclidean route and on `L2FromLinf`, take each
   extraction constant of the allowed set that the terminal admits; tag 2
   needs `B <= 8`. The infinity route has no constant.
4. **Ranks.** Take each rank `n'` from 1 to `SIS_MAX_MODULE_RANK` (20).
5. **Truncation.** Take `d_t = 0`, and every `d_t` from 1 to `W - 16` in
   each mode that the policy field `inner_image_modes` allows
   ([Schedule, audit and versions](#schedule-audit-and-versions)).
6. **Pricing bound.** For the candidate:
   - on the Euclidean route, the Euclidean key of `ceil(C Gamma^2 S)` when
     `d_t = 0`, and of `ceil(C Gamma^2 J)` otherwise;
   - on `L2FromLinf`, the same with `S = S_implied = N tau_T^2`;
   - on the infinity route, the smallest key `K >= 8 omega tau_T` when
     `d_t = 0`, and the smallest key `K >= 8 omega max(tau_T, R_inf)`
     otherwise. The search raises the key for the residual. It does not
     reject a drop count because the key of the untruncated terminal is too
     small for `R_inf`.
7. **Admission.** The candidate is admissible when the four results of
   [Preconditions](#preconditions) hold; with `d_t = 0` only the last
   applies. Result (d) is the explicit-rank admission of
   [Effective rows](#effective-rows) at the key, the rank `n'` and the
   pricing width, which is `m` when `d_t = 0` and `m + n'` otherwise. It
   reads the effective row of the selected rank. It is not the test that
   the minimum secure rank is at most `n'`: the two differ on the
   infinity-norm table.
8. **Bytes.** Compute the comparison bytes of each admissible candidate:
   - the terminal payload of the canonical function
     (`terminal_response_planner_bytes`): the `z` payload at the estimate
     of Part 6 ([Budget and planner](#budget-and-planner)), the `e`
     section, the `t` section at rank `n'` and `w` bits, the digest, and
     the carry estimate with its four-byte length;
   - the grinding bytes that depend on the candidate: the largest nonce
     length of the fold entry of the terminal's challenges, whose loss
     factor depends on the constant
     ([Policy and selection](#policy-and-selection) of Part 2).

   The complete schedule charges the grinding bytes once. The terminal
   search returns the payload bytes and the grinding plan of the chosen
   candidate apart, and the suffix search adds the cost of the plan as it
   does on `main` (`crates/akita-planner/src/schedule_params/suffix_dp.rs`).
   It does not add the comparison figure of this step.
9. **Choice.** Take the admissible candidate with the smallest tuple

   ```text
   ( comparison bytes, n', d_t, mode byte, route order, constant tag )
   ```

   The route order is 0 for the infinity route, 1 for the Euclidean route
   and 2 for `L2FromLinf`. Among candidates of equal bytes the lowest rank
   therefore wins, then the fewest dropped bits, then `Recomputed` before
   `Sent`, then the route in that order, then the smallest constant tag.

If no candidate is admissible, the terminal candidate is rejected, as an
inadmissible terminal is today.

The objective is the bytes of the terminal, not its rank. On `main` the
terminal takes the route with the lower rank, and the infinity route on a
tie. The two objectives can disagree, and two fixtures pin the search.

The first is a restricted fixture: the Euclidean route only, the constant
fixed at `64`, and only the bytes that depend on the rank and on `d_t`. On
an fp32 terminal with `d = 128`, `m = 128`, 5 blocks, the shell `(31, 0)`
and `S = 100,000,000`, on the eighth-octave ladder, the `t` section, the
digest and the carry take:

| Rank | Best `d_t` and mode | Bytes |
|---|---|---|
| 5 | not secure | |
| 6 | 4, `Recomputed` | 11,364 |
| 7 | 8, `Recomputed` | 11,236 |
| 8 | 9, `Recomputed` | 12,324 |

The lowest secure rank is 6 and the fewest bytes are at rank 7
(ladder-derived, section 2 of `exact-pricing-output.txt`). The search
returns rank 7. On the terminals of the catalog the two objectives agree:
no row selects a rank above its smallest secure rank, at any constant, on
the ladders of 1, 4 and 8 keys per octave (ladder-derived).

The second is a complete fixture, built in the PR of Part 5 and extended in
the PRs of Parts 2 and 3 as the constants and the route arrive. It has one
terminal geometry on which all of these compete: the three routes, the
allowed constants, at least two ranks, `d_t = 0` and both modes. Its
expected result pins the comparison bytes of every admissible candidate,
term by term, and the winner. It includes two candidates whose terminal
payloads differ by at most one byte and whose constants differ in the nonce
length of step 8, so that the grinding bytes decide the order, and the
pair of nonce lengths of 2 and 3 bytes of
[Policy and selection](#policy-and-selection). The geometry and its byte
values are to be measured.

The rank of the terminal also enters the setup size, which the planner's
objective ranks before the bytes. The terminal search does not look at it.
The complete schedule that contains the returned terminal is scored by the
objective like every other, and the terminal's matrix is small next to the
root's.

The estimate of the `z` payload does not depend on `d_t` or on the mode,
because `S` does not. It depends on the route: a single-group
Euclidean-route terminal is counted at the formula `E`, and the other two
routes at the budget.

The schedule stores the route, the constant tag, the rank, `d_t` and the
mode. The audit recomputes the caps and the pricing bound from the stored
tuple, applies the admission of step 7 to it, and rebuilds the matrix
through the explicit-rank constructor. It does not rerun the choice of
step 9. A stored tuple that is admissible and not the cheapest is a valid
schedule; the migrated schedule of
[Keeping the previous schedule](#keeping-the-previous-schedule) is one.

`InnerCommitMatrixParams` gains a pricing width next to its physical input
width. The minimum-rank constructors of `main` pick the minimum rank at
their input width. Each route's constructor gains an explicit-rank form
that takes the physical width, the pricing width and the rank, and applies
the explicit-rank admission of [Effective rows](#effective-rows). The
planner builds every terminal matrix through it, and the schedule audit
rebuilds the matrix through it from the stored tuple. The minimum-rank
constructors remain for matrices without truncation.

What the static scripts cover (model, ladder-derived where a ladder is
named): for every Euclidean terminal shape, every rank from 1 to 20, every
admissible `d_t` and both modes, with the constant fixed at each of the
three values in turn; no shape selects a rank above its smallest secure
rank, and none selects `Sent`. For the eleven infinity-route terminal
shapes, section 6 gives the four results of
[Preconditions](#preconditions) at the scheduled rank with the raised key
of step 6, and the static search of section 3 covers every rank from the
terminal's rank to 20 and both modes at the current key of each terminal.
The re-plans apply the rule at the planned rank and at the constant that
the re-plan selected
([`replan/apply_truncation.py`](evidence/tier1-proof-size-optimizations/replan/apply_truncation.py)).
They truncate the 581 rows whose terminal is on the Euclidean route, and
the script asserts on those rows that the search over every rank gives the
same choice. The 49 rows whose terminal is on the infinity route stay
untruncated in the re-plans. The scripts do not cover the search over the
constant, the grinding bytes of step 8, a terminal on `L2FromLinf`, or the
infinity-route key sized from the cap in a re-plan. Those are to be
measured.

##### Schedule, audit and versions

- `TerminalFoldParams` gains `inner_image_drop_bits` and
  `inner_image_last_block`. `TailSegmentLayout::append_descriptor_bytes`
  writes them as the two bytes of [Modes and their
  encoding](#modes-and-their-encoding) for every terminal, at the place
  that [Serialized layouts](#serialized-layouts) fixes.
  `AKITA_INSTANCE_DESCRIPTOR_VERSION` (6 on `main`) advances.
- `R`, `J`, `R_inf`, the carry variant, the caps, the Rice parameter and the
  byte budget are derived by one function from the schedule. They are not
  stored.
- The canonical candidate builders (`selective_l2_inner_matrix` and
  `l2_from_linf_inner_matrix`, `crates/akita-schedules/src/candidate.rs`)
  and the schedule audit (`crates/akita-schedules/src/audit.rs`) price the
  terminal matrix at the pricing width and bound, and keep the physical
  width for the norm-proof geometry.
- `terminal_response_planner_bytes`
  (`crates/akita-params/src/layout/proof_size.rs`) and the proof-size layout
  count the truncated `t` section and the carry payload with its four-byte
  length. The parser maximum (`expanded_schedule_proof_bound`) counts the
  carry at its budget.
- The planner policy gains `inner_image_modes`, one byte: bit 0 allows the
  `Recomputed` mode and bit 1 the `Sent` mode. The valid values are 0 to 3,
  every other value is rejected where a policy is built or read, and 0 is
  the off state of [Invariant 1](#invariants). The search takes `d_t >= 1`
  only in an allowed mode, and the audit rejects a truncated terminal in a
  mode that the policy does not allow. The policy digest absorbs the byte
  as a `u64`, zero-extended ([Serialized layouts](#serialized-layouts)).
- The [version table](#what-every-pr-contains) lists the constants
  that advance and the PR of Part 5 in which each does. The versioned
  transcript and digest tags hold the version as a literal on `main`. They
  change in the PR that advances `PROTOCOL_VERSION`, through the one
  function of that section.

##### Affected code

| Area | Files |
|---|---|
| Terminal layout and parameters | `crates/akita-params/src/layout/tail_segments.rs`, `crates/akita-params/src/layout/proof_size.rs`, `crates/akita-params/src/schedule.rs`, `crates/akita-types/src/proof/tail_segments.rs` |
| Pricing | `crates/akita-params/src/sis/norm_bound.rs`, `crates/akita-params/src/sis/l2_table.rs`, `crates/akita-params/src/sis/ajtai_key.rs` |
| Grinding plan | `crates/akita-params/src/transcript_grinding.rs`, `crates/akita-params/src/transcript_grinding/plan.rs` |
| Planner and audit | `crates/akita-planner/src/schedule_params/suffix_dp/terminal.rs`, `crates/akita-schedules/src/candidate.rs`, `crates/akita-schedules/src/audit.rs` |
| Prover | `crates/akita-prover/src/protocol/prove/fold/mod.rs`, `crates/akita-prover/src/protocol/prove/suffix.rs`, `crates/akita-prover/src/protocol/fold_grind.rs`, `crates/akita-cpu-backend/src/opaque/fold.rs` |
| Verifier | `crates/akita-verifier/src/fold/mod.rs`, `crates/akita-verifier/src/fold/terminal.rs`, `crates/akita-verifier/src/terminal/direct.rs` |
| Sites, plan and versions | `crates/akita-types/src/fold_sites.rs`, `crates/akita-transcript/src/proof_stream.rs`, `crates/akita-params/src/descriptor_bytes.rs` |

#### Part 6: per-proof Rice parameter

##### Today

`TerminalResponseShape::derive`
(`crates/akita-params/src/layout/tail_segments.rs`) sets
`z_rice_low_bits = wire_rice_low_bits(encoding_scale)`, which for a
positive scale is `max(0, floor(log2(encoding_scale)) - 2)`
(`crates/akita-params/src/tail_golomb_rice_low_bits.rs`). The planner passes
its modeled cap on the largest coordinate as `encoding_scale`, or the
certified cap when there is no model
(`crates/akita-planner/src/schedule_params/suffix_dp/terminal.rs`). The
parameter is fixed when the schedule is made, from a cap on the largest
coordinate. The best parameter for a proof depends on how its coordinates
are spread.

##### Wire format

```text
TerminalZPayload := [k: u8] || golomb_rice_encode_vec(z, k)
```

Let `k_s = z_rice_low_bits` be the scheduled parameter. The schedule audit
MUST reject `k_s > 61`; `main` allows up to 63, and `k_s + 2` must stay a
valid shift of the codec's 64-bit words. The *window* is

```text
k_hi = k_s + 2                    checked addition
k_lo = k_hi - min(k_hi, 6)        that is, max(0, k_hi - 6)
```

seven values at most, and `k_s` is one of them. For a decoded vector `z`,

```text
bits(z, k)   = sum_i ( (zigzag(z_i) >> k) + 1 + k )         unpadded bits, checked sum
canonical(z) = the smallest k in [k_lo, k_hi] that minimizes bits(z, k)
```

The zigzag map and its width are those of the route today
(`golomb_rice_zigzag_width` of the coordinate cap, or of the 16-bit range
when the terminal has no coordinate cap).

One function gives the accepted range of a coordinate and the quotient cap.
The prover's admission, the encoder and the verifier's decoder all call it:

| Terminal | Accepted coordinates | Largest zigzag image | Quotient cap at parameter `k` |
|---|---|---|---|
| scheduled cap `c` (infinity route, `L2FromLinf`) | `[-c, c]` | `2 c` | `(2 c) >> k` |
| no scheduled cap (Euclidean route) | `[-32,768, 32,767]` | 65,535, the image of `-32,768` | `65535 >> k` |

On `main` the decoder of an uncapped terminal uses the cap 32,767 in the
first formula (`decode_terminal_z_golomb_payload`,
`crates/akita-types/src/proof/tail_segments.rs`). The quotient of 65,535 at
`k = 0` is one above `(2 * 32,767) >> 0`, and equal to the cap at every
`k >= 1`. `main` therefore rejects the coordinate `-32,768` at `k = 0` and
accepts it at every larger parameter, while the coefficient type holds it.
Part 6 removes that dependence on the parameter: an uncapped terminal
accepts the whole 16-bit range at every `k`. The check `||z||_2^2 <= S`
bounds the response there, and no route of `main` schedules a coordinate
cap for a Euclidean-route terminal.

The prover sends `k = canonical(z)`. The verifier:

1. rejects a payload of length zero, then reads `k` and rejects unless
   `k_lo <= k <= k_hi`;
2. decodes `z` with `k`, with the quotient cap of the table above for the
   received parameter, and with today's checks on the coordinate cap, the
   padding and trailing bytes;
3. computes `bits(z, k')` for every `k'` of the window in one pass over `z`,
   and rejects unless `k = canonical(z)`.

Step 3 makes the encoding unique: each `z` that fits the budget has one
accepted byte string. The window bounds the unary run of a coordinate, and
the byte budget bounds the total work as today.

In the prover, the backend's admission of a terminal response
(`crates/akita-cpu-backend/src/opaque/fold.rs`) computes `canonical(z)` in
the pass that today counts the bits at the scheduled parameter. It rejects
the attempt when `8 + bits(z, canonical(z))` exceeds eight times the
budget, keeps the canonical parameter in the accepted handle in place of
the scheduled one, and encodes with it.

Tests: the largest valid window (`k_s = 61`); schedules with `k_s` of 62
and 63; a window cut at zero (`k_s < 4`); on an uncapped Euclidean
terminal the coordinate `-32,768` at `k = 0` and at `k = 1`, the coordinate
`+32,767`, and a unary run one above `65535 >> k`; on a capped terminal the
coordinates `-c`, `+c`, `-c - 1` and `c + 1`, for the scheduled cap and for
a cap of 1; the zero vector; a vector whose bit length ties between two
parameters, accepted only with the smaller; a parameter outside the window;
a non-canonical parameter; a missing header; a nonzero padding bit; a
trailing byte.

##### Budget and planner

The budget `z_payload_bytes` grows by one, for the header. Because the
descriptor stores `z_payload_bytes` and `z_rice_low_bits`
(`TailSegmentLayout::append_descriptor_bytes`), the descriptor bytes of every
schedule change, and so does the wire format
([version table](#what-every-pr-contains)). The encoding of a `z` at
its canonical parameter is never longer than its encoding at `k_s`. Hence a
response that fits today's budget fits the new one, and the prover's retry
rate does not rise. The new admission also accepts responses that `main`
rejects; [Invariant 1](#invariants) states the containment and gives an
example.

The three byte quantities change as follows.

- *Parser maximum.* It counts the budget, and grows by one byte per
  terminal group.
- *Estimate.* Today a single-group Euclidean-route terminal is counted at
  `min(budget, E(N, S, k_s))`, and every other terminal at the budget
  ([Notation](#notation)). With Part 6 the first case is counted at

  ```text
  min( budget of main, min over k in [k_lo, k_hi] of E(N, S, k) ) + 1
  ```

  and every other terminal at the new budget. `E` is evaluated on the
  scheduled cap `S` with the integer rounding of its definition. It is a
  bound from the Cauchy–Schwarz inequality over the vectors with
  `||z||_2^2 <= S` and assumes no distribution
  (`crates/akita-params/src/tail_golomb_rice_low_bits.rs`); there is no
  variance model behind it. An infinity-route terminal has no `S`. Its
  count is the budget and grows by the header byte.
- *Measured size.* The payload of a proof is its header byte and its
  encoding at the canonical parameter.

On the fixed schedules of the catalog at `72d0519a4` (static,
`byte-quantities-output.txt`), the estimate of every Euclidean-route row
falls, and the smallest estimate is always at `k_s + 1`:

| Profile | Euclidean-route rows | Change of `proof_bytes` | Mean | Median |
|---|---|---|---|---|
| fp32 | 15 | -57 to -378 B | -143 B | -57 B |
| fp64 | 18 | -900 to -1,022 B | -1,006 B | -1,022 B |
| fp128 | 81 | -480 to -651 B | -505 B | -504 B |

The 12 infinity-route rows grow by one byte each. These are calculations
on the schedules of the base. They are not a reduction on top of a re-plan,
whose schedules differ: because the estimate changes the planner's
comparison between terminal shapes, a regenerated catalog may change
schedules, not only byte counts. The change on a regenerated catalog is to
be measured.

`TerminalResponseShape::derive` has callers outside the planner. Each of them
keeps passing an encoding scale. No caller gains an argument, because the
window is derived from the stored `z_rice_low_bits`.

`rice(x)`, which Part 5 uses for the carry, is an integer rule that
approximates the best parameter for a centered Gaussian of variance `x`.
It is not exact: the crossover between parameters 2 and 3 of the discrete
model is at a standard deviation of `1.2822 * 2^2`, against the rule's
`1.2863 * 2^2`, and at `x = 108,434` the rule gives 9 where 8 is shorter by
about `0.00000393` bits per coordinate (model,
[`rice_parameter_check.py`](evidence/tier1-proof-size-optimizations/rice_parameter_check.py)).
The integer rule is the scheduled policy, and threshold tests pin its value
on both sides of each crossover. Part 6 does not use it: the canonical
parameter is computed from the vector.

##### Effect

Eight proofs of `main` were measured, with the profile example's fixed
seed: `dense_fp32` at 20 and 30 variables, `onehot_fp32` at 31,
`dense_fp64` at 20 and 29, `onehot_fp64` at 32, and `dense_fp128` at 24 and
28. That is five modes; neither fp128 proof is `onehot`. In each, the `z`
payload has 16,384 coordinates and a scheduled parameter of 8 (measured).
The last two columns re-encode the decoded payload of each proof under
Part 6 (re-encoded):

| Profile | Proofs | Payload at the scheduled parameter | Canonical parameter of the decoded payload | Change when re-encoded with the header |
|---|---|---|---|---|
| fp32 | 3 | 20,673 to 20,691 B | 8 | +1 B |
| fp64 | 3 | 22,088 to 22,190 B | 9 | -218 to -265 B |
| fp128 | 2 | 21,256 to 21,282 B | 8 | +1 B |

The three quantities for these proofs, each proof against the row of its
own schedule: the budget is 24,576 B on all eight; the estimate of the row
is 22,644 B on the three fp32 proofs, the budget on the three fp64 proofs
and 23,538 B on the two fp128 proofs; and the measured payloads are 1,953
to 1,971 B, 2,386 to 2,488 B and 2,256 to 2,282 B below those estimates
(measured, `byte-quantities-output.txt`).

Re-encoded under Part 6, the `z` payload of three of the eight measured
proofs is 218 to 265 B shorter and that of five is one byte longer
(re-encoded). These are differences on the payloads of proofs of `main`.
They are not sizes of proofs generated under the new protocol domain, whose
challenges and responses differ; those are to be measured. On the fixed
schedules of `72d0519a4` Part 6 lowers the catalog estimate of every
Euclidean-route row by 57 to 1,022 B (static). The measured dump records
byte sizes. The PR of Part 6 repeats the measurement on
its own build with distinct seeds, over at least these five modes and
`onehot_fp128`, and records for each proof the unpadded bit count at every
parameter of the window, the identity of the generated schedule, and that the
proof verified.

#### Serialized layouts

This section fixes the bytes of every new serialized field. Integers are
little-endian. `push_usize` writes 8 bytes, `push_u32` 4 and `push_u128`
16 (`crates/akita-params/src/descriptor_bytes.rs`). Each layout has a
known-answer test: a fixed input, the expected bytes written out in the
test, and the expected digest where the bytes enter one.

**Planner policy digest** (domain `AKITA-PLANNER-POLICY-V1`). The fields of
`main` keep their order and width. Three fields are appended after the
last field of `main`, `min_offloaded_witness_contraction`, in the order in
which their PRs land. Each is one logical byte, absorbed as a `u64` with
the upper 56 bits zero:

| Order | Field | Valid values | Off value | Added by |
|---|---|---|---|---|
| 1 | `inner_image_modes` | 0 to 3: bit 0 `Recomputed`, bit 1 `Sent` ([Schedule, audit and versions](#schedule-audit-and-versions)) | 0 | the first PR of Part 5 |
| 2 | allowed-constant mask | 1, 3 and 7 ([Policy and selection](#policy-and-selection)): mask 3 from the first PR of Part 2, mask 7 from its second | 1 | the first PR of Part 2 |
| 3 | `l2_from_linf` | 0, 1 and 2: tags 0 and 1 from the first PR of Part 3, tag 2 from its second | 0 | the first PR of Part 3 |

A value outside the column, including a reserved bit, is rejected where a
policy is built or read, and so is a value that the PR at hand does not yet
implement. A policy of `main` has none of the fields. The PR that adds a
field writes it for every policy, also at its off value. The digest of
every policy therefore changes once per field. The `SelectionPolicyId` tag
is a `u32` at the position it has today; its values 16 and 17 replace 14
and 15 ([Keeping the previous schedule](#keeping-the-previous-schedule)).

Byte fixtures: the digest input of one policy at the off values, and of one
policy with `inner_image_modes = 3`, mask 7 and `l2_from_linf = 2`, written
out in the test; and a rejection for each of mask 0, mask 2, mask 8,
`inner_image_modes = 4` and `l2_from_linf = 3`.

**A matrix on the Euclidean route.** The body of `main`
(`crates/akita-params/src/sis/ajtai_key.rs`), then one byte:

```text
profile tag, security policy tag, role tag            3 bytes
"akita-l2-route-v1"                                   17 bytes
table digest                                          32 bytes
ring dimension                                        as on main
push_usize(rank), push_usize(physical width)
push_u128(Euclidean table key)
push_u128(response_l2_sq_cap)
norm-proof shape                                      as on main
extraction constant tag                               1 byte      new, Part 2
```

**A matrix on `L2FromLinf`.**

```text
profile tag, security policy tag, role tag            3 bytes
"akita-l2-from-linf-route-v1"                         27 bytes
table digest                                          32 bytes
ring dimension                                        as on the Euclidean route
push_usize(rank), push_usize(physical width)
push_u128(Euclidean table key)
push_u128(coeff_linf_cap)
extraction constant tag                               1 byte
```

The key is the rounded table key, as on the Euclidean route. The raw bound
`ceil(num Gamma^2 N Z_inf^2 / den)` is not written.
[Matrix admission](#matrix-admission) states how the audit checks the
stored key against the recomputed bound, for a fresh and for a frozen
matrix. The route has no norm-proof shape. The width is the physical width on every route; the
pricing width of a truncated terminal is derived from the terminal's mode
bytes below.

**Opening parameters of a group.** Directly after `num_digits_fold`, in
the instance descriptor and in `GroupOpeningPlan::append_descriptor_bytes`,
for every group ([Encoding and consumers](#encoding-and-consumers) of
Part 4):

```text
push_usize(top_stride)                                8 bytes     new, Part 4
modeled cap present                                   1 byte      0 or 1; any other value is rejected
push_u128(modeled_linf_cap)                           16 bytes    only when the byte above is 1
```

Byte fixtures: one group without a stored cap (9 new bytes) and one with a
cap (25 new bytes).

**Terminal layout.** `TailSegmentLayout::append_descriptor_bytes` writes on
`main` the ring dimension, the group count, six fields per group
(`z_coords`, `e_field_elems`, `t_field_elems`, the coordinate cap or 0,
`z_rice_low_bits`, `z_payload_bytes`) and then `logical_num_elems`. Part 5
appends two bytes after `logical_num_elems`:

```text
... push_usize(logical_num_elems)                     as on main
inner_image_drop_bits                                 1 byte      new, Part 5
inner_image_last_block                                1 byte      new, Part 5
```

`t_field_elems` is the number of ring coefficients of the sent `t` blocks
times the field elements per coefficient, as on `main`: `B - 1` blocks when
the mode is off or `Recomputed`, and `B` blocks in the `Sent` mode.
`logical_num_elems` stays the sum of `z_coords`, `e_field_elems` and
`t_field_elems`. Neither counts bits: the packed byte length of the `t`
section, the digest and the carry budget are derived from these fields and
the two mode bytes by the one function of
[Schedule, audit and versions](#schedule-audit-and-versions), and are not
stored. `z_payload_bytes` includes the header byte of Part 6.

**Dither entry of the grinding plan.** A run is written by
`GrindingRun::append_canonical_bytes`
(`crates/akita-params/src/transcript_grinding.rs`): the site, the loss
factor, the two bit counts and the multiplicity. The dither run is 23
bytes:

```text
17                                                    site tag, 1 byte; tags 0 to 16 are in use
push_u32(level)                                       level of the predecessor fold
loss_factor = 0                                       u64
grind_bits = 0, nonce_bits = 0                        1 byte each
multiplicity = 1                                      u64
```

It has no `challenge_set_bits` field, which only a fold-challenge-work run
writes. The plan's policy bytes change with
`GRINDING_QUERY_POLICY_REVISION`. `GRINDING_ENCODING_VERSION` (5 on `main`)
does not advance in any part: no part changes the byte layout of a run or
of the 17 policy bytes. The dither run has the layout of the existing runs
with a new site tag, and the revision of the query catalog records the new
kind and the loss factor of Part 2.

**Commit-phase parameters, version 5** (the second PR of Part 3). The
codec is `GroupCommitPhaseParams` in
`crates/akita-types/src/proof/commitment.rs`. Version 5 inserts one route
byte directly after the inner digit count and gives route 1 two more
fields after the key. Everything else is the sequence of version 4:

```text
version = 5                                           u8
num_vars, num_polynomials, the three block counts,
  outer_slice_count                                   u64 each, as in version 4
inner log_basis                                       u32
inner num_digits                                      u64
route                                                 u8          new: 0 infinity route, 1 L2FromLinf
modulus-profile tag, security-policy tag, role tag    u8 each     the role is Inner
table digest                                          32 bytes    of the table of the route
ring dimension                                        u32
rank, width                                           u64 each
key                                                   u128        coeff_linf_bound on route 0, the Euclidean table key on route 1
coeff_linf_cap                                        u128        route 1 only
extraction constant tag                               u8          route 1 only
outer log_basis, outer num_digits, the outer matrix
  key and the commitment rows                         as in version 4
```

The domain strings of the instance descriptor (`akita-l2-route-v1`,
`akita-l2-from-linf-route-v1`) are not part of this codec. The reader
rejects a version other than 5, a route byte other than 0 or 1, a constant
tag that the policy does not allow, and trailing bytes. Byte fixtures: one
commitment on each route, with the expected bytes written out, and a
version-4 byte string that the reader rejects.

**Proof bytes.** The carry payload and the `z` payload have a four-byte
length in the native proof stream and an eight-byte length in
`TerminalResponse::append_wire_segments`
([Modes and their encoding](#modes-and-their-encoding)). The header byte of
Part 6 is the first byte of the `z` payload in both. Known-answer tests pin
one terminal response in each framing, for each mode of Part 5.

### Alternatives Considered

1. **The Rice parameter from the response model, with no header.** The
   planner can store the model's minimizer in place of the cap-based rule.
   The *model's minimizer* of a Euclidean-route terminal is the parameter
   with the fewest expected Rice bits for a centered discrete Gaussian of
   variance `39 S / (40 * 1.03 * N)`, the Gaussian model of the response in
   the census. The estimate `E` does not use that model: `E` is a
   Cauchy–Schwarz bound ([Budget and planner](#budget-and-planner)). The
   census computes the minimizer with the variance rounded to the nearest
   thousandth, where a value halfway between two thousandths goes to the
   even one, and with a search of three parameters on each side of the
   scheduled one. On equal model costs it takes the smallest parameter. The
   integer rule `rice(ceil(3900 S / (4120 N)))` of Part 5 gives the same
   parameter on all 114 Euclidean-route terminals (model,
   [`rice_parameter_check.py`](evidence/tier1-proof-size-optimizations/rice_parameter_check.py)),
   and the alternative would store that integer rule, which has no rounding
   and takes the smallest parameter by its definition. An infinity-route
   terminal has no `S` and no such model. It would keep the cap-based
   parameter, and every comparison of this alternative counts an
   infinity-route terminal at its unchanged scheduled parameter. The
   alternative costs no byte and no verifier work, and it
   fixes the fp64 terminals, where the scheduled parameter is one below the
   model's minimizer on all 18 (model). It cannot follow a proof whose
   response is spread differently from the model. On the eight measured
   proofs the canonical parameter of the decoded payload equals the
   model's minimizer. There this alternative would save the same bytes, and
   one byte more on every proof (re-encoded). Those proofs use one
   seed per mode. The acceptance criteria measure at least 20 proofs per mode
   with distinct seeds. If the canonical parameter equals the model's
   minimizer on every one of them, the implementation PR reports it, and
   maintainers choose in that PR between the header and this alternative.
2. **A different entropy code for `z`.** After Part 6 the Rice code is 168 to
   342 bytes above the entropy of the response model, at most 0.5% of a row
   (model). An arithmetic coder against the response model would recover
   most of that, with a table lookup per coordinate on the verifier path. It
   can be added after Part 6 without interaction.
3. **A quarter-octave Euclidean ladder, or a sixteenth-octave one.** At 4, 8
   and 16 keys per octave in the dense interval the table has 192, 336 and
   624 keys on fp64 and fp128, and 159, 287 and 543 on fp32: the powers of
   two outside the interval do not multiply (census). On the catalog it
   leaves 6 fp32 folds one rank above the exact bound under `1543/100` and 2
   fp64 folds under `256/9`; the eighth-octave ladder leaves one of those
   fp64 folds (exact). In Part 5 it drops one bit less on three terminal
   shapes, each under one constant: 192 B on the 7-block fp128 terminal at
   `1543/100`, 576 B on the 7-block fp32 terminal at `1543/100`, and 320 B on
   the 6-block fp64 terminal at `64` (ladder-derived). Re-planned alone, it
   shortens 1 fp128 row where the eighth-octave ladder shortens 22 (re-plan).
   Re-planned alone, a sixteenth-octave ladder shortens 23 fp128 rows in
   place of 22; its largest saving on an fp128 row is 2,874 B, and the
   eighth-octave ladder's largest on fp128, on a different row, is 1,910 B.
   On fp64 the largest saving is 2,537 B under all three ladders, and it is
   the largest of the eighth-octave ladder over the catalog. With `256/9` the
   sixteenth-octave ladder shortens the fp64 rows by 73 B more on average and
   changes no fp32 or fp128 row (re-plan). The ladder density is one constant
   of the key function. Part 1 states when the PR moves to a different
   density.
4. **Truncation without the dither, rounding to the nearest multiple.** The
   residual of an inner image `A s_b` is then a function of the image
   alone. It is close to uniform only where the image is close to uniform
   over the field, which needs more than a witness that does not depend on
   `A`: an all-zero block is independent of `A` and has residual zero, and
   a short witness under a matrix of low rank is another case to decide.
   Even for a uniform image the residual is not exactly uniform, because
   the modulus is not a multiple of `Delta`. This spec has no bound for
   either effect. It
   saves the dither squeeze and its plan entry. It gives up the model for
   other inputs: with residuals at the edge of the range, `||f||^2` is 2.98
   times the model mean, where the cap `R` is 1.25 times the mean (model,
   fp64 case). Finding such a witness means prescribing the low bits of
   `A s_b`. Part 5 keeps the dither because it costs no proof bytes.
5. **Sending the top bits of the last block instead of the carry.** This is
   the `Sent` mode. On the fp128 terminal shape at `w = 120` it adds
   `a w / 8 = 3,840` B of inner image and removes the 32-byte digest and the
   carry of about 290 B. The planner compares the two by bytes. `Sent` needs
   no inverse modulo `2^w`, which `Recomputed` adds. Both modes recover the
   omitted `e` block with the inverse of `c_last` modulo `q`, as `main`
   does.
6. **A deterministic residual cap on the infinity route.** The residual is at
   most `B omega Delta / 2` with certainty. Before rounding, that bound is
   `omega sqrt(B) Delta / (2 sqrt(3 kappa) sqrt(Delta^2 + 2))` times the
   six-standard-deviation cap `R_inf`, which tends to `omega sqrt(B) / (2
   sqrt(3 kappa))` for a large `Delta`. It leaves room for a dropped bit on 2
   of the 11 infinity-route terminal shapes, where it saves 396 B and 7,052 B
   (static, current-key); `R_inf` saves bytes on 9 of the 11.
7. **Averaging challenge L1 norms on the infinity route.** The lines of
   Part 2 could be extended to dense challenge shells to tighten the
   infinity-norm extraction constant below 8. This spec has no calculation
   of the resulting constant. Its size and its effect on ranks are to be
   measured: a proposal of this alternative MUST come with a script that
   derives the constant for every production challenge family and counts,
   on the census, the matrices whose rank falls, next to the counts of
   Part 3 on the same matrices.
8. **One joint check `||z||^2 + ||f||^2 <= J` on a truncated Euclidean
   terminal.** It is priced at the same `J` as the separate caps of Part 5
   and accepts more responses. The verifier, the backend admission, the
   nonce search and the planner's estimate of `z` would then all use `J` in
   place of `S`. The counted estimate of `z` over the window of Part 6,
   which is clipped at the budget, grows by 587 to 1,990 B on the six
   Euclidean terminal shapes; the formula `E` before the clip grows by 587
   to 2,201 B (ladder-derived). The Part 5 saving on the same shapes at the
   same settings is 988 to 4,252 B. The joint check accepts some attempts
   that the separate checks reject, which would shorten the nonce search.
   That benefit is not measured. Part 5 keeps the separate checks: they
   leave every reader of `S` unchanged, and the check on `z` keeps the
   failure rate of `main`. A proposal of this alternative MUST come with
   the measured number of attempts under both rules.

## Documentation

- [`book/src/how/verifying/terminal.md`](../book/src/how/verifying/terminal.md):
  the truncated A check, the carry, the gates and the Rice header (Parts 5
  and 6).
- [`book/src/how/security.md`](../book/src/how/security.md): the ladders
  and effective rows (Part 1), the policy constant (Part 2), the
  `L2FromLinf` route (Part 3), the stride diameter (Part 4), and the pricing
  of the widened terminal matrix (Part 5).
- [`book/src/how/transcript.md`](../book/src/how/transcript.md) and
  [`specs/transcript-grinding.md`](transcript-grinding.md): the dither site
  and its plan entry, the carry site, and the loss factor of `1543/100`.
- [`specs/selective-l2-fold-security-sizing.md`](selective-l2-fold-security-sizing.md):
  the constant, the `L2FromLinf` route, and the ladder, as each lands.
- [`specs/fold-linf-rejection.md`](fold-linf-rejection.md): the stride and
  the admission interval (Part 4).
- [`specs/recompute-last-terminal-block.md`](recompute-last-terminal-block.md):
  a note that Part 5 amends it, when Part 5 merges.
- [`docs/verifier-contract.md`](../docs/verifier-contract.md): the new
  rejection paths of Parts 5 and 6.
- This spec: record the result of each security review, and set the status
  of each part as it lands. The Book pages state the design from the code
  and this spec.

## Execution

Status of each part: all six are proposed. Each part is one or two PRs to
`main`.

### Order

1. **Part 1.** Regenerate both tables on the finer ladders, register the
   coverage, add effective rows to both lookups, and regenerate the
   artifacts. It needs no security review, and every later part reads its
   tables. Because it is the first PR that regenerates artifacts, it also adds
   the migration, the option `--previous-schedules` and the selection tags
   16 and 17 of
   [Keeping the previous schedule](#keeping-the-previous-schedule).
2. **Part 6.** The header, the canonical check and the planner estimate.
3. **Part 4.** The stride in the opening parameters, its consumers, the
   terminal's pricing from its cap, and the regenerated artifacts.
4. **Part 5**, after maintainers accept its review list, in two PRs. The
   first adds the schedule fields, the pricing width, the planner rule and
   the grinding kind, with `d_t = 0` in every schedule. Its audit rejects a
   nonzero drop count in every schedule, whatever its source: the planner,
   the migration, or a schedule that a caller supplies. The second adds the
   prover and the verifier and lets the planner select `d_t >= 1`.
5. **Part 2**, after maintainers accept its review list. One PR adds the
   policy field, the per-matrix tag and the regenerated artifacts with
   `256/9` allowed. The value `1543/100` follows as its own PR.
6. **Part 3**, in two PRs. The first adds the route, the two family
   dispatches and the measured cost of the filtered draw, with policy tags
   0 and 1 only: the geometry of today's Euclidean route. The second sets
   tag 2 when maintainers accept items 3 and 10 of the Part 2 list. It adds
   the filtered packing family through the resolver, the root and the
   frozen commitments, and version 5 of the commit-phase parameters.

Every PR that adds an option rejects, in the audit, each value of the
option that its code does not implement or that no accepted review covers,
for every schedule and policy that it reads.

### What every PR contains

A PR that changes a schema, a version constant, a policy or selection
identity, a table, or a generated schedule MUST change all of them that it
affects in the same PR, so that every merged commit passes CI:

- **Part 1** updates the tests that pin power-of-two keys and the number of
  covered cells, the table digests, the selection policy tags, the golden
  proof digests (`crates/akita-pcs/tests/golden_proof_digests.rs`), and the
  artifacts.
- **Part 6** updates the transcript-version fixture, which pins
  `PROTOCOL_VERSION = 8`, the versioned tags, the descriptor version, the
  known-answer vectors, and the artifacts, whose stored `z_payload_bytes`
  changes.
- **Part 4** updates the descriptor version and the artifacts.
- **The first PR of Part 5** changes serialized schedule data with truncation
  off (the two mode bytes, the dither kind's revision and the policy field
  `inner_image_modes` at 0). It therefore updates the descriptor version,
  `GRINDING_QUERY_POLICY_REVISION`, the policy digest and the artifacts.
  The second updates `PROTOCOL_VERSION`, the vectors and the artifacts.
- **Part 2.** The PR that adds the policy field changes the policy digest
  and therefore regenerates the artifacts too.
- **Part 3** updates `PROTOCOL_VERSION`, the descriptor version, the policy
  digest and the artifacts in its first PR. Its second PR updates
  `PROTOCOL_VERSION` again, because the meaning of the coefficient-packing
  draw changes, and the version of the commit-phase parameters.

Every PR that changes the bytes of a bound instance runs
`crates/akita-pcs/tests/golden_proof_digests.rs` and updates its fixtures.
That includes Part 1, whose table digests enter the instance.

**Versioned tags.** On `main` the protocol version is a literal in six
tags, next to the constant: `akita-pcs/transcript/v8/sha3`,
`akita-pcs/transcript/v8/keccak`, `akita-pcs/standalone-session/v8`,
`akita-pcs/commitment-digest/v8`, `akita-pcs/native-context/v8`
(`CONTEXT_DOMAIN`) and `akita-pcs/field-digest/v8`
(`crates/akita-transcript/src/proof_stream.rs` and
`crates/akita-transcript/src/proof_stream/digest.rs`). Each tag is 32
bytes, filled with zero bytes after the text. Tests pin the literals
(`crates/akita-transcript/src/proof_stream/tests.rs`,
`crates/akita-pcs/tests/golden_proof_digests.rs`). The PR of Part 6, which
is the first to advance `PROTOCOL_VERSION`, replaces the six literals by
one `const` function. The function formats a tag from its prefix,
`PROTOCOL_VERSION` and its suffix into 32 bytes, and it fails to compile
when the text is longer than 32 bytes. Later PRs change the constant only.
The step from 9 to 10 is the first with two digits:
`akita-pcs/standalone-session/v10` is 32 bytes of text with no zero byte
after it, and it is the longest of the six. A test formats the six tags at
versions 9, 10 and 99, and the tests that pin the tags pin them at the
current version.

The version constants and tags, by part. This table is the one statement
of which constant advances with which part; the parts refer to it:

| Constant | Advances with |
|---|---|
| `PROTOCOL_VERSION` (8) | Part 6, the second PR of Part 5, and each of the two PRs of Part 3, by one each |
| `GroupCommitPhaseParams::VERSION` (4) | the second PR of Part 3, to 5 |
| `AKITA_INSTANCE_DESCRIPTOR_VERSION` (6) | Parts 2, 3, 4, 5 and 6 |
| `GRINDING_QUERY_POLICY_REVISION` (5) | the first PR of Part 5, for the dither entry; the PR of Part 2 that first lets a schedule select `1543/100`; and again whenever the reviewed accounting of a constant changes |
| `GRINDING_ENCODING_VERSION` (5) | no part ([Serialized layouts](#serialized-layouts)) |
| table digests | Part 1 |
| policy digest | Part 1 (the new `SelectionPolicyId` values below), and Parts 5, 2 and 3 (one new policy field each) |
| `SelectionPolicyId` tags 14 and 15 | Part 1: tag 16 replaces 14 and tag 17 replaces 15 ([Keeping the previous schedule](#keeping-the-previous-schedule)) |
| grinding site tag 17 and site family 117 | the first PR of Part 5 ([Dither](#dither)) |
| extraction constant tags 0, 1, 2 | Part 2 ([Policy and selection](#policy-and-selection)) |

Each such PR regenerates with the snapshot options named, since the
default invocation of `scripts/generate-schedule-artifacts.sh` writes
neither snapshot:

```bash
scripts/generate-schedule-artifacts.sh --previous-schedules ../akita-base/artifacts --catalog-snapshot artifacts/schedule-catalog.tsv --planner-cost-snapshot artifacts/schedule-planner-cost.tsv
```

`../akita-base` stands for a checkout of the PR's base commit
([Keeping the previous schedule](#keeping-the-previous-schedule)).

and it MUST pass, at its head commit, the drift job of
`.github/workflows/ci.yml` (the trusted-artifact guards, the regeneration
with `--require-catalog-baseline-match` and `--planner-cost-baseline`, the
`diff` of `artifacts/schedules`, and `catalog_security -- --check`) and the
workspace test pass of `.github/workflows/full-tests.yml`. The planner-cost
check rejects an added or removed key and a counter that grows by more
than 25%; a PR whose search grows past that updates the snapshot and states
the growth.

Each PR reports the change of `proof_bytes` for every catalog row against
its base, next to the re-plan figure of this spec for the same setting.

The census of this spec is tied to `72d0519a4` and stays as it is. A PR that
regenerates artifacts writes its comparison to a new file next to it.

### Keeping the previous schedule

This is the mechanism behind Invariant 4. For each `(family, logical_key)`
the generator has a limit and two candidates.

**The limit.** `limit = base.proof_bytes + allowance`. `base.proof_bytes`
is the row's value in the previous catalog that the regeneration reads.
The allowance is nonzero in one case only: the regeneration crosses from
the schema without the header of Part 6 to the schema with it. There it is
one byte for each terminal `z` payload that the previous catalog counts at
its budget. In every other regeneration it is zero, including every
regeneration whose previous artifacts already have the header. The
generator takes the case from the schema of the artifacts that it reads,
not from an option.

Example. A row has 100 B at the base, M takes 101 B, and the objective
prefers a P of 102 B. In the header PR the limit is 101 B, P is above it,
and the generator writes M. A later regeneration reads that output: the
limit is 101 B with allowance zero, and P stays above it. An allowance
applied a second time would give 102 B and admit P.

No maintainer override of the limit exists: a row above the limit fails
the regeneration, and the PR changes the code or the policy until the row
is within it.

**M, the migrated schedule.** The generator reads the row's schedule from
the previous artifacts and rebuilds it under the new code.

- *Input.* The option `--previous-schedules <dir>` names an `artifacts`
  tree: `schedules/*.aks` and `schedule-catalog.tsv`. The generator reads
  it completely before it writes any output, so that the directory may be
  the output directory.
- *Reader.* The migration reads two schemas: the current one, for a
  regeneration from artifacts of the same schema, and its immediate
  predecessor, the schema of the base commit of a PR that changes the
  schema. It rejects every older one. The predecessor decoder is read-only
  and yields the skeleton below. An option that the old schema lacks takes
  its off value: the ordinary gadget with no stored modeled cap, `d_t = 0`,
  constant tag 0, and the route as stored. The decoder is used by the
  migration and by the base-limit check below. No prover or verifier path
  reads it, and the next PR that changes the schema replaces it.
- *Policy identity.* A previous artifact is accepted under the current
  policy identity, or under its predecessor image: the digest that the
  base commit computes for the same policy, without the fields that the PR
  adds, and in the PR of Part 1 the selection tag 14 for 16 and 15 for 17.
  An artifact under any other policy digest or selection tag is rejected.
- *Skeleton.* Frozen: the fold levels, the ring dimensions, the block
  split, the bases, the digit counts, the opening methods, the challenge
  families, the routes, and every per-schedule option of this spec at the
  value the schedule has.
- *Rebuild.* Everything else is rebuilt level by level by the canonical
  functions, first the ranks and then what follows from them: lengths,
  witness dimensions of the next level, setup sizes, response caps,
  descriptors, grinding plan and byte estimate. A fresh matrix is rebuilt
  at its minimum rank under the new tables; a terminal with `d_t >= 1` is
  rebuilt at its stored rank through the explicit-rank constructor. A
  frozen matrix is not rebuilt: it takes the key, the rank, the route and
  the constant of the producer row that the generator wrote (see
  *Producers first* below), and [Matrix admission](#matrix-admission)
  decides whether the consuming fold admits it.
- *Validity.* If a frozen value is infeasible after the rebuild (a digit
  count that no longer covers a cap, a matrix with no secure rank, a
  witness that no longer fits its level, a frozen matrix that the
  consuming fold does not admit), M is invalid. The migration does not
  repair it by changing the skeleton. M is also invalid when the full
  schedule audit rejects it.

This is new code. `find_adapted_schedule`
(`crates/akita-planner/src/planner.rs`) is not this migration: it runs a
guided search from a catalog row that the caller approves, for a
precommitted request, and it falls back to the full search when the guided
search finds nothing. The migration searches nothing.

**P, the planner's schedule** for the row under the new policy, audited as
today.

**Producers first.** Some rows depend on another row. The generator builds
a grouped request with the commitment that a scalar producer row planned
(`crates/akita-planner/src/generated_families.rs`), and the
materialization attaches the preplanned producer schedule
(`crates/akita-planner/src/emit/mod.rs`). The generator therefore works in
dependency order:

1. It chooses between M and P for every producer row first.
2. It builds the request of every dependent row from the producer
   descriptor that it wrote. Both candidates of a consumer use that
   descriptor: P is planned against it, and M takes its frozen matrices
   from it.
3. M of a consumer is invalid when the written producer is incompatible
   with the consumer's skeleton, that is, when
   [Matrix admission](#matrix-admission) rejects a frozen matrix of the
   producer under the consumer's stored digit counts, chunk count, family
   or route. The generator does not go back and change the producer.
4. No written row refers to a producer descriptor that the generator did
   not write.

**Every base row stays.** Every `(family, logical_key)` of the previous
catalog MUST be present in the output. On `main` the materialization drops
some rows whose planning returns `UnsupportedSchedule`
(`crates/akita-planner/src/emit/materialize.rs`). That filter applies only
to a row that is new in the PR. For a row of the previous catalog the
generator writes M or P, or fails.

**Choice.** Each candidate is judged alone, against the limit and the
audit. The objective is compared only between candidates that pass, and
only on its numeric components (the setup capacities, the exact score, the
bytes and the legacy tie-break). The stride vector and the descriptor
bytes, which order the planner's own candidates
([Stride selection](#stride-selection)), do not decide between M and P.

| M | P | Written | Reported in the PR |
|---|---|---|---|
| valid, within the limit | within the limit | the one with the smaller numeric components; M when they are equal | |
| valid, within the limit | above the limit | M | the row, both tuples, both byte counts |
| invalid, or above the limit | within the limit | P | the row, the check that M failed, both byte counts |
| invalid, or above the limit | above the limit | nothing: the regeneration fails | the row and both reasons |

A row of the previous catalog where the planner finds no schedule, or
where P fails the audit, fails the regeneration, also when M is valid. A
row that is new in the PR has no base row, no M and no limit, and the
generator writes P.

On equal numeric components the generator writes M, so that a row does not
change without a gain. The rule also turns down a schedule that the objective
prefers and that is longer than the limit, such as the one with half the
first direct setup capacity on `fp32_dense_recursive` at 28 variables
(+815 B, re-plan).

`SelectionPolicyId` (`crates/akita-schedules/src/runtime.rs`) gains two
values with new tags for the two existing objectives with this rule: tag 16
for the objective of tag 14
(`MinFirstDirectSetupThenExactProofAndWorkV5`) and tag 17 for the objective
of tag 15 (`MinPaddedSetupEnvelopeThenFirstDirectThenExactProofAndWorkV6`).
Tags 14 and 15 retire, since a tag is never reused. The tags, the option
and the migration land in the PR of Part 1, which is the first to
regenerate artifacts.

**Which input.** A PR regenerates with `--previous-schedules` set to the
`artifacts` tree of its base commit. CI runs two jobs.

- *Fixed point.* The drift job regenerates with the checked-in artifacts
  of the PR's head as the previous artifacts. That is a regeneration from
  the same schema, with allowance zero. A checked-in schedule migrates to
  itself, and the limit of the run is the checked-in value, which the
  schedule meets. The checked-in artifacts are therefore a fixed point, and
  the `diff` of the drift job stays empty. This job shows that the output
  is reproducible. It cannot show that the PR met the limit of its base,
  because its input is the PR's own output.
- *Base-limit check.* A separate job reads the artifacts of the merge base
  with the migration's reader and the catalog of the head. For every
  `(family, logical_key)` of the base it requires that the row is present
  at the head and that `proof_bytes(head) <= proof_bytes(base) + allowance`,
  with the allowance of **The limit** for the pair of schemas of base and
  head. It runs no planner.

Apart from the one allowance of the header, the limit only falls or stays
from one regeneration to the next. Repeated regeneration therefore cannot
grow a row.

The rule also gives the fallback per option. M carries only values that an
earlier accepted PR selected. The planner's search for P is limited to the
values that the policy allows, and the policy allows `256/9`, `1543/100`,
a nonzero drop count and the `L2FromLinf` tags only after the reviews named
in those parts. An audit that rejects an option value rejects it in M as
well: in the first PR of Part 5 no source can supply a nonzero drop count.

Tests of the generator, each on a small fixture catalog:

1. each of the four lines of the table, with the written schedule and the
   report asserted;
2. equal numeric components: M is written. In a regeneration from the
   same schema the output bytes equal the input bytes. In a regeneration
   that crosses a schema the bytes change, and the test compares the
   decoded skeleton;
3. P fails the audit while M is valid: the regeneration fails;
4. M with an infeasible frozen digit count: M is invalid and is not
   repaired;
5. the fixed point: a regeneration whose previous artifacts are its own
   output reproduces the entire output byte for byte, the schedules, the
   catalog and the planner-cost snapshot;
6. a previous artifact in the current schema and one in the schema of the
   base commit are read, and one in an older schema is rejected; an
   artifact under the selection tag 14 or 15 is read in the PR of Part 1,
   and one under an unknown policy digest is rejected;
7. in the Part 6 header PR, a row at the limit with its allowance is
   accepted and a row one byte above it fails; and the example of
   **The limit** (100, 101 and 102 B): the header regeneration writes M,
   and a regeneration from its own output does not write the 102 B
   schedule;
8. the previous directory equal to the output directory gives the same
   output as a separate directory;
9. a migrated producer with two consumers, one of them with a planned
   candidate that was built against a different producer descriptor: both
   written consumers refer to the written producer descriptor;
10. a consumer whose stored skeleton the written producer does not admit:
    its M is invalid and P is written, or the regeneration fails when P is
    above the limit;
11. a row of the previous catalog whose planning returns
    `UnsupportedSchedule` and whose M is invalid: the regeneration fails
    and does not drop the row;
12. the base-limit check: it fails on a head catalog that lacks a base row,
    and on one with a row one byte above its limit.

### Measurements every PR reports

The 2% rule of the acceptance criteria is measured as follows.

- *Verifier and prover time.* The workflow
  `.github/workflows/profile-bench.yml` as it is: runner
  `GitHubRunner-Large-Public`, its profile build, its base cases
  (`dense_fp32:30:1`, `onehot_fp32:31:1`, `dense_fp64:29:1`,
  `onehot_fp64:32:1`, `dense_fp128:28:1`, `onehot_fp128:33:1:direct`,
  `onehot_fp128:33:1:recursive`), 3 measured runs after 1 warmup
  (`AKITA_BENCH_RUNS = 3`, `AKITA_BENCH_WARMUPS = 1`), the median of the
  runs, and the merge base as baseline, with head and baseline interleaved.
  The label `run-benchmarks` starts it. Head and baseline use the same
  seeds.
- *Recursion-verifier cycles.* The cases of
  [`profile/akita-recursion/README.md`](../profile/akita-recursion/README.md):
  `onehot_fp32:30:1`, `onehot_fp64:30:1`, `onehot_fp128:36:1:direct` and
  `onehot_fp128:36:1:recursive`, on head and on the merge base.
- *Part 2.* Prover time and the number of nonce attempts at each grinding
  site, on the same cases, because the loss factor of `1543/100` adds work.
- *Part 3.* The verifier time and the recursion cycles of the filtered
  challenge draw on a fold that uses the route. The part is accepted when
  the total stays within the 2% rule, or when maintainers accept the
  measured cost against the measured bytes in the PR.
- *Part 4.* The acceptance rate of the fold-response search, measured as
  follows.
  - *The event.* One nonce is searched per fold, jointly for all groups of
    the fold (`crates/akita-prover/src/protocol/fold_grind.rs`). A *probe*
    is one candidate nonce at one fold. A probe succeeds when the challenge
    draw succeeds and every group's response passes its admission. The
    denominator of a rate is every probe at the fold, including the probes
    of a proof that exhausts `FOLD_RESPONSE_ATTEMPTS` (4,096). The search
    of `main` stops a probe at the first group that fails. The measurement
    build evaluates every group of every probe and records, per group,
    whether its own admission passed. Those per-group rates are
    diagnostics. The rule below uses the joint rate.
  - *Path of a group and of a fold.* A group is *modeled* when its
    modeled cap is eligible ([The cap](#the-cap)); a tie between the modeled
    and the universal digit count counts as modeled. A group is
    *universal* when it has no modeled cap, or when it has one and the
    universal digit count is smaller. The target of a modeled group is
    1/40 and that of a universal group is 1/8. A fold is *modeled* when
    every group is, *universal* when every group is, and *mixed*
    otherwise. The target of a fold is the product of the targets of its
    groups. For a fold with one group that is the target of `main`. For
    several groups `main` states a target per group and none for the joint
    event. The product is the bound that the argument of
    `compute_whole_response_normal_quantile`
    (`crates/akita-planner/src/response_model.rs`), the Gaussian
    correlation inequality for symmetric slabs, gives for the intersection
    of the events of modeled groups. The experiment uses the product for
    universal groups too.
  - *Configurations.* A configuration is a fold of a catalog row together
    with its path (modeled, universal or mixed), whether a group of it has
    a stride below `b^(L-1)`, its group count and its chunk count. The
    experiment covers every fold of the base cases of the profile
    benchmark. For each combination of profile, path, stride on or off,
    one group or several, and one chunk or several that the regenerated
    catalog contains and those cases lack, it adds the smallest catalog
    row with such a fold. Folds on the universal path are included: they
    keep the ordinary gadget, and they check the measurement against the
    target of 1/8.
  - *Proofs and the observation.* Each configuration has `n` proofs, each
    with its own witness seed and transcript seed, fixed and listed before
    the run. A proof contributes one observation: whether its first probe
    at the fold succeeds. The observations of different proofs are
    independent, and `n` is fixed before the run, so that `x`, the number
    of proofs whose first probe succeeds, is binomial. Before the run the
    PR fixes `n` for each configuration, at least 200, such that the rule
    below rejects a true rate of half the target with probability at
    least 0.9, and it lists the computation.
  - *Diagnostics.* The later probes of a proof share its witness, and
    their count is random, because the search stops at the first success.
    They are reported and do not enter `n` or `x`: per configuration the pooled
    joint rate over all probes, the largest number of probes of one proof,
    the number of proofs that exhausted the attempts, and the per-group
    rates. Each proof gives one success per fold; with 200 proofs the
    relative standard error of the pooled rate is about 7%
    (`1 / sqrt(200)`). The same is reported on the merge base with the
    same seeds, as a reference.
  - *Rule.* A configuration passes when no proof exhausts the attempts and
    the one-sided 95% Clopper–Pearson upper bound on `x / n` is at least
    the target of the fold. This is a non-rejection criterion: the
    configuration passes when the data do not contradict the model's claim
    that the rate is at least the target. It does not certify a lower
    confidence bound on the rate. A lower bound would ask the rate to
    exceed the target by a margin, and a stride can bring the rate down to
    the target by design.
  - *On a miss.* The part does not merge with a stride on the folds of
    that kind. The cap that the stride reads is corrected in the response
    model, the catalog is regenerated, and the experiment is repeated with
    new seeds. `FOLD_RESPONSE_ATTEMPTS` is not raised to pass.
- *Every part that the catalog selects.* At least one catalog row with a
  smaller `proof_bytes`, or, for Part 6 on measured proofs, a smaller mean
  payload. A part with no positive size result on the regenerated catalog
  merges only with a recorded maintainer decision on its measured
  trade-off.

## References

- [`specs/recompute-last-terminal-block.md`](recompute-last-terminal-block.md):
  the terminal protocol that Part 5 amends.
- [`specs/selective-l2-fold-security-sizing.md`](selective-l2-fold-security-sizing.md):
  the Euclidean route and its collision bound.
- [`specs/fold-linf-rejection.md`](fold-linf-rejection.md): the honest caps
  of the fold response.
- [`specs/transcript-grinding.md`](transcript-grinding.md): the grinding
  plan, its run kinds and validation, and fold extraction.
- [`specs/evidence/tier1-proof-size-optimizations/README.md`](evidence/tier1-proof-size-optimizations/README.md):
  the scripts, the prototype patch, their commands, and their output.
