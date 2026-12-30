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
- **to be measured**: not known until the part is implemented. Each such
  number has an acceptance rule in
  [Acceptance Criteria](#acceptance-criteria).

A size in bytes is one of three quantities, and the text names which:

- the **parser maximum**: the largest proof that the verifier accepts for a
  schedule. It counts the terminal `z` payload at its scheduled byte budget
  `z_payload_bytes` (`expanded_schedule_proof_bound` in
  `crates/akita-schedules/src/runtime.rs`);
- the **estimate**: what the planner minimizes and what the catalog column
  `proof_bytes` holds (`expanded_schedule_proof_estimate_bytes`). It equals
  the parser maximum except for `z` on a Euclidean-route terminal with one
  group, where it counts the smaller of the budget and the formula `E` of
  [Notation](#notation);
- the **measured size**: the bytes of one serialized proof.

All three count every fixed message, every digest, every length prefix and
the nonces at their maximum width. A *re-plan* number is an estimate.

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
8.69% and the fp128 median is -2.23%. Three rows end today in an
infinity-route terminal with 22 to 58 blocks: `fp32_dense_recursive` at 20
and 24 variables and `fp128_dense_recursive` at 20 variables. Under the
stride gadget they lose 54 KB to 135 KB each. Two of them get a deeper
schedule (three fold levels become six or seven), and `fp32_dense_recursive`
at 20 variables keeps three levels. One fp128 row,
`fp128_onehot_recursive_multi_chunk_w2r3`, grows by 1,794 B in that re-plan;
Invariant 4 says what the generator does on such a row.

Part 6 is not in that re-plan. It lowers the estimate of every
Euclidean-route row by a further 57 to 1,022 B (model), because the planner
then counts `z` at the best Rice parameter of the window.

The six parts, with what each gives when the planner re-plans with it:

| Part | Change | Result |
|---|---|---|
| 1 | SIS tables on a ladder with eight keys per octave | alone: 22 of 88 fp128 rows and 11 of 18 fp64 rows shrink, by up to 2.23% and 3.43% (re-plan) |
| 2 | Extraction constant `256/9`, and `1543/100` on narrow folds | with Part 1: fp32 median -3.23%, fp64 -3.00%, and 38 fp128 rows by up to 6.47% (re-plan) |
| 3 | Euclidean pricing of infinity-norm folds | on the checked-in schedules with their digits fixed: no lower rank at `64` or `256/9`. Together with a stride of Part 4: a lower rank than the infinity route on 35 fp128 and 1 fp32 fold matrices at `256/9`, and on 139, 23 and 23 (fp128, fp32, fp64) at `1543/100`, of which 29 have at most eight blocks (ladder-derived). Not in the prototype; the re-plan is to be measured |
| 4 | Stride gadget for the fold response | with Part 1: the three rows above, and medians of -0.55% on fp32, -0.71% on fp64, -0.02% on fp128 (re-plan) |
| 5 | Truncated terminal inner images | with Part 1: fp32 median -5.77%, fp64 -3.29%, fp128 -1.37% (re-plan) |
| 6 | Per-proof Rice parameter | estimate: -57 to -378 B on fp32 rows, -900 to -1,022 B on fp64, -480 to -651 B on fp128 (model). Measured size: 218 to 265 B shorter on each of three fp64 proofs, one byte longer on five fp32 and fp128 proofs (measured) |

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

1. **Off means today's protocol, under a new protocol domain.** The *off
   state* is: the constant `64` on every fold, no fold on the `L2FromLinf`
   route, `top_stride = b^(digits-1)` on every group, and
   `inner_image_drop_bits = 0`. Compatibility with `main` holds at two
   levels.

   *Same algebra.* For the same schedule shape, the same inputs and the same
   challenge values, the prover and verifier in the off state MUST compute
   the bounds, weights, caps, widths, admission predicates and message
   encodings of `main`, except for this list: the header byte and the Rice
   parameter of the `z` body (Part 6); the stored `z_payload_bytes`, which
   grows by one (Part 6); the two mode bytes of Part 5, the `top_stride` of
   Part 4 and the constant tag of Part 2 in the descriptor; the table
   digests of Part 1; and the version constants. Each implementation PR adds
   two tests over every catalog schedule in the off state: one compares each
   derived quantity with the formula of `main`, and one compares the
   transcript event sequence (the site and length of every message) with
   that of `main` apart from the sites of the list.

   *New domain.* The prover and verifier bind the instance descriptor, the
   table digests and the protocol tag before the first challenge
   (`bind_instance`). The challenge values and the proof bytes therefore
   differ from those of `main` once any part lands, also in the off state.
   Under the new domain the prover and verifier MUST produce matching
   transcript events, each wire-format PR replaces the known-answer vectors,
   and the verifier MUST reject a descriptor or a proof of the previous
   version.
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
   catalog the effective rows alone change no rank (census).
4. **No row gets longer.** `proof_bytes` here is the estimate that the
   generator recomputes for the regenerated schedule. A regenerated catalog
   MUST show no row, matched by `(family, logical_key)`, with a larger
   `proof_bytes` than the catalog of its base commit. The one exception is
   the header byte of Part 6 on a row whose terminal `z` is counted at its
   budget (the 12 infinity-route rows today).

   The planner's order does not give this by itself. The planner returns the
   candidate with the smallest objective, and `proof_bytes` is not the first
   component of the objective: the setup capacities and the exact score rank
   before it. In the prototype's stride re-plan four rows grow. One of them
   has half the first direct setup capacity of its schedule on `main`, which
   the objective prefers. Three have the same capacity and a larger exact
   score, which means that the schedule of `main` was not among the
   candidates that the search compared ([Performance](#performance)).

   The generator therefore keeps the schedule of the base commit as an
   explicit candidate for every row, and writes the planner's schedule only
   where it is no worse in the objective and no longer in bytes
   ([Keeping the previous schedule](#keeping-the-previous-schedule)).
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
7. **Completeness.** The check on `z` of a truncated terminal is the check of
   `main`. Its failure rate does not change. An honest terminal attempt that
   passes it MUST pass the new gate on the folded residual with probability
   at least `1 - 10^-3`. The model gives a failure rate of about
   `1.3 * 10^-4` per attempt on the Euclidean route (model); the rate on real
   proofs is to be measured, and the acceptance criterion uses the same
   `10^-3` target. A rejected attempt is retried by the existing
   fold-response nonce search. The gates imply the carry caps and the carry
   byte budget, which therefore add no failure of their own.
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
- [ ] A test pins the key lists: for the Euclidean table the 336 keys of the
  ladder, and for each of the 17 role-A cells the count and the SHA-256 of
  [`table-structure-output.txt`](evidence/tier1-proof-size-optimizations/table-structure-output.txt).
- [ ] Both lookups read effective rows. A test asserts that every effective
  row is monotone in the bound and in the rank, that it equals the
  generated row on the Euclidean table, and the fixtures of
  [Effective rows](#effective-rows).
- [ ] `sis_role_cells` and `ceil_supported_linf_bound` cover the new
  infinity-norm bounds, the tests that pin power-of-two keys and the number
  of cells are updated, and the table digests change.
- [ ] On the 924 A matrices of the catalog of `72d0519a4`, the effective
  rows alone change no rank.

Part 2:

- [ ] Maintainers have accepted, in writing in this spec, items 1 to 10 of
  the [review list](#review-list) before the allowed set contains `256/9`,
  and all twelve before it contains `1543/100`.
- [ ] A test asserts the collision bound under each tag against its
  formula. The schedule audit recomputes the bound from the stored tag and
  rejects a tag outside the allowed set.
- [ ] The tests of [Policy and selection](#policy-and-selection) pass: the
  fold with `F = 8`, the fold with `F = 9`, the two groups with 4 and 5
  challenges, the mixed families, the unknown tag, and the mismatched loss
  factor.
- [ ] The PR reports prover time and the number of nonce attempts at each
  grinding site.

Part 3:

- [ ] A round trip passes on a schedule with a fold on the `L2FromLinf`
  route, and on one with a packing fold on it.
- [ ] The schedule audit rejects that route on a fold whose challenge family
  is not operator-norm filtered, and at a geometry that the policy tag does
  not admit.
- [ ] The descriptor bytes of the route are pinned by a test, and a proof
  made under `PROTOCOL_VERSION` 8 is rejected.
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
- [ ] The measured rejection rate meets the rule of
  [Measurements every PR reports](#measurements-every-pr-reports).
- [ ] The PR reports the rows of the prototype's stride re-plan again, with
  every audit on, and explains each difference; and, for every
  infinity-route matrix, the rank at the stride's exact bound next to the
  rank at its key (the 5% rule of Part 1).

Part 5:

- [ ] Maintainers have accepted, in writing in this spec, every item of the
  [review list of Part 5](#binding-argument). The second PR of Part 5 does
  not merge before that.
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
  cap endpoints encode within the budget.
- [ ] The event sequence and the challenge bytes of one fixed proof are
  pinned on each field in each of the three modes, and a test vector fixes
  the dither bits for one schedule.
- [ ] The grinding plan has the dither entry at its place, the planner cost
  counts it at zero, and a plan with the entry under another kind or with a
  nonzero field is rejected.
- [ ] The completeness rule of [Gates](#gates) holds: for every (field,
  route, mode, carry variant) that the catalog selects, the one-sided 95%
  Clopper–Pearson upper bound on the failure rate of the gate on `f` is at
  most `10^-3`, and no proof exhausts `FOLD_RESPONSE_ATTEMPTS`.

Part 6:

- [ ] The tests of [Wire format](#wire-format) pass, and the schedule audit
  rejects `k_s > 61`.
- [ ] Over at least 20 proofs with distinct witness seeds per mode, on the
  five measured modes and `onehot_fp128`, the `z` payload is never longer
  than under the scheduled parameter plus the header byte. The PR reports
  the mean change, the unpadded bit counts, the schedule identity and that
  each proof verified.
- [ ] The PR reports, per mode, on how many of those proofs the canonical
  parameter differs from the minimizer of the response model. If it differs
  on none, maintainers choose in the PR between the header and
  Alternative 1.
- [ ] The regenerated catalog shows the estimate changes of
  [Budget and planner](#budget-and-planner), or the PR explains each
  difference.

All parts:

- [ ] The CI preflight of `AGENTS.md` and the three Clippy configurations
  pass.
- [ ] The PR is atomic in the sense of
  [What every PR contains](#what-every-pr-contains), and passes the drift
  job and the workspace test pass at its head commit.
- [ ] No row grows (Invariant 4), and the PR lists every row where the
  planner's schedule was not written
  ([Keeping the previous schedule](#keeping-the-previous-schedule)).
- [ ] The two off-state tests of Invariant 1 pass on every catalog schedule.
- [ ] Verifier time, prover time and recursion-verifier cycles are measured
  as [Measurements every PR reports](#measurements-every-pr-reports) says.
  A regression above 2% on any case blocks the PR until maintainers accept
  it in the PR.
- [ ] The version constants advance as the table of
  [What every PR contains](#what-every-pr-contains) says.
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
  a test of both ladder key functions against their definitions on both
  sides of every multiplier; the lookup's `None` cases; a round trip of the
  total-dimension storage against the per-cell rows, if the PR adopts that
  storage.
- Part 2: the formula test, the audit test and the six cases of
  [Policy and selection](#policy-and-selection).
- Part 3: the route round trips, the audit rejections, the descriptor
  bytes, and the resolver's family for each `(s, route)` pair.
- Part 4: an exhaustive small-parameter test of coverage, diameter and
  decomposition; the feasibility error; the differential tests.
- Part 5: a unit test of the inverse modulo `2^w` against a product check on
  every challenge family of the catalog; a property test that the verifier's
  recovery of the last block equals the prover's truncation on random inner
  images, for both carry variants, including coefficients in the top `Delta`
  values below `q` and all-zero blocks; the round-trip, negative, boundary
  and transcript tests; a schedule audit test for each precondition; the
  explicit-rank constructor on a rank above the minimum.
- Part 6: a unit test of the canonical parameter against a direct search,
  with ties; the wire-format tests.
- Execution: a test that a checked-in schedule migrates to itself, and a
  test of the write rule on a planner schedule that is better in the
  objective and longer in bytes.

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
38 on fp64).

How to read the table:

- **The rows without Part 2 or Part 5 need no new security argument.** Parts
  1 and 4 alone give the row "Part 1 + Part 4".
- **The means of fp32 and fp128 are dominated by three rows.**
  `fp32_dense_recursive` at 20 and 24 variables and `fp128_dense_recursive`
  at 20 variables end today in an infinity-route terminal of 22 to 58 blocks.
  With the stride gadget the rows lose 54 KB to 135 KB. Two of them get a
  deeper schedule; the 20-variable fp32 row keeps three levels
  ([Part 4](#part-4-stride-gadget-for-the-fold-response)). The medians
  describe the other rows.
- **Rows that grow.** Four rows grow by 1 B to 2,942 B under Parts 1 and 4,
  and one row by 1,634 B to 1,954 B once Part 5 is on. Part 4 gives the
  objective terms of the four. Under Invariant 4 the generator keeps the
  previous schedule on such a row ([Keeping the previous
  schedule](#keeping-the-previous-schedule)). The regenerated catalog
  therefore has no growing row.
- **fp64 terminals move.** Under `1543/100` on the terminal the planner puts
  all 18 fp64 terminals at ring dimension 128 with rank 3, in place of ring
  dimension 64 with rank 8.

What the prototype leaves out, so that these figures are not yet the
design's figures:

- It does not implement Parts 3 and 6.
- It prices on the unrestricted eighth-octave Euclidean ladder and on
  today's infinity-norm keys. The quarter-octave infinity ladder of Part 1
  is not in it.
- It does not truncate infinity-route terminals. On the existing schedules
  the rule of Part 5 saves 28 B to 31,964 B there on 9 of the 11 shapes,
  which cover 10 of the 12 rows: 2,916, 28 (two rows), 188, 284, 13,692,
  31,964, 8,316, 668 and 1,004 B, and nothing on two shapes (exact).
- It forces the stride, rounds the stride bound to today's infinity-norm
  keys, and turns off every comparison of the schedule audit that goes
  through `audit_bound`.
- It does not price the grinding bits that `1543/100` adds, the dither
  entry, or the per-matrix constant tag.
- For the variants with Part 5 the bytes are the planner's schedule with
  the saving that the formulas of Part 5 give at the planned terminal rank,
  applied after planning. The carry is priced by the estimate of Part 5.

The evidence README lists every difference.

The three byte quantities, on the Euclidean-route terminals with 16,384
coordinates. The parser maximum counts `z` at 24,576 B. The estimate counts
21,238 to 22,644 B on fp32, the budget on fp64 and 23,490 to 23,833 B on
fp128: the catalog counts the formula on 96 of the 114 Euclidean-route
terminals and the budget on the 18 of fp64 (census). On eight proofs of
`main` the measured `z` payload is 2,386 to 3,903 B below the budget, and
below the estimate by 547 to 1,971 B on fp32, 2,386 to 2,488 B on fp64 and
2,208 to 2,577 B on fp128 (measured). A real proof is that much shorter
than its catalog row, before and after this spec.

#### Part 6

On the eight measured proofs the canonical parameter is one above the
scheduled parameter on the three fp64 proofs, which get 218, 260 and 265 B
shorter with the header byte. It equals the scheduled parameter on the
three fp32 and two fp128 proofs, which get one byte longer (measured,
`replan/rice-measured.txt`). The response model predicted 287 to 386 B on
fp64 after the header byte (model). The estimate of every Euclidean-route
row falls by 57 to 1,022 B ([Budget and planner](#budget-and-planner),
census).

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
   proof sees them. For fixed residuals the cap `R` is 14.1 to 17.1 standard
   deviations of `kappa sum_b ||r_b||^2` above its mean on the ten Euclidean
   cases, and on the two infinity-route cases the variance of a coefficient
   of `f` has a relative standard deviation of 0.0241 and 0.0105 over the
   residuals (model). The measurement of the acceptance criteria is over
   distinct proofs for this reason.
7. **The gate on `f` fails more often than its name suggested.** The model
   gives about `1.3 * 10^-4` per attempt on the Euclidean route, below the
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
   full audit of the migrated schedule and the fixed-point check in CI are
   the guards.

### Verification status

What was checked, and how.
[`check_outputs.py`](evidence/tier1-proof-size-optimizations/check_outputs.py)
runs every script below and compares its output with the saved file:

- **Census and exact pricing.** `sizing_census.py` reads all 924 A matrices
  of the catalog and asserts that each rank is the table's minimum.
  `exact_pricing.py` prices every matrix under each part with widths that
  the SIS estimator returned at the exact bounds, and derives the figures
  of the Notation, Part 3 and Part 5 sections.
- **Table structure.** `table_structure_check.py` checks the counts on the
  generated rows, the effective rows and their fixtures, the
  total-dimension pairs, and the two ladders, and it derives the role-A key
  lists from a port of `derive_inner_coeff_linf_bounds` that it checks
  against the generated table.
- **Byte quantities.** `byte_quantities.py` computes the budget, the
  estimate and the Part 6 estimate for every terminal of the census, and
  compares both with the eight measured payloads.
- **Planner re-plans.** Twelve re-plans of all 126 rows with the prototype
  patch. With every switch off, the patched planner printed the same
  objective and bytes as the catalog of `main` on all 126 rows
  (`replan/score-main.txt`; `replan/objective_terms.py` checks its
  `proof_bytes` against the catalog). The re-planned artifacts themselves
  are not checked in, only their catalogs, and the run time of a re-plan was
  not recorded by a script.
- **Part 2 arithmetic.** `extraction_constants_check.py` checks the
  inequalities and the gains of 1.170 and 2.052 bits. It does not check the
  extraction argument.
- **Part 4.** `stride_gadget_check.py` checks coverage, diameter and
  decomposition exhaustively on 364 triples of base, digits and stride.
- **Part 5.** `truncation_model.py` checks, on twelve cases: the residual
  range and the boundary inputs; the integer identity; the caps; the
  recovery of the last block for both carry variants; that every other wrap
  within the cap is rejected, for every difference up to `2 Q_cap`; the
  payload within the per-segment budget; and the gate on `f`, which fails
  on 13 of 106,000 sampled attempts. Six arithmetic trials per case are
  exhaustive in nothing; the residual trials are samples.
- **Part 6.** `rice_parameter_check.py` checks the rule at 80 sampled
  values and uniqueness on 52 sampled responses, and eight proofs of `main`
  were measured.

What was not checked:

- The security arguments of Parts 2 and 5. Their review lists state what a
  maintainer security review must settle.
- Any proof under any part. No part is implemented in the prover or the
  verifier.
- Part 3 in a re-plan, the quarter-octave infinity ladder in a re-plan, and
  the infinity-route case of Part 5 in a re-plan.
- Which comparison of the planner's search differs on the three fp128 rows
  that grow under the prototype's stride pricing.
- The migration of a previous schedule.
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
definition: `(mult_i - 1)^8 < 2^(320 + i) <= mult_i^8`, and a step of the
integer ladder exceeds one eighth of an octave by at most about `1.1 * 10^-12`
bits.

A profile's table has keys up to its largest exponent today: 63 keys on fp32
(`2^1` to `2^63`) and 84 on fp64 and fp128. The ladder has 287 keys on fp32
and 336 on fp64 and fp128 (census).

The range `[2^32, 2^68)` contains every Euclidean bound that the catalog
prices under any part of this spec. The Euclidean-route matrices lie between
`2^39.46` and `2^49.34` at `C = 64` and down to `2^37.40` at `1543/100`, and
the bounds of Part 3 lie between `2^33.63` and `2^66.97` (census).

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

On the catalog these keys lose nothing today: none of the 546
infinity-route A matrices has a lower rank at its exact bound than at its
key (exact). They do lose when Part 4 moves a response difference between
two powers of the base, where the registry has gaps of up to three octaves.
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

A quarter-octave step loses at most 0.25 bits of the bound, which is 0.5
bits of squared norm. Acceptance rule for a denser ladder: the PR of Part 4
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

within one profile and ring dimension, rank by rank. The lookup is: take the
smallest registered key that is at least the bound, then return the smallest
rank whose effective width is at least the width asked for. This is the
first-match rule of `main` on the effective row.

Rules:

- The generated files hold the raw rows, and the raw rows of today's keys
  stay bit for bit. A test compares every old raw row with the new file.
- The effective rows are computed by one function when the table is loaded,
  and are not stored. A test checks, for every cell, that the effective
  width is at least the raw width, that it does not rise with the key, and
  that it equals the suffix maximum. Every raised cell is certified by the
  raw cell at the larger key that the maximum takes; the test records that
  key.
- The first-match rule does not need monotonicity in the rank, and Part 1
  does not assume it.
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
functions as the planner.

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
7. The expected number of extractor calls. The first draft of this proposal
   stated 1.504 times the calls of the pairwise extractor. This spec has no
   derivation of that figure.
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
    schedule may select the constant: several claims, several chunks,
    precommitted groups, fold levels 1 and 2, and coefficient-packing folds.
    Today's Euclidean route exists only at fold level 3 and above, with one
    claim and one chunk; Part 3 reaches the other geometries. On a packing
    fold with `s < d_A` this includes that the operator norm of the embedded
    challenge on the matrix ring is the certified threshold at `s`.
11. For `1543/100`: the conditions under which the three-slope construction
    returns either consistent openings or a nonzero collision within the
    stated bound, all of them at once.
12. For `1543/100`: the factor `2^(F+1)`, with `F` as defined below, and
    that the fold's proof-of-work entry carries it as `F + 1` added bits.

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

- **The allowed set** is a field of the planner policy: one byte with bit
  `i` set when tag `i` may be selected. It enters the policy digest. It is
  `{0}` until maintainers accept the review items, then `{0, 1}`, then
  `{0, 1, 2}`.
- **The selected value** belongs to one A matrix. The Euclidean route and the
  `L2FromLinf` route of `InnerCommitSecurityRoute` gain the field
  `extraction: ExtractionConstant`. The instance descriptor serializes it as
  one byte, the tag, directly after the route's existing fields. The
  selection is thereby part of the trusted schedule bytes, and
  `AKITA_INSTANCE_DESCRIPTOR_VERSION` advances.

The planner selects, for each fold matrix, the allowed value that gives the
lowest rank, and the smallest tag among those. At a terminal the constant
is part of the candidate of the [planner rule](#planner-rule) of Part 5,
which compares bytes. The schedule audit recomputes
the bound from the stored tag and rejects a schedule when the tag is not in
the policy's allowed set, when the recomputed key differs from the stored
key, or when a rule below fails.

`F` is the number of fold challenges of the fold that folds the matrix's
blocks, as `fold_challenge_runs` counts it: the sum over the fold's groups
of `num_polynomials * live_blocks`. It is a property of the fold. A fold
with several groups has one `F` and one proof-of-work entry, and the entry
protects every group against the smallest challenge set among them. The
terminal has `F = B`, which is 5 to 7 on the Euclidean-route terminals of
the catalog. The static scripts of this spec count the blocks of one
matrix, which is at most `F`. Their counts of matrices "with at most 8
blocks" are therefore upper bounds on the matrices that tag 2 can reach.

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

`GRINDING_QUERY_POLICY_REVISION` advances in the PR that first lets a
schedule select tag 2, and again whenever the reviewed accounting of a
constant changes.

Tests: a fold with `F = 8` and tag 2 is accepted and its entry has the loss
factor `8 * 2^9`; the same fold with `F = 9` is rejected by the planner and
by the audit; a fold of two groups with 4 and 5 challenges is rejected,
although each group has at most 8; a fold whose groups use two challenge
families is priced against the smaller set; a descriptor with tag 3 or with
a tag outside the allowed set is rejected; and a schedule whose stored loss
factor does not match its tags is rejected.

After the review, `256/9` is selected on every Euclidean-route matrix, and
`1543/100` on the folds with `F <= 8` where it lowers a rank or allows more
truncation and the added grinding is accepted
([Performance](#performance) gives the cost of the nonce search).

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
digits: its verifier checks every coordinate of `z` against the scheduled cap
(`validate_terminal_linf_cap`), and that cap is `Z_inf`. All products are
checked `u128` products, and an overflow rejects the candidate.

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
string `akita-l2-from-linf-route-v1`, followed by the table digest, the
ring dimension, the rank, the width, `collision_l2_sq`, `coeff_linf_cap`
and the constant's tag. `AKITA_INSTANCE_DESCRIPTOR_VERSION` advances.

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

The schedule audit recomputes `Z_inf`, `N`, the bound, the key and the rank
from the schedule and requires them to equal the stored route. It rejects
the route on a fold whose challenge family is not the filtered family of
its draw dimension, and it rejects a terminal whose scheduled cap differs
from `coeff_linf_cap`.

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
take the family as the Euclidean route does today.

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

`PROTOCOL_VERSION` advances with Part 3. Its documentation on `main` says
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

Selection among the routes of one matrix: the lowest rank wins. On equal
ranks the order is the infinity route, then the Euclidean route, then
`L2FromLinf`. `L2FromLinf` is therefore selected only where its rank is
strictly lower than both.

The planner policy gains the field `l2_from_linf`, which enters the policy
digest:

| Tag | Meaning |
|---|---|
| 0 | off: no matrix uses the route |
| 1 | the route is admitted at the geometry of today's Euclidean route: fold level 3 or later, one claim, one chunk, fold basis at least 8, `s = d_A` |
| 2 | the route is admitted at every geometry |

Tag 1 uses the Euclidean bound of
[`specs/selective-l2-fold-security-sizing.md`](selective-l2-fold-security-sizing.md)
as it stands: that bound is stated for a response whose norm the verifier
certifies, and the coordinate checks certify `S_implied`. The PR of Part 3
states this application for maintainers to confirm, and it needs no item of
the Part 2 list. Tag 2 MUST NOT be set before
maintainers accept items 3 and 10 of the
[Part 2 review list](#review-list): that the bound holds at fold levels 1
and 2, with several claims, several chunks and precommitted groups, and on
a packing fold with `s < d_A` under the embedding.

##### Effect

On the matrices of the catalog as they are, with the fold's digits held
fixed, the eighth-octave ladder and the threshold of the ring that the fold
draws in (ladder-derived):

| Constant | Matrices with a lower rank on `L2FromLinf` |
|---|---|
| `64` | 0 |
| `256/9` | 0 |
| `1543/100` | 25 fp128, 4 fp32, 8 fp64; every one has more than eight blocks, where Part 2 does not admit the constant |

The 258 candidates are the infinity-route matrices with `s` and `d_A` in
`{64, 128}`: 190 on fp128, 35 on fp32, 33 on fp64. On 30 of them the fold
draws in a subring (`s = 64`, `d_A = 128`): 10 on fp128 and 20 on fp64.

Eight fp64 matrices, at fold levels 1 and 2 with `d_A = 128`, would get rank
5 in place of 6 at `256/9` if their threshold were 13. Their folds draw at
`s = 64`, where the threshold is 18. A packing fold on fp64 cannot draw at
`s = 128` in a matrix ring of dimension 128, because the packing geometry
requires `2 s` to divide `d_A`. Those eight are therefore reachable only by
a schedule that the planner changes: an `EvaluationTrace` fold at `d = 128`,
or a packing fold with `d_A = 256`. Whether such a schedule is shorter is to
be measured by the re-plan.

With the stride of Part 4 the picture changes, because the stride shrinks
`Z_inf` and the Euclidean bound falls with its square. Over the strides
that the static script samples, `L2FromLinf` gives a lower rank than the
infinity route gives at the same stride on:

| Constant | fp128 (of 190) | fp32 (of 35) | fp64 (of 33) |
|---|---|---|---|
| `64` | 0 | 0 | 0 |
| `256/9` | 35, of which 12 with at most eight blocks | 1 | 0 |
| `1543/100` | 139, of which 19 with at most eight blocks | 23, of which 8 | 23, of which 2 |

These counts say that a rank reduction exists at some sampled stride
(ladder-derived, with the infinity-route rank exact). They do not check
that the honest cap of the fold allows that stride, and they keep the
schedule fixed.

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

The stride uses `tau = modeled_linf_cap`, and only when that cap is present
and its digit count is the one selected. Then `L` digits cover `tau` by
construction, and the feasibility check of claim 4 holds. Otherwise the fold
keeps `g = b^(L-1)`. A matrix that a precommitted group has already frozen
keeps its rank and its gadget. The stride applies only to matrices that the
planner sizes for the schedule at hand.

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

The response model changes with the stride. `gaussian_response_digit_energy`
(`crates/akita-planner/src/response_model.rs`) models the digits by
successive division by the basis. With a stride the top digit is the
rounded quotient by `g` and the lower digits decompose a remainder that
spans `g` values, not `b^(L-1)`. The function therefore takes the stride
and computes the digit energy of the decomposition of claim 3. Everything
that reads it is recalculated with the selected stride: the source moment
of the next fold, the terminal admission, and every cache whose key holds
the basis and the digit count, which gains the stride.

##### The terminal

A direct terminal has no transmitted fold-response digits and therefore no
stride. Its verifier checks every coordinate of `z` against a scheduled cap
(`TerminalFoldParams`, `validate_terminal_linf_cap`), and that cap is at most
the capacity of the matrix:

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

##### Encoding and consumers

`top_stride` is a field of the opening parameters of each group. The
descriptor (`crates/akita-params/src/layout/params/descriptor.rs`) encodes
it with `push_usize` directly after `num_digits_fold`, for every group, also
in the off state. `AKITA_INSTANCE_DESCRIPTOR_VERSION` advances. The schedule
audit rejects `top_stride = 0`, `top_stride > b^(L-1)`, and a stride other
than `b^(L-1)` where the stride is off.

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
matrices on fp128, 38 of 72 on fp32, 38 of 71 on fp64, and on 6 of 7 and 5
of 5 terminals on fp128 and fp32 (exact). These counts say that a rank
reduction exists under the sampled strides. They do not check that the
honest cap allows the stride.

Re-planned with the stride and the eighth-octave ladder, 15 of 20 fp32
rows, 16 of 18 fp64 rows and 49 of 88 fp128 rows change `proof_bytes`. The
medians are -0.55%, -0.71% and -0.02% (re-plan). Three rows end today in an
infinity-route terminal of 22 to 58 blocks:

| Row | `main` | Re-planned |
|---|---|---|
| `fp32_dense_recursive`, 24 variables | 199,278 B, 3 fold levels | 70,154 B, 7 levels |
| `fp128_dense_recursive`, 20 variables | 185,368 B, 3 levels | 75,442 B, 6 levels |
| `fp32_dense_recursive`, 20 variables | 311,682 B, 3 levels | 257,264 B, 3 levels |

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
the schedule of `main` is priced at the same bound or a smaller one, so
that schedule is still admissible and has an objective no larger than
before. The search did not return it: it is a dynamic program over
suffixes with pruned frontiers, a lower rank at one fold changes the next
witness, and the partial schedules that the search compares are then
different ones. The print does not record which comparison differs, and
the padded setup envelope of the recursive policy is not in the print. The
PR of Part 4 reports that comparison for every row where the planner's
schedule is not written ([Keeping the previous
schedule](#keeping-the-previous-schedule)). One of the four rows,
`fp128_onehot_multi_chunk_w8r3`, does not have a recursive setup.

The prototype forces the smallest covering stride wherever the modeled cap
selected the digit count. It rounds the stride bound up to a key of today's
infinity-norm table, and its patch to `audit_bound` turns off every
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
  GrindingSite::InnerImageDither { level }     site family 117
  loss_factor 0, grind_bits 0, nonce_bits 0, multiplicity 1, challenge_set_bits 0
  ```

  Site families 100 to 116 are in use. Validation of the run has its own
  arm, which accepts exactly these values. The entry has no nonce, no proof
  bytes and no work check; on replay the verifier squeezes the message and
  nothing else. In the plan of the predecessor level the entry stands after
  the fold queries of that level and before its `RingSwitchAlpha` entry
  (`append_nonterminal`,
  `crates/akita-params/src/transcript_grinding/plan.rs`). The planner's cost
  of the plan counts it at zero bytes and zero work.
  `GRINDING_QUERY_POLICY_REVISION` advances.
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
length word, as it absorbs the inner images today.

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
5. the `z` payload at `TerminalZPayload` (terminal round 3);
6. in the `Recomputed` mode, the carry payload at
   `FoldSite::TerminalCarryPayload { level }`, which is terminal round 4:
   `{ round: 4, ..site(SITE_FAMILY_TERMINAL, level, 0) }`. A new stage in
   round 3 would not do, because `bounded_bytes_sites` overwrites the stage
   with 0 for the length and 1 for the bytes.

*`TerminalResponse::append_wire_segments`*, which serializes `z`, then `e`,
then `t` today: the `z` payloads; then, in the `Recomputed` mode, the carry
payload with its four-byte length; then `e`; then the packed `t` bytes.

The carry payload is sent with `send_bounded_bytes`: a four-byte length on
the wire and one length word in the transcript, as the `z` payload has. No
challenge depends on it.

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
   arithmetic of [Arithmetic](#arithmetic) does not overflow. On the
   infinity route, the terminal's A matrix is priced at a key
   `K >= 8 omega R_inf`.

A variant is *admissible* when preconditions 2 and 3 hold for its cap, and
precondition 4 too for carry and wrap. The variant is derived, not stored:
it is the admissible variant with the smaller planner estimate of the carry
payload (below), and carry only on a tie. A `Recomputed` terminal with no
admissible variant is rejected.

Which drop counts are admissible depends on the field, the challenge
family, the block count and `f_max`. On the terminal shapes of the catalog
(exact, section 6 of `exact-pricing-output.txt`):

| Field | Carry only | Carry and wrap |
|---|---|---|
| fp32 (`theta = 99`) | `d_t` from 1 to 16 | none |
| fp64 (`theta = 59`) | `d_t` from 1 to 48 | none |
| fp128 (`theta` about `2^30.7`), shells `(31, 11)` and `(31, 10)` | `d_t` from 21 to 112 | `d_t` from 1 to 14 |
| fp128, shell `(31, 0)` at `d = 128` | `d_t` from 20 to 112 | `d_t` from 1 to 14 |

The normative rule is the inequalities, not this table. No Euclidean-route
terminal of the catalog reaches `d_t = 15` on fp128 under any constant of
Part 2 (ladder-derived).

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
- `Delta^2`, `mean`, `R`, `R_inf`, `J`, the caps and `V` are checked `u128`
  values. The rational collision bound `ceil(num Gamma^2 J / den)` is a
  checked `u128` product followed by one division. No admissible Euclidean
  schedule comes near the limit: the Euclidean table ends at `2^84`.
- Byte and bit counts (`B a w`, the carry budget) are checked `usize`
  products, formed before any division by 8.

Boundary tests, for each field and each carry variant that the field
admits: `Y` at both ends of its range, a carry and a wrap at both caps,
`d_t = 1`, the largest admissible `d_t`, a coefficient `t = q - 1`, and an
inner image that is zero.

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
2. decodes `z` and applies today's checks to it: the coordinate cap on every
   route, and `||z||_2^2 <= S` on the Euclidean route;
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

The terminal keeps its checks on `z` exactly as on `main`, and gains a
separate check on `f`. `S` is the terminal's response cap, frozen by the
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
share the challenges, and the variance of `||f||^2` is larger by a factor
of about `1 + 1/B`. In the model the gate on `f` fails on 13 of 100,000
attempts over the ten Euclidean cases, about `1.3 * 10^-4` per attempt
(model). The formula for `R` is normative; the name of its margin is not.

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
is a heuristic for the residuals. For each of twelve cases it draws fresh
inner images and dithers, draws challenges from the filtered family on the
Euclidean route, and counts failures of the gate on `f`: 0 to 3 of 10,000
attempts per Euclidean case and 0 of 3,000 per infinity-route case, 13 of
106,000 in all. On 300 attempts per Euclidean case it also samples `z` and
finds no failure of either check. For one fixed set of residuals the gate `R`
is 14.1 to 17.1 standard deviations of `kappa sum_b ||r_b||^2` above its
mean, which means that a prover is not stuck with a bad dither. It does not
run the protocol.

The PR of Part 5 MUST measure the real event. For each (field, route, mode,
carry variant) that a schedule of the catalog selects, with fresh witness
and transcript seeds per proof, it records the number `n` of fold-response
attempts at the terminal that passed every check of `main`, and the number
`x` of those that failed the gate on `f`. The part passes when, for every
such tuple, the one-sided 95% Clopper–Pearson upper bound on `x / n` is at
most `10^-3`, which needs `n >= 2,995` when `x = 0`, and no proof exhausts
`FOLD_RESPONSE_ATTEMPTS`. The report lists `n` and `x` per tuple. The
measurement includes a witness whose inner images are zero.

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
  today's collision bound, which precondition 6 keeps at least
  `8 omega R_inf`.

The physical matrix, its input width `m`, and the geometry of the response
do not change. Only the pricing width and the pricing bound do.

**Review list of Part 5.** The maintainer review MUST establish each of
these, for both modes, both carry variants and each extraction constant
that a policy allows:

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
   `f` part, and confirms that the key `K` with `8 omega R_inf <= K` covers
   both.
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
6. No other step uses the equation `t_b = A s_b` exactly, and no other step
   reads `S` for this terminal.
7. The digest of `g_last` binds the last block as the digest of `t_last`
   does today, with the collision-resistance term that the terminal spec
   already counts. In the `Sent` mode no digest is needed.
8. The other accepted data determine the carry and the wrap (preconditions 3
   and 4), which therefore give a prover no freedom.
9. The dither needs no grinding: no soundness step uses it.
10. The total security accounting of a schedule with Part 5 on, with every
    term above.

The review records the disposition of every item. No schedule selects a
nonzero drop count before maintainers accept the list.

##### Planner rule

For each terminal the planner searches a finite domain: every rank `n'`
from 1 to `SIS_MAX_MODULE_RANK` (20), every `d_t` from 0 to `W - 16`, and
both modes when `d_t >= 1`. A candidate `(n', d_t, mode)` is admissible
when:

- the preconditions hold;
- the pricing width is `m` for `d_t = 0` and `m + n'` otherwise, and the
  table cell of the terminal's route at the pricing bound and that width
  gives a minimum secure rank of at most `n'`. The cell that is checked is
  the one of the selected rank, not the one of the smallest rank.

The planner computes the complete terminal bytes of each admissible
candidate with the canonical function (`terminal_response_planner_bytes`),
which counts the `t` section, the digest, the carry estimate with its
four-byte length, and every other section at rank `n'`. It takes the
candidate with the smallest tuple

```text
( terminal bytes, n', d_t, mode byte )
```

so that among candidates of equal bytes the lowest rank wins, then the
fewest dropped bits, then `Recomputed` before `Sent`. The off state is the
candidate with `d_t = 0` at the smallest secure rank, and it is always
admissible. The extraction constant of Part 2 is part of the candidate at
a Euclidean terminal: the planner compares the tuples of the allowed
constants and takes the smallest, and the smallest tag among equal tuples.

The estimate of the `z` payload does not depend on `d_t` or on the mode,
because `S` does not.

`InnerCommitMatrixParams` gains a pricing width next to its physical input
width. The minimum-rank constructors of `main` pick the minimum rank at
their input width. Each route's constructor gains an explicit-rank form
that takes the physical width, the pricing width and the rank, and checks
that the table's minimum secure rank at the pricing width is at most the
given rank and that the rank is at most 20. The planner builds every
terminal matrix through it, and the schedule audit rebuilds the matrix
through it from the stored rank, drop count and mode. The minimum-rank
constructors remain for matrices without truncation.

What the static scripts cover (exact, ladder-derived where a ladder is
named): for every Euclidean terminal shape, every rank from 1 to 20, every
admissible `d_t` and both modes; no shape selects a rank above its smallest
secure rank, and none selects `Sent`. For the eleven infinity-route
terminal shapes, every rank from the terminal's rank to 20 and both modes.
The re-plans apply the rule at the planned rank
([`replan/apply_truncation.py`](evidence/tier1-proof-size-optimizations/replan/apply_truncation.py)).

##### Schedule, audit and versions

- `TerminalFoldParams` gains `inner_image_drop_bits` and
  `inner_image_last_block`. `TailSegmentLayout::append_descriptor_bytes`
  appends them as the two bytes of [Modes and their
  encoding](#modes-and-their-encoding) for every terminal.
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
- `PROTOCOL_VERSION` (8 on `main`) advances by one. The versioned transcript
  and digest tags are the strings derived from it. They change with it and
  need no separate edit.
- `GRINDING_QUERY_POLICY_REVISION` (5 on `main`) advances, for the dither
  entry.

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
(`golomb_rice_zigzag_width` of the coordinate cap, or of 32,767 when the
terminal has no coordinate cap).

The prover sends `k = canonical(z)`. The verifier:

1. rejects a payload of length zero, then reads `k` and rejects unless
   `k_lo <= k <= k_hi`;
2. decodes `z` with `k`, with the quotient cap for the received parameter,
   `golomb_rice_max_quotient_for_cap(cap, k, zigzag_width)`, which is
   `(2 cap) >> k`, and with today's checks on the coordinate cap, the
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
and 63; a window cut at zero (`k_s < 4`); coordinates at both signed ends
of the cap; the zero vector; a vector whose bit length ties between two
parameters, accepted only with the smaller; a parameter outside the window;
a non-canonical parameter; a missing header; a nonzero padding bit; a
trailing byte.

##### Budget and planner

The budget `z_payload_bytes` grows by one, for the header. Because the
descriptor stores `z_payload_bytes` and `z_rice_low_bits`
(`TailSegmentLayout::append_descriptor_bytes`), the descriptor bytes of every
schedule change and `AKITA_INSTANCE_DESCRIPTOR_VERSION` advances.
`PROTOCOL_VERSION` advances, for the wire format. The canonical parameter is
never longer than `k_s` for the same `z`. Hence a response that fits today's
budget fits the new one, and the prover's retry rate does not rise.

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
  scheduled cap `S` with the integer rounding of its definition; there is no
  separate variance model. An infinity-route terminal has no `S`. Its count
  is the budget and grows by the header byte.
- *Measured size.* The payload of a proof is its header byte and its
  encoding at the canonical parameter.

On the catalog (census, `byte-quantities-output.txt`), the estimate of
every Euclidean-route row falls, and the smallest estimate is always at
`k_s + 1`:

| Profile | Euclidean-route rows | Change of `proof_bytes` | Mean | Median |
|---|---|---|---|---|
| fp32 | 15 | -57 to -378 B | -143 B | -57 B |
| fp64 | 18 | -900 to -1,022 B | -1,006 B | -1,022 B |
| fp128 | 81 | -480 to -651 B | -505 B | -504 B |

The 12 infinity-route rows grow by one byte each. Because the estimate
changes the planner's comparison between terminal shapes, a regenerated
catalog may change schedules, not only byte counts.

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
payload has 16,384 coordinates and a scheduled parameter of 8 (measured):

| Profile | Proofs | Payload at the scheduled parameter | Canonical parameter | Change with the header |
|---|---|---|---|---|
| fp32 | 3 | 20,673 to 20,691 B | 8 | +1 B |
| fp64 | 3 | 22,088 to 22,190 B | 9 | -218 to -265 B |
| fp128 | 2 | 21,256 to 21,282 B | 8 | +1 B |

The three quantities for these proofs: the budget is 24,576 B on all
eight; the catalog counts 21,238 to 22,644 B on the fp32 terminals of this
size, the budget on fp64, and 23,490 to 23,833 B on fp128; the measured
payloads are 3,294 to 3,903 B below the budget on fp32 and fp128 and 2,386
to 2,488 B below it on fp64.

So Part 6 shortens three of the eight measured proofs by 218 to 265 B and
lengthens five by one byte, and it lowers the catalog estimate of every
Euclidean-route row by 57 to 1,022 B. The measured dump records byte
sizes. The PR of Part 6 repeats the measurement on its own build with
distinct seeds, over at least these five modes and `onehot_fp128`, and
records for each proof the unpadded bit count at every parameter of the
window, the identity of the generated schedule, and that the proof
verified.

### Alternatives Considered

1. **The Rice parameter from the response model, with no header.** The
   planner can store the model's minimizer in place of the cap-based rule.
   That costs no byte and no verifier work, and it fixes the fp64 terminals,
   where the scheduled parameter is one below the model's minimizer on all 18
   (model). It cannot follow a proof whose response is spread differently
   from the model. On the eight measured proofs the canonical parameter
   equals the model's minimizer. There this alternative would save the same
   bytes, and one byte more on every proof (measured). Those proofs use one
   seed per mode. The acceptance criteria measure at least 20 proofs per mode
   with distinct seeds. If the canonical parameter equals the model's
   minimizer on every one of them, the implementation PR reports it, and
   maintainers choose in that PR between the header and this alternative.
2. **A different entropy code for `z`.** After Part 6 the Rice code is 168 to
   342 bytes above the entropy of the response model, at most 0.5% of a row
   (model). An arithmetic coder against the response model would recover
   most of that, with a table lookup per coordinate on the verifier path. It
   can be added after Part 6 without interaction.
3. **A quarter-octave Euclidean ladder, or a sixteenth-octave one.** A
   quarter-octave ladder has half the keys. On the catalog it leaves 6 fp32
   folds one rank above the exact bound under `1543/100` and 2 fp64 folds
   under `256/9`; the eighth-octave ladder leaves one of those fp64 folds
   (exact). In Part 5 it drops one bit less on three terminal shapes, each
   under one constant: 192 B on the 7-block fp128 terminal at `1543/100`,
   576 B on the 7-block fp32 terminal at `1543/100`, and 320 B on the
   6-block fp64 terminal at `64` (ladder-derived). Re-planned alone, it
   shortens 1 fp128 row where the eighth-octave ladder shortens 22
   (re-plan). A sixteenth-octave ladder doubles the table again. Re-planned
   alone, it shortens 23 fp128 rows in place of 22; its largest saving on a
   row is 2,874 B, and the eighth-octave ladder's largest, on a different
   row, is 1,910 B. With `256/9` it shortens the fp64 rows by 73 B more on
   average and changes no fp32 or fp128 row (re-plan). The ladder density is
   one constant of the key function. Part 1 states when the PR moves to a
   different density.
4. **Truncation without the dither, rounding to the nearest multiple.** The
   residual of an honest inner image `A s_b` is then uniform for a witness
   that does not depend on `A`, and an all-zero block has residual zero. It
   saves the dither squeeze and its plan entry. It gives up the model for
   other inputs: with residuals at the edge of the range, `||f||^2` is 2.98
   times the model mean, where the cap `R` is 1.25 times the mean (model,
   fp64 case). Finding such a witness means prescribing the low bits of
   `A s_b`. Part 5 keeps the dither because it costs no proof bytes.
5. **Sending the top bits of the last block instead of the carry.** This is
   the `Sent` mode. On the fp128 terminal shape at `w = 120` it adds
   `a w / 8 = 3,840` B of inner image and removes the 32-byte digest and the
   carry of about 290 B. The planner compares the two by bytes, and `Sent`
   is the only mode where the challenge family has no invertible member.
6. **A deterministic residual cap on the infinity route.** The residual is at
   most `B omega Delta / 2` with certainty. Before rounding, that bound is
   `omega sqrt(B) / (2 sqrt(3 kappa))` times the six-standard-deviation cap
   `R_inf`. It leaves room for a dropped bit on 2 of the 11 infinity-route
   terminal shapes, where it saves 396 B and 7,052 B (exact); `R_inf` saves
   bytes on 9 of the 11.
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
   place of `S`. The estimate of `z` over the window of Part 6 grows by 587
   to 2,201 B on the six Euclidean terminal shapes (ladder-derived), against
   a Part 5 saving of 988 to 4,252 B on the same shapes at the same
   settings. The honest prover gains nothing from the wider set, because the
   check on `z` at `S` already has the failure rate of `main`.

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
   tables.
2. **Part 6.** The header, the canonical check and the planner estimate.
3. **Part 4.** The stride in the opening parameters, its consumers, the
   terminal's pricing from its cap, and the regenerated artifacts.
4. **Part 5**, after maintainers accept its review list, in two PRs. The
   first adds the schedule fields, the pricing width, the planner rule and
   the grinding kind, with `d_t = 0` in every schedule. The second adds the
   prover and the verifier and lets the planner select `d_t >= 1`.
5. **Part 2**, after maintainers accept its review list. One PR adds the
   policy field, the per-matrix tag and the regenerated artifacts with
   `256/9` allowed. The value `1543/100` follows as its own PR.
6. **Part 3.** One PR adds the route, the family resolver and the measured
   cost of the filtered draw, with the policy tag that confirms today's
   Euclidean-route geometry. The tag for every geometry follows when
   maintainers accept items 3 and 10 of the Part 2 list.

### What every PR contains

A PR that changes a schema, a version constant, a policy or selection
identity, a table, or a generated schedule MUST change all of them that it
affects in the same PR, so that every merged commit passes CI:

- **Part 1** updates the tests that pin power-of-two keys and the number of
  covered cells, the table digests, and the artifacts.
- **Part 6** updates the transcript-version fixture, which pins
  `PROTOCOL_VERSION = 8`, the descriptor version, the known-answer vectors,
  and the artifacts, whose stored `z_payload_bytes` changes.
- **Part 4** updates the descriptor version and the artifacts.
- **The first PR of Part 5** changes serialized schedule data with truncation
  off (the two mode bytes and the dither kind's revision). It therefore
  updates the descriptor version, `GRINDING_QUERY_POLICY_REVISION` and the
  artifacts. The second updates `PROTOCOL_VERSION`, the vectors and the
  artifacts.
- **Part 2** changes the policy digest in the PR that adds the policy field,
  so that PR regenerates the artifacts too.
- **Part 3** updates `PROTOCOL_VERSION`, the descriptor version, the policy
  digest and the artifacts.

The version constants, by part:

| Constant | Advances with |
|---|---|
| `PROTOCOL_VERSION` (8) | Parts 3, 5 and 6, by one each |
| `AKITA_INSTANCE_DESCRIPTOR_VERSION` (6) | Parts 2, 3, 4, 5 and 6 |
| `GRINDING_QUERY_POLICY_REVISION` (5) | Part 5, and the value `1543/100` of Part 2 |
| table digests | Part 1 |
| policy digest | Parts 2 and 3 (new policy fields), and the new `SelectionPolicyId` values below |

Each such PR regenerates with the snapshot options named, since the
default invocation of `scripts/generate-schedule-artifacts.sh` writes
neither snapshot:

```bash
scripts/generate-schedule-artifacts.sh --catalog-snapshot artifacts/schedule-catalog.tsv --planner-cost-snapshot artifacts/schedule-planner-cost.tsv
```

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
the generator has two candidates.

- **M, the migrated schedule.** The generator reads the row's schedule from
  the artifacts of the base commit and rebuilds it under the new code. The
  *skeleton* is frozen: the fold levels, the ring dimensions, the block
  split, the bases, the digit counts, the challenge families, the routes,
  and every per-schedule option of this spec at the value the schedule has.
  In the PR that first adds an option, that value is the off value. Every
  value derived from the skeleton (lengths, setup sizes, ranks, response
  caps, descriptors, grinding plan, byte estimate) is rebuilt by the
  canonical functions. This is what `find_adapted_schedule`
  (`crates/akita-planner/src/planner.rs`) does for a frozen skeleton today,
  extended to take a catalog row of the same key as its source. M then
  passes the full schedule audit.
- **P, the planner's schedule** for the row under the new policy.

The generator writes P when both hold: P's objective tuple is not larger
than M's, and `proof_bytes(P) <= proof_bytes(M)`. If the tuples and the
bytes are equal it writes M, so that a row does not change without a gain.
Otherwise it writes M.

The rule compares the objective as the planner defines it and adds the
bytes as a second condition. It therefore also turns down a schedule that
the objective prefers and that is longer, such as the one with half the
first direct setup capacity on `fp32_dense_recursive` at 28 variables
(+815 B, re-plan). The PR lists every row where P was not written, with
both objective tuples and both byte counts, so that maintainers can
override the rule for a row in the PR.

If M is not admissible under the new code (the audit rejects it), the
generator writes P, and the PR lists the row, the audit check that failed,
and both byte counts. If P is then longer than the base catalog's row, the
PR does not merge until maintainers accept that row in the PR.

`SelectionPolicyId` (`crates/akita-schedules/src/runtime.rs`) gains two
values with new tags, 16 and 17, for the two existing objectives with this
rule; tags 14 and 15 retire, since a tag is never reused. The generator takes
the base artifacts through a new option, proposed as
`--previous-schedules <dir>`. CI regenerates with the checked-in artifacts as
that input: a checked-in schedule migrates to itself, which makes the
checked-in artifacts a fixed point and keeps the `diff` of the drift job
empty.

The rule also gives the fallback per option. M carries only values that an
earlier accepted PR selected. The planner's search for P is limited to the
values that the policy allows, and the policy allows `256/9`, `1543/100`,
a nonzero drop count and the `L2FromLinf` tags only after the reviews named
in those parts.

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
- *Part 4.* The rejection rate of fold-response attempts, by fold level,
  group, chunk configuration and witness seed, on the modeled path, and the
  number of proofs that exhaust the attempts. The part is accepted when no
  proof exhausts them and the per-attempt acceptance rate is at least the
  1/40 target of the modeled path on every fold.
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
