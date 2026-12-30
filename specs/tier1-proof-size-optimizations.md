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
current protocol, so they target `main`
([`docs/branches.md`](../docs/branches.md)).

Part 5 amends
[`specs/recompute-last-terminal-block.md`](recompute-last-terminal-block.md),
called *the terminal spec* below. It changes only what it names.

Every number in this spec carries one of these labels:

- **census**: read from the schedule artifacts and SIS tables checked in on
  `main` at `72d0519a4`;
- **exact**: a width that the SIS estimator of `akita-sis-estimator` returned
  at a bound that is not a key of the checked-in tables;
- **re-plan**: the catalog's `proof_bytes` after the planner of `main`
  re-planned all 126 catalog rows with a prototype of the change;
- **measured**: read from proofs that the prover of `main` produced and the
  verifier accepted;
- **model**: computed from a model that the text states;
- **to be measured**: not known until the part is implemented.

The scripts, the prototype patch, and the output behind every number are in
[`specs/evidence/tier1-proof-size-optimizations/`](evidence/tier1-proof-size-optimizations/README.md).

## Summary

Six changes to how Akita sizes matrices and encodes the terminal shorten the
catalog's proofs. A planner prototype re-planned all 126 catalog rows with
Parts 1, 2, 4 and 5 together (the eighth-octave ladder, the constant `256/9`,
the stride gadget and truncated inner images). The change in `proof_bytes`
(re-plan):

| Profile | Rows | Median | Mean | Range |
|---|---|---|---|---|
| fp32 | 20 | -8.68% | -10.95% | 0 to -67.49% |
| fp64 | 18 | -6.50% | -6.68% | -5.40% to -7.96% |
| fp128 | 88 | -2.01% | -2.89% | +2.10% to -59.92% |

With `1543/100` on the terminal as well, the fp64 rows shrink by 6.04% to
8.69% and the fp128 median is -2.23%. Three rows whose terminal has 22 to 58
blocks today get a deeper schedule under the stride gadget and lose 54 KB to
135 KB each. One fp128 row grows in the prototype; under Invariant 4 the
generator keeps the plan without the new option on such a row.

The six parts, with what each gives when the planner re-plans with it:

| Part | Change | Result |
|---|---|---|
| 1 | SIS tables on a ladder with eight keys per octave | alone: 22 of 88 fp128 rows and 11 of 18 fp64 rows shrink, by up to 2.23% and 3.43% (re-plan) |
| 2 | Extraction constant `256/9`, and `1543/100` on narrow folds | with Part 1: fp32 median -3.23%, fp64 -3.00%, and 38 fp128 rows by up to 6.47% (re-plan) |
| 3 | Euclidean pricing of infinity-norm folds | with `256/9`, lowers the rank of 8 fp64 fold matrices on the existing schedules (exact); not in the prototype, to be measured |
| 4 | Stride gadget for the fold response | with Part 1: the three rows above, and medians of -0.55% on fp32, -0.71% on fp64, -0.02% on fp128 (re-plan) |
| 5 | Truncated terminal inner images | with Part 1: fp32 median -5.77%, fp64 -3.29%, fp128 -1.37% (re-plan) |
| 6 | Per-proof Rice parameter | 218 to 265 bytes on each of three fp64 proofs; one byte longer on five fp32 and fp128 proofs (measured) |

The parts add up less than their sum, because Parts 1, 2 and 5 draw on the
same gap between a matrix's collision bound and the next table threshold.

Parts 2 and 5 rest on security arguments that no one has reviewed. A schedule
MUST NOT select `256/9`, `1543/100` or a nonzero `inner_image_drop_bits`
until maintainers accept the review lists of those parts. Parts 1, 3, 4 and 6
do not depend on that review.

The fp128 rows gain least. Their terminal sits 4.8 to 5.0 bits of squared
norm above the bound at which the next lower rank becomes secure, and Parts
1 and 2 together recover at most about 3 bits. See
[Where the bytes are](#where-the-bytes-are).

## Intent

### Goal

Lower the serialized proof size of the catalog rows, with these limits: no
row's `proof_bytes` rises, no security target changes, and no part adds a
hardness assumption.

The parts introduce the following. Names that do not exist on `main` are
proposals.

**Part 1, SIS tables on a finer ladder.** The Euclidean table gets eight keys
in each octave of the squared collision norm, in place of one, over the range
of bounds that schedules use. The infinity-norm table gets three bounds
between each pair of adjacent role-A bounds. `sis_l2_table_key_for_collision_sq` and
`ceil_supported_linf_bound` round up to the next key of the finer ladder.

**Part 2, extraction constant.** The planner policy gains a value that selects
the constant of `role_a_collision_l2_sq_for_response_bound`
(`crates/akita-params/src/sis/norm_bound.rs`): `64` as today, `256/9`, or, on
folds with at most eight challenge coordinates, `1543/100`.

**Part 3, Euclidean pricing of infinity-norm folds.** A fold whose response is
bounded only coordinate by coordinate MAY use the operator-norm-filtered
challenge family, and the planner MAY then price its A matrix on the Euclidean
table against the bound that the coordinate bound implies.
`InnerCommitSecurityRoute` gains a variant for this, `L2FromLinf`.

**Part 4, stride gadget.** The opening parameters of a fold whose A matrix is
priced from the coordinate bound gain a public integer `top_stride`, the
weight `g` of the highest fold-response digit. `g = b^(digits-1)` is today's
gadget.

**Part 5, truncated terminal inner images.** The predecessor of the terminal
sends the top `W - d_t` bits of every coefficient of every sent inner image,
where `W` is the bit length of the modulus. The terminal response gains a
short *carry* payload, and the verifier accepts the A check up to a bounded
residual. The terminal schedule gains `inner_image_drop_bits` (the value
`d_t`; zero selects today's protocol) and `inner_image_last_block`
(`Recomputed` or `Sent`).

**Part 6, per-proof Rice parameter.** The terminal `z` payload starts with one
byte that names the Rice parameter of that proof. The verifier accepts only
the parameter that gives the shortest payload for the decoded `z`.

### Invariants

1. **Off means today's protocol.** With the constant `64`, no fold on the
   `L2FromLinf` route, `top_stride = b^(digits-1)` everywhere, and
   `inner_image_drop_bits = 0`, the prover and verifier MUST produce and
   accept the same transcript as `main` does for the same schedule, and the
   same proof bytes apart from the one-byte header of Part 6 and the version
   constants. The existing round-trip tests protect this once the new fields
   default to those values.
2. **One bound for the verifier and for sizing.** Each bound that Module-SIS
   sizing reads MUST be the value the verifier enforces: the joint cap `J` or
   the residual cap `R_inf` of Part 5, the stride `g` of Part 4, and the
   coordinate bound of Part 3. One function derives each of them from the
   schedule, and the planner, the schedule audit, the prover and the verifier
   all call that function. This is the rule of `AGENTS.md` against separate
   certification and pricing bounds.
3. **The tables only gain keys.** Every key of today's tables is a key of the
   new tables, with the same row. Every row is monotone: the largest secure
   width does not grow when the bound grows or the rank falls. A lookup under
   Part 1 therefore never returns a higher rank than today's lookup.
4. **No row gets longer.** A regenerated catalog MUST show no row with a
   larger `proof_bytes` than the catalog of its base commit, apart from the
   header byte of Part 6. The planner's search does not give this by itself:
   in the prototype re-plans, one to four rows with a recursive setup grow
   once the stride is priced. The schedule generator therefore plans each
   row twice in a PR that adds a per-schedule option (the extraction
   constant, the `L2FromLinf` route, `top_stride`, `inner_image_drop_bits`):
   once with the option available and once with it fixed to its off value.
   It writes the plan with the smaller `proof_bytes`, and the plan with the
   option off on a tie. Part 1 changes the tables and has no off value; its
   PR MUST show that no row grows (none does in the three ladder re-plans).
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
7. **Completeness.** An honest terminal attempt passes the new gates of
   Part 5 with probability at least `1 - 10^-3` (model), and a rejected
   attempt is retried by the existing fold-response nonce search. The carry
   caps and the carry byte budget are implied by the gates, so they add no
   failure of their own. `FOLD_RESPONSE_ATTEMPTS` does not change. Part 4
   keeps the per-attempt failure target that the planner already uses for
   the honest cap.
8. **Transcript.** The dither of Part 5 is one challenge message at its own
   plan entry, drawn directly before the truncated inner images are
   absorbed. The truncated inner images and the digest are absorbed at the
   positions the full inner images and their digest have today. The carry
   payload is absorbed after the `z` payload, and no challenge depends on
   it.
9. **Invertible challenge.** In the `Recomputed` mode of Part 5 the schedule
   audit rejects a terminal whose challenge family has an even number of
   coefficients equal to `+1` or `-1`. The verifier also rejects a last fold
   challenge with an even number of odd coefficients.

### Non-Goals

- **Inner images of nonterminal folds.** They are not sent; the outer
  commitment binds them.
- **The `e` blocks.** The consistency check on them is an exact equation, so
  they stay at full width.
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
the catalog of its base commit row by row, on the logical key of the row.

Part 1:

- [ ] The regenerated tables contain every row of today's tables unchanged,
  and a test asserts that every row is monotone in the bound and in the rank.
- [ ] `sis_role_cells` and `ceil_supported_linf_bound` cover the new
  infinity-norm bounds, and the table digests change.
- [ ] No row's `proof_bytes` rises in the regenerated catalog, and the PR
  reports the change for every row next to the re-plan figures of this spec.

Part 2:

- [ ] Maintainers have reviewed a written proof of the
  [extraction argument](#part-2-extraction-constant), covering every item of
  its review list, and recorded the result in this spec. The policy value
  `256/9` is selected in no accepted schedule before that.
- [ ] A test asserts the collision bound under each policy value against its
  formula, and the schedule audit recomputes the bound from the policy value.
- [ ] The value `1543/100` is selected only on a fold with at most eight
  challenge coordinates whose grinding plan carries the added loss factor.

Part 3:

- [ ] A round trip passes on a schedule with a fold on the `L2FromLinf` route.
- [ ] The schedule audit rejects that route on a fold whose challenge family
  is not operator-norm filtered.
- [ ] The verifier time of the filtered challenge draw on such a fold is
  reported.

Part 4:

- [ ] A round trip passes on a schedule with a stride below `b^(digits-1)`.
- [ ] The prover's admission interval, the prover's decomposition and the
  verifier's recomposition agree with the reference of
  [`stride_gadget_check.py`](evidence/tier1-proof-size-optimizations/stride_gadget_check.py)
  on every stride of a small parameter set.
- [ ] The measured rate at which the prover rejects a fold-response attempt
  on a stride fold is at most the planner's per-attempt target.

Part 5:

- [ ] Maintainers have reviewed the [binding argument](#binding-argument),
  covering every item of its review list, and recorded the result in this
  spec. Implementation does not merge before that.
- [ ] A round trip passes on at least one fp32, one fp64 and one fp128
  Euclidean-route schedule and one infinity-route schedule with `d_t > 0`,
  covering both carry variants and the `Sent` mode.
- [ ] Negative tests, none of which panics: a carry or wrap coefficient above
  its cap; a nonzero padding bit in the truncated images or in the carry
  payload; a trailing byte; a carry payload longer than its budget; a
  response one above the joint cap; a residual coefficient above `R_inf`; a
  last block whose digest differs; a last fold challenge with an even number
  of odd coefficients; and a schedule outside each precondition.
- [ ] The prover and verifier produce the same transcript events for the
  dither, and a test vector fixes the dither bits for one schedule.
- [ ] Over at least 1,000 proofs with distinct witness seeds per profile, the
  rate at which a terminal attempt fails a new gate is at most `10^-2`, and
  no proof exhausts `FOLD_RESPONSE_ATTEMPTS`.

Part 6:

- [ ] The verifier rejects a header outside the window, and a header that is
  inside the window but is not the canonical parameter of the decoded `z`.
- [ ] Over at least 20 proofs with distinct witness seeds per profile mode,
  the `z` payload is never longer than under the scheduled parameter plus the
  header byte, and the PR reports the mean change.
- [ ] The PR reports, per profile mode, on how many of those proofs the
  canonical parameter differs from `rice(x)` at the variance of the response
  model. If it differs on none, maintainers choose in the PR between the
  header and Alternative 1, which schedules `rice(x)` and sends no header.

All parts:

- [ ] The CI preflight of `AGENTS.md` and the three Clippy configurations
  pass.
- [ ] `scripts/generate-schedule-artifacts.sh` regenerates the artifacts.
- [ ] Verifier time and recursion-verifier cycles are reported for the modes
  that the recursion benchmark supports. A regression above 2% blocks the PR
  until maintainers accept it in the PR.
- [ ] `PROTOCOL_VERSION` advances with Parts 5 and 6.
  `AKITA_INSTANCE_DESCRIPTOR_VERSION` advances with every part that changes
  descriptor bytes, and `GRINDING_QUERY_POLICY_REVISION` with Part 5 and with
  the value `1543/100` of Part 2.

The profile workloads use fixed seeds
(`crates/akita-pcs/examples/profile/workload/single_group.rs`). The proofs
counted above MUST come from distinct witness seeds, so the implementation PR
adds a seed input to the profile example.

### Testing Strategy

Existing tests that must keep passing: the workspace test pass of
[`.github/workflows/full-tests.yml`](../.github/workflows/full-tests.yml), in
particular the terminal round-trip and tamper tests, the Golomb-Rice tests in
`crates/akita-params/src/golomb_rice.rs`, the schedule audit of
`akita-schedules`, and the SIS table tests of `akita-params`.

New tests:

- Part 1: the monotonicity test; a test that every old key is a new key with
  an equal row; a test of the ladder key function against its definition on
  both sides of every multiplier.
- Part 2: the formula test and the audit test of the acceptance criteria.
- Part 3: the route test and the audit rejection.
- Part 4: an exhaustive small-parameter test of coverage, diameter and
  decomposition; the agreement test of the acceptance criteria.
- Part 5: a unit test of the inverse modulo `2^w` against a product check on
  every challenge family of the catalog; a property test that the verifier's
  recovery of the last block equals the prover's truncation on random inner
  images, for both carry variants, including coefficients in the top `Delta`
  values below `q` and all-zero blocks; the round-trip and negative tests; a
  schedule audit test for each precondition.
- Part 6: a unit test of the canonical parameter against a direct search,
  with ties; the two rejection tests.

Feature combinations: the three Clippy configurations of `AGENTS.md`. No
part adds a Cargo feature.

### Performance

#### Proof size

The planner of `main`, with a prototype of the pricing of Parts 1, 2, 4 and
5, re-planned all 126 catalog rows under twelve settings. Each cell is the
change of `proof_bytes` against the catalog of `main`: mean / median / best
row. All figures are re-plan figures.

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

Rows without a key count use the eighth-octave ladder. The last row is an
upper bound, not a reachable result: Part 2 allows `1543/100` only on folds
with at most eight challenge coordinates, and 104 of the 194 Euclidean-route
fold matrices of that re-plan have more.

How to read the table:

- **The rows without Part 2 or Part 5 need no new security argument.** Parts
  1 and 4 alone give the row "Part 1 + Part 4".
- **The means of fp32 and fp128 are dominated by three rows.**
  `fp32_dense_recursive` at 20 and 24 variables and `fp128_dense_recursive`
  at 20 variables end today in an infinity-route terminal of 22 to 58 blocks.
  With the stride gadget the planner finds a deeper schedule for each and
  the row loses 54 KB to 135 KB. The medians describe the other rows.
- **A row that grows.** The planner minimizes its own estimate, and with the
  prototype's stride pricing the estimate and the final `proof_bytes`
  disagree on a few rows with a recursive setup: four rows grow by 1 B to
  2,942 B under Parts 1 and 4, and one row by 1,634 B to 1,954 B once Part 5
  is on. Under Invariant 4 the generator keeps the plan without the new
  option on a row that would grow.
  The implementation PR of Part 4 MUST find the cause.
- **fp64 terminals move.** Under `1543/100` on the terminal the planner puts
  all 18 fp64 terminals at ring dimension 128 with rank 3, in place of ring
  dimension 64 with rank 8.

What the prototype leaves out, so that these figures are not yet the
design's figures: it does not implement Parts 3 and 6; it does not truncate
infinity-route terminals, where the existing schedules would save 668 B to
31,964 B on eight of the ten shapes (exact); it rounds the stride bound to
today's infinity-norm keys and switches the schedule audit off for that
bound; it does not price the grinding bits that `1543/100` adds. For the
variants with Part 5 the bytes are the planner's schedule with the saving
that the formulas of Part 5 give at the chosen terminal. The evidence README
lists every difference.

The catalog's `proof_bytes` counts the `z` payload at its byte budget. On
eight proofs of `main` the `z` payload is 2,386 to 3,903 bytes below the
budget (measured), so a real proof is that much shorter than its catalog row,
before and after this spec.

#### Part 6

On eight proofs of `main`, one per profile mode and size, the canonical
parameter is one above the scheduled parameter on the three fp64 proofs and
saves 219, 261 and 266 bytes before the header byte. It equals the scheduled
parameter on the three fp32 and two fp128 proofs, which get one byte longer
(measured, `replan/rice-measured.txt`). The model predicted 289 to 387 bytes
on fp64 (model).

#### Time

No part has an implementation, so prover time, verifier time and recursion
cycles are not measured. Expected direction: Part 5 adds one challenge
squeeze, bit unpacking and arithmetic modulo `2^w` on `n d` coefficients to
the terminal check; Part 6 adds one pass over `z`; Part 3 replaces a plain
challenge draw by a filtered one on the folds that use it; Parts 1, 2 and 4
change sizes only. A re-planned schedule can have a different number of fold
levels (20 of 88 fp128 rows in the combined re-plan), which changes prover
and verifier time in either direction. The acceptance criteria require the
measurements.

### Risks

1. **The binding argument of Part 5 is a sketch.** It reduces the truncated
   check to today's check on a wider matrix. No one has reviewed it. If the
   review finds that the wider matrix needs a larger collision bound, `d_t`
   falls by about half a bit for each factor of two in that bound.
2. **The extraction argument of Part 2 is unreviewed.** This spec checked its
   arithmetic only. Parts 1, 3, 4, 5 and 6 do not depend on it. Without it
   the result is the row "Parts 1, 4, 5" of the performance table in place
   of the row below it: the fp64 median is -3.65% in place of -6.50%, and
   Part 5 drops one bit less.
3. **The re-plan figures come from a prototype.** The prototype changes the
   planner's pricing only. It does not produce proofs, it prices Part 5 at
   the terminal's existing rank, it prices the stride on today's
   infinity-norm keys with the schedule audit off for that bound, and it
   omits Parts 3 and 6 and the infinity-route terminals. The three rows that
   lose 54 KB to 135 KB depend on the stride pricing alone. A few rows grow
   under it, which shows that the planner's estimate and the final bytes
   disagree there. The evidence README lists each difference from the
   design.
4. **Recursion cost.** Part 5 adds arithmetic modulo `2^w`, bit unpacking and
   a dither squeeze to the verifier, and Part 3 adds filtered challenge draws
   on early folds. Neither cost is measured.
5. **Part 4 touches every consumer of the power-of-`b` gadget.** The list
   under [Part 4](#part-4-stride-gadget-for-the-fold-response) may be
   incomplete.
6. **The honest residual of Part 5 is fixed before the nonce search.** If the
   block residuals of one proof are unusually large, every attempt of that
   proof sees them. The cap covers nine standard deviations of that sum
   (model), so the effect is negligible, but the measurement of the
   acceptance criteria is over distinct proofs for this reason.

### Verification status

What was checked, and how:

- **Census and exact pricing.** `sizing_census.py` reads all 924 A matrices
  of the catalog and asserts that each rank is the table's minimum.
  `exact_pricing.py` prices every matrix under each part with widths that
  the SIS estimator returned at the exact bounds.
- **Planner re-plans.** Twelve re-plans of all 126 rows with the prototype
  patch. With every switch off, the patched planner reproduces the catalog
  of `main` on all 126 rows.
- **Part 2 arithmetic.** `extraction_constants_check.py` checks the
  inequalities and the gains of 1.170 and 2.052 bits. It does not check the
  extraction argument.
- **Part 4.** `stride_gadget_check.py` checks coverage, diameter and
  decomposition exhaustively on 364 triples of base, digits and stride.
- **Part 5.** `truncation_model.py` checks the residual range, the integer
  identity, the caps, the recovery of the last block, uniqueness of the
  carry and the payload budget on twelve cases, with 0 gate failures in
  4,872 attempts.
- **Part 6.** `rice_parameter_check.py` checks the rule and uniqueness, and
  eight proofs of `main` were measured.

What was not checked:

- The security arguments of Parts 2 and 5. Their review lists state what a
  maintainer security review must settle.
- Any proof under any part. No part is implemented in the prover or the
  verifier.
- Part 3 and the infinity-route case of Part 5 in a re-plan.
- The cause of the rows that grow under the prototype's stride pricing.
- Time, memory and recursion cost.

## Design

### Architecture

#### Notation

| Symbol | Meaning |
|---|---|
| `q = 2^W - theta` | The modulus. `(W, theta)` is `(32, 99)`, `(64, 59)` or `(128, 0x6A23801F)` |
| `d` | Ring dimension of the A matrix; the ring is `Z_q[X]/(X^d + 1)` |
| `n`, `m` | Rank and width (columns) of the A matrix |
| `B` | Number of live blocks of the terminal; `last = B - 1` |
| `s_b`, `t_b = A s_b` | Witness block `b` and its inner image, `n` ring elements |
| `c_b` | Fold challenge of block `b` |
| `kappa`, `omega` | `count_pm1 + 4 count_pm2` and `count_pm1 + 2 count_pm2`: the squared Euclidean norm and the L1 norm of a challenge |
| `Gamma` | Operator-norm threshold of a filtered challenge family: 18 for `(31, 11)` at `d = 64`, 13 for `(31, 0)` at `d = 128` |
| `z = sum_b c_b s_b` | The fold response |
| `S` | `response_l2_sq_cap`, the verifier's bound on the squared Euclidean norm of `z` on the Euclidean route |
| `C` | The extraction constant: `64`, `256/9` or `1543/100` |
| `center_N(x)` | The representative of `x` modulo `N` in `(-N/2, N/2]` |
| `round(x / D)` | `floor((x + D/2) / D)` |
| `isqrt_ceil(x)` | The smallest integer whose square is at least `x` |

Products of ring elements are in `Z[X]/(X^d + 1)` unless a modulus is named.

A *Euclidean-route* A matrix is priced on the Euclidean table against
`C Gamma^2 S`, and the verifier checks `||z||_2^2 <= S`. An *infinity-route*
A matrix is priced on the infinity-norm table against a bound on the largest
coordinate of a collision, and the verifier checks the digit range of `z`.

#### Where the bytes are

The terminal response is 55% to 74% of `proof_bytes` on the Euclidean-route
rows (census, with `z` at its byte budget). It has three payloads. The table gives one line for each
terminal shape of the 114 Euclidean-route rows; `n` is the rank of the A
matrix.

| Profile | Rows | `d`, `n`, blocks | `z` bytes | `t` bytes | `e` bytes | `proof_bytes` |
|---|---|---|---|---|---|---|
| fp128 | 80 | 64, 4, 6 | 24,576 | 20,480 | 5,120 | 68,084 to 89,822 |
| fp128 | 1 | 64, 4, 7 | 24,576 | 24,576 | 6,144 | 82,002 |
| fp32 | 11 | 128, 8, 5 | 24,576 | 16,384 | 2,048 | 60,856 to 73,231 |
| fp32 | 4 | 128, 7, 7 | 22,528 | 21,504 | 3,072 | 69,557 to 75,676 |
| fp64 | 15 | 64, 8, 5 | 24,576 | 16,384 | 2,048 | 68,341 to 78,136 |
| fp64 | 3 | 64, 8, 6 | 24,576 | 20,480 | 2,560 | 66,513 to 77,009 |

The `z` column is the scheduled byte budget of the payload. The other 12
rows have infinity-route terminals; four of them have 22 to 58 blocks and a
`t` section of 98 KB to 263 KB.

What a change that keeps the protocol's structure can reach in each payload:

- **`z`.** The Rice code is already within 168 to 342 bytes of the entropy of
  the response model on fp128 and fp32, and within 217 to 242 bytes on fp64
  once the parameter is right (model). Part 6 collects what is left. A
  shorter `z` needs a smaller response or fewer coordinates, which is a
  different fold shape.
- **`e`.** The consistency check on the `e` blocks is an exact equation, so
  every bit is needed.
- **`t`.** It is `(B - 1) n d W` bits: full-width field elements. Two things
  can shrink it: a lower rank `n`, and fewer bits per coefficient (Part 5).

Both ways of shrinking `t` draw on one quantity: the gap between the
collision bound that the terminal must tolerate and the largest bound at
which the table still certifies the rank. The numbers, in bits of squared
norm (exact):

| Profile | Largest bound at rank `n` | Largest bound at rank `n - 1` | Terminal bound at `C = 64` | Needed to drop one rank |
|---|---|---|---|---|
| fp128, `n = 4` | 46.4 | 40.1 | 44.95 to 45.14 | 4.8 to 5.0 |
| fp32, `n = 8` | 46.4 | 43.4 | 43.48 | 0.1 |
| fp32, `n = 7` | 43.4 | 40.1 | 41.89 | 1.8 |
| fp64, `n = 8` | 46.4 | 43.4 | 45.51 to 45.62 | 2.1 to 2.2 |

What the parts add to that gap: a finer ladder recovers the rounding loss,
up to one bit and half a bit on average (Part 1); the constant `256/9`
gives 1.17 bits and `1543/100` gives 2.05 bits (Part 2). That is enough for
a rank step on fp32, where adjacent ranks are 3 bits apart. It is not enough
on fp128, where they are 5.5 to 6.3 bits apart and the terminal sits 4.8
bits above the next rank.

Truncation uses the same gap in the other direction: the residual of the
dropped bits adds to the collision bound, so `d_t` is limited to the bits
that fit under the rank's largest bound. That is 8 to 10 bits out of 128 on
fp128, and 7 to 9 out of 32 on fp32. This is why the same mechanism saves
5% to 6% of the `t` section on fp128 and 19% to 32% on fp32.

A reduction of the fp128 terminal by more than about 2% therefore needs a
change of structure: fewer or narrower inner images, or a different
commitment to them. Those are outside this spec.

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
bound. Every key of today's table is on the ladder.

The range `[2^32, 2^68)` contains every Euclidean bound that the catalog
prices under any part of this spec: the Euclidean-route matrices lie between
`2^37.4` and `2^49.4`, and the bounds of Part 3 between `2^33.6` and `2^67.0`
(census).

A rounding step of one eighth of an octave loses at most 0.125 bits of
squared norm. On the catalog it gives the same rank as the exact bound for
every Euclidean-route matrix but one, under each constant of Part 2 (exact).
A quarter-octave ladder gives a higher rank than the exact bound on 6 fp32
folds, and one bit less truncation in Part 5 on three of the six terminal
shapes. See [Alternatives](#alternatives-considered).

The ladder matters most where the planner chooses among schedules. Re-planned
with the eighth-octave ladder and nothing else, 22 of 88 fp128 rows and 11 of
18 fp64 rows get shorter, 10 and 5 of them with a different number of fold
levels, and no row gets longer. Re-planned with a quarter-octave ladder, 1
fp128 row and 11 fp64 rows get shorter (re-plan). The fp32 rows do not change
under either ladder alone. Every Euclidean key that a re-planned schedule
selects lies in `[2^32, 2^68)`.

The estimator produces the new rows with the command that produced today's
rows (`euclidean_width_table` in `crates/akita-sis-estimator/examples/`),
given the ladder keys as bounds. The estimator is deterministic, so the rows
at powers of two do not change.

The table of `main` is a function of the total dimension `rank * d` and the
key: for all 2,397 pairs of entries with ring dimensions `d` and `2d` and
ranks `2r` and `r`, the width at `(2d, r)` is `floor(width(d, 2r) / 2)`
(census). The implementation SHOULD store one row per total dimension. That
is 60 distinct total dimensions for each key, in place of 100 entries. The
ladder has 336 keys in place of 84, so the table is about 2.4 times today's
406 KB of generated source (model).

##### Infinity-norm table

The role-A bounds of the infinity-norm table are `4 omega (2^k - 1)` for the
exponents of `INNER_RESPONSE_DIFFERENCE_EXPONENTS` and each production
challenge mass `omega`, plus the entries of
`Q128_MULTI_CHUNK_INNER_REFINEMENTS`
(`crates/akita-params/src/sis/coverage.rs`). `ceil_supported_linf_bound`
rounds a bound up to the next registered one.

On the catalog these keys lose nothing today: none of the 546
infinity-route A matrices has a lower rank at its exact bound than at its
key (exact). They do lose when Part 4 moves a bound between two keys. Part 1
therefore registers, for each production challenge mass and each pair of
adjacent exponents `k` and `k + 1`, the three bounds

```text
4 * omega * ( ceil(2^k * mult_i / 2^40) - 1 )      i in {1, 2, 3}
```

up to `MAX_INNER_RESPONSE_DIFFERENCE`. The implementation adds them to the
coverage registry, generates their rows with the `infinity_width_table`
command of `AGENTS.md`, and updates the table digest and its provenance
record.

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
two denominators. The squared bound is `64 Gamma^2 S`.

##### Proposal

Write `u = c - c'` and `v = z - z'` for two accepting transcripts that differ
in one fold challenge and agree on every earlier message. Call the set of
accepting transcripts that differ only at that challenge coordinate a *line*,
and call `v / u` modulo `q` the *slope* of a pair. Two pairs `e = (u_e, v_e)`
and `f = (u_f, v_f)` with different slopes give the nonzero kernel vector
`D_ef = u_f v_e - u_e v_f` of the A matrix. The baseline bounds
`||D_ef||` by the triangle inequality for one pair `e` and one pair `f`. The
proposal collects more points on each line and bounds the average of
`||D_ef||^2` over pairs, which is at least the smallest value.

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
   and `I_t <= 4t / (t - 1)` for `t >= 4`, so claim 3 never gives a larger
   bound than claim 2 at the same number of points.

**Fewer extractor calls.** Collecting four points at every challenge
coordinate multiplies the extractor's work at every level of the transcript
tree. The proposal keeps two points everywhere except at the one coordinate
where the two openings disagree. There it asks for a third point only when
the first two responses are farther apart than `sqrt(3) Z`. Three vectors of
norm at most `Z` have squared pairwise distances that sum to at most
`9 Z^2`, so they are not all pairwise that far apart. The graph of far pairs
on any set of accepted responses is therefore triangle-free, and by Mantel's
theorem it has at most `floor(t^2 / 4)` edges on `t` vertices: at most half
of the ordered pairs drawn independently with replacement are far. A near
pair is combined with one fresh line of 49 points, which gives
`sqrt(k_49) (2 + sqrt(3)) = 5.3326 <= 16/3`.

**Three slopes.** On a fold with `F <= 8` challenge coordinates, collecting
three different slopes at one coordinate and nine points per line gives
`max(I_9, (18/8) sqrt(3)) = 3.928`, that is, `C = 15.43`, stored as
`1543/100`. The extractor then tests up to `2^(F+1)` combinations, which
multiplies the knowledge error of that fold by `2^(F+1)`.

##### What was checked

Checked numerically by
[`extraction_constants_check.py`](evidence/tier1-proof-size-optimizations/extraction_constants_check.py)
(model): the centering identity, `2 sqrt(k_4 k_4) = 16/3`, `I_4 = 4.5`,
`I_t <= 4t / (t - 1)` for `t` up to 1000, the bound `9 Z^2` on three vectors,
the value 5.3326, and `max(I_9, (18/8) sqrt(3)) = 3.928`.

##### Review list

The written proof that maintainers review MUST establish each of these. None
is established here.

1. The definition of a slope when `u` is not invertible, and the treatment of
   a line whose pairs have no common slope and no two different slopes.
2. Claim 2, including that the average over pairs is taken over the
   extractor's own sampling and that the pair it returns is nonzero.
3. The weight argument behind `I_t` in claim 3.
4. The expected number of extractor calls. The first draft of this proposal
   stated 1.504 times the calls of the pairwise extractor. This spec has no
   derivation of that figure.
5. The knowledge error. The extractor asks for up to 49 accepting
   transcripts at one coordinate, and the accounting of
   [`specs/transcript-grinding.md`](transcript-grinding.md) prices a family
   of pairs. The accounting MUST be redone for this extractor before any
   grinding target is reused.
6. For the value `1543/100`: the factor `2^(F+1)`, and that the grinding plan
   of the fold carries it as an added loss factor of `F + 1` bits.

##### Policy

The constant is a value of the planner policy, so it enters the policy
digest of the artifacts:

```text
collision_l2_sq = ceil( num * Gamma^2 * S / den )
(num, den) in { (64, 1), (256, 9), (1543, 100) }
```

After the review, `256/9` is the default for every Euclidean-route matrix.
`1543/100` is selected per fold, only where `F <= 8` and the fold's
proof-of-work entry gains `F + 1` bits. The terminal has `F = B`, which is 5
to 7 on the Euclidean-route terminals of the catalog. The schedule audit
recomputes the bound from the policy value and rejects `1543/100` on a fold
with more than eight challenge coordinates.

Both values are current-protocol policy on `main`, not an opt-in extension:
once selected they change the schedules that every prover and verifier use.

#### Part 3: Euclidean pricing of infinity-norm folds

On an infinity-route fold the verifier checks the digit range of the
response, so every coordinate of `z` lies in the reach of the gadget. Let
`Z_inf` be the largest magnitude in that reach, multiplied by the number of
chunks, and `N` the number of coordinates of `z`. Then
`||z||_2^2 <= N Z_inf^2` with no further check, and the Euclidean extraction
bound applies with `S = N Z_inf^2`:

```text
collision_l2_sq = ceil( num * Gamma^2 * N * Z_inf^2 / den )
```

This is useful only with a small `Gamma`. With `Gamma = omega`, the L1 norm,
the bound exceeds the table or the modulus on every fold of the catalog. The
two filtered families give `Gamma = 18` at `d = 64` and `Gamma = 13` at
`d = 128`, against `omega = 51` to `53`.

Part 3 lets the planner choose, for a fold with `d` in `{64, 128}`:

1. the challenge family of that fold: the family of today, or the filtered
   family of that ring dimension;
2. with the filtered family, the route of the fold's A matrix: the
   infinity-norm table as today, or the Euclidean table at the bound above.
   The second choice is the `L2FromLinf` route.

The planner takes the choice with the lower rank and keeps today's choice on
a tie. The verifier does not check a Euclidean norm on the `L2FromLinf`
route. It draws the fold's challenges from the filtered family, with the
predicate it already uses on Euclidean-route folds, and checks the digit
range as today. The schedule audit recomputes `Z_inf`, `N` and the bound,
and rejects the route on a fold whose family is not filtered.

On the matrices of the catalog as they are, with the filtered `Gamma` in
place of the fold's own family and the eighth-octave ladder, the
`L2FromLinf` route lowers the rank of no matrix at `C = 64` and of 8 fp64
matrices at `256/9` (exact; the fold's digits are held fixed). At `1543/100`
it would lower the rank of 25 fp128, 10 fp64 and 4 fp32 matrices, but every
one of them has more than eight blocks, so Part 2 does not allow that
constant there. The gain of Part 3 on the existing schedules is therefore
the 8 fp64 matrices, all at fold level 1 or 2, and it needs Part 2.

The planner prototype does not implement this route, so its effect on
`proof_bytes` is to be measured: a lower rank at an early fold shortens the
next witness, and the planner then re-plans the folds after it. The re-plans
of Part 1 show that a cheaper matrix can move a whole schedule, which a
static count does not capture.

The filtered draw costs the verifier one evaluation of the operator-norm
predicate per candidate challenge. Early folds have many blocks, so this
cost is to be measured before Part 3 is enabled on a fold.

#### Part 4: stride gadget for the fold response

##### Construction

A fold response coordinate is decomposed into `digits` balanced digits in
`[-b/2, b/2 - 1]`, with `b = 2^log_basis_open`, and the digit range check
uses that one interval for every digit. The weights are
`1, b, ..., b^(digits-1)` (`gadget_row_scalars`,
`crates/akita-params/src/layout/digit_math.rs`).

For `b >= 4` and `digits >= 2`, replace only the highest weight by a public
integer `g` with `1 <= g <= b^(digits-1)`:

```text
weights = (1, b, ..., b^(digits-2), g)
S_low   = 1 + b + ... + b^(digits-2)
```

The digit range does not change, so the range check does not change. The
following hold. The script checks them exhaustively for `b` in {4, 8, 16},
two and three digits, and every `g` (model).

1. The digit vectors reach exactly the integers of
   `[-(b/2)(S_low + g), (b/2 - 1)(S_low + g)]`. The lower digits reach a
   block of `b^(digits-1)` consecutive integers, and consecutive translates
   by `g <= b^(digits-1)` leave no gap.
2. The diameter of that interval is `(b^(digits-1) - 1) + (b - 1) g`, which
   is `b^digits - 1` at `g = b^(digits-1)`.
3. Decomposition: take the top digit as `round(z / g)` clamped to the digit
   range; if the remainder is above `(b/2 - 1) S_low`, add one to the top
   digit, and if it is below `-(b/2) S_low`, subtract one; decompose the
   remainder with today's balanced decomposition. This needs one division
   by `g` per coordinate where today's decomposition shifts.
4. For a cap `tau`, the smallest stride whose positive reach covers it is
   `g = clamp(ceil(tau / (b/2 - 1)) - S_low, 1, b^(digits-1))`.

On `main` the collision bound of an infinity-route A matrix is
`4 omega (b^digits - 1) chunks` (`rounded_up_role_a_inf_norm`,
`crates/akita-params/src/sis/norm_bound.rs`). With a stride it is
`4 omega ((b^(digits-1) - 1) + (b - 1) g) chunks`, rounded up to a key of the
finer ladder of Part 1.

##### The cap

`derive_inner_commitment_candidate`
(`crates/akita-planner/src/schedule_params/candidate.rs`) receives a
`modeled_linf_cap` and a universal digit count from the honest fold policy.
It sets the digit count to the smaller of the universal count and
`num_digits_for_linf_cap(modeled_linf_cap)`.

The stride uses `tau = modeled_linf_cap`, and only when that cap is present
and its digit count is the one selected. Otherwise the fold keeps
`g = b^(digits-1)`. A matrix that a precommitted group has already frozen
keeps its rank and its gadget, so the stride applies only to matrices that
the planner sizes for the schedule at hand.

The prover rejects a fold-response attempt whose extrema leave the
representable interval (`admit_fold_response`,
`crates/akita-cpu-backend/src/opaque/fold.rs`, with the bounds of
`balanced_digit_representable_bounds`). With a stride, that interval MUST be
the reach of claim 1. The reach covers `tau`, and the planner's per-attempt
failure target is the probability that an honest response exceeds `tau`, so
the rejection rate stays within the target. Today the reach is wider than
`tau`, so the realized rate may rise toward the target.

##### Consumers

Power-of-`b` weights are assumed in `gadget_row_scalars`,
`crates/akita-params/src/sis/decomposition_digits.rs`, the prover's
mask-and-shift decomposition (`balanced_decompose_centered_i32_i8_into`,
`crates/akita-cpu-backend/src/opaque/witness_build/finalize.rs`), the
prover's admission interval, the verifier's `geometric_axis`
(`crates/akita-verifier/src/coefficient_packing_relation/compact.rs`), and
the descriptor (`crates/akita-params/src/layout/params/descriptor.rs`). The
stride applies to the fold-response gadget only (`num_digits_fold`), and each
of these gets a path for it. The descriptor gains `top_stride`, so
`AKITA_INSTANCE_DESCRIPTOR_VERSION` advances.

##### Effect

With an unrestricted stride, the rank falls by one, for some stride that
still has `digits` digits, on 174 of 391 nonterminal infinity-route matrices
on fp128, 38 of 72 on fp32, 38 of 71 on fp64, and on 6 of 7 and 5 of 5
terminals on fp128 and fp32 (exact). The stride that the honest cap allows
decides how many of these the planner gets.

Re-planned with the stride and the eighth-octave ladder, 15 of 20 fp32
rows, 16 of 18 fp64 rows and 49 of 88 fp128 rows change `proof_bytes`. The
medians are -0.55%, -0.71% and -0.02%. Three rows that end today in an
infinity-route terminal of 22 to 58 blocks get a deeper schedule:
`fp32_dense_recursive` at 24 variables goes from 199,278 B to 70,154 B, the
same family at 20 variables from 311,682 B to 257,264 B, and
`fp128_dense_recursive` at 20 variables from 185,368 B to 75,442 B. Four
rows grow, by 1 B to 2,942 B (re-plan). The prototype rounds the stride
bound up to a key of today's infinity-norm table and does not run the
schedule audit on that bound, so the implementation PR MUST reproduce these
rows with the audit on.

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

##### Dither

When `d_t >= 1`, both parties draw a *dither* `u[b][i][j]` in `[0, Delta)`
for every block `b` including the last, every row `i < n` and every
coefficient `j < d`:

- The draw is one challenge message at a new site,
  `FoldSite::NextWitnessInnerDither { level }`, with stage 4 of the
  next-witness family. It comes directly before the absorb of
  `NextWitnessInnerState`.
- The message is `ceil(B n d d_t / 64)` transcript words. Coefficient
  `(b, i, j)` has index `x = (b n + i) d + j` and takes bits
  `[x d_t, (x + 1) d_t)` of the message read as little-endian 64-bit words.
  This is the bit order of the sparse-message codec. Bits past the last
  coefficient are ignored.
- The grinding plan gains one entry for the site, of kind `ProofOfWork` with
  zero bits. A zero-bit entry has no nonce and no proof bytes
  ([`specs/transcript-grinding.md`](transcript-grinding.md)). The plan
  changes, so `GRINDING_QUERY_POLICY_REVISION` advances.
- With `d_t = 0` there is no site, no plan entry and no squeeze.

No soundness step uses the dither. It exists so that the residual below does
not depend on the inner image.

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

For `t <= q - Delta` no value of `u` wraps modulo `q`, so `rho` takes every
value of `[0, Delta)` once as `u` runs over `[0, Delta)`, and `r` is uniform.
For the `Delta - 1` values of `t` above `q - Delta` the residual stays in
range but is not uniform. The planner rule below uses the second moment of
the uniform case, `(Delta^2 + 2) / 12`. An honest inner image is `A s_b` for
a public uniform `A`, so a coefficient is in the top `Delta` values with
probability about `Delta / q`.

The predecessor sends `g_b` for every block that the mode sends, in block,
row, coefficient order. Coefficient number `x` takes bits `[x w, (x + 1) w)`
of the byte string read as a little-endian integer, and the bits after the
last coefficient are zero up to the end of the last byte. The verifier
rejects a nonzero padding bit. Every `w`-bit value is a valid `g`. The length
is fixed by the schedule, so the transcript absorbs the bytes without a
length word, as it absorbs the inner images today.

##### Modes

`inner_image_last_block` selects how the verifier gets the last block:

- **`Recomputed`.** The predecessor sends `g_b` for `b < last`, then the
  32-byte digest of `g_last`, computed by `field_digest` on the values of
  `g_last` as field elements. Each value is below `M < q`, so it is a
  canonical field element. The terminal response carries a carry payload.
  The `t` section is `ceil((B - 1) n d w / 8)` bytes.
- **`Sent`.** The predecessor sends `g_b` for every block. There is no
  digest and no carry payload. The `t` section is `ceil(B n d w / 8)` bytes.
  This mode needs no invertible challenge. It is shorter than today's
  protocol only when `d_t > W / B`.

The planner picks, among the admissible choices, the one with the fewest
bytes; `d_t = 0` is always admissible. Every Euclidean-route terminal of the
catalog gets `Recomputed`.

##### The carry

This subsection is for the `Recomputed` mode. Write `h = g_last - M/2`, in
`[-M/2, M/2)`, and `p_last = Delta M/2 + Delta/2 - u_last`, so that the sent
value of the last block is `v_last = Delta h + p_last`. Both parties can
compute

```text
Y = center_q( A z - sum_{b < last} c_b v_b - c_last p_last )
```

from the response, the sent blocks, the dither and the challenges. Write
`f = sum_b c_b r_b` for the *folded residual*, a vector of `n` ring elements
with integer coefficients. For an honest response
`A z = sum_b c_b (v_b + r_b)` modulo `q`, so there is an integer vector `Q`,
the *wrap*, with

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
an accepted `f` (defined under [Gates](#gates)). Then:

```text
|Q| <= Q_cap = floor(omega / 2) + 1
carry only:      |k| <= ceil(theta * Q_cap / Delta) + ceil(f_max / Delta) + 1
carry and wrap:  |k| <= ceil(f_max / Delta) + 1
```

The bound on `Q` follows from `|Delta (c_last h)| <= omega Delta M / 2`,
`|f| <= B omega Delta / 2` and `|Y| <= q / 2`, under the first precondition
below. The right-hand sides are the scheduled caps `inner_carry_cap` of the
two variants. They are functions of the schedule and are not stored.

The carry-only variant is admissible whenever its cap satisfies the
preconditions. The carry-and-wrap variant is admissible when
`theta >= 2^16 Delta`. The planner takes the admissible variant with the
smaller estimated payload. On fp32 and fp64, `theta` is 99 and 59, and
carry-only is the choice at every `d_t`. On fp128, `theta` is about
`2^30.7`: carry-and-wrap is the choice for `d_t <= 14`, carry-only for
`d_t >= 21`, and `15 <= d_t <= 20` is not admissible. No terminal of the
catalog reaches `d_t = 15` on fp128 under any constant of Part 2 (exact).

##### Preconditions

The schedule audit MUST check these for a terminal with `d_t >= 1`, and
reject the schedule otherwise. The verifier runs no arithmetic of Part 5 on
a schedule that fails them.

1. `1 <= d_t` and `w = W - d_t >= 16`.
2. `omega (theta + B Delta) < q`. This gives the bound on `Q`.
3. `inner_carry_cap <= 2^15 - 2` and `inner_carry_cap < M / 2`. The first
   keeps the carry on the 16-bit decoding path of the `z` payload. The
   second makes the centered carry the only representative of its class
   within the cap.
4. For carry-and-wrap: `theta >= 2^16 Delta` and
   `2 Q_cap theta + Delta (2 inner_carry_cap + 1) < q`.
5. For `Recomputed`: the challenge family has an odd number of coefficients
   equal to `+1` or `-1`, and every other nonzero coefficient is even.
6. On the Euclidean route `J < 2^126`. On the infinity route
   `8 omega R_inf` is at most the collision bound of the terminal's A
   matrix.

The implementation computes `Y`, `Y - theta Q` and the products modulo `M`
with checked arithmetic on integers of at least `W + 8` bits.

##### Carry payload

The carry payload is one vector of signed integers: the `n d` coefficients
of `k` in row, coefficient order, followed in the carry-and-wrap variant by
the `n d` coefficients of `Q` in the same order. The existing codec encodes
it: zigzag map, then `golomb_rice_encode_vec` with the one parameter
`inner_carry_rice_low_bits`, with zero padding to the end of the last byte.
The verifier decodes it with `golomb_rice_decode_vec`, which rejects a
nonzero padding bit, a trailing byte and a unary run above the scheduled
quotient cap, and rejects a coefficient of `k` above `inner_carry_cap` or of
`Q` above `Q_cap`.

The payload is sent with `send_bounded_bytes` under a new site,
`FoldSite::TerminalCarryPayload { level }`, directly after the `z` payload.
It has a four-byte length on the wire and one length word in the transcript,
as the `z` payload has. No challenge depends on it.

The scheduled values are functions of the schedule:

```text
rice(x)                   = smallest k with x * 10^8 <= 12863^2 * 4^k
V                         = ceil((B + 1) kappa / 12) + 1
inner_carry_rice_low_bits = rice(V)                                             carry and wrap
                          = rice(V + ceil(theta^2 kappa / (12 Delta^2)))        carry only
inner_carry_payload_bytes = ceil( count * (max_quotient + 1 + inner_carry_rice_low_bits) / 8 )
```

`rice(x)` is the Rice parameter that minimizes the expected length for a
centered Gaussian of variance `x`
([`rice_parameter_check.py`](evidence/tier1-proof-size-optimizations/rice_parameter_check.py)).
`V` bounds the variance of a carry coefficient, and the second term is the
variance that an unsent wrap adds. `count` is `n d` or `2 n d`, and
`max_quotient` is the zigzag image of the larger cap, shifted right by the
Rice parameter. The budget is the longest payload that the caps allow, so a
carry within the caps always fits.

The planner *estimates* the payload at `ceil(n d c / 8) + 4` bytes, with
`c = inner_carry_rice_low_bits + 2` for carry-only and
`c = 2 inner_carry_rice_low_bits + 3` for carry-and-wrap. On the terminal
shapes of the catalog that is 4 to 5 bits per coefficient for carry-only
and 9 for carry-and-wrap, and the realized payload of the model is within
10% of it: 284 to 288 bytes on fp128, 298 to 304 on fp64, and 436 to 513 on
fp32 (model).

##### Verifier

For a terminal with `d_t >= 1` in the `Recomputed` mode the verifier:

1. unpacks `g_b` for `b < last`, rejects a nonzero padding bit, and forms
   the sent values `v_b` with the dither;
2. decodes `z` as today, and checks the digit range on the infinity route;
3. computes `Y`;
4. decodes the carry payload and applies the caps;
5. computes `rhs = round((Y - theta Q) / Delta) + k` modulo `M`, with `Q = 0`
   in the carry-only variant;
6. rejects if `c_last` has an even number of odd coefficients; otherwise
   computes `h = c_last^{-1} rhs` in `(Z / M)[X]/(X^d + 1)`, takes the
   representative of each coefficient in `[-M/2, M/2)`, and sets
   `g_last = h + M/2`;
7. rejects unless the digest of `g_last` equals the bound digest;
8. computes `f = center_q( A z - sum_b c_b v_b )` over all blocks and applies
   the gate.

In the `Sent` mode the verifier runs steps 1, 2 and 8, with every block
unpacked in step 1. The recovery of the last `e` block and the consistency
check do not change in either mode.

A ring element is a unit of `(Z / 2^w)[X]/(X^d + 1)` exactly when it is a
unit modulo 2. Modulo 2 the ring is `F_2[X]/(X + 1)^d`, whose units are the
elements with an odd number of nonzero coefficients, and the inverse of a
unit `c` there is `c^(d-1)`. Newton steps `x <- x (2 - c x)` lift that
inverse to modulus `2^w`, doubling the precision at each step.

##### Gates

**Euclidean route.** The verifier rejects if any coefficient of `f` exceeds
`isqrt_ceil(J)` in magnitude. It then rejects unless

```text
||z||_2^2 + ||f||_2^2 <= J
```

with checked addition. `J` replaces `S` as the bound of this terminal: with
`d_t = 0`, `f` is zero and `J = S`. Here `f_max = isqrt_ceil(J)`.

```text
mean = ceil( B * kappa * n * d * (Delta^2 + 2) / 12 )
R    = mean + ceil( 4 * mean * isqrt_ceil(2 * n * d) / (n * d) )
J    = S + R
```

`mean` is the expected value of `||f||^2` when the residuals are uniform, and
the second line adds four standard deviations of a chi-square variable with
`n d` degrees of freedom.

**Infinity route.** The verifier rejects unless every coefficient of `f` is
at most `R_inf` in magnitude:

```text
R_inf = isqrt_ceil( 3 * B * kappa * Delta^2 )
```

A coefficient of `f` is a sum of `B` challenge products of independent
residuals and has variance `B kappa (Delta^2 + 2) / 12`, so `R_inf` is six
standard deviations (model). Here `f_max = R_inf`.

**Retry.** The dither and the block residuals `r_b` are fixed before the
fold-response nonce search. Each attempt of the search draws fresh
challenges, so `z` and `f` are fresh at each attempt. The prover's admission
predicate for an attempt gains the gate, evaluated before the nonce is
committed (`crates/akita-prover/src/protocol/fold_grind.rs`). An attempt that
fails the gate is skipped like one that fails today's bound, and exhaustion
of `FOLD_RESPONSE_ATTEMPTS` is the same error as today. A response that
passes the gate has a carry within the caps and a payload within the budget,
so the predicate needs no further condition.

##### Binding argument

This subsection separates what is algebra from what the security review
must establish. This spec does not claim the second part.

**Algebra.** Set `A' = [A | -I_n]`, a matrix of width `m + n`, and
`z' = (z, f)`. Steps 2 and 8 of the verifier are the statement

```text
A' z' = sum_b c_b v_b   (mod q)
```

together with a bound on `z'`: `||z'||_2^2 <= J` on the Euclidean route, and
on the infinity route the digit range on `z` and `|f| <= R_inf`. An honest
sent value satisfies `v_b = A' (s_b, r_b)` modulo `q`. The statement has the
form of today's A check with `A'` in place of `A`, the sent values in place
of the inner images, and the bound on `z'` in place of the bound on `z`.

**Pricing.** The planner prices the terminal's A matrix at width `m + n`:

- on the Euclidean route, on the Euclidean table at `C Gamma^2 J`;
- on the infinity route, on the infinity-norm table at the collision bound
  of today, which precondition 6 keeps at least `8 omega R_inf`.

The physical matrix, its input width `m`, and the geometry of the response
do not change. Only the pricing width and the pricing bound do.

**Review list.** The maintainer review MUST establish each of these:

1. Module-SIS for `[A | -I_n]` with `A` uniform is as hard as Module-SIS for
   a uniform matrix with `n` rows and `m + n` columns, at the parameters of
   the tables. This is the reduction to Hermite normal form.
2. The fold extraction of
   [`specs/transcript-grinding.md`](transcript-grinding.md) (section "Fold
   extraction from accepting children") applies with `A'`, `v_b` and `z'`:
   two accepting children that differ in one challenge give either a weak
   opening `(s_b, r_b)` of `v_b` under `A'` or a collision of `A'`, and the
   collision bound of
   [`specs/selective-l2-fold-security-sizing.md`](selective-l2-fold-security-sizing.md)
   holds for `z'` with `J` in place of `S`, or with
   `max(Z_inf, R_inf)` in place of `Z_inf`.
3. The terminal still authenticates its source for the backward induction of
   that section. The predecessor needs the witness blocks `s_b` to be fixed
   before its ring-switch and sumcheck challenges. Today `t_b` fixes them
   under `A`; with Part 5, `v_b` fixes the pairs `(s_b, r_b)` under `A'`.
   The consistency check uses `z` and the `e` blocks only and is unchanged.
4. No other step uses the equation `t_b = A s_b` exactly, and no other step
   reads `S` for this terminal.
5. The digest of `g_last` binds the last block as the digest of `t_last`
   does today, with the collision-resistance term that the terminal spec
   already counts.
6. The dither needs no grinding: no soundness step uses it.

##### Planner rule

For each terminal candidate the planner considers `d_t = 0` and every
admissible triple of rank `n' >= n_min`, `d_t >= 1` and mode, where `n_min`
is the smallest rank that is secure at `d_t = 0`. A triple is admissible when
the preconditions hold and the table gives rank at most `n'` at width
`m + n'` and the pricing bound above. The planner takes the candidate with
the fewest terminal bytes:

```text
t bytes     = ceil( blocks_sent * n' * d * w / 8 )
carry bytes = estimate above, in the Recomputed mode
```

A higher rank with more dropped bits wins on no terminal of the catalog
(exact). The rule covers it so that the planner's choice is the minimum by
construction.

##### Schedule, audit and versions

- `TerminalFoldParams` gains `inner_image_drop_bits` and
  `inner_image_last_block`. `TailSegmentLayout::append_descriptor_bytes`
  appends them as two bytes for every terminal, zero when Part 5 is off.
  `AKITA_INSTANCE_DESCRIPTOR_VERSION` (6 on `main`) advances.
- `J`, `R_inf`, the carry variant, the caps, the Rice parameter and the byte
  budget are derived by one function from the schedule. They are not stored.
- `InnerCommitMatrixParams` gains a pricing width next to its physical input
  width. The canonical candidate builder
  (`selective_l2_inner_matrix`, `crates/akita-schedules/src/candidate.rs`)
  and the schedule audit (`crates/akita-schedules/src/audit.rs`) price the
  terminal matrix at the pricing width and bound, and keep the physical
  width for the norm-proof geometry.
- `terminal_response_planner_bytes`
  (`crates/akita-params/src/layout/proof_size.rs`) and the proof-size layout
  count the truncated `t` section and the carry payload with its four-byte
  length.
- `PROTOCOL_VERSION` (8 on `main`) advances, and the versioned transcript
  tags with it.

##### Affected code

| Area | Files |
|---|---|
| Terminal layout and parameters | `crates/akita-params/src/layout/tail_segments.rs`, `crates/akita-params/src/layout/proof_size.rs`, `crates/akita-types/src/proof/tail_segments.rs` |
| Pricing | `crates/akita-params/src/sis/norm_bound.rs`, `crates/akita-params/src/sis/l2_table.rs`, `crates/akita-params/src/sis/ajtai_key.rs` |
| Planner and audit | `crates/akita-planner/src/schedule_params/suffix_dp/terminal.rs`, `crates/akita-schedules/src/candidate.rs`, `crates/akita-schedules/src/audit.rs` |
| Prover | `crates/akita-prover/src/protocol/prove/fold/mod.rs`, `crates/akita-prover/src/protocol/prove/suffix.rs`, `crates/akita-prover/src/protocol/fold_grind.rs` |
| Verifier | `crates/akita-verifier/src/fold/mod.rs`, `crates/akita-verifier/src/fold/terminal.rs`, `crates/akita-verifier/src/terminal/direct.rs` |
| Sites, plan and versions | `crates/akita-types/src/fold_sites.rs`, `crates/akita-transcript/src/proof_stream.rs`, `crates/akita-params/src/descriptor_bytes.rs` |

#### Part 6: per-proof Rice parameter

##### Today

`TerminalResponseShape::derive`
(`crates/akita-params/src/layout/tail_segments.rs`) sets
`z_rice_low_bits = wire_rice_low_bits(encoding_scale)`, which is
`floor(log2(encoding_scale)) - 2`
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

Let `k_s = z_rice_low_bits` be the scheduled parameter. The *window* is

```text
k_hi = k_s + 2
k_lo = max(0, k_hi - 6)
```

seven values at most, and `k_s` is one of them. For a decoded vector `z`,

```text
bits(z, k) = sum_i ( (zigzag(z_i) >> k) + 1 + k )
canonical(z) = the smallest k in [k_lo, k_hi] that minimizes bits(z, k)
```

The prover sends `k = canonical(z)`. The verifier:

1. reads `k` and rejects unless `k_lo <= k <= k_hi`;
2. decodes `z` with `k`, with the quotient cap that
   `golomb_rice_max_quotient_for_cap` gives for `k`, and with today's
   checks on padding and trailing bytes;
3. computes `bits(z, k')` for every `k'` of the window in one pass over `z`,
   and rejects unless `k = canonical(z)`.

Step 3 makes the encoding unique: each `z` has one accepted byte string.
The window bounds the unary run of a coordinate, and the byte budget bounds
the total work as today.

##### Budget and planner

`z_payload_bytes` grows by one, for the header. The canonical parameter is
never longer than `k_s` for the same `z`, so a response that fits today's
budget fits the new one, and the prover's retry rate does not rise.

The planner's estimate of the `z` payload
(`golomb_rice_l2_planner_payload_bytes`, called from
`terminal_response_planner_bytes`) is evaluated at each parameter of the
window, and the planner uses the smallest value plus the header byte. This
changes the planner's comparison between terminal shapes, so a regenerated
catalog may change schedules, not only byte counts.

`TerminalResponseShape::derive` has callers outside the planner. Each of them
keeps passing an encoding scale; the window is derived from the stored
`z_rice_low_bits`, so no caller gains an argument. The descriptor bytes do
not change, and `PROTOCOL_VERSION` advances.

##### Effect

On eight proofs of `main` (`dense` and `onehot` modes of the three fields,
20 to 32 variables, the profile example's fixed seed), the `z` payload has
16,384 coordinates and a scheduled parameter of 8 (measured):

| Profile | Proofs | Payload at the scheduled parameter | Canonical parameter | Change with the header |
|---|---|---|---|---|
| fp32 | 3 | 20,673 to 20,691 B | 8 | +1 B |
| fp64 | 3 | 22,088 to 22,190 B | 9 | -218 to -265 B |
| fp128 | 2 | 21,256 to 21,282 B | 8 | +1 B |

The canonical parameter is the minimizer of the response model on all eight
proofs. The rule `rice(x)` of Part 5, applied to the measured mean square of
the coordinates, gives the same parameter on all eight.

The budget `z_payload_bytes` is 24,576 B on all eight proofs, 2,386 to 3,903
bytes above the payload. The catalog's `proof_bytes` counts the budget, so
Part 6 shortens real proofs, and the catalog figure of every row grows by
the header byte.

### Alternatives Considered

1. **The Rice parameter from the response model, with no header.** The
   planner can store the model's minimizer in place of the cap-based rule.
   That costs no byte and no verifier work, and it fixes the fp64 terminals,
   where the scheduled parameter is one below the model's minimizer on all
   18. It cannot follow a proof whose response is spread differently from
   the model. On the eight measured proofs the canonical parameter equals
   the model's minimizer, so this alternative would save the same bytes
   there, and one byte more on every proof (measured). Those proofs use one
   seed per mode. The acceptance criteria measure at least 20 proofs per
   mode with distinct seeds. If the canonical parameter equals the model's
   minimizer on every one of them, the implementation PR reports it, and
   maintainers choose in that PR between the header and this alternative.
2. **A different entropy code for `z`.** After Part 6 the Rice
   code is 168 to 342 bytes above the entropy of the response model, at most
   0.5% of a row (model). An arithmetic coder
   against the response model would recover most of that, with a table
   lookup per coordinate on the verifier path. It can be added after Part 6
   without interaction.
3. **A quarter-octave ladder, or a sixteenth-octave one.** A quarter-octave
   ladder has half the keys. On the catalog it leaves 6 fp32 folds one rank
   above the exact bound under `1543/100`, and under at least one constant
   of Part 2 it drops one bit less in Part 5 on the 7-block fp128 terminal,
   the 7-block fp32 terminal and the 6-block fp64 terminal, which is 190 to
   580 bytes on those rows (exact). Re-planned alone, it shortens 1 fp128
   row where the eighth-octave ladder shortens 22 (re-plan). A
   sixteenth-octave ladder doubles the table again. Re-planned alone, it
   shortens 23 fp128 rows in place of 22, and one of them by 2,874 B in
   place of 1,910 B. With `256/9` it shortens the fp64 rows by 73 B more on
   average and changes no fp32 or fp128 row (re-plan). The ladder density is
   one constant of the key function, so maintainers can choose sixteen keys
   when they regenerate the table; this spec proposes eight because every
   exact figure here was computed on that ladder.
4. **Truncation without the dither, rounding to the nearest multiple.** The
   residual of an honest inner image `A s_b` is then uniform for a witness
   that does not depend on `A`, and an all-zero block has residual zero. It
   saves the dither squeeze and its plan entry. It gives up the guarantee for
   every input: a witness chosen as a function of `A` could have residuals
   at the edge of the range, three times the mean. Finding such a witness
   means prescribing the low bits of `A s_b`. The dither costs no proof
   bytes, so Part 5 keeps it.
5. **Sending the top bits of the last block instead of the carry.** This is
   the `Sent` mode. It costs `n d w` bits, 3,840 B on the fp128 shape,
   against about 290 B for the carry, so the planner selects it only where
   the challenge family has no invertible member.
6. **A deterministic residual cap on the infinity route.** The residual is at
   most `B omega Delta / 2` with certainty. That bound is about `omega / 2`
   times six standard deviations, and it leaves room for a dropped bit on 2
   of the 11 infinity-route terminal shapes (exact).
7. **Averaging challenge L1 norms on the infinity route.** Extending the
   lines of Part 2 on dense challenge shells tightens the infinity-norm
   extraction constant from 8 to about 5.9 to 7.1. Part 3 gets more from the
   operator norm on the same folds, and the two do not combine.

## Documentation

- [`book/src/how/verifying/terminal.md`](../book/src/how/verifying/terminal.md):
  the truncated A check, the carry, the gates and the Rice header (Parts 5
  and 6).
- [`book/src/how/security.md`](../book/src/how/security.md): the ladder
  (Part 1), the policy constant (Part 2), the `L2FromLinf` route (Part 3),
  the stride diameter (Part 4), and the pricing of the widened terminal
  matrix (Part 5).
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
`main`, and each PR that changes artifacts runs
`scripts/generate-schedule-artifacts.sh` and reports the change in
`proof_bytes` for every catalog row against its base.

1. **Part 1.** Regenerate both tables on the finer ladder, register the
   coverage, and regenerate the artifacts. It needs no security review and
   every later part reads its tables.
2. **Part 6.** The header, the canonical check and the planner estimate.
3. **Part 4.** The stride in the opening parameters, its consumers, and the
   regenerated artifacts.
4. **Part 5**, after the security review of the binding argument, in two
   PRs: the schedule fields, pricing and planner rule with `d_t = 0`
   everywhere, then the prover, the verifier and the regenerated artifacts.
5. **Part 2**, after the security review of the extraction argument: the
   policy value, then the regenerated artifacts with `256/9`. The value
   `1543/100` follows as its own PR.
6. **Part 3**, after Part 2: the route, the family choice, and the measured
   cost of the filtered draw.

The census of this spec is tied to `72d0519a4` and stays as it is. A PR that
regenerates artifacts writes its comparison to a new file next to it.

## References

- [`specs/recompute-last-terminal-block.md`](recompute-last-terminal-block.md):
  the terminal protocol that Part 5 amends.
- [`specs/selective-l2-fold-security-sizing.md`](selective-l2-fold-security-sizing.md):
  the Euclidean route and its collision bound.
- [`specs/fold-linf-rejection.md`](fold-linf-rejection.md): the honest caps
  of the fold response.
- [`specs/transcript-grinding.md`](transcript-grinding.md): the grinding
  plan, zero-bit entries, and fold extraction.
- [`specs/evidence/tier1-proof-size-optimizations/README.md`](evidence/tier1-proof-size-optimizations/README.md):
  the scripts, the prototype patch, their commands, and their output.
