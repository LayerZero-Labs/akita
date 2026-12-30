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
Module-SIS. Each of the four parts below can land without the others. All
four change the current protocol, so they target `main`
([`docs/branches.md`](../docs/branches.md)).

Part 1 amends
[`specs/recompute-last-terminal-block.md`](recompute-last-terminal-block.md),
called *the terminal spec* below. It changes only what it names.

Every number in this spec carries one of three labels:

- **census**: computed from the schedule artifacts and SIS tables checked in
  on `main` at `72d0519a4`, by
  [`sizing_census.py`](evidence/tier1-proof-size-optimizations/sizing_census.py);
- **model**: computed from a model that the text states, by a script in
  [`specs/evidence/tier1-proof-size-optimizations/`](evidence/tier1-proof-size-optimizations/README.md);
- **to be measured**: not known until the part is implemented or the planner
  is run.

No number here comes from a prover or verifier run.

## Summary

The terminal response is more than half of every proof. On the 126 catalog
rows of `main`, the `z`, `t` and `e` payloads of the terminal are 55% to 98%
of the catalog's `proof_bytes` (median 64% on fp32 and fp128, 57% on fp64),
and the inner images `t` alone are 21% to 84% (median 22% to 26%) (census).
The catalog's `proof_bytes` is the planner's estimate, which counts `z` at
its byte budget or at a Cauchy-Schwarz bound, so a serialized proof is
somewhat shorter than that figure.

This spec proposes four changes. Two shrink the terminal response. Two lower
the norm bound that Module-SIS sizing reads, which can lower the rank of an A
matrix.

| Part | Change | Proof bytes | Gate |
|---|---|---|---|
| 1 | Send only the high bits of each terminal inner image; the verifier accepts the A check up to a bounded residual | fp128: 992 to 1,248 B less (1.1% to 1.5% of `proof_bytes`). fp64: 1,472 to 1,920 B (1.9% to 2.9%). fp32: 3,968 to 4,144 B (5.4% to 6.5%). (model, all 114 Euclidean-route terminals) | Maintainer security review of the binding argument |
| 2 | Choose the terminal Rice parameter as the minimizer of the planner's response model | fp64: 289 to 387 B less on all 18 terminals. fp32 and fp128: no change, because the scheduled parameter is already the minimizer. (model) | A measurement on serialized proofs |
| 3 | Give the top digit of the fold response a weight `g <= b^(digits-1)`, so that the verifier-enforced range fits the honest cap | To be measured. Upper bound: of the 424 infinity-norm matrices that have a table row for one digit fewer, 219 have a lower rank there (census) | A planner census of the honest caps, with the go/no-go rule under [Part 3](#part-3-stride-gadget-for-the-fold-response) |
| 4 | Price Euclidean-route collisions with the constant `256/9` instead of `64` | Lower rank on 5 nonterminal fp32 matrices and 11 fp32 terminals; no rank change on fp64 or fp128, with any table. One more dropped bit in Part 1: 160 to 192 B on fp128, 256 to 320 B on fp64, 0 to 672 B on fp32. (census and model) | Maintainer security review of the extraction argument; the default stays `64` until then |

Parts 1 and 2 together are worth about 1.0 to 1.2 KB on fp128, 1.8 to 2.3 KB
on fp64, and 4.0 to 4.1 KB on fp32 (model). Part 1 is the largest item and
the only one that changes the proof format. The gain of Part 3 is unknown
until its census runs.

## Intent

### Goal

Lower the serialized proof size of every catalog row without raising any
rank, changing any security target, or adding a hardness assumption.

The parts introduce the following. Names that do not exist on `main` are
proposals.

**Part 1, truncated terminal inner images.** For a Euclidean-route terminal,
the predecessor fold sends the top `W - d_t` bits of every coefficient of
every sent inner image, where `W` is the bit length of the modulus, and binds
a digest of the top bits of the last block. The terminal response gains a
short *carry* payload. The terminal schedule gains:

- `inner_image_drop_bits`, the value `d_t`; zero selects today's protocol;
- `inner_image_residual_l2_sq_cap`, the bound `R` on the squared Euclidean
  norm of the residual of the A check;
- `inner_carry_cap`, `inner_carry_rice_low_bits` and
  `inner_carry_payload_bytes`, which bound and size the carry payload.

The A matrix of such a terminal is priced for Module-SIS at its width plus
its rank, against the response cap plus `R`.

**Part 2, Rice parameter from the response model.** For a Euclidean-route
terminal, `TerminalResponseShape::derive`
(`crates/akita-params/src/layout/tail_segments.rs`) takes the modeled
variance of a response coordinate and stores, as `z_rice_low_bits`, the
smallest `k` with `sigma <= 1.2863 * 2^k`. The proof format and the verifier
do not change.

**Part 3, stride gadget.** The opening parameters of a fold whose A matrix
is on the infinity-norm route gain a public integer `top_stride`, the weight
`g` of the highest fold-response digit. `g = b^(digits-1)` is today's gadget.
The collision bound of that matrix uses the diameter
`(b^(digits-1) - 1) + (b - 1) g` in place of `b^digits - 1`.

**Part 4, extraction constant.** The planner policy gains a value that
selects the constant of `role_a_collision_l2_sq_for_response_bound`
(`crates/akita-params/src/sis/norm_bound.rs`): `64`, as today, or `256/9`.

### Invariants

1. **Off means today's protocol.** A terminal with
   `inner_image_drop_bits = 0`, a fold with `top_stride = b^(digits-1)`, and
   a policy with the constant `64` MUST produce and accept the same proof
   bytes and the same transcript as `main` does for the same schedule,
   apart from version constants. The existing prover and verifier round-trip
   tests protect this once the new fields default to those values.
2. **One bound for the verifier and for sizing.** The value `R` that the
   verifier enforces MUST be the value that the Module-SIS lookup reads, and
   the stride `g` that the verifier's gadget uses MUST be the value that the
   collision bound reads. Both live in the schedule row and nowhere else.
   This is the rule of `AGENTS.md` against separate certification and pricing
   bounds.
3. **No rank goes up.** The planner selects `d_t > 0` only if the rank of the
   terminal's A matrix is unchanged, and selects a stride or the constant
   `256/9` only where the resulting rank is at most today's.
4. **Verifier no-panic.** Every new decoding path rejects malformed input
   with `AkitaError` or `SerializationError`. The verifier allocates the
   carry payload only after it has checked its length against
   `inner_carry_payload_bytes`, and bounds every unary run by the scheduled
   cap. See [`docs/verifier-contract.md`](../docs/verifier-contract.md).
5. **One encoding per accepted proof.** A truncated coefficient is a fixed
   `W - d_t` bits, padding bits are zero, and an accepted proof has exactly
   one carry payload (see
   [Carry encoding](#carry-encoding-and-uniqueness)).
6. **Completeness.** An honest prover's terminal attempt fails the residual
   check or the carry byte budget with probability at most `10^-2`. In the
   model the residual check fails on 1 of 1,500 samples for the fp128 shape
   and on 0 of 1,100 for the others; the rate for the byte budget is to be
   measured. `FOLD_RESPONSE_ATTEMPTS` does not change. An honest response
   that passes the residual check always passes the magnitude bounds on the
   carry.
7. **Transcript.** The dither of Part 1 is derived before any inner image is
   absorbed. The truncated inner images and the digest are absorbed at the
   positions the full inner images and their digest have today, before the
   predecessor's ring-switch and sumcheck challenges.
8. **Invertible challenge.** The verifier rejects a terminal whose last fold
   challenge has an even number of odd coefficients, in the same way that it
   rejects a challenge with no inverse modulo `q` today. Every challenge
   family in the catalog has an odd number of coefficients equal to `+1` or
   `-1` (19, 23 or 31) and an even coefficient everywhere else, so an honest
   challenge always passes.

### Non-Goals

- **Infinity-norm terminals.** 12 of the 126 terminals are on the
  infinity-norm route. They keep full-width inner images and today's Rice
  rule. Truncating them needs an infinity-norm version of the residual
  pricing, which this spec does not give.
- **Inner images of nonterminal folds.** They are not sent; the outer
  commitment binds them.
- **The `e` blocks.** The consistency check on them is an exact equation, so
  they stay at full width.
- **A different entropy code for `z`.** The Rice code is 168 to 604 B above
  the entropy of the model at the scheduled parameter (model). See
  [Alternatives](#alternatives-considered).
- **Changes to the SIS estimator, the security targets, or existing table
  rows.** Part 3 adds table rows; it changes none.

## Evaluation

### Acceptance Criteria

Part 1:

- [ ] Maintainers have reviewed the
  [binding argument](#binding-argument) and recorded the result in this
  spec. Implementation does not merge before that.
- [ ] A prover and verifier round trip passes on at least one fp32, one fp64
  and one fp128 schedule with `d_t > 0`, for the variant without the wrap
  polynomial (fp32, fp64) and the variant with it (fp128).
- [ ] Negative tests: the verifier rejects a carry coefficient above
  `inner_carry_cap`, a wrap coefficient above its bound, a nonzero padding
  bit, a carry payload longer than `inner_carry_payload_bytes`, a response
  whose residual exceeds `R` by one, a last block whose digest differs, and a
  last fold challenge with an even number of odd coefficients. None panics.
- [ ] A test with an all-zero witness block passes the residual check. This
  fails without the dither.
- [ ] A regenerated catalog shows no rank change on any A matrix, and the
  per-row change in `proof_bytes` is within 128 B of the `drop_saving` column
  of the census for every Euclidean-route terminal, or the PR explains each
  difference.
- [ ] The measured rate at which an honest terminal attempt fails the
  residual check or the carry byte budget is at most `10^-2` on each
  profile.
- [ ] `PROTOCOL_VERSION` advances. `AKITA_INSTANCE_DESCRIPTOR_VERSION`
  advances if the descriptor bytes change.

Part 2:

- [ ] A regenerated catalog changes `z_rice_low_bits` from 8 to 9 on the 18
  fp64 terminals and on no fp32 or fp128 terminal, or the PR explains each
  difference from the model.
- [ ] Serialized proofs on the fp64 profile modes are shorter by 200 B or
  more on average, measured over at least 20 proofs per mode. If they are
  not, Part 2 is dropped.
- [ ] The rate at which an honest terminal attempt exceeds `z_payload_bytes`
  does not rise on any profile.

Part 3:

- [ ] The planner census described under
  [Part 3](#part-3-stride-gadget-for-the-fold-response) is checked in with
  its output, and the go/no-go rule there is applied.
- [ ] If Part 3 proceeds: a round trip passes on a schedule with a stride
  below `b^(digits-1)`; the verifier rejects a digit outside the unchanged
  digit range; a regenerated catalog raises no rank and no row's
  `proof_bytes`.

Part 4:

- [ ] Maintainers have reviewed a written proof of the
  [extraction argument](#part-4-extraction-constant), including the three
  open items listed there, and recorded the result in this spec.
- [ ] The default policy keeps the constant `64`. A catalog generated with
  `256/9` raises no rank and no row's `proof_bytes`.

All parts:

- [ ] The CI preflight of `AGENTS.md` and the three Clippy configurations
  pass.
- [ ] `scripts/generate-schedule-artifacts.sh` regenerates the artifacts, and
  the PR reports the change in `proof_bytes` for every catalog row.

### Testing Strategy

Existing tests that must keep passing: the workspace test pass of
[`.github/workflows/full-tests.yml`](../.github/workflows/full-tests.yml), in
particular the terminal round-trip and tamper tests, the Golomb-Rice tests in
`crates/akita-params/src/golomb_rice.rs`, the schedule audit of
`akita-schedules`, and the SIS table tests of `akita-params`.

New tests:

- Part 1: a unit test of the inverse modulo `2^w` against a product check, on
  every challenge family of the catalog; a property test that the verifier's
  recovery of the last block equals the prover's truncation on random inner
  images, with and without the wrap polynomial, mirroring
  [`truncation_model.py`](evidence/tier1-proof-size-optimizations/truncation_model.py);
  the round-trip, zero-block and negative tests of the acceptance criteria;
  a schedule audit check that `d_t` is outside the excluded range and that
  `inner_carry_cap` satisfies the bounds of
  [Carry encoding](#carry-encoding-and-uniqueness).
- Part 2: a unit test of the parameter rule against a direct search, as in
  [`rice_parameter_check.py`](evidence/tier1-proof-size-optimizations/rice_parameter_check.py).
- Part 3: an exhaustive small-parameter test of coverage, diameter and
  decomposition, as in
  [`stride_gadget_check.py`](evidence/tier1-proof-size-optimizations/stride_gadget_check.py);
  a test that the prover's fast decomposition and the verifier's gadget
  evaluation agree with the reference for a stride below `b^(digits-1)`.
- Part 4: a test that the collision bound under each policy value equals its
  formula, and that the schedule audit recomputes it from the policy.

Feature combinations: the three Clippy configurations of `AGENTS.md`. No
part adds a Cargo feature.

### Performance

Proof size, Part 1 (model, per Euclidean-route terminal):

| Profile | Terminals | Shape: `d`, rank, blocks | `d_t` | Bytes saved | Share of `proof_bytes` |
|---|---:|---|---:|---:|---:|
| fp128 | 80 | 64, 4, 6 | 8 | 992 | 1.1% to 1.5% |
| fp128 | 1 | 64, 4, 7 | 8 | 1,248 | 1.5% |
| fp64 | 15 | 64, 8, 5 | 7 | 1,472 | 1.9% to 2.2% |
| fp64 | 3 | 64, 8, 6 | 7 | 1,920 | 2.5% to 2.9% |
| fp32 | 11 | 128, 8, 5 | 9 | 3,968 | 5.4% to 6.5% |
| fp32 | 4 | 128, 7, 7 | 7 | 4,144 | 5.5% to 6.0% |

The saving is small on fp128 because the residual of the A check can be only
about as large as the response itself, and the response has about 9 bits per
coordinate against 128 bits per coefficient of an inner image.

Proof size, Part 2 (model): 289 B less on 15 fp64 terminals, 356 B on 2, and
387 B on 1.

Proof size, Parts 3 and 4: see the gates in the [Summary](#summary).

Time and memory, all to be measured with the profile modes of
[`book/src/usage/profiling.md`](../book/src/usage/profiling.md) and the
recursion verifier of
[`profile/akita-recursion/README.md`](../profile/akita-recursion/README.md):

- Part 1 adds to the verifier one inverse of a ring element modulo `2^w`,
  `rank` ring products modulo `2^w`, the unpacking of the truncated inner
  images, and one squared norm of `rank * d` integers. It adds to the prover
  the truncation and the carry. The verifier still inverts the last fold
  challenge modulo `q` to recover the last `e` block.
- Part 3 replaces a shift by a multiplication in the highest digit of the
  fold-response decomposition and recomposition.
- Parts 2 and 4 change no prover or verifier code path.

A regression above 2% of verifier time or of recursion-verifier cycles on any
profile mode blocks the PR until maintainers accept it.

### Risks

1. **The binding argument of Part 1 is a sketch.** It reduces the truncated
   check to today's check on a wider matrix and relies on the standard
   equivalence between Module-SIS for `[A | -I]` and for a uniform matrix of
   the same shape. No one has reviewed it. If the review finds that the
   wider matrix needs a larger collision bound than `64 Gamma^2 (S + R)`,
   `d_t` falls by about half a bit for each factor of two in that bound.
2. **The extraction argument of Part 4 is unreviewed and has three open
   items.** This spec checked its arithmetic only.
3. **The savings of Part 1 are a model.** The model keeps today's ranks and
   prices the carry at 5 or 9 bits per coefficient. A planner that re-plans
   with the new terminal cost may choose a different terminal shape.
4. **The gain of Part 3 may be zero.** The honest caps are not recoverable
   from the artifacts, so the census here gives only an upper bound.
5. **Recursion cost.** Part 1 adds arithmetic modulo `2^w` and bit unpacking
   to the verifier, and neither is an operation of the proof's field. The
   cost inside a recursion verifier is to be measured.
6. **Parts 1 and 4 share slack on fp32.** On the 11 fp32 terminals where
   Part 4 lowers the rank, the lower rank and the dropped bits draw on the
   same margin under the table key. The planner chooses; the census reports
   the two effects separately and not their combination.

### Verification status

Checked by the scripts in the evidence folder, on `main` at `72d0519a4`:

- every census figure in this spec, and that every artifact rank equals the
  smallest rank of its table row;
- the arithmetic of Part 1 on the terminal shapes of the catalog: the range
  of the residual, the recovery of the last block with and without the wrap
  polynomial, the invertibility rule, the bound on the carry, the uniqueness
  of the pair of carry and wrap, the effect of the dither on zero inner
  images, and the distribution of the residual norm;
- the parameter rule of Part 2;
- the coverage, diameter, decomposition and stride rule of Part 3, on 364
  small parameter sets;
- the constants of Part 4.

Not checked: the binding argument of Part 1, the extraction argument of
Part 4, any prover or verifier time, any serialized proof length, and the
honest caps that decide the gain of Part 3. No Cargo command was run for
this spec.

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
| `kappa`, `omega` | `count_pm1 + 4 count_pm2` and `count_pm1 + 2 count_pm2`: the largest squared Euclidean norm and the L1 norm of a challenge |
| `Gamma` | Operator-norm threshold of the challenge family: 18 for `D64_SELECTIVE_L2`, 13 for `D128_SELECTIVE_L2` |
| `z = sum_b c_b s_b` | The terminal response |
| `S` | `response_l2_sq_cap`, the verifier's bound on the squared Euclidean norm of `z` |
| `center_N(x)` | The representative of `x` modulo `N` in `(-N/2, N/2]` |
| `round(x / D)` | `floor((x + D/2) / D)` |

Products of ring elements are in `Z[X]/(X^d + 1)` unless a modulus is named.

#### The terminal today

The terminal spec and
[`book/src/how/verifying/terminal.md`](../book/src/how/verifying/terminal.md)
define the current protocol. The parts of it that this spec touches:

- The predecessor fold sends the canonical coefficients of `t_b` for every
  block but the last, then a 32-byte digest of the last block
  (`FoldSite::NextWitnessInnerStateDigest`), before its ring-switch and
  sumcheck challenges. A coefficient takes `W / 8` bytes.
- The terminal response contains the Golomb-Rice payload of `z`, and the `e`
  and `t` blocks except the last of each.
- The verifier checks `||z||_2^2 <= S` and the A check
  `A z = sum_b c_b t_b`. It computes the last block as
  `c_last^{-1} (A z - sum_{b < last} c_b t_b)` modulo `q` and compares its
  digest with the bound one.
- The planner prices the A matrix on the Euclidean route at width `m` and
  table key `next_power_of_two(64 Gamma^2 S)`.

#### Part 1: truncated terminal inner images

Part 1 applies to a terminal on the Euclidean route with
`inner_image_drop_bits = d_t >= 1`. Let `Delta = 2^d_t`, `w = W - d_t` and
`M = 2^w`, so that `q = Delta M - theta`.

##### Truncation

Before any inner image is absorbed, both parties derive a *dither*
`u[b][i][j]` in `[0, Delta)` for every block `b` including the last, every
row `i < n` and every coefficient `j < d`. The dither is `d_t` bits per
coefficient, read in block, row, coefficient order from challenge bytes that
the transcript squeezes at that point through its existing interface, in
whole transcript words. The implementation MUST NOT add a second
extendable-output function for it.

For each coefficient `t` of each inner image, as a canonical integer in
`[0, q)`, with its dither `u`, the prover computes

```text
g = floor(((t + u) mod q) / Delta)        0 <= g < M
```

The *sent value* of that coefficient is `v = Delta g + Delta/2 - u`, and the
*residual* is `r = center_q(t - v)`. Because `(t + u) mod q = Delta g + rho`
with `0 <= rho < Delta`, the residual is `rho - Delta/2`, which lies in
`[-Delta/2, Delta/2)`. Reducing `t + u` modulo `q` before the division keeps
`g` below `M` for every `t`.

The predecessor fold sends `g_b` for every block but the last, `w` bits per
coefficient, packed little-endian with zero padding to the end of the last
byte, at the position of today's `t` fields. It then binds the digest of
`g_last`, computed by `field_digest` on the values of `g_last` as field
elements, at `FoldSite::NextWitnessInnerStateDigest`. Each value is below
`M`, and `M < q`, so it is a canonical field element.

The dither costs no proof bytes. Its only role is completeness: it makes
every residual uniform on `[-Delta/2, Delta/2)` whatever the inner image is.
Without it an all-zero block has the residual `-Delta/2` in every
coefficient, and the expected squared norm of the residual of the A check is
three times the value with the dither (model: 2.2 times in the run of the
script). No step of the binding argument uses the distribution of the
dither.

##### The carry

Write `h = g_last - M/2`, in `[-M/2, M/2)`, and
`p_last = Delta M/2 + Delta/2 - u_last`, so that the sent value of the last
block is `v_last = Delta h + p_last`. Both parties can compute

```text
Y = center_q( A z - sum_{b < last} c_b v_b - c_last p_last )
```

from the response, the sent blocks, the dither and the challenges. For an
honest response `A z = sum_b c_b (v_b + r_b)` modulo `q`, so with
`e = sum_b c_b r_b` there is an integer vector `Q`, the *wrap*, with

```text
Delta (c_last h) + e = Y + q Q            over the integers.
```

Substituting `q = Delta M - theta` gives an exact division:

```text
c_last h - M Q = (Y - theta Q - e) / Delta.
```

The prover sends a *carry* `k`, and in one case also `Q`:

- **Without the wrap**, when `theta < Delta`:
  `k = center_M( c_last h - round(Y / Delta) )`.
- **With the wrap**, when `theta >= 2^16 Delta`: the prover sends `Q` and
  `k = center_M( c_last h - round((Y - theta Q) / Delta) )`.

The planner MUST NOT select a `d_t` with `Delta <= theta < 2^16 Delta`. On
fp128 that excludes `15 <= d_t <= 30`. On fp32 and fp64 every `d_t >= 7`
has `theta < Delta`.

Both are small. From the exact division, without the wrap
`|k| < |Q| + |e| / Delta + 1`, and with it `|k| < |e| / Delta + 1`. Every
coefficient of `Q` is at most `Q_cap = floor(omega / 2) + 1` in magnitude,
because `|Delta (c_last h)| <= omega 2^(W-1)` and `|Y| <= q/2`. In the model
the carry is at most 27 in magnitude and the wrap at most 12, and under a
Rice code they take 3.99 to 4.82 bits per coefficient without the wrap and
8.32 to 8.33 bits with it.

##### Verifier

For a terminal with `d_t >= 1` the verifier:

1. unpacks `g_b` for `b < last`, rejects a nonzero padding bit, and forms
   the sent values `v_b`;
2. checks `||z||_2^2 <= S` as today;
3. computes `Y`;
4. decodes the carry, and the wrap when the schedule has one, and rejects a
   carry coefficient above `inner_carry_cap` or a wrap coefficient above
   `Q_cap` in magnitude;
5. computes `rhs = round((Y - theta Q) / Delta) + k` modulo `M`, with `Q = 0`
   when there is no wrap;
6. rejects if `c_last` has an even number of odd coefficients; otherwise
   computes `h = c_last^{-1} rhs` in `(Z / M)[X]/(X^d + 1)`, takes the
   representative of each coefficient in `[-M/2, M/2)`, and sets
   `g_last = h + M/2`;
7. rejects unless the digest of `g_last` equals the bound digest;
8. computes `e = center_q( A z - sum_b c_b v_b )` over all blocks and
   rejects unless the sum of the squares of its coefficients is at most `R`.

The recovery of the last `e` block, and the consistency check, do not
change.

A ring element is a unit of `(Z / 2^w)[X]/(X^d + 1)` exactly when it is a
unit modulo 2. Modulo 2 the ring is `F_2[X]/(X + 1)^d`, whose units are the
elements with an odd number of nonzero coefficients, and the inverse of a
unit `c` there is `c^(d-1)`. Newton steps `x <- x (2 - c x)` lift that
inverse to modulus `2^w`, doubling the precision at each step.

##### Carry encoding and uniqueness

The carry is one signed integer per coefficient of the `n` ring elements,
zigzag mapped and Rice coded with `inner_carry_rice_low_bits`, in a payload
of at most `inner_carry_payload_bytes`. The wrap, when present, follows in
the same payload with its own scheduled Rice parameter. The payload is part
of the terminal response and is absorbed after the `z` payload under a new
`FoldSite`. No challenge depends on it. The planner sets
`inner_carry_payload_bytes` from the same kind of per-coefficient budget
that `z_payload_bytes` uses; the census prices 5 bits per coefficient
without the wrap and 9 with it.

The schedule audit MUST check:

- `inner_carry_cap >= ceil(sqrt(R) / Delta) + 1`, plus `Q_cap` without the
  wrap. Then every response that passes the residual check has a carry
  within the cap, by the bounds above.
- `inner_carry_cap <= 2^15 - 2`, and `inner_carry_cap < M / 2`.

An accepted proof has one carry payload. The digest fixes `g_last`, hence
`c_last h` modulo `M`. Without the wrap, `k` is the unique integer of
magnitude below `M / 2` in its class modulo `M`. With the wrap, two accepted
pairs with different `Q` would have carries that differ by at least
`theta / Delta - 1 >= 2^16 - 1`, which exceeds twice the cap
(model: checked on the fp128 shape).

##### Binding argument

This subsection is a sketch for the security review. It is not a proof.

Set `A' = [A | -I_n]`, a matrix of width `m + n`, and `z' = (z, e)`. Steps 2
and 8 of the verifier are the statement

```text
A' z' = sum_b c_b v_b   (mod q),      ||z'||_2^2 <= S + R.
```

This is today's A check with `A'` in place of `A`, the sent values `v_b` in
place of the inner images, and the bound `S + R` in place of `S`. The sent
value `v_b` is a commitment to the pair `(s_b, r_b)` under `A'`: two openings
of one `v_b` differ by a vector in the kernel of `A'`. The argument that
`main` uses for the Euclidean route therefore gives a collision for `A'` of
squared norm at most `64 Gamma^2 (S + R)`.

The planner prices the terminal's A matrix at width `m + n` and table key
`next_power_of_two(64 Gamma^2 (S + R))`, with the same table as today.

The review MUST confirm three points:

1. Module-SIS for `[A | -I_n]` with `A` uniform is as hard as Module-SIS for
   a uniform matrix with `n` rows and `m + n` columns, at the parameters of
   the table. This is the standard reduction to Hermite normal form.
2. The extraction argument of
   [`specs/selective-l2-fold-security-sizing.md`](selective-l2-fold-security-sizing.md)
   applies to the pair `(z, e)` as it applies to `z`: the residual is bound
   by the same transcript, and the verifier bounds its norm.
3. Nothing else in the protocol uses the equation `t_b = A s_b` exactly. The
   inner images of the terminal enter only the A check; the consistency
   check uses `z` and the `e` blocks.

##### Planner rule

The residual cap is, with integer arithmetic,

```text
mean = ceil( B * kappa * n * d * (Delta^2 + 2) / 12 )
R    = mean + ceil( 4 * mean * isqrt_ceil(2 * n * d) / (n * d) )
```

`(Delta^2 + 2) / 12` is the second moment of an integer uniform on
`[-Delta/2, Delta/2)`. `mean` is the expected squared norm of `e`, and the
second line adds four standard deviations of a chi-square variable with
`n d` degrees of freedom. In the model the ratio of the squared norm to
`mean` has a standard deviation within 10% of the chi-square value.

For a Euclidean-route terminal of rank `n`, the planner selects the `d_t`,
outside the excluded range, that maximizes

```text
saving_bits = (B - 1) * n * d * d_t - 8 * inner_carry_payload_bytes
```

among the values for which the SIS table gives a smallest rank of `n` at
width `m + n` and key `next_power_of_two(64 Gamma^2 (S + R))`. If no value
has a positive saving it selects `d_t = 0`.

##### Serialization and versions

- The `t` section of a truncated terminal is
  `ceil((B - 1) * n * d * w / 8)` bytes.
- `TailSegmentGroupLayout` gains the carry fields, and `TerminalFoldParams`
  gains `d_t` and `R`.
- `PROTOCOL_VERSION` (8 on `main`) advances. The schedule artifacts are
  regenerated. `AKITA_INSTANCE_DESCRIPTOR_VERSION` (6 on `main`), which is
  also the protocol epoch of the artifacts, advances if the descriptor bytes
  change.
- The dither is a challenge that no soundness step uses, so it needs no
  grinding bits. The implementer confirms against
  [`specs/transcript-grinding.md`](transcript-grinding.md) whether the
  transcript policy still requires it to be a registered site, and advances
  `GRINDING_QUERY_POLICY_REVISION` if so.

##### Affected code

| Area | Files |
|---|---|
| Terminal layout and parameters | `crates/akita-params/src/layout/tail_segments.rs`, `crates/akita-params/src/layout/proof_size.rs` |
| Pricing | `crates/akita-params/src/sis/norm_bound.rs`, `crates/akita-params/src/sis/l2_table.rs` |
| Planner | `crates/akita-planner/src/schedule_params/suffix_dp/terminal.rs` |
| Prover | `crates/akita-prover/src/protocol/prove/fold/mod.rs`, `crates/akita-prover/src/protocol/prove/suffix.rs`, `crates/akita-prover/src/protocol/fold_grind.rs` |
| Verifier | `crates/akita-verifier/src/fold/mod.rs`, `crates/akita-verifier/src/fold/terminal.rs`, `crates/akita-verifier/src/terminal/direct.rs` |
| Sites and versions | `crates/akita-types/src/fold_sites.rs`, `crates/akita-transcript/src/proof_stream.rs`, `crates/akita-params/src/descriptor_bytes.rs` |

#### Part 2: Rice parameter from the response model

On `main`, `TerminalResponseShape::derive` sets
`z_rice_low_bits = wire_rice_low_bits(encoding_scale)`, which is
`floor(log2(encoding_scale)) - 2`
(`crates/akita-params/src/tail_golomb_rice_low_bits.rs`). For a
Euclidean-route terminal, `encoding_scale` is the planner's modeled cap on
the largest coordinate of the response
(`crates/akita-planner/src/schedule_params/suffix_dp/terminal.rs`).

For a centered Gaussian of standard deviation `sigma`, rounded to integers,
zigzag mapped and Rice coded, the expected length is smallest at the
smallest `k` with `sigma <= 1.2863 * 2^k` (model: `k` from 2 to 10, and 80
values of `sigma`). Take `sigma^2` to be the planner's modeled mean of the
squared norm of the response, divided by the number of coordinates. With
that variance the scheduled parameter is the minimizer on all 81 fp128 and
all 15 fp32 Euclidean-route terminals. On all 18 fp64 terminals the
scheduled parameter is 8 and the minimizer is 9 (model).

Part 2 passes the modeled variance to `TerminalResponseShape::derive` for a
Euclidean-route terminal and stores the smallest `k` with
`sigma^2 * 10^8 <= 12863^2 * 4^k`. `z_payload_bytes` keeps its formula. An
infinity-norm terminal keeps `wire_rice_low_bits`. The verifier reads
`z_rice_low_bits` from the schedule as today.

The change is to planner output only: the 18 fp64 rows of the catalog get a
different `z_rice_low_bits`, and their artifacts are regenerated. The model
assumes that the realized response has the modeled variance, which is why
the acceptance criterion is a measurement on serialized proofs.

#### Part 3: stride gadget for the fold response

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
following hold (model: checked exhaustively for `b` in {4, 8, 16}, two and
three digits, and every `g`):

1. The digit vectors reach exactly the integers of
   `[-(b/2)(S_low + g), (b/2 - 1)(S_low + g)]`. The lower digits reach a
   block of `b^(digits-1)` consecutive integers, and consecutive translates
   by `g <= b^(digits-1)` leave no gap.
2. The diameter of that interval is `(b^(digits-1) - 1) + (b - 1) g`, which
   is `b^digits - 1` at `g = b^(digits-1)`.
3. Decomposition: take the top digit as `round(z / g)` clamped to the digit
   range; if the remainder is above `(b/2 - 1) S_low`, add one to the top
   digit, and if it is below `-(b/2) S_low`, subtract one; decompose the
   remainder with today's balanced decomposition.
4. For an honest cap `tau`, the smallest stride whose positive reach covers
   it is `g = clamp(ceil(tau / (b/2 - 1)) - S_low, 1, b^(digits-1))`.

On `main` the collision bound of an infinity-norm A matrix is
`4 omega (b^digits - 1) chunks` (`rounded_up_role_a_inf_norm`,
`crates/akita-params/src/sis/norm_bound.rs`), where `b^digits - 1` is
`balanced_digit_interval_diameter`. With a stride it is
`4 omega ((b^(digits-1) - 1) + (b - 1) g) chunks`. The digit count is
already the smallest whose reach covers the honest cap
(`num_digits_for_linf_cap`), so the cap lies between the reach of
`digits - 1` and of `digits` digits, and the stride fits the range to it.

##### What is not known

The gain depends on where each honest cap sits in that interval. The
artifacts store the digit count and not the cap, and a re-implementation of
`fold_witness_linf_cap` outside the planner did not reproduce the digit
counts of the artifacts, so this spec cannot compute the caps. The census
gives an upper bound only: of the 534 nonterminal infinity-norm matrices,
424 have a table row at the bound for one digit fewer, and 219 of those have
a lower rank there (38 of 72 on fp32, 38 of 71 on fp64, 143 of 281 on
fp128).

Two further costs are known:

- The infinity-norm table has rows only at the bounds `4 omega (2^k - 1)`
  for 20 values of `k`. A stride gives bounds between them, and
  `ceil_supported_linf_bound` would round each up to the next row. Part 3
  therefore needs new table rows, generated by the offline estimator
  command of `AGENTS.md`.
- Power-of-`b` weights are assumed in more places than
  `gadget_row_scalars`: `crates/akita-params/src/sis/decomposition_digits.rs`,
  the prover's mask-and-shift decomposition
  (`balanced_decompose_centered_i32_i8_into`,
  `crates/akita-cpu-backend/src/opaque/witness_build/finalize.rs`), the
  verifier's `geometric_axis`
  (`crates/akita-verifier/src/coefficient_packing_relation/compact.rs`), and
  the descriptor (`crates/akita-params/src/layout/params/descriptor.rs`).
  The stride applies to the fold-response gadget only (`num_digits_fold`),
  and each of these needs a path for it.

##### Census and go/no-go rule

The first step of Part 3 is a planner example, in the style of the
`catalog_security` example of `akita-planner`, that prints for every
nonterminal infinity-norm A matrix of the catalog: the honest cap, the
stride of rule 4, the collision bound with that stride, and the smallest
rank at that bound from the estimator. Its output is checked in next to the
census of this spec.

Part 3 proceeds only if that output shows a lower rank on at least one fp64
or fp128 matrix. If it proceeds, the catalog is regenerated with the new
table rows, and the PR reports the change in `proof_bytes` per row. If no
fp64 or fp128 rank falls, Part 3 is closed and this spec records the result.

#### Part 4: extraction constant

##### Statement

On `main` the Euclidean-route collision bound is `64 Gamma^2 S`
(`role_a_collision_l2_sq_for_response_bound`): two responses of norm at most
`Z = sqrt(S)` to challenges that differ at one coordinate give a collision of
norm at most `8 Gamma Z`. Part 4 proposes the bound `(16/3) Gamma Z`, that
is, the squared constant `256/9`, at the cost of an extractor that collects
more accepting transcripts at one coordinate.

Write `u = c - c'` and `v = y - y'` for a pair of accepting transcripts that
differ in one fold challenge, and call the set of accepting transcripts that
differ only at that coordinate a *line*. Two pairs `e = (u_e, v_e)` and
`f = (u_f, v_f)` give the kernel vector `D_ef = u_f v_e - u_e v_f`.

The argument rests on three claims.

1. **Centering identity.** For vectors `a_1, ..., a_s`, the mean of
   `||a_j - a_k||^2` over unordered pairs is
   `k_s (mean ||a_j||^2 - ||mean a_j||^2)` with `k_s = 2s / (s - 1)`.
2. **Two lines.** If one line has `s` points and another has `t` points, and
   the pairs of each line share a slope but the two slopes differ, then
   averaging `||D_ef||^2` over pairs `e` of the first line and `f` of the
   second, and applying claim 1 at each root of `X^d + 1` with the operator
   bound `Gamma`, gives a nonzero collision with
   `||D_ef|| <= 2 sqrt(k_s k_t) Gamma Z`. At `s = t = 4` this is
   `(16/3) Gamma Z`.
3. **One line with two slopes.** If a line of `t >= 3` points has two
   different slopes, a weighted Cauchy-Binet bound on the minors of the
   matrix with rows `(1, c_i, y_i)` gives a nonzero collision of norm at
   most `I_t Gamma Z` with `I_t = sqrt(27 (t - 1) / (2 (t - 2)))`, and
   `I_t <= 4t / (t - 1)` for `t >= 4`.

To keep the extractor from collecting four points at every coordinate, the
proposal collects a third point only when the first two responses are
farther apart than `sqrt(3) Z`. Three vectors of norm at most `Z` cannot be
pairwise that far apart, so by Mantel's theorem at most half of the pairs
are far. A near pair is combined with one fresh line of 49 points, which
gives the constant `sqrt(k_49) (2 + sqrt(3)) = 5.3326 <= 16/3`.

##### What was checked and what is open

Checked numerically (model): the centering identity, `2 sqrt(k_4 k_4) =
16/3`, `I_4 = 4.5`, `I_t <= 4t / (t - 1)` for `t` up to 1000, the bound
`9 Z^2` on the sum of squared pairwise distances of three vectors, and the
value 5.3326.

Open, and REQUIRED in a written proof before the default changes:

1. the weight argument behind `I_t` in claim 3;
2. the expected number of extractor calls. The proposal's figure, 1.504
   times the calls of the pairwise extractor, is not derived here;
3. the knowledge error. The extractor asks for up to 49 accepting
   transcripts at one coordinate. The accounting of
   [`specs/transcript-grinding.md`](transcript-grinding.md) prices a
   family of pairs, and it must be redone for this extractor before any
   grinding target is reused.

##### Effect and policy

With the table of `main`, whose keys are powers of two, the constant `256/9`
lowers the rank on 5 of 24 nonterminal fp32 matrices and 11 of 15 fp32
terminals, and on no fp64 or fp128 matrix. A finer table does not change
these counts (census). On each of those 11 terminals the rank falls from 8
to 7, which removes one ring element from each sent inner image, 2,048 B.
In Part 1 the constant `256/9` allows one more dropped bit on fp64 and
fp128.

The constant is a value of the planner policy, so it enters the policy
digest of the artifacts. The default stays `64`. `256/9` is computed as
`ceil(256 Gamma^2 S / 9)`. The schedule audit recomputes the bound from the
policy value.

### Alternatives Considered

1. **A per-proof Rice parameter in a header byte.** The scheduled parameter
   is already the model minimizer on 96 of 114 Euclidean-route terminals,
   and Part 2 fixes the other 18 without a wire change. A per-proof choice
   helps only when the realized variance crosses a threshold of the rule,
   and with 16,384 coordinates the realized variance has a relative standard
   deviation of about 1%. It would add a byte, a canonical-choice check in
   the verifier, and a second decoding rule.
2. **A different entropy code for `z`.** At the scheduled parameter the Rice
   code is 168 to 240 B (fp32), 530 to 604 B (fp64) and 272 to 342 B (fp128)
   above the entropy of the model. Part 2 removes about half of the fp64
   gap. What remains is at most 342 B per proof and would put a new decoder
   on the verifier path. It can be revisited after Part 1.
3. **Euclidean pricing of infinity-norm folds.** A response with every
   coordinate at most `Z_inf` has squared norm at most `N Z_inf^2`, so an
   infinity-norm fold could be priced on the Euclidean table. Of the 466
   infinity-norm matrices that have a Euclidean table row, the rank is lower
   on none, with the constant `64` or `256/9` (census).
4. **Finer SIS tables on their own.** On the infinity-norm route, 113 fp128
   matrices have a key above their exact bound, and a finer table can lower
   the rank on at most 4 of them. On the Euclidean route, a finer table
   lowers a key by less than a factor two, and at half the key the rank is
   lower only on 5 fp32 matrices and 11 fp32 terminals (census). Part 3 adds
   infinity-norm rows for a different reason.
5. **Storing one table per total dimension instead of per ring dimension.**
   This changes the size of the generated source and no rank.
6. **A three-slope extractor.** A further constant near `15.4` needs more
   transcripts per coordinate and a larger knowledge-error term. Since
   `256/9` already changes no fp64 or fp128 rank with any table, a smaller
   constant would add about one more dropped bit to Part 1 and nothing else
   there.
7. **Truncation without the dither.** The residual would depend on the inner
   images. For an all-zero block the expected squared norm of the residual
   is three times `mean`, so a cap that covers such blocks costs at least
   0.8 dropped bits, and other structured blocks could need more. The dither
   costs no proof bytes.
8. **Sending the top bits of the last block instead of the carry.** That is
   `n d w` bits, 3,840 B on the fp128 shape, against 288 B for the carry.
9. **Truncation at a higher rank.** One more rank adds a ring element to
   every sent inner image, which is more than any `d_t` saves.

## Documentation

- [`book/src/how/verifying/terminal.md`](../book/src/how/verifying/terminal.md):
  the truncated A check, the carry, and the Rice parameter rule (Parts 1
  and 2).
- [`book/src/how/security.md`](../book/src/how/security.md): the pricing of
  the widened terminal matrix (Part 1), the stride diameter (Part 3), and
  the policy constant (Part 4).
- [`book/src/how/transcript.md`](../book/src/how/transcript.md): the dither
  and the carry site (Part 1).
- [`specs/recompute-last-terminal-block.md`](recompute-last-terminal-block.md):
  a note that Part 1 amends it, when Part 1 merges.
- This spec: record the result of each security review and of the Part 3
  census, and set `Status` as parts land. The Book pages state the design
  from the code and this spec.

## Execution

The parts are independent. A suggested order, cheapest first:

1. Part 2. It changes one function and the fp64 artifacts.
2. The Part 3 census. It is a planner example and decides whether Part 3
   has any further work.
3. Part 1, after the security review of the binding argument. Land it in
   two PRs: the layout, pricing and planner rule with `d_t = 0` everywhere,
   then the prover, the verifier and the regenerated artifacts.
4. Part 4, after the security review of the extraction argument, as a
   policy value that stays off by default.

Each PR that changes artifacts runs `scripts/generate-schedule-artifacts.sh`
and reports the change in `proof_bytes` for every catalog row, and reruns
`sizing_census.py` so that the checked-in census matches the new artifacts.

## References

- [`specs/recompute-last-terminal-block.md`](recompute-last-terminal-block.md):
  the terminal protocol that Part 1 amends.
- [`specs/selective-l2-fold-security-sizing.md`](selective-l2-fold-security-sizing.md):
  the Euclidean route and its collision bound.
- [`specs/fold-linf-rejection.md`](fold-linf-rejection.md): the honest caps
  of the fold response.
- [`specs/transcript-grinding.md`](transcript-grinding.md): grinding sites
  and the knowledge-error accounting.
- [`specs/evidence/tier1-proof-size-optimizations/README.md`](evidence/tier1-proof-size-optimizations/README.md):
  the scripts, their commands, and their output.
- Census command:
  `python3 specs/evidence/tier1-proof-size-optimizations/sizing_census.py`.
