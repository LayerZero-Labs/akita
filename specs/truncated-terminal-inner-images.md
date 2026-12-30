# Spec: Truncated terminal inner images

| Field         | Value                          |
|---------------|--------------------------------|
| Author(s)     | Quang Dao                      |
| Created       | 2026-12-30                     |
| Status        | proposed                       |
| PR            | [#612](https://github.com/LayerZero-Labs/akita/pull/612) |
| Supersedes    |                                |
| Superseded-by |                                |
| Book-chapter  | how/verifying/terminal.md      |

## Summary

The terminal response sends the inner images `t_b = A s_b` as full-width field
elements: 16 KB to 25 KB of a 61 KB to 90 KB proof on the Euclidean-route rows.
The verifier uses them in one equation, `A z = sum_b c_b t_b`, which tolerates
a small error. This spec sends each coefficient without its lowest `d_t` bits.
The equation then holds up to a short vector `f`, which the verifier bounds
next to `z`. In the binding argument `f` joins the response, so the terminal
matrix is priced as `[A | -I]` at a larger bound, and `d_t` is limited to the
bits that fit under the largest bound at which the rank is still secure. The
last block stays omitted
([`recompute-last-terminal-block.md`](recompute-last-terminal-block.md)): the
verifier recovers its top bits from a small carry payload.

On today's terminal shapes this drops 6 to 10 bits per coefficient, depending
on the field and the extraction constant, and saves 988 to 4,252 B per proof at
the constant of `main`. Re-planned with the finer SIS tables, the median row
shrinks by 5.77% on fp32, 3.29% on fp64 and 1.37% on fp128, and no row grows.
The change needs a maintainer security review: this spec gives the algebra and
lists what the review must settle, and no schedule selects a nonzero `d_t`
before maintainers accept that list. This is the fourth of six proof-size specs
([how they fit together](finer-sis-tables.md#how-the-six-specs-fit-together)).

## Intent

### Goal

Send each terminal inner-image coefficient in `W - d_t` bits, price the
terminal matrix for the resulting error, and let one terminal search choose the
route, rank, drop count and mode that minimize the terminal's bytes.

### Invariants

- With `d_t = 0` the transcript, the proof bytes and the pricing are unchanged
  apart from two descriptor bytes.
- The checks on `z`, the response cap `S`, the coordinate cap, the backend
  admission and the estimate of the `z` payload do not change.
- Every reader prices the matrix of a truncated terminal at width `m + n'` and
  at a bound that covers both `z` and `f`.
- An honest attempt that passes the checks on `z` passes the check on `f` with
  probability at least `1 - 10^-3`. `FOLD_RESPONSE_ATTEMPTS` does not change.
- Each accepted proof has one encoding, and no challenge depends on the carry
  payload.
- The verifier rejects malformed input with an error, never a panic, and the
  audit rejects a schedule outside the conditions below.

### Non-Goals

- Inner images of nonterminal folds, which are not sent, and the `e` blocks,
  whose consistency check is an exact equation.
- A different commitment to the inner images, or fewer of them, which a
  reduction beyond 2% to 3% of the fp128 terminal would need.

## Evaluation

### Acceptance Criteria

- [ ] Maintainers have accepted every item of
  [What a security review must settle](#what-a-security-review-must-settle) for
  every combination of route, constant, mode and carry variant that the shipped
  policy admits. The second PR does not merge before that. In the first PR
  `inner_image_modes` is 0 and every schedule with a nonzero drop count is
  rejected.
- [ ] A round trip passes on fp32, fp64 and fp128 Euclidean-route schedules and
  on one infinity-route schedule with `d_t > 0`, covering both carry variants
  and the `Sent` mode.
- [ ] The verifier rejects, without a panic: a carry or wrap coefficient above
  its cap, a nonzero padding bit, a carry payload over its budget,
  `||f||^2 = R + 1`, a wrong digest of the last block, a last fold challenge
  with an even number of odd coefficients, and a response with `||z||^2 > S`
  and `||z||^2 + ||f||^2 <= J`.
- [ ] The audit, `sis_occurrences` and the catalog security report read the
  pricing width and bound of a truncated terminal, and the audit rejects one
  stored at width `m` or at the untruncated bound.
- [ ] The terminal search is one function, and its fixture where the fewest
  bytes are not at the lowest secure rank passes.
- [ ] The transcript events and the challenge bytes of one fixed proof are
  pinned on each field in each of the three modes.
- [ ] The [completeness measurement](#completeness-measurement) passes for
  every tuple the catalog selects, and no catalog row exceeds its byte limit
  ([No row gets longer](finer-sis-tables.md#no-row-gets-longer)).

### Testing Strategy

Boundary tests cover each gate and each schedule condition at its edge on each
field, and the carry vectors at both cap endpoints. A differential test
recovers the last block through the carry on random and on all-zero inner
images.

### Performance

*Per terminal shape* (static, today's schedules on the eighth-octave ladder,
[`exact-pricing-output.txt`](evidence/tier1-proof-size-optimizations/exact-pricing-output.txt)).
The search selects the `Recomputed` mode on every shape.

| Terminal shape | `d_t`, rank at `C = 64` | Saving | `d_t`, rank at `C = 256/9` | Saving |
|---|---|---|---|---|
| fp128, rank 4, 6 blocks | 8, rank 4 | 988 B | 9, rank 4 | 1,148 B |
| fp128, rank 4, 7 blocks | 8, rank 4 | 1,244 B | 9, rank 4 | 1,436 B |
| fp64, rank 8, 5 blocks | 8, rank 8 | 1,724 B | 9, rank 8 | 1,980 B |
| fp64, rank 8, 6 blocks | 8, rank 8 | 2,236 B | 9, rank 8 | 2,556 B |
| fp32, rank 7, 7 blocks | 7, rank 7 | 4,252 B | 8, rank 7 | 4,924 B |
| fp32, rank 8, 5 blocks | 9, rank 8 | 4,092 B | 8, rank 7 | 5,180 B |

The `256/9` column needs the [extraction constant](extraction-constant.md)
spec. About the same number of bits fits on every field, so the share is
smallest on fp128, where the bits come off 128-bit coefficients.

*Re-planned* with the eighth-octave ladder and truncation applied to the
planned Euclidean-route terminals
([`replan/results.txt`](evidence/tier1-proof-size-optimizations/replan/results.txt),
variant `ladder8-trunc`): mean, median and best change of `proof_bytes` are
-4.56%, -5.77% and -7.17% on fp32, -3.29%, -3.29% and -6.46% on fp64, and
-1.34%, -1.37% and -3.38% on fp128. No row grows. The ladder alone gives means
of 0%, -0.54% and -0.16%. Infinity-route terminals stay untruncated in the
re-plan; a static calculation on their current keys saves 28 to 31,964 B on 9
of their 11 shapes.

## Design

### Architecture

Notation: `q = 2^W - theta`, `Delta = 2^d_t`, `w = W - d_t`, `M = 2^w`, so
`q = Delta M - theta`. The terminal has `B` blocks, `last = B - 1`, an A matrix
of rank `n` and width `m` over a ring of dimension `d`, and `a = n d`
coefficients per inner image. `kappa` and `omega` are the squared Euclidean
norm and the L1 norm of a fold challenge. `center_N(x)` is the representative
of `x` modulo `N` in `(-N/2, N/2]`, and `round(x / D) = floor((x + D/2) / D)`.

#### Dither and truncation

Before the inner images are absorbed, both parties draw a public dither `u` in
`[0, Delta)` for every coefficient of every block. For a coefficient `t` in
`[0, q)`:

```text
g = floor( ((t + u) mod q) / Delta )         sent, w bits, 0 <= g < M
v = Delta g + Delta/2 - u   (mod q)          the sent value, known to both parties
r = center_q(t - v)                          the residual, in [-Delta/2, Delta/2)
f = sum_b c_b r_b                            the folded residual, n ring elements
A z - f = sum_b c_b v_b   (mod q)            for an honest proof
```

For `t <= q - Delta` the residual is uniform over its range as `u` varies, with
second moment `(Delta^2 + 2) / 12`; the range holds for every `t`. No soundness
step uses the dither. It makes the residual nearly independent of the inner
image, which the completeness model needs.

#### Modes

The schedule stores `inner_image_drop_bits = d_t` and `inner_image_last_block`.
In the **`Recomputed`** mode the predecessor sends `g_b` for `b < last` and a
32-byte digest of `g_last` (`field_digest`), and the terminal response carries
a carry payload from which the verifier recovers `g_last`. In the **`Sent`**
mode the predecessor sends every `g_b`, with no digest and no carry.

| Mode | Terminal bytes that depend on the mode |
|---|---|
| off | `(B - 1) a W / 8 + 32` |
| `Recomputed` | `ceil((B - 1) a w / 8) + 32 + 4 + carry body` |
| `Sent` | `ceil(B a w / 8)` |

Example: fp128, rank 4, `d = 64`, 6 blocks, `d_t = 8`. Off is 20,512 B, and
`Recomputed` is `19,200 + 32 + 4 + 288 = 19,524` B.

#### Recovering the last block

In the `Recomputed` mode, write `h = g_last - M/2` and
`p_last = Delta M/2 + Delta/2 - u_last`, so that `v_last = Delta h + p_last`.

```text
Y = center_q( A z - sum_{b < last} c_b v_b - c_last p_last )     both parties compute it
Delta (c_last h) + f = Y + q Q                over the integers; Q is the wrap
c_last h - M Q = (Y - theta Q - f) / Delta    an exact division
```

The verifier wants `c_last h` modulo `M`. That is `round(Y / Delta)` up to a
small correction, which the prover sends as the *carry* `k`, in one of two
variants:

```text
carry only:      k = center_M( c_last h - round(Y / Delta) )
                 |k| <= ceil(theta Q_cap / Delta) + ceil(f_max / Delta) + 1
carry and wrap:  Q is sent too;  k = center_M( c_last h - round((Y - theta Q) / Delta) )
                 |k| <= ceil(f_max / Delta) + 1,   |Q| <= Q_cap = floor(omega / 2) + 1
```

`f_max` is the largest coefficient of an accepted `f` ([Gates](#gates)), and
the bounds are the scheduled caps. Carry only suits a small `theta` (fp32,
fp64). On fp128, where `theta` is about `2^30.7`, the admitted drop counts use
carry and wrap. The variant is derived: the admissible one with the smaller
estimate, carry only on a tie.

The carry payload is one signed vector, the `a` coefficients of `k` and then of
`Q`, in the zigzag and Golomb-Rice codec of the `z` payload. Its parameter is
scheduled: `rice(V)` for carry and wrap and
`rice(V + ceil(theta^2 kappa / (12 Delta^2)))` for carry only, with
`V = ceil((B + 1) kappa / 12) + 1` and `rice(x)` the smallest `k` with
`x * 10^8 <= 12863^2 * 4^k`. The byte budget is the length of the vector with
every coefficient at its cap, so a carry within the caps always fits. The
planner estimates the body at 288 to 864 B from the residual model.

#### Gates

The verifier keeps its checks on `z` and adds a check on `f`.

```text
Euclidean route:  ||z||^2 <= S   (as today)
                  every |f_i| <= isqrt(R),  then ||f||^2 <= R
                  mean = ceil( B kappa a (Delta^2 + 2) / 12 )
                  R    = mean + ceil( 4 mean isqrt_ceil(2 a) / a )
                  J    = S + R
L2FromLinf:       coordinate cap tau_T on z; the same check on f, with S = N tau_T^2
infinity route:   coordinate cap tau_T on z;  every |f_i| <= R_inf
                  R_inf = isqrt_ceil( 3 B kappa (Delta^2 + 2) )
```

`mean` is the expected `||f||^2` for uniform residuals, and `R_inf` is six
standard deviations of one coefficient of `f` in the same model. `S` is
`TerminalFoldParams::response_l2_sq_cap`, `N` the number of coordinates of `z`,
and `tau_T` the
[terminal coordinate cap](stride-gadget.md#terminal-coordinate-cap). The prover
evaluates the check on `f` inside the fold-response nonce search
(`crates/akita-prover/src/protocol/fold_grind.rs`): the dither and the
residuals are fixed before the search, each attempt draws fresh challenges, and
a failing attempt is skipped like one that fails today's bound.

#### Pricing

Set `A' = [A | -I_n]` and `z' = (z, f)`. The verifier's checks are
`A' z' = sum_b c_b v_b` modulo `q` with `z'` bounded: today's check with `A'`
for `A`, the sent values for the inner images, and the bound on `z'` for the
bound on `z`. The planner therefore prices the terminal matrix at rank `n'`,
*pricing width* `m + n'`, and the bound

```text
Euclidean route, L2FromLinf:  ceil( C Gamma^2 J )                          Euclidean table
infinity route:               smallest key K >= 8 omega max(tau_T, R_inf)  infinity-norm table
```

The physical matrix, its width `m` and the length of `z` do not change.
`InnerCommitMatrixParams` exposes both widths. The setup expansion, the layout
of `z` and the norm-proof geometry read the physical width; the matrix
constructors, the audit, every rebuild of a stored schedule, `sis_occurrences`
and the catalog security report read the pricing width.

Example: on the fp128 shape above at `C = 64`, `S = 1,668,080,247` and
`d_t = 8` give `R = 855,270,900` and a bound of `2^45.57`, under the key
`2^45.625` at rank 4; without truncation the bound is `2^44.98`. On an
infinity-route fp128 terminal with `omega = 51`, `tau_T = 182` and `d_t = 3`,
`R_inf = 291` raises the bound from 74,256 to 118,728 and the key from 104,244
to 208,692. When `R_inf <= tau_T` the key does not change.

#### Schedule conditions

The audit checks these on a terminal with `d_t >= 1`. One function derives `R`,
`J`, `R_inf`, the carry variant, the caps and the carry budget from the
terminal parameters and the modulus; none of them is stored.

1. `1 <= d_t <= W - 16`, and `d` is a power of two.
2. Every derived quantity fits its checked integer type.
3. The explicit-rank admission of
   [finer SIS tables](finer-sis-tables.md#matrix-admission) holds at the key of
   the pricing bound, the rank `n'` and the pricing width `m + n'`.
4. The policy byte `inner_image_modes` allows the mode (bit 0 `Recomputed`, bit
   1 `Sent`; 0 turns truncation off).
5. `Recomputed` only: `omega (theta + B Delta) < q`, which bounds `Q`.
6. `Recomputed` only: the carry cap is at most `2^15 - 2`, and twice the cap is
   below `2^w`.
7. Carry and wrap only: `theta >= 2^16 Delta` and
   `2 Q_cap theta + Delta (2 cap + 1) < q`. With condition 6 this makes the
   pair `(Q, k)` of an accepted proof unique.
8. `Recomputed` only: the challenge family has an odd number of `+-1`
   coefficients and all other nonzero coefficients even, so every `c_last` is
   invertible modulo `2^w`.

Condition 3 is the binding one. At the scheduled rank it admits `d_t` up to 7
to 10 on the Euclidean-route shapes and up to 2 to 4 on the infinity-route
shapes. On fp128, carry and wrap meets conditions 5 to 7 for `d_t` from 1 to
14, and carry only from 20 or 21 upward.

#### Terminal search

One function chooses the terminal. The planner calls it for every terminal
candidate of its suffix search, in place of the route choice in
`terminal_direct_suffix_cost`
(`crates/akita-planner/src/schedule_params/suffix_dp/terminal.rs`). Its input
is the physical geometry: `d`, `m`, `B`, the basis and the response model of
the source. A candidate is `(route, C, n', d_t, mode)`.

1. Compute the response caps per route with that route's challenge family:
   `tau_T` on the infinity route and `L2FromLinf`, `S` on the Euclidean route.
2. Enumerate the routes the policy admits; on the two Euclidean-priced routes,
   each allowed extraction constant; each rank `n'` from 1 to
   `SIS_MAX_MODULE_RANK`; and `d_t = 0` plus every `d_t` from 1 to `W - 16` in
   each allowed mode.
3. Compute the pricing bound, with `R = 0` and width `m` when `d_t = 0`, and
   keep the candidates that pass the schedule conditions.
4. Compute each candidate's comparison bytes: the terminal payload
   (`terminal_response_planner_bytes`,
   `crates/akita-params/src/layout/proof_size.rs`), which counts `z` at its
   estimate, `e`, the `t` section at rank `n'` and `w` bits, the digest and the
   carry estimate; plus the nonce bytes of the terminal's fold-challenge
   grinding entry, which depend on the constant.
5. Return the candidate with the smallest tuple
   `(comparison bytes, n', d_t, mode byte, route order, constant tag)`, with
   the route order infinity, Euclidean, `L2FromLinf`.

The objective is bytes, not rank. On an fp32 terminal with `d = 128`,
`m = 128`, 5 blocks and `S = 100,000,000`, the lowest secure rank 6 costs
11,364 B at `d_t = 4`, rank 7 costs 11,236 B at `d_t = 8`, and rank 8 costs
12,324 B. The search returns rank 7. On the catalog's terminals the two
objectives agree.

The schedule stores the route, the constant tag, the rank, `d_t` and the mode.
The audit recomputes the caps and the pricing bound from the stored tuple and
applies step 3. It does not rerun the choice, so an admissible tuple that is
not the cheapest is a valid schedule.

#### Verifier

For the `Recomputed` mode:

1. Unpack `g_b` for `b < last`, reject a nonzero padding bit, form `v_b` with
   the dither, decode `z` and apply the unchanged checks on it.
2. Compute `Y`, decode the carry payload, apply its caps, and compute
   `rhs = round((Y - theta Q) / Delta) + k` modulo `M`, with `Q = 0` for carry
   only.
3. Reject if `c_last` has an even number of odd coefficients; exactly the
   others are invertible modulo `2^w`. The inverse modulo 2 is `c^(d-1)`, and
   Newton steps `x <- x (2 - c x)` lift it to `2^w`.
4. Compute `h = c_last^{-1} rhs` modulo `M`, centered, and `g_last = h + M/2`,
   and reject unless the digest of `g_last` equals the bound digest.
5. Compute `f = center_q(A z - sum_b c_b v_b)` over all blocks and apply the
   check on `f`.

The `Sent` mode runs steps 1 and 5 with every block unpacked. The recovery of
the last `e` block does not change in either mode.

#### Transcript and bytes

In transcript order, predecessor then terminal:

1. the dither, one challenge message of `ceil(B a d_t / 64)` words at the new
   site `FoldSite::NextWitnessInnerDither { level }`;
2. the packed `g` bytes at `NextWitnessInnerState`, with no length word, and in
   `Recomputed` the digest at `NextWitnessInnerStateDigest`;
3. the predecessor's remaining messages, the terminal's `e` data, the
   fold-response nonce and the fold challenges, as today;
4. the `z` payload at `TerminalZPayload`;
5. in `Recomputed`, the carry payload at the new site
   `FoldSite::TerminalCarryPayload { level }`, sent with `send_bounded_bytes`.

The fold challenges depend on the dither and the packed `g` bytes, and not on
the carry. The grinding plan gains one entry for the dither, of the new kind
`GrindingQueryKind::InnerImageDither`, with no nonce, no work and zero cost,
after the fold queries of the predecessor level and before its
`RingSwitchAlpha` entry.

The descriptor of every terminal gains two bytes: `(0, 0)` for off, `(d_t, 0)`
for `Recomputed` and `(d_t, 1)` for `Sent`. The descriptor version, the policy
digest (through `inner_image_modes`), the revision of the grinding query
catalog and `PROTOCOL_VERSION` change.

### What a security review must settle

The review approves combinations of mode, carry variant, extraction constant
and route. The routes include a terminal on `L2FromLinf`, where the verifier
checks no Euclidean norm of `z` and `J = N tau_T^2 + R`.

1. Module-SIS for `[A | -I_n]` with uniform `A` is as hard as for a uniform
   matrix with `n` rows and `m + n` columns at the table parameters: the
   reduction to Hermite normal form, the distribution it needs, how the setup
   samples `A`, and the loss.
2. The fold extraction of [`transcript-grinding.md`](transcript-grinding.md)
   applies with `A'`, `v_b` and `z'`, and the collision bound of
   [`selective-l2-fold-security-sizing.md`](selective-l2-fold-security-sizing.md)
   holds with `J` in place of `S`.
3. On the infinity route, the exact coordinate bound on the difference of two
   accepted `z'`, for the `z` part and the `f` part, and that the key at
   `8 omega max(tau_T, R_inf)` covers both.
4. The weak opening `(s_b, r_b)` of a sent value projects to the opening `s_b`
   that the `e` relation and the consistency check use.
5. The terminal still fixes its source before the predecessor's ring-switch and
   sumcheck challenges: the transcript prefix that fixes the dither, the sent
   `g_b` and the digest is the same in every accepting child, and the data that
   differ between children (`z`, `f`, the carry, the wrap) do not enter the
   backward induction.
6. No other step uses `t_b = A s_b` exactly, and no step prices a truncated
   terminal at `S` or at width `m`.
7. The digest of `g_last` binds the last block as the digest of `t_last` does
   today (`Recomputed` only).
8. The accepted data determine the carry and the wrap, so they give a prover no
   freedom.
9. The dither needs no grinding.
10. A matrix with several consumers has one binding target: every consumer
    prices it at the same key, rank and width.
11. The total security accounting of a schedule with truncation on.

### Alternatives Considered

**No dither, round to the nearest multiple of `Delta`.** The residual is then a
function of the inner image: an all-zero block has residual zero, and at the
edge of the range `||f||^2` reaches 2.98 times the model mean while `R` is 1.25
times the mean. The dither costs no proof bytes.

**One joint check `||z||^2 + ||f||^2 <= J`.** It is priced at the same `J` and
accepts more responses, but every reader of `S` would read `J`, and the
estimate of the `z` payload grows by 587 to 1,990 B against a saving of 988 to
4,252 B.

**A deterministic cap `B omega Delta / 2` on the infinity route.** It leaves
room for a dropped bit on 2 of the 11 infinity-route shapes, where `R_inf`
saves bytes on 9.

**Always send the last block.** That is the `Sent` mode, which needs no carry
conditions and no invertible challenge. On the fp128 shape it adds 3,840 B of
inner image and removes the digest and about 290 B of carry. The search
compares the two modes by bytes.

## Documentation

`book/src/how/verifying/terminal.md` describes the dither, the modes, the carry
and the check on `f`; `book/src/how/security.md` the pricing of `[A | -I]`;
`book/src/how/transcript.md` the new sites and the dither entry. This spec
amends [`recompute-last-terminal-block.md`](recompute-last-terminal-block.md).

## Execution

Two PRs to `main`, after [finer SIS tables](finer-sis-tables.md),
[per-proof Rice parameter](per-proof-rice-parameter.md) and
[stride gadget](stride-gadget.md). The first adds the schedule fields, the
descriptor bytes, the pricing width, the terminal search, the grinding kind and
the audit, with `inner_image_modes = 0`. The second, after the review is
accepted, adds the prover, the verifier, the policy value and the regenerated
catalog.

### Completeness measurement

For each (field, route, mode, carry variant) that the catalog selects, the
second PR fixes one schedule (the row with the largest `d_t`, then the fewest
variables) and a list of independently seeded proofs before the run. Each proof
gives one observation: its first terminal attempt whose challenge draw succeeds
and which passes the unchanged checks on `z`, the byte budget included. The
observation fails when that attempt fails the check on `f`. The tuple passes
when the one-sided 95% Clopper–Pearson upper bound on the failure rate is at
most `10^-3` and no proof exhausts `FOLD_RESPONSE_ATTEMPTS`; with no failure
that needs 2,995 proofs. Witnesses with all-zero inner images are measured as
their own population. On a miss, `R` or `R_inf` is widened, every figure that
depends on it is recomputed, and the measurement is repeated with new seeds.

### Open points

- The security review has not started, and every saving here depends on it.
- No proof has been made with truncation. A model with uniformly sampled
  residuals
  ([`truncation_model.py`](evidence/tier1-proof-size-optimizations/truncation_model.py))
  fails the check on `f` in 13 of 100,000 Euclidean trials and 0 of 6,000
  infinity-route trials, within a factor of ten of the target.
- The re-plan truncates Euclidean-route terminals only, after planning. It does
  not cover infinity-route or `L2FromLinf` terminals, the search over the
  constant, or the grinding bytes of the search, and the static infinity-route
  figures use today's keys, not the quarter-octave ladder.
- Verifier time and recursion cycles with the inverse modulo `2^w` are not
  measured.

## References

- [`specs/evidence/tier1-proof-size-optimizations/`](evidence/tier1-proof-size-optimizations/README.md):
  `truncation_model.py`, `exact_pricing.py` and their outputs,
  `replan/apply_truncation.py` and `replan/catalog-ladder8-trunc.tsv`.
- [`specs/recompute-last-terminal-block.md`](recompute-last-terminal-block.md):
  the omitted last block and its digest.
- Sibling specs: [finer SIS tables](finer-sis-tables.md),
  [extraction constant](extraction-constant.md),
  [stride gadget](stride-gadget.md),
  [Euclidean pricing of infinity-norm folds](euclidean-pricing-of-linf-folds.md).
