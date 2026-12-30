# Spec: Packing terminal

| Field         | Value                          |
|---------------|--------------------------------|
| Author(s)     | Quang Dao                      |
| Created       | 2026-12-30                     |
| Status        | proposed                       |
| PR            | [#611](https://github.com/LayerZero-Labs/akita/pull/611) |
| Supersedes    |                                |
| Superseded-by |                                |
| Book-chapter  | book/src/how/verifying/terminal.md |

This is the third of four specs that make `SubringCoefficientPacking` the
only opening method. It is step 5 of the order in
[`galois-collapse.md`](galois-collapse.md), whose notation it uses, and it
builds on the challenge-family resolver and the L2 rule of
[`packing-fold-l2-route.md`](packing-fold-l2-route.md).

## Summary

The terminal fold hard-codes the `EvaluationTrace` method today. On an
extension profile it runs the extension opening reduction, reads a
tensor-encoded source, and sends its partial openings as `(B - 1) d_A`
base-field elements for `B` blocks. This step adds a packing terminal. Its
method is a new, required schedule field. It prepares its one opening claim
with the collapse, sends `(B - 1) s` coordinates plus one digest, and its
verifier checks everything in the clear with two last-block recoveries.

At `s = d_A` and unchanged geometry the packing terminal saves the opening
reduction's fixed message bytes less one collapse message: 462 to 590 bytes
per fp32 proof and 526 bytes per fp64 proof. With `s < d_A` the payload
shrinks by the factor `d_A / s`. Today that payload is 2,048 to 3,072 bytes
on the 15 fp32 L2 terminals, 2,048 to 2,560 on the 18 fp64 L2 terminals, and
2,048 to 29,184 on the five fp32 Linf terminals. The `EvaluationTrace`
terminal stays selectable until step 6.

## Intent

### Goal

Add a terminal whose opening method is `SubringCoefficientPacking { s }`, for
every production `s` that divides `d_A`, on the Linf route and on the L2
route, and make the authenticated schedule decide the terminal's method.

### Invariants

- **The schedule decides the method.** `TerminalFoldParams` carries a
  required `opening_method`. The descriptor binds it, and two terminals that
  differ only in their method have different instance digests.
- **The method decides everything else.** The source encoding the predecessor
  commits, the opening preparation, the grinding entries, the challenge
  family, the payload length, and the verifier's checks all follow from the
  method. Schedule validation rejects a terminal in which one of them
  disagrees.
- **Canonical source.** The predecessor of a packing terminal commits its
  recursive witness canonically. A terminal reads a tensor source exactly
  when its method is `EvaluationTrace` and `k > 1`.
- **No new commitment.** The packing terminal has no ring switch, no
  sum-check, no quotient, and no commitment to its partial openings.
- **Two digests, two recoveries.** The verifier recovers the last `t` block
  in the A ring and the last `e` block in `S`. Each recovery rejects a
  non-unit challenge, and each recovered block is compared with its own
  digest.
- **One conversion per draw.** A fold challenge is drawn once in `S` and
  embedded once into the A ring. The grinding preview, the accepted response,
  and the verifier's replay use the same pair.
- **Filter exhaustion never widens the draw.** When the L2 rejection filter
  runs out, the prover counts a failed nonce attempt and the verifier rejects
  with `AkitaError::InvalidProof`. Neither draws from the unfiltered family.
- **No panic.** The verifier takes every length from the validated schedule
  and rejects a malformed payload with an error.

### Non-Goals

- A terminal that commits its partial openings.
- An honest retry when the last terminal challenge is not a unit
  ([Open points](#open-points)).
- Removing the `EvaluationTrace` terminal, which is step 6.

## Evaluation

### Acceptance Criteria

- [ ] Honest proofs with a packing terminal verify on fp32, fp64, and fp128,
      with `s = d_A` and `s < d_A`, on the Linf route and on the L2 route.
- [ ] Terminal algebra tests check the A rows on the raw digit response and
      the consistency identity on the recomposed response, for one block and
      for several, including a fixture with more than one inner digit, which
      the test builds.
- [ ] The verifier rejects a mutated collapse element, a mutated `e` block, a
      wrong `e` digest, a wrong `t` digest, a truncated payload, and a
      non-unit last challenge in either ring.
- [ ] Schedule validation rejects a terminal whose source encoding, grinding
      entries, challenge family, or payload length disagrees with its
      method, and an `.aks` artifact without the method field.
- [ ] Prover and verifier emit the event order of
      [Transcript](#transcript), with `TerminalOpening` always absorbed.
- [ ] The planner enumerates one packing terminal per production `s` that
      divides `d_A`, matches a guide's terminal method, and
      `gen_schedule_artifacts --packing-only` produces a catalog with packing
      terminals only.
- [ ] `opening_method_census.py --mode transition --step 5` passes, and the
      response diagnostics of the terminal groups are complete.
- [ ] The step rejects the proof, `.aks` artifact, descriptor, and binary
      verifier view of step 4.

### Testing Strategy

Terminal algebra tests carry this step. They check `A z` on the raw digit
response and the consistency identity on `G z`, whose operand lengths differ
as soon as the terminal has more than one inner digit. Forced schedules reach
the cases the catalog does not have: a packing terminal with `s < d_A`, and
the L2 route at each pair of the
[response diagnostics](packing-fold-l2-route.md#response-diagnostics). The
terminal identities are derived by hand, and no script checks them.

### Performance

`opening_method_census.py` reads the catalog at `72d0519a4`. The terminal's
opening reduction costs 560 to 688 fixed message bytes on fp32 and 560 on
fp64; one collapse message with its largest nonce costs 98 or 34. The
difference is the saving above. It leaves out the nonces of the reduction's
own grinding entries, which also go. The payload numbers come from
`d_width_census.py --summary`
([output](evidence/galois-collapsed-packing/d-width-summary-72d0519a4.txt)).
These are planner-side numbers at unchanged geometry. The step-5 catalog
comparison and the benchmark rule of
[`galois-collapse.md`](galois-collapse.md#performance) are the measurement.
A smaller `s` also selects the challenge family of the smaller dimension,
which is why the planner decides.

## Design

### Architecture

#### The method field

`TerminalFoldParams` gains the required field
`opening_method: OpeningMethod` after `fold` and before
`fold_challenge_config`. The instance descriptor writes it after the group
bytes and before the sparse challenge configuration: tag `0x00` for
`EvaluationTrace`, and `0x01` followed by `s` as a little-endian 64-bit
integer for packing. The `.aks` field is required. For a packing terminal `s`
is a production dimension with `s | d_A`, and `2k | s` when `k > 1`.

| | `EvaluationTrace` terminal (through step 5) | Packing terminal |
|---|---|---|
| Source the predecessor commits | tensor when `k > 1` | canonical |
| Opening preparation | opening reduction when `k > 1` | the collapse when `k > 1` |
| Grinding entries before `FoldResponse` | the `append_eor` entries | one `CollapseChallenge` when `k > 1` |
| Challenge family | today's, at `d_A` | `FoldChallengeFamily::for_packing_route(s, route)` |
| Partial-opening payload | `(B - 1) d_A` elements | `(B - 1) s` elements |

The predecessor reads the terminal's method to choose its source encoding,
and `uses_tensor_source` in the CPU backend answers from the same method.

#### Transcript

The terminal has one claim, and therefore no batching draw: the target `v` is
the claimed value and `u_i = w(r_B, block(i))`.

```text
point and claimed value        TerminalPoint, TerminalOpening
collapse message               CollapseMessage            (k > 1)
collapse challenge tau         CollapseChallenge          (k > 1)
partial openings               TerminalEFields, TerminalEDigest
fold response and challenges   FoldResponse, FoldChallengeWork, FoldChallengeGroup
response                       TerminalZPayload
```

`TerminalOpening` is always absorbed. Today the terminal skips it when the
opening reduction ran, because the reduction absorbs the claimed value. The
prover sends `e_0, ..., e_(B-2)` as `(B - 1) s` base-field coordinates and
the digest of `e_(B-1)`. The `t` blocks arrive as today, in the
predecessor's `NextWitnessInnerState`.

#### Response and checks

Write `F_hat_i` for the inner digit vector of block `i`, a vector over the A
ring. The predecessor committed `t_i = A F_hat_i`, and the block's source is
`F_i = G F_hat_i` with the inner gadget `G`. The response folds the raw digit
vectors:

```text
z = sum_i c_i(X^rho) F_hat_i,     A z = sum_i c_i(X^rho) t_i,     G z = Z.
```

The verifier checks, in the clear:

1. the norm cap of `z`, L2 or Linf, as today;
2. the A rows on the raw response, `A z = sum_i c_i(X^rho) t_i`, solved for
   the last `t` block, which it compares with the digest the predecessor
   absorbed (`ARowSides`, as today);
3. the consistency identity in `S` on the recomposed response,
   `sum_(x,a) iota(lambda*_(x,a)) (G z)_(x,a) = sum_i c_i e_i`, solved for
   `e_(B-1)`, which it compares with the terminal's `e` digest;
4. the scalar opening row `sum_(i,j) Omega(i, j) e_(i,j) = v*` over all `B`
   blocks, with `Omega` as in the collapse spec and `gamma_claim = 1`. For
   `k = 1` it is `sum_(i,j) w(r_B, block(i)) w(r_tail, j) e_(i,j) = v`.

`G z` enters check 3 only. All 126 terminals of the catalog have one inner
digit, where `G` is the identity and `A z` equals `A G z`. The two differ
with more than one digit, which is why a multi-digit test is required.

#### Last-block recovery

Today's terminal has one recovery, `LastBlockRecovery`. The packing terminal
has two:

- the last `t` block, in the A ring, by dividing by `c_(B-1)(X^rho)`;
- the last `e` block, in `S`, by dividing by `c_(B-1)`.

Each recovery rejects a non-unit challenge, proposes the block, rechecks the
sparse product, and compares the block with its digest. Completeness
therefore needs every single challenge of a permitted family to be a unit in
both rings. That is a premise about one challenge, and it is distinct from
the unit-difference premise of the fold argument. The spec defines no honest
retry; if the security review does not confirm the premise, this section
reopens.

`CoefficientPackingChallenges` holds each challenge in both forms. It calls
`embed_subring_positions` once per draw and exposes `canonical()` for `S` and
`ambient_a()` for the A ring. The prover builds it in its grinding preview
(`sample_terminal_fold_response`) and for the accepted response, and the
verifier in its replay. When the L2 filter is exhausted, the prover's
`first_jointly_accepted_nonce` counts a failed attempt and errors after
`FOLD_RESPONSE_ATTEMPTS`.

#### Planner and schedule

From this step the planner enumerates the `EvaluationTrace` terminal and one
packing terminal per production `s` that divides `d_A`. Packing work at a
state that allows a terminal seed has the purpose `TerminalAndFold`.

The terminal's L2 eligibility is the fold rule of the previous spec with the
level set to the number of nonterminal levels. The planner starts from a Linf
terminal seed with no setup prefix, which carries the production family at
`s`; an L2 group candidate is not a terminal seed, because
`TerminalFoldParams::try_from_expanded_group` rejects it as today. From the
seed the planner builds the L2 matrix with one group, one claim, one chunk,
and the direct norm proof shape. It adopts L2, with the L2 family at `s`,
when a guide names L2, or when no guide names a route and the L2 A rank is
strictly smaller than that Linf terminal's own A rank. The terminal's
comparator is therefore the production Linf terminal, as today.
`terminal_candidate_matches_guide` matches the guide's `opening_method`.
`ParentObservableKey` and `GrindingSuccessorKey::Terminal` gain the terminal
method, because it changes the terminal's source moment, challenge set bits,
grinding entries, and payload width.

`gen_schedule_artifacts` gains the option `--packing-only`. With it the
planner removes `EvaluationTrace` from the candidates of every fold and of
the terminal and changes nothing else. Its catalog is not checked in; it
supplies the `forced_packing_proof_bytes` that
[step 6 gates on](evaluation-trace-removal.md#the-step-6-gate). The catalog's
terminal record becomes `T[method,s,src,eor,input,dA,sec]`.

#### What each component does

- **Prover:** commits the terminal's source canonically, runs the collapse,
  sends `(B - 1) s` coordinates and the `e` digest, and folds the raw digit
  vectors with the embedded challenges.
- **Verifier:** reads the method from the schedule, replays the collapse,
  runs the four checks and both recoveries, and never reads a ring-valued
  opening multiplier.
- **Planner:** enumerates and prices the packing terminal, with the collapse
  message at `challenge_field_bytes` and the payload at `(B - 1) s`.
- **Schedule audit and loaders:** validate the method table above and the
  resolved challenge family.
- **Bytes and versions:** the [versions and tags](galois-collapse.md#versions)
  rise to 12, 10, and `v12`. The binary verifier view changes its magic from
  `AKSCVFY2` to `AKSCVFY3`, because `TerminalFoldParams` gains a field.

#### Security review

A maintainer security review must settle these before approval. The numbers
are those of the series.

- **13, terminal.** The clear checks 2 to 4 give the extraction equations and
  the collapse argument without a ring switch. Check 2 holds on the raw digit
  response, `A z = sum_i c_i(X^rho) t_i`, and `G z` enters check 3 only.
- **16, terminal recovery.** The unit check precedes either recovery. The
  last `t` block is recovered in the A ring with `c_(B-1)(X^rho)` and the
  last `e` block in `S` with `c_(B-1)`. Each is bound by its own digest: the
  `t` digest that the predecessor fold absorbed, and the terminal's `e`
  digest. The digest-collision term of
  [`specs/recompute-last-terminal-block.md`](recompute-last-terminal-block.md)
  covers both and is inherited unchanged.
- **19, terminal completeness.** Every single challenge of each permitted
  family is a unit in `S` and, embedded, in the A ring: the production shell
  of each admitted `s` on Linf, and the filtered shells `(31, 11)` at 64 and
  `(31, 0)` at 128 on L2. The filter-exhaustion behaviour is as stated: a
  failed nonce attempt for the prover, a rejection for the verifier, and no
  unfiltered draw.
- **18 and 20, for the terminal.** The authenticated schedule determines the
  terminal's opening method and challenge domain uniquely through the
  descriptor bytes, and the terminal's source is tensor exactly when the
  authenticated method is `EvaluationTrace` and `k > 1`. The other clauses of
  18 and 20 are in the [removal spec](evaluation-trace-removal.md#security-review).
- Item 17 of the [previous spec](packing-fold-l2-route.md#security-review)
  covers the terminal's L2 parameters.

### Alternatives Considered

- **A terminal that commits its partial openings.** The terminal exists to
  end the recursion with clear values. Committing would add a D matrix and a
  relation at the last level. Rejected.

## Documentation

Step 5 updates `book/src/how/verifying/terminal.md`,
`book/src/how/verification.md`, and
[`specs/recompute-last-terminal-block.md`](recompute-last-terminal-block.md),
which gains the second recovery.

## Execution

Step 5 is one PR after step 4: the method field, the terminal prover and
verifier, the planner's terminal candidates, `--packing-only`, the terminal
diagnostics fields, the versions and the new view magic, the regenerated
catalogs, and the `step5-` comparison and diagnostics report.

### Open points

- Nobody has checked that every single challenge of each permitted family is
  a unit in both rings (item 19). The spec defines no honest retry for a
  non-unit last challenge.
- The terminal identities are derived by hand. No script covers them, and no
  catalog terminal has more than one inner digit.
- Whether the planner can build a forced L2 packing terminal at each required
  pair on each profile is unchecked.
- Prover and verifier time of the packing terminal are not measured.
- No part has had a maintainer security review.

## References

- [`galois-collapse.md`](galois-collapse.md),
  [`packing-fold-l2-route.md`](packing-fold-l2-route.md), and
  [`evaluation-trace-removal.md`](evaluation-trace-removal.md): the other
  three specs of the series.
- [`specs/recompute-last-terminal-block.md`](recompute-last-terminal-block.md):
  the single recovery this step extends.
