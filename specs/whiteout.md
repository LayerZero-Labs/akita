# Whiteout openings in Akita

| Field | Value |
|---|---|
| Author(s) | Quang Dao (implementation), Codex (specification) |
| Created | 2026-12-21 |
| Status | proposed |
| PR | [#496](https://github.com/LayerZero-Labs/akita/pull/496) |
| Supersedes | |
| Superseded-by | |
| Book-chapter | how/verification.md |

## Summary

Whiteout lets a prover open committed polynomials while keeping their evaluations
and the intermediate fold witnesses private. The verifier replays masked folds,
collects the equations that it cannot check in the clear, then checks them
through a Gaussian response and a single clear Akita opening of two groups.

This proposal covers the [reference implementation](https://github.com/LayerZero-Labs/akita/tree/5658dae258a29b1d407a54559b15ae7ae068dc04)
in seven review steps. A8 defines the parameters. Only A14 exposes the complete
opening through `akita-zk`.

## Intent

### Goal

Given a public domain, setup, schedule selection, ordered commitments and
points, basis, polynomial count and pad layout, verify a
`StandaloneZkOpeningProof`. The verifier uses the masked claims in the proof.
It does not compare them with clear evaluation values in the batch statement.
An enclosing protocol must supply any additional equations on those values.

### Invariants

- Both parties derive the same pad order, response bounds and residual
  evaluation point from public inputs and transcript challenges.
- Every masked check becomes either a public check during replay or a residual
  equation. Neither prefix replay nor challenge verification accepts an opening.
- A clear schedule draws no hiding coins. Its commitment, transcript and
  proof bytes stay unchanged.

### Non-goals

This spec excludes VM stage ordering, application retry limits, alternative
salt policies and new compute backends. The prover uses secret-dependent
operations. Buffer wiping and sampler timing tests give no whole-prover
constant-time guarantee.

## Design

### A8. Configuration and response sizing

In `akita-params`, construction and deserialization both use
`AkitaZkConfig::new`. A valid triple still needs an admissible schedule and
a feasible response plan.

| Parameter | Accepted values | Default |
|---|---|---|
| Last masked level k | 2 through 7 inclusive | 3 |
| Response digits D for rank selection | 7 or 8 | 7 |
| Residual ring dimension d | 128, 256 or 512 | 128 |

| Base modulus | Claim field | Extra pad rows | Compressed payload in base coefficients |
|---|---|---:|---:|
| Q128Offset6A23801F | Base | 1 | 16 |
| Q64Offset59 | Quadratic extension | 2 | 32 |

For an image of rank r in dimension d, let h count extra rows whose
stride-zero components need hiding. Each contributes 64 base coefficients.
With b bits per balanced digit, `blinding_cols_for` returns the least whole
number of columns satisfying

```text
columns × d × b ≥ (r × d + 64 × h) × ceil(log2 q) + 2 × 128 + 8.
```

Use `HiddenRows::None` for ordinary images. Replace the old unit variant
with `StrideZero(1)` or `StrideZero(2)` for the pad image, as above.
Require a positive stride-row count and d ≥ 64 for these rows. For either
image require a power-of-two d, b in 1 through 8 and
`(a × (2^b − 1)²)^(a/2) < q`, with a = 2 for Q64 and 16 for Q128.
Reject arithmetic overflow.

**Schedule search.** Before the pad layout is known,
`residual_sigma_binding_min_rank` uses the following floors for each matrix
width, with a minimum rank of two. A collision bucket covers every response
in its range. The floor is only a starting point: setup certifies the
committed ranks against the actual collision bound (see the response
planner below). When that certification fails, setup calls
`AkitaZkConfig::check_residual_response` to report whether the response left
the range that the floor covers.

| Profile | Source of the floor | Responses covered |
|---|---|---|
| Q64, either D | Squared Euclidean collision bucket `2^71` | Signed 19-bit coefficients, N ≤ 2^20 |
| Q128, D = 7, d = 128 or 256 | Squared Euclidean collision bucket `2^80` | Signed 20-bit coefficients, N ≤ 2^27 |
| Other supported Q128 cases | Generated coefficient-bound table for D | Any |

The Q128 tables use the exact modulus and the local-minimum profile.
The reference radius is `8 × 53 × 8 × (16^D − 1) / 15`. D selects a
schedule floor. The clear response width depends on the actual layout.

**Fixed layout.** Once the cut and pad counts are known,
`AkitaZkL2Plan::select_for_residual` sizes the response in base coordinates.
Let W count witness digits before final block padding, T count all outer
gadget digits, P count pads, O count operand pads and R count residual
and pad blinding digits. Here the pad and residual rings both have dimension d.
Let w and t be the respective witness and outer digit magnitude bounds,
each in 1 through 127.

```text
B² = W × w² + T × t² + (R + 32 × (P + 63)) × 8²
N  = padded witness length + T + R + d × ceil(32 × (P − O) / d)
     + 64 × 32 × (O + 1)
σ  = ceil(sqrt(16 × B²))
H  = σ² × (N + 2 × floor(sqrt(89 × N)) + 180)
β  = ceil(sqrt(σ² × 355 × (41 + ceil(log2 N)) / 256))
```

Each pad uses 32 radix-16 digits across its base components. Only the
constant coefficient of each operand polynomial can contribute to B².
The mask has 63 potentially nonzero coefficients. All 64 positions,
including forced zeros, and all alignment padding count toward N and
receive Gaussian starts. The prover never sizes σ from observed digits.

Require `1 ≤ N ≤ 2^27`, `4 ≤ σ < 2^20`, `H < q` and `β < 2^31`.
Use the current Euclidean Module-SIS table at squared collision bound
`(8 × 192)² × H`, where 192 is the lift operator norm bound. Recompute
blinding columns, dimensions, bounds and ranks until all three ranks
stabilize. Reject after 16 iterations, on missing table coverage, or if the
residual inner or outer rank would have to change. When the residual ranks
fail, the error names the schedule floor's range if the response is outside
it. Select a certified
projection covering N with the default 40-bit honest-abort target.
The general planner can search dimensions 256 and 512 when unspecified.
A fixed residual uses its committed dimension.

### A9. Schedule admission

`akita-planner` and `akita-schedules` use `ZkOpeningSchedule::admit`.
Bind the configuration in the schedule descriptor. Require nonempty,
canonically ordered groups and a recursive fold at k + 1. Forbid setup
prefixes at levels 0, k and k + 1.

- Mask levels 0 through k, including both endpoints. Cut 3 masks four
  levels. Require the infinity-norm route, quotient relation, radix-8
  opening, one witness chunk and coefficient packing for extension claims.
  Size each group's fold digits for the 136-bit one-shot target with
  `(k + 1) × witness groups at this level` responses. Exclude the public
  setup prefix from that count. Use zero fold-response nonce bits.
- Give every witness group's outer B slices and each masked level's
  evaluation image D exactly the derived hiding columns. Public setup
  groups have none.
- At k + 1 require equal inner and outer dimensions d, one inner digit
  plane covering the cut output, one raw outer slice, radix-16 opening,
  residual B randomness and no evaluation randomness. Check both rank
  floors. Later levels have no hiding columns.

Catalog rows may share a lookup key across distinct cuts. Reject duplicate
key and cut pairs. Set `FoldSchedule.zk` to `None` for clear literals.
Regenerate raw binary serde caches and verifier views for the added
schedule and blinding fields. Check the clear JSON omission rules
independently: clear JSON rows keep their bytes, while every postcard
encoding, including the `AKSCVFY3` verifier view, carries the new fields.

### A10. Private commitments

The CPU backend draws fresh private digits per hiding slice. Keep source
digits, opening handles, successor witnesses and exported
`HidingRandomness` secret. To reopen an existing commitment, supply the
original source, setup, profile and authenticated commitment to
`recommit_hiding`. It replays the randomness once per call and checks
equality before returning a handle. Never reuse those coins on another
source. Redact secret values from diagnostics and wipe owned secret
buffers on release, including error paths.

### A11. Masked transcript through the cut

1. Count private exchanges and derive the auxiliary slots and ordered
   product operands from the stage checks. Counting yields a layout only.
   Before replay, bind the 32-byte run salt and compressed pad commitment,
   then the masked evaluations in group order, one pad per evaluation.
2. Replay ordinary fold sites on the masked channel. For each private
   message `m + p`, subtract the corresponding symbolic pad to obtain an
   affine claim. Statement claims can reference only previously consumed
   pads. Keep private exchanges within the base slots. Check public setup
   contributions directly and reject an incoming accumulated setup batch.
3. Reconstruct omitted sumcheck coefficients from the running claims.
   Record each Stage 1 range leaf and Stage 2 oracle check in order.
   Send raw successor images before the cut. At the cut, compress the raw
   residual image with the response compression chain. Stop after Stage 2.
4. Absorb the masked auxiliary block and require exact slot consumption.
   Convert the recorded checks to product and affine rows. Append the
   equality between the cut's masked Stage 2 claim after pad subtraction
   and `Witness(0)`, the committed residual witness evaluated at the Stage 2
   point in high-to-low order with leading zero extension.

The prover exports the matching witness and commitment material together
and checks the commitment and point against its own replay.
For received proofs the verifier recomputes Stage 2 weights. Only the local
prover may reuse its folded weights.

### A12. Public setup and remaining equations

`akita-zk-common` defines the proof types and shared equations. Match the
prefix and residual setup seeds and cuts. Matrix views start at offset zero
in one expanded public stream. Require the maximum of their required
lengths. Recheck the caps, projection, actual widths and certified ranks
for the pad matrix and both residual matrices. Apply each segment's own
ring dimension, including when the pad and residual dimensions differ.

For catalog use, decode the canonical `AKZKMD03` manifest against the
expected epoch, policy, seed, matrix map, field and configuration.
The default cut may differ if the selected row supplies the requested cut.
The caller checks opening and completion catalog digests and selects a
tail by opening row digest and pad layout digest, including operand order.
Require strictly increasing keys, valid lengths and no trailing bytes.
Match both domain sizes, required stream length and tail digest. The digest
includes the plan and any offloaded completion selection and prefix length.
Opening-root offload and completion offload are independent choices.

### A13. Response and challenge replay

The prover and verifier in `akita-zk-prover` and `akita-zk-verifier`
continue on the same checked transcript. Append the setup seed, σ as a
little-endian u64, pad payload and, when present, residual payload and
evaluation point. Pad-only proofs omit the residual terms. Append
`akita/zk-sigma/v4`. Derive ℓ with `compute_aggregation_ell`, check
`floor(log2 ℓ) + 1` bits of public work and draw ℓ challenges ρ. Weight
each row by the product of the challenges at the set bits of its label.
Label product rows from 1, then affine rows, then reserve 64-aligned
blocks for operand scalarity checks. Each left product operand must be
a masked slot in the ordered operand list. Compile these constraints
into a quadratic Q over the claim field modulo `X^64 + 1`.

The private vector s concatenates the padded witness, outer digits,
residual randomness and pad segment. For each attempt the prover samples
a start lift c₀ and Gaussian vector z₀, sets `y = z₀ − c₀s`, and commits
to the binary encoding of the first message. It contains the linear
opening map on y and three coefficients satisfying

```text
L(z) + Q(c, z) = e₀ + c e₁ + c² e₂,    z = y + c s.
```

L acts on pad blinding digits. The constant coefficient of e₂ must vanish.
The prover tests the compressed first-message commitment and a fresh
32-byte nonce with a non-mutating transcript oracle. Take the first of at
most 256 trials with low bit zero in byte 0 of the 24-byte challenge.
Bytes 8 through 23 encode 64 two-bit residues, least significant first.

Transport makes all 64 moves, even after a failed move. For the resulting
shift t, set `c = c₀ + t` and `z = z₀ + t s`. Require
successful transport, an admissible lift, squared norm at most H and
coordinate magnitudes at most β. Wipe rejected attempts without appending
them. Only for the accepted attempt, absorb the commitment and nonce,
draw the challenge and append the 32-byte lift. The verifier repeats the
work check and reconstructs each coefficient as `residue + 4 × (nibble − 8)`,
low nibble first. Check magnitudes at most 31 and the conservative
fixed-point operator norm test at 192.

Nonce exhaustion is fatal. Only `FoldOverflow` and `AttemptsExhausted`
permit restarting the whole proof with fresh coins. An Akita run allows
at most 32 response attempts and never retries a masked fold in place.

### A14. Clear completion and acceptance

1. Absorb the commitment digests for z and the auxiliary vector, in that
   order, before deriving the 32-byte projection seed. Commit z directly
   with a signed width covering β. The auxiliary entries in `{-1, 0}`
   encode the first message, the 63-coefficient quotient from dividing
   the weighted product sum by `X^64 + 1` and the compression witnesses
   in residual, pad, first-message order.
2. Absorb the packed projection and squared norm. Check exact byte length,
   zero trailing bits, coordinate and group norm caps and the bound H.
   Draw the evaluation challenge α after 7 bits of public work. Require
   a degree-two product sumcheck exactly when product pairs exist, with
   at most 1,024 pairs. Bind both terminal values and check their product.
3. Draw the following batches in order, checking the indicated work bits
   before each draw. Use λ (1), then η with group and padding challenges
   (6), auxiliary point (5), then linear and binary weights (2).
   In both sumchecks absorb each round polynomial, check 2 work bits and
   draw the round challenge.
4. Replay the degree-three fused sumcheck for the larger log domain size,
   at most 27 rounds. Check the squared norm, projection, linear opening
   and compression equations, quadratic identity at α, zero padding and
   auxiliary bit constraints together. Absorb both terminal evaluations
   and check the terminal identity at the corresponding challenge prefixes.
5. Derive a 32-byte session tag and verify both evaluations in one clear
   Akita batch. In direct mode evaluate the matrix terms locally. In
   offload mode decode two canonical answers and include their setup
   queries in that same opening under the pinned selection. Reject mode,
   prefix or profile mismatches.

`akita-zk` exposes `prove_standalone_zk_opening` with the `prover` feature.
`verify_standalone_zk_opening` accepts only after completion succeeds and
the prefix byte stream is exhausted. Reject malformed input with typed
errors (`AkitaError` or `SerializationError`, surfaced through `ZkError`
at the masking boundary). The 4 MiB manifest limit does not bound the
standalone serde proof. Callers must enforce trusted byte and collection
limits before allocating from untrusted lengths.

### Alternatives considered

Using the schedule floor alone would skip the contribution of the pads
to the final collision bound. Choosing a larger rank at setup would change
an existing commitment. Rejecting an inadequate layout preserves both
the bound and the commitment. Likewise, drawing the projection seed
before committing both groups would let the prover choose the response
after seeing the projection.

## Evaluation

### Acceptance criteria and tests

- [ ] A8. Test constructor and decoder boundaries, both field profiles,
  rounding, the extra hidden row, fixed-layout padding and missing table
  entries. Compare the runtime constants with the reference revision and
  reproduce the transport tables below.
- [ ] A9. Regenerate schedules. Compare planner and verifier admission at
  each cut, including duplicate keys, short ranks and incorrect blinding.
  Compare clear fixtures in both verification directions.
- [ ] A10–A11. Check fresh commitments and authenticated replay, mismatched
  handles, secret cleanup and clear allocation counts. Compare counting
  and replay slots, rows and points. Reject crossed slots and wrong cuts.
- [ ] A12–A13. Reject short streams, altered policy or layout, bad lifts
  and failed work. Compare both profiles with transport vectors. Check
  transcript equality with fixed coins and after rejected attempts.
- [ ] A14. Run the `akita-zk` suites `engine` and `akita_zk_e2e` in release
  mode, including fresh coins, pad-only, Falcon, mixed dimensions and
  both completion modes. Reject changed matrix answers, commitments,
  projections, rounds, truncated proofs and trailing bytes. Independently
  trace acceptance from the external proof through the clear verifier.

Compare the transport constants with the runtime tables from the repository root.

```sh
python3 scripts/transport_constants.py | cmp - crates/akita-params/src/zk/transport/tables.rs
```

### Performance

Report setup, proving, verification and proof bytes separately. Compare
direct and offloaded completion on identical inputs, compiler, CPU and thread
count. Record response attempts. Require unchanged clear proof sizes. The
paper reference branch `whiteout/e2e` keeps the `standalone_bench` example
that reports these numbers.

## Documentation

Fold the admission rules into [configuration](../book/src/how/configuration.md),
the challenge order into [transcript](../book/src/how/transcript.md) and the
acceptance boundary into [verification](../book/src/how/verification.md).
Update the [verifier contract](../docs/verifier-contract.md) with the proof
decoding boundary and follow the [spec lifecycle](PRUNING.md).
