# Spec: Per-proof Rice parameter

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

The terminal response `z` is sent in a Golomb-Rice code whose parameter is
fixed when the schedule is made, from a cap on the largest coordinate. The
shortest code for a proof depends on how its coordinates are spread, and on the
fp64 profile the scheduled parameter is one too low.

This spec lets the prover choose the parameter per proof. The `z` payload
starts with one header byte that holds the parameter, the parameter must lie in
a window of at most seven values around the scheduled one, and the verifier
accepts only the parameter that gives the shortest encoding. The encoding of
each `z` stays unique.

On eight measured proofs of `main`, the three fp64 payloads would be 218 to 265
B shorter and the five fp32 and fp128 payloads one byte longer. The catalog
estimate of every Euclidean-route row falls by 57 to 1,022 B on today's
schedules, and the 12 infinity-route rows grow by one byte. The change needs no
security review: the verifier checks the same bounds on the same decoded
vector. This is the second of six proof-size specs
([how they fit together](finer-sis-tables.md#how-the-six-specs-fit-together)).

## Intent

### Goal

Send each terminal `z` payload at the Rice parameter that makes it shortest,
within a window fixed by the schedule, and make the planner's estimate reflect
that choice.

### Invariants

- Each `z` that fits the byte budget has exactly one accepted byte string.
- A response that `main` admits is admitted here on the same schedule: the
  canonical encoding is never longer than the encoding at the scheduled
  parameter, and the budget grows by the header byte. The retry rate of the
  fold-response search therefore does not rise.
- The verifier checks the same coordinate cap or Euclidean bound on `z`.
- The window bounds the unary run of one coordinate, and the byte budget bounds
  the whole payload, so decoding work stays bounded.
- The verifier rejects a malformed payload with an error and does not panic.

### Non-Goals

- An arithmetic coder for `z`. After this change the Rice code is 168 to 342 B
  above the entropy that the response model predicts. A coder that collects that
  can follow as its own spec.
- A per-proof parameter for the carry payload of
  [truncated inner images](truncated-terminal-inner-images.md), which is under
  1 KB.
- A smaller response. That needs a different fold shape.

## Evaluation

### Acceptance Criteria

- [ ] A proof round trip passes on fp32, fp64 and fp128, and the `z` payload of
  each proof starts with its canonical parameter.
- [ ] The verifier rejects, without a panic: an empty payload, a parameter
  outside the window, a parameter in the window that is not canonical, a
  nonzero padding bit, and a trailing byte.
- [ ] A vector whose bit length ties between two parameters is accepted only
  with the smaller one.
- [ ] The schedule audit rejects a scheduled parameter above 61.
- [ ] An uncapped Euclidean-route terminal accepts the coordinate `-32,768` at
  every parameter. A terminal with cap `c` accepts `-c` and `c` and rejects
  `-c - 1` and `c + 1`.
- [ ] Over at least 20 proofs with distinct witness seeds per mode, on the five
  measured modes and `onehot_fp128`, no `z` payload is longer than its encoding
  at the scheduled parameter plus one byte. The PR reports the mean change per
  mode.
- [ ] The PR reports the estimate change of every row of the regenerated
  catalog next to the static figures below, and no row exceeds its byte limit
  ([No row gets longer](finer-sis-tables.md#no-row-gets-longer); the limit
  grows by the header byte in this PR).

### Testing Strategy

Unit tests cover the window at its ends (`k_s = 61`, and `k_s < 4`, where it is
cut at zero), the signed endpoints of both kinds of terminal, the zero vector
and the tie. A differential test checks the prover's one-pass bit count against
the encoder's output length at every parameter of the window. The profile
example gains a witness seed input; it uses one fixed seed today.

### Performance

*Static calculation on today's schedules* (the catalog at `72d0519a4`,
[`byte-quantities-output.txt`](evidence/tier1-proof-size-optimizations/byte-quantities-output.txt)).
The estimate of every Euclidean-route row falls, and the smallest estimate is
always at the scheduled parameter plus one:

| Profile | Euclidean-route rows | Change of `proof_bytes` | Mean | Median |
|---|---|---|---|---|
| fp32 | 15 | -57 to -378 B | -143 B | -57 B |
| fp64 | 18 | -900 to -1,022 B | -1,006 B | -1,022 B |
| fp128 | 81 | -480 to -651 B | -505 B | -504 B |

*Measured on eight proofs of `main`*, one per case with the profile example's
fixed seed
([`replan/rice-measured.txt`](evidence/tier1-proof-size-optimizations/replan/rice-measured.txt)).
Each `z` payload has 16,384 coordinates, a scheduled parameter of 8 and a
budget of 24,576 B. The dump records the byte length of each vector at every
parameter from 3 to 11, and the last two columns are read from those lengths.
No proof was made under the new format.

| Profile | Proofs | Payload on `main` | Shortest parameter | Change with the header |
|---|---|---|---|---|
| fp32 | 3 | 20,673 to 20,691 B | 8 | +1 B |
| fp64 | 3 | 22,088 to 22,190 B | 9 | -218, -260, -265 B |
| fp128 | 2 | 21,256 to 21,282 B | 8 | +1 B |

The planner prototype does not contain this change. The estimate enters the
planner's comparison between terminal shapes, so a regenerated catalog can
change schedules and not only byte counts. Prover and verifier each make one
extra pass of shifts and adds over `z`.

## Design

### Architecture

#### Wire format

```text
TerminalZPayload := [k: u8] || golomb_rice_encode_vec(z, k)
```

Let `k_s` be the scheduled parameter, `z_rice_low_bits` of
`TerminalResponseShape` (`crates/akita-params/src/layout/tail_segments.rs`).
The audit rejects `k_s > 61`; `main` allows up to 63, and `k_s + 2` must stay a
valid shift of a 64-bit word.

```text
k_hi         = k_s + 2
k_lo         = max(0, k_hi - 6)
bits(z, k)   = sum_i ( (zigzag(z_i) >> k) + 1 + k )      unpadded bits, checked sum
canonical(z) = the smallest k in [k_lo, k_hi] that minimizes bits(z, k)
```

The window has at most seven values and contains `k_s`. One function gives the
accepted coordinates and the largest unary quotient, and the prover's
admission, the encoder and the decoder all call it:

| Terminal | Accepted coordinates | Quotient cap at parameter `k` |
|---|---|---|
| scheduled coordinate cap `c` | `[-c, c]` | `(2 c) >> k` |
| no coordinate cap (Euclidean route) | `[-32,768, 32,767]` | `65535 >> k` |

The second row changes behaviour. On `main` the decoder of an uncapped terminal
(`decode_terminal_z_golomb_payload`,
`crates/akita-types/src/proof/tail_segments.rs`) uses `(2 * 32,767) >> k`. It
rejects `-32,768` at `k = 0` and accepts it at every larger parameter. With a
parameter that varies per proof, the accepted set must not depend on the
parameter, so the uncapped terminal accepts the whole 16-bit range at every
`k`. The check `||z||^2 <= S` bounds the response there.

#### Prover

The backend's admission of a terminal response (`admit_fold_response`,
`crates/akita-cpu-backend/src/opaque/fold.rs`) counts the bits of `z` at the
scheduled parameter today. It now counts them at every parameter of the window
in the same pass, takes the canonical one, and rejects the attempt when
`8 + bits(z, canonical(z))` exceeds eight times the budget. The encoder uses
the canonical parameter.

This admits every response that `main` admits and some that it rejects. On the
terminal of `fp32_dense_recursive` at 20 variables (8,192 coordinates,
`k_s = 8`, budget 12,288 B on `main`), the vector with every coordinate equal
to 512 takes 13,312 B at parameter 8 and 12,288 B at parameter 9. With the
header it is 12,289 B, exactly the new budget.

#### Verifier

1. Reject an empty payload. Read `k` and reject unless `k_lo <= k <= k_hi`.
2. Decode `z` at `k` with the quotient cap of the table and today's checks on
   the coordinate cap, the padding and trailing bytes.
3. Compute `bits(z, k')` for every `k'` of the window in one pass over `z`, and
   reject unless `k = canonical(z)`.

Step 3 makes the encoding unique. The rest of the terminal check reads the
decoded `z` and is unchanged.

#### Planner and bytes

The budget `z_payload_bytes` grows by one byte.

- *Parser maximum* (`expanded_schedule_proof_bound`) counts the budget and
  grows by one byte per terminal group.
- *Estimate* (catalog `proof_bytes`). Today a single-group Euclidean-route
  terminal is counted at `min(budget, E(N, S, k_s))` and every other terminal
  at the budget (`terminal_response_planner_bytes`,
  `crates/akita-params/src/layout/proof_size.rs`). The first case becomes

  ```text
  min( budget of main, min over k in [k_lo, k_hi] of E(N, S, k) ) + 1
  E(N, S, k) = floor( (N (k + 1) + ((2 isqrt(N S)) >> k) + 7) / 8 )
  ```

  with `N` coordinates and the scheduled bound `S` on `||z||^2`. `E`
  (`golomb_rice_l2_planner_payload_bytes`,
  `crates/akita-params/src/tail_golomb_rice_low_bits.rs`) is a Cauchy-Schwarz
  bound over all vectors with `||z||^2 <= S` and assumes no distribution.
  Every other terminal is counted at the new budget.
- *Measured size* is the header byte plus the canonical encoding.

`TerminalResponseShape::derive` keeps its signature, and the schedule stores
nothing new: the window is derived from the stored `z_rice_low_bits`.

The stored `z_payload_bytes` of every schedule grows by one, so the instance
descriptor bytes, the wire format, `PROTOCOL_VERSION` and the golden proof
digests change. No transcript position moves: the payload is absorbed at
`FoldSite::TerminalZPayload` as today, one byte longer at the front.

The change touches the Rice codec, the budget, the audit bound and the estimate
in `akita-params` (`golomb_rice.rs`, `layout/tail_segments.rs`,
`layout/proof_size.rs`), the decoder in `akita-types`
(`proof/tail_segments.rs`), the admission and encoding in `akita-cpu-backend`
(`opaque/fold.rs`), and the catalog in `akita-schedules`.

### Alternatives Considered

**A parameter derived from the response model, with no header.** The integer
rule `rice(ceil(3900 S / (4120 N)))` gives the model's best parameter on all
114 Euclidean-route terminals. It costs no byte and fixes the 18 fp64
terminals. It cannot follow a proof whose coordinates differ from the model.
The implementation PR counts, per mode, the proofs on which the canonical
parameter differs from the model's. If it differs on none, maintainers choose
in that PR between the header and this rule.

**Accept any parameter in the window.** It saves the verifier's extra pass and
gives each `z` up to seven accepted encodings.

## Documentation

`book/src/how/verifying/terminal.md` describes the header byte, the window and
the canonical check. `docs/verifier-contract.md` lists the new rejection cases.

## Execution

One PR to `main`, after [finer SIS tables](finer-sis-tables.md): the header,
the canonical check, the accepted range of the uncapped terminal, the estimate
and the regenerated catalog. The PR repeats the measurement on its own build
and records, for each proof, the unpadded bit count at every parameter of the
window, the schedule identity and that the proof verified.

### Open points

- No proof has been generated under the new format. The measured figures are
  lengths of vectors from proofs of `main`, whose challenges and responses
  differ from those of the new protocol version.
- The effect on a regenerated catalog is not measured. The static figures hold
  each schedule fixed.
- The eight measured proofs use one seed each and include no `onehot_fp128`
  case.
- Whether the header or the model-derived parameter ships is decided in the PR,
  from the measurement over distinct seeds.

## References

- [`specs/evidence/tier1-proof-size-optimizations/`](evidence/tier1-proof-size-optimizations/README.md):
  `byte_quantities.py` and its output (static figures),
  `replan/rice-measured.txt` (measured payloads), `rice_parameter_check.py`
  (the minimum over the window, and the model).
- [`specs/finer-sis-tables.md`](finer-sis-tables.md): landing order of the six
  specs and the rule that no catalog row gets longer.
- [`specs/recompute-last-terminal-block.md`](recompute-last-terminal-block.md):
  the terminal response this payload belongs to.
