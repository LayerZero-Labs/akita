# Verifier no-panic contract

Canonical narrative: [`book/src/how/verification.md`](../book/src/how/verification.md).
Agent hot-path summary: [`AGENTS.md`](../AGENTS.md).

Verifier-reachable execution is a **no-panic boundary**.
The verifier must reject malformed proofs, setups, schedules, public claims,
opening points, commitments, direct witnesses, and transcript inputs with an
error. Akita uses `AkitaError` or `SerializationError`. The standalone
Whiteout verifier and masking backend report failures through `ZkError`.
`InvalidProof` is for checks on proof bytes; statement, setup, and
internal-consistency failures use their own error variants.
`AkitaError` has one canonical definition in `akita-error`.

## In scope

- `akita-verifier`
- `akita-zk-verifier` and the verification entry points in `akita-zk`
- Public setup, proof types and completion arithmetic in `akita-zk-common`
- Verifier-reachable code in `akita-params` and `akita-types`, including SIS
  derivation and table materialization
- Verifier-reachable code in `akita-projection`, `akita-serialization`,
  `akita-algebra`, `akita-transcript`, and `akita-challenges`
- Verifier paths in `jolt-field`, `jolt-poly`, `jolt-sumcheck`, `jolt-transcript`, and `jolt-zk`
- `akita-config` policy validation and trusted artifact binding used by `batched_verify`
- `akita-schedules` trusted artifact decoding, row identity, row resolution,
  and canonical resolved-row audit paths

The verifier never invokes planner search. It accepts only an explicit
`OpeningScheduleSelection` that resolves in a caller supplied trusted catalog.
The catalog is setup or preprocessing input, never proof input. Before setup
access or transcript replay, Akita validates artifact identity and runtime
hooks, resolves the public row digest, compares every ordered public
`GroupCommitPhaseParams`, re-audits every A/B/D/recursive/terminal SIS matrix,
prices each shared A row for the schedule's response-chunk count, checks
challenge and full terminal L infinity or L2 cap geometry, and confirms the
schedule fits the setup field capacity. Private polynomial representations and
honest-prover witness models are not verifier inputs. A proof cannot supply
schedule bytes.

"Trusted" here is a statement about soundness, not about parsing. The catalog,
the verifier setup, and an optional terminal NTT cache are preprocessing. The
verifier assumes each was derived as claimed, and the deployment either
recomputes it or authenticates bytes that a party it trusts derived;
[`security-posture.md`](security-posture.md#verifier-preprocessing) states
the model. This contract still applies to their bytes: malformed
preprocessing is rejected with an error, never a panic.

The Whiteout standalone proof's Serde implementation assumes trusted
storage. Before allocating collections from untrusted bytes, a decoder must
enforce a separate byte budget and derive each length from the public
statement and setup.

## Clear openings

The accepted proof topology is structural: a root fold, zero or more recursive
folds, and one terminal cleartext witness. The proof carries no shape header.
The verifier derives every message count and length from the schedule, so a
proof with another topology either fails a message read during replay or
reaches the end with the grinding plan unfinished or bytes unread; the final
plan-completion and EOF check rejects the latter two. Every terminal uses
predecessor-bound inner `t` and the `consistency | A` relation. The root may be that predecessor;
there is no separate fallback proof form, final outer `u`, or terminal B/D
block to validate.

Transcript replay is also shape-bounded. Before decoding the headerless proof,
the verifier derives the canonical `GrindingPlan` and successor-aware fold
geometry from the validated public schedule and opening layout. That one
geometry determines each sumcheck round count, recursive opening layout, and
proof-stream byte bound. Nonzero grinding and fold-response nonces are
inline prover messages: canonical unsigned LEB128 in the proof string, one
little-endian `u64` word absorbed, at most 57 proof-of-work bits. Replay
rejects a wrong site or query kind, a noncanonical or overflowing encoding,
truncation, trailing bytes, incomplete plan consumption, and an out-of-range
nonce.

Each fold group's sparse challenges come from one squeezed message whose
length the verifier computes from the bound family and challenge count before
squeezing. Message length, pool size, binomial tables and decoding use checked
arithmetic and fallible allocation. A message whose operator-norm pool runs
out returns `AkitaError::InvalidProof` and poisons the verifier state.

Checked sparse-challenge advice is bounded before copying by a trusted byte
budget supplied to `install_checked_hints`. Duplicate sessions and malformed
frames reject before tape allocation; allocation failure returns `AkitaError`.
See [checked challenge advice](../book/src/how/verification.md#checked-challenge-advice)
for the caller contract and cleanup requirements.

## Standalone Whiteout openings

`verify_standalone_zk_opening` takes a decoded `StandaloneZkOpeningProof`.
Decoding it from untrusted bytes follows the Serde rule above.

The verifier must check that the prefix and residual setup agree on the
public setup seed and cut level. It checks the masked evaluation count and
compressed pad commitment length, replays the masked folds, and requires
exact consumption of the pads. It derives the residual relation and
commitment from that replay.

The verifier must also check the Sigma transcript and the completion proof,
including the two-group clear opening. It rejects unread prefix bytes with
`ZkError::TranscriptRejected`. Neither prefix replay nor the Sigma challenge
check alone establishes acceptance.

## Rules

1. Do not add verifier-reachable `panic!`, `assert!`, `assert_eq!`, `expect`, `unwrap`, `unreachable!`, unchecked indexing/slicing, overflow-prone shape arithmetic, or unbounded allocation unless an earlier verifier boundary has clearly validated the invariant.
2. Use `akita_error::checked` for reusable exact `usize` formulas. These functions return `Option`; map failure to the appropriate `AkitaError` at the protocol boundary. Direct standard library `checked_*` calls remain appropriate for a single local operation.
3. Do not replace exact size or index arithmetic with wrapping or saturating arithmetic. Those operations hide malformed geometry instead of rejecting it.
4. Prefer strengthening validation at deserialization, setup construction, schedule expansion, and verifier API entry points.
5. Keep hot verifier arithmetic paths fast: do not add slow fallback evaluators, compatibility shims, or repeated defensive checks inside tight loops when the invariant can be enforced once at the boundary.
6. Prover-only panics are acceptable for now if they are not reachable from verifier paths.

## Evidence

Standalone rejection cases cover malformed pad commitments, masked values,
trailing prefix bytes, and missing completion proof bytes in
[`standalone.rs`](../crates/akita-zk/tests/akita_zk_e2e/standalone.rs).

Historical audit checklist: [`docs/verifier-panic-audit.md`](verifier-panic-audit.md) (PR #81 snapshot; link, do not duplicate).
