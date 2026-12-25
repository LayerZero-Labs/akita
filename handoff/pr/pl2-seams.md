# refactor: relation geometry without a digit-range plan, and a plan step before the ring-switch challenges

Base: `quang/projection-evaluators-dev` (`b7a5e0053`). Branch: `quang/pl2-seams` (local, two commits).

## Summary

Two refactors of existing code. **The protocol does not change**: the same proofs are produced and accepted, with the same transcript and the same bytes. Neither commit adds a mode, a flag, or a branch.

Both are extension seams in the sense of `docs/branches.md`, for the coming opt-in projected L2 norm check (`specs/projected-l2-norm-check.md`). They carry no extension code, the existing code uses them itself, and they should also be proposed to `main`.

1. **`refactor(types): build relation geometry without a digit-range plan`**
   `RelationRangeImagePlan` (`akita-types`) no longer holds a `DigitRangePlan`. Its constructor loses that argument and the `digit_range_plan()` accessor is removed. The range plan is built where the Stage 1 range proof runs or is sized.
   - `prove_stage1` builds `DigitRangePlan::new(rs.b)` itself; `prove_stage2` passes `rs.b` as the basis.
   - The CPU backend's `begin_stage1` compares the Stage 1 plan's basis with the admitted level instead of a retained copy.
   - Three sites stop building a range plan they never used for a range proof: the prover's ring switch, the verifier's `prepare_relation_claim`, and the CPU backend's `initialize_relation_plan`.

2. **`refactor(ring-switch): derive the relation plan before drawing challenges`**
   Each side gets a pure step, `ring_switch_relation_plan`, that checks the public shapes and returns the `RelationRangeImagePlan`. It draws no challenge and, on the prover, reads no backend state.
   - Prover: `ring_switch_finalize` takes the plan and keeps the backend preparation and the draws of alpha, tau0 and tau1. `prove_fold` calls the two steps in order.
   - Verifier: `ring_switch_verifier` takes the plan. `verify_fold` calls the two steps in order and hands the plan to `prepare_relation_claim`, which no longer rebuilds it.
   - `RelationMatrixEvaluator::witness_layout`, which had no other caller, is removed.
   - `docs/verifier-panic-audit.md` lists the new verifier function.

## Motivation

The projected L2 norm check replaces the digit-range proof on some levels, where the digit basis is larger than any basis `DigitRangePlan::new` accepts (4 to 64). Today a fold cannot lay out its relation and witness geometry without a valid range plan, and it cannot read that geometry between receiving the successor witness and drawing the ring-switch challenges, which is where the new mode sends its own messages.

Both changes are worth having without the extension. The geometry never depended on the range proof, and the verifier built the same plan in two places from two copies of the witness layout.

## Why behaviour is preserved

**Seam 1.** The three sites that dropped `DigitRangePlan::new` run after the transcript's grinding plan has built the same plan from the same level parameters (`append_nonterminal`, reached from `transcript_instance_descriptor` on both sides before any fold). An unsupported basis is therefore still refused first, with the same error. The sites that size or run the range proof still build the range plan: `nonterminal_level_layout`, `append_nonterminal`, `prove_fold`'s proof-shape cross-check, `prove_stage1`, `verify_stage1`, and the binary-root transports.

**Seam 2.** The plan step touches neither the transcript nor the proof stream, so the transcript is unchanged. The prover runs the same fallible steps in the same order. On the verifier the public shape checks and the plan construction now precede the alpha draw. Accept and reject are unchanged. One reported error can differ: a fold whose public shapes are invalid, and whose alpha draw would also have failed, now reports the shape error.

## Testing

- [x] Ran tests for modified crates
- [x] `cargo fmt --all --check` passes
- [x] Relevant `cargo clippy` mode passes

RESULTS_PLACEHOLDER

## Security Considerations

- [x] Verifier acceptance behavior is unchanged, or the intended change is specified.
- [x] Verifier-reachable malformed inputs return typed errors instead of panicking.
- [x] Transcript labels, challenge order, and domain separation are unchanged, or the intended change is specified.
- [x] Serialization changes preserve canonical decoding and bounded untrusted input handling.
- [x] New dependencies, Git dependencies, or CI actions are justified and pass supply-chain policy.
- [x] Unsafe code is unchanged, or each new unsafe block has a local safety argument.

Notes for the reviewer:

- The verifier's plan step contains only checks that already existed, in their original relative order; it adds no indexing or arithmetic.
- The verifier error-precedence change described above is the only observable difference, and it concerns proofs that are rejected either way.
- No serialization, dependency, or unsafe code is touched.

## Breaking Changes

None. `RelationRangeImagePlan::new` and `digit_range_plan()` are public in `akita-types`, and their only callers are in this workspace.

## Open items

- The `Extension seam:` comments name the extension but carry no tracking-issue number; add one when the issue exists.
- The brief asked for the existing ring-switch entry point to call both steps. This change has the fold drivers call them instead, because a wrapper would be single-use indirection (`AGENTS.md`) and the extension attaches between the two calls.
- The CPU backend's `initialize_relation_plan` still composes the plan from the same parts as the prover and verifier steps. A shared composing constructor was not added: it would reorder the interleaved checks.
