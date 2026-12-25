# Handoff: pl2-seams

Worktree `/home/user/wt/pl2-seams`, branch `quang/pl2-seams`, base `b7a5e0053` (`origin/quang/projection-evaluators-dev` at the time). Local only: nothing pushed, no PR. Working tree clean. None of my processes is still running.

Task: two behaviour-preserving extension seams for the projected L2 norm check. No protocol change.

## Done

Two commits, both with the required trailer lines.

1. `b20d3c2c6` `refactor(types): build relation geometry without a digit-range plan`
   - `crates/akita-types/src/proof/relation_range_image.rs`: `RelationRangeImagePlan` drops its `DigitRangePlan` field, the constructor argument, and `digit_range_plan()`. Seam comment on the type.
   - `crates/akita-prover/src/protocol/prove/fold/sumcheck.rs`: `prove_stage1` builds `DigitRangePlan::new(rs.b)?`; `prove_stage2` passes `rs.b`.
   - `crates/akita-cpu-backend/src/opaque/mod.rs` (`begin_stage1`): compares the Stage 1 plan's `log_basis` with the admitted level's.
   - Dropped the unused range-plan construction in the prover ring switch, the verifier `prepare_relation_claim`, and `crates/akita-cpu-backend/src/opaque/recursive/witness/handles_and_relation.rs` (`initialize_relation_plan`).
   - Test fixtures in `akita-types`, `akita-cpu-backend`, `akita-verifier` updated for the new constructor.
   - Left on `DigitRangePlan` on purpose (they size or run the range proof): `nonterminal_level_layout`, `append_nonterminal`, `prove_fold`'s proof-shape cross-check, `verify_stage1`, binary-root sites.

2. `b6f76da25` `refactor(ring-switch): derive the relation plan before drawing challenges`
   - `crates/akita-prover/src/protocol/ring_switch.rs`: new pure `ring_switch_relation_plan`; `ring_switch_finalize` takes `&RelationRangeImagePlan`; `RingSwitchFinalization` loses `relation_plan`. `prove_fold` (`prove/fold/mod.rs`) calls plan step, then `ring_switch_finalize`.
   - `crates/akita-verifier/src/stages/ring_switch.rs`: new pure `ring_switch_relation_plan`; `ring_switch_verifier` takes the plan. `verify_fold` (`fold/mod.rs`) calls both, then passes the plan to `prepare_relation_claim` (`stages/relation_claim.rs`), which no longer builds it.
   - Removed unused `RelationMatrixEvaluator::witness_layout`. `docs/verifier-panic-audit.md` updated.

Seam comments say `Extension seam: projected L2 norm check.` (renamed as instructed; the old name appears nowhere).

## Verified

All at head `b6f76da25`, run from the worktree with `CARGO_TARGET_DIR=/home/user/akita/target-pl2-seams CARGO_BUILD_JOBS=2`. Logs: `/tmp/claude-0/s/069108245065/scratchpad/pl2-seams-logs/` (`results.txt` plus one log per stage).

| Command | Result |
|---|---|
| `cargo fmt --all --check` | pass |
| `cargo clippy --all --all-targets --release --no-default-features --features parallel,disk-persistence,transcript-keccak -- -D warnings` | exit 0 |
| `cargo clippy --all --all-targets --release --no-default-features --features transcript-keccak -- -D warnings` | exit 0 |
| `cargo clippy -p akita-pcs --all-targets --release --no-default-features --features parallel,response-model-diagnostics,transcript-keccak -- -D warnings` | exit 0 |
| `cargo clippy --all --all-targets --release --no-default-features --features parallel,disk-persistence,transcript-keccak,dev-protocol -- -D warnings` | exit 0 |
| `cargo clippy -p akita-types -p akita-cpu-backend -p akita-params -p akita-planner --all-targets --no-default-features --features binary,transcript-keccak -- -D warnings` | exit 0 |
| `RUSTDOCFLAGS=-Dwarnings cargo doc -q --release --no-deps --no-default-features --features parallel,disk-persistence,transcript-keccak` | exit 0 |
| `cargo test --release -p akita-params --lib` | 310 passed, 0 failed |
| `cargo test --release -p akita-config --lib` | 22 passed, 0 failed |

On the pre-rename head `25a401185` (differs only in three comment lines) these also passed: `scripts/check-rust-file-lines.sh --no-baseline`, `scripts/check-crate-deps.sh` for the four touched crates, `./scripts/check-doc-guardrails.sh` (mdbook step skipped, not installed). Not re-run after the rename.

## Not verified

No test of a touched crate and no end-to-end test has executed. Every attempt ended with rustc killed by the memory cgroup (`signal: 9`), not with a compile error:

- `cargo test --release -p akita-types -p akita-prover -p akita-verifier -p akita-cpu-backend --lib` — killed compiling the `akita-cpu-backend` lib test.
- `cargo test --release -p akita-pcs --test integration golden_proof_digests` — killed compiling `integration` twice, the second time with one build job. That rustc reaches about 9 to 10 GB.
- `cargo test --release -p akita-pcs --test binary_end_to_end --no-default-features --features parallel,binary,transcript-keccak` — killed compiling.
- `cargo test --release -p akita-pcs --test integration proof_stream_smoke::dense_fp128_roundtrip` — stopped at handoff, never ran.

So the claim "proof bytes unchanged" rests on code reading and clippy, not on a run.

## Known problems and open questions

- Memory: the box has 16 GB shared by all agents and no swap. The `integration` test binary alone needs about 10 GB to compile in release.
- The shared target directory `/home/user/akita/target` gives wrong results across worktrees (false passes and false failures). Use the private one.
- Seam comments carry no tracking-issue number (`gh issue list` was refused in my session).
- Deviation from the brief: no wrapper entry point calls both ring-switch steps; `prove_fold` and `verify_fold` call them in order. A wrapper would be single-use indirection under `AGENTS.md`. Trivial to add if the lead wants it.
- Verifier error precedence: shape checks and plan construction now precede the alpha draw. Accept and reject are unchanged; a fold with invalid public shapes whose alpha draw would also fail now reports the shape error.
- A pre-existing vacuous check (`num_polys != num_claims`) in the verifier plan step was left as it was.
- The prover's `ring_switch_finalize` tracing span no longer covers the pure plan step.
- taplo, typos, mdbook and cargo-machete are not installed, so those CI checks did not run.

## Next steps

1. Do not rebase; the lead will. After the rebase, re-run fmt and the five clippy modes.
2. When memory is free (no other agent building), from the worktree with the private target directory and `CARGO_BUILD_JOBS=1`, run in this order, one at a time:
   1. `cargo test --release -p akita-pcs --test integration golden_proof_digests` — the key evidence; must pass with the table unchanged.
   2. `cargo test --release -p akita-pcs --test integration proof_stream_smoke::dense_fp128_roundtrip` — same binary; prove and verify on a row with selective-L2 folds.
   3. The four-crate `--lib` unit tests. If release still runs out of memory, run one crate at a time, or in the dev profile.
   4. The `binary_end_to_end` test (CI command above), or one fast test from it such as `binary_and_ordinary_groups_share_one_opening`.
3. Fill the Testing section of `/tmp/claude-0/s/069108245065/scratchpad/pr/pl2-seams.md` (marked incomplete at the top) and add the issue number to the seam comments.
4. Runner script, reusable: `/tmp/claude-0/s/069108245065/scratchpad/pl2-seams-logs/run3.sh <stage>...` (stages: `clippy1`..`clippy5`, `doc`, `unit`, `params`, `config`, `golden`, `roundtrip`, `binary`).
5. Delete `/home/user/akita/target-pl2-seams` (2.4 GB) when the branch is finished.
