## Summary

Syncs `main` into `dev` as described in `docs/branches.md` ("Sync `main` into `dev`"). `main` brings two commits that `dev` lacks:

- #518: the `akita-projection` crate (projection plans and shape selection).
- #374: golden commitment and proof digests for five clear catalog rows.

Two conflicts, both resolved by keeping both sides:

- `.github/workflows/portability.yml`: `dev`'s SHA3 setup steps and `main`'s NEON projection step.
- `crates/akita-pcs/tests/integration.rs`: `main`'s `golden_proof_digests` module beside `dev`'s `live_prefix_two_group` and `ordinary_grouped_root_bytes`.

**Merge this pull request with "Create a merge commit", not a squash**, so that `main` becomes an ancestor of `dev`.

One follow-up commit reattaches `dev` to a change from `main`: #518 gave `scripts/check-crate-deps.sh` a no-argument mode that runs "every built-in dependency policy" over `main`'s twelve crates. `dev` has three more policies (`akita-metal`, `akita-zk-verifier`, `akita-zk-prover`); they are now in that mode too. CI already named all fifteen crates, so only bare local runs were affected.

`golden_proof_digests` is deliberately not gated on `dev-protocol`, unlike `dev`'s other byte-pinned modules: the dev protocol currently equals the current protocol, and the test will say so when that stops being true.

## Motivation

`dev` is two merges behind `main`. The projected L2 norm check extension (spec to follow) builds on `akita-projection`, and the golden digests give `dev` its first check against digests pinned on `main` (extension contract, rule 1).

## Testing

- [x] Ran tests for modified crates
- [x] `cargo fmt --all --check` passes
- [x] Relevant `cargo clippy` mode passes

On the merge commit `4fbd2e16b`, from a clean target directory (the last bullet ran on the follow-up commit `767b31fc1`, which is what adds the three policies):

- `cargo test --locked -p akita-pcs --test integration golden_proof_digests`: 1 passed, 0 failed (default features, test profile). With no extension selected, `dev` reproduces `main`'s pinned commitment and proof digests for the five rows. `dev`'s own `ordinary_grouped_root_proof_bytes_are_pinned` passes in the same binary.
- `cargo test --locked --release -p akita-projection --lib`, with and without `--features parallel`: 24 passed, 1 ignored.
- `git diff --name-only --diff-filter=MDR origin/main -- artifacts/schedules/` prints nothing (rule 6). `cargo metadata --locked` succeeds; the only `Cargo.lock` change is the `akita-projection` entry.
- The merge adds nothing beyond its parents: `git diff 4fbd2e16b^1 4fbd2e16b` equals `main`'s own delta since the previous merge base, and `git show --remerge-diff` shows only the two resolutions above.
- `scripts/check-crate-deps.sh` with no argument: all fifteen policies pass.

Not covered by pull-request CI: the `Test` and `Test dev protocol` jobs are skipped without the `run-full-tests` label, so the golden test in CI's own profile, and with `dev-protocol` on, first runs in the nightly.

## Security Considerations

- [x] Verifier acceptance behavior is unchanged, or the intended change is specified.
- [x] Verifier-reachable malformed inputs return typed errors instead of panicking.
- [x] Transcript labels, challenge order, and domain separation are unchanged, or the intended change is specified.
- [x] Serialization changes preserve canonical decoding and bounded untrusted input handling.
- [x] New dependencies, Git dependencies, or CI actions are justified and pass supply-chain policy.
- [x] Unsafe code is unchanged, or each new unsafe block has a local safety argument.

No protocol code changes beyond what `main` already carries.

## Breaking Changes

None

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_014QLEQRJLHauGrR8xoW7WWF
