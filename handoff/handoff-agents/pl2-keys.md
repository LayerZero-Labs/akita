# Handoff: `quang/pl2-euclidean-outer-keys` (seam S5)

Worktree `/home/user/wt/pl2-keys`, based on `origin/quang/projection-evaluators-dev` (`b7a5e0053`). Clean tree, nothing pushed, no PR. Do not rebase (the lead will).
Target directory: `CARGO_TARGET_DIR=/home/user/targets/pl2-keys`, always with `-j 2`. No process of mine is still running.

## Done (two local commits)

1. `f011f5f65 refactor(params): read B and D coefficient-L∞ keys through fallible accessors` (57 files)
   - `sis_table_key()` on a B or D matrix returns `Result<SisTableKey, AkitaError>`; total `security_key()` returns a one-variant key enum.
   - Production sites gain `?`, test sites `.unwrap()`. The two identical B and D occurrence builders became one generic `keyed_occurrence`.
2. `4ab9651c4 refactor(params): price B and D keys through one collision_bound owner` (50 files)
   - New `crates/akita-params/src/layout/segment_bound.rs`: `SegmentBound { DigitRange { log_basis: u32 } }`.
   - `crates/akita-params/src/sis/norm_bound.rs`: `ScheduleSisBound` (moved here, both export paths kept) with `covers()`; `collision_bound(SegmentBound) -> Option<ScheduleSisBound>`; `rounded_up_collision_bound(policy, profile, role, ring_dimension, SegmentBound)` replaces `rounded_up_collision_inf_norm` (deleted).
   - `crates/akita-params/src/sis/ajtai_key.rs`: `LinfCommitMatrix<R: LinfMatrixRole>` renamed `CommitMatrix<R: MatrixRole>`; key enum `SisKey { Linf(SisTableKey) }` with `priced_bound()`; `coeff_linf_bound()` on B and D deleted. The stored field is still `sis_table_key: SisTableKey` with derived serde.
   - Moved onto it: `akita-schedules/src/audit.rs` (new `audit_price`, three sites), `akita-params/src/layout/params/precommitted.rs` (two), `akita-planner/src/planner.rs` (one), the key-building sites `akita-planner/src/schedule_params/candidate.rs` and `akita-schedules/src/candidate.rs` (destructure `ScheduleSisBound::Linf`), `sis_occurrences.rs`, `akita-types/src/proof/commitment/wire.rs`.
   - The audit error for an underpriced B or D key now reads `declared collision bound Linf(3) is below required bound Linf(7)`; four assertions in `akita-config/tests/committed_b_scanning_bound.rs` follow.

## Verified (at `4ab9651c4`, private target, `-j 2`)

- `cargo fmt --all --check`: pass.
- All six CI clippy modes: pass. The exact commands are in `/tmp/claude-0/s/069108245065/scratchpad/pl2k/run_checks.sh`, the log in `/tmp/claude-0/s/069108245065/scratchpad/pl2k/checks.log`.
- Tests, `cargo test -j 2 --release`: `-p akita-params` 312+3 passed; `-p akita-schedules` 19; `-p akita-sis-estimator --lib` 83; `-p akita-config --test trusted_schedule_artifact` 26; `-p akita-config --test committed_b_scanning_bound` 4; `-p akita-types` 389+2; `-p akita-planner` 93; `-p akita-verifier --lib` 125. Log: `/tmp/claude-0/s/069108245065/scratchpad/pl2k/tests.log`.
- `scripts/check-rust-file-lines.sh --no-baseline` and `scripts/check-doc-guardrails.sh`: pass.
- `git diff --name-only origin/main -- artifacts/schedules/`: empty. No dependency changed, so `scripts/check-crate-deps.sh` was not run.

## Not verified

- **Schedule artifact regeneration** (CI job `test-schedule-artifact-drift`). Stopped unfinished after about 30 minutes at "prepared ... 18/23"; no artifact was written. Script: `/tmp/claude-0/s/069108245065/scratchpad/pl2k/run_final.sh` (regeneration into the scratchpad, `diff -ru`, then golden digests).
- **`cargo test --release -p akita-pcs --test integration golden_proof_digests`**: not run.
- Test suites of `akita-cpu-backend`, `akita-prover`, `akita-pcs` (only test call sites changed there; all compile under clippy `--all-targets`).
- `cargo run --release -p akita-planner --features catalog-security --example catalog_security -- --check` (estimator over the catalog): not run.
- `taplo`, `typos`, `cargo machete`: not run (no TOML changed).

## Decisions and disagreements with `21-architecture.md`

- **L2 arms are not in this seam.** `docs/branches.md`, "Land seams on `main` first", step 1: a seam pull request includes no extension code. `SegmentBound::L2Squared`, the `4·cap` arm of `collision_bound`, and `SisKey::L2` arrive with their first user (E1). `NegativeBinary` and `Unbounded` are also left out: no caller.
- **`collision_bound` prices B and D only**, with no role or family parameter. A's digit-range price is `balanced_digit_interval_diameter(log_basis, fold digits) · chunks` times the weak-binding factor (`rounded_up_role_a_inf_norm`); it is not a function of a per-coefficient bound and a family. Routing A through it needs a richer bound type or changes A buckets.
- **`DigitRange { log_basis }`, not `DigitRange(DigitRangePlan)`.** `DigitRangePlan::new` accepts bases 4 to 64 only; B is also priced at a frozen group's own outer basis (`precommitted.rs`), and planner candidates are priced before a plan exists.
- **Estimator not moved onto proved bounds.** It reports the stored key's price. Deriving a segment's bound from a level needs `FoldProofShape` (S3). The choice "outer digits are bounded by the opening basis" is still a `SegmentBound` literal at each pricing site. The design's claim that B's bound had two formula owners is inexact: the formula had one (`rounded_up_collision_inf_norm`); what repeats is that choice.
- **`z_linf_cap: Option<u128>` not moved.** Serialized and descriptor-bound, an arbitrary L∞ cap that `SegmentBound` cannot express, about A's response. Needs an L∞-cap variant, and S3.
- **Operator bound in `akita-schedules/src/candidate.rs` not moved.** One production site, prices A, and S6 lists the same file (the design calls S5 and S6 disjoint; they are not).
- Open question for review: commit 1 makes an accessor fallible that cannot fail yet (about 195 call-site edits). The alternative moves that churn into the extension PR, against the branch rules.
- `Extension seam:` comments carry no tracking-issue number (GitHub issue queries returned 403 here).
- B and D matrices are still rebuilt at a new width through `new_unchecked(.., sis_table_key()?.coeff_linf_bound, ..)` (`layout/params/builder.rs`, `setup_prefix_slots.rs`). A `try_with_input_width` like A's would remove those reads; not done.

## Saved extension work (for E1, not on the branch)

`/tmp/claude-0/s/069108245065/scratchpad/pl2k/euclidean-key-wip.patch` applies on `f011f5f65` (before the renames). It holds a Euclidean key for B and D with tests that passed in `akita-params`: hand-written serde for the matrix that keeps L∞ JSON and postcard bytes (four-field wire struct; Euclidean key only in self-describing formats), a tagged descriptor, validation against `min_secure_l2_rank`, and an estimator ground-truth test whose build failed only because `akita_challenges` is not a dependency of `akita-sis-estimator`. It predates S5: the cap is stored in the key; under S5 the cap belongs in `SegmentBound::L2Squared { cap }` and the factor 4 in `collision_bound`.
L2 table limits measured: ring dimensions 32 to 512 only; buckets `2^1` to `2^84` (Q64, Q128), so an opening cap of at most `2^82`; ranks 1 to 20.

## Next steps

1. Run `/tmp/claude-0/s/069108245065/scratchpad/pl2k/run_final.sh` to completion (allow 60 minutes or more on shared cores): the diff must be empty and `golden_proof_digests` must pass.
2. Run the `akita-cpu-backend`, `akita-prover` and `akita-pcs` test suites, and `catalog_security -- --check`.
3. Add the tracking-issue number to the two `Extension seam:` comments (`ajtai_key.rs`, `segment_bound.rs`).
4. Fill the "Not yet run" section of the PR draft `/tmp/claude-0/s/069108245065/scratchpad/pr/pl2-keys.md` (current as of `4ab9651c4`).
5. After the lead rebases: rerun fmt, the six clippy modes and the suites above.
