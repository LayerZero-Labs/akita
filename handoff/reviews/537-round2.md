# PR #537 review, round 2 (preview mode, no GitHub writes)

- Reviewer model: Opus 5.5 (`claude-opus-5-5`), per the latest system message in this session. The session's initial system prompt named Opus 5.6 (`claude-opus-5-6`).
- PR: LayerZero-Labs/akita #537, `quang/projection-evaluators-dev` @ `885d86577ad502f0503469b392b282584bd9ff5a`, base `dev` @ `e70338cda`. Open, not a draft, `mergeable_state: unstable` (CI still running at review time).
- Round 1 head: `b7a5e0053`. New since then: `abbd6a02e` (CI retarget) and `885d86577` (merge of #536's branch at `767b31fc1`).
- Stack: #536 (`sync/main-2026-12-25` @ `767b31fc1`, open, not merged). #503 (draft, into `main`) is still at `de7609f47`, last updated 2026-12-22, so it has not moved since the port. a16z/jolt#2658 is still open. Its head moved from `1d991ce9` to `8f635d6a`, but the later commits touch only HOL Light proofs and a workflow (`gh api …/compare/1d991ce94a...8f635d6aff`). The Rust fix is the same one #503 pins.
- Toolchain: rustc 1.99.1, LLVM 23.1.1. Host: x86-64 with AVX-512 F/DQ/BW/VL/CD/IFMA/VBMI, 4 cores.
- Skill: `.github/skills/ai-pr-review`, preview mode. Nothing was posted, pushed or edited. The review worktree `/home/user/wt/review-537-r2` is pristine at the head.

## Verdict

**No BLOCKER and no MAJOR remains.** Open items: 1 MINOR and 2 NITs, all about documentation or a future CI plan. The 4 inherited MINORs are correctly non-blocking for `dev`.

Retargeting the CI step and documenting the limitation is an acceptable way to resolve round 1's blocker for this PR:
- The miscompile is pre-existing. It also exists on `main`.
- This PR's code is unreachable.
- The CI step is now deterministic.
- The real fix is the Jolt pin bump, and that is blocked upstream.

The documentation understates how far the defect reaches (R2-1). The repo-wide defect needs its own tracking (see "Outside this PR").

Usefulness: **supported**. The projected-L2 extension needs `Projection::project_and_l2_sq_i32` (prover) and `eval_transpose_at_point` (verifier). `dev` has only the plan types from #518. Carrying a seam is the documented route (`docs/branches.md` "Carry a seam while its `main` pull request is in review"). Nothing on `dev` depends on `akita-projection`: `rg` finds no `Cargo.toml` or `.rs` reference outside the crate, apart from the workspace member list.

---

## (a) Prior findings reassessed

### Round 1 #1 BLOCKER (AVX-512 miscompile; native CI step fails on AVX-512 runners): resolved for this PR; residual documentation gap is R2-1

Reproduced myself on the pristine head, private target directories, `-j 2`:

| Command (`cargo test --release -p akita-projection --features simd --lib`, `AKITA_REQUIRE_PROJECTION_BACKEND=Avx2`) | Result |
|---|---|
| `RUSTFLAGS="-D warnings -C target-cpu=native"`, dev pin `0029819d` | **40 passed, 1 failed**: `q64_ext2_sampled_and_streamed_point_evaluation_match_dense_column`, `selectors.rs:332`, left `[18446744073709544999, 6611]`, right `[18446744073709540987, 6611]` |
| `RUSTFLAGS="-D warnings -C target-cpu=x86-64-v3"`, dev pin (the step as it now is) | 41 passed, 3 ignored |
| `-C target-cpu=native` with every workspace `Cargo.toml` repinned to `1d991ce94ae99fcba4a6c27ae8ae1caf1c0e15dc` (the jolt#2658 fix that #503 pins; throwaway worktree, `--offline`) | 41 passed, 3 ignored. **This shows the fix works.** |
| default flags, `--features parallel` | 41 passed, 3 ignored |
| default flags, `--no-default-features` | 41 passed, 3 ignored |

CI on `885d86577`: the `Native x86-64 AVX2 kernels` job log shows `RUSTFLAGS: -D warnings -C target-cpu=x86-64-v3` and `41 passed; 0 failed; 3 ignored`.

Judged on its merits:

- **Who can reach the miscompiled path through this PR today: nobody.** `akita-projection` has no dependents on `dev`, so no prover, verifier or proof byte changes.
- **The defect is pre-existing, and it is not specific to the carried code.** My own differential probe (`/tmp/claude-0/s/069108245065/scratchpad/r537r2/probes/probe_r2.rs`) printed digests of the same computations in three builds: native on dev's pin, `x86-64-v3` on dev's pin, and native on the fixed pin.
  - The native/dev-pin build differs from the other two on `Ext2<Prime64Offset59>::dot_product` (jolt-field), on `akita_algebra::EqPolynomial::evals` and `akita_algebra::poly::multilinear_eval` over `Ext2<Q64>` (existing `dev` code), and on `eval_transpose_at_point` over `Ext2<Q64>`.
  - The other two builds agree with each other on every category.
  - On `main` (pin `25d87ba6`, same `canonicalize_folded` source, same toolchain; `/tmp/claude-0/s/069108245065/scratchpad/r537r2/probes/probe_main_r2.rs`), the jolt#2658 regression vectors fail under native. `Ext2::dot_product` returns `[9223372036854775802, 9223372036854775801]`; the expected value is `[…861, …860]`. The same vectors pass under `x86-64-v3`, and the `EqPolynomial::evals` digest differs between the two builds. **So `main` is affected too.**
  - Production code on `dev` uses `Ext2<Prime64Offset59>`, for example `akita-types/src/binary/prime.rs:7` (`E64`, used by `e64_tensor` of the public claim point at `:334`) and `akita-cpu-backend/.../wide_mass.rs:216`. I did not run those paths under AVX-512.
- **Does anything in the repo build with AVX-512 target features?**
  - After this PR, no x86 CI step uses `native`. Lines 55 and 82 of `portability.yml` are in the aarch64 job.
  - The emulated job's window-gather step builds `akita-cpu-backend` with `+avx2,+avx512bw` (`portability.yml:192`). That step is deterministic under SDE and unrelated to this PR.
  - `bench-data/README.md:76-120` and `bench-data/machines/avx512.json` build `akita-pcs` benches with `-Ctarget-cpu=native` on AVX-512.
  - `specs/archive/2026-Q3/avx-simd-port.md:241-242` documents `target-cpu=native` as the way to get the packed AVX-512 field backend.
  - So AVX-512 code generation is a documented configuration for the main protocol, independent of this PR.
- **Is a guard warranted in this PR? No.** A `compile_error!`/runtime check in `akita-projection` would protect only an unreachable crate, while the identical hazard sits in `akita-algebra`, `akita-types` and `akita-cpu-backend` on both branches. One owner (the field/algebra layer, or the workspace pin) should carry any guard. That is a decision for the lead, outside this PR.
- **Is the remaining CI coverage deterministic? Yes.**
  - The step compiles generic code at `x86-64-v3` on every runner, and the kernels are runtime-dispatched (`avx2::available`/`avx512::available` use `is_x86_feature_detected!`).
  - The forward test iterates over every available backend (`forward.rs:417-440`). An AVX-512 runner additionally runs the AVX-512 kernels natively, and every result is checked against the same `i128` reference, so the pass/fail outcome does not depend on the runner.
  - I checked that no `#[target_feature(enable = "avx512…")]` function in the crate does field arithmetic (`kernels/avx512.rs` is integer-only). So no Ext2 code gets AVX-512 code generation through inlining under `x86-64-v3`.
  - The remaining gap is zero deterministic coverage of AVX-512 code generation. That is inherited I1, and #538 tracks the `x86-64-v4` follow-up.
- **Do the comment and the issue state the limitation accurately?**
  - The comment at `portability.yml:144-145` is accurate for what the step needs.
  - The PR body and #538 are accurate on mechanism, affected builds, the 40/1 result and the unaffected configurations. They understate scope: see R2-1.
  - My integer-oracle checks support "Prime64Offset59 is not affected": base-field multiplication, `from_u128`, `dot_product` and `EqPolynomial::evals` showed 0 mismatches in 8192 + 8192 + 1 + 1536 checks under native, with near-`p` inputs. Q128 digests matched across builds. This is empirical evidence, not a proof.

Conclusion: closed as a blocker of this PR. What remains is R2-1, plus the out-of-PR escalation below.

### Round 1 #2 MINOR (carried seam not in a tracking issue): resolved
#538 lists "#537 carries … #503" and the four differences from `de7609f47`:
- the pin,
- `EqPolynomial::evals` instead of `eq_evals`,
- one doc reference,
- the `x86-64-v3` CI step.

It also records the jolt#2658 dependency and the `main`-version-wins rule. I checked each difference against `git diff de7609f47 885d86577 -- crates/akita-projection` (3 files, 6 lines) and the workflow diff.

### Round 1 #3 MINOR (merge order with #536): resolved as a documented precondition
The body says "**Merge #536 first**", explains why, and says that afterwards the diff is the port alone (17 files). I verified this: `git diff --stat 767b31fc1 885d86577` lists 17 files. This is still a manual step at merge time, not a code defect.

### Round 1 #4 NIT (file list): resolved
The body now lists `kernels/{mod,avx2,avx512,neon,portable}.rs` and notes that they carry most of the new `unsafe`. A different inaccuracy in the body is R2-2.

---

## (b) Incremental diff `b7a5e0053..885d86577`

`git diff --stat` shows 2 files:
- `.github/workflows/portability.yml` (+3/−1), from `abbd6a02e`.
- `scripts/check-crate-deps.sh` (+4), from #536's follow-up `767b31fc1`.

The merge brought in only `767b31fc1`:
- The first-parent diff `abbd6a02e..885d86577` equals `4fbd2e16b..767b31fc1`: identical stable patch-id `baeac71e…`.
- `git merge-tree --write-tree abbd6a02e 767b31fc1` gives tree `03335cb0…`, identical to `885d86577^{tree}`. So it was a clean automatic merge with no manual resolution.
- `origin/main` is an ancestor of the head.

`767b31fc1` registers `akita-metal`, `akita-zk-verifier` and `akita-zk-prover` in the no-argument mode of `check-crate-deps.sh`. Each has a policy case in the script (`:71`, `:79`, `:84`). A bare run passes all 18 checks locally. This is #536's change; it leaves #537's diff once #536 merges.

`abbd6a02e` changes exactly the native x86 projection step's `RUSTFLAGS` and adds a two-line comment. It changes nothing else.

## (c) Port fidelity and spot checks

- **#503 has not moved** (`de7609f47`, 9 commits). `git diff de7609f47 885d86577 -- crates/akita-projection` is the same 3 files and 6 lines as in round 1. The workflow hunks match #503's hunks, except for the `x86-64-v3` line. The book and crate-graph edits are the same row text and the same two edges.
- **Forward / slab / point agreement, my own probe** (`/tmp/claude-0/s/069108245065/scratchpad/r537r2/probes/probe_identity_r2.rs`). Round 1 compared against dense columns and an integer oracle. I tested a different identity: one that links the forward pass to the transpose on **Q64** plans. The crate's own identity test, `transpose_inner_product_and_verifier_mle_identities_hold`, uses only Q128 plans.
  - Setup: 28 plans, 14 distinct (topology, radix) combinations: `4g×(43,40)`, `4g×(43,43,40)`, `1g×(384,384)`, `nu_z` 10..=16, caps up to `2^31−1`. Inputs: random `z` with `±cap` entries and a partial length.
  - Checks, over both `Q64` and `Ext2<Q64>`:
    - `<λ, Πz> = <Πᵀλ, z>`, with Πz from `project_and_l2_sq_i32` and Πᵀλ from `eval_transpose_slab` over the full domain.
    - `B_z` equals the exact sum of squares.
    - `eval_transpose_at_point`, seed-streamed and pre-sampled, equals `multilinear_eval(Πᵀλ, r)`.
  - Result: all hold (`x86-64-v3`, `--features simd,parallel`).
  - In the differential probe, the seed-streamed and pre-sampled point evaluators agreed on all 24 cases in every build.
- **Overflow bounds.**
  - Layer 0 cannot overflow `i64` before the cap check: `|sum| ≤ 2^15 · 2^31`. The cap is checked before the dense layers (`forward.rs`, after `run_layer0_i32`).
  - Limb LUT sums: at most 128 selector rows, so each `u64` limb sum is below `2^39`. Counted per topology: `(512,…)` → 128 blocks, `4g×43` → 44, `2g×128` → 64.
  - `reduce_prime128`: carry ≤ `2^32`, and `carry·OFFSET` ≤ `2^63` refolds in `u128`.
- **Verifier-reachable panics.**
  - `ProjectionPlan` deserializes only through `select_for_modulus` (`plan.rs:489-500`), so every plan is validated.
  - In `eval_point`, the `split_at` arithmetic is bounded by the validated radices. Every `scratch[..eq.len()]` has `eq.len() ≤ TILE`. `eq_hi[tile]` stays in range because the tile count equals `radix / TILE` or 1.
  - The AVX2 selector kernel slices rows with checked indexing before any raw read.
- **`unsafe`.**
  - AVX-512 `first_layer_*`, `dense_layer_i64_group`: coefficient reads are bounded by the dispatcher's release `assert`s (`kernels/mod.rs`). Input reads go through checked slices. Tile reads stay within `4k`.
  - NEON: same structure, so I3 stands as round 1 described it.
  - `dot_product` and `reduce_limbs` slice casts are sound: the `TypeId` check proves the type.
- **Test independence.** Tests compare against `Projection::column_i128` (`#[cfg(test)]`, built from `TernaryCore::at`) and an independent recursive MLE. The failing test's oracle is jolt-field's `Ext2::dot_product`. Under the miscompile, that oracle, not the evaluator, is wrong. That is acceptable for a regression signal.
- **File sizes:** the largest file is `plan.rs` at 976 lines, which predates this PR. No file crosses 1000 lines.

## (d) Factual claims

PR body:

| Claim | Status |
|---|---|
| Tracking issue #538 | ✓ |
| After #536, diff is the port alone (17 files) | ✓ (`767b31fc1..885d86577`) |
| File list; three crate differences, 6 lines | ✓ |
| "`dev` does not have the `eq_evals` wrapper **that #503's base introduces**" | ✗: see R2-2. `main` (#503's base `08043b3aa`) has no `eq_evals`. #503's own branch commit `a2296b88e` introduces it. |
| Same little-endian order and errors as `eq_evals` | ✓. Consistent with round 1, and with my probe: point evaluation equals the MLE of the slab, and the fixed-pin/native digests equal dev-pin/`x86-64-v3` digests. |
| CI steps listed; crate rows in book and crate graph | ✓. After #536 these are row updates plus 2 edges. |
| Mechanism (LLVM 23, `Fp64` extension reduction, AVX-512 codegen, `native` on AVX-512 or `x86-64-v4`) | ✓ (native reproduced; LLVM 23.1.1 confirmed; `x86-64-v4` per round 1) |
| `eval_transpose_at_point` over `Ext2<Q64>` can be wrong; entry point is `EqPolynomial::evals`; slab correct | ✓ (my differential probe) |
| `Prime64Offset59`, Q128, default flags, `x86-64-v3` not affected | ✓ empirically (see (a)) |
| Native step fails 40/1 on AVX-512 runners with dev's pin | ✓ reproduced |
| AVX2 kernel still runs at `x86-64-v3` | ✓ (runtime dispatch; CI log shows 41 passed) |
| Testing numbers (41/3 in three modes; v3 41/3; native 40/1) | ✓ reproduced all |
| No dependents, so proof bytes unchanged; `golden_proof_digests` not rebuilt | ✓ / honest |
| "When the pin moves: restore `native`" | Plan, not a fact. See R2-3. |

Issue #538: the differences, dependency, mechanism, unaffected configurations and sync rule are all ✓. The statement that `dev` cannot pin because the pin must be on Jolt `main` is ✓: `scripts/check-jolt-pins-on-main.sh` exists on `dev` and not on `main`. Scope is understated (R2-1). The "restore native" plan is R2-3.

## (e) Inherited minors

All four are correctly non-blocking for `dev`. The crate is unreachable, and each has a release-mode backstop or affects only coverage or API hygiene.
- **I1** (no deterministic AVX-512 codegen coverage): still accurate. With `x86-64-v3`, the gap is now explicit rather than random. The right fix belongs on #503 as well: `x86-64-v3` on the native step plus `x86-64-v4` under SDE. See R2-3.
- **I2** (`AKITA_REQUIRE_PROJECTION_BACKEND` checks only that the backend is available, and only in the forward test): verified at `forward.rs:410-416`. Results are still checked against references.
- **I3** (NEON kernels are safe `pub(crate) fn` with `debug_assert`-only length checks): verified. Release soundness rests on the dispatcher's `assert`s, which cover every raw read (`kernels/mod.rs` asserts the `coeffs` length and fiber lengths; `dense` reads inputs through checked slices). It is an unsound-by-construction API, but crate-private and aarch64-only. Raise it on #503.
- **I4** (public `transpose::dot_product` with `TypeId` specialization): verified at `point.rs:19-42` and `transpose.rs:87`.

---

## Findings

### R2-1 MINOR [P2]: the limitation is scoped to the carried evaluator, but the same miscompile breaks existing `Ext2<Prime64Offset59>` code on `dev` and on `main`

- Where: the PR body ("Known limitation" section) and #538 (the "Dependency on a16z/jolt#2658" bullet). It is not anchorable to a diff line.
- What it says: "`eval_transpose_at_point` over `Ext2<Prime64Offset59>` must not be relied on in such builds."
- What is true:
  - Under AVX-512 code generation, dev's pin gives wrong results from `Ext2::dot_product`, `akita_algebra::EqPolynomial::evals` and `multilinear_eval` over `Ext2<Q64>`. My native vs `x86-64-v3` vs fixed-pin native digests show this.
  - `main`'s pin fails the jolt#2658 vectors under native.
  - Production `dev` code uses that field (`akita-types/src/binary/prime.rs:7`, `:334`; `wide_mass.rs:216`).
  - The only record of a protocol-level miscompile on both branches is a sub-bullet in a feature tracker and this PR body.
- Consequence: maintainers looking for known `main`/`dev` defects will not find it. The pin bump that fixes it would be scheduled as a projected-L2 chore rather than a correctness fix on both branches.
- Fix: in the body and in #538, state that all `Ext2<Prime64Offset59>` arithmetic, including existing prover and verifier code on `main` and `dev`, is affected in AVX-512 builds. Link a standalone issue for bumping the Jolt pin on both branches once jolt#2658 merges. No code change to this PR.

### R2-2 NIT: wrong provenance for `eq_evals`
- Where: PR body, second bullet.
- Problem: "the `eq_evals` wrapper that #503's base introduces". #503's base is `main` @ `08043b3aa`, which has no `eq_evals`. `git grep` finds it only at `de7609f47:crates/akita-algebra/src/eq.rs:64`, added by #503's own commit `a2296b88e` ("refactor: use jolt-poly equality tables").
- Fix: "that #503's own commit `a2296b88e` adds (it is not on `main`)".

### R2-3 NIT: the planned follow-up "restore `native`" reintroduces runner-dependent code generation
- Where: PR body and #538 ("When the pin moves: restore `native` in the CI step and add an `x86-64-v4` run to the emulated job"). Inline anchor: `.github/workflows/portability.yml:144-146`.
- Problem: once the pin moves, `native` would pass, but the step's code generation would again depend on the CPU drawn. `profile-bench.yml:188-199` avoids `native` for exactly that reason. The `x86-64-v4` run under SDE already gives deterministic AVX-512 codegen coverage.
- Fix: keep `x86-64-v3` permanently, add `RUSTFLAGS="-D warnings -C target-cpu=x86-64-v4"` under SDE in the emulated job, and propose the same on #503 so the copies stay identical. This folds I1's fix into the follow-up.

## Proposed comments (preview; not posted)

Inline, `.github/workflows/portability.yml:144-146`:

> [nit] when the pin picks up a16z/jolt#2658, i'd keep `x86-64-v3` here rather than going back to `native`. `native` makes this step's code generation depend on whichever CPU the runner has (the reason `profile-bench.yml` pins `x86-64-v3`). The planned `x86-64-v4` run under SDE in the emulated job already covers AVX-512 codegen deterministically. Worth suggesting the same on #503 so the two copies stay identical for the next sync.

PR-level, for the author (description and #538 edit; not anchorable inline):

> [P2] The "Known limitation" text scopes the AVX-512 miscompile to `eval_transpose_at_point`, but it hits every `Ext2<Prime64Offset59>` computation in AVX-512 builds, on `main` as well as `dev`. Under `-C target-cpu=native`, `Ext2::dot_product`, `akita_algebra::EqPolynomial::evals` and `multilinear_eval` give different results than under `x86-64-v3` or with the fixed pin. The jolt#2658 regression vectors fail on main's pin `25d87ba6` too. Existing code such as `akita-types/src/binary/prime.rs` (`E64`) uses that field. Can we say so in the body and in #538, and track the pin bump for both branches in its own issue?

> [nit] "the `eq_evals` wrapper that #503's base introduces": `main` doesn't have `eq_evals`; it comes from #503's own commit `a2296b88e`.

---

## What I verified, and how

- Reproductions:
  - Crate tests at the head under `native` (40/1, reproduced), `x86-64-v3` (41/3), default `--features parallel` (41/3) and `--no-default-features` (41/3).
  - Fix verified: workspace repinned to `1d991ce9`, native → 41/3.
  - Private target directories under `/home/user/targets/review-537-r2/`, `-j 2`.
- Differential probe across three builds: jolt-field Ext2, akita-algebra eq/MLE, base field with an exact integer oracle, Q128, and all three evaluators. Plus the jolt#2658 vectors on `main` (native vs `x86-64-v3`).
- Forward/transpose/point identity probe on Q64 and `Ext2<Q64>` plans.
- Incremental diff: patch-id equality, a re-merge tree equal to the head tree, and a local run of `check-crate-deps.sh` with no arguments (all 18 checks pass).
- Port diff against #503 at `de7609f47` (unchanged), including the workflow, book and crate-graph hunks.
- Read in full: `transpose/point.rs`, `transpose/selectors.rs` (non-test and the relevant tests), `kernels/mod.rs`, `kernels/avx512.rs`, the AVX2 selector kernel, NEON's dense kernel, the start of `forward.rs`, the plan wire format.
- CI on `885d86577`: the jobs completed at review time succeeded, including `Native x86-64 AVX2 kernels` (log: `x86-64-v3`, 41 passed), `Native AArch64 NEON kernels`, `Portable x86 verifier check`, `Clippy`, `Jolt pins on main`, `Shared field identity`, and `AVX-512 IFMA exact NTT (emulated)` (log: projection crate 41 passed under SDE with `Avx512` required). Four jobs unrelated to this crate (schedule drift, transcript semantics, binary trinomial) were still in progress.
- GitHub reads: PR #537 (body, reviews, comments: bot comments only), issue #538, PR #503, PR #536, a16z/jolt#2658 (body, commits, compare).
- Probe sources are kept at `/tmp/claude-0/s/069108245065/scratchpad/r537r2/probes/`. Logs are at `/tmp/claude-0/s/069108245065/scratchpad/r537r2/*.log`.

## What I could not verify

- NEON locally (x86 host). I relied on the CI job and on reading the code.
- The final result of the four still-running jobs (schedule drift, dev schedule drift, transcript semantics blake2b, binary trinomial); none touches `akita-projection`.
- Whether existing `dev`/`main` prover or verifier paths (binary P64 `E64`, `wide_mass`) actually produce wrong proofs or accept wrong ones in AVX-512 builds. The evidence is inference from shared primitives that I showed are miscompiled. I did not run those paths.
- That base-field `Prime64Offset59` can never be miscompiled. I saw 0 mismatches with near-`p` inputs, but the upstream root cause (vectorized `<2 x i128>` select) could in principle arise in other vectorized base-field loops.
- Topologies `(56,56,56)`, `(64,64)`, `2g×(128,128)` and `(512,512)` in my identity probe. Round 1's probe and the crate's tests cover them.
- `golden_proof_digests` (not built; the crate has no dependents).

## Outside this PR, for the lead (high importance)

`main` (Jolt pin `25d87ba6`) and `dev` (pin `0029819d`) both miscompile `Ext2<Prime64Offset59>` reductions under AVX-512 code generation with the pinned Rust 1.99.1 / LLVM 23.1.1. Verified: the jolt#2658 vectors fail on `main` under native, and akita-algebra eq/MLE results differ on `dev`. AVX-512 code generation is a documented configuration (`bench-data/README.md`, the AVX-512 packed-backend spec). Production code uses this field in the binary P64 path. In such builds a verifier could compute wrong values on prover-chosen near-`p` inputs, which would make it a soundness concern for that build.

Recommend:
1. A standalone issue.
2. Bumping the Jolt pin on both branches as soon as jolt#2658 is on Jolt `main` (`main` has no pins-on-main check, so it could take `1d991ce9`/`8f635d6a` earlier if maintainers accept a branch pin).
3. Optionally, a temporary build-time guard in the field/algebra layer for `target_feature = "avx512f"` until then.

Results produced on this host with `-C target-cpu=native` for Q64 extension fields should be treated as suspect.
