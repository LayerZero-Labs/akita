# PR #537 review, round 1 (preview mode, no GitHub writes)

- PR: LayerZero-Labs/akita #537, `quang/projection-evaluators-dev` @ `b7a5e0053eb31a5a2ffd52eba3adbd9587ee8cd4`, base `dev` @ `e70338cda`.
- Stacked on #536 (`sync/main-2026-12-25` @ `4fbd2e16b`, open). The port is the single commit `b7a5e0053` (17 files, +3908/-33).
- Source: #503 (draft, into `main`) @ `de7609f47b9c22ccfbc8a1b50ee2f82033cb4d6f`. #503 has not moved since the port.
- Toolchain: rustc 1.99.1 / LLVM 23.1.1 (the repo's pinned toolchain). Host: x86-64 Intel Xeon **with** AVX-512 (F/DQ/BW/VL/IFMA/VBMI). The task assumed no AVX-512; that is not the case here.
- Skill: `.github/skills/ai-pr-review` in preview mode. Nothing was posted, pushed, or edited. The review worktree is back at the pristine head.

## Verdict

**Not ready to merge: 1 BLOCKER (port-specific), 0 MAJOR.** The fix is small and I verified it locally.
The evaluator code itself held up: I found no correctness, memory-safety, overflow, or malformed-input defect in it. None of the inherited findings blocks carrying the code on `dev`.

Usefulness: **supported**. The projected-L2 extension needs `project_and_l2_sq_i32` and `eval_transpose_at_point`, and carrying the seam is the documented route (`docs/branches.md:203-216`). Nothing on `dev` depends on the crate yet.

---

## Findings that belong to this port

### 1. BLOCKER [P1]: the Jolt pin adaptation drops the fix #503 depends on; the PR's own new CI step fails on AVX-512 runners and the Q64 extension-field point evaluation is wrong in AVX-512-targeted builds

Where:
- `crates/akita-projection/Cargo.toml:14` (jolt-field pinned to dev's `0029819d…`)
- `.github/workflows/portability.yml:141-146` (new step, `RUSTFLAGS: -D warnings -C target-cpu=native` on line 144)
- `crates/akita-projection/src/transpose/point.rs:149, 214-215` (`EqPolynomial::evals` over the claim field)
- failing assertion: `crates/akita-projection/src/transpose/selectors.rs:332`

What the PR body says: "Adapted to `dev`: the `jolt-field` revision is `dev`'s pin", and "Not run locally: the NEON and AVX-512 kernels (this machine is x86-64 without AVX-512); the portability workflow covers them."

What that adaptation actually removes:
- #503's first own commit is `852b9a894` "Pin all three workspaces to the Fp64 fix in a16z/jolt#2658", and #503's body says "Wait for the merged Jolt revision before merging."
- The upstream delta between dev's pin (`0029819d`) and #503's pin (`1d991ce9`) is 16 files, all of them that fix. The functional change is in `jolt-algebra/src/solinas/word.rs::canonicalize_folded`, with the upstream comment: "Testing the sign of v - P lets LLVM 23 combine both Ext2 coordinates into a signed <2 x i128> compare and select that it miscompiles on AVX-512."
- a16z/jolt#2658 is still open, and dev's `Jolt pins on main` check rejects a pin that is not on Jolt `main`. So the port could not carry the pin, but the consequence is not declared.

Evidence (all on the pristine head, dedicated target directory, `-j 2`):

| Build of `cargo test --release -p akita-projection --features simd --lib` | Result |
|---|---|
| `RUSTFLAGS="-D warnings -C target-cpu=native"` (the exact new CI step) on this AVX-512 host | **40 passed, 1 failed** |
| `-C target-cpu=x86-64-v4` | **40 passed, 1 failed** |
| `-C target-cpu=skylake-avx512`, `cascadelake`, `icelake-server` | **40 passed, 1 failed** each |
| `-C target-cpu=x86-64-v3` (with `AKITA_REQUIRE_PROJECTION_BACKEND=Avx2`) | 41 passed |
| `-C target-cpu=znver3` | 41 passed |
| default flags | 41 passed |
| same `native` command on #503's head `de7609f47` (its own worktree and target directory) | 41 passed |

The failing test is `transpose::selectors::tests::q64_ext2_sampled_and_streamed_point_evaluation_match_dense_column`:

```
panicked at crates/akita-projection/src/transpose/selectors.rs:332:9:
  left: FpExt2 { coeffs: [Fp64(18446744073709544999), Fp64(6611)] }
 right: FpExt2 { coeffs: [Fp64(18446744073709540987), Fp64(6611)] }
```

Why the gate is a hardware lottery: `.github/workflows/profile-bench.yml:188-196` documents the `ubuntu-latest` fleet as "Skylake, Cascade Lake, Ice Lake, Zen3" and avoids `-C target-cpu=native` for that reason. Three of those four have AVX-512. The run on this head (job 159894408767) passed on whichever runner it drew; the log does not show the CPU. `Portability gate` requires this job and runs on every pull request, so after merge any PR on `dev` can fail it.

Which value is wrong (throwaway probes with an oracle that uses only `u128`/`i128` arithmetic, no jolt-field arithmetic):
- In the failing test above, the evaluator is right and the test's oracle (`Ext2::dot_product` from jolt-field) is wrong.
- The production evaluator is also wrong for other inputs. With every coordinate of `r` equal to `(p-1, p-1)`, `eval_transpose_at_point` (seed-streamed and pre-sampled) disagrees with the integer oracle in **80 of 80** (plan, lambda) cases under `x86-64-v4` and `native`. The slab evaluator is right in all 80.
- The wrong value enters through `akita_algebra::EqPolynomial::evals` over `Ext2<Prime64Offset59>`: under `x86-64-v4`, 232 of 256 table entries are wrong for that `r`, and 256 of 256 for small negative coordinates. Under `x86-64-v3` none are wrong.
- The six upstream regression vectors from jolt#2658 fail against dev's pin under `x86-64-v4` (`Ext2::dot_product` gives `[9223372036854775802, 9223372036854775801]`, expected `[…861, …860]`) and pass under `x86-64-v3`.
- Uniformly random `r` and `lambda` did not trigger it: 140 random-point and 20 Boolean-point evaluations, each streamed and sampled, were all correct. Coordinates near `p` trigger it deterministically. I did not quantify the probability for random challenges.
- On the same inputs the default, `--no-default-features`, and `x86-64-v3` builds are 80 of 80 correct, and so is #503's head under `native`.
- `Prime64Offset59` (base field) and `Prime128Offset6A23801F` are correct in every build I ran.

Consequences:
1. A required gate on `dev` fails depending on runner hardware.
2. The evaluator the verifier will call is not reproducible across builds for the Q64 extension claim field. An AVX-512-targeted build (`bench-data/README.md:76-120` recommends `-Ctarget-cpu=native`) can disagree with a baseline build.
3. The PR's claim of equivalence with #503 does not hold in the one configuration the author did not run.

The root cause is already on `dev` (its Jolt pin; it affects `akita-algebra` today, independent of this PR). This PR is what puts an AVX-512-codegen run of `Ext2` code into a required gate, and what carries code whose source PR explicitly requires the fix.

Fix:
1. `.github/workflows/portability.yml:144`: replace `-C target-cpu=native` with `-C target-cpu=x86-64-v3`, or drop the flag. The kernels are selected at run time (`is_x86_feature_detected!` in `kernels/avx2.rs:7-9`, `kernels/avx512.rs:7-11`), so the AVX2 kernels still run. Verified: 41 passed with `AKITA_REQUIRE_PROJECTION_BACKEND=Avx2` under `x86-64-v3`, and 41 passed with default flags.
2. PR body: replace the neutral "jolt-field revision is dev's pin" with the consequence: dev's pin lacks a16z/jolt#2658, so `Ext2<Prime64Offset59>` products are miscompiled under AVX-512 code generation with Rust 1.99.1, and `eval_transpose_at_point` over that field must not be relied on in such builds until dev's pin contains the fix. Record the same in the extension's tracking issue.
3. When jolt#2658 is on Jolt `main`: bump dev's Jolt pin in all three workspaces (`scripts/check-shared-field-identity.sh` requires one pin), then add a deterministic AVX-512-codegen run to the emulated job (`portability.yml:184`), for example the same command with `RUSTFLAGS="-D warnings -C target-cpu=x86-64-v4"` under SDE.

Alternative: hold #537 until jolt#2658 merges and bump dev's pin first.

Proposed inline comment (not posted), `.github/workflows/portability.yml:144`:

> [P1] `-C target-cpu=native` makes this step depend on the runner's CPU, and on an AVX-512 runner it fails on `dev`: `q64_ext2_sampled_and_streamed_point_evaluation_match_dense_column` panics at `selectors.rs:332` (40 passed, 1 failed; reproduced with `native`, `x86-64-v4`, `skylake-avx512`, `cascadelake`, `icelake-server`; passes with `x86-64-v3`, `znver3`, and on #503's head). `profile-bench.yml:188` lists Skylake, Cascade Lake and Ice Lake in the `ubuntu-latest` fleet. Use `-C target-cpu=x86-64-v3` or drop the flag; the kernels are runtime-dispatched.

Proposed inline comment (not posted), `crates/akita-projection/Cargo.toml:14`:

> [P1] This pin drops a16z/jolt#2658, which #503 pins in `852b9a894` and asks to wait for. On dev's pin, `Ext2<Prime64Offset59>` multiplication is miscompiled under AVX-512 code generation with Rust 1.99.1: `EqPolynomial::evals` returns wrong tables for points with coordinates near `p`, and `eval_transpose_at_point` then disagrees with integer arithmetic (80 of 80 cases with `r = (p-1, p-1)^nu`). The pin cannot move until the Jolt fix merges, so please state this in the PR body and the tracking issue rather than listing the pin as a neutral adaptation.

### 2. MINOR [P2]: the carried seam is not listed in a tracking issue, and the copy on `dev` will not merge cleanly at the next sync

Where: PR body; `docs/branches.md:210` ("List the carried seam in the extension's tracking issue").

- The body cites the procedure but names no tracking issue.
- The `dev` copy differs from #503 in 3 files (6 lines): `Cargo.toml:14`, `src/transpose.rs:6`, and four lines of `src/transpose/point.rs` (the `EqPolynomial` import and the three calls at 149, 214, 215). With fix 1 it also differs in `portability.yml`. `branches.md:214-216` says the later sync merges cleanly only where the copies are identical, so these lines will conflict.

Fix: name or create the tracking issue and list "#503 carried by #537 at `de7609f47`", the divergences above, and the jolt#2658 dependency from finding 1.

### 3. MINOR [P2]: merge order with #536

Where: PR-level. `docs/branches.md:207-209` and `:249-254`.

#537's branch contains the sync merge of #536, so GitHub currently shows 28 files and 4 commits against `dev`. The sync must land with "Create a merge commit", and the seam is squash-merged. Squash-merging #537 before #536 lands would squash `main`'s history into `dev`. The body acknowledges the stacking; this is a precondition to enforce, not a code defect.

Fix: merge #536 first with a merge commit. Then confirm #537 shows only the 17 files of `b7a5e0053` before squash-merging.

### 4. NIT: the PR body under-describes where the new `unsafe` code lands

The body lists `kernels/{neon,portable}.rs` and "the matching changes to `core.rs`, `kernels.rs`, `lib.rs`, `Cargo.toml`". The commit also adds 359 lines to `kernels/avx2.rs`, 283 to `kernels/avx512.rs`, and 276 to `kernels/mod.rs` (there is no `kernels.rs`). Those three files hold most of the new SIMD `unsafe`. Fix the list.

---

## Port fidelity (layer A)

- **Crate diff against #503's head**: `git diff de7609f47 b7a5e0053 -- crates/akita-projection` is 3 files, 6 lines. Each is a declared adaptation: the Jolt pin, one doc reference, and `eq_evals` replaced by `EqPolynomial::evals`. Nothing undeclared.
- **`EqPolynomial::evals` against `eq_evals`**: same semantics. Both are little-endian (`r[0]` binds index bit 0), both use the 1 GiB table budget and typed errors, and `evals(&[]) = [1]`. #503's `eq_evals` is `jolt_poly::EqPolynomial::evals_in(&PointRef::low_to_high(r), …)`. I confirmed empirically against an independent recursive little-endian MLE and against `akita_algebra::poly::multilinear_eval`.
- **Would tests catch a bit-order flip?** Yes. `transpose_inner_product_and_verifier_mle_identities_hold` checks random, asymmetric points against an independent `mle_eval_le_reference`.
- **#503 review threads**: six threads. Two are resolved (bind modulus to field; Q64 certificate IDs). The four unresolved ones (no_std claim, `Display` parsing replaced by `TypeId`, SIMD parity coverage, scratch-memory wording) are addressed in the code at `de7609f47`; a search for leftover `O(2^nu_z)` and `no_std` claims finds none. None identifies a defect the port carries.
- **Non-crate edits**: `portability.yml` hunks are the same steps as #503's, placed in the right `dev` jobs (`steps.cpu` exists in `x86-avx2`). The `book/src/how/architecture.md` and `docs/crate-graph.md` rows and the `Projection --> Algebra` and `Projection --> Field` edges match #503. `Cargo.lock` adds only `akita-algebra` and `jolt-field` to the crate's dependencies; `cargo metadata --locked` succeeds. No new external crate. `scripts/check-crate-deps.sh` and `deny.toml` are unchanged by the port commit.
- **Not ported, correctly**: #503's branch also contains two unrelated refactors that are not on `main` (`5181e734e`, `a2296b88e`) and the workspace-wide pin commit `852b9a894`. The pin is finding 1.

## Assessment against `docs/branches.md`

- Procedure: step 1 (sync first) is in flight as #536; step 2 is this PR; step 3 is missing (finding 2); step 4 is stated in the body.
- Footprint: the `main` files this PR modifies are a lockfile, the crate's own files from #518, two doc rows, and a workflow. All belong to the carried seam, which has an open PR against `main`. Consistent with `branches.md:267-270`.
- Reachability: no `Cargo.toml` or source file outside the crate references `akita-projection` except the workspace member list. No protocol path can change. The crate's `jolt-field` features (`asm`, `solinas`) equal those `akita-algebra` and `akita-verifier` already enable, so feature unification adds nothing.

---

## Findings inherited from #503 (none blocks carrying on `dev`)

### I1. MINOR, INHERITED: no deterministic CI coverage of AVX-512 code generation
`.github/workflows/portability.yml:141-146` and `:184`. The emulated AVX-512 job compiles without AVX-512 target features, so it exercises the AVX-512 kernels but not AVX-512 code generation of the generic field code. The only step that can is the `native` one, which depends on the runner. On #503 the Jolt pin hides this; on `dev` it is finding 1. Worth raising on #503 too: `x86-64-v3` for the native job, plus an `x86-64-v4` run under SDE.

### I2. MINOR, INHERITED: `AKITA_REQUIRE_PROJECTION_BACKEND` guards the forward kernels only
`crates/akita-projection/src/forward.rs:410-417` is the only reader. The selector-accumulation kernels on the verifier path have no such check, and both x86 backends use the AVX2 selector kernel (`kernels/mod.rs:285-292`). `Avx512` in the emulated job therefore says nothing about the transpose path. The tests still compare against dense columns, so results are checked; only the "which kernel ran" assertion is missing.

### I3. MINOR, INHERITED: NEON kernels are safe functions whose soundness depends on the caller
`crates/akita-projection/src/kernels/neon.rs:64, 194, 287` are safe `pub(crate)` functions that read through raw pointers and check lengths only with `debug_assert` (`:73`, `:203-204`, `:298-300`). Release safety relies on the dispatcher's `assert`s in `kernels/mod.rs`. The AVX2 and AVX-512 counterparts are `unsafe fn`. I checked that the dispatcher asserts cover every read, so there is no memory-safety defect today. Make the NEON kernels `unsafe fn` or promote the asserts.

### I4. MINOR, INHERITED: `transpose::dot_product` is public API with a `TypeId` specialization
`crates/akita-projection/src/transpose/point.rs:19-43`, re-exported at `transpose.rs:87`. It downcasts through `Any` and casts slices to `Ext2<Prime64Offset59>`. The cast is sound (the downcast proves the type), but it forces `F: 'static` on every public transpose entry point and exposes a helper that has no caller outside the crate. Consider `pub(crate)`.

---

## What I verified, and how

Checks on the pristine head `b7a5e0053`, in a dedicated target directory with `-j 2`. Results from the shared target directory were discarded and every check below was rerun.

| Check | Result |
|---|---|
| `cargo test --release -p akita-projection --features parallel --lib` | 41 passed, 3 ignored |
| `cargo test --release -p akita-projection --no-default-features --lib` | 41 passed, 3 ignored |
| `cargo test --release -p akita-projection --lib` (default `simd`) | 41 passed, 3 ignored |
| `cargo clippy -p akita-projection --all-targets --features parallel -- -D warnings` | clean |
| `scripts/check-crate-deps.sh akita-projection` | passed |
| `cargo metadata --locked` | succeeds |
| the new CI step's command with `-C target-cpu=native` | 40 passed, **1 failed** (finding 1) |

CI on this head: all checks green, including `Portable x86 verifier check`, `Native AArch64 NEON kernels`, `Native x86-64 AVX2 kernels`, and `AVX-512 IFMA exact NTT (emulated)`. From the job logs: the NEON job ran the crate's tests natively on `ubuntu-24.04-arm` with `AKITA_REQUIRE_PROJECTION_BACKEND=Neon` (41 passed, twice). The emulated job ran them under SDE with the `ci-test` profile, which has overflow checks and debug assertions on (41 passed).

Throwaway probes (removed afterwards; kept for reference at `/tmp/claude-0/s/069108245065/scratchpad/probe/probe.rs`):

- **Three evaluators against the definition.** 7 Q128 plans, 38 Q64 plans, and the same 38 over `Ext2<Q64>`, `nu_z` 10 to 16, covering every topology the planner returned (`4g x (43,40)`, `(43,43,40)`, `(56,56,56)`, `(64,64)`, `2g x (128,128)`, `1g x (384,384)`, `(512,512)`). Lambda was random, all `p-1`, and a single nonzero entry. The slab evaluator was called in unaligned chunks and with random seeks through `PreparedTranspose`, and compared with dense columns at 35 indices. The point evaluator (streamed and sampled) was compared with an independent little-endian MLE at random points and at Boolean points. Passed in the default build with `--features parallel` and in the `--no-default-features` build.
- **Integer-only oracle** for Q64 and `Ext2<Q64>` (20 plans, 4 lambda variants, 3 points each including all-`p-1`): 80 of 80 correct in the default, portable, and `x86-64-v3` builds.
- **Forward pass.** All backends available here (`Portable`, `Avx2`, `Avx512`) against an `i128` column reference, on the plans with `nu_z <= 13`, 10 lengths per plan including 0, partial fibers and full, with inputs at `+cap`, alternating `±cap`, and random. Also `i32::MIN` with `z_abs_cap = 2^31`, and rejection of `i32::MIN` under a cap of `2^31 - 1`.
- **Malformed and boundary inputs** return typed errors and never panic: wrong lambda length, wrong point dimension, field that does not match the plan's modulus (three pairings), `eval_slab` ranges including `usize::MAX` starts, over-long `z`, cap violation in the last partial fiber, unavailable backend, empty input.

By reading:
- The verifier-facing path (`transpose.rs`, `transpose/point.rs`, `transpose/selectors.rs` outside tests) has no `assert!`, `unwrap`, or `expect`. Its slice indexing is bounded by the validated plan.
- Allocations on the point path are bounded by the certified plan (at most about 32 MiB for the upper-layer accumulator).
- Every `unsafe` block in the port has a `SAFETY:` comment, and I checked the bounds each relies on. The AVX2 and AVX-512 `unsafe fn` bodies carry no safety comment of their own; their argument is the dispatcher's comment and release `assert`s in `kernels/mod.rs`. The AVX2 selector kernel slices rows with checked indexing before any raw read.
- The `i64` bounds follow from plan certification (`z_abs_cap <= 2^31`, deterministic bound at most `i64::MAX`), and the `ci-test` SDE run confirms no overflow with overflow checks on.

## What I could not verify

- **NEON locally.** This host is x86-64. I relied on the CI job log and on reading `kernels/neon.rs`.
- **Which CPU the passing `Native x86-64 AVX2 kernels` run drew.** The log does not show it.
- **The probability that random challenges hit the miscompiled case.** I observed zero in 140 random-point evaluations and did not derive a bound.
- **`golden_proof_digests`.** I did not build `akita-pcs` (the build budget was `-p akita-projection`). Byte identity follows from the crate having no dependents; I did not run the test.
- **My own fuzzing above `nu_z = 16`.** The crate's tests cover `nu_z = 24`.
- **Performance and memory figures** in the module docs, and the certification status of the pinned projection constants (out of scope per the PR body).

## Outside this PR, for the lead

`Ext2<Prime64Offset59>` multiplication is miscompiled on `dev` today under AVX-512 code generation with the repo's pinned Rust 1.99.1 (`-C target-cpu=native` on an AVX-512 host, or `x86-64-v4`). This is independent of #537 and affects existing `dev` code such as `akita_algebra::EqPolynomial::evals`. This review host has AVX-512, so any Q64 extension-field result produced here with `-C target-cpu=native` should be treated as suspect until dev's Jolt pin contains a16z/jolt#2658. Builds with default flags or `x86-64-v3` are not affected.
