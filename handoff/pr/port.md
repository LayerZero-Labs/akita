## Summary

Carries the forward and transpose projection evaluators of #503 (draft, into `main`) on `dev`, so that extension work can build on them while #503 is in review. This follows "Carry a seam while its `main` pull request is in review" in `docs/branches.md`. Tracking issue: #538.

**Merge #536 first.** This branch contains #536's sync merge, which must land as a merge commit; squash-merging this pull request first would squash `main`'s history into `dev`. After #536 merges, this diff is the port alone (17 files).

The port:

- `crates/akita-projection`: `forward.rs`, `transpose.rs`, `transpose/{point,selectors,tests}.rs`, `kernels/{mod,avx2,avx512,neon,portable}.rs` (the SIMD kernels hold most of the new `unsafe`), and the matching changes to `core.rs`, `lib.rs`, `Cargo.toml`, taken from #503's head `de7609f47`.
- Three differences from #503 inside the crate (6 lines): the `jolt-field` revision is `dev`'s pin; `transpose/point.rs` calls `EqPolynomial::evals` because `dev` does not have the `eq_evals` wrapper that #503 itself introduces (same little-endian order and errors); one doc reference.
- CI steps for the projection kernels in `.github/workflows/portability.yml` (portable, NEON, native x86, emulated AVX-512), and the crate's rows in `book/src/how/architecture.md` and `docs/crate-graph.md`.

**Known limitation: `dev`'s Jolt pin lacks a16z/jolt#2658.** #503 pins that fix; `dev` cannot yet, because the pin must be on Jolt `main` and the fix is still open. Without it, LLVM 23 miscompiles the `Fp64` quadratic-extension reduction in AVX-512 code generation (`-C target-cpu=native` on an AVX-512 host, or `x86-64-v4`). This is not specific to this pull request: it affects `Ext2<Prime64Offset59>` arithmetic in such builds generally, in existing code on `dev` and on `main` (for example `akita_algebra::EqPolynomial::evals` and `multilinear_eval`). `Prime64Offset59` itself, the 128-bit prime, default flags and `x86-64-v3` are not affected. Repinning to the fixed Jolt revision makes the failing test pass. For this pull request it means:

- `eval_transpose_at_point` over `Ext2<Prime64Offset59>` can return wrong values in AVX-512-targeted builds until the pin moves (the slab evaluator is correct). Nothing on `dev` calls it yet.
- #503's native x86 CI step uses `-C target-cpu=native`, which fails one test on AVX-512 runners with `dev`'s pin (40 passed, 1 failed), so whether it passed depended on the runner drawn. This pull request targets `x86-64-v3` in that step; the kernels are dispatched at run time, so the AVX2 kernel still runs, and the step is now deterministic across runners. Follow-up once the pin moves: add an `x86-64-v4` run to the emulated job for deterministic AVX-512 code-generation coverage (and keep `x86-64-v3` here).

If `main` merges a different version of #503, the next sync takes the `main` version.

## Motivation

The projected L2 norm check extension needs `Projection::project_and_l2_sq_i32` on the prover and `eval_transpose_at_point` on the verifier. `dev` has only the plan types from #518. Nothing on `dev` calls the new code yet, so no protocol path changes.

## Testing

- [x] Ran tests for modified crates
- [x] `cargo fmt --all --check` passes
- [x] Relevant `cargo clippy` mode passes

From a clean, private target directory on this branch:

- `cargo test --release -p akita-projection --features parallel --lib`: 41 passed, 3 ignored. Same with `--no-default-features` and with default features.
- The native x86 step as it now is (`AKITA_REQUIRE_PROJECTION_BACKEND=Avx2`, `-C target-cpu=x86-64-v3`, `--features simd`): 41 passed, 3 ignored. With `-C target-cpu=native` on an AVX-512 host: 40 passed, 1 failed (`q64_ext2_sampled_and_streamed_point_evaluation_match_dense_column`), which is the limitation above.
- `cargo clippy -p akita-projection --all-targets --features parallel -- -D warnings`: clean.
- `scripts/check-crate-deps.sh akita-projection`: passes.
- Independent review probes (not committed): slab and point evaluators against dense columns and an independent multilinear evaluation on 45 plans over both moduli; the forward pass on the portable, AVX2 and AVX-512 kernels against an `i128` reference including the cap boundaries; malformed and boundary inputs return typed errors and do not panic.
- Proof bytes: `akita-projection` has no dependents on `dev`, so no proof path changes. `golden_proof_digests` was not rebuilt on this head.

Not run locally: the NEON kernels (x86-64 host). CI on the previous head ran them natively with the NEON kernel required.

## Security Considerations

- [x] Verifier acceptance behavior is unchanged, or the intended change is specified.
- [x] Verifier-reachable malformed inputs return typed errors instead of panicking.
- [x] Transcript labels, challenge order, and domain separation are unchanged, or the intended change is specified.
- [x] Serialization changes preserve canonical decoding and bounded untrusted input handling.
- [x] New dependencies, Git dependencies, or CI actions are justified and pass supply-chain policy.
- [x] Unsafe code is unchanged, or each new unsafe block has a local safety argument.

The crate is not yet reachable from the prover or verifier. The SIMD kernels carry `unsafe` blocks from #503 with their safety comments unchanged. The certification status of the pinned projection constants is a separate, known question and is not changed here.

## Breaking Changes

None

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_014QLEQRJLHauGrR8xoW7WWF
