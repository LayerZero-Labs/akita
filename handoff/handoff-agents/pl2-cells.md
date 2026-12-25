# Handoff: pl2-cells (seam S2)

Worktree `/home/user/wt/pl2-cells`, branch `quang/pl2-witness-cells-seam`, base
`b7a5e0053` (old `dev`; not rebased, the lead will). Working tree clean. Nothing
pushed, no PR, nothing written to GitHub. No process of mine is running.
Target directory: `CARGO_TARGET_DIR=/home/user/targets/pl2-cells` (only this one was used).

## Done (two local commits)

1. `69ebc6d2f refactor(cpu-backend): one read path for the recursive witness coefficients`
   (8 files). `RecursiveWitnessFlat` moved into `opaque/recursive/witness/opening_and_flat.rs`,
   storage field private. One accessor per layer: `RecursiveWitnessFlat::packed_digits()`,
   `SuffixWitnessView::packed_digits()`. Removed `digit()`, `digits()`,
   `packed_representation_parts()`, `SuffixWitnessView::digit()`. No enum (one variant would
   dispatch nothing).
2. `997c19a32 refactor(params): derive honest fold magnitudes and size prover storage from them`
   (6 files).
   - New `crates/akita-params/src/schedule/bounds.rs`: `HonestMagnitudes { coeff_abs,
     fold_response_abs }`, `CommittedGroupParams::witness_coeff_abs()`,
     `CommittedGroupParams::honest_magnitudes(predecessor_coeff_abs: Option<u64>)`,
     `FoldSchedule::validate_fold_response_capacity(extension_degree, capacity)`; 2 unit tests.
   - `opaque/witness_build/finalize.rs`: `CpuRecursiveWitnessBuilder::new(len, coeff_abs)` is
     the only storage-width decision; width = two's-complement bits of `[-coeff_abs, coeff_abs)`
     (same width as before for every basis 1..=8).
   - `opaque/decompose_fold.rs`: `FOLD_RESPONSE_ABS_CAPACITY = i32::MAX`.
   - `opaque/admission.rs`: `prepare_executor` calls
     `plan.validate_fold_response_capacity(E::DEGREE, FOLD_RESPONSE_ABS_CAPACITY)`; 2 tests
     (all 23 shipped families pass; a synthetic over-bound schedule gets `UnsupportedSchedule`).

Names follow the lead's decisions: `HonestMagnitudes`, "coefficient", "storage width",
"projected L2 norm check".

## Finding: the i32 fold-response accumulator

**No shipped schedule can overflow.** Exact bound per accumulator (response
`z = sum c_{p,b} * s_{p,b}`):

| Accumulator | Type | Today | True bound |
|---|---|---|---|
| per-polynomial, per-chunk tile accumulator (`poly_helpers/decompose_fold_partitioned.rs`, scalar/SIMD/rotated) | `i32` | unchecked `+=` | source bound x blocks in chunk x challenge L1 |
| narrow tile accumulator | `i16` | exact per-challenge guard (`digit bound x mass <= i16::MAX`) | guarded |
| one-hot fused accumulator (`sources/onehot/decompose_fold.rs`) | `i32` | unchecked, sums over ALL polynomials | 1 x polynomials x blocks x L1 |
| sum over polynomials and chunks (`opaque/fold.rs`) | `i32` | `checked_add`, typed error | source bound x polynomials x live blocks x L1 |

Source bound: `2^(inner log basis - 1)` for root groups and setup prefixes; for a recursive
fold's own group it is the predecessor's witness bound `2^(witness_log_basis - 1)`, doubled
under `TensorSubfieldProjection` (each packed coefficient is a sum/difference of at most two
witness coefficients; the recursive kernel ignores the inner basis and uses stored extrema).
The terminal fold uses the same rule.

Largest value over the 23 shipped artifacts (798 group-levels + 126 terminal folds):
**2,080,374,784** (`fp128_dense`, row 10, root: inner basis 16, 2048 blocks, 1 polynomial,
L1 31) vs `i32::MAX` 2,147,483,647: margin 3.2 %. Independent recomputation:
`python3 -I /tmp/claude-0/s/069108245065/scratchpad/pl2-cells-logs/scan4.py artifacts/schedules`
-> `checked 924 over i32 0`.

Not re-derived: internal lane arithmetic of the narrow kernels (`shifted_accum.rs`,
`windowed_accum.rs`, ~2,000 lines); they run only under the `i16` guard. The `binary`-feature
root path was not audited.

## Pushback on the design (21-architecture.md A.6)

- Its model omits the polynomial count, the tensor doubling and the terminal fold. The shipped
  maximum is unchanged.
- `cell_abs` conflates two magnitudes: the witness a fold emits (storage width) and the source
  a fold reads (fold response; up to 2^15 at a root).
- The check is NOT in `FoldSchedule::validate_structure`. That runs at catalog admission on
  the verifier (`TrustedScheduleCatalog::new` -> `audit_resolved_schedule`), so it would change
  which catalogs verify (branch contract rule 4), and `i32` is a CPU-backend private type.
  The law lives in `akita-params`; the capacity and the call are in the CPU backend.
- Still one intended behaviour change: the CPU prover now refuses an over-capacity
  caller-supplied schedule. Strictly this is a bug fix, not a pure seam.

## Verified (all on `997c19a32`, in the worktree, private target dir)

- `cargo fmt --all --check` -> exit 0
- `cargo clippy -p akita-params -p akita-cpu-backend --all-targets --release --no-default-features --features <F> -j 2 -- -D warnings` -> exit 0 for
  `F` = `parallel,disk-persistence,transcript-keccak`; `transcript-keccak`;
  `parallel,disk-persistence,transcript-keccak,dev-protocol`; `binary,transcript-keccak`
- `cargo clippy -p akita-pcs --all-targets --release --no-default-features --features parallel,response-model-diagnostics,transcript-keccak -j 2 -- -D warnings` -> exit 0
- `RUSTDOCFLAGS="-D warnings" cargo doc -q -p akita-params -p akita-cpu-backend --release --no-deps --no-default-features --features parallel,disk-persistence,transcript-keccak -j 2` -> exit 0
- `cargo test --release -p akita-params --lib --no-default-features --features parallel,transcript-keccak -j 2` -> 312 passed, 0 failed
- `scripts/check-rust-file-lines.sh` -> passed

Logs: `/tmp/claude-0/s/069108245065/scratchpad/pl2-cells-logs/`.

## NOT verified

- `cargo test -p akita-cpu-backend --lib ...`: the test binary never built. rustc was
  OOM-killed (shared memory cgroup) at 9-11 GB in 6 attempts: release `-j 2`, release `-j 1`,
  dev `opt-level=1`, dev with the crate at `opt-level=0`. So the two new `admission.rs` tests
  and the witness tests compile (clippy) but were never executed.
- `cargo test --release -p akita-pcs --test integration golden_proof_digests -j 1`: the
  `integration` test binary was OOM-killed the same way (9.3 GB). Byte neutrality is argued,
  not measured.
- `scripts/generate-schedule-artifacts.sh` drift: not run (planner calls nothing that changed).
- No before/after timing (no hot-path signature changed).
- Pre-existing: `cargo clippy -p akita-cpu-backend --all-targets --features response-model-diagnostics`
  fails with E0283 at `opaque/opening_tests.rs:286` on the base commit too.

## Next steps

1. On a machine or moment with >= 12 GB free for one rustc: run the cpu-backend unit tests and
   the golden proof digests (commands above). If an existing test builds a synthetic schedule
   over the capacity and goes through `prepare_executor`, it will now fail: inspect it.
2. Run the artifact drift script; expect no diff.
3. Tracking issue: none exists for the projected L2 norm check; the `Extension seam:` comments
   carry no issue number yet.
4. Port to `main`: every cpu-backend file applies unchanged except
   `arithmetic/field_reduction.rs`; `akita-params/src/{lib.rs,schedule.rs}` need their
   re-export hunks re-applied by hand.
5. PR draft `/tmp/claude-0/s/069108245065/scratchpad/pr/pl2-cells.md` is current for
   `997c19a32`; update its "NOT RUN" list after step 1.
6. Left untouched by design: writer-side `Deref<PackedSignedDigitWriter>`, Stage-2
   `CpuRelationHandle.packed`, `DigitBlocks`, the 28 width-validator call sites.
