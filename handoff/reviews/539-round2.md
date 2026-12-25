# Review of #539, round 2 (preview, no GitHub writes)

- PR: LayerZero-Labs/akita#539, draft, labels `no-spec`, `run-full-tests`, base `dev` at `3779680b0` (= merge base = dev tip).
- Head reviewed: `401c17fc595e0d3923f14445d5232ac22963eb5e`. Round 1 head: `08a0615d8`. New commits: `b4aec1247` (`RelationRangeImagePlan::for_relation`), `a2f467f51` (handle tied to plan; `RingSwitchOutput` copies removed), `401c17fc5` (Book step).
- The first three commits are unchanged: `08a0615d8` is an ancestor of the head.
- Sources: the PR body, issue #538 (body records the owner's dev-only decision), AGENTS.md, the review skill, and the round-1 report.
- PR discussion: three bot comments only (doc blast radius, test timing, large-PR spec warning). No reviews and no inline threads.
- Worktree `/home/user/wt/review-539-r2` (deleted at the end). No local Cargo build was run, so no target directory was created.

## Verdict

**No BLOCKER or MAJOR remains.** Every round-1 code finding is fixed. F2 is closed by the owner's decision.

CI is fully green on the head: all 50 check runs succeeded or were skipped. That includes `Test` with 2579/2579, `golden_proof_digests` and `dense_fp128_roundtrip`, and `binary_end_to_end` with 44 passed.

What remains:
- one description inaccuracy (D1) and one stale testing line (D2);
- three report-only observations, none worth an inline comment.

**Usefulness:** still supported. The new commits give the plan composition one owner, delete one always-false check, one unreachable check and two tautological checks, and remove two copied fields. Net change: −25 lines.

## Round-1 findings against the code

| ID | Round 1 | Status at `401c17fc5` | Evidence |
| --- | --- | --- | --- |
| F1 | MINOR: stale Book step | **fixed** (`401c17fc5`) | `book/src/how/verification.md:114-118` now says: plan from `ring_switch_relation_plan` (draws no challenge), then `ring_switch_verifier`, then `stages/relation_claim.rs`. This matches `fold/mod.rs:134-142`. `book/src/how/verifying/stage2.md:118-119` ("relation claim in relation_claim.rs") is still accurate. CI `Doc guardrails` and `Documentation` passed. |
| F2 | MINOR: no `main` PR | **closed by decision** | The #538 body says: "Decision by the project owner: these seams land on `dev` for now…". The PR body's Summary and Open items say the same. |
| F3 | MINOR: plan composed three times | **fixed** (`b4aec1247`) | `akita-types/src/proof/relation_range_image.rs:428-454` adds `for_relation`. The callers are prover `protocol/ring_switch.rs:81`, verifier `stages/ring_switch.rs:133-134` and CPU `handles_and_relation.rs:266-270`. The `E::DEGREE` / `extension_degree()` mix is gone. |
| F4 | NIT: handle not tied to plan | **fixed** (`a2f467f51`) | `ring_switch_finalize` checks `witness_handle.manifest().logical_len()` against the plan's `live_coeff_len()` (`ring_switch.rs:122-126`). The optional move of the group and gamma validation was not done; that is acceptable. |
| F5 | NIT: two checks that can never fail | **fixed** | The verifier's `num_polys != num_claims` check is deleted. The prover's alignment check is deleted. It was also unreachable for a further reason, see D1. |
| F6 | NIT: unreachable Stage 1/2 "disagrees with the plan" checks | **fixed** (`a2f467f51`) | The two fields are removed from `RingSwitchOutput`, and both checks are deleted from `sumcheck.rs`. |
| F7 | description | **mostly fixed** | The SHA, the Breaking Changes section and the error-precedence text are now right. New inaccuracies: D1 and D2. |

## Behaviour preservation of the incremental diff

### `for_relation` keeps every value

`for_relation` performs the same four calls as the old copies, with the same arguments:
1. `relation.segment_layout(level, None)`;
2. `level.relation_address_geometry(batch, relation.extension_degree(), ring_dim, live_coeff_len)`;
3. `RelationWitnessGeometry::for_level(level, batch, relation.extension_degree())`;
4. `new(...)`.

- **Verifier:** identical arguments to base `stages/ring_switch.rs` (base `for_level` also used `relation.extension_degree()`, and the ring dimension is `replay.opening_ring_dim`).
- **CPU backend:** identical arguments; the ring dimension is still `self.manifest.commitment_ring_dimension()`.
- **Prover:** `for_level` previously used `E::DEGREE`, and now uses `instance.extension_degree()`. The two are equal:
  - `instance` comes from `PreparedFold`, which only `prepare_fold` builds (`fold/mod.rs:313`; the suffix path, `suffix.rs:~581`, also goes through `prepare_fold::<F, E, B, C>`).
  - `prepare_fold` calls `RingRelationProver::prepare::<F, E, B, C>`.
  - `prepare` builds `RingRelationInstance::new(group_openings, PointF::DEGREE, …)` with `PointF = E` (`ring_relation.rs:439-441`).
  - `extension_degree()` returns the stored field (`akita-types/src/proof/ring_relation.rs:314`).
- The only production callers of `RelationRangeImagePlan::new` are now inside `for_relation`. The remaining callers are tests (`stage2.rs` and `evaluation_trace.rs` test modules, fixtures).

### Order of checks (acceptance and transcript)

- **Verifier.** Old order: `segment_layout` → address geometry → `w_len` check → `new`. New order: `segment_layout` → address geometry → `for_level` → `new` → `w_len` check.
  - The `for_level` call repeats one that already succeeded at line 102, so it is deterministic.
  - All of these steps are pure and run before alpha. None touches the transcript, and they draw nothing.
  - `w_len` comes from the schedule (`ordinary_root.rs:102,166`: `root_lp.output_witness_len`; `suffix.rs:302`). `new()`'s inputs come from the setup, the schedule and the statement. So the accept set is unchanged. Only the reported error changes, and only for inputs where both fail, which no honest prover can prove.
- **Prover.** The witness-length check and the gamma check now run after `new()`. All of these errors are `Internal` or `InvalidSetup`, and none is visible to a verifier.
- **CPU backend.** The manifest-length check now runs after plan construction. This is internal. The `already initialized` check still runs first, and the test at `relation_tests.rs:109-131` hits it. CI ran it: PASS.
- **Deleted prover alignment check.** It was unreachable even before this PR: `RelationAddressGeometry::new_with_coefficient_block` (`akita-params/src/layout/relation_address.rs:115-125`) rejects `!live.is_multiple_of(block)` while `relation_address_geometry` runs, which precedes that check. Deleting it changes nothing.

### The removed `RingSwitchOutput` fields keep every value

- In base, `ring_switch_finalize` set `witness_len = relation_plan.witness_layout().live_coeff_len()` and `relation_address_geometry = relation_plan.relation_address_geometry()`. These are context lines of the diff, still at `ring_switch.rs:120-121`.
- No code mutates either field (`git grep` over prover, CPU and metal at `08a0615d8`). Both fields were `pub(crate)`, so the re-export of `RingSwitchOutput` from `lib.rs:49` keeps its public shape.
- `prove_fold` passes the same `&relation_range_image_plan` to finalize (`mod.rs:629`), to `prove_stage1` (`:679`), to `prepare_relation_sumcheck` (`:695`) and to `prove_stage2` (`:727`). So every read through the plan returns the same value:
  - span field `coeff_count`, at `:416`;
  - the semantic trace, at `:486`;
  - the Stage 3 geometry, at `:698`;
  - Stage 1's `ValidatedStage1Plan` length, at `sumcheck.rs:210`;
  - Stage 2's geometry, at `sumcheck.rs:571`.
- The deleted Stage 1/2 checks compared values with their own copies. `new()` enforces `digit_witness_domain.live_len() == live_coeff_len` (`relation_range_image.rs:483-490`).

### The new `AkitaError::Internal` in `ring_switch_finalize` cannot be reached by an honest run

- `prove_fold` passes `next_witness.manifest().logical_len()` to the plan step (`mod.rs:619`). The plan step already rejects a value different from `live_coeff_len()` (`ring_switch.rs:82-88`).
- `prove_fold` then passes `&next_witness` and the same plan to finalize (`mod.rs:626-635`). Nothing runs between the two calls.
- `RecursiveWitnessHandle::manifest(&self)` is documented as "Immutable public geometry" (`backend/handles.rs:137-140`).
- `ring_switch_finalize` has no other caller.
- The check runs before `prepare_relation_witness` and before any draw, so the transcript is untouched.

## Findings

### D1 (NIT, PR description): wrong claim about the misaligned-witness error
- **Where:** the PR body, under "One constructor": "A misaligned witness on the prover is now reported by `new` (`InvalidSetup`) instead of by the deleted duplicate (`Internal`)."
- **Evidence:**
  - `lp.relation_address_geometry` → `RelationAddressGeometry::for_relation` → `new_with_coefficient_block` already rejects misalignment, with `InvalidSetup("relation witness does not admit one aligned coefficient block")` (`akita-params/src/layout/relation_address.rs:115-125`).
  - That call ran before the deleted check in base (base order: `segment_layout` → length check → `relation_address_geometry` → alignment check), and it still runs before `new()`.
  - So neither the deleted check nor `new()`'s alignment check (`relation_range_image.rs:492-497`) can fire on this path, and the reported error does not change.
- **Fix:** replace the sentence with: "The deleted coefficient-alignment check could not fire: `relation_address_geometry` already rejects a misaligned witness with `InvalidSetup`, before and after this PR."
- **Inline:** none. This is a description edit.

### D2 (NIT, PR description): the testing section is stale
- **Where:** the PR body, "Testing".
- **Evidence:** it says "CI on the new head `401c17fc5`: pending", and "Ran tests for modified crates" is unticked. CI has finished green, with the results in the CI section below.
- **Fix:** tick the box and replace "pending" with the results.

### Report-only observations (not proposed for GitHub)
- **O1. The plan step's bare `witness_len` check duplicates finalize's new handle check on the only call path** (`ring_switch.rs:82-88` and `:122-126`).
  - Each check guards its own function's input contract, and the plan step's doc says it checks "the bound successor witness". That matters for the extension, which runs between the two calls.
  - Cost: one integer comparison per fold. Dismissed.
- **O2. `use crate::backend::RecursiveWitnessHandle;` is imported inside the function body** (`ring_switch.rs:117`).
  - Elsewhere in the crate this trait is imported at module top (`prove/fold/commitment.rs:2`, `prove/mod.rs:5`) or called fully qualified (`ring_relation.rs:468`).
  - Cosmetic.
- **O3. Repeated geometry derivations.**
  - The verifier's plan step derives `RelationWitnessGeometry::for_level` for its group loop (`stages/ring_switch.rs:102-103`), and `for_relation` derives it again.
  - Inside `for_relation`, `for_level` runs twice (once inside `CommittedGroupParams::relation_address_geometry`, `params.rs:472-473`), and `new()` re-derives the address geometry to compare it (`relation_range_image.rs:472-480`).
  - Calling `RelationAddressGeometry::for_relation` directly would skip the `validate_opening_batch` call at `params.rs:471`. Keeping the old composition is the right choice for an exact-equivalence refactor.
  - Cost: per-fold layout rebuilds; negligible. Not raised.
- **Trailers.** The new commits carry the required trailers. `cb5c9d163` and `ac241ffda` still carry another model trailer (round-1 note), so the squash message should use the required ones.

## PR description: claims checked
- **Behaviour:** "same proofs, same transcript, same bytes" holds by the analysis above and by `golden_proof_digests` passing on the merge commit. It ran a real proof (6.1 s, features without `keccak256-digests`).
- **Constructor and callers** (items 3 and 4, "One constructor", "Plan reads"): accurate, except D1. The claims checked:
  - the `E::DEGREE` equivalence;
  - which checks moved;
  - "none of the site checks' messages appears in a test" (`rg` over `crates/`);
  - "only test of `initialize_relation_plan` hits `already initialized`";
  - "the verifier's `w_len` and ring dimension come from the schedule".
- **Seam 1:** the list of range-plan construction sites, including the binary-root transports (`binary_root.rs:298`, `:368`), matches `rg DigitRangePlan::new`.
- **Seam 2:** "shape checks used to run just after the alpha draw" matches base `stages/ring_switch.rs` at `3779680b0`.
- **Process claims:**
  - Breaking Changes now lists the `akita-types` API changes correctly.
  - The audit-doc claim holds: `docs/verifier-panic-audit.md:24,50` name `ring_switch_relation_plan`, and the tests it cites still exist.
  - The #538 decision claim holds.

## CI on head `401c17fc5` (merge commit `bbc7885e` into `3779680b0`)
- All 50 check runs completed. Every one is `success`, except `Bench`, `Deploy Akita Book`, `Report` and `Report the nightly result`, which were `skipped`. `Spec Review Request` did not run this time.
- **`Test`** (job 159980639365, `cargo nextest … --features parallel,disk-persistence,catalog-gen,transcript-keccak`): 2579 run, 2579 passed, 30 skipped. Notable passes:
  - `akita-pcs::integration golden_proof_digests::clear_catalog_rows_keep_their_golden_digests`, in 6.08 s;
  - `proof_stream_smoke::dense_fp128_roundtrip`, `onehot_fp128_roundtrip` and `onehot_fp32_roundtrip`;
  - `opaque::relation_tests::witness_relation_plan_is_initialized_once_from_canonical_relation`.
- **`Test dev protocol`** (job 159980639339): 2576/2576 passed.
- **`Binary trinomial arithmetic and relation bridge`** (job 159980584481): `cargo test --release -p akita-pcs --test binary_end_to_end --features parallel,binary,transcript-keccak` gave 44 passed, 0 failed.
- **Gates and other jobs:** `Full tests gate`, `CI gate`, `Portability gate`, `Test timing`, Clippy, Format, Doc guardrails, Documentation, Rust file line cap, Schedule artifact drift (both), Transcript semantics (both), Proof channel roundtrips (both), Fuzz, and the NEON, AVX2 and AVX-512 jobs: all success.

## What I verified and how
- Read the full incremental diff `08a0615d8..401c17fc5`, and the head versions of the prover and verifier `ring_switch.rs`, the `prove_fold` call sites, `prove_stage1` and `prove_stage2`, CPU `initialize_relation_plan`, `RelationRangeImagePlan::{for_relation,new}`, `CommittedGroupParams::relation_address_geometry`, `RelationAddressGeometry::new_with_coefficient_block` and `RelationWitnessGeometry::for_level`.
- Compared with the base versions (`git show 08a0615d8:…` and `3779680b0:…`).
- Traced the prover's `instance` origin through both `prepare_fold` paths.
- Grepped for every reader and writer of the removed fields, every caller of the changed functions, the error strings in tests, and the documentation references.
- Read the CI job logs through `gh api`.
- Did not compile anything locally. CI covers every configuration the brief lists, and no finding depends on a local run.

## Could not verify
- Whether the seam is adequate for the extension: no projected-L2 code exists yet.
- No byte comparison against `main`. Seams stay on `dev` by decision. `golden_proof_digests` pins `dev`'s bytes and passed.
