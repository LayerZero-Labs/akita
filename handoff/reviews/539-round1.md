# Review of #539, round 1 (preview, no GitHub writes)

- PR: LayerZero-Labs/akita#539 "refactor: relation geometry without a digit-range plan, and a plan step before the ring-switch challenges" (draft, labels `no-spec`, `run-full-tests`).
- Head `08a0615d8a88cf80615b0415eb07a3521718c4e5`, base `dev` at `3779680b0` (merge base = dev tip). 3 commits: `cb5c9d163` (seam 1), `ac241ffda` (seam 2), `08a0615d8` (comment-only: issue number in seam comments).
- Sources read: PR body, issue #538, `docs/branches.md`, `AGENTS.md`, `.github/skills/ai-pr-review/SKILL.md` + `references/review-rubric.md`. PR discussion: only the doc-blast-radius bot comment; no review threads.
- Worktree `/home/user/wt/review-539` (deleted at the end); target dir `/home/user/targets/review-539` (deleted).

## Verdict

No BLOCKER or MAJOR. Behaviour preservation holds; CI's full test pass (including `golden_proof_digests`) is green on the head. Remaining findings: 3 MINOR (stale Book step, no `main` PR yet, triplicated plan composition, which is inherited), 3 NIT, plus inaccuracies in the PR description. Usefulness: **supported**. Both changes are needed by the projected L2 extension. They also simplify the verifier, which no longer reads the witness layout back out of the relation evaluator (that accessor is deleted), and they remove three `DigitRangePlan::new` calls whose result no range proof used.

## Behaviour preservation: what I verified and how

### Seam 1: `RelationRangeImagePlan` without `DigitRangePlan`

Sites that lost `DigitRangePlan::new` (base line numbers): prover `ring_switch.rs:123`, verifier `stages/relation_claim.rs:52`, CPU backend `recursive/witness/handles_and_relation.rs:279`. Also removed: the `plan.digit_range_plan().basis() != rs.b` clauses in `prove_stage1` (`sumcheck.rs:187`) and `prove_stage2` (`sumcheck.rs:584`).

- The removed clauses were tautologies. On the prover, `rs.b = 1 << lp.open().digits.log_basis` and the plan's range plan was `DigitRangePlan::new(1 << lp.open().digits.log_basis)`, both built in the same `ring_switch_finalize` call. `DigitRangePlan` holds only `log_basis: u8` (`akita-params/src/layout/digit_range.rs:135`).
- **An unsupported basis is still refused first, by the same check, on both sides.** Both sides call `transcript_instance_descriptor` before any fold: prover `prove/root.rs:40`, verifier `fold/verify.rs:263`. That call reaches `derive_transcript_grinding_plan_from_public_shape` → `append_nonterminal`, which runs for level 0 and for every recursive fold and calls `DigitRangePlan::new(basis)` at `akita-params/src/transcript_grinding/plan.rs:251-255`. This was already the first rejection point before the PR, so the reported error does not change.
- The same rejection also happens later, before or inside each fold:
  - `nonterminal_level_layout` (`proof_size.rs:173`): prover `prove/fold/mod.rs:568`; verifier `fold/ordinary_root.rs:144` and `fold/suffix.rs:283`.
  - Per fold: `verify_stage1` (`stages/stage1.rs:246-247`), `prove_stage1` (new, `sumcheck.rs:192`) and the `prove_fold` proof-shape cross-check (`mod.rs:637`).
- CPU `begin_stage1` (`opaque/mod.rs:482`): the comparison changed from `plan.digit_range() != expected.digit_range_plan()` to a comparison of `log_basis` with the admitted level. The two are equivalent:
  - The retained plan was built from the build-handle level, and `begin_recursive_witness` enforces that this level equals the admitted schedule level (`opaque/mod.rs:264`, `expected != level`).
  - `PhysicalResponsePlan::new(level, expected)` in the same condition already used the schedule-derived `level`.
- CPU `begin_stage2` (`opaque/mod.rs:645`) no longer compares a basis inside the plan-equality check. Stage 2 now receives `rs.b` directly (`sumcheck.rs:593`). This is the same `rs` value that `begin_stage1` checked against the admitted level for the same fold, so the real flow is unchanged. It is a backend-internal cross-check, not verifier soundness.
- No stale references remain: `rg "digit_range_plan\(|RelationRangeImagePlan::new"` over the repo, including metal, zk, profile and benches. Docs and Book have no other references.

### Seam 2: plan step before the ring-switch draws

**Prover** (`ring_switch.rs:54-118` plan step, `:124-` finalize; called from `prove/fold/mod.rs:616-635`):
- The order of fallible steps is unchanged except for the dropped `DigitRangePlan::new`: validate groups → capacity → manifest length → segment layout → address geometry → alignment → gamma → `RelationRangeImagePlan::new` | backend prepare → metadata check → alpha → tau0 → tau1 → semantics.
- Nothing runs between the two calls.
- `coefficient_count` in base equals `geometry.relation_coefficient_block_len()` in head, and `witness_len` equals `plan.witness_layout().live_coeff_len()`, which is the same `WitnessLayout` the plan stores.
- The plan step touches neither the transcript nor the backend.

**Verifier** (`stages/ring_switch.rs:92-155`; called from `fold/mod.rs:126-142`):
- Moved ahead of the alpha draw: the shape checks (geometry, group points, claim count, segment layout, address geometry, `w_len`). Also moved ahead: `RelationRangeImagePlan::new`, which used to run in `prepare_relation_claim`, after the tau draws, the gamma check, evaluator preparation, compression weights, `b`, and the relation claim.
- Every moved step is a pure function of setup, schedule, statement, relation instance and `w_len`. None reads the transcript. Before and after the PR, nothing else touches the transcript between `receive_next_witness` and alpha. So the transcript is unchanged and the accept set is unchanged: the same conjunction of order-independent pure checks plus the same draws at the same positions. Only error precedence can change.
- The plan's inputs equal the base's:
  - **Witness geometry.** Base used `relation_geometry` from `validate_fold_payloads`, i.e. `for_level(lp, opening_shape, E::DEGREE)`. Head uses `for_level(lp, relation.opening_batch(), relation.extension_degree())`. `RingRelationInstance::new` is called with `E::DEGREE` and `prepared.opening_shape.clone()` (`fold/relation_instance.rs:131-139`) and stores them unmodified (`ring_relation.rs:271-279`).
  - **Layout.** Base used the evaluator's layout, `segment_layout(lp, Some(w_len))`. Head uses `segment_layout(lp, None)`. `Some` only adds a capacity check (`ring_relation.rs:490-497`), and the layout is identical.
  - **Address geometry.** Same computation in both.
- The verifier's `w_len` inside `ring_switch_verifier_with_challenges` is now taken from the plan. It equals `prepared.w_len` by the plan step's check.

### Tests and CI on the head

**CI `Test`** (job 159942642245, run on merge `3c55de8` = head into `3779680b0`): **success**.
- 2579 tests run, 2579 passed, 30 skipped.
- `akita-pcs::integration golden_proof_digests::clear_catalog_rows_keep_their_golden_digests` PASS in 7.1 s. It really proved: the early return applies only under `keccak256-digests`, and CI uses SHA3 digests.
- `proof_stream_smoke::dense_fp128_roundtrip`, `onehot_fp128_roundtrip` and `onehot_fp32_roundtrip` PASS.

**Other CI:**
- Clippy (all four configs), Format, Doc guardrails, Rust file line cap, Documentation, Portable x86 verifier check, Portability gate, Socket: success.
- `Test dev protocol` and the remaining jobs are reported in the CI addendum at the end.

**Local** (release, via acargo, `-j 2`): `cargo test -p akita-types -p akita-verifier --lib`. Results: 415 passed / 1 ignored, and 125 passed.

**Not compiled locally:** `akita-pcs`, `akita-cpu-backend` and `akita-prover` test binaries. No finding depends on them.

## Findings

### F1 (MINOR): the Book's `verify_fold` walk is stale
- **Where:** `book/src/how/verification.md:114-115`. The file is not in the diff; anchor the comment at `crates/akita-verifier/src/fold/mod.rs:134`.
- **Evidence:** step 3 says "replay the ring switch (`stages/ring_switch.rs`) and derive the relation claim and range-image plan (`stages/relation_claim.rs`)". After this PR the plan is built by `ring_switch_relation_plan` before alpha, and `relation_claim.rs` only derives the claim and the packing semantics. The doc-blast-radius bot lists this file.
- **Fix:** step 3 → "derive the fold's relation/range-image plan (`ring_switch_relation_plan`), replay the ring-switch challenges (`ring_switch_verifier`), then derive the relation claim (`stages/relation_claim.rs`)".
- **Inline:** `[P3] the Book's walk of verify_fold (book/src/how/verification.md, step 3) still says the range-image plan comes from stages/relation_claim.rs. it's built here now, by ring_switch_relation_plan before alpha. can we update that step in this PR?`

### F2 (MINOR, process): no `main` pull request for a seam
- **Where:** PR level; no inline anchor.
- **Evidence:**
  - `docs/branches.md` sends extension seams to `main` ("Land seams on main first"). Carrying a seam on `dev` is described for a seam whose `main` PR is in review, and the footprint rule says each `main` file that `dev` changes SHOULD be "a carried seam with an open pull request against main".
  - The body says "they should also be proposed to `main`", and no such PR exists.
  - The patch does not apply to `origin/main`: `git apply --check` fails on `relation_tests.rs`, `coefficient_packing_terms_tests.rs`, `prove/fold/sumcheck.rs`, `akita-verifier/src/relation/mod.rs` and `stages/stage2.rs`, because `dev` carries other changes in those files. The `main` version therefore needs a real port.
- **Fix:** open the ported `main` PR and link it from this PR and from #538 before merging into `dev`. Alternatively, record explicitly in #538 that the `dev` copy comes first.

### F3 (MINOR, inherited): relation-plan composition is written three times
- **Where:**
  - prover `ring_switch.rs:84-118`
  - verifier `stages/ring_switch.rs:139-155`
  - CPU backend `handles_and_relation.rs:265-288`
- **Evidence:**
  - All three compose `segment_layout(lp, None)` → `lp.relation_address_geometry(batch, ext, ring_dim, live_coeff_len)` → `RelationWitnessGeometry::for_level(lp, batch, ext)` → `RelationRangeImagePlan::new`. This is the duplication across siblings that AGENTS.md's single-source rule forbids. The prover even mixes `E::DEGREE` (`for_level`) with `instance.extension_degree()` (address geometry).
  - The PR's reason for not sharing a constructor ("it would reorder the interleaved checks") is weak. On the prover, the interleaved failures are `Internal` and unobservable, and the alignment check is repeated inside `new()`. On the verifier, the only reorder would be `new()`'s checks against the `w_len` check, which are both pre-alpha. That is the same class of error-precedence change the PR already accepts.
  - The backend's separate derivation does give `begin_stage2` a cross-check (`opaque/mod.rs:645`). A shared constructor keeps that check meaningful, because the inputs still come from different sources (manifest ring dimension vs schedule).
  - The count is unchanged (3 → 3), so this is not a regression.
- **Fix:** add `RelationRangeImagePlan::for_relation(relation, lp, opening_ring_dim)` in `akita-types`; each caller keeps its own extra checks. A follow-up is acceptable.
- **Inline (at `handles_and_relation.rs:279`):** `[nit] this is the third copy of the plan composition (segment_layout → relation_address_geometry → for_level → new), next to the two ring_switch_relation_plan steps. a RelationRangeImagePlan::for_relation(relation, lp, ring_dim) in akita-types would give the rule one owner and still leave this as an independent cross-check, since the ring dim comes from the manifest here. fine as a follow-up.`

### F4 (NIT): the prover plan step's inputs are looser than before
- **Where:** `crates/akita-prover/src/protocol/ring_switch.rs:57,61-62`
- **Evidence:**
  - The witness length is checked as a bare `usize`. `ring_switch_finalize` then takes the handle separately, and nothing ties `witness_handle` to `relation_plan` any more. Before the PR, the same function checked the handle it prepared. The CPU backend re-checks (`handles_and_relation.rs:353`); other backends need not.
  - The step also validates prepared groups and the gamma length. Neither is geometry. The verifier's step does neither and checks gamma after the tau draws.
- **Fix:** in `ring_switch_finalize`, check `witness_handle.manifest().logical_len() == relation_plan.witness_layout().live_coeff_len()`, or pass the manifest. Optionally move the group and gamma validation into finalize; prover error order is unobservable.
- **Inline:** `[nit] the length is checked here as a bare usize, and ring_switch_finalize then takes the handle separately, so nothing ties the prepared handle to the plan any more (the CPU backend happens to re-check it). can finalize assert witness_handle.manifest().logical_len() == relation_plan.witness_layout().live_coeff_len()?`

### F5 (NIT): dead and redundant checks moved into the new seam functions
- **Where:**
  - verifier `stages/ring_switch.rs:102-104,135-137`
  - prover `ring_switch.rs:98-106`
- **Evidence:**
  - Verifier: `num_polys` and `num_claims` are both `relation.opening_batch().num_total_polynomials()`, so the check never fires.
  - Prover: the alignment check is repeated by `RelationRangeImagePlan::new` (`relation_range_image.rs:454-466`).
  - Both checks are inherited, but the PR creates these functions as the seam.
- **Fix:** delete both while moving.
- **Inline (verifier):** `[nit] num_polys and num_claims are the same expression, so this check can't fire. since this function is new, can we drop it while moving?`

### F6 (NIT, report only): the Stage 1/2 cross-checks are now tautologies by construction
- **Where:** `sumcheck.rs:185-191,582`
- **Evidence:** `rs.relation_address_geometry` and `rs.witness_len` are copied from the plan in `ring_switch_finalize`.
- **Fix:** read them from the plan, drop the two fields from `RingSwitchOutput`, and delete both checks. This is optional and outside the seam's scope.

### F7 (description accuracy): PR level
- "All at head `b6f76da25`" names a pre-rebase SHA. `git range-diff` shows patches identical to `cb5c9d163` and `ac241ffda`, and the head adds a comment-only commit. Update the SHA, the test checklist, and the "Not yet run" list: CI has now run the heavy suites, and `binary_end_to_end` runs in CI's binary job.
- Error precedence: plan construction moved ahead of the tau draws, the gamma check, evaluator preparation, compression weights and the relation claim, not only ahead of alpha. The phrase "whose alpha draw would also have failed" understates this. The accept/reject claim is correct.
- "Breaking Changes: None" contradicts the public signature change of `RelationRangeImagePlan::new` and the removal of `digit_range_plan()` in `akita-types`. Say instead: a public API change with no external callers.

### Other observation (not for GitHub)
Commits `cb5c9d163` and `ac241ffda` carry a different model trailer from the one this machine's rules require. Make sure the squash-merge message carries the required trailers.

## Could not verify
- No byte comparison against `main` was run. `docs/branches.md`'s enforcement-gap rule predates the golden test; `golden_proof_digests` now pins proof bytes on `dev` and passed.
- Extension-side adequacy of the seam: whether the plan step gives the projected L2 mode everything it needs before alpha. No extension code exists yet.

## CI addendum (final, head `08a0615d8`)
- All CI jobs are complete.
- **Full tests:** `Test` passed: 2579/2579, including `golden_proof_digests` and `dense_fp128_roundtrip`. `Test dev protocol` passed. `Full tests gate` (run 159950780560) passed. `Test timing` passed.
- **CI workflow:** every job passed, including:
  - `Binary trinomial arithmetic and relation bridge`, which runs `cargo test --release -p akita-pcs --test binary_end_to_end --features parallel,binary,transcript-keccak`: 44 passed.
  - `Schedule artifact drift` and `Dev protocol schedule artifact drift`.
  - `Transcript semantics` and `Proof channel roundtrips` (blake2b and keccak).
  - `Fuzz Akita targets`, `AVX-512 IFMA exact NTT (emulated)`, `Native AArch64 NEON kernels` and `Native x86-64 AVX2 kernels`.
- **Two failure entries, neither caused by this PR:**
  - A `Full tests gate` failure (159942520094) from the first, cancelled run. A later gate run passed.
  - `Spec Review Request` (pull_request_target) ended in `startup_failure`. It does the same on `quang/pl2-euclidean-outer-keys`, `quang/pl2-witness-cells-seam` and `quang/z2-zk-seams`, so the cause is the workflow, not this code.
