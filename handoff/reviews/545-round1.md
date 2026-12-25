# Review of PR #545, round 1 (PREVIEW, no GitHub writes)

- PR: LayerZero-Labs/akita#545, draft. Reviewed commit `e0c14e180` (then based on #539's `401c17fc5`).
  During the review #539 was squash-merged into `dev` (`cb3c7787f`) and the PR head became
  `d48d7646c1ca735014ff5b81ff30c5d097b8bf1a` (merge of `dev`), base `dev`. Verified: `d48d7646c` and `e0c14e180`
  have the same tree (`bb1fdab94…`), and `git diff cb3c7787f d48d7646c` has the same stable patch-id
  (`c5581cc3…`) as `e0c14e180` — the diff against `dev` is exactly the reviewed commit (19 files, +289/−307).
  Labels `no-spec`, `run-full-tests`.
- Mode: PREVIEW per `.github/skills/ai-pr-review/SKILL.md` and `references/review-rubric.md`.
- Inputs read: PR body; issue #538 (owner decision: seams stay on `dev`); `docs/branches.md`; `AGENTS.md`;
  design note `research/21-architecture.md` (naming table, section A.2, row S3 of C.1).
- Worktree `/home/user/wt/review-545` at `e0c14e180` (deleted after review). No local cargo builds were run.
- No human review comments on the PR (two bot advisories only).

## Verdict

**No BLOCKER and no MAJOR.** Behaviour preservation holds by code trace for all four consumers, and CI on the
current head `d48d7646c` is fully green (golden proof digests, binary end-to-end, both schedule drifts — see
"CI evidence"). The two deleted cross-checks
could not fail for any input. The PR is useful: it removes three duplicate digit-range shape derivations, two
tautological run-time checks and a literal Stage 2 degree in the grinding plan, and it replaces an unchecked
`1usize << log_basis` that the old `nonterminal_level_layout` ran on the verifier path (`proof_size.rs:173` at base;
trusted parameters only) with `checked_shl`.

Open: one MINOR (a third tautological verifier check kept, and the payload lengths still derived outside the shape,
which also makes one sentence of the description wrong) and three NITs. Usefulness: **supported**.

## Behaviour preservation (verified by reading code)

### Proof size (`encoded_len`)
- Old `nonterminal_level_layout(base, chal, lp, geom, next)` (base `proof_size.rs:158-195`) computed: base-field
  check of the opening profile; `DigitRangePlan::new(1 << log_basis).route_shape(rounds, route)`; successor
  base-field check and `next_lp.outer_payload_geometry()`; `lp.opening_payload_geometry()`;
  `SumcheckShape::new(rounds, 3)`; stored `field_bytes(base)`, `field_bytes(chal)`.
- New `FoldProofShape::derive` (`proof_size.rs:89-121`) computes the same values from the same inputs; the
  profile field widths are stored in `PayloadShape::field_bits` (same accessors: `open().matrix.sis_modulus_profile()`
  and `next_lp.outer().matrix.sis_modulus_profile()`). `encoded_len(base, chal)` (`proof_size.rs:194-230`) first
  runs `validate_base_field_bits` (the same two comparisons) and then the identical byte arithmetic with
  `field_bytes(base)`/`field_bytes(chal)`; `next_outer_payload_coeffs()` returns 0 for `None` as before.
- Callers (`akita-schedules/src/runtime.rs:609-611`, `akita-planner/src/schedule_params/suffix_dp.rs:607-611`,
  three test files) pass the same widths they passed before.
- Only change for valid inputs: none. For invalid inputs, the base-field error now comes after derivation errors
  (stated in the PR).

### Grinding plan (`append_nonterminal`)
- Round count: old callers passed `relation_address_geometry(..).relation_point_variable_count()`; new callers pass
  the geometry and `append_nonterminal` takes the same count (`plan.rs:227`). Same Tau0 check and loss factors.
- Stage 1: old built `DigitRangePlan::new(1.checked_shl(log_basis)?)?.route_shape(rounds, route)?` at the same point
  (after `Tau1Point`); new `FoldProofShape::derive(..).stage1()` is that value. The stage loop and L2 block are
  unchanged apart from `shape.norm` → `stage1.norm`.
- Stage 2: `rounds`/`3` → `stage2.num_rounds()`/`stage2.degree_bound()` = `rounds`/`3`.
- New failure points inside `derive`: `lp.opening_payload_geometry()`, `next_lp.outer_payload_geometry()`,
  `SumcheckShape::new(rounds, 3)` (fails only for `rounds > u32::MAX`). Checked whether these can newly fail:
  - Opening payload: `relation_address_geometry` (computed before `append_nonterminal`) runs
    `RelationWitnessGeometry::for_level` → `build_relation_rhs_layout`, which calls `lp.opening_compression_plan()`
    = `CompressionChainPlan::for_image(open profile, open rank, d_d)` for compressed levels
    (`relation_rhs_layout.rs:292-296`). `CommitmentPayloadGeometry::for_mode` calls the same `for_image` and then
    `new`, whose remaining checks (source count equality, ring-dimension support, terminal map) hold by
    construction: `for_image` already checks the ring dimension and every plan has exactly two maps
    (`compression/chain.rs:147-249`). The root is always compressed (`FoldSchedule::validate_structure`, called
    first by `derive_transcript_grinding_plan_from_public_shape`). So this cannot newly fail for any schedule.
  - Successor outer payload: every run-time replay computes the same value for the same successor
    (`ordinary_root.rs:106-109`, `suffix.rs:243-246`, and for a binary root `akita-verifier/src/fold/binary_root.rs:221-224`).
    The plan is derived before any replay, so a failure now surfaces earlier, but the accept set is unchanged.
    Offline, `child_edge_price` and `PendingQueryEdge::grinding_cost` (`suffix_dp.rs:461-493`, `:143-171`) and
    `expanded_schedule_proof_components` derive the same shape first. `PendingQueryEdge` prices with a clone that
    differs only in `successor_block_len`, which no geometry read by `derive` depends on.
  - Binary roots: `transcript_instance_descriptor` (`akita-config/src/transcript_binding.rs:56`) derives the ordinary
    plan for every opening and `root_grinding_plan` then replaces level 0; with the two points above, nothing new
    can fail and the suffix runs are produced by unchanged arithmetic. CI's `binary_end_to_end` (44 tests) passes.

### Prover (`prove_fold`)
- `relation_geometry` local inlined into `derive`; `validate_base_field_bits(F::MODULUS_BITS)` replaces the check
  that `nonterminal_level_layout` made, at the same position (start of `prove_fold`).
- `prove_stage1` gets `fold_shape.digit_range_plan()` instead of `DigitRangePlan::new(rs.b)`, where
  `rs.b = 1usize << lp.open().digits.log_basis` (`akita-prover/src/protocol/ring_switch.rs:198`) and the shape's plan
  is `DigitRangePlan::new(1 << lp.open().digits.log_basis)` from the same `lp`. Same plan.
- Deleted check (base `fold/mod.rs:638-657`): compared `DigitRangePlan::new(rs.b).proof_shapes_for_route(R, route)`
  and `SumcheckShape::new(R, 3)` with the layout, where `R` came from the very `relation_geometry` local the layout
  was built from. `proof_shapes_for_route` is `route_shape` repackaged (`digit_range.rs:252-257`). Tautology.

### Verifier
- `ordinary_root.rs:138-148`, `suffix.rs:277-287`: `derive` + `validate_base_field_bits` at the position of the old
  `nonterminal_level_layout` call (after `receive_opening_payload`, as before), so transcript reads before any error
  are unchanged.
- `verify_stage1` builds `Stage1Verifier` from `fold_shape.digit_range_plan()` instead of `DigitRangePlan::new(rs.b)`;
  old `rs.b` was `1.checked_shl(lp.open().digits.log_basis)` — same plan. The removed `RingSwitchVerifyOutput::b` had
  no other reader (compiles); its `basis size overflow` error could only fire when `derive` had already failed.
- Deleted check (base `stage1.rs:246-255`) — soundness analysis: it compared
  `DigitRangePlan::new(rs.b).proof_shapes_for_route(rs.relation_address_geometry.relation_point_variable_count(), route)`
  with the layout's Stage 1. Every input is public and proof-independent:
  `rs.relation_address_geometry = lp.relation_address_geometry(relation.opening_batch(), relation.extension_degree(),
  replay.opening_ring_dim, witness_layout.live_coeff_len())` (`relation_range_image.rs:435-447`), with
  `relation.opening_batch() == prepared.opening_shape` and `relation.extension_degree() == E::DEGREE`
  (`relation_instance.rs:131-138`), `opening_ring_dim == prepared.next_witness_ring_dim` (`fold/mod.rs:130`), and
  `w_len == live_coeff_len` enforced by `ring_switch_relation_plan` + `RelationRangeImagePlan::new`
  (`ring_switch.rs:130-133`, `relation_range_image.rs:483-490`). The shape's geometry is
  `lp.relation_address_geometry(opening_batch, E::DEGREE, next_witness_ring_dim, w_len)` with the same four values
  (`ordinary_root.rs:138-146`, `suffix.rs:277-285`). `relation_address_geometry` is a pure function. Note also that
  the check never compared against what `Stage1Verifier` actually replays (its norm sub-shape comes from
  `PhysicalResponsePlan::new(lp, relation_plan)`); replay-vs-plan agreement is enforced by the grinding cursor, as
  before. Deleting it removes no rejection for any input. Not a soundness question in the end.

### Field-width handling and Stage 3
- `validate_base_field_bits` performs exactly the old two comparisons; `encoded_len` always calls it, and the three
  run-time sites call it explicitly. Sound; it does create a call-site obligation (NIT-3).
- Stage 3 outside the shape: sound scoping. No consumer derived it from the old layout; the grinding plan reads
  `successor.setup_prefix()` and `stage3_setup_product_bytes` prices it; the extension does not touch Stage 3.

### Verifier-reachable panics (closure crates)
- New verifier-path code (`derive`, `validate_base_field_bits`, `digit_range_plan`, `next_outer_payload_coeffs`) has
  no indexing, no `unwrap`/`expect`, no unchecked arithmetic; the basis shift is now `checked_shl`. `encoded_len`
  and its unchecked helpers (`sumcheck_bytes`, `stage1_proof_bytes`, pre-existing) have no verifier caller
  (`rg encoded_len crates/akita-verifier` is empty). Clippy CI passed. None found.

## Design

- Single derivation: true for the Stage 1 and Stage 2 shapes of ordinary non-terminal levels — `rg` finds no other
  production `route_shape`/`proof_shapes_for_route` caller (`proof_shapes_for_route` is test-only, as stated). Not
  true for the two payload lengths on the verifier (MINOR-1), nor for binary roots, whose Stage 1 is
  `DigitRangePlan::new(8)` in three places (`akita-prover/src/protocol/prove/binary_root.rs:368`,
  `akita-verifier/src/fold/binary_root.rs:298`, `akita-types/src/binary/grinding.rs:123`) — out of scope, but the
  docs claim more (NIT-2). The prover's Stage 2 still reads `RingSwitchOutput::b`, an unchecked re-derivation of the
  basis (`ring_switch.rs:198`); prover-only and pre-existing, fits S4.
- `NormCheck` not introduced: agree. `AGENTS.md` ("Delete single-use indirection") and `docs/branches.md` ("a trait
  whose only implementation on `main` is trivial is the weakest kind of seam") both point this way; the seam that
  `main` uses itself is the single derivation. The extension changes the `stage1` field's type and the
  `digit_range_plan()` accessor; the compiler then lists the prover, verifier, grinding plan and `encoded_len`.
  Clean enough. The field's name and doc assume Stage 1 placement (NIT-1).
- Names follow the naming table (`FoldProofShape`, "norm check", "digit-range"); `PayloadShape` is private.
- Deviations from the design (module location, no `append_sites`, no field profile in `derive`, no Stage 3) are each
  justified in the PR text and I agree with them.

## Findings

### MINOR-1 — a third tautological check is kept, and the verifier still derives both payload lengths outside the shape
- Where: `crates/akita-verifier/src/fold/mod.rs:273-279` (check), `crates/akita-verifier/src/fold/suffix.rs:243-246`,
  `crates/akita-verifier/src/fold/ordinary_root.rs:106-109`; also `relation_instance.rs:28` with
  `suffix.rs:233-235` / `ordinary_root.rs:93-94`.
- Evidence: `coefficient_count` is `next.params.outer_payload_geometry()?.transmitted_coefficients()`; the shape's
  value is `next_lp.outer_payload_geometry()?.transmitted_coefficients()` with `next_lp = &next.params`
  (`proof_size.rs:100-106`). Identical call, identical input: the `native successor payload disagrees with the fold
  proof shape` branch cannot fire. The opening payload is received with
  `RelationWitnessGeometry::for_level(..).rhs_layout().opening_payload_geometry()` =
  `CommitmentPayloadGeometry::new(open rank, role_dims.d_d(), lp.opening_compression_plan())`
  (`relation_rhs_layout.rs:235-244, 292-296, 338-344, 404-406`), which equals `lp.opening_payload_geometry()`
  (`descriptor.rs:35-42`); so the `InvalidProof` at `relation_instance.rs:28` cannot fire either (pre-existing).
  The PR body says "The verifier still checks the opening payload length, the successor payload length and the
  Stage 2 shape against the derived shape. Only the two comparisons that could not fail are gone." — the first two
  cannot fail, and Stage 2 is used, not checked.
- Consequence: no correctness impact. The PR's own rationale (delete comparisons that cannot fail; one derivation)
  is applied to two of the three, a reader is told a dead branch is a real check, and the successor length still has
  two owners.
- Fix: drop `coefficient_count` from `NextWitnessPlan::OuterPayload` and read
  `prepared.fold_shape.next_outer_payload_coeffs()` in `receive_next_witness`, deleting the comparison. Optionally
  (opening payload, pre-existing): keep a `CommitmentPayloadGeometry` in `PayloadShape`, derive the shape before
  `receive_opening_payload`, receive from it and delete the first check in `validate_fold_payloads` (byte-neutral for
  valid inputs: `derive` reads no proof data). At minimum, correct the PR sentence.
- Proposed inline comment (on `fold/mod.rs:274`):
  > [P3] this one can't fail either: `coefficient_count` comes from `next.params.outer_payload_geometry()` in `suffix.rs`/`ordinary_root.rs`, which is exactly what `FoldProofShape::derive` computes from the same `next.params`. could we drop the count from `NextWitnessPlan::OuterPayload` and read `prepared.fold_shape.next_outer_payload_coeffs()` here? that deletes the check and leaves the successor length with one owner. (the opening-payload check in `validate_fold_payloads` is the same story via `rhs_layout().opening_payload_geometry()`, pre-existing.) the PR text also says these two are still real checks — worth fixing there too.

### NIT-1 — the seam field is named by position
- Where: `crates/akita-params/src/proof_size.rs:63-68` (`stage1` field and doc), accessor `stage1()` at `:156`.
- Evidence: #538 says projected L2 replaces the digit-range proof by a projection plus squared-norm terms in the
  relation sumcheck; the naming table prefers names that say what a thing is, not its position
  (`Stage2Terms` → `RelationSumcheckTerms`). "The norm check this level runs in Stage 1" will be false for that mode.
- Fix: rename the field and crate-private accessor to `norm_check`, doc "The norm check this level runs, chosen only
  in `derive`." Cheaper now than at the extension.
- Proposed inline comment:
  > [nit] since this field is the seam, maybe name it for what it holds (`norm_check`) rather than where it runs. projected L2 moves the norm terms into the relation sumcheck, so "runs in Stage 1" won't hold once the second variant lands.

### NIT-2 — docs claim more scope than the shape has
- Where: `crates/akita-params/src/proof_size.rs:5-7` and `:52-59`; `crates/akita-params/src/layout/digit_range.rs:132-133`.
- Evidence: "single source of truth for the per-level proof grammar" / "the only place that reads a level's
  parameters to learn this shape" / "a fold level's plan comes from FoldProofShape": binary roots derive their Stage 1
  separately (`DigitRangePlan::new(8)` ×3, cited above); Stage 3 and the extension-opening reduction are outside the
  shape; "the verifier checks its payload lengths and Stage 2 against it" — Stage 2 is used, not checked.
- Fix: say "ordinary (non-binary) non-terminal fold level", and name what is excluded (Stage 3 setup product,
  extension-opening reduction, nonces).
- Proposed inline comment:
  > [nit] "single source of truth for the per-level proof grammar" overstates it a little: binary roots still build their own Stage 1 from `DigitRangePlan::new(8)` (prover, verifier, binary grinding), and Stage 3 / EOR sit outside the shape. could we scope this to ordinary non-terminal levels and list the exclusions?

### NIT-3 — the base-field check is now a call-site obligation
- Where: `crates/akita-params/src/proof_size.rs:75-89` (`derive` docs); call sites
  `akita-prover/src/protocol/prove/fold/mod.rs:567`, `akita-verifier/src/fold/ordinary_root.rs:148`,
  `akita-verifier/src/fold/suffix.rs:287`.
- Evidence: before, a layout could not exist without the check; now every run-time caller must remember
  `validate_base_field_bits` after `derive` (`encoded_len` does it internally). Correct today.
- Fix: one sentence in `derive`'s docs that the shape is not checked against a field and run-time consumers call
  `validate_base_field_bits`. No new wrapper (AGENTS.md).
- Proposed inline comment:
  > [nit] `derive` no longer checks the payload profiles against the field, so each run-time caller has to call `validate_base_field_bits` next (three sites do today). a line in the `derive` docs saying so would keep the next consumer (e.g. the extension's verifier path) from skipping it.

## Description accuracy
- Accurate: file/line counts (19 files, +289/−307; 3 test files, 2 docs; one added assertion); removal of three
  route-shape copies; both deleted checks are tautologies; `rs.b` equality; Stage 2 degree source; error-order notes;
  `proof_shapes_for_route` test-only; Breaking Changes list.
- Inaccurate: "The verifier still checks the opening payload length, the successor payload length and the Stage 2
  shape against the derived shape. Only the two comparisons that could not fail are gone." (MINOR-1).
- Could be stronger: the binary-root argument rests on "the planner computed the same geometries". The stronger,
  schedule-independent argument: the opening D compression plan is already computed by `relation_address_geometry`
  in the same plan derivation, and the successor payload is computed by every replay path including
  `binary_root.rs:221`; so the accept set is unchanged for every schedule, not only generated ones.

## CI evidence on the current head `d48d7646c` (authoritative)
- All 50 check runs completed: 46 success, 4 skipped (book deploy, benchmarks), none failed.
- `Test` 159996143263: 2579 passed, 30 skipped, incl. `golden_proof_digests::clear_catalog_rows_keep_their_golden_digests`
  and `every_generated_production_row_derives_a_complete_plan`. `Test dev protocol` 159996143199: 2576 passed.
  `Full tests gate` 160004121424 success.
- `Binary trinomial arithmetic and relation bridge` 159996264391: `binary_end_to_end` 44 passed.
- `Schedule artifact drift` 159996264210 success; `Dev protocol schedule artifact drift` 159996264357 success.
- `CI gate` 160009432547, `Portability gate`, Clippy, transcript semantics (keccak, blake2b), Fuzz: success.
- Golden rows cover selective-L2 levels: in the artifacts, the fp128_dense 14-var, fp128_onehot 18-var and fp64_dense
  14-var rows carry 2–3 `security_route: L2` levels, so the fused-L2 Stage 1 shape is byte-pinned too.

## CI evidence on the earlier head `e0c14e180` (same tree; context)
- Full test pass (`full-tests.yml`, second run after the first was cancelled; the earlier `Full tests gate` failure
  is that cancelled run): `Test` job 159985541426 success — 2579 passed, 30 skipped, including
  `golden_proof_digests::clear_catalog_rows_keep_their_golden_digests`,
  `every_generated_production_row_derives_a_complete_plan`, `compact_stage1_grinding_matches_materialized_wire_shapes`.
  `Test dev protocol` 159985541440 success — 2576 passed incl. golden digests. `Full tests gate` 159994436116 success.
- `Binary trinomial arithmetic and relation bridge` 159985411818 success — `binary_end_to_end` 44 passed (round trips
  with binary roots, direct-setup rows, stage3 fixture catalog). Binary proof bytes are pinned only when
  `AKITA_BINARY_BASELINE_DIR` is set, which CI does not do; binary acceptance is covered, binary bytes are not.
- Dev protocol schedule drift success; ordinary schedule drift was cancelled when the head moved (rerun green on
  `d48d7646c`, above).

## What I could not verify
- Byte identity of binary-root proofs (not pinned in CI; argued from unchanged arithmetic; acceptance is covered).
- I ran no local builds or tests (none needed for a finding).
