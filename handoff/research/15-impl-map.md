# 15 — Implementation map: projected-L2 shortness, milestone 1

Scope: `specs/projected-l2-shortness.md`, Execution step 1 — clear mode, 128-bit
field, ONE recursive (non-root) evaluation-trace level, one group, one chunk.

Repo: `/home/user/akita`, HEAD `728e8009f` (dev + main merged + projection
evaluators #503 + the spec commit). All paths below are relative to
`/home/user/akita/crates/` unless they start with `scripts/`, `specs/`, `docs/`
or `artifacts/`. Line numbers were read on this HEAD.

Marking: **[R]** = read in the code on this branch. **[I]** = my inference or
proposal. Nothing was built or run; no line below is verified by a compiler.

This note extends `01-protocol-main.md` and `06-dev-delta.md`. It does not
repeat their protocol description; where their line numbers were stale I give
the current ones.

---

## 0. The level to target, and what "one level" really costs

[R] Every `fp128_dense` catalog row (`artifacts/schedules/fp128_dense.aks`, 11
rows) has at least four recursive folds. The last two are already on the
selective-L2 route and look like this (smallest row):

| recursive fold | input → output witness cells | A route | payload | relation mode |
|---|---|---|---|---|
| 1 | 493,504 → 428,992 | Linf | Compressed | QuotientLift |
| 2 | 428,992 → 294,912 | Linf | Compressed | ReducedEvaluation |
| 3 | 294,912 → 128,896 | L2 Direct | Raw | ReducedEvaluation |
| 4 | 128,896 → 93,696 | L2 Direct | Raw | ReducedEvaluation |

Those L2 levels have ring dimension 64, `log_basis_open 6`,
`num_digits_open 22`, `num_digits_fold 2`, inner `num_digits 1`,
`Direct { physical_response_len: 32768 }`, `response_l2_sq_cap ≈ 1.1e9`,
`fold_challenge_config { count_pm1: 31, count_pm2: 11 }`.

[I] The milestone level should be one of these two (fold level ≥ 3, one claim,
one chunk, EvaluationTrace, Raw, ReducedEvaluation). They already satisfy every
restriction the existing L2 route enforces, the A route can stay
`InnerCommitSecurityRoute::L2` unchanged (so `C_Z = response_l2_sq_cap` and the
operator-norm challenge family are reused), and Stage 2 runs on the dense
reduced relation table, which is the easiest place to add linear terms (§5).

[I] Consequences that make the slice larger than "add four terms":

1. `num_digits_fold = 2` there, and digits are stored as `i8`
   (`akita-cpu-backend/src/sources/packed_digits/mod.rs:68`, bit width ≤ 8).
   The response has RMS ≈ 183 per coefficient, so it cannot be one digit under
   `i8` storage. The "Stage 1 is empty" variant of the spec is therefore not
   reachable in milestone 1; **the response-norm sumcheck (spec step 5) and
   `y_Z` are in scope**.
2. Raw payload means `χ_bin` is empty at these levels. The acceptance test
   "a compression cell outside {−1, 0} is rejected" needs a Compressed level
   (recursive fold 3 of the 2^24+ rows is L2 + Compressed + ReducedEvaluation).
3. `akita-projection` only supports the moduli `Q64_MODULUS` and
   `Q128_MODULUS = 2^128 − 0x6A23801F` (`akita-projection/src/plan.rs:37`,
   `transpose.rs:90-98`). That is `SisModulusProfileId::Q128Offset6A23801F`
   (`fp128::Field`). The fast test template `q128_offset275_e2e.rs` uses
   `Prime128Offset275` and **cannot** be used with the projection.

---

## 1. Parameters

### 1.1 Where the route lives today [R]

- `akita-params/src/sis/physical_l2.rs`
  - `PhysicalL2NormProofShape { Direct { physical_response_len }, LimbGram { .. } }` :139-149
  - `InnerCommitSecurityRoute { Linf(SisTableKey), L2 { table_key: SisL2TableKey, response_l2_sq_cap: u128, norm_proof_shape }, LinfSmallModulus { key, prime } }` :155-177. Comment :167-168: the small-modulus variant was appended last so the other two serialize unchanged.
  - `validate_integer_soundness(self, modulus_profile, fold_basis, fold_digit_count)` :265-334 — Direct requires `physical_response_len · max_response² < q` (:297-308). This is the no-wrap premise the projection replaces.
  - `validate` :337-352, `subclaim_count` :380, `virtual_evaluation_count` :388, `append_descriptor_bytes` :395-415.
- `akita-params/src/sis/ajtai_key.rs`
  - `InnerCommitMatrixParams { output_rank, input_width, security_route }` :129-133; `try_new_l2_with_min_rank(table_key, input_width, response_l2_sq_cap, norm_proof_shape)` :298-324; `validate()` :387-430; `security_route()` :467; `sis_table_key()` / `coeff_linf_bound()` return `Option` (None on L2) :499-514; descriptor :516-552 (tag `b"akita-l2-route-v1"`).
  - **B and D have no route.** `LinfMatrixRole` sealed trait :570-573, markers `Outer`/`Open` :579-596, `LinfCommitMatrix<R> { output_rank, input_width, sis_table_key: SisTableKey, role }` :613-618, aliases `OuterCommitMatrixParams` :624 and `OpenCommitMatrixParams` :630, `coeff_linf_bound() -> u128` :757, descriptor :788-797. The doc at :560-569 says only B and D qualify for the plain key.
- `akita-params/src/sis/l2_table.rs`: `SisL2TableKey { policy, table_digest, modulus_profile, ring_dimension, collision_l2_sq }` :33-40 — **no role field**; buckets `2^1..2^84` :42-43; `sis_l2_table_key_for_collision_sq(..)` :61-82; `min_secure_l2_rank(key, width)` :90-108.
- `akita-params/src/layout/digit_range.rs`
  - `DigitRangePlan::new(basis)` :145-154 accepts only bases 4, 8, 16, 32, 64.
  - `proof_shapes_for_route(self, rounds, route) -> (Vec<Stage1StageShape>, Option<PhysicalL2NormProofWireShape>)` :252-266.
  - `pub(crate) route_shape(self, rounds, route) -> DigitRangeRouteShape` :271-298; on L2 it returns `PhysicalL2NormShape { subclaims, virtual_evaluations, rounds, degree: leaf_degree() + 1 }` and `stages()` :383-390 drops the leaf stage.
- `akita-params/src/layout/params.rs`
  - `CommittedGroupParams` :94-132 (`groups`, `open_matrix`, `payload_mode`, `ring_relation_mode`, `source_encoding`, `witness_chunk`, `successor_block_len`, `witness_chunk_ends`, `eval_blinding_cols`).
  - Hand-written `Serialize` :138-162 that **omits unset optional fields only for human-readable formats**.
  - `validate_opening_batch_geometry` :358-402 (requires `open.log_basis >= outer.log_basis` :364-368).
  - `relation_address_geometry(..)` :464-479, `witness_log_basis()` :553-558.
- `akita-params/src/layout/params/descriptor.rs`: `append_descriptor_bytes_with_payload_mode` :83-132; chunk geometry is appended **only when `num_chunks != 1`** (:107-118).
- `akita-params/src/schedule.rs`: `FoldParams` :120-128, `response_l2_sq_cap()` :408-416, `FoldSchedule` :472-479, `validate_structure` :500-689, `validate_level_opening_execution` :840-947 (coefficient packing requires the Linf route :925-934).
- `akita-params/src/schedule/sis_occurrences.rs`: `ScheduleSisBound { Linf(u128), L2Squared(u128) }` :13-19; `inner_occurrence` :308-338 already emits `L2Squared(table_key.collision_l2_sq)` for A; the outer and open occurrence builders (~:370-404) hard-code `ScheduleSisBound::Linf(matrix.coeff_linf_bound())`. Consumer: `akita-sis-estimator/src/schedule_security.rs` (`estimate_schedule_security`).
- `akita-params/src/proof_size.rs`: `stage1_proof_bytes(shape: DigitRangeRouteShape, elem_bytes)` :26-42 (always adds one element for the range-image evaluation); `NonterminalLevelLayout { .., stage1_shape: DigitRangeRouteShape, stage2_sumcheck, .. }` :46-54; `nonterminal_level_layout(..)` :158-195 builds `DigitRangePlan::new(1 << lp.open().digits.log_basis)?.route_shape(rounds, route)` at :173-174 and fixes Stage 2 at degree 3 at :191. Callers: prover `fold/mod.rs:568`, verifier `fold/suffix.rs:283` and `fold/ordinary_root.rs:144`, `akita-schedules/src/runtime.rs:609`, planner `schedule_params/suffix_dp.rs:607`.

### 1.2 The `.aks` codec and how to append [R]

- `akita-schedules/src/artifact.rs`: `ARTIFACT_MAGIC = b"AKSCHD01"`, `ARTIFACT_VERSION = 1` :27-28; row `ScheduleCatalogArtifactRowV1 { schedule: FoldSchedule }` with `deny_unknown_fields` :36-40; `serialize_artifact_schedule` :534-548. Rows are serde-derived JSON; enums are externally tagged (`{"L2":{..}}`).
- Opt-in precedents: `#[serde(default)]` fields on `CommittedGroupParams` skipped in JSON when unset (`params.rs:138-162`); descriptor bytes appended only when selected (`descriptor.rs:107-118`); last-variant append (`physical_l2.rs:167-168`).
- `akita_projection::ProjectionPlan` is `Copy + Eq + Hash + Serialize + Deserialize` through a five-field wire struct `{ modulus, nu_z, h_z_bound, z_abs_cap, honest_abort_bits }` with `deny_unknown_fields`; deserialization re-derives and re-certifies everything (`akita-projection/src/plan.rs:440-476`). `u128` already appears in `.aks` JSON (`collision_l2_sq`).
- `scripts/check-crate-deps.sh:37-41`: `akita-params` may not depend on `akita-types`, prover, verifier, etc. `akita-projection` is not in its forbidden list, and `akita-projection` itself may not depend on `akita-params` (:34-35). So the edge `akita-params → akita-projection` is legal.

### 1.3 Audit [R]

`akita-schedules/src/audit.rs`:
- `audit_digit_ranges` :36-70 (every role's `GadgetDigits::validate(field_bits)`).
- `audit_inner_matrix` :91-118; `audit_outer_matrix` :120; `audit_open_matrix` :129.
- `audit_committed_params(label, params, num_claims, fold_level, policy)` :234-409. On an L2 A route it **rebuilds** the matrix with `selective_l2_inner_matrix` and requires equality (:339-382). B is audited against an L∞ bound at the *opening* basis (:383-395, comment: the shared witness scanner certifies the opening alphabet for `t_hat` too). D likewise (:396-408).
- `audit_resolved_schedule` :564-628; the root may not use L2 (:616-625).
- `akita-schedules/src/candidate.rs:34-93` `selective_l2_inner_matrix` returns `None` when `fold_level < 3 || num_claims != 1 || num_chunks != 1 || fold_basis < 8` (:39-45).
- `akita-schedules/src/artifact.rs:844-922` `validate_schedule_challenge_hooks`: L2 EvaluationTrace levels must use `akita_challenges::selective_l2_challenge_config(ring_dimension)` (:862-868).
- `akita-schedules/src/policy_digest.rs:8-56`: every `PlannerPolicy` field is absorbed into the catalog's policy digest.

### 1.4 Where the new mode branches [I]

- **Level mode.** Add an optional field to `CommittedGroupParams`
  (`params.rs:94`), for example
  `shortness: Option<ProjectedL2Shortness>` with
  `ProjectedL2Shortness { e_l2_sq_cap: u128, t_l2_sq_cap: u128, witness_projection: ProjectionPlan, response_projection: Option<ProjectionPlan> }`.
  `None` = today. Use `#[serde(default)]`, skip it in the JSON arm of the
  hand-written `Serialize` (:138-162), and append its descriptor bytes only when
  `Some` (pattern at `descriptor.rs:107-118`). This keeps every existing
  artifact and transcript byte-identical. The spec says "beside
  `InnerCommitSecurityRoute`"; a fourth route variant is the alternative, but it
  forces a new arm in every exhaustive `match` (list in the summary of note 06
  plus `fold_grind.rs:459`, `stage1.rs:260`, `openings.rs:179`, `plan.rs:256,803`,
  `tail_segments.rs:236`, `precommitted.rs:551,565`, planner files) and the new
  mode is a property of the level, not of A.
- **A route.** Keep `InnerCommitSecurityRoute::L2 { .. }` unchanged in
  milestone 1. `norm_proof_shape: Direct { physical_response_len }` still
  describes the Z geometry; only its `validate_integer_soundness` premise must be
  bypassed when the level mode is set (the projection gives the lift).
- **B and D keys.** Smallest change that keeps old bytes: make the key of
  `LinfCommitMatrix<R>` an enum appended after today's shape, or add an
  optional `l2_key: Option<SisL2TableKey>` next to `sis_table_key` with
  `serde(default)` + skip. `SisL2TableKey` has no role; either price B and D
  from the role-less table (what A does) or add a role with a default. Then
  teach `sis_occurrences.rs` (~:370-404) to emit `L2Squared` and add the two
  audit arms. This is spec security obligation 4; for milestone 1 the B/D
  ranks can stay at their Linf values **only if** the test does not assert
  security pricing — say so in the PR.
- **`DigitRangePlan`.** Keep `log_basis_open ≤ 6` in milestone 1 so
  `DigitRangePlan::new` still constructs. It is needed by
  `RelationRangeImagePlan::new` (§4) even when no range proof runs.
- **`route_shape` / proof size.** Add a mode-aware branch in
  `nonterminal_level_layout` (`proof_size.rs:173`): when the level mode is set,
  Stage 1 = no stages, no range-image element, plus the new messages
  (packed projection responses of fixed byte length
  `plan.packed_response_bytes()`, three 16-byte integers, the response-norm
  sumcheck of `nu_Z` rounds at degree 2, one `Z̃(r_A)` element).
  `NonterminalLevelLayout.stage1_shape` is typed `DigitRangeRouteShape`
  (:46-54); it needs to become an enum, or gain a sibling optional field.
- **Audit.** Add a mode arm in `audit_committed_params` that (a) rebuilds the
  A matrix as today, (b) re-selects both projection plans with
  `ProjectionPlan::select_for_modulus` and requires equality, (c) checks
  `e_l2_sq_cap`, `t_l2_sq_cap` against the deterministic caps
  `len · (b/2)²`, (d) audits B/D under the Euclidean key. Selection must be a
  new `PlannerPolicy` field that is absorbed into `policy_digest` **only when
  non-default**, otherwise every existing catalog digest moves.

---

## 2. Proof and wire types

[R] The production wire is the headerless spongefish stream written by site
functions. `akita-types/src/proof/levels.rs` is a serialize-only test oracle.

- `levels.rs`: `AkitaStage1Proof { stages, range_image_evaluation, norm_proof: Option<PhysicalL2NormProof> }` :27-36; `PhysicalL2NormProof { response_l2_sq: u128, subclaims, virtual_evaluations, sumcheck }` :40-50; `AkitaStage2Proof { sumcheck_proof, next_witness_binding, next_w_eval }` :67-74; `FoldLevelProof { extension_opening_reduction, opening_payload, stage1, stage2, stage3_sumcheck_proof }` :107-118.
- `wire.rs`: `AkitaSerialize for PhysicalL2NormProof` :2-33; `FoldLevelProof` order :225-259.
- `shapes.rs` (78 lines): only `ExtensionOpeningReductionShape`. No level-shape type lives here.
- `akita-types/src/l2_sites.rs`: `l2_prefix<F, E, G>(grinding, level, response_l2_sq: u128, subclaims: &mut [E]) -> Result<u128>` :28-58 — rejects a masked channel, writes a `ProtocolContextRecord` with `ProofAtoms, 1, 16, 0`, then `state.exchange(slice::from_mut(&mut integer))` for the clear `u128`. `l2_virtual_evaluations(grinding, level, evaluations)` :61-79. Roles `ROLE_INTEGER = 1, ROLE_SUBCLAIMS = 2, ROLE_VIRTUAL_EVALUATIONS = 3` in `SITE_FAMILY_PHYSICAL_L2`.
- `akita-types/src/stage1_sites.rs`: `stage1_child_claims` :26, `stage1_range_image(grinding, level, stage, evaluation) -> E` :43. `stage2_sites.rs`: `stage2_w_eval` :22.
- `akita-types/src/fold_sites.rs:22-50`: `FoldSite` enum (`NextWitnessPayload`, `NextWitnessInnerState`, `NextWitnessInnerStateDigest`, …).
- `akita-transcript/src/proof_stream.rs`: `send_byte_group(&mut ProverChannel, site, bytes)` :559 and `receive_byte_group(&mut VerifierChannel, site, len)` :582 exist and have **no caller outside `akita-transcript`**. They take the concrete channels, not `ProofChannel`.
- `akita-projection/src/codec.rs`: `ProjectionResponse { y: Vec<i64>, sum_sq_z: u128 }` :21-26; `verify(&self, plan)` :45; `encode_packed(&self, plan) -> Vec<u8>` :80 (exactly `plan.packed_response_bytes()`); `decode_packed(plan, bytes)` :103 (rejects wrong length, non-zero padding bits, out-of-range coordinates, group norm violations, `sum_sq_z > H_z`).

[I] Where the new Stage 1 is represented:

- New site file `akita-types/src/projected_l2_sites.rs` in a new site family.
  `SITE_FAMILY_*` runs 1..13 (`proof_stream.rs:95-119`), so **14 is the next
  free value; the whiteout/e2e branch also takes 14 — merge hazard**.
  Functions: `projection_seed(grinding, level, object) -> [u8; 32]`,
  `projection_response(grinding, level, object, plan, &mut ProjectionResponse)`,
  `norm_integers(grinding, level, &mut [u128; 2])` (copy `l2_prefix`),
  `response_evaluation(grinding, level, &mut E)`.
- For the image, prefer the packed codec through a `ProofChannel`-generic
  byte exchange. Today's byte-group functions are channel-concrete; either add a
  generic `exchange_bytes` to `ProofChannel` or exchange `i64`/`u128` atoms with
  `state.exchange` as `l2_prefix` does. I did not check whether spongefish
  implements `Encoding` for `i64`.
- Oracle types: append `projected: Option<ProjectedL2Stage1Proof>` to
  `AkitaStage1Proof` with fields
  `{ witness_image, response_image: Option<..>, e_l2_sq, t_l2_sq, response_sumcheck, response_evaluation }`
  and serialize it last in `wire.rs`.
- **Open design point.** `ProjectionResponse` always carries `sum_sq_z`. For
  `Π_Z` that is `S_Z`. For `Π_W` it would be `‖W‖²` of the whole table, which
  the spec neither proves nor uses ("no bound on `ẑ` or quotient digits is
  claimed"). Either send `y_W` without the integer (a `y`-only encoding in
  `akita-projection`), or accept an unproven field that only feeds
  `sum_sq_z ≤ H`. Decide before writing the wire.

---

## 3. Transcript

### 3.1 Today's order [R]

Prover, `akita-prover/src/protocol/prove/fold/mod.rs::prove_fold` :519-770:
`relation_address_geometry` :562 → `nonterminal_level_layout` :568 →
`commit_next_witness` ~:593 (next-witness binding; `fold/commitment.rs:21`,
sends `FoldSite::NextWitnessPayload` :77 or `NextWitnessInnerState` :96 +
digest :101) → `handoff` → `ring_switch_finalize` :616 → shape cross-check
:630-649 → relation claim :656 → `prove_stage1` :666 →
`prepare_physical_l2_batch` :674 (η at `L2VirtualBatch`) →
`prepare_stage2_compression` :675 (ρ at `CompressionBinary`) → `Stage2Batch`
challenge :676 → `prepare_relation_sumcheck` :680 → `prove_stage2` :707 →
`prove_stage3` :735 → `advance_witness_level` :755.

Verifier, `akita-verifier/src/fold/mod.rs::verify_fold` :101-262:
`validate_fold_payloads` → `read_fold_response(FoldResponse)` → fold challenges
→ `receive_next_witness` (:264-321) → `ring_switch_verifier` →
`prepare_relation_claim` (builds `RelationRangeImagePlan`,
`stages/relation_claim.rs:49`) → `verify_stage1` → `prepare_opening_semantics`
→ `replay_stage2` → setup policy → `verify_stage3` → `validate_stage2_replay`.

Grinding plan (the canonical replay order),
`akita-params/src/transcript_grinding/plan.rs::append_nonterminal` :192-348:
[EOR] → `EvaluationBatch` → `FoldResponse` → fold queries → `RingSwitchAlpha`
:227 → `Tau0Point` :240 → `Tau1Point` :245 → Stage-1 stages :255-278 →
[`L2SubclaimBatch`] → `L2NormMerge` → `SumcheckProtocol::PhysicalL2` rounds →
`L2VirtualBatch` :279-305 → [`CompressionBinary`] :306 → `Stage2Batch` :313 →
Stage-2 rounds at degree 3 :318-325 → [`SetupBatch`] → [Stage-3 rounds]
:335-346. A second shape walk at :803.

Identifiers in `akita-params/src/transcript_grinding.rs`:
`SumcheckProtocol` tags 0..5 (:73-82) → next 6. `GrindingSite` site-id families
100..116 (:171-262) → next 117. Canonical byte discriminators 0..16 (:333-412),
17 and 18 used by indexed binary-group runs (:703-709) → next 19. Exhaustive
matches in `kind`, `level`, `validate` (:265-325).

Byte challenges: `ProofChannel::challenge_message<T>(len, decode)`
(`akita-transcript/src/proof_stream/channel.rs`, after :68) squeezes `len`
bytes. The only 32-byte use is `akita_types::binary::challenge_block`
(`akita-types/src/binary/mod.rs:63-69`), whose doc confines variable-length
draws to the binary source. Field challenges go through
`GrindingReplay::grinded_ext_challenges::<E>(site, count)`
(`akita-types/src/transcript_grinding/replay.rs:281-297`).

Fold-response admission: `akita-prover/src/protocol/fold_grind.rs:415-492`
builds `ValidatedFoldAcceptancePlan::new(digit_negative_abs_bound, digit_positive_bound, response_l2_sq_cap)`
(:476-480), with the L2 cap taken from the route at :459-472 and a one-scalar-group
restriction.

### 3.2 New order [I]

```
... next-witness binding (unchanged)
ProjectionSeed{level, W}        32-byte squeeze, grinded
ProjectionSeed{level, Z}        32-byte squeeze, grinded
y_W, y_Z, S_Z, S_E, S_T         clear proof messages
ProjectionBatch{level, W|Z}     λ_W, λ_Z  (num_outputs field challenges each)
RingSwitchAlpha, Tau1Point      (Tau0Point skipped: no range proof)
ResponseNorm rounds             SumcheckProtocol tag 6, nu_Z rounds, degree 2
Z̃(r_A)                          clear proof message
ResponseVirtualBatch            η   (reuse L2VirtualBatch semantics)
SquareBatch                     ρ_E, ρ_T, ρ_bin, ρ_Π
Stage 2 rounds, degree 3        unchanged protocol tag
W̃(r_B); Stage 3 unchanged
```

- λ may be drawn before or after ring switch; it must be after `y` is sent.
  The spec does not say how λ is derived. `num_outputs` is 160 for the
  certified plans; a vector draw of 160 elements versus powers of one challenge
  changes the loss factor that the plan must price
  (`polynomial_identity_loss_factor` :1024 vs `multilinear_point_loss_factor`
  :1030 of `transcript_grinding.rs`).
- New `GrindingSite` variants (appended, discriminators 19+): the two seeds, the
  two λ draws, the square batch. The seed sites carry the projection failure
  probability (spec security obligation 2).
- `Tau0Point` is drawn inside `ring_switch_finalize`
  (`akita-prover/src/protocol/ring_switch.rs:145`) and
  `ring_switch_verifier_with_challenges`
  (`akita-verifier/src/stages/ring_switch.rs:181`), and priced at
  `plan.rs:240`. All three need the mode branch. Keeping an unused τ₀ is the
  zero-diff shortcut but spends grinding bits on a challenge nothing consumes.
- `prove_fold` cross-checks the level layout against
  `DigitRangePlan::proof_shapes_for_route` (:630-649) and the verifier does the
  same in `verify_stage1` (`stages/stage1.rs:247-255`); both must branch.
- The clear integers and images must refuse a masked channel exactly as
  `l2_prefix` does (`l2_sites.rs:44-48`).

---

## 4. Prover orchestration

### 4.1 Today [R]

- `akita-prover/src/protocol/ring_switch.rs::ring_switch_finalize` :52-204:
  `instance.segment_layout(lp, None)` :90 → `lp.relation_address_geometry(..)`
  :98 → `RelationRangeImagePlan::new(RelationWitnessGeometry::for_level(..)?, geometry, DigitRangePlan::new(1 << lp.open().digits.log_basis)?, witness_layout, opening_batch)`
  :120-126 → `ValidatedRelationWitnessPlan::new(..)` :127 →
  `backend.prepare_relation_witness(witness_handle, &plan)` :133 → α :143,
  τ₀ :145, τ₁ :149. Geometry and challenges are in one function.
- `akita-prover/src/protocol/prove/fold/sumcheck.rs`
  - `prove_stage1(ctx, grinding, level, rs, lp, plan)` :161-278: builds
    `PhysicalResponsePlan::new(lp, plan)?` :203, rejects a masked channel
    :204-210, `ValidatedStage1Plan::new(plan.digit_range_plan(), domain, equality_point, physical_plan, rs.witness_len)` :212, `begin_stage1` :219; rejects `response_l2_sq > response_l2_sq_cap` :251-255.
  - `prove_stage1_session(..)` :291-550 — **shared with the binary root** (doc :287-289, issue #285). Fused L2 branch :379-481.
  - `prove_stage2(..)` :553-645: `ValidatedRelationSessionPlan::new(batching_coeff, stage1_point, range_image_evaluation, basis, relation, live_lane_count, lane_bits, coefficient_bits, relation_claim, physical_l2_claim, linear_terms, trace_opening_claim, domain_len, live_len, Option<PhysicalL2WeightRequest>, binary_batching)` :592-615; input claim `batching_coeff * range_image_evaluation + relation_claim + trace_opening_claim + physical_l2_claim` :629-632.
  - `prove_stage2_session(backend, session_handle, grinding, level, expected_num_rounds, expected_claim)` :650-701 — shared seam; `SumcheckShape::new(num_rounds, 3)` :688.
- Backend traits, `akita-prover/src/backend/traits.rs`:
  `OpaqueRelationWitnessKernel::prepare_relation_witness` :158-168;
  `OpaqueStage1Kernel` :171-229 (`begin_root_digit_range` has a default-error
  body :178 — precedent for an optional method; `begin_stage1` :190;
  `stage1_round_polynomial(session, step: Stage1Step, round, previous_claim)`
  :196; `stage1_public_transition` :212; `finish_stage1` :225);
  `OpaqueStage2Kernel` :232-293 (`begin_stage2(&self, relation_handle, plan: ValidatedRelationSessionPlan<'_, F, E>)` :259).
- `akita-prover/src/backend/metadata.rs:179-225`: `Stage1Step { Product(usize), RangeLeaf, FusedRangeNorm }`, `Stage1Transition`, `Stage1PublicTransition { ProductChildClaims, PhysicalL2Claims { response_l2_sq: u128, subclaims }, Final { range_image_evaluation, virtual_evaluations } }`.
- `akita-prover/src/backend/plans/relation.rs`: `PhysicalL2WeightRequest { plan: &PhysicalResponsePlan, point: &[E], batching: &[E] }` :31-35; `ValidatedRelationSessionPlan` :102-212.
- `scripts/check-crate-deps.sh:49-50,137-150`: `akita-prover` may depend on `akita-projection`; it may not name CPU storage types.

### 4.2 What the backend actually holds [R]

- The witness is `PackedSignedDigits` — exact-width two's-complement packed
  `i8` digits, bit width ≤ 8 (`akita-cpu-backend/src/sources/packed_digits/mod.rs:68-74`;
  `decode_into(&mut [i8])` :300). No `i16` digit storage exists.
- The un-hatted response exists as `Vec<i32>` only during fold sampling:
  `DecomposeFoldWitness { centered_coeffs_flat: Vec<i32>, .. }`
  (`akita-cpu-backend/src/opaque/decompose_fold.rs:11-12`, accessor :87) and
  `CpuAcceptedFold` (`opaque/fold.rs:32`; L2 acceptance check :440-447).
- Stage 1 does **not** receive that `i32` table. It recomposes `Z` from the
  committed `ẑ` digits: `DigitRangeSession::new`
  (`opaque/sumcheck/digit_range/session.rs:171`) calls
  `PhysicalResponsePlan::materialize_virtual_integers(compact.len(), decode)`
  (:241-247; definition `akita-types/src/proof/relation_range_image.rs:168-261`,
  returns `Vec<Vec<i128>>`) and `exact_claims` :248
  (`opaque/sumcheck/physical_l2_norm.rs:234-310`) to get the exact `Σz²`.
  The table then becomes `ExactPrefixTable<E>` field elements in
  `prepare_norm_term` (`physical_l2_norm.rs:312-380`).
- The Stage-2 virtualization claim `η·Z̃(r)` is computed in
  `prepare_physical_l2_batch` (`fold/mod.rs:355-375`) with
  `akita_types::batch_l2_virtual_evaluations(eta, &virtual_evaluations)`
  (`relation_range_image.rs:28-38`) and passed as `physical_l2_claim` +
  `PhysicalL2WeightRequest`.

### 4.3 Where the new mode branches [I]

1. Split `ring_switch_finalize` into a geometry half (layout, address geometry,
   `RelationRangeImagePlan`, `PhysicalResponsePlan`) and a challenge half. The
   projections need the plan and must run before α.
2. New backend method on the witness handle, default-error like
   `begin_root_digit_range`, called in `prove_fold` between the `handoff`
   (~:601-607) and the challenge half of ring switch:
   `project_next_witness(&self, witness: &Self::WitnessHandle, request: &ValidatedProjectionRequest) -> Result<ProjectedShortnessClaims, AkitaError>`
   returning `{ witness_image: ProjectionResponse, response_image: Option<ProjectionResponse>, e_l2_sq: u128, t_l2_sq: u128 }`.
   The CPU body decodes `W` to `i32`, recomposes `Z` with
   `materialize_virtual_integers` (or keeps the `i32` response from
   `CpuAcceptedFold` alive — cheaper, but the handle does not carry it today),
   and calls `Projection::project_and_l2_sq_i32(&self, z: &[i32])`
   (`akita-projection/src/forward.rs:51`).
3. A sibling of `prove_stage1` (do not touch `prove_stage1_session`): a
   standalone degree-2 sumcheck through a new kernel trait or two new
   `Stage1Step` variants. Output: `r_A` and `Z̃(r_A)`.
4. `prove_stage2`: pass `batching_coeff = 0`, `range_image_evaluation = 0`
   (see §5.2 for why this already works), `physical_l2_claim = η·Z̃(r_A)`, the
   existing `PhysicalL2WeightRequest` with `point = r_A`, and a new optional
   request carrying `{ ρ_E, ρ_T, ρ_bin, ρ_Π, λ_W, seed_W, plan_W, S_E, S_T, ⟨λ_W, y_W⟩ }`.
   A typed field is better than a zero sentinel; CLAUDE-level style aside, the
   zero path is the fastest way to a first passing proof.
5. Acceptance: extend `ValidatedFoldAcceptancePlan`
   (`akita-prover/src/backend/plans/mod.rs` ~:37-71) only if `S_E`/`S_T` caps
   are tighter than the deterministic `len·(b/2)²`; with deterministic caps no
   new rejection is needed.

---

## 5. CPU backend kernels

### 5.1 Stage 2 composition [R]

`akita-cpu-backend/src/opaque/sumcheck/relation_range_image/`:

- It is **hand-fused, not a generic term list**. `RelationRangeImageProver<E> { phase, state }` (`mod.rs:351-354`); `RelationRoundState` :357-374 holds `split_eq: GruenSplitEq<E>`, `additional_relation_terms: Option<AdditionalRelationTerms<E>>`, `linear_terms: PreparedProverLinearTerms<E>`.
- Phases (`mod.rs:117-135`): `CompactPrefix` (quotient-factored only), `Coefficient { witness: WitnessState, relation: CoefficientRelation, .. }`, `Lane`. `WitnessState { CompactPrefix(PackedSignedDigits), FoldedSuffix(Vec<E>) }` :105-108. `CoefficientRelation { Factored, ReducedDense(DenseRelationWeights<E>), Structured(Box<dyn StructuredRelationWeights<E>>) }` :110-115.
- Four addends per round, summed as `RoundMessage` (value at one + top two coefficients, `mod.rs:158-205`):
  1. range image `batching_coeff · eq(stage1_point, x) · w(w+1)` through `split_eq` (`lifecycle.rs:195-206`, kernels in `norm.rs`);
  2. relation `w · p(x)` through `RelationWeightOracle` (`weight_oracle.rs:87`);
  3. structured linear terms (evaluation trace, packing, and the L2 response-norm factors) in `PreparedProverLinearTerms` (`evaluation_trace.rs`, `from_response_norm_factors` :241);
  4. `AdditionalRelationTerms` (`additional_terms.rs:69-73`): a sorted sparse list of `SparseWeight { index, linear, binary }` (:20-24) contributing `linear·w + binary_batching·binary·w·(w+1)` (:231-243), folded by `bind` :407-457, closed by `final_claim` :460-475.
- Degree: fixed 3 (`SumcheckShape::new(num_rounds, 3)`, prover `sumcheck.rs:688`; `proof_size.rs:191`).
- Constructor `RelationRangeImageProver::new(batching_coeff, w_evals_compact: PackedSignedDigits, stage1_point, range_image_evaluation, b, relation_weights, live_lane_count, lane_bits, coefficient_bits, relation_linear_claim, linear_terms, additional_relation_terms)` `lifecycle.rs:53-275`. `b` is only consumed on the quotient-factored path (:209-240); `ReducedDense` goes straight to `Phase::Coefficient` (:247-251).
- Final check `expected_final_claim` `lifecycle.rs:307-349`: `split_eq.current_scalar() · w(w+1) + w · relation_weight + additional.final_claim(w)`.
- Session glue: `ConsumerStage2Session::new(prepared, witness, plan)` `opaque/recursive/witness/stage_sessions.rs:497-617`. It calls `prepared.compile_relation(&plan)` :510, builds `AdditionalRelationTerms::new(&witness.packed, plan.domain_len(), weights.linear, &weights.binary_intervals, plan.stage1_point(), plan.binary_batching())` :512-522, and sets `relation_linear_claim = relation_claim + physical_l2_claim + linear_opening_claim` :524-525.
- Weight compilation: `opaque/relation_weights/stage2.rs::compile_relation` :193-331 returns `CompiledStage2Weights { response_norm: Option<ResponseNormFactors<E>>, ordinary: RelationWeightDescription<E>, linear: Vec<(usize, E)>, binary_intervals: Vec<Range<usize>> }` :10-15.
  - ReducedEvaluation → `build_reduced_dense_relation_weights(..)` :254-263 → a dense `evaluations: Vec<E>` over the padded flat domain.
  - Compression binary support → `NegativeBinarySupport::new(&layout, plan.domain_len())?.intervals()` :283-286.
  - **L2 Z-virtualization** :301-329: `norm.plan.virtualization_families(norm.batching)` then, for the reduced table, `materialize_eq_tensor_left(&OffsetEqWindow::new(norm.point)?, &families, plan.witness_len())` and `add_response_norm_weights` (:23-46), which **adds the weights into the dense reduced table in place**. For quotient-factored weights it factors them (`factor_response_norm_weights` :52) or falls back to sparse linear entries.
- `attach_negative_binary_weights(weights: Vec<(usize, E)>)` (`additional_terms/negative_binary_weights.rs:10-47`) installs arbitrary per-index weights on `w(w+1)` with `binary_batching = 1`. It shows the sparse engine does not require the weights to be an equality table.

### 5.2 Where the new terms go [I]

- **`η·W·K_virt(·; r_A)`**: nothing new. It is today's
  `PhysicalL2WeightRequest` with `point = r_A`. The reduced path adds it to the
  dense table.
- **`ρ_Π·W·(Π_Wᵀλ_W)`**: add a second in-place addend right after the
  response-norm block in `compile_relation` (:301-329): create
  `PreparedTranspose::new(&projection, &lambda)`
  (`akita-projection/src/transpose.rs:209`), give each worker
  `prepared.evaluator()` (:219), call `eval_slab(slab_start, &mut scratch)`
  (:304) over fixed slabs and add `ρ_Π · scratch` into
  `evaluations[slab_start..]`. No new full-domain table is allocated; the
  destination already exists. This is the cleanest place and needs no change to
  the round kernels. It only works for `ReducedEvaluation`; the root
  (QuotientLift, factored weights) needs a real streamed term — milestone 3.
- **`ρ_E·χ_E·W² + ρ_T·χ_T·W²`**: use `w² = w(w+1) − w`. Per cell of the E or T
  segment install `SparseWeight { linear: −ρ, binary: ρ }` with
  `binary_batching = 1`, or put `−ρ·χ` into the dense table and only `ρ` in the
  sparse list. This reuses `AdditionalRelationTerms` unchanged. Cost: one
  entry per E/T cell (index + two field elements ≈ 40 bytes at 128 bits);
  about 2–4 MB at the milestone level, too much for a root. A dense
  interval-weight kernel is the follow-up.
- **`ρ_bin·χ_bin·W(W+1)`**: same engine, `binary = ρ_bin` on
  `negative_binary_support_intervals()`. Today's weight there is
  `eq(stage1_point, x)` restricted to the support (a zero-check at the Stage-1
  point). In the new mode there is no Stage-1 point; the sum
  `Σ χ_bin·w(w+1) = 0` is sound because `w(w+1) ≥ 0` for every integer `w`,
  which needs the integer lift the projection of `W` provides. That argument
  is mine, not in the spec text; it belongs in the security note.
- **Range-image term off**: pass `batching_coeff = 0`. `GruenSplitEq::with_initial_scalar(stage1_point, 0)`
  (`lifecycle.rs:205`) then contributes zero, and the verifier already skips the
  term on a zero coefficient (`akita-verifier/src/stages/stage2.rs:340-344`; the
  module doc at `relation_range_image/mod.rs:54` says terminal folds use
  `batching_coeff = 0`). `stage1_point` must still have `num_vars` entries
  (`lifecycle.rs:95-100`); zeros work. I did not trace every `split_eq` user
  for a zero-scalar edge case.
- **Constructor change**: `AdditionalRelationTerms::new` (:77-229) builds the
  binary weights from an equality point. Add a second constructor that takes
  explicit `(interval, linear, binary)` triples. `ConsumerStage2Session::new`
  picks it when the plan carries the new request.
- Input claim: add `ρ_E·S_E + ρ_T·S_T + ρ_Π·⟨λ_W, y_W⟩` to
  `relation_linear_claim` (`stage_sessions.rs:524`). The debug-only recompute
  at `lifecycle.rs:150-193` will catch a mismatch in debug builds.

### 5.3 Response-norm sumcheck: reuse of `physical_l2_norm.rs` [R]/[I]

[R] `PhysicalNormTerm<E> { Direct { response: ExactPrefixTable<E> }, LimbGram { .. } }`
(`physical_l2_norm.rs:19-28`); `round_coefficients` :37 (Direct: `[Σv², Σ2v·δ, Σδ²]`),
`bind` :95, `virtual_evaluations` :111, `final_claim` :132. It is driven by
`FusedRangeNormProver` :173-232, which owns a `ClassIndexedRangeLeafProver` and
is not separable as written. `exact_claims` :234 and `prepare_norm_term` :312
are free functions over `PhysicalResponsePlan`.

[I] Reuse `PhysicalNormTerm::Direct`, `exact_claims`, `prepare_norm_term` and
`materialize_virtual_integers`; do not reuse `FusedRangeNormProver`. Write a
small `ProjectedResponseNormProver` with two tables, `Z` and `P_Z = Π_Zᵀλ_Z`,
round polynomial `Σ (z + tδ_z)(z + tδ_z + p + tδ_p)`, degree 2. `P_Z` is at
most `2^nu_Z` field elements (32,768 at the milestone level, padded), so
materialising it once with `eval_slab` is fine; streaming matters for `W`, not
`Z`.

[R] Domain caveat: today the virtual `Z` table lives in the **W domain**
(`PhysicalResponsePlan.domain = plan.digit_witness_domain()`,
`relation_range_image.rs:124`; verifier rounds = `plan.domain().num_vars()`,
`physical_l2_norm.rs:39`), and `virtualization_families` pairs a W address
(left) with a physical index (right) (`relation_range_image.rs:265-309`).
[I] The spec wants the sumcheck over the Z domain (`nu_Z` rounds). Either keep
the W-domain size in milestone 1 (more rounds, zero new geometry) and select
`plan_Z` with `nu_z = W num_vars`, or shrink to `nu_Z` and evaluate the
families with a shorter right point. `eval_boolean_pair_tensor_families(left, right, families)`
(`akita-algebra/src/offset_eq/tensor_pair/factored.rs:17-25`) takes two
independent slices; I did not confirm it accepts different lengths.

### 5.4 `akita-projection` API [R]

- `ProjectionPlan::select_for_modulus(modulus, nu_z, h_z_bound, z_abs_cap, honest_abort_bits)` `plan.rs:530`; constraints: modulus ∈ {Q64, Q128}, `nu_z ∈ 10..=26` (`MIN_NU_Z`/`MAX_NU_Z` :49-52), `0 < h_z_bound < modulus`, `z_abs_cap ≤ 2^31`, `honest_abort_bits ∈ 1..=129`. Accessors :770-924 (`domain_len`, `num_outputs`, `h_z_bound`, `z_abs_cap`, `c_z_cap`, `m_cap`, `packed_response_bytes`, …). `CERTIFIED_SOUNDNESS_BITS = 136` :62.
- `Projection::sample(plan, seed: [u8; 32])` `core.rs:211`.
- `project_and_l2_sq_i32(plan, seed, z: &[i32]) -> Result<(Vec<i64>, u128)>` `forward.rs:35`; method form :51. Input shorter than the domain is zero-extended; any `|z| > z_abs_cap` is an error.
- `PreparedTranspose::new(&projection, lambda: &[F])` `transpose.rs:209`, `.evaluator()` :219, `TransposeEvaluator::eval_slab(&mut self, slab_start, out: &mut [F])` :304; `eval_transpose_slab(plan, seed, lambda, slab_start, out)` :357.
- `eval_transpose_at_point(plan, seed, lambda: &[F], r: &[F]) -> Result<F>` `transpose/point.rs:57`; requires `r.len() == plan.nu_z()`; little-endian bit order (`r[0]` binds the least significant bit), which matches the flat LSB-first Stage-2 point.
- Field check `check_eval_inputs` `transpose.rs:90-107`: `F::from_u128(modulus) == 0`, so an extension field of the right characteristic is accepted.
- The forward API is `i32`-only. `W` is `i8` digits, so the prover must widen (4× the witness bytes for the duration of the projection) or `akita-projection` gains an `i8` entry.

---

## 6. Verifier

### 6.1 Today [R]

- Driver `akita-verifier/src/fold/mod.rs::verify_fold` :101-262 (order in §3.1); `receive_next_witness` :264-321.
- `stages/ring_switch.rs`: `RingSwitchVerifyOutput { relation_matrix_evaluator, compression: PreparedStage2Compression<E>, relation_address_geometry, digit_range_equality_low_variable_count, tau0, tau1, b, alpha }` :20-37; `ring_switch_verifier_with_challenges` :99-239 (layout :156, geometry :157-162, τ₀/τ₁ :181-182, compression support :194-226).
- `stages/stage1.rs`: `verify_stage1(rs, lp, relation_plan, grinding, level, layout) -> Stage1Replay` :216-320. Shape check :246-255; `PhysicalResponsePlan::new(lp, relation_plan)?` :256; cap extraction from the route :257-274; `stage1_verifier.verify(grinding, physical, level)` :275; η + `virtualization_families` :276-288; compression ρ :289-309; `Stage2Batch` :310-311. `Stage1Replay { batching_coeff, compression, range_image_evaluation, stage1_point, physical_l2_claim, physical_l2_families }` :207-214.
- `stages/physical_l2_norm.rs`: `verify_physical_l2_norm(plan, range, profile, cap, grinding, level)` :210-311 — masked-channel rejection :223-227; `l2_prefix` :242; `L2NormMerge` :261-262; sumcheck `SumcheckProtocol::PhysicalL2` :264-275; virtual evaluations :280-282; range image :283-284; `validate_integer_claim` :141-206 (`response_l2_sq > cap` → `InvalidProof` :163-165; `validate_integer_soundness` :166-167; Direct requires `response_l2_sq < modulus` :170); final identity `eq·leaf + norm_merge·value²` :50-109.
- `stages/stage2.rs`: `replay_stage2` :373-413 (input claim :385-394); `validate_stage2_replay` :416-479; `AkitaStage2Verifier::expected_output_claim` :268-354:
  `batching_coeff · eq(stage1_point, r) · w(w+1) + w·(relation_weight + packing_weight) + compression_oracle + row_weight·w·trace(r) + w·K_virt(r; stage1_point)`.
  `K_virt` = `eval_boolean_pair_tensor_families::<_, false, false>(challenges, &self.stage1_point, &self.physical_l2_families)` :332-336. Zero `batching_coeff` short-circuit :340-344.
- Compression: `evaluate_compression_oracle` :482-524 = `w·relation_weight + ρ·binary_weight·w(w+1)` with `binary_weight = support.evaluate_restricted_equality_at_point(stage1_point, point)` (`akita-types/src/proof/compression_relation_weights.rs:118-144`, the single MLE `Σ_{i∈support} eq(a,i)·eq(r,i)`).
- Interval indicator MLE: `EqPolynomial::prefix_sum(r, len)` (`akita-algebra/src/eq_poly.rs:269`), already used at `physical_l2_norm.rs:73`.
- `ClaimReplay` trait `akita-verifier/src/claims.rs:43-176` (`single_sumcheck` :131, `range_image` :160, `witness_eval` :167, `clear_values` :75); the masked verifier supplies its own implementation (`fold/suffix.rs` doc on `verify_suffix_level`).

### 6.2 Dependency rules [R]

- `scripts/check-crate-deps.sh:43-44`: `akita-verifier` forbidden set = `akita-planner akita-prover akita-cpu-backend akita-pcs akita-metal jolt-metal akita-zk-prover akita-zk-verifier akita-constant-time`. **`akita-projection` is not forbidden.** `akita-types` (:46-47) likewise does not forbid it.
- :118-136: the verifier and `akita-types` production graphs must not reach `getrandom` or `chacha20`.
- `akita-projection/Cargo.toml`: deps `akita-algebra`, `akita-error`, `jolt-field`, optional `rayon`, `serde`, `shake`; `rand_chacha` is a dev-dependency only. ChaCha12 is implemented inside the crate (`akita-projection/src/kernels/chacha.rs`), and `Cargo.lock` shows `shake` depending on `digest`, `keccak`, `sponge-cursor`. So the entropy grep at :131 (`getrandom`, `chacha20`) should not fire. I did not run `cargo tree`.
- No crate depends on `akita-projection` today; `docs/crate-graph.md:19,50,70-72` lists only `Projection → Error, Algebra, Field`. Adding an edge needs that file updated.
- `AGENTS.md`: verifier-reachable code may not panic. `akita-projection` has `#![warn(missing_docs)]` but I did not audit its point evaluator for panics or unbounded allocation on verifier input.

### 6.3 New verifier path [I]

1. In `verify_fold`, after `receive_next_witness` and before
   `ring_switch_verifier`: build the witness layout and `PhysicalResponsePlan`
   (pure geometry — today built later in `prepare_relation_claim`), derive the
   seeds, receive `y_W`, `y_Z`, `S_Z`, `S_E`, `S_T`; run
   `ProjectionResponse::decode_packed` (canonical + bounds) and
   `S_Z ≤ response_l2_sq_cap`, `S_E ≤ C_E`, `S_T ≤ C_T`.
2. New `stages/projected_l2.rs` replacing `verify_stage1` for the mode:
   degree-2 sumcheck with input `S_Z + ⟨λ_Z, y_Z⟩`, read `Z̃(r_A)`, check the
   output equals `Z̃(r_A)·(Z̃(r_A) + eval_transpose_at_point(plan_Z, seed_Z, λ_Z, r_A))`.
   It returns a `Stage1Replay` with `batching_coeff = 0`,
   `stage1_point = r_A` (already the right slot for `K_virt`),
   `physical_l2_claim = η·Z̃(r_A)`, `physical_l2_families`, and a new
   `projected: Option<ProjectedStage2Terms<E>>`.
3. `replay_stage2` (:385-394): add `ρ_E·S_E + ρ_T·S_T + ρ_Π·⟨λ_W, y_W⟩` to the
   input claim.
4. `expected_output_claim` (:268-354): add
   `(ρ_E·χ̃_E(r) + ρ_T·χ̃_T(r))·w² + ρ_bin·χ̃_bin(r)·w(w+1) + ρ_Π·w·eval_transpose_at_point(plan_W, seed_W, λ_W, r)`
   with `χ̃(r) = prefix_sum(r, end) − prefix_sum(r, start)`. The existing
   `evaluate_compression_oracle` binary term uses `stage1_point` as an equality
   anchor and must be bypassed for the mode.
5. `eval_transpose_at_point` requires `r.len() == plan.nu_z()`, so `plan_W.nu_z`
   must equal `relation_address_geometry.relation_point_variable_count()`; the
   audit must pin that.

---

## 7. Witness layout

[R]

- `akita-params/src/witness.rs`: `WitnessUnitLayout { group_index, chunk_index, global_block_start, num_live_blocks, z_range, e_range, e_geometry, t_range }` :85-94; `WitnessLayout` :98-114; accessors `z_range()` :346, `e_range()` :350, `t_range()` :359, `e_coefficient_index` :364, `t_coefficient_index` :412, `z_coefficient_index` :470.
- `WitnessLayout::new(lp, opening_batch, relation_geometry, num_chunks, quotient_plan)` :757-932. Body is chunk-major; inside a chunk each group is `[Z | E | T]` laid out from a running cursor with **no padding between Z, E and T** (:869-872). After each chunk the cursor is aligned to `successor_block_len` only when `num_chunks > 1` (:884-896). Then the tail (`witness/tail.rs`): quotient rows, compression layers, alignment ranges, integer quotients, randomness.
- `units()` :990, `tail_range()` :1002, `compression_layers()` :1008, `negative_binary_support_intervals()` :1014-1022 (one interval per compression layer, from the first `f` span to the end of the `h` span), `compression_alignment_ranges()` :1031 (committed cells with a range constraint and no relation equation; the honest prover writes zero, the verifier does not require zero), `live_coeff_len()` :1095.
- `akita-types/src/proof/relation_range_image.rs::RelationRangeImagePlan::new` :430-588 re-checks `z_range.end == e_range.start`, `e_range.end == t_range.start` (:524-534) and exposes `witness_layout()` :616, `digit_witness_domain()` :604.
- `PhysicalResponsePlan::new` :55-131 refuses precommitted groups and more than one group (:67-71) and derives one segment per unit `{ physical_start, physical_len, witness_start }` (:87-102).
- `akita-params/src/layout/tail_segments.rs` describes the **terminal** response shape (`TailSegmentLayout` :53, `TerminalResponseShape` :85, `z_linf_cap` :76,236). It is not the layout of a recursive level's next witness.
- `akita-types/src/l2_sites.rs` holds transcript sites, not layout.

[I] In existing types:

- `χ_E` = union of `unit.e_range()`; `χ_T` = union of `unit.t_range()`;
  `χ_bin` = `negative_binary_support_intervals()`. For one group and one chunk
  each is a single contiguous interval.
- They are **contiguous but not power-of-two aligned**: `e_range` starts at
  `z_len = positions · depth_witness · depth_fold · d`. So an indicator is not
  a product of bit selectors; use two `prefix_sum` calls on the verifier and an
  interval fill on the prover. With several chunks or groups the indicators
  become unions of scattered intervals (milestone 3).
- At the milestone level (Raw, ReducedEvaluation) the tail holds no quotient or
  compression digits, so `W = [ẑ | ê | t̂] + padding`.
- `S_E` and `S_T` are sums over those intervals of `i8²`; the prover computes
  them in the same pass that widens `W` for the projection.

---

## 8. Tests to copy

[R]

- `akita-pcs/src/scheme/tests/onehot/selective_l2.rs` (102 lines): `selective_l2_proof_rejects_transcript_mutations` — fp128 one-hot, `NV = 30`, batch 4, 512 MB stack; uses the **shipped catalog** (`workspace_scheme::<OneHotCfg>`), flips one byte at four offsets and truncates. Slow.
- `akita-pcs/tests/akita_small_field_e2e/selective_l2.rs` (245 lines): `fp32_ext4_l2_pcs_roundtrip_and_stage2_rejections` (NV 28) and `fp32_nv20_shipped_terminal_route_roundtrip_and_rejections` (NV 20). Both resolve a shipped schedule and assert the L2 step's shape. fp32, so not the projection's field.
- Neither hand-builds a schedule. The two templates that do:
  - `akita-pcs/tests/q128_offset275_e2e.rs` — declares a `CommitmentConfig` by macro (:28-66), **plans its own schedule at test time** with `akita_planner::find_schedule(&key, contract, &[], &policy, Cfg::ring_challenge_config)` (:94-103), wraps it with `ValidatedScheduleCatalog::try_new(family, [(profiles, schedule)], &policy, ring_challenge_config)` and `TrustedScheduleCatalog::new(validated, CHUNKING)` (:104-121). `NV = 14`, not ignored: the fastest 128-bit end-to-end test in the tree. Wrong prime for the projection (§0.3) — copy the structure, use `fp128::Field`.
  - `akita-pcs/tests/small_modulus_root.rs` (629 lines) — opt-in extension precedent: custom config :54-98, **rewrites one level of a planned schedule** (`small_modulus_root(&field.root.params)` :109-140), stores the one-row catalog as `small_modulus_root/schedule_row.json`, loads it with `AkitaCommitmentScheme::<Cfg>::from_schedule_artifact(STORED_ROW, chunking)` (:229-233; `akita-pcs/src/scheme/mod.rs:44`), and has an ignored test that the stored row equals the planned row (:379-381). Its rejection tests (:463-609) tamper at the witness, the prover and the verifier. All `#[ignore]` at 26 variables.
- Loading a catalog **always audits the row** (`ValidatedScheduleCatalog::try_new` `akita-schedules/src/artifact.rs:169-193` → `ResolvedScheduleRow::try_new` → `audit_resolved_schedule`, then `validate_schedule_challenge_hooks`). There is no unaudited constructor reachable from a test in `akita-pcs`.
- Golden digests: `akita-pcs/tests/golden_proof_digests.rs`. Schedule drift: `scripts/generate-schedule-artifacts.sh`, `scripts/check-external-schedule-artifacts.sh`.
- Unit-level oracles worth copying: `akita-cpu-backend/src/opaque/relation_weights/stage2.rs:336-536` (dense-versus-factored weight tests), `relation_range_image/round_flow.rs:402-428` (round message reconstruction on `Prime128Offset275`), `akita-verifier/src/stages/stage2.rs:526+` (verifier Stage-2 fixture with hand-built `WitnessLayout`).

[I] First test: clone the `q128_offset275_e2e.rs` skeleton with `fp128::Field`
and a size whose plan has a Raw + ReducedEvaluation + L2 recursive level, set
the mode on that one level, rebuild the catalog, prove, verify, flip bytes.
What the smallest such `NV` is must be found by running the planner; the
shipped rows suggest every size has such a level, but the smallest shipped row
was not identified by `num_vars` in my read.

---

## 9. Opt-in path

[R]

- `akita-config/src/lib.rs`: `policy_of::<Cfg>(chunking) -> PlannerPolicy` :102-128; `CommitmentConfig::ring_challenge_config(d)` :444; `selective_l2_response_model()` :523-525 (default `TypedProtocolMomentsV1`; doc :511-522 says the model is part of catalog identity); `TrustedScheduleCatalog::from_artifact_bytes(bytes, chunking)` :192-205.
- `akita-schedules/src/runtime.rs`: `SelectiveL2ResponseModelId { Disabled, TypedProtocolMomentsV1, TypedProtocolMomentsUniversalLinfFoldDigitsV1 }` :23-52, tags :55-62; `PlannerPolicy` :246-272 (`inner_basis_range`, `opening_basis_range`, …); `selective_l2_response_model_enabled()` :295.
- `akita-schedules/src/policy_digest.rs:8-56`: digest over every policy field.
- Planner: `append_selective_l2_candidates(candidates, seeds, request, search, successor_policy)` `akita-planner/src/schedule_params/candidate/recursive.rs:659`; matrix derivation `akita-schedules/src/candidate.rs:34-93`.
- Catalog entry: `ValidatedScheduleCatalog::try_new` `akita-schedules/src/artifact.rs:169`.

[I] Minimal hand-built schedule with one level in the new mode, planner
untouched:

1. Test-local config `ProjectedL2Cfg` forwarding to `fp128::Dense` with its own
   `schedule_family_name()` and a new associated selection
   (`fn projected_l2_shortness() -> ProjectedL2Policy`, default `Disabled`).
2. Plan the ordinary schedule with `akita_planner::find_schedule`.
3. Take the chosen recursive `FoldParams`, set `params.shortness = Some(..)`
   with plans from `ProjectionPlan::select_for_modulus(Q128_MODULUS, nu_w, H_W, 32, bits)`
   and the Z plan; leave A's `L2` route, widths, digit depths and
   `input/output_witness_len` untouched (the witness layout does not change in
   milestone 1 because bases and depths do not change).
4. `ValidatedScheduleCatalog::try_new(..)` with `policy_of::<ProjectedL2Cfg>` —
   requires the audit arm of §1.4 and the policy field.
5. `AkitaCommitmentScheme::new(TrustedScheduleCatalog::new(validated, CHUNKING)?)`.

Because the layout is unchanged, the predecessor level, the commitment of the
level's input witness and the terminal level are byte-compatible with the
ordinary schedule; only this level's proof segment differs. That is what makes
the one-level slice testable.

---

## 10. Hazards for the "ONE recursive level" slice

1. **Stage-1 transport is shared with the binary root.**
   `prove_stage1_session` (`fold/sumcheck.rs:291`, doc :287-289) and
   `prove_stage2_session` (:650) are extension seams (#285). Add a sibling
   transport; do not branch inside them. [R location, I advice]
2. **Range-image binding is baked into Stage 2 on both sides.** The plan type
   (`ValidatedRelationSessionPlan`, `stage1_point`, `range_image_evaluation`,
   `basis`), the prover input claim (`sumcheck.rs:629-632`), the kernel
   (`split_eq`), `Stage1Replay`, `replay_stage2` (:385-394) and the final
   identity all assume it. The zero-coefficient path makes it inert without
   removing it. [R]
3. **Relation geometry depends on `DigitRangePlan`.** `ring_switch_finalize`
   :120-126, `prepare_relation_claim` (verifier, `relation_claim.rs:49`),
   `nonterminal_level_layout` :173, `append_nonterminal` :255, `prove_fold`
   :630, `verify_stage1` :246 all call `DigitRangePlan::new(1 << log_basis_open)`,
   which fails above basis 64. "No protocol ceiling" needs these decoupled
   (milestone 2); milestone 1 must keep `log_basis_open ≤ 6`. [R]
4. **`i8` digit storage.** No wider digit table exists; with it, `z` cannot be
   one digit, so the response-norm sumcheck is in scope (§0). [R]
5. **τ₀ is drawn and priced unconditionally** in ring switch on both sides and
   in the grinding plan. [R]
6. **Projection inputs need geometry before challenges.** The plan objects are
   built inside the functions that also draw α/τ; both sides need the split.
   [R location, I advice]
7. **Audit and identity.** The catalog loader always audits; the L2 audit
   rebuilds A through `selective_l2_inner_matrix` (fold level ≥ 3, one claim,
   one chunk, basis ≥ 8) and the challenge hook pins the selective-L2 challenge
   family. A new policy field changes every catalog digest unless absorbed only
   when non-default. [R]
8. **B and D carry only an L∞ key** and their occurrences are hard-coded
   `Linf`. The acceptance criterion on `estimate_schedule_security` cannot pass
   without the Euclidean key. B's key is part of level *i*'s parameters but the
   commitment under it is formed at level *i − 1* (`commit_next_witness` uses
   the successor's params), so a rank change at B moves the predecessor's
   payload size. [R structure, I consequence]
9. **Projection domain limits.** `nu_z ∈ 10..=26`; the W plan's `nu_z` must
   equal the Stage-2 variable count; only the Q64 and Q128 primes; `z_abs_cap ≤ 2^31`;
   forward input is `i32`. [R]
10. **Verifier dependency closure.** `akita-projection` is allowed by name and
    carries its own ChaCha, so the `getrandom`/`chacha20` grep should pass; its
    default `simd` feature and its panic behaviour on verifier input were not
    audited against the verifier no-panic contract. [R rule, I risk]
11. **Site and tag collisions with the whiteout branch** (site family 14,
    `SumcheckProtocol` 6, site-id family 117, discriminator 19). [R values, I risk]
12. **`ProjectionResponse.sum_sq_z` for `W`** has no role in the spec (§2). [I]
13. **Binary term without an equality anchor** relies on integer
    non-negativity of `w(w+1)`; state it in the security obligations. [I]
14. **Typed oracle order differs from transcript order** (`wire.rs:225-259`
    serializes the binding late). Size tests that compare the oracle with the
    stream must be extended in step with `proof_size.rs`. [R]
15. **Other backends.** `OpaqueStage1Kernel`/`OpaqueStage2Kernel` are
    implemented outside the CPU backend (the dependency script names
    `akita-metal`). New trait methods need default-error bodies, as
    `begin_root_digit_range` has. I did not open the other implementations. [I]

---

## 11. Proposed commit order

Each commit compiles; each names what its test proves. Commits 1–4 change no
proof byte (golden digests and artifact drift must stay green after each).

1. **params: level shortness mode (inert).**
   `akita-params/Cargo.toml` (+ `akita-projection`), `layout/params.rs`
   (optional field, serde default, JSON skip), `layout/params/descriptor.rs`
   (append when `Some`), `lib.rs` exports, `docs/crate-graph.md`.
   Test: round-trip of a row with and without the field; existing `.aks` bytes
   unchanged.
2. **params: Euclidean key for B and D + occurrences.**
   `sis/ajtai_key.rs`, `sis/l2_table.rs` (role if needed),
   `schedule/sis_occurrences.rs`, `akita-sis-estimator/src/schedule_security.rs`.
   Test: occurrence list of a hand-built level reports `L2Squared` for B and D.
3. **transcript: sites, grinding sites, level layout.**
   `akita-transcript/src/proof_stream.rs` (site family),
   `akita-types/src/projected_l2_sites.rs` (new), `akita-types/src/lib.rs`,
   `akita-params/src/transcript_grinding.rs` (appended variants, tag 6),
   `transcript_grinding/plan.rs` (mode branch in `append_nonterminal` and the
   second walk at :803), `akita-params/src/proof_size.rs` (mode-aware layout),
   `akita-config/src/transcript_grinding_plan.rs` (tests).
   Test: transcript-shape test for the new layout; unchanged plans for every
   shipped schedule.
4. **schedules/config: selection and audit.**
   `akita-schedules/src/{runtime.rs,policy_digest.rs,audit.rs,artifact.rs}`,
   `akita-config/src/lib.rs`.
   Test: a hand-built row passes the audit; a row with a wrong plan or cap is
   refused; policy digests of shipped families unchanged.
5. **types: oracle proof values + shared plan.**
   `akita-types/src/proof/{levels.rs,wire.rs,relation_range_image.rs}` (a
   `ProjectedShortnessPlan` beside `PhysicalResponsePlan`: segment intervals,
   plans, caps), `akita-types/Cargo.toml`.
   Test: interval indicators against a brute-force table on a small layout.
6. **verifier: replay of the mode.**
   `akita-verifier/Cargo.toml`, `stages/projected_l2.rs` (new),
   `stages/{stage1.rs,stage2.rs,ring_switch.rs,relation_claim.rs,mod.rs}`,
   `fold/mod.rs`, `claims.rs` if a replay hook is needed,
   no change expected in `scripts/check-crate-deps.sh`.
   Test: `expected_output_claim` against a brute-force sum over a small
   hand-built witness (extend the fixture at `stage2.rs:526+`), including
   `eval_transpose_at_point` against `eval_transpose_slab`.
7. **cpu backend: kernels.**
   `akita-cpu-backend/Cargo.toml`,
   `opaque/sumcheck/projected_response_norm.rs` (new),
   `opaque/sumcheck/relation_range_image/additional_terms.rs` (interval
   constructor), `opaque/relation_weights/stage2.rs` (slab addend),
   `opaque/recursive/witness/stage_sessions.rs`, forward projection on the
   witness handle.
   Test: exact-integer test of `S_Z`, `S_E`, `S_T` and both images against
   `akita_projection::project_and_l2_sq_i32`; round messages sum to the claim.
8. **prover: orchestration.**
   `akita-prover/Cargo.toml`, `backend/{traits.rs,metadata.rs,plans/relation.rs,plans/mod.rs}`,
   `protocol/ring_switch.rs` (split), `protocol/prove/fold/{mod.rs,sumcheck.rs}`
   (sibling of `prove_stage1`, mode branch in `prove_stage2`).
   Test: prover and verifier agree on a single level driven directly.
9. **pcs: end-to-end and rejections.**
   `akita-pcs/tests/projected_l2.rs` (new, from the `q128_offset275_e2e.rs`
   skeleton with `fp128::Field`).
   Tests: prove and verify; a norm claim above its cap; a tampered image; a
   witness whose square sum matches only modulo q; byte flips. The compression
   rejection needs a Compressed level and can follow.
10. **docs.** `docs/branches.md` extension list, book pages named in the spec.

Not in this list, by the spec's own staging: planner candidates, per-role
bases above 64, mixed-width storage, the root fold, several chunks or groups,
the 64-bit field, masked folds.
