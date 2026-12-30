# Spec: Projected L2 Norm Check

| Field         | Value |
|---------------|-------|
| Author(s)     | @quangvdao, Claude |
| Created       | 2026-12-25 |
| Revised       | 2026-12-27 |
| Status        | active |
| PR            | #542 |
| Supersedes    | On projected-L2 levels only, the L∞ A-route rule of `specs/subring-coefficient-packing.md` (Decision; Linf security route and the preserved L2 identity) |
| Superseded-by | |
| Book-chapter  | |

The key words **MUST**, **MUST NOT**, **SHOULD**, **SHOULD NOT** and **MAY** are
to be interpreted as described in BCP 14 (RFC 2119, RFC 8174) when, and only
when, they appear in all capitals.

## Summary

Every nonterminal fold proves that its next witness is short with a digit-range
proof (L∞). The range proof forces small digits, so witnesses are long, and it
adds a Stage-1 sumcheck whose degree grows with the digit alphabet. The
*projected L2 norm check* replaces it, per level, with one structured random
projection of the short part of the next witness and exact squared-norm terms in
the existing degree-3 relation sumcheck. The projection supplies an integer
lift: once its image is short, every sum of squares that the sumcheck proves
modulo `q` holds over the integers. A, B and D are then priced by Euclidean
collision bounds, and each witness segment gets its own power-of-two radix
chosen from its norm cap. The prover picks witness storage at run time from
exact values, the schedule fixes the terminal's encoding, and optional public
shifts bring digit energy close to uniform; provisional planner figures put
planned schedules about 20% below the current catalog (Performance). The mode is
selected by the schedule, compiled only under the off-by-default Cargo feature
`projected-l2`, and leaves every existing configuration byte-identical.

## Intent

### Goal

Add `NormCheck::ProjectedL2` to the per-level `FoldProofShape`. A level with it
proves `SegmentBound::L2Squared` for opening, inner-image and response digits.
It proves `NegativeBinary` for compression digits and nothing for ring-switch
quotient digits, bounds the un-hatted response by the route its fold-digit count
fixes (route (a) at `δ = 1`, route (b) above), and is priced by
`collision_bound`. Coefficient-packing levels (folds 0 and 1 and every
multi-chunk fold) are admitted: their subring challenges price A with the
challenge subring's operator-norm bound (Security: A collision). Levels with
integer quotient rows, a small-modulus group (small-modulus roots included), or
an opened precommitted or setup-prefix group, and a native (binary-field) root,
stay on the digit-range proof. A schedule with a projected-L2 level also fixes
its terminal response encoding by schedule constants, and its levels may shift
their digits.

### Invariants

1. **Byte identity.** With no projected-L2 level selected, setup, commitment,
   proof and transcript bytes equal `main` at the merge base, with
   `projected-l2` off and on (`docs/branches.md` rules 1 and 2). Protected by
   `crates/akita-pcs/tests/golden_proof_digests.rs` and schedule-artifact
   drift. No existing artifact changes (rule 6). A catalog with a projected-L2
   level is not an existing configuration, because `main` rejects its stored
   forms; rules 1–4 therefore constrain only catalogs that never select the
   mode.
2. **Selection.** Only a schedule selects the mode. Enabling the feature
   selects nothing (rule 3). The mode never reads `dev-protocol`. A planner
   policy field added for the mode is absorbed into the policy digest only when
   it is not the default.
3. **Append-only.** New `GrindingSite`, `SumcheckProtocol`, stored-form and
   proof variants are appended. Data variants (`NormCheck::ProjectedL2`,
   `SegmentBound::L2Squared`, `SisKey::L2`) are not feature-gated; engines are.
4. **Lift budget.** For each projected part `j`,
   `ProjectionPlan::select_for_modulus(q, ν, H_j, X_j, a_j)` succeeds when the
   schedule is validated, with a primary topology or, over `q = 2^64 − 59`
   at `ν ≤ 26`, a fallback; this certifies `Q_j < q`.
5. **Order.** Every projected cell is bound by the successor commitment before
   its seed is drawn. Images and sums are absorbed before `λ`. Every prover
   integer, shifts and flip bits included, is absorbed before any challenge
   that depends on it.
6. **Typed rejection.** Every verifier check below is a release check with a
   typed error. Verifier-reachable code, `akita-projection` included, follows
   `docs/verifier-contract.md`.
7. **One owner per formula.** Caps, collision norms and the admissibility
   checks: `akita-params` (`FoldProofShape::derive` per level, the SIS
   occurrence inventory per comparison class, both through `collision_bound`;
   schedule validation for the terminal checks, the terminal's filter
   certificate and the pool-exhaustion limit; one deterministic-bound function
   and one prover-admission comparison, which `validate_fold_response_capacity`
   and the planner call). Term weights at a point: `akita-types` for the
   norm-check terms (`NormCheckTerms::weights_at`) and `akita-verifier` for the
   Stage 2 term set (`RelationSumcheckTerms::weights_at`, `stages/stage2.rs`).
   Image acceptance and transpose evaluation: `akita-projection`.
8. **Enforced caps equal priced radii.** The value the response-norm check
   enforces on the response is the value A is priced at (`cap_Z2`, enforced
   equal to A's stored cap by the derived-response-cap check); the radii B and D
   are priced at are the sums of the square-sum caps over `I_T` and `I_E` (the B
   and D radii check).
9. **Storage is not a completeness parameter.** No cap, completeness term or
   verifier-side check depends on a prover storage width; the prover picks
   storage at run time from exact extrema (Prover storage). The only width rule
   is the prover admission, which limits cell bounds to the widest store:
   `2^15 − 1`, or `2^31 − 1` with the `I32` store.

### Non-Goals

- Masked (zero-knowledge) folds and four-square slack: they get their own spec.
- Changes to the terminal fold other than its response encoding (Protocol:
  terminal response encoding).
- Small-modulus groups and integer quotient rows (the small-modulus exclusion),
  and levels that open a precommitted or setup-prefix group (the precommit
  exclusion): both exclusions are permanent (Alternatives Considered).
- Changes to existing schedules, to the selective-L2 route, or to A's stored
  route. Moving A's cap into the new shape changes bytes and waits for a
  `dev-protocol` change.
- Non-power-of-two radices; the Metal backend; Jolt integration.

## Evaluation

### Acceptance Criteria

- [ ] Golden proof digests and schedule artifacts are unchanged with
      `projected-l2` off and on; each PR that touches files shared with `main`
      records a proof-byte comparison against `main`.
- [ ] A build with `projected-l2` on and only existing schedules produces no
      projected-L2 level.
- [ ] Both end-to-end rows (Testing Strategy: `δ = 1` with `I16` cells, and
      `δ = 2` under route (b)) prove and verify; each proof's length equals
      `FoldProofShape::proof_bytes()`; one new golden digest row each.
- [ ] Each verifier check has a rejection test (Testing Strategy).
- [ ] Prover weight tables equal the verifier evaluators at a random point
      (interval indicator, plane indicator, compression weight, `Πᵀλ`, the
      components of `ω₀`).
- [ ] Each admissibility check (Architecture) rejects a crafted schedule with a
      typed error: each level check of `FoldProofShape::derive`, the class
      checks (class price, Euclidean A class, table ceiling), the terminal
      route-and-width, Rice-width and filter-certificate checks, the
      pool-exhaustion limit and the prover admission (Prover storage).
- [ ] A projected-L2 packed fold at fold 1 (one chunk) and a two-chunk packed
      fold prove and verify; an L2 A route at a packing fold that is not
      projected-L2 is rejected.
- [ ] The planner computes the schedule's honest-failure bound (Completeness:
      failure target) and it is at most 2^-128: proved terms for projected-L2
      levels and a terminal that reads a projected-L2 witness, the existing
      modelled terms for every other level, reported as modelled.
- [ ] Every filtered draw of a projected-L2 level and of a terminal that
      reads a projected-L2 witness is symmetrized (Completeness: mean identity), and every other
      draw reads no trailer and keeps its challenges.
- [ ] The route-(a) end-to-end row ends in an `I32` terminal with the
      searched Rice width, each row's terminal width being the one the terminal
      route-and-width check derives, and a schedule with shifts on `ẑ`, `ê` and
      `t̂` and a flip bit proves and verifies.
- [ ] Guardrails hold for existing configurations (Architecture).
- [ ] The Performance table is filled from `projected_l2_study` schedules
      planned with deterministic cell bounds and from measured runs.

### Testing Strategy

- **Bytes:** golden digests, `scripts/generate-schedule-artifacts.sh` and
  `scripts/check-external-schedule-artifacts.sh`, with the feature off and on.
- **Rejection:** altered image coordinate; image coordinate above `m_j`;
  output-group sum above `C_j`; noncanonical or truncated image encoding; square
  sum above its cap; square sum altered within its cap (fails Stage 2); wrong
  segment interval; response-norm bound above `cap_Z2` with every square sum
  within its cap (route (a) with two pieces of `I_Z`; route (b) with a split top
  plane); linear sum violating the
  linear-sum check; shift above `T_max`; compression cell outside `{−1, 0}`
  (to build, on a compressed level such as the packed end-to-end rows' fold 1).
- **Admissibility:** one crafted schedule per admissibility check
  (Architecture): each level check of `FoldProofShape::derive`, the class price,
  Euclidean A class and table-ceiling checks, the terminal route-and-width,
  Rice-width and filter-certificate checks, the pool-exhaustion limit and the
  prover admission (Prover storage).
- **Audit rule:** loads through `ValidatedScheduleCatalog::try_new` of an
  evaluation-trace level at fold level 2, one at ring dimension 64 unfiltered
  and one at 256 filtered, which the audit admits; and one rejected load for
  each of these checks: a filtered draw whose exhaustion bound exceeds the
  margin (pool-exhaustion limit); a stored fold-challenge config that disagrees
  with the choice (challenge hook, filter-certificate check); a `ẑ` radix whose
  balanced digits exceed `2^31 − 1` (fold-pair range; the field-decomposition
  limit, which no loaded row's `δ` reaches, is a unit test of
  `GadgetDigits::validate_projected_fold`); a level that fails the
  derived-response-cap check (shape derivation); a B or D key under the
  coefficient-L∞ digest (key check); a stored A priced at `κ₁` under
  `Certified`, or at the certificate's `Γ` under `Unfiltered` (A rebuild); a
  native row whose root is projected-L2, loaded through `try_new_native_root`
  (native root); and a B or D key one bucket below its radius's price (B and D
  prices), beside a B key one bucket above, which loads (covering test).
  Through `ResolvedScheduleRow::try_new`, the planned dense schedule with a
  fold-2 `Direct` level loads, and is refused with one fold digit removed from
  the fold reading that level's witness, below its response floor (response
  floor). The honest source energy has closed-form unit tests at a one-hot
  root, one unit per source chunk, and after a projected-L2 fold, `E_h` and
  twice `E_h` under the tensor subfield projection; `E_h` has one at a
  two-chunk level, by cell class (Envelopes).
- **Algebraic properties:** prover tables against the verifier evaluators at a
  random point, the plane indicator also on a chunk whose response starts off a
  multiple of `δ·a`; image-only codec round trip; Lemma L's interval checks at
  their boundaries.
- **Verifier contract:** decoders of the new fields under the existing fuzz and
  proptest harnesses.
- **Storage:** the `I16` first bind against field folding of the lifted cells
  (random `i16` cells including `−2^15` and `2^15 − 1`, odd lengths); the
  promoting writer with a wide value at a block boundary, and `Packed` when no
  value is wide; a transferred `I16` witness re-imports byte-identically, and
  each rejection of its decoder; `project_parts` images and square sums from
  an `I16` store with cells at `±(2^15 − 1)` and `−2^15`, against the same cells
  lifted to `i64`; a projected-L2 producer's bound admits `±X` and rejects
  `X + 1`.
- **Shifts:** greedy plane energy at most `n·u_b` per lower plane and the
  top-digit bound, for the top-carry and carry-plane shifts, on adversarial residue histograms (uniform
  residues, clusters, half-integers); prover tables with `ω₀` against the
  verifier evaluators; rejection of `T` above `T_max`, of a flip byte other than
  `0` or `1`, and of an altered `T_E`, `T_T` or `f` (fails Stage 2); a trusted
  load of a level with a carry-plane segment of `t̂` and one of `ê` (Audit rule),
  and its refusal with the shift dropped or with the shift at the canonical
  depth; the stored depth of a shifted segment at every radix from `2^2` to
  `2^8` over 128- and 64-bit fields; the response, opening and inner-image
  shares and the flip of the compression weight under both relation modes;
  end to end, shifts on packed and reduced levels: the checked-in dense nv16
  schedule with every recursive fold projected, its packed fold 1 shifting
  `ẑ` and `ê` with a flip bit and its reduced fold 2 shifting `ẑ`, `ê` and
  `t̂` with a flip bit; the planned dense schedule with a projected root
  shifting `ẑ` and every recursive fold projected, its packed one-chunk
  fold 1 shifting `ẑ`, `ê` and `t̂`; and the checked-in dense nv14 schedule
  shifting `ê` and `t̂` of its fold 2 at radix `2^4` under carry planes, each
  matching its byte model, rejecting a wrong claim and pinned by a golden
  line.
- **Terminal encoding (unit level):** on a crafted `TerminalResponseShape` with
  `coeff_width = I32`, the encoding round trip; the width-generic decoder, which
  rejects a value above `X_term`, a quotient above its bound and a payload above
  `P(k*)`; the exact `i32` terminal mat-vec against field arithmetic, with cells
  at `±(2^31 − 2^15 − 1)`; the prover's terminal acceptance at the scheduled
  width; the width at `min(⌊√cap_term⌋, β_∞)` on both sides of the minimum and a
  width other than the scheduled one rejected by the audit; and frozen bytes of
  the binary group form's three `z_linf_cap`-position states, each with a binary
  round trip. `k*` equals a brute-force minimum of `P` over `k < 64`; schedules
  without a projected-L2 level keep their terminal bytes. A schedule with an
  `I32` terminal proves only with the prover orchestration, so the end-to-end
  tests (below) prove it.
- **End to end:** the end-to-end rows are two planned schedules, built from
  the structure of `crates/akita-pcs/tests/q128_offset275_e2e.rs` but over
  `fp128::Field` (`Prime128Offset275` cannot use the projection), whose target
  level, one recursive fold of an `fp128_dense` row at fold index 3 or 4 (ring
  dimension 64, one chunk, one group), is switched to projected L2. The
  route-(a) row folds it at `δ = 1` with `I16` cells and ends in an `I32`
  terminal; the route-(b) row folds it at `δ = 2` with `Packed` cells. Each
  row's terminal width is the one the terminal route-and-width check derives.
  The planner places the level with
  `find_schedule_with_required_projected_l2_level`, whose
  `ProjectedL2Suffix::Terminal` ends the schedule at the terminal reading its
  witness, `ProjectedL2Suffix::Searched` plans the cheapest suffix, and
  `ProjectedL2Suffix::Raw` the cheapest with the level on a raw payload, on
  which the end-to-end rows folding on past the level shift it; the
  terminal-reading row with its response shifted is planned with
  `ProjectedL2Suffix::Terminal` over quotient-lift relations alone; in
  `crates/akita-pcs/tests/projected_l2_e2e.rs` the first two prove and verify
  a fold-2 level under the digit-norm route, the terminal-reading one under
  `I32CellsSearchedRiceV1`, each pinned by a golden line and driven through a
  failed image check. A further terminal-reading row opens that level at
  radix `2^10`, its `ê` in `i16` planes and cells: it matches its byte model,
  rejects a wrong claim and is pinned by a golden line. A dense row with a
  fold-2 `Direct` level proves and verifies through the fold reading its
  witness, whose three radix-`2^5` fold digits reach the witness's response
  floor; it matches its byte model, rejects a wrong claim and is pinned by a
  golden line. Two planned schedules whose root is the projected-L2 level,
  one dense on the digit-norm route (four digits of radix `2^6`) and one
  one-hot on the direct route, with B and D also searched at ring dimension
  32, each followed by the cheapest suffix, load through the audit, match
  their byte models, reject a wrong claim and are pinned by golden lines; a
  commitment to the dense root whose B key names another collision bucket at
  the same rank is refused against its row.
- **Opening digits past `2^8`:** D's exact 16-bit product against schoolbook
  composition with digits at `i16::MIN` and `i16::MAX`, and its refusal of a
  digit outside the radix's balanced range; opening rows decomposed at radices
  `2^8`, `2^9` and `2^16` into planes of the width the radix selects,
  recomposing the row, and refused past `2^16`; the prover admission of radices
  `2^9` to `2^15` on a reduced-evaluation projected-L2 level, and its refusal
  at `2^16` (cell bound), under a quotient-lift relation, of a shifted `ê`, on
  a digit-range level and past D's exact-product capacity.
- **Packing:** end to end at a packed fold 1 with one chunk and at a two-chunk
  packed fold; A's price at both equals `collision_bound` with the drawn subring
  family's `Γ` (`κ₁` at `s = 64`), and a filtered draw there is symmetrized,
  while the unfiltered `s = 64` draw is not. `I16` coefficient-packing partials
  against the same cells lifted to `F`, with values at `±(2^15 − 1)` and
  `−2^15`, on both branches of `seam_packing_partials` (`live_coeff_len` equal
  to and below `num_rings·D`); and one end-to-end row in which a packed fold
  reads a wide witness (cells outside the packed range), because the promoting
  writer stores `Packed` whenever the actual cells fit. At the checked-in
  roots' block counts, a one-hot root's response stays within the packed
  range. A projected-L2 level's witness is wide when its response
  coefficients reach `±128` and are held whole or in digits wider than eight
  bits: W2R3's fold 1, read by its packed fold 2, on the direct route
  (`δ = 1`) or with response digits of radix above `2^8`. Either change moves
  fold 1's output off the checked-in geometry of fold 2, so the row is
  planned with the planner's packed folds (Execution: Packing levels). Each
  of these schedules loads through
  `ResolvedScheduleRow::try_new`, so it passes the audit at the root, at fold 1
  and at the two-chunk fold (Audit rule); a trusted load of a filtered
  single-chunk packed level at `s = 128` covers the later packed folds, which
  the fp64 dense schedules planned with deterministic cell bounds use at folds
  2 and 3 (Performance). It loads at fold 1 of an Fp128 one-hot row, because no
  checked-in level past fold 1 has the `d_A ≥ k·128` that packing at 128 needs,
  and neither the draw nor A's audit reads the fold's index.
- **Consecutive levels:** end to end on W2R3's checked-in schedule with every
  recursive fold projected-L2 at its opening radix, each drawing the
  production family at 64 unfiltered: two packed two-chunk folds at `s = 64`,
  one compressed and one raw, then two evaluation-trace folds, where the
  certified `(31, 11)` shell leaves A's rank unchanged at a larger acceptance
  cap; each fold after the first reads its predecessor's projected witness at
  the bound that predecessor accepts, its acceptance cap at that witness's
  honest energy `E_h` (Completeness: fold attempt), and an `I32` terminal
  reads the last, drawing the production family unfiltered, where the
  certified shell also leaves its A rank of 5 unchanged and costs 66 more
  bytes in the planner's estimate. B and D are re-keyed and the successor's
  blocks, group and chunk ends follow each output. The row asserts the base
  schedule's shape and the admitted draws and bounds, matches the byte model,
  rejects a wrong claim and is pinned by a golden line. With its last fold
  drawn at half its honest source energy, the audit refuses the schedule
  (honest acceptance cap).
- **Tensor packing (Fp64):** end to end on a dense fp64 schedule planned with
  its fold-3 level projected-L2 (digit-norm, two digits of radix `2^8`, B and
  D at 64), in the `fp64_tensor` submodule of
  `crates/akita-pcs/tests/projected_l2_e2e.rs`. The level opens by evaluation
  trace, so it commits its source by the tensor subfield projection
  (`CommittedSourceEncoding::for_producer`); its witness leaves the packed
  cells, and fold 4, an evaluation-trace fold, tensor-packs it from `I16`
  cells. Each committed cell is a witness cell or the sum or difference of
  two, so the committed source's bound doubles
  (`WitnessCoeffBound::committed_source`) and its energy at most doubles
  (`committed_source_energy`): the level's deterministic bounds read the
  doubled bound, fold 4's response floor
  (`CommittedGroupParams::carries_projected_source_response`) the doubled
  energy, and the prover admission keeps fold 4's doubled bound within the
  `I16` store. The row asserts both encodings and the witness width, matches
  the byte model, rejects a wrong claim and is pinned by a golden line.
- **Planner:** artifact drift for the new artifacts; every artifact passes the
  audit (Audit rule). At a placed packed level the planner's forms draw at the
  packing subring, open every chunk, agree between the fold policies, and
  leave out a form whose re-keyed B or D image the compression ladder cannot
  take (Execution: Packing levels). The dense placed fold 2 plans on a
  compressed payload and passes the audit. A required projected-L2 root
  plans on the one-hot preset with B and D searched down to ring
  dimension 32: the root is the schedule's one projected-L2 level, and the
  row passes the audit and the prover admission.
- **Symmetrized draws:** `E[M_{c'}ᵀM_{c'}] = κ₂²·I` and `E[c'] = 0` by exact
  enumeration over every `(J, ε)` at `d = 8` and `16`, on a base set that
  breaks both and is asserted to; spec vectors for the trailer layout at every
  certificate row and at counts 3, 8 and 37, so that some trailers straddle a
  64-bit word: each drawn challenge equals `ε·σ_J` of its pool-only decode,
  with trailer `i` read by hand at bit `B·K + i·(log₂ d + 1)` and the map
  computed by exponent reduction; each drawn challenge stays in the shell's
  canonical order with the same operator norm, below `Γ`; `set_bits` and `Γ`
  equal the unsymmetrized family's; an unfiltered family refuses the symmetry;
  recorded checked advice replays a symmetrized draw. Every step that adds a
  filtered projected-L2 draw checks that it is symmetrized and that every
  other draw keeps its bytes.

### Performance

Proof bytes of schedules that `projected_l2_study` (References) plans by a
planner search over whole schedules at the catalog's security and completeness
targets, at `2^26` dense and `2^30` one-hot, with `<family>` one of
`fp128-dense-26`, `fp128-onehot-30` and `fp64-dense-26`:

```text
cargo run --release -p akita-planner --features catalog-security \
    --example projected_l2_study -- study <family>
```

Columns are cumulative: each adds one optional feature to the one before. Every
column after Current catalog prices the response mean at exactly `κ₂²·E_s`
(Completeness: mean identity), which holds for every family these schedules
draw, filtered draws being symmetrized, and uses the selective rule of
Parameters: filter choice: the rank test for unpacked same-shell filters and
the byte comparison at evaluation-trace 64. The symmetry adds no proof bytes.

| Column | Adds |
|---|---|
| Base | This spec without optional features: worst-case envelope caps (Completeness) with the `ẑ` shift, packed A priced at `Γ = κ₁` whatever family is drawn, every cell and accumulator proved to fit the digit-range levels' widths (packed cells of at most 8 bits, `i32` accumulators) at deterministic bounds, the `i16` terminal fit proved |
| Storage | Storage decoupled from completeness (Prover storage) |
| Terminal width | Terminal width chosen by the schedule (Protocol: terminal response encoding) |
| Shifts | Top-carry shifts of `ê` and `t̂` at levels ≥ 1 and the compression flip bit (Protocol: shifts and flip bits). `projected_l2_study` does not model the carry-plane shift, whose price is its carry plane (`n` more cells per segment), and it sizes an `ê` or `t̂` shift at the top-carry window's `(δ' − 1)·log₂ b + 1` bits, not as the canonical `F_q` element sent, a few bytes per level |
| Filters | Packed A priced at the drawn family's `Γ`, with the rank test deciding packed filters, and the evaluation-trace filters at 256 and 512 offered; packed draws at `s = 64` stay unfiltered (Alternatives Considered) |
| Ring-32 B and D | B and D at ring dimension 32 (Parameters: B and D at ring dimension 32) |
| Rice width | Searched terminal Rice width (the terminal Rice-width check); this column has every optional feature `projected_l2_study` prices (carry-plane shifts are not priced) and is the recommended configuration |

The Base to Shifts values below are provisional: they rest on a cell bound that
is a tail over the challenge signs, which this spec does not admit (`X_j` is
deterministic; Prover storage), and the Storage to Shifts schedules' packing
folds read witnesses outside the packed range, which needs the `I16`
coefficient-packing path (Prover storage). Figures quoted from these columns
elsewhere in this spec are provisional too (Known Limitations).

| Configuration | Current catalog | Base | Storage | Terminal width | Shifts | Ring-32 B and D | Rice width |
|---|---|---|---|---|---|---|---|
| 128-bit dense, 2^26 | 77,707 | 74,871 | 67,292 | 62,723 | 61,656 | pending | pending |
| 128-bit one-hot, 2^30 | 76,321 | 74,739 | 67,597 | 62,551 | 60,880 | pending | pending |
| 64-bit dense, 2^26 | 75,062 | 72,303 | 66,705 | 63,691 | 60,182 | pending | pending |

Next-witness cells summed over levels (prover memory proxy):

| Configuration | Current catalog | Base | Storage | Terminal width | Shifts |
|---|---|---|---|---|---|
| 128-bit dense | 36,258,240 | 17,044,352 | 16,888,576 | 16,373,824 | 16,393,408 |
| 128-bit one-hot | 25,937,664 | 12,945,984 | 9,335,936 | 9,569,984 | 9,260,800 |
| 64-bit dense | 25,700,608 | 15,759,040 | 13,346,304 | 11,867,136 | 13,613,824 |

- Through Shifts, provisionally, against the current catalog: −20.7% (128-bit
  dense), −20.2% (one-hot), −19.8% (64-bit dense); next-witness cells fall by
  2.2×, 2.8× and 1.9×.
- The Shifts schedules price packed A at `Γ = κ₁` and pass the pool-exhaustion
  limit with their packed draws at 128 and 256 filtered, as the packing path
  draws them. The tightest draw is the one-hot root's 256 D256 challenges, with
  exhaustion bound `2^-8.41`, inside the margin by 0.01 to 0.08 bits (`2^-8.33`
  at `n_L = 7` to `2^-8.40` at 13).
- The Filters to Rice width columns are pending, with the pool-exhaustion limit
  enforced (Known Limitations). Planned with deterministic cell bounds, the
  Shifts schedules already offer packed filters at 128, 256 and 512 under the
  rank test (it selects one at the one-hot schedule's packed level 0 and the
  fp64 dense schedule's packed level 3, both at `s = 128`, `Γ = 13`), and the
  Shifts and Filters schedules are byte-identical in all three configurations
  (61,601, 60,825 and 60,148 B). The Base and Filters definitions above follow
  the provisional schedules and are revised with the deterministic ones (Known
  Limitations). On fixed Filters and Ring-32 B and D schedules, the searched
  Rice width alone shortens the terminal by 284–532 B.
- A finer search grid plans the one-hot Base schedule at 74,719 B, 20 B below
  the Base column.

**Projected-L2 schedule set.** The checked-in set (Architecture: schedule
artifacts) holds the 128-bit rows, each replaying its shape through the
planner and its audit under its family's policy: the preset's objective, B
and D at ring dimension 32, opening radices `2^3` to `2^8`, an every-level
placement and the `I32CellsSearchedRiceV1` terminal. The replay plans without
a setup budget, so the rows' setup exceeds the shipped rows' (Known
Limitations: every-level search time). Planned on four cores, with the
modelled proof bytes and setup the snapshot records:

| Family | Plan time, peak RSS | Proof bytes (current catalog) | Setup field elements (first direct) | `catalog_security --check` |
|---|---|---|---|---|
| `fp128_dense_projected_l2`, `2^26` | 18 s, 13 MB | 61,619 (77,707) | 12,779,520 (16,777,216) | passes, 169.07 bits |
| `fp128_onehot_projected_l2`, `2^30` | 61 s, 14 MB | 59,574 (76,321) | 8,388,608 (8,388,608) | passes, 169.07 bits |
| `fp64_dense_projected_l2`, `2^26` | no row: no replay table | — (75,062) | — | — |

The shipped rows' setup is 2,097,152 field elements at both 128-bit sizes and
1,441,792 at the 64-bit one. The trusted-artifact guard accepts both rows.

Prove and verify times await measured runs of the end-to-end rows and the
planner search (Known Limitations). Each projected part costs the verifier one
transpose evaluation (measured 0.26–0.87 ms per evaluation for domains
2^12–2^22 on a 4-core x86 machine at the 128-bit field) and the proof one
packed image (403–909 bytes over the same domains). Larger domains measure
2.0, 2.6 and 4.6 ms at 2^26, 2^28 and 2^30: past `ν = 26` the 128-bit plan
balances its radices as the 64-bit plan does, where the fixed radices
`[2^(ν − 12), 64, 64]` would take 6.3 and 26 ms. A symmetrized draw of `W`
challenges squeezes `W·(log₂ d + 1)` more bits before the message is rounded
up to 64-bit words (`specs/sparse-challenge-stream.md`): 7 to 80 bytes of
trailer, 8 to 80 more squeezed bytes after rounding, for 8 to 64 challenges at
ring dimensions 64 to 512, under 0.9% of the message at 64 challenges (9,048 to
9,128 bytes at 512). The map is one pass over each challenge's support and runs
after the pool decode.

## Design

### Notation

- Fold level with field `F_q`, `q` prime, challenge field `E ⊇ F_q`.
- Next witness `W : {0,1}^ν → F_q`, `ν` the Stage-2 variable count. `W̄_i ∈
  (−q/2, q/2)` is the centered lift. For an index set `I`: `χ_I` its indicator,
  `χ̃_I` its multilinear extension, `‖W_I‖² := Σ_{i∈I} W̄_i²` over Z.
- Segments, from `WitnessLayout`: `I_Z` response digits `ẑ`, `I_E` opening
  digits `ê`, `I_T` inner-image digits `t̂`, `I_R` ring-switch quotient digits,
  `I_C` compression digits; the rest is alignment and padding.
- Response: `N` coefficients, `δ` fold digits of power-of-two radix `B`.
  Plane `k`, `I_{Z,k} ⊂ I_Z`, holds the cells with fold digit `k`; planes
  interleave per ring element (stride `a`, the response ring dimension;
  `z_coefficient_index`). `ẑ_k ∈ Z^N` is the centered plane,
  `z := Σ_k B^k ẑ_k − T·1 ∈ Z^N` the
  recomposed response (`T = 0` without a shift). `M := B^{δ−1}`, `H_low :=
  (B/2)(M−1)/(B−1)`.
- Parts: disjoint `P_1, …, P_{n_P}` with `∪ P_j = I_Z ∪ I_E ∪ I_T` (normally
  `n_P = 1`, at most 2^8); `w_j := χ_{P_j} ⊙ W̄ ∈ Z^{2^ν}`.
- Plan `j`: `ProjectionPlan::select_with_layout(ℓ, q, ν, H_j, X_j, a_j)`,
  with `ℓ` the level's projection layout, `H_j` the honest cap on `‖w_j‖²`,
  `X_j ≤ 2^31 − 1` the deterministic bound on an honest cell of `P_j` (the
  prover admission bounds it further for storage), `a_j` the honest abort
  bits. It fixes the topology, the output groups, `C_j` (`c_z_cap`),
  `m_j = ⌊√C_j⌋` (`m_cap`), `Q_j` (`q_z_upper`) and the `o_j = g·c_L` outputs
  (`num_outputs`: `g` groups of `c_L`, the last layer's width).
- Layout `ℓ`: `ProjectedL2Params::layout`, a `ProjectedLayout` appended to the
  level's stored form, omitted when `FourGroup` and read as `FourGroup` when
  absent, one for all of the level's parts:
  - `FourGroup` selects as `ProjectionPlan::select_for_modulus`: the primary
    topologies, `TOPOLOGY_3L_4X_43_43_40` from `ν = 14` and
    `TOPOLOGY_2L_4X_43_40` below, with 160 outputs, and the fallbacks below,
    with 224–512;
  - `FourLayer` selects `TOPOLOGY_4L_4X_43_43_43_40`, 160 outputs, over
    `q = 2^128 − 0x6A23801F` only, for `ν ≤ 34`;
  - `TwelveGroup` selects among the six twelve-group topologies
    `12×(15,14)`, `12×(15,16,14)`, `12×(15,18,18,14)`, `12×(15,22,22,14)`,
    `12×(15,18,18,18,14)` and `12×(15,22,22,22,22,14)`, 168 outputs, for
    `ν ≤ 30`: by `ν`, two layers from 10, three from 14, four from 18, five
    from 22 and six from 26, then the four-layer ones with more lift headroom,
    so that every band from 14 on admits what `12×(15,22,22,14)` admits, on
    the radices that minimize the selector bytes the verifier streams.

  For `FourGroup`, `select_for_modulus` certifies the primary for `ν` first and, over
  `q = 2^64 − 59` and `ν ≤ 26` only, then the fallbacks in their fixed order
  (4×(56,56,56) only from `ν = 14`, `THREE_LAYER_MIN_NU_Z`), and returns the
  first that certifies. Past `ν = 26` the two-layer fallbacks' radices, and at
  `ν = 30` those of 4×(56,56,56), would outgrow the transpose and forward-pass
  storage bounds (`crates/akita-projection`); one cap keeps the rule simple.
- Square sets `Σ`: index sets whose exact squared norm is proved, each inside
  one part `j(σ)`, with caps `cap_σ`; chosen by the route (below) and refined
  into sub-intervals by the planner when it splits a segment across parts.
- `Z_acc`: the response acceptance cap of the fold attempt (Completeness),
  stored once per level (derived-response-cap check). `cap_Z2`: the enforced
  cap on `‖z‖²`, derived from `Z_acc` (route table, derived-response-cap
  check), at which A is priced.
- Challenges: `κ₁`, `κ₂` are the ℓ1 and ℓ2 norms of a fold challenge; `Γ` is
  `FoldChallengeFamily::collision_operator_bound` (the certified operator-norm
  threshold, or `κ₁` without a certificate). At a packing fold all three are the
  challenge subring family's at its dimension `s`; the embedding
  `ι: Y ↦ X^{d_A/s}` preserves them (Security: A collision). A projected-L2
  level, and a terminal that reads a projected-L2 witness, draws filtered only
  where its stored choice selects a certified filter (Parameters: filter choice).
  Certified rows exist for evaluation-trace draws at 64 (the (31, 11) shell,
  `Γ = 18`), at 128 (`Γ = 13`) and at 256 and 512 (`Γ = 11`). The `s = 64`
  packing family (31, 10) has none (Alternatives Considered), so `Γ = κ₁ = 51`
  there. A filtered draw also exhausts its pool with a probability that grows
  with its size, which the pool-exhaustion limit (Architecture) bounds.
- Symmetry: every filtered draw of a projected-L2 level and of its schedule's
  terminal is symmetrized. Each decoded challenge `c` maps to
  `c' = ε·σ_J(c)`, with `σ_J: X ↦ X^J` for `J` uniform over the odd residues
  modulo `2d`, `ε` uniform in `{±1}`, and `d` the ring dimension of the draw
  (`s` at a packing fold); `(J, ε)` is fresh per challenge
  (`FoldChallengeSymmetry::SignedAutomorphism`). `c'` has the same `κ₁`, `κ₂`
  and operator norm as `c` (Security: symmetrized draws). Unfiltered draws, and
  the draws of levels that are not projected-L2, are not symmetrized.

### Protocol: messages and transcript order

A digit-range nonterminal level runs: fold response and challenges, next-witness
binding, `RingSwitchAlpha`, `Tau0Point`, `Tau1Point`, Stage 1 (digit range,
optionally fused with the physical-L2 engine), `CompressionBinary`,
`Stage2Batch`, Stage 2, `SetupBatch` (on the level `setup_batch_level` names),
Stage 3. A projected-L2 level runs:

| Step | Message | From | Encoding and site |
|---|---|---|---|
| 1 | Opening payload, fold challenges, fold response, next-witness binding | as on a digit-range level | Fold-response acceptance changes (Completeness: fold attempt); a filtered group's challenge message carries, after its candidate pool, one `log₂ d + 1`-bit symmetry trailer per challenge (Completeness: mean identity); on a level ≥ 1 with a shifted `ê`, `T_E` is absorbed with the opening payload |
| 2 | Shifts and flip bit, only those the shapes have: `T` of `ẑ`, `T_T` of the `t̂` that step 1's binding fixes (the successor level's `t̂` segment), `f` | P | as in Protocol: shifts and flip bits; absorbed |
| 3 | Seeds `s_1, …, s_{n_P}` | V | `n_P` 32-byte squeezes at one new site; no proof of work |
| 4 | Images `y_1, …, y_{n_P}`; square sums `S_σ`, `σ ∈ Σ`; linear sums (shift only) | P | one absorbed message; images in the plan's packed encoding without its sum field; `S_σ` unsigned and linear sums signed, fixed widths derived from their caps |
| 5 | `λ_j ∈ E^{o_j}`, `j = 1..n_P` | V | one new site, `Σ_j o_j` independent field challenges |
| 6 | Ring switch: `α`, `τ_C` (compressed levels only), `τ₁` | V | existing sites; `τ_C` takes the `Tau0Point` site (below); there is no Stage-1 point |
| 7 | Batching: `CompressionBinary` (compressed levels only), and `ρ_σ`, `ρ_{Π,j}`, `ρ_{L,k}` at `Stage2Batch` | V | existing sites; `Stage2Batch` draws one independent coefficient per norm-check term (Protocol: relation-sumcheck terms) |
| 8 | Stage 2, `ν` rounds of degree 3; `W̃(r)` | P | existing protocol id |
| 9 | `SetupBatch` coefficients, one per claim of the setup-claim statement, only on the level `setup_batch_level` names | V | existing site, as on a digit-range level (`specs/external-setup-accumulation.md`) |
| 10 | Stage 3 | | unchanged |

Stage 1 and its range-image claim are absent. Site names and identifiers are
reserved jointly with the zero-knowledge branch `whiteout/e2e`, which uses site
family 14, `SumcheckProtocol` 6, site identifier 117 and discriminator 19; the
new identifiers do not collide with those.

`τ_C` is drawn at its level's `Tau0Point` site, and only on a compressed level:
an uncompressed projected-L2 level draws no `Tau0Point` challenge, and its
grinding plan has no such site. The site already prices what `τ_C` needs. Its
point has `ν` coordinates, the length both sides draw on a digit-range level
(`relation_point_variable_count`). Its loss factor
`multilinear_point_loss_factor(ν) = ν` is the zero-check's error `ν/|E|`
(Security: compression digits): `Σ_{i ∈ I_C} eq(τ, i)·w_i(w_i + 1)` is
multilinear in `τ`, and nonzero when some cell leaves `{−1, 0}`. It sits where
`τ₀` sits, after `α` and before `τ₁`, so after the binding that fixes the
compression digits and after the flip bit. On a digit-range level `τ₀` feeds
only the Stage-1 equality point, which a projected-L2 level does not have. The
instance descriptor binds the effective schedule and with it each level's norm
check, so one site identifier carries `τ₀` on a digit-range level and `τ_C` on a
projected-L2 level without ambiguity, and `τ_C` needs no identifier of its own;
the same binding lets `Stage2Batch` carry `γ` on a digit-range level and the
norm-check coefficients on a projected-L2 level.

A level `h` therefore has `b_h = 1 + c_h + s_h` batching sites: the
`1 + c_h` relation batching sites of step 7 (`c_h = 1` on a compressed level,
which draws `CompressionBinary`, and 0 otherwise) and `SetupBatch` of step 9
(`s_h = 1` on the level `setup_batch_level` names, and 0 otherwise), in the
order `derive_transcript_grinding_plan_from_public_shape`
(`crates/akita-params/src/transcript_grinding/plan.rs`) pushes them.
`SetupBatch` is the batching site of external setup accumulation
(`specs/external-setup-accumulation.md`): its coefficients are drawn after
Stage 2 and before Stage 3, against a setup-claim statement bound before the
draw, and the grinding plan prices the site at
`independent_batch_loss_factor(MAX_SETUP_BATCH_CLAIMS)`, the claim count
`N_SB = MAX_SETUP_BATCH_CLAIMS = 2^16` (Security: Fiat–Shamir accounting).

### Protocol: relation-sumcheck terms

Stage 2 proves, in the accumulator form of `RelationSumcheckWeights` (public
weight `ω₀`, linear weight `ω₁`, quadratic weight `ω₂`),

```text
Σ_{x ∈ {0,1}^ν}  ω₀(x) + ω₁(x)·W̃(x) + ω₂(x)·W̃(x)·(W̃(x) + 1)  =  c_in .
```

`ω₀` is zero unless the level has a shift or a flip bit (Protocol: shifts and
flip bits).

The digit-range term `batching·eq(stage1_point, ·)` and its claim
(`NormCheckTerms::DigitRange`) are absent. The relation, packing, trace and
virtual-opening weights in `ω₁` are those of a digit-range level. The
compression terms' weights at a point are
`CompressionWeights { relation, binary }`, which the verifier's `weights_at`
returns apart from the other terms: `relation` is `ω_C`, the compression rows'
weight in `ω₁`, as on a digit-range level; `binary` restricts an equality point
to the compression support
(`NegativeBinarySupport::evaluate_restricted_equality_at_point`) and takes `τ_C`
where a digit-range level takes Stage 1's final point. With

```text
ẽq_{I_C}(τ_C, x) := Σ_{i ∈ I_C} eq(τ_C, i)·eq(i, x)      (one multilinear function of x),
```

the added terms (`NormCheckTerms::ProjectedL2 { square_sets, part_images }`) are:

| Term | `ω₁(x)` gains | `ω₂(x)` gains | `c_in` gains |
|---|---|---|---|
| square set `σ` | `−ρ_σ·χ̃_σ(x)` | `ρ_σ·χ̃_σ(x)` | `ρ_σ·S_σ` |
| part image `j` | `ρ_{Π,j}·χ̃_{P_j}(x)·ṽ_j(x)`, with `v_j := Π_jᵀλ_j` on `{0,1}^ν` | | `ρ_{Π,j}·⟨λ_j, y_j⟩` |
| linear sum `k` (shift) | `ρ_{L,k}·χ̃_{Z,k}(x)` | | `ρ_{L,k}·L_k` |
| compression | | `ρ_C·ẽq_{I_C}(τ_C, x)` | `0` |

Integers enter `c_in` through their canonical embedding in `F_q`. Each plan is
sampled over the full `ν`-variable domain and applied to the zero-extended
`w_j`, so `Σ_x χ_{P_j}(x)·v_j(x)·W(x) ≡ ⟨λ_j, Π_j w_j⟩ (mod q)`. Every `ω₂`
entry is multilinear, so `ω₂·W̃(W̃ + 1)` has degree 3; the part-image term is a
product of three multilinear functions, also degree 3. Merging `χ_{P_j}·v_j`
into one multilinear table would change the polynomial and is not allowed.

Final check, at the Stage-2 point `r` with claimed `w = W̃(r)`: the last round
claim equals `ω₀(r) + ω₁(r)·w + ω₂(r)·w·(w + 1)`, where `weights_at(r)`
evaluates

- intervals: `χ̃_{[a,b)}(r) = prefix(r, b) − prefix(r, a)` with
  `EqPolynomial::prefix_sum`; unions add;
- planes, and square sets that are pieces of planes: by the plane indicators
  below;
- `ṽ_j(r) = eval_transpose_at_point(plan_j, s_j, λ_j, r)`, which requires
  `r.len() = ν`;
- `ẽq_{I_C}(τ_C, r)` with `evaluate_restricted_equality_at_point`, which
  computes this single extension, not a product;
- `ω₀(r) = −Σ_g T_g·μ_g·ω_g^{rec}(r) − f·ω_C(r)`, from components of `ω₁(r)`.

**Plane indicators.** `I_{Z,k}` is the union, over the level's witness units
(one per group and chunk), of plane `k` of the unit's response segment. A
segment `[x, x + L)` with `L` a multiple of `δ·a` has plane
`P_k := {i ∈ [x, x + L) : ⌊(i − x)/a⌋ ≡ k (mod δ)}`, by `z_coefficient_index`. A
square set that is a piece of a plane is plane `k` of a sub-segment whose ends
lie at multiples of `δ·a` from the unit's start (plane-alignment check), and the
same formulas apply to it. Write `r_t` for the variable of index bit `t` (bit 0
least significant); the middle bits are `log₂ a ≤ t < log₂ a + log₂ δ`, and
`r_mid` are their variables.

- When `δ·a` divides `x`:
  `χ̃_{P_k}(r) = (prefix(r, x + L) − prefix(r, x))·eq(k, r_mid)`. Both ends
  of the interval are multiples of `δ·a`, so its indicator reads only the bits
  at or above `log₂(δ·a)`, and so does its extension; the middle bits of
  `i − x` are those of `i`, so the plane condition reads only the middle bits
  of `i`. The two factors have disjoint variables, so their product is the
  extension of the product.
- Otherwise, when `x > 0` and so `L < 2^ν`:
  `χ̃_{P_k}(r) = e_{(0,=)}ᵀ·Π_{t=0}^{ν−1} ((1 − r_t)·M_t^{(0)} +
  r_t·M_t^{(1)})·e_{(0,<)}`. `M_t^{(v)}` is the 0/1 transition matrix on input
  bit `v` of an automaton that reads `i` from bit 0 up, subtracts `x` and
  compares `j := i − x` with `L`. Its state `(u, c)` is the borrow and the
  comparison, `<`, `=` or `>`, of the bits of `j` read so far with those of
  `L`. On `v` at bit `t`: `j_t = v ⊕ x_t ⊕ u`, the borrow becomes
  `[v < x_t + u]`, and `c` becomes `<` or `>` when `j_t` differs from `L_t`
  and stays otherwise; at a middle bit, `j_t` different from bit
  `t − log₂ a` of `k` has no successor. The run accepts in `(0, <)`: no final
  borrow, so `i ≥ x`, and `j < L`. On a point of `{0,1}^ν` the product follows
  the one path of `i` and equals `χ_{P_k}(i)`; it is affine in each `r_t`, so
  it is the multilinear extension. It costs two multiplications in `E` per
  state and bit, `12ν` in all.

Under the precommit exclusion a level has one group, so its units are its
chunks, and the first unit starts at index 0: a one-chunk level always has the
first form. Every later chunk starts at a multiple of the successor block
length, which need not be a multiple of `δ·a`; the automaton covers it.

### Protocol: verifier checks

Integer arithmetic is exact. Schedule validation keeps every intermediate below
2^127 (in particular `N·cap_Z2` and `N·cap_σ`); the verifier still uses checked
arithmetic and turns overflow into rejection.

- **Decoding check.** Each new field has the width `FoldProofShape` gives it;
  noncanonical encodings (a field element at least `q`, a flip byte other than
  `0` or `1`) and trailing bytes reject.
- **Image check.** For each `j`: `y_j` has `o_j` coordinates, `|y_{j,i}| ≤ m_j`,
  and each output group has `Σ y² ≤ C_j` (the predicate of
  `ProjectionResponse::verify` without its whole-vector sum clause, which the
  lift theorem does not use).
- **Square-sum check.** `0 ≤ S_σ ≤ cap_σ`.
- **Linear-sum check.** `L_k² ≤ N·S_k`, with `S_k` the plane's square sum.
- **Shift check.** `|T| ≤ T_max` for the `ẑ` shift. `T_E` and `T_T` enter only
  mod `q` and need no range check (Security: shifts and flip bits).
- **Response-norm check**, against `cap_Z2`:
  - Route (a), `δ = 1`, no shift: `S_{Z,0} ≤ cap_Z2`, with `S_{Z,0}` the sum of
    the square sums of `I_Z`'s pieces (route-square-sets check); the
    square-sum check does not imply it once `I_Z` has several pieces, each
    capped at `Z_acc`.
  - Route (b), unshifted: `U := Σ_k B^k·⌈√S_k⌉`, with `S_k` the sum of the
    square sums of plane `k`'s pieces; require `U² ≤ cap_Z2`. It is the
    priced quantity, and the square-sum check does not imply it once the top
    plane has several pieces, each capped at the whole top-plane cap.
    Shifted: `U := Σ_k B^k·⌈√(N·S_k − L_k²)⌉`, `Δ := Σ_k B^k·L_k − T·N`;
    require `U² + Δ² ≤ N·cap_Z2`.
  - Multi-chunk, `C` chunks, no shift: each chunk `i` yields its route's
    bound `V_i` on `‖z^{(i)}‖²` (`S_{Z^{(i)}}`, the sum over the chunk's
    pieces of `I_Z`, or `U_i²`); require
    `(Σ_i ⌈√V_i⌉)² ≤ cap_Z2`, where `cap_Z2` is the honest cap
    `⌈(√(C·Z_acc) + C·ε)²⌉` (derived-response-cap check),
    with `ε` the per-chunk slack of the route: `1` under route (a)
    (upward rounding), `√N·B(M−1)/(B−1) + Σ_k B^k` under route (b), whose
    cap the derived-response-cap check rounds up by at most 2 more.

  The message decoder runs the response-norm check on every level.
- **Stage-2 check.** The final identity above; `w` then feeds Stage 3 as on a
  digit-range level.

### Protocol: response-norm routes

| Route | `δ` | Square sets on `I_Z` | Extra protocol | Enforced `cap_Z2` | Honest bound on the verified quantity |
|---|---|---|---|---|---|
| (a) direct | 1 | `I_Z`, or its pieces (route-square-sets check) | none | one chunk: `Z_acc`; `C ≥ 2` chunks: `⌈(√(C·Z_acc) + C)²⌉` | exact |
| (b) digit-norm triangle | ≥ 2 | `I_{Z,k}` for every `k`, or their pieces | none | one chunk, unshifted: `(Σ_k B^k·⌈√cap_k⌉)²` over the plane caps (derived-response-cap check); shifted (one chunk): the integer evaluation of `(√Z_acc + 2Λ + Σ_k B^k/√N)²` in "Protocol: shifts and flip bits", at least that real value, the last term covering the response-norm check's rounding; `C ≥ 2` chunks: `⌈(√(C·Z_acc) + C·ε)²⌉`, `ε = √N·B(M−1)/(B−1) + Σ_k B^k`, at most 2 above with each cross term rounded up (derived-response-cap check) | unshifted: `√Z_acc + √N·B(M−1)/(B−1)`, a norm factor `1 + 1/s_top` at `δ = 2` (`s_top` the top plane's RMS in digit units); shifted: `‖z‖ + 2Λ`, about `1 + 0.577/s_top` |

`Λ` is defined with the `ẑ` shift. Every cap in the table reads the level's one
stored `Z_acc` (derived-response-cap check). The fold-digit count fixes the
route, so no stored field selects it (route-square-sets check), and neither
route adds a sumcheck before Stage 2. The physical-L2 engine is not used on a
projected-L2 level: its `Direct` shape proves what route (a) proves with one
square term, and its limb-Gram shape is a rejected alternative (Alternatives
Considered).

### Protocol: shifts and flip bits (optional)

A shift is a public scalar per witness segment that moves the integers the
prover decomposes. The prover picks it once it knows those integers, sends it
in the message that fixes the segment's digits, and the transcript absorbs it
before any challenge that depends on it. For a segment `g` with plane weights
`w_{g,k}` (gadget `G_g`), the committed digits satisfy
`G_g·d_g = x̄_g + T_g·1` over Z, where `x̄_g` are the values' fixed centered
lifts. Consumers of the recomposed values read `x_g := G_g·d_g − T_g·1`;
digit consumers (B, D, the projection, square sums) read `d_g` unchanged.

| Segment | Levels | Form | Sent | Encoding |
|---|---|---|---|---|
| `ẑ` | route (b) | `T` (below) | step 2 of the level | signed, fixed width; shift check |
| `ê` | ≥ 1 | top-carry or carry-plane shift | with the level's opening payload, before the fold challenges | canonical `F_q` element |
| `t̂` | ≥ 1 | top-carry or carry-plane shift | step 2 of the previous level, after the binding that fixes `t̂` | canonical `F_q` element |
| compression digits | compressed | flip bit `f` | step 2 of the level | one byte, `0` or `1` |

Level 0's `ê` and the root's `t̂` are not shifted: the root `t̂` is fixed by
the root commitment (Alternatives Considered), so the root keeps worst-case
envelopes for its source and `t̂` digits.

**Response `ẑ`.** Before committing, the prover picks a public integer `T`,
decomposes `z + T·1` plane by plane (greedy from each plane's residue histogram,
`O(N + B)` per plane, carries allowed) and sends `T`. Shifts apply only to route
(b): with `δ = 1`, the response-norm check under route (a) would bound
`‖z + T·1‖²` rather than `‖z‖²`. For every `z` (proved):

- each lower plane: `‖ẑ_k‖² ≤ N·u_B`, `u_B = (B² + 2)/12` for even `B`;
- top plane: `‖ẑ_{δ−1}‖² ≤ ‖z‖²/M² + N/4` for the total-optimal
  `T ∈ [−H_low, M − 1 − H_low]`, or `≤ ((‖z‖ + Λ)/M)² + N/4` for greedy with
  recentering, `Λ := √(N·u_B)·(M − 1)/(B − 1)`;
- the greedy bounds hold simultaneously; one `T` simultaneously optimal for the
  route-(b) estimate and the plane envelopes is not proved.

Without a shift the lower-plane envelope is `N·(B/2)²`, a factor
`3B²/(B² + 2)` above uniform, which some witnesses reach on every attempt, so
grinding cannot avoid it.

`T_max` is the shape constant

```text
T_max = H_low + M·⌊(2·(s + 2·H_low) + M) / (2·M)⌋,   s = ⌈√⌈Z_acc/N⌉⌉,
```

with `H_low = (B/2)·(M − 1)/(B − 1)`: the greedy window
`[−H_low, M − 1 − H_low]`, plus the recentering multiple of `M`, which rounds
the top plane's mean, at most `(√(Z_acc/N) + 2·H_low)/M` in magnitude, to the
nearest integer. `response_shift_bound` (`akita-params`) is its one owner; the
shift check, the intermediate bound and the top plane's cell bound read it.

Every envelope of a shifted response and the shifted `cap_Z2` are evaluated
in integers, in the order below, with `L = (M − 1)/(B − 1)`, `V = B² + 2` and
`⌈√x⌉` the least integer whose square is at least `x`. Each is at least its
real-valued formula: a lower plane's `N·u_B`, the top plane's
`((√Z_acc + Λ)/M)² + N/4` and `cap_Z2`'s `(√Z_acc + 2Λ + Σ_k B^k/√N)²` (route
table). The stored caps must equal these integers exactly, so the planner's
priced caps equal the verifier's derived ones.

```text
lower plane   ⌈N·V / 12⌉
top plane     r = ⌈√⌈Z_acc·N·V / 3⌉⌉
              ⌈(12·Z_acc + N·V·L² + 12·L·r + 3·N·M²) / (12·M²)⌉
cap_Z2        s = ⌈√(N·Z_acc)⌉ + ⌈√⌈N²·L²·V / 3⌉⌉ + Σ_k B^k
              ⌈s² / N⌉
```

The top plane's numerator is `12·M²·(((√Z_acc + Λ)/M)² + N/4)` with
`12·Λ² = N·V·L²` and `L·r ≥ 2·√Z_acc·Λ` in place of `2·√Z_acc·Λ`; `s` bounds
`√N·(√Z_acc + 2Λ) + Σ_k B^k`, with `2·√N·Λ = √(N²·L²·V/3)`. For `B` a power
of two, `3` divides `V`, so the quotients by `3` are exact. The owners are
`shifted_lower_plane_cap`, `shifted_top_plane_cap` and
`shifted_response_norm_cap` (`akita-params`).

**Opening and inner-image digits `ê`, `t̂`.** A segment of `n` field scalars
with radix `b` and `δ'` digits shifts the integers `x̄ + T`, never reducing
mod `q` (a wrap would break the residue argument, because `b ∤ q`). Two forms,
both proved for every input as for `ẑ` (each plane's energy averages
`n·u_b` over a full residue window; greedy with carries attains it plane by
plane):

- **Top-carry shift.** `T ∈ [−H', M' − 1 − H']` with `M' = b^{δ'−1}` and
  `H' = (b/2)(M' − 1)/(b − 1)`; greedy with carries on the `δ' − 1` lower planes
  gives `‖d_k‖² ≤ n·u_b` for each. The shifted digits recompose `x + T` with
  balanced lower digits, so the top digit is `⌊(x + T + H')/M'⌋ ∈ [⌊x/M'⌋,
  ⌈x/M'⌉]`, and `‖d_{δ'−1}‖² ≤ n·top²` with `top = max(⌈x_−/M'⌉, ⌈x_+/M'⌉)`
  over the centered values `x ∈ [−x_−, x_+]` (Completeness). The CPU
  prover's D and B kernels read balanced digits in `[−b/2, b/2)`, so prover
  admission (`ProverCapacity::admit_fold`, through
  `field_segment_shift_stays_balanced`) takes a top-carry segment only where
  every shifted digit stays balanced for every input: `T` spans the lower
  planes' reach, so this holds exactly when every centered value `x` lies in
  the top digit's own reach, `−(b/2)·M' ≤ x ≤ (b/2 − 1)·M'`. Elsewhere the
  schedule is `UnsupportedSchedule`. At `q = 2^128 − 1,780,711,455` and
  `b = 2^4` this needs `δ' ≥ 33`: at `δ' = 32` the decomposition centers at
  `7·(2^128 − 1)/15 > 7·16^31`. The verifier does not read this rule.
- **Carry-plane shift**, only at `b ≥ 4` where `log₂ b` divides
  `k = ⌈log₂ q⌉` and `⌊q/2⌋ > (1/2 − 1/b)·2^k`. All `δ'` planes are
  shifted and one carry plane is added, with entries in `{−1, 0, 1}` and plane
  weight `b^{δ'} mod q`: `‖d_k‖² ≤ n·u_b` for every `k < δ'` and at most `n`
  for the carry plane, at the price of `n` more cells. The carry plane is
  stored as the segment's last digit plane, digit `δ'`, so a carry-plane segment has
  `δ' + 1` digits, one more than the canonical depth, and its level's next
  witness holds the `n` more cells. At `δ' + 1` digits the decomposition
  centers at `⌊q/2⌋`, so every centered value lies within the carry plane's
  weight `b^{δ'}`, and `x + T`, with `T` within the lower planes' reach,
  carries at most one into it. The prover runs the same greedy shift at the
  stored depth. `shifted_field_segment_digits` (`akita-params`) owns the
  depth: the canonical depth where a top-carry shift stays balanced, and one
  more where it does not and a carry plane does. At `b ≥ 4` that is exactly
  where `log₂ b` divides `k` and `⌊q/2⌋ > (1/2 − 1/b)·2^k`: the canonical
  depth then spans `k` bits, and the decomposition centers past the top
  digit's reach `(b/2 − 1)·2^k/b`. Both conditions hold at every such radix
  over the 128- and 64-bit fields. At `b = 2`, whose balanced digits are
  `{−1, 0}`, no shifted field segment has a stored depth, and the audit
  refuses one. `FieldSegmentShiftForm` owns the envelope and cell bound of a
  shifted segment by its stored depth: the carry plane's wherever every
  centered value lies within the top digit's weight, the top-carry ones
  otherwise.

The bounds hold per whole plane, not per sub-interval, so a shifted segment's
square sets are unions of whole planes (shift rules). Envelope over uniform per
scalar, top-carry / carry-plane: 1.087 / 1.0015 at `q ≈ 2^128`, `b = 2^4`; 1.173 / 1.0029 at
`q = 2^64 − 59`, `b = 2^4`; unshifted, about 3.

**Compression digits.** The committed cells `y' ∈ {−1, 0}` stand for
`y := (1 − 2f)·y' − f`. `I_C` is the support of the zero-check at `τ_C`: every
cell of every compression span, a map's padding through its final ring row
included. The prover sets `f = 1` exactly when more than `⌊|I_C|/2⌋` cells of
`y` are `−1`, and then commits `y' = −y − 1` on every cell of `I_C`, padding
included, so at most `⌊|I_C|/2⌋` cells of `y'` are `−1`. The zero-check at
`τ_C` stays on `y'`. The compression rows' quotient digits lie outside `I_C`
and keep their meaning. A flip bit requires a compressed payload
(`InvalidSetup` otherwise).

**Stage-2 correction.** For a shifted segment `g` let
`μ_g := (Σ_k w_{g,k})^{-1} mod q`, which the shift rules require to exist; for
`ẑ`, `μ_Z = (B − 1)/(B^δ − 1) mod q`. Let `ω_g^{rec}` be the part of `ω₁`
through which consumers read `g` in recomposed form: `ℓ_g(s)·w_{g,k}` on cell
`(s, k)` of `g`, with `ℓ_g(s)` the consumers' weight on scalar `s`. Because
`Σ_k w_{g,k}·T_g·μ_g = T_g`,
`Σ_{i ∈ I_g} ω_g^{rec}(i)·(W(i) − T_g·μ_g) = Σ_s ℓ_g(s)·x_g(s)`, so each shift
adds the public term `−T_g·μ_g·ω_g^{rec}` to `ω₀` (relation-sumcheck terms). The
flip bit replaces the compression-relation weight `ω_C` by `(1 − 2f)·ω_C` in
`ω₁` and adds `−f·ω_C` to `ω₀`. The verifier needs only `ω_g^{rec}(r)` and
`ω_C(r)`, which `weights_at` returns as separate components of `ω₁(r)`, and no
sum `⟨ℓ_g, 1⟩` over the hypercube. `ω_Z^{rec}` is the consistency rows' and
the `A` rows' weight on `ẑ`; `ω_E^{rec}` the consistency rows' and the
opening's weight on `ê`; `ω_T^{rec}` the inner rows' weight on `t̂`. Under
coefficient packing (`specs/subring-coefficient-packing.md`, Stage 2 uses a
sum of structured linear terms) the consistency rows are the packing
consistency term `L(G·ẑ)` on `ẑ` and the packed E events
`Σ_i c_i(Y)·e_i(Y)` on `ê`, and the opening is the scalar opening on `ê`'s
packed coordinates; the packing quotient `Q_pack` lies in `I_R` and stays out.
Under reduced evaluation the rows are the reduced rows, which read the same
segments as their quotient-lift forms. D's weight on `ê` and B's on `t̂` read
digits and stay out. Only `ω_Z^{rec}` reads the setup.
`ProjectedL2Terms::shift_scales` (`akita-types`) owns each `−T_g·μ_g`, which
the prover's Stage 2 tables and the verifier's `weights_at` both read. The
verifier's structured evaluators, cached under quotient lift and reduced
under reduced evaluation, return the three recomposed shares of the ring
relation apart (`StructuredSegmentWeights`), and its packing evaluator returns
its `ẑ` and `ê` shares apart from its quotient share
(`CoefficientPackingWeights`). The CPU prover scatters the same `ê` and `t̂`
consumers without setup into a separate table, of lanes under quotient lift
and of cells under reduced evaluation, and reads `ẑ`'s share from its
relation and opening tables. `ω_C` is the compression rows' weight on the
cells of `I_C` alone; their weight on their quotient digits stays in `ω₁`
unchanged. Under quotient lift `CompressionRelationWeights` holds the two
apart (its quotient events), and the prover's flipped sparse entries and the
verifier's `evaluate_quotients_at_point` read that one table. Under reduced
evaluation the compression rows have no quotient digits
(`ReducedCompressionRelationWeights` has no quotient events), so `ω_C` is
their whole weight.

### Protocol: terminal response encoding

The terminal fold keeps its protocol; only the encoding of its response `z`
changes. A projected-L2 family's config returns the terminal response policy
`TerminalResponsePolicyId::I32CellsSearchedRiceV1` from
`CommitmentConfig::terminal_response_policy`, and the policy digest absorbs
it. Under that policy an L2-route terminal takes two kinds of public
constants, each with one owner in
`crates/akita-params/src/terminal_response_policy.rs`: the Rice width and its
budget from `l2_route_rice_encoding`, which `TerminalResponseShape::derive`
stores, and the cell width from `l2_route_coeff_width`, which
`FoldSchedule::fix_terminal_coeff_width` stores once the schedule is
assembled, because it reads the fold before the terminal. `derive` leaves
`I16` cells, and each planner site that assembles a schedule fixes the width:
`materialize_candidate_schedule` (search and replay), `find_native_root_schedule`
and `find_direct_setup_native_root_frontier`, which records a width refusal as
that row's audit refusal.
`audit_terminal` recomputes all three constants (terminal route-and-width and
Rice-width checks). No proof carries a width tag. Every other schedule has
`I16CellsScaleRiceV1` and keeps the digit-range encoding (`i16`,
`wire_rice_low_bits` and its budget), and so does an L∞-route terminal under
either policy. The Rice width and its budget are the group's
`z_rice_low_bits` and `z_payload_bytes`. The width is appended to
`TailSegmentGroupLayout`'s self-describing stored form and omitted when `I16`;
the binary (postcard) form, which `ValidatedScheduleCatalog::to_verifier_view`
writes and `TrustedScheduleCatalog::from_verifier_view` reads, is positional,
so it carries an `I32` width in the `z_linf_cap` position instead, as a third
variant `I32Cells(x_term)` after the two that encode exactly as `None` and
`Some` of an `Option<u128>`. An `I32` group has no `z_linf_cap`, `I16` groups
keep their bytes in both forms, and a group with both an `I32` width and a
`z_linf_cap` does not encode. The terminal's filter choice
(`TailSegmentGroupLayout::challenge_filter`, Parameters: filter choice)
follows the width in the self-describing form, omitted when `Unfiltered`, and
takes the same binary slot: `CertifiedI16Cells` and `CertifiedI32Cells(x_term)`
are its fourth and fifth variants, and a certified group with a `z_linf_cap`
does not encode. The schedule descriptor appends the choice's byte after the
width block only when the layout's one group is `Certified`, so every
unfiltered terminal keeps its descriptor bytes.

A view is written at the oldest version that carries every one of its rows.
Version 3 (`AKSCVFY3`) carries the binary states a version-2 reader cannot
decode, each the third state of a slot whose first two encode as an `Option`: a
level that runs the projected L2 norm check, whose stored form takes the
`successor_block_len` slot and whose Euclidean B and D keys are bare Euclidean
table keys, told apart from coefficient-`L∞` keys by the table digest; and a
terminal group with `I32` cells or a certified filter, which take the
`z_linf_cap` slot; a certified terminal reads a projected-L2 witness, so its
schedule has such a level. Every other
view is version 2, and a version-2 reader rejects a version-3 view with the
version error. The binary key form's discriminator is the build's current
Euclidean table digest, so a new Euclidean table comes with a new view version.
The reader re-encodes a view and rejects it unless it is written at the oldest
version that carries its rows.

- **Coefficient width.** Let `X_term := min(⌊√cap_term⌋, β_∞)` be the proved
  bound on a terminal coefficient, with `cap_term` the terminal's response cap
  and `β_∞` the terminal fold's `FoldSchedule::terminal_response_beta_inf`:
  `sis::fold_witness_beta_inf` over the terminal's live blocks at the
  producer witness bound `witness_coeff_abs()` of the fold before the
  terminal, doubled under the tensor subfield projection, the same source
  bound `validate_fold_response_capacity` reads. A response within the L2 cap
  has every coefficient within `⌊√cap_term⌋`, and an honest response every
  coefficient within `β_∞`.
  `FoldSchedule::terminal_coeff_width(policy, claim_ext_degree)` computes the
  width: on an L2 route `l2_route_coeff_width(cap_term, β_∞)`, which reads
  `β_∞` only under `I32CellsSearchedRiceV1`, and `I16` on an L∞ route. The
  terminal group stores
  `coeff_width: TerminalCoeffWidth`, which
  `TerminalCoeffWidth::of_coefficient_bound(X_term)` sets to `I16` when
  `X_term ≤ 2^15 − 1` and otherwise to `I32 { x_term }` with `x_term = X_term`,
  which must be at most `TERMINAL_I32_CELL_LIMIT = 2^31 − 2^15 − 1`: the
  largest magnitude whose balanced radix-`2^16` split `z = lo + 2^16·hi` has
  both limbs in `i16`. The Golomb–Rice codec is width-agnostic: the zigzag
  width and the largest quotient follow from the coefficient bound
  (`2^15 − 1` or `X_term`), the canonical rules (no trailing bits, bounded
  quotient, byte budget) are unchanged, and every decoded value is checked
  against the bound. Only the decoder's cell type and the verifier's terminal
  mat-vec depend on the width. The decoder, `decode_terminal_z_golomb_payload`,
  is generic over the cell type (`i16` or `i32`) and rejects one that does not
  hold the scheduled width. The mat-vec (`akita-verifier/src/terminal/cells.rs`)
  is `mat_vec_i16` for `I16`, and for `I32` the exact product
  `A·lo + 2^16·(A·hi)`, two `mat_vec_i16` products of the same prepared matrix
  at the CRT capacity of an `I16` terminal. The verifier dispatches on the
  schedule group's width and rejects a proof whose response layout carries
  another (`InvalidProof`). The prover's terminal acceptance admits a response
  within the decoder's bound. On the provisional Shifts schedules
  (Performance) the terminal bound is 163,415 (128-bit dense), 40,053
  (one-hot) and 41,321 (64-bit dense); all need `I32`.
- **Rice width.** For `n` coefficients with `‖z‖² ≤ cap_term`, Cauchy–Schwarz
  gives `Σ|z_i| ≤ ⌊√(n·cap_term)⌋`, so at Rice width `k` the payload is at most
  `P(k) := ⌈(n·(k + 1) + ⌊2·⌊√(n·cap_term)⌋ / 2^k⌋) / 8⌉` bytes
  (`golomb_rice_l2_planner_payload_bytes`). The shape stores
  `z_rice_low_bits = k*`, the least `k < 64` minimizing `P(k)`, and
  `z_payload_bytes = P(k*)`, where other schedules use `k = ⌊log₂ cap⌋ − 2` with
  a modelled budget.
- **Cap.** `cap_term` is the fold attempt's `Z_acc` for the terminal fold,
  `TerminalFoldParams::projected_acceptance_cap`, at the `κ₂²` of the
  terminal's draw and with `E_s` from the last fold's enforced caps
  (Completeness: envelopes): `ProjectedWitnessEnergies::witness`
  sums that level's square-set caps and, for every live cell outside its
  projected segments, the square of `witness_coeff_abs()`, and the tensor
  subfield projection doubles the sum. One function,
  `projected_acceptance_cap`, computes `⌈t·κ₂²·E_s⌉` for the planner, schedule
  validation and the audit, in checked arithmetic.

Soundness is unchanged: the terminal's A route is L2 at `cap_term` (terminal
route-and-width check), the encoding constants are public and fix one canonical
encoding per schedule, and the verifier evaluates the same relation on the same
integers. Completeness: every accepted response has `|z_i| ≤ X_term` and, for
every `k`, a payload within `P(k)`, so neither the width nor the byte budget is
an event of its own. The terminal's acceptance is one norm event,
`‖z‖² ≤ cap_term`, plus the exhaustion bound `δ_pool` of its draw
(pool-exhaustion limit); a filtered terminal draw is symmetrized (Completeness:
mean identity), and the fold attempt bounds its per-attempt rate as on a
projected-L2 level.

### Security

**Lemma L (integer lift; proved here from Whiteout Thm 2.10(1)).** Fix part `j`,
with `w_j` determined before `s_j` (Invariant 5). If the image check accepts
`y_j` and `y_j ≡ Π_j w_j (mod q)`, then `‖w_j‖² < Q_j` except with probability
`ε_Π` over `s_j`. Then every claimed integer `X` with true value `X*` satisfies
`X = X*` once `X ≡ X* (mod q)`, because the square-sum and linear-sum checks
place `X` in an interval of length less than `q` that also contains `X*`:

- squares, `X* = ‖u‖²` for a sub-vector `u` of `w_j`: `[0, Q_j)` (the square-sum
  check, with `cap_σ ≤ H_j < Q_j`);
- linear sums, `X* = ⟨ẑ_k, 1⟩`: once `S_k` is exact, Cauchy–Schwarz and the
  linear-sum check place both in `[−√(N·S_k), √(N·S_k)]`, of length
  `2√(N·Q_j) < q` (implied by `N ≤ 2^ν ≤ 2^34`, `Q_j < q` and `q > 2^36`:
  `4·N·Q_j < 2^36·q < q²`).

The congruences come from Stage 2 and, for `y_j`, from the `λ_j` term (error
`1/|E|`).

| Claim | Status | Basis |
|---|---|---|
| Lemma L | proved at the pinned constants (`specs/projected-l2-norm-check-proofs.md`, §1) | Whiteout Thm 2.10, adapted from Aerie Thm 5.1 and Lemma A.6; its predicate is the per-group image check alone. Its Lemma B.1 reads the scalar only through the comparison law, so it holds at any certified scalar (§1.1, Lemma 2). Every pinned topology has `ε_Π ≤ 2^-136` (`CERTIFIED_SOUNDNESS_BITS`) at its pinned constants, collapse term included; `specs/projected-l2-norm-check-proofs.md` (§1.3, Theorem 4) gives each topology's exact bound. The primary shapes 4×(43,43,43,40), 4×(43,43,40) and 4×(43,40), and the six twelve-group shapes 12×(15,14), 12×(15,16,14), 12×(15,18,18,14), 12×(15,22,22,14), 12×(15,18,18,18,14) and 12×(15,22,22,22,22,14) (`2^-136.73` to `2^-138.57`), reach it under Aerie's published scalar (constants 21/40 and 3); the fallbacks 4×(64,64), 4×(56,56,56), 2×(128,128), 1×(384,384) and 1×(512,512) reach it, at `2^-136.14` or better, only under FastBool's scalar (681/1250 and 2.5123), whose admissibility the proofs doc certifies exactly (§1.2, Theorem 3). Schedule validation admits the fallbacks at `ν ≤ 26` (the lift-budget check), so their soundness rests on that certificate; FastBool's clipped-energy argument is not used (§1.4). The bounds rest on the exact checkers in `scripts/projection_certificates/`; no formal proof covers these shapes. The ChaCha12 expansion of the seed is outside every theorem. |
| Fiat–Shamir accounting | proved (`specs/projected-l2-norm-check-proofs.md`, §2) | The seed is its level's checkpoint stage: by Def. 10.16 the first challenge after the successor payload opens one, and the seed holds that place (§2.1). The seed stage costs `ε_seed = max_j ε_{Π,j} ≤ 2^-136` per queried seed input, whatever `n_P`, because each bad seed set accounts for the first false lift claim (§2.3, Lemma 5). `ε_int(sch)` is eq. 194 with each projected-L2 level's term keeping its fold-challenge error `ε_cw,h` and its Stage 3 term, and with the rest replaced by the checkpoint segment's errors (§2.4). Those errors charge `1/|E|` for each of the level's `1 + c_h` relation batching sites and `N_SB/|E|`, with `N_SB = MAX_SETUP_BATCH_CLAIMS`, for `SetupBatch` on the level `setup_batch_level` names (Protocol: messages and transcript order); a digit-range level that `setup_batch_level` names adds the same `N_SB/|E|` to its Akita term, which has no `SetupBatch` stage (§2.4). The schedule must satisfy eq. 195 (Akita's admissibility condition), `(Q_max + 1)·ε_int(sch) ≤ 2^-λ_FS`, with this `ε_int(sch)`. The seed carries no proof of work. Fold nonces count toward `Q_max` and cost no bits (Thm 10.9, Cor. 10.10). Retrying an image abort (Completeness: fold attempt) changes no verifier step: the verifier sees one nonce below 4096 and never an aborted attempt. A cheating prover can already redraw the seeds through `T`, the binding bytes or the nonce, at one counted query per draw, each against a `w_j` fixed before the draw, so each query costs `ε_seed` once; FastBool's "retries multiply ε_proj by R" is this query count, not an extra factor (§2.4). Only checkpoint-route extraction (Prop. 10.44, Thms 10.45–10.46) carries over: the projection step is not special-sound, so complete-tree extraction (Thm 10.40) does not (Known Limitations). |
| A collision | cited; packing and multi-chunk folds proved (`specs/projected-l2-norm-check-proofs.md`, §4) | For one occurrence, `‖z_A‖² ≤ 64·min{κ₁², Γ²}·cap_Z2` (Cor. 10.26, eq. 179; Cor. 10.35(ii)). Across a source-comparison class, the class maximum of the mixed occurrence-pair envelope (eqs. 165–166), whose diagonal is that formula; the Euclidean choice is admissible only if every occurrence pair of the class has an L2 route. No no-wrap premise; centered reduction does not increase the norm, so any integer bound on `‖z‖` serves. Route (a): `S_{Z,0} = ‖z‖²` by Lemma L. Route (b): `U ≥ Σ_k B^k‖ẑ_k‖ ≥ ‖z‖` (upward rounding, triangle inequality); shifted, `z = Σ_k B^k ẑ_k^⊥ + (Δ/N)·1` with `ẑ_k^⊥ ⊥ 1` and `‖ẑ_k^⊥‖² = S_k − L_k²/N`. `cap_Z2` is enforced, so completeness margin costs security one for one. Packing folds: `R = Z[X]/(X^{d_A} + 1)` is free over `ι(S)`, `S = Z[Y]/(Y^s + 1)`, with basis `X^r`, `r < d_A/s`, and the coefficient permutation `r + (d_A/s)·j` is an isometry, so `M_{ι(c)}` is `d_A/s` copies of `M_c`: `‖ι(c)·v‖ ≤ ‖c‖_{mul,2,S}·‖v‖` and `‖ι(c)‖_p = ‖c‖_p` for `p ∈ {1, 2, ∞}` (Lemma 4.2; Cor. 10.35, "no lane or extension-degree factor is added"; tested by the packing spec's block-reduction criterion). The formula above therefore holds with the subring family's `κ₁` and `Γ`. The paper keeps folds 0 and 1 on L∞ as a stated simplification (§5.1 and the scope restriction on p. 64), not a requirement; the proofs doc checks the premises at packing folds, `Γ` from the stored filter choice included (§4, Lemma 7). Multi-chunk folds: `z = Σ_i z^{(i)}` over `C` chunks, so `‖z‖ ≤ Σ_i ‖z^{(i)}‖` and the response-norm check bounds the sum (≤ `C·Σ_i ‖z^{(i)}‖²` by Cauchy–Schwarz); the paper's L2 route covers no chunked response, and the proofs doc proves this case from Thm 11.2's chunked subtraction, with no chunk-count factor beyond the one in `cap_Z2` (§4, Lemma 8). |
| B, D collision | proved (`specs/projected-l2-norm-check-proofs.md`, §3) | Two inputs with squared norms at most `C` and `C'` differ by at most `√C + √C'` (the form of Greyhound Lemma 2.11; Akita's Lemma 4.3 with this premise is the proofs doc's Lemma 6), so a class's shared B key is `max_{ν,ν'} (√C_ν + √C_ν')² = 4·max_ν C_ν` over its occurrences, attained by the diagonal pair, the canonical reference occurrence included (the L2 analogue of eq. 167); `C_ν` is the certified squared radius at occurrence `ν` (`n_T·(b⋆/2)²` for `n_T` cells at a digit-range occurrence, `b⋆` the scanning level's base, whose balanced alphabet its range check certifies; Remark 10.24). D is occurrence-local: `4·cap_E`. The Akita paper's inventory has only L∞ B and D keys, so these extend it (§3). Euclidean pricing never lowers a B or D rank on its own (at digit-range occurrences the key `n_T·b⋆²` exceeds `n_T·(b⋆ − 1)²`, the squared L2 norm of a vector at the L∞ diameter); it frees the radix. |
| Compression digits in `{−1, 0}` | cited | Lemma 4.3 needs exactly this. `w(w + 1) = 0` holds in `F_q`, so the zero-check at `τ_C` needs no lift (error `ν/|E|`, plus `1/|E|` for `ρ_C`). Collision norm 1, unchanged. |
| Ring-switch quotient digits unbounded | cited | Lemma 7.1(2): sound for any choice of ring-switch quotients. This does not extend to the integer quotients `k_j` of small-modulus groups: the row `Σ c t − A'z − q'k = (X^d + 1)r` implies `A'z ≡ Σ c t (mod q')` only without wraparound, which the digit range check provides. With `k_j` unbounded, `k_j := (Σ c t − A'z)·q'^{-1} mod p` satisfies the row for every `z`. Hence the small-modulus exclusion. The packing consistency quotient `Q_pack` needs no bound either: its identity holds over `E[Y]` and is checked at `α` with error `(2s − 1)/|E|` (`specs/subring-coefficient-packing.md`, Ring-switch polynomial check). |
| `ẑ` unbounded beyond its route | cited | Def. 10.22 lists no bound on `ẑ`; Remark 10.41. |
| Shifts and flip bits harmless | proved | Each is public, absorbed before every challenge that depends on it, and enters the relations through an affine public map of committed cells (`x_g = G_g·d_g − T_g·1`, `y = (1 − 2f)·y' − f`), so extraction yields the cells and hence the values the relations read. For `ẑ`, every bound uses proved sums and `T`; no alphabet is enforced, so a chosen `T` gains nothing. `T_E` and `T_T` enter no integer identity: they shift evaluations and inner images, which need no norm, and B and D are priced on the committed digits' enforced caps; so they are used only mod `q`, without a range check. The flip leaves the zero-check on `y'` and the collision norm 1 (compression digits, above). Grinding over any of them is ordinary oracle queries, counted in `Q_max`. |
| Algebraic errors | standard | Stage 2 `3ν/|E|`; batching, `1/|E|` per relation batching site and `N_SB/|E|` at `SetupBatch`; `λ_j`; `τ_C`; priced by the grinding plan's loss factors. |
| `Γ` at ring dimensions 256 and 512 | certified | Shipped: 64 (`Γ = 18`), 128 (`Γ = 13`). Behind `projected-l2`: 256, weight-23 ±1 shell, `Γ = 11`, accepted set ≥ 2^129.08; 512, weight 19, `Γ = 11`, ≥ 2^132.01. The exact-rational duals are checked with Sturm sequences (`scripts/operator_norm/check_cert.py`) and re-derived independently (`derive_dual.py`); the moments are the generator's, checked by CRT against exhaustive enumeration on small shells. Fold proof of work is priced at the certified exponent: grinding bits `max(0, ⌈log₂ ℓ⌉ + 128 − set_bits)` for the site's loss factor `ℓ`. |
| Symmetrized draws | proved | The verifier decodes `c` from the pool as for the unsymmetrized family and applies `c' = ε·σ_J(c)` with `(J, ε)` read from the challenge's trailer (Completeness: mean identity; `specs/sparse-challenge-stream.md`, Symmetrized operator-norm families). Soundness uses four properties of the challenge law, and the map keeps each. (1) Support in the shell `S`: `σ_J` permutes coefficient positions up to sign and `ε` negates, so `c' ∈ S`, although it can lie outside the accepted set; every nonzero difference of shell elements is invertible (§3.2, from Lyubashevsky–Seiler Cor. 1.2), and `ι` maps units of the subring to units (Lemma 4.2). (2) Operator norm at most `Γ`: the predicate accepts only when an upper enclosure of every `|c(ζ)|²` is at most `Γ²` (Thm H.1; `sampler/op_norm.rs`), so it bounds the true norm, and `σ_J(c)(ζ) = c(ζ^J)` with `ζ ↦ ζ^J` a permutation of the roots, so `‖c'‖_{mul,2} = ‖c‖_{mul,2}`; `κ₁`, `κ₂` and `‖·‖_∞` are kept too, so the A collision holds as stated, and `collision_operator_bound` is the unsymmetrized family's. (3) Extraction: read the fold challenge as coordinates `(c_u)_u`, with `c_u` the pool's accepted values, uniform on the accepted family `A` given no pool exhaustion (Lemma 10.1), plus one coordinate holding every trailer, uniform and independent because no candidate reads its bits. The fold extractor (Thm 10.31) needs two distinct values of one `c_u` with every other coordinate fixed, the trailer included; for a fixed trailer the map is injective, so `c'_u ≠ c̃'_u`, both lie in `S`, so their difference is invertible, and the other challenges agree. The trailer coordinate needs arity 1, so Cor. 10.11 charges it nothing and each `c_u` still `1/|A|`; Lemma 10.2's conditional sampler extends by keeping or redrawing the trailer bits (Lemma 10.14(ii)). The fold message bound of `specs/transcript-grinding.md` reads the same: given every other pair and the pair's own trailer, at most one value of `c_u` fails the fork. (4) Proof of work: no challenge value has probability above `1/|A| ≤ 2^-set_bits` (for any `x`, `Pr[c' = x] = E_{J,ε} Pr[c = ε·σ_J^{-1}(x)] ≤ 1/|A|`), so `set_bits` and the `FoldChallengeWork` price are the unsymmetrized family's, although a symmetrized challenge need not be uniform on any set. The draw is fail-closed and constant-shape: the message length is fixed by the family and count, the trailers sit at fixed offsets after the pool and are read after acceptance, and only the pool can be exhausted, so acceptance, pool exhaustion and checked advice are the unsymmetrized family's. |

### Completeness

- **Mean identity (proved).** For sources `s_b` fixed before the draw,
  `E‖Σ_b c_b s_b‖² = κ₂²·Σ_b‖s_b‖²` for every family a projected-L2 level or
  a terminal that reads a projected-L2 witness draws. This is stronger than Lemma K.7
  (`min{Γ², κ₂²/α}`).
  - Unfiltered prefix families satisfy it by sign independence: their `w` sign
    bits are uniform and independent of the positions and of each other, so
    every off-diagonal entry of `M_cᵀM_c`, a sum of products of two distinct
    coefficients, has mean 0, and distinct challenges are independent with
    mean 0.
  - Filtered draws are symmetrized (Notation): challenge `i` of a group reads
    a trailer of `log₂ d + 1` bits at bit `B·K + i·(log₂ d + 1)` of the
    group's challenge message, after the `B` candidates of `K` bits; the low
    bit is `ε` (1 negates) and the rest is `k`, with `J = 2k + 1`
    (`specs/sparse-challenge-stream.md`, Symmetrized operator-norm families).
    For any law of the decoded challenges on a fixed-weight shell
    (`‖c‖² = κ₂²` for every `c`), whatever the predicate, the base set and the
    dependence between challenges, the symmetrized challenges satisfy the
    identity. Proof: multiplication by `a ∈ R = Z[X]/(X^d + 1)` is diagonal in
    the evaluations at the `d` primitive `2d`-th roots of unity `ζ`, so
    `‖a·s‖² = (1/d)·Σ_ζ |a(ζ)|²·|s(ζ)|²` and `‖s‖² = (1/d)·Σ_ζ |s(ζ)|²`
    (Parseval; entrywise for `s ∈ R^n`). `σ_J(c)(ζ) = c(ζ^J)`, and the odd
    residues act simply transitively on the roots, so for every `ζ` and every
    `c`, `E_J |σ_J(c)(ζ)|² = (1/d)·Σ_ζ' |c(ζ')|² = ‖c‖² = κ₂²`. As `J_b` is
    independent of `c_b`, `E‖c'_b s_b‖² = κ₂²·‖s_b‖²`. For `b ≠ b'`, `ε_b` has
    mean 0 and is independent of everything else in
    `⟨c'_b s_b, c'_{b'} s_{b'}⟩`, so the cross terms vanish. In matrix form,
    each challenge has `E[M_{c'}ᵀM_{c'}] = κ₂²·I` and `E[c'] = 0`. The trailer
    is independent of the pool, so the identity also holds conditioned on no
    pool exhaustion.
  - The identity does not need the accepted family to be closed under
    negation and the odd automorphisms (Alternatives Considered:
    unsymmetrized filtered draws).
  - Packing folds: the symmetry acts in the subring `S = Z[Y]/(Y^s + 1)`
    before the embedding, and `M_{ι(c)}ᵀM_{ι(c)} ≅ I_{d_A/s} ⊗ M_cᵀM_c`
    (Security: A collision), so the identity holds with the subring family's
    `κ₂²`, filtered or not. Tensor packing of extension coordinates changes
    only `E_s` (the envelopes count those coordinates twice), not the
    challenge factor.
- **Fold attempt.** The honest prover accepts attempt `n` iff (i)
  `‖z‖² ≤ Z_acc := ⌈t·κ₂²·E_s⌉` with Markov factor `t = 40/39`, (ii) every
  image passes the image check, and (iii) the challenge sampler's pool is not
  exhausted. `E_s` bounds `Σ_b‖s_b‖²` for every honest source, and one
  function computes it, `CommittedGroupParams::honest_source_energy`, from
  the source the level commits (`HonestSource`):
  - At fold 0, the committed source contract: a unit one-hot source's nonzero
    cells, one per source chunk (`CommittedSourceContract::source_norms`),
    and otherwise every cell at the balanced bound of the inner digits. The
    commit path refuses a source that is not one-hot under a one-hot contract
    (`ensure_sources_match_declared_class`), so the honest source is one-hot;
    a prover that commits anything else only loses completeness.
  - After a fold without the check, every cell at that fold's coefficient
    bound `CommittedGroupParams::witness_coeff_abs()`.
  - After a projected-L2 fold, that fold's honest witness energy `E_h`
    (`ProjectedWitnessEnergies::honest`), doubled under
    the tensor subfield projection: the caps its square sets store, which are
    the envelopes (below), and the honest bounds of its other cells. A
    shifted segment's square sets store its shifted envelopes, `N·u_B` per
    lower plane with `u_B = (B² + 2)/12` (Protocol: shifts and flip bits),
    which the prover's greedy shift meets for every input, so no expectation
    over the shift enters. Relation-quotient digits take no shift.

  Each bound holds for the honest prover whether or not the verifier enforces
  it, so `E_s` is deterministic and no response model enters. A multi-chunk fold
  applies (i) to `Σ_i ‖z^{(i)}‖²`, whose mean is the same `κ₂²·Σ_b‖s_b‖²`
  because the chunks partition the blocks. No enforced cap exists for
  ring-switch quotient digits or alignment cells.
  - Markov gives `Pr[(i) fails] ≤ 1/t = 39/40`, because the mean of `‖z‖²` is
    exactly `κ₂²·Σ_b‖s_b‖² ≤ κ₂²·E_s` (mean identity).
  - Given (i), `‖w_j‖² ≤ H_j` holds deterministically, so
    `Pr[(i) ∧ ¬(ii)] ≤ Σ_j 2^-a_j` by the plan's honest tiers (Whiteout
    Thm 2.10(3), tiers checked by its Lemma B.2). A failed image check ends
    the attempt, and the prover continues at the next nonce.
  - `δ_pool`, the pool-exhaustion probability (iii), is a fresh event at each
    nonce: the sum, over the filtered groups drawn at the level, of each draw's
    pool-exhaustion probability at the certified rate
    (`specs/sparse-challenge-stream.md`, with the code's pool lengths);
    unfiltered families are never exhausted. The certified rate is the exact
    rational `p0·N_raw/2^K` of the family's certificate. A draw of `W`
    challenges is far below the failure target's margin for small `W` (`2^-32`
    at 64 for 64 challenges, `2^-79` at 128 for 191). At every `n_L ≤ 13`, the
    most levels `akita-planner` places (`MAX_RECURSION_DEPTH = 12` plus the
    terminal), one draw stays within the margin up to 130, 677, 256 and 3603
    challenges at ring dimensions 64, 128, 256 and 512 (the exhaustion bound is
    not monotone in `W`, because pool lengths step). At `n_L ≥ 14`, which
    hand-made schedules can reach (`MAX_FOLD_LEVELS = 16`), D256's count drops
    to 255. Past about 200 at 64 there is no useful bound (Known Limitations).
    The pool-exhaustion limit bounds the sum at the schedule's own `n_L`.
  - Per-attempt success is `p_att ≥ (1 − 1/t) − Σ_j 2^-a_j − δ_pool − δ_other`,
    where `δ_other := 0` unless a named per-attempt event is added to the fold
    attempt; storage contributes none (Prover storage).
  - Each attempt's challenges and seeds are fresh random-oracle outputs (the
    seeds expanded by ChaCha12), so attempts are independent and a level
    fails with probability `(1 − p_att)^4096`. Expected attempts `≤ 1/p_att`,
    about 40.

  Every other cap is a deterministic consequence of (i) or of the format; the
  digit-range predicate on `z` is dropped (it has no provable joint acceptance).
  Multi-group levels use one event on
  `Σ_g ‖z_g‖² ≤ ⌈t·Σ_g κ_g²·E_{s,g}⌉`, and each group's cap follows
  from the total. The retry conditions the accepted transcript on a
  witness-dependent event. That is harmless in clear mode, the only mode here
  (unmasked-channel check). A masked (Whiteout) variant needs its own argument
  that the accepted transcript stays simulatable: either the abort probability
  is independent of the witness up to the zero-knowledge error, as for rejection
  sampling in Fiat–Shamir with aborts, or the abort event is hidden from the
  transcript. Whiteout and zero-knowledge work must not reuse this retry without
  that argument.
- **Failure target.** A schedule is built for a total honest-prover failure of
  at most 2^-128 per proof, union-bounded over its `n_L` levels with a capped
  fold acceptance (the terminal included), each with
  `FOLD_RESPONSE_ATTEMPTS = 4096` nonces. With an equal split, each level needs
  `(1 − p_att)^4096 ≤ 2^-128/n_L`, that is
  `p_att ≥ p_req(n_L) := 1 − 2^(−(128 + log₂ n_L)/4096)`; `p_req(7) = 0.02189`.
  Markov guarantees `1 − 1/t` (`1/40 = 0.025` at `t = 40/39`), so the other
  per-attempt events of a level share the margin
  `m(n_L) := (1 − 1/t) − p_req(n_L)` by union bound: `0.003107` at `n_L = 7`,
  `0.002999` at 11. With `a_j = 40` and draws of at most 64 challenges at 64 or
  191 at 128 they use under `5·10^-10`, and the pool-exhaustion limit holds
  larger draws to the margin. For comparison, Markov alone gives
  `(39/40)^4096 = 2^-149.6` per level. Nonces cost no soundness bits. The
  per-attempt rate is proved on projected-L2 levels and on a terminal that reads
  a projected-L2 witness (Protocol: terminal response encoding) for every family
  they draw: unfiltered families by sign independence, filtered ones because
  they are symmetrized (mean identity). The other levels of a schedule
  contribute their existing modelled rates: digit-range L∞ levels the Gaussian
  slab model, selective-L2 levels Markov conditional on the 3% source envelope
  (`specs/selective-l2-fold-security-sizing.md`); so does the terminal of a
  schedule without a projected-L2 level, whose L∞ wire cap and L2 cap have no
  provable joint acceptance. The pool exhaustion of those levels' filtered draws
  is part of their modelled term, at the same `n_L` split. The planner computes
  the total from the schedule's constants and reports which terms are proved.
- **Fold after a projected-L2 level (modelled, with a floor).** A digit-range
  fold reading a projected-L2 witness keeps the Gaussian slab model. The model
  reads the projected level's response planes with the top plane unreduced,
  because the norm check, not the radix, bounds it: a `Direct` level's one plane
  is the whole response (`DigitPlane::Quotient`,
  `akita-planner/src/response_model.rs`). The fold's fold digits must also reach
  the root-mean-square response coefficient of an honest witness, `R² ≥
  ⌈κ₂²·E_s/n⌉` with `R` the positive reach of the digits, `n` the response
  coefficients over every chunk and `E_s` the source energy from the level's
  honest witness energy `E_h`
  (`CommittedGroupParams::carries_projected_source_response`). `E_h`
  (`ProjectedWitnessEnergies::honest`) is the envelopes of
  the level's square sets plus the honest bounds of its other cells (Envelopes,
  below). The planner's suffix search drops a candidate below it and the audit
  refuses a schedule below it. It is a floor, not a completeness bound: above
  it, completeness rests on the model. A projected-L2 fold reading the witness
  has no digit range and no floor.
- **Envelopes (proved):**

  | Segment | `cap` |
  |---|---|
  | `ẑ`, `δ = 1` | `Z_acc` |
  | `ẑ_k`, `k < δ − 1` | `N·(B/2)²` |
  | `ẑ_{δ−1}` | `⌈((√Z_acc + √N·H_low)/M)²⌉` |
  | `ê`, `t̂` (`n` field scalars, radix `b`, `δ'` digits) | `n·((δ' − 1)(b/2)² + max(d_min², d_max²))`, `[d_min, d_max]` the top-digit range over centered representatives |
  | `ê`, `t̂`, top-carry shift | `n·((δ' − 1)·u_b + top²)`, `top = max(⌈x_−/M⌉, ⌈x_+/M⌉)` over the centered values `x ∈ [−x_−, x_+]`, `M = b^{δ'−1}`: the shifted digits recompose `x + T` with balanced lower digits and `T ∈ [−H, M − 1 − H]`, so the top digit `⌊(x + T + H)/M⌋` lies in `[⌊x/M⌋, ⌈x/M⌉]` |
  | `ê`, `t̂`, carry-plane shift | `n·(δ'·u_b + 1)`, carry plane included |
  | compression digits | number of cells; under a flip bit half of them, rounded down, which an honest prover's flip leaves at `−1` at most (Protocol: shifts and flip bits) |
  | ring-switch and packing-consistency quotient digits | not projected; per cell, the squared balanced digit bound of the witness basis, which holds the balanced digits of the opening radix the prover writes |
  | alignment | not projected; zero, which the canonical prover writes |
  | any other live cell | not projected; `witness_coeff_abs()²` per cell |

  `E_h` sums these rows; the terminal's acceptance cap reads `E_w`
  (`ProjectedWitnessEnergies::witness`), which bounds every
  cell outside the square sets by `witness_coeff_abs()` instead. The rows
  outside the square sets hold only for the honest prover: the verifier
  enforces `{−1, 0}` on compression digits and no bound on the other cells.
  Tensor-packed coordinates count twice. With a `ẑ` shift, the bounds of the
  shift section replace the `ẑ` rows. Each `ê` and `t̂` envelope is also the cap
  the square-sum check enforces on that segment's square sets, so B and D are
  priced at it (B and D radii check); a compression envelope only enters `E_s`,
  because the verifier enforces `{−1, 0}` and nothing else on those cells
  (Security: compression digits).
- **Projection tier.** Because an abort is retried at the next nonce, `a_j` only
  has to fit the failure target's per-attempt margin. The pinned tiers are {40,
  64, 80, 128, 129}, and `honest_tier` rounds a request up, so any request at or
  below 40 bits gets tier 40, which costs `2^-40` per part. An abort redoes the
  attempt's response, decomposition, fold proof of work and commitment, with
  probability `2^-a_j`. Prover determinism is kept: the nonce is the first one
  whose attempt passes all of the fold attempt's events. The lift slack
  `Q_j/H_j` is more than `2^12.64` at tier 40 and `2^14.81` at tier 129 for the
  three-layer topology, and more than `2^10.43` and `2^12.08` for the two-layer
  one; at tier 40 the four-layer topology has more than `2^14.79`, the
  twelve-group topologies `2^12.06` (12×(15,14)) to `2^20.43`
  (12×(15,18,18,18,14)), and the fallbacks more than `2^3.59` (1×(512,512)) to
  `2^8.29` (4×(56,56,56)) (each exponent rounded down;
  `specs/projected-l2-norm-check-proofs.md`, §1.3).

Heuristic or modelled: `δ_pool` past the certified range (Known Limitations);
the typical attempt count (about 1.6); the random-oracle premise for the seeds'
ChaCha12 expansion; and every non-projected level's per-attempt rate (failure
target). Everything else on projected-L2 levels and on a terminal that reads a
projected-L2 witness is proved.

### Prover storage

The prover stores every witness cell and fold accumulator in the narrowest width
that holds the values it actually has. An exact check, once per witness or per
kernel call and never per coefficient inside a hot loop, selects narrow storage
when the values fit and a wide path otherwise; both compute the same integers.
Storage is invisible to the verifier, so soundness does not change. The wide
path holds every value the deterministic bounds allow, so no completeness term
comes from storage, and the planner never chooses planes, radices or block
counts to fit a narrow width; it only respects the widest store, through the
prover admission.

- **Fold accumulators.** `FoldAccumulatorRanges::certify` evaluates
  `sis::fold_witness_beta_inf` per block range at the call's actual challenge
  norms and source bound. A range within `i32::MAX` runs whole; any other is cut
  into the fewest parts that each fit, and `FoldResponse::sum` adds in `i32` and
  continues in `i64` from the first overflow. A single block is never cut; with
  `I16` cells its worst case `X·κ₁` is far inside `i32`.
- **Witness cells.** The recursive witness is held as `WitnessCoeffs`, read
  through `RecursiveWitnessFlat::coeffs()`: `Packed` (signed digits up to 8
  bits) or `I16`. One writer, `CpuRecursiveWitnessBuilder`, owns the choice. A
  witness whose deterministic bound `witness_coeff_abs()` lies in the packed
  range uses the digit-range levels' packed writer, byte for byte. A wider
  bound, admitted only on projected-L2 levels, uses a promoting writer: it
  writes packed digits until the first value outside the packed range, then
  widens the prefix to `i16` and continues; it returns `Packed` if it never
  widened. Every consumer dispatches once per kernel call over the store,
  through `WitnessCoeffs::dispatch`, which runs a `CoeffKernel` on the
  store's `CoeffView`; an engine with only a packed path reads
  `WitnessCoeffs::packed()`, a typed error on any other store. Commit, fold,
  opening and evaluation, `build_w_evals_compact`, the Stage-2 first bind, and
  `project_parts` with its square sums have `I16` kernels,
  generic over `CoeffView`. A recursive commitment takes one inner digit per
  cell, so a cell past both the committing fold's inner basis and a signed
  byte commits as it is, through the exact 16-bit product at basis 16: no
  inner basis limits a wide witness. The prover admission checks this
  product, and every other exact 16-bit product a proof's commitments run,
  against the plans every CPU builds (`ProverCapacity::exact_product_fits`):
  the protocol CRT primes with the `i16` tail, or, over whole matrix rows, a
  limb split under the two Q32 primes. At bound `2^15` that admits a width
  `w` at ring dimension `D` up to about `w·D = 2^36` on Q64 and past
  `w·D = 2^50` on Q128, and a refusal comes before the proof, not at a
  domain build mid-proof. The decomposition of an accepted
  response into `ẑ` writes `i16` digits of any radix up to `2^16`. The first
  bind folds each pair directly with the
  compact-fold lookup table's own entry formula, and the fold's digit bound
  comes from the exact extrema and feeds `FoldAccumulatorRanges::certify`.
  Coefficient packing has an `I16` path:
  `suffix_witness_coefficient_packing_partials` dispatches once over the source
  store and feeds `seam_packing_partials`, which is generic over
  `RingValueSource`, from `CoeffView::rings`, so an `I16` view adds its own
  `rings`. Ring geometry comes from `RecursiveWitnessFlat::ring_geometry`,
  which reads only the store's length, with no dispatch over its cells.
  Wide values miss the `i8_coeffs()` fast path and convert per coefficient,
  which the `coefficient_packing` benchmark measures. Schedules whose packing
  fold reads a projected-L2 producer's witness need it (fold 1 after a
  projected-L2 fold 0, as in every provisional Storage to Shifts schedule of
  Performance). The Stage-1 digit-range prover and the binary root have no
  `I16` kernel; the compact quotient prefix is skipped for a non-packed store,
  and the ordinary coefficient round serves it; tensor packing has a kernel for
  Fp64 producers. A consumer without a kernel for a store returns a typed unsupported
  error, and the prover admission keeps an `I16` store away from it. Transfer
  appends `SuccessorEncoding::SignedI16` (little endian, two bytes per
  coefficient); decoding rejects a wrong length, a value `c` with `|c|` above
  the producer's bound `X` (below), and a packet whose values all fit the packed
  range (non-canonical).
- **Bounds.** One pure function in `akita-params` computes every deterministic
  bound of a projected-L2 level: `X_j` per part, each segment's cell bound, and
  `min(β_∞, ⌊√Z_acc⌋)` per fold (`β_∞` from `fold_witness_beta_inf`). The
  lift-budget and size-limit checks read its `X_j`, `FoldProofShape::derive`
  stores them, and the prover admission reads its bounds. On `C ≥ 2` chunks the
  fold also carries the sum of its chunk responses, whose coefficients are at
  most `⌊√(C·Z_acc)⌋` by Cauchy–Schwarz; the accepted-response bound the
  prover admission compares with the response carrier is
  `min(β_∞, ⌊√(C·Z_acc)⌋)` (`ProjectedL2Params::accepted_response_coeff_abs`). The
  `witness_coeff_abs()` reports a projected-L2 producer's bound `X`, the largest
  of its `X_j` and of its unprojected segments' bounds; the next level's `β_∞`,
  the import check and the promoting writer read it. The convention depends on
  the producer: a digit-range producer keeps the half-open digit check
  `−B ≤ c < B` (`SignedDigitBounds::fits_balanced_abs`), and every check against
  a projected-L2 producer's bound, the `I16` transfer decoder and the import of
  either store alike, is closed, `|c| ≤ X`.
- **Wider cells.** An `I32` store with `i64` fold accumulators admits
  deterministic cell bounds up to `2^31 − 1`. No Performance schedule needs it:
  the largest deterministic response-cell bound in the provisional schedules is
  29,366 (64-bit dense, Terminal width); it is needed only by a schedule whose
  deterministic cell bound exceeds `2^15 − 1`.
- **Prover admission** holds the only width rules left, and the verifier never
  checks them. It is one comparison function in `akita-params` between those
  bounds and a capacity declared there: the widest cell store (`i16`, which
  holds `−2^15 ≤ c < 2^15` and so a closed bound up to `2^15 − 1`, or
  `2^31 − 1` with the `I32` store and one block's worst case inside `i64`), the
  consumers without a kernel for each store, and the `i32` response carrier. A
  schedule is admitted only if every bound fits the widest store, a witness
  whose bound leaves the packed range reaches only consumers with a kernel for
  its store, and every accepted response bound fits the carrier. It also
  refuses what the CPU backend refuses mid-proof: a fold whose `t̂` radix
  passes `2^8`, past the `i8` digit planes `t̂` decomposes into
  (`is_i8_log_basis`, the backend's own check); a fold whose `ê` radix passes
  `2^16`, past the `i16` planes (`SignedDigitKernel::for_log_basis`); a fold
  whose `ê` radix passes `2^8` unless it is a projected-L2 level under a
  reduced-evaluation relation, with `ê` unshifted and D's exact 16-bit
  product at the radix's balanced digit bound `2^(b−1)` within
  `exact_product_fits` (`ProverCapacity::admit_fold`); and an inner
  commitment of more than one digit whose balanced digits miss a witness
  cell, which the backend refuses rather than wrap. Such a level's `ê`
  decomposes into `i16` planes, which D multiplies through the exact 16-bit
  product (`DigitRowsComputeBackend::digit_rows_i16`) and the promoting writer
  stores in `i16` cells; a projected-L2 producer's cell bound, closed at
  `2^(b−1)`, keeps its `ê` radix at most `2^15`. The quotient-lift relation,
  coefficient packing, a shifted `ê` and D's hiding randomness read `i8`
  planes only, and the backend refuses `i16` digits there with a typed error.
  A digit-range level keeps `ê` within `2^8`: its Stage-1 prover has no `i16`
  kernel, `ẑ` shares the radix, and its B and D are priced at digit-range
  radii. The radix of `ê` enters no security argument past those prices:
  D's Euclidean cap, the lift budget and the successor's cell bound each read
  it generically, and the verifier and audit admit any radix up to `2^16`.
  Two callers run
  it: `validate_fold_response_capacity`, which the prover backend calls at
  admission and the verifier does not ("one backend's capacity must not decide
  which schedules verify"), and the planner. The capacity lives in
  `akita-params` because `akita-planner` cannot depend on `akita-cpu-backend`
  (`scripts/check-crate-deps.sh`). The CPU backend reads the declared carrier in
  place of its own `FOLD_RESPONSE_ABS_CAPACITY`, and a test pins the declared
  consumer list to the backend: each listed consumer returns the typed
  unsupported error on an `I16` store.

The planner may prefer schedules whose honest cells (8σ of the level's own
cap) fit a narrower store; that is a cost term, never an admissibility check.

### Parameters and planner

- **Radices.** Each segment has its own power-of-two radix: `ẑ` (`B`, `δ`,
  including `δ = 1`), `ê`, `t̂`. They replace the shared "log basis". Each
  candidate satisfies: the lift budget; `10 ≤ ν ≤ 30` (`34` under the
  `FourLayer` layout); `B/2 ≤ 2^31 − 1` (the
  audit's fold-pair range); the prover admission;
  `q ∈ {2^64 − 59, 2^128 − 0x6A23801F}` with a topology that
  `select_for_modulus` returns (Notation); collision norms inside the Euclidean
  table (ring dimensions 32–512, collision² up to 2^84, power-of-two buckets
  via `ceil_supported_l2_collision_sq`); a terminal bound
  `X_term ≤ 2^31 − 2^15 − 1` (terminal route-and-width check). Storage
  constrains a radix only through the prover admission's cell bound,
  `2^15 − 1`, or `2^31 − 1` with the `I32` store.
- **Pricing.** `collision_bound(role, class bounds, family)` takes the bounds of
  every occurrence in the comparison class and returns
  `ScheduleSisBound::L2Squared` for A (Security: A collision) and B (Security:
  B, D collision), D: `4·cap_E`; compression matrices unchanged. Keys are
  `SisKey::L2(SisL2TableKey)` on `CommitMatrix<R>`.
- **Lift budget.** `H_j := Σ_{σ ⊆ P_j} cap_σ`. When `select_for_modulus` fails,
  the planner splits `P` into more parts (each adds one image, one transpose
  evaluation and `o_j` challenges) or lowers radices, and prices both. When it
  returns a fallback, whose image has 224–512 outputs instead of 160, the
  planner prices the fallback against those two options.
- **Placement.** A policy's `ProjectedL2Placement`
  (`crates/akita-params/src/layout/projected_l2/placement.rs`) names the
  levels the planner offers projected-L2 forms at and their response digits
  `ẑ` (Offered levels, below), the B and D rings its projected-L2 forms may
  take, and the opening radices a projected-L2 level may take in place of
  the policy's opening range, which the level's digit-range forms keep;
  `ProjectedL2Placement::validate` checks the digits, rings and radices. The
  planner offers projected-L2 forms beside the digit-range ones at each
  offered level, and the objective (setup, then work score, then proof bytes)
  picks between them. At fold `L ≥ 1` the level reads a digit-range fold's
  witness, whose balanced digits bound its cells (`FoldPredecessor::Level`),
  or, under `Every`, a projected-L2 fold's witness, whose honest energy `E_h`
  bounds it. At fold 0 the root reads the committed source
  (`FoldPredecessor::Root`): coefficient-packed field elements, whose `E_s`
  counts every cell at the balanced bound of its inner digits, or one-hot
  cells, whose `E_s` counts their nonzero cells (Completeness: fold attempt);
  the root's `t̂` is fixed by the public root commitment before any
  challenge, and its shifts are refused (Protocol: shifts and flip bits). Every check reads schedule
  constants, not that bound (`specs/projected-l2-norm-check-proofs.md`, §2.2),
  so the soundness argument is the same at every fold level.
  - One construction (`ProjectedLevel` in
    `crates/akita-planner/src/schedule_params/candidate/recursive/projected.rs`)
    builds the forms at both kinds of level: the placement's response digits;
    each draw `projected_draws` offers at the draw dimension, with A on the
    Euclidean key of `cap_Z2` at the drawn family's `Γ`; B and D re-keyed on
    their square-sum caps at their least secure ranks over the inputs A's rank
    gives them; then the level checks, the compression ladder, the prover
    admission (`prover_admits_fold_reading`, which reads the root's source at
    fold 0) and the pool-exhaustion limit.
  - Root forms (`projected_root_forms`) start from each of the root's
    digit-range candidates at the root batch, so they search the same A, B and
    D rings and ranks, B and D at 32 among them when the policy's B and D
    domains list it (Parameters: B and D at ring dimension 32), at each opening
    radix of the placement's range. It offers no projected-L2 form when it
    opens precommitted groups
    (Alternatives Considered) or follows a main-group constraint or an
    adaptation guide.
  - The guided suffix search bounds each candidate below by its proof at the
    smallest successor. A projected-L2 candidate the projection has no plan
    for there, such as a root whose witness exceeds `2^26` cells at that
    successor, takes a bound of no proof bytes, and each edge then drops a
    successor that gives it no plan.
- **Route choice per level.** The planner chooses `δ`, and with it the route:
  (a) when `δ = 1` keeps the lift budget and the prover admission; otherwise
  (b), with no extra rounds and an enforced cap larger by `(1 + 1/s_top)²` at
  `δ = 2`, `(1 + 0.577/s_top)²` with a shift. Objective: proof bytes, prover
  time and verifier time, the last including one transpose evaluation per part.
- **Offered levels.** `ProjectedL2Levels` names the levels the planner
  offers projected-L2 forms at. `At` offers one fold level in one response
  digits. `Every` offers every fold level, the root included, in the response
  digits of the planner's every-level table, and lets a projected-L2 level read
  a projected-L2 witness. It plans the schedule without a placement, then
  searches within that schedule's setup field elements; that space holds the
  schedule planned without a placement, so the every-level schedule is never
  worse under the policy's objective, and its proof bytes do not grow where
  setup and score tie.
  An offered level takes every split its search covers, over the geometry its
  L∞ forms share, so it has projected-L2 forms at an opening radix where no
  L∞ form survives. Each form is offered unshifted and with every shift and the
  flip bit the level checks and the prover admission accept (Protocol: shifts
  and flip bits): the `ẑ` shift on the digit-norm route, the root included,
  the shifts of `ê` and `t̂` after the root, `t̂` only after a projected-L2
  level, each segment at the depth `shifted_field_segment_digits` gives (with
  a carry plane, and D over it, where a top-carry shift leaves the balanced
  range), and the flip bit on a compressed level. The placement's rings widen
  B and D only for the projected-L2 forms of an offered level, which take them
  above the ring the level before took too, and after a projected-L2 level
  that took a ring outside the policy's domain, for the dimensions that keep
  it; every other level takes the policy's rings, so a projected plan differs
  from the opted-out one only at its projected-L2 levels and what they force.
- **Filter choice.** A filtered draw costs prover and verifier more: rejection
  sampling with an operator-norm check per candidate, the symmetry's trailer
  and map, and a pool-exhaustion term (pool-exhaustion limit). So a filter is a
  per-level choice, as in the selective-L2 rule, which filters an
  evaluation-trace draw only on the L2 route. Every projected-L2 level, packed
  or not, stores the choice, and so does a terminal that reads a projected-L2
  witness.
  The planner selects a filter only where it strictly lowers proof bytes and the
  pool-exhaustion limit passes; a tie draws unfiltered.
  - Same-shell filters, at 128, 256 and 512, packed or not: the filter keeps the
    family's shell, so `κ₁`, `κ₂²`, every cap and the next source stay the same,
    and its only gain is a smaller `Γ` in A's collision `64·Γ²·cap_Z2`. The
    level filters exactly when A's least secure rank at the filter's `Γ` is
    below its rank at `κ₁` and the pool-exhaustion limit holds.
  - Evaluation-trace draws at 64: the certified filter is the (31, 11) shell
    (`Γ = 18`) in place of the production (31, 10) (`κ₁` 51 → 53, `κ₂²` 71 →
    75), which moves caps downstream, so the planner compares the schedule's
    bytes. On the fp128 dense Filters schedule (Performance), unfiltering one of
    these draws with the rest of the schedule fixed costs 6,531 or 6,517 B at
    its level (two such levels) and 2,936 B at the terminal (provisional; Known
    Limitations).
  - Packed draws at 64 stay on the unfiltered (31, 10) family, which has no
    certificate (Alternatives Considered).

  `Γ` comes from the certificate row of the family a level draws, and is `κ₁`
  for an unfiltered draw. The choice is `ProjectedL2Params::challenge_filter`, a
  `ChallengeFilter::{Unfiltered, Certified}` appended to the level's stored form
  and omitted when `Unfiltered`; the terminal stores the same field with its
  encoding constants, as `TailSegmentGroupLayout::challenge_filter` on its one
  response group (Protocol: terminal response encoding), and absent means
  `Unfiltered` there too. `TerminalFoldParams::fold_challenge_rule`, which
  `FoldSchedule::terminal_fold_challenge_rule` calls with the schedule's
  `terminal_source`, is the one owner of the terminal's rule: it returns
  `FoldChallengeRule::ProjectedL2` of the stored choice when the fold before
  the terminal is projected-L2 and `FoldChallengeRule::SelectiveL2`
  otherwise, and the terminal's draw, prover, verifier, transcript-grinding
  plan, pool-exhaustion limit, hooks, audit and planner read that rule. A
  terminal that reads digits and stores `Certified` is a schedule rejection
  (`validate_structure`, `InvalidSetup`), as is a certified group beside
  another or with a Linf cap (`TailSegmentLayout::check_challenge_filter`). On these levels
  both branches of `GroupOpenPhaseParams::fold_challenge_family`,
  evaluation-trace and packed, and `TerminalFoldParams::fold_challenge_family`
  read it. `Certified` resolves through `projected_l2_operator_norm_rejection`
  at the draw's ring dimension (filter-certificate check), and the family is
  symmetrized (`FoldChallengeFamily::with_symmetry` with
  `FoldChallengeSymmetry::SignedAutomorphism`, Notation). Catalog admission
  reads it too, in `ValidatedScheduleCatalog::try_new` on every trusted load. On
  these levels and the terminal that reads their witness,
  `validate_schedule_challenge_hooks`
  (`crates/akita-schedules/src/artifact.rs`) expects the certificate row's
  config for `Certified` ((31, 11) at 64, the production config at 128, 256 and
  512) and the production config for `Unfiltered`. `audit_resolved_schedule`
  (`crates/akita-schedules/src/audit.rs`) rebuilds A's L2 route on these levels
  and that terminal at the `Γ` of the stored choice, requiring a certificate
  row only for `Certified` (Audit rule). A config that disagrees with the
  choice is a typed rejection (filter-certificate check). Levels that are not
  projected-L2 keep the selective-L2 rule, in these paths as in the draw: a
  draw filters only when A's route is L2 and the certificate table has a
  selective-L2 row for its family (evaluation trace, terminal and packed
  alike, so packed draws on those levels, whose A route is L∞, never filter),
  and no draw is symmetrized, so their challenge messages and challenges are
  those of the selective-L2 route; so does a terminal that reads their
  witness.
  The pool-exhaustion limit caps every filtered draw at 64 to 130 challenges,
  at any `n_L` the planner places; the evaluation-trace draws at 64 of the
  Performance schedules have at most 32.
- **Shape constants.** `t`, `a_j` and `T_max` are shape constants; `t` and
  `a_j` are chosen against the failure target. No challenge family carries a
  mean constant: the mean identity is exact for every family a projected-L2
  level or the terminal that reads its witness draws (Completeness: mean identity).
- **Grinding.** The sites only a projected-L2 level draws use the grinding
  plan's loss-factor rules: `ProjectionLambda` prices the independent `λ_j` as
  a random linear combination, and `ProjectionSeeds` has no proof of work. Two
  shared sites serve differently on a projected-L2 level: `Tau0Point` draws
  `τ_C`, a multilinear point at loss factor `ν`, and only on a compressed
  level; `Stage2Batch` draws one coefficient per norm-check term, priced at
  `independent_batch_loss_factor` of the term count (1 on a digit-range
  level). `SetupBatch` keeps its price on a projected-L2 level,
  `independent_batch_loss_factor(MAX_SETUP_BATCH_CLAIMS)`.
- **B and D at ring dimension 32.** On Fp128 and Fp64, B and D may use ring
  dimension 32, below A's (32 divides `d_A`). The dispatch arms are behind
  `projected-l2` (`is_narrow_outer_opening_dimension`, and coefficient-L∞ rows
  under `SisTableDigest::RING32_OUTER_OPENING`). On a projected-L2 level B and D
  are priced instead on the Euclidean table at their own dimension and rank, at
  the radii of Security: B, D collision, through the `L2Squared` arm of
  `rounded_up_collision_bound`; the table has rows at 32. That claim does not
  depend on the ring dimension. Fp64 cannot compress a 32-dimensional image
  (`compression_source_ring_dimension_supported`), so on Fp64 it uses 32 only on
  raw-payload levels. Euclidean B and D keys record `SisL2TableDigest::CURRENT`;
  `RING32_OUTER_OPENING`, which `SisTableDigest::for_outer_opening_dimensions`
  returns whenever a B or D domain lists 32, stays the record for L∞-priced keys
  only.

### Architecture

| Type | Crate | Role |
|---|---|---|
| `FoldProofShape` | `akita-params` | derived once per level by `FoldProofShape::derive` from the level's `CommittedGroupParams`, its `OpeningClaimsLayout`, its relation geometry, its predecessor and its successor's payload; read by proof-size accounting, the grinding plan (`append_nonterminal`), the prover and the verifier, which derive the payload grammar from it rather than cross-checking it at run time |
| `NormCheck::{DigitRange { alphabet, route }, ProjectedL2(ProjectedL2Shape)}` | `akita-params` | one variant per legal combination |
| `ProjectedL2Shape` | `akita-params` | parts (segments, `H_j`, `X_j`, `a_j`), the response planes (`ResponsePlanes`: `δ`, `ẑ`'s radix from `ProjectedL2Params::response_log_basis`, and the ring width), square sets with their caps (an `I_E` or `I_T` set's as stored, a response set's held to its envelope from the stored `Z_acc`, `ProjectedL2Params::response_acceptance_cap`), `cap_Z2` derived from `Z_acc`, the route that `δ` fixes, optional shifts (`ẑ` with `T_max`; a top-carry or carry-plane shift per field segment, a carry-plane segment with its carry plane as its last digit plane), optional flip bit, compression point |
| `ChallengeFilter::{Unfiltered, Certified}` | `akita-params` | the stored filter choice of a projected-L2 level (`ProjectedL2Params::challenge_filter`) and of a terminal that reads a projected-L2 witness, omitted when `Unfiltered`; read by both `fold_challenge_family` methods and by catalog admission (`validate_schedule_challenge_hooks`, `audit_resolved_schedule`) (Parameters: filter choice); checked by the filter-certificate check |
| `ProjectedLayout::{FourGroup, FourLayer, TwelveGroup}` | `akita-params` | the stored projection layout of a projected-L2 level (`ProjectedL2Params::layout`, Notation), omitted from text when `FourGroup`; in binary the form tail's fourth state carries the filter, the shift flags and the layout, and the level descriptor raises the filter byte by four and follows it with the shift flags and the layout's byte, so a `FourGroup` form keeps its bytes; read by `select_plan` and `check_topology`, through `ProjectedL2Shape::projection_plan` by the prover and the verifier, and by `check_domain` |
| `SegmentBound::{DigitRange(..), L2Squared { cap }, NegativeBinary, Unbounded}` | `akita-params` | total map over `ResponseDigits`, `OpeningDigits`, `InnerImageDigits`, `QuotientDigits`, `CompressionDigits` |
| `CommittedGroupParams::witness_coeff_abs`, the deterministic-bound function, the prover-admission comparison, `validate_fold_response_capacity` | `akita-params` | the deterministic coefficient bound of a producer's witness (sizes the import check), every deterministic cell and response bound of a level, and the prover admission against a declared capacity; no storage-width decision (Prover storage) |
| `SisKey::{Linf, L2(SisL2TableKey)}`, `CommitMatrix<R: MatrixRole>`, `collision_bound` | `akita-params` | one bound-to-price map over a comparison class, used by planner, estimator, audit and the SIS occurrence inventory (`schedule/sis_occurrences.rs`) |
| `OperatorNormCertificate`, `collision_operator_bound` | `akita-challenges` | certificate table |
| `FoldChallengeSymmetry::{Identity, SignedAutomorphism}`, `FoldChallengeFamily::with_symmetry`, `SparseChallenge::signed_automorphism` | `akita-challenges` (`fold_draw.rs`; trailer read and map in `sampler/stream/symmetry.rs`) | the map from each decoded challenge to the one a fold uses: the trailer read after the pool and the signed Galois image (Completeness: mean identity); only an operator-norm family with a power-of-two ring dimension takes `SignedAutomorphism`, every other family `Identity`, which reads no trailer |
| `TerminalCoeffWidth::{I16, I32 { x_term }}` on `TailSegmentGroupLayout`, `TerminalResponsePolicyId::{l2_route_rice_encoding, l2_route_coeff_width}`, `TerminalRiceEncoding`, `FoldSchedule::{terminal_response_beta_inf, terminal_coeff_width, fix_terminal_coeff_width}` | `akita-params` | terminal encoding constants, one owner each under `I32CellsSearchedRiceV1`: the searched Rice width with its budget, which `TerminalResponseShape::derive` stores, and the cell width with `X_term = min(⌊√cap_term⌋, β_∞)`, which `fix_terminal_coeff_width` stores in the assembled schedule; the terminal route-and-width and Rice-width checks |
| `NormCheckTerms::{DigitRange, ProjectedL2 { square_sets, part_images }}` with its `weights_at`, `ResponseNormTerm`, `RelationSumcheckWeights { public, linear, quadratic }` | `akita-types` | the Stage 2 terms both sides share and the accumulator form, with the public accumulator `ω₀`; `NormCheckTerms::weights_at` is the verifier's evaluator of the norm-check terms |
| `RelationSumcheckTerms` | `akita-prover` (`backend/plans/relation.rs`), `akita-verifier` (`stages/stage2.rs`) | the closed Stage 2 term set, one per side because the weight sources differ; the verifier's `weights_at` returns each term's weights apart, the compression weights as `CompressionWeights { relation, binary }`, and `ω_g^{rec}(r)` and `ω_C(r)` as components |
| plan, sampler, image codec, `eval_transpose_at_point`, `PreparedTranspose` | `akita-projection` | image acceptance and transpose |
| `project_recursive_witness` | `akita-prover` backend | images and exact square sums of the prepared witness; defaults to a typed unsupported error |
| `WitnessCoeffs::{Packed, I16}`, `CoeffView`, `CoeffKernel`, `RecursiveWitnessFlat::coeffs()` | `akita-cpu-backend` | one store per witness from exact values (one writer); one dispatch per kernel call; `I32`, with an `i64` fold path, for schedules whose cell bounds exceed `2^15 − 1` |
| `FoldAccumulatorRanges`, `FoldResponse::{Narrow, Wide}` | `akita-cpu-backend` | per-range certified `i32` accumulation, exact `i64` sums |

The admissibility checks of a schedule with a projected-L2 level are the level
checks of `FoldProofShape::derive`, the class checks, the terminal checks and
the pool-exhaustion limit below, and the prover admission (Prover storage). Each
rejects with a typed error in release builds.

**Level checks.** `FoldProofShape::derive` rejects a projected-L2 level unless:

- **Norm kinds:** every key's norm kind matches its segment's bound, A included;
- **Lift budget per part:** the lift budget holds for every part, with the
  topology `select_with_layout` returns for the level's layout (Notation): a
  primary of the layout, any twelve-group topology, or, under `FourGroup` over
  `q = 2^64 − 59` at `ν ≤ 26`, a fallback, each pinned in
  `crates/akita-projection/src/plan/topologies.rs` with `ε_Π ≤ 2^-136`
  (Security: Lemma L); a `FourGroup` level whose plan falls back is refused
  (`check_topology`);
- **One part per square set:** every square set lies in one part;
- **Size limits:** `10 ≤ ν ≤ 30`, or `10 ≤ ν ≤ 34` under `FourLayer`,
  `X_j ≤ 2^31 − 1`, `n_P ≤ 2^8`;
- **Plane alignment:** `δ` is a power of two, and every square set on a plane
  starts and ends at a multiple of `δ·a` from its unit's response start (Plane
  indicators);
- **No route-(a) shift:** there is no `ẑ` shift under route (a);
- **Route square sets:** the response's square sets are those of the route `δ`
  fixes: at `δ = 1` (route (a)), `I_Z` or pieces of it, one per chunk and per
  part; at `δ ≥ 2` (route (b)), pieces of the planes `I_{Z,k}`; the stored form
  names no response-norm engine;
- **Unmasked channel:** the channel is not masked;
- **Small-modulus exclusion:** `WitnessLayout::integer_quotient_rows()` is empty
  and no group uses `InnerCommitSecurityRoute::LinfSmallModulus`: their integer
  quotients rely on the digit range check (Security: ring-switch quotient
  digits), and no admitted small-modulus cell covers a projected-L2 collision
  (Alternatives Considered);
- **Precommit exclusion:** the level opens no precommitted or setup-prefix
  group: their A key is L∞ by construction ("precommitted A cannot use an L2
  security route"), and a projected-L2 occurrence certifies no useful L∞ radius
  for it (Alternatives Considered);
- **Derived response cap:** the projected-L2 stored form carries `Z_acc` once
  and no `cap_Z2`, and the check derives every response cap from `Z_acc`, with
  `N` the chunk's coefficient count:
  - Square-set caps on `I_Z`. Under route (a) every piece of `I_Z` caps at
    `Z_acc`. Under route (b) the plane caps are the envelopes from `Z_acc`
    (Completeness: envelopes): lower planes `N·(B/2)²`, the top plane
    `⌈((√Z_acc + √N·H_low)/M)²⌉`, and with a `ẑ` shift the bounds of the shift
    section. On a multi-chunk level each chunk's top plane is sized from the
    whole `Z_acc`. When a plane is split into pieces, the lower-plane envelope,
    which bounds each cell, splits by cell count: a piece of `n_σ` cells caps at
    `n_σ·(B/2)²`, so the piece caps sum to the plane cap. The top-plane
    envelope bounds only the whole plane, so every piece of the top plane caps
    at the whole top-plane cap. The check rejects a stored square-set cap on
    `I_Z` that differs from its derived value.
  - `cap_Z2`. Route (a) on one chunk: `Z_acc`. Route (b) on one chunk,
    unshifted: `(Σ_k B^k·⌈√cap_k⌉)²` over the plane caps. Route (b) with a
    `ẑ` shift (route (b) only, by the no-route-(a)-shift check; one chunk, by
    the multi-chunk-layout check): the integer evaluation of
    `(√Z_acc + 2Λ + Σ_k B^k/√N)²` in "Protocol: shifts and flip bits", from the
    same stored `Z_acc`. `C ≥ 2`
    chunks, either route: the response-norm check's honest cap
    `⌈(√(C·Z_acc) + C·ε)²⌉`, with `ε = 1` under route (a) and
    `ε = √N·B(M−1)/(B−1) + Σ_k B^k` under route (b). With
    `W := B(M−1)/(B−1)` and `P := Σ_k B^k`, route (b) expands the square into
    `C·Z_acc + C²W²N + C²P² + √(4C³W²·Z_acc·N) + √(4C³P²·Z_acc) +
    √(4C⁴W²P²N)` and rounds each of the three roots up, so its cap is at
    least the ceiling and at most 2 above it (`chunked_response_cap`).
    Route (a)'s expansion, `C·Z_acc + C² + √(4C³·Z_acc)`, has one root, so
    rounding it up gives the ceiling.
  - The check rejects the level unless A's stored `response_l2_sq_cap` equals
    the derived `cap_Z2`.

  The audit refuses a level whose `Z_acc` is below `⌈t·κ₂²·E_s⌉` at its honest
  source (`audit_projected_acceptance_cap`). At a recursive level it runs with
  the schedule audit. A row does not store the root's committed source contract,
  so the root's check runs when a catalog is bound to a config, at that config's
  contract (`ValidatedScheduleCatalog::validate_source_contract`, from
  `TrustedScheduleCatalog`'s constructors). The check is for completeness only:
  `Z_acc` bounds only completeness (Completeness: failure target), while
  soundness rests on the enforced caps, A's `cap_Z2` and the `ẑ` plane caps
  derived from it and the `ê` and `t̂` envelopes of the level's geometry, at
  which A, B and D are priced (Security: A collision; B, D collision). A's
  stored `norm_proof_shape` is `Direct { physical_response_len }` at the length
  `validate_l2_response_shape` already requires (A's input width times `d_A`),
  and nothing else; the planner stores the same value for the terminal's L2
  route (`suffix_dp/terminal.rs`). No consumer reads it on the level, since each
  reads the level's `FoldProofShape`, so it is pinned only to give the level one
  stored encoding;
- **Direct-route radix:** at `δ = 1` the stored `response_log_basis` is
  `log_basis_open`, the radix of a digit-range level's single fold digit:
  route (a) reads no response radix, so it is pinned only to give the level
  one stored encoding (`check_direct_route_radix`);
- **Segment partition:** the square sets of each `L2Squared` segment partition
  it;
- **Part partition:** the parts are disjoint and cover `I_Z ∪ I_E ∪ I_T`;
- **B and D radii:** the radii B and D are priced at equal `Σ_{σ ⊆ I_T} cap_σ`
  and `Σ_{σ ⊆ I_E} cap_σ`;
- **Intermediate bound:** every intermediate of the square-sum, linear-sum,
  shift and response-norm checks (`N·cap_σ`, `N·cap_Z2`, `U²`, `Δ²`, `T²·N`)
  stays below 2^127 at the shape's caps and `T_max`;
- **Multi-chunk layout:** on a multi-chunk level, a stored piece's offsets
  address its segment as the chunks' segments in chunk order and every piece
  lies inside one chunk's segment, so every physical chunk's `ẑ^{(i)}`,
  `ê^{(i)}` and `t̂^{(i)}` segments lie inside the projected parts; the
  response-norm check's multi-chunk form prices `cap_Z2`, and no segment is
  shifted: the shifted `cap_Z2` and `T_max` size one chunk's response, and an
  `ê` or `t̂` shift has one span, one envelope and one Stage-2 correction
  `−T_g·μ_g·ω_g^{rec}`, where the level has one `ê^{(i)}` and one `t̂^{(i)}`
  per chunk;
- **Shift rules:** every shifted segment has `Σ_k w_{g,k} ≢ 0 (mod q)`; a
  carry-plane shift appears only at `b ≥ 4` where `log₂ b` divides
  `k = ⌈log₂ q⌉` and `⌊q/2⌋ > (1/2 − 1/b)·2^k`; no segment of radix `2`
  is shifted; level 0 shifts no `ê` and no
  level shifts the root's `t̂`; the `t̂` segment of level `L + 1` is shifted
  only when level `L` is a projected-L2 level, whose step 2 carries `T_T`; the
  square sets of a shifted segment are unions of whole planes, which for `ê`
  and `t̂`, whose digits interleave by scalar, makes one square set the whole
  segment; and a level with a shifted segment, under either relation mode
  and either opening method, has a verifier that evaluates `ω_g^{rec}(r)`
  from its own setup scan: its successor consumes no setup prefix
  (`FoldProofShape::derive` refuses one), and its setup contribution is
  neither offloaded nor deferred (Known Limitations: shifted segments and
  deferred setup);
- **Filter certificate:** a `Certified` challenge-filter choice has a
  certificate row for the family the level draws:
  `projected_l2_operator_norm_rejection` returns one for the stored
  fold-challenge config at A's ring dimension, or at `s` on a packed level; and
  the stored fold-challenge config agrees with the choice: the certificate
  row's config for `Certified`, the production config
  (`FoldChallengeDistribution::production_for_ring_dim`) for `Unfiltered`.
  Catalog admission applies the same comparison (Parameters: filter choice).

The storage rule, the prover admission (Prover storage), is not part of
`FoldProofShape::derive`, which the verifier runs.

The SIS occurrence inventory, which already builds the class instances, is the
one owner of the class checks:

- **Class price:** every key's price is at least `collision_bound` over its
  comparison class;
- **Euclidean A class:** A's class uses the Euclidean choice only if every
  occurrence pair in it has an L2 route (Security: A collision);
- **Table ceiling:** no collision exceeds the table ceiling.

The frozen-group checks in `GroupOpenPhaseParams::admit` stay unchanged, because
the precommit exclusion keeps those groups out of the mode.

On a schedule with a projected-L2 level, `TerminalResponseShape::derive` and
schedule validation reject a terminal unless:

- **Terminal route and width:** a terminal that reads a projected-L2 witness
  has the A route `InnerCommitSecurityRoute::L2` with stored
  `response_l2_sq_cap = cap_term` and no `z_linf_cap` (as the
  derived-response-cap check requires of a nonterminal level), and its
  `cap_term` is the fold attempt's `Z_acc` from the last fold's caps; a
  terminal that reads a digit-range witness keeps the selective-L2 rules for
  its route. Every terminal's `coeff_width` equals
  `FoldSchedule::terminal_coeff_width(policy, claim_ext_degree)`, which
  `audit_terminal` recomputes: `I16` exactly when
  `X_term = min(⌊√cap_term⌋, β_∞) ≤ 2^15 − 1`, and otherwise `I32 { x_term }`
  with `x_term = X_term ≤ 2^31 − 2^15 − 1`. Under `I16CellsScaleRiceV1` the
  width is `I16`, so `terminal_coeff_width` refuses a terminal that reads a
  projected-L2 witness when its `X_term` exceeds `2^15 − 1`
  (`UnsupportedSchedule`): its honest response would not decode. The verifier's per-proof check,
  `TerminalFoldParams::validate_terminal_coeff_width`, sees the terminal alone:
  `I32` cells need the `projected-l2` feature, an L2 route with no
  `z_linf_cap`, and `2^15 − 1 < x_term ≤ min(⌊√cap_term⌋, 2^31 − 2^15 − 1)`,
  so an `I32` width is never wider than the coefficient bound the L2 cap
  implies. The decoder still refuses any coefficient above `x_term`; the
  audit, which reads the fold before the terminal, requires `x_term = X_term`,
  the policy's width, so an honest response within the cap has none
  (Coefficient width);
- **Terminal Rice width:** its `z_rice_low_bits` and `z_payload_bytes` are `k*`
  and `P(k*)`; `audit_terminal` compares them with the encoding
  `l2_route_rice_encoding` fixes;
- the filter-certificate check holds for its challenge-filter choice.

Schedule validation also rejects a schedule with a projected-L2 level unless it
passes the **pool-exhaustion limit**: at each of its projected-L2 levels and at
its terminal, the exhaustion bounds of the filtered groups drawn there
(Completeness: fold attempt), plus `Σ_j 2^-a_j` and `δ_other`, sum to at most
the margin `m(n_L) = (1 − 1/t) − p_req(n_L)` for the schedule's own `n_L`
(Completeness: failure target). The check reads two fixed-point tables over the
denominator `2^64` and sums in checked `u128`:

- per filtered family, an upper bound on one draw's pool-exhaustion probability
  for each draw count `W` up to the largest whose bound fits `m(1)`, rounded up;
  a larger draw is rejected;
- per `n_L` up to `MAX_FOLD_LEVELS`, the margin `m(n_L)`, rounded down.

A documented generator computes both offline with exact arithmetic: the binomial
tail at the code's pool length and the exact certified rate `p0·N_raw/2^K`, read
from the certificate files under `scripts/operator_norm/`, and `p_req(n_L)` with
a certified error bound. A test pins both tables against the certificates' exact
rationals. Exact evaluation inside schedule validation is impractical: the
rates' denominators have 470 to 1019 bits, and a tail at `W = 3603` carries
integers of about 7 Mbit. A Chernoff bound is too loose: at the exact rates and
`n_L = 7` it admits only 106, 545, 215 and 2831 challenges, which would reject
the one-hot root's 256 D256 challenges. The `⌊log₂⌋` of the accepted set that
certificate rows store (`OperatorNormCertificate::accepted_set_bits`) is also
too coarse: it would cap one draw at 118, 188, 219 and 3388 challenges at
`n_L = 7`. The check computes each level's leftover margin, and the planner
reports it. It needs `n_L`, so it is a schedule-level check, not part of
`FoldProofShape::derive`.

Packing rule. Four checks keep coefficient packing on L∞. Behind `projected-l2`,
two are relaxed for every level: `FoldChallengeFamily::new`
(`crates/akita-challenges/src/fold_draw.rs`) accepts an operator-norm filter on
packing draws, and `GroupOpenPhaseParams::fold_challenge_family`
(`crates/akita-params/src/layout/params/precommitted.rs`) draws a packed group
whose A route is L2 under its subring's certified filter whenever the table has
one, symmetrized, except on a projected-L2 level, which draws by its stored
choice (Parameters: filter choice), also symmetrized when filtered. The third,
`validate_level_opening_execution` (`crates/akita-params/src/schedule.rs`,
"coefficient packing requires the L-infinity A security route"), rejects an L2 A
route at every packing level that is not projected-L2. The fourth is the catalog
audit, which rejects an L2 A route at the root and rebuilds one at no fold below
3 and on no multi-chunk fold, except on a projected-L2 level (Audit rule). The
checks are policy, not mathematics: they keep the rule of
`specs/subring-coefficient-packing.md` (Decision) that physical L2 starts at
fold level 3, where selective L2 admits a route only with a modelled response
cap and keeps the range proof (`specs/selective-l2-fold-security-sizing.md`,
Result in one page). A projected-L2 level's caps follow from enforced checks
and, at fold 0, from the source encoding, so that reason does not apply. The
code relaxes per build; the spec relaxes per level, so schedule validation is
the per-level gate: `validate_level_opening_execution` and the audit's root
check accept an L2 A route on levels whose `NormCheck` is `ProjectedL2` and on
no other level.

Audit rule. Every trusted load runs one path.
`ValidatedScheduleCatalog::try_new`, which `from_artifact_bytes` calls after
decoding, calls `ResolvedScheduleRow::try_new` on each row and then
`validate_schedule_challenge_hooks` (`crates/akita-schedules/src/artifact.rs`).
`try_new_native_root` (`crates/akita-schedules/src/native_root.rs`) resolves
its ordinary rows the same way and its native rows through
`NativeRootTransition::resolve`, and then runs
`validate_schedule_challenge_hooks` on every row. A native row runs the same
checks with `audit_native_root`
(`crates/akita-params/src/schedule/native_root.rs`) in place of the ordinary
root's length, chunk-end and setup-prefix checks and the first successor's
inherited-chunk check. A native root keeps the digit-range check:
`audit_native_root` also rejects a native root on a projected-L2 level, so
catalog admission refuses one, the binary root's gate for direct-setup rows
(`crates/akita-types/src/binary/root_row.rs`), which calls the same function,
refuses one, and the native-root planner, which copies its seed's root,
records the refusal in each row it emits from such a seed. Either way the row runs
`validate_nonterminal_opening_execution`
(`crates/akita-params/src/schedule.rs`), `audit_resolved_schedule`
(`crates/akita-schedules/src/audit.rs`), `validate_schedule_ring_dims` and
`validate_canonical_transition_lengths`
(`crates/akita-schedules/src/resolve.rs`). The guard, `catalog_security` and
the end-to-end support call the same functions, so they see the same result.

Three parts of the audit assume a digit-range level; they run unchanged on
every group that is not on a projected-L2 level:

- The selective-L2 audit of an L2 A route rejects the group at the root
  (`ScheduleGroupPosition::RootFinal`, "a root without the projected L2 norm
  check cannot use an L2 A security route") and otherwise compares the stored A matrix with
  `selective_l2_inner_matrix` (`crates/akita-schedules/src/candidate.rs`),
  which returns no matrix below fold level 3, at more than one claim or chunk,
  or at a fold basis below 8, and the audit then rejects the route. That
  function does not fit a projected-L2 level:
  it reads the basis from `log_basis_open`, not from `ẑ`'s radix (Rules); it
  takes `Γ` from a selective-L2 certificate row, which exists only at 64 and
  128, and `κ₁` elsewhere; and it derives the norm-proof shape with
  `PhysicalL2NormProofShape::derive`, which can return `LimbGram` where the
  derived-response-cap check pins `Direct`.
- B and D keys must be `SisKey::Linf` and are priced at digit-range radii
  (`audit_commit_matrix`, `audit_price`).
- The fold pair (`log_basis_open`, `num_digits_fold`) is range-checked by
  `GadgetDigits::validate` in `audit_digit_ranges`, which also caps a radix at
  `2^16` (`MAX_I16_LOG_BASIS`), the widest signed-digit kernel.

The tables list every check on that path for a projected-L2 level, in each
case it can take: fold 0 (packed, an ordinary root); an evaluation-trace level,
at fold 2 or later on one chunk (`ResolvedScheduleRow::try_new` requires
packing at folds 0 and 1 and on multi-chunk folds) and `d_A` 64, 128, 256 or
512; a packed level at fold 1, at a later fold on one chunk, or on a
multi-chunk fold ("packed" covers all four packed cases); and a terminal that
reads a projected-L2 witness. A terminal that reads a digit-range witness runs
every check as elsewhere, under its policy's `terminal_response_policy`. "As
elsewhere" means the check runs as it does on other levels.

| Check | Code | On a projected-L2 level |
|---|---|---|
| Envelope, canonical re-encoding, family name, row count, duplicate keys and identities, row digest | `artifact.rs`, `resolve.rs` | as elsewhere; appended stored forms are omitted when absent, so the re-encoding stays canonical |
| Structure: topology, commitment requests, payload and ring-relation phases, witness lengths, Stage-2 successor capacity | `validate_structure` | as elsewhere; a terminal that reads a projected-L2 witness also needs an L2 A route and no `z_linf_cap` (`InvalidSetup`), and its draw under `FoldSchedule::terminal_fold_challenge_rule` (Parameters: filter choice) |
| Extension degree and root input length are powers of two | `validate_nonterminal_opening_execution` | as elsewhere |
| Opening method: packing at folds 0 and 1 and on multi-chunk folds, one method family per fold, source encoding, the production subring family, packing geometry | `validate_level_opening_execution` | as elsewhere; the production-family check keeps packed draws at `s = 64` on (31, 10) (Parameters: filter choice) |
| Packing requires an L∞ A route | `validate_level_opening_execution` | packed: accepts an L2 route (Packing rule); evaluation trace: not reached |
| Policy; ordered profiles against the row | `audit_resolved_schedule` | as elsewhere; `validate_policy` also pins the `sis_l2_table_digest` of a policy with the projected-L2 fields to `SisL2TableDigest::CURRENT` |
| Frozen profile of the root's final group | `CommittedGroupBatchProfile::validate` | fold 0: as elsewhere, through the `SisKey::L2` arm of `CommitMatrix::validate` for B; otherwise not reached |
| Digit ranges of A, B (`t̂`) and the opening (`ê`) | `audit_digit_ranges` | as elsewhere, except a carry-plane segment (shifted level, below) |
| Digit range of the fold pair (`log_basis_open`, `num_digits_fold`) | `audit_digit_ranges` | instead, `ẑ`'s radix with `δ`, checked before the shape derivation reads them: `δ` digits of the radix fit the field decomposition, `log₂ B ≥ 1` and `δ ≥ 1`, and the radix's balanced digits, at most `B/2` in magnitude, are within `2^31 − 1`, the size limits' bound on `X_j` (level checks), in place of the `2^16` kernel cap; no storage width enters this check (Invariant 9), and the prover admission stays with the planner and the prover |
| Level checks of `FoldProofShape::derive` | `audit_resolved_schedule` | also run: the audit derives each level's shape, so those checks hold at load as when proving and verifying |
| Pool-exhaustion limit | `audit_resolved_schedule` | also run, at each projected-L2 level and at the terminal |
| Honest acceptance cap | `audit_projected_acceptance_cap`, from `audit_resolved_schedule` at recursive levels and from `ValidatedScheduleCatalog::validate_source_contract` at the root | also run: `Z_acc ≥ ⌈t·κ₂²·E_s⌉` at the level's honest source (Completeness: fold attempt) |
| Response floor of the recursive fold reading a projected-L2 witness | `audit_projected_successors`, from `audit_resolved_schedule` | also run, at that fold when it is a digit-range fold: its fold digits reach `R² ≥ ⌈κ₂²·E_s/n⌉` at the witness's `E_h` (Completeness: fold after a projected-L2 level) |
| Precommitted and setup-prefix groups | `audit_frozen_group`; the setup-prefix packing check of `validate_nonterminal_opening_execution` | not reached (precommit exclusion) |
| The root rejects an L2 A route | `audit_resolved_schedule` | fold 0: admits it; otherwise not reached |
| Claim count, block geometry, witness chunks against the policy at the level, role dimensions, fold-challenge config for `d_A` | `audit_committed_params` | as elsewhere; a multi-chunk fold matches the policy's chunking |
| A's key against `sis_l2_table_digest`, the security policy and the modulus profile; A's rank floor | `audit_inner_matrix`, `InnerCommitMatrixParams::validate` | as elsewhere |
| B and D keys are `SisKey::Linf`, against `sis_table_digest` | `audit_commit_matrix` | instead, B's and D's `SisKey::L2` keys against `sis_l2_table_digest` |
| Small-modulus outer depth | `audit_committed_params` | not reached (small-modulus exclusion) |
| Canonical A, B and D digit depths; A, B and D widths | `audit_committed_params` | as elsewhere, except the canonical depth of a carry-plane segment (shifted level, below); the widths read the stored depth |
| L∞ A bound (`rounded_up_role_a_inf_norm`) | `audit_committed_params` | not reached: A's route is L2 (norm kinds) |
| L2 A matrix equals `selective_l2_inner_matrix` | `audit_committed_params` | instead, the A rebuild |
| B priced at `DigitRange { log_basis_open }`, D at `DigitRange { shared_d_digit_log_basis(..) }` | `audit_price` | instead, the B and D prices |
| Ring dimensions of the roles and keys | `validate_schedule_ring_dims` | as elsewhere; B and D at 32 are admitted behind `projected-l2` (Parameters: B and D at ring dimension 32) |
| Witness lengths, inherited chunk ownership | `validate_canonical_transition_lengths` | as elsewhere, at the stored depths: they read digit counts, chunk geometry and `ê`'s radix (the quotient-lift depth), and a projected-L2 level changes none of them except a carry-plane segment's depth, which they read as stored (shifted level, below) |
| Native rows: the native root's small-modulus groups, lengths, chunk ends, setup prefix and witness basis; the first successor's input length, single chunk, single A digit in the root's basis, adopted groups and setup prefix | `audit_native_root`, from `validate_canonical_transition_lengths` | also run: rejects a native root whose `NormCheck` is `ProjectedL2`; otherwise as elsewhere: a projected-L2 successor changes none of the fields these checks read |
| Shifted level: the digit range and canonical depth of a carry-plane segment of `t̂` or `ê` | `audit_digit_ranges`, `audit_committed_params` | instead, a shifted segment's depth is `shifted_field_segment_digits` of the canonical depth: `δ' + 1` digits where the segment needs a carry plane, stored as the segment's depth (`profile.outer.digits.num_digits` for `t̂`, `opening.num_digits_open` for `ê`), its carry plane the last digit plane (Protocol: shifts and flip bits), and the canonical depth otherwise; a shifted segment with no stored depth, as at radix `2`, is refused. The digit range reads a shifted segment without its last plane, so the carry plane alone may pass the field decomposition. B's and D's widths and the witness lengths read the stored depth and run as elsewhere. Top-carry segments, the `ẑ` shift and the flip bit leave every depth canonical |
| Fold-challenge config against the trusted hook | `validate_schedule_challenge_hooks` | evaluation trace: instead, the stored choice's config (Parameters: filter choice); packed: as elsewhere, because the production subring config it expects is the one the filter choice requires under either choice |

| Check | Code | Terminal that reads a projected-L2 witness |
|---|---|---|
| One chunk at the terminal's level; A's key; fold-challenge config for `d_A`; block geometry; canonical digits and A width; response layout | `audit_terminal` | as elsewhere |
| An L2 route requires a selective-L2 certificate row ("terminal L2 challenge is not certified") | `audit_terminal` | instead, a certificate row (`projected_l2_operator_norm_rejection`) for `Certified` only (Parameters: filter choice) |
| L2 A matrix equals `selective_l2_inner_matrix` | `audit_terminal` | instead, the A rebuild at the `Γ` of its draw, from the stored `cap_term` (terminal route and width), at any fold level |
| No independent L∞ cap; Rice width below 64; nonzero payload | `validate_terminal_linf_cap`, `audit_terminal` | as elsewhere |
| `z` encoding: an `I32` `coeff_width` only on an L2 route without `z_linf_cap`, with `x_term ≤ ⌊√cap⌋` (`validate_terminal_coeff_width`); `coeff_width` equal to the width `FoldSchedule::terminal_coeff_width` fixes under the policy's `terminal_response_policy` (`I16` on an L∞ route and under `I16CellsScaleRiceV1`); `z_rice_low_bits` and `z_payload_bytes` equal to the encoding `l2_route_rice_encoding` fixes, where it fixes one | `audit_terminal`, `audit_resolved_schedule` | as elsewhere, under `I32CellsSearchedRiceV1`: the terminal Rice-width check and the width part of the terminal route-and-width check, whose coefficient bound is `X_term = min(⌊√cap_term⌋, β_∞)` (Protocol: terminal response encoding) |
| The rest of the terminal route-and-width check: an L2 A route whose stored cap is `cap_term`, the fold attempt's `Z_acc` | `audit_terminal` | also run |
| Digit ranges of A and the fold pair; no small-modulus inner matrix; nonzero input and response lengths; input length equal to the last level's output length | `audit_digit_ranges`, `validate_structure`, `validate_canonical_transition_lengths` | as elsewhere |
| Terminal ring dimension | `validate_schedule_ring_dims` | as elsewhere |
| Fold-challenge config against the trusted hook | `validate_schedule_challenge_hooks` | instead, the stored choice's config (Parameters: filter choice) |

On a projected-L2 level the audit:

- derives the level's `FoldProofShape`, whose derived-response-cap and B and
  D radii checks give the `cap_Z2` and the B and D radii that the steps below
  read;
- admits A's L2 route at the root;
- rebuilds A through `collision_bound` at the `Γ` of the level's stored
  filter choice (Parameters: filter choice), from the derived `cap_Z2`, with
  A's pinned `Direct` shape and no fold basis, and rejects the level unless
  the stored matrix equals the rebuild, table key and rank included; it does
  so at every fold level, claim count and chunk count the level checks admit,
  in place of `selective_l2_inner_matrix`'s gates;
- checks B's and D's `SisKey::L2` keys against the policy's security policy,
  `sis_l2_table_digest` and modulus profile, as `audit_inner_matrix` checks
  A's, so keys and prices name one table, the one `validate_policy` pins to
  `SisL2TableDigest::CURRENT`;
- prices B and D through `audit_price` at `SegmentBound::L2Squared` with
  the radii of the B and D radii check, `Σ_{σ ⊆ I_T} cap_σ` for B and
  `Σ_{σ ⊆ I_E} cap_σ` for D. `collision_bound` maps a radius `C` to `4·C`
  (Security: B, D collision), and the `L2Squared` arm of
  `rounded_up_collision_bound` rounds that up to its bucket of the Euclidean
  table that the policy's `sis_l2_table_digest` names, at the matrix's own ring
  dimension (Parameters: B and D at ring dimension 32); `audit_price` passes
  that digest in a parameter of its own, beside the L∞ `table_digest` it fills
  from `sis_table_digest`. The test is the covering test (`≥`), not equality,
  because B's key carries its class price (Security: B, D collision), which the
  class-price check enforces.

`audit_terminal` gives a terminal that reads a projected-L2 witness the same A
rebuild, from the terminal's stored cap, at any fold level, and
requires a certificate row only for `Certified` (Parameters: filter choice).
Every other group and terminal keeps the selective-L2 audit and the
digit-range B and D prices. The class checks (class price, Euclidean A class,
table ceiling) are not on this path: `catalog_security` runs them through the
SIS occurrence inventory.

Commitment profile. A committed group's profile names its A and B matrices.
On coefficient-`L∞` keys each matrix has the fixed fields of the version-led
and small-prime forms, which cannot carry a Euclidean key; a projected root
prices A and B on the Euclidean table. Under `projected-l2`, a profile with A
or B on a Euclidean key takes the Euclidean form: the first byte
`GroupCommitPhaseParams::VERSION | 0x40`, the group, block, slice and digit
fields as in the other forms, and each matrix in the schedule artifact's binary
encoding (`postcard` over the serde forms of `InnerCommitMatrixParams` and
`OuterCommitMatrixParams`, the codec that writes `SisL2TableKey` in a schedule
artifact), after its byte length as a `u32` of at most 256. Decoding re-encodes
each matrix and refuses any other encoding of it, re-audits it through
`InnerCommitMatrixParams::validate` and `CommitMatrix::validate`, and refuses a
small-modulus A and a pair of coefficient-`L∞` matrices, which have forms of
their own, so a profile has one encoding. A profile on coefficient-`L∞` keys
keeps its bytes, and a build without the feature refuses the tag as an unknown
version (`crates/akita-types/src/proof/commitment/wire.rs`). The commitment
digest covers these bytes, and the verifier compares the whole profile, the
Euclidean keys and A's stored cap and norm-proof shape included, with the
trusted row's (`plan_opening`), as it does every profile.

Rules. `akita-params` does not depend on `akita-types`
(`scripts/check-crate-deps.sh`). A's stored route keeps its form, and the
derived-response-cap check fixes how the new stored form relates to it. `ẑ` has
its own stored radix, `ProjectedL2Params::response_log_basis`. Every verifier
and `akita-types` site that recomposes `z` from `ẑ` reads its digits through
`CommittedGroupParams::fold_digits`: on a projected-L2 level the response digits
(`CommittedGroupParams::projected_response_digits`, `δ` digits of that radix),
otherwise the group's `log_basis_open` with `num_digits_fold`. `ê` keeps
`log_basis_open` on every level, past `2^8` only where the prover admission
admits `i16` opening digits. Plans
crossing the backend trait are plain data. A projected-L2 level opens no Stage-1
session and runs no physical-L2 engine; the binary root's shared Stage-1 and
Stage-2 transports are not modified. Stage-2 compact kernels are exact up to
`|w| ≤ 2^30` and bypass their pair-fold lookup table for wide coefficients; the
`I32` store keeps cells above `2^30` off them. The audit prices a projected-L2
level's A through `collision_bound`, and its B and D at the radii of the B and
D radii check (Audit rule). A projected root's commitment carries its
Euclidean A and B keys in the Euclidean profile form (Commitment profile). New
code lives in new modules behind `projected-l2`.

Schedule artifacts. Schedules with a projected-L2 level live in their own
set, `artifacts/schedules-projected-l2/`, one `.aks` file per family,
recorded by the snapshot `artifacts/schedule-catalog-projected-l2.tsv`. Neither existing set can hold
them. `artifacts/schedules/` is `main`'s trusted set, which `dev` must not
modify (`docs/branches.md` rule 6) and whose readers on `main` reject the
new stored forms.
`artifacts/schedules-dev/` is the `dev-protocol` set, which
`SCHEDULE_ARTIFACT_SET` selects in every `dev-protocol` build, and the mode
never reads `dev-protocol` (Invariant 2).

- Each family in the set is a new `CommitmentConfig` with a family name of its
  own (`fp128_dense_projected_l2`, ...), as the bounded and multi-chunk variants
  are, whose policy carries the projected-L2 fields: a `CommitmentConfig` item,
  off by default, that `policy_of` reads, so those fields enter the policy
  digest (Invariant 2). `TrustedScheduleCatalog::<Cfg>` then binds these
  artifacts unchanged, and every existing config rejects them by policy.
- The planner lists these families in a generated-family table of their
  own, behind `projected-l2`. `gen_schedule_artifacts`, the trusted-artifact
  guard (`crates/akita-config/tests/trusted_schedule_artifact/`) and
  `catalog_security` take an artifact-set argument that selects that table
  and the directory, as the binary stage-3 fixtures name
  `schedules-binary-stage3`; `scripts/generate-schedule-artifacts.sh
  --projected-l2` passes it, as `--dev` selects the dev set.
  `SCHEDULE_ARTIFACT_SET` and `SCHEDULE_CATALOG_SNAPSHOT` keep their two
  values, and `scripts/check-external-schedule-artifacts.sh` applies
  unchanged: no artifact embedded in a binary, and no production source that
  discovers the directory.
- The set is generated without `dev-protocol`, so it is priced for the
  current wire format; a `dev-protocol` build does not read it, as it does
  not read `artifacts/schedules/`.
- The set's families are `proof_optimized::projected_l2::{Fp128DenseProjectedL2,
  Fp128OneHotProjectedL2, Fp64DenseProjectedL2}` in `akita-config`, the three
  Performance configurations, keyed at `2^26` dense and `2^30` one-hot. Each
  forwards its shipped preset (`fp128::Dense`, `fp128::OneHot`,
  `fp64::Dense`) and names four policy items explicitly: its ring-dimension
  schedule, the preset's selection objective, the terminal policy
  `I32CellsSearchedRiceV1`, and the placement `ProjectedL2Levels::Every`. The
  128-bit families add ring dimension 32 to the preset's B and D domains and
  place B and D at 32, opening at radices `2^3` to `2^8`. The planner table is
  `PROJECTED_L2_GENERATED_FAMILIES`
  (`crates/akita-planner/src/generated_families/projected_l2.rs`), and
  `ScheduleArtifactSet` names each set's table, directory and snapshot; the
  directory and snapshot names are
  `akita_params::PROJECTED_L2_SCHEDULE_ARTIFACT_SET` and
  `PROJECTED_L2_SCHEDULE_CATALOG_SNAPSHOT`.
- Each row of the set replays a level-by-level shape (`DENSE_REPLAY`,
  `ONE_HOT_REPLAY`, a `ReplayedRow` of its family) through
  `find_schedule_replaying` and the audit, at the family's policy, its
  terminal on `d_A = 64`; the generator plans it as a preplanned row of the
  family's spec, and the end-to-end rows read the same tables. A family
  enters the table with its replay table: the 64-bit dense family has none
  yet, so the set holds no 64-bit row. One command regenerates the set and its
  snapshot, in about 90 s on four cores:
  `scripts/generate-schedule-artifacts.sh --projected-l2 --catalog-snapshot artifacts/schedule-catalog-projected-l2.tsv`.
- The CI job `test-projected-l2-drift`, beside `test-dev-protocol-drift`, runs
  the generator's tests, among them the dense row planned from its family's
  spec, published, and equal to the checked-in artifact and snapshot row
  (`the_projected_l2_sets_replayed_row_regenerates_its_checked_in_bytes`); runs
  the trusted-artifact guard on the set (`trusted_schedule_artifact`
  `projected_l2_set`: every artifact in the directory is a family of the set,
  binds as trusted in canonical bytes, and is refused by policy under the
  preset it mirrors), regenerates the set into temporary storage with
  `--catalog-baseline artifacts/schedule-catalog-projected-l2.tsv --require-catalog-baseline-match`,
  diffs it, and runs `catalog_security --artifact-set projected-l2 --check` on
  it. Step 3 of the `main` sync procedure in `docs/branches.md` runs the
  `--projected-l2` regeneration, because a `main` change to shared pricing can
  move these bytes.
- The end-to-end rows store their one-row catalogs beside their tests, as
  `crates/akita-pcs/tests/small_modulus_root/schedule_row.json` does, and do not
  depend on the set.

Guardrails per pull request: bytes exact (golden digests, artifact drift);
kernel benchmarks within ±2% (`scripts/bench_ab.py`); end-to-end phases within
±3% (`run-benchmarks` label); verifier benchmarks within ±2%. The `I16` cells
add the criterion group `relation_range_image/first_bind_i16`, keep
`range_sumcheck_rounds`, `digit_range`, `decompose_fold` and `ntt_matvec` within
±2%, and report `cargo llvm-lines -p akita-cpu-backend` (budget +3%), release
`.text` (+2%) and build time (+5%). The `I16` coefficient-packing path adds an
`I16` case to the criterion group `coefficient_packing`
(`crates/akita-cpu-backend/benches/coefficient_packing.rs`) and keeps its packed
cases within ±2%.

### Alternatives Considered

- **Two projections, of `W` and of `z`.** Rejected: the lift on digit planes
  suffices, and routes (a) and (b) bound `z` from it.
- **A limb-Gram response route.** The paper's Prop. 6.5 with Lemma L in place of
  Lemma 6.4's range premise: the physical-L2 engine, run without its range leaf,
  proves the planes' Gram matrix (`⌈log₂ N⌉` rounds of degree 2, `δ(δ + 1)/2`
  integers per block) and so `‖z‖²` exactly. Rejected: across 72
  `projected_l2_study` schedules the planner picks it at 30 of 448 projected-L2
  levels, all in variants of the Base configuration, which keep the digit-range
  levels' storage widths (cells of at most 8 bits) and so force `δ = 4` with
  small top planes, where route (b)'s factor `(1 + 1/s_top)²` is large; it costs
  552–584 B per level there. Every schedule with storage decoupled from
  completeness (Prover storage) uses route (a) at `δ = 1` or route (b) at
  `δ ∈ {2, 4}`. The route would need the engine without its range leaf,
  off-diagonal intervals in Lemma L, a sumcheck before Stage 2, and all of `I_Z`
  in one part. The provisional Base figures include those levels. Over all chunk
  planes (`(Cδ)(Cδ + 1)/2` integers per block) the same route would enforce
  `‖z‖²` exactly on a multi-chunk fold and remove the response-norm check's
  chunk factor, but its acceptance event would have to cover `‖z‖²` and every
  chunk's plane caps, and one Markov event over their sum doubles each cap. No
  planned schedule has a multi-chunk fold: the three Performance families fold
  one chunk at every level, in the catalog and in `projected_l2_study`, so the
  response-norm check's chunk factor is 1 and the cross-chunk Gram would only
  add bytes.
- **Projecting all of `W`.** Rejected: ring-switch quotient digits need no
  bound and would only consume lift budget.
- **Compression predicate as an integer sum `Σ χ_C·w(w + 1) = 0`.** Rejected:
  it needs `I_C` inside a part and a lift; the zero-check needs neither.
- **One cap for `ẑ`, `ê` and `t̂` together.** Rejected: about ×2 on A's
  collision under route (b), more on B and D.
- **Keeping a digit-range predicate on `z` in fold acceptance.** Rejected: two
  events cannot both be accepted provably at `t` near 1.
- **No retry after a projection abort.** Rejected: unretried aborts cost at
  least `n_L·n_P·2^-129`, above 2^-128 whenever `n_L·n_P ≥ 2`, and force the
  129-bit tier (−2.17 / −1.65 bits of lift room).
- **`λ_j` as powers of one challenge.** Saves `o_j − 1` squeezes, multiplies
  the loss by `o_j − 1`; independent challenges chosen.
- **Projection over a sub-cube domain.** Saves forward work on zero entries but
  needs parts aligned to sub-cubes; deferred optimization.
- **Selection by `dev-protocol`.** That feature switches a whole build to a
  replacement grammar; this mode coexists per level with the digit-range route
  and is chosen by the schedule. Dovetail also builds `dev` with
  `dev-protocol`.
- **Migrating A's stored cap into the new shape.** Changes existing bytes; waits
  for a `dev-protocol` change.
- **A step interpreter or open term algebra.** Two modes do not justify it; a
  struct of shapes and a closed term list suffice.
- **General radices.** Deferred until a planner run shows a saving.
- **A root `t̂` shift.** Rejected. It saves 18 B on fp128 dense, 2 B on fp128
  one-hot and 2 B on fp64 dense (provisional, the Shifts schedules with a root
  `t̂` shift added), and costs:
  - the commitment format: the root commitment would carry data-dependent
    shifts of the source digits and of `t̂`, chosen by the prover from residue
    histograms;
  - streaming: choosing the source-digit shift needs a histogram pass over
    every committed coefficient before the commitment can be computed, because
    the decomposition of `x + T` is not linear in `T`;
  - hiding: in zero-knowledge mode a witness-dependent shift in the commitment
    leaks information about the committed polynomial.
- **A per-proof terminal width tag.** Rejected: it makes the decoded type
  data-dependent and adds a second canonical form, while the schedule already
  knows the proved bound `X_term`.
- **An `i16` terminal forced by the planner.** Rejected: it costs extra folds or
  a wider terminal ring (provisional, Storage against Terminal width: 3.0–5.0
  kB).
- **Proving that every cell and accumulator fits a storage width.** Rejected
  (Prover storage): storage is invisible to the verifier, and a proved fit at
  the digit-range widths forces extra planes and folds (provisional, Base
  against Storage: 5.6–7.6 kB).
- **Filtering wherever a certificate exists.** As the packing path does for
  packed L2 groups, and as it would also do for evaluation-trace draws at 256
  and 512. Rejected: a same-shell filter changes
  no cap and pays only when it lowers A's rank, while every filtered draw costs
  rejection sampling and operator-norm checks for prover and verifier, the
  symmetry's trailer and map, and a pool-exhaustion term. The stored choice
  (Parameters: filter choice) keeps those costs to the levels where the filter
  saves bytes.
- **Unsymmetrized filtered draws.** Rejected. Their response mean is exact only
  when the accepted family is closed under negation and the odd automorphisms,
  which needs both a predicate with that invariance and a base set closed under
  it. Operator-norm families decode over the whole shell, which is closed, but
  the fixed-point root tables at 64 and 128 (48-bit; `h = 600`, `h = 351`) have
  one-unit mismatches under the automorphisms, so unsymmetrized draws there hold
  the identity only up to a factor that no certificate bounds, and a measured
  covariance would leave the failure target resting on a measurement. Only the
  reflected tables at 256 and 512 (`RootRounding::Reflected`) make the predicate
  exactly invariant. The symmetry costs `log₂ d + 1` squeezed bits per
  challenge, no proof bytes, and no change to any certificate, rate or pool, and
  makes the identity exact at every ring dimension (Completeness: mean
  identity).
- **Reflected tables at 64 and 128.** Rejected: new certificates with new
  certified rates, so new pool-exhaustion tables (pool-exhaustion limit), for a
  property the symmetry gives without them.
- **Lemma K.7's conditioning bound `κ₂²/α`.** Rejected: it multiplies the mean
  by `1/α_cert`, 4.26 at 64 and 2.08 at 128.
- **A run-time cell event.** Bounding cells by a tail over the challenge signs
  and adding a per-attempt event "every cell within its scheduled `X_j`" to the
  fold attempt, charged to `δ_other`. Rejected: it brings back a completeness
  term that depends on storage (Invariant 9), and
  `Projection::project_and_l2_sq_i32` rejects a cell above `plan.z_abs_cap()`
  with `InvalidInput` (`akita-projection/src/forward.rs`), which ends the
  proof instead of moving to the next nonce. `X_j` stays deterministic, and coefficient packing has an
  `I16` path instead (Prover storage).
- **Small-modulus groups under projected L2.** An L2 form of the
  integer-quotient no-wrap rule `N + q'·K ≤ (p − 1)/2`
  (`IntegerQuotientBounds::numerator_abs`): a matrix term
  `h·√(W·d)·Σ_c √cap_Z2,c` by Cauchy–Schwarz over a signed negacyclic rotation
  of a row of `A'` (`h = (q' − 1)/2`), an image term
  `blocks·κ₁·Σ_i b_T^i·√cap_{T,i}` from per-plane caps on `t̂`, and the
  quotient `k` projected with per-plane caps, `K = Σ_l b^l·√cap_{k,l}`.
  Rejected, because `A'`, not the wrap, is what fails:
  - Only a root fold has a small-modulus group
    (`refuse_small_modulus_below_root`; never the terminal), only over the
    64-bit field, and only when the caller fixes the root: the planner never
    derives one (`small_modulus_root_candidates`), and no catalog row has
    one.
  - `A'` is admitted only on four L∞ cells, all at `q' = 8,404,993`, with caps
    507,780 and 835,380; no Euclidean table covers a small modulus
    (`SisL2TableKey` names a field profile). A projected-L2 fold 0 bounds
    `‖z_A‖_∞` only through `‖z_A‖₂ ≤ 8Γ·√cap_Z2`.
  - On the repository's one small-modulus schedule
    (`crates/akita-pcs/tests/small_modulus_root/schedule_row.json`: `d = 512`,
    width 1,024, 128 live blocks of 3-bit signed digits, `s = 128` packing with
    31 ±1 challenges), `E_s = 2^30` and `Z_acc ≈ 2^34.99`, so the collision
    is `2^24.20` at `Γ = 13` (`2^23.95` at 11). That is above `q'` itself, so no
    Euclidean bound modulo `q'` can hold (`q'·e_1` is in the kernel), and
    `2^5.25` above the cell's cap, which the digit-range collision
    `4·31·(8^4 − 1) = 507,780` meets exactly.
  - The L2 no-wrap bound on the same row is `N + q'·K = 2^57.70`, below
    `(p − 1)/2 = 2^63` (the L∞ value: `2^55.37`): the lemma would hold and not
    help.
  - Even a dense binary source barely fits. Every packing family has
    `Γ ≥ 11` and `κ₂² ≥ 19`, so a cell admits at most
    `Z_acc ≤ cap²/(64·11²)`: `2^24.99` for the three cells of cap 507,780 and
    `2^26.43` for the `d = 512`, width-4,096 cell (cap 835,380). One live
    block of such a source adds at least `(40/39)·19` per coefficient, so at
    most three live blocks fit on the two cells of `2^19` coefficients, two
    on the `d = 512`, width-4,096 cell, and none on the `d = 1,024`,
    width-2,048 cell.
- **An L2 route for precommitted and setup-prefix A.** Rejected:
  - No Performance schedule has either group: `projected_l2_study` plans
    single-polynomial schedules without precommitted groups, and only recursive
    families, which it does not plan, carry setup prefixes.
  - Precommitted groups (33 of 126 catalog rows) occur only at fold 0
    (`recursive fold {index} cannot consume precommitted groups`). Each is
    frozen with an L∞ A key before any schedule exists, and the same commitment
    must still open under digit-range schedules, so the key cannot become
    Euclidean, and a projected-L2 bound does not reach it. The fp128 dense
    precommit of 2^14 variables in the catalog (`d = 512`, 8 blocks of 52 digits
    of radix 2^10, frozen bound 53,477,172 ≈ `2^25.67`, `s = 64` packing at
    `Γ = κ₁ = 51` and `κ₂² = 71`) has `Z_acc ≈ 2^41.89` and L2 collision
    `2^29.62`, 15.4 times its frozen bound. The precommit exclusion therefore
    keeps only fold 0 of a schedule that batches precommits on the digit-range
    proof.
  - Setup-prefix groups (21 catalog rows, all recursive, at fold 1 and once at
    fold 2) pass the same admission, which requires an L∞ A key. An L2 key would
    change the commitment parameters of the setup-prefix slot, and the level
    would carry two groups, whose one acceptance event (Completeness: fold
    attempt) prices each group's A at the total cap. Offloading is never
    mandatory (`specs/setup-offloading-planner.md`), so the planner keeps both
    choices at that fold: offload into it on the digit-range proof, or scan the
    setup directly and fold it with projected L2.
- **Filtered packing at `s = 64`.** Packed draws at 64 stay on the unfiltered
  (31, 10) family at `Γ = κ₁ = 51`, with no symmetry and no pool-exhaustion
  term. Two ways to filter them are rejected:
  - Moving them to the certified (31, 11) shell (`Γ = 18`). That is not a filter
    on the (31, 10) family but a new family for every packed draw at 64 (`κ₁` 51
    → 53, `κ₂²` 71 → 75) with its own audit, and the pool-exhaustion limit caps
    one filtered draw at 64 at 130 challenges, so packed folds with more live
    blocks would need per-level pools (Known Limitations) or an unfiltered
    fallback. It saves at most 17 B on fp128 dense, 0 B on one-hot and 48 B on
    fp64 dense: those are the Shifts-to-Filters differences of
    `projected_l2_study` schedules planned with deterministic cell bounds that
    force every offered filter, whose Filters schedules also move packed draws
    at 64 to the (31, 11) shell and add evaluation-trace filters at 256 and 512.
  - A certificate for (31, 10). A filter at `Γ` lowers A's rank at a level only
    if `Γ ≤ Γ*`, the largest `Γ` at which `64·Γ²·cap_Z2` fits the table one rank
    down. The filtered family must keep the 128 bits that every fold challenge
    family needs (`MIN_FOLD_CHALLENGE_ENTROPY_BITS`), so at least 2^128 of the
    shell's 2^128.08812 elements must pass: 94.07% of draws (`2^-0.08812`). A
    Monte Carlo of 4·10^5 draws accepts 73.6% at `Γ = 18`, 91.76% at 20 and
    95.8% at 21 (median operator norm 16.6, none below 11.27). Runtime
    thresholds are integers (`OperatorNormRejection::threshold`) and `Γ = 20`
    passes too few draws, so even an exact certificate needs `Γ ≥ 21`, and a
    real one certifies less: the (31, 11) certificate keeps 128.06 bits where
    its measured acceptance gives 129.56. On the deterministic-bound Shifts
    schedules, the two `s = 64` packed levels have `Γ* ≤ 9.49` (fp128 dense and
    fp64 dense, level 1; the one-hot schedule has none), so no rank drops.
    Schedules re-planned with the (31, 11) shell reach levels with larger `Γ*`
    (fp128 dense level 1 at 52 blocks: 38.2 in Filters, 46.1 in Ring-32 B and D;
    fp64 dense level 3: 31.0), but at any `Γ ≥ 21` the (31, 10) filter's
    collision at the same geometry exceeds the shell's at 18 by at least
    `21²·71/(18²·75)`, 0.37 bits, against at most 0.08 bits less downstream
    energy from its smaller `κ₂²`. Its saving is therefore about the shell's,
    well under the roughly 100 B that would pay for a new certificate, its
    pool-exhaustion-limit rows and its audit.
  A filter at 64 is worth reconsidering only if the pending Performance figures
  (Known Limitations) show it saving more than about 100 B.

## Known Limitations

- **64-bit field.** The lift budget `H_j·slack < 2^64 − 59` bounds a part's
  `H_j`. From `ProjectionPlan::select_for_modulus` at honest tier 40, the
  primaries admit at most `2^51.36` (`ν ≥ 14`) or `2^53.57` (`ν ≤ 13`), and the
  fallbacks, at `ν ≤ 26`, about `2^55.71` (4×(56,56,56), `ν ≥ 14`) or `2^58.07` (4×(64,64),
  `ν ≤ 13`) to `2^60.40` (1×(512,512)); a fallback's image has
  224–512 outputs instead of 160, so levels still trade parts, digits and image
  size. Up to `ν = 26` the fallbacks also lift the cell bound to
  `X_j = 2^31 − 1`; past it only the primary plans, and the primaries stop at
  `X_j = 2^(52.15 − ν)` for `ν ≥ 22` (`2^30.15` at `ν = 22`, `2^26.15` at
  `ν = 26`, `2^22.15` at `ν = 30`). The base 3×30-bit
  CRT profile cannot hold one product term above 2^18 at ring dimension 256
  (2^17 at 512); wide coefficients there need another prime profile or a
  16-bit limb split.
- **Complete-tree extraction.** The Fiat–Shamir bound rests on
  checkpoint-route extraction (Security: Fiat–Shamir accounting). Akita's
  complete-tree extractor (Thm 10.40) does not cover projected-L2 levels; it
  would need an extraction argument for the seed stage
  (`specs/projected-l2-norm-check-proofs.md`, §2.4).
- **Pool exhaustion of large filtered draws.** Packed draws at 64 are unfiltered
  (Alternatives Considered), so a filtered draw at 64 is an evaluation-trace
  draw; those of the Performance configurations have at most 32 challenges, far
  below the pool-exhaustion limit's 130, and past about 200 challenges at 64
  there is no useful bound (Completeness: fold attempt). The draw nearest its
  limit is the one-hot root's 256 packed challenges, which at `s = 256` is the
  pool-exhaustion limit for `n_L ≤ 13` (Performance). Per-level pools would add
  margin there: the schedule selects, for each level, a pool length computed
  from that level's draw count at the certified rate (an exact tail; the
  sparse-challenge spec estimates 2 to 3.4 times the candidates), which changes
  only those levels' challenge streams. `projected_l2_study` measures them on
  Filters, Ring-32 B and D and Rice-width schedules whose filtered pools are
  each sized to the least length whose pool-exhaustion probability is within
  half the attempt's slack.
- **Terminal response.** Terminal coefficients above `2^31 − 2^15 − 1` have
  no encoding; the terminal route-and-width check keeps `X_term` at most that.
  Schedules without a projected-L2 level keep the `i16` wire
  (`TERMINAL_RESPONSE_WIRE_LINF_LIMIT`).
- **Packing levels.** Packed folds at `s = 64` price A with `Γ = κ₁ = 51`:
  neither the (31, 11) shell nor a certificate for (31, 10) is worth its cost
  (Alternatives Considered). Filtered packed folds use 13 at `s = 128` and 11 at
  `s = 256` and `512`. A multi-chunk fold prices A at the response-norm check's
  honest cap `⌈(√(C·Z_acc) + C·ε)²⌉` (derived-response-cap check): its
  Cauchy–Schwarz step over the `C` chunks costs up to a factor `C` in squared
  norm, which chunks of equal energy reach, and each chunk adds the route's
  slack `ε`.
- **Projection layouts.** The planner places every level in the `FourGroup`
  layout; a schedule names `FourLayer` or `TwelveGroup` in the stored form by
  hand. The twelve-group topologies admit less energy over `q = 2^64 − 59`:
  their lift slack `Q_j/H_j` at tier 40 runs from `2^12.06` (two layers) to
  `2^20.43` (five), against the primaries' `2^10.43` and `2^12.64`, and they
  have no fallback outside the layout. The `FourLayer` layout plans past
  `ν = 30` only within the deterministic `i64` bound
  `X_j·2^ν·43³ ≤ 2^63 − 1`, so `X_j < 2^(46.7 − ν)` (`2^12.7` at `ν = 34`).
  The CPU prover's Stage-2 relation keeps dense tables of `2^ν` extension
  elements, 256 GiB each at `ν = 34`, which no prover admission bounds yet.
- **Excluded levels.** Levels outside `10 ≤ ν ≤ 30` (`34` under the
  `FourLayer` layout), other moduli, small-modulus
  groups, integer quotient rows, and levels that open precommitted or
  setup-prefix groups stay on the digit-range proof.
- **SIS table.** Euclidean collision² above 2^84 is not priced.
- **Shifted segments and deferred setup.** A shifted `ẑ`'s `ω₀` component
  reads `ω_Z^{rec}(r)`, whose `A` rows weigh `ẑ` through the setup, so the
  verifier evaluates the `A` role's setup share at the Stage 2 point itself.
  A Stage 3 setup claim, an offloaded setup batch and a deferred setup
  contribution each speak of the whole setup term. Therefore a level with a
  shifted segment precedes no successor that consumes a setup prefix (shift
  rules), a verifier provisioned for `SetupMode::Defer` admits no schedule
  with a shifted segment (`verifier_schedule_fits_setup`), and a replay under
  `SetupPolicy::Defer` refuses such a schedule with `UnsupportedSchedule`
  before it reads the proof. A deferred setup claim split into the `A` role's
  share and the rest would admit a shifted `ẑ`. `ω_E^{rec}` and `ω_T^{rec}`
  read no setup, but the verifier separates them only in its setup-scan
  evaluation; a closed-form structured evaluation split by segment would
  admit shifted `ê` and `t̂` under every setup mode.
- **Root envelopes.** The root's source and `t̂` digits, and level 0's `ê`, keep
  worst-case envelopes (Protocol: shifts and flip bits). A shift of level 0's
  `ê` lives in the proof, not the root commitment, so it changes no commitment
  format; no planned schedule prices it, so the design does not adopt it.
- **Jolt pin and AVX-512.** `dev`'s Jolt pin lacks an upstream AVX-512 fix
  (References). With LLVM 23 and AVX-512 code generation, the Fp64
  quadratic-extension reduction (reached through `EqPolynomial::evals`)
  miscompiles; default and x86-64-v3 targets are correct. Native CI for
  x86-64-v3 is tracked in #538. 64-bit projected-L2 tests do not run with
  AVX-512 code generation until the pin moves.
- **Performance figures.** The Base to Shifts columns are provisional until
  re-planned with deterministic cell bounds; the Filters to Rice width columns,
  for all three configurations and with the pool-exhaustion limit enforced, are
  pending; prove and verify times await measured runs of the end-to-end rows and
  the planner search. The Base and Filters column definitions are revised with
  the deterministic schedules, in which the Shifts and Filters schedules are
  byte-identical.
- **Every-level search time.** Under an every-level placement the planner
  search does not finish at the Performance configurations: a state after a
  projected-L2 level keys its memo entry by that level's exact witness bounds
  (`ProjectedSource`), so chains of projected-L2 levels share few entries, and
  the search runs past 70 CPU-minutes per family where the search without a
  placement plans the same rows in 18 to 269 s. The set's rows therefore
  replay fixed shapes, which the replay plans without a setup budget: the
  dense row's setup is 6.1 times the shipped row's and the one-hot row's 4
  times. A search that finishes would plan within the shipped setup
  (Parameters: placement).

## Documentation

Each document changes when the behaviour it describes ships; the Akita Book
describes shipped behaviour and does not cite the unpublished paper:

- `book/src/how/security.md`: Euclidean pricing of A, B and D; the lift.
- `book/src/how/proving/sumcheck-stages.md`, `book/src/how/verifying/stage2.md`:
  the term list and verifier checks.
- `book/src/foundations/gadget-decomposition.md`: per-segment radices; shifts
  and flip bits.
- `book/src/usage/feature-flags.md`: `projected-l2`.
- The certified-family table in `specs/selective-l2-fold-security-sizing.md`,
  `specs/sparse-challenge-stream.md` (including its D512 pool-exhaustion row,
  which reads "at least ≤ 1024"), `specs/transcript-grinding.md`.
- This spec's `Book-chapter`, once a Book chapter owns its contract.

## Execution

Tracking issue: #538. Seams are behaviour-preserving and byte-neutral and carry
an `Extension seam:` comment naming #538 and the projected-L2 extension they
prepare. They stay on `dev` and are not proposed to `main`, an exception to
`docs/branches.md` "Land seams on `main` first" that #538 records.

| Seam | Content |
|---|---|
| Relation geometry | Relation geometry without a digit-range plan; relation plan before ring-switch challenges |
| Witness read path | One read path (`RecursiveWitnessFlat::coeffs()`) and one coefficient bound (`CommittedGroupParams::witness_coeff_abs()`) for the recursive witness |
| Fold proof shape | `FoldProofShape`; fold payload lengths with one owner |
| Term list | Stage 2 as one typed term set per side, `RelationSumcheckTerms` in `akita-prover` (`backend/plans/relation.rs`) and in `akita-verifier` (`stages/stage2.rs`), over the terms both share in `akita-types`: `NormCheckTerms` with its `weights_at` (one variant, `DigitRange`, at Stage 1's final point), `ResponseNormTerm`, and `RelationSumcheckWeights` with the public accumulator `ω₀`. The compression binary term takes its equality point as data, Stage 1's final point on a digit-range level, so a projected-L2 level, which has no Stage 1, passes `τ_C` |
| Bound-to-price map | `SisKey`, `CommitMatrix<R>`, `collision_bound`, `SegmentBound`; `z_linf_cap` as a bound; its L2 arms (`SisKey::L2`, the `L2Squared` arm of `rounded_up_collision_bound`) come from shape and wire |
| Certificate table | Operator-norm certificate table, `collision_operator_bound` |
| Coefficient store | `WitnessCoeffs` with its one `Packed` variant, returned by `RecursiveWitnessFlat::coeffs()`; `CoeffView`, read access to one store's coefficients, and `CoeffKernel`, a computation with a path for every store, which `WitnessCoeffs::dispatch` runs with one match per call; the Stage-2 round-0 kernels and both first binds generic over `CoeffView`; coefficient packing fed from `CoeffView::rings`; engines with only a packed path read `WitnessCoeffs::packed()`; commitment, the fold, opening and evaluation view and `build_w_evals_compact` generic over `CoeffView`, which reads a store in blocks (`block_digits`, `decomposed_digits`, `read_range`) and builds one of its own kind (`store`); transfer encodes a store with one match on `WitnessCoeffs` |

Extension code on `dev`, behind `projected-l2` where it changes behaviour:
certificates at 256 and 512; exact accumulation of fold responses past `i32`;
filtered packing draws; symmetrized filtered draws (`FoldChallengeSymmetry`
with its trailer read and map in `akita-challenges`, selected by the packed
L2 branch of `GroupOpenPhaseParams::fold_challenge_family` whenever it draws
filtered); B and D dispatch at ring dimension 32 (References).

Extension steps, base `dev`, feature `projected-l2`:

| Step | Content | Tests | Needs |
|---|---|---|---|
| Shape and wire | `NormCheck::ProjectedL2`, appended stored forms (omitted when absent), appended site and protocol identifiers, proof fields, an image-only codec in `akita-projection` (`ProjectionResponse` carries a whole-vector `sum_sq_z` this design does not use) and an audit of that crate for the verifier no-panic contract, the deterministic-bound function (`X_j`, segment and response bounds), the stored `Z_acc` and `ẑ`'s radix (`response_log_basis`) and the caps the derived-response-cap check derives from them, the stored challenge-filter choice read by both branches of `fold_challenge_family`, which symmetrize a `Certified` draw, by `validate_schedule_challenge_hooks` and by the audit, the audit's projected-L2 steps (Audit rule): the shape derivation, `ẑ`'s radix with `δ` in place of the fold-pair range, with the size limits' `2^31 − 1` in place of the `2^16` kernel cap, the pin of a projected-L2 policy's `sis_l2_table_digest`, B's and D's keys and their prices on every projected-L2 level, for which it adds `SisKey::L2`, with its arm in `CommitMatrix::validate`, and fills the `L2Squared` arm of `rounded_up_collision_bound` with a parameter for the policy's `sis_l2_table_digest` beside the L∞ `table_digest` (Parameters: B and D at ring dimension 32), the rebuild of A on evaluation-trace levels, the rejection of a projected-L2 native root, and the Euclidean committed-group profile form (Architecture: commitment profile); every check of `FoldProofShape::derive` except the multi-chunk layout and the shift rules; engines return a typed unsupported error | round trip; existing artifacts and digests identical with the feature on; a coefficient-`L∞` profile's bytes pinned; Euclidean profiles with A, and with A and B, on Euclidean keys round-trip; a commitment whose B key differs from the row's in its collision bucket is refused; one rejection per check; the Audit rule's loads (Testing Strategy) other than the pool-exhaustion load and the filtered load at 256, with filtered loads at 64, on the `(31, 11)` shell, and at 128, where the certified family is the production shell and only `Γ` changes, in its place; a view written at version 3 exactly when a row needs it | fold proof shape, bound-to-price map |
| Verifier | The verifier checks and term evaluators | rejection tests | shape and wire, term list |
| CPU kernels | On `Packed` stores: `project_parts`, square sums, interval weights, streamed `Πᵀλ` | tables against verifier evaluators; new criterion group | shape and wire, term list |
| Prover and planner opt-in | Prover orchestration (fold attempts with image acceptance), the CPU backend's decomposition of `z` into `ẑ`, its relation-weight fold gadget and transfer's `ẑ` section reading `ẑ`'s digits through `CommittedGroupParams::fold_digits`, planner opt-in with the class checks (class price, Euclidean A class, table ceiling), the pool-exhaustion limit with its tables and generator, also run by the audit, the prover admission in the planner and the failure-target bound, the planner's filter choice for the target level and terminal (the byte comparison at evaluation-trace 64), the target level's end-to-end rows, golden rows | end-to-end, the `δ = 1` row ending in an `I32` terminal; proof size equals the shape; one rejection per schedule-level check; the Audit rule's pool-exhaustion load, its filtered load at 256 and its response-floor refusal; the end-to-end `Direct` row (Testing Strategy) | verifier, CPU kernels, 16-bit cells, terminal encoding |
| 16-bit cells | `WitnessCoeffs::I16`, the promoting writer, `I16` kernels (the direct first bind, `project_parts` and the square sums), the `I16` view's `CoeffView` implementation, block access included, through which the consumers generic over `CoeffView` (commitment, the fold, opening and evaluation view, and the Stage-2 input) read an `I16` store, `SuccessorEncoding::SignedI16`, `witness_coeff_abs()` for projected-L2 producers, the prover admission with its declared capacity, which leaves the Fp64 tensor packing (`TensorPack`) free to read `I16` cells; built with the prover and planner opt-in, because the target level is its first producer | Storage tests; code-size numbers; the Fp64 tensor-packing end-to-end row (Testing Strategy) | coefficient store, exact fold-response accumulation, shape and wire |
| 16-bit opening digits | Projected-L2 levels under a reduced-evaluation relation open at radices up to `2^15`: the prover admission's `ê` rule (Prover storage), `ê` in `i16` planes (`OpeningDigits`), D's exact 16-bit product, the promoting writer's `i16` sink, typed refusals on the readers of `i8` planes. To build: `i16` opening digits under the quotient-lift relation and coefficient packing, which a projected-L2 root needs, and planner search over opening radices past `2^8` | Opening digits past `2^8` and the end-to-end row at radix `2^10` (Testing Strategy) | 16-bit cells |
| Planner search | Radices, route choice, splitting; the search over B and D ring dimensions, 32 included, pricing Euclidean keys through the `L2Squared` arm of `rounded_up_collision_bound` that shape and wire fills (Parameters: B and D at ring dimension 32); the filter choice at every other projected-L2 level and terminal (the rank test for unpacked same-shell filters at 128, 256 and 512, and the byte comparison at evaluation-trace 64 beyond the target level); the shifted envelopes in the search; the projected-L2 schedule set's 64-bit row and its rows planned by the every-level search within the shipped setup, in place of the replayed 128-bit rows on `dev` (Architecture: schedule artifacts) | artifact drift; audit; a level that is not projected-L2 keeps its challenge family and bytes | prover and planner opt-in, 16-bit cells, packing levels, terminal encoding, shifts and flip bits, certificate table, ring-32 B and D dispatch |
| Packing levels | `validate_level_opening_execution` and the audit's root check accept an L2 A route on a packed group only on a projected-L2 level, in a `projected-l2` build; without the feature, the opening validator and `fold_challenge_family` refuse a projected-L2 level's packed group on an L2 A route as unsupported; the audit rebuilds A at the drawn family's `Γ` on every packed projected-L2 level, at the multi-chunk `cap_Z2` on a multi-chunk one (Audit rule); the multi-chunk-layout check, with its refusal of a shifted `ẑ`, `ê` or `t̂` on several chunks, and the response-norm check's multi-chunk form; the plane-indicator automaton for chunks whose response starts off a multiple of `δ·a` (Plane indicators); the `I16` coefficient-packing path (`seam_packing_partials` through `CoeffView`), so the prover admission keeps only the digit-range prover to packed cells; packed folds in the planner: a placed packed level, on one chunk or several, offers projected-L2 forms that draw the production family at the packing subring `s`, unfiltered and, where it has a certificate row, certified, with A on the Euclidean key of the level's `cap_Z2` at the drawn family's `Γ`, B and D re-keyed on their square-sum caps, and a form refused where its re-keyed B or D image exceeds the compression ladder's input (`compression_sources_supported`); a placed level plans on a raw or a compressed payload. To build: the planner's rank test for packed same-shell filters; optionally, per-level pools (Known Limitations) | rejection of an L2 A route at a packing fold or root that is not projected-L2, and of a packed projected-L2 level in a build without `projected-l2`; trusted loads of single-chunk packed levels at fold 2, at `s = d_A = 64` and at `s = 64` below `d_A = 128`, where A is priced at the drawn family's `Γ = 51`, and the second is refused with A at the `d_A` family's `κ₁ = 31`; a trusted load of a packed projected-L2 root, refused without its stored form; two-chunk levels under both routes: the multi-chunk `cap_Z2`, plane pieces of a chunk whose response starts off the plane period, accepted responses within every square-set cap and passing the response-norm check's multi-chunk form, its rejection of chunk sums whose roots overflow `cap_Z2`, and the rejection of a piece across two chunks and of a shifted two-chunk response, `ê` or `t̂`; a trusted load of a packed two-chunk level at fold 2, with A at the multi-chunk `cap_Z2` and refused at `Z_acc`; the accepted-response bound of a two-chunk level, `⌊√(2·Z_acc)⌋`, past the response carrier where one chunk's `⌊√Z_acc⌋` is within it; the plane indicator's automaton against the extension of its table, refusing a point without the plane bits; a trusted load of a certified packed level at fold 1 (`s = d_A = 128`), whose symmetrized draw prices A at the D128 certificate's `Γ = 13`, with A's table bucket and rank pinned, refused with A at the unfiltered `κ₁ = 31`, one rank above, or left at 13 on an unfiltered draw; end to end, a checked-in one-hot schedule's packed fold 1 made projected-L2 at its honest acceptance cap, on one chunk (`s = 128` on `d_A = 256`, four polynomials) and on two (`s = d_A = 64`), each matching its byte model, rejecting a wrong claim and pinned by a golden line; `I16` coefficient-packing partials equal to the packed store's at `i16::MIN` and `i16::MAX`, with whole and partial final rings; the `coefficient_packing` benchmark's `I16` row; planner forms at a compressed fold 1 that packs at `s = 128` on `d_A = 256`, drawn at 128 under both filters with A at the drawn family's `Γ`, and at `s = 64` unfiltered only; two-chunk forms with one response square set per chunk and A at the multi-chunk `cap_Z2`, the same under both fold policies; the refusal of the forms whose re-keyed B, eight slices at rank two, outgrows the compression ladder where the L∞ forms slice B eight ways at rank one; the dense schedule's required fold-2 level planned on a compressed payload, cheaper there than a raw one, and passing the audit (`a_required_projected_level_is_admitted_and_fits_the_prover`), and the dense planned end-to-end row's golden line pinned at that compressed fold 2; W2R3 planned with a `Direct` level at its compressed two-chunk packed fold 1, drawing the certified family at `s = 256`, whose wide witness its packed fold 2 reads, passing the audit, and refused by a prover whose coefficient-packing kernel takes packed cells only; end to end, that planned schedule proving a symmetrized packed draw, matching its byte model, rejecting a wrong claim and pinned by a golden line | prover and planner opt-in, filtered packing draws |
| Terminal encoding | `TerminalCoeffWidth` on `TailSegmentGroupLayout`, appended to the self-describing stored form and omitted when `I16`, carried in the binary form's `z_linf_cap` position as `I32Cells(x_term)`, with `TERMINAL_I32_CELL_LIMIT`; `TerminalResponsePolicyId::I32CellsSearchedRiceV1`, under which `l2_route_rice_encoding` fixes the searched Rice width and budget, which `TerminalResponseShape::derive` stores and the planner prices, and `l2_route_coeff_width` fixes the width at `X_term = min(⌊√cap_term⌋, β_∞)`, with `β_∞` from `FoldSchedule::terminal_response_beta_inf`, which `FoldSchedule::fix_terminal_coeff_width` stores at every planner site that assembles a schedule; `audit_terminal` checks all three against `FoldSchedule::terminal_coeff_width` and `l2_route_rice_encoding`, and `validate_terminal_coeff_width` bounds `x_term` by `⌊√cap_term⌋` per proof; the width-generic decoder (`decode_terminal_z_golomb_payload`) and the two-limb `i32` product (`akita-verifier/src/terminal/cells.rs`), dispatched on the schedule's width; prover terminal acceptance at the scheduled width; the terminal route-and-width check, in which `FoldSchedule::validate_structure` requires a terminal that reads a projected-L2 witness to take an L2 route with no `z_linf_cap`, and `audit_terminal` requires its stored cap to be `cap_term`, the fold attempt's `Z_acc`; and that terminal's A rebuild in `audit_terminal` at any fold level, through `l2_inner_matrix` at its draw's collision operator bound, from `cap_term`, over its one `Direct` shape (Audit rule). The terminal's challenge-filter choice on its one response group, in both stored forms and the descriptor, read through `TerminalFoldParams::fold_challenge_rule` by `TerminalFoldParams::fold_challenge_family`, which symmetrizes a `Certified` draw, by `validate_schedule_challenge_hooks`, by the audit's L2-terminal requirement at the drawn family's `Γ`, and by the planner, which offers the draws a projected-L2 level would at the terminal's ring dimension and keeps the cheaper | Terminal encoding unit tests; existing terminal bytes identical | shape and wire |
| Shifts and flip bits | The `ẑ` shift (`ProjectedShifts::response`): its linear sums (linear-sum and shift checks), the step-2 shift message, `ω₀`'s `ẑ` component `−T·μ_Z·ω_Z^rec(r)` (the consistency rows' structured weight and the `A` role's setup share), the shifted plane envelopes, `T_max` and the shifted `cap_Z2` from the stored `Z_acc`, the `ẑ` shift rules with the deferred-setup refusals (Known Limitations), the CPU prover's greedy choice of `T` and its digits of `z + T·1`. The compression flip bit (`ProjectedShifts::compression_flip`): its byte in the step-2 shift message after `T`, the flip component of `ω₀` and `ω₁` in `weights_at`, the CPU prover's choice of `f` and its flipped digits, and the refusal of a flip bit by compression witness patches. The top-carry shifts of `ê` and `t̂` at levels ≥ 1 (`ProjectedShifts::{opening, inner_image}`): the segment's envelope at its top digit's reach `max(⌈x_−/M⌉, ⌈x_+/M⌉)` and its top digit's cell bound `b/2 + 1`, `T_E` absorbed after the opening payload, `T_T` in the previous level's shift message after `T`, the `ê` and `t̂` components of `ω₀` in `weights_at`, the shift rules with the setup-scan refusals (Known Limitations), the CPU prover's greedy plane shift of `ê` at witness build, and of `t̂` in the B stage of the predecessor's commitment, whose `T_T` goes into the shift message, and again in the consuming witness build from the same rows, checked against the sent `T_T`, with their recomposed lanes in Stage 2, and the prover admission that keeps every shifted digit in the balanced range the CPU's B and D kernels read. Each shift and the flip bit under either relation mode and either opening method: the verifier's segment shares from its reduced structured evaluator and its packing evaluator (`CoefficientPackingWeights`), the reduced flip on the whole reduced compression weight, and the CPU prover's packed E events in the recomposed lanes, the packing opening on `ẑ`'s cells in `ẑ`'s `ω₀`, the recomposed `ê` and `t̂` weights under either mode, held on the shifted segments' cells alone (`RecomposedSegments`) and written in the relation's one scatter pass, the reduced flipped compression weights on the compression support alone (`ReducedCompressionRelationWeights::support_weights`), and the shift of packed `ê` digits. The carry-plane shifts of `ê` and `t̂`: the depth a shifted segment stores (`shifted_field_segment_digits`), one carry plane past the canonical depth exactly where a top-carry shift leaves the balanced range, its envelope `n·(δ'·u_b + 1)` and cell bound `b/2` (`FieldSegmentShiftForm`), the audit's shifted-level checks of digit ranges and canonical depths (Audit rule), and the CPU prover's plane shift at the stored depth, whose top plane ends in `{−1, 0, 1}`. The planner offers each projected-L2 form unshifted and with the shifts and flip bit its level admits, a shifted `ê` or `t̂` at its stored depth (Placement) | Shift tests | prover and planner opt-in |
| Projected root | Fold 0 in `ProjectedL2Placement`; the root's projected-L2 forms from its digit-range candidates through the recursive levels' construction, with B keyed over the width A's rank gives it; the prover admission of the fold reading the root's source; the guided search's lower bound for a projected-L2 candidate without a plan at the smallest successor (Parameters: placement) | a required one-hot projected root plans and passes the audit; end to end, planned dense and one-hot projected roots (Testing Strategy) | prover and planner opt-in, packing levels, ring-32 B and D dispatch |
| 32-bit cells | `I32` cells with an `i64` fold path, `SuccessorEncoding::SignedI32`; the prover admission's cell bound raised to `2^31 − 1` | Storage tests at `I32` | 16-bit cells; only for a schedule whose deterministic cell bound exceeds `2^15 − 1` |

Owners of the optional features (Performance):

| Feature | Owner |
|---|---|
| Storage (Prover storage) | exact fold-response accumulation and coefficient store; shape and wire (deterministic bounds); 16-bit cells (`I16` cells, projection and square sums, prover admission, `I16` tensor packing for Fp64); packing levels (`I16` coefficient packing); 32-bit cells |
| Terminal width | terminal encoding |
| Shifts and flip bits | shifts and flip bits |
| Selective filtering | certificates at 256 and 512, filtered packing draws, symmetrized filtered draws; shape and wire (stored choice, `fold_challenge_family`, catalog admission of levels, filter-certificate check); terminal encoding (terminal's choice and its catalog admission); prover and planner opt-in (pool-exhaustion limit; the planner choice at the target level and terminal); packing levels (per-level gate; the packed rank test); planner search (the planner choice everywhere else, with the unpacked rank test at 128, 256 and 512) |
| B and D at ring dimension 32 | ring-32 B and D dispatch; shape and wire (Euclidean B and D pricing, the `L2Squared` arm); planner search (the search at 32) |
| Searched Rice width | terminal encoding (shape, validation and the planner's pricing through `TerminalResponseShape::derive`) |

**Target level.** Clear; `fp128::Field`; one recursive fold of an `fp128_dense`
row at fold index 3 or 4 (ring dimension 64, one claim, one chunk, one group,
raw payload, `ReducedEvaluation`, no integer quotient rows), re-planned under
the opt-in planner policy; `δ = 1`, route (a): one square set on `I_Z`, no
planes, no shift and no response-norm sumcheck. Response cells are about
8σ ≈ 1.5k (about 11 bits), so the target level is the first producer of `I16`
cells: its next witness is stored `I16`, with deterministic bound
`min(β_∞, ⌊√Z_acc⌋) ≤ 2^15 − 1`, and in the target shape it is folded
next by the terminal or by another projected-L2 level, never by a Stage-1
digit-range prover. This is the target shape. The planner search of `projected_l2_study`
makes the same choice on this profile: every fp128 schedule with storage
decoupled from completeness folds its first raw-payload level (ring dimension 64
or 128) at `δ = 1`, with deterministic cell bounds from 12,567 to 23,400 on the
provisional Storage to Shifts schedules, and nearly every compressed level at
`δ ≥ 2` (route (b)). The schedule ends in a terminal under the terminal
route-and-width and Rice-width checks whose bound `X_term` is far above `i16`
after a `δ = 1` level (269,427 and 274,001 on the provisional dense and one-hot
Terminal-width schedules, whose last level is a 128-bit raw-payload `δ = 1`
level at ring dimension 64), so the `δ = 1` row needs the `I32` terminal. A
terminal at the level that reads a projected-L2 witness draws the production
family unfiltered at `cap_term`, the fold attempt's `Z_acc` from the
projected-L2 level's caps (Protocol: terminal response encoding); under
`I16CellsScaleRiceV1` the terminal route-and-width check refuses it when its
`X_term` exceeds `2^15 − 1`. The planner prices it against a recursive
digit-range fold at that level and keeps the cheaper suffix. That fold commits
the witness as its source, and its Stage-1 range proof covers only the witness
it emits, so prover admission allows it. The second end-to-end row runs
route (b) at `δ = 2` on the same level, with `Packed` cells; its terminal width
is the one the terminal route-and-width check derives. A keeps
`InnerCommitSecurityRoute::L2`, and the level draws the (31, 11) filter,
symmetrized, where the filter choice's byte comparison selects it, as at every
evaluation-trace level at 64 of the fp128 dense Filters schedule. At every
other level the planner chooses routes (Parameters: route choice per level).

## References

- Akita paper, ePrint 2026/1983: §3.2, Lemma 4.2, Lemma 4.3, Lemma 6.4,
  Prop. 6.5, Lemma 7.1, Lemmas 10.1–10.2, Thm 10.9, Cor. 10.10, Cor. 10.11,
  Lemma 10.14, Def. 10.16, Def. 10.22, Remark 10.24, eqs. 165–167,
  Cor. 10.26 (eq. 179), Thm 10.31, Cor. 10.35, Thm 10.40, Remark 10.41,
  Prop. 10.44, Thms 10.45–10.46, eqs. 194 and 195, Thm 11.2, Thm H.1,
  Lemma K.7.
- Lyubashevsky and Seiler, "Short, invertible elements in partially splitting
  cyclotomic rings", Eurocrypt 2018: Cor. 1.2.
- Whiteout, ePrint 2026/3534: Thm 2.10, §4.4, Appendix B (Lemma B.1).
- Aerie, ePrint 2026/2501: Thm 5.1, Lemma A.6.
- Greyhound, ePrint 2024/1293: Lemma 2.11.
- Specs: `projected-l2-norm-check-proofs.md` (proofs of the Security claims),
  `external-setup-accumulation.md`, `selective-l2-fold-security-sizing.md`,
  `role-native-projected-digit-layout.md`, `fold-linf-rejection.md`,
  `transcript-grinding.md`, `grinding-nonce-encoding.md`,
  `sparse-challenge-stream.md`, `large-digit-ntt-infrastructure.md`,
  `subring-coefficient-packing.md`.
- Docs: `docs/branches.md`, `docs/verifier-contract.md`,
  `docs/crt-ntt-capacity-profile.md`.
- Planner study: `crates/akita-planner/examples/projected_l2_study` on branch
  `quang/projected-l2-study-v2` (Performance).
- Tracking issue: #538.
- Pull requests: #542 (this spec); seams #539 (relation geometry), #540 (witness
  read path), #545 and #549 (fold proof shape), #541 (bound-to-price map), #543
  (certificate table), #554 (term list), and #561 and #565 (coefficient store);
  shape and wire #564 and verifier #566; extension
  code #544 (certificates at 256 and 512), #546 (typed refusal of fold responses
  past `i32`), #551 (exact accumulation of fold responses past `i32`), #548
  (filtered packing draws), #555 (symmetrized filtered draws), #552 (B and D
  dispatch at ring dimension 32), #557 (terminal cell width and searched Rice
  width) and #562 (the `β_∞` term of the terminal width and its binary stored
  form); #556 and #560 (the proofs of this spec's security claims,
  `specs/projected-l2-norm-check-proofs.md`); #537 (native CI for x86-64-v3);
  a16z/jolt#2658 (the AVX-512 fix that `dev`'s Jolt pin lacks).
