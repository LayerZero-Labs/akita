# Spec: Projected-L2 shortness for fold levels

| Field         | Value                          |
|---------------|--------------------------------|
| Author(s)     | @quangvdao, Claude             |
| Created       | 2026-12-25                     |
| Status        | proposed                       |
| PR            |                                |
| Supersedes    |                                |
| Superseded-by |                                |
| Book-chapter  |                                |

## Summary

Every fold level proves that the next witness is short by a digit-range proof
over all of its cells. That proof fixes one small digit basis (4 to 64) for
every role, which is why a 128-bit dense root carries 43 digits per inner image
and 72 cells per source ring coefficient of the fold response. The security
argument does not need per-cell ranges. It needs a norm bound on three objects:
the un-decomposed fold response `z` (inner matrix A), the inner-image digits
`t̂` (outer matrix B), and the opening-value digits `ê` (opening matrix D).

This spec adds an opt-in per-level mode, **projected L2**, that proves exactly
those three bounds as exact squared Euclidean norms and replaces the digit
range proof by one clear structured projection of the committed table, which
supplies the integer lift the exact sums need. Digit bases become per-role
choices with no protocol ceiling.

## Intent

### Goal

Let a schedule select, per fold level, a shortness mode in which the verifier
checks `‖z‖² ≤ C_Z`, `‖t̂‖² ≤ C_T`, `‖ê‖² ≤ C_E` over the integers and runs no
digit-range proof.

Surfaces:

- `akita-params`: a level shortness mode; Euclidean routes for the outer and
  opening matrices; per-role digit bases; the projection plan of each projected
  object as part of the level parameters.
- `akita-types`, `akita-transcript`: appended proof variants and labels for the
  projection images, the three norm claims, and the response-norm sumcheck.
- `akita-prover`, `akita-cpu-backend`, `akita-verifier`: the two-stage sumcheck
  below.
- `akita-config`, `akita-schedules`, `akita-planner`: selection through
  `CommitmentConfig` and `PlannerPolicy`, and the search over per-role bases.

### Protocol

Notation: `W = [ẑ | ê | t̂ | quotient digits | compression digits | alignment | pad]`
is the next witness; `Z = G ẑ` is the chunk-aggregated fold response of each
group; `χ_E`, `χ_T`, `χ_bin` are the indicator tables of the `ê`, `t̂` and
compression segments.

1. Unchanged: fold challenges, response, witness construction, and the binding
   of the successor commitment.
2. The transcript yields a 256-bit seed per projected object, after the binding.
3. The prover sends, in the clear, the projection image `y_W = Π_W · W`, the
   image `y_Z = Π_Z · Z` when `z` is decomposed, and the integers `S_Z`, `S_E`,
   `S_T`. The verifier reads each as a canonical integer, checks
   `S_Z ≤ C_Z`, `S_E ≤ C_E`, `S_T ≤ C_T`, and checks each image against its
   plan (`ProjectionResponse::verify`).
4. Ring-switch challenges, as today.
5. **Response norm.** A degree-2 sumcheck over the `Z` domain proves
   `S_Z + ⟨λ_Z, y_Z⟩ = Σ_u Z(u) · (Z(u) + (Π_Zᵀ λ_Z)(u))` and ends with one
   claim `Z̃(r_A)`. The verifier evaluates `(Π_Zᵀ λ_Z)(r_A)` with
   `eval_transpose_at_point`.
6. **Relations.** One degree-3 sumcheck over the `W` domain proves the
   existing relation, opening and compression terms, and in addition:

   ```text
   η · W · K_virt(·; r_A)                    Z̃(r_A) through the ẑ cells
   ρ_E · χ_E · W²  +  ρ_T · χ_T · W²         exact ‖ê‖² and ‖t̂‖²
   ρ_bin · χ_bin · W · (W + 1)               compression digits in {−1, 0}
   ρ_Π · W · (Π_Wᵀ λ_W)                      projection of the committed table
   ```

   The input claim adds `ρ_E·S_E + ρ_T·S_T + ρ_Π·⟨λ_W, y_W⟩`. The output is the
   single evaluation `W̃(r_B)`, as today.
7. The setup sumcheck and the terminal level are unchanged.

When `z` has one digit and one chunk, `Z` is a segment of `W`: step 5 and
`y_Z` are omitted and `‖z‖²` is a third square term in step 6.

### Invariants

- **No selection, no change.** With no level in the new mode, commitments,
  proofs and transcripts are byte-identical to the base (`docs/branches.md`,
  rules 1 and 2). Guarded by `akita-pcs/tests/golden_proof_digests.rs` and the
  schedule-artifact check.
- **Selection is by schedule, never by the `dev-protocol` feature.** Dovetail
  enables that feature and must not change.
- **Serialized enums append.** New route and proof variants come last.
- **Integer lift.** Each exact sum is an identity over the integers because
  the projected object's centered lift has squared norm below `Q < q`
  (Whiteout Theorem 2.10). The plan is selected with the honest cap
  `H ≥ ‖object‖²` for the whole projected table, padding and quotient digits
  included.
- **Order.** Every projected object is bound before its seed is derived.
- **Recomposition.** With `z` decomposed, `‖z‖²` is certified by `Π_Z` on the
  virtual `Z`, not by a bound on the digits.
- **Pricing.** Squared collision bounds are `64·Γ²·C_Z` for A (Γ the enforced
  challenge operator-norm bound), `4·C_T` for B and `4·C_E` for D. A commitment
  formed at one level and scanned under this mode at a later level is priced
  for the Euclidean radius when it is formed.
- **No bound on `ẑ` or quotient digits** is claimed or used.

### Non-Goals

- Zero-knowledge (masked) folds. They need masked projections and a slack
  witness and get their own spec.
- The 32-bit field.
- Changing the terminal level, the setup sumcheck, or the binary root.
- Removing the existing L∞ and selective-L2 routes.

## Evaluation

### Acceptance Criteria

- [ ] A hand-built 128-bit schedule with one recursive level in the new mode
      proves and verifies end to end.
- [ ] The verifier rejects: a norm claim above its cap; a tampered projection
      image; a witness whose field-level square sum matches only after
      reduction mod q; a compression cell outside `{−1, 0}`.
- [ ] Golden digests and every existing schedule artifact are unchanged.
- [ ] `estimate_schedule_security` prices every occurrence of a schedule that
      selects the mode, B and D included.
- [ ] The planner emits a 128-bit dense and a one-hot schedule that select the
      mode and beat the current catalog row on total next-witness cells.

### Testing Strategy

Existing suites must pass unchanged. New tests: the end-to-end and rejection
cases above in `akita-pcs/tests`; exact-integer tests of the square-sum and
projection terms against `akita_projection::project_and_l2_sq_i32`; a
transcript-shape test for the new level layout; proof-size layout tests.

### Performance

The table below came from a first, coarse offline model that has been removed
(wrong lift constraints, wrong one-hot source norm, no calibration). It is
superseded by the calibrated study
`cargo run --release -p akita-planner --features catalog-security --example projected_l2_study`,
whose full run is still pending; treat the "Model, new mode" column as stale.
First calibrated result: 128-bit dense 2^26, heuristic caps, today's cell
widths, 63,979 B against 77,707 B.

| Case | Catalog today | Model, new mode |
|---|---|---|
| 128-bit dense, 2^26 | 77,707 B; 36.2M next-witness cells over 6 folds; root 31.0M | about 72–73 kB; 5.3–5.5M cells; root 3.5M |
| 128-bit one-hot, 2^30 | 76,321 B; about 26M cells; root 21.2M | about 69–70 kB; 6.2–8.0M cells; root 4.8M |
| 64-bit dense, 2^26 | 75,062 B; 25.7M cells | no schedule with today's 16-bit root digits (lift budget); 64–66 kB only with 4-bit root digits |

Expected direction: next-witness cells fall four- to seven-fold; each level
runs one or two sumchecks of degree at most 3 in place of up to four of degree
up to 5; proof bytes fall by under 10%, because the terminal level is about
70% of the proof and does not change; the verifier adds one projection
contraction per projected object (7–11 per proof in the model).

## Design

### Architecture

- The projection is `akita-projection` (plan, forward projection, slab and
  point transpose evaluation). The prover streams `Πᵀλ` in slabs and never
  materialises it over the whole domain.
- Stage 1 of a level in this mode is the response-norm sumcheck or is empty.
  Stage 2 gains the four terms above and loses the range-image binding.
- The level's shortness mode lives beside `InnerCommitSecurityRoute`; outer
  and opening matrices gain a Euclidean route keyed by `SisL2TableKey`.
- The Euclidean table stops at ring dimension 512 and bucket `2^84`. The
  model's dense root sits at `2^78` with ring dimension 256, so the planner
  works close to the ceiling and larger roots need more cells.

### Security obligations

1. Replace the no-wrap premise of the integer-norm lemma (Akita paper
   Lemma 10.42) by the projection theorem.
2. Enter the projection failure probability into the soundness budget, and
   decide whether it is multiplied by the query bound or handled by the
   bad-seed-fraction argument (Aerie Lemma C.2).
3. Show the extracted witness is independent of the projection coins.
4. Derive Euclidean collision bounds for B and D (Greyhound Lemma 2.11 has the
   form) and for frozen commitments (Remark 10.24).
5. Extend the Euclidean route to the root, to several groups, to setup groups
   and to chunked responses.
6. Completeness: `E‖c·s‖² = E‖c‖²·‖s‖²` for the filtered challenge families,
   then Markov with nonce retry; deterministic caps `len·(b/2)²` for `t̂`, `ê`.

### Projection certificates

Only the two 160-output plans are certified by a published bound (about
`2^-143`). The five 64-bit fallback plans reach `2^-75` to `2^-124` under that
bound at their pinned constants and must be re-pinned, or the clipped-energy
bound they were generated from must be proved, before a schedule may select
them.

### Alternatives Considered

- **One projection of `W` only.** Sound when
  `(b^{2δ}−1)/(b²−1)·Σα²·(Q_W−1) < q`, but lossy, and it fails on the 64-bit
  field for more than one digit. Kept as a planner option on the 128-bit field.
- **Keep the range proof and add square terms** (today's selective L2). Keeps
  the basis ceiling, which is the cost this spec removes.
- **Dense one-layer projections** (the September design). Superseded by the
  structured projection.

## Documentation

`book/src/how/security.md`, `book/src/how/verifying/stage1.md` and `stage2.md`,
`book/src/foundations/gadget-decomposition.md`, and `docs/branches.md`
(extension list) when the mode ships.

## Execution

1. Protocol core: clear, 128-bit, one recursive evaluation-trace level, one
   group, one chunk.
2. Parameters and planner: per-role bases, whole `z`, mixed-width storage,
   energy propagation, completeness policy, cost model with verifier work.
3. Coverage: chunked and multi-group responses, precommitted and setup groups,
   packing and quotient lift (the root fold), frozen-commitment pricing.
4. 64-bit field: per-plane or segmented projections, extension-field
   challenges.
5. Masked folds (separate spec).

## References

- Akita, ePrint 2026/1983: Def. 10.22, Lemma 10.23, Cor. 10.35, Lemma 10.42,
  Remark 10.24, App. K.
- Whiteout, ePrint 2026/3534: Theorem 2.10, §4.4, Appendix C.
- Aerie, ePrint 2026/2501; FastBool, ePrint 2026/3264.
- `specs/selective-l2-fold-security-sizing.md`,
  `specs/role-native-projected-digit-layout.md`.
