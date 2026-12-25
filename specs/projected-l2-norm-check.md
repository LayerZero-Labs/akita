# Spec: Projected L2 Norm Check

| Field         | Value |
|---------------|-------|
| Author(s)     | @quangvdao, Claude |
| Created       | 2026-12-25 |
| Revised       | 2026-12-25 |
| Status        | proposed |
| PR            | |
| Supersedes    | The first draft of this file (branch `quang/serene-planck-fyxx8a`): its projection policy, two-stage claim, completeness section and performance table |
| Superseded-by | |
| Book-chapter  | |

The key words **MUST**, **MUST NOT**, **SHOULD**, **SHOULD NOT** and **MAY** are
to be interpreted as described in BCP 14 (RFC 2119, RFC 8174) when, and only
when, they appear in all capitals.

## Summary

Every nonterminal fold proves that its next witness is short with a digit-range
proof (L∞). The range proof forces small digits, so witnesses are long, and
it adds a Stage-1 sumcheck whose degree grows with the digit alphabet. The *projected L2 norm check* replaces it, per
level, with one structured random projection of the short part of the next
witness and exact squared-norm terms in the existing degree-3 relation
sumcheck. The projection supplies an integer lift: once its image is short,
every sum of squares that the sumcheck proves modulo `q` holds over the
integers. A, B and D are then priced by Euclidean collision bounds, and each
witness segment gets its own power-of-two radix chosen from its norm cap. The
mode is selected by the schedule, compiled only under the off-by-default Cargo
feature `projected-l2`, and leaves every existing configuration byte-identical.

## Intent

### Goal

Add `NormCheck::ProjectedL2` to the per-level `FoldProofShape`: a level with it
proves `SegmentBound::L2Squared` for response, opening and inner-image digits,
`NegativeBinary` for compression digits and nothing for quotient digits, bounds
the un-hatted response by one `ResponseNorm` route, and is priced by
`collision_bound`.

### Invariants

1. **Byte identity.** With no projected-L2 level selected, setup, commitment,
   proof and transcript bytes equal `main` at the merge base, with
   `projected-l2` off and on (`docs/branches.md` rules 1 and 2). Protected by
   `crates/akita-pcs/tests/golden_proof_digests.rs` and schedule-artifact
   drift. No existing artifact changes (rule 6). `main` fails to decode every
   new stored form and proof field, so rule 4 holds.
2. **Selection.** Only a schedule selects the mode. Enabling the feature
   selects nothing (rule 3). The mode never reads `dev-protocol`. A planner
   policy field added for the mode is absorbed into the policy digest only when
   it is not the default.
3. **Append-only.** New `GrindingSite`, `SumcheckProtocol`, stored-form and
   proof variants are appended. Data variants (`NormCheck::ProjectedL2`,
   `SegmentBound::L2Squared`, `SisKey::L2`) are not feature-gated; engines are.
4. **Lift budget.** For each projected part `j`,
   `ProjectionPlan::select_for_modulus(q, ν, H_j, A_j, a_j)` succeeds when the
   schedule is validated; this certifies `Q_j < q`. Every square set lies in
   one part.
5. **Order.** Every projected cell is bound by the successor commitment before
   its seed is drawn. Images and sums are absorbed before `λ`. Every prover
   integer is absorbed before any challenge that depends on it.
6. **Typed rejection.** Every verifier check below is a release check with a
   typed error. Verifier-reachable code, `akita-projection` included, follows
   `docs/verifier-contract.md`.
7. **One owner per formula.** Caps and collision norms: `akita-params`
   (`FoldProofShape`, `collision_bound`). Term weights at a point:
   `akita-types` (`RelationSumcheckTerms::weights_at`). Image acceptance and
   transpose evaluation: `akita-projection`.

### Non-Goals

- Masked (zero-knowledge) folds and four-square slack: they get their own spec.
  `FoldProofShape` derivation rejects a projected-L2 level on a masked channel,
  as the selective-L2 prefix does.
- The terminal level and its `i16` response wire.
- Changes to existing schedules, to the selective-L2 route, or to A's stored
  route. Moving A's cap into the new shape changes bytes and waits for a
  `dev-protocol` change.
- Non-power-of-two radices; a third storage width; the Metal backend; Jolt
  integration.

## Evaluation

### Acceptance Criteria

- [ ] Golden proof digests and schedule artifacts are unchanged with
      `projected-l2` off and on; transcript-state comparison against `main`
      recorded in each PR that touches `main` files.
- [ ] A build with `projected-l2` on and only existing schedules produces no
      projected-L2 level.
- [ ] The first-slice end-to-end test proves and verifies; its proof length
      equals `FoldProofShape::proof_bytes()`; one new golden digest row.
- [ ] Each verifier check V1–V7 has a rejection test (Testing Strategy).
- [ ] Prover weight tables equal the verifier evaluators at a random point
      (interval indicator, plane indicator, `Πᵀλ`).
- [ ] `FoldProofShape::derive` rejects, with typed errors: a failed lift
      budget; `ν` outside `10..=26`; a collision above the Euclidean table
      ceiling; a key whose norm kind disagrees with its segment bound; a price
      below `collision_bound`; a frozen commitment whose B key does not cover
      the opening level's radius; a masked channel.
- [ ] Guardrails hold for existing configurations (Architecture).
- [ ] The Performance table is filled from the rebuilt study and measured runs.

### Testing Strategy

- **Bytes:** golden digests, `scripts/generate-schedule-artifacts.sh` and
  `scripts/check-external-schedule-artifacts.sh`, with the feature off and on.
- **Rejection (E2, E4):** altered image coordinate; image coordinate above
  `m_j`; output-group sum above `C_j`; noncanonical or truncated image
  encoding; square sum above its cap; square sum altered within its cap (fails
  Stage 2); wrong segment interval; route-(b) bound above `cap_Z2`; linear sum
  violating V4; shift above `T_max`; compression cell outside `{−1, 0}` (needs
  a compressed level, so after the first slice).
- **Algebraic properties:** prover tables against the verifier evaluators at a
  random point; image-only codec round trip; Lemma L's interval checks at their
  boundaries.
- **Verifier contract:** decoders of the new fields under the existing fuzz and
  proptest harnesses.
- **End to end (E4):** built from the structure of
  `crates/akita-pcs/tests/q128_offset275_e2e.rs` but over `fp128::Field`
  (`Prime128Offset275` cannot use the projection), with a planned schedule
  whose target level is switched to projected L2.
- **Planner (E6):** artifact drift for the new artifacts; audit through
  `collision_bound`.

### Performance

**PLACEHOLDER.** Filled from the rebuilt parameter study (running) and from E4
and E6 measurements. No figure from the first study may be quoted.

| Configuration | Proof bytes (today → projected L2) | Next-witness cells | Prove time | Verify time |
|---|---|---|---|---|
| `fp128_dense`, first-slice level | TBD | TBD | TBD | TBD |
| 128-bit dense, 2^26 | TBD | TBD | TBD | TBD |
| 128-bit one-hot, 2^30 | TBD | TBD | TBD | TBD |
| 64-bit dense, 2^26 | TBD | TBD | TBD | TBD |

Expected direction: fewer, wider witness cells and at most degree-3 sumchecks
per level; proof size near neutral (the terminal level does not change). Each
projected part costs the verifier one transpose evaluation (measured
0.26–0.87 ms per evaluation for domains 2^12–2^22 on a 4-core x86 machine at
the 128-bit field) and the proof one packed image (403–909 bytes over the same
domains).

## Design

### Notation

- Fold level with field `F_q`, `q` prime, challenge field `E ⊇ F_q`.
- Next witness `W : {0,1}^ν → F_q`, `ν` the Stage-2 variable count. `W̄_i ∈
  (−q/2, q/2)` is the centered lift. For an index set `I`: `χ_I` its indicator,
  `χ̃_I` its multilinear extension, `‖W_I‖² := Σ_{i∈I} W̄_i²` over Z.
- Segments, from `WitnessLayout`: `I_Z` response digits `ẑ`, `I_E` opening
  digits `ê`, `I_T` inner-image digits `t̂`, `I_R` quotient digits, `I_C`
  compression digits; the rest is alignment and padding.
- Response: `N` coefficients, `δ` fold digits of radix `B = 2^β`. Plane `k`,
  `I_{Z,k} ⊂ I_Z`, holds the cells with fold digit `k`; planes interleave per
  ring element (stride `a`, the response ring dimension; `z_coefficient_index`).
  `ẑ_k ∈ Z^N` is the centered plane, `z := Σ_k B^k ẑ_k − T·1 ∈ Z^N` the
  recomposed response (`T = 0` without a shift). `M := B^{δ−1}`, `H_low :=
  (B/2)(M−1)/(B−1)`.
- Parts: disjoint `P_1, …, P_k` with `∪ P_j = I_Z ∪ I_E ∪ I_T` (normally
  `k = 1`); `w_j := χ_{P_j} ⊙ W̄ ∈ Z^{2^ν}`.
- Plan `j`: `ProjectionPlan::select_for_modulus(q, ν, H_j, A_j, a_j)`, with
  `H_j` the honest cap on `‖w_j‖²`, `A_j ≤ 2^31` the honest bound on a cell of
  `P_j`, `a_j` the honest abort bits. It fixes the output groups, `C_j`
  (`c_z_cap`), `m_j = ⌊√C_j⌋` (`m_cap`), `Q_j` (`q_z_upper`) and `m` outputs
  (160 in the certified shapes).
- Square sets `Σ`: index sets whose exact squared norm is proved, each inside
  one part `j(σ)`, with caps `cap_σ`; chosen by the route (below) and refined
  into sub-intervals by the planner when it splits a segment across parts.
- Challenges: `κ₁`, `κ₂` are the ℓ1 and ℓ2 norms of a fold challenge; `Γ` is
  `FoldChallengeFamily::collision_operator_bound` (the certified operator-norm
  threshold, or `κ₁` without a certificate).

### Protocol: messages and transcript order

Today a nonterminal level runs: fold response and challenges, next-witness
binding, `RingSwitchAlpha`, `Tau0Point`, `Tau1Point`, Stage 1 (digit range,
optionally fused with the physical-L2 engine), `CompressionBinary`,
`Stage2Batch`, Stage 2, Stage 3. A projected-L2 level runs:

| Step | Message | From | Encoding and site |
|---|---|---|---|
| 1 | Fold response, fold challenges, next-witness binding | as today | Fold-response acceptance changes (Completeness, C2) |
| 2 | Shift `T`, only if the shape has one | P | signed, fixed width; absorbed |
| 3 | Seeds `s_1, …, s_k` | V | `k` 32-byte squeezes at one new site; no proof of work |
| 4 | Images `y_1, …, y_k`; square sums `S_σ`, `σ ∈ Σ`; linear sums (shift only) | P | one absorbed message; images in the plan's packed encoding without its sum field (O-4); `S_σ` unsigned and linear sums signed, fixed widths derived from their caps |
| 5 | `λ_j ∈ E^m`, `j = 1..k` | V | one new site, `k·m` independent field challenges |
| 6 | Ring switch: `α`, `τ_C` (compressed levels only), `τ₁` | V | existing sites; there is no Stage-1 point (O-3) |
| 7 | Route (c) only: physical-L2 engine | P, V | existing `L2SubclaimBatch`, `L2NormMerge`, `SumcheckProtocol::PhysicalL2` rounds, `L2VirtualBatch`, run without a range leaf (O-10) |
| 8 | Batching: `CompressionBinary`, `Stage2Batch`, and `ρ_σ`, `ρ_{Π,j}`, `ρ_{L,k}` | V | existing sites plus one new site |
| 9 | Stage 2, `ν` rounds of degree 3; `W̃(r)` | P | existing protocol id |
| 10 | Stage 3 | | unchanged |

Stage 1 and its range-image claim are absent. Site names and identifiers are
fixed in E1 and reserved jointly with the zero-knowledge branch `whiteout/e2e`
(O-12). The new clear messages refuse a masked channel.

### Protocol: relation-sumcheck terms

Stage 2 proves, in the two-accumulator form of `RelationSumcheckTerms`,

```text
Σ_{x ∈ {0,1}^ν}  L(x)·W̃(x) + Q(x)·W̃(x)·(W̃(x) + 1)  =  c_in .
```

Removed: the range-image term `batching·eq(stage1_point, ·)` and its claim.
The compression binary weight, which today uses `eq(stage1_point, ·)` restricted
to the compression support (`evaluate_compression_oracle`), uses
`eq(τ_C, ·)` instead. Unchanged: relation, packing, trace, virtual-opening and
compression-relation weights in `L`. Added
(`ShortnessTerms::ProjectedL2 { squares, projection }`):

| Term | `L(x)` gains | `Q(x)` gains | `c_in` gains |
|---|---|---|---|
| square of `σ` | `−ρ_σ·χ̃_σ(x)` | `ρ_σ·χ̃_σ(x)` | `ρ_σ·S_σ` |
| projection `j` | `ρ_{Π,j}·χ̃_{P_j}(x)·ṽ_j(x)`, with `v_j := Π_jᵀλ_j` on `{0,1}^ν` | | `ρ_{Π,j}·⟨λ_j, y_j⟩` |
| linear sum `k` (shift) | `ρ_{L,k}·χ̃_{Z,k}(x)` | | `ρ_{L,k}·L_k` |
| compression | | `ρ_C·eq(τ_C, x)·χ̃_{I_C}(x)` | `0` |
| response virtualization (route (c)) | existing L2 virtual weights at the engine's point | | engine's virtual claims, batched |

Integers enter `c_in` through their canonical embedding in `F_q`. Each plan is
sampled over the full `ν`-variable domain and applied to the zero-extended
`w_j`, so `Σ_x χ_{P_j}(x)·v_j(x)·W(x) ≡ ⟨λ_j, Π_j w_j⟩ (mod q)`. The projection
term is a product of three multilinear functions; the round polynomial stays
degree 3. Merging `χ_{P_j}·v_j` into one multilinear table would change the
polynomial and is not allowed.

Final check, at the Stage-2 point `r` with claimed `w = W̃(r)`: the last round
claim equals `L(r)·w + Q(r)·w·(w + 1)`, where `weights_at(r)` evaluates

- intervals: `χ̃_{[a,b)}(r) = prefix(r, b) − prefix(r, a)` with
  `EqPolynomial::prefix_sum`; unions add;
- planes: `χ̃_{Z,k}(r) = χ̃_{I_Z}(r)·eq(k, r_mid)`, where `r_mid` are the
  `log₂ δ` variables above the low `log₂ a`. Valid when `δ` is a power of two
  and `I_Z` starts at a multiple of `δ·a` and has length a multiple of `δ·a`
  (true for one group and one chunk); other layouts are O-9;
- `ṽ_j(r) = eval_transpose_at_point(plan_j, s_j, λ_j, r)`, which requires
  `r.len() = ν`;
- `eq(τ_C, r)·χ̃_{I_C}(r)` with `evaluate_restricted_equality_at_point`.

### Protocol: verifier checks

Integer arithmetic is exact. Schedule validation keeps every intermediate below
2^127 (in particular `N·cap_Z2` and `N·cap_σ`); the verifier still uses checked
arithmetic and turns overflow into rejection.

- **V1 Decoding.** Each new field has the width `FoldProofShape` gives it;
  noncanonical encodings and trailing bytes reject.
- **V2 Image.** For each `j`: `y_j` has `m` coordinates, `|y_{j,i}| ≤ m_j`, and
  each output group has `Σ y² ≤ C_j` (the predicate of
  `ProjectionResponse::verify` without its whole-vector sum clause).
- **V3 Square sums.** `0 ≤ S_σ ≤ cap_σ`.
- **V4 Linear sums.** `L_k² ≤ N·S_k`, with `S_k` the plane's square sum
  (route (b)) or its Gram diagonal `p_kk` (route (c)).
- **V5 Shift.** `|T| ≤ T_max`.
- **V6 Response norm.**
  - Route (a), `δ = 1`: `S_{Z,0} ≤ cap_Z2`.
  - Route (b), unshifted: `U := Σ_k B^k·⌈√S_k⌉`; require `U² ≤ cap_Z2`.
    Shifted: `U := Σ_k B^k·⌈√(N·S_k − L_k²)⌉`, `D := Σ_k B^k·L_k − T·N`;
    require `U² + D² ≤ N·cap_Z2`.
  - Route (c): every integer the engine claims is an inner product of two
    sub-vectors of `w_{j(Z)}`; require diagonal claims in `[0, Q_j)` and
    off-diagonal claims in `(−Q_j/2, Q_j/2)`. Recompute over Z
    `S_Z := Σ_{k,l} B^{k+l}·p_{kl}` (shifted: `− 2T·Σ_k B^k L_k + T²·N`), which
    may exceed `q`; require `0 ≤ S_Z ≤ cap_Z2`.
- **V7 Stage 2.** The final identity above; `w` then feeds Stage 3 as today.

### Protocol: response-norm routes

| Route | `ResponseNorm` | `δ` | Square sets on `I_Z` | Extra protocol | Enforced `cap_Z2` | Honest bound on the verified quantity |
|---|---|---|---|---|---|---|
| (a) direct | `FromDigitNorms` | 1 | `I_Z` | none | `S_z` | exact |
| (b) digit-norm triangle | `FromDigitNorms` | ≥ 2 | `I_{Z,k}` for every `k` | none | unshifted: `(Σ_k B^k·⌈√cap_k⌉)²`; shifted: `⌈(√S_z + 2Λ + Σ_k B^k/√N)²⌉`, the last term covering V6's rounding | unshifted: `√S_z + √N·B(M−1)/(B−1)`, a norm factor `1 + 1/s_top` at `δ = 2` (`s_top` the top plane's RMS in digit units); shifted: `‖z‖ + 2Λ`, about `1 + 0.577/s_top` |
| (c) limb-Gram | `Exact(PhysicalL2NormShape::LimbGram)` | ≥ 2 | none | engine: `⌈log₂ N⌉` rounds of degree 2, `δ(δ+1)/2` integers, `δ` plane evaluations bound by Stage 2 (paper Lemma 6.4, Prop. 6.5) | `S_z` | exact |

`S_z` is the response cap of C2 and `Λ` is defined with the shift. Under
projected L2, `Exact(PhysicalL2NormShape::Direct)` is rejected: route (a)
already proves it with one square term. Only route (c) has a sumcheck before
Stage 2; routes (a) and (b) add none.

### Protocol: scalar shift (optional; not in the first slice)

Before committing, the prover picks a public integer `T`, decomposes `z + T·1`
plane by plane (greedy from each plane's residue histogram, `O(N + B)` per
plane, carries allowed) and sends `T` at step 2. For every `z` (proved):

- each lower plane: `‖ẑ_k‖² ≤ N·u_B`, `u_B = (B² + 2)/12` for even `B`;
- top plane: `‖ẑ_{δ−1}‖² ≤ ‖z‖²/M² + N/4` for the total-optimal
  `T ∈ [−H_low, M − 1 − H_low]`, or `≤ ((‖z‖ + Λ)/M)² + N/4` for greedy with
  recentering, `Λ := √(N·u_B)·(M − 1)/(B − 1)`;
- the greedy bounds hold simultaneously; one `T` simultaneously optimal for the
  route-(b) estimate and the plane envelopes is not proved.

Without a shift the lower-plane envelope is `N·(B/2)²`, a factor
`3B²/(B² + 2)` above uniform, which some witnesses reach on every attempt, so
grinding cannot avoid it. `T_max` is a shape constant covering the window above
plus the multiples of `M` up to `√(S_z/N)` that recentering adds. Consumers of
`z` (the A relation and the evaluation relation) take the public correction
`−T·⟨ℓ_z, 1⟩`, where `ℓ_z` are their weights on `z`; the verifier cost of
`⟨ℓ_z, 1⟩` is O-8. Opening and inner-image digits can shift their fixed integer
lifts or add a carry plane, and a root `t̂` shift would have to be part of the
root commitment; neither is specified here (O-8).

### Security

**Lemma L (integer lift; proved here from Whiteout Thm 2.10(1)).** Fix part
`j`, with `w_j` determined before `s_j` (Invariant 5). If V2 accepts `y_j` and
`y_j ≡ Π_j w_j (mod q)`, then `‖w_j‖² < Q_j` except with probability `ε_Π`
over `s_j`. Then every claimed integer `X` whose true value is `X* = ⟨u, v⟩`
for sub-vectors `u, v` of `w_j` (a square sum, a Gram entry) or `X* = ⟨u, 1⟩`
(a linear sum) satisfies `X = X*` once `X ≡ X* (mod q)`, because V3, V4 and V6
place `X` in an interval of length less than `q` that also contains `X*`:
`[0, Q_j)` for squares and diagonal Gram entries (`cap_σ ≤ H_j < Q_j`);
`(−Q_j/2, Q_j/2)` off the diagonal, since `|⟨u, v⟩| ≤ (‖u‖² + ‖v‖²)/2` for
disjoint `u, v`; `|⟨ẑ_k, 1⟩| < √(N·Q_j)` for linear sums, with `4N·Q_j < q²`
checked by the shape. The congruences come from Stage 2 and, for `y_j`, from
the `λ_j` term (error `1/|E|`).

| # | Claim | Status | Basis |
|---|---|---|---|
| S1 | Lemma L | cited, with a plan certificate | Whiteout Thm 2.10, adapted from Aerie Thm 5.1 and Lemma A.6. `ε_Π ≤ 2^-136` (`CERTIFIED_SOUNDNESS_BITS`) under a pinned clipped-energy constant (`K = 681/1250`, `t = 2.5123`) that is not published. Under the published bound (`K = 21/40`, `t = 3`) the Q128 shapes 4×(43,43,40) and 4×(43,40) reach 2^-143; the Q64 fallbacks 4×(64,64), 4×(56,56,56), 2×(128,128), 1×(384,384), 1×(512,512) reach only 2^-123.2, 2^-124.1, 2^-124.2, 2^-95.6, 2^-79.7 (O-1). No machine-checked proof covers these shapes. The ChaCha12 expansion of the seed is outside every theorem. |
| S2 | Fiat–Shamir accounting | argued; write-up open (O-2) | `ε_Π` is a non-algebraic term of `ε_int(sch)`, bounded through `(Q_max + 1)·ε_int ≤ 2^-λ_FS` (paper eq. 195). Fold nonces count toward `Q_max` and cost no bits (Thm 10.9, Cor. 10.10). The seed site carries no proof of work: `2^-136` meets the per-site `2^-128` target with 8 bits to spare. By Def. 10.16 the first challenge after the successor payload opens a checkpoint stage; the seed now holds that place. Only checkpoint-route extraction (Prop. 10.44, Thms 10.45–10.46) carries over: the projection step is not special-sound, so complete-tree extraction does not. |
| S3 | A: `‖z_A‖² ≤ 64·min{κ₁², Γ²}·cap_Z2` | cited | Cor. 10.26 (eq. 179), Cor. 10.35(ii). No no-wrap premise; centered reduction does not increase the norm, so any integer bound on `‖z‖` serves. Route (b): `U ≥ Σ_k B^k‖ẑ_k‖ ≥ ‖z‖` (upward rounding, triangle inequality); shifted, `z = Σ_k B^k ẑ_k^⊥ + (Σ_k B^k L_k/N − T)·1` with `ẑ_k^⊥ ⊥ 1` and `‖ẑ_k^⊥‖² = S_k − L_k²/N`. Route (c): exact by Lemma L. `cap_Z2` is enforced, so completeness margin costs security one for one. |
| S4 | B, D: collision norm² `4·cap_T`, `4·cap_E` | argued; write-up open (O-2) | Two openings with squared norms at most `C` differ by at most `2√C` (the form of Greyhound Lemma 2.11); not in the Akita paper's collision inventory. The collision norm belongs to the scanning level (Remark 10.24): a frozen commitment (root, setup prefix) opened by a projected-L2 level needs a B key priced for that radius, checked in `GroupOpenPhaseParams::validate`. Euclidean pricing never lowers a B or D rank on its own (`C = L·(b/2)²` is the L2 norm of the L∞ diameter); it frees the radix. |
| S5 | Compression digits in `{−1, 0}` | cited | Lemma 4.3 needs exactly this. `w(w + 1) = 0` holds in `F_q`, so the zero-check at `τ_C` needs no lift (error `ν/|E|`). Collision norm 1, unchanged. |
| S6 | Quotient digits unbounded | cited | Lemma 7.1(2): sound for any choice of quotients. |
| S7 | `ẑ` unbounded beyond its route | cited | Def. 10.22 lists no bound on `ẑ`; Remark 10.41. |
| S8 | Shift harmless | proved | `T` is public and bound before the seeds; every bound uses proved sums and `T`; no alphabet is enforced, so a chosen `T` gains nothing. |
| S9 | Algebraic errors | standard | Stage 2 `3ν/|E|`; batching; `λ_j`; `τ_C`; priced by the grinding plan's loss factors. |
| S10 | `Γ` at ring dimensions 256 and 512 | open (O-6) | Shipped: 64 (`Γ = 18`), 128 (`Γ = 13`). 256: weight-23 ±1 shell, `Γ = 11`, accepted set ≥ 2^128.77 (degree-60 dual; 2^129.37 at degree 100). 512: weight 19, `Γ = 11`, ≥ 2^131.96. Exact-rational duals checked by a generalized checker that has not been independently reviewed. Fold proof of work is priced at the certified exponent, `b = max(0, ⌈log₂ L⌉ + 128 − set_bits)`. |

### Completeness

- **C1 Mean (proved).** For a challenge family uniform on a set closed under
  negation and the Galois automorphisms `X ↦ X^j`,
  `E‖Σ_b c_b s_b‖² = κ₂²·Σ_b‖s_b‖²`. This is stronger than Lemma K.7
  (`min{Γ², κ₂²/α}`). Unfiltered prefix families satisfy it exactly by sign
  independence. The shipped fixed-point operator-norm tables (48-bit; `h = 600`
  at 64, `h = 351` at 128) are not exactly automorphism-invariant (one-unit
  mismatches), so for filtered families it holds up to `1 + β`, with `β`
  bounded by no certificate (O-5).
- **C2 One Markov event per attempt.** Attempt `n` is accepted iff
  `‖z‖² ≤ S_z := ⌈t·(1 + β)·κ₂²·E_s⌉`, with `t = 40/39` and `E_s` a
  deterministic bound on `Σ_b‖s_b‖²` for every admissible source (the previous
  level's proved caps, or the root source contract; tensor-packed coordinates
  count twice). Per-attempt failure `≤ 1/t + δ_pool`; with
  `FOLD_RESPONSE_ATTEMPTS = 4096` the level fails with probability at most
  `(39/40)^4096 = 2^-149.6` when `δ_pool = 0`; expected attempts `≤ 40`.
  `δ_pool` is sampler-pool run-out per attempt. At the certified rate it is
  `2^-32` at ring dimension 64 for draws of at most 64 challenges and `2^-79`
  at 128 for at most 191, negligible beside `1 − 1/t`; at 64 there is no useful
  bound past about 200 challenges per draw (O-14). Every other cap is a
  deterministic consequence of this event or of the format; the digit-range
  predicate on `z` is dropped (it has no provable joint acceptance).
  Multi-group levels use one event on `Σ_g ‖z_g‖² ≤ ⌈t·Σ_g κ_g²·E_{s,g}⌉`, and
  each group's `cap_Z2` follows from the total.
- **C3 Envelopes without a shift (proved):**

  | Segment | `cap` |
  |---|---|
  | `ẑ`, `δ = 1` | `S_z` |
  | `ẑ_k`, `k < δ − 1` | `N·(B/2)²` |
  | `ẑ_{δ−1}` | `⌈((√S_z + √N·H_low)/M)²⌉` |
  | `ê`, `t̂` (field scalars, radix `b`, `δ'` digits) | per scalar `(δ' − 1)(b/2)² + max(d_min², d_max²)`, `[d_min, d_max]` the top-digit range over centered representatives |
  | compression digits | number of cells |
  | quotient digits, alignment | not projected; storage only (`HonestMagnitudes`) |

  With a shift, the bounds of the scalar-shift section replace the `ẑ` rows.
- **C4 Projection.** An honest image fails V2 with probability at most
  `2^-a_j` per part; the level does not retry (O-13). The lift slack `Q_j/H_j`
  is about 2^12.1 to 2^14.8 depending on the tier.
- **C5 Per level:** failure `≤ (1/t + δ_pool)^4096 + Σ_j 2^-a_j`.

Heuristic: `β` for filtered families until O-5 is resolved; `δ_pool` at the
measured rather than certified rate; the typical attempt count (about 1.6).
Everything else is proved.

### Parameters and planner

- **P1 Radices.** Each segment has its own power-of-two radix: `ẑ` (`B`, `δ`,
  including `δ = 1`), `ê`, `t̂`. They replace the shared "log basis". Each
  candidate satisfies: every honest cell fits its `WitnessCoeffs` width
  (`Packed` up to 8 bits, `I16`); the fold accumulator bound
  `|cell|·blocks·κ₁ ≤ 2^31 − 1` (validated by `HonestMagnitudes`; kernels have
  no release overflow check); the lift budget; `10 ≤ ν ≤ 26`; `A_j ≤ 2^31`;
  `q ∈ {2^64 − 59, 2^128 − 0x6A23801F}`; collision norms inside the Euclidean
  table (ring dimensions 32–512, collision² up to 2^84, power-of-two buckets
  via `ceil_supported_l2_collision_sq`); the terminal response still fits its
  `i16` wire.
- **P2 Pricing.** `collision_bound(role, bound, family)` returns
  `ScheduleSisBound::L2Squared` of A: `64·min{κ₁², Γ²}·cap_Z2`; B:
  `4·cap_T`; D: `4·cap_E`; compression matrices unchanged. Keys are
  `SisKey::L2(SisL2TableKey)` on `CommitMatrix<R>`.
- **P3 Lift budget.** `H_j := Σ_{σ ⊆ P_j} cap_σ` (route (c): `ẑ` contributes
  `Σ_k cap_k`). When `select_for_modulus` fails, the planner splits `P` into
  more parts (each adds one image, one transpose evaluation and `m` challenges)
  or lowers radices, and prices both.
- **P4 Route choice per level.** (a) when `δ = 1` fits storage and the
  accumulator; otherwise (b) (no extra rounds, enforced cap larger by
  `(1 + 1/s_top)²` at `δ = 2`, `(1 + 0.577/s_top)²` with a shift) or (c)
  (exact; `⌈log₂ N⌉` degree-2 rounds and `δ(δ+1)/2` integers). Objective: proof
  bytes, prover time and verifier time, the last including one transpose
  evaluation per part.
- **P5 Filters.** `Γ` comes from the certificate table; without a certificate
  `Γ = κ₁`.
- **P6 Constants.** `t`, `a_j`, `T_max` are shape constants. Without retry,
  `a_j` is at least the level's completeness target.
- **P7 Grinding.** New sites use the grinding plan's loss-factor rules:
  independent `λ_j` and batching coefficients as random linear combinations,
  `τ_C` as a multilinear point; the seed has no proof of work.

### Architecture

| Type | Crate | Role |
|---|---|---|
| `FoldProofShape` | `akita-params` | derived once per level from the level's parameters and `NonterminalLevelLayout` by one function; read by proof-size accounting, the grinding plan (`append_sites`), the prover and the verifier; replaces both run-time grammar cross-checks |
| `NormCheck::{DigitRange { alphabet, route }, ProjectedL2(ProjectedL2Shape)}` | `akita-params` | one variant per legal combination |
| `ProjectedL2Shape` | `akita-params` | parts (segments, `H_j`, `A_j`, `a_j`), square sets and caps, `ResponseNorm`, optional shift (`T_max`), compression point |
| `SegmentBound::{DigitRange(..), L2Squared { cap }, NegativeBinary, Unbounded}` | `akita-params` | total map over `ResponseDigits`, `OpeningDigits`, `InnerImageDigits`, `QuotientDigits`, `CompressionDigits` |
| `ResponseNorm::{FromDigitNorms, Exact(PhysicalL2NormShape)}` | `akita-params` | routes (a), (b) and (c) |
| `HonestMagnitudes` | `akita-params` | completeness-only magnitudes validated with the schedule; sole owner of the storage-width decision |
| `SisKey::{Linf, LinfSmallModulus, L2(SisL2TableKey)}`, `CommitMatrix<R: MatrixRole>`, `collision_bound` | `akita-params` | one bound-to-price map for planner, estimator and audit; replaces `LinfCommitMatrix<R>` |
| `OperatorNormCertificate`, `collision_operator_bound` | `akita-challenges` | certificate table |
| `RelationSumcheckTerms`, `ShortnessTerms::{RangeImage, ProjectedL2 { squares, projection }}`, `weights_at` | `akita-types` | closed term list; the verifier's evaluators |
| plan, sampler, image codec, `eval_transpose_at_point`, `PreparedTranspose` | `akita-projection` | image acceptance and transpose |
| `project_segments` | `akita-prover` backend | images and exact square sums of the prepared witness; defaults to a typed unsupported error |
| `WitnessCoeffs::{Packed, I16}`, `CoeffKernel`, `CoeffSlab` | `akita-cpu-backend` | one width per witness; monomorphized kernels |

`FoldProofShape::derive` enforces, in release builds: key norm kind matches the
segment bound; key price at least `collision_bound`; the lift budget per part;
`ν` range; storage width and accumulator bounds; the plane-indicator layout;
no masked channel; no `Exact(Direct)`. The frozen-commitment B-key check is
cross-structural and stays in `GroupOpenPhaseParams::validate`.

Rules. `akita-params` does not depend on `akita-types`
(`scripts/check-crate-deps.sh`). A's stored route is unchanged; E1 decides how
the new stored form refers to it. `ẑ` gets its own radix (today fold digits
reuse `log_basis_open`). Plans crossing the backend trait are plain data. A projected-L2 level opens no Stage-1 session; the binary
root's shared Stage-1 and Stage-2 transports are not modified, and route (c)'s
standalone engine is a sibling. Stage-2 compact kernels are exact up to
`|w| ≤ 2^30`, but their pair-fold lookup table is bypassed for wide
coefficients. The L2 audit, which today rebuilds A only for fold level ≥ 3,
one claim, one chunk and basis ≥ 8, prices through `collision_bound`. New code
lives in new modules behind `projected-l2`.

Guardrails per pull request: bytes exact (golden digests, artifact drift);
kernel benchmarks within ±2% (`scripts/bench_ab.py`); end-to-end phases within
±3% (`run-benchmarks` label); verifier benchmarks within ±2%. E5 also reports
`cargo llvm-lines -p akita-cpu-backend` (budget +3%), release `.text` (+2%)
and build time (+5%).

### Alternatives Considered

- **Two projections, of `W` and of `z`.** Rejected: the lift on digit planes
  suffices, and routes (b) and (c) bound `z` from it.
- **Projecting all of `W`.** Rejected: quotient digits need no bound and would
  only consume lift budget.
- **Compression predicate as an integer sum `Σ χ_C·w(w + 1) = 0`.** Rejected:
  it needs `I_C` inside a part and a lift; the zero-check needs neither.
- **One cap for `ẑ`, `ê` and `t̂` together.** Rejected: about ×2 on A's
  collision under route (b), more on B and D.
- **Keeping a digit-range predicate on `z` in fold acceptance.** Rejected: two
  events cannot both be accepted provably at `t` near 1.
- **`λ_j` as powers of one challenge.** Saves `m − 1` squeezes, multiplies the
  loss by `m − 1`; independent challenges chosen.
- **Projection over a sub-cube domain.** Saves forward work on zero entries but
  needs parts aligned to sub-cubes; deferred optimization.
- **Retry on projection abort.** Would allow a lower tier and a smaller slack;
  deferred (O-13).
- **Selection by a Cargo feature or `dev-protocol`.** Excluded by
  `docs/branches.md`; Dovetail builds `dev` with `dev-protocol`.
- **Migrating A's stored cap now.** Changes existing bytes; waits for a
  `dev-protocol` change.
- **A step interpreter or open term algebra.** Two modes do not justify it; a
  struct of shapes and a closed term list suffice.
- **General radices; an `I32` storage width.** Deferred until a planner run
  shows a saving.

## Known Limitations

- **64-bit field.** The lift budget `H_j·slack < 2^64 − 59` leaves about
  2^49–2^52 per part, so levels need more parts or smaller digits. Projection
  certificates for the Q64 fallback shapes are missing (O-1). The base 3×30-bit
  CRT profile cannot hold one product term above 2^18 at ring dimension 256
  (2^17 at 512); wide coefficients there need another prime profile or a 16-bit
  limb split. Not in the first slice.
- **Jolt pin and AVX-512.** `dev`'s Jolt pin lacks a16z/jolt#2658. With
  LLVM 23 and AVX-512 code generation, the Fp64 quadratic-extension reduction
  (reached through `EqPolynomial::evals`) miscompiles; default and x86-64-v3
  targets are correct. #537 builds native CI for x86-64-v3; tracked in #538.
  64-bit projected-L2 tests do not run with AVX-512 code generation until the
  pin moves.
- **Terminal response.** The verifier's terminal response is `i16`
  (`TERMINAL_RESPONSE_WIRE_LINF_LIMIT`); the level feeding the terminal keeps
  terminal-compatible magnitudes.
- **Accumulator margin.** Kernels have no release overflow check on the `i32`
  fold accumulator; schedule validation is the only guard. The worst shipped
  value is 2,080,374,784, 3.1% below `2^31 − 1`.
- **Projection domain.** `10 ≤ ν ≤ 26`, cells within `2^31`, moduli Q64 and
  Q128 only; other levels stay on the digit-range proof.
- **SIS table.** Euclidean collision² above 2^84 is not priced.

## Documentation

After E4 (the Akita Book describes shipped behaviour and does not cite the
unpublished paper):

- `book/src/how/security.md`: Euclidean pricing of A, B and D; the lift.
- `book/src/how/proving/sumcheck-stages.md`, `book/src/how/verifying/stage2.md`:
  the term list and verifier checks.
- `book/src/foundations/gadget-decomposition.md`: per-segment radices; shift.
- `book/src/usage/feature-flags.md`: `projected-l2`.
- `docs/verifier-contract.md`: `akita-projection` in the verifier closure.
- After E6: the certified-family table in
  `specs/selective-l2-fold-security-sizing.md`, `specs/sparse-challenge-stream.md`,
  `specs/transcript-grinding.md`.
- On approval: `specs/PRUNING.md`, `book/src/foundations/spec-index.md` and
  the live list of `scripts/check-spec-references.sh`; set `Book-chapter`.

## Execution

Tracking issue: #538. Seams are behaviour-preserving and byte-neutral, carry an
`Extension seam:` comment naming #538, belong on `main` and may be carried on
`dev`.

| Seam | Content | Branch, PR |
|---|---|---|
| S1 | Relation geometry without a digit-range plan; relation plan before ring-switch challenges | `quang/pl2-seams`, #539 (draft) |
| S2 | `HonestMagnitudes` validated with the schedule; one owner of storage width | `quang/pl2-witness-cells-seam`, #540 (draft) |
| S3 | `FoldProofShape` | `quang/pl2-fold-proof-shape` (after S1) |
| S4 | `RelationSumcheckTerms` | after S3 |
| S5 | `SisKey`, `CommitMatrix<R>`, `collision_bound`, `SegmentBound`; `z_linf_cap` becomes a bound | `quang/pl2-euclidean-outer-keys`, #541 (draft; L2 arms first used in E1) |
| S6 | Operator-norm certificate table, `collision_operator_bound` | `quang/pl2-operator-norm-seam`; certificates on `quang/pl2-operator-norm-certs` |

Extension pull requests, base `dev`, feature `projected-l2`:

| PR | Content | Tests | After |
|---|---|---|---|
| E1 | Shape and wire: `NormCheck::ProjectedL2`, appended stored forms (omitted when absent), appended site and protocol identifiers, proof fields, image-only codec; engines return a typed unsupported error | round trip; existing artifacts and digests identical with the feature on | S3, S5 |
| E2 | Verifier: V1–V7, term evaluators, L2 collision for B and D | rejection tests | E1, S4 |
| E3 | CPU kernels: `project_segments`, square sums, interval weights, streamed `Πᵀλ` | tables against verifier evaluators; new criterion group | E1, S4 |
| E4 | Prover orchestration, planner opt-in, first-slice end-to-end test, golden row | end-to-end; proof size equals the shape | E2, E3 |
| E5 | `WitnessCoeffs::I16` | direct first bind against field folding; code-size numbers | S2 |
| E6 | Planner search: radices, route choice, splitting, L2 keys for B and D, certified filters at 256 and 512; new schedule artifacts (rule 6), outside `artifacts/schedules-dev/` (O-11) | artifact drift; audit | E4, E5, S6 |

**First slice (E1–E4).** Clear; `fp128::Field`; one recursive fold of an
`fp128_dense` row at fold index 3 or 4 (ring dimension 64, one claim, one
chunk, one group, raw payload, `ReducedEvaluation`); `δ = 2`, because the
response RMS (about 183) does not fit one 8-bit digit; route (b), so no
response-norm sumcheck; A keeps `InnerCommitSecurityRoute::L2` and its
challenge family. The rebuilt study decides the route used beyond the first
slice and whether coefficients near 2^24 need a third width.

## Open Items

- **O-1** Projection certificates for the five Q64 fallback shapes: re-pin
  under the published bound (costs 0.22–0.31 bits of `Q/H`) or publish the
  clipped-energy lemma. Blocks the 64-bit field.
- **O-2** Written proofs: the checkpoint structure with the seed (Def. 10.16),
  `ε_Π` in `ε_int(sch)`, and the B/D `4·C` lemma.
- **O-3** Site of `τ_C`: reuse `Tau0Point` (drawn and priced unconditionally
  today, on both sides and in the grinding plan; its current length must match
  `ν`) or a new site; on uncompressed levels, drop `τ₀`.
- **O-4** `ProjectionResponse` carries a whole-vector `sum_sq_z` that this
  design does not use: add an image-only codec to `akita-projection`, and audit
  that crate for the verifier no-panic contract.
- **O-5** Filter tables: build automorphism-invariant tables by reflection (a
  new certificate row selected only by projected-L2 schedules, so existing
  challenge bytes do not move), or state `β` as an assumption, or use Lemma
  K.7's `1/α_cert` (×4.26 at 64, ×2.08 at 128).
- **O-6** Ring dimensions 256 and 512: independent review of the generalized
  checker; covariance measurement for completeness; a prime list `≡ 1 mod 4096`
  for the generators; the `u32` threshold.
- **O-7** Route and storage width beyond the first slice: decided by the
  rebuilt study.
- **O-8** Shift: the verifier cost of `⟨ℓ_z, 1⟩`; shifts of `ê` and `t̂`; the
  root `t̂` shift inside the root commitment.
- **O-9** Plane indicators for layouts other than one group and one chunk.
- **O-10** Route (c) needs the physical-L2 engine without its range leaf.
- **O-11** Location and catalog of the projected-L2 schedule artifacts.
- **O-12** Identifier reservation with `whiteout/e2e`, which uses site family
  14, `SumcheckProtocol` 6, site identifier 117 and discriminator 19.
- **O-13** Restarting the fold at the next nonce on a projection abort.
- **O-14** Sampler-pool run-out at ring dimension 64 past about 200
  challenges per draw: extend the rate certificate or enlarge the pool.
- **O-15** The Performance table.

## References

- Akita paper, ePrint 2026/1983: Lemma 4.3, Lemma 6.4, Prop. 6.5,
  Lemma 7.1, Thm 10.9, Cor. 10.10, Def. 10.16, Def. 10.22, Remark 10.24,
  Cor. 10.26 (eq. 179), Cor. 10.35, Remark 10.41, Prop. 10.44,
  Thms 10.45–10.46, eq. 195, Lemma K.7.
- Whiteout, ePrint 2026/3534: Thm 2.10, §4.4.
- Aerie, ePrint 2026/2501: Thm 5.1, Lemma A.6.
- Greyhound, ePrint 2024/1293: Lemma 2.11.
- Specs: `selective-l2-fold-security-sizing.md`,
  `role-native-projected-digit-layout.md`, `fold-linf-rejection.md`,
  `transcript-grinding.md`, `grinding-nonce-encoding.md`,
  `sparse-challenge-stream.md`, `large-digit-ntt-infrastructure.md`.
- Docs: `docs/branches.md`, `docs/verifier-contract.md`,
  `docs/crt-ntt-capacity-profile.md`.
- Issues and pull requests: #538, #537, #539, #540, #541, a16z/jolt#2658.
