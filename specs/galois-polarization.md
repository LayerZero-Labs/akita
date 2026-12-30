# Spec: Galois-Collapsed Subring Packing (Subring Galois Polarization)

| Field | Value |
|---|---|
| Author(s) | Quang Dao |
| Created | 2026-12-30 |
| Status | approved |
| PR | Stacked PRs `gp/p1..p6` targeting `main` + integration branch `gp/e2e` (`dev` fallback per `docs/branches.md`) |
| Supersedes | `specs/subring-coefficient-packing.md` (generalizes `k' = 1` to arbitrary `k' | gcd(k, s / s_split)` and supersedes `EvaluationTrace` + `TensorSubfieldProjection` + extension-opening reduction in Stage 2) |
| Superseded-by | |
| Book-chapter | book/src/how/proving/root-fold-ring-switch.md |

The key words **MUST**, **MUST NOT**, **REQUIRED**, **SHOULD**, **SHOULD NOT**,
and **MAY** in this document are to be interpreted as described in
[BCP 14](https://www.rfc-editor.org/info/bcp14) when, and only when, they appear
in all capitals.

### Terminology and Naming

- **Protocol name:** **Galois-Collapsed Subring Packing** (also referred to as **Subring Galois Polarization**; the standalone `log_2(k')`-round interactive sub-protocol is **Galois-Trace Collapse**).
- **Why "polarization" (strictly bilinear — nothing higher):** For a fixed committed witness `F`, the partial-evaluation functional `B_F(L, u) := P_E(sum_{c, i} u_{c, i} * <L, F^{(c)}_i>_S)` is **strictly bilinear** in the column functional `L` and the block-weight vector `u`. Each pairwise collapse round applies the classical bilinear polarization identity:
  ```text
  B_F(L_a + T * L_b, u_a + T * u_b)
    = B_F(L_a, u_a) + T * (B_F(L_a, u_b) + B_F(L_b, u_a)) + T^2 * B_F(L_b, u_b)
  ```
  Every single round across the `log_2(k')` binary collapse tree (`k' = 2`: 1 round, `k' = 4`: 2 rounds, `k' = 8`: 3 rounds) is **purely bilinear (degree 2)** — after challenge `t_ell` fixes each merged pair `(L^{(ell)}_j, u^{(ell)}_j)`, the next round applies the exact same bilinear identity to two pairs. Nothing cubic or higher-degree ever appears.
- **Why also name it "Galois-Collapsed Subring Packing":** In cryptography, "polarization" is also used for statistical-distance polarization (Sahai-Vadhan) and polar codes (Arikan). Using **Galois-Collapsed Subring Packing** in Akita's codebase and docs directly extends [`specs/subring-coefficient-packing.md`](subring-coefficient-packing.md) while making the mechanism unambiguous to a lattice/SNARK audience.

---

## 1. Decision

Akita will generalize [`SubringCoefficientPackingGeometry`](../crates/akita-params/src/layout/subring_packing_geometry.rs) and [`OpeningMethod::SubringCoefficientPacking`](../crates/akita-params/src/layout/params/precommitted.rs) in place into **Galois-Collapsed Subring Packing** (Subring Galois Polarization), parameterized by `(challenge_subring_dimension: s, polarization_degree: k')` with:
- `s | d_A` (relaxing the existing `k * s | d_A` constraint and admitting full-ring `s == d_A`), and
- `k' | gcd(k, s / s_split)`, where `k = [E : F_p]` is the opening extension degree and `s_split` is the cyclotomic splitting factor of `Y^s + 1 (mod p)` (`s_split = 2` for both production extension primes `Q32Offset99` and `Q64Offset59`).

By inserting `log_2(k')` lightweight interactive Galois-trace collapse rounds (`2 * (k' - 1)` elements of `E` per polarized group: **32 B** for `k' = 2`, **96 B** for `k' = 4`) **before** partial binding, each block's partial evaluation shrinks from `k * s` down to **`(k / k') * s`** base-field coordinates — **4x smaller on `fp32` (`k' = 4`)** and **2x smaller on `fp64` (`k' = 2`)** — while keeping the committed witness in [`CommittedSourceEncoding::CanonicalCoefficientTable`](../crates/akita-params/src/schedule/profiles.rs) (zero `psi_embed` packing, zero `sqrt(2)x / 2x` logical-to-ring norm bloat, zero Diamond-Posen extension-opening reduction).

### Two-Stage Cutover Strategy (Zero Parallel Bloat, Safe `v8` Compatibility)

- **Stage 1 (PRs 1-5 — target `main`, integration branch `gp/e2e`, fallback `dev`):** Generalize the existing `SubringCoefficientPacking` engine **in place** (`k' = 1` reproduces today's exact `v8` bytes bit-for-bit; `k' > 1` runs the `log_2(k')` collapse). Do **not** build a third parallel opening engine. Keep [`golden_proof_digests.rs`](../crates/akita-pcs/tests/golden_proof_digests.rs) (`PROTOCOL_VERSION = 8`) and all existing `artifacts/schedules/*.aks` rows 100% green while shipping planner support, end-to-end `fp32`/`fp64` proofs, and benchmark evidence.
- **Stage 2 (PR 6 — stacked PR at the tip of the stack, gated on maintainer sign-off for `v9`):** Flip the planner default for `fp32`/`fp64` schedules (including late folds, Selective L2 at `s == d_A`, and Terminal), regenerate `artifacts/schedules/fp{32,64}_*.aks`, bump `PROTOCOL_VERSION` to `9`, and **delete** `EvaluationTrace`, `TensorSubfieldProjection` (`psi_embed`), extension-opening reduction, and `OpeningFamily` (~2,500-4,000 LOC removed; `fp128` (`k = 1`) maps identically to `(s = d_A, k' = 1)`).

---

## 2. Why This Change

Plain Akita (`v8`, [`specs/subring-coefficient-packing.md`](subring-coefficient-packing.md)) maintains two separate opening representations for extension fields (`fp64` `k = 2`, `fp32` `k = 4`):

1. **`SubringCoefficientPacking` (`k' = 1`)** at L0/L1: keeps partials in `E[Y]/(Y^s + 1)`, which has **`k * s`** base-field coordinates (`256` coords at `fp32` `s = 64`, `128` at `fp64` `s = 64`) and forces `k * s | d_A` — breaking down at L2 when `d_A = 128 < 4 * 64`.
2. **`EvaluationTrace`** at L2+ and Terminal: runs Diamond-Posen's `(l - kappa)`-round degree-2 extension-opening reduction (EOR, ~500-600 B plus a full witness scan) and packs the witness with Hachi's `psi_embed : E^(d_A/k) -> R_{p, d_A}`, paying `sqrt(2)x` (`l_2`) and `2x` (`l_1`, `l_inf`) logical-to-ring norm bloat.

**Galois-Collapsed Subring Packing** solves both inefficiencies simultaneously:
- At L0/L1 (`fp32` `s = 64, k' = 4`): cuts partial size and `D`-matrix segment width by **4x** (`256 -> 64` base-field coords; `1 MiB -> 256 KiB` at L0 for `2^30`), saving multi-KB proof payload and speeding up Prover time, for just **96 B** (or **32 B** for `fp64` `k' = 2`).
- At L2 (`d_A = 128`, `fp32`): works directly with `s = 64, h = 2, k' = 4` (**64** base-field coords — 2x smaller than `EvaluationTrace`'s 128 — with zero EOR and zero `psi_embed`).
- At late folds / Selective L2 / Terminal (`s == d_A, k' = k`): preserves full-ring challenges while eliminating EOR (~500-600 B) and `psi_embed`'s `sqrt(2)x / 2x` norm bloat.
- **Tunable `k'` slider:** Any divisor `k' | gcd(k, s / s_split)` works seamlessly (`k' = 1` = existing direct packing; `k' = 2` at `k = 4` unlocks 32-way NTT primes and Mersenne31; `k' = k` = full polarization).

---

## 3. Mathematical Specification

### 3.1 Rings, Embedded Subfield `F <= S`, and Tensor Module `S tensor_F E`

Fix base field `K = F_p`, opening extension `E = F_{p^k}` (`k` a power of two), inner commitment ring `R = K[X]/(X^{d_A} + 1)`, and challenge subring `S = K[Y]/(Y^s + 1)` with `s | d_A` and stride `h := d_A / s`. Embed `S -> R` via `iota(Y) = X^h`, identifying `R ~= S^h`: each ring element `F_{i, x} in R` has coordinates `f_{i, x, a, j} in K` (`a in [h]`, `j in [s]`) with exponent index `nu = a + h * j`.

Choose a power-of-two polarization degree `k' | gcd(k, s / s_split)` and let `F := F_{p^{k'}} <= E` be the unique degree-`k'` intermediate subfield. For `s_split = 2` (`Q32Offset99`, `Q64Offset59`), set `m := s / (2 * k')`; `F` embeds into `S` as the Galois-fixed subring `S^H` (already defined in [`SubfieldParams`](../crates/akita-types/src/field_reduction.rs)) with orthogonal `K`-basis:

```text
beta_0 = 1
beta_j = Y^(j * m) - Y^(s - j * m)   for 1 <= j < k'
```

**Basis Alignment Invariant:** [`FpExtEncoding`](../crates/akita-types/src/field_reduction.rs) MUST expose coordinates in the exact ring-subfield basis `beta` of `E` (when `k' = k`) or tower basis `E = F tensor_F E` over `beta` (when `1 < k' < k`). On `main`, `Ext2<F>`, `FpExt4<F>`, and `FpExt8<F>` already satisfy this contract for `embed_subfield`.

Define the **partial space** as the tensor algebra:

```text
M_{k'} := S tensor_F E ~= S^(k / k')
```

which is a free `S`-module of rank `k / k'` — occupying **`(k / k') * s` base-field coordinates** (`s` when `k' = k`, `k * s` when `k' = 1`).

### 3.2 `E`-Linear Projection `P_E` and Exact Trace-Split Identity

Define the `(2 * k' - 1)`-entry `F`-linear projection `P_F : S -> F` (3 coordinates for `k' = 2`, 7 coordinates for `k' = 4`):

```text
P_F(y) := (1 / k') * y_0 + sum_{j=1}^{k'-1} ((y_{j*m} - y_{s - j*m}) / (2 * k')) * beta_j   in F
```

and extend it `E`-linearly to `P_E := P_F tensor id_E : M_{k'} -> F tensor_F E = E`. Let `sigma : E -> E` denote the Frobenius automorphism `sigma(x) = x^p` (so `sigma|_F` generates `Gal(F / K)` of order `k'`). Two identities hold identically:

1. **Trace-to-Constant-Term Identity:** For every `w in E` and every `y in S`,
   ```text
   sum_{r=0}^{k'-1} sigma^r( P_E( sigma^{-r}(w) * y ) )
     = w * sum_{r=0}^{k'-1} sigma^r( P_F(y) )
     = w * ct_S(y)
   ```
2. **Diagonal Trace Gram Matrix:** `Tr_{F/K}(beta_a * beta_b) = diag(k', 2*k', ..., 2*k')`, so the trace-dual basis of `F / K` is `beta*_0 = (1 / k') * beta_0`, `beta*_j = (1 / (2*k')) * beta_j`.

### 3.3 Claim Splitting (Single-Claim and Multi-Claim Groups)

For one group `g` holding `C = num_claims` committed polynomials `F^{(0)}, ..., F^{(C-1)} in R^{B * M}` opened at a shared group point `r_g = (r_pack, r_car, r_pos, r_blk)` with claimed evaluations `v_0, ..., v_{C-1} in E`:

1. **Claim batching:** Combine the `C` claims using the level's existing `EvaluationBatch` weights `zeta_0 = 1, zeta_1, ..., zeta_{C-1} in E` (so all `C` claims share **one** collapse per group):
   ```text
   v_g := sum_{c=0}^{C-1} zeta_c * v_c   in E
   u_{c, i} := zeta_c * eq(r_blk, i)     in E
   ```
2. **Galois branches (`r = 0 .. k' - 1`):** Set `u^{(r)}_{c, i} := sigma^{-r}(u_{c, i}) in E` and define the rank-1 functional `L_r in M_{k'}^{M * h}`:
   ```text
   V_r(Y) := sum_{j=0}^{s-1} eq(sigma^{-r}(r_car), j) * Y^{-j}
   L_{r, x, a}(Y) := eq(sigma^{-r}(r_pos), x) * eq(sigma^{-r}(r_pack), a) * V_r(Y)   in M_{k'}
   ```
   By the trace-split identity,
   ```text
   v_g = sum_{r=0}^{k'-1} sigma^r(A_{g, r})
   A_{g, r} := P_E( sum_{c, i} u^{(r)}_{c, i} * <L_r, F^{(c)}_i>_S )   in E
   ```

### 3.4 Lockstep `log_2(k'_max)`-Round Binary-Tree Collapse

Let `k'_max := max_g k'_g` across all groups at a fold level. If `k'_max == 1`, **0 rounds** execute and the protocol is byte-for-byte identical to `v8` `SubringCoefficientPacking`.

Otherwise, for rounds `ell = 1 .. log_2(k'_max)` (in lockstep across all groups `g` with `k'_g >= 2^ell`):
- **Round 1 (`ell = 1`):** Each active group `g` initializes `v^{(0)}_{g, r} = A_{g, r}` (`r in [k'_g]`), sends:
  - `A_{g, 0}, ..., A_{g, k'_g - 2} in E` (verifier reconstructs `A_{g, k'_g - 1} = sigma^{-(k'_g - 1)}(v_g - sum_{r=0}^{k'_g - 2} sigma^r(A_{g, r}))`), and
  - `k'_g / 2` bilinear cross-terms `C^{(1)}_{g, j} := P_E(sum_{c, i} (u^{(0)}_{g, 2j, c, i} G^{(0)}_{g, 2j+1, c, i} + u^{(0)}_{g, 2j+1, c, i} G^{(0)}_{g, 2j, c, i})) in E`.
- **Rounds `ell >= 2`:** Both endpoints `v^{(ell-1)}_{g, 2j}` and `v^{(ell-1)}_{g, 2j+1}` are already known to the verifier. Each active group `g` sends **only** the `k'_g / 2^ell` bilinear cross-terms `C^{(ell)}_{g, j} in E`.
- **Verifier challenge:** At the end of round `ell`, the verifier draws **one shared challenge** `t_ell <- E` at `GrindingSite::GaloisCollapse { level, round: ell }` and updates every active group `g` and pair `j in [k'_g / 2^ell]`:
  ```text
  v^{(ell)}_{g, j} <- v^{(ell-1)}_{g, 2j} + t_ell * C^{(ell)}_{g, j} + t_ell^2 * v^{(ell-1)}_{g, 2j+1}
  L^{(ell)}_{g, j} <- L^{(ell-1)}_{g, 2j} + t_ell * L^{(ell-1)}_{g, 2j+1}
  u^{(ell)}_{g, j} <- u^{(ell-1)}_{g, 2j} + t_ell * u^{(ell-1)}_{g, 2j+1}
  ```

After `log_2(k'_g)` rounds, group `g` has collapsed to **one** `(L*_g, u*_g, v*_g)` with scalar combination weights `gamma_{g, r} = prod_{b : r_b = 1} t_{b+1}` (`[1, t_1]` for `k' = 2`; `[1, t_1, t_2, t_1 * t_2]` for `k' = 4`).

### 3.5 Partials, Folding Commutation, and Succinct Verifier MLEs

- **Single base-ring partial per `(claim, block)`:**
  ```text
  e_{g, c, i} := <L*_g, F^{(c)}_i>_S   in M_{k'}   ((k / k'_g) * s base-field coordinates)
  ```
- **Prover fast path (`< 0.2 ms` overhead):** Scan `F^{(c)}_i` **once** (identical to `v8` [`coefficient_packing.rs`](../crates/akita-cpu-backend/src/arithmetic/coefficient_packing.rs)) with zero ring multiplies to produce `p_{c, i, j} = sum_{x, a} eq(r_pos, x) * eq(r_pack, a) * f^{(c)}_{i, x, a, j} in E`; then compute `G^{(0)}_{r, c, i} = V_r(Y) * sum_{j=0}^{s-1} sigma^{-r}(p_{c, i, j}) * Y^j in M_{k'}` via `k'_g` small degree-`s` ring multiplies per `(claim, block)`, run the `log_2(k'_g)` collapse rounds purely on the small `(C * B) x k'_g` buffer, and output `e_{g, c, i} = sum_r gamma_{g, r} * G^{(0)}_{r, c, i}`.
- **Subring folding commutation:** For subring challenges `c_{g, c, i} in S` (embedded as `iota(c_{g, c, i}) in R`), `<L*_g, sum_{c, i} iota(c_{g, c, i}) * F^{(c)}_i>_S = sum_{c, i} c_{g, c, i} * e_{g, c, i}` identically in `M_{k'}`.
- **Partial sumcheck weight (`O(k' log B)` verifier):** `sum_{c, i} u*_{g, c, i} * P_E(e_{g, c, i}) = v*_g` has factored multilinear weights where `P_E(Y^nu) = 0` outside `2 * k' - 1` indices and
  ```text
  u*_g_tilde(c, X_blk) = sum_{r=0}^{k'_g - 1} gamma_{g, r} * sigma^{-r}(zeta_c) * eq(sigma^{-r}(r_blk), X_blk)
  ```
- **Folded-evaluation weight (`O(k' log(M*h) + (k')^2 * s)` verifier, zero scan over `M`):** Using the diagonal trace-dual basis `beta*_0 = (1 / k') * beta_0`, `beta*_j = (1 / (2*k')) * beta_j`, the multilinear extension of the base-field coefficients of `L*_g` at `(X_pos, X_pack, X_car)` factors into **`k'_g` rank-1 terms**:
  ```text
  L*_g_tilde(X_pos, X_pack, X_car)
    = sum_{t=0}^{k'_g - 1} eq(sigma^t(r_pos), X_pos) * eq(sigma^t(r_pack), X_pack) * W_{g, t}(X_car)
  ```

### 3.6 Soundness, Wire Cost, and Work-Aware Grinding

| `k'` | Rounds | Wire Elements / Group | Wire Bytes (`\|E\| ~ 2^128`) | Collapse Soundness Error | Work-Aware Grind for `2^-128` | Partial Shrink vs. `k' = 1` |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 0 | **0 B** | 0 | 0 bits | 1x (`v8` baseline) |
| 2 | 1 | 2 elems of `E` | **32 B** | `<= 2 / \|E\| ~ 2^-127` | **1 bit** | **2x** |
| 4 | 2 | 6 elems of `E` | **96 B** | `<= 4 / \|E\| ~ 2^-126` | **2 bits** | **4x** |
| 8 | 3 | 14 elems of `E` | **224 B** | `<= 6 / \|E\| ~ 2^-125.4` | **3 bits** | **8x** |

**Proof of soundness (per round):** If any group's batched claim `v_g != v_g^{true}`, then `sum_{r=0}^{k'_g-1} sigma^r(A_{g, r}) = v_g != v_g^{true}` implies at least one `r*` has `A_{g, r*} != A_{g, r*}^{true}`. Its pair quadratic `Q^{(1)}_{g, j*}(T)` differs from the honest quadratic in `T^0` or `T^2`, so `v^{(1)}_{g, j*}` agrees with the honest value with probability `<= 2 / |E|`. Inducting over `log_2(k'_g)` rounds gives total collapse error `<= (2 * log_2(k'_max)) / |E|` across the entire level (charged identically to sumcheck rounds in the level's `GrindingPlan`).

---

## 4. Transcript, Wire Format, and Schedule Invariants

1. **Wire backward compatibility (Stage 1):**
   - [`OpeningMethod::append_descriptor_bytes`](../crates/akita-params/src/layout/params/precommitted.rs):
     - Tag `0`: `EvaluationTrace` (unchanged in Stage 1; removed in Stage 2).
     - Tag `1`: `SubringCoefficientPacking { challenge_subring_dimension, polarization_degree: 1 }` when `s < d_A` (**exact `v8` bytes**, preserving every [`golden_proof_digests.rs`](../crates/akita-pcs/tests/golden_proof_digests.rs) digest and every existing `.aks` row).
     - Tag `2`: `SubringCoefficientPacking { challenge_subring_dimension, polarization_degree }` when `polarization_degree > 1 || challenge_subring_dimension == d_A` (appends `s` and `k'`).
   - `.aks` artifact serialization ([`crates/akita-schedules/src/artifact.rs`](../crates/akita-schedules/src/artifact.rs)): deserialize legacy `SubringCoefficientPacking { challenge_subring_dimension }` with `#[serde(default = "default_one")] polarization_degree: usize` so existing `.aks` files stay valid.
2. **New transcript & grinding sites:**
   - [`FoldSite`](../crates/akita-types/src/fold_sites.rs): add `GaloisCollapseMessage { level: u32, round: u32, group: usize }`.
   - [`GrindingSite`](../crates/akita-params/src/transcript_grinding.rs): add `GaloisCollapse { level: u32, round: u32 }`.
   - All collapse messages MUST be exchanged through [`PrivateProofChannel::exchange_private_extension_group`](../crates/akita-transcript/src/proof_stream/private.rs) (never `exchange_public`) so Whiteout ZK can mask them without a separate prover/verifier fork.
3. **Challenge family & Selective L2 rules ([`crates/akita-schedules/src/artifact.rs`](../crates/akita-schedules/src/artifact.rs)):**
   - When `s < d_A`: use `SparseChallengeConfig::production_for_ring_dim(s)` (`Linf` route, matching [`specs/subring-coefficient-packing.md`](subring-coefficient-packing.md)).
   - When `s == d_A` and `uses_l2`: use `selective_l2_challenge_config(d_A)`.
   - When `s == d_A` and `!uses_l2`: use `ring_challenge_config(d_A)`.
   - `ScheduleGroup::Terminal`: admit `SubringCoefficientPacking { s, k' }` (replacing hardcoded `OpeningMethod::EvaluationTrace`).
4. **`RingRelationMode::ReducedEvaluation` ([`crates/akita-params/src/ring_relation_mode.rs`](../crates/akita-params/src/ring_relation_mode.rs)):**
   - PRs 1-3 keep `QuotientLift` for polarized levels; PR 4 enables `ReducedEvaluation`, `s == d_A` Selective L2, and polarized `Terminal` together in one focused tail-protocol PR (using the factored `k'`-term `L*_g_tilde` weight).

---

## 5. Planner Integration (`akita-planner`)

1. **[`PlannerOpeningCandidate`](../crates/akita-planner/src/schedule_params/candidate/opening.rs):**
   - Generalize `coefficient_packing_domain(extension_degree, modulus_profile, dimensions)` to enumerate all `(s, k')` with:
     - `s in PRODUCTION_FOLD_CHALLENGE_RING_DIMS U {d_A}` and `d_A % s == 0`,
     - `k' | gcd(extension_degree, s / modulus_profile.cyclotomic_splitting_factor())`,
     - `partial_width = (extension_degree / k') * s` satisfying `partial_width % d_D == 0`.
   - Dominance pruning inside `coefficient_packing_domain`: at fixed `(d_A, s, d_D)` with fixed prime splitting, only `k' = gcd(k, s / s_split)` (and `k' = 1` when `v8`-compat mode is requested) is searched by default to avoid search-space blowup; an explicit `--all-polarization-degrees` planner knob exposes intermediate `k'` for research/NTT-prime sweeps.
2. **Proof-size & response modeling:**
   - [`crates/akita-params/src/layout/proof_size.rs`](../crates/akita-params/src/layout/proof_size.rs): add `galois_collapse_proof_bytes(ext_elem_bytes, k_prime)` = `2 * (k' - 1) * ext_elem_bytes` per polarized group (plus nonce bytes per `GaloisCollapse` grinding site), and `0` EOR bytes.
   - [`crates/akita-planner/src/response_model.rs`](../crates/akita-planner/src/response_model.rs): polarized levels use `CommittedSourceEncoding::CanonicalCoefficientTable`, so the logical-to-ring norm factor is strictly `1.0` (never `sqrt(2)` or `2`).
3. **Suffix DP & Root/Precommitted Search:**
   - [`crates/akita-planner/src/schedule_params/suffix_dp/candidates.rs`](../crates/akita-planner/src/schedule_params/suffix_dp/candidates.rs), [`crates/akita-planner/src/planner/root_openings.rs`](../crates/akita-planner/src/planner/root_openings.rs), and [`crates/akita-planner/src/schedule_params/suffix_dp/precommit_openings.rs`](../crates/akita-planner/src/schedule_params/suffix_dp/precommit_openings.rs) automatically score polarized `(s, k')` candidates under the existing adaptive catalog objective (`first-direct setup`, `proof payload`, `total setup`, `root output-witness length`, `canonical descriptor`), including Terminal and Selective-L2 (`s == d_A`) candidates.

---

## 6. Whiteout Zero-Knowledge Compatibility

1. **Current `fp128` (`k = 1`) Whiteout ZK:** Unchanged (`k' = 1`, 0 collapse rounds, 0 extra pads).
2. **Future Extension-Field Whiteout ZK (`fp64` `k = 2`, `fp32` `k = 4`):**
   - **Masking:** Routing all `2 * (k' - 1)` collapse elements through [`PrivateProofChannel::exchange_private_extension_group`](../crates/akita-transcript/src/proof_stream/private.rs) masks every witness-dependent collapse message automatically with committed pads.
   - **Critical `ClaimDomain` / `RowsDomain` invariant (Base-Field Pads):** Frobenius `sigma^r : E -> E` is **`F_p`-linear, NOT `E`-linear**. Therefore, any extension-field Whiteout pad layout MUST represent masked `E`-values as `k`-tuples of **base-field `F_p`-pads** (already required for `F_p` witness digits, `B`/`D` hiding columns, and `E(E+1)` range rows). Over `F_p`-pads, both `sigma^r` and multiplication by public `t_ell in E` are fixed public `k x k` `F_p`-matrices:
     - **0 quadratic product rows** (every collapse check lowers purely to affine rows),
     - **0 auxiliary pad slots**,
     - **`2 * (k' - 1) * k` base-field pads per polarized group per masked level** (`4` for `fp64` `k' = 2`, `24` for `fp32` `k' = 4`).
   - **No `FoldOverflow` impact:** `GrindingSite::GaloisCollapse` depends solely on the public masked transcript (like masked sumcheck `grinded_ext_challenge`), never on the witness.
   - **Strictly better than `EvaluationTrace` + EOR for Whiteout:** Eliminates EOR's `(l - kappa)`-round masked sumcheck, avoids `psi_embed`'s `sqrt(2)x / 2x` blowup against Whiteout's no-retry one-shot `Linf` cap, keeps `D`'s LS18 hiding width in [`crates/akita-params/src/zk.rs`](../crates/akita-params/src/zk.rs) unchanged, and shrinks the masked witness and one-shot union-bound `N` by up to `4x`.

---

## 7. Stacked PR Breakdown & Integration Branch (`main` Target, `gp/e2e` Integration)

Every PR below is self-contained, reviewable in isolation, and passes strict CI (`cargo clippy --all-targets -- -D warnings`, `rust-file-line-cap`, zero `.unwrap()` in library code, and [`golden_proof_digests.rs`](../crates/akita-pcs/tests/golden_proof_digests.rs) `v8` pinning through PR 5).

**Branch & Stack Topology (mirroring `whiteout/e2e` + `docs/branches.md`):**
- **Stacked review PRs onto `main`:** `gp/p1-params-algebra` -> `gp/p2-cpu-backend` -> `gp/p3-fold-prover-verifier` -> `gp/p4-terminal-and-tail` -> `gp/p5-planner-and-evidence` -> **`gp/p6-v9-cutover-delete-eor`** (bundled at the end of the stack; merges only when `v9` cutover is signed off, while PRs 1-5 keep `v8` 100% intact on `main`).
- **Integration branch `gp/e2e`:** Tracks the tip of the full stack (`gp/p1..p6`) with `allow_galois_polarization = true` so full `fp32`/`fp64` end-to-end tests, planner sweeps, proof-size comparisons, and fuzz/soundness runs execute continuously against the complete protocol change.
- **`dev` fallback:** If maintainers prefer staging protocol tags off `main` until `v9`, retarget the exact same `gp/p1..p5` stack onto `dev` with zero code changes.

| PR | Branch | Crates | Key Deliverables | Hard Acceptance Gate |
|---|---|---|---|---|
| **PR 1** | `gp/p1-params-algebra` | `akita-params`, `akita-types`, `akita-transcript` | Add `polarization_degree` to `SubringCoefficientPackingGeometry` & `OpeningMethod` (tag `1` = `v8` `k'=1`, tag `2` = polarized / `s == d_A`); add `FoldSite::GaloisCollapseMessage` & `GrindingSite::GaloisCollapse`; implement Frobenius `sigma^r`, `(2*k'-1)`-entry `P_E`, binary-tree collapse helper, and `k'`-term factored verifier MLE in `akita-types`. | Unit tests verify all 5 algebraic identities (trace split, collapse, subring folding commutation, `k'`-term verifier MLE vs. naive, intermediate `k'=2` inside `k=4`) for `fp64` (`k=2`) and `fp32` (`k=4`); `golden_proof_digests` unchanged. |
| **PR 2** | `gp/p2-cpu-backend` | `akita-cpu-backend` | Extend `coefficient_packing.rs` & `coefficient_packing_fold.rs` to compute `G^{(0)}_{r, c, i}` from existing `p_{c, i, j}`, execute `log_2(k')` collapse on the tiny `(C*B) x k'` buffer, and output `(k/k') * s` base-field partials. | Differential tests vs. reference polynomial evaluation across `k' in {1, 2, 4}`, `s in {64, 128, d_A}`, dense + one-hot + signed-blocks + multi-claim groups; zero regression on `v8` `k'=1` benches. |
| **PR 3** | `gp/p3-fold-prover-verifier` | `akita-prover`, `akita-verifier`, `akita-pcs` | Wire lockstep `log_2(k')` collapse into non-terminal `prove/fold/mod.rs` and `stages/stage2.rs` via `PrivateProofChannel::exchange_private_extension_group` and `GrindingSite::GaloisCollapse`; wire `k'`-term factored MLEs into `opening_claims/coefficient_packing.rs`. | Non-terminal prover/verifier E2E tests (`fp32`, `fp64`, multi-group, multi-claim) + adversarial mutation tests (tamper each `A_r`, each `C^{(ell)}_j`, challenge replay, wrong `k'`, wrong `s` -> must reject); `v8` `golden_proof_digests` bit-for-bit identical. |
| **PR 4** | `gp/p4-terminal-and-tail` | `akita-params`, `akita-prover`, `akita-verifier`, `akita-schedules`, `akita-pcs` | Split out tail-protocol unlocks cleanly: polarized `ScheduleGroup::Terminal` (replacing hardcoded `EvaluationTrace` at terminal), `s == d_A` Selective L2 challenge admission in `artifact.rs`, and `RingRelationMode::ReducedEvaluation` for single-chunk non-prefix polarized levels. | Full end-to-end polarized schedules (root through polarized Terminal + Selective L2 + ReducedEvaluation) verified on `fp32` and `fp64` with mutation tests; `v8` `golden_proof_digests` bit-for-bit identical. |
| **PR 5** | `gp/p5-planner-and-evidence` | `akita-planner`, `akita-schedules`, `akita-pcs`, `specs/evidence/` | Expand `PlannerOpeningCandidate`, `proof_size.rs`, `response_model.rs`, `suffix_dp`, `artifact.rs` behind `PlannerPolicy::allow_galois_polarization` (default `false` in PR 5); publish `specs/evidence/galois-polarization/{base,head,comparison}.tsv` benchmarking every `fp32`/`fp64` catalog workload vs. `v8`. | Planner unit tests verify polarized candidates dominate `EvaluationTrace` and `k'=1` on `fp32`/`fp64`; existing `.aks` catalogs stay drift-free when flag is off; full before/after proof-size, setup-size, prover, and verifier evidence committed. |
| **PR 6** *(stacked `v9`)* | `gp/p6-v9-cutover-delete-eor` | Workspace-wide | Flip `allow_galois_polarization` to default (unconditional), regenerate `artifacts/schedules/fp{32,64}_*.aks`, bump `PROTOCOL_VERSION` to `9` & update `golden_proof_digests.rs`, and **delete** `EvaluationTrace`, `TensorSubfieldProjection` (`psi_embed`), extension-opening reduction, and `OpeningFamily`. | Net `-2,500+` LOC, single unified opening method across `fp32`/`fp64`/`fp128`, full CI + fuzz + proof-size guardrails green on `gp/e2e`. |

---

## 8. Resolved Decisions

1. **Target branch & integration workflow:** Target **`main`** with stacked PRs `gp/p1..p6` and maintain a **`gp/e2e`** integration branch (mirroring `whiteout/e2e`) to run full-stack E2E tests and benchmarks continuously (`dev` remains a zero-change fallback if needed).
2. **`Terminal`, Selective L2 (`s == d_A`), and `ReducedEvaluation` placement:** Split into dedicated **PR 4 (`gp/p4-terminal-and-tail`)** between non-terminal fold wiring (PR 3) and planner/evidence (PR 5), keeping PR 3 compact and easy to audit while ensuring PR 5's benchmarks already capture the full terminal EOR + `psi_embed` elimination.
3. **Stage 2 (`v9` deletion):** Bundled at the end of the stack as **PR 6 (`gp/p6-v9-cutover-delete-eor`)** so PRs 1-5 can merge cleanly onto `main` without breaking `v8`, while the complete `v9` cleanup is ready for immediate review and tested end-to-end on `gp/e2e`.
