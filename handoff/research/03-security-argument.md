# 03 — Akita security argument and exact norm requirements

Scope: what the written security argument needs a norm bound on, in which norm, for which SIS instance, how it is enforced today, and what changes under an "exact L2 everywhere" design.

Refs read (all read-only): `main` = `/home/user/akita` @ `08043b3aa`; `origin/dev` @ `e70338cda` (`/home/user/wt/dev`); `origin/whiteout/e2e` @ `5658dae25` (`/home/user/wt/whiteout-e2e`); `origin/docs/security-claims` @ `342e8c79f`; `origin/quang/security-claims-revisions` @ `ba0e0a7e6`.

Conventions: **[repo]** = stated in a repo doc or code at the cited location. **[inferred]** = my reasoning, not written in the repo. Paths without a prefix are relative to `/home/user/akita` (main).

---

## 0. Headline findings

1. **The user's claim is CONFIRMED** against everything written in the repo: the binding/extraction argument needs norm bounds on **z (un-decomposed fold response)**, **t̂** and **ê**. It does **not** need a norm bound on **ẑ**. ẑ's digit range is used today only as the *mechanism* that certifies a bound on `z = G·ẑ` (and, on the existing L2 route, as the *no-wrap* argument).
2. **Main already ships an exact L2 proof on z** ("selective L2", PR #369, `specs/selective-l2-fold-security-sizing.md`), with exactly the two-stage shape the user describes: Stage 1 proves `S = Σ z(x)²` and reduces it to virtual evaluations of z, Stage 2 binds those to the committed ẑ digit planes. It is restricted (fold level ≥ 3, one claim, one chunk, basis ≥ 8), it **keeps the digit range proof**, and it has **no L2 for t̂/ê** (B and D are L∞-only).
3. **The wrap-around problem is the real blocker for dropping the range proof.** Today no-wrap comes from the ẑ digit range (`Direct` shape if `N·z_max² < q`, else `LimbGram`). Remove the range proof and that argument is gone; the documented replacement is the structured projection's *integer lift* (`Q_z < q`), which is exactly what Whiteout's completion proof uses.
4. **The full proof is not in the repo.** The repo cites the private paper (`sections/akita/9_core_security.tex`) for the weak-binding extraction. The repo text is a consistent summary, not a proof. Gaps are listed in §8.
5. **Whiteout today forbids L2 on masked levels** (`"is masked on an L2 route"` is an admission error) and makes masked folds *one-shot* (no nonce retry, 2^-136 failure target). Both facts constrain the masked-fold design.

---

## 1. Relation proven per fold, relaxed relation extracted, extraction strategy

### 1.1 Objects (single group, single claim) — `book/src/how/proving/akita-fold.md`

- Source blocks `s_b` (inner digit rings), `F_{p,b} = Σ_a G_a^in s_{b,p,a}` (eq. 1, :219-223).
- Inner image `t_b = A s_b` (eq. 2, :229-234); outer digits `t_{b,ρ} = Σ_h G_h^out t̂_{b,ρ,h}` (eq. 3, :239-244); semantic commitment `u = B t̂` (eq. 4, :250-255).
- Partials `E_b = Σ_p Q_p F_{p,b}` (eq. 5), digits `E_b = Σ_h G_h^open ê_{b,h}` (eq. 6), opening commitment `v_D = D ê` (eq. 7, :294-299).
- Fold response `z_{p,a} = Σ_b c_b s_{b,p,a}` (eq. 9, :381-386), digitized `z_{p,a} = Σ_f G_f^fold ẑ_{p,a,f}` (eq. 10, :596-601).
- Next committed witness `ẑ ‖ ê ‖ t̂` (eq. 11, :605-612).

### 1.2 The four relation families (what Stage 2 proves over the committed digits)

```
(12a) Σ_{b,h} c_b G_h^open ê_{b,h}   = Σ_{p,a,f} Q_p G_a^in G_f^fold ẑ_{p,a,f}      akita-fold.md:648-657
(13)  Σ_{b,h} c_b G_h^out  t̂_{b,ρ,h} = Σ_{p,a,f} A_{ρ,(p,a)} G_f^fold ẑ_{p,a,f}     akita-fold.md:709-718
(14)  B t̂ = u                                                                       akita-fold.md:734-741
(15)  D ê = v_D                                                                     akita-fold.md:756-763
```

Key structural fact **[repo]**: ẑ enters (12a) and (13) **only through `z = G^fold ẑ`**. "Equations (9a), (9b), and (9e) are identities among recomposed values; they do not yet use the opening digits ê, the outer digits t̂, or bounded digits for z" (:589-591). The doc's stated reason for decomposing z at all: "The next-level committed witness contains digit rings rather than z itself so that its shortness is certified for the Module-SIS binding argument" (:591-594).

Terminal level: z, E_b, t_b are sent in clear; checks are `Σ c_b E_b = Σ Q_p G_a^in z_{p,a}` and `A z = Σ c_b t_b` (`book/src/how/verifying/terminal.md:70-89`). "Their binding argument also needs the response to be short" (:151-152). E_b and t_b are sent *recomposed*, with no B/D matrix and no digit bound (:58-60).

### 1.3 Extraction strategy **[repo]**

Coordinate-wise special soundness (CWSS) over an accepting transcript tree, `book/src/foundations/pcs-and-binding.md:141-221` and `specs/transcript-grinding.md:269-313`:

- Coordinates are `(claim, block)` pairs, `W_{j,g} = num_claims · num_live_blocks`; a fold needs `1 + Σ_g W_{j,g}` children (pcs-and-binding.md:171-178, :216-218).
- Binary CWSS: "a common prechallenge prefix and, for each coordinate, a pair of accepting children that agree everywhere else. Each child has its own complete accepting subtree for the later ring, range, norm, relation, and recursive checks… These strong checks recover exact native-ring identities and verifier-certified response bounds below each child. If the children open a common commitment path differently, the commitment maps give a scheduled matrix collision. Otherwise, subtraction cancels every unchanged fold term." (pcs-and-binding.md:200-212)
- The extracted object for one changed pair with unit difference δ (transcript-grinding.md:295-299):

  ```
  δ s = z^(1) − z^(0),    A s = G t̂,    e = L(G s)
  ```

- Role of challenge-difference invertibility: "The production LS18 condition makes every nonzero difference of accepted sparse challenges a unit, including its packing embedding" (transcript-grinding.md:303-304; `book/src/how/security.md:409-419`).
- **The extracted source is not short**: "The extracted source need not be the honest canonical digit decomposition or short after division. For the collision reduction, cross-multiply the two unit differences against their accepted, bounded responses before centering the resulting kernel vector. This uses the verifier-enforced digit/range and, when selected, physical-L2 bounds; it does not assume that unit division preserves a norm." (transcript-grinding.md:306-311)
- Explicit statement of what the bounds constrain: "These bounds constrain accepted responses, not the norm of an extracted source after division by a challenge difference." (transcript-grinding.md:239-240)

### 1.4 The relaxed relation: weak opening (Hachi Lemma 7) **[repo]**

`specs/archive/2026-Q3/weak-binding-norm-fix.md:397-413`:

```
weak opening of u:  (s_i, t̂_i, c_i)  with
   ‖c_i · s_i‖_inf ≤ β̄ ,  ‖c_i‖_1 ≤ ω̄ ,  c_i ∈ R_q^× ,  A·s_i = G·t̂_i
   B·[t̂_1;…;t̂_{2^r}] = u ,  ‖[t̂_1;…;t̂_{2^r}]‖_inf ≤ γ̄

Lemma 7: two weak openings with s_j ≠ s'_j  ⇒  z with [A | B] z = 0,
   0 < ‖z‖_inf ≤ max( 2·ω̄·β̄ , 2·γ̄ ).
```

- **B/D half (`2γ̄`)**: "If [t̂_i] ≠ [t̂'_i], this is a direct witness difference… No challenge multiplication here" (:418-421).
- **A half (`2ω̄β̄`)**: "The opening only bounds ‖c_i s_i‖_inf, not ‖s_i‖_inf, so the extractor uses the cross-multiplication `z_i = c'_i·(c_i s_i) − c_i·(c'_i s'_i) = c_i c'_i (s_i − s'_i)`" (:422-431).

In Akita, `c_i` is a **challenge difference** and `c_i s_i` is a **fold-response difference** (:54-67):

```
z_A = c̄'·(c̄·s) − c̄·(c̄'·s'),   size governed by ‖z^(ℓ,i) − z^0‖_inf
```

"Dividing the response by the ring unit c̄ does not recover ‖s‖_inf (negacyclic division is not norm-preserving), and the range / one-hot / booleanity checks bind the *honest committed table*, not the *extracted* quotient." (:61-64)

Framework pointer **[repo]**: "a random-linear fold is a *weak* reduction whose relaxed binding is Module-SIS at norm 4·T·B…; a norm check is a *strong* reduction that makes the output witness short for the next input but does not lower the current fold's binding norm" (SuperNeo ePrint 2026/242, cited at :112-123). "The Akita-specific batched statement and proof live in the private Akita write-up and are not reproduced here." (:122-123)

### 1.5 Role of the challenge norm

- L∞: Young `‖a·b‖_inf ≤ ‖a‖_1·‖b‖_inf` ⇒ the L1 norm `κ_1` of the challenge (`specs/selective-l2-fold-security-sizing.md:257-262`).
- L2: `‖a·b‖_2 ≤ ‖M_a‖_{2→2}·‖b‖_2` ⇒ the operator norm `γ = max_j |c(ζ_j)|` (:401-410). `γ = κ_1` when no certified operator-norm policy exists (:278-280).
- Certified op-norm families: D64 shell (31,11), γ = 18; D128 shell (31,0), γ = 13; both ≥ 128 bits of accepted support (:416-437).
- The factor 8 (:264-276): "1. Taking the difference of two challenges. 2. Taking the difference of two responses. 3. Adding the two denominator-clearing products."

---

## 2. Per-object norm requirements

| Object | (a) Bound used in security argument? | (b) Norm today | (c) Where used | (d) Enforcement today | (e) Slack |
|---|---|---|---|---|---|
| **z** (fold response, no hat) | **YES** | L∞ (default) or squared L2 (selective) | A-role weak-binding collision, kernel of **A** | L∞: Stage-1 range proof on ẑ digits ⇒ `z ∈` balanced `δ`-digit interval. L2: Stage-1 `Σ z²` sumcheck + Stage-2 Z-virtualization + public `S ≤ S_max`. Terminal: decoded and checked directly | L∞: extraction factor `4κ_1` on the digit *diameter*, plus digit round-up and union-bound tail. L2: `8γ` on `√S_max`; cap is 1.03·40/39 over the modeled mean |
| **t̂** | **YES** | L∞ | B-role collision, kernel of **B** (`u = B t̂`) | Stage-1 range proof (same alphabet as the whole witness) | factor 2 only (`2γ̄ = b − 1`) |
| **ê** | **YES** | L∞ | D-role collision, kernel of **D** (`v_D = D ê`) | Stage-1 range proof | factor 2 only (`b − 1`) |
| **ẑ** | **NO (not as a security premise)** | — | Only as the certificate for `z = Gẑ`, and as the no-wrap premise of the current L2 proof | Stage-1 range proof | n/a |
| Source digits `s_b` (witness/message digits) | **NO** at a committed level. Only `c̄·s` (= response difference) is bounded | — | — | Root: producer-side `commit` check, not a verifier check | n/a |
| Compression digits (F/H chain) | **YES** | L∞ = 1 | Six rank-one compression cells | Stage-2 `{−1,0}` constraint | exact |
| Quotient digits R̂ (quotient-lifting mode) | **Unclear / likely NO [inferred]** | range-checked today | divisibility witness only | Stage-1 range proof | — |
| Alignment coordinates | **NO** for the current level | range-checked | feed the successor's response | Stage-1 range proof | — |
| Terminal `E_b`, `t_b` | **NO** | none | read in clear | none | — |
| Opening rows / `w` | The "W" role in older specs is the opening-digit (D) role; see ê. No separate object. | | | | |

### 2.1 z — CONFIRMED needed, in the un-decomposed form

- "The only norm the extractor certifies for that difference is the fold bound" (`weak-binding-norm-fix.md:58-61`).
- "the physical Z coefficients used by the security calculation" (`book/src/how/security.md:268-270`); "The verifier proves or computes the norm of the same physical response that the A role SIS reduction uses" (selective spec, invariant 4, :1307-1308).
- The L2 quantity is `S = sum_i z_i^2`, "where the index covers every physical A response coefficient exactly once. It is not a per-row norm, a per-chunk norm, or a matrix-column average." (selective spec :208-215)
- Code: `norm_bound.rs:1-6` — "The folded witness `z` is decomposed (not Ajtai-committed), so it has no SIS bucket."

### 2.2 t̂ and ê — CONFIRMED needed

- Lemma 7 carries `‖t̂‖_inf ≤ γ̄` explicitly and prices B/D at `2γ̄` (`weak-binding-norm-fix.md:404, :418-421, :449-452`).
- D: "Together with the boundedness of ê and Module-SIS binding, this prevents the prover from adapting the partial-evaluation digits after learning those challenges." (`akita-fold.md:773-777`)
- Why they are needed in the tree **[inferred from pcs-and-binding.md:200-208]**: each child commits its *own* next witness `(ẑ, ê, t̂)` after the fold challenge. Children share `u` and `v_D`. Per-child bounded `t̂`, `ê` plus B/D binding force them equal across children, otherwise "the commitment maps give a scheduled matrix collision". Only then does subtraction give `δ·t_j = A(z^(1) − z^(0))`.

### 2.3 ẑ — CONFIRMED not needed as a norm premise

Three independent supports:

1. **Algebra [repo]**: relations (12a) and (13) depend on ẑ only via `Gẑ`. Nothing in A/B/D takes ẑ as a short input at the *current* level.
2. **Binding of ẑ comes from the next level [repo]**: ẑ is a segment of the next witness. That witness is committed by the next level's A/B, and "Every committed level is priced at the fold response" (`weak-binding-norm-fix.md:77-78`). The next level's A-collision is priced from the *next* response `z'`, not from `‖ẑ‖`. The earlier design that priced A from the committed witness norm ("anchored") is recorded as unsound (:41-67).
3. **Explicit doc statement [repo]**: extracted sources "need not be … short after division" (transcript-grinding.md:306-307).

So the user's reading holds: ẑ is "some decomposition that recomposes to a short z"; what binds it is the next level's own norm proof on `z'`, `t̂'`, `ê'`. **[inferred]** The only reasons ẑ must be small are (i) honest-prover completeness and cost at the next level (`‖z'‖² ≈ q_c·‖w'‖²`), and (ii) the current no-wrap argument (§5).

Caveat **[inferred]**: the repo never states "ẑ needs no bound" in one sentence. It follows from the three points above.

### 2.4 Source digits s_b

- Committed level: not bounded by the verifier; the argument works with weak openings (§1.4).
- "Only the **terminal cleartext level** is genuinely anchored: its witness is revealed and read directly" (`weak-binding-norm-fix.md:65-67`).
- Root source: `commit` rejects sources above the representable envelope or the declared bound (`book/src/how/security.md:342-348`); this is a producer obligation, and it protects the L2 caps frozen in the suffix (completeness), not binding.

---

## 3. The SIS instances

Scalarization for all roles **[repo]**: rank `r`, ring dim `D`, width `w` ⇒ `n = r·D`, `m = w·D` (`book/src/how/security.md:86-89`; selective spec :357-373). Modulus = the base-field prime (q32 / q64 = 2^64 − 59 / q128 = 2^128 − 0x6a23801f). Policy `Quantum169BitADPS16`.

| Matrix | Kernel vector | Bound β today | Code |
|---|---|---|---|
| **A (Inner), L∞ route, committed level** | `c̄'·Δz − c̄·Δz'` | `β_∞ = ceil_cell( 4·κ_1·C·(2^{ℓ·δ_fold} − 1) )`, `C` = response chunks | `norm_bound.rs:206-238`; `security.md:238-243` |
| **A, L∞ route, raw cap (terminal)** | same | `β_∞ = 8·κ_1·Z_inf` | `norm_bound.rs:64-72, :156-185` |
| **A, L2 route** | same | `β_2² = pow2_bucket( 64·γ²·S_max )`, bucket ≤ 2^84 | `norm_bound.rs:101-109`; `l2_table.rs:45-60` |
| **B (Outer)** | `t̂ − t̂'` | `β_∞ = 2^{log_basis_open} − 1` | `norm_bound.rs:28-45`; `akita-schedules/src/audit.rs:369-381` |
| **D (Open)** | `ê − ê'` | `β_∞ = 2^{log_basis} − 1` (shared D basis) | `audit.rs:382-392` |
| **F/H compression** | digit difference | `β_∞ = 1`, rank 1, fixed max widths | `sis/compression.rs:9-31` |
| Precommitted-group A | same as A | L∞ only ("Precommitted A matrices remain Linf", selective spec :1058) | `audit.rs:165-170` |

Notes:

- The asymmetric-interval correction **[repo]**: the digit-certified price is `4·ω·(b^δ − 1)` because the difference of two accepted recompositions has diameter `b^δ − 1`; `8·ω·Z` applies only to a raw symmetric cap (`weak-binding-norm-fix.md:29-35`).
- No Hachi logical-to-physical factor at the A boundary (selective spec :325-353), and no extra √width in the Euclidean length (:355-373).
- The L∞ table is a native infinity-norm (LGSA) estimate, not an L2 estimate at `B√m`; it also includes the Euclidean baseline as an attack (`security.md:32-34`).
- A-cell guards: q32 `2^28 − 1`, q64 `2^41 − 1`, q128 `2^44 − 1` (`security.md:68-73`). L2 table: collision² keys `2^1 … 2^84`, D32–D512 only (selective spec :1071-1077).
- Sample current weakest instances (`specs/evidence/sis-nist-level3/catalog-security.tsv`): all 115 rows are **root-fold A, L∞**, e.g. `linf:835380` (D512/1024/2048), `linf:53477172` (dense), `linf:27380416308 ≈ 2^34.7` (fp64 dense, D2048). The root fold is where the L∞ price is heaviest and where L2 is currently *not* eligible.

Whiteout tail (ZK) for comparison **[repo, whiteout]**: `collision_l2_sq = WEAK_OPENING_FACTOR² · H_z` with `WEAK_OPENING_FACTOR = 8 · LIFT_OP_NORM_BOUND = 8·192` (`/home/user/wt/whiteout-e2e/crates/akita-params/src/zk/transport.rs:9-11`, `l2_plan.rs:388-390`). Same `8·Γ·‖z‖` shape; z is the un-decomposed Σ-response.

---

## 4. How an exact L2 bound changes each β

### 4.1 A role (z)

```
today, L∞ :  β_∞  = 4·κ_1·C·(b^δ − 1)          (accepted envelope, not honest norm)
exact L2  :  β_2² = 64·γ²·S_max                 (S_max ≥ ‖z‖²)
```

Slack the L∞ route carries that exact L2 removes:

1. **Digit round-up [repo]**: security prices "the full range represented by that depth", not the honest cap (selective spec :288-292). The representable envelope can be far above the honest cap ("by 256x at some shipped geometries" for the committed source, `security.md:329-331`).
2. **Union-bound tail [repo + computed]**: honest L∞ cap `t*² = 2·B·q_c·s_inf²·ln(2N/(1−p))` (`fold-linf-rejection.md:63-67`). For uniform digits (`s_inf = b/2`, rms `b/√12`) this is `(t*/σ)² = 6·ln(16N/7)`: 8.5σ at N = 2^16, 9.4σ at 2^20, 11σ at 2^28 **[computed]**.
3. **κ_1 → γ [repo]**: L1 norm 31 vs operator norm 13 at D128 (factor 2.4); L1 norm 53 (shell (31,11)) vs 18 at D64 (factor 2.9).
4. **Worst case over all coordinates [inferred]**: L∞ SIS prices every one of the `m·D` coordinates at the maximum simultaneously.

What exact L2 does **not** remove: the `8γ` extraction factor.

What a JL-style *approximate* L2 bound would cost **[inferred, from LaBRADOR]**: a constant slack on the norm (LaBRADOR: `√(128/30) ≈ 2.07`). The structured-projection + exact-L2 pattern avoids this: the projection is used **only** for the no-wrap premise, and the SIS price uses the exact `S ≤ S_max`.

### 4.2 B and D roles (t̂, ê)

```
today, L∞ :  β_∞  = b − 1
exact L2  :  β_2² = 4·T_max  (B),   4·E_max  (D),     T_max ≥ ‖t̂‖²,  E_max ≥ ‖ê‖²
```

- Honest energy **[repo]**: uniform balanced digit second moment `(b² + 2)/12`, top plane narrower (selective spec :713-722). So `‖t̂‖² ≈ n_t·(b²+2)/12`.
- **Verdict: UNCLEAR whether L2 lowers B/D ranks at equal basis [inferred].** Uniform digits fill the L∞ box, so L∞ is their natural norm. Rough estimate: the exact-L2 collision radius is `≈ 0.58·b·√n`; an attacker targeting the L∞ box `b − 1` needs coordinates of std roughly `b/4.5`, i.e. L2 radius `≈ 0.22·b·√n`. That suggests L2 is slightly *worse* for B/D per digit at the same basis. This needs an estimator run, not a guess.
- **Where L2 clearly wins for t̂/ê [inferred]**: the Stage-1 range polynomial has degree `b/2` and the level basis is restricted to `b ∈ {4,8,16,32,64}` (`sumcheck-stages.md:57-62, :101-103`). Exact L2 has no such limit, so the basis for ê/t̂ (and ẑ) becomes a free planner parameter bounded only by SIS rank and the integer-lift condition. Fewer digits ⇒ shorter next witness ⇒ smaller B/D widths. This is the "less decomp" gain.
- Deterministic completeness **[inferred]**: `T_max = n_t·(b/2)²` never fails (costs √3 in norm over the mean).

### 4.3 Completeness: can L2-only give a *provable* bound?

- **[repo]** `E[‖c·s‖² | s] = E[‖c‖²]·‖s‖²` "is exact when challenge covariance is scalar" (selective spec :633-652). With `S_max = (1+ε)·q_c·M`, Markov gives per-nonce acceptance ≥ ε/(1+ε), distribution-free, *conditional on M bounding the true source energy* (:784-806).
- Today `M` is a *modeled* typed estimate with a 3 % empirical envelope (:779-781). The heuristic pieces are listed at :1253-1270.
- **[inferred]** With exact L2 on z, ê, t̂ at every level, `M` for the next level can be replaced by *certified* caps (`S_max + E_max + T_max`, plus a deterministic bound for whatever ẑ decomposition remains; with no z decomposition `‖ẑ‖² = ‖z‖² ≤ S_max` exactly). That removes the typed-moment model, the rounded-normal Z-digit model, and the Gaussian-slab Linf model. The user's "provable completeness" expectation is plausible.
- **Remaining non-proved step [repo]**: for the op-norm-filtered families the covariance is only *measured* to be scalar ("covariance defect was about 0.07 percent", :442-455). A provable bound needs either unfiltered challenges (`γ = κ_1`, a worse SIS price) or a proof of the covariance.
- Multi-group folds **[repo]**: "no exhaustion bound is claimed for a multi-group fold" (`akita-fold.md:578-587`).

---

## 5. Modular wrap-around

### 5.1 The issue

`Σ x_i² = v` proved over F_q shows the norm only mod q. Two layers are needed: (i) the centered integer representative of each `x_i` is small enough that `Σ x_i² < q` over ℤ; (ii) the claimed `v < q`.

### 5.2 What main does today **[repo]**

No-wrap is derived from the **ẑ digit range proof**:

- "If the largest square sum allowed by the response digit ranges is strictly below the base-field modulus, Stage 1 proves `S = sum_x z(x)^2` directly in the field. The public digit bounds make the field equality an integer equality because wraparound is impossible. The prover cannot justify direct mode merely by reporting a small S." (selective spec :481-492)
- Code: `Direct` requires `physical_response_len · z_max² < q` with `z_max = Σ_f (b/2)·b^f` (`physical_l2.rs:265-293`).
- Otherwise `LimbGram`: per-block limb inner products `I_jk = Σ_x ẑ_j(x)·ẑ_k(x)` with `block_len·(b/2)² < q/2`, unique centered lift, integer reconstruction `S_block = Σ_j B^{2j} I_jj + 2Σ_{j<k} B^{j+k} I_jk` (selective spec :494-535; `physical_l2.rs:295-316`; verifier `crates/akita-verifier/src/stages/physical_l2_norm.rs:163-200`). Block length is capped at 4096 (`physical_l2.rs:5-11`).
- "It does not add four-square slack, carry witnesses, or a field inequality proof." (:167-168) and "Four-square inequality proof: The verifier needs an exact integer norm followed by a public integer comparison." (:1414-1418)

**Consequence [inferred]**: invariant 7 ("The existing digit range proof remains on recursive L2 routes", :1311) is load-bearing for no-wrap. An L2-*only* design must replace it.

### 5.3 The projection integer lift **[repo: `crates/akita-projection/src/plan.rs`]**

`ProjectionPlan` (present on main, dev and whiteout) certifies, for bounds `(H_z, z_abs_cap, honest_abort_bits)` (:1-21, :609-650):

```
1. Honest cap:    C_z = ceil(H_z · M_num / 2^32)          per-group projected squared-norm cap
2. Integer lift:  Q_z = ceil((C_z + 1) · 2^64 / rho_lb_num)
                  require  Q_z < q   and   2^nu_z · Q_z < (q − Q_z)^2
```

"136-bit integer-lift soundness" (`lib.rs:5-7`); `CERTIFIED_SOUNDNESS_BITS = 136` (`plan.rs:62-64`). Domains `nu_z ∈ 10..=26` (:49-53). The verifier checks every `|y_{g,j}| ≤ floor(√C_z)`, every group `Σ_j y² ≤ C_z`, and `B_z ≤ H_z` (`codec.rs:3-13, :38-66`).

Reading **[inferred]**: if the centered witness has `‖z‖² > Q_z`, some group exceeds `C_z` except with probability 2^-136. So acceptance ⇒ `‖z‖²_ℤ ≤ Q_z < q`, and the field identity `Σ z² = B_z` with `B_z ≤ H_z < q` is an integer identity. The **enforced** bound for SIS pricing is the exact `B_z ≤ H_z`; `Q_z` is only the no-wrap premise. The formal statement is in the external Lean repo (`plan.rs:25-29`), not in this repo.

### 5.4 Condition for 64-bit and 128-bit q **[computed from the pinned certificates]**

`Q_z / H_z = (M_num / 2^32) / (rho_lb_num / 2^64)`; the condition is `H_z < q / (Q_z/H_z)`:

| Topology | ρ | Q_z/H_z @ abort 2^-40 | @ 2^-128 | max H_z, q64 (2^-40 / 2^-128) | max H_z, q128 |
|---|---|---|---|---|---|
| 4g × (43,43,40), 3L (primary, nu ≥ 14) | 16.57 | 2^12.65 | 2^14.80 | 2^51.4 / 2^49.2 | 2^115.4 / 2^113.2 |
| 4g × (43,40), 2L (nu 10–13) | 2.19 | 2^10.43 | 2^12.07 | 2^53.6 / 2^51.9 | 2^117.6 / 2^115.9 |
| 4g × (64,64), 2L (Q64 fallback) | 85.3 | 2^5.93 | 2^7.36 | 2^58.1 / 2^56.6 | 2^122.1 / 2^120.6 |
| 4g × (56,56,56), 3L (Q64 fallback) | 606.5 | 2^8.29 | 2^10.24 | 2^55.7 / 2^53.8 | 2^119.7 / 2^117.8 |
| 2g × (128,128), 2L (Q64 fallback) | 351.3 | 2^5.26 | 2^6.38 | 2^58.7 / 2^57.6 | 2^122.7 / 2^121.6 |
| 1g × (384,384), 2L (Q64, whiteout) | 4954 | 2^3.92 | 2^4.65 | 2^60.1 / 2^59.4 | 2^124.1 / 2^123.4 |
| 1g × (512,512), 2L (Q64, whiteout) | 10055 | 2^3.60 | 2^4.25 | 2^60.4 / 2^59.8 | 2^124.4 / 2^123.8 |

So roughly: **q64 ⇒ ‖x‖₂ ≲ 2^25 – 2^30; q128 ⇒ ‖x‖₂ ≲ 2^57 – 2^62**, depending on topology and abort tier. The second condition `2^nu·Q_z < (q − Q_z)²` is slack whenever `Q_z ≪ q`.

Two other ceilings **[computed]**:

- L2 SIS table cap `64·γ²·S ≤ 2^84` ⇒ `S ≤ 2^70.6` (γ = 13), `2^68.1` (γ = 31). This binds before the lift condition on q128.
- SIS non-vacuity `8γ‖z‖ < q` ⇒ `‖z‖ < 2^57.3` (q64), `2^121.3` (q128). Never the binding constraint.

### 5.5 Plausible honest norms **[computed; uniform-digit model, q_c = 31]**

| Object | ‖·‖² | q64 lift (≈2^49–2^60) | q128 lift | L2 table (S ≤ ~2^70) |
|---|---|---|---|---|
| z, one-hot root, 2^30 hot entries | 2^35 | OK | OK | OK |
| z, one-hot root, 2^36 | 2^41 | OK | OK | OK |
| z, dense root 2^26 × 32 digits base 2^4 | 2^40.4 | OK | OK | OK |
| z, dense root 2^26 × 16 digits base 2^8 | 2^47.4 | OK | OK | OK |
| z, dense root 2^26 × 8 digits base 2^16 | 2^62.4 | **fails** | OK | OK (near cap) |
| z, dense root 2^26 × 4 digits base 2^32 | 2^93.4 | fails | OK | **exceeds table** |
| z, dense root 2^26 × 2 digits base 2^64 | 2^156 | fails | **fails** | exceeds |
| t̂/ê, n = 2^20, base 2^6 | 2^28.4 | OK | OK | OK |
| t̂/ê, n = 2^20, base 2^16 | 2^48.4 | marginal (topology-dependent) | OK | OK |
| t̂/ê, n = 2^20, base 2^32 | 2^80.4 | fails | OK | 4S = 2^82.4, at the cap |

Takeaways **[inferred]**:

- On **q64** a single field-level square sum caps the per-claim energy near 2^50–2^60. Large first-fold bases need the norm claim split into blocks or limbs (the existing `LimbGram` idea, but with projection-based rather than range-based per-block bounds), or the projection run per block. `nu_z ≤ 26` also caps the projected domain at 2^26 coordinates.
- On **q128** the lift is generous; the L2 SIS table (2^84, D ≤ 512) is the practical limit and would need extending.
- "No decomposition at all" in the first fold is not reachable for full-width field elements on either field; some decomposition remains, set by `min(lift, SIS table/rank)`.

---

## 6. ZK mode (Whiteout)

### 6.1 What the branch does **[repo, whiteout/e2e]**

- Docs are not updated: `book/src/how/security.md` is byte-identical to main, and `book/src/roadmap/zero-knowledge.md` still says Akita has no ZK. The argument lives in code comments that cite an external Whiteout spec (`wo:sec:response-proof`, `wo:thm:aerie-proj`, `wo:lem:response-reduction`; `crates/akita-zk-common/src/completion/mod.rs:4-6`), which is not in the repo.
- **Masked prefix** (levels `0..=cut_level`, default cut 3): "the ordinary fold prover over Akita's masked channel: every witness-dependent message goes out as `m̂ = m + p` with the next committed pads" (`crates/akita-prover/src/protocol/prove/masked.rs:1-8`). The digit range check stays (masked): `w_k_log_basis` is "the cut level's open basis, which its range check proves" (:58-59).
- **Admission rules for masked levels** (`crates/akita-params/src/zk/schedule.rs:3-17, :143-158, :227-244`):
  - "every masked level uses the ℓ∞ route, the quotient relation, open basis b = 8 for every group, one witness chunk";
  - `return Err(invalid("is masked on an L2 route"))` (:232) and `"is masked under reduced evaluation"` (:235);
  - "the fold response of every group is one-shot: the grinding plan schedules it with `nonce_bits = 0`, so no nonce precedes the fold challenges, and an out-of-range response aborts the proof instead of being retried";
  - fold digits sized for `FoldFailureTarget::OneShot { security_bits: 136, masked_folds }` (`zk/mod.rs:54-55, :237-261`).
- **Tail** (Σ-protocol + clear completion). The Σ-response z is public and simulatable: "Public Gaussian width, independent of the actual witness norm" (`crates/akita-zk-common/src/sigma/layout.rs:6`); `σ = ⌈4B⌉` from the *public* witness-norm bound `B²` (`zk/transport.rs:27-33`); `H_z = σ²·(n + 2√(89n) + 180)` and `H_z < q` required (`transport.rs:35-46`, `l2_plan.rs:55-58`).
- **Completion** (`completion/mod.rs:8-27`): (1) commit `Z` and `Aux` and absorb both roots **before** drawing `seed_Pi`; (2) send `(y_Pi, B_z)` in clear, verifier checks `B_z ≤ H_z` and group norms `≤ C_z`; (4) one fused degree-3 sumcheck:

  ```
  B_z + <λ, y_Pi> + γ_lin·b_η = Σ_x [ Z(x)·(Z(x) + (Πᵀλ)(x)) + γ_lin·(A_z(x)Z(x) + A_aux(x)Aux(x))
                                      + ζ·eq(τ_aux,x)·Aux(x)(Aux(x)+1) ]
  ```
  (`crates/akita-zk-common/src/sumcheck/fused.rs:10-21`); `sum_sq_z >= modulus || sum_sq_z > h_z_bound ⇒ InvalidProof` (:115).

  This is the "structured projection + exact L2" pattern: exact norm and projection consistency share one sumcheck, and there is **no range proof on Z**.

### 6.2 What Whiteout's written argument says about norm leakage

Very little, and only implicitly **[repo]**: norm and projection are revealed only for the Σ-response, whose distribution is independent of the witness; in masked levels no norm value is revealed at all (L∞ route, masked range check, no nonce retry). There is no prose on leakage through an L2 norm value.

### 6.3 What an L2 route in masked folds would need **[inferred]**

1. **Four-square slack.** `S = ‖z‖²` is witness-dependent and must not be public. Prove `‖z‖² + a² + b² + c² + d² = S_max` with `(a,b,c,d)` committed (Lagrange four squares); the public value is the schedule constant `S_max`. Same for `E_max`, `T_max`. Main rejected four-square only because, without ZK, a public S plus an integer comparison is simpler (selective spec :1414-1418).
2. **Masked projections.** The integer checks on `y_Π` (`|y| ≤ m_cap`, group norms `≤ C_z`) cannot be done on a pad-masked field element. The projection must be revealed in a simulatable form (e.g. `Π(z) + Π(mask)` with a committed short mask), and the integer-lift bound must absorb the mask (`Q_z` computed for `z + mask`). The slack variables must be inside the projected vector, since they also need a no-wrap premise.
3. **One-shot sizing.** No nonce retry on masked levels, so `S_max` must hold with failure ≤ 2^-136, not Markov's 1/40. This is where the "norm slack" is spent; the four squares hide how much of it was used. The deterministic envelope is always available but loose.
4. **Admission changes.** Remove `"is masked on an L2 route"`, revisit `MASKED_LOG_BASIS = 8` and the quotient-relation requirement, and re-derive pad counts for the new masked messages.
5. The security argument itself is unchanged in shape: bounds on z, t̂, ê; the proven bound is the public cap.

---

## 7. Open issues, TODOs, and audit-relevant statements

Soundness side:

- "These estimates price the instances. They do not account for the loss of the reduction from a successful prover to a Module-SIS solution." (`book/src/intro.md:207-209`)
- "Akita has no such field-address ledger… None of these is declared today." — no full-tree debit proof, no query budget, no polynomial-tree-size certificate, no SIS advantage at extractor running time (`intro.md:223-233`; `transcript-grinding.md:390-411`).
- Scalar estimator "does not price attacks that exploit ring or module structure, CRT splitting, subfield projection, or role-specific matrix structure" (`security.md:119-124`).
- No QROM analysis (`intro.md:237-241`).
- L2 table stops at D512 and 2^84 (selective spec :143-146, :1430-1435).
- Selective L2 restrictions: level ≥ 3, one claim, one chunk, basis ≥ 8, no precommitted group, evaluation-trace only (selective spec :941-960; `pcs-and-binding.md:180-187`). Packing "requires the Linf route".
- Chunked responses: A binds `z_sum`, priced at `C ×` diameter; "The selective L2 route remains restricted to one response chunk" (`security.md:228-252`).
- History of under-pricing in exactly this area: anchored A bound (2026-06-03), missing L1 factor, root-dense off-by-one, double-counted Hachi factor, asymmetric interval (`weak-binding-norm-fix.md:12-35, :258-328`).

Completeness side:

- Heuristic model pieces (selective spec :222-241, :1253-1270): rounded-normal Z digits, uniform E/T/R moments, Gaussian slab for Linf, pseudorandom setup prefix, 3 % envelope.
- "These measurements do not prove that all future witness distributions fit the model." (:1248-1251)
- Operator-norm families: covariance only measured (:442-455; `fold-linf-rejection.md:138-144`).
- Multi-group: no joint acceptance bound (`akita-fold.md:578-587`; `fold-linf-rejection.md:108-113`).
- Bounded L2 split search can miss better L2 candidates (selective spec :962-967).
- Deferred: deterministic setup-seed admission (:1420-1428).
- Alignment coordinates are range-checked but otherwise unconstrained; "range membership alone does not guarantee acceptance of every later fold" (`security.md:292-313`).

Docs branches: `origin/docs/security-claims` and `origin/quang/security-claims-revisions` are October snapshots with no merge base to main in this clone. Their "Norm bounds and weak binding" section is identical to main's; their CWSS text is an older version (indexed SHAKE per coordinate) that main superseded. Nothing norm-relevant is unique to them. `origin/dev` adds binary-commitment (q24) material to `security.md`, and one planner response-model identity (`TypedProtocolMomentsUniversalLinfFoldDigitsV1`, universal Linf digit depth on recursive levels) to the selective-L2 spec; neither changes the norm argument.

---

## 8. Gaps in the written argument (do not paper over)

1. **No proof in the repo.** The weak-binding lemma for the batched, recursive, chunked, multi-group case is "in the private Akita write-up". Every statement in §1–§2 is confirmed against summaries, not a proof.
2. **"ẑ needs no bound" is never stated outright.** It is a consequence of (12a)/(13) being linear in `Gẑ`, of the fold-response pricing rule, and of transcript-grinding.md:306-311.
3. **How range/norm identities transfer to the extracted witness.** The docs say strong checks "recover exact native-ring identities and verifier-certified response bounds below each child". The step from "sumcheck accepted on evaluation claims" to "the extracted next witness satisfies the range/L2 identity as integers" is asserted, and needs the complete (non-fold) challenge tree that the docs say is not yet accounted (§7).
4. **Projection soundness statement is external.** The repo pins certificates and inequalities; the theorem (what exactly `Q_z` bounds, and for which lift of a mod-q vector) is in external Lean/FastBool repos and the Whiteout spec.
5. **Quotient digits R̂ and alignment coordinates**: no doc says whether their range proof is a security premise. My reading is that neither is (R is an arbitrary F_q polynomial; alignment feeds only the successor response), but this is not written.
6. **L2 for B/D is not analysed anywhere.** No Euclidean pricing of `2‖t̂‖`, `2‖ê‖` exists; whether it lowers ranks is open (§4.2).
7. **Multi-claim and multi-chunk L2**: the L2 collision formula is only defined for one claim and one chunk. A global L2 design must define `‖z_sum‖` (prove it directly on the virtual sum, or pay Cauchy–Schwarz) and the batched-claim case.
8. **ZK**: no written argument on norm leakage for an L2 route in masked folds; the branch forbids the combination.

---

## 9. Implications for the proposed design (summary)

- **What to prove**: exact (integer) L2 caps on `z = Gẑ` (virtual), `ê`, `t̂`. Keep the `{−1,0}` constraint on compression digits (or give them an L2 claim). ẑ, R̂ and alignment need no bound for soundness.
- **Two-stage layout matches the existing code path**: Stage 1 = norm of virtual z, reduced to digit-plane evaluations; Stage 2 = relations + Z virtualization (today :551-582 of the selective spec) + new quadratic terms for ê and t̂, which are direct segments of the committed witness.
- **Replace the range proof's no-wrap role** with the projection integer lift; draw `seed_Pi` only after the next-level commitment is absorbed (Whiteout's "pre-seed commitment fixation").
- **SIS**: A at `64γ²S_max` at every level including the root; B, D at `4T_max`, `4E_max` (new Euclidean pricing; extend the L2 table past 2^84 and D512 as needed).
- **Planner**: basis is no longer capped at 64 by the range-polynomial degree; new constraints are `Q_z(H) < q`, `nu_z ≤ 26`, the L2 table range, and SIS rank growth with basis.
- **Remove current restrictions**: level ≥ 3, one claim, one chunk, no precommitted group, evaluation-trace only.
- **ZK**: four-square slack + masked projection + one-shot 2^-136 caps on masked levels; lift the "masked on an L2 route" admission error.
