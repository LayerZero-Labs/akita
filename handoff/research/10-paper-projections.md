# 10 — Projection papers checked against the plan (P1–P4) and against `akita-projection`

Read from the opencryptology.org copies in `/tmp/claude-0/s/069108245065/scratchpad/papers/oc/`:
FastBool 2026/3264 (full), Aerie 2026/2501 (§1.3, §2, §4, §5, App. A, C.1, C.4), TTRP 2026/2146 (§3, §4.1, tables),
RoK and Roll 2025/1220 (§2.2, Thm 1, §7), LaBRADOR 2022/1341 (§4, §5.2, Thm 5.1, §6), plus two papers the
task did not list but which turned out to be the direct sources: **Whiteout 2026/3534** (§2.5, App. B, App. C,
Table 11) and PikkuFold 2026/1809 (Thm 2, Table 1). Reader comments: `papers/oc/comments/*.json`.
Also read (data only) the READMEs / `docs/params.md` of `quangvdao/projection-certificates` and
`quangvdao/fast-bool` (`papers/gh-probe/`), because the crate cites them as the source of its constants.

Page numbers are PDF pages. "inferred" = my derivation, not a statement in a paper. "computed" = my own
numeric reproduction (`/tmp/claude-0/s/069108245065/scratchpad/work10/{check,grid,radix}.py`, floats unless
stated otherwise); nothing was built or run in the repositories.

---

## 0. Verdicts

| Claim | Verdict |
|---|---|
| P1 (family, soundness, completeness) | **Confirmed as a theorem statement** (Whiteout Thm 2.10 + Lemmas B.1/B.2; FastBool Thm 3.2). **But the constants pinned in `plan.rs` do not come from the published proof**: they are the "clipped-energy" certificate of `fastbool-params` (K = 681/1250, t = 2.5123), which no paper proves. Under the published bound (K = 21/40, t = 3, plus collapse term) the two primary shapes are fine with margin; the five Q64 fallback shapes are **not** at 2^-136 at their pinned ρ. No Lean theorem covers any Akita shape. Details §1.3. |
| P2 (only `Q < q` for a norm identity) | **Confirmed.** The second inequality is FastBool's Booleanity lift (Thm 2.1). Dropping it gains nothing measurable. §2. |
| P3 (one projection over `W`; segment sums; recomposition) | **(a) Confirmed** (immediate corollary; Aerie does exactly this). **(b) Sound** under `(Σ_j b^{2j})·(Q_W − 1) < q`; `max|z_i| < q/2` is implied, not a separate condition. Cauchy–Schwarz is worst-case tight; two tighter routes exist. Two of the plan's size limits are wrong for ν = 26. §3. |
| P4 (random-λ term in the same sumcheck, verifier contracts cores) | **Confirmed** by FastBool §2.3/§3.2, Aerie §4.3, Whiteout §4. Error 1/|E| for λ. §4. |

---

## 1. P1 — the theorem behind the certificate

### 1.1 Statement (the one the code implements)

**Whiteout Thm 2.10, p. 17** ("adapted from [Aerie Thm 5.1 and Lemma A.6]"):

> "Fix q, ν_z, a bound H_z < q on the squared norm of an honest response, and a structured ternary projection
> family Π with parameters (C_z, η_Π, ε_Π, δ_Π) as above. Assume Q_z := (C_z + 1)/η_Π < q and (14).
> 1. Soundness. For every vector z ∈ F_q^{2^ν_z} fixed independently of Π with E(z) ≥ Q_z,
>    Pr_Π[P_Π(Πz mod q; C_z) = 1] ≤ ε_Π.
> 2. Exact integer lift. If z ∈ F_q^{2^ν_z} satisfies E(z) < Q_z and Σ_x z_x² ≡ S_z (mod q) for an integer
>    0 ≤ S_z ≤ H_z, then E(z) = Σ_x ctr_q(z_x)² = S_z ≤ H_z over Z.
> 3. Completeness. For every integer vector z ∈ Z^{2^ν_z} with ‖z‖² ≤ H_z, Pr_Π[P_Π(Πz; C_z) = 0] ≤ δ_Π."

`E(x) = ‖ctr_q(x)‖²` (p. 11). `P_Π(y; C_z)` "checks in the clear that E(y_{Π,g}) ≤ C_z for every g ∈ [G_Π]" (p. 16).

**Whiteout Lemma B.1, p. 63–64** (per-group soundness, no shared terminal):
`Pr_Π[∀g, E(y_{Π,g}) ≤ C_z] ≤ Π_g (ε_{F,g} + F_{P,g}(η_Π))`, with `ε_{F,g} = 1 − Π_i(1 − 2^{-c_i})` and
`F_{P,g}(u) = Pr[Π_i Z^{(g,i)} ≤ u]`, `Z_c` having CDF `F_c(u) = min(1, K_L^c e^{t_Lap u})`, "verified in exact
rational arithmetic at t_Lap = 3 and K_L = 21/40" (p. 63, fact 3).

**Whiteout Lemma B.2, p. 64** (honest rejection): for integer z with ‖z‖² ≤ H_z and any integer r ≥ 1,
`Pr[reject] ≤ G_Π (H_z/C_z)^r Π_i (c_i/2)_r`, `(a)_r = a(a+1)…(a+r−1)`. "the planner sets C_z = ⌈H_z m/2^32⌉
for an order r and an integer m with (m/2^32)^r ≥ G_Π 2^t Π_i (c_i/2)_r … r = 27 at t = 40 and r = 58 at
t = 129 for the default shape".

**FastBool Def 3.1 + Thm 3.2, p. 11** is the same statement for bit vectors (‖s‖² ≤ n in place of H_z):
conditions (7) `f_i(τ_{i−1} − 1) ≤ (q−1)/2`, (8) `(Pr[Π Z_{c_i} < θ] + ε)^g ≤ 2^-136`,
(9) `g n^p Π_i (c_i/2)_p / C^p ≤ 2^-40`, `Q_0 = ⌈(C+1)/θ⌉`. Item 1: "For every s ∈ F^n with ‖s‖² ≥ Q_0, the
verifier accepts Ts with probability at most (Pr[Π_i Z_{c_i} < θ] + ε)^g ≤ 2^-136."

Mapping to the code: `rho` = η_Π = θ; `C_z`, `Q_z`, `H_z` as named; `mult_num/2^32` = m/2^32 of Lemma B.2.
I checked all 35 pinned `(abort_bits, moment_order, mult_num)` tiers of the seven topologies against Lemma B.2
in exact rational arithmetic: every one satisfies `(mult_num/2^32)^p ≥ g·2^abort·Π(c_i/2)_p` and is minimal
(computed, exact). So the **completeness side matches the paper exactly**.

### 1.2 Hypotheses, one by one

- **Field.** F = F_q, q an odd prime; `ctr_q` ∈ [−(q−1)/2, (q−1)/2] (FastBool §2 p. 5). No other condition on q
  than (14) and `Q_z < q`. FastBool's own schedules need q ≥ 52 bits at n = 2^34 (p. 14).
- **Vector.** Any vector of field elements. FastBool §2.2 p. 6: "A cheating prover may commit to arbitrary field
  entries, with no bound on its coordinates known in advance. We therefore require, for every fixed vector s".
  Aerie p. 16: "No width bound on S1 or e is assumed: the norm projection supplies the bound needed to establish
  the norm equations over the integers." The theorem bounds the **centered integer lift** of an arbitrary mod-q
  vector. `z_abs_cap` and the `i64` layer bounds in `plan.rs` are honest-prover arithmetic limits, not soundness
  hypotheses.
- **Order.** The vector must be fixed before the seed. FastBool Thm 2.2 p. 7: "Assume the commitment binds
  s ∈ F^n before T is sampled". Whiteout p. 62: "Whiteout enforces this order by absorbing cm_z before it
  derives seed_Π." Aerie p. 34: "The bound concerns acceptance jointly with a bad fixed input, not the
  probability of a bad input conditioned on acceptance. There is no union bound over signatures, coordinates,
  or input blocks."
- **Randomness.** Every entry of every core of every group i.i.d. with P(0)=1/2, P(±1)=1/4; groups independent;
  one core is reused on every fibre of the not-yet-contracted factors (FastBool §3.1 p. 8, Whiteout p. 62).
- **Seed expansion model.** Not a PRG assumption. FastBool p. 8: SHAKE256-derived per-core keys, AES-128-CTR,
  "If we model AES-128 as an ideal cipher with fresh random-oracle keys per core … any event on the expanded
  cores has probability at most Pr_iid[·]·Π(1 − N_i²/2^129)^-1". Aerie §5.1 p. 15: "Seed expansion uses
  independent, domain-separated random oracles with unbiased sampling." Whiteout p. 16: "The random oracle
  expands a projection seed into these entries, two bits per entry, and the implementation instantiates this
  expansion with ChaCha12."
- **Per-layer conditions = "Lemma A" / "Lemma B".** These are the two claims of **Aerie Lemma A.1 (p. 31)** with
  Aerie's inequalities (9): "2(t_{i+1} − 1) < t_i, f_i(t_i − 1) ≤ (p − 1)/2 (0 ≤ i < 5)", thresholds
  `m = ⌊√Θ⌋, t_5 = 2m+1, t_i = 2^{5−i} t_5`.
  - Lemma A = "Large Coordinates": "A fresh ternary matrix with c rows maps an array with a centered coordinate
    of magnitude at least t_i to an array whose every centered coordinate is less than t_{i+1} in magnitude with
    probability at most 2^-c." Whiteout p. 63 fact 1 adds the range: "Whenever 2(τ_{i+1} − 1) < τ_i ≤ (q+1)/2".
  - Lemma B = "Exact Reduction": "If every input coordinate has magnitude less than t_i, its output is exactly
    the unreduced integer output under Equation (9)."
  - FastBool restates them as Lemma 3.3 (Collapse) and Lemma 3.4 (No wraparound), p. 11, with the tighter
    `τ_i = 2^{L−i}⌊√C⌋ + 1`. The code uses Whiteout's (13): `τ_L = 2⌊√C_z⌋ + 1, τ_i = 2^{L−i} τ_L`, which is the
    "conservative" variant FastBool mentions under Table 2 (p. 15). With either choice Lemma A holds
    identically (τ_i = 2τ_{i+1}), so the code's Lemma A check can never fail; only Lemma B constrains radices.
  - Fan-in: `f_0 = r_1`, `f_i = c_i r_{i+1}` (Whiteout p. 63). Matches `c_in * radix` in `certify`.

### 1.3 Where the code's constants actually come from (important)

`plan.rs` pins `rho_exact = (1/1024)^L (33/32)^e` and claims e.g. "soundness <= 2^-136.039457" for
`4 × (43, 43, 40)`. `fast-bool/docs/params.md` (fetched) says:

> "The certificate builds the full distribution of the projected energy … on the geometric grid a = 1/1024,
> r = 33/32 … It uses the earlier clipped-energy scalar estimate Pr[E' <= zQ] <= K^c e^(tz) with
> K = 681/1250 and t = 25123/10000 (`Scalar::PAPER`; the published paper's Section 3 and Lean repository
> certify the same schedules and caps using K = 21/40, t = 3 with a collapse term and the no-overflow bound)."
> "The first four [checks: `9C < q^2`, `comparison_chain_never_clips`, `Q0 < q`, `n Q0 < (q − Q0)^2`] come from
> the earlier clipped-energy certificate."

I reproduced the grid computation (computed, floats):

| Shape | pinned e, ρ | clipped scalar (K=681/1250, t=2.5123, no collapse term) | **published bound** (K=21/40, t=3, + collapse; Lemma B.1) at the pinned ρ | largest ρ the published bound certifies at 2^-136 |
|---|---|---|---|---|
| 4×(43,43,40) | 767, 16.568 | 2^-136.039 (matches the code comment) | 2^-143.07 | 47.17 (e = 801) |
| 4×(43,40) | 476, 2.191 | 2^-136.058 (matches) | 2^-143.22 | 5.865 (e = 508) |
| 4×(64,64) | 595, 85.30 | 2^-136.14 | **2^-120.6** | 73.14 (e = 590) |
| 4×(56,56,56) | 884, 606.5 | 2^-136.42 | **2^-120.6** | 489.0 (e = 877) |
| 2×(128,128) | 641, 351.3 | 2^-137.18 | **2^-121.2** | 301.2 (e = 636) |
| 1×(384,384) | 727, 4954.5 | 2^-137.36 (code says 137.35) | **2^-88.6** | 3994 (e = 720) |
| 1×(512,512) | 750, 10054.7 | 2^-145.10 (code says 145.10) | **2^-66.3** | 8106 (e = 743) |

Consequences:

1. The 136-bit claim in the crate corresponds to a scalar bound and a "clipped-energy" composition that
   **no paper read here states or proves**. Aerie Lemma A.3 (p. 31–32) certifies only `sup_w h_3(w) ≤ 21/40`.
   Numerically `sup_w h_{2.5123}(w) ≈ 0.54054 ≤ 0.5448` (computed), so the scalar is very likely true, but it
   needs its own certificate and the clipped-energy proof needs a citable home. The code's check 5
   ("Comparison-chain non-clipping", `9·C_z < q²`, `9·Q_z·peak ≤ q²`, peak = Π 121·c_i/500) is the side condition
   of that unpublished proof; it appears in no paper.
2. For the two shapes the plan uses on the 128-bit field, the **published** theorem gives 2^-143 at the pinned ρ,
   so P1 holds for them via Whiteout Lemma B.1, and ρ could be about 2.7–2.8× larger: `Q/H` would drop from
   2^14.82 to 2^13.3 (129-bit tier) and from 2^12.65 to 2^11.1 (40-bit tier) for three layers, and from 2^12.08 to
   2^10.7 for two layers (computed, needs exact-rational re-certification). If the clipped scalar is combined
   with the collapse term instead, 4×(43,43,40) lands at 2^-135.93, just short of 136 (computed).
3. For the five Q64 fallback shapes the published bound fails at the pinned ρ. Re-certified under t = 3 they
   lose only 0.2–0.3 bit of `Q/H` (5–7 grid steps). The plan's "up to 2^60 with 256–512-output topologies"
   therefore rests on an unpublished bound today; either cite/prove the clipped-energy analysis or re-pin.
4. **Lean coverage.** `projection-certificates` README: theorems `falcon512/1024_projection_sound/complete`
   (Aerie's shape: four groups of four width-43 cores and a shared width-156 terminal) and
   `fastbool_p64/p128_sound/complete/lift` ("four independent chains … source lengths n = 2^k for 20 ≤ k ≤ 34",
   completeness "when the centered squared source norm is at most n"). FastBool p. 13: "Its chain shapes
   specialize Theorem 3.2 to the widths (43, 43, 43, 43, 40) with one terminal column"; "only the selected
   four-chain schedule is checked in Lean" (p. 15). **None of the seven Akita shapes, no H_z-parametrised
   completeness, and no n < 2^20 is Lean-certified.** `lib.rs`'s sentence "[Projection Certificates] formalizes
   projection soundness and completeness in Lean" is true of the method, not of these constants.
5. Whiteout p. 62 says the same in its own words: "Whiteout imports Aerie's proof method, not the 64-bit numeric
   constants of Aerie's own shape".

### 1.4 Remaining P1 details

- 160 outputs: FastBool Remark 3.8 (p. 14) shows a dense i.i.d. projection with any coefficient width needs more
  than 136 rows for 2^-136 (the vector (1/2, 1/2, 1/2, −1/2, 0, …) mod q).
- 2^-136 is a per-seed statistical bound for a fixed vector (§5).
- "no distributional assumption on z": correct, Lemma B.2 is Markov on the 2r-th moment for every integer z with
  ‖z‖² ≤ H_z. It degrades as `(‖z‖²/H_z)^r` with r = 27…58 (three layers), so `H_W` must be a true bound on the
  **whole** projected table (inferred).

---

## 2. P2 — which inequality is needed

Booleanity lift, **FastBool Thm 2.1, p. 6**: "Let Q_0 + √(nQ_0) < q. If ‖s‖² < Q_0 and Σ_i s_i(s_i − 1) = 0 in F,
then s ∈ {0,1}^n." Proof: "By Cauchy–Schwarz, 0 ≤ Σ_i x_i(x_i − 1) = ‖s‖² − Σ_i x_i ≤ ‖s‖² + √n‖s‖ < q."
`Q_0 + √(nQ_0) < q` ⇔ `n Q_0 < (q − Q_0)²` (given Q_0 < q). This is the code's second inequality; `fastbool-params`
names it `canonical_defect_no_wrap`. The `√(nQ_0)` term is the linear part `Σ x_i` of `x(x−1)`.

Norm lift: Whiteout Thm 2.10(2) (quoted above) assumes only `Q_z < q` and `0 ≤ S_z ≤ H_z`. **FastBool §6.3,
p. 25**: "If the projection certifies ‖s‖² < Q_0 < q and a sumcheck proves Σ_a s(a)² = v in F_q, then ‖s‖² is the
canonical representative of v." Aerie Lemma A.6 (p. 34–35) uses `E★ + n·2047² < p` (row norm = projected part +
range-checked part). Derivation: `Σ ctr(z_x)²` is an integer in [0, Q_z) ⊂ [0, q) congruent to S ∈ [0, q), so they
are equal.

So the plan is right, and Whiteout p. 65 confirms the second check is a planner habit, not a hypothesis: "At both
moduli the planner checks Q_z < q and 2^ν_z Q_z < (q − Q_z)²." Removing it only matters when
`q − Q < √(2^ν Q)`, i.e. the top 2^-19 (64-bit, ν = 26) or 2^-51 (128-bit) fraction of the range. A "norm-only lift
condition" in the plan extension is correct but worth no bits.

With a hidden norm (later ZK phase): FastBool §6.3: commit t bits of `e = β² − ‖s‖²`, prove
`Σ s² + Σ 2^k e_k = β²`, "If Q_0 + 2^t ≤ q, this identity holds over the integers". With four squares inside the
projected vector (Aerie projects `S1‖e`, §4.2 p. 12–13) the condition stays `Q < q` because the slack squares are
part of the certified energy (inferred from Lemma A.6).

---

## 3. P3 — one projection over the concatenated table

### 3.1 (a) Segment sums — sound

Corollary of Thm 2.10(2) (inferred, one line): for any index set T, `Σ_{x∈T} ctr(W_x)² ≤ E(W) < Q_W < q`, the
sumcheck value is congruent to it, the verifier checks the claimed integer `S_T ≤ C_T < q`, hence equality over Z.
Precedent: Aerie projects one concatenated virtual vector and then lifts **per-row** identities (§4.2 p. 12–13:
"The norm map acts on a virtual input that places S1(·, i) in the first n positions of a 2n-entry row, the four
entries of e(·, i) in the next four, and zeros elsewhere"; Lemma A.6 p. 34: "every rowwise norm identity holds
over the integers, padded rows have zero norm").

Conditions that follow: `H_W` (hence `C_W`, `Q_W`) is the honest energy of **all** of W (quotient digits,
alignment and padding included); the SIS-relevant caps stay the exact `C_Z, C_E, C_T`.

### 3.2 (b) Linear recomposition — sound, condition checked

Let `x_j = ctr(ẑ_j)`, `Z = Σ_{j<δ} b^j x_j ∈ Z^N`. The field vector `z = Σ b^j ẑ_j` reduces Z. Stage A proves
`Σ_u z(u)² = S_Z` in F_q with `0 ≤ S_Z ≤ C_Z < q`.

- It suffices that `‖Z‖² < q`. Then `‖Z‖² = S_Z` over Z, and each `|Z(u)| ≤ √S_Z < √q ≤ (q−1)/2`, so
  `Z = ctr(z)` automatically. There is no separate `max|z_i| < q/2` requirement (inferred).
- Cauchy–Schwarz per coordinate: `Z(u)² ≤ (Σ_j b^{2j})(Σ_j x_j(u)²)`, so
  `‖Z‖² ≤ (b^{2δ} − 1)/(b² − 1) · ‖ẑ‖² ≤ (b^{2δ} − 1)/(b² − 1) · (Q_W − 1)`.
  **Condition: `(b^{2δ} − 1)/(b² − 1) · (Q_W − 1) < q`.** The plan's `C·b^{2(δ−1)}·Q_W < q` is this with
  `C = (1 − b^{-2δ})/(1 − b^{-2}) ≤ 4/3`. It is tight in the worst case (planes proportional to b^j).
- K chunks summed with coefficients α_c on disjoint W coordinates: factor `(Σ_c α_c²)(Σ_j b^{2j})`. In general
  `‖L w‖² ≤ ‖L‖_op² ‖w‖²` and `‖L‖_op² ≤ max-row-ℓ1 × max-column-ℓ1` (inferred).
- Precedent for bounding a virtual linear image by Cauchy–Schwarz from the projection bound: Aerie Lemma A.6
  (p. 35), `|Δ^Z_{j,i}| ≤ ⌊√⌊β²⌋⌋ + 6144√(n⌊β²⌋) + 6144 ≤ L_Δ < p/2`.

Tighter routes (both inferred):

1. **Per-plane exact sums (Minkowski).** Also prove `S_j = ‖x_j‖²` for each digit plane (partial sums of W²,
   exact by 3.1; δ more clear integers and δ more selector terms, no degree change). Then
   `‖Z‖ ≤ Σ_j b^j √S_j`, and the verifier (or the planner, using caps) checks `(Σ_j b^j √S_j)² < q`. This replaces
   the factor `b^{2(δ−1)} · 2^{10…15}` by at most `δ²` over the true `‖z‖²`.
2. **Project `z` itself.** `Π_Z z = Π_Z G ẑ` is a public linear form of W, so the consistency term is
   `W · (Gᵀ Π_Zᵀ λ)` inside stage B; the theorem then bounds `ctr(z)` directly and only `Q_Z < q` is needed.
   Aerie does this for a virtual polynomial: `y_res = Π_res(Δ)` with `w_Δ = Π_resᵀ λ_res` (§4.3 p. 13). Cost: 160
   more outputs and one more core contraction on the smaller z domain.

On the 128-bit field the plain Cauchy–Schwarz condition holds with room. On the 64-bit field `Q_W` alone is
≈ 2^13–2^15 · H_W, so it fails for any real decomposition; use route 1, route 2, or δ = 1.

### 3.3 Size limits (two corrections to plan §4)

- **Entry magnitude.** Whiteout p. 64: worst case through fan-ins `f_0 = 2^{ν−12}, f_1 = f_2 = 2752` is
  `1,849 · 2^ν · M_z`, "which fits in signed 64-bit arithmetic exactly when 1,849 · 2^ν M_z ≤ 2^63 − 1. At
  ν_z ≤ 24, every honest response with entries of at most 28 bits meets this bound". So `|w| ≤ 2^{52.15−ν}`:
  2^26.1 at ν = 26, 2^28.1 at ν = 24, 2^30.1 at ν = 22, capped at 2^31 below. The plan's "roughly |w| ≤ 2^28–2^30"
  at 2^26 coordinates is too optimistic by 2–4 bits. The bound is `cap·2^ν·Π_{i<L} c_i`, independent of the radix
  split (inferred from `certify`). This is an implementation choice (i64), not a theorem limit.
- **Energy on the 128-bit field.** `certify` requires `C_z` in u128 and `⌊√C_z⌋ ≤ i64::MAX`, so `C_z ≤ 2^126` and
  `H ≤ 2^126/M ≈ 2^107` (129-bit tier), not 2^113 (inferred from the code). Not binding in practice.
- **Domain.** Code: ν ∈ 10..=26. Papers: FastBool 2^20–2^34 with five layers; Aerie 2^25 coordinates (up to 2^27);
  Whiteout ν ≤ 24 stated, ν = 21 measured.

### 3.4 Slack versus shape (squared-norm ratio Q/H)

| Source | Shape | Outputs | Completeness | Q/H |
|---|---|---|---|---|
| Aerie Thm 5.1, A.4, A.5 (p. 15, 36–38) | 4 groups × 4 width-43 + shared 156 terminal | 156 | 2^-129 | ≈ 2^15.8 (E★/H_S; "1699 < G_A E★/Θ < 1700") |
| TTRP at matched targets (Aerie Table 7, p. 37) | µ = 2, c = 14 | **526**, 120.65M entries vs 1.11M | 2^-129 | same E★ |
| FastBool Table 1 (p. 14), both primes | 4×(43,43,43,43,40), n = 2^20…2^34 | 160 | 2^-40 | 2^15.0; log₂C = m + 26.67; V = 0.35M…6.9M |
| FastBool Table 2 (p. 15), n = 2^30, 64-bit | 10×(24⁹,16) / 5×(35,35,35,32) / 2×(80,80,80) / 1×(157,160) | 160 | 2^-40 | 2^27.8 / 2^13.7 / 2^10.7 / 2^8.7 (V = 134M for the last) |
| Whiteout p. 65 = code | 4×(43,43,40) | 160 | 2^-40 / 2^-129 | 2^12.65 / 2^14.82 |
| Whiteout p. 65 = code | 4×(43,40), ν < 14 | 160 | 2^-40 / 2^-129 | 2^10.43 / 2^12.08 |
| code only (computed from pinned ρ) | 4×(64,64); 4×(56,56,56); 2×(128,128) | 256; 224; 256 | 2^-129 | 2^7.4; 2^10.3; 2^6.4 |
| code only | 1×(384,384); 1×(512,512) | 384; 512 | 2^-129 | 2^4.7; 2^4.3 |
| PikkuFold Thm 2, Table 1 (p. 26–27), dense | 256 rows × n | 256 | 2^-129 | 343.2/27.37 = 2^3.65, modulus condition θ ≤ q/126 |
| LaBRADOR Lemma 4.1/4.2 (p. 10), dense, heuristic | 256 rows × n | 256 | 1/2 (threshold √128) | 128/30 = 2^2.1 |

FastBool p. 13: fewer, wider layers lower Q_0 and raise verifier work; "The threshold has room to grow". FastBool
p. 22: seven chains (24,29,29,29,23) "raises log₂ Q_0 by roughly 4.2 bits". FastBool p. 9: "Pushing L toward log n
for polylogarithmic verifier work is blocked in this unscaled chain because each layer multiplies the output norm
and Q_0 toward q."

64-bit prime with the default shape: `H ≤ 2^64 / 2^14.82 ≈ 2^49.2` (129-bit tier), 2^51.3 (40-bit tier). Whiteout
p. 65 ran exactly this: Aerie workloads, ν = 21, "H_z between 2^49.59 and 2^50.10 … radices (2^11, 32, 32), and
Q_z lies between 29.4% and 42.1% of q". With the published-scalar ρ of §1.3 the ceiling would be ≈ 2^50.7 / 2^52.9.

### 3.5 Cheaper or tighter shapes for small vectors

The tail certificate depends only on (groups, widths); completeness only on widths; radices enter only through
Lemma B (FastBool p. 13: "one tail computation serves every n; the cap C, the fan-ins and Q_0 depend on n", and
the Lean model "admit[s] any radices whose fan-ins are at most those of Table 1"; `params.md`: no-overflow "is the
only check that depends on the radices"). The Q128 path hard-codes `[2^{ν−12}, 64, 64]` / `[2^{ν−6}, 64]`.
Rebalancing radices needs **no new certificate** and cuts sampled coefficients V (computed):

| ν | current V | best V, same widths (radix exponents) |
|---|---|---|
| 10 | 443,072 | 71,552 (8,2) |
| 12 | 451,328 | 143,104 (9,3) |
| 13 | 462,336 | 198,144 (9,4) |
| 14 | 914,352 | 158,240 (8,3,3) |
| 16 | 916,416 | 257,312 (9,3,4) |
| 18 | 924,672 | 404,544 (10,4,4) |
| 20 | 957,696 | 632,960 (10,5,5) |
| 22 | 1,089,792 | 1,029,248 (11,5,6) |
| 26 | 3,731,712 | 2,531,840 (12,7,7), with 4× the prover's stored prefix |

Whiteout p. 64 confirms the current count: "913,664 + 172·2^{ν−12} ternary additions" and
"14,576 + 2^{ν−12} multiplications in F_q". So the plan's flat "≈ 0.9M lookups" at late levels is an artefact of
the fixed radices; the floor is ≈ 70–200k for 2^10–2^13 entries.

Tighter rather than cheaper: a one-layer dense projection (n ≤ 2^11 or so) has Q/H ≈ 2^4–2^6 instead of 2^10–2^12.
Certified constants exist for 256 dense ternary rows (PikkuFold Thm 2: α = 27.37, β = 343.2, b = 126 at λ = 128);
alternatively Thm 3.2 with L = 1 (inferred; no such shape is pinned). Cost 256·n coefficients: 262k at n = 2^10,
on par with today's two-layer cost. For the 64-bit prime the wide two-layer shapes already in the code are the
intended tool, subject to §1.3.

---

## 4. P4 — consistency of the clear image with the commitment

- **FastBool §2.3, p. 6–7:** "the verifier samples λ ∈ E^r and sets w_λ = Tᵀλ ∈ E^n. Since Σ_a s(a) w_λ(a) = ⟨λ, Ts⟩,
  a sumcheck against w_λ checks the revealed projection; Geng and Plançon and Aerie check their projections this
  way". One sumcheck on (2): `⟨λ, y⟩ = Σ_a s̃(a)(s̃(a) − 1 + w̃_λ(a))`, degree 2.
- **Soundness, Thm 2.2, p. 7:** accept probability ≤ `ε_proj + (2m + 1)/|E|`. The λ step: "The two sides of (2)
  differ by ⟨λ, y − Ts⟩ − Σ_a s(a)(s(a) − 1), an affine function of λ that is fixed once y is sent and nonzero in
  both cases. The claim is therefore true with probability at most 1/|E| over λ."
- **Whiteout App. D (p. 69–70)** for the norm version: `R_norm(γ_Π) := (S_z − Σ_x Z(x)²) + ⟨γ_Π, y_Π − Πz⟩` "is a
  nonzero affine polynomial in γ_Π (if y_Π ≠ Πz) or a nonzero constant … it therefore vanishes with probability at
  most 1/q". Table 11 (p. 70): projection batching γ_Π error 1/q, 1 PoW bit; fused sumcheck round 3/q, 2 bits;
  seed_Π: "ε_Π (target ≤ 2^-136, Appendix B)", 0 bits.
- **Aerie §4.3, p. 13:** structured batching `λ_o = Π_t µ_t^{o_t}` from µ ∈ K^8; "Distinct output indices give
  distinct monomials in µ, so a false output vector passes the batched check with probability at most 8/|K|."
- **Verifier evaluation, FastBool §3.2 eq. (6), p. 9–10:** `w̃_λ(ρ) = Σ_j λ_jᵀ Ã_{j,L}(ρ_L) ⋯ Ã_{j,1}(ρ_1)`; "The first
  step needs no multiplications, since every coefficient is −1, 0 or 1"; 44,346 extension-field multiplications
  at n = 2^30; the cores are streamed, never stored.
- **Verifier cost reported.** FastBool Table 3 (p. 19), n = 2^30, 64-bit prime, one thread: 0.6524 ms (M4 Max SME2),
  0.6559 (NEON), 0.9573 (EPYC AVX-512), 1.192 (AVX2), against 0.0200–0.0436 ms for the eq-weighted check
  ("32.6 times slower"). "this streaming weight evaluation takes 0.6056 ms, while the transcript, norm checks and
  sumcheck rounds take 0.0461 ms" (p. 19). 0.1198 ms at n = 2^20, 0.7894 ms at 2^34 (p. 20). That is ≈ 0.1 ns per
  sampled coefficient with AES-CTR + SIMD lookup tables; Akita uses ChaCha12 and has no published timing.
  Knobs (p. 22): halving d_1 gives −35%; eight threads 0.42 ms.
- **Prover.** FastBool's 7.8× (SME2), 1.3× (NEON), 1.7× (AVX-512), 1.2× (AVX2) at n = 2^30 (Table 3) are for
  **bit vectors** against an eq-weighted Booleanity check and come from Hamming distances on packed words (§4.2);
  they do not transfer to non-binary W. What transfers: the sum is unweighted and degree 2 (3 with a selector),
  and the forward projection is one pass (19.6 ms of 80 ms at 2^30 bits). The prover keeps the intermediate tables
  (S entries) and "binds the address blocks in the order a_L, a_{L−1}, …, a_1" (p. 10) so it never forms w_λ;
  Aerie needs a dedicated variable order for the projection term (App. A.1 p. 30: "The order lets the prover
  contract the matrices of the later index blocks over the high signature bits before it expands the weights of
  the first block"). In a stage shared with relation terms that fix another order, the prover must either remap
  variables as Aerie does or materialise Πᵀλ as a full table (inferred).
- **Proof bytes.** FastBool p. 21: 160 outputs as signed 32-bit integers, "one byte for the retry counter"; total
  only 161 bytes above the baseline. Aerie Rice-codes its outputs (p. 21). Whiteout: "under 1 KB" (p. 64).
- **64-bit prime / extension field.** FastBool p. 8: E = F[u]/(u² − 2), "roughly 127-bit round-by-round soundness
  with |E| ≈ 2^128"; p. 14: "For primes below 64 bits … a cubic challenge extension". Whiteout p. 65: "the short
  vectors, their norms, the binding maps, and the integer lifts stay over F_q: the response z stays a single limb
  of base-field coordinates, and the projection check is that of Theorem 2.10 over F_q", challenges and γ_Π from E
  with |E| = q² > 2^127.99, "the proof-of-work bits stay the same". Aerie p. 47: "Since |K| = p² with p = 2^64 − 59,
  even a bound of 1/|K| needs one bit." The projected vector must consist of base-field coordinates; a level that
  commits extension or subfield-projected data needs the projection applied per base-field limb (inferred).

---

## 5. Failure-probability accounting under Fiat–Shamir

- **Per seed, statistical.** FastBool p. 7–8: "sampling T has error ε_proj (or at most R ε_proj with R retries),
  since s is fixed before T; sampling λ has error 1/|E| …; each sumcheck round has error 2/|E|. Setting
  ε_proj ≤ 2^-136 (matching Aerie) keeps the projection error well below 2/|E| ≈ 2^-127 even with a small retry
  bound; the projection round therefore never dominates the per-round error." FS bound: "(Q + m + 2)·(2/|E|) plus
  the commitment's extraction error. Quantum random-oracle soundness is outside our scope."
- **Adaptivity fix.** Aerie Lemma C.2 (p. 46): "except with probability δ_X < 2^{-2^117} over the expansion oracle,
  every supported parameter choice and every invalid algebraically consistent tuple of polynomials has at most a
  ϑ := 2^-135 fraction of accepting 256-bit seeds." Proof: Bin(2^256, 2^-136), Chernoff, union bound over at most
  2^{2^36} tuples. "The argument requires neither polynomials extracted before the seed nor independence of the
  extracted polynomials from their own seed" (p. 47). Needs a 256-bit seed (the crate's is 32 bytes) and
  log₂(#candidate vectors) ≪ 2^120; a 2^26-entry table over a 128-bit field is 2^33 bits. With a 128-bit seed the
  same argument would give only ≈ 2^-99 (inferred).
- **No grinding on the seed.** Aerie p. 47: "sparse folds and the projection seed require no work … the seed has
  error bound ϑ." Whiteout Table 11: seed_Π 0 bits; p. 44: "It requires ε_Π ≤ 2^-136 (so that seed_Π needs no
  proof of work)". Other sites get `g_t = min{g : 2^128 e_t ≤ 2^g}` (Aerie eq. (17)).
- **Many uses.** Aerie eq. (18)–(19), p. 48: error ≤ `ρ(Q + R_f + R_coord)` with `ρ = max site weight ≤ 2^-128`;
  "No factor counting all sites is needed in the coefficient of Q." So 6–8 levels with one seed each add 6–8
  verifier-read addresses of weight ≤ 2^-135, not a factor on Q. One projection over W covers all three norm
  claims of a level with a single bad event; a separate Z projection adds one more site (inferred).
- **Completeness.** Aerie Thm 5.5 (p. 17): "The prover uses a single projection seed without retries" at 2^-129.
  FastBool §2.2 (p. 6) at 2^-40: "Under Fiat–Shamir, an adversary who influences a witness could otherwise search
  roughly 2^40 offline witnesses to trigger honest rejection. Allowing up to R independent retries (via a bounded
  counter absorbed before sampling T) reduces the completeness error to at most 2^{-40R} while multiplying ε_proj
  by at most R". Eight levels at the 129 tier: ≤ 2^-126 total (inferred). The 129 tier costs 2.17 bits of Q/H over
  the 40 tier for three layers, 1.65 for two (computed).

---

## 6. LaBRADOR and the other projections

- **LaBRADOR Lemma 4.1, p. 10** (dense 256 × d, same ternary law): `Pr[|⟨π, w⟩| > 9.5‖w‖] ≲ 2^-141`,
  `Pr[‖Πw‖ < √30‖w‖] ≲ 2^-128`, `Pr[‖Πw‖ > √337‖w‖] ≲ 2^-128`; mean `√128‖w‖` (p. 9).
- **Lemma 4.2, p. 10:** "for every vector w ∈ [±q/2]^d with ‖w‖ ≥ b for some bound b ≤ q/125, we have
  Pr[‖Πw mod q‖ < √30 b] ≲ 2^-128." GHL needed b < q/45d.
- **Use, §5.2 p. 12:** verifier checks ‖p‖ ≤ √128 β, "true with probability 1/2, but the prover can request
  projection matrices until it is the case"; implies Σ‖s_i‖² ≤ (128/30)β². **Thm 5.1, p. 19:**
  β ≤ √(30/128)·q/125, soundness 2^-125, slack √(128/30) ≈ 2.07. No exact-norm step; Booleanity via
  ⟨a, ã − 1⟩ with total norm < √q (p. 22), Thm 6.3 condition `(n + (3+l)k)d/2β + β²/2 < q` (p. 25).
- **Open issue** (comment 1139, kind issue, severity high, state open): 2026/2898 (Wang, Xiang) "constructs a
  448-variable binary R1CS counterexample where Section 5.4's parameter rule fails completeness, shows Theorem
  6.3's lifting condition, Figure 5's target relation, and Figure 3's norm check have mismatches, and refutes the
  numerical bounds in Lemmas 4.1–4.2 and the filtered challenge-set size"; "2026/1809 (Osadnik) proves certified
  non-heuristic constants for the 256-row ternary JL projection (Theorem 2, Table 1)." Relevant: the constants
  30 / 337 / 125 must not be quoted as proven.
- **PikkuFold Thm 2 + Table 1, p. 26–27** (certified): λ = 128, 256 rows: γ_1 = 9.66, α = 27.37, β = 343.2,
  b = 126; "for every integer q ≥ 2, every 0 < θ ≤ q/b, and every w ∈ [±q/2]^m satisfying ‖w‖ ≥ θ,
  Pr[‖Jw mod q‖ ≤ √α θ] ≤ 2^-λ." Remark 4: N rows cannot go below λ (spike e_1).
- **TTRP (Geng–Plançon).** Def 4 p. 10: k independent single-row tensor trains, cores with the same ternary law.
  Thm 2 p. 11 (ℓ∞, mod q): `Pr[‖y‖_∞ < B_∞/2^µ] ≤ (1/2 + (µ−1)/2^{c+1})^k` for ‖x‖_∞ ≥ B_∞, B_∞ < q/4. Thm 3 p. 13
  (ℓ2): `Pr[‖y‖ ≤ √θ B] ≤ max{(1 − (η_2−θ)²/(η_4 − 2η_2θ + θ²))^k, (1/2 + (µ−1)/2^{c+1})^k}` with
  `η_2 = c^{µ−1}/2^µ`, `η_4 = (3/4)(c(c+2)/4)^{µ−1}` and a modulus condition (formula partly garbled in the text;
  Aerie A.5 p. 37 restates it squared as a bound on `2^{µ+1} c^{µ−1} m` against q). Thm 4 p. 13: correctness error
  1/2 (Markov at the mean). Table 4 p. 22: at soundness 2^-90, k = 278–296 rows, norm slack 2^7–2^10. Table 1 p. 5:
  3.9 kB and slack ≈ 2^10 versus JL's 1.84 kB and √(128/30).
- **RoK and Roll.** Structured projection is block-diagonal `J = I ⊗ J'` with a **committed** image (§2.2 p. 6–7,
  Thm 1 p. 12, knowledge error `m·(1/|C| − φ·δ/log δ)`), not a clear short image. Lemma 4 p. 21:
  `‖x‖/(2√m) ≤ ‖Ax mod q‖ ≤ √(nm)‖x‖`, non-heuristic but with slack growing in the block width. Not usable for an
  integer lift at our sizes; cited by Aerie/FastBool only as the origin of tensor-structured projections.

---

## 7. Other points for the plan

1. **Certificate provenance (§1.3)** is the main open item: decide between re-certifying the pinned shapes under
   the published K = 21/40, t = 3 bound (gains 1.4–1.5 bits on the primary shapes, loses 0.2–0.3 on the wide ones),
   or writing down and citing the clipped-energy proof. The spec's gap 2 ("the crate re-checks rational arithmetic
   only; the probability statement lives in external Lean/FastBool material") is worse than stated: the external
   material proves a different certificate.
2. **Cite Whiteout Thm 2.10, not FastBool, as the theorem**; FastBool §6.3 as the published statement of exactly
   the plan's idea ("with the exact identity, the slack enters only the condition on Q_0").
3. **Seed-expansion wording.** `lib.rs` says soundness "assumes ChaCha12 is a secure pseudorandom generator". The
   seed is public, so the papers model the expansion as a random oracle / ideal cipher and Aerie adds Lemma C.2.
   The spec should use that model.
4. **Masked folds (plan §5).** The pattern exists: Whiteout App. C (p. 65–69). Masks and signs committed before
   the seed, `y = w_y + β_y Π_nrm(S)`; Lemma C.1 (shifted Laplace bound: "a fixed shift can only lower the Laplace
   transform"), Lemma C.2 with extra condition (15) `f_L(t_L − 1) + m ≤ (p − 1)/2`, Thm C.4: "each masked check
   satisfies the same bound as Aerie's clear check". Proven for the **shared-terminal** shape (4 × 3 width-48 +
   terminal 180, ζ ≈ 2^14.29, bound < 2^-136.38); the per-group shape of the crate would need the same argument at
   each group's last core (inferred, unproven). Masks are discrete Gaussians of width 1.5·T_y with bimodal
   rejection, 1.04–1.42 attempts, at most 128 (C.5). Aerie's four squares: Lemma 2.1 (p. 8), the slack vector is
   part of the projected input. Whiteout itself needs neither because it projects a simulatable response and
   reveals S_z (p. 9: "no witness for the gap between the norm and its bound, such as Aerie's sum of four squares
   or a binary decomposition").
5. **Ell-2 pricing statement to reuse:** Whiteout p. 9: "Bounding the ℓ2 norm also gives a smaller Module-SIS
   radius than an ℓ∞ bound would."
6. **Deeper chains** (FastBool's five layers) would cut V at large ν but need i128 or modular intermediates
   (Whiteout p. 64: "Four-layer shapes can exceed 2^63 − 1 in the worst case, and two-layer shapes give the verifier
   larger cores") and raise Q/H to 2^15 at the 40-bit tier.
7. **Nothing in the papers contradicts** the two-stage shape, the zero-PoW seed, the clear exact sums, or pricing
   SIS from exact caps.
