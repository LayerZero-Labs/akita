# 22 — Soft caps, dithers, and a prover-chosen scalar shift

Follow-up to `17-completeness.md`. Read-only on all repositories. Scripts and outputs:
`/tmp/claude-0/s/069108245065/scratchpad/softcaps/` (`shift_check.py`, `shift_tables.py`).

Tags: **PROVED** (proof here), **READ** (file:line), **CHECK** (script output), **CONJECTURE**.

Sources.
- `pretzel:` = `/home/user/ext/pretzel`; paper text extracted with `pdftotext -layout` to
  `/tmp/claude-0/s/069108245065/scratchpad/ext_pretzel_txt/pretzel.txt` (cited as `paper §`).
- `lazer:` = `/home/user/ext/lazer`. Its LaBRADOR code is the git submodule `src/labrados`
  (`lazer:.gitmodules`), which is **not checked out** in that clone. I fetched the pinned commit
  `c1ae0e6` of `github.com/lazer-crypto/labrador` read-only into
  `/tmp/claude-0/s/069108245065/scratchpad/ext_labrador/src`; `labrador:` refers to it.

Notation. `z ∈ Z^N` response (coefficients), base `B`, `m = δ-1` lower planes, `M = B^m`,
`u_B = (B²+2)/12` (even `B`; `(B²-1)/12` odd) the mean square of one uniform balanced digit,
`H_low = (B/2)(M-1)/(B-1)`, `Λ = √(N u_B)·(M-1)/(B-1)`, `s_top = ‖z‖/(M√N)`.
Decomposition with unrestricted top plane: `x = Σ_{k<m} B^k d_k + M·top`, `d_k ∈ [-B/2, B/2-1]`,
`top = floor((x + H_low)/M)` (the code's bit-field convention, report 17 §4, without a top range).

## 0. Bottom line

1. **The lead's scalar-shift claim is true** (PROVED, and checked numerically for even and odd
   `B`): for every integer vector, averaging the plane energy over `t ∈ Z_B` gives exactly
   `N·u_B`; greedy plane-by-plane choice is valid with carries; every lower plane is `≤ N·u_B`
   simultaneously, deterministically, with no nonce. Three corrections to the sketch:
   (i) the verifier needs more than `T·MLE(1)`: to bound the un-hatted `‖z‖` it needs the linear
   sums `⟨ẑ_k, 1⟩` (one extra claimed integer in route (c), `δ` in route (b)), otherwise route
   (b) gets *worse*; (ii) greedy can push the top plane's mean by up to half a unit, so the
   prover should minimise the total (or recentre the top plane); (iii) for field segments the
   shift must act on fixed integer lifts (no wrap), and the root `t̂` shift must be part of the
   commitment.
2. With the shift there is **one random event per attempt** — `‖z‖² ≤ t·κ²·E_s` — and every other
   cap is a deterministic function of it, at typical value: lower planes `1.000 × N u_B`, top plane
   `‖z‖²/M² + N/4` (typical `+N/12`). No dither, no dither nonce, no Chebyshev slack, no extra
   Markov event. "Soft caps" on separate segments would buy nothing provable (§2.3).
3. LaBRADOR has exactly Akita's structure (centred low part, unbounded top part, no range proof,
   norms only) but its caps are distribution models at `2^-40`, protected by a ×3.35 norm slack in
   its approximate norm proof. Pretzel's dither is a dense public per-coordinate offset whose own
   paper says the retry proof does not rely on it. Neither gives an every-witness bound; the
   scalar shift does, for about 2–20 proof bytes per level and O(1) verifier work.

---

## 1. What lazer and pretzel do

### 1.1 LaBRADOR (lazer's submodule)

- **READ.** Response decomposition: `z` is split into `fz ∈ {1, 2}` parts in base `2^bz`;
  the low part is the sign-extended residue mod `2^bz`, the last part stores whatever remains
  (`labrador:polz.c:919–961`, last store at `:960`; called at `labrador:labrador.c:350`).
  There is no range proof on either part. Same shape in the python helper: "`pol_i` in
  `[-base/2, base/2)` (if loops was set too low, then `pol_{loops-1}` can be bigger)"
  (`lazer:python/decomposition.py:95–101`).
- **READ.** Norm bounds of the next witness are *models*, not bounds
  (`labrador:labrador_core.c:132–148`, `labrador:proofsystem.c:27–46`,
  `labrador:proofsystem.h:111–117`):
  - `var_z = normsq_global · τ² / (nmax·N)` — the mean identity of report 17 T1 used as a
    per-coordinate Gaussian variance;
  - base `bz = round(log2(12·var_z)/4)`, which balances the two parts (`2^{2bz}/12 ≈ var_z/2^{2bz}`);
  - low part: `1.03 × tail_factor_u(dim) × dim × 2^{2bz}/12` (uniform-digit model, Hoeffding
    factor `1 + √(4.5·t/dim)`, `t = 40 ln 2`);
  - top part: `tail_factor(dim) × dim × var_z / 2^{2bz}` (Gaussian model, Laurent–Massart factor
    `1 + 2√(t/dim) + 2t/dim`);
  - `t`/`g`/`h` digits: `tail_factor_u × N/12 × 2^{2bu}` per polynomial (`:194–200`).
  The header says "targeting 40 bits of completeness". There is no retry: the prover projects
  once (`labrador:labrador.c:292`), the verifier rejects if the projection is too long (`:400`).
- **READ.** Why worst-case witnesses do not break it: the norm is only checked approximately.
  "if `norm_l2(s) < b` then w.h.p. `norm_l2(proj(s)) < √337·b`; if `> √337·b` then
  `norm_l2(s) > √(337/30)·b`" (`labrador:proofsystem.h:27–30`), slack `√(337/30) = 3.35` in norm
  (`JL_L2_SLACK`). That slack, which multiplies every SIS norm, absorbs a 3× low-digit energy.
  Akita's exact mode has no such slack to hide in.
- **READ.** Global norm check: in the recursive `labrador` levels the next level checks one norm
  over the whole output witness (`labrador:pack.c:173–179`, `global_norm_check = 1`). Parameter
  selection then bounds **every part by the whole**: `norm_checked_z0 = √(low + top + tgh)·slack`,
  `norm_checked_z1 = (fz-1)·norm_checked_z0`, `norm_checked_z = z0 + 2^bz·z1`,
  inner rank from `max(8·T·norm_checked_z, …)`, middle rank from `2·norm_checked_tgh` with
  `norm_checked_tgh = norm_checked_z0` (`labrador:labrador_core.c:190–215, 236–257`).
- **READ.** lazer's own LNP layer is different: rejection sampling makes `z` exactly Gaussian, so
  `‖z‖ ≤ stdev·√(2·dim)` is a theorem, and bits dropped from a commitment are bounded by the hard
  worst case `2^{D-1}` per coefficient (`lazer:scripts/lnp-tbox-codegen.sage:38, 48`). No dither.

What transfers to Akita:
| LaBRADOR element | transfers? |
|---|---|
| centred low part + unbounded top part, norms only | yes — it is the same structure |
| base chosen to balance low and top parts | yes, as a planner rule |
| tail factors as caps | no — they assume uniform / Gaussian digits; false for some witnesses with probability 1 (report 17 §4.2) |
| one global norm, each part bounded by the whole | possible, but strictly worse than per-segment caps here (§2.4) |
| `2^-40` completeness, no retry | no — Akita has a nonce and a `2^-128` target |

### 1.2 Pretzel

Pretzel is a Fiat–Shamir-with-aborts signature (not a proof system).

- **READ.** What is dithered: the commitment quantiser. The commitment is
  `U = Q_{q,34}(H·y + δ)`, 768 interval labels; `δ ∈ R_q^3` is "a deterministic pseudorandom public
  dither" (paper §2.2, §4.1–4.2). It is a *subtractive* dither: the verifier computes
  `x = A_h z_h + δ` and reconstructs `r_e = center_q(C(U) - x)`, with `H·ξ = C(U) - δ`.
- **READ.** Who chooses it: nobody at signing time. `δ = Expand_δ(ρ_A, b̂)` is derived from the
  public key by SHAKE256 with rejection (at most 1536 16-bit words for 768/1024 coefficients; key
  generation aborts on exhaustion, probability `< 2^-1618` / `2^-742`) (paper App. D.1;
  `pretzel:crates/pretzel-5-4/src/dither_frame.rs:1–10, 52–70`,
  `…/keygen_dither_check.rs`, `…/dither_setup.rs`).
- **READ.** Cost: zero signature bytes and zero public-key bytes. The verifier expands the
  dense vector once per public key and adds it inside the matrix product
  (`…/scheme.rs:655 static_dither`, `…/verifier.rs:150`, `…/public_matrix_product.rs:7–25`;
  signer `…/prepared_signer.rs:482`).
- **READ.** What is proved about it: "neither the retry proof nor the security reduction relies
  on it" (paper §2.2). Retries are bounded "uniformly for every fixed dither" by a spread
  condition on the public matrix `A_0` — which makes `H z` itself close to uniform mod `q` —
  holding for all but `1.067·10^-37` of matrices and **not checked per key**
  (paper §4.2, Lemma D.2; `pretzel:crates/pretzel-3-3/README.md` "under a condition on the public
  matrix that is not checked per key"). Tails are Cantelli on pairwise moments
  (residual ℓ2 `< 0.0397`, secant sum `< 0.0485`), total per-attempt failure `< 0.0921`, amplified
  by up to 512 private retries to `< 2^-1391` (paper App. D.2.2). Pretzel-(5,4) instead maximises
  every residual moment over all 7681 contexts and uses Chernoff, possible because the omitted
  block `z_e` is independent Gaussian noise (`…/certificates/rank5-dither/README.md`).

What transfers:
| Pretzel element | transfers? |
|---|---|
| public, transcript-derived subtractive dither at zero bytes | the idea yes; a *dense* dither costs Akita's verifier an O(N) MLE evaluation, so it must be structured (report 17 §4.3) or scalar (§3) |
| retry bound from the response's own randomness under a spread condition | no — Akita's witness is prover-controlled, not a random public matrix; bad witnesses exist (report 17 §4.2) |
| Cantelli + private retries | this is the Chebyshev-plus-nonce dither of report 17 §4.3 |
| worst-context maximisation with independent smoothing noise | no analogue without masking noise (**CONJECTURE:** in a masked ZK mode `z = y + c·s` with `σ_y ≫ B`, lower digits are near-uniform for every witness; not examined) |

---

## 2. Soft caps: what moment bounds give with an uncapped top digit

### 2.1 The top plane is a deterministic function of `‖z‖`

**PROVED.** For the honest decomposition without shift, `|top_i - z_i/M| ≤ ρ := H_low/M < B/(2(B-1))`.
Hence `‖ẑ_top‖ ≤ ‖z‖/M + ρ√N` pointwise, `E‖ẑ_top‖² ≤ (√E/M + ρ√N)²` with `E = E‖z‖² = κ²‖s‖²`
(Minkowski), and `{‖ẑ_top‖ > √(tE)/M + ρ√N} ⊆ {‖z‖² > tE}`. So the top-plane cap needs **no
event of its own**. With the scalar shift this improves to `‖z‖²/M² + N/4` (§3.2).

**PROVED (wide cells are rare, deterministically).** Given a proved `‖ẑ_top‖² ≤ S_top`, the number
of cells with `|ẑ_top,i| ≥ a` is at most `S_top/a²`. Example: `S_top = 9.25N` (`s_top = 3`) gives at
most `5.6·10^-4·N` cells outside `i8`. This is the usable form of "the larger-ness is rare": it
bounds an escape list for wide cells (note 20) without a range proof and without probability.
Similarly `‖z‖_1 ≤ √(N·S)` bounds any Golomb–Rice payload deterministically.

### 2.2 Lower planes cannot be soft-capped over challenge randomness

**PROVED** (report 17 §4.2): for witnesses with all cells odd multiples of `B/2`, every challenge
gives lower-plane energy `N(B/2)²`. No moment bound over the challenge can cap below that; only
randomising or optimising the *decomposition* can. §3 does that deterministically.

### 2.3 One combined functional versus a union bound: provably the same

**PROVED.** Let `X_j ≥ 0` with `E X_j ≤ μ_j`, weights `ω_j > 0`, `Σω_j = 1`.
Combined: `Ψ = Σ_j ω_j X_j/μ_j`, `EΨ ≤ 1`, `Pr[Ψ > τ] ≤ 1/τ`, and `Ψ ≤ τ` implies `X_j ≤ τμ_j/ω_j`.
Union: `Σ_j Pr[X_j > τμ_j/ω_j] ≤ Σ_j ω_j/τ = 1/τ`.
Same per-segment caps, same failure bound; the combined acceptance set is contained in the
per-segment one. With only means known the union bound is tight, so neither can be improved.
A combined cap over genuinely separate random segments therefore **loses `1/ω_j` on segment `j`**
exactly as separate caps do; e.g. two equal-weight segments lose ×2 each.

The way out is not a cleverer functional but having only one random quantity. That is the
situation here: the challenge enters only through `z`; `ê`, `t̂`, quotient and compression digits
are fixed before the fold challenge; lower planes and the top plane are bounded pointwise in
`‖z‖`. So:

**Structure (PROVED complete given §3):** one Markov event `‖z‖² ≤ t·κ²·E_s` per attempt; all
other caps are deterministic consequences, each segment keeps its own cap, no loss.

### 2.4 If the verifier checked only one combined cap

Let `W' = Σ_k ‖ẑ_k‖² + ‖ê‖² + ‖t̂‖² + …` and suppose only `W' ≤ W_cap` were checked
(LaBRADOR's global norm check). **PROVED** consequences (each segment bounded by the whole):

| bound | per-segment caps | single cap on `W'` | loss in norm² |
|---|---|---|---|
| A, route (c) | `64Γ²·S_z` (exact `‖z‖²`) | unchanged (still needs the Gram sums) | none |
| A, route (b) | `64Γ²(Σ_k B^k√S_k)²` | `64Γ²·W_cap·((B^δ-1)/(B-1))²` | `W_cap(ΣB^k)²/(ΣB^k√S_k)²`; ×2 for two balanced planes |
| B | `4·C_T` | `4·W_cap` | `W_cap/C_T` |
| D | `4·C_E` | `4·W_cap` | `W_cap/C_E` |

`t̂` and `ê` are small segments, so `W_cap/C_T` is large (a 5 % share costs ×20, 4.3 bits). The
design already proves `S_Ẑ` per plane, `S_E`, `S_T` in one sumcheck with indicator terms
(`16-design-corrections.md` §2), so per-segment caps cost one field element each and, by §2.3,
no completeness. **Not acceptable and not needed**: keep per-segment caps.

Note that `W' ≤ E_s'` (next level's source envelope) is a completeness requirement on the honest
prover, not a verifier check; the next level's security depends only on its own response cap.

---

## 3. The prover-chosen scalar shift

### 3.1 Statements

Write `d_k(x)` for digit `k` and `top(x)` for the top plane of the integer `x`.

**S1 (PROVED).** For every `z ∈ Z^N` and every `B ≥ 2`: `(1/B) Σ_{t∈Z_B} Σ_i d_0(z_i + t)² = N·u_B`.
*Proof.* For fixed `i`, `(z_i + t) mod B` runs over all residues once, and
`Σ_{r=-B/2}^{B/2-1} r² = B(B²+2)/12` (even `B`); `Σ_{|r|≤(B-1)/2} r² = B(B²-1)/12` (odd `B`). ∎
So some `t` has plane energy `≤ N·u_B`. This cannot be lowered: for a uniform residue histogram
every `t` gives exactly `N·u_B`.

**S2 (PROVED, greedy with carries).** Put `z^{(0)} = z`; for `k = 0..m-1` choose `t_k` minimising
`Σ_i d_0(z^{(k)}_i + t_k)²`, set `ẑ_k = d_0(z^{(k)} + t_k)`, `z^{(k+1)} = (z^{(k)} + t_k - ẑ_k)/B`.
Then `z + T·1 = Σ_{k<m} B^k ẑ_k + M·z^{(m)}` with `T = Σ_k t_k B^k`, and `‖ẑ_k‖² ≤ N·u_B` for every
`k < m` simultaneously. *Proof.* Induction on the identity `z^{(k)} + t_k = ẑ_k + B z^{(k+1)}`;
S1 applies to each integer vector `z^{(k)}`, and later shifts are multiples of `B^{k+1}` so they do
not change plane `k`. ∎

**S3 (PROVED, all planes at once).** Let `T` range over the balanced residue system
`𝒲 = [-H_low, M-1-H_low]` (even `B`). Then for every `z`:
- each lower plane: `avg_T ‖ẑ_k(T)‖² = N·u_B` exactly;
- top plane: `avg_T top(z_i + T) = z_i/M` (unbiased rounding) and
  `avg_T ‖ẑ_top(T)‖² = ‖z‖²/M² + Σ_i f_i(1-f_i) ≤ ‖z‖²/M² + N/4`, `f_i = frac(z_i/M)`.
*Proof.* `top(z_i+T) = floor((z_i + T + H_low)/M)` and `T + H_low` runs over `0..M-1`: the value is
`floor(z_i/M)` for `M(1-f_i)` shifts and `floor(z_i/M)+1` for `M f_i` shifts. ∎
Hence for any weights `w ≥ 0` there is a `T ∈ 𝒲` with
`Σ_{k<m} w_k‖ẑ_k‖² + w_top‖ẑ_top‖² ≤ N u_B Σ w_k + w_top(‖z‖²/M² + N/4)`. With `w ≡ 1`:

`W_z(T*) ≤ (δ-1)·N·u_B + ‖z‖²/M² + N/4` for every integer vector `z`.

Typical (generic `z`, no shift): `(δ-1)N u_B + ‖z‖²/M² + N/12`. The provable excess is `N/6`.

**S4 (PROVED, un-hatted norm).** With `y = Σ_k B^k ẑ_k = z + T·1`, `L_k = ⟨ẑ_k, 1⟩`, `S_k = ‖ẑ_k‖²`:
- route (c): `‖z‖² = Σ_{k,l} B^{k+l} p_{kl} - 2T Σ_k B^k L_k + T²N` — exact; one extra claimed
  integer `⟨y, 1⟩` (the all-ones vector is one more "plane" in the limb-Gram sumcheck);
- route (b): `‖z‖² ≤ (Σ_k B^k √(S_k - L_k²/N))² + N(Σ_k B^k L_k/N - T)²`, because
  `z^⊥ = Σ_k B^k ẑ_k^⊥` (the shift lives in the span of `1`) and `z̄ = ȳ - T`. Needs the `δ` sums `L_k`.
  For the greedy shift of S2: honest value `≤ (‖z‖ + 2Λ)²`, since `M ẑ_top^⊥ = z^⊥ - low^⊥` and
  `‖low^⊥‖ ≤ Λ`. Loss in norm `1 + 2√u_B(M-1)/((B-1)·M·s_top)`; for `δ = 2`: `1 + 0.577/s_top`
  (unshifted provable: `1 + 1/s_top`; typical: `1 + 0.29/s_top`).
- route (b) **without** the linear sums: `‖z‖ ≤ Σ B^k√S_k + |T|√N`, and `|T|√N` can be `M√N/2`:
  worse than no shift. So the sums are required.
- top plane under greedy: after recentring the top plane by an integer multiple of `M`,
  `‖ẑ_top‖² ≤ ((‖z‖ + Λ)/M)² + N/4`.
- route (b), averaging form (existence of a good `T` for the route-(b) estimate alone):
  `≤ Λ + √(‖z‖² + N M²/12)`, i.e. `1 + 0.289/s_top + O(s_top^-2)` for `δ = 2` — typical. I did not
  prove that one `T` achieves this *and* the `W_z` bound of S3 simultaneously; greedy achieves
  the two weaker pointwise bounds simultaneously.

**CHECK** (`shift_check.py`, `N = 4096`, eight witness families including the report-17 worst
case, clusters, uniform residues, half-integers; `(B, m) ∈ {(4,1),(4,2),(4,3),(16,1),(16,2),(64,1),
(64,2),(256,1),(3,1),(3,2),(5,2),(8192,1)}`): S1 deviation `0.0`; greedy plane energy
`≤ 0.9983·N u_B` in every case; S3 top identity deviation `0.0`; `W_z(T*)` below the S3 bound in
every case; route (c) identity error `0`; route (b) bound and its `(‖z‖+2Λ)²` cap hold.

### 3.2 Answers to the lead's checklist

| item | result |
|---|---|
| averaging identity, code's digit convention, even and odd `B` | **PROVED** (S1), exact |
| greedy per plane with carries | **PROVED** valid (S2) |
| top plane | not capped; `avg` identity S3; provable `‖z‖²/M² + N/4` (total-optimal `T`) or `((‖z‖+Λ)/M)² + N/4` (greedy + recentring) |
| route (c) | exact, one extra integer `⟨y,1⟩` |
| route (b) | needs `L_k`; loss `1 + 0.577/s_top` (δ=2) instead of `1 + 1/s_top` |
| verifier work | `T × (segment-indicator MLE)` in linear relations, plus the linear sums as indicator-weighted linear terms in the existing `W` sumcheck (degree ≤ 2, no new sumcheck); a range check `|T| ≤ T_max` (`𝒲` for the total-optimal variant; `𝒲` plus multiples of `M` up to `√(S/N)` when the top plane is recentred) |
| prover cost | histogram of residues: `O(N + B)` per plane, incremental update of energy and first moment while sweeping `t` (**CHECK:** equals brute force, `shift_tables.py`). Total-optimal `T` for `δ = 2`: also `O(N + B)` with per-residue sums of the top digit. `δ ≥ 3`: greedy on the lowest planes, joint on the last, `O(δ(N+B))`; the extra top-plane term is `O(√N/B)` in norm |

### 3.3 Soundness

**PROVED (given the base protocol's extraction).** `T` is a public scalar sent with the
commitment to `ẑ`, absorbed before later challenges, and range-checked. The verifier's relations
use the virtual vector `z := Gẑ - T·χ_Z`, an affine public function of committed data; extraction
yields `ẑ` and hence `z`. Every security bound uses proved quantities only: `‖z‖²` (route (c)
exact, route (b) upper bound S4, both identities over `Z`), and the exact norms of the committed
planes. Integer identities do not wrap: `|L_k| ≤ √(N S_k)` and `|T| ≤ H_low` are bounded by proved
or checked values (`T_max` is a public planner constant). Choosing `T` gives the adversary nothing it did not have: `(ẑ, T) ↦ (ẑ', 0)`
with `ẑ' ` any decomposition of the same `z` is already in its power, since no digit alphabet is
enforced.

### 3.4 Field-element segments `ê`, `t̂`, ring quotients

A shift "mod `q`" with wrap breaks S1 (`q` is not a multiple of `B`). Three workable forms:

- **F-A (PROVED).** Fix the centred integer lifts `x_i` and decompose the integers `x_i + T`,
  `T ∈ 𝒲` for the `δ-1` lower planes (no reduction mod `q`; `G·digits ≡ e_i + T`). S2 gives every
  lower plane `≤ N u_B`. The top digit moves by at most one: `|top| ≤ D + 1`, `D` the largest
  canonical top digit. Envelope `(δ-1)u_B + (D+1)²` per scalar.
- **F-B (PROVED).** When `log B` divides the field width (top digit is a full digit): shift all
  `δ` planes and add one carry plane with entries in `{-1, 0, 1}` and gadget weight `B^δ mod q`.
  Envelope `δ·u_B + 1` per scalar. Costs one more plane of cells in that segment.
- **F-C (PROVED).** Averaged over **all** `T ∈ Z_q` (with wrap and re-centring) the total digit
  energy is exactly `N·u_field` (each cell becomes a uniform field element). A prover sampling
  private random `T` succeeds with probability `≥ ε/(1+ε)` per try at cap `(1+ε)N u_field` (Markov
  over its own coin; no transcript nonce, no soundness accounting). Small-prime check: 62 % of
  random `T` are within 5 % of the mean on an adversarial input.

**CHECK** (`shift_tables.py`), envelope ÷ uniform mean per scalar:

| modulus | `log B` | δ | no shift (report 17) | F-A | F-B |
|---|---|---|---|---|---|
| `2^32-99` | 4 | 8 | 2.977 | 1.346 | 1.0058 |
| `2^32-99` | 6 | 6 | 2.998 | 1.0044 | — |
| `2^64-59` | 4 | 16 | 2.977 | 1.173 | 1.0029 |
| `2^64-59` | 6 | 11 | 2.998 | 1.017 | — |
| `2^64-59` | 8 | 8 | 3.000 | 1.256 | 1.00002 |
| 128-bit | 4 | 32 | 2.977 | 1.087 | 1.0015 |
| 128-bit | 6 | 22 | 2.998 | 1.0010 | — |
| 128-bit | 8 | 16 | 3.000 | 1.128 | 1.00001 |

Root level: `t̂` is committed at commitment time, so its shift `T_t` must be chosen then and be
**part of the commitment** (otherwise `t = Gt̂ - T_t·1` could be equivocated). Linear
combinations of commitments combine their shifts with the same coefficients. If the commitment
format must not change, keep the worst-case envelope for the root `t̂` only; `ê` and all later
levels are unaffected.

Compression digits `{-1, 0}`: the analogue is one public **flip bit** `f` per segment,
`y = (1-2f)y' - f`. `min(#(-1), #0) ≤ N/2`, the typical value, deterministically; scalar
coefficients, so no sumcheck degree increase (unlike the multilinear flip of report 17 §4.3).

### 3.5 Scalar shift versus pseudo-random dither (report 17 §4.3)

| | scalar shift | pseudo-random dither |
|---|---|---|
| lower-plane cap | `1.000 × N u_B`, every `N`, deterministic | `(1 + λ·0.894/√N)`: 1.056 / 1.014 / 1.0035 at `λ = 4` for `2^12 / 2^16 / 2^20` |
| failure / nonce | none | `1/λ²` per draw; needs its own nonce (5 bits at `λ = 4`) |
| proof bytes per level | `T` (`≤ (δ-1)log2 B + 1` bits) + 1 integer (route c) or `δ` integers (route b); `T_e`, `T_t` up to field size | nonce; no `T`; route (c) needs `δ` claims `⟨ẑ'_k, τ⟩` |
| verifier work | O(1) | `O(m·ν)` multiplications for `z` (parity MLEs), `ν+1` for field segments |
| un-hatted `‖z‖` | exact (c); `1 + 0.577/s_top` (b) | exact (c) with `τ`-weighted claims; `≈ 1 + 0.58/s_top` (b) |
| top plane | `‖z‖²/M² + N/4` | `‖z‖²/M² + N/12·(1+Chebyshev)` + cross-term slack |
| protocol complexity | one scalar, one range check, linear sums in an existing sumcheck | parity dither design, nested nonce, extra oracle derivation |

The shift dominates on every axis except the `N/6` top-plane excess.

---

## 4. Recommendation

Design (all PROVED for every witness, given report 17's mean identity and its two caveats):

1. **Event.** One Markov event per fold attempt: `‖z‖² ≤ S := t·κ²·E_s` (route (c)/(a)), or the S4
   route-(b) functional `≤ (√S + 2Λ)²`. Nothing else is probabilistic.
2. **`z` digits (`δ ≥ 2`).** Prover-chosen `T_z ∈ 𝒲`, found by residue histogram; top plane
   unbounded. Envelope for the next level: `(δ-1)·N·u_B + S/M² + N/4`.
3. **Field segments.** F-A shift (F-B where `log B` divides the field width and the 8–35 % matters).
   Root `t̂`: shift in the commitment, or worst case at the root only.
4. **Compression digits.** One flip bit: `≤ N/2`.
5. **Caps checked by the verifier.** Per segment, each a deterministic function of `S`.

Constants — provable cap as a multiple of the typical value (`shift_tables.py`):

| quantity | `B = 2^4` | `B = 2^8` | `B = 2^13` | depends on `N`? |
|---|---|---|---|---|
| each lower plane ÷ `N u_B` | 1.000 | 1.000 | 1.000 | no (2^12, 2^16, 2^20 identical) |
| whole `z` segment, `δ = 2`, `s_top = 1` | 1.0074 | 1.00003 | 1.00000 | no |
| whole `z` segment, `δ = 2`, `s_top = 3` | 1.0055 | 1.00003 | 1.00000 | no |
| whole `z` segment, `δ = 2`, `s_top = 10` | 1.0014 | 1.00003 | 1.00000 | no |
| same, no shift (report 17) | 2.93 / 2.49 / 1.43 | 3.00 / 3.00 / 2.97 | 3.00 | no |
| same, random dither `λ = 4`, `N = 2^12 / 2^16 / 2^20` | 1.06–1.08 / 1.014–1.021 / 1.004–1.005 | 1.056 / 1.014 / 1.0035 | 1.056 / 1.014 / 1.0035 | yes |

Side effects: the lift budget of the projection (`16-design-corrections.md` §2) and the B/D caps
`C` shrink by the same factor (up to ×3 in norm², 1.58 bits).

What remains heuristic or open:
- nothing in the digit envelopes;
- report 17's caveats stand: the fixed-point filter's band `β` (symmetrise the tables), and
  sampler pool run-out at the certified rate;
- simultaneous optimality of one `T` for both the route-(b) estimate and `W_z` is unproved (the
  greedy bounds hold simultaneously); irrelevant in route (c);
- the top-plane constant `N/4` versus the typical `N/12` could be tightened to the value of a
  small matrix game (between `N/6` and `N/4`); not worth the complexity;
- I did not trace Akita's opening and commitment code for where `T_e`, `T_t` would be absorbed,
  nor whether quotient rows of small-modulus groups use integer or field digits.
