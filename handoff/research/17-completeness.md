# 17 — Completeness of the exact-L2 fold cap: what is provable

Scope: checks `16-design-corrections.md` §5. Read-only on the repositories; scripts and raw
outputs are in `/tmp/claude-0/s/069108245065/scratchpad/completeness/`
(`mc_family.py`, `bounds.py`, `opnorm_table.py`, `check_thm3.py`, `digits.py`,
`opnorm_dist.py`, `mc_*.json`, `bounds_out.txt`, `final_numbers.txt`).

Tags: **PROVED** (proof given here), **READ** (file:line; `paper` = `papers/oc/p-2026-1983/paper.txt`),
**CHECK** (a script was run; numbers are its output), **CONJECTURE** (not proved).
Paths without a root are under `/home/user/akita/crates/`.

Notation. `R = Z[x]/(x^d+1)`, `d` a power of two, `ζ_k = exp(iπ(2k+1)/d)`, `k ∈ Z_d`.
`X_k(c) = |c(ζ_k)|²`, `γ(c) = max_k |c(ζ_k)|` (true operator norm), `κ² = ‖c‖²` (constant on a shell),
`g = Γ²/κ²`. Parseval: for `a ∈ R^m`, `‖a‖² = (1/d) Σ_k ‖a(ζ_k)‖²`, hence `(1/d) Σ_k X_k(c) = κ²`
and `‖c·s‖² = (1/d) Σ_k X_k(c) ‖s(ζ_k)‖²`. `σ_j : x → x^j` (j odd) are the Galois automorphisms.
`z = Σ_b c_b s_b`, `E := κ² Σ_b ‖s_b‖²`, `π_b = ‖s_b‖²/Σ‖s‖²`.

## 0. Bottom line

1. The exact-mean claim is **true as mathematics** and gives `E‖z‖² = κ²‖s‖²` with no `1/α`. For the
   two filtered families it holds for the *ideal* predicate `γ(c) ≤ T`. The **implemented**
   predicate is a fixed-point test that is *not* exactly automorphism-invariant (its cos/sin tables
   are off by one unit of `2^-48` under the reflections the argument needs). The identity then
   holds up to a relative error `β = P(boundary band)/P(accept)`, which is certainly tiny
   (heuristically `~1e-12`) but which nothing in the repo bounds. Fix: build the tables by
   reflection so the predicate is exactly invariant; or carry `β` as a named assumption; or fall
   back to K.7's `1/α_cert` (×4.26 at d=64, ×2.08 at d=128).
   For the unfiltered production families the set is a colex prefix (not Galois-closed), but the
   identity still holds exactly because the signs are i.i.d.
2. Markov `1/t` is the best bound obtainable from (mean, operator-norm bound) for `t ≤ Γ²/κ²`, and
   from any moment information for `t ≤ 2`. I prove a moment theorem valid for every witness and any
   number of blocks: `Pr[‖z‖² > tE] ≤ min_p θ^{p-1} p!/t^p`, where `θ = 1` if the conditional
   single-frequency moments satisfy `μ̂_a ≤ a!`. That hypothesis holds for the exact unconditional
   moments in the certificates (all `a ≤ 30`) and, for the conditional moments, at statistical
   confidence `1-2^-40` from Monte Carlo — not by a proof. The true worst case is `≈ e^{-t}`
   (many aligned rank-one blocks), so Markov is loose by ×26 in the per-attempt *acceptance*
   probability at the current operating point (`1/40` proved vs `≈0.64` real) but costs nothing in
   failure probability: `(39/40)^4096 = 2^-149.6`.
3. Today's cap is `modelled mean × κ² × 1.03 × 40/39`. Only the `40/39` Markov step is rigorous;
   the mean is a heuristic model. Nonces cost no soundness bits (they count toward `Q_max` only).
   `t` is nearly free (0.037 bits at `N_try = 4096`); the real cost of a provable cap is the
   deterministic source envelope `E_s`.
4. Lower digit planes must be capped at `(B/2)²` per cell (×2.67–3.0 vs uniform); this is attained
   by simple witnesses, with probability 1, so grinding cannot recover it. A public dither does
   recover it and is sound, but it needs **its own cheap nonce** (Chebyshev failure is only
   `1/λ²` per draw) and, for `ẑ`, an `F_2`-parity dither rather than the notes' affine-mod-`q` one.
5. Route (b) loses the factor `1 + B(B^{δ-1}-1)/((B-1)·B^{δ-1}·s_top)` in norm (`1 + 1/s_top` at δ=2),
   provably and tightly.

---

## 1. `E[‖c·s‖² | accepted] = κ²‖s‖²`

### 1.1 The theorem

**T1 (PROVED).** Let `A ⊂ R` be a finite set with `‖c‖² = κ²` for all `c ∈ A`, closed under every
`σ_j` (j odd), and let `c` be uniform on `A`. Then for every `k`, `E X_k = κ²`;
`E[Mul(c)^T Mul(c)] = κ² I_d`; and `E‖c·s‖² = κ²‖s‖²` for every `s ∈ R^m`.
If in addition `A = -A` and `c_1,…,c_B` are independent uniform on `A`, then
`E‖Σ_b c_b s_b‖² = κ² Σ_b ‖s_b‖²`.

*Proof.* `σ_j(c)(ζ_k) = c(ζ_k^j)`, and `j ↦ ζ_k^j` is a bijection from `(Z/2d)^*` onto the primitive
`2d`-th roots, so for each `k` there is `j` with `X_k(σ_j c) = X_0(c)`. `σ_j` permutes `A`, so
`E X_k = E X_0` for all `k`. Parseval gives `(1/d) Σ_k X_k ≡ κ²`, hence `E X_k = κ²`.
`Mul(c)^T Mul(c) = Mul(σ_{-1}(c)·c)` is diagonalised by the (unitary, `c`-independent) negacyclic DFT
with eigenvalues `X_k(c)`; its expectation therefore has all eigenvalues `κ²`, i.e. equals `κ² I`.
Apply blockwise for `s ∈ R^m`. For several blocks, `E⟨c_b s_b, c_{b'} s_{b'}⟩` for `b ≠ b'` is
bilinear in the independent pair, so equals `⟨E[c_b] s_b, E[c_{b'}] s_{b'}⟩ = 0` since `E c = 0`
by `A = -A`. ∎

Remarks (PROVED, each one line).
- Negation alone does not give the diagonal part; Galois closure (or sign independence, §1.4) does.
  `σ_{d+1}` is `x → -x`, which flips odd coefficients only; `c → -c` is a separate symmetry.
- This is strictly stronger than Lemma K.7 (paper 10170–10225), which proves only
  `ν_2 ≤ min{Γ², κ²/α}`.
- If `A` is also closed under `c → x·c` (monomial shift), then `E[c c^T] = (κ²/d) I` and
  `E[c(ζ_k)²] = 0`, and `c` has the same law as `x^J c'` with `J` uniform on `Z_{2d}` independent
  of `c'`. Used in §2.3.

### 1.2 (a) Are the families closed?

- **PROVED.** `σ_j` and `c → x·c` act on coefficient vectors as signed permutations
  (`x^i ↦ ±x^{ij mod d}`, `i ↦ ij mod d` is a bijection of `Z_d` for odd `j`). So every full shell
  "`a` coefficients ±1, `b` coefficients ±2" is closed under `σ_j`, shift and negation.
- **READ.** Shell parameters: d=64 selective-L2 shell `(31, 11)`, `‖c‖² = 75`
  (`akita-challenges/src/config.rs:25, 92`); d=128 `(31, 0)`; d ≥ 256 weights 23, 19, 16, 14 with no
  rejection policy (`config.rs:48–76`).
- **READ.** Filtered families are uniform on *whole shell ∩ predicate*: "An operator-norm family
  uses `K = ceil(log2 |S|)` over the whole shell … exactly uniform on the accepted set"
  (`akita-challenges/src/sampler/stream.rs:19–25`). So closure reduces to invariance of the
  predicate (§1.3).
- **READ + PROVED.** Unfiltered families are uniform on the **first `2^K` shell elements in rank
  order**, `K = floor(log2|S|)` (`stream.rs:17–19`). A colex-rank prefix is **not** closed under
  `σ_j` or shift. T1 does not apply; §1.4 gives the identity by a different argument.
- **READ.** `BinaryRoot` (feature `binary`, weight-46 supports in `Φ_243`) is not a power-of-two
  ring and has deterministic signs; out of scope, and T1 would need its own Galois argument.

### 1.3 (b) Is the implemented filter invariant? — No, not exactly

- **READ.** The predicate is integer fixed point (`q = 48` fractional bits): tables
  `C[t] ≈ 2^48 cos(πt/D)`, `S[t]`, exact integer accumulators `R_k, I_k` for `k < D/2` at index
  `((2k+1)·pos) mod 2D`, test `R²+I²+2(|R|+|I|)r+2r² ≤ T²·2^{2q}` for all `k`, with the
  indeterminate band folded into reject
  (`sampler/op_norm.rs:228 (accept_strict_parts), 400–535 (build_tables, downscale_round)`,
  `sampler/op_norm_accumulate.rs`). Table entries are a floor midpoint `fdiv(lo+hi, 2)`
  (`op_norm.rs:535`).
- **CHECK** (`opnorm_table.py`, an exact Python port of `build_tables`). Invariance under `σ_j`
  and shift needs `C[t+D] = -C[t]`, `S[t+D] = -S[t]`, `C[2D-t] = C[t]`, `S[2D-t] = -S[t]`.
  Result, d=64: mismatches in 120/128, 120/128, 0/128, 120/128 entries; d=128: 248/256, 248/256,
  0/256, 248/256. Every mismatch is exactly 1 unit (`2^-48`).
- **PROVED.** The implemented predicate *is* exactly negation-invariant (`R, I` are integer-linear
  in the coefficients and enter through `R², I², |R|, |I|`). So `E[c | acc] = 0` and cross terms
  between independent blocks vanish exactly, as implemented.
- **PROVED (sandwich).** Let `A` be the implemented accepted set, `A_out = {γ ≤ T}`,
  `A_in = {γ ≤ T - h·2^-48}` with `h = 600` (d=64) or `351` (d=128). `A_in ⊆ A` is the repo's own
  containment statement (`op_norm.rs:244 strict_threshold_contains_shrunken_subset`,
  `config.rs:52, 61`); `A ⊆ A_out` because the test is an upper bound on `|c(ζ)|²`. Both `A_in`
  and `A_out` are exactly invariant, so T1 gives `E[X_k 1_{A_in}] = κ² P(A_in)` and likewise for
  `A_out`. Hence
  `κ² P(A_in)/P(A) ≤ E[X_k | A] ≤ κ² P(A_out)/P(A)`, i.e.
  `|E[X_k|A]/κ² - 1| ≤ β := P(A_out \ A_in)/P(A_in)`, and `E‖z‖² ≤ (1+β) κ²‖s‖²`.
  (The *average* over `k` is exactly `κ²` for any `A`, by Parseval.)
- **CONJECTURE.** `β` is negligible: the band has width `≤ 600·2^-48 ≈ 2·10^-12`; with an O(1)
  density of `γ` near `T`, `β ~ 10^-12`. **GAP:** no certificate in the repo upper-bounds the band
  mass (the certificates lower-bound `P(A_in)` only, §2.4), and I found no rigorous
  anti-concentration argument for `γ`. Monte Carlo saw 0 of 6·10^6 (d=64) and 0 of 3·10^6 (d=128)
  samples within `10^-7` of `T`, which only shows `β ≲ 10^-6`.
- Ways to close the gap, in order of preference:
  1. Build `C, S` for `t ∈ [0, D/2]` and fill the rest by exact reflection (also the
     `ont-static-base` table). The four identities then hold exactly, the predicate is exactly
     `σ_j`- and shift-invariant, and T1 applies with `β = 0`. This changes accept/reject only for
     challenges inside the band, but it is formally a protocol change.
  2. State `β ≤ 2^-20` (say) as an explicit assumption and multiply `E_s` by `1+β`.
  3. Use K.7 unconditionally: `E[X_k|A] ≤ κ²/α_cert`, `α_cert = 0.2349` (d=64), `0.4803` (d=128).

### 1.4 Unfiltered (prefix) families: exact by sign independence

**PROVED.** A candidate's low `w` bits are the signs and the remaining `K - w` bits the position
rank (**READ** `stream.rs:10–15`); the family is all ranks `< 2^K`. So for every position rank
`< 2^{K-w}` all `2^w` sign patterns occur: signs are i.i.d. uniform and independent of positions
and magnitudes. Then `E[c_i c_j] = 0` for `i ≠ j`, so each off-diagonal autocorrelation
coefficient of `σ_{-1}(c)c` has mean 0 and the constant coefficient is `κ²`:
`E[Mul(c)^T Mul(c)] = κ² I` exactly, and `E c = 0`. ∎
What fails for these families: `E[c_i²]` is not constant in `i` and the law is not shift-invariant,
so §2.3 does not apply; §2.5 does.

### 1.5 (c) Embedding `d_c < d`

- **READ.** Subring draws place position `j` at `stride·j` (`ι : x → x^{stride}`,
  `akita-challenges/src/challenges.rs:464–545`). Coefficient-packing draws reject operator-norm
  policies ("coefficient-packing draws require the L-infinity security route",
  `akita-challenges/src/fold_draw.rs:72`), so today only unfiltered families are embedded.
- **PROVED.** `ι` is a ring embedding; as a module over `ι(R_{d_c})`, `R_d = ⊕_{r<stride} x^r ι(R_{d_c})`,
  so `Mul_d(ιc)^T Mul_d(ιc) ≅ I_{stride} ⊗ Mul_{d_c}(c)^T Mul_{d_c}(c)` and the identity
  transfers with the same `κ²`. For a filtered subring family the roots of `x^d+1` map onto roots
  of `x^{d_c}+1` under `ζ ↦ ζ^{stride}`, so `γ(ιc) = γ(c)` and T1 applies in `R_{d_c}`.

### 1.6 (d) Matrix identity and Monte Carlo

**PROVED** in T1 (ideal predicate) / §1.4 (unfiltered). **CHECK** (`mc_family.py`, uniform on the
full shell, float filter at the real thresholds, 32/64 distinct frequencies):

| | d=64 (31,11), Γ=18 | d=128 (31,0), Γ=13 |
|---|---|---|
| samples / accepted | 6 000 000 / 3 977 494 | 3 000 000 / 2 374 938 |
| acceptance α | 0.6629 (code comment: 0.6623) | 0.7916 (0.7908) |
| `E[X_k|A]`, min..max over k | 74.950 .. 75.065 (se 0.034); exact 75 | 30.944 .. 31.043 (se 0.019); exact 31 |
| mean autocorrelation, lag 0 | 75.000000 | 31.000000 |
| mean autocorrelation, lags ≠ 0, max abs | 0.0077 (se 0.0043; max z 1.80, rms z 0.89) | 0.0050 (se 0.0017; max z 2.94 over 126 lags, rms z 1.03) |
| `E[c c^T|A]` diagonal | 1.1702 .. 1.1736 (κ²/d = 1.1719) | 0.2415 .. 0.2428 (0.2422) |
| `E[c c^T|A]` off-diagonal, max abs | 0.0020 | 0.0006 |

All consistent with `κ² I` at Monte Carlo resolution (relative `~5·10^-4`); no `1/α` effect
(`1/α` would be ×1.51 and ×1.26). Unfiltered full-shell controls (10^6 each): `E X_k ∈ [74.85, 75.16]`,
`μ̂_2 = 1.9488` (exact certificate value 1.9479); d=128: `[30.89, 31.09]`, `1.9603` (exact 1.9601).

---

## 2. Tail of `‖z‖²`

`X̂ := X_0/κ²` under the accepted law, `μ̂_a := E[X̂^a | A]`; `μ̂_0 = μ̂_1 = 1`, `X̂ ≤ g`.

### 2.1 Markov, and why it cannot be beaten cheaply

- **PROVED.** `Pr[‖z‖² > tE] ≤ 1/t` for every witness and block count (T1 / §1.4; with the
  `1+β` caveat of §1.3 for the filtered families as implemented).
- **PROVED.** From (mean = 1, support ⊆ [0, g]) alone nothing better holds for `t ≤ g`: the
  two-point law `{0, t}` with mass `1/t` at `t` satisfies both. `g = 4.32` (d=64), `5.45` (d=128).
- **PROVED.** Adding "all moments `≤ p!`" does not help for `t ≤ 2`: that two-point law has
  moments `t^{p-1} ≤ p!` iff `t ≤ 2`. So at `t = 40/39` no moment certificate improves on `1/40`.

### 2.2 One block: convex domination

**T2 (PROVED).** Under the hypotheses of T1, for one block and convex `φ`:
`E φ(‖cs‖²/(κ²‖s‖²)) ≤ E φ(X̂)`. *Proof:* the ratio is `Σ_k p_k X_k/κ²` with
`p_k = ‖s(ζ_k)‖²/(d‖s‖²)`, `Σ p_k = 1`; Jensen, and the `X_k` are identically distributed. ∎
Consequences: `Pr[‖cs‖² > tκ²‖s‖²] = 0` for `t > g`; `≤ inf_{a<t} E(X̂-a)_+/(t-a)`; `E[Y^a] ≤ μ̂_a (κ²‖s‖²)^a`.
The single-frequency witness (`s` supported on one conjugate pair of frequencies) is extremal in
convex order.

### 2.3 Any number of blocks: moment theorem

**T3 (PROVED modulo one cited fact, see GAP).** Assume the accepted law is invariant under `σ_j`
and under `c → x·c`, challenges independent. For every integer `1 ≤ p < 2d`, every witness and
every number of blocks,

`E‖z‖^{2p} ≤ E^p · U_p(π)`, `U_p(π) := Σ_{|α|=p} (p!/α!)² Π_b π_b^{α_b} μ̂_{α_b}`.

If `μ̂_a ≤ θ^{a-1} a!` for all `1 ≤ a ≤ p` (some `θ ≥ 1`), then `U_p(π) ≤ θ^{p-1} p!` for all `π`, so
`Pr[‖z‖² > tE] ≤ min_{p<2d} θ^{p-1} p!/t^p`.

*Proof.* (i) *Randomise the shift.* By shift invariance `c_b = x^{J_b} c'_b` in law, `J_b` uniform on
`Z_{2d}`, independent of everything. Fix the `c'_b`; put `ξ_b = c'_b s_b`, `Y_b = ‖ξ_b‖² = ‖c_b s_b‖²`.
(ii) *One frequency.* `z(ζ_k) = Σ_b u_b v_b` with `v_b = ξ_b(ζ_k) ∈ C^m` and `u_b = ζ_k^{J_b}`, which is
uniform on the `2d`-th roots of unity because `2k+1` is odd. Write
`(Σ_b u_b v_b)^{⊗p} = Σ_{|α|=p} u^α T_α`, where `T_α` is the sum of the `p!/α!` orderings, so
`‖T_α‖ ≤ (p!/α!) Π ‖v_b‖^{α_b}`. For `p < 2d` the monomials `u^α`, `|α| = p`, are orthonormal
(`α_b ≡ α'_b mod 2d` with `0 ≤ α_b, α'_b ≤ p < 2d` forces equality). Hence
`E_J ‖z(ζ_k)‖^{2p} = Σ_α ‖T_α‖² ≤ S_p(y^k)`, `S_p(y) := Σ_{|α|=p} (p!/α!)² y^α`, `y^k_b = ‖ξ_b(ζ_k)‖²`.
(iii) *Sum over frequencies.* `‖z‖² = (1/d) Σ_k ‖z(ζ_k)‖²`; by Minkowski in `L_p`,
`(E_J‖z‖^{2p})^{1/p} ≤ (1/d) Σ_k S_p(y^k)^{1/p} ≤ S_p((1/d)Σ_k y^k)^{1/p} = S_p(Y)^{1/p}`,
using that `S_p^{1/p}` is concave and 1-homogeneous on the non-negative orthant, and Parseval.
(iv) *Average over `c'`.* The `Y_b` are independent and `E[Y_b^a] ≤ μ̂_a (κ²‖s_b‖²)^a` by T2. Since
`S_p` has non-negative coefficients, `E S_p(Y) ≤ E^p U_p(π)`.
(v) If `μ̂_a ≤ θ^{a-1}a!`: `Π_b θ^{(α_b-1)_+} ≤ θ^{p-1}` and
`Σ_α (p!/α!)² Π π_b^{α_b} α_b! = p! Σ_α (p!/α!) π^α = p!`. ∎

**GAP in (iii).** Concavity of `S_p^{1/p}`: `S_p = p!·N[(Σ_b y_b)^p]` with `N` the normalisation
`y^α ↦ y^α/α!`; `(Σ y_b)^p` is Lorentzian, `N` preserves Lorentzian polynomials, and a degree-`p`
Lorentzian polynomial `f` has `f^{1/p}` concave on the positive orthant (Brändén–Huh, *Lorentzian
polynomials*, Ann. of Math. 2020 — cited from memory, no network; theorem numbers not checked).
For `p = 2` it is elementary: `S_2 = 2(Σy)² - Σy²` is a quadratic form of signature `(1, B-1)`,
positive on the orthant, so its square root is concave there (reverse Cauchy–Schwarz).
**CHECK** (`check_thm3.py`): 20 000 random midpoint tests for `p ≤ 6`, `B ≤ 4`, 0 violations; and
the conditional inequality `E_J‖z‖^{2p} ≤ S_p(Y)` verified by exhaustive enumeration of all shifts in
`d = 8`, `B ∈ {2,3}`, `p ≤ 5`, 300 witnesses (random, integer, aligned single-frequency): max ratio
1.000000 (equality in the aligned case, never above).

Special case **PROVED without the cited fact**: `E‖z‖⁴/E² ≤ 2 + (μ̂_2 - 2) Σ_b π_b²`, hence Cantelli
`Pr[‖z‖² > tE] ≤ v/(v + (t-1)²)` with `v = 1 + (μ̂_2 - 2)Σπ_b² ≤ max(1, μ̂_2 - 1)`.

Sharpness (**PROVED** for the moments, **CHECK** for the tail): for `B → ∞` equal aligned
single-frequency blocks, `‖z‖²/E → Exp(1)` (complex CLT; circularity from shift invariance), whose
moments are `p!`. So `sup_π U_p = p!` cannot be improved, and the true tail there is `e^{-t}`.
`min_p p!/t^p ≈ √(2πt)·e^{-t}`.

### 2.4 Is `μ̂_a ≤ a!` certified?

- **READ.** The operator-norm certificates
  (`/home/user/akita/scripts/operator_norm/d64/cert_d64_a31_b11_gamma18.json`,
  `…/d128/cert_d128_w31_gamma13.json`) contain the **exact unconditional** single-frequency moments
  `M_0..M_30` of the full shell, a per-frequency tail bound `q1* = 0.02391` (d=64), `0.00812` (d=128)
  and the acceptance lower bounds `α_cert = 0.23491` (d=64), `0.48027` (d=128). They contain no
  conditional moments and no upper bound on acceptance.
- **CHECK** (exact rational arithmetic on the certificate values): `M_p/κ^{2p} ≤ p!` for every
  `p ≤ 30`, both families, and the ratio decreases in `p` (d=64: 0.974, 0.855, 0.486, 0.050 at
  `p = 2, 4, 8, 16`; d=128: 0.980, 0.886, 0.569, 0.091). So T3 with `θ = 1` is **PROVED for the
  unfiltered full shell** — which is not a production family (production unfiltered is a prefix).
- **PROVED but weak** for the filtered families: `μ̂_a ≤ ν_a := min(g^{a-1}, M_a/(κ^{2a} α_cert))`.
  Values `ν_2..ν_6`: d=64: 4.32, 18.7, 80.6, 348, 1505 (the `g^{a-1}` branch always wins);
  d=128: 4.08, 11.8, 44.3, 204, 1108. Then `θ = ν_2/2 = 2.16` (d=64), `2.04` (d=128), and
  `θ^{p-1}p!/t^p` beats `1/t` only for `t ≳ 4.5`. **With existing certificates alone, Markov is the
  bound.** A direct proof of `μ̂_2 ≤ 2` would need `E[X̂² | rejected] ≥ 1.85` (d=64); the cheap
  symmetry lower bound gives only 1.36. I could not close this.
- **CHECK (statistical, not a proof).** Monte Carlo conditional moments and Hoeffding upper
  confidence bounds at confidence `1-2^-40` (`X̂^a ∈ [0, g^a]`; float predicate, band ignored):

| a | d=64 `μ̂_a` | UCB | d=128 `μ̂_a` | UCB | a! |
|---|---|---|---|---|---|
| 2 | 1.7948 | 1.830 | 1.8869 | 1.959 | 2 |
| 3 | 4.2732 | 4.424 | 4.9445 | 5.336 | 6 |
| 4 | 11.959 | 12.61 | 15.792 | 17.93 | 24 |
| 5 | 37.02 | 39.83 | 57.29 | 68.93 | 120 |
| 6 | 122.6 | 134.7 | 226.5 | 289.9 | 720 |
| 8 | 1526 | 1752 | 4168 | 6053 | 40 320 |
| 12 | 3.11e5 | 3.90e5 | 2.00e6 | 3.66e6 | 4.79e8 |

  For `a ≥ 13`, `μ̂_a ≤ g^{a-12} μ̂_12 ≤ a!` follows from the row above since `g < 13`. So `θ = 1` holds
  for all `a` at that confidence. To turn this into a certificate, extend the existing moment
  pipeline to exact conditional moments (hard: conditioning on a max over frequencies), or accept
  a reproducible seeded statistical certificate.

### 2.5 Unfiltered (prefix) families: a fully proved sub-Gaussian-type bound

**T4 (PROVED).** If, conditionally on positions and magnitudes, the signs of all challenge
coefficients are i.i.d. uniform (true for the production unfiltered families, §1.4), then for
every `p ≥ 1`, every witness and block count, `E‖z‖^{2p} ≤ (2p-1)!!·E^p`, so
`Pr[‖z‖² > tE] ≤ min_p (2p-1)!!/t^p`.

*Proof.* Conditionally, `z = Σ_i ε_i v_i` with `v_i = m_{b,j} x^j s_b`, `Σ_i ‖v_i‖² = κ²Σ‖s_b‖² = E`.
`z^{⊗p} = Σ_S ε^S T_S`, grouping index tuples by the set `S` of indices of odd multiplicity; the
`ε^S` are orthonormal, so `E‖z‖^{2p} = Σ_S ‖T_S‖² ≤ Σ_S τ_S²`, `τ_S` the same sum with `‖v_i‖` in place
of `v_i`; and `Σ_S τ_S² = E(Σ ε_i‖v_i‖)^{2p} ≤ (2p-1)!!(Σ‖v_i‖²)^p` (scalar Khintchine at even
moments: termwise comparison with a Gaussian, all coefficients non-negative). ∎

### 2.6 Table: `Pr[‖z‖² > t·κ²‖s‖²]`

"Proved" columns hold for every witness. `p!/t^p` requires `μ̂_a ≤ a!` (§2.4: statistical for the
filtered families). "MC" columns are the aligned single-frequency witness with `B` equal blocks
(**CONJECTURE**: this witness family is extremal for the tail; **PROVED** only in convex order for
`B = 1` and at the level of moments for `B → ∞`).

Bounds valid for all block counts:

| t | Markov (proved) | `(2p-1)!!/t^p` (proved, unfiltered prefix) | `p!/t^p` (needs μ̂_a ≤ a!) | Cantelli v=1 (needs μ̂_2 ≤ 2) | `e^{-t}` (limit truth) |
|---|---|---|---|---|---|
| 1.5 | 0.667 | 0.667 | 0.667 | 0.800 | 0.223 |
| 2 | 0.500 | 0.500 | 0.500 | 0.500 | 0.135 |
| 2.5 | 0.400 | 0.400 | 0.320 | 0.308 | 0.0821 |
| 3 | 0.333 | 0.333 | 0.222 | 0.200 | 0.0498 |
| 4 | 0.250 | 0.188 | 0.0938 | 0.100 | 0.0183 |
| 5 | 0.200 | 0.120 | 0.0384 | 0.0588 | 0.00674 |
| 6 | 0.167 | 0.0694 | 0.0154 | 0.0385 | 0.00248 |
| 8 | 0.125 | 0.0256 | 0.00240 | — | 3.4e-4 |
| 10 | 0.100 | 0.00945 | 3.6e-4 | — | 4.5e-5 |

Per block count, d=64 (Γ=18, g=4.32). "Moment bound" = `min_{p≤12} U_p/t^p` with the Monte Carlo
`μ̂_a` and equal weights (statistical); "cx" = sharp one-block convex-order bound from the Monte
Carlo law (statistical):

| t | B=1 cx | B=1 moment | B=1 MC | B=4 moment | B=4 MC | B=16 moment | B=16 MC | B=64 MC |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.351 | 0.449 | 0.1398 | 0.487 | 0.1354 | 0.497 | 0.1352 | 0.1354 |
| 3 | 0.100 | 0.148 | 0.0426 | 0.205 | 0.0478 | 0.218 | 0.0492 | 0.0498 |
| 4 | 0.0123 | 0.0186 | 0.0058 | 0.0800 | 0.0163 | 0.0902 | 0.0178 | 0.0183 |
| 5 | 0 (t > g) | 0.0013 | 0 | 0.0294 | 0.0054 | 0.0360 | 0.0064 | 0.0067 |
| 6 | 0 | 1e-4 | 0 | 0.0102 | 0.0017 | 0.0140 | 0.0023 | 0.0025 |

d=128 (Γ=13, g=5.45):

| t | B=1 cx | B=1 moment | B=1 MC | B=4 moment | B=4 MC | B=16 moment | B=16 MC | B=64 MC |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.360 | 0.472 | 0.1377 | 0.493 | 0.1354 | 0.498 | 0.1354 | 0.1353 |
| 3 | 0.121 | 0.183 | 0.0475 | 0.213 | 0.0488 | 0.220 | 0.0496 | 0.0497 |
| 4 | 0.0342 | 0.0553 | 0.0143 | 0.0857 | 0.0173 | 0.0918 | 0.0181 | 0.0183 |
| 5 | 0.0054 | 0.0082 | 0.0024 | 0.0330 | 0.0060 | 0.0370 | 0.0066 | 0.0067 |
| 6 | 0 (t > g) | 9e-4 | 0 | 0.0122 | 0.0020 | 0.0146 | 0.0024 | 0.0025 |

Reading: the worst case really is `≈ e^{-t}` from 4 blocks on; with one block the tail is cut off
at `g`. The notes' sentence "the worst-case witness has an `e^{-t}`-like tail, so Markov is not far
off at small `t`" is right about the shape and wrong in emphasis: at `t = 40/39`, Markov proves
acceptance `≥ 0.025` per attempt while the worst case is `≈ 1 - e^{-1.026} = 0.64`. That gap costs
nothing in the failure bound; it only means the proved expected number of attempts (`≤ 40`) is
pessimistic (real: under 2).

### 2.7 Dominated alternatives

- Lemma K.9 (paper 10278–10300), deterministic `‖z‖² ≤ (Σ_b Γ‖s_b‖)²`: no grinding, costs up to
  `B·g` in norm² (**READ/PROVED** by Cauchy–Schwarz). Useful only for `B = 1`, where it is the
  truncation at `g`.
- Pinelis' martingale inequality in Hilbert space with increments `≤ Γ‖s_b‖` (cited, not
  re-proved) gives `2exp(-t/(2g))` in the worst case `Σ_b Γ²‖s_b‖² = g·E`. **PROVED comparison:**
  this exceeds `1/t` for `t ≲ 37` (d=64) and `t ≲ 50` (d=128), so it is irrelevant here.

---

## 3. What the code does today, and what a provable mode must change

### 3.1 Today

- **READ.** `response_l2_sq_cap = ceil(mean_l2_sq × challenge_l2_sq × 1_030_000/1_000_000 × 40/39)`
  (`akita-planner/src/response_model.rs:190–201`; constants at `:30, :43–44`).
- **READ.** The `40/39` is justified in the source by Markov: "`Pr[X ≤ (40/39) E[X]] ≥ 1/40` for
  every…" (`response_model.rs:34`), with `FOLD_RESPONSE_ATTEMPTS = 1 << 12 = 4096`
  (`akita-params/src/transcript_grinding.rs:21–23`). **PROVED:** `(39/40)^4096 = 2^-149.6`.
- **READ.** `mean_l2_sq` is a *modelled* source second moment: seven-leading-bit upward rounding
  (`:84`), `Z` digits from a rounded-Gaussian model (`gaussian_response_digit_energy`, `:479`),
  field-element digits from the uniform centred digit moment, compression digits `ceil(count/2)`
  (`:565`), tensor-packing multiplier `(2K-1)/K` "under exchangeable extension coordinates"
  (`:571–572`), alignment filler modelled as zero (`:703–705`). The module doc says the sampler
  "is not assumed to have perfect scalar covariance" and covers "its measured covariance defect"
  by the 3 % `SOURCE_MODEL_ENVELOPE_PPM`.
- **READ.** `response_linf_cap` is a Gaussian-quantile model with joint slab probability `≥ 1/40`
  (`response_model.rs:202–236, 399–405`).
- **READ.** Grinding: `first_jointly_accepted_nonce(FOLD_RESPONSE_ATTEMPTS, probe)`
  (`akita-prover/src/protocol/fold_grind.rs:103, 193`): for nonce 0, 1, …, preview the transcript,
  draw all groups' fold challenges (a sampler pool run-out rejects that nonce), fold, and accept
  the first nonce accepted jointly by all groups and chunks.
- **READ.** Predicate (`akita-cpu-backend/src/opaque/fold.rs:428–469`, `admit_fold_response`):
  centred coefficient extrema inside the representable digit range (bounds from
  `balanced_digit_representable_bounds(log_basis_open, delta_fold)`, `fold_grind.rs:455`) **and**,
  on the L2 route, accumulated `checked_centered_l2_sq ≤ response_l2_sq_cap`. The L2 route is
  restricted to one scalar group ("L2 fold grinding requires one scalar group", `fold_grind.rs:467`).
  Terminal adds the Golomb–Rice budget and `z_linf_cap`.
- **READ.** Soundness accounting of nonces: `GrindingRun::fold_response` has `loss_factor: 0,
  grind_bits: 0, nonce_bits: 12` (`transcript_grinding.rs:552–558`). Paper: "Response grinding is
  not a filter… Every nonce probe is an oracle query that counts toward `Q`" (paper 4339–4343);
  `(Q_max+1)·ε_int ≤ 2^-λ_FS` (paper 5806, eq. 195); completeness failure `≤ Σ_h δ_h^{N_try,h}`
  (paper 4402–4600, Thm 10.9 / Cor 10.10). So `N_try` costs **no bits**: only 12 bits of nonce in
  the proof and prover retries.
- **READ.** The cap enters security as `64·Γ²·response_l2_sq_cap`
  (`akita-params/src/sis/norm_bound.rs:101–108`; paper 5273–5295, Cor 10.26).

Certified vs heuristic today:

| piece | status |
|---|---|
| Markov multiplier `40/39` and `(39/40)^4096` | rigorous **given** a true mean |
| `mean_l2_sq` (digit models, exchangeability, 7-bit rounding) | heuristic model, except root states (source contract norms) |
| 3 % envelope "covariance defect" | empirical; by T1 the defect is 0 for the ideal predicate, `β` as implemented |
| digit-range predicate inside the L2 route / `response_linf_cap` | heuristic (Gaussian slab) |
| joint acceptance of L2 **and** range events | **not provable from the parts**: two events each of probability `≥ 1/40` have no positive joint lower bound |
| pool run-out per nonce | `2^-161` at the *measured* rate; at the *certified* rate only `2^-32` (D64, `W ≤ 64`), `2^-79` (D128, `W ≤ 191`), "no useful bound for D64 past about `W = 200`" (`stream.rs:26–29`) |

### 3.2 What must change for a cap `t·κ²·E_s`

1. **Cap formula.** `response_l2_sq_cap = ceil(t · κ² · E_s)` with `E_s` a deterministic upper bound
   on the source `Σ‖s_b‖²` valid for every admissible witness (§4). Drop the 3 % envelope and the
   seven-bit model rounding; keep an explicit `t`.
2. **Mean identity.** Either symmetrise the fixed-point tables (§1.3 fix 1) or multiply by `1+β`
   under a stated assumption. Without one of them the provable constant is `1/α_cert`.
3. **One Markov event per attempt.** Markov tolerates exactly one event at `t` close to 1. Every
   additional predicate must be (i) implied deterministically by the L2 cap, (ii) given its own
   nonce, or (iii) paid for by a larger `t` via the union bound (`success ≥ 1 - Σ_i δ_i`).
   - Several groups/chunks each with their own cap: with `t = 40/39`, two groups already give a
     vacuous bound (`2·39/40 > 1`). Use one predicate on the total energy (T1 applies to the
     concatenation, weights `κ²` per group; for groups with different `κ²` cap `Σ_g κ_g²‖s_g‖²`).
   - Digit-range predicate on `z`: has no provable acceptance at a "typical" range. In exact-L2 mode
     drop it — the top plane can be constrained by its proved norm alone (see §5) — or size the
     range `≥ √S_max` so it is implied.
   - Per-plane caps of route (b): choose them as the deterministic consequences of the `‖z‖²` cap
     (§5), so they add no event.
   - Sampler pool run-out: enters the per-attempt failure; negligible only where a certified rate
     bound exists (table above). Either extend the certificate or enlarge the pool for D64, `W > 64`.
4. **`N_try`/`t` choice.** Failure `≤ δ^{N_try}` with `δ ≤ 1/t` (Markov). Pairs meeting `2^-128`:

| `N_try` | nonce bits | `t` (Markov, proved) | cost in norm² bits | `t` if `p!/t^p` is available |
|---|---|---|---|---|
| 16 | 4 | 256 | 8.0 | 7.46 (2.90 bits) |
| 32 | 5 | 16 | 4.0 | 4.43 (2.15) |
| 64 | 6 | 4 | 2.0 | 2.83 (1.50) |
| 128 | 7 | 2 | 1.0 | 2 (1.0) |
| 256 | 8 | 1.414 | 0.5 | same |
| 1024 | 10 | 1.0905 | 0.125 | same |
| 4096 | 12 | 1.0219 (code uses 40/39 = 1.0256 → `2^-149.6`) | 0.031 (0.037) | same |
| 65536 | 16 | 1.00135 | 0.002 | same |

   Moment certificates matter only for `N_try ≤ 64`. Since extra nonces cost no soundness and the
   real expected retry count is below 2, the current `(40/39, 4096)` is already near the optimum;
   going to 16 nonce bits buys 0.035 bits. **The lever is `E_s`, not `t`.**
5. **Expected work.** Proved: expected attempts `≤ t/(t-1) = 40`. Real worst case `≈ 1/(1 - e^{-t}) ≈ 1.6`
   (CONJECTURE, from §2.6).

---

## 4. Deterministic digit envelopes per segment

Digit conventions (**READ** `akita-params/src/sis/decomposition_digits.rs`,
`akita-algebra/src/ring/cyclotomic/decomposition.rs`): balanced base-`b` digits in
`[-b/2, b/2-1]`; digit `k` is bit-field `k` of `x + H` minus `b/2`, `H = Σ_k (b/2) b^k`;
field-width depth `δ = ceil(field_bits/log_basis)`; centring threshold `T_k` when
`δ·log_basis = field_bits`, else `q/2`; compression digits negative-binary in `{-1, 0}`.

### 4.1 Envelopes (PROVED from the conventions; numbers CHECK `digits.py`)

| segment | deterministic cap per cell (or per scalar) | typical (uniform) | ratio |
|---|---|---|---|
| response digits `ẑ_k`, lower planes `k < δ-1` | `(b/2)²` | `(b²+2)/12` | `3b²/(b²+2)`: 2.00 (b=2), 2.67 (4), 2.91 (8), 2.98 (16), 3.00 (≥64) |
| response top plane `ẑ_{δ-1}` | `‖ẑ_top‖ ≤ (‖z‖ + √N·H_low)/b^{δ-1}`, `H_low = (b/2)(b^{δ-1}-1)/(b-1)` (Minkowski) | `≈ ‖z‖/b^{δ-1}` | `(1 + 1/(2 s_top)·…)²`, see §5 |
| field scalar (opening digits `ê`, inner-image digits `t̂`, ring quotients), `δ` planes | `(δ-1)(b/2)² + max(d_min², d_max²)` with the restricted top-digit range below | `(δ-1)(b²+2)/12 + E[d_top²]` | 2.67–3.00 |
| compression digits | 1 | 1/2 (code: `ceil(count/2)`) | 2 |
| alignment / padding | 0 for the canonical prover (**READ** `response_model.rs:703–705`) | 0 | — |
| tensor-packed coordinates | ×2 in norm² (paper 1325–1334: "ℓ2 norm by at most √2") | `(2K-1)/K` under exchangeability (heuristic) | `2K/(2K-1)` |

Restricted top digit of a field scalar (range of the top balanced digit over the centred
representatives; all inside the digit range, so decomposition is exact):

| modulus | `log b` | δ | top digit range | worst / uniform per scalar | ratio |
|---|---|---|---|---|---|
| `2^32-99` | 4 | 8 | [-8, 7] | 512 / 172.0 | 2.977 |
| `2^32-99` | 6 | 6 | [-2, 2] | 5124 / 1709.0 | 2.998 |
| `2^64-59` | 4 | 16 | [-8, 7] | 1024 / 344.0 | 2.977 |
| `2^64-59` | 6 | 11 | [-8, 8] | 10304 / 3436.5 | 2.998 |
| `2^64-59` | 8 | 8 | [-128, 127] | 131072 / 43692 | 3.000 |
| 128-bit | 4 | 32 | [-8, 7] | 2048 / 688.0 | 2.977 |
| 128-bit | 6 | 22 | [-2, 2] | 21508 / 7173.0 | 2.998 |
| 128-bit | 8 | 16 | [-128, 127] | 262144 / 87384 | 3.000 |

(full list for `log b ∈ 2..8` in `digits.py` output). The restricted top digit saves almost
nothing: when `log b` divides the field width the top plane is a full digit, otherwise it is one
small digit out of many.

### 4.2 The factor 3 is attained with probability 1 (PROVED)

Take a response digit base `b` (even) and a witness all of whose entries are odd multiples of
`b/2` (e.g. every cell equal to `-b/2`, admissible whenever the source digit range reaches `b/2`),
and an odd number of nonzero blocks (the others zero). Then `z_i ≡ b/2 (mod b)` for every cell `i` and **every** challenge, so
the lowest balanced digit of `z` is `-b/2` everywhere: energy `N(b/2)²`, three times uniform, for
every nonce.
*Proof:* `z_i = Σ_b Σ_j ±c_{b,j} s_{b,i∓j}`. A coefficient `±1` times an odd multiple of `b/2` is
`≡ b/2 (mod b)`; a coefficient `±2` contributes `≡ 0`. Each challenge has exactly 31 coefficients
`±1` (both the d=64 `(31,11)` and the d=128 `(31,0)` shells), so `z_i` is a sum of `31·B` terms
`≡ b/2`, an odd number. ∎ (If the source digit range is smaller than `b/2` the worst case is
smaller; the planner knows both bases.)
For field-scalar segments the constant polynomial whose value has all digits `-b/2` gives
opening digits all `-b/2` (**CONJECTURE** that openings of a constant witness are that constant in
every cell; not traced through the opening code). Grinding cannot help either case.

### 4.3 The dither idea of notes §5

Idea: commit digits of `x + τ` for a public `τ`, use the virtual value `G·x̂' - τ` in the relations.

- **Soundness: PROVED sound in principle.** `τ` is a public function of the transcript; the map
  `x ↦ x + τ` is a bijection; the extractor recovers `x̂'` exactly as before and every relation is
  rewritten with the public constant `τ`. Norm/collision arguments act on the committed `x̂'`,
  whose norm is what the protocol proves. Nothing about `τ`'s distribution is used.
- **Completeness: requires `τ` independent of `x`.** For `ê`, `t̂`, quotients: `x` is a
  deterministic function of the witness and the earlier transcript, so `τ` drawn from a fresh
  oracle output is independent. For `ẑ`: `τ` must be squeezed with domain separation *after* the
  fold challenge.
- **Three corrections to the notes' sketch.**
  1. *Affine over `F_q` works for field segments only.* `τ(i) = a_0 + Σ_j a_j i_j` with `a ∈ F_q^{ν+1}`
     is uniform per cell and pairwise independent (PROVED: for `i ≠ i'` the pair is a full-rank
     affine image of `a`), and it is its own multilinear extension (`ν+1` multiplications for the
     verifier). For the **integer** response `z` it is useless: adding a uniform `F_q` element
     destroys smallness. `z` needs a dither on the lower `m = (δ-1)·log b` bits only. "Affine mod
     `2^m`" has carries and no cheap MLE. What works: per dithered bit-plane an `F_2`-affine parity
     `τ_ℓ(i) = a_{ℓ,0} ⊕ ⟨a_ℓ, i⟩`, whose MLE is a product form
     `τ̃_ℓ(r) = (1 - (-1)^{a_{ℓ,0}} Π_j (1 - 2 a_{ℓ,j} r_j))/2` (because `(-1)^{τ_ℓ(i)}` is multilinear in `i`), cost `O(m·ν)` field multiplications; bits pairwise
     independent across cells and independent across planes, so `τ(i) = Σ_ℓ 2^ℓ τ_ℓ(i)` is uniform
     on `[0, 2^m)` and pairwise independent (PROVED, same rank argument over `F_2`).
  2. *Chebyshev needs its own nonce.* Pairwise independence gives only
     `Pr[energy > mean·(1 + λ·cv/√N)] ≤ 1/λ²` per draw. For `ê`/`t̂` the dither is fixed before the
     fold nonce, so fold grinding does not redraw it: a per-proof failure `1/λ²` is not negligible.
     Folding it into the fold event is also poor: with `t = 40/39` the joint success bound
     `1 - 39/40 - 1/λ²` needs `λ > 6.4` and then gives only `2^-27` (λ=7) or `2^-89` (λ=10) over 4096
     nonces. Remedy: a dedicated **dither nonce** per dithered segment (prover recomputes digits
     and a sum of squares per attempt, no commitment; counts toward `Q_max` only):
     failure `λ^{-2N}`; e.g. `λ = 4`, 32 attempts (5 bits) or `λ = 16`, 16 attempts (4 bits) → `2^-128`.
     For `ẑ` use a nested nonce after the accepted fold nonce.
  3. *Un-dithering `z`'s norm is not free.* The verifier wants `‖z‖`, the proof bounds `‖z + τ‖`.
     Route (c)-style: `‖z‖² = ‖z+τ‖² - 2⟨z+τ, τ⟩ + ‖τ‖²` needs one extra linear claim per plane and the
     public `‖τ‖²`. Route (b)-style: `‖z‖ ≤ ‖z+τ‖ + ‖τ‖`, costing `‖τ‖ ≈ b^{δ-1}√(N/12)` (centred `τ`).
- **Caps (CHECK `digits.py`).** `cv` of one uniform digit's square is 0.894 (`b ≥ 16`); of a full
  field scalar 0.23 (64-bit, `log b = 4`), 0.22 (128-bit, `log b = 8`). Cap factor
  `1 + λ·cv/√N` over the uniform mean:

| cells `N` | one `ẑ` plane, λ=2 | λ=4 | λ=10 | field scalars (cv 0.226), λ=4 | λ=10 |
|---|---|---|---|---|---|
| `2^12` | 1.028 | 1.056 | 1.140 | 1.014 | 1.035 |
| `2^16` | 1.007 | 1.014 | 1.035 | 1.0035 | 1.009 |
| `2^20` | 1.0017 | 1.0035 | 1.0087 | 1.0009 | 1.0022 |

  Against the undithered deterministic cap this recovers a factor 2.67–3.0 (1.4–1.58 bits of norm²)
  on each dithered segment.
- **Protocol cost.** Per dithered field segment: `ν+1` challenges' worth of public randomness, one
  affine evaluation by the verifier, one small nonce. Per dithered `ẑ`: `m` parity vectors,
  `O(mν)` verifier multiplications, a nested nonce, plus the un-dithering cost above.
  Compression digits `{-1,0}` could be bit-flipped by a parity dither (`y = (1-2τ)y' - τ`), which
  multiplies a public multilinear into a linear claim and raises that sumcheck's degree by one;
  the gain is ×2 on a small segment — probably not worth it.
- **Alternative for `z`.** Route (a) with `δ = 1` has no lower planes and no envelope loss at all.

---

## 5. Terminal level and route (b)

Route (b): the verifier bounds `‖z‖ ≤ Z_2 := Σ_k B^k ‖ẑ_k‖` from exactly proved plane norms; security
needs a cap on `Z_2` fixed in the parameters. Let `‖z‖² ≤ S`, `N` cells, `s_top := √(S/N)/B^{δ-1}`
(RMS of the top digit).

**PROVED.** For honest balanced digits: `‖ẑ_k‖² ≤ N(B/2)²` for `k < δ-1` and
`‖ẑ_{δ-1}‖ ≤ (√S + √N·H_low)/B^{δ-1}`, `H_low = (B/2)(B^{δ-1}-1)/(B-1)`
(`z = B^{δ-1}ẑ_top + low`, `|low_i| ≤ H_low`, Minkowski). Hence

`Z_2 ≤ √S + 2H_low√N = √S + B(B^{δ-1}-1)/(B-1)·√N`.

| δ | caps | `Z_2` cap | loss in norm vs exact `√S` |
|---|---|---|---|
| 2 | `S_0 ≤ N B²/4`, `‖ẑ_1‖ ≤ √S/B + √N/2` | `√S + B√N` | `1 + 1/s_top` |
| 3 | `S_0, S_1 ≤ N B²/4`, `‖ẑ_2‖ ≤ √S/B² + √N(B+1)/(2B)` | `√S + (B²+B)√N` | `1 + (1 + 1/B)/s_top` |

| `s_top` | δ=2: norm, norm² bits | δ=3, B=16 | typical (unprovable) `1 + 0.29/s_top` |
|---|---|---|---|
| 2 | ×1.50, 1.17 | ×1.53, 1.23 | ×1.145, 0.39 |
| 3 | ×1.33, 0.83 | ×1.35, 0.87 | ×1.097, 0.27 |
| 5 | ×1.20, 0.53 | ×1.21, 0.56 | ×1.058, 0.16 |
| 10 | ×1.10, 0.28 | ×1.11, 0.29 | ×1.029, 0.08 |
| 20 | ×1.05, 0.14 | ×1.05, 0.15 | ×1.014, 0.04 |

**PROVED tight.** `z_i = v` for all `i`, with `v = top·B^{δ-1} - H_low` (all lower digits `-B/2`), gives
`Z_2 = ‖z‖ + 2H_low√N` exactly. §4.2 shows such `z` arise with probability 1 from admissible
witnesses, so neither per-plane caps nor a single joint cap on `Z_2` can do better without a
dither. With the `F_2` dither of §4.3 and route (b): lower planes `≈ B/√12` per cell and
`‖τ‖ ≈ B^{δ-1}√(N/12)`, total `≈ 1 + 0.58/s_top` (PROVED up to the Chebyshev slack of §4.3); with
dither and route (c): exact.

Consequences for the admission predicate: with the top plane bounded only by its proved norm,
no digit-range (L∞) test on `z` is needed, which removes the unprovable second event of §3.2(3).

**Terminal level (READ).** The terminal response is checked in the clear
(`akita-verifier/src/terminal/direct.rs:337`), so `‖z‖²` is exact and the only losses are `t` and
`E_s`. The terminal's additional Golomb–Rice budget and `z_linf_cap` predicates
(`fold.rs:428–469`) are further per-attempt events with only heuristic acceptance; a provable
terminal mode must size them as deterministic consequences of `S` (`|z_i| ≤ √S`; payload bound
from `‖z‖_1 ≤ √(N·S)`) or give them their own accounting.

---

## 6. Gaps, stated plainly

1. **Band `β` (§1.3).** The exact-mean identity is proved for the ideal filter; for the
   implemented fixed-point filter it holds up to `1+β`, `β` unbounded by any certificate. Removable
   by symmetrising the tables.
2. **Conditional moments (§2.4).** `μ̂_a ≤ a!` is Monte Carlo / statistical only for the filtered
   families. Everything in §3 uses Markov only and does not depend on it.
3. **Concavity of `S_p^{1/p}` (§2.3)** is cited from the Lorentzian-polynomial literature from
   memory; proved here only for `p = 2`; numerically checked for `p ≤ 6`.
4. **Extremality** of the aligned single-frequency witness for the *tail* is conjectural; it is
   proved only in convex order (one block) and for moments (many blocks).
5. **Unfiltered prefix families** are neither Galois- nor shift-invariant; for them only the mean
   identity (§1.4) and T4 hold, not T2/T3.
6. **Monte Carlo used a float filter**, not the fixed-point predicate; they differ only inside the
   band.
7. **Not traced in code:** exact per-segment digit bases of `ê`/`t̂`/quotients at each level (I used
   the field-width convention), the integer-quotient rows of small-modulus groups, and the
   constant-witness claim in §4.2.
8. **Pool run-out** at the certified acceptance rate is weak for D64 with many challenges per
   message (`stream.rs:26–29`); it is a per-attempt completeness term in a fully certified
   accounting.
