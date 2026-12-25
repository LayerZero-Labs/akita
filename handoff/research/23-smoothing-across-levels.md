# 23 — Smoothing across fold levels: what fold randomness proves for completeness

Scope: completeness of the projected L2 norm check (#538) under the retry structure of
`research/17-completeness.md` (C3: total honest failure `≤ 2^-128` per proof, 4096 fold nonces per
level, each nonce redraws only that level's challenges and projection seeds). Builds on report 17
(T1 mean identity, Markov optimality, moment theorems, digit envelopes), report 22 (scalar shift
S1–S4, field shifts F-A/F-B/F-C), `handoff-agents/study-v2.md` (typical model: uniform digits,
margin 1.07, cell rule `8σ` with `σ = sqrt(expected/n) + 1`). Names follow the table in
`21-architecture.md` (ResponseDigits `ẑ`, OpeningDigits `ê`, InnerImageDigits `t̂`, NormCheck,
SegmentBound, HonestMagnitudes, storage width, WitnessCoeffs).

Tags: **PROVED** (argument given or cited), **CHECK** (verified numerically, script named),
**CONJECTURE** (believed, not proved), **READ** (taken from code/docs, location named).
Scripts and outputs: `/tmp/claude-0/s/069108245065/scratchpad/smoothing/` (list in §9).

---

## 0. Answers

1. **Where randomness reaches.** Fold challenges randomise *within* each ring element (row) and
   *within* each column under coefficient packing. They never move energy between rows (columns),
   and they never leave an `x`-stable (`U`-stable) residue class mod `2^g`. The only thing that mixes
   across rows is the digit layout and `t̂ = A·s`. `A` is one public stream shared by every level
   (READ), so at levels `≥ 1` it is not independent of `s_k`. `ê` gets no fold randomness at all.
2. **Owner's smoothing idea, made precise.** Within a row the fold provably produces sub-Gaussian
   cells whose variance is the *row energy*. This is rigorous for every witness and every shipped
   family, with explicit prefix (`1/ρ`) and filter (`1/α`) factors (§3.1 F5, PROVED + CHECK). The idea
   fails in two places, and both are real for honest runs, not artefacts of the bounds:
   (a) 2-adic classes carry over unchanged for every challenge (PROVED). In an honest run, the
   factor-2.98 lowest-plane excess comes back at level 1 (CHECK).
   (b) Row-energy concentration from a sparse root survives about `log_δ m_k` levels (CHECK).
3. **No "later levels are generic" lemma holds for every input.** What does hold:
   - a one-level lemma with explicit `ε` (§3.1);
   - a conditional propagation statement, checked numerically only (§3.4).

   Neither is needed for the lower planes, because the scalar shift bounds them deterministically.
4. **The level-3 boundary of selective L2 is not justified rigorously, at any level, by fold
   smoothing** (§4). Counting setup randomness for inputs chosen independently of the setup, the
   natural boundary would be level 1, not 3, and that is not the standard completeness notion.
   Projected L2 needs no boundary: Markov plus envelopes plus the shift is rigorous from level 0.
5. **Retries.** A property of `s_{k+1}` can be used only in one of three ways:
   (i) it follows deterministically from acceptance at level `k`;
   (ii) the prover checks it, with per-attempt failure `≤ 0.0031` (at `t = 40/39`) for every
   admissible `s_k`;
   (iii) it holds unchecked with probability `≥ 1-η` for every admissible `s_k`, which costs
   `η/p_att ≤ 40η` per level of absolute failure, so `η ≈ 2^-136`.

   An average over earlier levels or over inputs cannot be used (§5).
6. **Quantitative upshot (§6).**
   - Keep the shift. Dropping it saves `≤ 2–20` B per level but forces the factor 3 back.
   - Rigorous per-cell tails price storage width only one level after digit-bounded rows. With
     only the caps known, an admissible witness already needs `≈ 0.5–0.75·√cap_z`, and the
     rigorous bound is `0.55–1.03·√cap_z`. The deterministic `√cap_z` is therefore within about
     1 bit of optimal.
   - `ê` and `t̂` use F-A/F-B (1.0000–1.35), which already beats the typical 1.07.
   - Root `t̂` over setup randomness: 1.01 for generic inputs, but 1.27–1.29 for repeated-block
     inputs, under a non-standard notion.
   - Concentration instead of Markov gains nothing (`t` costs 0.037 bits).
7. **The largest rigorous gain is outside smoothing: storage width is not a completeness
   parameter** (§6.2). Give the prover a typical-width fast path plus an exact runtime check and a
   wide fallback; that removes the planes the study adds for worst-case cell bounds. Typical mode
   goes from 63,923 B to 59,721 B when cells are relaxed from `2^6/2^8` to `2^15`. The matching
   provable+shift row has not been run; it is the one number to request (§8).
8. **Proof gap in the shipped selective-L2 spec.** The universal Linf cap's Hoeffding proxy
   (`specs/selective-l2-fold-security-sizing.md` l.842–851) assumes signs independent of
   positions. That is false for the filtered D64/D128 families. A rigorous form adds
   `B·ln(1/α)` to `log_term`. Monte Carlo shows no observed violation (§4.3).

---

## 1. Setting and accounting rules

At fold level `k` the response row `r` cell `i` is
`z_{r,i} = Σ_b ⟨c_b, u_{b,r,i}⟩`, with `u_{b,r,i,j} = ±s_{b,r,i-j}` (negacyclic sign). Here `B'` is
the number of blocks, `m` the number of rows (ring elements) per block, `N = m·d`, and
`κ² = E‖c‖² = w_1 + 4w_2`. The response is decomposed into `δ` planes of radix `B`, with lower
digits balanced in `[-B/2, B/2)` and the top plane unbounded. The next witness is
`s' = [ẑ | ê | t̂ | quotient digits | compression digits]`. Write `u_B = (B²+2)/12`.

Retry rule (report 17 C3): `p_req = 1 - 2^{-(128 + log2 n_L)/4096} = 0.02189` for `n_L = 7`.
Markov gives per-attempt success `≥ 1 - 1/t` for the single random event `‖z‖² ≤ t·κ²·E_s`. At
`t = 40/39` that leaves a slack of `0.0031` for every other per-attempt event (T2 in
`tables.out`: `t = 1.05` leaves 0.026 at 0.070 bits, `t = 1.1` leaves 0.069 at 0.138 bits).

---

## 2. Q1 — which randomness reaches each segment at level `k`

**READ** (sampler `crates/akita-challenges/src/sampler/stream.rs` header l.1–29, `validated`
l.185–240, `candidate` l.797–900; `fold_draw.rs` l.59–72; `config.rs`):

- **Unfiltered families** (ladder `(64,31,10)`, `(128,31,0)`, `(256,23,0)`, `(512,19,0)`,
  `(1024,16,0)`, `(2048,14,0)`).
  - The rank is uniform on the colex prefix `[0, 2^rank_bits)` with
    `rank_bits = floor(log2 rank_space)`, where `r = r_a + C(d,a)·r_b`.
  - The low `w` bits are i.i.d. signs, independent of positions.
  - Exact prefix fractions `ρ`, from `sampler_facts.out` (CHECK):

    | family | ρ | `±1` positions never drawn |
    |---|---|---|
    | d=64 | 0.9407 | none; `±1` marginals exactly uniform |
    | d=128 | 0.6500 | 127 |
    | d=256 | 0.9475 | none |
    | d=512 | 0.5918 | 499..511 |
    | d=1024 | 0.6690 | 999..1023 |
    | d=2048 | 0.6632 | 1989..2047 |

    So positions are not exchangeable. Every bound below carries a factor `ρ^{-1}` per block for
    this.
- **Filtered families** (D64 `(31,11)` with `Γ = 18`; D128 `(31,0)` with `Γ = 13`).
  - The law is uniform on shell ∩ {`max_k |c(ζ_k)| ≤ Γ`}.
  - The law is invariant under global negation and under Galois automorphisms; signs are **not**
    independent of positions.
  - Predicate acceptance `α`, measured / certified (READ: comment at `operator_norm_rates`
    l.93–115; certified = `2^{128.062−130.152}`):

    | family | measured `α` | certified `α` |
    |---|---|---|
    | D64 | 0.662 (Monte Carlo here: 0.660) | 0.235 |
    | D128 | 0.791 | 0.480 |
- **Nonce.** It redraws only level `k`'s challenges and projection seeds. Accepted candidates are
  i.i.d. given no pool run-out.

| segment of `s_{k+1}` | built from | randomness reaching it | rigorous smoothing available |
|---|---|---|---|
| ResponseDigits `ẑ_k`, lower planes | digits of `z_k` (+ shift `T`) | level-`k` positions and signs, within each row | per row: yes (§3); 2-adic class of the row set: none (invariant, §3.3) |
| `ẑ_k` top plane | `⌊z_k/B^{δ−1}⌉` | same | energy `= ‖z‖²/M² ± N/4`, deterministic given `z` (22 S3) |
| OpeningDigits `ê_k` | evaluations of `s_k` at the transcript point | the point (hash of transcript), not the fold challenges | none provable; F-A/F-B shift (22 §3.4) |
| InnerImageDigits `t̂_k` | `A_k s_k` | the public stream `A` only. `A_k` is a prefix of the **same** stream used at every level (READ `book/src/usage/setup-runtime.md` l.20–22), and `s_k` depends on earlier prefixes through `t̂_{k−1}` and the transcript | root only, and only for inputs independent of the setup (§6.4) |
| quotient, compression digits | deterministic in `s_k` and `z_k` | none of their own | deterministic envelopes |

**Coefficient packing** (levels 0 and 1 and every multi-chunk fold; READ
`book/src/how/proving/akita-fold.md` l.429–500). The challenge is `ι(c')` with `c'` sparse in
`S = Z[U]/(U^s+1)` and `ι(U) = X^{d/s}`. It acts independently on each column `u` (coefficients
`ℓ ≡ u mod d/s`) of every ring element, `R ≅ S^{d/s}`. Everything in §3 holds with `d → s` and
"row" replaced by "column of a row". The mixing is strictly finer: no mixing across columns either.
The `U`-stable submodule theorem replaces the `x`-stable one, so column-periodic patterns persist
too.

Packed draws reject operator-norm policies today (READ `fold_draw.rs` ~l.72, which errors on
`rejection` with `SubringCoefficientPacking`). They are therefore unfiltered with i.i.d. signs,
which makes the sign arguments *exactly* applicable. The study's PACK/64 rows price
`κ² = 75`, `Γ = 18`, i.e. a *planned* filter on packed draws (`s6` header: "filters on every
draw").

The owner's note is correct: packing changes the fold, not the decomposition. Digits, planes,
shift and caps are identical.

---

## 3. Q2 — Fourier analysis of `z mod B^j`

### 3.1 One level, every witness

Write `φ_i(a) = E e(a z_i / B)` for `a ∈ Z_B` and `h(r) = d_0(r)²` on `Z_B`.

- **F1 (PROVED; CHECK C1, error ≤ 1.8e-15).** Given positions, for unfiltered families:
  `E_signs e(a z_i/B) = Π_b Π_{j ∈ supp c_b} cos(2π a m_{bj} u_{bj} / B)`.
- **F2 (PROVED; CHECK C2).** At `a = B/2`, `cos(π m u) = (−1)^{mu}`. Signs never affect the parity
  character, and only `±1` coefficients matter. For exactly uniform `±1` supports (d=64),
  `φ_i(B/2) = Π_b K_{w_1}(n_b; d)/C(d, w_1)`. Here `K` is the Krawtchouk polynomial and `n_b` the
  number of odd entries of `u_{b,r,i}`. The value is zero when `n_b = d/2` and `w_1` is odd.
  `fourier_toy.out` matches it exactly for all 7 witnesses.
- **F3 (PROVED; CHECK).** Energy identity: `E d_0(z_i)² = Σ_a ĥ(a) φ_i(a)`, with `ĥ(0) = u_B` and
  `ĥ(a) = (−1)^a / (2 sin²(πa/B))` (real, because `h` is even).
  - Since `Σ_{a≠0} 1/(2 sin²(πa/B)) = (B²−1)/6`: **if `|φ_i(a)| ≤ ε` for all `a ≠ 0`, then
    `E d_0(z_i)² ≤ u_B (1 + 2ε)`.** Also TV`(z_i mod B, uniform) ≤ ½ (Σ_{a≠0} |φ_i(a)|²)^{1/2}`.
  - The parity character alone costs at most `ĥ(B/2) = 1/2` per cell, a relative
    `6/(B²+2)`: 33 % at B=4, 9 % at B=8, 2.3 % at B=16, 0.15 % at B=64.
  - A deterministic class mod `2^g` (all other characters killed) costs `(B² + 2^{2g+1})/12`
    (T7). For B=16 that is ×1.023, 1.116, 1.488, 2.977 for g = 1..4.
- **F4 (PROVED; CHECK C3).** Joag-Dev–Proschan: the label vector of a uniformly random arrangement
  of a fixed multiset is negatively associated. Apply it to the non-increasing functions
  `h_j(L) = 1` for `L = 0` and `h_j(L) = max(|cos θ_j|, |cos 2θ_j|)` for `L ≥ 1`. For
  `a ∉ {0, B/2}`:
  `|φ_i(a)| ≤ ρ^{-B'} Π_b Π_j [1 − (w/d)(1 − h_j)]`, with `θ_j = 2π a u_{bj}/B`.
  - Filtered families pick up an extra `α^{-B'}`, from `E[g | A] ≤ E[g]/α` for `g ≥ 0`.
  - For uniform radix-16 digit rows at `a = ±1`, the average of `1 − h_j` is 0.166 with two
    magnitudes and 0.371 with one (exact average over the 16 residues). So
    `|φ(±1)| ≤ ρ^{-B'} e^{−0.166·w·B'}`, about `e^{−6.8 B'}` for U64.
  - Entries `≡ B/4` are blind at `a = ±1` for two-magnitude families, because `cos 2θ = −1`. The
    condition concerns the low frequencies `a = ±1, ±2` (largest `ĥ`) and the 2-adic characters.
- **F5 (PROVED; CHECK C4 and `cell_tail.out`).** MGF: since `cosh(θ m u)` is non-decreasing in the
  label,
  `E e^{θ z_i} ≤ ρ^{-B'} Π_b Π_j [1 + Σ_m (w_m/d)(cosh(θ m u_{bj}) − 1)]`
  (`× α^{-B'}` for filtered families).
  - The Chernoff bound gives a sub-Gaussian tail with the true variance
    `σ_r² = (κ²/d) Σ_b ‖s_{b,r}‖²` (Bennett correction for range `m·max|u|`).
  - Monte Carlo over 100k draws, 4 blocks, 15 witness/family pairs (U64, U128, F64): the bound
    holds everywhere at 2σ, 3σ, 4σ.
  - It is about 10× above the empirical tail at 4σ, versus 100–10⁴× for the study's `‖s‖∞`
    Hoeffding form.
  - The empirical standard deviation matches `σ_r` within 1 % for all families, filtered included.

**Genericity condition (explicit).** A cell is `ε`-generic when `|φ_i(a)| ≤ ε` for all
`a ∉ {0, B/2}`; F4 bounds `ε` from the row residues. Two things are needed:
- **spread:** `σ_r ≳ B/2`. If `σ_r² ≤ u_B` the cell is harmless anyway, because
  `|d_0(z)| ≤ |z|`;
- **no 2-adic alignment:** for each order-`2^g` character, some block row at index `r` has entries
  not all `≡ 0 mod 2^{g-1}`.

The parity character costs at most 1/2 per cell, whatever happens.

### 3.2 Rows: what the fold preserves (PROVED)

- `z_r` depends only on `{s_{b,r}}_b`; under packing only on column `u` of those.
- `E‖z_r‖² = κ² Σ_b ‖s_{b,r}‖²` exactly. This holds for unfiltered families, and for filtered ones
  because `E|c(ζ_k)|² = κ²` for every `k` by Galois invariance. The spectral profile is also
  preserved in expectation: `E|z(ζ_k)|² = κ² Σ_b |s_b(ζ_k)|²`.
- So expected row energies and spectral profiles carry over. Only the digit re-layout (planes →
  ring elements → blocks) and `t̂` redistribute energy across row indices.

### 3.3 Counterexamples to an unconditional inductive lemma (PROVED, CHECK C6)

**Invariant submodule theorem.** Suppose every block row at index `r` lies, mod `M`, in an
`x`-stable submodule `I` of `Z_M[x]/(x^d+1)` (`U`-stable under packing). Then `z_r mod M ∈ I` for
every challenge of every family. Mod 2, `F_2[x]/(x^d+1) = F_2[x]/(x+1)^d` is local: odd-weight
challenges are units, and `z_r mod 2` lies in the ideal generated by the parity rows. Examples:
- constant `−B/2` rows in an odd number of blocks give `z ≡ B/2 mod B`, so `d_0 = −B/2`
  everywhere: lowest plane ×2.977 at B=16 (report 17 §4.2);
- rows in `2^g Z` keep `z ∈ 2^g Z`;
- parity patterns of period `P` (ideal `(x+1)^{d−P}`) keep period `P`.

So there is no lemma of the form "`s_k` admissible ⇒ `z_k` generic", because the admissible set
contains such rows.

### 3.4 Multi-level behaviour of honest runs (CHECK, `multilevel.out`, `odd_persist.out`)

Toy setup:
- d=64, shell (31,10), B=16, δ=2, no shift;
- root 32 blocks × 256 rows; next-level rows per block 64, 16, 8, 4;
- planes interleaved per ring element as in `akita-params/src/witness.rs:470–511` (READ: fold
  digit innermost);
- `t̂` either absent, or idealised as fresh uniform digits (an *assumption*, not what a fixed `A`
  gives);
- 40 runs; table entries are medians.

| root | L0 | L1 | L2 | L3 | L4 |
|---|---|---|---|---|---|
| generic digits, lowest-plane energy / `N u_B` | 1.000 | 1.002 | 1.001 | 1.012 | 0.995 (range 0.87–1.13) |
| −8 everywhere, 31 blocks | **2.977** | 0.505 | 0.756 | 0.764 | 1.011 |
| sparse (row 0 only), row-energy max/mean | 256 | 57 | 7.5 | 1.8 | 1.8 |
| sparse, cell max / `σ_avg` | 40.0 (max 56.7) | 19.0 | 6.9 | 3.65 | 3.66 |
| sparse with ideal `t̂`, row-energy max/mean | 256 | 15.5 | 1.9 | 1.5 | 1.3 |
| −8 everywhere (32 blocks), minimum over rows of the odd-cell fraction | 0 | 0 | 0 | 0 | 0.44 |

- **Persistence of the factor ~3 to level 1, for every challenge** (`odd_persist.py`). Take the
  root `−8` × 31 blocks with level-1 blocks of 74 rows (7 blocks). Then the even rows `r < 68` of
  `z_1` are `≡ 8 mod 16` in every trial. The lowest-plane energy of `z_1` is 1.76–1.95 × `N u_B`
  overall and 2.977 on those rows. With 8 blocks it drops to 0.37–0.54. The parity of the block
  count decides, as the theorem predicts. Odd live-block counts occur in production
  (`live_blocks = ceil(ring_count/positions_per_block)`, READ `commitment/source/compiler.rs:308`).
- **Row concentration** dissolves only as the layout doubles the number of active ring elements
  (×δ per level). The sparse root keeps it for `≈ log_δ m_k` levels. In production
  `m_k = 256–4096` and `δ = 2–3`, which is 5–12 levels unless `t̂`, `ê` or quotient rows fill every
  row index.
- Generic roots stay generic in every statistic; the Markov ratio stays within 0.70–1.83.
  **CONJECTURE (conditional propagation):** if at level `k` every row index carries an
  `ε`-generic block row, then the lowest-plane rows of `s_{k+1}` are `ε'`-generic with probability
  `1 − e^{−Ω(B'd)}` over level-`k` challenges. This is supported by the generic rows above. It is
  not proved, and by §5 it would be usable only as a checked event. The shift makes it unnecessary
  for the lower planes.

---

## 4. The lead's question: is a level boundary for L2 admission (selective L2: level 3) rigorous?

**No, not at level 3 or at any other level, as a consequence of fold randomness.**

1. A lower-plane excess of ×2.98 recurs at level 1 for every challenge in an honest run (§3.4).
   By the submodule theorem, layouts with odd block counts carry it further. The fold cannot
   remove it.
2. The per-row energy concentration that breaks the per-cell model survives `≈ log_δ m_k` levels
   from a sparse or one-hot root (§3.4). With production `m_k` that is beyond level 3.
3. The only cross-row mixer at levels `≥ 1` is `t̂ = A s_k`. `A_k` is a prefix of the same public
   stream on which `s_k` depends, so no independence argument applies. Counting setup randomness
   for inputs chosen independently of the setup, `t̂_0` (uniform over `A`) is the first fresh
   material. It reaches every row index of level 1 when its ring-element count is at least the
   level-1 rows per block. That gives a boundary at level 1, not 3, and the notion is not the
   standard one (§6.4).
4. What *is* rigorous at every level, level 0 included: one Markov event per attempt, deterministic
   lower-plane caps through the scalar shift (22 S2/S3), and F-A/F-B shifts for field segments.
   The projected L2 route prices at those caps and needs no boundary. If selective L2 wants a
   rigorous replacement for its level-3 rule, it should apply these provable caps from level 0;
   that is the study's provable axis. Otherwise the boundary should be documented as an empirical
   assumption.

### 4.3 Shipped universal Linf proxy for filtered families

READ, spec l.842–851: `t_star² = 2·B·q_c·s_inf²·log_term`, with `log_term ≥ ln(2N/(1−1/8))`.

- This is Hoeffding over independent signs. For the filtered families `D64_SELECTIVE_L2` and
  `D128_SELECTIVE_L2`, signs are not independent of positions.
- **PROVED repair:** `E[e^{θz} | A] ≤ E[e^{θz}]/α` per block, i.e.
  `log_term ← log_term + B·ln(1/α)`. Per block that is 0.41 nats at measured `α` or 1.45 nats at
  certified `α` for D64. For `B` = 256 this multiplies `t_star` by 2.3–4.1.
- **CHECK:** the filtered Monte Carlo (`cell_tail.out`, F64 rows) does not violate even the
  unfiltered-form bound. This is a proof gap, not an observed failure.

---

## 5. Q3 — retries and conditioning: exact accounting

Define admissible sets `𝒮_0` = all inputs (root contract), and
`𝒮_{k+1} ⊇ {s_{k+1}` that the honest prover can output after accepting at level `k`
from some `s_k ∈ 𝒮_k}`. Completeness requires, for every `k` and every `s_k ∈ 𝒮_k`:
`P_attempt[all level-k checks pass] ≥ p_req` and `s_{k+1} ∈ 𝒮_{k+1}` (whenever `s_{k+1}` is the
first accepted attempt). Then (PROVED, report 17 C3):
`P[fail] ≤ Σ_k (1 − p_req)^{4096} + Σ_k P[s_{k+1} ∉ 𝒮_{k+1}]`.

A property `Q` of `s_{k+1}` can enter `𝒮_{k+1}` only in one of three ways:

- **(i) Deterministic.** It follows from acceptance. Examples: lower-plane energies `≤ N u_B` with
  the shift; top-plane energy `≤ cap_z/M² + N/4`; `ê`/`t̂` envelopes with F-A/F-B.
- **(ii) Checked by the prover.** The event is added to the attempt. Its failure must be `≤ slack`
  for **every** `s_k ∈ 𝒮_k`: `0.0031` at `t = 40/39` (T2). It then costs nothing in absolute
  failure.
- **(iii) Unchecked high-probability.** Suppose `P_attempt[¬Q] ≤ η` for every `s_k ∈ 𝒮_k`. The
  first accepted attempt satisfies `P[¬Q | accept] ≤ η/p_att ≤ 40η` (PROVED: conditioning on an
  event of probability `≥ 1/40`). This adds `40η` to the absolute failure per level, so it needs
  `η ≲ 2^{-128-log2 n_L-5.3} ≈ 2^{-136}`. For a cell tail that means `λ = √(2 ln(2N/η)) ≈ 14`
  instead of 6.

In all three cases the quantifier is "every admissible `s_k`". An average over earlier levels or
over inputs is never available. Since `𝒮_0` is everything, any invariant must reproduce itself for
every admissible input (worst case). `t̂_k` and quotient digits are functions of `s_k` alone, so a
nonce cannot redraw them: their caps must be of type (i). `ê_k` depends on the evaluation point; it
is retryable only if the point is derived after the nonce.

---

## 6. Q4 — quantitative options

Each option below states the rigorous cap before and after, against the typical model, which
typical assumption becomes rigorous, and what remains.

### 6.1 (a) Drop the shift on later levels

| | lowest planes, cap / `N u_B` |
|---|---|
| typical | 1.07 |
| provable with shift | **1.000** (22 S2) |
| provable without shift, rigorous | 2.977 (B=16), 3.0 (large B), by the counterexamples of §3.3–3.4 |
| without shift, assuming genericity | Chebyshev `1 + λ·cv/√N` with `cv = 0.894`, `λ = 1/√η = 18`: 1.063 at `N = 2^16` |

Nothing becomes rigorous by dropping the shift. The saving is the shift's own `≤ 2–20` B per level.
**Verdict: keep the shift on every level.**

### 6.2 (b) Rigorous per-coefficient tail for storage width

The study's typical rule is a cell bound of `8σ_avg`.

**One level, rows of known energy** (T3, N = 2^18, η = 0.003, so `λ = 6.16`; ratio to `8σ`):

| rows | deterministic `B'κ_1X` | `‖s‖∞` Hoeffding | NA (F5), true variance |
|---|---|---|---|
| digit rows, `X/rms = 1.73` | 2.6 – 21 | 1.33 | 0.87 – 1.08 (U64), up to 2.1 (U128 at B'=256, `ρ^{-B'}`) |
| top rows, `X/rms = 8` | 12 – 97 | 6.16 | 1.07 – 1.37 (U64), 1.3 – 2.5 (U128 / F64 measured `α`) |
| top rows, `X/rms = 30` | 45 – 363 | 23.1 | 1.6 – 3.7 |
| F64 at certified `α = 0.235`, `B' = 256` | | | 3.9 – 8.4 (`α^{-B'}` dominates) |

So the `8σ` rule becomes **rigorous up to a factor ≤ 1.4 (≤ 0.5 bits)** (NA + Chernoff, every
witness) *given* that every row energy is within about `(8/6.2)² ≈ 1.7×` of the segment average.
The factor above 1 comes from the Bennett range term on top rows. The assumption that **remains**
is row homogeneity, and nothing enforces it:

- **Worst case given only the caps** (`worst_row.out`; energy concentrated in `k` equal entries of
  one row index).
  - The NA bound is `0.23–0.90·√cap_z` with a union over the row's cells, and up to
    `1.03·√cap_z` with a union over all cells.
  - The same family has true quantiles at least `2X = 0.234·√cap_z` (k = 1, exact). In the
    Gaussian regime (large `k`) they are `≈ λσ_r = λ/√(t·d)·√cap_z = 0.57–0.76·√cap_z`, where the
    Chernoff exponent is tight to leading order.
  - So the deterministic `‖z‖∞ ≤ √cap_z` is within about 1 bit of anything provable. By contrast
    `√cap_z / 8σ_avg = √N/8`, which is 64 at N = 2^18.
- **Row-energy invariant across levels.** The per-row deviation factor from report 17 T4 with a
  union over `m` rows is 23–35 per level (T5). The `‖s‖∞` form compounds as
  `X/σ: 10.7, 47, 205, 895` over levels 1–4 (T4), i.e. 0.4, 2.6, 4.7, 6.0 bits above typical,
  capped by `√cap`.
- **Honest runs do concentrate.** Sparse root: cell max / `σ_avg` is 40, 19, 6.9 at L0–L2 (§3.4).

**Verdict.** A rigorous tail prices storage width only one level after digit-bounded rows. The
study's `coef=tail` option bought 57 B (`s5`) or 50 B (`s6`).

Under projected L2 nothing range-checks the top plane. Storage width (WitnessCoeffs, fold
accumulators, CRT capacity, `CompactPairFoldLut`; READ `21-architecture.md` table l.274–282) is a
prover performance choice. So **make it independent of completeness**:
- an exact runtime check that the attempt's coefficients fit the fast width;
- a wide fallback (i16/i32 coefficients, i64 accumulators) when they do not;
- no new transcript event and no retry.

Completeness is then rigorous at any planned width. The planner can choose planes for proof size
alone. The fallback rate is a performance question, bounded by the NA tail whenever rows are
spread.

**Only protocol-visible width:** the terminal response wire is `i16` (READ
`akita-types/src/proof/tail_segments.rs:190–215`). The provable rows flag `>i16` because
`log2 cap_term = 30.60`, so `√cap = 2^15.3`; even the best rigorous bound, `≥ 0.9·√cap`, exceeds
2^15. Options:
- constrain the terminal plan to `√(t·cap_term) ≤ 2^15`;
- add an escape or width tag to the terminal encoding: zero bytes in the typical case, bounded in
  the worst.

**Gain.** In typical mode, relaxing cells from `2^6/2^8` to `2^15` takes 63,923 B to 59,721 B
(−4,202 B, `s5`/`s6`). Provable+shift at `2^6/2^8` is 69,856 B: 7 levels, terminal 49,148, `>i16`.
**Provable+shift at relaxed width: not run.**

CONJECTURE: most of the 5,933 B provable–typical gap at `2^6/2^8` comes from width-forced planes
and the extra level, so it would close. The remaining parts are the terminal cap (+0.73 bits,
+948 B at `2^6/2^8`) and `t`-compounding on top-plane shares (≤ 0.037 bits per level).

### 6.3 (c) Per-segment caps for `ê`, `t̂` at later levels

Envelope ÷ uniform mean per scalar (22 §3.4, CHECK there):

| | cap ratio |
|---|---|
| no shift | 2.977 – 3.000 |
| F-A shift | 1.001 – 1.346 (1.0010 at 128-bit, `log B = 6`) |
| F-B shift | 1.00001 – 1.0058 |
| typical | 1.07 |

Smoothing adds nothing rigorous: `ê` is deterministic in `s_k` and the point; `t̂` depends on the
prefix-shared `A` (§2). The F-A/F-B rows are already rigorous, and F-B and good-`log B` F-A beat
the typical margin. **Verdict:** F-A everywhere, F-B where `log B` divides the field width.

### 6.4 (d) Root frozen `t̂_0` over setup randomness

`t̂_0` is fixed at commitment time, so no nonce or shift can act on it unless the shift is in the
commitment.

**PROVED.** If `A` is uniform and the block entries of `s_0` generate `R_q` (no common CRT zero),
then each `t_b = A s_b` is uniform on `R_q^{n_A}`, and independent across `b` when the `s_b` are
independent. A common CRT zero restricts `t_b` to a proper ideal, but coefficient marginals stay
uniform.

**CHECK** (`root_that.out`, q = 257, d = 8, `n_A = 2`, 32 blocks, 4000 draws of `A`):
- chi² is flat (253, 274 and 253 on 256 df);
- the mean energy equals the uniform mean (ratios 0.9999, 0.9978, 1.0000);
- CV is 0.023 for generic blocks but 0.130 for equal blocks, i.e. no `1/√B'` gain. The
  CRT-zero case behaves like the generic one.

Bernstein at `2^-128` (T6, field digit profiles from report 17):

| `N_eff` (independent uniform scalars) | cap ratio |
|---|---|
| `≥ 2^16` (generic inputs) | 1.011 – 1.016 |
| 4096 | 1.065 – 1.084 |
| `n_A·d = 768` (**all blocks equal**: repeated or constant polynomials, honest inputs) | 1.259 – 1.293 |
| deterministic envelope | 2.98 – 3.00 |
| F-B in the commitment | ≈ 1.006 (commitment format change) |

**Notion.** This is completeness for inputs chosen independently of the public setup, at
`2^-128` per input. It is not "every input": for a fixed `A`, short inputs with bad `t̂` exist by
counting, though finding them is an SIS-type search. If this notion is accepted, the cap must be
priced at the repeated-block structure, 1.26–1.29.

**Verdict:** prefer F-B in the root commitment if its format may change. Otherwise keep the
deterministic envelope. Use the setup notion only with explicit sign-off.

### 6.5 (e) Concentration of `‖z‖²` instead of Markov 40/39

**No.** `t = 40/39` costs 0.037 bits of norm² per level (T2), and nothing beats Markov from moments
at `t ≈ 1` (report 17 T2). Rank-1-like witnesses do not concentrate: for one block and one
frequency, `‖z‖²/E‖z‖² = |c(ζ)|²/κ²` has range up to `Γ²/κ² = 4.3` (filtered) or
`κ_1²/κ² ≈ 37` (unfiltered). CHECK: the all-`−8` roots in `multilevel.out` (constant rows) give
`‖z‖²/(κ²‖s‖²)` between 0.09 and 6.6 across runs at L0, against 0.97–1.04 for generic roots.

What more slack *would* buy is room for checked events: `t = 1.05` gives slack 0.026. That is
unnecessary once storage width has a fallback (§6.2).

---

## 7. Q5 — stronger forms

**PROVED (by the structure of the security argument):**
- Security prices each level at its enforced SegmentBound caps. Those are public schedule
  constants, so the cap chain must be worst case over admissible histories, and expectations enter
  only through the per-level Markov event.
- A joint Markov `Σ_k ‖z_k‖²/E_k ≤ t·L` makes per-level caps `t·L·E_k` (worse).
- Transcript-adaptive caps make security price the largest admissible cap (no gain).
- `t` compounds through the top planes only, at `≤ t^L` on the top-plane share (`≤ 0.037·L` bits).

So no joint form lowers an enforced cap. Cross-level "smoothing" improves expectations, and the
schedule does not price expectations. Under the retry structure, joint events would need
backtracking across levels' nonce budgets, for no cap gain. Not recommended.

---

## 8. What to implement, and model changes for the study

**Implement:**
1. Scalar shift on ResponseDigits lower planes at every level, and F-A (F-B where `log B` divides
   the field width) for OpeningDigits/InnerImageDigits at every level `≥ 1` (report 22). No level
   boundary in projected L2.
2. Storage width independent of completeness: exact fit check and wide fallback for WitnessCoeffs,
   fold accumulators and CRT chunks. HonestMagnitudes then carries no storage-width event. Terminal
   response: either the planner constraint `√(t·cap_term) ≤ 2^15`, or an escape/width tag in the
   `i16` wire.
3. Root `t̂_0`: F-B shift in the root commitment if the format may change; otherwise the
   deterministic envelope. The setup-randomness notion only with explicit sign-off, priced at 1.29.
4. Selective-L2 documentation: state the level-3 boundary as empirical. Add `B·ln(1/α)` (certified
   `α`) to `log_term` for filtered families, or mark the universal Linf cap as heuristic for them.

**Study model changes** (`projected_l2_study`):
- **M1 (required).** Provable+shift rows with storage width removed from plane selection (cells
  `≤ 2^24`, or no constraint) for fp128-dense-26, fp128-onehot-30 and fp64-dense-26. Terminal
  handled by either (i) the constraint `√(t·cap_term) ≤ 2^15` or (ii) a typical-zero escape. Report
  bytes, levels and terminal cap against typical at `2^15` (59,721 B).
- **M2.** In provable mode, replace `coef=tail` (`‖s‖∞` Hoeffding) by the deterministic bound
  except on levels whose source rows are all digit-bounded; or drop it (50–57 B). Not needed once
  M1 holds.
- **M3.** Packed levels (PACK/64): price unfiltered packed draws (today's code: `κ²` of the
  unfiltered family, operator norm `κ_1`) next to the planned filtered ones.
- **M4.** Root `t̂_0` variants: deterministic (2.98–3.0), F-B (≈1.006, commitment change),
  setup-randomness (repeated-block 1.26–1.29, from `N_eff = n_A·d` Bernstein at `2^-128`).
- **M5 (selective-L2 comparison only).** Universal Linf cap with `log_term + B·ln(1/α)` for filtered
  families.
- Failure accounting is unchanged: one Markov event per attempt at `t = 40/39`. No other event is
  needed once M1 holds.

---

## 9. Checks run

All under `/tmp/claude-0/s/069108245065/scratchpad/smoothing/`; outputs in `*.out`.

| script | what it checks | result |
|---|---|---|
| `sampler_facts.py` | exact prefix fractions, never-drawn positions, marginals | table in §2 |
| `fourier_toy.py` | exact enumeration (d=8, B=8): F1–F5, C6 submodules | all PASS |
| `cell_tail.py` | Monte Carlo per-cell tails, U64/U128/F64, 5 witness shapes, against `H_inf`, `H_top`, NA, NA/α | no violation; NA about 10× above empirical at 4σ |
| `multilevel.py` | 5-level toy, 6 roots, with/without ideal `t̂` | §3.4 table |
| `odd_persist.py` | level-1 recurrence of the ×2.98 excess with odd block count | True in 20/20 trials; 8 blocks: False |
| `worst_row.py` | rigorous cell bound vs `√cap_z` with only the cap known | 0.23–1.03 |
| `root_that.py` | `A s` uniformity and energy CV, generic / equal / CRT-zero blocks | flat; CV 0.023 / 0.130 / 0.023 |
| `tables.py` | `λ(N,η)`, slack vs `t`, T3 ratios, `‖s‖∞` compounding, T4 row factor, root Bernstein caps, 2-adic costs | `tables.out` |

No cargo commands were run and no repository files were changed.
