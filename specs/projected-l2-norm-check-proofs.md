# Spec: Projected L2 Norm Check — Proofs

| Field         | Value |
|---------------|-------|
| Author(s)     | @quangvdao, Claude |
| Created       | 2026-12-25 |
| Status        | active |
| PR            | #556 |
| Supersedes    | |
| Superseded-by | |
| Book-chapter  | |

This note proves the security claims of
[`projected-l2-norm-check.md`](projected-l2-norm-check.md) (the spec):
projection soundness, the Fiat–Shamir accounting of the seed, the B and D
collision bound, and the A collision bound at packing and multi-chunk folds.
Notation and the integer lift lemma are the spec's. "Akita" is ePrint
2026/1983, "Whiteout" ePrint 2026/3534 and "Aerie" ePrint 2026/2501. Every
proof lists its premises and what discharges each: a paper result, a code
check, or a verifier or schedule-validation check of the spec, named by what it
checks.

## Results

| Claim | Result | Section |
|---|---|---|
| Projection soundness | Every topology pinned in `akita-projection` has `ε_Π ≤ 2^-136` by Whiteout's Lemma B.1, collapse term included, at its pinned constants. The primaries 4×(43,43,43,40), 4×(43,43,40) and 4×(43,40) and the six twelve-group topologies 12×(15,14), 12×(15,16,14), 12×(15,18,18,14), 12×(15,22,22,14), 12×(15,18,18,18,14) and 12×(15,22,22,22,22,14) use Aerie's scalar (`K = 21/40`, `t = 3`); the five fallback topologies use FastBool's scalar (`K = 681/1250`, `t = 25123/10000`), which an exact certificate proves admissible. | §1 |
| Fiat–Shamir accounting | The seed is its level's checkpoint stage. The seed stage costs `ε_Π` per queried seed input, independent of `n_P`. For a schedule with projected-L2 levels, `ε_int(sch)` is eq. 194 with each such level's term `ε_h^sch` keeping its fold-challenge error `ε_cw,h` and its Stage 3 term, and with the rest replaced by the checkpoint segment's errors; a digit-range level that `setup_batch_level` names adds `N_SB/|E|` for its `SetupBatch` stage. | §2 |
| B and D collisions | B: a comparison class needs the L2 key `max_{ν,ν'} (√C_ν + √C_ν')² = 4·max_ν C_ν`. D: `4·cap_E`. | §3 |
| A collisions | `‖z_A‖² ≤ 64·min{κ₁², Γ²}·cap_Z2` holds at packing folds and at multi-chunk folds. | §4 |

## 1. Projection soundness

### 1.1 The published route at any scalar

For `t > 0`, `0 < w ≤ 1` and `G ~ N(0, 1)` put
`h_t(w) := E|cos(√(tw/2)·G)|^{2/w}`.

**Lemma 1.** Let `K ≥ sup_{0<w≤1} h_t(w)`. A `c`-row matrix `A` of independent
entries with law `(1/4, 1/2, 1/4)` on `{−1, 0, 1}` satisfies, for every nonzero
real matrix `X` and `u ≥ 0`,
`Pr[‖AX‖² ≤ u·‖X‖²] ≤ F_c(u) := min(1, K^c·e^{tu})`.

*Proof.* With rows `a_1, …, a_c`, Markov's inequality and row independence give
`Pr[‖AX‖²/‖X‖² ≤ u] ≤ e^{tu}·Π_i E exp(−t‖a_iᵀX‖²/‖X‖²) ≤ e^{tu}·K^c`, the
last step by Aerie's Lemma A.2, which holds for every `t > 0`. ∎

Whiteout's Lemma B.1 reads the scalar only through its fact 3, which is
Lemma 1 at `(21/40, 3)` (Aerie's Lemmas A.2 and A.3). Facts 1 and 2 (Aerie's
Lemma A.1) involve no scalar; fact 4 (Aerie's Lemma A.4) uses only the
conditional bound `Pr[V ≤ u | history] ≤ F_c(u)`; fact 5 and the proof of
Lemma B.1 use no property of `F_c` beyond being that bound. Hence:

**Lemma 2 (Whiteout's Lemma B.1 at a certified scalar).** Let `(K, t)` be as in
Lemma 1 and `Z_c` have distribution function `F_c`. Fix `z` before the cores,
with `E(z) ≥ (C_z + 1)/η` for some `η > 0`, and assume Whiteout's (13) and
(14). Then all `G` groups accept with probability at most
`Π_g (ε_{F,g} + Pr[Π_i Z^{(g,i)} < η])`, with
`ε_{F,g} = 1 − Π_i (1 − 2^{−c_i})` and independent `Z^{(g,i)} ~ Z_{c_i}`. The
proof bounds the strict event `Π_i Z^{(g,i)} < η`.

### 1.2 A certificate for FastBool's scalar

**Theorem 3.** `sup_{0<w≤1} h_t(w) ≤ 681/1250` at `t = 25123/10000`.

*Proof.* `scripts/projection_certificates/scalar_bound.py` runs Aerie's
Lemma A.3 method with 3 replaced by `t`, in exact rational arithmetic. With
`x = 1/w` and `H(x) = h_t(1/x)`: the Fourier expansion of `|cos u|^{2x}`
gives `H(x) = a₀(x)·(1 + 2 Σ_k r_k(x)·e^{−tk²/x})`; the Wallis recurrence,
shifted 4096 steps, and `a₀(y) ≤ (πy)^{−1/2}` (log-convexity of `Γ`) bound
`a₀`; `H(x) ≤ √(b/a)·H(a)` on `[a, b]` covers `[1, 4]` with 20 intervals; for
`x ≥ 4`, `H(x) ≤ (1 + t)^{−1/2} + √(2/π)·e^{−α²/2}/α` with
`α = π√(x/(2t))`, at most 0.53919. The binding point is `w = 1`, where
`h_t(1) = (1 + e^{−t})/2 = 0.540541`, a margin of 0.0043 below
`K = 0.5448`. ∎

The checker also accepts `(3, 21/40)`, Aerie's Lemma A.3, and rejects
`K = 27/50`, which lies below `h_t(1)`
(`scripts/tests/test_projection_certificates.py`). `fastbool-params` names
FastBool's pair `Scalar::PAPER`.

### 1.3 The pinned topologies

**Theorem 4.** Let `ProjectionPlan::select_with_layout` admit a plan, in any
layout, with a topology `T` of `crates/akita-projection/src/plan/topologies.rs`,
and let `w` be fixed before the seed with `‖w‖² ≥ Q_z` (`q_z_upper`). Then
the projected image of `w` passes every group check of the verifier's image check with probability at
most the `ε_Π` of `T` below, and `ε_Π ≤ 2^-136` for every `T`.

| Topology | `ρ` | `Q_z/H_z`, tier 40 | bound at `(21/40, 3)` | bound at `(681/1250, 25123/10000)` | `ε_Π` |
|---|---|---|---|---|---|
| 4×(43,43,43,40) | 121.48 | > 2^14.79 | 2^-143.01 | 2^-135.88 | 2^-143.01 |
| 4×(43,43,40) | 16.57 | > 2^12.64 | 2^-143.06 | 2^-135.92 | 2^-143.06 |
| 4×(43,40) | 2.19 | > 2^10.43 | 2^-143.21 | 2^-135.95 | 2^-143.21 |
| 4×(64,64) | 85.30 | > 2^5.93 | 2^-120.64 | 2^-136.14 | 2^-136.14 |
| 4×(56,56,56) | 606.52 | > 2^8.29 | 2^-120.57 | 2^-136.42 | 2^-136.42 |
| 2×(128,128) | 351.32 | > 2^5.25 | 2^-121.23 | 2^-137.18 | 2^-137.18 |
| 1×(384,384) | 4954.50 | > 2^3.92 | 2^-88.64 | 2^-137.35 | 2^-137.35 |
| 1×(512,512) | 10054.75 | > 2^3.59 | 2^-66.29 | 2^-145.10 | 2^-145.10 |
| 12×(15,14) | 0.25 | > 2^12.06 | 2^-138.57 | 2^-132.41 | 2^-138.57 |
| 12×(15,16,14) | 0.14 | > 2^16.98 | 2^-138.45 | 2^-131.79 | 2^-138.45 |
| 12×(15,18,18,14) | 1.74 | > 2^17.50 | 2^-138.31 | 2^-132.08 | 2^-138.31 |
| 12×(15,22,22,14) | 5.43 | > 2^16.21 | 2^-137.74 | 2^-132.36 | 2^-137.74 |
| 12×(15,18,18,18,14) | 3.50 | > 2^20.43 | 2^-138.41 | 2^-131.92 | 2^-138.41 |
| 12×(15,22,22,22,22,14) | 119.59 | > 2^19.98 | 2^-136.73 | 2^-132.31 | 2^-136.73 |

*Proof.* Lemma 2 with `η = ρ`, the right side computed by
`scripts/projection_certificates/topology_bound.py`: an exact grid convolution
(Aerie's Lemma A.5 method, the grid law of FastBool's certifier) with the
collapse term `ε_F` added exactly. Premises:

| Premise | Discharged by |
|---|---|
| comparison law at each scalar | Lemma 1 with Aerie's Lemma A.3, or with Theorem 3 |
| Whiteout's (13) and (14): `τ_L = 2⌊√C_z⌋ + 1`, `τ_i = 2^{L−i}τ_L`, `2(τ_{i+1} − 1) < τ_i`, `f_i(τ_i − 1) ≤ (q − 1)/2` | `ProjectionPlan::certify`, its Lemma A and Lemma B checks (`plan.rs`) |
| `‖w‖² ≥ (C_z + 1)/ρ` | `Q_z = ⌈(C_z + 1)·2^64/rho_lb_num⌉` (`certify`, integer-lift check) and `rho_lb_num ≤ 2^64·ρ` (`plan/certificate.rs`, `validate`; `topology_bound.py`, "rho_lb") |
| the predicate is Whiteout's per-group `E(y_g) ≤ C_z` on centered images | the verifier's image check; its coordinate bound `m_j = ⌊√C_j⌋` is implied by the group bound |
| cores i.i.d. `(1/4, 1/2, 1/4)`, groups independent, `w` fixed before the seed | the seed's ChaCha12 expansion, modeled as ideal and outside every theorem; the spec's order invariant; §2.3 fixes `w` with the candidate |

The checker also confirms that every honest tier has `mult_num ≥ 2^32·ρ`, so
every admitted plan has `Q_z > H_z`, which the integer lift lemma's intervals
need (`cap_σ ≤ H_j < Q_j`). ∎

### 1.4 The pinned constants

The pinned grid exponents are what Lemma 2 gives at FastBool's scalar without
the collapse term; `topology_bound.py` recomputes every one that way. With the
term, the fallbacks' bounds are at most 2^-136.14, while for the primaries and
the twelve-group topologies the grid certificate gives 2^-131.79 to
2^-135.95 (4×(43,43,43,40) 2^-135.88, 4×(43,43,40) 2^-135.92, 4×(43,40)
2^-135.95, the twelve-group topologies 2^-131.79 to 2^-132.41), above
2^-136, so they are certified at Aerie's scalar. The comparison-chain non-clipping check of
`ProjectionPlan::certify` (`9·C_z < q²`, `9·Q_z·peak ≤ q²`) is a hypothesis of
FastBool's clipped-energy argument, which no proof here uses; the integer-lift
check implies it for every pinned topology at both moduli (`C_z < ρ·Q_z`; `9ρ`
and `9·peak` stay below `2^18 < q`).

## 2. The checkpoint structure with the seed

### 2.1 Stage types

Take the checkpoint structure of Akita's opening suffix (Prop. 10.44) and
change every projected-L2 nonterminal level:

- extraction stage: its fold challenge, as in Akita;
- checkpoint stage: the seed stage, whose answer is `(s_1, …, s_{n_P})` at one
  address, with no work predicate;
- plain stages: `λ`, `α`, `τ_C`, `τ₁`, the batching coefficients, the
  Stage 2 and Stage 3 rounds, and the receiving level's tensor-reduction and
  scalar-batching stages.

Def. 10.16(i) requires every plain stage to lie in a segment, and a segment
runs from a checkpoint to the next extraction or checkpoint stage. The seed is
the first challenge after the fold challenge, since the successor payload ends
the fold's messages and the shifts and flip bit are prover messages, so it is a
checkpoint or lies in no segment. `α` is a plain stage, with Akita's error.
Other levels keep Akita's structure.

### 2.2 The projected exact branch relation

Fix a projected-L2 level and a prefix `ξ` through the shifts and the flip bit;
it fixes the fold challenges, the successor payload, the shifts and the flip
bit. A table `w` on `{0,1}^ν`, in witness order, with `w_j := χ_{P_j} ⊙ w̄`,
satisfies the projected exact branch relation of `ξ` if:

- (i′) every entry on `I_C` lies in `{−1, 0}`;
- (ii) every row of the mode-selected relation holds over its native ring for
  the data in `ξ`, with consumers reading `x_g = G_g·d_g − T_g·1` and
  `y = (1 − 2f)·y' − f`;
- (iii′) **(L)** `‖w_j‖² < Q_j` for every part `j`; **(S)** `‖w_σ‖² ≤ cap_σ`
  for every `σ ∈ Σ`; **(Z)** `‖z‖² ≤ cap_Z2` for `z = Σ_k B^k ẑ_k − T·1` read
  from `w`, and on a multi-chunk level `(Σ_i ‖z^{(i)}‖)² ≤ cap_Z2`.

Here `cap_Z2` is the cap schedule validation derives (the spec's
derived-response-cap check), and A's stored response cap must equal it. Under
route (a) (`δ = 1`) the square sets on `I_Z` are `I_Z` or pieces of it, one per
chunk and per part, each with cap `Z_acc`. On one chunk `cap_Z2` is `Z_acc`
under route (a), and under route (b) (`δ ≥ 2`) it follows from the plane caps
as the response-norm check combines them. On `C ≥ 2` chunks, under either
route, it is the chunked cap the check derives from `Z_acc`:
`⌈(√(C·Z_acc) + C)²⌉` under route (a), and under route (b) the spec's
`⌈(√(C·Z_acc) + C·ε)²⌉` rounded up by at most 2. (L) follows from
(S): the parts lie in square-set-partitioned `L2Squared` segments, so
`‖w_j‖² ≤ Σ_{σ⊆P_j} cap_σ = H_j < Q_j` by Theorem 4's lift slack. Lemma 5
tests (L) first all the same, because its square-sum argument needs every (L)
to hold.

In (ii) the mode is the level's ring relation mode, quotient lift or reduced
evaluation, under its opening method. A shifted segment's consumers are the
rows that read it recomposed: under coefficient packing, the packing
consistency term on `ẑ` and the packed E events and scalar opening on `ê`;
under reduced evaluation, the reduced forms of the quotient-lift rows. A
flipped digit's consumers are the compression rows. Each reads the same
affine function of committed cells under every mode, so the shifts and the
flip bit change no step below. A carry-plane segment's gadget `G_g` has
`δ' + 1` planes, the last of weight `b^{δ'} mod q`; (ii) and (iii′) read the
stored depth, and B and D are keyed on the stored widths, so the carry plane
changes no step either.

Condition (i′) is the only alphabet: a projected-L2 level range-checks no
segment and carries no integer-quotient row. The ring-switch quotient digits on
`I_R` lie in no part and need no alphabet: Akita's Lemma 7.1(2) bounds the ring
switch for any choice of quotients, and (ii) and (iii′) do not read the
quotient entries. Akita's properties (a)–(c) hold:
the relation is decidable in polynomial time, refers to no later challenge and
no short opening of the successor payload (`Q_j` and the caps are schedule
constants), and refers to no norm message.

Nothing in the relation reads a bound on the witness the level folds. That
bound, a digit-range predecessor's digits or, at fold 0, the committed
source's encoding, enters only the honest prover's acceptance (the spec's
Completeness: fold attempt), so the relation and what follows hold at every
fold level, the root included.

It supplies what the one-fold extraction reads (Cor. 10.32, which is
Thm 10.31 after its first step): (i′) is Lemma 4.3's chain alphabet; (S),
with the square sets partitioning every `L2Squared` segment and the B and D
radii priced as `Σ cap_σ` over `I_T` and `I_E`, gives
`‖t̂‖² ≤ Σ_{σ⊆I_T} cap_σ` and `‖ê‖² ≤ Σ_{σ⊆I_E} cap_σ`, the radii of §3,
which replace Lemma 4.3's matrix-input alphabet; (Z) is the response bound of
Cor. 10.26 with `Z₂² = cap_Z2` (§4).

### 2.3 Checkpoint data and segment soundness

The candidate is the successor source `u`, decoded to the table `w`, and the
test is the relation of §2.2 at the seed's input. Two certificates with the same seed
input carry the same successor payload, so different sources give a kernel
vector by Cor. 10.25, as in Prop. 10.44. Certificates, combiners, witness map
and tree size are Prop. 10.44's. Segment soundness is Lemma 5.

**Lemma 5 (checks of a fixed successor source, projected-L2 level).** For every
successor source `u` and every stage input `ξ` from the seed's input through
the next fold challenge's input there are a bit `D(ξ; u)` and sets
`Bad_t(ξ; u)` such that (i) at the seed's input, `D = 0` exactly when no check
determined by `ξ` fails and `u`'s table `w` satisfies §2.2; (ii) at the next
fold challenge, Lemma 10.42(ii) holds; (iii) if `D = 1` and the answer avoids
`Bad_t`, then `D = 1` at every next input; (iv) `Bad_t` has probability at
most `ε_seed := max_j ε_{Π,j}` at the seed, `1/|E|` at `λ`, `N_SB/|E|` at
`SetupBatch` (§2.4), and Akita's `ε_{st,t}` at every other stage, with `τ_C`
charged `ν/|E|`.

*Proof.* As for Lemma 10.42: `D = 1` when a check determined by `ξ` fails or a
pending claim is false; `Bad_t` is empty when `D = 0` or a check has failed,
and otherwise is the set for the first false pending claim in a fixed order.

The pending claims at the seed's input, in order, are (i′), (ii),
`Lift_1, …, Lift_{n_P}`, `Cap_σ` for `σ ∈ Σ`, and `Resp`, where `Lift_j` is
(L) for part `j`, `Cap_σ` is (S) for `σ` and `Resp` is (Z). Their conjunction
is §2.2; this is (i). After the seed and the image-and-sum message, the
pending claims are (i′), (ii), the image claims
`Y_j : y_j ≡ Π_{s_j} w_j (mod q)`, the sum claims `S_σ ≡ ‖w_σ‖²` and, with a
shift, `L_k ≡ ⟨ẑ_k, 1⟩ (mod q)`.

*Seed stage.* Let `D = 1` with no failed check.

- First false (i′) or (ii): untouched; `Bad = ∅`.
- First false `Lift_{j*}`: `w_{j*}` is a function of `u` alone, since the
  projection reads the committed cells and the successor commitment binds them
  before the seed (the spec's order invariant), and `‖w_{j*}‖² ≥ Q_{j*}`. Let
  `Bad` be the seeds whose `s_{j*}` makes the centered image
  `ctr(Π_{s_{j*}} w_{j*})` pass every group check of the image check; by
  Theorem 4 it has probability at most `ε_{Π,j*}`. Outside it, if the image
  check accepts `y_{j*}`, then `|y_{j*,i}| ≤ m_{j*} < q/2`, so
  `y_{j*} ≡ Π w_{j*}` would make `ctr(Π w_{j*}) = y_{j*}` pass it; hence the
  image check fails or `Y_{j*}` is false.
- First false `Cap_σ`, so every `Lift_j` holds: `Bad = ∅`. If the square-sum
  check (`0 ≤ S_σ ≤ cap_σ`) accepts and `S_σ ≡ ‖w_σ‖²`, both lie in
  `[0, Q_{j(σ)})`, because `cap_σ ≤ H_{j(σ)}` by the definition of `H_j` and
  `H_j < Q_j` by Theorem 4's lift slack, and this interval is shorter than `q`
  (`certify`, integer-lift check). So `S_σ = ‖w_σ‖² > cap_σ`, a contradiction:
  the square-sum check fails or the sum claim is false.
- First false `Resp`, so every `Lift_j` holds and (Z) fails: `Bad = ∅`. If
  the sum claims on `I_Z` were all true, the integer lift lemma would make them
  exact: each square sum as above, and `L_k` because the linear-sum check
  (`L_k² ≤ N·S_k`) and Cauchy–Schwarz put `L_k` and `⟨ẑ_k, 1⟩` in
  `[−√(N S_k), √(N S_k)]`, of length `2√(N·Q_j) < q` for the part `j` that
  holds the shifted plane `k`: `N ≤ 2^ν ≤ 2^34` and `Q_j < q` give
  `4·N·Q_j < 2^36·q < q²`, both moduli exceeding `2^36`. Then the
  response-norm check would bound `‖z‖²` by `cap_Z2`: route (a) reads
  `S_{Z,0}`, the sum of the square sums of `I_Z`'s pieces, which is
  `‖ẑ‖² = ‖z‖²` (route (a) has no shift); route (b) unshifted has
  `‖z‖ ≤ Σ_k B^k‖ẑ_k‖ ≤ U`; shifted, with `ẑ_k^⊥ := ẑ_k − (L_k/N)·1`,
  `z = Σ_k B^k ẑ_k^⊥ + (Δ/N)·1`, so
  `N‖z‖² = N‖Σ_k B^k ẑ_k^⊥‖² + Δ² ≤ U² + Δ²` because
  `N‖ẑ_k^⊥‖² = N·S_k − L_k²`; on a multi-chunk level each chunk gets
  `V_i ≥ ‖z^{(i)}‖²` in the same way, so `(Σ_i ⌈√V_i⌉)² ≥ (Σ_i ‖z^{(i)}‖)²`.
  Each contradicts (Z) failing, so the response-norm check fails or a sum claim
  is false.

Every bad set accounts for one false claim, so the stage's error is
`max_j ε_{Π,j}`, whatever `n_P`.

*`λ` stage.* For the first false `Y_j`, `r := Π_{s_j} w_j − y_j ≠ 0` in
`F_q^m`. The part-image term claims
`Σ_x χ_{P_j}(x)·v_j(x)·W(x) = ⟨λ_j, y_j⟩` with `v_j = Π_jᵀλ_j`, whose left
side is `⟨λ_j, Π_{s_j} w_j⟩`; it is false unless `⟨λ_j, r⟩ = 0`, which has
probability `1/|E|` for `λ_j` uniform in `E^m`. This claim joins Stage 2's
batch.

*Other stages.* As in Lemma 10.42's proof (Remark 10.43's table), with three
differences. At `τ_C`, `Σ_{x∈I_C} ẽq_{I_C}(τ_C, x)·w(x)(w(x) + 1)` is
multilinear in `τ_C` and nonzero exactly when (i′) fails, so it vanishes with
probability at most `ν/|E|`. The square-set, part-image and linear-sum identities
enter Stage 2 batched with independent coefficients (`1/|E|`). Akita has no
`SetupBatch` stage: on the level `setup_batch_level` names, the verifier draws
one independent coefficient per claim of a setup-claim statement bound before
the draw. When the level offloads, the statement holds the level's own Stage 3
claim; if that claim is the first false one, the batched claim is false unless
a linear form in the coefficients with a nonzero coefficient vanishes, which
has probability `1/|E| ≤ N_SB/|E|`. Otherwise the first false claim is
untouched and `Bad = ∅`. No Stage 1, range tree or physical-L2 engine runs.
Item (ii) concerns only the end of the segment, which is Akita's. ∎

### 2.4 Error accounting

For a projected-L2 level `h`, replace Akita's eq. 189 and eq. 190 by

```text
ε_h^PL2     := ε_cw,h + ε_seed,h
               + (1 + k_ring,h + ⌈log n_h⌉ + c_h·ν + 1 + c_h + s_h·N_SB + 3ν) / |E|,
ε_h^sch,PL2 := ε_h^PL2 + o_h·2·log₂ N^R_setup,h / |E|,
```

where:

- `ε_cw,h` is the fold challenge's error of eq. 188, over the accepted challenge
  family, and the `o_h` term is eq. 190's Stage 3 term, both as in Akita;
- `ε_seed,h = max_j ε_{Π,j} ≤ 2^-136` (Theorem 4);
- the numerators are Lemma 5's: 1 for `λ`; `k_ring,h` for `α` and
  `⌈log n_h⌉` for `τ₁`, as in eq. 189; `ν` for `τ_C` on a compressed level
  (`c_h = 1`); 1 for each of the `1 + c_h` relation batching sites, which are
  `CompressionBinary` (`ρ_C`, on a compressed level only) and `Stage2Batch`,
  which draws `ρ_σ`, `ρ_{Π,j}` and `ρ_{L,k}`, each term of the relation
  sumcheck having its own coefficient; and 3 for each of the `ν` Stage 2
  rounds;
- `s_h·N_SB` charges `SetupBatch`, the batching site of external setup
  accumulation (`specs/external-setup-accumulation.md`), drawn after Stage 2
  and before Stage 3: `s_h = 1` on the level `setup_batch_level` names and 0
  elsewhere, and `N_SB := MAX_SETUP_BATCH_CLAIMS = 2^16` is the claim count at
  which the grinding plan prices the site
  (`independent_batch_loss_factor(MAX_SETUP_BATCH_CLAIMS)`,
  `crates/akita-params/src/transcript_grinding/plan.rs`). The level thus has
  `b_h = 1 + c_h + s_h` batching sites. Both charging rules bound the
  segment's error: every batched claim is fixed by the stage input before its
  draw, so Lemma 5's one-shot `1/|E|` suffices, while the plan's `values/|E|`
  (`independent_batch_loss_factor`) is the price of a coordinate-wise tree,
  which the checkpoint route does not build. `SetupBatch` keeps the plan's
  price so that its term matches the grinding plan; `λ` and `Stage2Batch`
  take Lemma 5's 1.

Eq. 189's range point, binary-support point, range-tree and norm-claim terms
have no counterpart, because a projected-L2 level runs none of those stages.

Akita's eq. 190 has no term for `SetupBatch` at any level. At a digit-range
level that `setup_batch_level` names, `SetupBatch` adds one stage to Lemma
10.42's segment, and Lemma 5's argument applies unchanged. Its transition is
Remark 10.43's "batch with independent coefficients" row: the bad set is
`1/|E|` when the level offloads and its own Stage 3 claim is the first false
claim, and `∅` otherwise. Define `ε_int(sch)` as eq. 194
with `ε_h^sch` replaced by `ε_h^sch,PL2` at every projected-L2 level and by
`ε_h^sch + N_SB/|E|` at a digit-range level that `setup_batch_level` names.
Inherited setup claims are outside this note; they belong to
`specs/external-setup-accumulation.md`, which gives no composition proof.

The opening suffix has no application-batching stage, so its stage errors sum
to at most `ε⁰_int(sch) := ε_int(sch) − ε_batch(sch)` (eq. 205), which is
eq. 206.

The proofs of Thms 10.45 and 10.46 apply with this note's results in place
of the premises Akita draws from its admissible family (Def. 9.2):

- Prop. 10.44's checkpoint data and Lemma 10.42 by §2.1–§2.3 and Lemma 5;
- the certified alphabets of C4 and of Def. 10.22(v) by (i′) and (S), with
  `β̄₂ := 2√cap_Z2` in Def. 10.22(i) and `β̄∞ := 2√cap_Z2`, since an L2 bound
  is also an L∞ bound; the ring-switch quotient digits need no alphabet
  (Lemma 7.1(2), §2.2);
- F1's norm-method clause (one recursive-witness response, at an
  evaluation-trace fold after the schedule's setup openings and response
  chunking have ended), by: §4 for packing and multi-chunk folds; the spec's
  schedule validation, which keeps precommitted and setup-prefix groups off a
  projected-L2 level, so the level has one group, whose A key schedule
  validation requires to be L2 (every key's norm kind matches its segment's
  bound, A included); Akita's Lemma 10.39(ii) for any offloaded edge out of or
  after the level; and Thm 11.2 for a chunked fold after the level, or Lemma 8
  if that fold is projected-L2;
- Table 3's B and D entries by §3's L2 keys.

So the Fiat–Shamir knowledge error is at most
`(Q + 1)·ε_int(sch) + Δ_setup + Σ_I Adv_I` (eq. 210), or the address sum
(211) with weight `ε_seed,h` at each queried seed input. Admissibility requires
eq. 195, `(Q_max + 1)·ε_int(sch) ≤ 2^-λ_FS`, for this `ε_int(sch)`.

- `ε_seed` is the only segment term not over `|E|`; `ε_cw,h` is over the
  accepted challenge family's size. The seed stage has no work predicate.
- A prover that changes `T`, `T_T`, `f`, the binding bytes or the nonce
  queries a new seed input, each charged once in (211); repeated queries to one
  input are one address. FastBool's "retries multiply `ε_proj` by `R`" is this
  count. The honest prover's image-abort retries are no soundness event.
- Thm 10.17 with `Q = 0` gives the interactive knowledge error. Akita's
  complete-tree extractor (Thm 10.40) does not cover projected-L2 levels; it
  would need an extraction argument for the seed stage.
- Akita's Lemma 10.42 assumes that the verifier computes a direct fold's own
  setup contribution. Under `SetupPolicy::Defer`, a direct fold takes it from
  advice instead (`FoldSetup::Deferred`,
  `crates/akita-verifier/src/stages/stage2.rs`); this note does not cover that
  policy.

Premises of §2:

| Premise | Discharged by |
|---|---|
| the table `w` is fixed before the seed | the spec's order invariant |
| `ε_{Π,j}` | Theorem 4 |
| `cap_σ ≤ H_j < Q_j < q` | the definition of `H_j`; Theorem 4's lift slack; `certify`'s integer-lift check |
| `cap_Z2` derived by the derived-response-cap check and equal to A's stored cap; route (a) has no shift; `ν ≤ 30`, or `ν ≤ 34` in the four-layer layout; no integer-quotient rows; the level opens no precommitted or setup-prefix group; every key's norm kind matches its segment's bound, A included (`FoldProofShape::derive`'s norm-kind check, in the spec's Architecture section); square sets partition every `L2Squared` segment and each lies in one part; the square sets of a shifted segment are unions of whole planes, so each shifted plane lies in one part; B and D radii priced as `Σ cap_σ`; every chunk's segments in projected parts | schedule validation in the spec |
| the setup-claim statement is bound before `SetupBatch`'s coefficients, one independent coefficient per claim | `specs/external-setup-accumulation.md` (Protocol); `prepare_outer_setup` (`crates/akita-verifier/src/setup_batch/outer.rs`) and `batch_coefficients` (`crates/akita-types/src/setup_claims/transcript.rs`) |
| the image, square-sum, linear-sum, shift and response-norm checks reject in release builds | the spec's typed-rejection invariant |
| seeds | read from the random oracle, their ChaCha12 expansion modeled as ideal |

## 3. B and D collisions

**Lemma 6 (L2 binding chain).** Akita's Lemma 4.3 holds with its matrix-input
premise replaced by `‖x̂‖² ≤ C` and `‖x̂'‖² ≤ C'` on centered lifts: two
different tuples that satisfy the rows with the same payload give a kernel
vector of `M_full` with coefficient L2 norm at most `√C + √C'`, or a kernel
vector of some `K_j` with coefficient L∞ norm 1.

*Proof.* As for Lemma 4.3. If the chain digits agree, `M_full(x̂ − x̂') ≡ 0`
and `x̂ ≢ x̂' (mod q)` because the tuples differ. The integer difference of the
centered lifts has L2 norm at most `√C + √C'`, and its coefficient-wise
centered reduction, the kernel vector's representative, has no larger norm.
For a sliced map, restricting to a nonzero slice and padding with zeros does not
increase the L2 norm. The chain case is Lemma 4.3's. ∎

**Radii.** An occurrence `ν` of a B view certifies `C_ν`, a bound on `‖x̂‖²`
for every input it accepts:

- projected-L2 scanning level: `C_ν = Σ_{σ⊆I_T} cap_σ`, from (S) of §2.2,
  with the square sets partitioning every `L2Squared` segment;
- digit-range scanning level: `C_ν = n·(b⋆/2)²` for `n` cells, because the
  range check certifies the balanced alphabet `{−b⋆/2, …, b⋆/2 − 1}` of the
  scanning level's base `b⋆` (Remark 10.24);
- canonical reference occurrence: `n·(b/2)²` for the canonical input alphabet
  of its registered profile (as in eq. 167).

Cor. 10.25 compares two openings of one payload at occurrences `ν, ν'` of one
class; Lemma 6 bounds their collision by `(√C_ν + √C_ν')²`. The class key, the
L2 form of eq. 167, is therefore

```text
η²_{B,C} := max_{ν,ν' ∈ C} (√C_ν + √C_ν')² = 4·max_ν C_ν,
```

attained by the diagonal pair, which covers two extractions at one occurrence.
D is local to one opening occurrence (Akita, Table 3), so
`η²_D = 4·cap_E` with `cap_E := Σ_{σ⊆I_E} cap_σ`; on a multi-chunk level every
chunk's `ê^{(i)}` lies in a projected part, which the square sets cover. F and
H keep norm 1. An L∞ occurrence also certifies the L2 radius above, while an
L2 occurrence certifies only `√C_ν` in L∞, so a class with a projected-L2
occurrence prices B in L2. Lemma 10.20 reduces each instance in its own norm
`p_I`, so L2 B and D keys enter the inventory unchanged, and schedule
validation checks every price against the class key. Akita's Table 3 has only
`p = ∞` for B and D, so this lemma extends its inventory.

For a class of digit-range occurrences only, `4n(b⋆/2)² = n·b⋆²` exceeds
`n(b⋆ − 1)²`, the squared L2 norm of a vector at the L∞ diameter, so the L2
key is never smaller there; Euclidean pricing pays off only by freeing the
radix. This is an observation about the estimator, not a soundness claim.

Premises of §3: (S) through §2's checkpoint; the square-set partition, radius
pricing and chunk placement of schedule validation; Remark 10.24 for
digit-range occurrences; the registered canonical alphabet for reference
occurrences; Cor. 10.25; Lemma 10.20.

## 4. A collisions at packing and multi-chunk folds

For one occurrence, Cor. 10.26 and Cor. 10.35(ii) give
`‖z_A‖² ≤ 64·min{κ₁², Γ²}·cap_Z2` under three premises: (A1) every accepted
challenge has `‖c‖₁ ≤ κ₁` and `‖c‖_{mul,2} ≤ Γ`; (A2) challenge differences
are units; (A3) Thm 10.31's subtraction gives `ι(c̄)s = z^{(1)} − z^{(0)}`
with both responses inside the enforced bound. Here `cap_Z2` is the derived
cap of §2.2, which (Z) enforces and at which A is priced, since schedule
validation requires A's stored response cap to equal it. Akita's family scope
(§9.3, F1) keeps the Euclidean route at unchunked evaluation-trace folds as a
simplification of the analysis, not a requirement, so the two cases below
check the premises; §2.4 discharges F1's schedule-wide ordering: setup
openings and later chunked folds.

**Lemma 7 (packing).** Let `ι : S = Z[Y]/(Y^s + 1) → R = Z[X]/(X^{d_A} + 1)`,
`Y ↦ X^{d_A/s}`, and let `P` be the permutation of coefficient indices
`a + (d_A/s)·j ↦ (a, j)` (`a < d_A/s`, `j < s`). For `c ∈ S`,
`M_{ι(c)} = Pᵀ(I_{d_A/s} ⊗ M_c)P`, so
`M_{ι(c)}ᵀM_{ι(c)} = Pᵀ(I_{d_A/s} ⊗ M_cᵀM_c)P` and
`‖ι(c)‖_{mul,2,R} = ‖c‖_{mul,2,S}`; also `‖ι(c)‖_p = ‖c‖_p` for
`p ∈ {1, 2, ∞}`, `ι` is a ring homomorphism, and units map to units.

*Proof.* Akita's Lemma 4.2. `R = ⊕_a X^a·ι(S)` (eq. 39), and
`X^a ι(u)·ι(c) = X^a ι(uc)`; the coefficients of `X^a ι(u)` sit at
`a + (d_A/s)·j < d_A`, without wraparound, and `Y^s = −1` maps to
`X^{d_A} = −1`. ∎

*Packing folds.* (A1): each projected-L2 level stores whether it draws
filtered, and `Γ` is the certified threshold `T` on a filtered level and `κ₁`
otherwise (`FoldChallengeFamily::collision_operator_bound`,
`crates/akita-challenges/src/fold_draw.rs`). A filtered draw takes `T` from the
family's certificate row (`projected_l2_operator_norm_rejection`,
`crates/akita-challenges/src/fold_draw/projected_l2.rs`) and accepts with the
predicate of `crates/akita-challenges/src/sampler/op_norm.rs`, whose contract
is that an accept means `max_k |c(ζ_k)| ≤ T` over the reals. That maximum over
the odd `2s`-th roots of unity is `‖c‖_{mul,2,S}`, since negacyclic
multiplication is a normal operator diagonalized by them. Unfiltered,
`‖c‖_{mul,2} ≤ ‖c‖₁ = κ₁`. The verifier derives every challenge itself and
rejects on pool exhaustion (`FoldDraw::draw_message`). Lemma 7 transports both norms to `R`, and
`ι(c) − ι(c') = ι(c − c')`, so `‖ι(c̄)‖_{mul,2} ≤ 2Γ` and
`‖ι(c̄)‖₁ ≤ 2κ₁`. (A2): pairwise differences are units in `S` (Akita §3.2),
hence in `R`. (A3): Thm 10.31's sibling step holds with coefficient packing
("Lemma 4.2 supplies both units from the same carrier difference"), and (Z)
bounds both responses. Lemma 10.23, eq. 177, gives
`‖z_A‖ ≤ 2·min{2κ₁, 2Γ}·2√cap_Z2`.
`role_a_collision_l2_sq_for_response_bound`
(`crates/akita-params/src/sis/norm_bound.rs`) prices A at `64·Γ²·cap_Z2`, at
least this bound, with no embedding factor.

**Lemma 8 (multi-chunk).** On a fold with `C` response chunks,
`ι(c̄_q)s_q = z_Σ^{(q,1)} − z_Σ^{(q,0)}` with `z_Σ := Σ_i z^{(i)}` (Thm 11.2,
eq. 246). By (Z), `‖z_Σ‖ ≤ Σ_i ‖z^{(i)}‖ ≤ √cap_Z2` on each branch, so
`‖ι(c̄)s‖ ≤ 2√cap_Z2` and Lemma 10.23 gives the same
`64·min{κ₁², Γ²}·cap_Z2`. The B, D, F and H radii are those of the unchunked
fold (Thm 11.2), with §3's L2 radii covering every chunk.

The multi-chunk response-norm check discharges (Z) through Lemma 5. Unlike the
L∞ radius of eq. 243, the collision carries no chunk-count factor beyond the
one in `cap_Z2`, which under route (a) is `⌈(√(C·Z_acc) + C)²⌉`. Across a
comparison class, eq. 166 applies with `p = 2` and the envelopes of eq. 165,
whose diagonal is the bound above; schedule validation requires an L2 route for
every pair of the class.

Premises of §4: (A1) by the code above; (A2) by Akita §3.2 and Lemma 7; (A3)
by Thm 10.31 or Thm 11.2 and (Z) of §2.2.

## References

- Akita, ePrint 2026/1983: §3.2, Lemma 4.2 (eq. 39), Lemma 4.3, Lemma 7.1,
  §9.3 (Def. 9.2, C4, F1), Def. 10.16, Thm 10.17, Lemma 10.20, Def. 10.22,
  Lemma 10.23 (eqs. 174–177), Remark 10.24, Cor. 10.25, eqs. 165–167,
  Cor. 10.26, Thm 10.31, Cor. 10.32, Cor. 10.35, Lemma 10.39, Thm 10.40,
  Lemma 10.42, Remark 10.43, Prop. 10.44, Thms 10.45–10.46, eqs. 188–190,
  194, 195, 205, 206, 210 and 211, Thm 11.2 (eqs. 243–246), Table 3.
- Whiteout, ePrint 2026/3534: Appendix B (eqs. 13–14, facts 1–5, Lemma B.1).
- Aerie, ePrint 2026/2501: Lemmas A.1–A.5.
- Code: `crates/akita-projection/src/plan.rs`,
  `crates/akita-projection/src/plan/topologies.rs`,
  `crates/akita-projection/src/plan/certificate.rs`,
  `crates/akita-challenges/src/sampler/op_norm.rs`,
  `crates/akita-challenges/src/fold_draw.rs`,
  `crates/akita-challenges/src/fold_draw/projected_l2.rs`,
  `crates/akita-params/src/sis/norm_bound.rs`,
  `scripts/projection_certificates/`.
- FastBool: `fastbool-params` (`Scalar::PAPER`, `certify`).
