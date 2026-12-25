# 13 — Certificate status of `akita-projection`

Read-only research, 2026-12-25. Nothing in any repository was modified; nothing was built or posted.
`[R]` = read in a file or recomputed exactly by my own script. `[I]` = my inference.

Revisions looked at

| Repo | Path | Revision |
|---|---|---|
| Akita | `/home/user/akita` | checkout is `quang/serene-planck-fyxx8a` @ b7a5e0053; `plan.rs`, `plan/certificate.rs`, `codec.rs` are identical to main @ 08043b3a (`git diff --stat` shows only `core.rs`, `lib.rs`, transpose files differ) |
| FastBool | `/home/user/quangvdao/fast-bool` | main @ 80ee146; `retry-loop` fetched to FETCH_HEAD (0e8b039) |
| Lean | `/home/user/quangvdao/projection-certificates` | main @ 42e5724; `grid-certificate-timing` fetched to FETCH_HEAD (8afba34) |

Scripts (all mine, exact integer arithmetic unless marked float), in `/tmp/claude-0/s/069108245065/scratchpad/certs/`:
`hashes.py`, `tail.py`, `run_validate.py`, `run_akita.py` (output `out_akita_256.txt`), `repin.py` (output `out_repin.txt`), `tiers.py`, `scalar_sup.py` (float).
`out_akita_2048.txt` is a partial finer-grid rerun that I stopped after the first shape (4 × (43,43,40): published bound in [143.165, 143.172] bits at the pinned ρ; clipped scalar plus collapse term in [135.999, 136.003]). It changes no conclusion.
Paper text: `/tmp/claude-0/s/069108245065/scratchpad/pdftext-fb/fast-bool.txt` (from `fast-bool/fast-bool.pdf`).

---

## 0. Verdicts

1. Every pinned `(e, rho_lb_num, certificate_hash)` in `plan.rs` is exactly what the `fastbool-params` certifier outputs under the **clipped-energy scalar** `K = 681/1250, t = 25123/10000`. Reproduced bit for bit. The two widest shapes need a degree-768 exp table that upstream `fastbool-params` rejects, so they came from a locally modified certifier.
2. The clipped-energy bound is **named but never stated or proved** in either repository, in either fetched branch, or in the bundled paper PDF. The published paper and the Lean repository prove a different bound (`K = 21/40, t = 3`, collapse term, fan-in condition).
3. Under the published bound, the two 160-output shapes are certified at their pinned ρ with about 7 bits to spare (exact integer check passes at 2^-143). The five Q64 fallback shapes are **not**: rigorous lower bounds on the published bound's value at the pinned ρ are 2^-123.2, 2^-124.1, 2^-124.2, 2^-95.6, 2^-79.7. The earlier float figures were right as the coarse-grid evaluation.
4. Re-pinning the five fallbacks under the published bound costs 5–7 grid steps: 0.22–0.31 bits of `Q/H`.
5. No Lean theorem covers any Akita shape. Lean proves 4 × (43,43,43,43,40) for `n = 2^20..2^34`, `H = n`, abort 2^-40, and Aerie's Falcon shapes. The soundness core is already generic in `C`, `Q0`, `p`, `n` and has no entry bound.
6. All 35 honest-cap tiers are exactly valid and minimal. Lean proves the moment bound they rest on only for the 5-stage shape.
7. No certificate or Lean statement exists for a masked projection.
8. Neither side branch adds a theorem or a shape.

---

## 1. Provenance of the constants in `plan.rs`

### 1.1 What `plan.rs` pins

`/home/user/akita/crates/akita-projection/src/plan.rs`

| Constant | Lines | Shape | `e` | `rho_lb_num / 2^64` | `certificate_hash` |
|---|---|---|---|---|---|
| primary 3-layer | 170–188 | 4 × (43,43,40) | 767 | 16.5676 | f0737abc72ed49c37946 |
| primary 2-layer | 190–208 | 4 × (43,40) | 476 | 2.1910 | 674909441219c29aa3ad |
| Q64 fallback | 210–249 | 4 × (64,64) | 595 | 85.30 | 4c48cb2aefd83ff69cd8 |
| Q64 fallback | 251–290 | 4 × (56,56,56) | 884 | 606.5 | 2e05739c6adcc387bd81 |
| Q64 fallback | 292–331 | 2 × (128,128) | 641 | 351.3 | 93325168a9bfa4b88718 |
| Q64 fallback | 333–373 | 1 × (384,384) | 727 | 4954.5 | 53cc43b0d638ec6fa1d3 |
| Q64 fallback | 375–415 | 1 × (512,512) | 750 | 10054.7 | a870d04b466b99e0e5b2 |

Fallbacks are tried only when `modulus == Q64_MODULUS` (plan.rs:598–605). Q128 always gets a primary shape with radices `[2^(ν−12),64,64]` or `[2^(ν−6),64]` (plan.rs:689–693). `[R]`

### 1.2 Checks I ran

* `hashes.py` `[R]`: each of the seven hashes equals the first 20 hex digits of SHA-256 over the fastbool canonical JSON `{topology, scalar record, projection_bits: 136}` with the scalar record of `Scalar::PAPER` (`K = 681/1250`, `t = 25123/10000`, `a = 1/1024`, `r = 33/32`, 192-bit masses, 160-bit exp, `b_upper = 121/500`). Five match with `exp_taylor_degree: 128`. The (384,384) and (512,512) hashes match only with `exp_taylor_degree: 768`.
* Upstream cannot produce the last two `[R]`: `certify.rs:94–108, 257` returns `WidthTooLarge` for a width the degree-128 table does not cover; `docs/params.md:128–131` says this happens at width 213 or more; `Scalar::from_record` recognises only PAPER and LEAN. `plan.rs:334, 376` says "degree-768 Taylor bound". So those two certificates came from a patched certifier that is not in the fast-bool repository.
* None of the seven certificate JSON files is in `fast-bool/certificates/` (590 files) `[R]`.
* `run_validate.py` `[R]`: my independent port of the certifier reproduces exponent, failure numerator, denominator and next failure numerator of five shipped certificates exactly.
* `run_akita.py` `[R]`: the port, run on the seven Akita shapes with the clipped scalar, returns exactly the pinned `e` and the bit counts in the `plan.rs` comments (136.039457, 136.058088, 136.140, 136.421, 137.183, 137.359, 145.104), and `rho_lb_num == floor(ρ·2^64)` for all seven.
* `plan/certificate.rs:10–58` `[R]`: Akita's own `validate` rechecks only the exponent table, the peak, and `rho_lb_num·2^(10L+5e) ≤ 2^64·33^e`. It recomputes no tail probability. The hash is an opaque label inside Akita.

### 1.3 Where the clipped-energy bound is described

All `[R]`:

* `fast-bool/docs/params.md:119–124`: "It uses the earlier clipped-energy scalar estimate Pr[E' <= zQ] <= K^c e^(tz) with K = 681/1250 and t = 25123/10000 (`Scalar::PAPER`; the published paper's Section 3 and Lean repository certify the same schedules and caps using K = 21/40, t = 3 with a collapse term and the no-overflow bound)".
* `docs/params.md:149, 155`: "The first four come from the earlier clipped-energy certificate"; "The clipped-energy proof does not need [the no-overflow check]".
* `crates/fastbool-params/src/model.rs:120–124`: "The clipped-energy scalar constants … from the earlier certificate". `Scalar::LEAN` is documented as "Used only by the float screen; nothing certifies them here".
* `crates/fastbool-params/src/size.rs:15–21`: same statement.
* `crates/fastbool-params/src/certify.rs:1–24`: the certificate is "conditional on the supplied scalar estimate (paper Section 3) and on the support condition".
* `certify.rs:521–540` `scalar_self_check`: `t ≥ 1250/2401`, `(1 + e^{-9t} + e^{-(49/50)²t} + e^{-(101/50)²t}) / (2(1 − e^{-9t})) < K`, `K·e^{t·b_upper} > 1`.
* `tools/params/exact.py` (~line 55): "The paper's certified constants (CertifiedJL scalar estimate)"; the header says the code was copied from `fast-bool-paper` commit 048db09.
* `retry-loop` branch docs call it "the paper's scalar estimate" and say "The first four come from the paper's proof (Section 3)… The paper's clipped-energy proof does not need it". Main relabelled this to "earlier clipped-energy certificate".

What is absent `[R]`:

* The PDF text has no occurrence of "clip", "681", "25123" or "121/500". Its Section 3.3 (Definition 3.1, Theorem 3.2, Lemmas 3.3–3.7; txt lines 565–683) uses `K = 21/40, t = 3`.
* The Lean repository mentions 681/1250 once, as a comparison row in `scripts/fastbool-certificate.md:158` ("Paper: K = 681/1250, t = 2.5123, R = 33/32, no collapse term").
* `fast-bool-paper`, `CertifiedJL`, `CertifiedProjections` and `euclidean_lower_tails.tex` are not on this machine.

Conclusion: an earlier paper draft contained the clipped-energy proof; the published paper replaced it. No statement or proof of it is available to check.

### 1.4 Hypotheses of the clipped-energy bound `[I]`

Reconstructed from the checks the tools enforce, not from a statement:

* A one-row modular MGF bound on the energy clipped at `(q/3)²`. The `e^{-9t}` terms, the 49/50 and 101/50 factors and `b_upper = 121/500` are periodization terms for a residue outside `[-q/3, q/3]`.
* Plan-level conditions only: `9C < q²` and `9·Q0·peak ≤ q²` with `peak = max prefix Π 121c_i/500`. Akita enforces both (plan.rs:726–741).
* No entry bound on the source, no fan-in condition, no collapse term.
* If that reconstruction is right, it would hold for an arbitrary field vector fixed before the seed. I cannot confirm it because the statement is unavailable.

### 1.5 Hypotheses of the published bound `[R]`

Paper Theorem 3.2 (txt lines 565–585) is stated for any `q`, any `g`, any widths `c_1..c_L`, any radices, and "For every s ∈ F^n with ‖s‖² ≥ Q0". The paper says "A cheating prover may commit to arbitrary field entries, with no bound on its coordinates" (txt line 301). Conditions:

| Paper | Meaning | Akita enforcement |
|---|---|---|
| (7) `f_i(τ_{i−1} − 1) ≤ (q−1)/2` | no wraparound | plan.rs:661–698, with `τ_i = (2⌊√C⌋+1)·2^(L−i)`, which is at least the paper's `2^(L−i)⌊√C⌋+1` |
| `2(τ_i − 1) < τ_{i−1}`, `τ_L² > C` | collapse lemma | holds identically for Akita's τ `[I, one-line algebra]` |
| (8) `(Pr[Π Z_{c_i} < θ] + ε)^g ≤ 2^-136` | tail | **not checked by Akita**; the pinned ρ certifies a different inequality |
| (9) moment bound | completeness | tiers, plan.rs:113–168 |

So Akita already enforces every hypothesis of the published theorem except (8).

---

## 2. Exact reproduction

Method `[R]`: `tail.py` builds, for each width, a finite law that is stochastically below `Z_c` (upper bound on the failure probability) and one that is stochastically above it (lower bound), on a geometric grid, and convolves them exactly in integers. `ε = 1 − Π(1 − 2^{-c_i})` is added as an exact rational. Bits are `−g·log2(·)`.

| Shape | pinned `e` | (b) clipped, no ε: certifier `e`, bits | clipped scalar + ε, bits at pinned `e` | (a) published + ε at pinned ρ: 33/32-grid upper-rounded bits | (a) rigorous two-sided value at pinned ρ (257/256 grid) | exact integer check `≤ 2^-136` at pinned `e` |
|---|---|---|---|---|---|---|
| 4 × (43,43,40) | 767 | 767, 136.039 | 135.927 | 143.065 | [143.152, 143.206] | **passes** (passes up to 2^-143) |
| 4 × (43,40) | 476 | 476, 136.058 | 135.957 | 143.215 | [143.252, 143.299] | **passes** (up to 2^-143) |
| 4 × (64,64) | 595 | 595, 136.140 | 136.140 | 120.65 | [121.89, 123.22] | fails; refuted |
| 4 × (56,56,56) | 884 | 884, 136.421 | 136.421 | 120.58 | [122.83, 124.10] | fails; refuted |
| 2 × (128,128) | 641 | 641, 137.183 | 137.183 | 121.23 | [122.91, 124.23] | fails; refuted |
| 1 × (384,384) | 727 | 727, 137.359 | 137.359 | 88.64 | [92.51, 95.61] | fails; refuted |
| 1 × (512,512) | 750 | 750, 145.104 | 145.104 | 66.30 | [75.00, 79.72] | fails; refuted |

Reading the table:

* The earlier figures in note 10 (143.07, 143.22, 120.6, 120.6, 121.2, 88.6, 66.3) are **correct** as the upper-rounded value on the 33/32 grid.
* They understate the published bound by 1–13 bits because of grid rounding. The upper end of each interval is a rigorous cap on what the published bound can give at the pinned ρ. For the five fallbacks it is below 136 in every case. This is not a rounding artifact.
* "Refuted" means the published *bound* exceeds 2^-136 at that ρ. It does not mean the projection is unsound there; the clipped route may well be true.
* For the two primary shapes, the clipped scalar with a collapse term lands at [135.99, 136.03] on the fine grid: undetermined. This does not matter because the published scalar covers them.

### 2.1 ρ that restores 2^-136 under the published bound

`repin.py` `[R]`, Akita's own grid `ρ = (1/1024)^L (33/32)^e`. Asserted integer inequality: `(N(e) + ⌈den·ε⌉)^g · 2^136 ≤ den^g`.

| Shape | pinned `e` | largest certified `e` | ρ | `rho_lb_num = floor(ρ·2^64)` | cost in `log2(Q/H)` |
|---|---|---|---|---|---|
| 4 × (43,43,40) | 767 | 801 | 47.1665 | 870067728278900989242 | −1.509 (pin is conservative) |
| 4 × (43,40) | 476 | 508 | 5.8653 | 108196267926446644134 | −1.421 (pin is conservative) |
| 4 × (64,64) | 595 | 590 | 73.137 | 1349140340965924858656 | +0.222 |
| 4 × (56,56,56) | 884 | 877 | 488.98 | 9020157876922977352761 | +0.311 |
| 2 × (128,128) | 641 | 636 | 301.22 | 5556474941210647487913 | +0.222 |
| 1 × (384,384) | 727 | 720 | 3994.4 | 73683819661233141825033 | +0.311 |
| 1 × (512,512) | 750 | 743 | 8106.3 | 149535134883299693058824 | +0.311 |

`C` and `H` do not change; only `Q_z = ⌈(C+1)/ρ⌉` grows by the last column. Whether a fallback still passes `Q_z < q` and Lemma B at the boundary of its (ν, H, abort) range after that 0.2–0.3 bit increase was **not** rechecked; it needs one run of `select_for_modulus` per affected input with the new constants. These `rho_lb_num` values come from my script and should be regenerated by whatever tool Akita adopts, not copied.

### 2.2 Alternative: keep the pinned ρ, prove one scalar lemma `[I]`

The published proof skeleton with the scalar `(t, K) = (2.5123, 681/1250)` and a collapse term certifies the five fallbacks at their pinned `e` (column 4 of the first table: 136.14, 136.42, 137.18, 137.36, 145.10). It needs one new fact, `ternary.MGFConstant (25123/10000) (681/1250)`, the analogue of `EntryLaw.ternary_mgfConstant` (CosineSup.lean:191).
`scalar_sup.py` (float, not a certificate): `sup_w E|cos(√(tw/2)G)|^{2/w}` is attained at `w = 1`, value `(1+e^{-t})/2`: 0.524894 at `t = 3` (margin to 21/40: 0.000106) and 0.540541 at `t = 2.5123` (margin to 681/1250: 0.004259). The new lemma has about 40 times the margin of the one already in Lean.

---

## 3. Lean coverage

### 3.1 What is proved `[R]`

`ProjectionCertificates/FastBool/Main.lean`:

| Theorem | Lines | Statement |
|---|---|---|
| `fastbool_p64_sound`, `fastbool_p128_sound` | 59–63, 65–69 | `20 ≤ k ≤ 34`, `n = 2^k`, any `ChainShape` with fan-ins from `Params.fanIn`, any `s` with `Q0 k ≤ centeredSqNorm s`: accept probability ≤ 2^-136 |
| `fastbool_p64_complete`, `_p128_complete` | 89–97 | `centeredSqNorm s ≤ 2^k`: reject probability ≤ 2^-40 (moment order 20) |
| `_lift`, `_lift_real` | 99–125 | `Q0 k < p` and the Booleanity lift inequality |

Fixed in the model: 5 stages with 43,43,43,43,40 rows (`Model.lean:18–25, 38–44`), 4 groups (`Model.lean:56–62`), `collapseEps` for that shape (`Model.lean:65`), `η = 114569963854888960/2^45 ≈ 3256.27` (`Params.lean:35`), caps and radices tabulated for k = 20..34 (`Params.lean:12–27`), `p64 = 2^64 − 59`, `p128 = 2^128 − 1780711455` (`Params.lean:8–9`; same primes as Akita).

Aerie (`Aerie/Falcon.lean:225ff`, `Aerie/Params.lean:36–46, 163–194`): 4 branches × 4 stages of 43 rows feeding one shared 156-row final stage, `p = 2^64 − 59`, Falcon-512/1024 only; soundness assumes bounded public coefficients, `|s2| ≤ 2047` and the rowwise norm identity mod p.

The only scalar constant proved: `EntryLaw.ternary_mgfConstant : ternary.MGFConstant 3 (21/40)` (`Certificates/Families/MultiStage/CosineSup.lean:180, 191`).

### 3.2 Distance to Akita shapes

No Akita shape is an instance: Akita has 2 or 3 stages, widths (43,43,40), (43,40) or the wide fallbacks, groups 4/2/1, `ν = 10..26` (Lean has 20..34), `H` free (Lean has `H = n`), abort up to 2^-129 (Lean has 2^-40).

Already generic, usable as is `[R]`:

| Lemma | Location | Generic in |
|---|---|---|
| `stage_collapse_le` | `MultiStage/Lemmas/Collapse.lean:80` | p, τ, c, table shape |
| `ctr_mul_eq_mul_ctr` | `MultiStage/Lemmas/NoOverflow.lean:29` | p, fan-in |
| `stage_mgf_le`, `stage_smallBall_le`, `stage_stochGe`, `StochGe.bind_mul` | `Lemmas/MGF.lean:179`, `Compose/Domination.lean:327, 376, 170` | t, K, c |
| `MomentBound.stage/ofFun/andThen/tail_le` | `Compose/Moments.lean:149–220` | c, t |
| `eventProbability_piPMF_forall`, `_exists_le` | `FastBool/Model.lean:90, 115` | g |
| `chainInvariant_initial/extend/reshape` (private) | `FastBool/Soundness.lean:170–215` | stage count |

Shape-specific, needs a new instance or a generalisation `[R]`:

* `ChainShape`, `chain`, `chainInt`, `projection`, `Accept`, `collapseEps` (`Model.lean:18–65`).
* `chain_law`, `chain_accept_le`, `projection_accept_le` (`Soundness.lean:234, 309, 349`). `projection_accept_le` is already parametric in `n, p, C, Q0, τ, η` with hypotheses `hτ`, `hfan`, `hcap`, `h43/h40`, `hη`, `hs`, and no entry bound on `s`.
* `chainMoment`, `chainInt_momentBound`, `projection_reject_le` (`Completeness.lean:17, 20, 63`): parametric in `p, C, H, t`, fixed to the 5-stage shape.
* `smallBallCheck`, `eventProbability_mulLaw_iidProd_four`, `budget_of_nat` (`Certificates/Families/FastBool/GridCheck.lean:49, 128, 171`): hardcode 21/40, t = 3, four equal factors plus one, g = 4, 2^136.
* `Seg58.lean`: the kernel-checked laws for widths 43 and 40.

### 3.3 Effort for `akita_q128_sound` / `akita_q64_sound` `[I]`

For the two primary shapes, both primes:

1. A 3-stage and a 2-stage chain model with `chain_law` and the accept bound. The invariant lemmas are generic, so this is a shortened copy of `Soundness.lean` (about 370 lines today for 5 stages).
2. One grid certificate per shape. The width-43 and width-40 laws of `Seg58` can be reused; only the product check and η change. Margin is 1.4–1.5 bits of ρ, so a coarse law suffices. `scripts/fastbool-certificate.md` reports 16 s and 6.4 GB for the 5-factor check; 2–3 factors are smaller.
3. Parameters: Akita computes `C`, radices and `Q_z` at run time from `(ν, H, abort)`. The natural statement takes Akita's checks as hypotheses (`hfan`, `C < Q0·η`, `Q0 < p`), which is the form `projection_accept_le` already has. No table over ν is needed.
4. Completeness: a 2/3-stage `chainMoment` and one decidable inequality per tier `g·2^abort·Π(c_i/2)_p ≤ (mult/2^32)^p`, independent of `H` and ν. 35 tiers.

No new mathematics for wide entries or `ν < 20`: `H` enters only through `C`, and the source has no entry bound in soundness.

For the five Q64 fallbacks, in addition: either re-pin (Section 2.1) and build laws for widths 64, 56, 128, 384, 512, or prove the scalar lemma of Section 2.2 and generalise `smallBallCheck` off 21/40. Widths 384 and 512 mean `K^c` near 2^-357 and 2^-476; the kernel check gets heavier, and the Lean note records one configuration killed at 36.7 GB.

---

## 4. Completeness

* Tier provenance `[R]`: `plan.rs:113–168` pins `(abort_bits, moment_order, mult_num)` for 35 tiers; `C_z = ⌈H·mult_num/2^32⌉` (plan.rs:624–628). `tiers.py`: every tier satisfies `g·2^abort·Π_i (c_i/2)_p ≤ (mult_num/2^32)^p` exactly, `mult_num` is the minimum at its `p`, and `p` is optimal within ±6. Examples of `log2(C/H)`: 16.697 (3-layer, 2^-40), 18.868 (3-layer, 2^-129), 11.565 (2-layer, 2^-40).
* This is paper condition (9) with `n` replaced by `H`. The paper proves it for `‖s‖² ≤ n` and 2^-40 (txt lines 583–585, 669–675); the proof uses only `‖X_0‖² ≤ n`, so `H` substitutes directly `[I]`.
* Lean `[R]`: `projection_reject_le` (`Completeness.lean:63`) proves reject ≤ `4·chainMoment t·H^t/C^t` for any `H`, `t`, `p`, but only for the 5-stage shape. `Params.honest_moment` (`Params.lean:72`) instantiates order 20, 2^-40, `H = 2^k`. None of Akita's tiers is instantiated.
* Hypothesis about the honest vector `[R]`: only `centeredSqNorm s ≤ H`. No entry bound. Akita's `z_abs_cap` enters only the `i64` bound (check 6).
* FastBool main also retries up to 4 times (`crates/fastbool/src/sumcheck.rs:375–378`). Akita uses a tier instead.

---

## 5. Lift conditions

| Akita check | plan.rs | Theorem | Needed for a pure norm identity? |
|---|---|---|---|
| `Q_z < q` | 630–649 | Lean `fastbool_*_lift`; paper Theorem 2.1 | **Yes.** With `‖ctr(z)‖² < Q_z < q` and claimed `B ≤ H < q`, `Σ z_a² ≡ B (mod q)` is an integer equality `[I]` |
| `2^ν·Q_z < (q − Q_z)²` | 630–649 | paper Theorem 2.1 (`Q0 + √(nQ0) < q`); Lean `lift_p64/p128` (`Params.lean:80–90`) | No. It bounds `Σ ctr(s_i)` for the Booleanity identity `Σ s_i² − s_i` `[I]` |
| Lemma A | 661–698 | `stage_collapse_le`; paper Lemma 3.3 | Yes, under the published route |
| Lemma B | 661–698 | `ctr_mul_eq_mul_ctr`; paper Lemma 3.4, condition (7) | Yes, under the published route |
| `9C < q²`, `9·Q·peak ≤ q²` | 726–741 | none available | Only for the unproved clipped route |
| `i64` layer bound | 700–724 | none (honest-prover arithmetic) | No. It is a prover no-overflow condition; the verifier checks ranges in `codec.rs:45–70` `[I]` |

The verifier's acceptance predicate matches the theorems' `Accept`: per-group `Σ_j y² ≤ C_z` (`codec.rs:52–67`) `[R]`.

Not covered by any theorem here `[R]`: Akita expands seeds with SHAKE128 + ChaCha12 (`lib.rs:22–24`); the paper's PRG argument is for AES-128-CTR in the ideal-cipher model (txt lines 411–417); Lean models ideal iid ternary entries (`scripts/fastbool-lean-plan.md` §1.3).

---

## 6. Masked variant

None. `[R]`

* Paper: "Because the reduction reveals y, it is not zero knowledge; an application that needs privacy must add it" (txt lines 417–418).
* Lean: `Model/Modular/Projection.lean:39–56` defines `shiftedModularProjectionSqNorm` (a row-wise integer shift fixed before sampling) with one lemma that a zero shift recovers the unshifted norm. `Probability/Product/RowTensorization.lean:173–198` has row-tensorization lemmas that mention affine shifts, for a dense sparse-Rademacher matrix. No tail bound, no structured shape, nothing for `w + β·Π(S)`.
* fast-bool code and docs: no masking, hiding or zero-knowledge statement.

---

## 7. The two branches

* `projection-certificates` `grid-certificate-timing` (8afba34, 2026-12-02) is an ancestor line of main. Main (42e5724) adds one commit that changes `radixTable` for k = 31..34 to cap the first exponent at 15. The branch adds nothing.
* `fast-bool` `retry-loop` (0e8b039) is older than main. Its content (bounded retry, `MAX_PROJECTION_ATTEMPTS = 4`) is already on main. Its only informative difference is the older documentation wording quoted in Section 1.3, which shows the clipped bound was once "the paper's proof (Section 3)".

---

## 8. Recommendation

Safe to make load-bearing today, on the published and paper-proved Theorem 3.2 (not yet instantiated in Lean):

* Q128, every ν: only primary shapes are used. Exact check passes at 2^-143.
* Q64 whenever the selected plan is 4 × (43,43,40) or 4 × (43,40).

Needs action before it is load-bearing:

* Q64 inputs that select a fallback. Either re-pin `e` to 590, 877, 636, 720, 743, or obtain a written statement and proof of the clipped-energy bound, or prove the scalar lemma of Section 2.2.

Documentation: `lib.rs:20`, `plan.rs:24–26` and `transpose.rs` say Projection Certificates "formalizes projection soundness and completeness in Lean". True for the construction, not for any Akita shape or constant. `plan.rs:172, 192` say "Certified by `fastbool-params certify`", which is the clipped route.

Smallest piece of work for an exact-rational certificate of the published inequality (8):

* A tool that outputs, per shape, the integer inequality of Section 2.1 and that `plan/certificate.rs` or a test can recheck. `tail.py` + `repin.py` already do this in about 250 lines of dependency-free Python and reproduce upstream certificates bit for bit.

Smallest piece of work for a machine-checked certificate: items 1–4 of Section 3.3 for the two primary shapes.

Open items I did not settle:

* The clipped-energy statement itself (source not available).
* Whether each fallback still admits its full (ν, H, abort) range after re-pinning.
* ChaCha12 seed expansion is outside every theorem.
