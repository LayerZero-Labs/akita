# 04 — Whiteout: how shortness is proven and how it is wired

Scope: branch `whiteout/e2e` (head `5658dae25`), worktree `/home/user/wt/whiteout-e2e`.
All paths below are relative to that worktree unless they start with `/`.
Line numbers marked `~` are approximate (taken from earlier reading, not re-verified against the
final file state); unmarked ones were verified with `rg -n`.
Statements marked **(inferred)** are my reading of the code/certificates, not text found in the repo.
Nothing was built or run; all numbers come from source constants, commit messages, or hand arithmetic.

There is **no prose Whiteout spec in this branch**. `book/src/roadmap/zero-knowledge.md` still says
Akita has no ZK. The code cites an external "Whiteout specification" (§4.3 `wo:sec:response-proof`,
Thm `wo:thm:aerie-proj`, Lemma `wo:lem:response-reduction`). An older in-repo prose spec
(`specs/whiteout-akita.md`) lives only on sibling branches `origin/whiteout/sigma-retune` and
`origin/whiteout/w4-response-proof`; I extracted copies to
`/tmp/claude-0/s/069108245065/scratchpad/whiteout-akita-sr.md` and
`/tmp/claude-0/s/069108245065/scratchpad/whiteout-akita-w4.md`. The masking front end is specified
in the Jolt repo: `/home/user/jolt/specs/whiteout-masking.md` (`jolt-zk::masking`).

---

## 0. Headline findings for the L2-replaces-L∞ change

1. **The pattern** (Whiteout "completion", a.k.a. response proof): commit the short vector `z`
   *unexpanded* (no digit decomposition) → derive a projection seed from the transcript →
   send `y_Π = Π z ∈ ℤ^{m_Π}` and `B_z = ‖z‖₂²` **in the clear** → verifier does integer bound
   checks on `y_Π`, `B_z` → one degree-3 sumcheck proves both `⟨λ, Πz⟩ = ⟨λ, y_Π⟩` and
   `Σ_x Z̃(x)² = B_z` (plus the linear relation rows) → one evaluation claim `Z̃(r_z) = v_z`
   opened by ordinary (non-ZK) Akita. The projection only has to rule out mod-q wrap; the exact
   norm then comes from the sumcheck.
2. **Only one vector gets this treatment today**: the Gaussian Σ-response `z` in the ZK tail.
   The masked fold levels (the "first masked folds") still use Akita's ℓ∞ digit range proof, and the
   schedule admission **rejects** the L2 route at a masked level
   (`crates/akita-params/src/zk/schedule.rs:232`, `:412`;
   `crates/akita-verifier/src/stages/physical_l2_norm.rs:264`).
3. **Nothing hides the norm or the projection.** `y_Π` and `B_z` are public proof bytes. That is fine
   in the tail because `z` is a simulatable Gaussian response; it is not fine at a masked fold level,
   where `‖z‖²` is witness-dependent. **No four-square / Lagrange / slack mechanism exists anywhere
   in the code.** The older spec names it as the missing piece (§2.5.0, Q8).
4. **The projection has a large soundness slack**, but it does not enter SIS sizing: the certified
   extracted bound is `Q_z ≈ 6415·H_z` (3-layer primary, 40-bit abort tier) and only needs `Q_z < q`.
   SIS is priced from the *exact* `H_z`. This puts a hard ceiling on `H_z` per field:
   roughly `H_z < q/6415` with the primary topology (≈2^51 for Q64, ≈2^115 for Q128), relaxed to
   `≈ q/12` with the 1g×(512,512) Q64 fallback (512 outputs).
5. `akita-projection` is a standalone crate with no ZK dependency. On **main** (PR #518) only the
   plan/certificate/codec/core-sampling half exists; the forward pass, transpose evaluators and SIMD
   kernels are whiteout-only (+3841 lines relative to main).

---

## 1. Protocol overview

### 1.1 Pieces and order

Top-level driver: `crates/akita-zk-prover/src/backend/standalone.rs` (`prove_standalone_zk_opening`):
commit pads → mask evaluations → `prove_masked_prefix` → mask auxiliary block → lower the prefix to a
`ResidualRelation` → Σ-protocol + completion on the same transcript. Proof type
`StandaloneZkOpeningProof { pad_commitment, masked_evals, masked_prefix_narg, masked_auxiliary, akita_zk_proof }`.
The tail driver is `crates/akita-zk-prover/src/backend/mod.rs` (`prove_with_timings`:
`absorb_sigma_statement` → `prove_sigma` → `prove_completion`).
`crates/akita-zk-common/src/lib.rs` defines "tail" as everything after the cut: Σ-protocol and
completion proof.

| Stage | What happens | Where |
|---|---|---|
| Pad commitment | One-time pads `p` committed before the first challenge (LHL-hiding) | `crates/akita-zk-common/src/pad_commit/`, `/home/user/jolt/specs/whiteout-masking.md` |
| Masked prefix | Levels `0..=cut_level` run the **ordinary fold prover** over a masked channel; every private field message goes out as `m̂ = m + p` | `crates/akita-prover/src/protocol/prove/masked.rs` (module doc; `prove_masked_prefix` ~181), `crates/akita-types/src/transcript_grinding/masked.rs:1-10` |
| Cut | Stops after the cut level's Stage 2; hands off `ResidualOpening` (`w_k` digits, `t̂_res`, `r_res`, residual commitment `u_res`) | `crates/akita-prover/src/protocol/prove/masked.rs` ~40-70 |
| Σ-protocol | Gaussian response `z = y + c·s` over the lowered residual relation, with four-residue Gaussian transport and rejection | `crates/akita-zk-prover/src/sigma/prover.rs` (`prove_sigma` ~196, attempt loop ~354-620) |
| Completion ("response proof") | Clear proof that `z` is short and satisfies the affine/quadratic rows | `crates/akita-zk-prover/src/completion/prover.rs:457-729`, `crates/akita-zk-verifier/src/completion/verifier.rs:224-434` |

### 1.2 Masked prefix

- The verifier replays the fold verifier with claims held as **affine forms over pads**; the two
  per-level stage checks (`check_range_leaf`, `check_stage2_oracle`) are recorded and lowered into
  residual rows once the auxiliary block has arrived (`crates/akita-verifier/src/masked.rs:1-11`,
  `crates/akita-verifier/src/fold/masked_prefix.rs:1-3`).
- Those checks are written once over `ClaimDomain`
  (`crates/akita-types/src/stage_checks.rs:1-6`): the range leaf `claim = Σ_{k≤4} c_k·ri^k` costs two
  products + one auxiliary slot when masked (`:43-64`); the stage-2 oracle `claim = w·(B(w+1)+R)` is
  one product row (`:79-92`).
- A masked channel refuses a clear `exchange` ("a clear message was sent on a masked channel",
  `crates/akita-types/src/transcript_grinding/masked.rs:27-31`).
- **One-shot folds**: no retry, `nonce_bits = 0`, abort (`FoldOverflow`) instead of resampling, sized
  for `ZK_FOLD_SECURITY_BITS = 136` (`crates/akita-params/src/zk/mod.rs:55`, `one_shot_fold_target` `:239`).
  Reason: a public retry counter leaks about the witness.
- Masked levels are pinned to open basis 8 (`MASKED_LOG_BASIS = 3`, `schedule.rs:34`), one witness
  chunk (`:144`), and the level after the cut opens at `BLINDING_LOG_BASIS = 4` (`:40`, `:333`).
- Hiding columns: LHL sizing, entropy ≥ `(rows·d + hidden)·⌈log₂ q⌉ + 2λ + 8`
  (`crates/akita-params/src/zk/hiding.rs`, `blinding_cols_for`; `HIDING_SECURITY_BITS = 128`).
- Number of masked levels: `cut_level ∈ 2..=7`, default 3 → 4 masked levels (levels 0..=3)
  (`crates/akita-params/src/zk/mod.rs:35-41`, `masked_level_count` `:160`).
- Planner entry: `find_zk_schedule` runs the normal search with `ZkSearch` then
  `ZkOpeningSchedule::admit` (`crates/akita-planner/src/planner.rs:622-698`).

### 1.3 Σ-protocol and rejection

- Witness layout (`crates/akita-zk-common/src/sigma/layout.rs`): Group 0 `[z] = w_k ‖ t̂_res ‖ r_res ‖ pad`;
  Group 1 `[aux] = Bin(first_msg) ‖ Bin(theta) ‖ ξ_res ‖ ξ_p ‖ ξ_fm` (entries in {−1, 0}).
- Sampler: start on `4ℤ`, Gaussian payload, up to 32 attempts
  (`DEFAULT_MAX_SIGMA_ATTEMPTS`, `crates/akita-params/src/zk/transport.rs:19`), nonce search up to 256
  trials (`:21`). The only disclosed decision is the joint accept bit, which includes
  `‖z‖² ≤ H_z` and `‖z‖∞ ≤ β∞` (`accept`, `crates/akita-zk-prover/src/gaussian/transport/mod.rs:78`).
- Transport precondition `16·‖s‖² ≤ σ²` (`transport/mod.rs:56`).
- Precision budget: joint sampling error < 2^-140 per run
  (`crates/akita-zk-prover/src/gaussian/mod.rs` ~13-72).
- Wire message: `SigmaProofMessage { rho_pow_nonce, cm_t_fm, attempt_nonce: [u8;32], lift: [u8;32] }`.

### 1.4 Hand-off to ordinary Akita

The completion commits `Z` (Group 0) and `Aux` (Group 1) with **plain non-ZK Akita**
(`completion_config!` sets `IS_ZK = false`, `log_commit_bound = bits`,
`CommittedSourceClass::BalancedSignedDigit`; presets `CompletionZ19..Z31`, `CompletionFp64Z18/19/20/26`,
`CompletionAux2`; `crates/akita-zk-common/src/completion/pcs.rs`). The trait seam is
`CompletionPcsVerifier` / `CompletionPcsProver`
(`crates/akita-zk-verifier/src/completion/pcs.rs:134`, `crates/akita-zk-prover/src/completion/pcs.rs:267`).
Schedules for these two groups come from the ordinary planner `find_schedule`
(`crates/akita-zk/tests/support/completion.rs:209-252`). So after the fused sumcheck the recursion is
exactly base Akita, opening `Z(r_z) = v_z` and `Aux(r_aux) = v_aux` as one multi-group opening.

---

## 2. The shortness proof pattern (the key part)

### 2.1 Which vector

Exactly one: the Σ-response `z ∈ ℤ^{N_z}` (i32 coordinates, zero-padded to `2^{nu_z}`), i.e.
`w_k ‖ t̂_res ‖ r_res` shifted by the mask. It is committed **without digit expansion**; the completion
Akita instance is told the coordinate width via `log_commit_bound`.
The Aux group is not norm-checked; it gets a booleanity-style term `Aux·(Aux+1) = 0`.
No fold-level `z`, `t̂` or `ê` is projected or L2-checked anywhere on this branch.

### 2.2 Transcript order (completion)

Module doc: `crates/akita-zk-common/src/completion/mod.rs:1-27`. Prover:
`crates/akita-zk-prover/src/completion/prover.rs`; verifier:
`crates/akita-zk-verifier/src/completion/verifier.rs`.

1. Commit `Z`, `Aux` (`commit_shared_completion_groups`, prover.rs:500); absorb the root commitment.
2. `seed_Π` ← 32 bytes from two transcript field challenges, 0 PoW bits (prover.rs:511, verifier.rs:264).
   The seed is drawn **after** the commitment, so `Π` is independent of `z`.
3. Prover computes `(y_Π, B_z)` in one pass (`project_and_l2_sq_i32`, prover.rs:513), packs it
   (`encode_packed`, prover.rs:515) and appends the bytes to the transcript. Verifier decodes with
   `ProjectionResponse::decode_packed`, which enforces the integer checks.
4. `α_eval` (7 PoW bits) and the small product sumcheck for the quadratic rows.
5. `λ ∈ F^{m_Π}` (1 PoW bit): batching challenges for the projection rows.
6. `η, τ_grp, τ_pad` (6 bits), `τ_aux` (5 bits), `γ_lin, ζ` (2 bits).
7. Fused sumcheck (2 PoW bits/round).
8. Session tag, then the clear Akita opening (prover.rs:685, :701; verifier.rs:414).

PoW constants: `completion/mod.rs:62-74`, `sumcheck/mod.rs:10-13`.
Wire type: `CompletionProof { root_commitment, packed_projection: Vec<u8>, alpha_eval_nonce, product_sumcheck, lambda_nonce, eta_tau_pad_nonce, tau_aux_nonce, gamma_zeta_nonce, fused_sumcheck, opening_proof }` (`completion/mod.rs:108`).

### 2.3 Projection structure

Crate `crates/akita-projection`, construction from Quang Dao's FastBool; a Lean development
("Projection Certificates") proves soundness and completeness (`src/lib.rs:11-26`).

- **Tensor-train of ternary cores.** Index `a ∈ [2^{nu_z}]` is split into mixed-radix address digits
  `(a_0, …, a_{L−1})` with power-of-two radices. Layer `l` has a core
  `C_l[g][o][i][a_l] ∈ {−1, 0, +1}` with `P(±1) = 1/4`, `P(0) = 1/2`. Per group `g`, the column is
  `Π e_a = C_{L−1}[a_{L−1}] ⋯ C_0[a_0]` (reference implementation `Projection::column_i128`, `src/core.rs`).
- **Topologies** (`src/plan.rs:170-415`):

  | Topology | Use | Outputs `m_Π` | ρ (lower bound) | Soundness |
  |---|---|---|---|---|
  | `FB 4g×(43,43,40)` | primary, `nu_z ∈ 14..=26` | 160 | 16.5676 | 2^-136.04 (`:170-188`) |
  | `FB 4g×(43,40)` | primary, `nu_z ∈ 10..=13` | 160 | 2.1910 | 2^-136.06 (`:190-208`) |
  | `FB 4g×(64,64)`, `4g×(56,56,56)`, `2g×(128,128)` | Q64 fallbacks | 256 / 224 / 256 | — | ≥136 |
  | `FB 1g×(384,384)`, `1g×(512,512)` | Q64 "high-energy" fallbacks | 384 / 512 | ≈10055 for 512 | 137.35 / 145.10 bits (`:333`, `:375`) |

  Q128 only ever uses the two primaries; Q64 walks the fallback list until a certificate passes
  (`select_for_modulus`, `:530-607`). Radices for Q128 primary: `[2^{nu_z−12}, 64, 64]` (3 layers),
  `[2^{nu_z−6}, 64]` (2 layers) (`balanced_radices` ~938-973).
- **Randomness.** Per-layer ChaCha12 key = SHAKE128(`"akita.projection.core.v2"` ‖ seed ‖ layer ‖
  groups ‖ c_out ‖ c_in ‖ radix); each selector byte encodes four ternary coefficients
  (`src/core.rs`, `selector_coefficient`, `CORE_DOMAIN_TAG`, `PROJECTION_CHACHA_ROUNDS = 12`).
  Soundness assumes ChaCha12 is a PRG (`src/lib.rs:16-18`).
- **Hard limits** (`select_for_modulus`): modulus ∈ {2^64−59, Q128} only (`:537`); `nu_z ∈ 10..=26`;
  `0 < H_z < q`; `z_abs_cap ≤ 2^31`; abort bits ∈ 1..=129.

### 2.4 What the prover sends and what the verifier checks on it

`ProjectionResponse { y: Vec<i64>, sum_sq_z: u128 }` (`src/codec.rs`). Checks in `verify` (`:45-70`):

- `B_z ≤ H_z` (`:49`);
- every `|y_{g,j}| ≤ m_cap = ⌊√C_z⌋` (`:59`);
- every group `Σ_j y_{g,j}² ≤ C_z` (`:66`).

Encoding is canonical minimal-width: each coordinate offset-encoded in `elem_bits = bitlen(2·m_cap)`,
`B_z` in `bitlen(H_z)` bits (`src/plan.rs:746-747`, `packed_response_bytes` `:910`).
`FusedSumcheckInstance::validate` additionally rejects `B_z ≥ q`
(`crates/akita-zk-common/src/sumcheck/fused.rs:115`).

### 2.5 Certificate: thresholds, constants, failure probability

From `src/plan.rs:1-28` and `certify` (`:609-765`):

1. **Honest cap** `C_z = ⌈H_z · M_num / 2^32⌉`. `M` comes from pre-certified moment/Markov tiers at
   abort bits ∈ {40, 64, 80, 128, 129} (`:112-168`). Whiteout uses 40
   (`DEFAULT_PROJECTION_HONEST_ABORT_BITS`, `crates/akita-params/src/zk/l2_plan.rs:22`).
   Completeness is therefore *provable*: an honest `z` with `‖z‖² ≤ H_z` fails the projection check
   with probability ≤ 2^-40 (per the tier).
2. **Integer lift** `Q_z = ⌈(C_z+1)·2^64 / ρ_lb_num⌉` must satisfy `Q_z < q` and
   `2^{nu_z}·Q_z < (q − Q_z)²` (`:630-648`).
3. Lemma A `2(τ_{i+1}−1) < τ_i` with `τ_i = (2⌊√C_z⌋+1)·2^{L−i}`; Lemma B
   `fan_in_i·(τ_i−1) ≤ (q−1)/2` (modular non-wraparound per layer).
4. Comparison chain `9·C_z < q²`, `9·Q_z·peak ≤ q²`.
5. Deterministic i64 non-overflow of the forward pass from `|z_a| ≤ z_abs_cap`.

Hand arithmetic from the constants (**inferred**, not printed anywhere in the repo):

| Topology, 40-bit tier | `M = C_z/H_z` | ρ | `Q_z/H_z` |
|---|---|---|---|
| 4g×(43,43,40) | 106 276 (2^16.70) | 16.57 | ≈ 6415 (2^12.65) |
| 4g×(43,40) | 3 031 (2^11.57) | 2.19 | ≈ 1383 (2^10.43) |
| 1g×(512,512) | 121 907 | 10 055 | ≈ 12.1 |

**What the certificate buys (inferred).** If the committed mod-q vector's centered lift had
`‖z‖² > Q_z`, the per-group bound `‖y_g‖² ≤ C_z` would hold with probability ≤ 2^-136 over `seed_Π`.
So, except with that probability, `‖z‖² ≤ Q_z < q`, hence `Σ z_a²` does not wrap mod q, and the
sumcheck identity `Σ Z̃² = B_z` is an identity over ℤ. The exact bound `‖z‖² = B_z ≤ H_z` follows.
The projection's slack (`Q_z/H_z`) never reaches the SIS norm; it only tightens the requirement
`Q_z < q`. This matches the crate's phrase "136-bit integer-lift soundness" (`src/plan.rs:442`).

Consequence for sizing a base-Akita variant: `H_z` must stay below about `q/6415` with the 160-output
primary. On the 64-bit field that is ≈2^51, which a first-fold `z` may exceed; the fallback list
trades more outputs (up to 512) for a ratio near 12. A main-only test selects 512 outputs at
`H_z = 1.5·10^18 ≈ 2^60.4`, `nu_z = 21` on Q64
(`git show origin/main:crates/akita-projection/src/codec.rs`, test
`q64_wide_response_round_trips_and_rejects_extreme_coordinates`; absent on whiteout/e2e).

### 2.6 Consistency with the committed vector, and the exact L2 check: one fused sumcheck

Instance: `FusedSumcheckInstance` (`crates/akita-zk-common/src/sumcheck/fused.rs:25`), identity in the
doc comment (~12-23), input claim at `:123`:

```
B_z + ⟨λ, y_Π⟩ + γ_lin·b_η
  = Σ_{x ∈ {0,1}^ν} [ Z̃(x)·( Z̃(x) + (Πᵀλ)~(x) )
                     + γ_lin·( Ã_z(x)·Z̃(x) + Ã_aux(x)·Aux~(x) )
                     + ζ·eq(τ_aux, x)·Aux~(x)·(Aux~(x) + 1) ]
```

- `ν = max(nu_z, nu_aux)`; degree 3; compressed round polynomials `[c0, c2, c3]`
  (`FusedSumcheckProof { round_polys: Vec<[F;3]>, round_nonces, v_z, v_aux }`, `:135`).
- The `Z̃·Z̃` term is the exact L2 check; the `Z̃·(Πᵀλ)~` term is the projection consistency
  (`⟨λ, Πz⟩ = ⟨Πᵀλ, z⟩`); they share the factor `Z̃(x)`, so the projection costs **no extra sumcheck
  and no extra opening**.
- Zero-padding of `Z` above `N_z` and `Aux` above `N_aux` is enforced by adding
  `(1−τ_grp)·1_{j≥N_z}·eq(τ_pad, j)` to `A_z` and the analogous term to `A_aux`.
- The claim field has `|E| ≥ (2^64−59)²`: Q64 uses the degree-2 extension, Q128 the base field.
- Limits: `MAX_FUSED_SUMCHECK_VARS = 27` (`sumcheck/mod.rs:19`).

**Verifier terminal** (`crates/akita-zk-verifier/src/sumcheck/fused.rs`, `verify_fused_sumcheck` `:32`):
replay rounds (`replay_whiteout_rounds`), read `v_z, v_aux`, compute `(Πᵀλ)~(r_z)` with
`eval_transpose_at_point(&plan, seed_pi, &lambda, r_z)` (`:76`) in parallel with the linear weights,
then check (`:109`)

```
expected = z̃·(z̃ + π̃) + γ·(ã_z·z̃ + ã_aux·aux~) + ζ·eq·aux~·(aux~ + 1).
```

Output: `FusedSumcheckVerification { r_full, r_z, v_z, r_aux, v_aux }` — two evaluation claims on the
committed polynomials, discharged by the clear Akita opening.

**Cost of the `Πᵀλ` MLE at a point.** `eval_transpose_at_point`
(`crates/akita-projection/src/transpose/point.rs`) streams the ChaCha12 selectors and contracts `λ`
backward through the `L` cores against per-digit eq tables; no full-domain vector is allocated
(`src/lib.rs:10-13`). Work is one pass over all sampled coefficients:
`g·Σ_l c_{l−1}·c_l·radix_l` ternary entries ≈ 1.6 M at `nu_z = 24` with the primary (**inferred** from
the shapes: 4·(43·4096 + 43·43·64 + 43·40·64)). No measured figure for this call alone is committed;
the bench has a dedicated verifier phase `projection`/`fused_sumcheck` but no stored results.

**Prover side** (`crates/akita-zk-prover/src/sumcheck/fused/prover.rs`): materializes
`lz_f[x] = (Πᵀλ)[x] + γ·a_z[x] + pad[x]` with `PreparedTranspose` / `TransposeEvaluator::eval_slab` in
parallel slabs; round 0 runs on raw i32 `z` (`eval_round_zero`), later rounds on folded tables. It runs
in the secret pool with constant-time handling (ZK-specific).

### 2.7 What is *not* in the pattern

- No digit decomposition of `z`, no range leaf, no per-coordinate ℓ∞ proof. The ℓ∞ bound `β∞` is
  enforced only by the prover's rejection step and the i32 forward-pass cap (`z_abs_cap`), **not**
  proven to the verifier (inferred: the verifier-side statement is purely `‖z‖² ≤ H_z`).
- No Gram / limb-pair subclaims (that is main's selective-L2 LimbGram shape, §7.3).

---

## 3. Masking / hiding interaction

| Question | Answer | Evidence |
|---|---|---|
| Is the projection `y_Π` masked? | No. It is appended to the transcript as public bytes. | `verifier.rs` `transcript.append_bytes(&proof.packed_projection)` (~270); `CompletionProof.packed_projection` |
| Is `‖z‖²` revealed? | Yes, exactly (`B_z` is in the same packed blob). | `src/codec.rs:38-49` |
| Four-square / Lagrange / slack witness? | None. `rg` for four-square/lagrange finds only the *rejected alternative* in the selective-L2 spec. | `specs/selective-l2-fold-security-sizing.md:167`, `:535`, `:1414-1418` |
| Why is clear disclosure acceptable here? | `z = y + c·s` is the Σ-protocol response after rejection; its distribution is simulatable, so any function of `z` (including `Πz`, `‖z‖²`, and the whole clear Akita opening) leaks nothing beyond the accept bit. | **inferred** from the design; consistent with "clear completion" naming and `IS_ZK = false` |
| What leaks overall? | The joint accept decision / attempt nonce and the public shapes. | `transport/mod.rs:78` |
| L2 at masked levels? | Forbidden: "is masked on an L2 route", "commits the residual on an L2 route". | `crates/akita-params/src/zk/schedule.rs:232`, `:412`; `crates/akita-verifier/src/stages/physical_l2_norm.rs:264` |

Why forbidden: the older spec's §2.5.0 states that main's selective-L2 route sends `‖z‖₂²` in the clear
(at `akita-types/src/l2_sites.rs:39-50`, checked at `physical_l2_norm.rs:163` in that lineage), which is
witness-dependent at a masked level and therefore not ZK. The fix proposed there (never implemented):

- "a range proof on `cap − ‖z‖₂²` inside the masked transcript" — i.e. the four-square slack the user
  describes;
- one-shot worst-case ℓ2 cap sizing, `cap = ⌈Γ·ΣX_i⌉²` (δ = 0), or a McDiarmid tail (§2.5.3);
- SIS re-pricing at `2√cap` (§2.5.5).

Source: `/tmp/claude-0/s/069108245065/scratchpad/whiteout-akita-sr.md` lines ~315-440, ~559-666, ~2843-2889.

**Implication for "masked projections + four-square slack" at the first masked folds (inferred):**
all of the following are new work — (a) `y_Π` must go out as `ŷ = y_Π + p` over pads (so the verifier's
integer checks on `y_Π` become hidden range statements, or the projection is itself made simulatable by
mask-then-project); (b) `B_z` must be hidden and replaced by `cap − ‖z‖² = Σ_{i≤4} s_i²` with the four
squares committed and themselves bounded to prevent wrap; (c) the admission rule at `schedule.rs:232`
must be replaced; (d) one-shot (no-retry) ℓ2 cap sizing replaces the current rejection-based cap.
The masked channel and `ClaimDomain` lowering (`stage_checks.rs`) are the natural seam: an L2 terminal
check `claim = z̃·(z̃ + π̃) + …` is one product row, cheaper than the range leaf's two products + aux slot.

---

## 4. Parameters and security sizing

### 4.1 Response bounds (`crates/akita-params/src/zk/transport.rs`)

- `σ = ⌈4B⌉`, where `B²` is the public bound on `‖s‖²` (`gaussian_width`, `:31`); gives
  `κ = 1/16 + ‖s‖²/σ² ≤ 1/8`.
- `H_z = σ²·(n + 2⌊√(89n)⌋ + 180)` (`z_l2_sq_bound`, `:37`).
- `β∞ = ⌈σ·√(355/256·(40 + ⌈log₂(2n)⌉))⌉`, tail ≤ 2^-40 (`z_linf_bound`, `:50`).
- Caps: `MAX_TRANSPORT_COORDINATES = 2^27`, `MAX_TRANSPORT_SIGMA = 2^20−1`, `MAX_WITNESS_COEFF = 127`,
  `LIFT_MAX_COEFF = 31`, `LIFT_OP_NORM_BOUND = 192` (`:7-21`).

### 4.2 Plan selection (`crates/akita-params/src/zk/l2_plan.rs`)

- `ResponseBounds::new(modulus, n_z, b_sq)` (`:36-78`) rejects `H_z ≥ q` and `β∞ ≥ 2^31`.
- `ResponseBounds::projection` (`:80-92`) calls
  `ProjectionPlan::select_for_modulus(q, max(nu_z, MIN_NU_Z), H_z, β∞, abort_bits)`.
- `solve_for_dimension` (`:313-463`): LHL blinding columns; `n_z`;
  `b_sq = witness_len·B_w² + t_cells·B_outer² + live_radix_cells·8²`; collision norm (`:388-391`);
  ranks via `min_secure_l2_rank` (`:416-436`); fixed point in `AkitaZkL2Plan::select` (`:176-206`).

### 4.3 How the L2 bound feeds SIS

```
collision_l2_sq = WEAK_OPENING_FACTOR² · H_z = 1536² · H_z        (WEAK_OPENING_FACTOR = 8·192)
```

`crates/akita-params/src/zk/transport.rs:9-11`; recomputed and enforced at setup in
`crates/akita-zk-common/src/backend/setup.rs:127-140` via `sis_l2_table_key_for_collision_sq` and
`min_secure_l2_rank` (Euclidean SIS rank table). Ranks for `A_res`, `B_res`, `A_p` are ≥
`MIN_RESIDUAL_SIGMA_BINDING_RANK = 2` (`zk/mod.rs:52`). The factor 1536 is Σ-protocol-specific
(weak-opening / challenge-difference lift), not a projection constant.

### 4.4 Config knobs (`crates/akita-params/src/zk/mod.rs`)

`cut_level ∈ 2..=7` (default 3), `response_digits ∈ {7, 8}` — a leftover of the old radix-16 response
proof, now only a rank-table radius (`sigma_binding_radius`, `:180`) — `residual_ring_dimension ∈
{128, 256, 512}` (default 128), `ZK_FOLD_SECURITY_BITS = 136`.

### 4.5 Projection parameters

Outputs 160 (primary); soundness 2^-136; honest abort 2^-40; `C_z ≈ 106 276·H_z`; see §2.5.

---

## 5. Code map

### 5.1 Whiteout tail

| Concern | Location |
|---|---|
| Facade | `crates/akita-zk/src/lib.rs`, `crates/akita-zk/src/backend.rs` |
| Shared types, constants, PoW sites | `crates/akita-zk-common/src/{completion,sigma,sumcheck,pad_commit,backend}/` |
| Completion wire type | `crates/akita-zk-common/src/completion/mod.rs:108` |
| Affine row layout / batch weights | `crates/akita-zk-common/src/completion/weights.rs:3-100` (`AffineRowLayout`, `AffineBatchWeights`) |
| Fused instance / proof / output | `crates/akita-zk-common/src/sumcheck/fused.rs:25`, `:135`, `:148` |
| Completion prover | `crates/akita-zk-prover/src/completion/prover.rs` (`build_prover_linear_weights` 88-435, `CompletionTimingsNs` 437-452, `prove_completion` 457-729) |
| Fused sumcheck prover | `crates/akita-zk-prover/src/sumcheck/fused/prover.rs` |
| Completion verifier | `crates/akita-zk-verifier/src/completion/verifier.rs` (`eval_verifier_linear_weights` 8-215, `verify_completion` 224-434) |
| Fused sumcheck verifier | `crates/akita-zk-verifier/src/sumcheck/fused.rs:32-124` |
| Σ prover / Gaussian transport | `crates/akita-zk-prover/src/sigma/prover.rs`, `crates/akita-zk-prover/src/gaussian/` |
| Setup + SIS certificate | `crates/akita-zk-common/src/backend/setup.rs`, `crates/akita-zk-common/src/pad_commit/setup.rs:186-211` |
| Params | `crates/akita-params/src/zk/{mod,l2_plan,transport,schedule,hiding,residual}.rs` |

### 5.2 Masked prefix (changes to base crates)

`crates/akita-prover/src/protocol/prove/masked.rs` (444 lines), `crates/akita-verifier/src/masked.rs`
(826), `crates/akita-verifier/src/fold/masked_prefix.rs` (330),
`crates/akita-types/src/transcript_grinding/masked.rs` (303), `crates/akita-types/src/stage_checks.rs`
(94), `crates/akita-types/src/zk.rs` (415), `crates/akita-planner/src/planner.rs` (+228),
`crates/akita-planner/src/schedule_params/candidate.rs` (+293). Size of the branch relative to main:
160 commits, 559 files, +61 639 / −6 170.

### 5.3 `akita-projection` API and consumers

| Item | File | Role |
|---|---|---|
| `ProjectionPlan::select_for_modulus`, `certify`, accessors | `src/plan.rs:530`, `:609`, `:784-918` | O(1) pre-certified plan; serialized form re-certified on deserialize |
| `validate` (recompute peak and ρ lower bound) | `src/plan/certificate.rs` | plan validation (PR #518) |
| `Projection::sample`, `TernaryCore::sample`, `layer_key` | `src/core.rs` | deterministic cores from seed |
| `project_and_l2_sq_i32` | `src/forward.rs` | forward pass on `&[i32]`, fused with `B_z` and max-abs check; i64 later layers; SIMD + Rayon |
| `ProjectionResponse::{verify, encode_packed, decode_packed}` | `src/codec.rs:45`, `:80`, `:103` | wire codec + integer checks |
| `TransposeEvaluator`, `PreparedTranspose`, `eval_transpose_slab` | `src/transpose.rs` | prover: `Πᵀλ` over slabs |
| `eval_transpose_at_point` | `src/transpose/point.rs` | verifier: `(Πᵀλ)~(r)` streaming |
| Kernels | `src/kernels/{portable,avx2,avx512,neon,chacha}.rs` | selector expansion and contractions |

Consumers: `akita-params/src/zk/l2_plan.rs:85`; `akita-zk-common` (sigma layout `:70`, sumcheck,
completion, manifest); `akita-zk-prover` (completion prover, fused prover, pad_commit opening, secret
rng); `akita-zk-verifier` (fused sumcheck, completion).

**Main vs whiteout/e2e for this crate.** Main (PR #518, `121e539dd`, "validate projection plans and
reproduce their coefficients") has `arith, codec, core, kernels/{avx2,avx512,chacha,mod}, plan,
plan/certificate, plan/tests` only — no `forward.rs`, no `transpose*`, no NEON/portable kernels, and no
`akita-algebra`/`jolt-field` dependency. Whiteout/e2e adds those (+3841 / −111 against main) plus
`Projection::column_i128`. Main in turn has small changes whiteout lacks (a `U256::mul_div_ceil_u128`
helper, the Q64 wide-response codec test, a backward-seek ChaCha test). Expect a merge, not a
fast-forward.

---

## 6. Performance evidence

No benchmark result files are committed; `crates/akita-projection` and the zk crates have no `benches/`
directory. What exists:

- **Bench harness**: `crates/akita-zk/tests/standalone_bench.rs` (header 1-80) reports [min, median] ms
  per phase. Prover phases: `pad_commit`, `masked_prefix`, `sigma`, and six completion phases
  (`commit`, `projection`, `product_sumcheck`, `linear_weights`, `fused_sumcheck`, `akita_opening`).
  Verifier phases: `pad_check`, `masked_prefix`, `sigma_verify`, `projection`, `product_sumcheck`,
  `fused_sumcheck` (with `matrix_scan`, `pad_adjoint_eval`), `completion_opening`.
- **Commit-message figures** (Zen 4, per the messages; not reproduced by me):
  - `2dd1cddce`: standalone fused sumcheck 166 → 119 ms (Z30 preset).
  - `e9eb4f5cd`: standalone linear weights 259 → 114 ms.
  - `48d1e7743`: verifier time outside the phase clocks 0.707 → 0.192 ms.
  - `e3159375a`: Gram setup 11.85 → 4.01 ms for 1.81 M transport coefficients.
  - `4005333a4`: decode 32 Mi four-bit digits 39.00 → 4.31 ms.
  - `697450a79`: Gaussian sampler 124.0 → 76.5 ms (J20), 150.9 → 110.5 ms (J24).
  - `67bf8da24`: projection selector stream moved from SHAKE128 to seekable ChaCha12.
- **L2 vs range checks, the one direct comparison available**: the older Whiteout design proved the
  Σ-response through balanced radix-16 digits `e ∈ [−8, 7]` (`|e| ≈ 2^27`) and Akita's digit-range
  reduction; its spec §5.8 records verifier 3.8 s and prover 12 s with the digit-range kernel dominant
  (`/tmp/claude-0/s/069108245065/scratchpad/whiteout-akita-sr.md` ~2256-2312). The current design
  replaced it with unexpanded `z` + projection + exact L2, and the current per-phase numbers above are
  in the 100 ms range. These are different commits, presets and machines, so treat it as
  order-of-magnitude evidence only.
- **Proof-size contributions (computed from the codec formulas, inferred):**
  - packed `(y_Π, B_z)` = `⌈(m_Π·elem_bits + bitlen(H_z))/8⌉` bytes: 869 B at `H_z = 2^67`
    (primary, 160 outputs, 43-bit elements); 383 B at `H_z = 3·10^5`.
  - fused sumcheck = `3ν` claim-field elements + `ν` round nonces + 2 evaluations (`v_z`, `v_aux`);
    at ν = 24 on Q128 that is 74 field elements ≈ 1.2 KB plus nonces.
  - versus a digit range proof: no per-digit committed columns and no range-leaf sumcheck; the L2 path
    adds < 1 KB of projection bytes and shares its sumcheck with the relation rows.
- `scripts/profile_bench_report.py` has a `tail_z_slack_bytes` field (~line 454); I did not trace it.

---

## 7. Reuse for a non-ZK "L2 replaces L∞" change in base Akita

### 7.1 Reusable as-is

- **All of `akita-projection`** (plan + certificate, cores, forward pass, codec, transpose evaluators,
  kernels). It depends only on `akita-error`, `akita-algebra`, `jolt-field`; nothing ZK.
- **The fused-sumcheck `Z` term**: `Z̃(x)·(Z̃(x) + (Πᵀλ)~(x))` with input claim `B_z + ⟨λ, y_Π⟩`, the
  verifier terminal formula, and the padding term. The kernel is in `akita-zk-prover`, so it needs
  lifting out (and its secret-pool / constant-time handling dropped for non-ZK).
- **Transcript discipline**: commit → seed → clear `(y_Π, B_z)` → `λ` → sumcheck; 0-bit PoW on the seed
  is covered by the 2^-136 certificate.
- **`ResponseBounds`-style plan selection** and the L2 SIS plumbing
  (`sis_l2_table_key_for_collision_sq`, `min_secure_l2_rank`), which already exists for main's
  selective-L2 route.
- **Provable completeness**: the honest-cap tiers give an explicit abort bound (2^-40 … 2^-129), which
  is what the user wants in place of today's heuristics.

### 7.2 ZK-specific (do not carry over)

Gaussian transport and σ sizing; the `1536` weak-opening factor; pads, pad commitment, masked channels;
Aux group and its booleanity term; LHL hiding columns; one-shot fold targets; `H_z`/`β∞` formulas tied
to Gaussian tails; secret-pool execution and zeroization.

### 7.3 Relation to main's existing selective-L2 ("physical L2 proof")

Already on main (PR #369, `specs/selective-l2-fold-security-sizing.md`): an L2 candidate at fold level
≥ 3 (one claim, one chunk, response basis ≥ 8) that **keeps** the digit range proof and fuses an L2
claim into the last Stage-1 range leaf. Two shapes: Direct (`S = Σ z(x)²` in the field, no-wrap derived
from the public digit bounds) and LimbGram (limb-pair Gram subclaims with centered lift). Collision
`C_2² = 64·γ²·S_max`; cap `⌈M·q_c·1.03·40/39⌉`; `‖z‖²` sent in the clear. It explicitly "does not add
four-square slack, carry witnesses, or a field inequality proof" (`:167`, `:535`, `:1414-1418`).
Difference from the Whiteout pattern: there the range proof supplies the no-wrap guarantee; in Whiteout
the *projection* supplies it, which is what allows dropping the decomposition.

### 7.4 Gaps relative to the user's target design

1. **Vectors**: the user wants L2 for `z` (un-hatted), `t̂`, `ê`. Whiteout projects one flat i32 vector.
   Each additional vector needs its own plan (`nu`, `H`, cap) or a concatenated layout, and `t̂`/`ê`
   as committed digits need a decision on whether they stay decomposed.
2. **Two-stage sumcheck**: Whiteout has a single fused stage where the L2 check shares `Z̃` with the
   relation rows. The user's stage 1 (exact L2 of `z`, virtualized into next-layer `ẑ`) / stage 2
   (relations + `t̂`, `ê` L2) split is not present anywhere on this branch.
3. **Coordinate width**: forward pass and plan cap coordinates at `|z_a| ≤ 2^31` (i32 input) and
   `nu_z ≤ 26`. Un-decomposed first-fold `z` over a 128-bit field may exceed i32; that needs a wider
   forward kernel and a re-check of the i64 non-overflow certificate.
4. **`H_z` ceiling per field** (§2.5): ≈ q/6415 with 160 outputs; Q64 needs the wider fallbacks or
   work over ℤ with a different no-wrap argument. Only the two production primes are certified.
5. **Masked levels**: masked projection, hidden norm with four-square slack, one-shot ℓ2 cap, and
   replacing the admission rule are all unbuilt (§3).
6. **Planner**: `find_zk_schedule` pins masked levels to basis 8 / ℓ∞ (`schedule.rs:232-243`); the
   planner has no notion of "no decomposition at this level".

### 7.5 Branch differences

- `origin/whiteout/e2e-final` == `origin/whiteout/e2e-perf` == `a05c1b028` (2026-12-12): an **ancestor**
  of `whiteout/e2e` (0 ahead, 23 behind). The 23 later commits add the four-residue Gaussian transport
  and lift binding, Z19/Z20 and Q64 completion presets, run salt, residual rank certification, the perf
  commits listed in §6, and benchmark-only salt modes. The shortness pattern (projection + exact L2 +
  fused sumcheck) is the same in both.
- `whiteout/lazer-match` = e2e + 1 commit (a `lazer_prg` example for a matched LaZer comparison;
  methodology only, no numbers).
- `whiteout/completion-width` = 3 ahead / 26 behind e2e (measures box-selected completion widths, adds
  contract-checked fp128 Z presets).
- `whiteout/sigma-retune`, `w4-response-proof`, `w4-masked-prefix`, `w4-one-shot-folds`: older November
  lineages carrying the prose `specs/whiteout-akita.md` and the digit-based response proof.

---

## 8. Not verified / left open

- `completion/matrix_scan.rs`, `adjoint.rs`, and pad-commit internals were not read in detail.
- I did not find where the September "two-stage L2" branch the user remembers lives; nothing on the
  whiteout branches matches it.
- The meaning of the second lift condition `2^{nu_z}·Q_z < (q − Q_z)²` is not explained in the repo;
  the Lean "Projection Certificates" development is the reference.
- Whether the verifier relies on any ℓ∞ bound for `z` beyond `‖z‖² ≤ H_z` (I believe not; inferred).
- No timings were measured; all performance figures are quoted from commit messages or the old spec.
