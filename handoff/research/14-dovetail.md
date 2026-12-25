# 14 — Dovetail (a16z/dovetail @ fe0def4) as a consumer of Akita `dev` @ e70338cd

Read-only research. No cargo, no builds. `D:` = `/home/user/a16z/dovetail`, `A:` = `/home/user/wt/dev`.
Paper = `D:dovetail.pdf`, extracted to `/tmp/claude-0/s/069108245065/scratchpad/work14/pdf/dovetail.txt`.
**(read)** = stated in a file; **(inferred)** = my reading/arithmetic. Schedule tables below come from parsing
the 27 installed `.aks` files (JSON) with `/tmp/claude-0/s/069108245065/scratchpad/work14/scripts/sched{,2}.py`.

## 0. Verdicts

1. Dovetail's root is an **ordinary** Akita root, not the dev binary (LaBinius) root. Both groups are checked
   `CommittedGroupKind::Ordinary` / `GroupClaimKind::Ordinary` (`D:crates/dovetail-proof/src/opening.rs:126,279-280,447-448`).
   The `binary` feature is on only for ring-dimension constants and the `FoldChallengeDistribution` type.
   So the root digit-range proof is **not** removed for Dovetail; it runs over the largest table in the proof.
2. Every installed schedule is L∞ at the root and at folds 1–2 (bases 2^3–2^4), and already uses the existing
   selective-L2 route (`Direct`) at later folds and the terminal. Projected L2 would matter most at the **root**
   (4.8M–65.7M base-8 digit cells), then folds 1–2. "Later folds only" is the wrong framing here.
3. Dovetail turns on `akita-config/dev-protocol` (`D:Cargo.toml:92-94`). At e70338cd that feature changes no
   proof grammar (`A:docs/branches.md:161-163`). If projected L2 ships behind `dev-protocol`, Dovetail is switched
   wholesale at its next pin bump. If it ships schedule/config-selected, Dovetail is untouched until it opts in.
4. Dovetail's own admission code would **reject** a projected-L2 level as written (three independent checks, §3).
5. Dovetail already runs the same pattern at application level: a clear structured ternary projection that gives
   an integer no-wrap lift, fused with a quadratic sum and linear claims in one degree-2 sumcheck (FastBool bit
   test). It has no exact nonzero L2 sum and no four-square slack.

## 1. How Dovetail consumes Akita dev

**Pin.** All 16 Akita crates at one rev `e70338cd…` (`D:Cargo.toml:88-115`); jolt-field/transcript/poly at
`0029819d…` (`D:Cargo.toml:97-105`). "Advance them deliberately. A commit that moves the Akita revision moves,
with it, Cargo.lock and `LINKED_BACKEND_REVISION`" (`D:Cargo.toml:82-87`). "Keep the dev policy; v8 always
recomputes the last live terminal blocks. Catalogs must be regenerated with this exact policy and SIS tables"
(`D:Cargo.toml:90-91`).

**Features enabled** (read from the crate manifests): `akita-config`: `dev-protocol`, `root-row-powers`, `binary`;
`akita-types`: `binary`, `transcript-keccak`; `akita-schedules`: `binary`; `akita-planner`: `catalog-gen`,
`binary`; `akita-pcs`: `transcript-keccak`, `parallel`, `false-claim-test-seam` (tests); `akita-transcript`:
`prover`, `logging-transcript` (tests).

**`dev-protocol` is grammar-neutral at this pin.** `A:crates/akita-params/src/layout/tail_segments.rs:33-49`: the
feature only sets `DEV_PROTOCOL`, `SCHEDULE_ARTIFACT_SET = "schedules-dev"` and the catalog snapshot name; the
change table is "*(none)* … the dev protocol currently equals the current protocol" (`A:docs/branches.md:161-163`).
Dovetail's README line "enabling `dev-protocol` for terminal-block recomputation" (`D:README.md:54-57`) is stale
relative to that table **(inferred)**. Dovetail ships its own catalogs, so the artifact-set constant does not
reach it **(inferred)**.

**Selection is by `CommitmentConfig`, not by feature.** Two local configs
(`D:crates/dovetail-commitment/src/mldsa/protocol.rs`):
- `NegatedBitProducerCfg` (`:236-286`): field `Prime64Offset59`, ext `Ext2`; `log_basis 3`,
  `log_commit_bound 1`, `log_open_bound 64`; `inner_basis_range (3,3)`; `CommittedSourceClass::BalancedSignedDigit`;
  `recursive_setup_planning false`; `SelectiveL2ResponseModelId::TypedProtocolMomentsV1`.
- `OpeningCfg<const DEGREE_1024: bool>` (`:295-350`): `ROOT_ROW_BATCHING = TwoSingletonPowers` (`:299-300`);
  ring schedule `BINARY_MIXED_ROOT_…` or `SMALL_MODULUS_ROOT_RING_DIMENSION_SCHEDULE` (`:301-305`);
  `SisModulusProfileId::Q64Offset59`; **`selective_l2_response_model() =
  TypedProtocolMomentsUniversalLinfFoldDigitsV1`** (`:339-341`); family name `mldsa{44,65,87}_opening_negbit_v1`.
  So Dovetail is a production consumer of the #512 response model (report 06 §3.6 says no production config
  selects it; that is true inside Akita only).

**dev-only extensions it relies on** (present on `origin/dev`, absent on `origin/main`, checked with `git grep`):
- small-modulus inner matrix at the root: `InnerCommitMatrixParams::try_new_small_modulus`,
  `small_modulus_min_rank`, `small_modulus_outer_depth`, route `LinfSmallModulus`, integer-quotient digit rows,
  `AkitaVerifierSetup::with_{centered,streaming}_small_modulus_matrices`
  (`D:…/protocol.rs:449-454,757-758`, `D:crates/dovetail-catalog/src/planning.rs:183-203`);
- `RootRowBatching::TwoSingletonPowers` (feature `root-row-powers`);
- packed negated-bit source seams `SignedBlockDecoder::{decode_negated_binary_01_i8, exact_extrema_i8,
  borrowed_negated_binary_u64}` and `SignedBlockPoly::decoded_i8_live_prefix`
  (`D:crates/dovetail-proof-prover/src/opening.rs:10,118-187,227-228`);
- paged setup seed `AkitaSetupSeed::shake128_paged_v1` and streaming prefix setup
  (`D:…/protocol.rs:409-424,462-464,730-759`);
- `SubringCoefficientPacking` with challenge subring 128 and a separate D ring (on main too);
- `batched_{prove,verify}_embedded` on Dovetail's own Keccak channel
  (`D:crates/dovetail-proof-prover/src/opening.rs:339-349`, `D:crates/dovetail-proof/src/opening.rs:460-465`).
- Not used: the binary root. `aggregate/digits.rs:6-10` keeps constants from "dev 174d2011"
  `BinaryRootGroupTotals`, and `admission.rs:78-82` says the tail work bound "is the one these folds had as the
  tail that a binary root shared with this opening" — the binary root is history here **(inferred)**.

**Field and rings.** Commit over `p = 2^64 − 59`, open over `F_p²`; G's inner matrix modulo `q' = 8,404,993`
at the sizes of `degree_1024_g` plus 4,096 (`D:…/protocol.rs:68-91`, `profile.rs:70-117`). A ring 512 or 1,024 at
the root; B ring 64; D ring 256 at large sizes; suffix A rings 256/64 (from the `.aks`).

**Own catalog.** `dovetail-catalog` (`generate_catalog SET RECORDS`) plans G and V seeds with
`akita_planner::find_schedule`, then **hand-forces** the root with `reblock`
(`D:crates/dovetail-catalog/src/planning.rs:68-244`): block geometry, `num_digits_fold` via
`honest_fold_policy(..).num_digits_fold(HonestFoldSizingQuery{..})` (`:136-161`), A bound via
`rounded_up_role_a_inf_norm` + `sis_table_key_for_linf_bound` (`:162-182`), D via
`planner_support::projected_collision_role_price` (`:232-241`), then
`find_schedule_with_root_setup_mode(.., Direct, Some(&forced))` (`:338-368`) and
`ValidatedScheduleCatalog::try_new(..).to_artifact_bytes()` (`:369-375`). It never writes; it compares with the
installed bytes (`:247-264`, `catalog.rs:29-39`).
**Pinning:** 27 `.aks` + `.pfx` pairs under `crates/dovetail-commitment/src/mldsa/catalogs/<set>/<N>/`, each with
a SHA-256 in `pins.rs`, checked at load (`profile.rs:164-183`); one row per catalog (`profile.rs:142-160`); the
`.pfx` header embeds the approved and linked Akita revisions (`protocol.rs:16-29`); manifest digest =
SHA-256(domain ‖ count ‖ `.aks` ‖ `.pfx`) (`profile.rs:306-313`), bound into the session statement and the
opening (`D:crates/dovetail-proof/src/opening.rs:457`). CI `catalog-drift.yml` replans every size when
`Cargo.toml`/`Cargo.lock` change.

**What an opt-in extension must look like to be consumable** **(inferred)**: a `CommitmentConfig` item with a
default equal to today, entering the planner-policy digest; a per-level schedule field whose absence serializes
exactly as today (the `.aks` is JSON with `protocol_epoch: 6`, `policy_digest`, per-key `table_digest`); and
public constructors/sizers for a hand-built level, since Dovetail does not take the planner's root as is.

## 2. Dovetail's own range / norm machinery

- **Everything committed is a bit.** Cells in `{-1,0}`; ranges are bit decompositions with a *shortened top
  weight* `T = B+1−2^{d−1}` so `d` bits cover exactly `[0,B]` (`D:specs/mldsa-digit-range.md:10-16`,
  `D:crates/dovetail-commitment/src/mldsa/aggregate/range_bits.rs:1-23`). Response `z`: L∞ per coefficient,
  `z+R_z` in 18 bits (44) or 20 bits (65/87) (`mldsa-digit-range.md:18-26`). Quotients: 12 balanced base-8 digits
  written as 3 bits each (`range_bits.rs:482-523`).
- **Slack witness, linear not quadratic.** Hint weight: `Σ δ² + slack = ω` over the integers because the sum is
  below `p` (`mldsa-digit-range.md:83-91`); `δ² ∈ {0,1}` is a committed bit, so this is linear claim F6 with
  target `ω` (`D:crates/dovetail-protocol/src/bit_test.rs:146`); slack is 6–7 bits with a top weight.
- **Bit test = FastBool** (`D:crates/dovetail-bit-test`, paper §3.7, Lemmas 3.5, D.12, D.13):
  - Integer defect `D = Σ_{x∉F} u(u+1) + Σ_{x∈F} u²`, `0 ≤ D ≤ 2Σu²`; proved `≡ 0 mod p` by sumcheck.
  - No-wrap by a clear projection `y = ΠU`: 4 chains × 40 outputs = 160; five ternary cores of widths
    (43,43,43,43,40); expanded from a 32-byte seed with SHAKE256 + AES-128-CTR
    (`D:crates/dovetail-bit-test/src/projection.rs:121-133`, `engine.rs:56-95`). Outputs sent in clear (640 B),
    verifier checks a per-word cap and a per-chain exact squared-norm cap before drawing weights
    (`D:crates/dovetail-verifier/src/bit_test/replay.rs:70-84`, `fused.rs:197-219`, `bit_test.rs:123-127`).
  - Caps from an order-20 moment bound; `ε_proj ≤ 2^-136`, honest failure `≤ 2^-40`; threshold
    `Q_0 = ⌈(cap+1)/ϑ⌉ < 2^48`, `2Q_0 < p` (paper Lemma D.12; `D:specs/linear-weights.md:690-703`).
  - Honest cap failure is absorbed by **seed retry inside the grinding nonce**: up to 256 nonces on the same
    pre-work state, 1 work bit (`D:specs/linear-weights.md:263-272`,
    `D:crates/dovetail-prover/src/bit_test/prover.rs:96-109`).
  - One fused degree-2 sumcheck over `b+17` variables:
    `Σ_x U(x)[U(x) − 1 + f(x) + (Πᵗλ)(x) + Σ_k α_k W_k(x)] = ⟨λ,y⟩ + Σ_k α_k θ_k` (paper §1.2, eq. 37). Two
    separate draws (α then λ), each one work bit; loss `1/|E|` per draw by an affine argument (Lemma D.13).
  - The verifier evaluates the MLE of `Πᵗλ` through the structured cores (`verifier_lookup.rs`,
    `Config::verifier160`, `projection.rs:134-144`).
- **Not present:** an exact claimed L2 value, four-square slack, or any projection of non-bit data. The forward
  kernels are popcount kernels over packed bits, so code reuse for integer tables is nil; the theory, parameter
  table (`engine.rs:70-95`, `log_n` 20–33) and transcript shape are the reusable parts **(inferred)**.

## 3. Where a projected-L2 fold would touch Dovetail

Blocking admission checks (a schedule selecting the mode is refused until these are rewritten):

| # | Location | Dependency | Effect |
|---|---|---|---|
| 1 | `D:crates/dovetail-commitment/src/mldsa/admission/canonical.rs:37-95` | "canonical A" slack `η_A − (2^{b·δ}−1)·chunks − κ·b₀ ≥ 0` from `log_basis_open`, `num_digits_fold`, `coeff_linf_bound()`; exhaustive `match` on `FoldChallengeDistribution` (`:42-48`) | A Euclidean-priced A has no `coeff_linf_bound` → refused; undecomposed z makes the diameter term meaningless; a new challenge variant is a compile error |
| 2 | `…/admission.rs:83-131` | Tail work steps from `derive_transcript_grinding_plan_from_public_shape`: ≤ 8 bits below the root except `RingSwitchAlpha{level:1}` | A projection-seed or L2-batch grinding site above 8 bits at level ≥ 1 is refused |
| 3 | `…/protocol/profile.rs:70-140`, `…/aggregate/config.rs:25-76` | Root policy: `coeff_linf_bound == 507_780`, G `num_digits_fold == 4`, inner digits `(3,1)`, outer digits `(3,22)` or `small_modulus_outer_depth`, outer ring 64 | A root in the new mode (wide t̂/ê bases, undecomposed z) is refused |

Mirrors, pins and tests that need regeneration or edits:

| # | Location | What |
|---|---|---|
| 4 | `D:crates/dovetail-proof/src/opening.rs:21-25,87-113` | Hard-coded commitment length `215 + COMPRESSION_TARGET_BYTES` (+4 for a small prime): breaks if `GroupCommitPhaseParams` (v4) gains a field |
| 5 | `…/catalogs/*/pins.rs`, 27 `.aks`/`.pfx` | Any pin bump changes every `.pfx` (revision in header) and so every manifest digest; a changed SIS table digest or policy digest also changes every `.aks` |
| 6 | `D:crates/dovetail-cli/src/prove.rs:282-466` | 27 proof-length + SHA-256 pins; README/paper tables repeat the lengths |
| 7 | `…/protocol/root_bounds.rs:57-84` | Asserts quotient depth 11, `admitted_abs`, outer digits `(3,8)`, `log_basis_open 3`, fold digits 4, challenge `(31,0)`, and a no-wrap bound `< 2^56` built from L∞ digit ranges |
| 8 | `…/protocol/tests.rs:395-453` | String edits on the `.aks` JSON (`"coeff_linf_bound":507780`, `"inner":{"digits":{…}}`, `"setup_natural_len"`) |
| 9 | `…/protocol/tests.rs:102-104` | `expanded_schedule_proof_estimate_bytes` / `_bound` (proof-size model, printed) |
| 10 | `D:crates/dovetail-catalog/src/planning.rs:136-241` | L∞ sizing API calls listed in §1; a new mode needs Euclidean equivalents or these signatures change |
| 11 | `D:crates/dovetail-proof/src/transcript/owned.rs:116-147,379-399` | Uses Akita's nonce primitives (`send_nonce`, `NonceAtom`, `GRINDING_NONCE_SLACK_BITS`, `GRINDING_CHECK_BYTES`) for its own work steps; app site family `0x43464E4C` (`D:crates/dovetail-protocol/src/bit_test.rs:27-34`) |
| 12 | `D:specs/linear-weights.md:599,641`, paper Lemmas D.16/D.17, §4.6 | Security text depends on digit depths 8/4/11 and Module-SIS **in the infinity norm over `R_{q'}`** with bound `2·62·4095` |

Not affected: the application stages 1–7, the source decoder seam, and `bench/mldsa_chrome_spans.py:43` (only
Dovetail's own `dovetail.stage8_opening` span).

Design point for the plan **(inferred)**: the small-modulus root lifts
`Σ c·t − A'z − q'k = (X^d+1)r` to Z using L∞ digit ranges on images, responses and quotient
(`root_bounds.rs:81-84`, paper eq. 36). With only L2 bounds on z and t̂ that lift must be re-derived (Cauchy–Schwarz
L1 bound), and the q24 small-modulus SIS table is L∞-priced.

## 4. What Dovetail would gain

**Paper numbers** (Table 8, N = 32,768 ML-DSA-44, M5 Max, 18 prover threads / 1 verifier thread):

| Stage | Prove (s) | Proof (B) | Verify (s) |
|---|---|---|---|
| Witness + commit G | 0.3296 | 591 | <0.0001 |
| Keccak GKR + lift | 0.3051 | 28,119 | 0.0029 |
| E_q sumcheck + commit V | 0.0699 | 1,483 | 0.1921 |
| Arithmetic | 0.0608 | 1,881 | 0.0001 |
| Sampling | 0.0762 | 4,591 | 0.0001 |
| Bit test | 0.1868 | 1,731 | 0.0036 |
| **Akita opening** | **0.2981** | **75,170** | **0.0418** |
| Total | 1.3301 | 113,566 | 0.2856 |

Opening = 66% of bytes, 22% of prover time, 15% of verifier time. Proofs are 106–117 KB over all 27
configurations (`D:README.md:158-162`).

**Witness shape.** All cells `{-1,0}`; G has `2^{17+log N}` cells (282/382/498 live slices of 512), V
`2^{9+log N}` (`D:…/protocol.rs:1-9`). One inner digit at base 8.

**Installed schedules** (parsed; `route/open-base×digits/fold-digits`; arrows give next-witness length):

- mldsa44 N=256: root `Linf/3×22/f4 + Linf/3×22/f3 → 4.77M` | `Linf 3×22 → 1.34M` | `Linf 4×16 → 458K` |
  `L2 5×13 → 228K` | `L2 6×11 → 110K` | terminal L2.
- mldsa44 N=32,768: root `LinfSmallModulus/3×22/f4 (outer 3×8) + Linf/3×22/f3 → 35.95M` | `Linf 3×22 → 3.52M` |
  `Linf 3×22 → 1.01M` | `L2 5×13 → 251K` | `L2 5×13 → 158K` | `L2 6×11 → 97K` | terminal L2
  (`z_coords 16384`, `z_payload_bytes 24576`, `e 320`, `t 2560` field elements).
- mldsa87 N=65,536: root `Linf + Linf → 65.7M` | three `Linf 3×22` folds (5.03M, 1.21M, 581K) | `L2 5×13` |
  `L2 6×11` | terminal L2.
- All 27: root is `Linf` or `LinfSmallModulus` at base 8 with 22 opening digits; folds 1–2 are `Linf`; `L2`
  starts at fold 3 (fold 4 or 5 in three 65,536 rows); terminal is always `L2`.

**Where the gain is** **(inferred from the schedule arithmetic, not measured)**:
- Root next-witness at N=32,768/44 ≈ t̂_G 18.5M + z_G 8.4M + ê 6.5M + z_V 1.6M + t̂_V 0.7M = 35.7M of 35.95M
  base-8 cells. With z undecomposed and ê/t̂ at base 2^16 that is ≈ 8.6M cells (about 4× fewer, but 16-bit
  wide), and the root's digit-range sumcheck over 36M cells disappears. This is prover time and memory in the
  0.30 s opening stage, and it shrinks what fold 1 commits.
- Proof bytes: the terminal is ≈ 24.6 KB (z) + 23.0 KB (e,t at 8 B) ≈ 47.6 KB of the 75.2 KB opening, and is
  already L2. The remaining ≈ 27 KB is spread over the root and five folds, so the byte saving from dropping
  range transcripts is bounded by a few KB per L∞ level, less the projection outputs added.
- Verifier: the opening is 15% of verification; the E_q key pass dominates (67%).

## 5. Process conventions an Akita-side change should respect

- One Akita rev for all crates; a pin bump moves `Cargo.lock`, `BACKEND_REVISION` and `LINKED_BACKEND_REVISION`
  (`D:Cargo.toml:82-87`, `D:…/admission.rs:16-24`), all 27 `.pfx`, hence all manifest digests and proof pins.
- "Never regenerate a pinned proof or fixture just to make a test pass" (`D:CONTRIBUTING.md:83-85`,
  `D:AGENTS.md:11`); "Preserve transcript and wire bytes in API-only refactors" (`D:AGENTS.md:12`).
- Protocol/transcript/serialization changes: describe design, invariants and validation before implementing
  (`D:CONTRIBUTING.md:3-6`); session-domain change procedure (`D:CONTRIBUTING.md:117-131`).
- PR title types include `schedules` and `deps` (`D:CONTRIBUTING.md:138-142`).
- Release tag `DOVETAIL-PROOF-V1`, "Proof interchange requires the same pinned revision and profile"
  (`D:README.md:17-18`); wire magics `DOVETAIL-PROOF\0\0` / `PROOF-V1` (`D:ARCHITECTURE.md:175`).
- Setup admission "cannot detect patched or vendored code that retains the pin" (`D:ARCHITECTURE.md:186-189`).
- The verifier must never panic on any input (`D:AGENTS.md:9`).

## 6. Recent history

Fetched to depth 60 (45 commits total). Initial release `2beef36` (2026-12-21) is the only commit touching
`Cargo.toml`, `dovetail-commitment`, `dovetail-catalog`, the opening adapters or the proof pins. PR #2
(`perf/arm-x86-hill-climb`, `fe0def4`) is 44 commits of Dovetail-side kernels: GKR GF(2^128) rows
(AVX-512/GFNI, PMULL), ML-DSA NTT (AVX-512/AVX2), Keccak dispatch, bit-test projection (SME2, AVX2), lift
counts. No Akita pin, catalog or proof-byte change.

## 7. Not done

No build or test run. The gain estimates are arithmetic on schedule fields. I did not trace Akita's root code to
confirm that an ordinary root with a `LinfSmallModulus` group runs the standard Stage 1 digit range; that rests on
report 06 §3.4 and the paper's "digit-range-checked integer quotient" (§3.8).
