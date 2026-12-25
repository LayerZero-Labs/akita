# Handoff: projected L2 norm check for Akita

Written 2026-12-25 by the outgoing lead session for whoever continues it (same session after a
model switch, or a new session). This directory lives only on branch
`quang/serene-planck-fyxx8a`. It is working notes: never include it in a pull request.

`handoff/research/`, `handoff/pr/`, `handoff/reviews/` and `handoff/plan.md` are copies of the
session scratchpad (`/tmp/claude-0/s/069108245065/scratchpad/`). If the scratchpad still exists,
it is the live copy: agents still running write there, not here.


## 0. Status update (Opus 5.5 lead, after the model switch)

- #536 and #537 merged. Seam PRs are open as drafts with `run-full-tests` (CI's large runner runs the
  heavy tests and `golden_proof_digests`, because those test binaries need 9–11 GB to compile here):
  **#539** S1 geometry seams (`quang/pl2-seams`), **#540** S2 honest magnitudes (`quang/pl2-witness-cells-seam`;
  no shipped schedule overflows the `i32` fold accumulator: worst 2,080,374,784), **#541** S5 price map
  (`quang/pl2-euclidean-outer-keys`; L2 arms left out of the seam). Opus 5.5 xhigh reviews run on each;
  reports go to the scratchpad `reviews/<pr>-round<n>.md`.
- Running: S6 split into `quang/pl2-operator-norm-seam` + `quang/pl2-operator-norm-certs`; study v2 full
  runs and report `research/19-study-v2.md`; spec rewrite on `quang/pl2-spec`; S3 `FoldProofShape` on
  `quang/pl2-fold-proof-shape` (based on #539's branch).
- **Owner decision (completeness target):** at most 2^-128 honest-prover failure per proof in total
  (the owner first said 2^-136, then corrected it to 2^-128). 4096 nonces per level, union-bounded over
  all capped levels and the terminal. Each attempt then needs success p >= 0.02189 (L = 7), against
  Markov's 1/40. That leaves about 2^-8.3 per attempt for the coefficient-tail and projection-abort events.
  Since review round 1, the spec makes an image abort a per-attempt event, so the prover moves to the next nonce.
- **Owner decision (seams):** seams stay on `dev`. No `main` PRs for now; #538 records this.
- **Owner authorization (standing):** keep opening PRs, and squash-merge each one into `dev` once CI is green and the
  latest independent review reports no blocker or major. Syncs from `main` still use a merge commit. #539 was merged
  under this rule (`cb3c7787f`). For stacked PRs, after the base merges: merge `dev` into the stacked branch (no
  force-push), keeping the branch's tree, then retarget the PR to `dev`.
- **Merged into `dev` (squash):** #539, #545, #543, #540, #541, #546, #544, #548, #549 (`dev` at `35640f2dd`).
  The last four landed through merge train #550 (closed): one integration branch with all queued PRs, full CI
  once, then update-branch + the two required Socket checks + squash-merge per PR, then `dev`'s tree compared
  with the train's (identical). Use this for every multi-PR queue; it caught two silent semantic conflicts.
  Open: #551 (fold-accumulator fallback, storage width; review running), ring-32 B/D agent (owner request),
  #547 on `main` (ai-approved; needs a human approval from the Research Internal team, then main's merge queue).
- **Owner decisions since:** filtered packing draws (#548; spec amendment queued in scratchpad `plan.md`);
  storage width decoupled from completeness (agent on `quang/pl2-storage-width-fallback`); report artifact
  with old vs new schedules (study agent writes `study-out/*.json`, artifact agent writes `artifact/index.html`;
  publish with `publish_files`).
- Fable agents' handoff notes: scratchpad `handoff-agents/`.
- Machine rules for every agent: scratchpad `agent-rules.md`. All cargo goes through
  `/home/user/targets/bin/acargo` (two light builds at once, heavy builds alone, private target dirs).
- Early study figure (to be reconfirmed): 128-bit dense 2^26 at today's widths, provable caps with the
  scalar shift 69,862 B, typical caps 63,979 B, catalog 77,707 B.

## 1. What the owner wants

The owner is the author of Akita (GitHub `quangvdao`). Their requests, in order of arrival:

1. Replace the per-fold L∞ digit-range proof with a structured random projection plus exact L2
   norm checks, for the 64-bit and 128-bit fields. Norms must be bounded for `t̂`, `ê` and the
   un-hatted response `z`. Goals: less decomposition, a notion of "log basis" that no longer
   rules everything, provable completeness without heuristics, faster prover, balanced verifier,
   smaller proofs ("every kB wins").
2. "Don't be lazy. Work out the strongest proof possible, then size things based on that." The
   first parameter study was wrong and over-confident; redo it properly, calibrated, with the
   terminal geometry searched properly.
3. Implement, fanning out as far as the machine allows. Open pull requests into `dev`. Every
   pull request is reviewed independently and iterated until no blocker or major remains.
4. Open up what is hard-coded; make it flexible but with no performance regression on existing
   configurations; design for a clean, robust, maintainable end state.
5. Names must be immediately familiar to a cryptographic engineering audience. The mode is
   called **projected L2 norm check**. Adopted names are in the table at the top of
   `research/21-architecture.md`.
6. Soft caps and a cheap dither: done, see §4.

Standing rules from the owner and the session:

- Models: the owner's Fable usage is nearly exhausted, hence this handoff. Earlier rule: agents
  on Fable 5.2 or Opus 5.5, never Opus 5.6. The Agent tool's `opus` selector produced a
  reviewer whose system prompt said Opus 5.6 (a hook message said 5.5). The owner has not yet
  said which to use for further reviews: ask once, or follow what they said when switching.
- Papers: use opencryptology.org, not eprint.iacr.org. Post nothing there.
- Never put the owner's email or name into requests to outside services.
- No model identifiers in commits, PR text or code. Commit trailers and the PR footer are given
  in the session's system reminders.
- Pull requests only where the owner asked (they asked for PRs into `dev` for this work).
  Comment on GitHub only when asked. Reviews run in preview mode: findings come back to the
  lead, nothing is posted.
- `a16z/aerie`, `a16z/dovetail`, `a16z/pretzel`, `lazer-crypto/lazer`, `quangvdao/*` are
  read-only clones under `/home/user/a16z`, `/home/user/ext`, `/home/user/quangvdao`.
- Repository process: `AGENTS.md`, `CONTRIBUTING.md`, `docs/branches.md` in `akita`. Extension
  contract: with nothing selected `dev` equals `main` byte for byte; seams are
  behaviour-preserving, marked `Extension seam:`, belong on `main` and may be carried on `dev`;
  extension code goes in new modules behind an off-by-default Cargo feature (`projected-l2`)
  and is selected by the schedule, not by the feature. Do not gate the mode on `dev-protocol`
  (Dovetail builds `dev` with it). Syncs from `main` merge with a merge commit; everything else
  into `dev` is squash-merged.

## 2. GitHub state

| Item | State |
|---|---|
| #536 sync `main` → `dev` | **Merged** as a merge commit (`49d368525`), at the owner's request, after two clean review rounds. |
| #537 carry #503's projection evaluators on `dev` | **Squash-merged** into `dev` as `3779680b0` with the owner's go-ahead, after two clean review rounds and green CI. New branches start from `origin/dev`. |
| #538 tracking issue | Open. Lists the carried seam, the seams and the extension PRs. Every seam's `Extension seam:` comment should name it. |
| #503 (owner's draft, into `main`) | Unchanged at `de7609f47`. Four minor findings from the #537 review apply to its code (I1–I4 in `reviews/537-round1.md`); worth raising with the owner, not posted. |
| a16z/jolt#2658 (owner's, open) | The fix `dev` lacks. See the AVX-512 item below. |

**AVX-512 miscompile on `dev` (important).** `dev`'s Jolt pin lacks a16z/jolt#2658. With LLVM 23
and AVX-512 code generation (`-C target-cpu=native` on an AVX-512 host, or `x86-64-v4`), the
`Fp64` quadratic-extension reduction is miscompiled; wrong values enter through
`akita_algebra::EqPolynomial::evals`. This is independent of #537. This container HAS AVX-512.
Default flags and `x86-64-v3` are fine; the base 64-bit prime and the 128-bit prime are fine.
Round 2 of the #537 review showed the same miscompile on `main` (its pin has the same code), and
that the binary 64-bit path uses this field in production code (`akita-types/src/binary/prime.rs`,
`wide_mass.rs`), so a prover or verifier built with AVX-512 target features is exposed. It was
inferred from the shared primitives, not shown on a full proof. The repository is public and no
standalone issue has been opened: that is the owner's call. #537 retargets its native x86 CI
step to `x86-64-v3` and documents the limitation in the PR and in #538. The real fix is merging jolt#2658 and moving `dev`'s pin (all three workspaces), then
restoring `native` and adding an `x86-64-v4` run to the emulated job. The owner was told and has
not yet said whether to hold #537 for that.

## 3. Branches and worktrees

Pushed:

- `quang/serene-planck-fyxx8a` (`/home/user/akita`): the working branch. On top of the old `dev`:
  the sync merge, the projection port, the FIRST study tool
  (`crates/akita-sis-estimator/examples/projected_l2_study.rs`, known wrong: see §4), the spec
  `specs/projected-l2-norm-check.md` (needs revision: see §6), and this directory.
- `sync/main-2026-12-25` (merged), `quang/projection-evaluators-dev` (#537; worktree
  `/home/user/wt/port`).

Local only (not pushed; agents may still be committing):

| Branch | Worktree | Content | Status when this was written |
|---|---|---|---|
| `quang/pl2-seams` | `/home/user/wt/pl2-seams` | Seam S1: relation geometry without a digit-range plan; relation plan before ring-switch challenges | two commits; agent rerunning checks |
| `quang/pl2-witness-cells-seam` | `/home/user/wt/pl2-cells` | Seam S2: `HonestMagnitudes` validated at schedule time; one owner of the storage-width decision | in progress, re-scoped |
| `quang/pl2-euclidean-outer-keys` | `/home/user/wt/pl2-keys` | Seam S5: `SisKey`, `CommitMatrix<R>`, `collision_bound`, `SegmentBound` | in progress, re-scoped |
| `quang/pl2-operator-norm-certs` | `/home/user/wt/pl2-opnorm` | Seam S6 + certified filters for ring dimensions 256 and 512 | in progress |
| `quang/projected-l2-study-v2` | `/home/user/wt/study-v2` | Rebuilt, calibrated parameter study | in progress |

Each base is `origin/quang/projection-evaluators-dev` at the time it was cut. #536 has since
merged, so new PR branches should be cut from `origin/dev` plus the #537 branch (or from `dev`
alone once #537 merges), and the local branches rebased or merged forward before they become
PRs.

Other worktrees under `/home/user/wt/` are read-only reference checkouts
(`dev`, `whiteout-e2e`, `quang-akita-projection`, `codex-iterated-jl-foundation`) or finished
review worktrees that can be removed.

## 4. What has been established (read the reports before changing the design)

Design notes, the single most important file: `research/16-design-corrections.md`.

- **Protocol.** One projection per fold level over `[ẑ | ê | t̂]` only. It provides the integer
  lift; collision norms use the exact proved sums. Quotient digits need no bound; compression
  digits need only `w(w+1) = 0`. The lift budget is on the digit norm, so the 64-bit field
  works by splitting digits or projecting segments separately. Three sound routes for the
  un-hatted `‖z‖`: whole `z` (direct); split `z` with a triangle bound from exact digit-plane
  norms (no extra sumcheck); split `z` exactly through a response-norm sumcheck (limb-Gram, the
  two-stage form; this is the route that lets `‖z‖²` exceed `q`).
- **Bounds.** A: `64·Γ²·Z₂²` with the enforced cap. B, D: `4·C`. Euclidean B/D never lowers a
  rank by itself; it frees the base from the range proof.
- **Completeness** (`research/17-completeness.md`, `22-soft-caps-and-dither.md`): proved
  `E‖Σ c_b s_b‖² = κ₂²‖s‖²` with no `1/α` (needs the fixed-point filter tables symmetrised);
  fold nonces already cost zero soundness bits (Markov at 40/39 with 4096 nonces); a
  prover-chosen public scalar shift gives uniform-digit envelopes for every witness at 2–20
  bytes per level (needs the linear sums `⟨ẑ_k,1⟩`; field segments shift fixed integer lifts;
  the root's `t̂` shift must be in the commitment). One random event per attempt; keep
  per-segment caps.
- **Operator norm** (`research/18-operator-norm-large-rings.md`): ring dimension 256 certified
  at Γ = 11 with the shipped weight 23 (accepted set ≥ 2^128.77); 512 at Γ = 11. Certified by an
  exact-rational dual at degree 60–100 with a generalised checker that nobody else has reviewed.
- **Wide storage** (`research/20-wide-digits.md`): the `i8` wall is four places in the CPU
  backend; coefficients up to 2^15 on the 128-bit field need no new SIMD or CRT work; the
  verifier's terminal response is `i16`; the 64-bit base CRT profile cannot carry a product
  term above 2^18.
- **Possible bug in shipped code, unconfirmed**: worst-case fold response at the `fp128_dense`
  root is about 2^30.95 against `i32::MAX`, with no release overflow check, under an inferred
  bound model. Seam S2 is making the model exact. If a shipped schedule can really overflow,
  tell the owner at once.
- **Architecture** (`research/21-architecture.md`; use the naming table at its top): one
  `FoldProofShape` per level holding `NormCheck::{DigitRange, ProjectedL2}`; `SegmentBound` per
  segment; one `collision_bound(role, bound, family)`; `WitnessCoeffs` storage enum with
  monomorphised kernels; `RelationSumcheckTerms`; power-of-two radices only; existing stored
  bytes unchanged. Path: seams S1–S6, then extension PRs E1–E6 (tables in §C of that file).
  Guardrails per PR: golden digests and artifact drift for bytes; ±2% on named criterion
  benches; ±3% per phase on the profile run.
- **Implementation map** (`research/15-impl-map.md`): where everything lives, with hazards.
- **Other repos**: Aerie and Dovetail (`research/12`, `14`), projection certificates
  (`research/13`: the five 64-bit fallback shapes miss 2^-136 under the published bound; the
  128-bit field uses only the two good shapes), papers (`research/07`–`11`).
- **First study numbers are not to be quoted.** Its "no schedule for the 64-bit field" and
  "7–11 projections" were modelling errors. Measured projection costs on this machine are real
  (plan.md §0a): verifier point evaluation 0.26–0.87 ms per projection.

## 5. Agents still running when this was written

They report to the lead session when they finish. If this is a new session, their reports are
lost; read their output files and branches instead.

| Task | Deliverable | On return |
|---|---|---|
| Study rebuild | `research/19-study-v2.md` (scratchpad), tool on `quang/projected-l2-study-v2`, outputs in scratchpad `study-v2/` | Check calibration residuals against the catalog before quoting anything. Update the spec and plan. This decides: which `z` route the first slice uses, whether coefficients near 2^24 are needed (a third storage width), what the 64-bit root needs. |
| Seam S1 | commits on `quang/pl2-seams`, PR draft in scratchpad `pr/pl2-seams.md` | Push the branch, open a PR into `dev` naming #538, launch an independent review, iterate. |
| Seam S2 | commits on `quang/pl2-witness-cells-seam`, `pr/pl2-cells.md` | Same. Read its finding on the `i32` accumulator first. |
| Seam S5 | commits on `quang/pl2-euclidean-outer-keys`, `pr/pl2-keys.md` | Same. |
| Seam S6 + filters | commits on `quang/pl2-operator-norm-certs`, `pr/pl2-opnorm.md` | Same; the certificate checker needs the hardest review. S5 should call S6's operator-bound function once both exist. |

## 6. Next steps, in order

1. Handle each agent return as in §5.
2. Revise `specs/projected-l2-norm-check.md` to the corrected design (§4) and the study-v2
   numbers; put the rebuilt study tool beside it; open the spec PR into `dev`.
3. After S1: seam S3 (`FoldProofShape`), then S4 (`RelationSumcheckTerms`).
4. Extension PRs E1–E4 for the first slice (clear, 128-bit, one recursive level, one group, one
   chunk; target level and test templates are in `research/15-impl-map.md` §0 and §8). The
   triangle route needs no response-norm sumcheck, which makes the first slice small. E5 (wide
   storage) proceeds beside them. E6: planner search and the certified filters.
5. Later: symmetrised filter tables; the scalar shift; the 64-bit field; masked folds (separate
   spec); jolt integration.

Open questions for the owner: which model reviews further PRs (the second `opus` reviewer
reported Opus 5.5 from a later system message and 5.6 from its first: the selector is
ambiguous); merge #537 now or hold it for jolt#2658; whether to open a standalone issue for
the AVX-512 miscompile on `main` and `dev`; projection certificates for the five 64-bit fallback
shapes (re-pin under the published bound, or write up the clipped-energy proof).

## 7. Operating notes that cost time to learn

- **One cargo target directory per worktree.** Cargo fingerprints workspace crates by
  workspace-relative path, so worktrees sharing a target directory reuse each other's builds
  (false passes and false failures were seen). Use `/home/user/targets/<name>` and `-j 2`.
- **Memory is the limit, not cores.** 15 GB RAM. The `akita-pcs` integration test binary needs
  several GB to compile; two at once get killed. Stagger them.
- `cargo nextest` is not installed. Golden digests:
  `cargo test --release -p akita-pcs --test integration golden_proof_digests`.
- GitHub: only `gh api` REST works. Pushes to branches other than the working branch went
  through; a push of the working branch was once blocked by the permission classifier and then
  allowed by the owner for the exact command
  `cd /home/user/akita && git push -u origin quang/serene-planck-fyxx8a 2>&1 | tail -6`.
- PR CI skips the full test jobs without the `run-full-tests` label, so golden digests in CI's
  own profile run only in the nightly.
- Papers are under the scratchpad `papers/oc/` (not copied here; re-fetch from
  opencryptology.org if the scratchpad is gone). The Akita paper is 2026/1983, Whiteout
  2026/3534.
