# Handoff: offline parameter study for the projected L2 norm check (study v2)

Status at handoff: tool written, calibrated, clippy-clean, committed locally. **The full study run
has NOT completed**; only a few rows of one case exist. The report
`/tmp/claude-0/s/069108245065/scratchpad/research/19-study-v2.md` was **not started**.

## Where things are

- Worktree `/home/user/wt/study-v2`, branch `quang/projected-l2-study-v2`, local commit `7dfa08bfb`
  (`wip: calibrated offline study for the projected L2 norm check`). Not pushed, no PR (task rule).
- Tool: `/home/user/wt/study-v2/crates/akita-planner/examples/projected_l2_study/`
  (`main.rs baseline.rs calibrate.rs sis.rs proj.rs model.rs search.rs report.rs`, 3.7k lines,
  largest `model.rs` ≈ 1350 lines, under the 1500 cap).
- `crates/akita-planner/Cargo.toml`: dev-dependency `akita-projection`, `[[example]]` with
  `required-features = ["catalog-security"]`. Old example
  `crates/akita-sis-estimator/examples/projected_l2_study.rs` deleted.
- Spec `specs/projected-l2-shortness.md` in this worktree (renamed
  `specs/projected-l2-norm-check.md` on `quang/serene-planck-fyxx8a`; I did not rename it): the
  Performance section now cites the new command and marks its table stale. Replace the table once
  the study has run.
- Build and run (private target dir, 4 shared cores, load ≈ 10 from other agents):
  ```
  cd /home/user/wt/study-v2
  CARGO_TARGET_DIR=/home/user/targets/study-v2 cargo build -j 2 --release -p akita-planner \
      --features catalog-security --example projected_l2_study
  B=/home/user/targets/study-v2/release/examples/projected_l2_study
  $B baseline | tables | calibrate            # seconds
  $B probe <case> [cells/octave energy/octave slack]   # one reference run
  STUDY_THREADS=4 $B study <case>             # case in fp128-dense-26 fp128-onehot-30 fp64-dense-26
  ```
  `study` prints one line per finished run to stderr and the tables only when the whole case ends.
- Gates passed on the committed state: `cargo fmt --check -p akita-planner`; `cargo clippy -j 2
  --release -p akita-planner --features catalog-security --example projected_l2_study -- -D warnings`
  (passed before the last two small edits: grid default and bucket key; rerun it);
  `scripts/check-crate-deps.sh`; `scripts/check-rust-file-lines.sh`. Not run:
  `scripts/check-doc-guardrails.sh`, `scripts/check-spec-references.sh`, typos.
- Outputs: `/tmp/claude-0/s/069108245065/scratchpad/study-v2/` — `baseline.txt`, `tables.txt`,
  `calibration.txt` (all from the run-3 binary; these modes did not change afterwards),
  `probe-shift-16.txt`, `probe-shift-64.txt`, `study-fp128-dense-26.log` (one line). Stale, do not
  quote: `study-run1.txt`, `probe.txt`, `baseline-debug-fp128_dense.txt`, `study-bin-run1..4`.
  `study-bin-run5` is the binary of commit `7dfa08bfb`.

## What the tool does

1. `baseline`: exact baseline from the real code (`nonterminal_level_payload_bytes`,
   `nonterminal_level_layout`, `WitnessLayout`, `derive_transcript_grinding_plan_from_public_shape`,
   `terminal_response_planner_bytes`, `extension_opening_reduction_level_bytes`,
   `expanded_schedule_proof_estimate_bytes`). Hard checks: component sum == production estimate ==
   catalog; nonce attribution == plan total; witness layout == scheduled.
2. `tables`: SIS thresholds by direct `akita_sis_estimator::estimate`
   (`EstimateConfig::akita_euclidean_table()`, ROP cost, 169-bit target, binary search to 1/32 bit,
   no shipped table, no cap at ring dimension 512 or 2^84) and projection plans from the real
   `akita_projection::ProjectionPlan::select_for_modulus` for both moduli (honest abort 64 bits).
3. `calibrate`: the model's unchanged components on the shipped shapes against production.
4. `study`: dynamic programme over fold levels. State = committed witness (cells, energy, cell
   bound, rounds) + cost. Exact dominance (no more cells, energy, cell bound; cost within
   `cost_slack` = 24 B per level), bucketed on a log grid (16 cells × 8 energy per octave, cell
   bound 1 per octave), then terminal search. Checks rerun rows with the grid doubled and slack
   halved, and with the opening digit base untied from the inner-image base. Enumerated: `d_A` ∈
   {64…2048}, coefficient packing with challenge subring {64,128,256,512} or evaluation trace (from
   level 2), positions 2^0…2^16, blocks 2…2048, digit bases 2^{2,3,4,5,6,8,10,12,15,16,20,24} up to
   the cell cap, response planes 1…12, compressed prefix then raw, up to 10 levels; terminal ring
   {64,128,256,512}, positions 2^0…2^14, blocks 2…128.

## Baseline (final; sums to the catalog)

| case | payloads | stage 1 | stage 2 | eval | EOR | nonces | term t | term e | term z | total | Σ next-witness cells |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fp128-dense-26 | 6912 | 14928 | 5760 | 96 | 0 | 805 | 20480 | 5120 | 23606 | 77,707 | 36,258,240 |
| fp128-onehot-30 | 6912 | 13584 | 5760 | 96 | 0 | 763 | 20480 | 5120 | 23606 | 76,321 | 25,937,664 |
| fp64-dense-26 | 8448 | 14432 | 5664 | 96 | 2368 | 978 | 16384 | 2048 | 24644 | 75,062 | 25,700,608 |

fp128 dense per level: L0 3460, L1 3111, L2 4264, L3 6214, L4 6236, L5 5212, terminal 49,210
(6×256, d=64, n_A=4, cap 2^30.64). fp64 terminal 43,674 (5×256, d=64, n_A=8, cap 2^31.17). Per-level
tables for all cases: `baseline.txt`.

## Calibration residuals (final)

Model on shipped shapes vs production, all three cases: z / e / t / quotient / compression cells,
relation rounds, opening payload, outer payload, stage 2, evaluation, extension-opening bytes,
terminal t / e / z / framing / EOR / nonces: **residual 0**. Nonce bytes outside stage 1: 323/323
(fp128 dense), 0 (one-hot), 428 vs 429 (fp64, 0.23%). Energy model vs shipped caps (log2): within
0.05–0.12 bit (fp64 needs the shipped tensor-packing factor (2K−1)/K = 1.5).
Side finding, mode-independent: the terminal Rice width rule loses 505 B (fp128) / 1023 B (fp64)
against the L2 planner bound at its best width.

## Axes and rows implemented

- Caps (`Caps` in `model.rs`): `typical` (heuristic: uniform digits, 1.07 margin, 8σ cells);
  `provable+shift` (`Caps::Shifted`, note 22: lower planes `N(B²+2)/12`, top plane `‖z‖²/M² + N/4`,
  field digits by fixed-lift shift F-A envelope, compression flip bit, shift bytes and linear sums
  priced; frozen root `t̂` keeps the worst case); `provable` (worst-case `(B/2)²` digits, Minkowski
  top plane); `dithered` (footnote); Markov margin 40/39 with t = 2 as a sensitivity row. The
  tensor-packing factor on provable rows is the worst case 2 (not 1.5); F-B (carry plane) is not
  modelled.
- Operator norm: shipped (`Γ = κ₁` for challenge rings ≥ 256) vs research filter (Γ = 11 at 256
  and 512, 10 at 1024 and 2048; label "research-filter(not in code)"). Rings 64 and 128 always use
  the code's certified filters (Γ = 18, 13).
- z route: forced direct / triangle / limb-Gram, or free.
- Cell caps: `cells<=2^6/2^8` (today), `2^15`, `2^24`; report flags terminal responses above i16
  and cells above 2^18 on the 64-bit field.
- Root: frozen (shipped commitment; its B is priced L∞ as shipped and keeps its range proof),
  inner basis pinned, free.
- Objectives: bytes; bytes + 1/2048 B per cell; bytes + 2000 B per ms; Pareto front printed.

## Results so far (fp128-dense-26 only; all others pending)

| row | bytes | vs 77,707 | source |
|---|---|---|---|
| typical, shipped Γ, z free, root inner-pinned, cells ≤ 2^6/2^8 | 63,979 | −13,728 | `study-fp128-dense-26.log`; same at grids 16×8, 32×8, 64×16 (8×4 gives 64,970) |
| provable+shift, same axes | 69,862 | −7,845 | `probe-shift-16.txt` (grid 16×8); 69,863 at 64×16 (`probe-shift-64.txt`) |

Typical: 6 fold levels 15,779 B + terminal 48,200 (d=64, n_A=4, 6×256), 17.95M cells, 6
projections, all `4g×(43,43,40)`. Provable+shift: 7 levels 20,714 B + terminal 49,148, 17.9M cells;
the gap to typical is two raw late levels and one extra response plane at the root, forced by the
worst-case cell bound under i8 storage. Both probes came from a build before the cell-bound bucket
key was added, so reconfirm. Indicative only (superseded search limits, do not quote): provable
without shift ≈ 77.9 kB at today's cells; typical ≈ 59.7 kB at cells ≤ 2^15.

## Found wrong or under-specified in the notes

- Old study: lift constraints wrong; challenge family taken from `d_A` although packed levels draw
  the challenge in the subring (64/128, certified filters), so the ≥ 256 operator-norm axis bites
  only for evaluation-trace `d_A ≥ 256` or subring ≥ 256.
- One-hot source chunk is 16 (`DEFAULT_UNIT_ONEHOT_SOURCE_CHUNK_SIZE`), not 256: `‖s‖² = 2^26`.
- The shipped planner already uses an expectation model (`response_model.rs`: ×1.03 ×40/39) and
  selective-L2 caps at L3–L5 and the terminal; the mode's gain is mostly the stage-1 range proofs
  (13.6–14.9 kB) replaced by ≈ 0.4–0.5 kB projection images per level, plus terminal geometry.
- Tensor-packing energy factor (2K−1)/K for the 64-bit field is missing from the notes.
- Projection selector limits: ν ≤ 26, cell ≤ 2^31 (fails at ν ≥ 22), 128-bit lift fails at
  H = 2^112; 64-bit standard topology only to H ≈ 2^50, at 2^60 only `1g×(512,512)` (2568 B), none
  at 2^80.
- Frozen root: the shipped outer commitment is sized for an L∞ bound and fails Euclidean pricing.
- Estimator helper takes collision² as u128 (< 2^127); thresholds in `tables.txt`.
- Provable rows with i8 storage need a deterministic cell bound for the top response plane
  (`min(blocks·κ₁·‖s‖∞, √cap)`), which costs planes; not discussed in notes 17 or 22.

## Next steps

1. Rebuild, rerun clippy, then run `study` for the three cases (one at a time; expect roughly
   30–60 min per case under current load; 28 rows + 6 check rows each). Save to
   `/tmp/claude-0/s/069108245065/scratchpad/study-v2/study-<case>.txt`. If too slow, trim rows in
   `study_runs` (`main.rs`), not the search bounds: an earlier cut to 1024 blocks / 8 levels was
   reverted.
2. Read: whether the doubled-grid and untied-basis checks change any optimum; whether blocks = 2048
   or 10 levels binds; what the 64-bit root needs; frozen-root feasibility; where the terminal
   exceeds i16.
3. Write `19-study-v2.md` (baseline, calibration, results per axis and cell cap, per-level
   breakdown beside baseline, binding constraints, approximations: grid, H rounded up to 1/4 bit,
   SIS table at width 2^26 re-priced at exact widths, fold-work nonce ±1 B, projection and
   norm-sum nonce estimates, verifier ms model, tied opening basis).
4. Replace the stale table in the spec's Performance section; run the doc guardrail scripts;
   squash or amend the wip commit with the same trailer lines.
