# Spec: grouped P128 root (several binary word slots in one opening)

| Field | Value |
| --- | --- |
| Author(s) | LayerZero Labs        |
| Created | 2026-11-27 |
| Status | implemented, experimental, not admitted |
| Supersedes | none (the singleton binary root is unchanged) |
| Design and security argument | the downstream prover's multigroup design note and security section |

## Summary

Open k = 2..8 separately committed binary sources, each with one word claim, in one P128 root.
This is the P128 counterpart of [binary-source-multigroup.md](binary-source-multigroup.md) (P64),
restricted to word-only binary groups of one polynomial and setup group 0, and it keeps the
singleton root's direct-tape column challenges (the indexed-seed addresses of
`root_transcript/multigroup.rs` are not used: they give no exact coordinate kernel).

## Protocol

| order | per slot g (slot order) | shared |
|---|---|---|
| 0 | manifest, word claim, commitment rows (site group g) | version tag `akita/binary-source/grouped-root/p128/v1`, k |
| 2 | carrier field switch | |
| 3 | D_g (rank 2 x 64 coefficients); every D before order 4 | |
| 4 | the slot's direct tape of C_g challenges | one response nonce, one work check with loss I = sum C_g; the tapes in one squeeze run |
| 5 | the slot's singleton coefficient map at the first multiple of 1024 after the previous slot's live cells | one outgoing commitment |
| 6 | seven projection rows J_g and values y_g | |
| 7-10 | 7 + 2 + 2 + 2 independent batch rows | alpha, tau0, the batch, Stage 1, Stage 2, Stage 3 on the envelope prefix |
| 11 | | the ordinary successor and terminal |

The envelope is the slot whose (A block rows, columns, A blocks) dominates every other; its typed
prefix holds every slot's A, B and D setup (`BinaryTypedPrefix::check_envelope`), so Stage 3 sums
every slot's A product (`BinaryAProduct::translated`) and B/D weights laid out on the envelope's
copies (`BinaryTypedPrefix::grouped_translation`). Grouped grinding plans are derived at 129 bits
(`GROUPED_ROOT_TARGET_BITS`, `GrindingPlan::at_target_bits`).

## Code

- `akita-types`: `root_repacking.rs` (`rebased`, `repack_into`), `binary_source/grouped_root.rs`
  (layout, statement, `GroupedRootPublic`), `typed_prefix*.rs` (envelope), `opening_claims/root_schedule.rs`.
- `akita-cpu-backend`: `GroupedSlotWitnessRequest`, `build_grouped_root`; the Stage 3 kernel adds
  repeated blocks (`TypedPrefixWeights::sum`).
- `akita-prover`, `akita-verifier`: `grouped_binary_root.rs`, selected for two or more binary groups.
- `akita-params`: `ChallengeFieldOrder::with_target_bits`, `GrindingRun::at_target`.

## Evaluation

- `akita-types` `typed_prefix_envelope_tests.rs`: envelope weights against a dense oracle, zero
  weight and rejection outside a slot's sub-range, layout and envelope checks.
- `akita-pcs/tests/binary_source_grouped.rs`: 2- and 3-slot openings; forged, swapped and mixed
  slots, false values, flipped bytes, truncation and extension rejected; false claims refused.
- The singleton suite (`binary_source_end_to_end.rs`) is unchanged and reproduces its goldens.
- Evidence: [evidence/binary-source-grouped/](evidence/binary-source-grouped/).

## Limits

The common witness is at most 2^32 cells (the translated A product and B/D weights); P64,
prime planes, ordinary groups and several polynomials per slot are not admitted.
