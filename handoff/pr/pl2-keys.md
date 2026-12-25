# refactor(params): one owner for B and D collision pricing (seam S5)

## Summary

A byte-neutral refactor of how the outer matrix `B` and the opening matrix `D` are priced. It contains no extension code: no Euclidean key exists after it.

Two commits.

1. `refactor(params): read B and D coefficient-L∞ keys through fallible accessors`
   - `sis_table_key()` on a B or D matrix returns `Result<SisTableKey, AkitaError>`. A total `security_key()` returns the key enum, which has one variant, `Linf`.
   - About 45 production call sites gain `?` and about 150 test sites gain `.unwrap()`.
2. `refactor(params): price B and D keys through one collision_bound owner`
   - New `SegmentBound` (`akita-params/src/layout/segment_bound.rs`): the bound a fold proves on a committed witness segment. One variant today, `DigitRange { log_basis }`.
   - New `collision_bound(SegmentBound) -> Option<ScheduleSisBound>` in `akita-params/src/sis/norm_bound.rs`: the only map from a proved bound to the collision a B or D key must cover.
   - `rounded_up_collision_bound(policy, profile, role, ring_dimension, SegmentBound)` replaces `rounded_up_collision_inf_norm`.
   - `SisKey::priced_bound()` and `ScheduleSisBound::covers()`. The audit (three sites), the precommitted-group admission check (two sites) and the planner (one site) compare prices through them and no longer name a norm. The occurrence report reads `priced_bound()`.
   - `ScheduleSisBound` moves to `sis/norm_bound.rs` and keeps both export paths.
   - Renames: `LinfCommitMatrix<R: LinfMatrixRole>` to `CommitMatrix<R: MatrixRole>`, key enum `SisKey`. The aliases `OuterCommitMatrixParams` and `OpenCommitMatrixParams` are unchanged.
   - Removed: `coeff_linf_bound()` on the B and D matrix, `rounded_up_collision_inf_norm`, and the two identical B and D occurrence builders (now one generic `keyed_occurrence`).

66 files, +616/−367, of which 37 are test or bench files.

## Motivation

The projected L2 norm check (`specs/projected-l2-norm-check.md`) will prove a squared Euclidean norm cap on the opening and outer digits. A B or D matrix must then be priced by a Euclidean key. Today that needs edits in every place that prices or compares a B or D key, because each one calls an L∞-only function and compares `u128` coefficient bounds.

After this change the extension registers at declared seams and edits no consumer:

- a `SegmentBound` variant and its arm in `collision_bound` (where the factor 4 of the Euclidean rule will live, with its argument);
- a `SisKey` variant and its arms in `priced_bound` and `rounded_up_collision_bound`;
- storage, validation and descriptor bytes of that key in `CommitMatrix`.

Every consumer that needs a coefficient-L∞ key already goes through the fallible `sis_table_key()`, so it refuses a key of another kind with a typed error instead of misreading it.

Why not smaller: keeping `sis_table_key()` infallible and changing it with the extension would move the 57-file call-site change into an extension pull request, which `docs/branches.md` forbids ("Change files from `main` only to register the extension at a declared seam").

Deviations from the architecture note (`21-architecture.md`, S5), each checked against the code:

- **`collision_bound` prices B and D only, and takes no role or challenge family.** The A price under a digit range is the exact difference envelope `balanced_digit_interval_diameter(log_basis, fold digits) · response chunks` times the weak-binding factor (`rounded_up_role_a_inf_norm`). It is not a function of a per-coefficient bound and a family, so routing A through `collision_bound` would either change A buckets or need a richer bound type. A stays on its existing owners in the same module.
- **`DigitRange` carries `log_basis`, not a `DigitRangePlan`.** `DigitRangePlan::new` accepts bases 4 to 64 only. B is also priced at a frozen group's own outer basis (`precommitted.rs`), and the planner prices candidates before a range plan exists. A plan-typed payload would add a failure mode at those sites.
- **The estimator still reports the price of the stored key**, not the bound derived from what the fold proves. Deriving a segment's bound from a level needs the per-level shape (`FoldProofShape`, seam S3). Until then the choice "the outer digits are bounded by the opening basis" is still written at each pricing call site as a `SegmentBound` literal.
- **`z_linf_cap: Option<u128>` is not moved.** It is a serialized field and is bound into the descriptor, its value is an arbitrary L∞ cap that `SegmentBound` cannot express, and `None` stands for A's L2 route. It concerns A's response, not B or D.
- **The operator bound in `akita-schedules/src/candidate.rs` is not moved.** It has one production site (the audit rebuilds the matrix through the same function), it prices A, and seam S6 changes the same lines.
- **`SegmentBound::L2Squared`, `NegativeBinary`, `Unbounded` and `SisKey::L2` are not in this change.** None has a caller here, and a seam pull request includes no extension code (`docs/branches.md`, "Land seams on `main` first", step 1).

The `Extension seam:` comments name the feature. The tracking issue number still has to be added: this session could not query GitHub issues.

## Testing

- [x] Ran tests for modified crates
- [x] `cargo fmt --all --check` passes
- [x] Relevant `cargo clippy` mode passes

RESULTS_PLACEHOLDER

## Security Considerations

- [x] Verifier acceptance behavior is unchanged, or the intended change is specified.
- [x] Verifier-reachable malformed inputs return typed errors instead of panicking.
- [x] Transcript labels, challenge order, and domain separation are unchanged, or the intended change is specified.
- [x] Serialization changes preserve canonical decoding and bounded untrusted input handling.
- [x] New dependencies, Git dependencies, or CI actions are justified and pass supply-chain policy.
- [x] Unsafe code is unchanged, or each new unsafe block has a local safety argument.

No serialized type changes: `CommitMatrix` keeps its four stored fields and its derived codecs. No dependency changes. The new fallible reads in verifier-reachable code (`akita-types/src/proof/commitment/wire.rs`) map to `SerializationError::InvalidData`. The required bound and the comparison at each of the six pricing sites are the same integers as before; the only observable difference is the text of the audit error for an underpriced B or D key.

## Breaking Changes

Public API of `akita-params`, with no change to proofs, setup, transcripts or serialization:

- `LinfCommitMatrix` and `LinfMatrixRole` are renamed `CommitMatrix` and `MatrixRole`.
- `sis_table_key()` on a B or D matrix returns `Result`; `coeff_linf_bound()` on it is removed (read `sis_table_key()?.coeff_linf_bound`, or compare `security_key().priced_bound()`).
- `rounded_up_collision_inf_norm(.., log_basis)` is replaced by `rounded_up_collision_bound(.., SegmentBound::DigitRange { log_basis })`, which returns a `ScheduleSisBound`.

All in-repository callers are updated.
