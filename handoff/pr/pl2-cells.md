# refactor: one read path for the recursive witness coefficients, and honest magnitudes that size the prover's storage

Base: `dev` (carried seam). The same change should also be proposed to `main`
(see "Port to `main`" below). **The protocol does not change.**

## Summary

Extension seam for the projected L2 norm check (`specs/projected-l2-norm-check.md`).
It is in two commits and contains no extension code.

1. `refactor(cpu-backend): one read path for the recursive witness coefficients`
   - `RecursiveWitnessFlat` moves next to its only owner file
     (`opaque/recursive/witness/opening_and_flat.rs`) and its storage field becomes
     private. Outside that file the stored coefficients are read through exactly one
     accessor per layer: `RecursiveWitnessFlat::packed_digits()` and, under a ring
     dimension, `SuffixWitnessView::packed_digits()`.
   - The three pass-through accessors (`digit()`, `digits()`,
     `packed_representation_parts()`) and `SuffixWitnessView::digit()` are deleted;
     their callers (tensor packing, coefficient packing, the commitment source,
     field reduction, tests) use the accessor.
2. `refactor(params): derive honest magnitudes of a fold and size the prover's storage from them`
   - New `akita-params/src/schedule/bounds.rs`: `HonestMagnitudes { coeff_abs,
     fold_response_abs }`, `CommittedGroupParams::{witness_coeff_abs,
     honest_magnitudes}` and `FoldSchedule::validate_fold_response_capacity`.
   - The CPU backend chooses the storage width of a built recursive witness in one
     place, `CpuRecursiveWitnessBuilder::new`, from `witness_coeff_abs()`.
   - The CPU backend rejects, at proof admission
     (`ProofAdmission::prepare_executor`), a schedule in which an honest fold
     response can exceed the `i32` its fold kernels accumulate in. The error is
     `AkitaError::UnsupportedSchedule`.

### Shape decision: an accessor, not an enum

The seam is a private field behind one accessor. It is not a `WitnessCoeffs` enum
with one variant: such an enum dispatches nothing today, and the representation of
a wider store is not settled. When a second representation arrives, changing the
accessor's return type makes the compiler list every consumer. A borrowed twin
type for views would have doubled the speculative surface.

### The fold-response bound

A group's fold response is `z = sum c_{p,b} * s_{p,b}` over its polynomials `p` and
live blocks `b`. The accumulators on that path:

| Accumulator | Type | Overflow handling today | True bound |
|---|---|---|---|
| Per-polynomial, per-chunk tile accumulator (`poly_helpers/decompose_fold_partitioned.rs`, scalar and SIMD kernels, rotated planes) | `i32` | none (plain `+=`) | source bound x blocks in the chunk x challenge L1 |
| Narrow tile accumulator | `i16` | exact guard per challenge (`digit bound x mass <= i16::MAX`, else flush or wide plan) | guarded |
| One-hot fused accumulator (`sources/onehot/decompose_fold.rs`) | `i32` | none | 1 x polynomials x blocks in the chunk x challenge L1 |
| Sum over polynomials and over chunks (`opaque/fold.rs`) | `i32` | `checked_add`, typed error | source bound x polynomials x live blocks x challenge L1 |

The narrow kernels (`shifted_accum.rs`, `windowed_accum.rs`) run only under the
per-challenge `i16` guard; their internal lane arithmetic was not re-derived here.

`fold_response_abs` is the last row, which dominates the others. The source bound
is the balanced digit bound of the inner basis for a root group and for a setup
prefix, and the bound of the predecessor's witness for a recursive fold, doubled
under the tensor subfield projection (each packed coefficient is the sum or
difference of at most two witness coefficients). The terminal fold is checked with
the same rule.

Over all 23 shipped artifacts (798 group-levels and 126 terminal folds) the largest value is
2,080,374,784, at the root of `fp128_dense` (16-bit inner digits, 2048 live blocks,
one polynomial, challenge L1 31). `i32::MAX` is 2,147,483,647. No shipped schedule
can overflow; the margin is 3.2 %.

## Motivation

The projected L2 norm check bounds a witness by its norm, so its coefficients stop
being 8-bit digits. Two things had to have one owner first: who may read the stored
coefficients, and where their storage width is decided. Before this change the
field was readable crate-wide through four accessors and the width was an inline
`u8::try_from(witness_log_basis)`.

The capacity check is a correctness guard for today's code: the wide fold
accumulator adds without a release-build overflow check, the shipped catalog is
inside its range by 3.2 %, and nothing reported a schedule that is not.

## Testing

- [x] Ran tests for modified crates
- [x] `cargo fmt --all --check` passes
- [x] Relevant `cargo clippy` mode passes

@@CHECKS@@

No timing run: no hot-path signature changed. The only per-coefficient closure whose
text changed (`tensor.rs`) calls the same `PackedSignedDigitView::get` on a view
hoisted out of the loop; the builder constructor runs once per level and the
capacity check once per proof.

## Security Considerations

- [x] Verifier acceptance behavior is unchanged, or the intended change is specified.
- [x] Verifier-reachable malformed inputs return typed errors instead of panicking.
- [x] Transcript labels, challenge order, and domain separation are unchanged, or the intended change is specified.
- [x] Serialization changes preserve canonical decoding and bounded untrusted input handling.
- [x] New dependencies, Git dependencies, or CI actions are justified and pass supply-chain policy.
- [x] Unsafe code is unchanged, or each new unsafe block has a local safety argument.

`HonestMagnitudes` is completeness-only and no verifier-reachable code reads it.
The capacity check is deliberately not in `FoldSchedule::validate_structure`: that
function runs when a catalog is admitted, on the verifier too, and the verifier
carries no such integer. Catalog admission, and so verifier acceptance, is
unchanged for every catalog.

One prover behaviour does change, on purpose: the CPU backend now refuses, with
`UnsupportedSchedule`, a caller-supplied schedule whose worst-case fold response
exceeds `i32`. Before, it proved such a schedule and relied on the response
staying small in practice. No shipped schedule is affected.

## Breaking Changes

None. New public items in `akita-params`: `HonestMagnitudes`,
`CommittedGroupParams::witness_coeff_abs`, `CommittedGroupParams::honest_magnitudes`,
`FoldSchedule::validate_fold_response_capacity`.

## Port to `main`

Every touched symbol exists on `main`. The patch applies there unchanged except
`akita-cpu-backend/src/arithmetic/field_reduction.rs`, where `main` has a single
call `pack_tensor_base_lift_i8_digits::<D>(logical_w.digits(), E::DEGREE, width)`
to adapt by hand.

## Open

- The branch contract asks an `Extension seam:` comment to name its tracking
  issue. No issue exists yet for the projected L2 norm check; the comments name the
  extension only and need the number once the issue is opened.
- `cargo clippy -p akita-cpu-backend --all-targets --features response-model-diagnostics`
  fails to compile `opaque/opening_tests.rs:286` (E0283) on the base commit as
  well. CI's command for that mode (`-p akita-pcs`) passes.
