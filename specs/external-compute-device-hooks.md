# Spec: External Compute Device Hooks

| Field         | Value                                      |
|---------------|--------------------------------------------|
| Author(s)     | @0xAndoroid, @moodlezoup                   |
| Created       | 2026-12-17                                 |
| Status        | proposed                                   |
| PR            | [#526](https://github.com/LayerZero-Labs/akita/pull/526)   |
| Supersedes    |                                            |
| Superseded-by |                                            |
| Book-chapter  | roadmap/compute-backends.md                |

## Summary

Jolt's Metal prover ([a16z/jolt#2584](https://github.com/a16z/jolt/pull/2584))
runs selected CPU-backend operations of an Akita opening on an Apple GPU. Its
device code lives in Jolt. Until now it pinned a personal Akita fork that adds
about 15,400 lines to `main`, has no CI, and cannot follow `main`. This spec
lands on `main` the extension seams that code needs, plus the host-side work
the Metal schedule overlaps with device work, so Jolt can pin `main`.

## Intent

### Goal

Add extension seams through which an external consumer installs devices for
named CPU-backend operations, with an explicit decline path to the existing CPU
code, and no change to the protocol, transcript, proofs or verifier.

Every seam carries the doc marker
`Extension seam: external compute devices (a16z/jolt#2604).`

| Seam | Where | Operation |
|---|---|---|
| `custom_source::set_device_shared_buffers(bool)` | `akita-cpu-backend` | Process-wide switch: page-aligned storage for packed digits and prepared cyclic NTT rows, so a device can map them without copying |
| `PageAlignedBuffer`, `PAGE_ALIGN_BYTES`, `prepare_page_aligned_cyclic_ntt_cache`, `PreparedNttBaseView::cyclic_page_aligned` | `akita-types` (`prover`) | The storage behind the switch, with an opaque per-buffer device cache |
| `DIGIT_MAT_VEC_FIELD_DEVICE`, `CpuBackend::prewarm_digit_mat_vec_device` | `kernels::linear` | Digit mat-vec against setup-matrix prefixes (inner and outer commitments) |
| `COEFFICIENT_PACKING_DEVICE` | `arithmetic::coefficient_packing` | Subring coefficient-packing partials from dense and packed-digit sources |
| `DECOMPOSE_FOLD_DEVICE` | `sources::poly_helpers` | Dense decompose-fold witness |
| `CYCLIC_QUOTIENT_DEVICE` | `kernels::linear` | Cyclic relation-quotient rows (A, and multi-slice B) |
| `CpuBackend::offer_range_device` | `sumcheck::digit_range` | Stage 1 basis-8 direct range leaves |
| `CpuBackend::offer_prefix_device` | `sumcheck::relation_range_image` | Stage 2 compact prefix and lane rounds |
| `STAGE3_SETUP_DEVICE` | `sumcheck::stage3` | Stage 3 setup-matrix contractions |
| `RECURSIVE_FOLD_SCOPE`, `RecursiveFold` | `akita-prover` | Host wrapper around each recursive fold of `batched_prove_embedded` |
| `CpuBackend::prewarm_shared_ntt_prefix`, `CpuBackend::adopt_shared_transforms` | `arithmetic` | Build shared-matrix transforms ahead of a proof, and carry them (with tiled commit matrices and mat-vec devices) between backends over the same public matrix |
| `OpaqueStage2Kernel::prepare_stage2`, `OpaqueOpeningKernel::{batches_fold_probes, probe_opening_folds}` | `akita-prover` | Let a backend prepare Stage 2 while Stage 1 runs and probe a candidate's groups together |
| `DensePoly::from_signed_u64_diffs` | `sources::dense` | Dense source from `u64` differences without a field-vector detour |

The host work that stays on the CPU while the device runs is also on this
branch. Schedules that join two phases, and so hold both phases' buffers at
once, engage only with a device: witness emission runs beside the relation
quotient when `CYCLIC_QUOTIENT_DEVICE` is installed, and
`set_device_shared_buffers(true)` overlaps Stage 2 preparation with Stage 1
(building its weights, linear terms and per-group coefficient-packing terms
together), opening preparations and fold probes across groups, and a
multi-polynomial group's T decomposition with the copy of its inner rows. The
NEON packed-limb NTT and dot kernels and the tiled exact-`i16` dense commit on
`aarch64` also engage only with the switch. Speedups that compute the same
bytes with less work apply with or without a device: the `aarch64` NEON
packed-digit encoder for 2- to 4-bit digits, which writes the bytes and bounds
of the scalar block codec in one pass; moving a single-polynomial group's
inner row instead of copying it, and copying several in parallel; the factored
reduced response-norm weights; parallel zero fills of the Stage 2 weight
tables; and per-block unreduced sums in the block-digit opening evaluation.

### Invariants

1. **CPU identity.** With no device installed and the switch off, every
   operation computes the same values as before and adds no work beyond one
   `OnceLock` read or relaxed atomic load per operation. The existing unit,
   integration and transcript suites pin the values; the CPU cost argument is
   per seam in the pull request.
2. **Decline, never diverge.** A device returns the CPU result or declines
   (`Ok(None)` / `None`), and Akita then runs its CPU path. A device error
   becomes `AkitaError`; it never panics the prover. Each device trait has a
   fake-device test that serves, declines, and compares against the CPU path;
   the cyclic seam's tests drive its shared helpers, because installing its
   process-wide device would reach every other test in the binary.
3. **Protocol ownership.** Devices compute values the CPU backend would
   compute. They sample no challenge, change no transcript order, schedule,
   proof byte or security sizing, and the verifier gains no dependency.
   `heterogeneous_group_types` proves with the switch off and on and checks
   equal proofs.
4. **No device storage in protocol types.** Device caches hang off prover-side
   buffers (`PageAlignedBuffer`, `DensePoly`) as an opaque
   `OnceLock<Box<dyn Any + Send + Sync>>`. Setup descriptors, schedules,
   commitments and proofs carry none, as invariant 2 of
   [`akita-compute-backend-metal.md`](akita-compute-backend-metal.md) requires.
5. **Content equality.** Page-aligned and `Vec` storage of the same packed
   digits compare equal and read the same digits
   (`device_shared_buffers_page_align_large_storage_without_changing_digits`).
6. **Matrix identity on adoption.** `adopt_shared_transforms` shares slots only
   between setups with equal seeds and matrix lengths, relying on the
   `AkitaExpandedSetup` contract that the matrix is the seed's derived stream.

### Non-Goals

- No Metal, GPU or other device code in Akita. The devices are Jolt's.
- No change to the `akita-metal` track on `dev`
  ([`akita-compute-backend-metal.md`](akita-compute-backend-metal.md)), which
  builds a Metal `ProverBackend` inside Akita.
- No protocol, transcript, schedule or verifier change.
- No final device API. The process-wide hooks are a stopgap;
  a16z/jolt#2604 tracks replacing them with a per-backend device table.

## Evaluation

### Acceptance Criteria

- [ ] `CI gate`, `Portability gate`, `Doc guardrails` and `Full tests gate`
      pass, including the `aarch64` portability tests of the NEON and tiled
      kernels.
- [ ] Every device trait has a fake-device test (serve, decline, CPU
      equality).
- [ ] Jolt's Akita end-to-end proofs are byte-identical between `main` and
      this branch.
- [ ] Jolt's Metal tests pass on Apple silicon against this branch, and a
      warm Metal profile is no slower than against the fork.

### Testing Strategy

The existing suites cover invariant 1 unchanged. New tests sit next to each
seam; `heterogeneous_group_types` covers the switch. The `aarch64`-only kernels
are checked against the portable scalar transform, a wide-integer dot reference
and the scalar packed-digit block codec, and `portability.yml` runs them.
Device behaviour on hardware is tested in Jolt.

### Performance

The CPU path does no added work (invariant 1). Metal timings are measured in
Jolt with
`cargo run --release -p jolt-prover --features akita,metal,profiling -- profile`
and compared with the fork pin; they are reported on the pull request.

## Design

### Architecture

The seams sit at the operation boundaries the CPU backend already has. Each
call site asks its hook first and falls back to the unchanged CPU code. The
switch only selects storage: `PackedSignedDigits` holds a `Vec` or a
`PageAlignedBuffer`, and a prepared cyclic NTT cache holds `PreparedRows::Vec`
or `PreparedRows::PageAligned`; readers see the same slice.

### Alternatives Considered

- **Keep the fork.** It carries Jolt's whole Metal schedule plus unrelated
  CPU work, has no CI and diverges from `main` with every merge.
- **Build the devices in `akita-metal` on `dev`.** That is the long-term home,
  but Jolt's kernels share Jolt's Metal runtime, field arithmetic and buffer
  pools, and moving them would stall the Jolt prover on that migration.
- **A per-backend device table now.** It is the intended end state
  (a16z/jolt#2604) but redesigns the device interface; these seams keep the
  existing contract so the migration can happen in one place later.

## Documentation

No book page changes now. When a16z/jolt#2604 replaces the process-wide hooks,
fold the device contract into `book/src/roadmap/compute-backends.md`.

## References

- [a16z/jolt#2584](https://github.com/a16z/jolt/pull/2584): Jolt Metal backend
- [a16z/jolt#2604](https://github.com/a16z/jolt/issues/2604): compute-backend
  device seam tracking issue
- [`akita-compute-backend-metal.md`](akita-compute-backend-metal.md)
- [`docs/branches.md`](../docs/branches.md#land-seams-on-main-first)
