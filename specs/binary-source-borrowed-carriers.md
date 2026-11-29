# Spec: borrowed binary carriers and the single-proof release of the setup caches

| Field         | Value                                   |
|---------------|-----------------------------------------|
| Author(s)     | LayerZero Labs                          |
| Created       | 2026-11-26                              |
| Status        | implemented (prover only; no proof byte changes) |
| PR            |                                         |
| Supersedes    |                                         |
| Superseded-by |                                         |
| Book-chapter  |                                         |

## Summary

A caller that commits a binary source and proves its own statement before opening it (such a prover
commits P, proves its frontend, then opens P on the same transcript) carried three Akita items
through that whole window:

- **the carriers in kernel order.** `import_packed_binary_source` lays the caller's carriers out in
  the owner-major kernel order, and the commitment handle keeps that copy until the opening ends:
  16 bytes per carrier;
- **the public A.** The source storage holds A (centered), its limb-prepared form and, after the
  first opening, its adjoint; the backend's `BinaryPublicACache` keeps the same A for later proofs;
- **the B digit table.** `BinaryDigitSetupCache` keeps the expanded rank-two B setup columns that
  the commitment payload used (2 KiB per column, `243 C G` columns: 0.25 GB at `2^24` carriers,
  0.5 GB at `2^25..2^28`).

This spec adds a second, prover-only path. The caller keeps its carriers and lends them to Akita
twice through a range-read trait. At the commit, Akita reads them one run of kernel columns at a
time and computes the image hint and the commitment without ever holding the kernel order whole.
At the opening, Akita lays them out in kernel order again and checks them against the commitment.
In between, the handle holds the image hint and a 64-bit digest of the carriers only. A release
call drops the cached A and digit tables for a prover that runs one proof, and a preparation call
derives them again off the critical path (while the caller proves its own statement). Setup,
commitment and proof bytes are those of the owned path.

## Intent

### Goal

- `akita_types::binary_source::BinaryCarrierSource`: the compact carriers of a source, read by
  range (`polynomials`, `carriers(polynomial)`, `read_carriers(polynomial, first, out)`).
  Implemented for in-memory slices (`[T]` with `T: AsRef<[u128]>`, e.g. `[Vec<u128>]` or
  `[&[u128]]`). A caller may implement it to pack carriers on demand.
- `CpuBackend::commit_binary_carriers(family, manifest, carrier_profile, &source, context)`: the
  checks and the commitment of `import_packed_binary_source` + `commit`, with a handle that holds
  neither the carriers nor A. The image hint is computed in runs of 128 whole kernel columns
  (`packed::image_hint_streamed`), so the commit's own scratch is one run (an eighth of the
  carriers at 1024 columns).
- `CpuBackend::attach_binary_carriers(&handle, &source)`: the same handle with the carriers laid
  out again, ready to open. A and the B table come from the backend's caches (derived again if
  released). The digest of the new kernel-order carriers must equal the committed one. A
  detached handle (the commit's) can be attached more than once, each attachment to its own
  kernel-order copy; an attached handle cannot be attached again.
- `CpuBackend::release_binary_setup_caches()`: drop the cached A (centered, limb-prepared,
  adjoint) and the expanded B/D digit tables.
- `CpuBackend::prepare_binary_attachment(&handle)`: derive into the caches the A (with its
  adjoint) and the B table that the attachment and the opening of `handle` take from them. A
  single-proof caller runs it on a worker while it proves its own statement after a release, so
  neither the attachment nor the opening derives them on the critical path. It reads no carrier.

The owned path is unchanged for callers. Inside the backend, the packed import, the streamed
commitment and the attachment read carriers through one checked reader (`packed_live_carriers`,
`KernelTasks`); both paths share one storage constructor and one binary commitment
(`commit_binary_storage`).

### Invariants

- **Bytes.** The kernel-order carriers, the image hint, the B payload, the commitment and every
  proof byte are those of the owned path for the same carriers. The limb kernel computes each
  chunk's residues independently, so a run of chunks gives the same residues as the whole; A and
  the B table derived again after a release are the same functions of (seed, label, width).
  Tests: every `binary_source_end_to_end` fixture (word widths 1, 8, 16, 128; mixed
  binary/ordinary; padded and interleaved lanes; two and four A blocks) commits both ways,
  releases the caches, attaches and proves, and asserts that the commitment and the proof equal
  the owned path's, whose bytes `AKITA_BINARY_GOLDEN` pins to the `84695eaa` goldens. Unit tests:
  `kernel_runs_concatenate_to_the_whole_kernel_order` (run widths 1..64, three widths, padding)
  and `streamed_image_hint_matches_the_whole_kernel_order`.
- **Fail closed.** A handle without its carriers cannot open: the field switch, the root
  preparation, the root build and the projection return `binary carriers are not attached to
  their commitment`. Attaching different carriers, attaching to an owned handle, attaching an
  attached handle, and attaching (or preparing) another backend's handle are errors. `carrier_digest_separates_changed_and_swapped_carriers`:
  one flipped bit, two swapped carriers and two swapped owners all change the digest;
  `carrier_digest_sees_either_half_whatever_the_other`: a change confined to one half of one
  carrier changes the digest whatever the other half holds (the first digest's blind spot, review
  m1). A source's last carriers' unused high bits are checked on the values the kernel order
  receives, in the single read of each carrier
  (`kernel_order_reads_each_carrier_once_and_checks_the_written_tail`).
- **No verifier change.** Nothing here is reachable from the verifier.

### Non-Goals

- A zero-copy opening. The opening kernels (field switch, row partials, fold) read the
  owner-major kernel order, so the opening still holds Akita's kernel-order copy. Reading the
  caller's logical order in place would need those kernels rewritten; a caller that produces the
  kernel order itself (`BinaryIndexMap::kernel_carrier_index`) could lend it without the copy.
- Dropping the carriers inside the opening after their last use (the projection), which would
  lower Akita's opening floor.
- Cryptographic binding of the attached carriers. The commitment binds them. The digest only
  catches a caller that attaches different carriers by mistake (Design, Carrier digest). Its keys
  are public constants, so a caller that chooses carriers against them can make a mismatch pass
  the attachment; the proof then fails verification, or the root build fails.

## Evaluation

### Acceptance Criteria

- [x] Existing callers compile and produce the same bytes (the owned API is unchanged).
- [x] Every end-to-end fixture proves identically through the borrowed path after a release.
- [x] A handle without carriers fails closed; foreign carriers are rejected.
- [x] Full-size proofs at `2^24`, `2^26` and `2^28` carriers are byte-identical owned against
      borrowed (and against `84695eaa`), and verify.
- [x] Peak RSS, the heap kept between commit and opening, and time, owned against borrowed.

### Evidence

[`evidence/binary-source-borrowed-carriers/README.md`](evidence/binary-source-borrowed-carriers/README.md).

## Design

### Carrier digest

`KernelTasks::fill` writes every kernel slot once. For the slot at kernel address `a` holding
carrier `(lo, hi)` it adds, with wrapping addition,
`fmix64(lo ^ (2a) * K) + fmix64(hi ^ (2a + 1) * K)`, where `fmix64` is murmur3's 64-bit
finalizer (a bijection of 64-bit words) and `K = 0x9e3779b97f4a7c15` is odd, so every half
address has its own key. The sum does not depend on how the slots are split between tasks or
runs, so the digest of the same carriers is the same for the whole kernel order, for any run
width and at any thread count. It costs two finalizers per carrier in the pass that already
writes the carrier.

What it guarantees:
- **A change confined to one half of one carrier always changes the digest.** That half's term is
  a bijection of the half, and no other term changes. In particular no half value hides the
  other half.
- **Other accidental changes** (several carriers, both halves, swaps) leave the digest unchanged
  only if the changed terms cancel modulo `2^64`. For data not chosen against the public keys we
  expect that with probability about `2^-64`; this is a heuristic for a mixing function, not a
  proved bound.
- **It is not cryptographic.** The keys are public, so carriers chosen against them can collide.
  The binding is the commitment's (Non-Goals).

The first version (`48273db4`) added `fold(fold(lo ^ k0, hi ^ k1) ^ a, k2)`, with `fold(x, y)`
the XOR of the halves of the 128-bit product and wyhash's public constants as keys. Since
`fold(0, y) = 0`, a low half equal to `k0` (or a high half equal to `k1`) made the term
independent of the other half: two sources that differ only in that half collided (review m1).
Its stated "about `2^-64` for an accidental match" did not hold for traces, whose 64-bit words
include such constants (a guest that hashes with wyhash loads them).

### Lifetimes in a one-proof prover

| phase | owned path | borrowed path |
|---|---|---|
| commit | caller's P moved in; kernel copy + A + B table + image hint | caller's P lent; one run of kernel columns + A + B table + image hint |
| caller's frontend | kernel copy (16 B/carrier) + A + B table | image hint + digest |
| opening | kernel copy + A + adjoint + B/D tables + working set | P lent again: kernel copy rebuilt (P twice, briefly), caller's P dropped, A and B derived again (or prepared before), then as owned |

The extra work per proof is one kernel-order pass at the attachment and, after a release, one
more derivation of A, its adjoint and the B table. `prepare_binary_attachment` moves the
derivation off the critical path: a one-proof prover can run it on a worker during its frontend,
after the frontend's memory peak.

### Read pattern of a source

`BinaryCarrierSource` documents it for on-demand sources. Each pass reads every carrier exactly
once, as windows of up to 8 adjacent carriers (`KERNEL_ORDER_BLOCK_COLUMNS`) of one row of the
`rows x columns` grid of one polynomial, from all workers at once. The commitment reads the
source once, in runs of 128 kernel columns (`IMAGE_RUN_COLUMNS`, clamped by
`packed_kernel_runs`, which alone owns the run width); the attachment reads it once more. The
opening never reads it. The unused high bits of each polynomial's last carrier are checked on
the value the pass writes, not by a separate read.

## Mapping to a downstream PCS interface

A downstream prover's PCS interface maps onto this API without a new
method on either side: `commit(.., Carriers::Ranged(&dyn CarrierSource), ..)` becomes
`commit_binary_carriers(.., &OneSlot(source), ..)`, where the adapter `OneSlot` has
`polynomials() = 1`, `carriers(0) = 1 << log_carriers` and
`read_carriers(0, first, out) = source.read(first, out)` (error mapped); it is `Sync` because
the interface's `CarrierSource: Sync`, and `BinaryCarrierSource` is object safe. `ProverData` is the
detached `CommitOutput`, and `open` calls `attach_binary_carriers(&data.private_handle,
&OneSlot(source))` before the existing opening. The interface implementation should change six things
(a review of this work, "API fit with the PCS interface"):

1. **`ProverOpening.source` should be able to carry ownership.** With
   `Option<&'a dyn CarrierSource>` the seam keeps P alive through the whole opening; a one-proof
   caller can drop its frontend's P right after the attachment. Make it `Option<Carriers<'a>>`, so
   Akita can drop an owned P once its kernel-order copy exists: 16 B per carrier at the opening.
2. **`Carriers::Owned` does not avoid a copy on Akita.** The import lays the carriers out again
   in kernel order and holds both briefly. Route both forms through `commit_binary_carriers`:
   `Owned` keeps its `Vec` in `ProverData` and attaches from it. The seam should prefer `Ranged`
   with the caller's frontend as the source.
3. **The release is a key option, and `footprint()` depends on it.** Between commit and opening
   Akita holds the image hint and its digits (about 10-22 MB) after a release, plus A and the B
   table without one (0.5-2.9 GiB at `2^24` to `2^28` carriers). `footprint(p: &Params)` cannot
   know which, so the policy belongs in `Params` or the key: "keep" for multi-proof callers,
   "release" (with `prepare_binary_attachment` during the caller's last stage) for the one-shot
   prover, for example as a mode on the caller's prover key.
4. **`zero_from` cannot be forwarded.** `BinaryCarrierSource` has no live-prefix hint: Akita reads
   all `carriers(p)` carriers. The adapter must serve zeros above `zero_from`. `KernelTasks` reads
   only below its live bound (today the descriptor's count, `live_carriers`) and writes zeros
   above it, so an optional `fn live(&self, p) -> usize { self.carriers(p) }` could lower that
   bound per polynomial; the unused-high-bits check would then apply only when the bound is the
   full count.
5. **A distinct error for a source that differs from its commitment.** The attachment's digest
   mismatch ("attached binary carriers differ from the committed carriers") should map to its own
   `PcsError` (a source mismatch), not to a generic backend error: it means the caller's P differs
   from the committed P.
6. **The invariance conformance test.** Akita fixes its run width (`IMAGE_RUN_COLUMNS`), so the interface's
   "three chunk sizes" cannot be driven from outside. For Akita, the conformance test is `Owned`
   against `Ranged` byte equality, plus `kernel_runs_concatenate_to_the_whole_kernel_order` (run
   widths 1 to 64).
