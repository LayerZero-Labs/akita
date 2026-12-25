# 20 — Carrying witness cells wider than `i8` through the prover

Scope: read-only study of `/home/user/akita` at `728e8009f` (branch
`quang/serene-planck-fyxx8a`). No cargo was run. Every statement is marked **[R]** (read at
the cited `file:line`) or **[I]** (inferred). Path prefix `cpu/` means
`crates/akita-cpu-backend/src/`. Numbers under "computed" come from
`/tmp/claude-0/s/069108245065/scratchpad/work/crtcap.py` and `crtcap2.py`, which evaluate the
code's own capacity formula; two of them reproduce constants asserted by repository tests
(`cpu/kernels/linear/capacity.rs:136,166`), the rest are not test-pinned.

## 0. Headline findings

1. **The impl map's "nothing wider exists" is true only for the *stored recursive witness*.**
   The source, plane and kernel layers below it are already width-generic up to `i16`
   planes and `i32` raw values: `SignedValues::{I8,I16,I32,DecodedI8}`
   (`cpu/commitment/source.rs:129-134`) [R]; `SignedStorage` for `I8Slice/I16Slice/I32Slice`
   (`cpu/sources/signed_blocks.rs:25-27,221-223`) [R]; `SmallSignedValue` for `i8,i16,i32`
   (`crates/akita-algebra/src/ring/cyclotomic/decomposition.rs:81-100`) [R];
   `SignedDigitKernel::{I8,I16}` with bases up to 16 bits
   (`crates/akita-params/src/signed_digit.rs:13-42`) [R]; `DigitPlanes::{I8,I16}`
   (`cpu/sources/block_digits.rs:572-575`) [R]; an exact `i16` matvec
   (`cpu/arithmetic/exact_i16.rs:13-61`) [R]; the fold response itself is `Vec<i32>`
   (`cpu/opaque/decompose_fold.rs:11-12`) [R].
2. **The `i8` wall is four things:** the packed store (`PackedSignedDigits`, bit width
   `1..=8`), the `[i8; D]` plane type of the recursive `PackedDigits` source, the `i8`
   typed `ê`/`t̂` containers and the B/D/ring-switch kernels that consume them, and the
   `i32 → i8` decomposition of `z`.
3. **The prover-facing opaque traits do not expose a cell type.** In `akita-prover/src` the
   only `i8` is the default-error seam `import_root_witness(_digits: Vec<i8>)`
   (`crates/akita-prover/src/backend/traits.rs:101-110`) [R]; plans carry `log_basis: u32` and
   `u128` bounds (`backend/plans/mod.rs:37-71,84,422`) [R]. Widening is a CPU-backend
   internal change [I].
4. **Three hard numeric limits found** (details §5): the 64-bit field's 3×30-bit CRT cannot
   hold one product term for cells above `2^18` at `D=256` without the 14-bit tail prime
   (computed); the `i32` response carrier bounds `cell · blocks · κ₁ < 2^31` with **no
   release-mode overflow check** in the fold accumulators; and the **verifier decodes the
   terminal response as `i16`** (`crates/akita-types/src/proof/tail_segments.rs:194-215`,
   `crates/akita-verifier/src/terminal/ntt.rs:13`, `terminal/direct.rs:194,241`) [R].
5. **All-`i32` storage is probably not a memory regression** in the new mode, if the spec's
   coarse model cell counts hold: root next witness 3.5M cells × 4 B = 14 MB against
   today's 31.0M cells × 6 bits ≈ 23 MB; summed over folds 5.3–5.5M × 4 B ≈ 22 MB against
   36.2M × 6 bits ≈ 27 MB (cell counts from `specs/projected-l2-shortness.md:147`; the
   6-bit packed width for today's catalog is assumed, not read) [I].

---

## 1. Inventory of the `i8` assumption

### 1.1 Stored recursive witness (the root of the assumption)

| Item | Location | What is fixed |
|---|---|---|
| `PackedSignedDigits { storage: Arc<Vec<u8>>, bit_width: u8, bounds }` | `cpu/sources/packed_digits/mod.rs:67-74` [R] | exact-width two's complement, 64-digit blocks of `8·bit_width` bytes |
| `validate_bit_width`: `1..=8` | `mod.rs:949-956` [R] | hard width ceiling |
| `SignedDigitBounds { negative_abs_max: u8, positive_max: u8 }` | `mod.rs:26-30` [R] | extrema cannot exceed 128/127 |
| `minimum_signed_bit_width` "built only from i8 extrema" | `mod.rs:981-991` [R] | 8 is the fallthrough |
| Constructors `from_i8_digits_auto(Vec<i8>)`, `from_i8_digits(Vec<i8>, u8)`, `import_encoded(len, bit_width, bytes)` | `mod.rs:96,186,193` [R] | `i8` in, `u8` width |
| `map_blocks_with_one_extra_bit(Fn(&[i8;64]) -> [i8;64])`, width `.min(8)` | `mod.rs:122-141` [R] | tensor pack saturates at 8 bits |
| Readers: `iter() -> i8` :257, `decode() -> Vec<i8>` :292, `decode_into(&mut [i8])` :300; view `get -> Option<i8>` :696, `at -> i8` :709, `decode_array -> [i8;N]` :741, `decode_range(&mut [i8])` :747, `decode_block(&mut [i8;64])` :806, `scan_bounds` :557 | `mod.rs` [R] | every read is `i8` |
| Writer `PackedSignedDigitWriter { pending: [i8;64], bit_width: u8 }`, `write_at(&[i8])` :365, `try_write_generated_planes(.., Fn(&[i32;D], &mut [[i8;D]]))` :426-431 | `mod.rs:318-326` [R] | `i8` in |
| `impl akita_types::WitnessCoefficientSink` (`write_coefficients(&[i8])`) | `mod.rs:537-538`; trait at `crates/akita-types/src/proof/witness_emission.rs:12,15,29` [R] | cross-crate `i8` sink |
| SIMD/scalar block codecs for widths 1..8 | `packed_digits/{scalar.rs,aarch64.rs,x86_64.rs}` (139/128/56 lines) [R: file list and `i8` hits] | per-arch decode to `[i8;64]` |
| Owner `RecursiveWitnessFlat { digits: PackedSignedDigits, .. }` | `cpu/opaque/recursive/witness/handles_and_relation.rs:196-201` [R] | one store per level |
| `from_witness_layout(digits, layout, log_basis)` checks `bounds().fits_balanced_log_basis` | `opening_and_flat.rs:124-146` [R] | one basis for the whole buffer |
| `packed_representation_parts() -> (&[u8], u8, u8, u8)` | `opening_and_flat.rs:221-229` [R] | bytes, width, extrema as `u8` |
| `SuffixWitnessView { digits: PackedSignedDigitView }`, `digit() -> Option<i8>` | `opening_and_flat.rs:273-336` [R] | |
| Whole-buffer width: `packed_width = u8::try_from(lp.witness_log_basis())`, error "does not fit i8 storage" | `cpu/opaque/witness_build/finalize.rs:689-692` [R]; `witness_log_basis` = max over groups of outer/open bases, `crates/akita-params/src/layout/params.rs:553-558` [R] | **storage is already "one width per level = widest role"** |

Readers of `RecursiveWitnessFlat`'s store (the complete non-test list, from
`rg 'packed_digits\(\)|\.packed\b|packed_representation_parts'`) [R]:
`binary_root/sessions.rs:101,192`; `opaque/transfer.rs:252,424,510`;
`opaque/recursive/witness/handles_and_relation.rs:338,365`;
`opaque/recursive/witness/stage_sessions.rs:506,515,596,637`;
`commitment/source/builtins.rs:161,170,190`; `arithmetic/field_reduction.rs:43,76,113`;
plus the five `PackedDigits { digits: self.digits, .. }` sites in
`opening_and_flat.rs:420,439,486,529` and `witness/coefficient_packing.rs:29`.

### 1.2 Next-witness assembly and decomposition (`z`, `e`, `t`, quotient, compression)

- `z`: `CpuAcceptedFold::emit_z_planes` decomposes each `[i32; D]` response row into
  `num_digits_fold` planes with `balanced_decompose_centered_i32_i8_into(row, planes,
  log_basis_open)` (`cpu/opaque/fold.rs:196-262`, closure at :254-256) [R]. That function
  asserts `log_basis <= 8` and writes `as i8` (`cpu/opaque/witness_build/finalize.rs:750-774`)
  [R]. No `i16`/`i32` output twin exists [R: grep].
- Entry guard: `validate_i8_setup_log_basis(lp.open().digits.log_basis, "for i8 prover
  opening decomposition")` in `cpu_recursive_witness_build` (`finalize.rs:499-502`) and in
  the prover (`crates/akita-prover/src/protocol/ring_relation.rs:26-34,179-182`) [R]; the
  rule is `SignedDigitKernel::for_log_basis == I8` (`cpu/validation.rs:10-18`) [R].
- `ê`, `t̂`: `PreparedRingSwitchGroup { e_hat: DigitBlocks, t_hat: DigitBlocks,
  outer_randomness: Vec<i8>, .. }` (`finalize.rs:226-236`) [R]; `DigitBlocks { digits:
  Vec<i8>, block_sizes, digit_stride }` lives in **`akita-types`**
  (`crates/akita-types/src/proof/containers.rs:342-349`, 15 `i8` hits in that file) [R].
- Commit-time guards: outer basis and opening basis must be `i8`
  (`cpu/commitment/api.rs:154-157,233-236`) [R]; inner basis may be `i16`
  (`api.rs:150-153`, `validation.rs:21-30`) [R].
- Quotient digits: `emit_witness_tail(out: &mut PackedSignedDigitWriter, .., levels,
  log_basis, ..)` (`finalize.rs:778-`) [R]; multi-group quotient requires `i8` for both
  `log_basis_outer` and `log_basis_open`
  (`cpu/opaque/witness_build/relation_quotient.rs:715-716`) [R]; small-modulus quotient digits
  are `Vec<i8>` with `i8::try_from(balanced)` (`cpu/arithmetic/small_modulus_relation.rs:34,72,
  469,502,523`) [R].
- Compression digits: `emit_packed_negative_binary(.., write: FnMut(usize, &[i8]))`,
  `quotient_digits -> Vec<i8>` (`cpu/opaque/witness_build/compression_emission.rs:11,45`) [R];
  `PortableWitnessPatch { coefficients: Vec<i8> }` is public
  (`cpu/portable_witness.rs:16-39`) and is guarded by `validate_i8_setup_log_basis`
  (:90-93) [R]. These stay `{−1,0}`/small in the new mode (corrections §2) [I].
- Hiding randomness: `d_randomness: Vec<i8>`, `outer_randomness: Vec<i8>`
  (`finalize.rs:114,231`; `commitment/state_policy.rs:546,595`; `assembly.rs:32`;
  `commitment_material.rs:232`) [R]. Not on the transparent path of milestone 1 [I].
- Coefficient packing (root, small digits only): `SMALL_DIGITS: [i8; 8]`, bit-packed rings
  (`cpu/arithmetic/coefficient_packing.rs:31-44,137,360,414`, `_stride8.rs:174,253`,
  `_pairs.rs:33,85`) [R]; the types-side guard says "requires the i8 digit kernel"
  (`crates/akita-types/src/proof/coefficient_packing_relation.rs:231,241`) [R].
- Diagnostics only: `integer_range_l2_sq` comment "each i8 square is at most 2^14"
  (`finalize.rs:274-288`), `exact_integer_coeff_l2_sq` (`opening_and_flat.rs:607-616`) [R].

### 1.3 Inner commitment `A·s` on the recursive witness

- Path: `RecursiveWitnessFlat` advertises `PolynomialType::ShortNorm(ShortNormType::new(
  signed_bit_width))` and reach from the `u8` extrema
  (`cpu/commitment/source/builtins.rs:134-195`) [R] →
  `recursive_packed_witness_commit_rows(digits: PackedSignedDigitView, .., num_digits_inner,
  log_basis_inner)` (`cpu/arithmetic/commitment.rs:562-640`) [R].
- `num_digits_inner == 1`: `PackedDigits` + `I8CommitPolicy::Recursive { raw }`, where `raw`
  is "bounds do not fit the declared inner basis" (:608-622) [R].
- `num_digits_inner > 1`: `DecomposedPackedDigits` re-decomposes the stored cells into
  balanced planes on the fly (:623-637; `cpu/sources/block_digits.rs:476-548`) [R]. **The
  recursive commit already supports "stored cell ≠ kernel digit".**
- Dispatch `commit_rows` (:521-559): `SignedDigitKernel::I16` (or the IFMA52 preference) →
  `commit_rows_i16` (`cpu/arithmetic/exact_i16.rs`), else `mat_vec_mul_ntt_blocks_i8`
  (`cpu/kernels/linear/ntt_matvec.rs:43-57`, which calls `validate_i8_log_basis`) [R].
- `PackedDigits`' own `I16Rows` impl just widens `i8` rows (`block_digits.rs:452-474`) [R].
- `i8`-typed kernel entry points: `mat_vec_mul_digits_i8_with_params(blocks: &[&[[i8; D]]])`
  (`cpu/kernels/linear/digits.rs:16-29`), `single_cyclic.rs:15,63,112,166`,
  `block_parallel.rs`, `single_prime.rs`/`split.rs`/`rank_two` (binary/negated-bit fast
  paths), `fused_quotients/planning.rs:64,120`, `kernels/linear/compression.rs:4`,
  `arithmetic/{digit_rows.rs:18,cyclic_rows.rs:18,compression.rs:22,44,backend.rs:152-190}`,
  `commitment/outer_slices.rs:8-158`, `arithmetic/commitment_stage.rs:100` [R].
- Algebra layer: forward transforms exist for `&[i8; D]` digits, `&[i8; D]` bits, cyclic
  digits and **centered `&[i16; D]`** (`crates/akita-algebra/src/ntt/avx/transform.rs:847,881,
  905,932`; `ntt/neon/i32_kernels.rs:623,734,747,761`; LUT conversion
  `ring/crt_ntt_repr/lut.rs:182-196,360`; `ring/crt_ntt_repr/convert.rs:34-200`) [R]. The
  scalar fallback already goes through `assign_centered_i32_with_lut(&[i32; D], ..)`
  (`convert.rs:93-96`) [R]. `PrimeWidth` is sealed to `i16` and `i32` residues
  (`crates/akita-algebra/src/ntt/prime.rs:57-67,304`; `convert.rs:118`) [R]. There is no SIMD forward transform from centered `i32` inputs [R: grep].
- Lazy-reduction / exactness bound: one rule,
  `2 · width · D · floor(q/2) · rhs_abs_bound < Π primes`
  (`crates/akita-algebra/src/ntt/crt.rs:101-137`) [R]. Callers chunk by
  `max_safe_width(rhs_abs_bound)` (`cpu/kernels/linear/capacity.rs:99-116`,
  `digits.rs:167-177`) [R]. The setup-time profile only certifies `rhs = 128`
  (`capacity.rs:6-7,75-98`) [R].

### 1.4 Outer commitment `B·t̂`, opening `D·ê`, ring-switch relation rows

- `DigitRowsComputeBackend::digit_rows(.., digit_vectors: &[&[[i8; D]]], log_basis)` and the
  compression products (`cpu/arithmetic/backend.rs:149-178`) [R].
- `RingSwitchRelationView { e_hat: &[[i8; D]], t_hat: &[[i8; D]] }`
  (`cpu/arithmetic/ring_switch_relation.rs:5-10`) [R].
- `relation_b_a_rows(t_hat: &[[i8; D]], z: &[[i32; D]], z_inf_norm: u32, plan)`
  (`cpu/arithmetic/ring_switch.rs:113-`) [R]. **The A side of this kernel already
  multiplies by un-decomposed `i32` rows** and selects a 14-bit tail prime when the base CRT
  cannot hold one term (`ring_switch.rs:64-93`;
  `crates/akita-types/src/ntt_cache.rs:286-316,358-383`) [R]. The B side is `i8`.

### 1.5 Fold response `z = Σ_b c_b · s_b`

- Recursive source: `SuffixWitnessView::decompose_fold` / `_chunked` build
  `PackedDigits { digits, num_rings }` with `DigitShape { num_digits: 1, log_basis: 1 }` and
  refuse `num_digits != 1` ("requires one tight digit")
  (`cpu/opaque/recursive/witness/opening_and_flat.rs:465-548`, error at :481) [R].
- `impl BlockDigits for PackedDigits`: `Scratch = [i8; D]`, `Planes = &[i8; D]`,
  `digit_abs_bound` from the `u8` extrema (`cpu/sources/block_digits.rs:391-423`, bound at :400) [R].
- Driver `element_partitioned_decompose_fold` returns `Vec<Vec<[i32; D]>>`
  (`cpu/sources/poly_helpers/decompose_fold_partitioned.rs:487-602`) [R].
- Accumulators and their exact bounds:
  - **Narrow `i16`**: a challenge is narrow when `digit_abs_bound · Σ|c_i| ≤ 32767`; otherwise
    its terms are chunked with `max_chunk_mass = 32767 / digit_abs_bound`; a term with
    `|c_i| > max_chunk_mass` forces the wide plan (:76-136) [R]. Across blocks the tile
    flushes to `i32` when `bound + contribution > 32767` (:377-380) [R]. So for
    `digit_abs_bound > 32767` every challenge is wide automatically [I from :91-96].
  - **Wide `i32`**: `acc[k] += c · digit` with plain `+=`
    (`sparse_mul_acc*`, `cpu/sources/poly_helpers/mod.rs:161-300`;
    `rotated_accum.rs:14-56`) [R]. **No bound is computed and no checked add is used on this
    path** (the only `i32::MAX`/`try_from` hits in the crate's non-test code are unrelated:
    `rg 'i32::MAX|i32::try_from'`) [R]. Exactness therefore needs
    `B_cell · Σ_b ‖c_b‖₁ ≤ 2^31 − 1` [I].
  - Aggregation across polynomials uses `checked_add` on `i32`
    (`cpu/opaque/fold.rs:514-518`) [R].
- Plane types accepted by the kernels: `DigitPlanes::{I8,I16}` and `&[i8; D]`
  (`decompose_fold_partitioned.rs:176-328`) [R]. `accumulate_rotated_digit_plane<T: Copy +
  Into<i32>>` is already generic (`rotated_accum.rs:74-78`), the rotated table is `[[i16; D];
  D]` and is used only for `D == 64` (`rotated_accum.rs:8-11`) [R].
- `i8`-only SIMD kernels: windowed gather (`windowed_accum.rs`, 21 `i8` hits, gated by
  `i8_digit_span`, :34-41) [R]; shifted (`shifted_accum.rs`, 46 hits; an `i16` variant
  `shifted_mul_acc_i16` exists, `decompose_fold_partitioned.rs:9-11,296-300`) [R]; NEON/AVX
  rotate-add (`cpu/kernels/decompose_fold_{neon,avx}.rs`, `*const i8 → *mut i32`, challenge
  coefficients `&[i8]`) [R]; `fold_x86.rs:265-461`; `narrow_accum.rs:6,57-76` [R].
- Challenge side: `SparseChallenge.coeffs` are `i8` ("every shipping sampling family caps
  `|coeff| <= 8`", `crates/akita-challenges/src/challenge.rs:74-81`) [R].
- Response carrier and admission: `DecomposeFoldWitness { centered_coeffs_flat: Vec<i32>,
  centered_min/max: i32 }` (`cpu/opaque/decompose_fold.rs:10-16`), `centered_inf_norm() ->
  u32` (:107-111); `CpuAcceptedFold { global, chunks: Option<Vec<Vec<i32>>> }`
  (`cpu/opaque/fold.rs:32-39`); `admit_fold_response` compares extrema with `u128` plan bounds
  and sums the exact `‖z‖²` in `u128` (:428-466) [R].
- `z_consistency_high_half` lifts `z` with `F::from_i64(z as i64)` (:326-361) [R] — width
  agnostic.

### 1.6 Witness opening (evaluation of `W` for the next level)

- `evaluate_and_fold_base/ring` are generic over `RingValueSource`
  (`cpu/sources/block_digits/evaluate.rs:10-87`) [R]; `RingValues` is implemented for
  `[i8; D]`, `[i16; D]`, `[i32; D]` and `&[F; D]` (`block_digits.rs:33-58`) [R]. Only the
  `PackedDigits` impl pins `Values = [i8; D]` (`block_digits.rs:373-390`) [R].
- Tensor partials/evals read `F::from_i8` (`cpu/opaque/recursive/witness/tensor.rs:39-40,
  107-108`) [R].
- Tensor packing for the 64-bit field: `tensor_pack_recursive_witness` uses
  `map_blocks_with_one_extra_bit` when bounds fit 7 bits, else
  `PackedSignedDigits::from_i8_digits_auto(tensor_pack_digits(..) -> Vec<i8>)`
  (`cpu/arithmetic/field_reduction.rs:35-113`) and the types-side
  `pack_tensor_base_lift_i8_digits` does `i8::try_from(coeff)`
  (`crates/akita-types/src/field_reduction.rs:361-366,459`) [R]. **A packed sum of wide
  cells overflows `i8` here** [I].

### 1.7 Sumcheck tables

Stage 1 (digit range) — replaced, not widened, in the new mode [I]:
- `DigitRangeProver::new(digit_witness: Arc<[i8]>, plan: DigitRangePlan, ..)`
  (`cpu/opaque/sumcheck/digit_range/mod.rs:107-112`) [R]; class tables index by digit value
  (`compact_digit_source.rs:24,124,189`; `range_class_tables.rs:417-480`;
  `direct_range_leaf.rs:120 fn range_image_from_digit(w: i8) -> i16`) [R].
- Physical L2 inside Stage 1: `materialize_virtual_integers(len, decode_digits: FnMut(usize,
  &mut [i8]))` (`crates/akita-types/src/proof/relation_range_image.rs:168-171`) with a
  `vec![0i8; ring_dimension]` scratch (:185) [R].

Stage 2 (`cpu/opaque/sumcheck/relation_range_image/`):
- State: `WitnessState::{CompactPrefix(PackedSignedDigits), FoldedSuffix(Vec<E>)}` and
  `Phase::CompactPrefix { witness: PackedSignedDigits, .. }` (`mod.rs:105-135`) [R].
- **Round kernels on compact cells are already `i64`-wide.** They read
  `compact_witness.get(..).map_or(0, i32::from)`, form `dw = w1 - w0` in `i32`, then pass
  `i64` to `CompactNorm::add(w0, dw, e_in)`, which uses `e_in.mul_u64_unreduced(q as u64)`
  for `w0(w0+1)`, `dw(2w0+1)`, `dw²` (`dense_terms.rs:102-116`, `coefficient_prefix.rs:109-124`,
  `norm.rs:38-74`, `mod.rs:214-229,434-445`) [R]. `mul_u64_unreduced` takes a full `u64` and
  the `Fp128` small-product accumulator documents `2^61`–`2^64` terms of headroom
  (`jolt-algebra` at rev `0029819`: `src/unreduced.rs:60`, `src/solinas/unreduced.rs:140-179`)
  [R]. Hence these kernels are exact for `|w| ≤ 2^30` once the accessor returns a wider
  integer [I: `dw` in `i32` needs `|w| ≤ 2^30`; products stay below `2^63`].
- **First bind uses a value-indexed LUT**: `build_compact_w_fold_lut` →
  `CompactPairFoldLut::from_contiguous_range(-neg, pos, r)` (`round_flow.rs:133-158`); the
  table is `num_values²` field elements keyed by `i16` values
  (`crates/akita-sumcheck/src/compact_fold.rs:15-99`) [R]. It cannot exist for a 2^16+ range;
  wide cells need the direct `l + r·(right − left)` promotion (one field multiplication per
  pair) [I].
- `additional_terms.rs:237,332,353` (`E::from_i64(i64::from(value))`), `lifecycle.rs:162,424`,
  `dense_terms.rs:18,317-320` promote through `i64` [R] — width agnostic apart from the
  accessor type.
- Quotient-factored compact prefix (root levels only): `quad_class<const DIGIT_BITS>(quad:
  [i8; 4]) -> u16`, `WideMass<E, MAX_DIGIT_BASIS>` with `max_pending = i32::MAX / (u16::MAX ·
  b/2)`, `BlockRows<E, const MAX_DIGIT_BASIS = 16>`, `CoefficientRelationMoments::from_basis32`
  (`quotient_prefix.rs:83,324,354`; `wide_mass.rs:19,46,61-294`; `lifecycle.rs:228-238`) [R].
  These are class-indexed small-digit engines; they are reached only for
  `RelationWeightOracle::QuotientFactored` (`lifecycle.rs:207-246`), while `ReducedDense`
  goes straight to `Phase::Coefficient` (:247-251) [R].
- Session glue: `ConsumerStage2Session::new` passes `&witness.packed`
  (`cpu/opaque/recursive/witness/stage_sessions.rs:506-522,596,637`);
  `from_dense_relation(witness: Vec<i8>, ..)` is the binary-root seam (:262-275) [R].

### 1.8 Ring-switch coefficient handling

- Relation weights and quotient rows consume `t̂`/`ê` as `[i8; D]` (§1.4) and `z` as
  `[i32; D]` [R]. Gadget recomposition is field-side: `gadget_row_scalars(levels, log_basis)`
  computes `F::from_u128_reduced(1u128 << log_basis)` powers
  (`crates/akita-params/src/layout/digit_math.rs:14-25`) [R] — works for any `log_basis < 128`.
- `CyclotomicRing::gadget_recompose_pow2_i8(digits: &[[i8; D]], ..)`
  (`crates/akita-algebra/src/ring/cyclotomic/decomposition.rs:552`) [R] is the `i8` helper.

### 1.9 Terminal encoding

- Prover: `CpuAcceptedTerminalFold::admit` rejects when there is no L∞ cap and a value does
  not fit `i16` (`cpu/opaque/fold.rs:81-86`), computes the zigzag width from the cap or
  `i16::MAX` (:101-102), and encodes `i64` values with `golomb_rice_encode_vec` (:134-140) [R].
- Codec: `i64` values, zigzag width up to 129 bits, `rice_low_bits < 64`
  (`crates/akita-params/src/golomb_rice.rs:233-241,244-255,395-405`;
  `layout/tail_segments.rs:161`) [R]. The codec itself has no small-digit assumption.
- **Verifier**: decodes into `Vec<i16>` with `i16::try_from(value)` and
  `wire_abs_bound = z_linf_cap.unwrap_or(i16::MAX)`
  (`crates/akita-types/src/proof/tail_segments.rs:194-215`), and the terminal matvec takes
  `rhs: &[[i16; D]]` (`crates/akita-verifier/src/terminal/ntt.rs:13,55`;
  `terminal/direct.rs:179-241`) [R]. A terminal response above 32767 is unrepresentable.

### 1.10 Wire, serialization, transfer

- Proof wire: no digit vector of a non-terminal level is serialized; `akita-serialization`
  has only the primitive `i8` impl (`crates/akita-serialization/src/lib.rs:336`) [R].
- Backend-to-backend successor packet: `SuccessorEncoding::PackedSigned { bit_width: u8 }`,
  validated `(1..=8)`, re-imported with `PackedSignedDigits::import_encoded`
  (`cpu/opaque/transfer.rs:24,91-93,424-428,574-584`) [R].
- Commit source type: `ShortNormRepresentation { signed_bit_width: u8, .. }` with `u8`
  extrema in its test constructor (`cpu/commitment/source.rs:570-593`) [R].

### 1.11 Public API and other backends

- Public `i8` surfaces of `akita-cpu-backend`: `PackedSignedDigits::from_i8_digits_auto`
  (`mod.rs:96`), `recursive_witness_from_i8_digits` (`cpu/opaque/standalone.rs:15`),
  `SignedBlocks::i8/i8_live_prefix` (`commitment/source.rs:138,152`; `i16` and `i32` twins
  exist, :182-), `SignedBlockPoly::i8` (`sources/signed_blocks/owned.rs:38`),
  `SignedBlockDecoder::{decode_i8, decode_negated_binary_01_i8, exact_extrema_i8}`
  (`commitment/source.rs:342-374`), `mat_vec_mul_ntt_digits_i8` (`ntt_matvec.rs:139`),
  `PortableWitnessPatch::coefficients` (`portable_witness.rs:31`) [R].
- `akita-prover` traits: only `import_root_witness(_digits: Vec<i8>)` (§0.3) [R].
  `OpaqueStage1Kernel`, `OpaqueStage2Kernel`, `OpaqueRelationWitnessKernel`,
  `RecursiveWitnessHandle` expose handles and validated plans, no cell type [I from the
  single `i8` hit in `crates/akita-prover/src`].
- Other implementors of the opaque traits are test backends:
  `crates/akita-prover/tests/external_backend.rs:37,308,323,385` and
  `crates/akita-pcs/tests/dynamic_backends/private_cpu.rs:26,293,302` [R].
- `akita-metal` is a kernel library (`ntt`, `matvec`, `decompose`, `onehot`, `crt`); it
  implements none of the opaque traits (`rg 'OpaqueStage|WitnessHandle|ComputeBackend'
  crates/akita-metal/src` is empty) [R]. Its digit planes are a sealed trait over `i8`
  (`MAX_LOG_BASIS = 8`) and `i16` (`16`) (`crates/akita-metal/src/digits.rs:43-66`), with
  kernel instances for both (`decompose.rs:34-37`, `matvec.rs:107-108`) [R].

### 1.12 Unaffected `i8` users (listed for completeness)

Binary root (3-bit digits, `cpu/binary_root*.rs`, `opaque/binary*.rs`), one-hot rotations
(`sources/onehot/decompose_fold/rotations.rs:148`), sparse ring (`sources/sparse_ring/mod.rs`),
trinomial ring images (`crates/akita-algebra/src/ring/trinomial*.rs`), root repacking
(`crates/akita-types/src/root_repacking.rs:214`), binary authentication
(`crates/akita-types/src/binary/authentication.rs:133,182`), challenge samplers
(`crates/akita-challenges/src/sampler/*.rs`), projection selector coefficients
(`crates/akita-projection/src/core.rs:44,169,178`, `forward.rs:131,256` — these are the ±1
matrix entries, not the witness) [R]. None stores a next witness for a projected-L2 level [I].

---

## 2. What already handles wider cells

- **Root, field elements**: `LiveRings { coeffs: &[CyclotomicRing<F, D>], params, basis }`
  decomposes on the fly into `LiveDigitScratch::{I8,I16}` planes with
  `balanced_decompose_pow2_i8_into_with_params` / `_i16_into`
  (`cpu/sources/block_digits.rs:242-322`) [R]. Nothing wider than an `i16` *digit* is ever
  folded; the fold has `num_digits` planes per position [R].
- **Root, bounded integers**: `SignedBlockDigits<'a, F, St: SignedStorage, D>` is generic
  over `I8Slice/I16Slice/I32Slice/Decoded` and implements `RingValueSource`, `BlockDigits`,
  `I8Rows` and `I16Rows` (`cpu/sources/signed_blocks.rs:259-267,514,543,826,898`) [R]. Raw
  values up to `i32` are decomposed with `BalancedDecomposePow2Params::
  decompose_small_signed_into` into `i8`/`i16` planes (`decomposition.rs:202`) [R].
- **Root inner basis ceiling is 16 bits**, not beyond: `GadgetDigits::validate` requires
  a `SignedDigitKernel` (`crates/akita-params/src/layout/geometry.rs:176-187`);
  `source_norms` rejects `log_basis > MAX_I16_LOG_BASIS`
  (`crates/akita-params/src/sis/committed_source.rs:158-160`) [R].
- **Exact `i16` commit**: `commit_rows_i16` over `NttTransformDomain::ExactNegacyclicI16 {
  width, rhs_abs_bound }` (`cpu/arithmetic/exact_i16.rs:25-37`;
  `crates/akita-types/src/ntt_cache.rs:64`; `ring/ifma52.rs:271-392`) [R].
- **`i32` matvec with tail prime**: the A-quotient of the ring switch (§1.4) [R].
- **Selective-L2 physical response**: recomposed as `Vec<Vec<i128>>`
  (`relation_range_image.rs:168-261`), squared in `u128`
  (`cpu/opaque/sumcheck/physical_l2_norm.rs:234-250`), then promoted to field elements
  (`ExactPrefixTable<E>`, map §4.2) [R]. No compact wide table is kept.
- **Compact integer tables wider than `i8`**: none for the recursive witness [R: grep of
  `PackedSignedDigit` users]. `Vec<i32>` exists only as the transient response.
- **Can recursive levels reuse the root machinery?** Yes for the *consumer* side [I]: a
  level whose witness is stored as `&[i16]`/`&[i32]` can be read through
  `SignedBlockDigits<_, I16Slice | I32Slice, D>` and gets commit and fold for free whenever
  the kernel digit is ≤ 16 bits (inner depth 1 with cells ≤ 2^15, or inner depth ≥ 2). Three
  gaps remain: (i) `decompose_fold` on the recursive path refuses `num_digits != 1`
  (§1.5); (ii) the raw-value admission scan (`AcceptedReach`, `signed_blocks.rs:147-196`) is
  a root contract that a recursive level does not need; (iii) cells above 2^15 at inner
  depth 1 need an `i32` plane and an `i32` matvec, which the root never had.

---

## 3. Design options for mixed-width storage

Facts that drive the choice: storage is already one width per level (§1.1 last row) [R];
the *consumer* of `W` (the next level) sees one flat table with one bound — segments matter
only to the producer and to Stage 2 of the producing level [I]; the hot kernels are already
split by plane type through `DigitPlanes`, `I8Rows`/`I16Rows`, `SignedStorage` [R].

**(a) One carrier per level, chosen by the schedule.**
`enum WitnessCells { Packed(PackedSignedDigits), I16(Arc<[i16]>), I32(Arc<[i32]>) }` in a new
`cpu/sources/witness_cells.rs`, owned by `RecursiveWitnessFlat`; a borrowed
`WitnessCellsView<'a>` mirrors `PackedSignedDigitView`. Selection: `lp.witness_log_basis()`
(≤ 8 → `Packed`, ≤ 16 → `I16`, else `I32`), which is where the width is chosen today
(`finalize.rs:689-692`). Consumers `match` once per call, outside loops.
- Hot kernels: no change to any `i8` kernel. New arms reuse `I16Rows`/`DigitPlanes::I16`;
  `I32` adds one plane variant and one matvec (§6, PR 6–7).
- Performance on existing `i8` levels: zero — one predictable branch per kernel call; the
  `Packed` arm is today's code path byte for byte [I].
- Memory: `I16` 2 B/cell, `I32` 4 B/cell; see §0.5.
- Backend traits: unchanged (§0.3). `SuccessorEncoding` gains appended variants
  (`transfer.rs:24`) with the default "unsupported" error for backends that do not take them.

**(b) One carrier per segment.** `WitnessCells` becomes a list of `(Range, carrier)`.
- Saves memory only when a small-digit segment is large next to a wide `ẑ`. With `δ = 1`
  the `ẑ` segment is `positions · D` cells and `ê`, `t̂` are `(#blocks)·n·δ·D`-sized; the
  compression and quotient tails are the small-digit parts [I]. No measured layout was
  available to quantify this.
- Cost: every reader (`decode_range`, the 64-digit block readers, Stage 2 pair reads, the
  commit's block ranges) must split at segment boundaries, which are **not ring- or
  power-of-two aligned** (`e_range` starts at `z_len`, map §7 [R]). That puts a branch
  inside loops that are branch-free today and risks the "zero effect on `i8` levels"
  requirement [I].

**(c) Generic over a cell trait.** `RecursiveWitnessFlat<C: Cell>`.
- The type parameter would have to surface on `CpuWitnessHandle`, which is the associated
  `WitnessHandle` of the backend traits, so either the backend type gains a parameter or the
  handle erases it again with an enum — i.e. (a) [I]. It also doubles monomorphization of
  cold orchestration code for no gain.
- Useful *inside* kernels, where it already exists (`SignedStorage::Value`,
  `SmallSignedValue`, `RingValues`, `accumulate_rotated_digit_plane<T: Into<i32>>`).

**Recommendation: (a) at the storage layer, (c) only inside kernels, (b) not now.**
Keep `PackedSignedDigits` as the `≤ 8`-bit variant untouched. Add `I16` and `I32` as plain
slices (no bit packing: at 10–25 bits the SIMD unpackers would all be new, and plain slices
feed `SignedStorage`, `akita_projection::project_and_l2_sq_i32` and the `i16` matvec with no
copy). Revisit (b) only if a measured schedule shows a tail segment dominating memory.

A second, independent decision is **kernel digit vs. stored cell** at the consuming level:
- *Direct* (inner depth 1): `A·s` on the stored cell. Needs `I16Rows` (exists) up to 2^15
  and an `i32` matvec above.
- *Re-decomposed* (inner depth ≥ 2, e.g. 24-bit cells as two 12-bit digits): reuses
  `DecomposedPackedDigits`-style on-the-fly planes and every existing kernel; costs A width
  and `z` cells ×depth. The planner should price both; the storage work is the same.

---

## 4. Behaviour-preserving first step (extension seam, base `main`)

**Seam:** replace the concrete field `RecursiveWitnessFlat.digits: PackedSignedDigits` by
`cells: WitnessCells` with the single variant `Packed`, and make every reader obtain its
packed view through one accessor that returns `Result` (`cells.packed()?`), so a later
variant is a compile-time-visible match arm instead of a scattered type change. No kernel,
no loop and no byte changes. Doc comment `Extension seam:` with the tracking issue, per
`docs/branches.md` ("Land seams on `main` first") [R].

`docs/branches.md` calls a single-implementation trait "the weakest kind of seam" [R]; a
single-variant enum is the same strength [I]. Two additions make it a seam `main` uses
itself:
1. Move the width decision out of `finalize.rs:689-692` into
   `WitnessCells::for_witness_log_basis(log_basis) -> Result<Carrier>` (today: always
   `Packed`, error text unchanged) and the reach read out of
   `packed_representation_parts()` into `WitnessCells::centered_reach() -> (u128, u128)`
   (used at `builtins.rs:155-163`). Both are existing rules that gain one owner.
2. Widen `SignedDigitBounds` accessors to return `u64` (the consumers already convert:
   `block_digits.rs:400` to `u64`, `builtins.rs:161-162` to `u128`,
   `round_flow.rs:140-141` to `i16`), keeping the stored `u8` and the transfer bytes.

Files (11): `cpu/sources/witness_cells.rs` (new, ~120 lines), `cpu/sources/mod.rs`,
`cpu/opaque/recursive/witness/handles_and_relation.rs` (field + :338,365),
`opening_and_flat.rs` (constructors :112-166, accessors :183-229, view :233-262, the four
`PackedDigits` sites), `witness/coefficient_packing.rs:29`, `stage_sessions.rs:506-637`,
`cpu/opaque/transfer.rs:252,424,510,574-584`, `cpu/commitment/source/builtins.rs:134-195`,
`cpu/arithmetic/field_reduction.rs:35-113`, `cpu/binary_root/sessions.rs:101,192`,
`cpu/opaque/witness_build/finalize.rs:689-692,748`. Roughly +250/−120 lines [I].

Tests that pin behaviour (all exist) [R: file list and `#[test]` counts]:
`crates/akita-pcs/tests/golden_proof_digests.rs` (commitment and proof digests);
`cpu/sources/packed_digits/tests.rs` (27); `cpu/opaque/recursive/witness/tests.rs` (15);
`cpu/opaque/transfer/tests.rs` (2); `cpu/sources/poly_helpers/fold_tests.rs` (12) and
`dispatch_tests.rs` (7); `cpu/arithmetic/kernel_tests.rs` (10);
`cpu/opaque/witness_build/alignment_gap_tests.rs`, `commitment_binding_tests.rs`;
`crates/akita-pcs/tests/{backend_ownership.rs,dynamic_backends.rs,q128_offset275_e2e.rs,
akita_fp128_e2e.rs,akita_small_field_e2e.rs,protocol_soundness.rs}`; and the schedule
artifact drift check (`scripts/generate-schedule-artifacts.sh`). The PR records a proof-byte
comparison against `main` as `docs/branches.md` requires for changes to shared files [R].
No new test is needed: the change has no new behaviour [I].

---

## 5. Limits elsewhere

| Area | Limit | Source |
|---|---|---|
| Any role basis | `log_basis ≤ 16` (a `SignedDigitKernel` must exist) | `crates/akita-params/src/layout/geometry.rs:176-187`; `signed_digit.rs:31-41`; audit `crates/akita-schedules/src/audit.rs:27-67` [R] |
| Outer, opening basis | `≤ 8` | `cpu/commitment/api.rs:154-157,233-236`; `ring_relation.rs:179-182` [R] |
| Range proof basis | exactly `4, 8, 16, 32, 64` (`DigitRangePlan { log_basis: u8 }`) | `crates/akita-params/src/layout/digit_range.rs:135-178` [R]; six call sites listed in map hazard 3 |
| Schedule codec | `log_basis` fields are `u32` (`push_u32`), policy digest `u64` | `layout/params/descriptor.rs:92-94`; `akita-schedules/src/policy_digest.rs:94` [R] — no width problem |
| Source-norm model | `log_basis ≤ 16`, "must fit the admitted i8/i16 inner kernels" | `sis/committed_source.rs:158-160` [R] |
| Gadget recomposition | `1u128 << log_basis`, field powers | `layout/digit_math.rs:14-25` [R]; `PhysicalResponsePlan` recomposes in checked `i128` (`relation_range_image.rs:215-240`) [R] |
| Proof-size formulas | not audited for basis assumptions in this pass | — |
| Projection forward input | `&[i32]`, `z_abs_cap ≤ 2^31`, `nu_z ∈ 10..=26` | `crates/akita-projection/src/forward.rs:35-97`; `plan.rs:49-52,552-555` [R]. 2^24 cells fit; an `I32` store feeds it without the 4× widening copy the map noted [I] |
| Challenge coefficients | `i8` | `akita-challenges/src/challenge.rs:78-80` [R] |
| Terminal response | `i16` on the verifier | §1.9 [R] |
| Tensor packing (64-bit field, extension) | `i8` sums | §1.6 [R] |

**NTT/CRT headroom (computed from `crt.rs:101-137`; primes from
`crates/akita-algebra/src/ntt/tables.rs:50-95`).** `width` = ring columns summed before one
CRT reconstruction:

| Field / CRT base | `D` | max `|cell|` for one term | safe width at 2^16 | at 2^20 | at 2^24 |
|---|---|---|---|---|---|
| 128-bit, 6×30-bit | 256 | 2^44 | 268,348,940 | 16,771,808 | 1,048,238 |
| 128-bit, 6×30-bit | 512 | 2^43 | 134,174,470 | 8,385,904 | 524,119 |
| 64-bit, 3×30-bit | 256 | 2^18 | 3 | 0 | 0 |
| 64-bit, 3×30-bit | 512 | 2^17 | 1 | 0 | 0 |
| 64-bit, base + 14-bit tail | 256 | 2^31.6 | — | — | 191 |
| 64-bit, base + 14-bit tail | 512 | 2^30.6 | — | — | 95 |
| 32-bit, 2×30-bit | 256 | 2^20 | 15 | 0 | 0 |

So on the 128-bit field 24-bit cells need no new CRT profile, only chunking by the existing
`safe_crt_chunk_width`. On the 64-bit field the base profile cannot hold them; the tail
profile used by the ring-switch quotient can, at ≤191 columns per reconstruction, or the
cell is split into ≤16-bit limbs (`A·s = Σ 2^{16k} A·s_k`, two passes of the existing `i16`
kernel) [I]. Montgomery input headroom: a centered cell `< 2^24` is below every 30-bit
prime, so no pre-reduction is needed in a forward transform from `i32` [I].

**Fold accumulators (computed; κ₁ from corrections §4).**

| `D` | κ₁ | `i16` narrow without chunking: cell ≤ | `i32` response: blocks ≤ at 2^16 | at 2^20 | at 2^24 |
|---|---|---|---|---|---|
| 256 | 23 | 1,424 | 1,424 | 89 | 5 |
| 512 | 19 | 1,724 | 1,724 | 107 | 6 |
| 1024 | 16 | 2,047 | 2,047 | 127 | 7 |

Rule: `cell · blocks · κ₁ ≤ 2^31 − 1` for the `i32` carrier, worst case. With 24-bit cells
the worst case exceeds `i32` after 5–7 blocks, so the wide path must accumulate in `i64`
and narrow with a checked conversion (a failed conversion is a rejected nonce) [I]. `i64`
is exact up to `cell · blocks · κ₁ < 2^63` [I].

**Stage 2**: compact kernels exact for `|w| ≤ 2^30` (§1.7) [I]; the pair-fold LUT must be
bypassed above a few hundred distinct values [I].

---

## 6. Proposed pull requests

Target: a recursive level may store `ẑ`, `ê`, `t̂` cells up to 2^24. "Seam" PRs go to
`main` and change no byte; the rest go to `dev` behind schedule selection. Sizes are
estimates [I].

| # | Title | Base | Files / lines | Risk | Depends on |
|---|---|---|---|---|---|
| 1 | `WitnessCells` storage seam (§4) | main | 11 files, +250/−120 | low; pinned by golden digests | — |
| 2 | Seam: digit containers. `DigitBlocks` and `RingSwitchRelationView` behind a carrier enum with one `I8` variant; `emit_z_planes` takes a `ResponseDigits` writer instead of calling `balanced_decompose_centered_i32_i8_into` directly | main | `akita-types/src/proof/containers.rs`, `witness_emission.rs`, `cpu/opaque/fold.rs`, `witness_build/{finalize,prepared_openings,assembly}.rs`, `arithmetic/ring_switch_relation.rs`; ~8 files, +300/−150 | medium: `akita-types` is shared with the verifier crate graph (containers are prover data; check `scripts/check-crate-deps.sh`) | — |
| 3 | Seam: Stage 2 compact reads through `CompactCells` (`get_i64`, `bounds_i64`, `first_bind`) with the LUT as the `Packed` implementation | main | `relation_range_image/{mod,round_flow,dense_terms,coefficient_prefix,additional_terms,lifecycle}.rs`, `stage_sessions.rs`; ~7 files, +200/−120 | medium: hot loops; must show identical codegen or a benchmark (`cpu/benches/range_sumcheck_rounds.rs`) | 1 |
| 4 | `I16` carrier: store, `BlockDigits`/`I16Rows`/`RingValueSource` impls (wrapping `SignedBlockDigits<_, I16Slice>` or a thin new source), commit via `commit_rows_i16`, fold via `DigitPlanes::I16`, opening, transfer variant | dev | `witness_cells.rs`, `block_digits.rs`, `opening_and_flat.rs`, `commitment.rs`, `builtins.rs`, `transfer.rs`; ~8 files, +600 | medium | 1 |
| 5 | Wide producers: `balanced_decompose_centered_i32_{i16,i32}_into` (or `δ = 1` direct copy), `i16`/`i32` planes for `ê`, `t̂` (`balanced_decompose_pow2_i16_into` exists; add `i32`), writer for `I16`/`I32` carriers | dev | `finalize.rs`, `fold.rs`, `decomposition.rs`, `prepared_openings.rs`; ~6 files, +500 | medium | 1, 2 |
| 6 | `I32` planes in the fold: `DigitPlanes::I32`, scalar `sparse_mul_acc_i32` with `i64` accumulation and checked narrowing; rotated path via the existing generic | dev | `decompose_fold_partitioned.rs`, `poly_helpers/mod.rs`, `block_digits.rs`; ~4 files, +400 | medium-high: overflow reasoning; property test against `i128` reference | 4 |
| 7 | `i32` inner matvec: forward transform from centered `i32` (scalar first, then AVX2/AVX-512/NEON twins of `forward_centered_i16`), `I32Rows`, `NttTransformDomain::ExactNegacyclicI32 { width, rhs_abs_bound }`, capacity-driven chunking; 64-bit field through the tail profile or 16-bit limb split | dev | `akita-algebra/src/ntt/{avx/transform.rs,neon/i32_kernels.rs}`, `ring/crt_ntt_repr/{convert,ops}.rs`, `akita-types/src/ntt_cache*.rs`, `cpu/arithmetic/{exact_i16.rs→exact_wide.rs,requirements.rs,prepared.rs}`; ~10 files, +900 | high: SIMD and capacity; split scalar and SIMD into two PRs | 4 |
| 8 | B/D/ring-switch on wide `t̂`, `ê`: `digit_rows`, `fused_split_eq_quotients*`, compression products for `i16`, then `i32` | dev | `arithmetic/{backend,digit_rows,ring_switch,compression}.rs`, `kernels/linear/{digit_relation,fused_quotients,compression}.rs`; ~9 files, +700 | high: quotient exactness | 2, 7 |
| 9 | Stage 2 on wide cells: `I16`/`I32` implementations of `CompactCells`, direct first bind, interval-weight terms for `χ·W²` | dev | `relation_range_image/*`, `witness_cells.rs`; ~6 files, +400 | medium | 3, 4 |
| 10 | Params: lift basis ceilings for a projected-L2 level only (`GadgetDigits::validate`, `validate_i8_setup_log_basis` call sites, `source_norms`, `DigitRangePlan` decoupling from relation geometry — map hazard 3), `witness_log_basis` → carrier | dev | `akita-params/src/{signed_digit.rs,layout/geometry.rs,sis/committed_source.rs}`, `akita-schedules/src/audit.rs`, `cpu/validation.rs`, `commitment/api.rs`; ~9 files, +350 | medium: audit and digests must stay unchanged for existing rows | map commits 1–4 |
| 11 | Terminal: decide and implement — either keep the last committed witness within `i16` responses (planner constraint, no code) or a schedule-selected `i32` terminal decode in `tail_segments.rs` and `terminal/{ntt,direct}.rs` | dev (verifier-reachable) | 4 files, +250 | high: verifier no-panic contract, wire acceptance | 10 |
| 12 | 64-bit tensor packing for wide cells (`pack_tensor_base_lift_*`, `tensor_pack_recursive_witness`) | dev | `akita-types/src/field_reduction.rs`, `cpu/arithmetic/field_reduction.rs`; +250 | medium | 4 |

Parallelism: {1, 2, 3 (after 1), 10} can start at once, as can the algebra half of 7
(pure `akita-algebra`, no dependency on storage). After 1 lands: 4, 5, 9 in parallel; then
6, 7-integration, 8. 11 and 12 are independent of 5–9.

Milestone cuts [I]:
- **≤ 2^15 cells on the 128-bit field**: PRs 1, 2, 3, 4, 5 (i16 parts), 9, 10. No new SIMD,
  no new CRT profile; every kernel is an existing `i16` path.
- **≤ 2^24 cells, inner depth ≥ 2 at the consumer**: add the `I32` store (part of 4/5) and
  lift the "one tight digit" restriction in `decompose_fold`
  (`opening_and_flat.rs:479-483`); still no `i32` kernel.
- **≤ 2^24 cells, direct**: add 6, 7, 8.

## 7. Open points

- The `i32` wide accumulator has no overflow guard today (§1.5). Whether existing catalog
  schedules are provably inside it was not checked in this pass.
- No layout of a projected-L2 level was available to size the per-segment option (b).
- `proof_size.rs` and the planner cost model were not audited for basis ceilings.
- PR 2's effect on the verifier dependency closure needs `scripts/check-crate-deps.sh`
  (not run).
