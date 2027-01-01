//! Pair folds, scalings and pair product sums on AVX-512IFMA in radix
//! `2^52`, eight pairs per step for the folds and sums and eight cells for
//! the scalings. A fold `even + r·(odd − even)` and a scaling
//! `r·x (+ out)` are one multiply-add `r·x + e` over Fp128
//! ([`fp128_mul_add8`]) or over `Ext2<Fp64>` ([`ext2_fp64_mul_add8`]), whose
//! coordinates reduce with `2^64 ≡ 59`. The sums ([`fp128_pair_sums`],
//! [`ext2_fp64_pair_sums`]) add unreduced products in 64-bit columns and
//! leave the reduction to the caller.
//!
//! The Fp128 multiply-add:
//!
//! With `p = 2^128 − c` and `x` and `e` canonical, one step computes
//! `r·x + e` for eight lanes (a fold takes `x = odd − even (mod p)`, on the
//! 64-bit limbs, and `e = even`):
//!
//! 1. `x` and `e` split into radix-`2^52` limbs `(52, 52, 24)` bits wide.
//! 2. The schoolbook `r·x` adds `e` in its five columns: each column sums
//!    at most six 52-bit halves, below `2^55`, and the value
//!    `V = r·x + e < p² + p < 2^256`.
//! 3. Carries normalize the columns to 52-bit limbs `l0..l4`, `l4 < 2^48`.
//!    With `2^128 ≡ c`, `V ≡ low + c·high`, where `low` is bits `0..128` and
//!    `high < 2^128` bits `128..256`, regrouped into limbs `(52, 52, 24)`.
//!    The sum `W < 2^128 + c·2^128 < 2^160`.
//! 4. Folding `W`'s bits from 128 once more leaves `X < 2^128 + 2^63`. Where
//!    `X ≥ 2^128`, `X − 2^128 + c` is canonical; else one conditional
//!    subtraction of `p` makes `X` canonical.

use super::{Ext2Fp64, Fp128};
use core::arch::x86_64::*;
use jolt_field::Prime64Offset59;

const M52: i64 = (1 << 52) - 1;
const M24: i64 = (1 << 24) - 1;
const C: u64 = Fp128::C_LO;

// The bounds above need `c < 2^31`.
const _: () = assert!(Fp128::C < 1 << 31);

/// The challenge `r` in radix-`2^52` limbs.
#[derive(Clone, Copy)]
pub(super) struct Challenge([u64; 3]);

impl Challenge {
    pub(super) fn new(r: Fp128) -> Self {
        let [low, high] = r.to_limbs();
        Self([
            low & M52 as u64,
            ((low >> 52) | (high << 12)) & M52 as u64,
            high >> 40,
        ])
    }
}

/// Folds the leading multiple of eight pairs of `$input` into `$out`, cells
/// of two `u64` coordinates each, through `$kernel`, which maps the two
/// coordinates of eight even and eight odd cells to eight outputs; evaluates
/// to the outputs it leaves, fewer than eight.
///
/// Each output `i` reads cells `2i` (even) and `2i + 1` (odd): four `u64` per
/// pair, deinterleaved into one vector per coordinate of the even and of the
/// odd cells, and interleaved back on the store.
macro_rules! fold_blocks {
    ($input:expr, $out:expr, $kernel:expr) => {{
        let (input, out) = ($input, $out);
        debug_assert!(input.len() >= 2 * out.len());
        let blocks = out.len() / 8;
        let source = input.as_ptr().cast::<__m512i>();
        let target = out.as_mut_ptr().cast::<__m512i>();
        for block in 0..blocks {
            // SAFETY: block `block` reads cells `16 block .. 16 block + 16`,
            // below `2 * out.len() <= input.len()`, and writes outputs
            // `8 block .. 8 block + 8`, below `out.len()`. Both cell types are
            // `#[repr(transparent)]` over two `u64` coordinates, so each cell
            // is two consecutive `u64`.
            let [even, odd] = unsafe { load_pairs(source.add(4 * block)) };
            prefetch_ahead(source.wrapping_add(4 * block));
            let folded = $kernel(even, odd);
            // SAFETY: see the loads. Each stored cell is the canonical
            // residue the kernel's last step leaves, the invariant the cell
            // type holds.
            unsafe { store_cells(target.add(2 * block), folded) };
        }
        &mut out[8 * blocks..]
    }};
}

/// How far ahead of a block a fold asks for its input: the hardware
/// prefetcher alone keeps too few lines in flight to stream a table from
/// memory while the kernel computes.
const PREFETCH_BYTES: usize = 4096;

/// Asks for the 256 bytes of input [`PREFETCH_BYTES`] past `block`. A
/// prefetch hint cannot fault, so a hint past the table's end is harmless.
#[inline]
#[target_feature(enable = "avx512f")]
fn prefetch_ahead(block: *const __m512i) {
    let ahead = block.cast::<i8>().wrapping_add(PREFETCH_BYTES);
    for line in 0..4 {
        _mm_prefetch::<_MM_HINT_T0>(ahead.wrapping_add(64 * line));
    }
}

/// Eight cells of two `u64` coordinates from the 128 bytes at `source`, one
/// vector per coordinate.
///
/// # Safety
///
/// `source` must point to eight readable cells.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn load_cells(source: *const __m512i) -> [__m512i; 2] {
    let even_u64 = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
    let odd_u64 = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
    // SAFETY: the caller's contract.
    let [low, high] = [0, 1].map(|row| unsafe { _mm512_loadu_si512(source.add(row)) });
    [
        _mm512_permutex2var_epi64(low, even_u64, high),
        _mm512_permutex2var_epi64(low, odd_u64, high),
    ]
}

/// Stores eight cells, one vector per coordinate, as the 128 bytes at
/// `target`.
///
/// # Safety
///
/// `target` must point to eight writable cells.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn store_cells(target: *mut __m512i, [first, second]: [__m512i; 2]) {
    let first_half = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
    let second_half = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);
    // SAFETY: the caller's contract.
    unsafe {
        _mm512_storeu_si512(target, _mm512_permutex2var_epi64(first, first_half, second));
        _mm512_storeu_si512(
            target.add(1),
            _mm512_permutex2var_epi64(first, second_half, second),
        );
    }
}

/// Multiplies the leading multiple of eight cells of `x` by the kernel's
/// scalar through `$mul_add`, which maps eight cells `x` and eight addends
/// `e` to `r·x + e`: into `$out`, or added to it with `$add`. Evaluates to
/// the count of cells it writes.
macro_rules! scale_blocks {
    ($x:expr, $out:expr, $add:expr, $mul_add:expr) => {{
        let (x, out) = ($x, $out);
        let blocks = x.len().min(out.len()) / 8;
        let source = x.as_ptr().cast::<__m512i>();
        let target = out.as_mut_ptr().cast::<__m512i>();
        let zero = _mm512_setzero_si512();
        for block in 0..blocks {
            // SAFETY: block `block` reads and writes cells `8 block .. 8 block
            // + 8`, below both lengths; each cell is two `u64`.
            let (x, e) = unsafe {
                let e = if $add {
                    load_cells(target.add(2 * block))
                } else {
                    [zero; 2]
                };
                (load_cells(source.add(2 * block)), e)
            };
            let product = $mul_add(x, e);
            // SAFETY: as above; each stored cell is the canonical residue
            // the kernel leaves.
            unsafe { store_cells(target.add(2 * block), product) };
        }
        8 * blocks
    }};
}

/// `out[i] = r·x[i]`, or `out[i] += r·x[i]` with `ADD`, over the leading
/// multiple of eight cells of `x` and `out`; returns the count of cells it
/// writes.
///
/// # Safety
///
/// The host must run AVX-512F, AVX-512DQ and AVX-512IFMA.
#[target_feature(enable = "avx512f,avx512dq,avx512ifma")]
pub(super) unsafe fn fp128_scale<const ADD: bool>(
    challenge: &Challenge,
    x: &[Fp128],
    out: &mut [Fp128],
) -> usize {
    scale_blocks!(x, out, ADD, |x, e| fp128_mul_add8(challenge, x, e))
}

/// [`fp128_scale`] over `Ext2<Fp64>` cells.
///
/// # Safety
///
/// As for [`fp128_scale`].
#[target_feature(enable = "avx512f,avx512dq,avx512ifma")]
pub(super) unsafe fn ext2_fp64_scale<const ADD: bool>(
    matrix: &Ext2Fp64Matrix,
    x: &[Ext2Fp64],
    out: &mut [Ext2Fp64],
) -> usize {
    scale_blocks!(x, out, ADD, |x, e| ext2_fp64_mul_add8(matrix, x, e))
}

/// Eight pairs of cells of two `u64` coordinates from the sixteen cells at
/// `source`: `[even, odd]`, one vector per coordinate of the even cells
/// (`2i`) and of the odd cells (`2i + 1`).
///
/// # Safety
///
/// `source` must point to sixteen readable cells, 256 bytes.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn load_pairs(source: *const __m512i) -> [[__m512i; 2]; 2] {
    let even_u64 = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
    let odd_u64 = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
    // SAFETY: the caller's contract.
    let rows = [0, 1, 2, 3].map(|row| unsafe { _mm512_loadu_si512(source.add(row)) });
    let first01 = _mm512_permutex2var_epi64(rows[0], even_u64, rows[1]);
    let second01 = _mm512_permutex2var_epi64(rows[0], odd_u64, rows[1]);
    let first23 = _mm512_permutex2var_epi64(rows[2], even_u64, rows[3]);
    let second23 = _mm512_permutex2var_epi64(rows[2], odd_u64, rows[3]);
    [
        [
            _mm512_permutex2var_epi64(first01, even_u64, first23),
            _mm512_permutex2var_epi64(second01, even_u64, second23),
        ],
        [
            _mm512_permutex2var_epi64(first01, odd_u64, first23),
            _mm512_permutex2var_epi64(second01, odd_u64, second23),
        ],
    ]
}

/// Folds the leading multiple of eight pairs of `input` into `out` and
/// returns the outputs it leaves, fewer than eight.
///
/// # Safety
///
/// The host must run AVX-512F, AVX-512DQ and AVX-512IFMA, and `input` must
/// hold at least `2 * out.len()` cells.
#[target_feature(enable = "avx512f,avx512dq,avx512ifma")]
pub(super) unsafe fn fold_pairs<'a>(
    challenge: &Challenge,
    input: &[Fp128],
    out: &'a mut [Fp128],
) -> &'a mut [Fp128] {
    fold_blocks!(input, out, |even, odd| fp128_mul_add8(
        challenge,
        fp128_sub(odd, even),
        even
    ))
}

/// The fold matrix of an `Ext2<Fp64>` challenge `r = r0 + r1·u`:
/// `[[r0, NR·r1], [r1, r0]]` in the `[1, u]` basis, each canonical entry as
/// its low 52 and high 12 bits.
#[derive(Clone, Copy)]
pub(super) struct Ext2Fp64Matrix([[[u64; 2]; 2]; 2]);

impl Ext2Fp64Matrix {
    pub(super) fn new(matrix: [[u64; 2]; 2]) -> Self {
        Self(matrix.map(|row| row.map(|entry| [entry & M52 as u64, entry >> 52])))
    }
}

/// [`fold_pairs`] over `Ext2<Fp64>` cells.
///
/// # Safety
///
/// As for [`fold_pairs`].
#[target_feature(enable = "avx512f,avx512dq,avx512ifma")]
pub(super) unsafe fn fold_pairs_ext2_fp64<'a>(
    matrix: &Ext2Fp64Matrix,
    input: &[Ext2Fp64],
    out: &'a mut [Ext2Fp64],
) -> &'a mut [Ext2Fp64] {
    fold_blocks!(input, out, |even: [__m512i; 2], odd: [__m512i; 2]| {
        let d = [0, 1].map(|k| fp64_sub(odd[k], even[k]));
        ext2_fp64_mul_add8(matrix, d, even)
    })
}

/// `c` of the `Fp64` prime `p = 2^64 − c`.
const FP64_C: u64 = Prime64Offset59::C;

// The reduction's bounds need `c < 2^12`.
const _: () = assert!(FP64_C < 1 << 12);

/// Eight canonical `Ext2<Fp64>` multiply-adds `r·x + e`, each operand as its
/// two coordinates, for canonical `x` and `e`: with `M` the
/// [`Ext2Fp64Matrix`] of `r`, output coordinate `k` is
/// `e_k + M[k][0]·x_0 + M[k][1]·x_1 (mod p)`.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512ifma")]
fn ext2_fp64_mul_add8(matrix: &Ext2Fp64Matrix, x: [__m512i; 2], e: [__m512i; 2]) -> [__m512i; 2] {
    let [x0, x1] = x.map(|coordinate| fp64_limbs(coordinate));
    [0, 1].map(|k| {
        let [a, b] = matrix.0[k].map(|entry| entry.map(|limb| _mm512_set1_epi64(limb as i64)));
        let sum = fp64_sum_of_two_products(a, x0, b, x1);
        fp64_add(e[k], sum)
    })
}

/// `a·x + b·y (mod p)`, canonical, for canonical `a`, `b`, `x`, `y` given as
/// their low 52 and high 12 bits.
///
/// The columns of the radix-`2^52` schoolbook sum stay below `2^55`, and the
/// value `V = a·x + b·y < 2p² < 2^129`. After normalizing to limbs
/// `l0, l1 < 2^52` and `l2 < 2^26`, `2^64 ≡ c` gives
/// `V ≡ (l0 + (l1 mod 2^12)·2^52) + c·(l1 >> 12) + c·l2·2^40`: a 64-bit
/// word, a term below `2^46` and a term below `2^71`, whose bits from 64
/// fold once more by `c`.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512ifma")]
fn fp64_sum_of_two_products(
    a: [__m512i; 2],
    x: [__m512i; 2],
    b: [__m512i; 2],
    y: [__m512i; 2],
) -> __m512i {
    let lo = |acc, p, q| _mm512_madd52lo_epu64(acc, p, q);
    let hi = |acc, p, q| _mm512_madd52hi_epu64(acc, p, q);
    let zero = _mm512_setzero_si512();
    let m52 = _mm512_set1_epi64(M52);
    let c = _mm512_set1_epi64(FP64_C as i64);
    // `high·high < 2^24` has no high half.
    let col0 = lo(lo(zero, a[0], x[0]), b[0], y[0]);
    let col1 = lo(
        lo(
            lo(
                lo(hi(hi(zero, a[0], x[0]), b[0], y[0]), a[0], x[1]),
                a[1],
                x[0],
            ),
            b[0],
            y[1],
        ),
        b[1],
        y[0],
    );
    let col2 = lo(
        lo(
            hi(
                hi(hi(hi(zero, a[0], x[1]), a[1], x[0]), b[0], y[1]),
                b[1],
                y[0],
            ),
            a[1],
            x[1],
        ),
        b[1],
        y[1],
    );
    let col1 = _mm512_add_epi64(col1, _mm512_srli_epi64(col0, 52));
    let l0 = _mm512_and_si512(col0, m52);
    let l2 = _mm512_add_epi64(col2, _mm512_srli_epi64(col1, 52));
    let l1 = _mm512_and_si512(col1, m52);
    // word = l0 + (l1 mod 2^12)·2^52, exactly 64 bits.
    let word = _mm512_or_si512(l0, _mm512_slli_epi64(l1, 52));
    // Every product by `c` below stays under 2^52, so the low half of a
    // 52-bit multiply-add from zero is the whole product.
    let times_c = |x| lo(zero, c, x);
    let middle = times_c(_mm512_srli_epi64(l1, 12));
    let top = times_c(l2);
    let top_low = _mm512_slli_epi64(top, 40);
    let top_high = times_c(_mm512_srli_epi64(top, 24));
    // Sum the four terms; each carry out of 64 bits is 2^64 ≡ c.
    let s1 = _mm512_add_epi64(word, middle);
    let k1 = _mm512_cmplt_epu64_mask(s1, word);
    let s2 = _mm512_add_epi64(s1, top_low);
    let k2 = _mm512_cmplt_epu64_mask(s2, s1);
    let s3 = _mm512_add_epi64(s2, top_high);
    let k3 = _mm512_cmplt_epu64_mask(s3, s2);
    let folded = [k1, k2, k3]
        .into_iter()
        .fold(zero, |sum, carry| _mm512_mask_add_epi64(sum, carry, sum, c));
    // Adding at most 3c can carry once more.
    let s4 = _mm512_add_epi64(s3, folded);
    let k4 = _mm512_cmplt_epu64_mask(s4, s3);
    let s5 = _mm512_mask_add_epi64(s4, k4, s4, c);
    fp64_canonical(s5)
}

/// `x − y (mod p)`, canonical, for canonical `x` and `y`: where it
/// borrows, adding `p` is subtracting `c` modulo `2^64`.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512ifma")]
fn fp64_sub(x: __m512i, y: __m512i) -> __m512i {
    let difference = _mm512_sub_epi64(x, y);
    let borrow = _mm512_cmplt_epu64_mask(x, y);
    _mm512_mask_sub_epi64(
        difference,
        borrow,
        difference,
        _mm512_set1_epi64(FP64_C as i64),
    )
}

/// A 64-bit `x` as its low 52 and high 12 bits.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512ifma")]
fn fp64_limbs(x: __m512i) -> [__m512i; 2] {
    [
        _mm512_and_si512(x, _mm512_set1_epi64(M52)),
        _mm512_srli_epi64(x, 52),
    ]
}

/// `x mod p` for any 64-bit `x`: subtract `p` (add `c` modulo `2^64`)
/// where `x ≥ p`, which is where adding `c` carries.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512ifma")]
fn fp64_canonical(x: __m512i) -> __m512i {
    let reduced = _mm512_add_epi64(x, _mm512_set1_epi64(FP64_C as i64));
    _mm512_mask_mov_epi64(x, _mm512_cmplt_epu64_mask(reduced, x), reduced)
}

/// `x + y (mod p)`, canonical, for canonical `x` and `y`.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512ifma")]
fn fp64_add(x: __m512i, y: __m512i) -> __m512i {
    let sum = _mm512_add_epi64(x, y);
    // A carry out of 64 bits leaves sum = x + y − 2^64 < p − c, and adding c
    // gives x + y − p.
    let carried = _mm512_cmplt_epu64_mask(sum, x);
    let sum = _mm512_mask_add_epi64(sum, carried, sum, _mm512_set1_epi64(FP64_C as i64));
    fp64_canonical(sum)
}

/// Eight canonical multiply-adds `r·x + e`, for canonical `x` and `e`, each
/// operand as its low and high `u64` limbs.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512ifma")]
fn fp128_mul_add8(challenge: &Challenge, x: [__m512i; 2], e: [__m512i; 2]) -> [__m512i; 2] {
    let lo = |acc, a, b| _mm512_madd52lo_epu64(acc, a, b);
    let hi = |acc, a, b| _mm512_madd52hi_epu64(acc, a, b);
    let m52 = _mm512_set1_epi64(M52);
    let m24 = _mm512_set1_epi64(M24);
    let zero = _mm512_setzero_si512();
    let c = _mm512_set1_epi64(C as i64);

    // 1. Radix-2^52 limbs. 2. The columns of r·x + e.
    let [d0, d1, d2] = fp128_limbs(x);
    let [e0, e1, e2] = fp128_limbs(e);
    let [r0, r1, r2] = challenge.0.map(|limb| _mm512_set1_epi64(limb as i64));
    let c0 = lo(e0, d0, r0);
    let c1 = lo(lo(hi(e1, d0, r0), d0, r1), d1, r0);
    let c2 = lo(lo(lo(hi(hi(e2, d0, r1), d1, r0), d0, r2), d1, r1), d2, r0);
    let c3 = lo(lo(hi(hi(hi(zero, d0, r2), d1, r1), d2, r0), d1, r2), d2, r1);
    // `d2·r2 < 2^48` has no high half.
    let c4 = lo(hi(hi(zero, d1, r2), d2, r1), d2, r2);

    // 3. Normalize, then add c·high to low.
    let l0 = _mm512_and_si512(c0, m52);
    let c1 = _mm512_add_epi64(c1, _mm512_srli_epi64(c0, 52));
    let l1 = _mm512_and_si512(c1, m52);
    let c2 = _mm512_add_epi64(c2, _mm512_srli_epi64(c1, 52));
    let l2 = _mm512_and_si512(c2, m52);
    let c3 = _mm512_add_epi64(c3, _mm512_srli_epi64(c2, 52));
    let l3 = _mm512_and_si512(c3, m52);
    let l4 = _mm512_add_epi64(c4, _mm512_srli_epi64(c3, 52));
    let regroup = |below: __m512i, above: __m512i| {
        _mm512_or_si512(
            _mm512_srli_epi64(below, 24),
            _mm512_and_si512(_mm512_slli_epi64(above, 28), m52),
        )
    };
    let (h0, h1, h2) = (regroup(l2, l3), regroup(l3, l4), _mm512_srli_epi64(l4, 24));
    let w0 = lo(l0, c, h0);
    let w1 = lo(hi(l1, c, h0), c, h1);
    let w2 = lo(hi(_mm512_and_si512(l2, m24), c, h1), c, h2);
    let w3 = hi(zero, c, h2);
    let w1 = _mm512_add_epi64(w1, _mm512_srli_epi64(w0, 52));
    let w0 = _mm512_and_si512(w0, m52);
    let w2 = _mm512_add_epi64(w2, _mm512_srli_epi64(w1, 52));
    let w1 = _mm512_and_si512(w1, m52);

    // 4. Fold bits from 128 once more (`W >> 128 < 2^32`), then reduce.
    let high = _mm512_add_epi64(_mm512_srli_epi64(w2, 24), _mm512_slli_epi64(w3, 28));
    let x0 = lo(w0, c, high);
    let x1 = hi(w1, c, high);
    let x1 = _mm512_add_epi64(x1, _mm512_srli_epi64(x0, 52));
    let x0 = _mm512_and_si512(x0, m52);
    let x2 = _mm512_add_epi64(_mm512_and_si512(w2, m24), _mm512_srli_epi64(x1, 52));
    let x1 = _mm512_and_si512(x1, m52);
    let wrapped = _mm512_test_epi64_mask(_mm512_srli_epi64(x2, 24), m24);
    let low = _mm512_or_si512(x0, _mm512_slli_epi64(x1, 52));
    let high = _mm512_or_si512(_mm512_srli_epi64(x1, 12), _mm512_slli_epi64(x2, 40));
    // Where X ≥ 2^128, X − 2^128 < 2^63, so adding c cannot carry.
    let low = _mm512_mask_add_epi64(low, wrapped, low, c);
    // Where X ≥ p, X + c − 2^128: adding c carries out of both limbs.
    let reduced = _mm512_add_epi64(low, c);
    let at_least_p = _mm512_mask_cmpeq_epu64_mask(
        _mm512_cmplt_epu64_mask(reduced, low),
        high,
        _mm512_set1_epi64(-1),
    );
    [
        _mm512_mask_mov_epi64(low, at_least_p, reduced),
        _mm512_mask_mov_epi64(high, at_least_p, zero),
    ]
}

/// `x − y (mod p)`, canonical, for canonical `x` and `y` as their low and
/// high `u64` limbs: plus `p` (minus `c` modulo `2^128`) where it borrows.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512ifma")]
fn fp128_sub(x: [__m512i; 2], y: [__m512i; 2]) -> [__m512i; 2] {
    let one = _mm512_set1_epi64(1);
    let c = _mm512_set1_epi64(C as i64);
    let low = _mm512_sub_epi64(x[0], y[0]);
    let low_borrow = _mm512_cmplt_epu64_mask(x[0], y[0]);
    let high = _mm512_sub_epi64(x[1], y[1]);
    let borrow = _mm512_cmplt_epu64_mask(x[1], y[1])
        | _mm512_mask_cmpeq_epu64_mask(low_borrow, high, _mm512_setzero_si512());
    let high = _mm512_mask_sub_epi64(high, low_borrow, high, one);
    let lifted_low = _mm512_sub_epi64(low, c);
    let c_borrow = _mm512_cmplt_epu64_mask(low, c);
    let lifted_high = _mm512_mask_sub_epi64(high, c_borrow, high, one);
    [
        _mm512_mask_mov_epi64(low, borrow, lifted_low),
        _mm512_mask_mov_epi64(high, borrow, lifted_high),
    ]
}

/// A 128-bit value, as its low and high `u64` limbs, in radix-`2^52` limbs
/// `(52, 52, 24)` bits wide.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512ifma")]
fn fp128_limbs([low, high]: [__m512i; 2]) -> [__m512i; 3] {
    let m52 = _mm512_set1_epi64(M52);
    [
        _mm512_and_si512(low, m52),
        _mm512_and_si512(
            _mm512_or_si512(_mm512_srli_epi64(low, 52), _mm512_slli_epi64(high, 12)),
            m52,
        ),
        _mm512_srli_epi64(high, 40),
    ]
}

/// Blocks of eight pairs a sum accumulates in its 64-bit columns before it
/// moves them to its `u128` totals: each column grows by less than `6·2^52`
/// per block, so 256 blocks stay below `2^63`.
pub(super) const FLUSH_BLOCKS: usize = 256;

// `FLUSH_BLOCKS · 6·2^52 < 2^63`.
const _: () = assert!(FLUSH_BLOCKS * 6 < 1 << 11);

/// Adds each lane of `columns` to `totals`.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512ifma")]
fn flush<const N: usize>(columns: &[__m512i; N], totals: &mut [u128; N]) {
    for (column, total) in columns.iter().zip(totals) {
        let mut lanes = [0u64; 8];
        // SAFETY: `lanes` is 64 writable bytes.
        unsafe { _mm512_storeu_si512(lanes.as_mut_ptr().cast(), *column) };
        *total += lanes.iter().map(|&lane| u128::from(lane)).sum::<u128>();
    }
}

/// Adds `a·b` to the radix-`2^52` columns `acc`, for `a` and `b` in limbs
/// `(52, 52, 24)` bits wide: column `k` weighs `2^(52 k)`, and grows by at
/// most five halves, each below `2^52`.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512ifma")]
fn fp128_mac(acc: &mut [__m512i; 5], a: [__m512i; 3], b: [__m512i; 3]) {
    let lo = |acc, x, y| _mm512_madd52lo_epu64(acc, x, y);
    let hi = |acc, x, y| _mm512_madd52hi_epu64(acc, x, y);
    acc[0] = lo(acc[0], a[0], b[0]);
    acc[1] = lo(lo(hi(acc[1], a[0], b[0]), a[0], b[1]), a[1], b[0]);
    acc[2] = lo(
        lo(
            lo(hi(hi(acc[2], a[0], b[1]), a[1], b[0]), a[0], b[2]),
            a[1],
            b[1],
        ),
        a[2],
        b[0],
    );
    acc[3] = lo(
        lo(
            hi(hi(hi(acc[3], a[0], b[2]), a[1], b[1]), a[2], b[0]),
            a[1],
            b[2],
        ),
        a[2],
        b[1],
    );
    // `a[2]·b[2] < 2^48` has no high half.
    acc[4] = lo(hi(hi(acc[4], a[1], b[2]), a[2], b[1]), a[2], b[2]);
}

/// The pair sums of the leading multiple of eight pairs of `w` and `l`
/// over Fp128, as radix-`2^52` column totals: `Σ l0·w0`, `Σ Δl·Δw` and,
/// with `SQUARES`, `Σ w0²` and `Σ Δw²`, where pair `i` is cells `2i`, `2i + 1`
/// and `Δ` is `odd − even (mod p)`.
///
/// # Safety
///
/// The host must run AVX-512F, AVX-512DQ and AVX-512IFMA.
#[target_feature(enable = "avx512f,avx512dq,avx512ifma")]
pub(super) unsafe fn fp128_pair_sums<const SQUARES: bool>(
    w: &[Fp128],
    l: &[Fp128],
) -> [[u128; 5]; 4] {
    let blocks = w.len().min(l.len()) / 16;
    let (w, l) = (w.as_ptr().cast::<__m512i>(), l.as_ptr().cast::<__m512i>());
    let mut totals = [[0; 5]; 4];
    for start in (0..blocks).step_by(FLUSH_BLOCKS) {
        let mut acc = [[_mm512_setzero_si512(); 5]; 4];
        for block in start..blocks.min(start + FLUSH_BLOCKS) {
            // SAFETY: block `block` reads cells `16 block .. 16 block + 16`
            // of both tables, below their lengths; each cell is two `u64`.
            let [[w_even, w_odd], [l_even, l_odd]] =
                unsafe { [load_pairs(w.add(4 * block)), load_pairs(l.add(4 * block))] };
            let (w0, dw) = (fp128_limbs(w_even), fp128_limbs(fp128_sub(w_odd, w_even)));
            let dl = fp128_limbs(fp128_sub(l_odd, l_even));
            fp128_mac(&mut acc[0], fp128_limbs(l_even), w0);
            fp128_mac(&mut acc[1], dl, dw);
            if SQUARES {
                fp128_mac(&mut acc[2], w0, w0);
                fp128_mac(&mut acc[3], dw, dw);
            }
        }
        let sums = if SQUARES { 4 } else { 2 };
        for (acc, totals) in acc[..sums].iter().zip(&mut totals) {
            flush(acc, totals);
        }
    }
    totals
}

/// Adds `x·y` to the radix-`2^52` columns `acc`, for 64-bit `x` and `y` as
/// their low 52 and high 12 bits: column `k` weighs `2^(52 k)`, and grows by
/// at most three halves, each below `2^52`; the cross products of
/// [`ext2_fp64_mac`] add two such products, at most six halves.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512ifma")]
fn fp64_mac(acc: &mut [__m512i; 3], x: [__m512i; 2], y: [__m512i; 2]) {
    let lo = |acc, a, b| _mm512_madd52lo_epu64(acc, a, b);
    let hi = |acc, a, b| _mm512_madd52hi_epu64(acc, a, b);
    acc[0] = lo(acc[0], x[0], y[0]);
    acc[1] = lo(lo(hi(acc[1], x[0], y[0]), x[0], y[1]), x[1], y[0]);
    // `x[1]·y[1] < 2^24` has no high half.
    acc[2] = lo(hi(hi(acc[2], x[0], y[1]), x[1], y[0]), x[1], y[1]);
}

/// Adds the `Ext2<Fp64>` product `x·y` to `acc`, as the base products
/// `[x0·y0, x1·y1, x0·y1 + x1·y0]` of its coordinates; the product is
/// `x0·y0 + NR·x1·y1 + (x0·y1 + x1·y0)·u`.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512ifma")]
fn ext2_fp64_mac(acc: &mut [[__m512i; 3]; 3], x: [[__m512i; 2]; 2], y: [[__m512i; 2]; 2]) {
    fp64_mac(&mut acc[0], x[0], y[0]);
    fp64_mac(&mut acc[1], x[1], y[1]);
    fp64_mac(&mut acc[2], x[0], y[1]);
    fp64_mac(&mut acc[2], x[1], y[0]);
}

/// [`fp128_pair_sums`] over `Ext2<Fp64>`: each sum as the column totals of
/// its three base products (see [`ext2_fp64_mac`]).
///
/// # Safety
///
/// As for [`fp128_pair_sums`].
#[target_feature(enable = "avx512f,avx512dq,avx512ifma")]
pub(super) unsafe fn ext2_fp64_pair_sums<const SQUARES: bool>(
    w: &[Ext2Fp64],
    l: &[Ext2Fp64],
) -> [[[u128; 3]; 3]; 4] {
    let blocks = w.len().min(l.len()) / 16;
    let (w, l) = (w.as_ptr().cast::<__m512i>(), l.as_ptr().cast::<__m512i>());
    let mut totals = [[[0; 3]; 3]; 4];
    let limbs = |x: [__m512i; 2]| x.map(|coordinate| fp64_limbs(coordinate));
    let sub = |x: [__m512i; 2], y: [__m512i; 2]| [0, 1].map(|k| fp64_sub(x[k], y[k]));
    for start in (0..blocks).step_by(FLUSH_BLOCKS) {
        let mut acc = [[[_mm512_setzero_si512(); 3]; 3]; 4];
        for block in start..blocks.min(start + FLUSH_BLOCKS) {
            // SAFETY: as in `fp128_pair_sums`.
            let [[w_even, w_odd], [l_even, l_odd]] =
                unsafe { [load_pairs(w.add(4 * block)), load_pairs(l.add(4 * block))] };
            let (w0, dw) = (limbs(w_even), limbs(sub(w_odd, w_even)));
            ext2_fp64_mac(&mut acc[0], limbs(l_even), w0);
            ext2_fp64_mac(&mut acc[1], limbs(sub(l_odd, l_even)), dw);
            if SQUARES {
                ext2_fp64_mac(&mut acc[2], w0, w0);
                ext2_fp64_mac(&mut acc[3], dw, dw);
            }
        }
        let sums = if SQUARES { 4 } else { 2 };
        for (acc, totals) in acc[..sums].iter().zip(&mut totals) {
            for (acc, totals) in acc.iter().zip(totals) {
                flush(acc, totals);
            }
        }
    }
    totals
}
