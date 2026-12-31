//! The Fp128 pair fold on AVX-512IFMA: eight pairs per step in radix `2^52`.
//!
//! With `p = 2^128 − c` and every input canonical, one step computes
//! `even + r·(odd − even)` for eight lanes:
//!
//! 1. `d = odd − even (mod p)` on the 64-bit limbs, canonical.
//! 2. `d` and `even` split into radix-`2^52` limbs `(52, 52, 24)` bits wide.
//!    The schoolbook `r·d` adds `even` in its five columns: each column sums
//!    at most six 52-bit halves, below `2^55`, and the value
//!    `V = r·d + even < p² + p < 2^256`.
//! 3. Carries normalize the columns to 52-bit limbs `l0..l4`, `l4 < 2^48`.
//!    With `2^128 ≡ c`, `V ≡ low + c·high`, where `low` is bits `0..128` and
//!    `high < 2^128` bits `128..256`, regrouped into limbs `(52, 52, 24)`.
//!    The sum `W < 2^128 + c·2^128 < 2^160`.
//! 4. Folding `W`'s bits from 128 once more leaves `X < 2^128 + 2^63`. Where
//!    `X ≥ 2^128`, `X − 2^128 + c` is canonical; else one conditional
//!    subtraction of `p` makes `X` canonical.

use super::Fp128;
use core::arch::x86_64::*;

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
    debug_assert!(input.len() >= 2 * out.len());
    let blocks = out.len() / 8;
    // Each output pair of lanes `i` reads cells `2i` (even) and `2i + 1`
    // (odd), each two `u64` limbs: four `u64` per pair.
    let even_u64 = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
    let odd_u64 = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
    let first_half = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
    let second_half = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);
    let source = input.as_ptr().cast::<__m512i>();
    let target = out.as_mut_ptr().cast::<__m512i>();
    for block in 0..blocks {
        // SAFETY: block `block` reads cells `16 block .. 16 block + 16`, below
        // `2 * out.len() <= input.len()`, and writes outputs
        // `8 block .. 8 block + 8`, below `out.len()`. jolt's `Fp128` is
        // `#[repr(transparent)]` over `[u64; 2]`, the little-endian limbs
        // `[low, high]`, so each cell is two consecutive `u64`.
        let rows =
            [0, 1, 2, 3].map(|row| unsafe { _mm512_loadu_si512(source.add(4 * block + row)) });
        // Lows and highs of cells `even0 odd0 .. even3 odd3`, then of the
        // next four pairs.
        let low01 = _mm512_permutex2var_epi64(rows[0], even_u64, rows[1]);
        let high01 = _mm512_permutex2var_epi64(rows[0], odd_u64, rows[1]);
        let low23 = _mm512_permutex2var_epi64(rows[2], even_u64, rows[3]);
        let high23 = _mm512_permutex2var_epi64(rows[2], odd_u64, rows[3]);
        let even = [
            _mm512_permutex2var_epi64(low01, even_u64, low23),
            _mm512_permutex2var_epi64(high01, even_u64, high23),
        ];
        let odd = [
            _mm512_permutex2var_epi64(low01, odd_u64, low23),
            _mm512_permutex2var_epi64(high01, odd_u64, high23),
        ];
        let [low, high] = fold8(challenge, even, odd);
        // SAFETY: see the loads. Each stored lane pair is the canonical
        // residue below `p` that `fold8`'s last step leaves, the invariant
        // `Fp128` holds.
        unsafe {
            _mm512_storeu_si512(
                target.add(2 * block),
                _mm512_permutex2var_epi64(low, first_half, high),
            );
            _mm512_storeu_si512(
                target.add(2 * block + 1),
                _mm512_permutex2var_epi64(low, second_half, high),
            );
        }
    }
    &mut out[8 * blocks..]
}

/// Eight canonical folds `even + r·(odd − even)`, each operand as its low
/// and high `u64` limbs.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512ifma")]
fn fold8(challenge: &Challenge, even: [__m512i; 2], odd: [__m512i; 2]) -> [__m512i; 2] {
    let lo = |acc, a, b| _mm512_madd52lo_epu64(acc, a, b);
    let hi = |acc, a, b| _mm512_madd52hi_epu64(acc, a, b);
    let m52 = _mm512_set1_epi64(M52);
    let m24 = _mm512_set1_epi64(M24);
    let zero = _mm512_setzero_si512();
    let one = _mm512_set1_epi64(1);
    let c = _mm512_set1_epi64(C as i64);

    // 1. d = odd − even, plus p (minus c modulo 2^128) where it borrows.
    let d_low = _mm512_sub_epi64(odd[0], even[0]);
    let low_borrow = _mm512_cmplt_epu64_mask(odd[0], even[0]);
    let d_high = _mm512_sub_epi64(odd[1], even[1]);
    let borrow = _mm512_cmplt_epu64_mask(odd[1], even[1])
        | _mm512_mask_cmpeq_epu64_mask(low_borrow, d_high, zero);
    let d_high = _mm512_mask_sub_epi64(d_high, low_borrow, d_high, one);
    let lifted_low = _mm512_sub_epi64(d_low, c);
    let c_borrow = _mm512_cmplt_epu64_mask(d_low, c);
    let lifted_high = _mm512_mask_sub_epi64(d_high, c_borrow, d_high, one);
    let d_low = _mm512_mask_mov_epi64(d_low, borrow, lifted_low);
    let d_high = _mm512_mask_mov_epi64(d_high, borrow, lifted_high);

    // 2. Radix-2^52 limbs and the columns of r·d + even.
    let limbs = |low: __m512i, high: __m512i| {
        [
            _mm512_and_si512(low, m52),
            _mm512_and_si512(
                _mm512_or_si512(_mm512_srli_epi64(low, 52), _mm512_slli_epi64(high, 12)),
                m52,
            ),
            _mm512_srli_epi64(high, 40),
        ]
    };
    let [d0, d1, d2] = limbs(d_low, d_high);
    let [e0, e1, e2] = limbs(even[0], even[1]);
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
