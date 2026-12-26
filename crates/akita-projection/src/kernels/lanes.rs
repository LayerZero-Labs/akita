//! Eight `i32` lanes with wrapping arithmetic, tables of their signed sums,
//! and run-time AVX2 dispatch for the portable lane loops built on them.

pub(crate) type Lanes = [i32; 8];

#[inline(always)]
pub(crate) fn add(a: Lanes, b: Lanes) -> Lanes {
    core::array::from_fn(|i| a[i].wrapping_add(b[i]))
}

#[inline(always)]
pub(crate) fn sub(a: Lanes, b: Lanes) -> Lanes {
    core::array::from_fn(|i| a[i].wrapping_sub(b[i]))
}

/// Lane values that a table of signed sums holds.
pub(crate) trait SignedSum: Copy {
    fn plus(self, other: Self) -> Self;
    fn minus(self, other: Self) -> Self;
}

impl<const N: usize> SignedSum for [Lanes; N] {
    #[inline(always)]
    fn plus(self, other: Self) -> Self {
        core::array::from_fn(|i| add(self[i], other[i]))
    }

    #[inline(always)]
    fn minus(self, other: Self) -> Self {
        core::array::from_fn(|i| sub(self[i], other[i]))
    }
}

/// The base-3 digit of each coefficient of a selector byte, one per byte of
/// the result: `0` for `0`, `1` for `+1`, `2` for `-1`.
pub(crate) const SELECTOR_DIGITS: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut byte = 0usize;
    while byte < 256 {
        let mut j = 0;
        while j < 4 {
            let digit = match (byte >> (2 * j)) & 3 {
                1 => 1,
                2 => 2,
                _ => 0,
            };
            table[byte] |= digit << (8 * j);
            j += 1;
        }
        byte += 1;
    }
    table
};

/// Fill `table` with the signed sums of `inputs`, indexed by
/// [`SELECTOR_DIGITS`]: entry `Σ_t 3^t·d_t` holds `Σ_t s(d_t)·inputs[t]`
/// with `s(0) = 0`, `s(1) = 1`, `s(2) = -1`. Entry zero is left as is, zero
/// in a zeroed table.
#[inline(always)]
pub(crate) fn build_table<T: SignedSum>(table: &mut [T], inputs: &[T]) {
    let mut len = 1;
    for &input in inputs {
        let (lower, upper) = table.split_at_mut(len);
        let (plus, minus) = upper.split_at_mut(len);
        for ((&base, plus), minus) in lower.iter().zip(plus).zip(minus) {
            *plus = base.plus(input);
            *minus = base.minus(input);
        }
        len *= 3;
    }
}

/// Define `$name` to run `$body` with AVX2 enabled when the CPU has it.
macro_rules! with_avx2 {
    ($(#[$meta:meta])* $name:ident($($arg:ident: $ty:ty),*) $(-> $ret:ty)? $body:block) => {
        $(#[$meta])*
        fn $name($($arg: $ty),*) $(-> $ret)? {
            #[inline(always)]
            fn imp($($arg: $ty),*) $(-> $ret)? $body
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            {
                #[target_feature(enable = "avx2")]
                fn avx2($($arg: $ty),*) $(-> $ret)? {
                    imp($($arg),*)
                }
                if crate::kernels::Backend::Avx2.is_available() {
                    // SAFETY: AVX2 support was checked above.
                    return unsafe { avx2($($arg),*) };
                }
            }
            imp($($arg),*)
        }
    };
}
pub(crate) use with_avx2;
