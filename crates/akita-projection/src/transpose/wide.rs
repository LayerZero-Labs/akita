//! Carry-free slab evaluation of `Πᵀλ` over the production fields.
//!
//! Values are the field crate's wide accumulators: eight `i32` lanes holding
//! 16 data bits each (`Fp128x8i32` for Q128, two `Fp64x4i32` for `Ext2<Q64>`,
//! and one `Fp64x4i32` with four zero lanes for Q64). Lookup-table entries and
//! middle-layer values are signed sums of canonical lanes and are never
//! reduced; each output cell is reduced once. A layer-zero output is a signed
//! sum of at most `groups·c_0·c_1` canonical elements (`groups·c_0` for a
//! two-layer plan), and [`WideTables::new`] admits a plan only when that count
//! is at most `i32::MAX / u16::MAX`, so no lane leaves `(−2^31, 2^31)`.

use core::any::{Any, TypeId};
use jolt_field::{
    Ext2, Field, Fp128x8i32, Fp64x4i32, Prime128Offset6A23801F, Prime64Offset59, PseudoMersenne,
    Ring,
};

use crate::core::{Projection, TernaryCore, SELECTOR_BASE3_INDEX};

pub(super) type Lanes = [i32; 8];
type Q64Ext2 = Ext2<Prime64Offset59>;

/// Canonical elements a lane sum may hold before a lane can overflow.
const MAX_CANONICAL_TERMS: usize = (i32::MAX as usize) / (u16::MAX as usize);
/// Signed sums of the four coefficients of one selector byte.
const LUT_LEN: usize = 81;
type Lut = [Lanes; LUT_LEN];

/// Whether `F` has a wide-lane encoding.
fn supports<F: 'static>() -> bool {
    let field = TypeId::of::<F>();
    field == TypeId::of::<Prime128Offset6A23801F>()
        || field == TypeId::of::<Prime64Offset59>()
        || field == TypeId::of::<Q64Ext2>()
}

/// Lanes of a canonical element. `F` must satisfy [`supports`].
#[inline(always)]
fn encode<F: Field + 'static>(value: F) -> Lanes {
    let value = &value as &dyn Any;
    if let Some(&x) = value.downcast_ref::<Prime128Offset6A23801F>() {
        Fp128x8i32::from(x).0
    } else if let Some(&x) = value.downcast_ref::<Prime64Offset59>() {
        concat(Fp64x4i32::from(x).0, [0; 4])
    } else if let Some(x) = value.downcast_ref::<Q64Ext2>() {
        concat(Fp64x4i32::from(x.c0()).0, Fp64x4i32::from(x.c1()).0)
    } else {
        [0; 8]
    }
}

/// The element a lane sum represents. `F` must satisfy [`supports`].
#[inline(always)]
pub(super) fn decode<F: Field + 'static>(lanes: Lanes) -> F {
    let [a0, a1, a2, a3, b0, b1, b2, b3] = lanes;
    let mut value = F::zero();
    let slot = &mut value as &mut dyn Any;
    if let Some(slot) = slot.downcast_mut::<Prime128Offset6A23801F>() {
        *slot = decode_q128(lanes);
    } else if let Some(slot) = slot.downcast_mut::<Prime64Offset59>() {
        *slot = decode_q64([a0, a1, a2, a3]);
    } else if let Some(slot) = slot.downcast_mut::<Q64Ext2>() {
        *slot = Q64Ext2::new(decode_q64([a0, a1, a2, a3]), decode_q64([b0, b1, b2, b3]));
    }
    value
}

/// `Σ_i lanes[i]·2^{16i} mod q` for lanes in `(−2^31, 2^31)`.
#[inline(always)]
fn decode_q128(lanes: Lanes) -> Prime128Offset6A23801F {
    const OFFSET: u128 = <Prime128Offset6A23801F as PseudoMersenne>::OFFSET;
    // Pairs of lanes give four signed limbs of radix 2^32, each below 2^48 in
    // magnitude, so every carry stays below 2^17 in magnitude.
    let mut low = 0u128;
    let mut carry = 0i64;
    for (j, pair) in lanes.chunks_exact(2).enumerate() {
        let limb = i64::from(pair[0]) + (i64::from(pair[1]) << 16) + carry;
        low |= u128::from(limb as u32) << (32 * j);
        carry = limb >> 32;
    }
    // The value is `low + carry·2^128`, and `2^128 ≡ OFFSET`. Adding the
    // signed `adjust` wraps exactly when the true sum leaves `[0, 2^128)`.
    let adjust = i128::from(carry) * OFFSET as i128;
    let negative = adjust < 0;
    let (sum, carried) = low.overflowing_add(adjust as u128);
    let wrapped = carried != negative;
    let delta = if negative {
        OFFSET.wrapping_neg()
    } else {
        OFFSET
    };
    let folded = sum.wrapping_add(if wrapped { delta } else { 0 });
    Prime128Offset6A23801F::from_u128(folded)
}

/// `Σ_i lanes[i]·2^{16i} mod p` for lanes in `(−2^31, 2^31)`.
#[inline(always)]
fn decode_q64(lanes: [i32; 4]) -> Prime64Offset59 {
    const OFFSET: i128 = <Prime64Offset59 as PseudoMersenne>::OFFSET as i128;
    let value = lanes
        .iter()
        .enumerate()
        .map(|(i, &lane)| i128::from(lane) << (16 * i))
        .sum::<i128>();
    // `|value| < 2^79`, so `value = high·2^64 + low` with `|high| < 2^15`, and
    // `2^64 ≡ OFFSET`.
    let folded = i128::from(value as u64) + (value >> 64) * OFFSET;
    let canonical = if folded < 0 {
        folded + i128::from(u64::MAX) + 1 - OFFSET
    } else {
        folded
    };
    Prime64Offset59::from_u128(canonical as u128)
}

#[inline(always)]
fn concat(low: [i32; 4], high: [i32; 4]) -> Lanes {
    [
        low[0], low[1], low[2], low[3], high[0], high[1], high[2], high[3],
    ]
}

#[inline(always)]
fn add(a: Lanes, b: Lanes) -> Lanes {
    core::array::from_fn(|i| a[i].wrapping_add(b[i]))
}

#[inline(always)]
fn sub(a: Lanes, b: Lanes) -> Lanes {
    core::array::from_fn(|i| a[i].wrapping_sub(b[i]))
}

/// Fill `lut` with the signed sums of up to four `weights`, indexed like
/// [`SELECTOR_BASE3_INDEX`]: coefficient `j` contributes `(c_j + 1)·3^j`.
#[inline(always)]
fn build_lut(lut: &mut Lut, weights: &[Lanes]) {
    let weight = |j: usize| weights.get(j).copied().unwrap_or([0; 8]);
    let [w0, w1, w2, w3] = [weight(0), weight(1), weight(2), weight(3)];
    let signed = |c: usize, w: Lanes| match c {
        0 => sub([0; 8], w),
        1 => [0; 8],
        _ => w,
    };
    // Entry `i + 9·j` is `low[i] + high[j]`, where `low` sums the first two
    // weights and `high` the last two.
    let low: [Lanes; 9] = core::array::from_fn(|i| add(signed(i % 3, w0), signed(i / 3, w1)));
    for (j, entries) in lut.chunks_exact_mut(9).enumerate() {
        let high = add(signed(j % 3, w2), signed(j / 3, w3));
        for (entry, &low) in entries.iter_mut().zip(&low) {
            *entry = add(low, high);
        }
    }
}

/// Run `$body` with AVX2 enabled when the CPU has it.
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

/// `ψ[g][o] = Σ_a C_0[g, o, 0, a]·eq[a]` for a layer-zero `core`, or `None`
/// when `F` has no lane encoding or the radix could overflow a lane.
pub(super) fn contract_rows<F: Field + 'static>(core: &TernaryCore, eq: &[F]) -> Option<Vec<F>> {
    if !supports::<F>() || core.radix > MAX_CANONICAL_TERMS || eq.len() != core.radix {
        return None;
    }
    let eq: Vec<Lanes> = eq.iter().map(|&value| encode(value)).collect();
    let blocks = core.output_blocks();
    let mut psi = vec![F::zero(); core.groups * core.c_out];
    for (row, bytes) in core.bytes.chunks_exact(core.radix).enumerate() {
        let (group, block) = (row / blocks, row % blocks);
        let outputs = &mut psi[group * core.c_out..][..core.c_out];
        for (j, out) in outputs.iter_mut().skip(4 * block).take(4).enumerate() {
            *out = decode(signed_sum(bytes, j, &eq));
        }
    }
    Some(psi)
}

/// `D[g][o][a] = Σ_i C[g, o, i, a]·psi[g][i]` for every output and address of
/// `core`, or `None` when `F` has no lane encoding or `c_in` could overflow a
/// lane.
pub(super) fn forward_columns<F: Field + 'static>(core: &TernaryCore, psi: &[F]) -> Option<Vec<F>> {
    if !supports::<F>() || core.c_in > MAX_CANONICAL_TERMS || psi.len() != core.groups * core.c_in {
        return None;
    }
    let radix = core.radix;
    let blocks = core.output_blocks();
    let inputs: Vec<[Lanes; 3]> = psi
        .iter()
        .map(|&value| {
            let value = encode(value);
            [sub([0; 8], value), [0; 8], value]
        })
        .collect();
    let mut columns = vec![[0; 8]; core.groups * core.c_out * radix];
    for (row, bytes) in core.bytes.chunks_exact(core.c_in * radix).enumerate() {
        let (group, block) = (row / blocks, row % blocks);
        let outputs = (core.c_out - 4 * block).min(4);
        let dst = &mut columns[(group * core.c_out + 4 * block) * radix..][..outputs * radix];
        forward_block(bytes, &inputs[group * core.c_in..][..core.c_in], radix, dst);
    }
    Some(columns.into_iter().map(decode).collect())
}

/// The four signed coefficients of every selector byte.
const SELECTOR_SIGNS: [[i32; 4]; 256] = {
    let mut table = [[0; 4]; 256];
    let mut byte = 0;
    while byte < 256 {
        let mut j = 0;
        while j < 4 {
            table[byte][j] = crate::core::selector_coefficient(byte as u8, j) as i32;
            j += 1;
        }
        byte += 1;
    }
    table
};

/// `1 + c_j` for the four coefficients `c_j` of every selector byte: the
/// index of `c_j·x` in `[−x, 0, x]`.
const SELECTOR_SIGN_INDICES: [[u8; 4]; 256] = {
    let mut table = [[0; 4]; 256];
    let mut byte = 0;
    while byte < 256 {
        let mut j = 0;
        while j < 4 {
            table[byte][j] = (SELECTOR_SIGNS[byte][j] + 1) as u8;
            j += 1;
        }
        byte += 1;
    }
    table
};

with_avx2! {
/// `dst[j·radix + a] = Σ_i c_j(bytes[i·radix + a])·x_i` for the up to four
/// outputs of one selector block, with `inputs[i] = [−x_i, 0, x_i]`.
forward_block(bytes: &[u8], inputs: &[[Lanes; 3]], radix: usize, dst: &mut [Lanes]) {
    for (j, dst) in dst.chunks_exact_mut(radix).enumerate() {
        for (address, slot) in dst.iter_mut().enumerate() {
            let mut sum = [0; 8];
            for (input, signed) in inputs.iter().enumerate() {
                let byte = bytes[input * radix + address];
                let sign = SELECTOR_SIGN_INDICES[usize::from(byte)][j];
                // SAFETY: every sign index is at most 2.
                sum = add(sum, unsafe { *signed.get_unchecked(usize::from(sign)) });
            }
            *slot = sum;
        }
    }
}
}

with_avx2! {
/// `Σ_a c_j(bytes[a])·values[a]`.
signed_sum(bytes: &[u8], j: usize, values: &[Lanes]) -> Lanes {
    let mut sum = [0; 8];
    for (&byte, &value) in bytes.iter().zip(values) {
        let sign = SELECTOR_SIGNS[usize::from(byte)][j];
        sum = add(sum, core::array::from_fn(|i| value[i] * sign));
    }
    sum
}
}

/// Largest layer-zero radix evaluated by direct signed sums. Above it a fiber
/// has enough cells to repay its 81-entry lookup tables.
const DIRECT_MAX_RADIX: usize = 128;

/// Encoded top contraction and selector indices shared by slab workers.
pub(super) struct WideTables {
    /// Three layers: `w_2[a_2][group][c_1]`. Two layers: `w_1[a_1][group][c_0]`.
    top: Vec<Lanes>,
    /// Base-3 index of every middle-layer selector byte (three layers only).
    middle_indices: Vec<u8>,
    /// Small layer-zero radix: the nonzero rows of each layer-zero column.
    columns: Option<Columns>,
}

/// Rows `group·c_0 + c_0` with a nonzero layer-zero coefficient, per address.
struct Columns {
    /// Number of rows, `groups·c_0`; every entry of `rows` is below it.
    width: usize,
    /// Address `a` owns `rows[starts[a]..starts[a + 1]]`, its `+1` rows first.
    starts: Vec<u32>,
    /// Number of `+1` rows of each address.
    positives: Vec<u16>,
    rows: Vec<u16>,
}

impl Columns {
    fn new(core: &TernaryCore) -> Option<Self> {
        let (outputs, radix) = (core.c_out, core.radix);
        let blocks = outputs.div_ceil(4);
        let mut starts = Vec::with_capacity(radix + 1);
        let mut positives = Vec::with_capacity(radix);
        let mut rows = Vec::new();
        let mut negatives = Vec::new();
        starts.push(0);
        for address in 0..radix {
            negatives.clear();
            let before = rows.len();
            for group in 0..core.groups {
                for output in 0..outputs {
                    let byte = core.bytes[(group * blocks + output / 4) * radix + address];
                    let row = u16::try_from(group * outputs + output).ok()?;
                    match crate::core::selector_coefficient(byte, output % 4) {
                        1 => rows.push(row),
                        -1 => negatives.push(row),
                        _ => {}
                    }
                }
            }
            positives.push(u16::try_from(rows.len() - before).ok()?);
            rows.extend_from_slice(&negatives);
            starts.push(u32::try_from(rows.len()).ok()?);
        }
        Some(Self {
            width: core.groups * outputs,
            starts,
            positives,
            rows,
        })
    }
}

impl WideTables {
    /// Encode the top contraction `[group][input][address]` of `projection`,
    /// or `None` when `F` has no wide encoding or the plan's layer-zero sums
    /// could leave the lane range.
    pub(super) fn new<F: Field + 'static>(projection: &Projection, top: &[F]) -> Option<Self> {
        let cores = projection.cores();
        let layer0 = cores.first()?;
        let terms = match cores {
            [_, _] => layer0.groups * layer0.c_out,
            [_, middle, _] => layer0.groups * layer0.c_out * middle.c_out,
            _ => return None,
        };
        if !supports::<F>() || terms > MAX_CANONICAL_TERMS {
            return None;
        }
        let top_core = cores.last()?;
        let (inputs, radix) = (top_core.c_in, top_core.radix);
        let mut encoded = vec![[0; 8]; top.len()];
        for (index, &value) in top.iter().enumerate() {
            let (group_input, address) = (index / radix, index % radix);
            encoded[address * top_core.groups * inputs + group_input] = encode(value);
        }
        let middle_indices = match cores {
            [_, middle, _] => middle
                .bytes
                .iter()
                .map(|&byte| SELECTOR_BASE3_INDEX[usize::from(byte)])
                .collect(),
            _ => Vec::new(),
        };
        let columns = if layer0.radix <= DIRECT_MAX_RADIX {
            Some(Columns::new(layer0)?)
        } else {
            None
        };
        Some(Self {
            top: encoded,
            middle_indices,
            columns,
        })
    }
}

/// One worker's middle-layer slice, lookup tables and cell accumulators.
#[derive(Default)]
pub(super) struct WideScratch {
    /// Three layers: the top address whose fiber weights `fibers` holds.
    cached_top: Option<usize>,
    /// `w_1[a_1][group][c_0]` for `cached_top`.
    fibers: Vec<Lanes>,
    luts: Vec<Lut>,
    acc: Vec<Lanes>,
}

impl WideScratch {
    /// Write or add `(Πᵀλ)` at cells `a_0 ∈ first..first + out.len()` of `fiber`.
    pub(super) fn fiber<F: Field + 'static, const ADD: bool>(
        &mut self,
        cores: &[TernaryCore],
        tables: &WideTables,
        l0_indices: &[u8],
        fiber: usize,
        first: usize,
        out: &mut [F],
    ) {
        let rows = cores[0].groups * cores[0].c_out;
        let r1 = cores[1].radix;
        let a1 = fiber % r1;
        let weights = if cores.len() == 2 {
            &tables.top[a1 * rows..][..rows]
        } else {
            let a2 = fiber / r1;
            if self.cached_top != Some(a2) {
                let middle = &cores[1];
                let top_inputs = middle.groups * middle.c_out;
                self.fibers.resize(r1 * rows, [0; 8]);
                middle_slice(
                    middle,
                    &tables.middle_indices,
                    &tables.top[a2 * top_inputs..][..top_inputs],
                    &mut self.luts,
                    &mut self.fibers,
                );
                self.cached_top = Some(a2);
            }
            &self.fibers[a1 * rows..][..rows]
        };
        let store = |out: &mut [F], acc: &[Lanes]| {
            for (slot, &lanes) in out.iter_mut().zip(acc) {
                let value = decode::<F>(lanes);
                if ADD {
                    *slot += value;
                } else {
                    *slot = value;
                }
            }
        };
        self.acc.resize(out.len(), [0; 8]);
        let acc = &mut self.acc[..out.len()];
        if let Some(columns) = &tables.columns {
            direct_cells(columns, weights, first, acc);
        } else {
            lut_cells(&cores[0], l0_indices, weights, &mut self.luts, first, acc);
        }
        store(out, acc);
    }
}

with_avx2! {
/// `w_1[a_1][group][c_0] = Σ_{c_1} C_1[group, c_1, c_0, a_1]·w_2[group][c_1]`
/// for every `a_1`, from the encoded `w_2` of one top address.
middle_slice(core: &TernaryCore, indices: &[u8], top: &[Lanes], luts: &mut Vec<Lut>, fibers: &mut [Lanes]) {
    let (outputs, inputs, radix) = (core.c_out, core.c_in, core.radix);
    let blocks = outputs.div_ceil(4);
    let rows = core.groups * inputs;
    luts.resize(blocks, [[0; 8]; LUT_LEN]);
    assert!(radix % 4 == 0 && indices.len() >= core.groups * blocks * inputs * radix);
    assert!(fibers.len() >= radix * rows && top.len() >= core.groups * outputs);
    for (group, weights) in top.chunks_exact(outputs).enumerate() {
        for (lut, block) in luts.iter_mut().zip(weights.chunks(4)) {
            build_lut(lut, block);
        }
        let group_indices = group * blocks * inputs * radix;
        for input in 0..inputs {
            let row = group * inputs + input;
            // Radices are powers of two of at least 8, so addresses come in
            // whole quads.
            for quad in 0..radix / 4 {
                let mut sums = [[0; 8]; 4];
                for (block, lut) in luts.iter().enumerate() {
                    let offset = group_indices + (block * inputs + input) * radix + 4 * quad;
                    // SAFETY: the assertions above bound the four bytes at
                    // `offset`, and `indices` holds `SELECTOR_BASE3_INDEX`
                    // values, all below `LUT_LEN`.
                    unsafe {
                        let quad = indices.as_ptr().add(offset).cast::<[u8; 4]>().read_unaligned();
                        for (sum, index) in sums.iter_mut().zip(quad) {
                            *sum = add(*sum, *lut.get_unchecked(usize::from(index)));
                        }
                    }
                }
                for (j, sum) in sums.into_iter().enumerate() {
                    fibers[(4 * quad + j) * rows + row] = sum;
                }
            }
        }
    }
}
}

with_avx2! {
/// `acc[i] = Σ_{group, c_0} C_0[group, c_0, first + i]·weights[group][c_0]`
/// through one group's lookup tables at a time, which stay in L1 while the
/// accumulators stream past.
lut_cells(core: &TernaryCore, indices: &[u8], weights: &[Lanes], luts: &mut Vec<Lut>, first: usize, acc: &mut [Lanes]) {
    let radix = core.radix;
    let blocks = core.c_out.div_ceil(4);
    assert!(first + acc.len() <= radix && weights.len() == core.groups * core.c_out);
    assert!(indices.len() >= core.groups * blocks * radix);
    luts.resize(blocks, [[0; 8]; LUT_LEN]);
    acc.fill([0; 8]);
    for (group, weights) in weights.chunks_exact(core.c_out).enumerate() {
        for (lut, block) in luts.iter_mut().zip(weights.chunks(4)) {
            build_lut(lut, block);
        }
        let group_indices = group * blocks * radix + first;
        let (quads, tail) = acc.as_chunks_mut::<4>();
        for (quad, sums) in quads.iter_mut().enumerate() {
            let mut local = *sums;
            for (block, lut) in luts.iter().enumerate() {
                let offset = group_indices + block * radix + 4 * quad;
                // SAFETY: `first + acc.len() <= radix` keeps the four bytes
                // inside the block's row, and `indices` holds
                // `SELECTOR_BASE3_INDEX` values, all below `LUT_LEN`.
                unsafe {
                    let row = indices.as_ptr().add(offset).cast::<[u8; 4]>().read_unaligned();
                    for (sum, index) in local.iter_mut().zip(row) {
                        *sum = add(*sum, *lut.get_unchecked(usize::from(index)));
                    }
                }
            }
            *sums = local;
        }
        let start = 4 * quads.len();
        for (cell, sum) in tail.iter_mut().enumerate() {
            let mut local = *sum;
            for (block, lut) in luts.iter().enumerate() {
                let index = indices[group_indices + block * radix + start + cell];
                local = add(local, lut[usize::from(index)]);
            }
            *sum = local;
        }
    }
}
}

with_avx2! {
/// `acc[i] = Σ_rows C_0[row, first + i]·weights[row]` by direct signed sums.
direct_cells(columns: &Columns, weights: &[Lanes], first: usize, acc: &mut [Lanes]) {
    assert_eq!(weights.len(), columns.width);
    for (cell, sum) in acc.iter_mut().enumerate() {
        let address = first + cell;
        let (start, end) = (columns.starts[address] as usize, columns.starts[address + 1] as usize);
        let (positive, negative) = columns.rows[start..end].split_at(usize::from(columns.positives[address]));
        let mut local = [0; 8];
        // SAFETY: every row index is below `columns.width`, the length of
        // `weights` asserted above.
        unsafe {
            for &row in positive {
                local = add(local, *weights.get_unchecked(usize::from(row)));
            }
            for &row in negative {
                local = sub(local, *weights.get_unchecked(usize::from(row)));
            }
        }
        *sum = local;
    }
}
}
