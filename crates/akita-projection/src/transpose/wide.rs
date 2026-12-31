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
use std::sync::Arc;

use crate::core::{Projection, TernaryCore};
use crate::kernels::lanes::{
    add, build_table, sub, with_avx2, Base3Indices, Lanes, SELECTOR_DIGITS, SELECTOR_SIGNS,
};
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

/// `out[i] = decode(acc[i])`, or `out[i] += decode(acc[i])` with `ADD`, four
/// cells at a time in AVX2 for Q128.
pub(super) fn store<F: Field + 'static, const ADD: bool>(acc: &[Lanes], out: &mut [F]) {
    let len = acc.len().min(out.len());
    let (acc, out) = (&acc[..len], &mut out[..len]);
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if TypeId::of::<F>() == TypeId::of::<Prime128Offset6A23801F>()
        && crate::kernels::Backend::Avx2.is_available()
    {
        // SAFETY: the type check proves `F` is `Prime128Offset6A23801F`; the
        // slice keeps its length and is borrowed only for this call.
        let out = unsafe {
            std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<Prime128Offset6A23801F>(), len)
        };
        // SAFETY: AVX2 support was checked above.
        unsafe { store_q128_avx2::<ADD>(acc, out) };
        return;
    }
    for (slot, &lanes) in out.iter_mut().zip(acc) {
        let value = decode::<F>(lanes);
        if ADD {
            *slot += value;
        } else {
            *slot = value;
        }
    }
}

/// [`store`] for Q128 with AVX2, on slices of one length.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
fn store_q128_avx2<const ADD: bool>(acc: &[Lanes], out: &mut [Prime128Offset6A23801F]) {
    const OFFSET: i64 = <Prime128Offset6A23801F as PseudoMersenne>::OFFSET as i64;
    let (cells, tail) = acc.as_chunks::<4>();
    let (slots, tail_slots) = out.as_chunks_mut::<4>();
    for (cells, slots) in cells.iter().zip(slots) {
        let values = crate::kernels::lanes::avx2::reduce_lanes_q128_x4(cells, OFFSET);
        for (slot, value) in slots.iter_mut().zip(values) {
            let value = Prime128Offset6A23801F::from_u128(value);
            if ADD {
                *slot += value;
            } else {
                *slot = value;
            }
        }
    }
    for (slot, &lanes) in tail_slots.iter_mut().zip(tail) {
        let value = decode_q128(lanes);
        if ADD {
            *slot += value;
        } else {
            *slot = value;
        }
    }
}

/// `Σ_i lanes[i]·2^{16i} mod q` for lanes in `(−2^31, 2^31)`: the contract
/// of `Unreduced::reduce_wide`, which carries sixteen bits at a time and
/// measured slower than these two carries over 32-bit limbs (PR #568).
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

/// `Σ_i lanes[i]·2^{16i} mod p` for lanes in `(−2^31, 2^31)`: the contract
/// of `Unreduced::reduce_wide`, which reduces the `i128` sum generically and
/// measured slower than this one fold of `2^64 ≡ OFFSET` (PR #568).
#[inline(always)]
fn decode_q64(lanes: [i32; 4]) -> Prime64Offset59 {
    const OFFSET: i128 = <Prime64Offset59 as PseudoMersenne>::OFFSET as i128;
    let value = lanes
        .iter()
        .enumerate()
        .map(|(i, &lane)| i128::from(lane) << (16 * i))
        .sum::<i128>();
    // `|value| < 2^80`, so `value = high·2^64 + low` with `|high| ≤ 2^15`, and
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

/// Layer-zero coefficients per lookup: a five-coefficient table of 243
/// entries takes 9 lookups per group of 43 outputs, where a four-coefficient
/// one takes 11.
const LAYER0_DIGITS: usize = 5;
/// Signed sums of five coefficients.
const LAYER0_LUT_LEN: usize = 243;
type Layer0Lut = [Lanes; LAYER0_LUT_LEN];

/// Fill `lut` with the signed sums of up to five `weights`, indexed like
/// [`Layer0Indices`]: coefficient `j` contributes `(c_j + 1)·3^j`.
#[inline(always)]
fn build_layer0_lut(lut: &mut Layer0Lut, weights: &[Lanes]) {
    let weight = |j: usize| weights.get(j).copied().unwrap_or([0; 8]);
    let signed = |c: usize, w: Lanes| match c {
        0 => sub([0; 8], w),
        1 => [0; 8],
        _ => w,
    };
    // Entry `i + 27·j` is `low[i] + high[j]`, where `low` sums the first
    // three weights and `high` the last two.
    let [w0, w1, w2, w3, w4] = core::array::from_fn(weight);
    let low: [Lanes; 27] = core::array::from_fn(|i| {
        add(
            add(signed(i % 3, w0), signed(i / 3 % 3, w1)),
            signed(i / 9, w2),
        )
    });
    for (j, entries) in lut.chunks_exact_mut(27).enumerate() {
        let high = add(signed(j % 3, w3), signed(j / 3, w4));
        for (entry, &low) in entries.iter_mut().zip(&low) {
            *entry = add(low, high);
        }
    }
}

/// The base-3 index of every run of [`LAYER0_DIGITS`] coefficients of a
/// layer-zero core, as the byte offset of its entry in a [`Layer0Lut`] (the
/// index times 32), laid out `[group][block][address]`: a lookup is one
/// load of the offset and one of the entry. Every offset is below
/// `size_of::<Layer0Lut>()` and a multiple of 32: only [`Self::new`] builds
/// them, so a table may be read at them unchecked. An output past `c_0`
/// reads coefficient zero.
struct Layer0Indices {
    offsets: Vec<u16>,
    blocks: usize,
}

impl Layer0Indices {
    fn new(core: &TernaryCore) -> Self {
        let (outputs, radix) = (core.c_out, core.radix);
        let (bytes_blocks, blocks) = (outputs.div_ceil(4), outputs.div_ceil(LAYER0_DIGITS));
        let mut offsets = vec![0u16; core.groups * blocks * radix];
        for (row, slots) in offsets.chunks_exact_mut(radix).enumerate() {
            let (group, block) = (row / blocks, row % blocks);
            for (address, slot) in slots.iter_mut().enumerate() {
                let mut index = 0u16;
                for output in (block * LAYER0_DIGITS..(block + 1) * LAYER0_DIGITS).rev() {
                    let coefficient = if output < outputs {
                        let byte =
                            core.bytes[(group * bytes_blocks + output / 4) * radix + address];
                        crate::core::selector_coefficient(byte, output % 4)
                    } else {
                        0
                    };
                    index = 3 * index + u16::from((coefficient + 1).unsigned_abs());
                }
                // At most 242·32 = 7,744.
                *slot = index * size_of::<Lanes>() as u16;
            }
        }
        Self { offsets, blocks }
    }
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

/// Inputs per forward table.
const FORWARD_INPUTS: usize = 3;

/// The signed sums of [`FORWARD_INPUTS`] consecutive inputs, indexed by
/// their [`SELECTOR_DIGITS`]; entries past `3^3` stay zero, so a five-bit
/// index needs no bounds check, and tables of 32 entries spread over the
/// cache sets.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct ForwardTable([[Lanes; 1]; 32]);

/// `D[g][o][a] = Σ_i C[g, o, i, a]·psi[g][i]` for every output and address of
/// `core`, or `None` when `F` has no lane encoding or `c_in` could overflow a
/// lane. Each group's inputs go into tables of [`FORWARD_INPUTS`] at a time,
/// so one lookup per output adds three signed inputs.
pub(super) fn forward_columns<F: Field + 'static>(core: &TernaryCore, psi: &[F]) -> Option<Vec<F>> {
    if !supports::<F>() || core.c_in > MAX_CANONICAL_TERMS || psi.len() != core.groups * core.c_in {
        return None;
    }
    let radix = core.radix;
    let blocks = core.output_blocks();
    let row = core.c_in * radix;
    let mut columns = vec![[0; 8]; core.groups * core.c_out * radix];
    let group_columns = |(group, columns): (usize, &mut [Lanes])| {
        let tables: Vec<ForwardTable> = psi[group * core.c_in..][..core.c_in]
            .chunks(FORWARD_INPUTS)
            .map(|inputs| {
                let inputs: Vec<[Lanes; 1]> = inputs.iter().map(|&x| [encode(x)]).collect();
                let mut table = ForwardTable([[[0; 8]]; 32]);
                build_table(&mut table.0, &inputs);
                table
            })
            .collect();
        for (block, dst) in columns.chunks_mut(4 * radix).enumerate() {
            let bytes = &core.bytes[(group * blocks + block) * row..][..row];
            forward_block(bytes, &tables, radix, dst);
        }
    };
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        columns
            .par_chunks_mut(core.c_out * radix)
            .enumerate()
            .for_each(group_columns);
    }
    #[cfg(not(feature = "parallel"))]
    columns
        .chunks_mut(core.c_out * radix)
        .enumerate()
        .for_each(group_columns);
    let mut out = vec![F::zero(); columns.len()];
    store::<F, false>(&columns, &mut out);
    Some(out)
}

with_avx2! {
/// `dst[j·radix + a] = Σ_i c_j(bytes[i·radix + a])·x_i` for the up to four
/// outputs of one selector block, with `tables[u]` the signed sums of inputs
/// `3u..3u + 3`.
forward_block(bytes: &[u8], tables: &[ForwardTable], radix: usize, dst: &mut [Lanes]) {
    let inputs = bytes.len() / radix;
    for address in 0..radix {
        let mut sums = [[0; 8]; 4];
        for (u, table) in tables.iter().enumerate() {
            let mut index = 0;
            for input in (FORWARD_INPUTS * u..(FORWARD_INPUTS * (u + 1)).min(inputs)).rev() {
                index = 3 * index + SELECTOR_DIGITS[usize::from(bytes[input * radix + address])];
            }
            for (j, sum) in sums.iter_mut().enumerate() {
                *sum = add(*sum, table.0[((index >> (8 * j)) & 31) as usize][0]);
            }
        }
        for (dst, sum) in dst.chunks_exact_mut(radix).zip(sums) {
            dst[address] = sum;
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
    middle_indices: Base3Indices,
    /// Small layer-zero radix: the nonzero rows of each layer-zero column.
    columns: Option<Columns>,
    /// Larger layer-zero radix: the indices of its five-coefficient tables.
    layer0: Option<Layer0Indices>,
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
            [_, middle, _] => Base3Indices::new(&middle.bytes),
            _ => Base3Indices::new(&[]),
        };
        let (columns, layer0) = if layer0.radix <= DIRECT_MAX_RADIX {
            (Some(Columns::new(layer0)?), None)
        } else {
            (None, Some(Layer0Indices::new(layer0)))
        };
        Some(Self {
            top: encoded,
            middle_indices,
            columns,
            layer0,
        })
    }
}

/// One worker's middle-layer slice, lookup tables and cell accumulators,
/// over the shared encoded tables.
pub(super) struct WideScratch {
    tables: Arc<WideTables>,
    /// Three layers: the top address whose fiber weights `fibers` holds.
    cached_top: Option<usize>,
    /// `w_1[a_1][group][c_0]` for `cached_top`.
    fibers: Vec<Lanes>,
    luts: Vec<Lut>,
    layer0_luts: Vec<Layer0Lut>,
    acc: Vec<Lanes>,
}

impl WideScratch {
    pub(super) fn new(tables: Arc<WideTables>) -> Self {
        Self {
            tables,
            cached_top: None,
            fibers: Vec::new(),
            luts: Vec::new(),
            layer0_luts: Vec::new(),
            acc: Vec::new(),
        }
    }

    /// Write or add `(Πᵀλ)` at cells `a_0 ∈ first..first + out.len()` of `fiber`.
    pub(super) fn fiber<F: Field + 'static, const ADD: bool>(
        &mut self,
        cores: &[TernaryCore],
        fiber: usize,
        first: usize,
        out: &mut [F],
    ) {
        let tables = &*self.tables;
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
        self.acc.resize(out.len(), [0; 8]);
        let acc = &mut self.acc[..out.len()];
        match (&tables.columns, &tables.layer0) {
            (Some(columns), _) => direct_cells(columns, weights, first, acc),
            (None, Some(indices)) => {
                lut_cells(
                    &cores[0],
                    indices,
                    weights,
                    &mut self.layer0_luts,
                    first,
                    acc,
                );
            }
            (None, None) => acc.fill([0; 8]),
        }
        store::<F, ADD>(acc, out);
    }
}

with_avx2! {
/// `w_1[a_1][group][c_0] = Σ_{c_1} C_1[group, c_1, c_0, a_1]·w_2[group][c_1]`
/// for every `a_1`, from the encoded `w_2` of one top address.
middle_slice(core: &TernaryCore, indices: &Base3Indices, top: &[Lanes], luts: &mut Vec<Lut>, fibers: &mut [Lanes]) {
    let (outputs, inputs, radix) = (core.c_out, core.c_in, core.radix);
    let blocks = outputs.div_ceil(4);
    let rows = core.groups * inputs;
    luts.resize(blocks, [[0; 8]; LUT_LEN]);
    assert!(radix % 4 == 0 && indices.len() >= core.groups * blocks * inputs * radix);
    assert!(fibers.len() >= radix * rows && top.len() == core.groups * outputs);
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
                    // SAFETY: `group < groups` (from `chunks_exact(c_out)`
                    // over the asserted `groups·c_out` weights),
                    // `block < blocks`, `input < inputs` and
                    // `4·quad + 4 <= radix` keep the four bytes at `offset`
                    // inside the asserted `groups·blocks·inputs·radix`
                    // indices, and every `Base3Indices` entry is below
                    // `LUT_LEN`.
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
/// through one group's five-coefficient lookup tables at a time, which stay
/// in cache while the accumulators stream past.
lut_cells(core: &TernaryCore, indices: &Layer0Indices, weights: &[Lanes], luts: &mut Vec<Layer0Lut>, first: usize, acc: &mut [Lanes]) {
    let radix = core.radix;
    let blocks = indices.blocks;
    assert!(first + acc.len() <= radix && weights.len() == core.groups * core.c_out);
    assert!(blocks == core.c_out.div_ceil(LAYER0_DIGITS) && indices.offsets.len() >= core.groups * blocks * radix);
    luts.resize(blocks, [[0; 8]; LAYER0_LUT_LEN]);
    // The first group writes the accumulators, and the others add to them.
    if core.groups == 0 {
        acc.fill([0; 8]);
    }
    for (group, weights) in weights.chunks_exact(core.c_out).enumerate() {
        for (lut, block) in luts.iter_mut().zip(weights.chunks(LAYER0_DIGITS)) {
            build_layer0_lut(lut, block);
        }
        let group_indices = group * blocks * radix + first;
        let (quads, tail) = acc.as_chunks_mut::<4>();
        for (quad, sums) in quads.iter_mut().enumerate() {
            let mut local = if group == 0 { [[0; 8]; 4] } else { *sums };
            for (block, lut) in luts.iter().enumerate() {
                let offset = group_indices + block * radix + 4 * quad;
                // SAFETY: `group < groups` (from `chunks_exact(c_out)` over
                // the asserted `groups·c_out` weights) and `block < blocks`
                // keep the row inside the asserted `groups·blocks·radix`
                // indices, `first + acc.len() <= radix` keeps the four bytes
                // inside the row, and every `Layer0Indices` offset is a
                // multiple of 32 below `size_of::<Layer0Lut>()`, so it
                // addresses one whole entry of `lut`.
                unsafe {
                    let offsets = indices.offsets.as_ptr().add(offset);
                    let base = lut.as_ptr().cast::<u8>();
                    for (j, sum) in local.iter_mut().enumerate() {
                        let entry = base.add(usize::from(*offsets.add(j))).cast::<Lanes>();
                        *sum = add(*sum, entry.read());
                    }
                }
            }
            *sums = local;
        }
        let start = 4 * quads.len();
        for (cell, sum) in tail.iter_mut().enumerate() {
            let mut local = if group == 0 { [0; 8] } else { *sum };
            for (block, lut) in luts.iter().enumerate() {
                let offset = indices.offsets[group_indices + block * radix + start + cell];
                local = add(local, lut[usize::from(offset) / size_of::<Lanes>()]);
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
