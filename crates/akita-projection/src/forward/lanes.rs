//! The forward pass on `i32` lanes.
//!
//! With `|w_a| <= z_abs_cap`, a layer-zero output is at most `z_abs_cap·r_0`
//! in magnitude and a middle-layer output at most `z_abs_cap·r_0·c_0·r_1`, so
//! those layers run on wrapping `i32` lanes whenever the bounds fit
//! ([`lane_layers`]). The pass checks the cap after layer zero, before any
//! middle-layer sum can depend on an out-of-range cell. The top layer sums
//! those values exactly in `i64`.
//!
//! Lanes hold positions that share coefficients: sixteen layer-zero fibers,
//! or sixteen middle-layer positions. A layer contracts `K` consecutive
//! addresses at once through a table of their `3^K` signed sums, so one
//! lookup replaces `K` signed additions: four addresses for layer zero, whose
//! table serves all of its rows, and two for the middle layer, whose table
//! serves one group's outputs. Selector bytes give each lookup index directly
//! ([`tuple_indices`]).
//!
//! Layer zero writes its outputs laid out `[position][slot][address]` by
//! middle-layer position, so every worker owns whole positions and the middle
//! layer reads sixteen positions at a fixed stride.

use akita_error::{checked, AkitaError};
use std::ops::Range;

use super::ProjectionInput;
use crate::core::{Projection, TernaryCore};
use crate::kernels::lanes::{add, build_table, with_avx2, Lanes, SELECTOR_DIGITS, SELECTOR_SIGNS};

const LANES: usize = 8;
/// Two lane vectors: the positions one table entry covers.
type Pair = [Lanes; 2];
/// Positions per table: sixteen fibers or middle-layer positions.
const BATCH: usize = 2 * LANES;

/// A table of signed sums; entries past `3^K` stay unused. Entries are whole
/// cache lines.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Table([Pair; 128]);

const EMPTY: Table = Table([[[0; LANES]; 2]; 128]);

/// The sums of one selector block's four outputs at [`BATCH`] positions.
#[derive(Clone, Copy, Default)]
#[repr(C, align(64))]
struct Block([Pair; 4]);

/// Addresses per layer-zero table.
const K0: usize = 4;
/// Addresses per middle-layer table.
const K1: usize = 2;
/// Layer-zero tables built before their lookups: 21 KiB of entries.
const TABLES0: usize = 4;
/// Middle-layer tables built before their lookups: 5 KiB of entries.
const TABLES1: usize = 8;

/// The leading layers of `projection` whose sums fit in `i32` lanes: zero,
/// one (layer zero) or, on three layers only, two (layer zero and the middle
/// layer).
pub(super) fn lane_layers(projection: &Projection) -> usize {
    let cores = projection.cores();
    let plan = projection.plan();
    let fits = |layers: usize| {
        plan.layer_det_abs_bounds()
            .get(layers - 1)
            .is_some_and(|&bound| bound <= i64::from(i32::MAX))
    };
    let shaped = |layer: usize, k: usize| {
        cores[layer].radix.is_multiple_of(k) && cores[layer + 1].radix.is_multiple_of(BATCH)
    };
    if cores.len() < 2 || !shaped(0, K0) || !fits(1) {
        0
    } else if cores.len() == 3 && shaped(1, K1) && fits(2) {
        2
    } else {
        1
    }
}

/// Lookup indices of `core` by `k` consecutive addresses: for each selector
/// block and run of `k` addresses of one input, the base-3 digits of its four
/// outputs' coefficients, one output per byte, laid out
/// `[group][block][input][address / k]`.
fn tuple_indices(core: &TernaryCore, k: usize) -> Vec<u32> {
    core.bytes
        .chunks_exact(k)
        .map(|bytes| {
            bytes
                .iter()
                .rev()
                .fold(0, |index, &byte| index * 3 + SELECTOR_DIGITS[byte as usize])
        })
        .collect()
}

/// Add the contraction of [`BATCH`] positions' inputs to `sums`, one
/// [`Block`] per selector block: `rows[p][u]` holds run `u` of `K` addresses
/// of position `p`, and `indices[block * tuples + u]` its lookup index.
#[inline(always)]
fn contract<const K: usize>(
    rows: [&[[i32; K]]; BATCH],
    indices: &[u32],
    sums: &mut [Block],
    tables: &mut [Table],
) {
    let tuples = rows[0].len();
    for first in (0..tuples).step_by(tables.len()) {
        let count = tables.len().min(tuples - first);
        for (u, table) in (first..first + count).zip(tables.iter_mut()) {
            let mut inputs = [[[0; LANES]; 2]; K];
            for (p, row) in rows.iter().enumerate() {
                for (input, &cell) in inputs.iter_mut().zip(&row[u]) {
                    input[p / LANES][p % LANES] = cell;
                }
            }
            build_table(&mut table.0, &inputs);
        }
        for (block, sums) in sums.iter_mut().enumerate() {
            let mut acc = sums.0;
            for (&index, table) in indices[block * tuples + first..][..count]
                .iter()
                .zip(tables.iter())
            {
                for (j, acc) in acc.iter_mut().enumerate() {
                    let entry = &table.0[((index >> (8 * j)) & 127) as usize];
                    *acc = [add(acc[0], entry[0]), add(acc[1], entry[1])];
                }
            }
            sums.0 = acc;
        }
    }
}

with_avx2! {
    /// Layer zero of [`BATCH`] fibers of `radix` cells, fiber-major in
    /// `cells`, into `sums`.
    layer_zero(cells: &[i32], radix: usize, indices: &[u32], sums: &mut [Block], tables: &mut [Table]) {
        let mut rows: [&[[i32; K0]]; BATCH] = [&[]; BATCH];
        for (j, row) in rows.iter_mut().enumerate() {
            *row = cells[j * radix..][..radix].as_chunks().0;
        }
        contract::<K0>(rows, indices, sums, tables);
    }
}

with_avx2! {
    /// One group's middle layer at [`BATCH`] positions into `sums`: the
    /// `width` inputs of position `p` of the batch start at
    /// `values[p * stride]`, input `i` at address `a` at offset `i·r_1 + a`.
    middle(values: &[i32], stride: usize, width: usize, indices: &[u32], sums: &mut [Block], tables: &mut [Table]) {
        let mut rows: [&[[i32; K1]]; BATCH] = [&[]; BATCH];
        for (p, row) in rows.iter_mut().enumerate() {
            *row = values[p * stride..][..width].as_chunks().0;
        }
        contract::<K1>(rows, indices, sums, tables);
    }
}

with_avx2! {
    /// The top layer's sums of one selector block:
    /// `Σ_{i,a} c_j(bytes[i·r + a])·inputs[i·r + a]` for its four outputs `j`.
    top_block(bytes: &[u8], inputs: &[i32]) -> [i64; 4] {
        let mut sum = [0i64; 4];
        for (&byte, &input) in bytes.iter().zip(inputs) {
            let signs = SELECTOR_SIGNS[usize::from(byte)];
            for (sum, &sign) in sum.iter_mut().zip(&signs) {
                *sum += i64::from(input) * i64::from(sign);
            }
        }
        sum
    }
}

/// Per-worker layer-zero buffers.
struct Scratch {
    cells: Vec<i32>,
    sums: Vec<Block>,
    tables: Vec<Table>,
}

/// The output of the lane layers: the next layer's input, laid out
/// `[row][window]`, its window, the input's summary, and the number of layers
/// evaluated.
pub(super) type LaneOutput<S> = (Vec<i64>, Range<usize>, S, usize);

/// Run the first `layers` layers of `projection` on the cells of `input`
/// ([`lane_layers`] of them), checking the cap after layer zero, and the top
/// layer when only it remains.
pub(super) fn project<I: ProjectionInput>(
    projection: &Projection,
    input: &I,
    layers: usize,
) -> Result<LaneOutput<I::Summary>, AkitaError> {
    let cores = projection.cores();
    let (core0, core1) = (&cores[0], &cores[1]);
    let (r0, r1) = (core0.radix, core1.radix);
    let support = input.support();
    let meeting = support.start / r0..support.end.div_ceil(r0);
    let fibers = meeting.start / r1 * r1
        ..checked::align_up(meeting.end, r1)
            .ok_or_else(|| AkitaError::Internal("a projection window overflows".into()))?;
    let positions = fibers.start / r1..fibers.end / r1;
    let blocks0 = core0.groups * core0.output_blocks();
    let slots = 4 * blocks0;
    let stride = slots * r1;
    // The middle layer reads whole batches of positions.
    let padded = if layers == 2 {
        positions.len().next_multiple_of(BATCH)
    } else {
        positions.len()
    };
    let mut values = vec![0i32; padded * stride];
    let indices0 = tuple_indices(core0, K0);

    let position = |scratch: &mut Scratch,
                    summary: &mut I::Summary,
                    p: usize,
                    out: &mut [i32]|
     -> Result<u32, AkitaError> {
        let mut max_abs = 0;
        for batch in 0..r1 / BATCH {
            let first = (positions.start + p) * r1 + batch * BATCH;
            let read = first.max(meeting.start)..(first + BATCH).min(meeting.end);
            if read.is_empty() {
                continue;
            }
            let cells = &mut scratch.cells;
            cells[..(read.start - first) * r0].fill(0);
            cells[(read.end - first) * r0..].fill(0);
            let live = &mut cells[(read.start - first) * r0..(read.end - first) * r0];
            max_abs = max_abs.max(input.read(read.start * r0, live, summary)?);
            scratch.sums.fill(Block::default());
            layer_zero(cells, r0, &indices0, &mut scratch.sums, &mut scratch.tables);
            for (slot, row) in out.chunks_exact_mut(r1).enumerate() {
                let sums = &scratch.sums[slot / 4].0[slot % 4];
                for (v, sum) in sums.iter().enumerate() {
                    row[batch * BATCH + LANES * v..][..LANES].copy_from_slice(sum);
                }
            }
        }
        Ok(max_abs)
    };
    let scratch = || Scratch {
        cells: vec![0; BATCH * r0],
        sums: vec![Block::default(); blocks0],
        tables: vec![EMPTY; TABLES0],
    };
    let live = &mut values[..positions.len() * stride];

    #[cfg(feature = "parallel")]
    let (summary, max_abs) = {
        use rayon::prelude::*;
        live.par_chunks_mut(stride)
            .enumerate()
            .try_fold(
                || (scratch(), input.empty_summary(), 0u32),
                |(mut scratch, mut summary, max_abs), (p, out)| {
                    let max = position(&mut scratch, &mut summary, p, out)?;
                    Ok::<_, AkitaError>((scratch, summary, max_abs.max(max)))
                },
            )
            .map(|folded| folded.map(|(_, summary, max_abs)| (summary, max_abs)))
            .try_reduce(
                || (input.empty_summary(), 0),
                |(mut summary, a), (other, b)| {
                    input.merge(&mut summary, other);
                    Ok((summary, a.max(b)))
                },
            )?
    };
    #[cfg(not(feature = "parallel"))]
    let (summary, max_abs) = {
        let mut scratch = scratch();
        let mut summary = input.empty_summary();
        let mut max_abs = 0;
        for (p, out) in live.chunks_exact_mut(stride).enumerate() {
            max_abs = max_abs.max(position(&mut scratch, &mut summary, p, out)?);
        }
        (summary, max_abs)
    };

    let cap = projection.plan().z_abs_cap();
    if u64::from(max_abs) > cap {
        return Err(AkitaError::InvalidInput(format!(
            "projection input magnitude {max_abs} exceeds plan z_abs_cap {cap}"
        )));
    }

    // Layer-zero rows `[row][fiber]`, without the slots past `c_0` in each group.
    let slot0 = |group: usize| group * 4 * core0.output_blocks();
    let rows0 = |push: &mut dyn FnMut(&[i32])| {
        for group in 0..core0.groups {
            for o in 0..core0.c_out {
                for position in values.chunks_exact(stride) {
                    push(&position[(slot0(group) + o) * r1..][..r1]);
                }
            }
        }
    };
    if layers == 1 && cores.len() == 2 {
        let mut inputs = Vec::with_capacity(core0.groups * core0.c_out * r1);
        rows0(&mut |row| inputs.extend_from_slice(row));
        return Ok((top(core1, &inputs), 0..1, summary, 2));
    }
    if layers == 1 {
        let mut out = Vec::with_capacity(core0.groups * core0.c_out * fibers.len());
        rows0(&mut |row| out.extend(row.iter().map(|&value| i64::from(value))));
        return Ok((out, fibers, summary, 1));
    }

    let blocks1 = core1.output_blocks();
    let indices1 = tuple_indices(core1, K1);
    let per_group = indices1.len() / core1.groups;
    let task = |(group, batch): (usize, usize)| {
        let mut sums = vec![Block::default(); blocks1];
        let mut tables = vec![EMPTY; TABLES1];
        middle(
            &values[batch * BATCH * stride + slot0(group) * r1..],
            stride,
            core1.c_in * r1,
            &indices1[group * per_group..][..per_group],
            &mut sums,
            &mut tables,
        );
        (group, batch, sums)
    };
    let tasks =
        (0..core1.groups).flat_map(|group| (0..padded / BATCH).map(move |batch| (group, batch)));
    #[cfg(feature = "parallel")]
    let results: Vec<_> = {
        use rayon::prelude::*;
        tasks
            .collect::<Vec<_>>()
            .into_par_iter()
            .map(task)
            .collect()
    };
    #[cfg(not(feature = "parallel"))]
    let results: Vec<_> = tasks.map(task).collect();

    // Middle-layer rows `[row][position]` over the top layer's addresses.
    let core2 = &cores[2];
    let width = core2.radix;
    let mut inputs = vec![0i32; core1.groups * core1.c_out * width];
    for (group, batch, sums) in results {
        for o in 0..core1.c_out {
            let row = &mut inputs[(group * core1.c_out + o) * width..][..width];
            for (k, &value) in sums[o / 4].0[o % 4].iter().flatten().enumerate() {
                let p = batch * BATCH + k;
                if p < positions.len() {
                    row[positions.start + p] = value;
                }
            }
        }
    }
    Ok((top(core2, &inputs), 0..1, summary, 3))
}

/// The top layer `core` on `inputs` laid out `[group][input][address]`.
fn top(core: &TernaryCore, inputs: &[i32]) -> Vec<i64> {
    let row = core.c_in * core.radix;
    let blocks = core.output_blocks();
    let mut out = vec![0; core.groups * core.c_out];
    for (group, out) in out.chunks_exact_mut(core.c_out).enumerate() {
        let inputs = &inputs[group * row..][..row];
        for (block, out) in out.chunks_mut(4).enumerate() {
            let sums = top_block(&core.bytes[(group * blocks + block) * row..][..row], inputs);
            out.copy_from_slice(&sums[..out.len()]);
        }
    }
    out
}
