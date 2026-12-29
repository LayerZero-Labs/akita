//! Block values of `MLE(Pi^T lambda)` while its low variables are bound.
//!
//! After binding `r_0..r_{k-1}`, the value on the aligned block `B` of `2^k`
//! cells is `Σ_{b < 2^k} eq(r_{<k}, b)·(Pi^T lambda)[B·2^k + b]`. Let layer
//! `l` hold bit `k`. Every layer below `l` is fully bound and collapses to
//! one vector per group, `ψ_{l-1}`; layer `l` has `f = k − lo_l` bound bits,
//! so the block covers an aligned window of `2^f` of its addresses; and the
//! layers above `l` sit at the block's own addresses. Then
//!
//! `v(B) = Σ_{a ∈ window} eq(a)·⟨u_{l+1}, D_l[a]⟩`, with
//! `D_l[a][g][o] = Σ_i C_l[g, o, i, a]·ψ_{l-1}[g][i]`,
//!
//! where `u_{l+1}` is `lambda` contracted down to layer `l`'s outputs, which
//! for a middle layer is the shared top contraction `w`, contracted down
//! through the layers between, at the block's upper address. The sum over the window is the multilinear fold of `D_l` over
//! the layer's bound variables, so each bind folds the layer's table in
//! place, halving it, and a block reads one folded row: one `⟨w, D⟩` of
//! `c_out` terms per group on a middle layer, and one entry on the top
//! layer, where `⟨lambda, D_l[a]⟩ = ⟨ψ_{l-1}, w[a]⟩` collapses to one value
//! per address. Folding a layer costs one pass over its table in all, so a
//! level pays the same whether one block or every block is read.
//! Inside layer zero a block is a run of one fiber, evaluated cell by cell and
//! contracted with `eq`.

use akita_error::AkitaError;
use jolt_field::Field;
use std::borrow::Borrow;
use std::sync::Arc;

use super::{Tables, TransposeEvaluator};
use crate::core::{selector_coefficient, Projection, TernaryCore};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Blocks per call from which [`TransposeFolds::blocks`] splits the work.
#[cfg(feature = "parallel")]
const PARALLEL_BLOCKS: usize = 16;

/// Block values of `MLE(Pi^T lambda)` at a growing prefix of bound low
/// variables, built from [`super::PreparedTranspose::folds`].
pub struct TransposeFolds<F: Field + 'static, P = Projection> {
    evaluator: TransposeEvaluator<F, P>,
    tables: Arc<Tables<F>>,
    prefix: Vec<F>,
    /// The layer holding bit `prefix.len()`, or the top layer once every
    /// variable is bound.
    layer: usize,
    /// `eq` over the bound variables of layer zero, while `layer` is zero.
    eq: Vec<F>,
    /// The table of `layer` above layer zero, folded over its bound
    /// variables, laid out `[address][row]`: `D_layer` with rows
    /// `[group][output]` on a middle layer, `⟨ψ_{layer-1}, w[a]⟩` with one
    /// row on the top layer.
    folded: Vec<F>,
    /// While `layer` is a middle layer, `lambda` contracted down to its
    /// outputs at every upper address, laid out
    /// `[upper address][group][output]`.
    top_rows: Vec<F>,
    cells: Vec<F>,
}

impl<F: Field + 'static, P: Borrow<Projection>> TransposeFolds<F, P> {
    pub(super) fn new(projection: P, tables: Arc<Tables<F>>) -> Self {
        Self {
            evaluator: TransposeEvaluator::with_tables(projection, Arc::clone(&tables)),
            tables,
            prefix: Vec::new(),
            layer: 0,
            eq: vec![F::one()],
            folded: Vec::new(),
            top_rows: Vec::new(),
            cells: Vec::new(),
        }
    }

    fn projection(&self) -> &Projection {
        self.evaluator.projection.borrow()
    }

    /// Rows of the folded table of `layer`.
    fn rows(&self) -> usize {
        let cores = self.projection().cores();
        if self.layer + 1 == cores.len() {
            1
        } else {
            cores[self.layer].groups * cores[self.layer].c_out
        }
    }

    /// Number of bound low variables `k`.
    #[must_use]
    pub fn bound(&self) -> usize {
        self.prefix.len()
    }

    /// Bind the lowest unbound variable to `challenge`.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidPointDimension`] when every variable is
    /// already bound.
    pub fn bind(&mut self, challenge: F) -> Result<(), AkitaError> {
        let nu_z = self.projection().plan().nu_z() as usize;
        if self.prefix.len() == nu_z {
            return Err(AkitaError::InvalidPointDimension {
                expected: nu_z,
                actual: nu_z + 1,
            });
        }
        self.prefix.push(challenge);
        let cores = self.evaluator.projection.borrow().cores();
        if self.layer == 0 {
            let half = self.eq.len();
            self.eq.resize(2 * half, F::zero());
            let (low, high) = self.eq.split_at_mut(half);
            for (low, high) in low.iter_mut().zip(high) {
                *high = *low * challenge;
                *low -= *high;
            }
            if self.eq.len() < cores[0].radix {
                return Ok(());
            }
            let psi = super::wide::contract_rows(&cores[0], &self.eq)
                .unwrap_or_else(|| field_contract_rows(&cores[0], &self.eq));
            self.eq = Vec::new();
            self.enter(1, &psi);
            return Ok(());
        }
        let rows = self.rows();
        let width = self.folded.len() / rows / 2;
        for address in 0..width {
            for row in 0..rows {
                let even = self.folded[2 * address * rows + row];
                let odd = self.folded[(2 * address + 1) * rows + row];
                self.folded[address * rows + row] = even + challenge * (odd - even);
            }
        }
        self.folded.truncate(width * rows);
        if width == 1 && self.layer + 1 < cores.len() {
            let psi = std::mem::take(&mut self.folded);
            self.enter(self.layer + 1, &psi);
        }
        Ok(())
    }

    /// Start binding `layer` above the fully bound layers below it, which
    /// collapse to `psi`, `[group][input]`.
    fn enter(&mut self, layer: usize, psi: &[F]) {
        let cores = self.evaluator.projection.borrow().cores();
        let core = &cores[layer];
        self.layer = layer;
        let top_contracted = &self.tables.top_contracted;
        if layer + 1 == cores.len() {
            let mut folded = vec![F::zero(); core.radix];
            for (&psi, addresses) in psi.iter().zip(top_contracted.chunks_exact(core.radix)) {
                for (sum, &weight) in folded.iter_mut().zip(addresses) {
                    *sum += psi * weight;
                }
            }
            self.folded = folded;
            self.top_rows = Vec::new();
            return;
        }
        let deltas = super::wide::forward_columns(core, psi)
            .unwrap_or_else(|| field_forward_columns(core, psi));
        self.folded = transpose(&deltas, core.radix);
        // `u_{layer+1}` at every upper address `a_{layer+1} + r_{layer+1}·(a_{layer+2} + …)`,
        // laid out `[upper address][group][output]`: the top contraction
        // transposed, then contracted down through each layer between.
        let top = &cores[cores.len() - 1];
        let mut upper = transpose(top_contracted, top.radix);
        for middle in cores[layer + 1..cores.len() - 1].iter().rev() {
            let mut next =
                Vec::with_capacity(upper.len() / middle.c_out * middle.c_in * middle.radix);
            for slice in upper.chunks_exact(middle.groups * middle.c_out) {
                let contracted = super::contract_core_selectors(middle, slice);
                next.extend_from_slice(&transpose(&contracted, middle.radix));
            }
            upper = next;
        }
        self.top_rows = upper;
    }

    /// `MLE(Pi^T lambda)` on each aligned block of `2^k` cells in `blocks`
    /// at the bound prefix, `k = self.bound()`, in order.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSize`] when a block lies past the domain.
    pub fn blocks(&mut self, blocks: &[usize]) -> Result<Vec<F>, AkitaError> {
        let projection = self.projection();
        let k = self.prefix.len();
        let count = projection.plan().domain_len() >> k;
        if let Some(&block) = blocks.iter().find(|&&block| block >= count) {
            return Err(AkitaError::InvalidSize {
                expected: count,
                actual: block.saturating_add(1),
            });
        }
        if self.layer == 0 {
            let eq = &self.eq;
            #[cfg(feature = "parallel")]
            if blocks.len() >= PARALLEL_BLOCKS {
                let tables = &self.tables;
                return blocks
                    .par_iter()
                    .map_init(
                        || {
                            let evaluator =
                                TransposeEvaluator::with_tables(projection, Arc::clone(tables));
                            (evaluator, Vec::new())
                        },
                        |(evaluator, cells), &block| run_value(evaluator, cells, eq, block << k),
                    )
                    .collect();
            }
            return blocks
                .iter()
                .map(|&block| run_value(&mut self.evaluator, &mut self.cells, eq, block << k))
                .collect();
        }
        let rows = self.rows();
        let width = self.folded.len() / rows;
        let (folded, top_rows) = (&self.folded, &self.top_rows);
        let value = |&block: &usize| {
            let folded = &folded[(block % width) * rows..][..rows];
            if rows == 1 {
                return folded[0];
            }
            super::dot_product(&top_rows[(block / width) * rows..][..rows], folded)
        };
        #[cfg(feature = "parallel")]
        if blocks.len() >= PARALLEL_BLOCKS {
            return Ok(blocks.par_iter().map(value).collect());
        }
        Ok(blocks.iter().map(value).collect())
    }
}

/// `⟨(Pi^T lambda)[start..start + eq.len()], eq⟩`, with `cells` as scratch.
fn run_value<F: Field + 'static, P: Borrow<Projection>>(
    evaluator: &mut TransposeEvaluator<F, P>,
    cells: &mut Vec<F>,
    eq: &[F],
    start: usize,
) -> Result<F, AkitaError> {
    cells.resize(eq.len(), F::zero());
    evaluator.eval_slab(start, cells)?;
    Ok(super::dot_product(cells, eq))
}

/// `table` laid out `[row][column]` with `columns` columns, laid out
/// `[column][row]`.
fn transpose<F: Field>(table: &[F], columns: usize) -> Vec<F> {
    let rows = table.len() / columns;
    let mut out = vec![F::zero(); table.len()];
    for (row, values) in table.chunks_exact(columns).enumerate() {
        for (column, &value) in values.iter().enumerate() {
            out[column * rows + row] = value;
        }
    }
    out
}

/// `ψ_0[g][o] = Σ_a eq[a]·C_0[g, o, 0, a]` in field arithmetic.
fn field_contract_rows<F: Field>(core: &TernaryCore, eq: &[F]) -> Vec<F> {
    let mut psi = vec![F::zero(); core.groups * core.c_out];
    let blocks = core.output_blocks();
    for (row, bytes) in core.bytes.chunks_exact(core.radix).enumerate() {
        let (group, block) = (row / blocks, row % blocks);
        let outputs = &mut psi[group * core.c_out..][..core.c_out];
        for (j, out) in outputs.iter_mut().skip(4 * block).take(4).enumerate() {
            *out = signed_dot(bytes, j, eq);
        }
    }
    psi
}

/// `D[g][o][a] = Σ_i C[g, o, i, a]·psi[g][i]` in field arithmetic.
fn field_forward_columns<F: Field>(core: &TernaryCore, psi: &[F]) -> Vec<F> {
    let radix = core.radix;
    let blocks = core.output_blocks();
    let mut out = vec![F::zero(); core.groups * core.c_out * radix];
    let rows = core.bytes.chunks_exact(core.c_in * radix);
    for (row, bytes) in rows.enumerate() {
        let (group, block) = (row / blocks, row % blocks);
        let inputs = &psi[group * core.c_in..][..core.c_in];
        let outputs = &mut out[(group * core.c_out + 4 * block) * radix..];
        for (j, dst) in outputs
            .chunks_exact_mut(radix)
            .take((core.c_out - 4 * block).min(4))
            .enumerate()
        {
            for (bytes, &input) in bytes.chunks_exact(radix).zip(inputs) {
                let signed = [-input, F::zero(), input];
                for (slot, &byte) in dst.iter_mut().zip(bytes) {
                    *slot += signed[(selector_coefficient(byte, j) + 1) as usize];
                }
            }
        }
    }
    out
}

/// `Σ_a c_j(bytes[a])·weights[a]` for the `j`-th coefficient of each byte.
fn signed_dot<F: Field>(bytes: &[u8], j: usize, weights: &[F]) -> F {
    let mut sum = F::zero();
    for (&byte, &weight) in bytes.iter().zip(weights) {
        sum += [-weight, F::zero(), weight][(selector_coefficient(byte, j) + 1) as usize];
    }
    sum
}
