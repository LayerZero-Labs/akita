//! Block values of `MLE(Pi^T lambda)` while its low variables are bound.
//!
//! After binding `r_0..r_{k-1}`, the value on the aligned block `B` of `2^k`
//! cells is `Σ_{b < 2^k} eq(r_{<k}, b)·(Pi^T lambda)[B·2^k + b]`. Let layer
//! `l` hold bit `k`. Every layer below `l` is fully bound and collapses to
//! one vector per group, `ψ_{l-1}`; layer `l` has `f = k − lo_l` bound bits,
//! so the block covers an aligned window of `2^f` of its addresses; and the
//! layers above `l` sit at the block's own addresses. Then
//!
//! `v(B) = Σ_{a ∈ window} eq(r_{lo_l..k}, a)·⟨u_{l+1}, D_l[a]⟩`, with
//! `D_l[a][g][o] = Σ_i C_l[g, o, i, a]·ψ_{l-1}[g][i]`,
//!
//! where `u_{l+1}` is `lambda` contracted down to layer `l`'s outputs. On the
//! top layer `⟨lambda, D_l[a]⟩ = ⟨ψ_{l-1}, w[a]⟩` for the shared top
//! contraction `w`, so only a middle layer needs `D_l`, built once when the
//! layer below it is bound; there `u_{l+1}` is `w` at the block's top address.
//! Inside layer zero a block is a run of one fiber, evaluated cell by cell and
//! contracted with `eq`.

use akita_error::AkitaError;
use jolt_field::Field;
use std::sync::Arc;

use super::{Tables, TransposeEvaluator};
use crate::core::{selector_coefficient, Projection, TernaryCore};

/// Block values of `MLE(Pi^T lambda)` at a growing prefix of bound low
/// variables, built from [`super::PreparedTranspose::folds`].
pub struct TransposeFolds<'a, F: Field + 'static> {
    evaluator: TransposeEvaluator<F, &'a Projection>,
    tables: Arc<Tables<F>>,
    prefix: Vec<F>,
    /// The layer holding bit `prefix.len()`, or the top layer once every
    /// variable is bound.
    layer: usize,
    /// `eq` over the bound variables of `layer`.
    eq: Vec<F>,
    /// `ψ_{layer-1}`, `[group][input]`: the fully bound layers below `layer`.
    psi: Vec<F>,
    /// `D_layer`, `[group][output][address]`, while `layer` is a middle layer.
    deltas: Vec<F>,
    cells: Vec<F>,
}

impl<'a, F: Field + 'static> TransposeFolds<'a, F> {
    pub(super) fn new(projection: &'a Projection, tables: Arc<Tables<F>>) -> Self {
        Self {
            evaluator: TransposeEvaluator::with_tables(projection, Arc::clone(&tables)),
            tables,
            prefix: Vec::new(),
            layer: 0,
            eq: vec![F::one()],
            psi: Vec::new(),
            deltas: Vec::new(),
            cells: Vec::new(),
        }
    }

    fn projection(&self) -> &'a Projection {
        self.evaluator.projection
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
        let projection = self.projection();
        let plan = projection.plan();
        let nu_z = plan.nu_z() as usize;
        if self.prefix.len() == nu_z {
            return Err(AkitaError::InvalidPointDimension {
                expected: nu_z,
                actual: nu_z + 1,
            });
        }
        self.prefix.push(challenge);
        let half = self.eq.len();
        self.eq.resize(2 * half, F::zero());
        let (low, high) = self.eq.split_at_mut(half);
        for (low, high) in low.iter_mut().zip(high) {
            *high = *low * challenge;
            *low -= *high;
        }
        let cores = projection.cores();
        let core = &cores[self.layer];
        if self.eq.len() < core.radix || self.layer + 1 == cores.len() {
            return Ok(());
        }
        // `layer` is fully bound and below the top: collapse it into `ψ`.
        self.psi = if self.layer == 0 {
            super::wide::contract_rows(core, &self.eq)
                .unwrap_or_else(|| field_contract_rows(core, &self.eq))
        } else {
            self.deltas
                .chunks_exact(core.radix)
                .map(|addresses| super::dot_product(addresses, &self.eq))
                .collect()
        };
        self.layer += 1;
        self.eq = vec![F::one()];
        self.deltas = if self.layer + 1 < cores.len() {
            let core = &cores[self.layer];
            super::wide::forward_columns(core, &self.psi)
                .unwrap_or_else(|| field_forward_columns(core, &self.psi))
        } else {
            Vec::new()
        };
        Ok(())
    }

    /// `MLE(Pi^T lambda)` on the aligned block `block` of `2^k` cells at the
    /// bound prefix, `k = self.bound()`.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSize`] when the block lies past the domain.
    pub fn block(&mut self, block: usize) -> Result<F, AkitaError> {
        let projection = self.projection();
        let plan = projection.plan();
        let k = self.prefix.len();
        let blocks = plan.domain_len() >> k;
        if block >= blocks {
            return Err(AkitaError::InvalidSize {
                expected: blocks,
                actual: block.saturating_add(1),
            });
        }
        if self.layer == 0 {
            self.cells.resize(self.eq.len(), F::zero());
            self.evaluator.eval_slab(block << k, &mut self.cells)?;
            return Ok(super::dot_product(&self.cells, &self.eq));
        }
        let cores = projection.cores();
        let radix = cores[self.layer].radix;
        let free = self.eq.len();
        let first = (block * free) & (radix - 1);
        let top_contracted = &self.tables.top_contracted;
        let window = |table: &[F]| super::dot_product(&table[first..first + free], &self.eq);
        if self.layer + 1 == cores.len() {
            return Ok(self
                .psi
                .iter()
                .zip(top_contracted.chunks_exact(radix))
                .map(|(&psi, addresses)| psi * window(addresses))
                .sum());
        }
        let top_radix = cores[self.layer + 1].radix;
        let top_address = (block * free) / radix;
        Ok(top_contracted
            .chunks_exact(top_radix)
            .zip(self.deltas.chunks_exact(radix))
            .map(|(weights, addresses)| weights[top_address] * window(addresses))
            .sum())
    }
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
