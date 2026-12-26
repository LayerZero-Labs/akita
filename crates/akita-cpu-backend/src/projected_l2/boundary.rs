//! Corrections of a part's merged Stage 2 table on straddling pairs.
//!
//! [`add_projection_weights`](super::add_projection_weights) puts the
//! extension `M̃` of `χ_P·v` in place of the product `χ̃_P·ṽ`. After `k`
//! variables are bound, both are tables over aligned blocks of `2^k` cells.
//! On a block inside `P`, `χ̃_P = 1` and `M̃ = ṽ`; outside, `χ̃_P = M̃ = 0`. A
//! block is mixed when a boundary of `P` falls strictly inside it, and only
//! a pair with a mixed parent can make the round polynomial
//! `Σ_pairs (χ̃_P·ṽ − M̃)(t)·W̃(t)` nonzero. Each round therefore touches at
//! most one pair per boundary, and binds mixed children into their parents.
//! A child that is wholly inside or outside `P` takes its `ṽ` from
//! [`TransposeFolds`].

use super::PartCells;
use akita_error::AkitaError;
use akita_projection::transpose::{PreparedTranspose, TransposeFolds};
use akita_projection::Projection;
use jolt_field::Field;
use std::borrow::Borrow;

/// The tables `χ̃_P`, `ṽ` and `M̃` on the two children of a straddling pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StraddlingPair<E> {
    /// The parent's index; its children are `2·pair` and `2·pair + 1` of the
    /// current table.
    pub pair: usize,
    /// `χ̃_P` on the even and odd child.
    pub indicator: [E; 2],
    /// `ṽ` on the even and odd child.
    pub transpose: [E; 2],
    /// `M̃` on the even and odd child.
    pub merged: [E; 2],
}

impl<E: Field> StraddlingPair<E> {
    /// `(χ̃_P·ṽ − M̃)(t)` on the line through the two children, the factor
    /// of `W̃(t)` that the pair adds to the round polynomial.
    #[must_use]
    pub fn correction(&self, t: E) -> E {
        let line = |[even, odd]: [E; 2]| even + t * (odd - even);
        line(self.indicator) * line(self.transpose) - line(self.merged)
    }

    fn bind(&self, challenge: E) -> Node<E> {
        let line = |[even, odd]: [E; 2]| even + challenge * (odd - even);
        Node {
            index: self.pair,
            indicator: line(self.indicator),
            transpose: line(self.transpose),
            merged: line(self.merged),
        }
    }
}

/// A mixed block and its three table values.
#[derive(Clone, Copy)]
struct Node<E> {
    index: usize,
    indicator: E,
    transpose: E,
    merged: E,
}

/// The straddling pairs of one part's projection term through its Stage 2
/// rounds, for the projection and scaled `λ` of a [`PreparedTranspose`]
/// whose projection it holds as `P`.
pub struct ProjectionBoundary<E: Field + 'static, P = Projection> {
    folds: TransposeFolds<E, P>,
    part: PartCells,
    /// Run endpoints of `P` strictly inside the domain, ascending.
    boundaries: Vec<usize>,
    /// The mixed blocks at the current level, ascending.
    mixed: Vec<Node<E>>,
    pairs: Vec<StraddlingPair<E>>,
}

impl<E: Field + 'static, P: Borrow<Projection> + Clone> ProjectionBoundary<E, P> {
    /// The boundary of `part` before the first round.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidInput`] when the part and the projection
    /// have different domains.
    pub fn new(prepared: &PreparedTranspose<E, P>, part: &PartCells) -> Result<Self, AkitaError> {
        let domain_len = prepared.projection().plan().domain_len();
        if part.domain_len() != domain_len {
            return Err(AkitaError::InvalidInput(format!(
                "a part of a {}-cell domain under a {domain_len}-cell projection",
                part.domain_len()
            )));
        }
        let boundaries = part
            .runs()
            .iter()
            .flat_map(|run| [run.start, run.end])
            .filter(|&cell| cell != 0 && cell != domain_len)
            .collect();
        let mut boundary = Self {
            folds: prepared.folds(),
            part: part.clone(),
            boundaries,
            mixed: Vec::new(),
            pairs: Vec::new(),
        };
        boundary.collect_pairs()?;
        Ok(boundary)
    }

    /// The pairs of the current round whose parent is mixed, ascending.
    #[must_use]
    pub fn pairs(&self) -> &[StraddlingPair<E>] {
        &self.pairs
    }

    /// Bind the lowest unbound variable to `challenge`.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidPointDimension`] when every variable is
    /// already bound.
    pub fn bind(&mut self, challenge: E) -> Result<(), AkitaError> {
        self.folds.bind(challenge)?;
        self.mixed = self.pairs.iter().map(|pair| pair.bind(challenge)).collect();
        self.collect_pairs()
    }

    /// `(χ̃_P·ṽ − M̃)` at the bound point: what the merged table's final
    /// value lacks from the product.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidInput`] before every variable is bound.
    pub fn final_correction(&self) -> Result<E, AkitaError> {
        if self.folds.bound() != self.part.domain_len().trailing_zeros() as usize {
            return Err(AkitaError::InvalidInput(
                "a projection boundary read before its last round".into(),
            ));
        }
        Ok(self.mixed.first().map_or_else(E::zero, |node| {
            node.indicator * node.transpose - node.merged
        }))
    }

    fn collect_pairs(&mut self) -> Result<(), AkitaError> {
        self.pairs.clear();
        let level = self.folds.bound();
        if level == self.part.domain_len().trailing_zeros() as usize {
            return Ok(());
        }
        let span = 2usize << level;
        let mut parents: Vec<usize> = self
            .boundaries
            .iter()
            .filter(|&&cell| cell % span != 0)
            .map(|&cell| cell / span)
            .collect();
        parents.dedup();
        // Children in order; a child wholly inside or outside `P` takes its
        // `ṽ` from the folds, and `M̃ = χ_P·ṽ`.
        let mut children = Vec::with_capacity(2 * parents.len());
        let (mut positions, mut whole) = (Vec::new(), Vec::new());
        let mut mixed = self.mixed.iter().peekable();
        for index in parents
            .iter()
            .flat_map(|&parent| [2 * parent, 2 * parent + 1])
        {
            if let Some(&node) = mixed.next_if(|node| node.index == index) {
                children.push(node);
                continue;
            }
            positions.push(children.len());
            whole.push(index);
            let inside = self.part.contains(index << level);
            children.push(Node {
                index,
                indicator: if inside { E::one() } else { E::zero() },
                transpose: E::zero(),
                merged: E::zero(),
            });
        }
        for (position, transpose) in positions.into_iter().zip(self.folds.blocks(&whole)?) {
            let child = &mut children[position];
            child.transpose = transpose;
            child.merged = child.indicator * transpose;
        }
        for (parent, pair) in parents.into_iter().zip(children.chunks_exact(2)) {
            let [even, odd] = [pair[0], pair[1]];
            self.pairs.push(StraddlingPair {
                pair: parent,
                indicator: [even.indicator, odd.indicator],
                transpose: [even.transpose, odd.transpose],
                merged: [even.merged, odd.merged],
            });
        }
        Ok(())
    }
}
