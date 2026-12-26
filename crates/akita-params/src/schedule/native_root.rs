//! Audit of a schedule row against the trusted geometry of a native root.
//!
//! A native root replaces the ordinary root of a row and hands its own
//! balanced-digit witness to the row's first recursive fold. Nothing in a row
//! stores that: the row selects the root's setup transition by the presence of
//! its first successor's setup prefix, and this audit is the one place that
//! decides whether a row agrees with a root of a given live span.

use super::{root_input_witness_len, FoldSchedule};
use akita_error::{checked, AkitaError};

/// Refusal of a root that disagrees with the trusted geometry.
const ROOT_GEOMETRY: &str = "native root transition disagrees with its trusted geometry";

/// Refusal of a first successor that disagrees with the trusted geometry.
const SUCCESSOR_GEOMETRY: &str =
    "native root successor does not preserve its exact digit, prefix, or ownership geometry";

/// The refusal of `geometry` that names the failed `condition`.
fn refusal(geometry: &str, condition: &str) -> AkitaError {
    AkitaError::InvalidSetup(format!("{geometry}: {condition}"))
}

/// Refuse with `geometry` and the first of `conditions` that does not hold.
fn require(geometry: &str, conditions: &[(bool, &str)]) -> Result<(), AkitaError> {
    match conditions.iter().find(|(holds, _)| !holds) {
        Some((_, condition)) => Err(refusal(geometry, condition)),
        None => Ok(()),
    }
}

impl FoldSchedule {
    /// Audit this row as the row of a native root that emits `physical_cells`
    /// balanced digits of `log_digit_bound` bits.
    ///
    /// `setup_prefix_natural_cells` declares the root's setup transition: the
    /// natural cells of the typed A prefix that the first successor consumes,
    /// or `None` for a direct setup transition, whose first successor consumes
    /// no setup prefix.
    ///
    /// The row passes when its root has no group with a small-modulus inner
    /// matrix and no projected-L2 norm check, a canonical input, no chunk
    /// ends, an output of exactly `physical_cells`, no accumulated setup
    /// prefix and a witness basis of at least `log_digit_bound` bits, and when
    /// its first recursive fold reads exactly `physical_cells` cells as one
    /// chunk of single digits in the root's basis, adopts no group, and has
    /// the declared setup prefix or none.
    ///
    /// Catalog admission of a native row and the root's own gate both call
    /// this function, so that neither accepts a row the other refuses. It
    /// reads the root and the first successor only; the rest of the suffix is
    /// the ordinary audit's.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] naming the first condition that
    /// does not hold.
    pub fn audit_native_root(
        &self,
        physical_cells: usize,
        log_digit_bound: u32,
        setup_prefix_natural_cells: Option<usize>,
    ) -> Result<(), AkitaError> {
        let Some(step) = self.recursive_folds.first() else {
            return Err(refusal(ROOT_GEOMETRY, "no recursive fold"));
        };
        let root = &self.root;
        let canonical_input = root_input_witness_len(&root.params);
        // A native root evaluates the rows of its ordinary group over the
        // field only, with no integer quotient term and no scan of a
        // small-prime matrix, so no group of the row's root may commit modulo
        // a small prime.
        let field_groups_only = root
            .params
            .groups()
            .iter()
            .all(|group| group.profile.small_modulus_matrix_key().is_none());
        let root_conditions = [
            (field_groups_only, "root small-modulus group"),
            // A native root keeps its digit-range check: it emits its digits
            // through its own transport, which proves no projected-L2 norm
            // check.
            (
                root.params.projected_l2.is_none(),
                "root projected L2 norm check",
            ),
            (
                root.input_witness_len == canonical_input,
                "root input length",
            ),
            (root.params.witness_chunk_ends.is_empty(), "root chunk ends"),
            (
                root.output_witness_len == physical_cells,
                "root output length",
            ),
            (
                self.root_accumulated_setup_prefix_len == 0,
                "root setup prefix",
            ),
            // `validate_fold_response_capacity` bounds the first successor's
            // source by the root's witness bound, which must therefore cover
            // the native root's digits.
            (
                log_digit_bound <= root.params.witness_log_basis(),
                "root witness basis",
            ),
        ];
        require(ROOT_GEOMETRY, &root_conditions)?;

        // The successor's own prefix group selects the setup transition
        // (`FoldParams::predecessor_setup_contribution_mode`); nothing else in
        // the row stores it. The trusted geometry declares the transition
        // the caller expects, and the two must agree.
        let prefix = step.params.setup_prefix();
        if setup_prefix_natural_cells.is_some() && prefix.is_none() {
            return Err(AkitaError::InvalidSetup(
                "native root requires a typed A prefix successor".into(),
            ));
        }
        if setup_prefix_natural_cells.is_none() && prefix.is_some() {
            return Err(AkitaError::InvalidSetup(
                "direct-setup native root requires a successor without a setup prefix".into(),
            ));
        }
        let digits = step.params.inner().digits;
        let successor_conditions = [
            (step.input_witness_len == physical_cells, "input length"),
            (step.params.witness_chunk.num_chunks == 1, "chunk count"),
            (step.params.witness_chunk_ends.is_empty(), "chunk ends"),
            (digits.log_basis == log_digit_bound, "digit basis"),
            (digits.num_digits == 1, "digit count"),
            (
                step.params.precommitted_groups().is_empty(),
                "adopted group",
            ),
        ];
        require(SUCCESSOR_GEOMETRY, &successor_conditions)?;
        if let (Some(natural_cells), Some(prefix)) = (setup_prefix_natural_cells, prefix) {
            let prefix_domain = checked::ceil_log2(natural_cells)
                .and_then(checked::pow2)
                .ok_or_else(|| refusal(SUCCESSOR_GEOMETRY, "setup prefix domain"))?;
            if prefix.setup_natural_len != Some(natural_cells)
                || prefix.n_prefix()? != prefix_domain
            {
                return Err(refusal(SUCCESSOR_GEOMETRY, "setup prefix size"));
            }
        }
        Ok(())
    }
}
