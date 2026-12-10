//! The setup contribution of a binary root, computed from public inputs.
//!
//! The rows of a binary root that read setup entries are the A rows on the
//! response digits and the B and D commitment rows on the image and opening
//! digits. With the row batches fixed they put one public weight on every
//! witness cell. The setup contribution is the multilinear extension of that
//! weight at the root's Stage 2 point.
//!
//! The typed prefix is used here as bookkeeping only. Its setup table holds
//! every A entry once and every B and D setup column once per period copy,
//! and its Stage 3 weight holds, on the same cells, the factor each entry has
//! in the extension. Their inner product is the contribution, whatever the
//! regions, the pieces and the prefix length of the layout are.

use akita_error::AkitaError;
use jolt_field::{Field, MulBaseUnreduced};

use super::a_product::DEGREE as A_DEGREE;
use super::{
    BinaryAProduct, BinaryCommittedGroupManifest, BinaryRootWitnessPlan, BinaryTypedPrefix,
};

/// The setup contribution of one binary root at its Stage 2 point.
///
/// Returns `sum_c table[c] * weight[c]` over the typed prefix of `manifest`
/// and `plan` at the layout's own domain length, where `table` holds the
/// setup entries derived from `seed` and `weight` is the Stage 3 weight for
/// `rho`, `root_point`, `alpha` and the B and D row batches `batches`. `rho`
/// holds one coefficient row per owner and A rank row, as
/// `BinaryRootPublic::coefficient_inputs` returns them (on P64 these come
/// from the common batch coordinates, not from the caller's J input), and
/// `root_point` has one coordinate per address bit of the
/// plan's witness domain.
///
/// No proof input is read: every argument is a public parameter of the
/// statement or a challenge. The whole setup table is derived from the seed,
/// so the cost is linear in the table.
///
/// # Errors
/// Rejects a plan that is not the manifest's, a root point of another arity
/// and row batches whose lengths are not the B and D ranks.
pub fn binary_root_direct_setup_value<F, E>(
    seed: &[u8; 32],
    manifest: &BinaryCommittedGroupManifest,
    plan: &BinaryRootWitnessPlan,
    rho: &[[E; A_DEGREE]],
    root_point: &[E],
    alpha: E,
    batches: [&[E]; 2],
) -> Result<E, AkitaError>
where
    F: Field,
    E: MulBaseUnreduced<F>,
{
    let typed = BinaryTypedPrefix::from_plan(manifest, plan)?;
    let prefix_len = typed.domain_len;
    // The weights are small and check every public input, so they come
    // before the table.
    let product = BinaryAProduct::new(plan, rho, root_point, prefix_len)?;
    let weights = typed.prover_weight_blocks(&product, root_point, alpha, batches, prefix_len)?;
    let table = typed.setup_coefficients::<F>(seed, manifest, prefix_len)?;
    weights.setup_inner_product(&table)
}

#[cfg(test)]
#[path = "direct_setup_tests.rs"]
mod tests;
