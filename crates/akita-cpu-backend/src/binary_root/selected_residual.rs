//! The selected q28 integer remainder reuses the canonical trinomial FFT
//! quotient kernel. It never substitutes a negacyclic product or a modular
//! zero for the characteristic-zero residual authenticated by the root.
use super::{auxiliary_ring, lift_auxiliary};
use crate::kernels::trinomial_relation::TrinomialRelationQuotientBuilder;
use crate::native_root::{CpuSelectedRootRelation, SelectedLiveBinding};
use akita_algebra::ring::trinomial::{module_map::pack_signed_components, q28::MODULUS};
use akita_error::AkitaError;
use akita_params::layout::selected_response::ROOT_RESIDUAL_BOUND;
use jolt_field::{CanonicalEncoding, One, Prime128OffsetA7F7};

/// Borrowed reduced selected A under the relation's operation lease.
///
/// Only [`CpuSelectedRootRelation::reduced_matrix`] constructs it, after
/// validating the lease, the exact `6 * 4096 * 648` extent and every residue
/// below q28. Using the coefficients validates the exact material owner and
/// full live context before and after the callback. It holds no copy: the
/// coefficients are the source's immutable admitted RootA.
pub(crate) struct SelectedReducedA<'a> {
    binding: &'a SelectedLiveBinding,
    coefficients: &'a [u32],
}

impl<'a> SelectedReducedA<'a> {
    /// Use the canonical residues only under their actual live owner/context.
    /// A relation produced while its operation is aborted is not returned.
    pub(crate) fn with_coefficients<R>(
        &self,
        material: &akita_types::binary_source::SelectedSetupMaterial,
        channel: &impl akita_transcript::full_prefix::BorrowedPcsChannel,
        use_coefficients: impl FnOnce(&[u32]) -> Result<R, AkitaError>,
    ) -> Result<R, AkitaError> {
        self.binding.require_context(channel)?;
        if !self.binding.material.same_material(material) {
            return Err(AkitaError::InvalidProof);
        }
        let result = use_coefficients(self.coefficients)?;
        self.binding.require_context(channel)?;
        Ok(result)
    }
}

impl CpuSelectedRootRelation {
    /// The same admitted A as [`Self::centered_matrix`], borrowed in reduced
    /// form for the bounded streamed weight constructor. Rejects an expired
    /// lease, a wrong extent and any noncanonical residue, exactly as the
    /// materialized path does, without allocating the centered matrix.
    pub(crate) fn reduced_matrix(&self) -> Result<SelectedReducedA<'_>, AkitaError> {
        self.binding.validate()?;
        if self.a_coefficients.len() != 6 * 4096 * 648
            || self.a_coefficients.iter().any(|&v| v >= MODULUS)
        {
            return Err(AkitaError::InvalidProof);
        }
        Ok(SelectedReducedA {
            binding: &self.binding,
            coefficients: &self.a_coefficients,
        })
    }
}

impl CpuSelectedRootRelation {
    /// Actual centered selected A, in canonical row/column/natural order.
    /// Only the cap-owned source constructor can install the canonical bytes.
    pub fn centered_matrix(&self) -> Result<Vec<Vec<[i128; 648]>>, AkitaError> {
        self.binding.validate()?;
        if self.a_coefficients.len() != 6 * 4096 * 648
            || self.a_coefficients.iter().any(|&v| v >= MODULUS)
        {
            return Err(AkitaError::InvalidProof);
        }
        self.a_coefficients
            .chunks_exact(4096 * 648)
            .map(|row| {
                row.chunks_exact(648)
                    .map(|entry| {
                        let mut out = [0; 648];
                        for (slot, &v) in out.iter_mut().zip(entry) {
                            *slot = centered(v);
                        }
                        Ok(out)
                    })
                    .collect()
            })
            .collect()
    }

    /// rem_Psi(A Z - sum_c iota(c_c) T_c), as exact integers. Honest
    /// construction checks q28 divisibility AND the frozen L_R bound. Verifier
    /// soundness still requires the independent J projection and root opening.
    pub fn residuals(&self) -> Result<Vec<[i128; 648]>, AkitaError> {
        self.binding.validate()?;
        if self.response.len() != 4096
            || self.images.len() != 256 * 6
            || self.a_coefficients.len() != 6 * 4096 * 648
        {
            return Err(AkitaError::InvalidProof);
        }
        let modulus = (-Prime128OffsetA7F7::one())
            .to_u128_checked()
            .and_then(|v| v.checked_add(1))
            .ok_or(AkitaError::InvalidProof)?;
        if ROOT_RESIDUAL_BOUND >= modulus / 2 {
            return Err(AkitaError::InvalidProof);
        }
        // Removing zero operands changes no coefficient, ring or domain. It
        // avoids a full transform allocation for sparse honest fixtures.
        let active = self
            .response
            .iter()
            .enumerate()
            .filter_map(|(i, row)| row.iter().any(|&v| v != 0).then_some(i))
            .collect::<Vec<_>>();
        let response = active
            .iter()
            .map(|&i| auxiliary_ring(&self.response[i]))
            .collect::<Result<Vec<_>, _>>()?;
        let embedded = self
            .layout
            .scalar_challenges(&self.challenges)?
            .iter()
            .map(|scalar| {
                auxiliary_ring(&pack_signed_components(&[
                    *scalar, [0; 162], [0; 162], [0; 162],
                ])?)
            })
            .collect::<Result<Vec<_>, AkitaError>>()?;
        let mut builder = TrinomialRelationQuotientBuilder::new(&response, &embedded)?;
        let mut out = Vec::with_capacity(6);
        for rank in 0..6 {
            let matrix = active
                .iter()
                .map(|&column| {
                    let start = (rank * 4096 + column) * 648;
                    let values = self
                        .a_coefficients
                        .get(start..start + 648)
                        .ok_or(AkitaError::InvalidProof)?;
                    let mut row = [0; 648];
                    for (slot, &value) in row.iter_mut().zip(values) {
                        if value >= MODULUS {
                            return Err(AkitaError::InvalidProof);
                        }
                        *slot = centered(value);
                    }
                    auxiliary_ring(&row)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let images = (0..256)
                .map(|column| {
                    auxiliary_ring(&self.images[column * 6 + rank].centered().map(i128::from))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let (remainder, _) = builder.decompose(&matrix, &images)?;
            let mut row = [0; 648];
            for (slot, &value) in row.iter_mut().zip(remainder.coefficients()) {
                *slot = lift_auxiliary(value, modulus, ROOT_RESIDUAL_BOUND)?;
                if *slot % i128::from(MODULUS) != 0 {
                    return Err(AkitaError::InvalidInput(
                        "selected residual not divisible by q28".into(),
                    ));
                }
            }
            out.push(row);
        }
        Ok(out)
    }
}

fn centered(value: u32) -> i128 {
    if value > MODULUS / 2 {
        i128::from(value) - i128::from(MODULUS)
    } else {
        i128::from(value)
    }
}
