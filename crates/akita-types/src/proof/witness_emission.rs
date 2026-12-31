//! Canonical physical emission of recursive witness coefficient planes.

use akita_error::AkitaError;

use crate::proof::DigitBlocks;
use akita_params::WitnessUnitLayout;

/// Destination for canonical witness coefficient emission.
pub trait WitnessCoefficientSink {
    /// Write a contiguous coefficient span at its physical witness offset.
    /// The span may contain multiple consecutive coefficient planes.
    fn write_coefficients(&mut self, start: usize, coefficients: &[i8]) -> Result<(), AkitaError>;
}

impl WitnessCoefficientSink for [i8] {
    fn write_coefficients(&mut self, start: usize, coefficients: &[i8]) -> Result<(), AkitaError> {
        let end = start
            .checked_add(coefficients.len())
            .ok_or_else(|| AkitaError::InvalidSetup("witness coefficient end overflow".into()))?;
        self.get_mut(start..end)
            .ok_or_else(|| {
                AkitaError::InvalidInput("witness coefficient span exceeds its destination".into())
            })?
            .copy_from_slice(coefficients);
        Ok(())
    }
}

impl WitnessCoefficientSink for Vec<i8> {
    fn write_coefficients(&mut self, start: usize, coefficients: &[i8]) -> Result<(), AkitaError> {
        self.as_mut_slice().write_coefficients(start, coefficients)
    }
}

/// Emit one group's role-native E planes at canonical witness addresses.
pub fn emit_witness_e_planes<const D_ROLE: usize>(
    out: &mut impl WitnessCoefficientSink,
    unit: &WitnessUnitLayout,
    source_physical_width: usize,
    num_claims: usize,
    depth_open: usize,
    digits: &DigitBlocks,
) -> Result<(), AkitaError> {
    let role_subcolumns =
        akita_params::OpeningDUnit::new(source_physical_width, D_ROLE)?.ring_elements;
    let source_units = unit.num_d_units_per_claim();
    digits.ensure_stride::<D_ROLE>()?;
    let expected = num_claims
        .checked_mul(source_units)
        .and_then(|n| n.checked_mul(role_subcolumns))
        .and_then(|n| n.checked_mul(depth_open))
        .ok_or_else(|| AkitaError::InvalidSetup("witness E source length overflow".into()))?;
    if digits.total_planes() != expected {
        return Err(AkitaError::InvalidSize {
            expected,
            actual: digits.total_planes(),
        });
    }
    let flat = digits.typed_planes::<D_ROLE>()?;
    if unit.e_geometry().physical_coefficient_width() != source_physical_width {
        return Err(AkitaError::InvalidSetup(
            "witness E source width disagrees with resolved geometry".into(),
        ));
    }
    let planes_per_unit = role_subcolumns
        .checked_mul(depth_open)
        .ok_or_else(|| AkitaError::InvalidSetup("witness E source stride overflow".into()))?;
    if unit.num_live_blocks() == 0 {
        return Ok(());
    }
    for claim in 0..num_claims {
        let source = unit_claim_planes(
            unit.d_unit_range(),
            claim,
            source_units,
            planes_per_unit,
            flat,
        )?;
        let destination = unit.e_coefficient_index(
            D_ROLE,
            num_claims,
            depth_open,
            claim,
            unit.global_block_start(),
            0,
            0,
            0,
        )?;
        out.write_coefficients(destination, source.as_flattened())?;
    }
    Ok(())
}

/// Emit one group's role-native T planes at canonical witness addresses.
#[allow(clippy::too_many_arguments)]
pub fn emit_witness_t_planes<const D_A: usize, const D_ROLE: usize>(
    out: &mut impl WitnessCoefficientSink,
    unit: &WitnessUnitLayout,
    num_claims: usize,
    n_a: usize,
    depth_outer: usize,
    digits: &DigitBlocks,
    source_num_live_blocks: usize,
) -> Result<(), AkitaError> {
    if !D_A.is_multiple_of(D_ROLE) {
        return Err(AkitaError::InvalidSetup(
            "witness T dimensions must satisfy D_ROLE | D_A".into(),
        ));
    }
    digits.ensure_stride::<D_ROLE>()?;
    let role_subcolumns = D_A / D_ROLE;
    let expected = num_claims
        .checked_mul(source_num_live_blocks)
        .and_then(|n| n.checked_mul(n_a))
        .and_then(|n| n.checked_mul(role_subcolumns))
        .and_then(|n| n.checked_mul(depth_outer))
        .ok_or_else(|| AkitaError::InvalidSetup("witness T source length overflow".into()))?;
    if digits.total_planes() != expected {
        return Err(AkitaError::InvalidSize {
            expected,
            actual: digits.total_planes(),
        });
    }
    let flat = digits.typed_planes::<D_ROLE>()?;
    let planes_per_block = n_a
        .checked_mul(role_subcolumns)
        .and_then(|n| n.checked_mul(depth_outer))
        .ok_or_else(|| AkitaError::InvalidSetup("witness T source stride overflow".into()))?;
    if unit.num_live_blocks() == 0 {
        return Ok(());
    }
    for claim in 0..num_claims {
        let source = unit_claim_planes(
            unit.global_block_range(),
            claim,
            source_num_live_blocks,
            planes_per_block,
            flat,
        )?;
        let destination = unit.t_coefficient_index(
            D_A,
            D_ROLE,
            num_claims,
            n_a,
            depth_outer,
            claim,
            unit.global_block_start(),
            0,
            0,
            0,
            0,
        )?;
        out.write_coefficients(destination, source.as_flattened())?;
    }
    Ok(())
}

/// Slice one claim's contiguous run of D units (E) or witness blocks (T).
fn unit_claim_planes<const D: usize>(
    entries: std::ops::Range<usize>,
    claim: usize,
    entries_per_claim: usize,
    planes_per_entry: usize,
    flat: &[[i8; D]],
) -> Result<&[[i8; D]], AkitaError> {
    if entries.end > entries_per_claim {
        return Err(AkitaError::InvalidSize {
            expected: entries_per_claim,
            actual: entries.end,
        });
    }
    let start = claim
        .checked_mul(entries_per_claim)
        .and_then(|entry| entry.checked_add(entries.start))
        .and_then(|entry| entry.checked_mul(planes_per_entry));
    let count = entries.len().checked_mul(planes_per_entry);
    start
        .zip(count)
        .and_then(|(start, count)| flat.get(start..start.checked_add(count)?))
        .ok_or_else(|| AkitaError::InvalidSetup("witness source planes exceed the source".into()))
}
