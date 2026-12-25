//! Terminal response encoding of the projected L2 norm check (#538): the
//! integer width of the decoded terminal `z` cells and the Golomb-Rice width
//! of their payload, both schedule constants
//! (`specs/projected-l2-norm-check.md`, "Protocol: terminal response
//! encoding").

use akita_error::AkitaError;

use crate::descriptor_bytes::push_u128;
use crate::sis::TERMINAL_RESPONSE_WIRE_LINF_LIMIT;
use crate::tail_golomb_rice_low_bits::golomb_rice_abs_sum_payload_bytes;

/// Largest coefficient magnitude of an `I32` terminal cell: `2^31 - 2^15 - 1`,
/// the largest magnitude whose balanced radix-`2^16` split has both limbs in
/// `i16`. The verifier computes `A * z` for `I32` cells as two products of its
/// signed-i16 kernel.
pub const TERMINAL_I32_CELL_LIMIT: u128 = (1 << 31) - (1 << 15) - 1;

/// Integer width of a terminal group's decoded `z` cells, a schedule
/// constant. No proof carries it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum TerminalCoeffWidth {
    /// Signed 16-bit cells. Every terminal has them unless the catalog's
    /// terminal response policy fixes `I32` cells for an L2-route terminal
    /// ([`TerminalResponsePolicyId::l2_route_coeff_width`]).
    #[default]
    I16,
    /// Extension: projected L2 norm check (#538). Admitted only with the
    /// `projected-l2` feature, on an L2-route terminal.
    ///
    /// Signed 32-bit cells, each at most `x_term` in magnitude, with `x_term`
    /// above `i16::MAX` and at most [`TERMINAL_I32_CELL_LIMIT`].
    I32 { x_term: u128 },
}

impl TerminalCoeffWidth {
    #[must_use]
    pub const fn is_i16(&self) -> bool {
        matches!(self, Self::I16)
    }

    /// The narrowest width whose cells hold every coefficient of magnitude
    /// at most `x_term`: `I16` when `x_term` is at most `i16::MAX`, otherwise
    /// `I32` with `x_term`.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when `x_term` exceeds
    /// [`TERMINAL_I32_CELL_LIMIT`].
    pub fn of_coefficient_bound(x_term: u128) -> Result<Self, AkitaError> {
        if x_term <= TERMINAL_RESPONSE_WIRE_LINF_LIMIT {
            return Ok(Self::I16);
        }
        if x_term > TERMINAL_I32_CELL_LIMIT {
            return Err(AkitaError::InvalidSetup(
                "terminal coefficient bound exceeds the i32 cell limit".into(),
            ));
        }
        Ok(Self::I32 { x_term })
    }

    /// Reject a width this build does not admit or whose bound is outside
    /// the `I32` range.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] for `I32` without the
    /// `projected-l2` feature, or with `x_term` at most `i16::MAX` or above
    /// [`TERMINAL_I32_CELL_LIMIT`].
    pub fn validate(self) -> Result<(), AkitaError> {
        let Self::I32 { x_term } = self else {
            return Ok(());
        };
        if !cfg!(feature = "projected-l2") {
            return Err(AkitaError::InvalidSetup(
                "terminal i32 cells require the projected-l2 feature".into(),
            ));
        }
        if x_term <= TERMINAL_RESPONSE_WIRE_LINF_LIMIT || x_term > TERMINAL_I32_CELL_LIMIT {
            return Err(AkitaError::InvalidSetup(
                "terminal i32 cell bound is outside the i32 cell range".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn append_descriptor_bytes(self, bytes: &mut Vec<u8>) {
        match self {
            Self::I16 => bytes.push(0),
            Self::I32 { x_term } => {
                bytes.push(1);
                push_u128(bytes, x_term);
            }
        }
    }
}

/// Integer type of one decoded terminal `z` cell.
pub trait TerminalCell: Copy + Into<i64> + TryFrom<i64> + Send + Sync + 'static {
    /// Largest coefficient magnitude the type carries as a terminal cell.
    const LIMIT: u128;

    /// Whether cells of a group scheduled at `width` decode into this type.
    fn holds(width: TerminalCoeffWidth) -> bool;
}

impl TerminalCell for i16 {
    const LIMIT: u128 = TERMINAL_RESPONSE_WIRE_LINF_LIMIT;

    fn holds(width: TerminalCoeffWidth) -> bool {
        width.is_i16()
    }
}

impl TerminalCell for i32 {
    const LIMIT: u128 = TERMINAL_I32_CELL_LIMIT;

    fn holds(width: TerminalCoeffWidth) -> bool {
        !width.is_i16()
    }
}

/// The Golomb-Rice constants of a terminal group's `z` payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TerminalRiceEncoding {
    pub z_rice_low_bits: u32,
    pub z_payload_bytes: usize,
}

/// How the planner encodes a direct terminal response. Part of catalog
/// identity (`policy_digest`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerminalResponsePolicyId {
    /// `I16` cells, and the Golomb-Rice low-bit width and byte budget that the
    /// encoding scale fixes (`wire_rice_low_bits`).
    I16CellsScaleRiceV1,
    /// Extension: projected L2 norm check (#538). Admitted only with the
    /// `projected-l2` feature.
    ///
    /// An L2-route terminal takes the cell width [`Self::l2_route_coeff_width`]
    /// and the Rice encoding [`Self::l2_route_rice_encoding`] fix, which
    /// schedule validation recomputes. A Linf-route terminal takes `I16`
    /// cells and the scale-derived encoding.
    I32CellsSearchedRiceV1,
}

impl TerminalResponsePolicyId {
    /// Stable identity tag.
    #[must_use]
    pub const fn tag(self) -> u32 {
        match self {
            Self::I16CellsScaleRiceV1 => 0,
            Self::I32CellsSearchedRiceV1 => 1,
        }
    }

    /// Reject a policy this build does not admit.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] for `I32CellsSearchedRiceV1` in a
    /// build without the `projected-l2` feature.
    pub fn validate(self) -> Result<(), AkitaError> {
        if self == Self::I32CellsSearchedRiceV1 && !cfg!(feature = "projected-l2") {
            return Err(AkitaError::InvalidSetup(
                "terminal i32 cells require the projected-l2 feature".into(),
            ));
        }
        Ok(())
    }

    /// The Rice encoding the policy fixes for an L2-route terminal of
    /// `z_coords` coefficients at `response_l2_sq_cap`, or `None` when the
    /// encoding scale fixes it.
    ///
    /// Under `I32CellsSearchedRiceV1` the low-bit width `k*` is the least
    /// `k < 64` minimizing the Cauchy-Schwarz payload bound `P(k)`
    /// (`golomb_rice_l2_planner_payload_bytes`), and the byte budget is
    /// `P(k*)`. Every response within the L2 cap encodes within `P(k)` at
    /// every `k`, so the budget refuses no honest response.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when this build does not admit the
    /// policy or `P(k)` overflows at every `k`.
    pub fn l2_route_rice_encoding(
        self,
        z_coords: usize,
        response_l2_sq_cap: u128,
    ) -> Result<Option<TerminalRiceEncoding>, AkitaError> {
        if self == Self::I16CellsScaleRiceV1 {
            return Ok(None);
        }
        self.validate()?;
        let overflow = || AkitaError::InvalidSetup("terminal L2 payload bound overflows".into());
        let sum_abs_bound = u128::try_from(z_coords)
            .ok()
            .and_then(|z_coords| z_coords.checked_mul(response_l2_sq_cap))
            .ok_or_else(overflow)?
            .isqrt();
        let (z_payload_bytes, z_rice_low_bits) = (0..u64::BITS)
            .filter_map(|rice_low_bits| {
                golomb_rice_abs_sum_payload_bytes(z_coords, sum_abs_bound, rice_low_bits)
                    .map(|bytes| (bytes, rice_low_bits))
            })
            .min()
            .ok_or_else(overflow)?;
        Ok(Some(TerminalRiceEncoding {
            z_rice_low_bits,
            z_payload_bytes,
        }))
    }

    /// The cell width the policy fixes for an L2-route terminal at
    /// `response_l2_sq_cap` whose honest response coefficients are at most
    /// `response_beta_inf` in magnitude.
    ///
    /// Under `I32CellsSearchedRiceV1` the width is
    /// [`TerminalCoeffWidth::of_coefficient_bound`] of
    /// `X_term = min(⌊√response_l2_sq_cap⌋, β_∞)`: a response within the L2
    /// cap has every coefficient within `⌊√response_l2_sq_cap⌋`, and an honest
    /// response within `β_∞`, so the width refuses no honest response. The
    /// default policy fixes `I16` and never reads `response_beta_inf`.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when this build does not admit the
    /// policy or `X_term` exceeds [`TERMINAL_I32_CELL_LIMIT`], and the error of
    /// `response_beta_inf`.
    pub fn l2_route_coeff_width(
        self,
        response_l2_sq_cap: u128,
        response_beta_inf: impl FnOnce() -> Result<u128, AkitaError>,
    ) -> Result<TerminalCoeffWidth, AkitaError> {
        if self == Self::I16CellsScaleRiceV1 {
            return Ok(TerminalCoeffWidth::I16);
        }
        self.validate()?;
        TerminalCoeffWidth::of_coefficient_bound(
            response_l2_sq_cap.isqrt().min(response_beta_inf()?),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tail_golomb_rice_low_bits::golomb_rice_l2_planner_payload_bytes;

    const I16_LIMIT: u128 = i16::MAX as u128;

    #[test]
    fn coefficient_bound_selects_i32_exactly_above_i16_and_needs_projected_l2() {
        assert_eq!(
            TerminalCoeffWidth::of_coefficient_bound(I16_LIMIT).unwrap(),
            TerminalCoeffWidth::I16
        );
        let wide = TerminalCoeffWidth::of_coefficient_bound(I16_LIMIT + 1).unwrap();
        assert_eq!(
            wide,
            TerminalCoeffWidth::I32 {
                x_term: I16_LIMIT + 1
            }
        );
        assert!(TerminalCoeffWidth::of_coefficient_bound(TERMINAL_I32_CELL_LIMIT + 1).is_err());
        let policy = TerminalResponsePolicyId::I32CellsSearchedRiceV1.validate();
        if cfg!(feature = "projected-l2") {
            wide.validate().unwrap();
            policy.unwrap();
        } else {
            assert!(matches!(wide.validate(), Err(AkitaError::InvalidSetup(_))));
            assert!(matches!(policy, Err(AkitaError::InvalidSetup(_))));
        }
        for x_term in [I16_LIMIT, TERMINAL_I32_CELL_LIMIT + 1] {
            assert!(TerminalCoeffWidth::I32 { x_term }.validate().is_err());
        }
    }

    #[test]
    fn searched_l2_width_bounds_cells_by_the_smaller_of_the_cap_root_and_beta_inf() {
        let unread = || -> Result<u128, AkitaError> { panic!("the default policy reads no bound") };
        assert_eq!(
            TerminalResponsePolicyId::I16CellsScaleRiceV1
                .l2_route_coeff_width(u128::MAX, unread)
                .unwrap(),
            TerminalCoeffWidth::I16
        );
        let searched = TerminalResponsePolicyId::I32CellsSearchedRiceV1;
        let cap = 100_000u128.pow(2);
        if searched.validate().is_err() {
            assert!(matches!(
                searched.l2_route_coeff_width(cap, || Ok(1)),
                Err(AkitaError::InvalidSetup(_))
            ));
            return;
        }
        for (beta_inf, coeff_width) in [
            (10_176, TerminalCoeffWidth::I16),
            (50_000, TerminalCoeffWidth::I32 { x_term: 50_000 }),
            (200_000, TerminalCoeffWidth::I32 { x_term: 100_000 }),
        ] {
            assert_eq!(
                searched.l2_route_coeff_width(cap, || Ok(beta_inf)).unwrap(),
                coeff_width
            );
        }
        assert!(searched
            .l2_route_coeff_width(u128::MAX, || Ok(TERMINAL_I32_CELL_LIMIT + 1))
            .is_err());
    }

    #[test]
    fn searched_l2_encoding_takes_the_least_minimizing_width_and_its_bound() {
        let z_coords = 16_384;
        let searched = TerminalResponsePolicyId::I32CellsSearchedRiceV1;
        if searched.validate().is_err() {
            assert!(matches!(
                searched.l2_route_rice_encoding(z_coords, 1),
                Err(AkitaError::InvalidSetup(_))
            ));
            return;
        }
        let bound = |l2_sq_cap, bits| {
            golomb_rice_l2_planner_payload_bytes(z_coords, l2_sq_cap, bits).unwrap()
        };
        for l2_sq_cap in [30_000u128.pow(2), z_coords as u128 * 1_000u128.pow(2)] {
            let encoding = searched
                .l2_route_rice_encoding(z_coords, l2_sq_cap)
                .unwrap()
                .unwrap();
            let k = encoding.z_rice_low_bits;
            assert_eq!(encoding.z_payload_bytes, bound(l2_sq_cap, k));
            assert!((0..k).all(|bits| bound(l2_sq_cap, bits) > bound(l2_sq_cap, k)));
            assert!((k..u64::BITS).all(|bits| bound(l2_sq_cap, bits) >= bound(l2_sq_cap, k)));
        }
        assert_eq!(
            TerminalResponsePolicyId::I16CellsScaleRiceV1
                .l2_route_rice_encoding(z_coords, 1)
                .unwrap(),
            None
        );
    }
}
