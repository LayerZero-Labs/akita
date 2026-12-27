//! Terminal witness segment layout and scheduled payload sizing.

use akita_error::AkitaError;
use akita_serialization::{SerializationError, Valid};

use crate::descriptor_bytes::{push_u128, push_u32, push_usize};
use crate::tail_golomb_rice_low_bits::{
    rice_low_bits_for_cap, tail_z_planner_bits_per_coord, wire_rice_low_bits,
};
use crate::wire_limits::{checked_shape_len, checked_shape_sequence_len};
use crate::{
    ChallengeFilter, TerminalCoeffWidth, TerminalFoldParams, TerminalResponsePolicyId,
    TerminalRiceEncoding,
};

/// Digest bytes each terminal group sends in place of the last live block of
/// `e` and of `t`, which the verifier recomputes from the relation it
/// completes.
pub const TERMINAL_BLOCK_DIGEST_BYTES: usize = 2 * akita_transcript::FIELD_DIGEST_BYTES;

/// Live terminal blocks whose `e` and `t` rings travel on the wire: every live
/// block but the last.
///
/// Returns `None` when the terminal has no live block to recompute.
#[must_use]
pub const fn terminal_sent_blocks(live_blocks: usize) -> Option<usize> {
    live_blocks.checked_sub(1)
}

/// Whether this build speaks the dev protocol instead of the current one.
///
/// The `dev-protocol` feature turns on every wire-format change that `dev`
/// carries and `main` does not. Each change gets its own constant, set from
/// this one, so code names the change it depends on. Each protocol has its
/// own schedule set.
pub const DEV_PROTOCOL: bool = cfg!(feature = "dev-protocol");

/// Directory under the workspace `artifacts/` whose schedules are priced for
/// this build's protocol.
pub const SCHEDULE_ARTIFACT_SET: &str = if DEV_PROTOCOL {
    "schedules-dev"
} else {
    "schedules"
};

/// Snapshot under the workspace `artifacts/` that records
/// [`SCHEDULE_ARTIFACT_SET`].
pub const SCHEDULE_CATALOG_SNAPSHOT: &str = if DEV_PROTOCOL {
    "schedule-catalog-dev.tsv"
} else {
    "schedule-catalog.tsv"
};

/// Public segment geometry for a transparent terminal witness.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TailSegmentLayout {
    pub ring_dimension: usize,
    /// Per-group terminal segments in witness order. Scalar/single-group tails
    /// are represented as exactly one group.
    pub groups: Vec<TailSegmentGroupLayout>,
    /// Logical digit-plane length used for schedule sizing.
    pub logical_num_elems: usize,
}

/// Per-group terminal segment geometry.
///
/// A group with `I16` cells and the unfiltered draw keeps the six-field
/// stored form; `stored_form` describes where each format carries an `I32`
/// width and a certified filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TailSegmentGroupLayout {
    pub z_coords: usize,
    /// Field elements of `e` on the wire, covering
    /// [`terminal_sent_blocks`] blocks.
    pub e_field_elems: usize,
    /// Field elements of `t` on the wire, covering the same blocks as `e`.
    pub t_field_elems: usize,
    /// Verifier-enforced coefficient cap for a terminal Linf route.
    ///
    /// `None` means the terminal uses the complete L2 check instead. The wire
    /// still requires canonical Golomb-Rice encoding within `z_payload_bytes`
    /// and coefficients within [`Self::z_coefficient_cap`] when it is set,
    /// otherwise the `i16` range.
    pub z_linf_cap: Option<u128>,
    /// Exact Golomb-Rice remainder width used on the wire.
    pub z_rice_low_bits: u32,
    /// Scheduled byte budget for this group's Golomb-coded z payload.
    pub z_payload_bytes: usize,
    /// Extension seam: projected L2 norm check (#538). Integer width of the
    /// decoded `z` cells: `I16` unless the catalog's terminal response policy
    /// fixes `I32` cells for an L2-route terminal
    /// ([`crate::FoldSchedule::fix_terminal_coeff_width`]).
    pub coeff_width: TerminalCoeffWidth,
    /// Extension seam: projected L2 norm check (#538). The filter choice of
    /// the terminal fold's draw when it reads a projected-L2 witness
    /// ([`crate::FoldSchedule::terminal_fold_challenge_rule`]). A certified
    /// choice belongs to a layout's only group, which has no Linf cap
    /// ([`TailSegmentLayout::check_challenge_filter`]); a terminal reading
    /// digits stores `Unfiltered` ([`crate::FoldSchedule::validate_structure`]).
    pub challenge_filter: ChallengeFilter,
}

impl TailSegmentGroupLayout {
    /// Coefficient bound that decoding enforces within the cell type: the
    /// Linf cap, or an `I32` group's `X_term`.
    #[must_use]
    pub const fn z_coefficient_cap(&self) -> Option<u128> {
        match self.coeff_width {
            TerminalCoeffWidth::I16 => self.z_linf_cap,
            TerminalCoeffWidth::I32 { x_term } => Some(x_term),
        }
    }
}

/// Shape of the clear terminal response payload.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TerminalResponseShape {
    pub layout: TailSegmentLayout,
}

impl TailSegmentLayout {
    /// Append canonical Fiat-Shamir descriptor bytes (fixed little-endian).
    ///
    /// Single source of truth for the layout field order shared by the
    /// schedule digest and [`AkitaSerialize`].
    pub(crate) fn append_descriptor_bytes(&self, bytes: &mut Vec<u8>) {
        push_usize(bytes, self.ring_dimension);
        push_usize(bytes, self.groups.len());
        for group in &self.groups {
            push_usize(bytes, group.z_coords);
            push_usize(bytes, group.e_field_elems);
            push_usize(bytes, group.t_field_elems);
            push_u128(bytes, group.z_linf_cap.unwrap_or(0));
            push_u32(bytes, group.z_rice_low_bits);
            push_usize(bytes, group.z_payload_bytes);
        }
        push_usize(bytes, self.logical_num_elems);
        // Extension seam: projected L2 norm check (#538). Appended only when a
        // group has `I32` cells, so a layout of `I16` groups writes none.
        if self.groups.iter().any(|group| !group.coeff_width.is_i16()) {
            for group in &self.groups {
                group.coeff_width.append_descriptor_bytes(bytes);
            }
        }
        // A certified group is a layout's only group, so its one byte follows
        // a fixed-length prefix.
        if let [group] = self.groups.as_slice() {
            if !group.challenge_filter.is_unfiltered() {
                bytes.push(group.challenge_filter.descriptor_byte());
            }
        }
    }

    /// The filter choice its groups store
    /// ([`TailSegmentGroupLayout::challenge_filter`]): a certified choice
    /// belongs to a layout's only group ([`Self::check_challenge_filter`]),
    /// so any other layout is unfiltered.
    #[must_use]
    pub fn challenge_filter(&self) -> ChallengeFilter {
        match self.groups.as_slice() {
            [group] => group.challenge_filter,
            _ => ChallengeFilter::Unfiltered,
        }
    }

    /// Check that a certified filter choice is a layout's only group's, on a
    /// group without a Linf cap.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] for a certified group beside
    /// another or with a Linf cap.
    pub(crate) fn check_challenge_filter(&self) -> Result<(), AkitaError> {
        let certified = self
            .groups
            .iter()
            .any(|group| !group.challenge_filter.is_unfiltered());
        if certified && !matches!(self.groups.as_slice(), [group] if group.z_linf_cap.is_none()) {
            return Err(AkitaError::InvalidSetup(
                "a certified terminal challenge filter outside a one-group layout without a \
                 Linf cap"
                    .into(),
            ));
        }
        Ok(())
    }

    #[must_use]
    pub fn z_coords(&self) -> usize {
        self.groups
            .iter()
            .fold(0usize, |total, group| total.saturating_add(group.z_coords))
    }

    #[must_use]
    pub fn e_field_elems(&self) -> usize {
        self.groups.iter().fold(0usize, |total, group| {
            total.saturating_add(group.e_field_elems)
        })
    }

    #[must_use]
    pub fn t_field_elems(&self) -> usize {
        self.groups.iter().fold(0usize, |total, group| {
            total.saturating_add(group.t_field_elems)
        })
    }

    #[must_use]
    pub fn z_payload_bytes(&self) -> usize {
        self.groups.iter().fold(0usize, |total, group| {
            total.saturating_add(group.z_payload_bytes)
        })
    }
}

impl Valid for TailSegmentLayout {
    fn check(&self) -> Result<(), SerializationError> {
        if self.ring_dimension == 0 {
            return Err(SerializationError::InvalidData(
                "tail segment layout has zero ring dimension".to_string(),
            ));
        }
        if self.groups.is_empty() {
            return Err(SerializationError::InvalidData(
                "tail segment layout has no groups".to_string(),
            ));
        }
        checked_shape_sequence_len(self.groups.len())?;
        checked_shape_len(self.logical_num_elems)?;
        let mut z_coords = 0usize;
        let mut e_field_elems = 0usize;
        let mut t_field_elems = 0usize;
        let mut z_payload_bytes = 0usize;
        for group in &self.groups {
            if group.z_coords == 0 {
                return Err(SerializationError::InvalidData(
                    "tail segment group has zero z_coords".to_string(),
                ));
            }
            if group.z_linf_cap == Some(0)
                || group.z_rice_low_bits >= 64
                || group.coeff_width.validate().is_err()
                || (!group.coeff_width.is_i16() && group.z_linf_cap.is_some())
            {
                return Err(SerializationError::InvalidData(
                    "tail segment group has invalid z wire parameters".to_string(),
                ));
            }
            z_coords = z_coords.checked_add(group.z_coords).ok_or_else(|| {
                SerializationError::InvalidData("tail z coordinate count overflow".to_string())
            })?;
            e_field_elems = e_field_elems
                .checked_add(group.e_field_elems)
                .ok_or_else(|| {
                    SerializationError::InvalidData("tail e field count overflow".to_string())
                })?;
            t_field_elems = t_field_elems
                .checked_add(group.t_field_elems)
                .ok_or_else(|| {
                    SerializationError::InvalidData("tail t field count overflow".to_string())
                })?;
            z_payload_bytes = z_payload_bytes
                .checked_add(group.z_payload_bytes)
                .ok_or_else(|| {
                    SerializationError::InvalidData("tail z payload budget overflow".to_string())
                })?;
        }
        checked_shape_len(z_coords)?;
        checked_shape_len(e_field_elems)?;
        checked_shape_len(t_field_elems)?;
        checked_shape_len(z_payload_bytes)?;
        self.check_challenge_filter()
            .map_err(|error| SerializationError::InvalidData(error.to_string()))
    }
}

impl TerminalResponseShape {
    /// Derive the scalar terminal response directly from raw response
    /// coordinates. No `t`/`e` gadget-plane equivalent is introduced.
    ///
    /// `encoding_scale` selects the frozen Golomb parameters and payload byte
    /// budget. It is also the verifier cap for a Linf route. An L2 route emits
    /// no Linf cap and enforces only its complete response energy.
    ///
    /// Extension seam: projected L2 norm check (#538). `policy` may fix an L2
    /// route's Rice encoding instead
    /// ([`TerminalResponsePolicyId::l2_route_rice_encoding`]);
    /// [`TerminalResponsePolicyId::I16CellsScaleRiceV1`] takes the
    /// scale-derived encoding. The shape has `I16` cells: an L2 route's cell
    /// width depends on the witness bound of the fold the terminal reads,
    /// which [`crate::FoldSchedule::fix_terminal_coeff_width`] applies once
    /// the schedule is assembled.
    pub fn derive(
        params: &TerminalFoldParams,
        encoding_scale: u128,
        policy: TerminalResponsePolicyId,
    ) -> Result<Self, AkitaError> {
        if encoding_scale == 0 {
            return Err(AkitaError::InvalidSetup(
                "terminal response encoding scale must be nonzero".to_string(),
            ));
        }
        let d = params.d_a();
        let z_coords = params
            .inner_width()
            .checked_mul(d)
            .ok_or_else(|| AkitaError::InvalidSetup("terminal z coordinates overflow".into()))?;
        let sent_blocks = terminal_sent_blocks(params.blocks.live_blocks).ok_or_else(|| {
            AkitaError::InvalidSetup("terminal response has no live block".into())
        })?;
        let e_field_elems = sent_blocks
            .checked_mul(d)
            .ok_or_else(|| AkitaError::InvalidSetup("terminal e coordinates overflow".into()))?;
        let t_field_elems = sent_blocks
            .checked_mul(params.inner.matrix.output_rank())
            .and_then(|value| value.checked_mul(d))
            .ok_or_else(|| AkitaError::InvalidSetup("terminal t coordinates overflow".into()))?;
        let encoding = params
            .response_l2_sq_cap()
            .map(|cap| policy.l2_route_rice_encoding(z_coords, cap))
            .transpose()?
            .flatten()
            .unwrap_or_else(|| TerminalRiceEncoding {
                z_rice_low_bits: wire_rice_low_bits(encoding_scale),
                z_payload_bytes: z_payload_budget_from_cap(z_coords, encoding_scale),
            });
        let logical_num_elems = z_coords
            .checked_add(e_field_elems)
            .and_then(|value| value.checked_add(t_field_elems))
            .ok_or_else(|| {
                AkitaError::InvalidSetup("terminal response coordinates overflow".into())
            })?;
        Ok(Self {
            layout: TailSegmentLayout {
                ring_dimension: d,
                groups: vec![TailSegmentGroupLayout {
                    z_coords,
                    e_field_elems,
                    t_field_elems,
                    z_linf_cap: match params.inner.matrix.security_route() {
                        crate::sis::InnerCommitSecurityRoute::Linf(_) => Some(encoding_scale),
                        crate::sis::InnerCommitSecurityRoute::L2 { .. } => None,
                        crate::sis::InnerCommitSecurityRoute::LinfSmallModulus { .. } => {
                            return Err(AkitaError::InvalidSetup(
                                "terminal fold cannot use a small-modulus inner matrix".into(),
                            ));
                        }
                    },
                    z_rice_low_bits: encoding.z_rice_low_bits,
                    z_payload_bytes: encoding.z_payload_bytes,
                    coeff_width: TerminalCoeffWidth::I16,
                    challenge_filter: ChallengeFilter::Unfiltered,
                }],
                logical_num_elems,
            },
        })
    }

    /// Append canonical Fiat-Shamir descriptor bytes (fixed little-endian).
    pub(crate) fn append_descriptor_bytes(&self, bytes: &mut Vec<u8>) {
        self.layout.append_descriptor_bytes(bytes);
    }

    /// `self` with its one group storing the terminal draw's `filter`
    /// ([`TailSegmentGroupLayout::challenge_filter`]).
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when the layout has another group
    /// count.
    pub fn with_challenge_filter(mut self, filter: ChallengeFilter) -> Result<Self, AkitaError> {
        let [group] = self.layout.groups.as_mut_slice() else {
            return Err(AkitaError::InvalidSetup(
                "a terminal filter choice needs a response layout of one group".into(),
            ));
        };
        group.challenge_filter = filter;
        Ok(self)
    }
}

impl Valid for TerminalResponseShape {
    fn check(&self) -> Result<(), SerializationError> {
        self.layout.check()?;
        Ok(())
    }
}

impl TerminalResponseShape {
    /// Number of logical field elements represented by this shape.
    #[must_use]
    pub fn logical_num_elems(&self) -> usize {
        self.layout.logical_num_elems
    }
}

pub(crate) fn z_payload_budget_from_cap(z_coords: usize, cap: u128) -> usize {
    let low_bits_cap = rice_low_bits_for_cap(cap);
    let bits_per_coord = tail_z_planner_bits_per_coord(low_bits_cap);
    z_coords.saturating_mul(bits_per_coord).div_ceil(8)
}

/// Extension seam: projected L2 norm check (#538).
#[path = "tail_segments/stored_form.rs"]
mod stored_form;

#[cfg(test)]
#[path = "tail_segments/internal_tests.rs"]
mod internal_tests;
