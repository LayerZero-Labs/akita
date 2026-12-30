//! The stored form of a projected-L2 level: its pieces, parts and shifts,
//! its descriptor bytes, and its text and binary encodings.

use super::response_cap::{digit_range_cap, projected_digit_abs, response_top_plane};
use super::response_cap::{shifted_plane_cap, shifted_plane_cells};
use super::shift::FieldSegmentShiftForm;
use super::{response_plane_envelope, ChallengeFilter};
use crate::descriptor_bytes::{push_u128, push_u32, push_usize};
use crate::{CommittedGroupParams, GadgetDigits, SegmentBound};
use akita_error::AkitaError;

/// Domain tag of the stored form in a level descriptor, after the
/// setup-prefix flag byte. Without the form, a level's descriptor is followed
/// by a little-endian `u64` group count at the root, which these eight bytes
/// would make larger than any group limit, or by the D key's modulus-profile
/// tag at a recursive level, which is never `a`. So a level with the form
/// never encodes like one without it.
const DESCRIPTOR_TAG: &[u8] = b"akita-projected-l2-v1";

/// Added to the filter byte, the last byte of an unshifted form, when the
/// form shifts something; a byte of the shift flags then follows. An
/// unshifted form's filter byte is 0 or 1, so the two never encode alike.
const SHIFTS_PRESENT_OFFSET: u8 = 2;

/// Added to the filter byte when the form names a layout other than
/// [`ProjectedLayout::FourGroup`]; a byte of the shift flags and the
/// layout's byte then follow. The filter byte of a form without a layout is
/// below this, so no two forms encode alike.
const LAYOUT_PRESENT_OFFSET: u8 = 4;

/// The projection layout every part of a projected-L2 level plans in: the
/// family of certified topologies its plans may use.
///
/// Variants are append-only.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
pub enum ProjectedLayout {
    /// The four-group primaries `4 × (43, 40)` and `4 × (43, 43, 40)`, for
    /// `ν ≤ 30`.
    #[default]
    FourGroup,
    /// The four-layer primary `4 × (43, 43, 43, 40)`, over the 128-bit
    /// field for `ν ≤ 34`.
    FourLayer,
    /// The twelve-group topologies `12 × (15, …, 14)` of two to six layers,
    /// for `ν ≤ 30`.
    TwelveGroup,
}

impl ProjectedLayout {
    /// Whether this is the layout of a form that names none.
    #[must_use]
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    const fn descriptor_byte(self) -> u8 {
        match self {
            Self::FourGroup => 0,
            Self::FourLayer => 1,
            Self::TwelveGroup => 2,
        }
    }
}

/// Committed cells a stored piece covers.
///
/// The level's fold-digit count `δ` fixes how its response is covered: at
/// `δ = 1` by [`Self::Response`] pieces, at most one per part (the direct
/// route); above by pieces of the planes, [`Self::ResponsePlane`] (the
/// digit-norm route).
///
/// Variants are append-only.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum ProjectedCells {
    /// Response digits `I_Z`.
    Response,
    /// The response digits of one fold-digit plane, `I_{Z,plane}`.
    ResponsePlane {
        /// Fold-digit index, below the level's fold-digit count.
        plane: u32,
    },
    /// Opening digits `I_E`.
    Opening,
    /// Inner-image digits `I_T`.
    InnerImage,
}

impl ProjectedCells {
    fn append_descriptor_bytes(self, bytes: &mut Vec<u8>) {
        match self {
            Self::Response => bytes.push(0),
            Self::ResponsePlane { plane } => {
                bytes.push(1);
                push_u32(bytes, plane);
            }
            Self::Opening => bytes.push(2),
            Self::InnerImage => bytes.push(3),
        }
    }
}

/// One stored piece: the cells of `cells` whose offset from the start of their
/// segment lies in `[start, end)`, in projected part `part`, with squared-norm
/// cap `cap`. A [`ProjectedCells::ResponsePlane`] piece covers only its
/// plane's cells inside that span. On a level of several witness chunks a
/// segment is its chunks' segments in chunk order, and the level checks
/// require every piece to lie in one chunk's.
///
/// Every piece is a square set, whose exact squared norm the level proves and
/// the verifier holds to `cap`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectedPiece {
    pub cells: ProjectedCells,
    pub start: usize,
    pub end: usize,
    pub part: u32,
    pub cap: u128,
}

/// Stored constants of one projected part `P_j`. Its honest squared-norm cap
/// `H_j` is the sum of its pieces' caps, and its cell bound `X_j` comes from
/// [`CommittedGroupParams::projected_cell_bounds`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectedPart {
    /// `a_j`, the honest abort bits of the part's projection plan.
    pub honest_abort_bits: u32,
}

/// The shifts and flip bit the prover of a projected-L2 level sends
/// (`specs/projected-l2-norm-check.md`, Protocol: shifts and flip bits).
/// Without one the level's messages, transcript and stored encodings are
/// those of an unshifted level.
///
/// Text formats store the fields that are set; binary formats and the level
/// descriptor store one byte of flags ([`Self::flags`]). A form that shifts
/// only its response is `{"response":true}` in text and the byte `1`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ProjectedShifts {
    /// Whether the response digits `ẑ` decompose `z + T·1` for a public shift
    /// `T` the prover sends; the digit-norm route alone admits it.
    pub response: bool,
    /// Whether the committed compression digits `y'` stand for
    /// `y = (1 − 2f)·y' − f` for a public flip bit `f` the prover sends.
    pub compression_flip: bool,
    /// Whether the opening digits `ê` decompose `x̄ + T_E·1` for a public
    /// shift `T_E ∈ F_q` the prover sends with the level's opening payload
    /// (top-carry shift); a level after the root alone admits it.
    pub opening: bool,
    /// Whether the inner-image digits `t̂` decompose `x̄ + T_T·1` for a public
    /// shift `T_T ∈ F_q` the predecessor's prover sends in its shift message,
    /// after the binding that fixes `t̂` (top-carry shift); a projected-L2
    /// predecessor alone admits it.
    pub inner_image: bool,
}

/// [`ProjectedShifts::flags`] bit of [`ProjectedShifts::response`].
const RESPONSE_SHIFT_FLAG: u8 = 1;
/// [`ProjectedShifts::flags`] bit of [`ProjectedShifts::compression_flip`].
const COMPRESSION_FLIP_FLAG: u8 = 1 << 1;
/// [`ProjectedShifts::flags`] bit of [`ProjectedShifts::opening`].
const OPENING_SHIFT_FLAG: u8 = 1 << 2;
/// [`ProjectedShifts::flags`] bit of [`ProjectedShifts::inner_image`].
const INNER_IMAGE_SHIFT_FLAG: u8 = 1 << 3;

impl ProjectedShifts {
    /// Whether the level shifts nothing.
    #[must_use]
    pub const fn is_none(&self) -> bool {
        self.flags() == 0
    }

    /// Whether the level shifts `ẑ`, `ê` or `t̂`
    /// ([`ProjectedL2Shape::shifts_a_segment`](super::ProjectedL2Shape::shifts_a_segment)).
    #[must_use]
    pub const fn shifts_a_segment(&self) -> bool {
        self.response || self.opening || self.inner_image
    }

    /// One bit per field: bit 0 the response shift, bit 1 the compression
    /// flip bit, bit 2 the opening shift, bit 3 the inner-image shift.
    #[must_use]
    pub const fn flags(&self) -> u8 {
        let mut flags = 0;
        if self.response {
            flags |= RESPONSE_SHIFT_FLAG;
        }
        if self.compression_flip {
            flags |= COMPRESSION_FLIP_FLAG;
        }
        if self.opening {
            flags |= OPENING_SHIFT_FLAG;
        }
        if self.inner_image {
            flags |= INNER_IMAGE_SHIFT_FLAG;
        }
        flags
    }

    /// The shifts of `flags`; `None` when a bit names no field.
    #[must_use]
    pub const fn from_flags(flags: u8) -> Option<Self> {
        if flags
            & !(RESPONSE_SHIFT_FLAG
                | COMPRESSION_FLIP_FLAG
                | OPENING_SHIFT_FLAG
                | INNER_IMAGE_SHIFT_FLAG)
            != 0
        {
            return None;
        }
        Some(Self {
            response: flags & RESPONSE_SHIFT_FLAG != 0,
            compression_flip: flags & COMPRESSION_FLIP_FLAG != 0,
            opening: flags & OPENING_SHIFT_FLAG != 0,
            inner_image: flags & INNER_IMAGE_SHIFT_FLAG != 0,
        })
    }
}

/// [`ProjectedShifts`]' text form: the fields that are set.
#[derive(Default, serde::Serialize, serde::Deserialize)]
#[serde(rename = "ProjectedShifts", deny_unknown_fields)]
struct TextShifts {
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    response: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    compression_flip: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    opening: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    inner_image: bool,
}

impl serde::Serialize for ProjectedShifts {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if serializer.is_human_readable() {
            TextShifts {
                response: self.response,
                compression_flip: self.compression_flip,
                opening: self.opening,
                inner_image: self.inner_image,
            }
            .serialize(serializer)
        } else {
            serializer.serialize_u8(self.flags())
        }
    }
}

impl<'de> serde::Deserialize<'de> for ProjectedShifts {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        if deserializer.is_human_readable() {
            let text = TextShifts::deserialize(deserializer)?;
            return Ok(Self {
                response: text.response,
                compression_flip: text.compression_flip,
                opening: text.opening,
                inner_image: text.inner_image,
            });
        }
        let flags = u8::deserialize(deserializer)?;
        Self::from_flags(flags)
            .ok_or_else(|| serde::de::Error::custom("projected L2 shift flags name no shift"))
    }
}

/// Stored form of a projected-L2 level.
///
/// It names no response-norm route: the fold-digit count fixes it
/// ([`ProjectedCells`]). Every response cap derives from
/// [`Self::response_acceptance_cap`]: the level's checks reject a response
/// piece whose cap is not its derived envelope, and the level unless A's
/// stored `response_l2_sq_cap` equals the derived `cap_Z2`, the enforced cap
/// on the response's squared norm.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ProjectedL2Params {
    /// `Z_acc`, the cap on `‖z‖²` of the honest prover's acceptance event.
    pub response_acceptance_cap: u128,
    /// `log₂ B`, the radix of the response digits `ẑ`, which the level's
    /// fold-digit count `δ` counts. The opening digits `ê` keep
    /// `log_basis_open`; read through
    /// [`CommittedGroupParams::projected_response_digits`]. At `δ = 1` the
    /// response is its one digit and no bound, cap or price reads the radix,
    /// so the level checks hold it to its canonical value there,
    /// `log_basis_open`: the radix a digit-range level's single fold digit
    /// takes.
    pub response_log_basis: u32,
    /// The parts, in the order of the level's projections. The order of parts
    /// and pieces is not canonical; the level descriptor binds the stored one.
    pub parts: Vec<ProjectedPart>,
    /// The pieces, in the order of the level's square sets.
    pub pieces: Vec<ProjectedPiece>,
    /// Omitted in text formats when unfiltered, and read as unfiltered when
    /// absent.
    pub challenge_filter: ChallengeFilter,
    /// Omitted in text formats when the level shifts nothing, and read as no
    /// shift when absent.
    pub shifts: ProjectedShifts,
    /// Omitted in text formats when [`ProjectedLayout::FourGroup`], and read
    /// as it when absent.
    pub layout: ProjectedLayout,
}

/// The binary form's tail, in its challenge-filter position.
/// [`Self::Unfiltered`] and [`Self::Certified`] encode as the
/// [`ChallengeFilter`] they name; the third state adds the level's shifts, so
/// an unshifted form encodes as it would without them; the fourth adds a
/// layout other than [`ProjectedLayout::FourGroup`], so a form without one
/// encodes as it would without layouts.
///
/// Variants are append-only.
#[derive(Default, serde::Serialize, serde::Deserialize)]
enum BinaryFormTail {
    #[default]
    Unfiltered,
    Certified,
    Shifted {
        challenge_filter: ChallengeFilter,
        shifts: ProjectedShifts,
    },
    Laid {
        challenge_filter: ChallengeFilter,
        shifts: ProjectedShifts,
        layout: ProjectedLayout,
    },
}

/// A form's challenge filter, shifts and layout.
type FormTail = (ChallengeFilter, ProjectedShifts, ProjectedLayout);

impl BinaryFormTail {
    fn new((challenge_filter, shifts, layout): FormTail) -> Self {
        match (challenge_filter, shifts.is_none(), layout.is_default()) {
            (challenge_filter, _, false) => Self::Laid {
                challenge_filter,
                shifts,
                layout,
            },
            (ChallengeFilter::Unfiltered, true, true) => Self::Unfiltered,
            (ChallengeFilter::Certified, true, true) => Self::Certified,
            (challenge_filter, false, true) => Self::Shifted {
                challenge_filter,
                shifts,
            },
        }
    }

    /// `None` for a shifted tail that shifts nothing or a laid tail of the
    /// default layout, which no form encodes.
    fn split(self) -> Option<FormTail> {
        let default = ProjectedLayout::default();
        match self {
            Self::Unfiltered => Some((
                ChallengeFilter::Unfiltered,
                ProjectedShifts::default(),
                default,
            )),
            Self::Certified => Some((
                ChallengeFilter::Certified,
                ProjectedShifts::default(),
                default,
            )),
            Self::Shifted {
                challenge_filter,
                shifts,
            } => (!shifts.is_none()).then_some((challenge_filter, shifts, default)),
            Self::Laid {
                challenge_filter,
                shifts,
                layout,
            } => (!layout.is_default()).then_some((challenge_filter, shifts, layout)),
        }
    }
}

/// Text formats omit an unfiltered challenge filter, absent shifts and the
/// default layout. Binary formats are positional, so they always carry the
/// filter, in a tail that carries the shifts and layout too
/// (`BinaryFormTail`).
impl serde::Serialize for ProjectedL2Params {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;

        let text = serializer.is_human_readable();
        let mut state = serializer.serialize_struct("ProjectedL2Params", 7)?;
        state.serialize_field("response_acceptance_cap", &self.response_acceptance_cap)?;
        state.serialize_field("response_log_basis", &self.response_log_basis)?;
        state.serialize_field("parts", &self.parts)?;
        state.serialize_field("pieces", &self.pieces)?;
        if !text {
            state.serialize_field(
                "challenge_filter",
                &BinaryFormTail::new((self.challenge_filter, self.shifts, self.layout)),
            )?;
            state.skip_field("shifts")?;
            state.skip_field("layout")?;
            return state.end();
        }
        if self.challenge_filter.is_unfiltered() {
            state.skip_field("challenge_filter")?;
        } else {
            state.serialize_field("challenge_filter", &self.challenge_filter)?;
        }
        if self.shifts.is_none() {
            state.skip_field("shifts")?;
        } else {
            state.serialize_field("shifts", &self.shifts)?;
        }
        if self.layout.is_default() {
            state.skip_field("layout")?;
        } else {
            state.serialize_field("layout", &self.layout)?;
        }
        state.end()
    }
}

/// The stored fields, with `Filter` read in the `challenge_filter` position,
/// `Shifts` in the `shifts` position and `Layout` in the `layout` position.
#[derive(serde::Deserialize)]
#[serde(rename = "ProjectedL2Params", deny_unknown_fields)]
struct StoredForm<Filter, Shifts, Layout> {
    response_acceptance_cap: u128,
    response_log_basis: u32,
    parts: Vec<ProjectedPart>,
    pieces: Vec<ProjectedPiece>,
    #[serde(default)]
    challenge_filter: Filter,
    #[serde(default)]
    shifts: Shifts,
    #[serde(default)]
    layout: Layout,
}

/// The binary form's empty `shifts` and `layout` positions, which read no
/// bytes.
#[derive(Default, serde::Deserialize)]
struct NoBinaryField;

impl<Filter, Shifts, Layout> StoredForm<Filter, Shifts, Layout> {
    fn into_params(self, (challenge_filter, shifts, layout): FormTail) -> ProjectedL2Params {
        ProjectedL2Params {
            response_acceptance_cap: self.response_acceptance_cap,
            response_log_basis: self.response_log_basis,
            parts: self.parts,
            pieces: self.pieces,
            challenge_filter,
            shifts,
            layout,
        }
    }
}

impl<'de> serde::Deserialize<'de> for ProjectedL2Params {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        if deserializer.is_human_readable() {
            let stored =
                StoredForm::<ChallengeFilter, ProjectedShifts, ProjectedLayout>::deserialize(
                    deserializer,
                )?;
            let tail = (stored.challenge_filter, stored.shifts, stored.layout);
            return Ok(stored.into_params(tail));
        }
        let mut stored =
            StoredForm::<BinaryFormTail, NoBinaryField, NoBinaryField>::deserialize(deserializer)?;
        let tail = std::mem::take(&mut stored.challenge_filter)
            .split()
            .ok_or_else(|| {
                serde::de::Error::custom(
                    "a form tail that shifts nothing or names the default layout",
                )
            })?;
        Ok(stored.into_params(tail))
    }
}

impl ProjectedL2Params {
    /// The stored form of `lp` as a projected-L2 level of one part, whose
    /// pieces each cover one chunk's whole response plane, opening digits
    /// `ê` or inner-image digits `t̂`, chunk by chunk, each at its envelope: a
    /// response plane's from `response_acceptance_cap`
    /// ([`CommittedGroupParams::projected_response_cap`]), and `n·(b/2)²`
    /// for the `n` balanced digits of radix `b` of `ê` and of `t̂`.
    ///
    /// `lp` is a level of one group whose fold-digit count is the
    /// response's `δ`. The level checks run on the level this form
    /// completes, not here.
    ///
    /// `None` when `lp` has no such form: a chunk's response cells do not
    /// split into its planes, or an envelope overflows `u128`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`crate::WitnessLayout::new`], and
    /// [`AkitaError::InvalidSetup`] when `lp` has a witness unit other than
    /// one per chunk or no fold digit, a radix has no balanced digit bound, or
    /// a segment offset or plane index overflows.
    pub fn whole_segments(
        lp: &CommittedGroupParams,
        opening_batch: &crate::OpeningClaimsLayout,
        extension_degree: usize,
        response_acceptance_cap: u128,
        response_log_basis: u32,
        challenge_filter: ChallengeFilter,
        honest_abort_bits: u32,
    ) -> Result<Option<Self>, AkitaError> {
        let field_bits = lp.inner().matrix.sis_modulus_profile().field_bits();
        let relation =
            crate::RelationWitnessGeometry::for_level(lp, opening_batch, extension_degree)?;
        let num_chunks = lp.witness_chunk.num_chunks;
        let layout = crate::WitnessLayout::new(
            lp,
            opening_batch,
            &relation,
            num_chunks,
            crate::RelationQuotientPlan::for_field_bits(lp, field_bits)?,
        )?;
        if layout.units().len() != num_chunks {
            return Err(AkitaError::InvalidSetup(
                "a projected-L2 level has one witness unit per chunk".into(),
            ));
        }
        let overflow =
            || AkitaError::InvalidSetup("projected-L2 offset or plane index overflows".into());
        let digits = GadgetDigits::new(response_log_basis, lp.num_digits_fold());
        response_top_plane(digits)?;
        let own = lp.own_group();
        for log_basis in [
            response_log_basis,
            own.log_basis_outer(),
            own.log_basis_open(),
        ] {
            projected_digit_abs(log_basis)?;
        }
        let mut pieces = Vec::new();
        let mut offsets = [0usize; 3];
        for unit in layout.units() {
            let [response_offset, inner_image_offset, opening_offset] = &mut offsets;
            let response = unit.z_range().len();
            if !response.is_multiple_of(digits.num_digits) {
                return Ok(None);
            }
            let plane_cells = response / digits.num_digits;
            let response_end = response_offset.checked_add(response).ok_or_else(overflow)?;
            for plane in 0..digits.num_digits {
                let cells = if digits.num_digits == 1 {
                    ProjectedCells::Response
                } else {
                    ProjectedCells::ResponsePlane {
                        plane: u32::try_from(plane).map_err(|_| overflow())?,
                    }
                };
                let Some(cap) = response_plane_envelope(
                    response_acceptance_cap,
                    digits,
                    plane,
                    plane_cells as u128,
                ) else {
                    return Ok(None);
                };
                pieces.push(ProjectedPiece {
                    cells,
                    start: *response_offset,
                    end: response_end,
                    part: 0,
                    cap,
                });
            }
            *response_offset = response_end;
            for (cells, offset, len, log_basis) in [
                (
                    ProjectedCells::InnerImage,
                    inner_image_offset,
                    unit.t_range().len(),
                    own.log_basis_outer(),
                ),
                (
                    ProjectedCells::Opening,
                    opening_offset,
                    unit.e_range().len(),
                    own.log_basis_open(),
                ),
            ] {
                let Some(cap) = digit_range_cap(log_basis, len as u128) else {
                    return Ok(None);
                };
                let end = offset.checked_add(len).ok_or_else(overflow)?;
                pieces.push(ProjectedPiece {
                    cells,
                    start: *offset,
                    end,
                    part: 0,
                    cap,
                });
                *offset = end;
            }
        }
        Ok(Some(Self {
            response_acceptance_cap,
            response_log_basis,
            parts: vec![ProjectedPart { honest_abort_bits }],
            pieces,
            challenge_filter,
            shifts: ProjectedShifts::default(),
            layout: ProjectedLayout::default(),
        }))
    }

    /// Shift the field segment `cells`, the opening or inner-image digits
    /// over `digits` of a field of modulus `modulus`, whose one square set
    /// is the whole segment: set its flag and hold the set at the envelope of
    /// the segment's scalars, whose top plane holds a carry in `{−1, 0, 1}`
    /// where every centered value lies within the top digit's weight and
    /// otherwise moves by at most one. The depth to store is
    /// one of [`crate::shifted_field_segment_depths`] of the canonical one.
    /// `false`, leaving the level unchanged, when the envelope overflows
    /// `u128`.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] for any other cells, a segment
    /// of several square sets, or `digits` of no digit.
    pub fn shift_field_segment(
        &mut self,
        cells: ProjectedCells,
        digits: GadgetDigits,
        modulus: u128,
    ) -> Result<bool, AkitaError> {
        let shifted = match cells {
            ProjectedCells::Opening => &mut self.shifts.opening,
            ProjectedCells::InnerImage => &mut self.shifts.inner_image,
            ProjectedCells::Response | ProjectedCells::ResponsePlane { .. } => {
                return Err(AkitaError::InvalidSetup(
                    "only the opening and inner-image digits take a field-segment shift".into(),
                ));
            }
        };
        let mut pieces = self.pieces.iter_mut().filter(|piece| piece.cells == cells);
        let (Some(piece), None) = (pieces.next(), pieces.next()) else {
            return Err(AkitaError::InvalidSetup(
                "a shifted field segment has one square set".into(),
            ));
        };
        let scalars = (piece.end - piece.start)
            .checked_div(digits.num_digits)
            .and_then(|scalars| u128::try_from(scalars).ok())
            .ok_or_else(|| {
                AkitaError::InvalidSetup("a shifted field segment has no digit".into())
            })?;
        let Some(cap) = FieldSegmentShiftForm::of(digits, modulus).segment_cap(digits, scalars)
        else {
            return Ok(false);
        };
        piece.cap = cap;
        *shifted = true;
        Ok(true)
    }

    /// Shift the response of a level whose response digits are `digits` and
    /// whose square sets split the response into whole planes: select the
    /// shift and hold each plane at its shifted envelope. `false`, leaving
    /// the level unchanged, when an envelope overflows `u128`.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when the square sets are not
    /// whole planes or the response has one digit.
    pub fn shift_response(&mut self, digits: GadgetDigits) -> Result<bool, AkitaError> {
        let cells = shifted_plane_cells(self, digits)?;
        let mut caps = Vec::with_capacity(digits.num_digits);
        for piece in &self.pieces {
            if let ProjectedCells::ResponsePlane { plane } = piece.cells {
                let Some(cap) =
                    shifted_plane_cap(self.response_acceptance_cap, digits, cells, plane)?
                else {
                    return Ok(false);
                };
                caps.push(cap);
            }
        }
        let planes = self
            .pieces
            .iter_mut()
            .filter(|piece| matches!(piece.cells, ProjectedCells::ResponsePlane { .. }));
        for (piece, cap) in planes.zip(caps) {
            piece.cap = cap;
        }
        self.shifts.response = true;
        Ok(true)
    }

    /// `⌊√(C·Z_acc)⌋` for `C = num_chunks`: no coefficient of the sum
    /// `Σ_i z^{(i)}` of `C` chunk responses whose `Σ_i ‖z^{(i)}‖²` the
    /// acceptance cap `Z_acc` admits exceeds it in magnitude, since
    /// `|Σ_i z^{(i)}_j|² ≤ C·Σ_i (z^{(i)}_j)²`. At `C = 1` it bounds every
    /// chunk response. `None` when `C·Z_acc` overflows `u128`.
    #[must_use]
    pub fn accepted_response_coeff_abs(&self, num_chunks: usize) -> Option<u128> {
        u128::try_from(num_chunks)
            .ok()?
            .checked_mul(self.response_acceptance_cap)
            .map(u128::isqrt)
    }

    /// The bound the verifier enforces on the square sets of `cells`: the sum
    /// of their caps. B is priced at the bound on `InnerImage`, D at the
    /// bound on `Opening`; the level's checks and trusted catalog admission
    /// both read it. `None` when the sum overflows.
    #[must_use]
    pub fn segment_bound(&self, cells: ProjectedCells) -> Option<SegmentBound> {
        self.pieces
            .iter()
            .filter(|piece| piece.cells == cells)
            .try_fold(0u128, |sum, piece| sum.checked_add(piece.cap))
            .map(|cap| SegmentBound::L2Squared { cap })
    }

    pub(crate) fn append_descriptor_bytes(&self, bytes: &mut Vec<u8>) {
        bytes.extend_from_slice(DESCRIPTOR_TAG);
        push_u128(bytes, self.response_acceptance_cap);
        push_u32(bytes, self.response_log_basis);
        push_usize(bytes, self.parts.len());
        for part in &self.parts {
            push_u32(bytes, part.honest_abort_bits);
        }
        push_usize(bytes, self.pieces.len());
        for piece in &self.pieces {
            piece.cells.append_descriptor_bytes(bytes);
            push_usize(bytes, piece.start);
            push_usize(bytes, piece.end);
            push_u32(bytes, piece.part);
            push_u128(bytes, piece.cap);
        }
        let filter = self.challenge_filter.descriptor_byte();
        if !self.layout.is_default() {
            bytes.push(LAYOUT_PRESENT_OFFSET + filter);
            bytes.push(self.shifts.flags());
            bytes.push(self.layout.descriptor_byte());
        } else if self.shifts.is_none() {
            bytes.push(filter);
        } else {
            bytes.push(SHIFTS_PRESENT_OFFSET + filter);
            bytes.push(self.shifts.flags());
        }
    }
}

#[cfg(test)]
mod tests;
