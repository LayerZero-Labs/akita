//! Stored form of [`TailSegmentGroupLayout`].
//!
//! Six fields, then `coeff_width` and `challenge_filter`. A group with `I16`
//! cells and the unfiltered draw has the six-field form in both formats:
//!
//! - The self-describing form appends `coeff_width`, omitted when `I16`, and
//!   `challenge_filter`, omitted when `Unfiltered`.
//! - The binary form is positional, so an appended field could not be told
//!   apart from the bytes that follow the group. It carries both in the
//!   `z_linf_cap` position instead: an `I32` or certified group has no Linf
//!   cap, and that position's variants after the two that encode exactly as
//!   `Option<u128>` hold an `I32` width, a certified `I16` group, and a
//!   certified group's `I32` width.

use serde::de::Deserializer;
use serde::ser::{Error as _, SerializeStruct, Serializer};
use serde::{Deserialize, Serialize};

use super::TailSegmentGroupLayout;
use crate::{ChallengeFilter, TerminalCoeffWidth};

const NAME: &str = "TailSegmentGroupLayout";

/// The binary form's `z_linf_cap` position. `NoCap` and `LinfCap` encode as
/// `None` and `Some` of an `Option<u128>`, so an unfiltered `I16` group keeps
/// its bytes. Variants are append-only.
#[derive(Serialize, Deserialize)]
enum BinaryCapSlot {
    NoCap,
    LinfCap(u128),
    I32Cells(u128),
    CertifiedI16Cells,
    CertifiedI32Cells(u128),
}

/// The binary form: six positional fields.
#[derive(Serialize, Deserialize)]
#[serde(rename = "TailSegmentGroupLayout")]
struct BinaryGroup {
    z_coords: usize,
    e_field_elems: usize,
    t_field_elems: usize,
    z_linf_cap: BinaryCapSlot,
    z_rice_low_bits: u32,
    z_payload_bytes: usize,
}

/// The self-describing form, with `coeff_width` and `challenge_filter`
/// appended and defaulted.
#[derive(Deserialize)]
#[serde(rename = "TailSegmentGroupLayout")]
struct StoredGroup {
    z_coords: usize,
    e_field_elems: usize,
    t_field_elems: usize,
    z_linf_cap: Option<u128>,
    z_rice_low_bits: u32,
    z_payload_bytes: usize,
    #[serde(default)]
    coeff_width: TerminalCoeffWidth,
    #[serde(default)]
    challenge_filter: ChallengeFilter,
}

impl Serialize for TailSegmentGroupLayout {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if !serializer.is_human_readable() {
            let z_linf_cap = match (self.z_linf_cap, self.coeff_width, self.challenge_filter) {
                (None, TerminalCoeffWidth::I16, ChallengeFilter::Unfiltered) => {
                    BinaryCapSlot::NoCap
                }
                (Some(cap), TerminalCoeffWidth::I16, ChallengeFilter::Unfiltered) => {
                    BinaryCapSlot::LinfCap(cap)
                }
                (None, TerminalCoeffWidth::I32 { x_term }, ChallengeFilter::Unfiltered) => {
                    BinaryCapSlot::I32Cells(x_term)
                }
                (None, TerminalCoeffWidth::I16, ChallengeFilter::Certified) => {
                    BinaryCapSlot::CertifiedI16Cells
                }
                (None, TerminalCoeffWidth::I32 { x_term }, ChallengeFilter::Certified) => {
                    BinaryCapSlot::CertifiedI32Cells(x_term)
                }
                (Some(_), TerminalCoeffWidth::I32 { .. }, _)
                | (Some(_), _, ChallengeFilter::Certified) => {
                    return Err(S::Error::custom(
                        "a terminal group with i32 cells or a certified draw carries no Linf cap",
                    ));
                }
            };
            return BinaryGroup {
                z_coords: self.z_coords,
                e_field_elems: self.e_field_elems,
                t_field_elems: self.t_field_elems,
                z_linf_cap,
                z_rice_low_bits: self.z_rice_low_bits,
                z_payload_bytes: self.z_payload_bytes,
            }
            .serialize(serializer);
        }
        let wide = !self.coeff_width.is_i16();
        let certified = !self.challenge_filter.is_unfiltered();
        let mut group =
            serializer.serialize_struct(NAME, 6 + usize::from(wide) + usize::from(certified))?;
        group.serialize_field("z_coords", &self.z_coords)?;
        group.serialize_field("e_field_elems", &self.e_field_elems)?;
        group.serialize_field("t_field_elems", &self.t_field_elems)?;
        group.serialize_field("z_linf_cap", &self.z_linf_cap)?;
        group.serialize_field("z_rice_low_bits", &self.z_rice_low_bits)?;
        group.serialize_field("z_payload_bytes", &self.z_payload_bytes)?;
        if wide {
            group.serialize_field("coeff_width", &self.coeff_width)?;
        }
        if certified {
            group.serialize_field("challenge_filter", &self.challenge_filter)?;
        }
        group.end()
    }
}

impl<'de> Deserialize<'de> for TailSegmentGroupLayout {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        if deserializer.is_human_readable() {
            let stored = StoredGroup::deserialize(deserializer)?;
            return Ok(Self {
                z_coords: stored.z_coords,
                e_field_elems: stored.e_field_elems,
                t_field_elems: stored.t_field_elems,
                z_linf_cap: stored.z_linf_cap,
                z_rice_low_bits: stored.z_rice_low_bits,
                z_payload_bytes: stored.z_payload_bytes,
                coeff_width: stored.coeff_width,
                challenge_filter: stored.challenge_filter,
            });
        }
        let stored = BinaryGroup::deserialize(deserializer)?;
        let (z_linf_cap, coeff_width, challenge_filter) = match stored.z_linf_cap {
            BinaryCapSlot::NoCap => (None, TerminalCoeffWidth::I16, ChallengeFilter::Unfiltered),
            BinaryCapSlot::LinfCap(cap) => (
                Some(cap),
                TerminalCoeffWidth::I16,
                ChallengeFilter::Unfiltered,
            ),
            BinaryCapSlot::I32Cells(x_term) => (
                None,
                TerminalCoeffWidth::I32 { x_term },
                ChallengeFilter::Unfiltered,
            ),
            BinaryCapSlot::CertifiedI16Cells => {
                (None, TerminalCoeffWidth::I16, ChallengeFilter::Certified)
            }
            BinaryCapSlot::CertifiedI32Cells(x_term) => (
                None,
                TerminalCoeffWidth::I32 { x_term },
                ChallengeFilter::Certified,
            ),
        };
        Ok(Self {
            z_coords: stored.z_coords,
            e_field_elems: stored.e_field_elems,
            t_field_elems: stored.t_field_elems,
            z_linf_cap,
            z_rice_low_bits: stored.z_rice_low_bits,
            z_payload_bytes: stored.z_payload_bytes,
            coeff_width,
            challenge_filter,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn group(z_linf_cap: Option<u128>, coeff_width: TerminalCoeffWidth) -> TailSegmentGroupLayout {
        TailSegmentGroupLayout {
            z_coords: 16_384,
            e_field_elems: 64,
            t_field_elems: 128,
            z_linf_cap,
            z_rice_low_bits: 9,
            z_payload_bytes: 23_033,
            coeff_width,
            challenge_filter: ChallengeFilter::Unfiltered,
        }
    }

    fn certified(group: TailSegmentGroupLayout) -> TailSegmentGroupLayout {
        TailSegmentGroupLayout {
            challenge_filter: ChallengeFilter::Certified,
            ..group
        }
    }

    fn binary_round_trip(group: TailSegmentGroupLayout) -> Vec<u8> {
        let binary = postcard::to_allocvec(&group).unwrap();
        assert_eq!(
            postcard::from_bytes::<TailSegmentGroupLayout>(&binary).unwrap(),
            group
        );
        binary
    }

    #[test]
    fn i16_groups_have_the_six_field_form() {
        let narrow = group(None, TerminalCoeffWidth::I16);
        assert_eq!(
            serde_json::to_string(&narrow).unwrap(),
            r#"{"z_coords":16384,"e_field_elems":64,"t_field_elems":128,"z_linf_cap":null,"z_rice_low_bits":9,"z_payload_bytes":23033}"#
        );
        assert_eq!(
            binary_round_trip(narrow),
            [128, 128, 1, 64, 128, 1, 0, 9, 249, 179, 1]
        );
        assert_eq!(
            binary_round_trip(group(Some(300), TerminalCoeffWidth::I16)),
            [128, 128, 1, 64, 128, 1, 1, 172, 2, 9, 249, 179, 1]
        );
    }

    #[test]
    fn i32_groups_round_trip_through_both_forms() {
        let wide = group(None, TerminalCoeffWidth::I32 { x_term: 40_842 });
        let json = serde_json::to_string(&wide).unwrap();
        assert!(
            json.ends_with(r#""z_payload_bytes":23033,"coeff_width":{"I32":{"x_term":40842}}}"#)
        );
        assert_eq!(
            serde_json::from_str::<TailSegmentGroupLayout>(&json).unwrap(),
            wide
        );
        assert_eq!(
            binary_round_trip(wide),
            [128, 128, 1, 64, 128, 1, 2, 138, 191, 2, 9, 249, 179, 1]
        );
        let capped = group(Some(300), TerminalCoeffWidth::I32 { x_term: 40_842 });
        assert!(postcard::to_allocvec(&capped).is_err());
    }

    #[test]
    fn certified_groups_round_trip_through_both_forms() {
        for (group, slot) in [
            (certified(group(None, TerminalCoeffWidth::I16)), vec![3]),
            (
                certified(group(None, TerminalCoeffWidth::I32 { x_term: 40_842 })),
                vec![4, 138, 191, 2],
            ),
        ] {
            let json = serde_json::to_string(&group).unwrap();
            assert!(
                json.ends_with(r#","challenge_filter":"Certified"}"#),
                "{json}"
            );
            assert_eq!(
                serde_json::from_str::<TailSegmentGroupLayout>(&json).unwrap(),
                group
            );
            let mut expected = vec![128, 128, 1, 64, 128, 1];
            expected.extend(slot);
            expected.extend([9, 249, 179, 1]);
            assert_eq!(binary_round_trip(group), expected);
        }
        let capped = certified(group(Some(300), TerminalCoeffWidth::I16));
        assert!(postcard::to_allocvec(&capped).is_err());
    }
}
