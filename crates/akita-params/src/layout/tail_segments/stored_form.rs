//! Stored form of [`TailSegmentGroupLayout`].
//!
//! Six fields, then `coeff_width`, appended and omitted when it is `I16`, so
//! a group with `I16` cells has the six-field form. A self-describing format
//! carries an `I32` width as the appended field. The binary form is
//! positional and has no slot for an appended field, so it refuses to encode
//! an `I32` width.

use serde::de::Deserializer;
use serde::ser::{Error as _, SerializeStruct, Serializer};
use serde::{Deserialize, Serialize};

use super::TailSegmentGroupLayout;
use crate::TerminalCoeffWidth;

const NAME: &str = "TailSegmentGroupLayout";

impl Serialize for TailSegmentGroupLayout {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let appended = !self.coeff_width.is_i16();
        if appended && !serializer.is_human_readable() {
            return Err(S::Error::custom(
                "binary schedule forms carry no terminal i32 cells",
            ));
        }
        let mut group = serializer.serialize_struct(NAME, 6 + usize::from(appended))?;
        group.serialize_field("z_coords", &self.z_coords)?;
        group.serialize_field("e_field_elems", &self.e_field_elems)?;
        group.serialize_field("t_field_elems", &self.t_field_elems)?;
        group.serialize_field("z_linf_cap", &self.z_linf_cap)?;
        group.serialize_field("z_rice_low_bits", &self.z_rice_low_bits)?;
        group.serialize_field("z_payload_bytes", &self.z_payload_bytes)?;
        if appended {
            group.serialize_field("coeff_width", &self.coeff_width)?;
        }
        group.end()
    }
}

/// The stored fields, with `W` read in the `coeff_width` position.
#[derive(Deserialize)]
#[serde(rename = "TailSegmentGroupLayout")]
struct StoredGroup<W> {
    z_coords: usize,
    e_field_elems: usize,
    t_field_elems: usize,
    z_linf_cap: Option<u128>,
    z_rice_low_bits: u32,
    z_payload_bytes: usize,
    #[serde(default)]
    coeff_width: W,
}

/// The binary form's empty `coeff_width` position, which reads no bytes.
#[derive(Default, Deserialize)]
struct NoBinarySlot;

impl<W> StoredGroup<W> {
    fn with_width(self, coeff_width: TerminalCoeffWidth) -> TailSegmentGroupLayout {
        TailSegmentGroupLayout {
            z_coords: self.z_coords,
            e_field_elems: self.e_field_elems,
            t_field_elems: self.t_field_elems,
            z_linf_cap: self.z_linf_cap,
            z_rice_low_bits: self.z_rice_low_bits,
            z_payload_bytes: self.z_payload_bytes,
            coeff_width,
        }
    }
}

impl<'de> Deserialize<'de> for TailSegmentGroupLayout {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        if deserializer.is_human_readable() {
            let stored = StoredGroup::<TerminalCoeffWidth>::deserialize(deserializer)?;
            let coeff_width = stored.coeff_width;
            Ok(stored.with_width(coeff_width))
        } else {
            StoredGroup::<NoBinarySlot>::deserialize(deserializer)
                .map(|stored| stored.with_width(TerminalCoeffWidth::I16))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn group(coeff_width: TerminalCoeffWidth) -> TailSegmentGroupLayout {
        TailSegmentGroupLayout {
            z_coords: 16_384,
            e_field_elems: 64,
            t_field_elems: 128,
            z_linf_cap: None,
            z_rice_low_bits: 9,
            z_payload_bytes: 23_033,
            coeff_width,
        }
    }

    #[test]
    fn i16_groups_have_the_six_field_form() {
        let narrow = group(TerminalCoeffWidth::I16);
        assert_eq!(
            serde_json::to_string(&narrow).unwrap(),
            r#"{"z_coords":16384,"e_field_elems":64,"t_field_elems":128,"z_linf_cap":null,"z_rice_low_bits":9,"z_payload_bytes":23033}"#
        );
        let binary = postcard::to_allocvec(&narrow).unwrap();
        assert_eq!(binary, [128, 128, 1, 64, 128, 1, 0, 9, 249, 179, 1]);
        assert_eq!(
            postcard::from_bytes::<TailSegmentGroupLayout>(&binary).unwrap(),
            narrow
        );
    }

    #[test]
    fn i32_groups_round_trip_only_through_the_self_describing_form() {
        let wide = group(TerminalCoeffWidth::I32 { x_term: 40_842 });
        let json = serde_json::to_string(&wide).unwrap();
        assert!(
            json.ends_with(r#""z_payload_bytes":23033,"coeff_width":{"I32":{"x_term":40842}}}"#)
        );
        assert_eq!(
            serde_json::from_str::<TailSegmentGroupLayout>(&json).unwrap(),
            wide
        );
        assert!(postcard::to_allocvec(&wide).is_err());
    }
}
