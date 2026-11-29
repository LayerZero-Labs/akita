//! Selected full-terminal layout seam, implemented by the selected PCS.
//!
//! The frozen selected contract is input data, not runtime PCS admission.
//! Ordinary unselected terminal framing remains unchanged.

use crate::golomb_rice::{golomb_rice_decode_vec, golomb_rice_encode_vec};
use akita_error::AkitaError;

/// Exact selected terminal A/input and full-value wire geometry. The legacy
/// response-shape derivation omits the last E/T block and is not used here.
pub fn terminal_parameters() -> Result<crate::TerminalFoldParams, AkitaError> {
    use crate::sis::{SisModulusProfileId, SisSecurityPolicyId, SisTableDigest};
    let params = crate::TerminalFoldParams {
        blocks: crate::BlockGeometry::new(5844, 1024, 6),
        inner: crate::RoleParams::new(
            crate::GadgetDigits::new(6, 1),
            crate::InnerCommitMatrixParams::try_new(
                SisSecurityPolicyId::Quantum169BitADPS16,
                SisTableDigest::CURRENT,
                SisModulusProfileId::Q128Offset275,
                17,
                1024,
                53_477_172,
                64,
            )?,
        ),
        fold: crate::GadgetDigits::new(6, 3),
        fold_challenge_config: akita_challenges::SparseChallengeConfig {
            count_pm1: 31,
            count_pm2: 10,
        }
        .into(),
        response_shape: crate::TerminalResponseShape {
            layout: crate::TailSegmentLayout {
                ring_dimension: 64,
                logical_num_elems: 72_448,
                groups: vec![crate::TailSegmentGroupLayout {
                    z_coords: 65_536,
                    e_field_elems: 384,
                    t_field_elems: 6528,
                    z_linf_cap: Some(32_767),
                    z_rice_low_bits: 15,
                    z_payload_bytes: 139_264,
                }],
            },
        },
        input_witness_len: 374_016,
    };
    params.validate_terminal_linf_cap(Some(32_767))?;
    if params.response_shape.layout.groups.first().is_none_or(|g| {
        akita_error::checked::product([params.inner_width(), params.d_a()]) != Some(g.z_coords)
    }) {
        return Err(AkitaError::InvalidSetup(
            "selected terminal Z/matrix geometry".into(),
        ));
    }
    Ok(params)
}

/// Canonical selected final Z data only. The enclosing the copy driver driver alone
/// absorbs this response and ends the copy after all terminal checks pass.
pub fn encode_terminal_z(values: &[i16]) -> Result<Vec<u8>, AkitaError> {
    if values.len() != 65_536 || values.iter().any(|v| v.unsigned_abs() > 32_767) {
        return Err(AkitaError::InvalidProof);
    }
    let integers = values.iter().copied().map(i64::from).collect::<Vec<_>>();
    golomb_rice_encode_vec(&integers, 15, 16)
}

/// Strict fixed-count Rice15 decoding, including signed-i16/cap checks and
/// canonical minimal byte padding. No operator-norm rejection or response retry.
pub fn decode_terminal_z(bytes: &[u8]) -> Result<Vec<i16>, AkitaError> {
    if !(131_072..=139_264).contains(&bytes.len()) {
        return Err(AkitaError::InvalidProof);
    }
    golomb_rice_decode_vec(bytes, 65_536, 15, 16, 1, |v| {
        if v.unsigned_abs() > 32_767 {
            return Err(AkitaError::InvalidProof);
        }
        i16::try_from(v).map_err(|_| AkitaError::InvalidProof)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn selected_full_terminal_geometry_and_exact_rice_boundaries() {
        let p = terminal_parameters().unwrap();
        assert_eq!(p.certified_response_linf_cap().unwrap(), 32_767);
        let g = p.response_shape.layout.groups[0];
        assert_eq!(
            (g.e_field_elems, g.t_field_elems, g.z_coords),
            (6 * 64, 6 * 17 * 64, 1024 * 64)
        );
        let mut values = vec![0i16; 65_536];
        values[..5].copy_from_slice(&[0, 1, -1, 32767, -32767]);
        let encoded = encode_terminal_z(&values).unwrap();
        assert_eq!(decode_terminal_z(&encoded).unwrap(), values);
        // Independent LSB-first bit oracle: unary quotient, stop, low15 bits.
        let mut bits = Vec::new();
        for &value in &values {
            let v = i64::from(value);
            let zig = if v < 0 {
                (-2 * v - 1) as u64
            } else {
                (2 * v) as u64
            };
            bits.extend(std::iter::repeat_n(true, (zig >> 15) as usize));
            bits.push(false);
            bits.extend((0..15).map(|i| (zig >> i) & 1 != 0));
        }
        let reference = bits
            .chunks(8)
            .map(|chunk| {
                chunk
                    .iter()
                    .enumerate()
                    .fold(0u8, |v, (i, &b)| v | ((b as u8) << i))
            })
            .collect::<Vec<_>>();
        assert_eq!(encoded, reference);
        assert!(decode_terminal_z(&encoded[..encoded.len() - 1]).is_err());
        let mut extra = encoded.clone();
        extra.push(0);
        assert!(decode_terminal_z(&extra).is_err());
        values[7] = i16::MIN;
        assert!(encode_terminal_z(&values).is_err());
        assert!(encode_terminal_z(&values[..65_535]).is_err());
        // 65535 encodes -32768 under width16, which the selected cap rejects.
        let invalid = golomb_rice_encode_vec(&vec![-32768; 65_536], 15, 16).unwrap();
        assert!(decode_terminal_z(&invalid).is_err());
    }
}
