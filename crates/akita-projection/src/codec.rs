//! Canonical minimal-width packed codec and fail-fast integer verification for `(y_Pi, B_z)`.
//!
//! Each projection coordinate `y_{g,j} ∈ [-m_cap, +m_cap]` (with `m_cap = floor(sqrt(C_z))`)
//! is offset-encoded as `u = (y_{g,j} + m_cap) ∈ 0..=(2 * m_cap)` in `plan.elem_bits()`
//! LSB-first bits, followed immediately by `sum_sq_z ∈ 0..=H_z` in `plan.sum_sq_z_bits()` LSB-first
//! bits, padded to the final byte boundary with mandatory zero bits.
//!
//! [`ProjectionResponse::decode_packed`] fails closed with [`AkitaError::InvalidProof`] on:
//! - wrong byte length,
//! - non-zero trailing padding bits,
//! - any coordinate exceeding `floor(sqrt(C_z))`,
//! - any group squared norm `sum_j y_{g,j}^2 > C_z`, or
//! - `sum_sq_z > H_z`.

use akita_error::AkitaError;

use crate::plan::ProjectionPlan;

/// Clear integer projection response `(y_Pi, B_z)` sent before the fused sumcheck.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectionResponse {
    /// Projected coordinates `y_Pi = Pi z`, laid out `[group][output]` (`plan.num_outputs()`).
    pub y: Vec<i64>,
    /// Exact squared Euclidean norm `B_z = sum_a z_a^2`.
    pub sum_sq_z: u128,
}

impl ProjectionResponse {
    /// Construct a new [`ProjectionResponse`] without running verification checks.
    #[must_use]
    pub fn new(y: Vec<i64>, sum_sq_z: u128) -> Self {
        Self { y, sum_sq_z }
    }

    /// Run all fail-fast verifier integer checks on `(y_Pi, B_z)`:
    ///
    /// 1. `y.len() == plan.num_outputs()`
    /// 2. `sum_sq_z <= plan.h_z_bound()`
    /// 3. For every coordinate, `|y_{g,j}| <= plan.m_cap()` (`floor(sqrt(C_z))`)
    /// 4. For every group `g`, `sum_j y_{g,j}^2 <= plan.c_z_cap()`
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidProof`] if any bound or shape check fails.
    pub fn verify(&self, plan: &ProjectionPlan) -> Result<(), AkitaError> {
        if self.y.len() != plan.num_outputs() {
            return Err(AkitaError::InvalidProof);
        }
        if self.sum_sq_z > plan.h_z_bound() {
            return Err(AkitaError::InvalidProof);
        }
        let m_cap = plan.m_cap();
        let c_z_cap = plan.c_z_cap();
        let group_out = plan.group_outputs();
        for group in self.y.chunks_exact(group_out) {
            let mut norm_sq = 0u128;
            for &coord in group {
                let abs = coord.unsigned_abs();
                if abs > m_cap {
                    return Err(AkitaError::InvalidProof);
                }
                let sq = u128::from(abs)
                    .checked_mul(u128::from(abs))
                    .ok_or(AkitaError::InvalidProof)?;
                norm_sq = norm_sq.checked_add(sq).ok_or(AkitaError::InvalidProof)?;
                if norm_sq > c_z_cap {
                    return Err(AkitaError::InvalidProof);
                }
            }
        }
        Ok(())
    }

    /// Verify and canonically bit-pack `(y_Pi, B_z)` into exactly
    /// `plan.packed_response_bytes()` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidProof`] if `self` fails [`Self::verify`].
    pub fn encode_packed(&self, plan: &ProjectionPlan) -> Result<Vec<u8>, AkitaError> {
        self.verify(plan)?;
        let m_cap = i128::from(plan.m_cap());
        let elem_bits = plan.elem_bits();
        let sum_sq_z_bits = plan.sum_sq_z_bits();
        let mut writer = BitWriter::with_capacity_bytes(plan.packed_response_bytes());
        for &coord in &self.y {
            let shifted = (i128::from(coord) + m_cap) as u128;
            writer.write_bits(shifted, elem_bits);
        }
        writer.write_bits(self.sum_sq_z, sum_sq_z_bits);
        let bytes = writer.finish();
        debug_assert_eq!(bytes.len(), plan.packed_response_bytes());
        Ok(bytes)
    }

    /// Decode canonical packed bytes and run all fail-fast verifier checks.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidProof`] on wrong byte length, non-zero
    /// trailing padding bits, out-of-range coordinates, group norm violations,
    /// or `sum_sq_z > H_z`.
    pub fn decode_packed(plan: &ProjectionPlan, bytes: &[u8]) -> Result<Self, AkitaError> {
        if bytes.len() != plan.packed_response_bytes() {
            return Err(AkitaError::InvalidProof);
        }
        let total_bits = plan.packed_response_bits();
        let used_in_last = total_bits % 8;
        if used_in_last != 0 {
            let last_byte = *bytes.last().ok_or(AkitaError::InvalidProof)?;
            let pad_mask = !((1u8 << used_in_last) - 1);
            if (last_byte & pad_mask) != 0 {
                return Err(AkitaError::InvalidProof);
            }
        }

        let elem_bits = plan.elem_bits();
        let sum_sq_z_bits = plan.sum_sq_z_bits();
        let m_cap_u128 = u128::from(plan.m_cap());
        let max_shifted = 2u128 * m_cap_u128;
        let m_cap_i128 = i128::from(plan.m_cap());
        let num_outputs = plan.num_outputs();

        let mut reader = BitReader::new(bytes);
        let mut y = Vec::with_capacity(num_outputs);
        for _ in 0..num_outputs {
            let shifted = reader.read_bits(elem_bits);
            if shifted > max_shifted {
                return Err(AkitaError::InvalidProof);
            }
            let signed = (shifted as i128) - m_cap_i128;
            let coord = i64::try_from(signed).map_err(|_| AkitaError::InvalidProof)?;
            y.push(coord);
        }
        let sum_sq_z = reader.read_bits(sum_sq_z_bits);
        let resp = Self { y, sum_sq_z };
        resp.verify(plan)?;
        Ok(resp)
    }
}

/// LSB-first bit writer for canonical packed responses.
struct BitWriter {
    bytes: Vec<u8>,
    bit_pos: usize,
}

impl BitWriter {
    fn with_capacity_bytes(cap: usize) -> Self {
        Self {
            bytes: vec![0u8; cap],
            bit_pos: 0,
        }
    }

    fn write_bits(&mut self, mut value: u128, mut bits: u32) {
        while bits > 0 {
            let byte_idx = self.bit_pos / 8;
            let bit_off = self.bit_pos % 8;
            let avail = (8 - bit_off) as u32;
            let take = bits.min(avail);
            let mask = if take == 8 { 0xFFu8 } else { (1u8 << take) - 1 };
            self.bytes[byte_idx] |= ((value as u8) & mask) << bit_off;
            value >>= take;
            self.bit_pos += take as usize;
            bits -= take;
        }
    }

    fn finish(self) -> Vec<u8> {
        self.bytes
    }
}

/// LSB-first bit reader for canonical packed responses.
struct BitReader<'a> {
    bytes: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, bit_pos: 0 }
    }

    fn read_bits(&mut self, mut bits: u32) -> u128 {
        let mut out = 0u128;
        let mut out_shift = 0u32;
        while bits > 0 {
            let byte_idx = self.bit_pos / 8;
            let bit_off = self.bit_pos % 8;
            let avail = (8 - bit_off) as u32;
            let take = bits.min(avail);
            let mask = if take == 8 { 0xFFu8 } else { (1u8 << take) - 1 };
            let chunk = (self.bytes[byte_idx] >> bit_off) & mask;
            out |= u128::from(chunk) << out_shift;
            out_shift += take;
            self.bit_pos += take as usize;
            bits -= take;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_plan() -> ProjectionPlan {
        // Choose H_z so total_bits is not a multiple of 8 (ensuring trailing padding bits exist).
        ProjectionPlan::select(22, 1u128 << 67, 73_000_000, 40).unwrap()
    }

    #[test]
    fn canonical_round_trip_at_boundaries() {
        let plan = sample_plan();
        let m = plan.m_cap() as i64;
        // Put one extreme coordinate (+m or -m) in each group (norm_sq = m^2 <= C_z).
        let mut y = vec![0i64; plan.num_outputs()];
        y[0] = m;
        y[plan.group_outputs()] = -m;
        y[2 * plan.group_outputs() + 7] = 123_456_789;
        y[3 * plan.group_outputs() + 39] = -987_654_321;
        let resp = ProjectionResponse::new(y, plan.h_z_bound());
        let packed = resp.encode_packed(&plan).unwrap();
        assert_eq!(packed.len(), plan.packed_response_bytes());
        let decoded = ProjectionResponse::decode_packed(&plan, &packed).unwrap();
        assert_eq!(decoded, resp);
    }

    #[test]
    fn q64_wide_response_round_trips_and_rejects_extreme_coordinates() {
        let plan = ProjectionPlan::select_for_modulus(
            crate::Q64_MODULUS,
            21,
            1_500_000_000_000_000_000,
            512,
            40,
        )
        .unwrap();
        assert_eq!(plan.num_outputs(), 512);
        let mut response = ProjectionResponse::new(vec![0; plan.num_outputs()], plan.h_z_bound());
        let last = plan.num_outputs() - 1;
        response.y[last] = -(plan.m_cap() as i64);
        let bytes = response.encode_packed(&plan).unwrap();
        assert_eq!(
            ProjectionResponse::decode_packed(&plan, &bytes).unwrap(),
            response
        );

        response.y[last] = i64::MIN;
        assert_eq!(response.encode_packed(&plan), Err(AkitaError::InvalidProof));
        response.y.pop();
        assert_eq!(response.verify(&plan), Err(AkitaError::InvalidProof));
    }

    #[test]
    fn rejects_wrong_byte_lengths() {
        let plan = sample_plan();
        let resp = ProjectionResponse::new(vec![0i64; plan.num_outputs()], 0);
        let packed = resp.encode_packed(&plan).unwrap();

        let short = &packed[..packed.len() - 1];
        assert_eq!(
            ProjectionResponse::decode_packed(&plan, short),
            Err(AkitaError::InvalidProof)
        );
        let mut long = packed.clone();
        long.push(0);
        assert_eq!(
            ProjectionResponse::decode_packed(&plan, &long),
            Err(AkitaError::InvalidProof)
        );
        assert_eq!(
            ProjectionResponse::decode_packed(&plan, &[]),
            Err(AkitaError::InvalidProof)
        );
    }

    #[test]
    fn rejects_nonzero_trailing_padding_bits() {
        // Pick a plan guaranteed to have trailing padding bits (total_bits % 8 != 0).
        let plan = ProjectionPlan::select(22, (1u128 << 66) + 123, 73_000_000, 40).unwrap();
        assert_ne!(
            plan.packed_response_bits() % 8,
            0,
            "test plan must exercise trailing padding bits"
        );
        let resp = ProjectionResponse::new(vec![0i64; plan.num_outputs()], 42);
        let mut packed = resp.encode_packed(&plan).unwrap();
        // Flip the highest bit of the final byte (guaranteed to be a padding bit).
        *packed.last_mut().unwrap() |= 0x80;
        assert_eq!(
            ProjectionResponse::decode_packed(&plan, &packed),
            Err(AkitaError::InvalidProof)
        );
    }

    #[test]
    fn rejects_coordinate_out_of_range() {
        let plan = sample_plan();
        let m = plan.m_cap() as i64;
        // Direct verify & encode rejection for |y| = m + 1.
        let mut y = vec![0i64; plan.num_outputs()];
        y[0] = m + 1;
        let bad = ProjectionResponse::new(y.clone(), 0);
        assert_eq!(bad.verify(&plan), Err(AkitaError::InvalidProof));
        assert_eq!(bad.encode_packed(&plan), Err(AkitaError::InvalidProof));

        // Raw wire injection of shifted value = 2*m + 1 (fits in elem_bits because 2*m + 1 < 2^elem_bits).
        let max_shifted = 2u128 * u128::from(plan.m_cap());
        assert!(max_shifted + 1 < (1u128 << plan.elem_bits()));
        let mut writer = BitWriter::with_capacity_bytes(plan.packed_response_bytes());
        writer.write_bits(max_shifted + 1, plan.elem_bits());
        for _ in 1..plan.num_outputs() {
            writer.write_bits(u128::from(plan.m_cap()), plan.elem_bits());
        }
        writer.write_bits(0, plan.sum_sq_z_bits());
        let raw = writer.finish();
        assert_eq!(
            ProjectionResponse::decode_packed(&plan, &raw),
            Err(AkitaError::InvalidProof)
        );
    }

    #[test]
    fn rejects_group_norm_violation_when_individual_coords_are_in_range() {
        let plan = sample_plan();
        let m = plan.m_cap() as i64;
        // Two coordinates of magnitude m in group 1: each <= m, but 2*m^2 > C_z!
        let mut y = vec![0i64; plan.num_outputs()];
        let g1 = plan.group_outputs();
        y[g1] = m;
        y[g1 + 1] = m;
        let bad = ProjectionResponse::new(y.clone(), 0);
        assert_eq!(bad.verify(&plan), Err(AkitaError::InvalidProof));

        // Pack those in-range coordinates directly onto the wire and verify decode_packed rejects!
        let m_cap_i128 = i128::from(plan.m_cap());
        let mut writer = BitWriter::with_capacity_bytes(plan.packed_response_bytes());
        for &coord in &y {
            writer.write_bits((i128::from(coord) + m_cap_i128) as u128, plan.elem_bits());
        }
        writer.write_bits(0, plan.sum_sq_z_bits());
        let raw = writer.finish();
        assert_eq!(
            ProjectionResponse::decode_packed(&plan, &raw),
            Err(AkitaError::InvalidProof)
        );
    }

    #[test]
    fn rejects_b_z_exceeding_h_z_bound() {
        // Choose H_z = (1 << 66) + 7 so H_z + 1 fits in sum_sq_z_bits = 67.
        let h_z = (1u128 << 66) + 7;
        let plan = ProjectionPlan::select(22, h_z, 73_000_000, 40).unwrap();
        let bad = ProjectionResponse::new(vec![0i64; plan.num_outputs()], h_z + 1);
        assert_eq!(bad.verify(&plan), Err(AkitaError::InvalidProof));

        let m_cap_u128 = u128::from(plan.m_cap());
        let mut writer = BitWriter::with_capacity_bytes(plan.packed_response_bytes());
        for _ in 0..plan.num_outputs() {
            writer.write_bits(m_cap_u128, plan.elem_bits());
        }
        writer.write_bits(h_z + 1, plan.sum_sq_z_bits());
        let raw = writer.finish();
        assert_eq!(
            ProjectionResponse::decode_packed(&plan, &raw),
            Err(AkitaError::InvalidProof)
        );
    }
}
