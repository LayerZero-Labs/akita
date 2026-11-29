//! Canonical four-byte q28 coefficients and the existing degree-648 limb NTT.
//!
//! This is arithmetic in Z_q[Y]/(Y^648 - Y^324 + 1), not a new scalar or
//! binary field. Integer scalar-component maps remain in `module_map`.
use super::{
    signed::signed_trinomial_product, MinusTrinomial, TrinomialLimbAccumulator, TrinomialLimbDomain,
};
use akita_error::AkitaError;

/// Exact selected coefficient prime.
pub const MODULUS: u32 = 268_433_353;
/// Frozen primitive 1944th root, 5^((q-1)/1944) modulo q.
pub const PRIMITIVE_ROOT_1944: u32 = 213_096_841;
/// Degree of the selected minus-trinomial commitment ring.
pub const DEGREE: usize = 648;
/// Largest absolute canonical centered coefficient.
pub const CENTERED_BOUND: i32 = 134_216_676;
/// Canonical coefficient storage width; the old q24 codec is not accepted.
pub const COEFFICIENT_BYTES: usize = 4;

/// A canonical residue in 0..q, stored in four bytes without an offset.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Q28Coefficient(u32);

impl Q28Coefficient {
    /// Reject a noncanonical residue rather than reducing an attacker input.
    pub fn from_residue(value: u32) -> Result<Self, AkitaError> {
        if value >= MODULUS {
            return Err(invalid("noncanonical q28 coefficient"));
        }
        Ok(Self(value))
    }
    /// Encode a canonical centered representative, including both extrema.
    pub fn from_centered(value: i32) -> Result<Self, AkitaError> {
        if !(-CENTERED_BOUND..=CENTERED_BOUND).contains(&value) {
            return Err(invalid("q28 centered coefficient is out of range"));
        }
        Ok(Self(if value < 0 {
            (i64::from(value) + i64::from(MODULUS)) as u32
        } else {
            value as u32
        }))
    }
    /// Decode exactly four little-endian bytes, rejecting residues >=q.
    pub fn from_bytes(bytes: [u8; 4]) -> Result<Self, AkitaError> {
        Self::from_residue(u32::from_le_bytes(bytes))
    }
    /// Canonical nonnegative residue.
    pub const fn residue(self) -> u32 {
        self.0
    }
    /// Unique representative in [-(q-1)/2,(q-1)/2].
    pub const fn centered(self) -> i32 {
        if self.0 > CENTERED_BOUND as u32 {
            self.0 as i32 - MODULUS as i32
        } else {
            self.0 as i32
        }
    }
    /// Canonical little-endian representation.
    pub const fn bytes(self) -> [u8; 4] {
        self.0.to_le_bytes()
    }
}

fn invalid(reason: &str) -> AkitaError {
    AkitaError::InvalidInput(reason.into())
}
fn check_length(count: usize, length: usize) -> Result<(), AkitaError> {
    let expected = count
        .checked_mul(COEFFICIENT_BYTES)
        .ok_or_else(|| invalid("q28 byte length overflow"))?;
    if length != expected {
        return Err(AkitaError::InvalidSize {
            expected,
            actual: length,
        });
    }
    Ok(())
}

/// Encode canonical residues; invalid input leaves the output unchanged.
pub fn encode_residue_slice(values: &[u32], bytes: &mut [u8]) -> Result<(), AkitaError> {
    check_length(values.len(), bytes.len())?;
    for &value in values {
        Q28Coefficient::from_residue(value)?;
    }
    for (&value, bytes) in values.iter().zip(bytes.chunks_exact_mut(4)) {
        bytes.copy_from_slice(&value.to_le_bytes());
    }
    Ok(())
}
/// Decode canonical residues; malformed input leaves the output unchanged.
pub fn decode_residue_slice(bytes: &[u8], values: &mut [u32]) -> Result<(), AkitaError> {
    check_length(values.len(), bytes.len())?;
    for chunk in bytes.chunks_exact(4) {
        Q28Coefficient::from_bytes(chunk.try_into().map_err(|_| AkitaError::InvalidProof)?)?;
    }
    for (chunk, value) in bytes.chunks_exact(4).zip(values) {
        *value = u32::from_le_bytes(chunk.try_into().map_err(|_| AkitaError::InvalidProof)?);
    }
    Ok(())
}

/// Coefficient storage for one selected commitment-ring element.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q28Polynomial([Q28Coefficient; DEGREE]);
impl Q28Polynomial {
    /// Construct from canonical residues without accepting modular aliases.
    pub fn from_residues(values: [u32; DEGREE]) -> Result<Self, AkitaError> {
        let mut result = [Q28Coefficient(0); DEGREE];
        for (out, value) in result.iter_mut().zip(values) {
            *out = Q28Coefficient::from_residue(value)?;
        }
        Ok(Self(result))
    }
    /// Construct from canonical centered values.
    pub fn from_centered(values: [i32; DEGREE]) -> Result<Self, AkitaError> {
        let mut result = [Q28Coefficient(0); DEGREE];
        for (out, value) in result.iter_mut().zip(values) {
            *out = Q28Coefficient::from_centered(value)?;
        }
        Ok(Self(result))
    }
    /// Reject wrong byte lengths, the old three-byte codec, and noncanonical residues.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, AkitaError> {
        let mut residues = [0; DEGREE];
        decode_residue_slice(bytes, &mut residues)?;
        Self::from_residues(residues)
    }
    /// Canonical coefficient array, in increasing degree order.
    pub fn residues(&self) -> [u32; DEGREE] {
        self.0.map(Q28Coefficient::residue)
    }
    /// Centered coefficient array, in increasing degree order.
    pub fn centered(&self) -> [i32; DEGREE] {
        self.0.map(Q28Coefficient::centered)
    }
    /// Serialize exactly 648 canonical u32 residues.
    pub fn bytes(&self) -> Vec<u8> {
        self.0.iter().flat_map(|c| c.bytes()).collect()
    }
    /// Readable integer schoolbook reference, using the existing checked reducer.
    pub fn schoolbook_mul(&self, rhs: &Self) -> Result<Self, AkitaError> {
        let left = self.centered().map(i128::from);
        let right = rhs.centered().map(i128::from);
        let product = signed_trinomial_product::<DEGREE, MinusTrinomial>(&left, &right)?;
        Self::from_residues(product.map(|value| value.rem_euclid(i128::from(MODULUS)) as u32))
    }
    /// Multiply through the existing bounded limb transform and accumulator.
    pub fn ntt_mul(&self, rhs: &Self, domain: &TrinomialLimbDomain) -> Result<Self, AkitaError> {
        if domain.prime() != MODULUS || domain.primitive_root() != PRIMITIVE_ROOT_1944 {
            return Err(invalid("wrong q28 NTT domain"));
        }
        let mut left = domain.zero_slots();
        let mut right = domain.zero_slots();
        domain
            .forward_centered(&self.centered(), &mut left)
            .map_err(|e| invalid(&e.to_string()))?;
        domain
            .forward_centered(&rhs.centered(), &mut right)
            .map_err(|e| invalid(&e.to_string()))?;
        let mut accumulator = TrinomialLimbAccumulator::new(domain);
        accumulator
            .add_product(&left, &right)
            .map_err(|e| invalid(&e.to_string()))?;
        let mut output = domain.zero_slots();
        accumulator
            .finish(&mut output)
            .map_err(|e| invalid(&e.to_string()))?;
        let mut centered = [0; DEGREE];
        domain
            .inverse_centered(&output, &mut centered)
            .map_err(|e| invalid(&e.to_string()))?;
        Self::from_centered(centered)
    }
}

#[cfg(test)]
mod tests;
