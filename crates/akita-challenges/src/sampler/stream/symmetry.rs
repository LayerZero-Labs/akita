//! Signed Galois symmetrization of operator-norm challenges, for the projected
//! L2 norm check (#538).
//!
//! The odd residues `J` modulo `2d` act on `Z[X]/(X^d + 1)` by the ring
//! automorphisms `σ_J: X -> X^J`, and `σ_J(c)(ζ) = c(ζ^J)`. For a fixed
//! primitive `2d`-th root of unity `ζ`, `ζ^J` runs over all `d` of them once,
//! so with `J` uniform `E_J |σ_J(c)(ζ)|^2` is the mean of `|c|^2` over the
//! roots, which is `‖c‖_2^2` by Parseval. A uniform sign `ε` centers
//! `c' = ε σ_J(c)`. For any law of `c` on a fixed-weight shell, and sources
//! fixed before the draw, `E‖Σ_b c'_b s_b‖^2 = κ₂^2 Σ_b ‖s_b‖^2` exactly,
//! the response mean the norm check prices (`specs/projected-l2-norm-check.md`).
//! `σ_J` and `ε` permute and negate the values `c(ζ)` and map the shell onto
//! itself, so `c'` keeps the operator norm and every coefficient norm of `c`.
//!
//! Challenge `i` reads `log2(d) + 1` bits at bit `B K + i (log2(d) + 1)`,
//! after the `B` candidates of `K` bits: the low bit is `ε` (1 negates) and the
//! rest is `k`, with `J = 2k + 1`. The trailer has a fixed position and no
//! candidate reads it, so `(J, ε)` is uniform and independent of which
//! candidates are accepted and of their values.

use super::{read_bits, SparseChallengeShell, SparseChallengeStream, WORD_BITS};
use crate::{SparseChallenge, SparseChallengeCoefficients, SparseChallengePositions};
use akita_error::{checked, AkitaError};
use smallvec::{smallvec, SmallVec};

/// Trailer bits per challenge: `log2(d)` for `J` and one for `ε`.
pub(super) const fn signed_automorphism_bits(ring_d: usize) -> usize {
    ring_d.trailing_zeros() as usize + 1
}

impl SparseChallengeShell {
    pub(super) fn check_signed_automorphism(&self) -> Result<(), AkitaError> {
        if self.certificate.is_none() {
            return Err(AkitaError::InvalidSetup(
                "signed-automorphism symmetrization needs an operator-norm family".into(),
            ));
        }
        if !self.ring_d.is_power_of_two() {
            return Err(AkitaError::InvalidSetup(
                "signed-automorphism symmetrization needs a power-of-two ring dimension".into(),
            ));
        }
        Ok(())
    }
}

impl SparseChallengeStream {
    /// Map each accepted challenge by the signed automorphism its trailer
    /// names.
    pub(super) fn signed_automorphisms(
        &self,
        message: &[u8],
        challenges: &[SparseChallenge],
    ) -> Result<Vec<SparseChallenge>, AkitaError> {
        let ring_d = self.shell.ring_d;
        let width = signed_automorphism_bits(ring_d);
        let overflow = || AkitaError::Internal("symmetry trailer offset overflow".into());
        let start = self
            .candidates
            .checked_mul(self.shell.candidate_bits)
            .ok_or_else(overflow)?;
        challenges
            .iter()
            .enumerate()
            .map(|(index, challenge)| {
                let offset = checked::mul_add(index, width, start).ok_or_else(overflow)?;
                let word = read_bits(message, offset, width as u32)?;
                // `word < 2d`, so the exponent is odd and below `2d`.
                let exponent = (word >> 1) as usize * 2 + 1;
                challenge.signed_automorphism(ring_d, exponent, word & 1 == 1)
            })
            .collect()
    }
}

impl SparseChallenge {
    /// `ε σ_J(self)` in `Z[X]/(X^d + 1)` for an odd `J = exponent < 2d`, with
    /// `ε = -1` when `negate`: the term `c X^p` maps to `c X^(J p mod 2d)`, and
    /// `X^d = -1`. The output lists the ±1 positions in increasing order, then
    /// the ±2 positions, as the stream decoder does.
    pub(crate) fn signed_automorphism(
        &self,
        ring_d: usize,
        exponent: usize,
        negate: bool,
    ) -> Result<Self, AkitaError> {
        let invalid = || AkitaError::Internal("invalid signed automorphism".into());
        let modulus = ring_d.checked_mul(2).ok_or_else(invalid)?;
        if !ring_d.is_power_of_two()
            || exponent.is_multiple_of(2)
            || exponent >= modulus
            || self.positions.len() != self.coeffs.len()
        {
            return Err(invalid());
        }
        // Support bitmaps per magnitude and one sign bitmap; reading them in
        // word order yields the canonical order without a sort.
        let words = ring_d.div_ceil(WORD_BITS);
        let mut support: [SmallVec<[u64; 8]>; 2] = [smallvec![0; words], smallvec![0; words]];
        let mut negative: SmallVec<[u64; 8]> = smallvec![0; words];
        for (&position, &coeff) in self.positions.iter().zip(&self.coeffs) {
            let position = position as usize;
            if position >= ring_d {
                return Err(invalid());
            }
            // `2d` is a power of two, so the wrapped product is exact mod `2d`,
            // and `X^(d + i) = -X^i`. The branch-free forms below matter: the
            // wrap and the signs are uniform, so branches on them mispredict.
            let image = position.wrapping_mul(exponent) & (modulus - 1);
            let wrapped = image & ring_d != 0;
            let image = image & (ring_d - 1);
            let class = match coeff.unsigned_abs() {
                1 => &mut support[0],
                2 => &mut support[1],
                _ => return Err(invalid()),
            };
            let (word, bit) = (image / WORD_BITS, 1u64 << (image % WORD_BITS));
            let slot = class.get_mut(word).ok_or_else(invalid)?;
            if *slot & bit != 0 {
                return Err(invalid());
            }
            *slot |= bit;
            let flip = u64::from((coeff < 0) ^ wrapped ^ negate);
            *negative.get_mut(word).ok_or_else(invalid)? |= bit & flip.wrapping_neg();
        }
        let mut positions = SparseChallengePositions::new();
        let mut coeffs = SparseChallengeCoefficients::new();
        for (class, magnitude) in support.iter().zip([1i8, 2]) {
            for (word, (&bits, &signs)) in class.iter().zip(&negative).enumerate() {
                let mut bits = bits;
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let position = word * WORD_BITS + bit;
                    positions.push(u32::try_from(position).map_err(|_| invalid())?);
                    coeffs.push(magnitude * (1 - 2 * ((signs >> bit) & 1) as i8));
                }
            }
        }
        Ok(Self { positions, coeffs })
    }
}
