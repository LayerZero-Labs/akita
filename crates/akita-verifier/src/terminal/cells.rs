//! Terminal `A * z` products per cell width (#538).
//!
//! Every width runs the one prepared signed-i16 kernel. An `i32` cell splits
//! into balanced radix-`2^16` limbs `z = lo + 2^16 * hi` with both limbs in
//! `i16`, so `A * z = A * lo + 2^16 * (A * hi)` takes two exact products of the
//! same prepared matrix, at the same CRT capacity as an `i16` terminal.

use akita_algebra::CyclotomicRing;
use akita_error::AkitaError;
use akita_params::TerminalCell;
use akita_types::PreparedNttCache;
use jolt_field::{CanonicalEncoding, Field};

use crate::prepared_cache::TERMINAL_I16_LOG_BASIS;

/// A [`TerminalCell`] whose prepared terminal product the verifier computes.
pub(super) trait TerminalNttCell: TerminalCell {
    fn mat_vec<F: Field + CanonicalEncoding, const D: usize>(
        prepared: &PreparedNttCache<D>,
        num_rows: usize,
        rhs: &[[Self; D]],
    ) -> Result<Vec<CyclotomicRing<F, D>>, AkitaError>;
}

impl TerminalNttCell for i16 {
    #[inline]
    fn mat_vec<F: Field + CanonicalEncoding, const D: usize>(
        prepared: &PreparedNttCache<D>,
        num_rows: usize,
        rhs: &[[Self; D]],
    ) -> Result<Vec<CyclotomicRing<F, D>>, AkitaError> {
        prepared.mat_vec_i16(TERMINAL_I16_LOG_BASIS, num_rows, rhs)
    }
}

impl TerminalNttCell for i32 {
    fn mat_vec<F: Field + CanonicalEncoding, const D: usize>(
        prepared: &PreparedNttCache<D>,
        num_rows: usize,
        rhs: &[[Self; D]],
    ) -> Result<Vec<CyclotomicRing<F, D>>, AkitaError> {
        let mut low = Vec::new();
        let mut high = Vec::new();
        low.try_reserve_exact(rhs.len())
            .and_then(|()| high.try_reserve_exact(rhs.len()))
            .map_err(|_| AkitaError::InvalidProof)?;
        for ring in rhs {
            let mut low_ring = [0i16; D];
            let mut high_ring = [0i16; D];
            for ((&value, low), high) in ring.iter().zip(&mut low_ring).zip(&mut high_ring) {
                // Truncation keeps the low 16 bits, read as the balanced limb.
                #[expect(clippy::cast_possible_truncation, reason = "balanced low limb")]
                let low_limb = value as i16;
                *low = low_limb;
                *high = i16::try_from((i64::from(value) - i64::from(low_limb)) >> 16)
                    .map_err(|_| AkitaError::InvalidProof)?;
            }
            low.push(low_ring);
            high.push(high_ring);
        }
        let radix = F::from_u64(1 << 16);
        let low = prepared.mat_vec_i16::<F>(TERMINAL_I16_LOG_BASIS, num_rows, &low)?;
        let high = prepared.mat_vec_i16::<F>(TERMINAL_I16_LOG_BASIS, num_rows, &high)?;
        Ok(low
            .into_iter()
            .zip(high)
            .map(|(low, high)| low + high.scale(&radix))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use akita_params::{FlatMatrix, TERMINAL_I32_CELL_LIMIT};
    use akita_types::{prepare_ntt_cache, NttCacheMode};
    use jolt_field::{Prime128Offset275 as F, Ring};

    const D: usize = 64;
    const WIDTH: usize = 6;

    #[test]
    fn i32_product_matches_the_schoolbook_ring_product() {
        let matrix: Vec<CyclotomicRing<F, D>> = (0..2 * WIDTH)
            .map(|entry| {
                CyclotomicRing::from_coefficients(std::array::from_fn(|coefficient| {
                    F::from_i64(((entry * 31 + coefficient * 7) % 61) as i64 - 30)
                }))
            })
            .collect();
        let limit = i32::try_from(TERMINAL_I32_CELL_LIMIT).unwrap();
        let extremes = [
            limit,
            -limit,
            i32::from(i16::MIN),
            i32::from(i16::MAX) + 1,
            0,
        ];
        let rhs: Vec<[i32; D]> = (0..WIDTH)
            .map(|ring| {
                std::array::from_fn(|coefficient| {
                    let index = ring * D + coefficient;
                    extremes
                        .get(index)
                        .copied()
                        .unwrap_or_else(|| (index as i32).wrapping_mul(0x5bd1_e995) % (limit / 2))
                })
            })
            .collect();
        let prepared = prepare_ntt_cache(
            FlatMatrix::from_ring_slice(&matrix)
                .ring_view::<D>(2, WIDTH)
                .unwrap(),
            NttCacheMode::ExactNegacyclic {
                width: WIDTH,
                rhs_abs_bound: 1 << 15,
            },
        )
        .unwrap();
        let rhs_rings: Vec<CyclotomicRing<F, D>> = rhs
            .iter()
            .map(|ring| {
                CyclotomicRing::from_coefficients(ring.map(|value| F::from_i64(value.into())))
            })
            .collect();
        let expected: Vec<_> = matrix
            .chunks_exact(WIDTH)
            .map(|row| {
                row.iter()
                    .zip(&rhs_rings)
                    .fold(CyclotomicRing::zero(), |sum, (lhs, rhs)| sum + *lhs * *rhs)
            })
            .collect();
        assert_eq!(
            <i32 as TerminalNttCell>::mat_vec::<F, D>(&prepared, 2, &rhs).unwrap(),
            expected
        );
    }

    #[test]
    fn i32_product_rejects_a_cell_without_a_two_limb_split() {
        let matrix = vec![CyclotomicRing::<F, D>::one(); 1];
        let prepared = prepare_ntt_cache(
            FlatMatrix::from_ring_slice(&matrix)
                .ring_view::<D>(1, 1)
                .unwrap(),
            NttCacheMode::ExactNegacyclic {
                width: 1,
                rhs_abs_bound: 1 << 15,
            },
        )
        .unwrap();
        let mut rhs = [[0i32; D]];
        rhs[0][0] = i32::MAX;
        assert!(matches!(
            <i32 as TerminalNttCell>::mat_vec::<F, D>(&prepared, 1, &rhs),
            Err(AkitaError::InvalidProof)
        ));
    }
}
