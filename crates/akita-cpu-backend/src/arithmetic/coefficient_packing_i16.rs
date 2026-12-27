//! Signed 16-bit coefficient-packing kernel.
//!
//! Each supported Solinas weight `E` splits into four signed 32-bit limbs
//! (`[i32; 4]`), so multiplying by an `i16` cell produces `|limb * cell| <= 2^46`
//! and up to 65,536 terms accumulate in `[i64; 4]` without overflow.

use std::any::{Any, TypeId};

use akita_error::AkitaError;
use akita_params::SubringCoefficientPackingGeometry;
use akita_types::FpExtEncoding;
use jolt_field::solinas::parallel::*;
use jolt_field::{
    CanonicalEncoding, ExtField, Field, Prime128Offset275, Prime128Offset6A23801F, Prime32Offset99,
    Prime64Offset59,
};

use super::{zero_vec, FusedPackingWeights};
use crate::opaque::SubringCoefficientPackingPlan;
use crate::sources::block_digits::{RingValueSource, RingValues};

const P32: u32 = u32::MAX - 98;
const HALF_P32: u32 = P32 / 2;
const P64: u64 = u64::MAX - 58;
const CUT_P64: u64 = (1u64 << 63) - (1u64 << 31);
const P128_6A23801F: u128 = u128::MAX - 0x6a23_801e;
const P128_275: u128 = u128::MAX - 274;
const MAX_POS_128: u128 = 0x7fff_ffff_7fff_ffff_7fff_ffff_7fff_ffff;

/// `65_536 * 2^31 * 2^15 = 2^62 < i64::MAX`.
const MAX_TERMS_PER_CHUNK: usize = 1 << 16;

#[derive(Clone, Copy)]
enum WeightKind {
    Fp32Ext4,
    Fp64Ext2,
    Fp128Offset6A23801F,
    Fp128Offset275,
}

impl WeightKind {
    fn for_pair<F: Field + CanonicalEncoding, E: ExtField<F>>() -> Option<Self> {
        let f = TypeId::of::<F>();
        if f == TypeId::of::<Prime32Offset99>() && E::DEGREE == 4 {
            Some(Self::Fp32Ext4)
        } else if f == TypeId::of::<Prime64Offset59>() && E::DEGREE == 2 {
            Some(Self::Fp64Ext2)
        } else if f == TypeId::of::<Prime128Offset6A23801F>() && E::DEGREE == 1 {
            Some(Self::Fp128Offset6A23801F)
        } else if f == TypeId::of::<Prime128Offset275>() && E::DEGREE == 1 {
            Some(Self::Fp128Offset275)
        } else {
            None
        }
    }
}

#[inline]
fn center_p32(u: u32) -> i32 {
    if u > HALF_P32 {
        (i64::from(u) - i64::from(P32)) as i32
    } else {
        u as i32
    }
}

#[inline]
fn split_p64(u: u64) -> [i32; 2] {
    let s = if u < CUT_P64 {
        i128::from(u)
    } else {
        i128::from(u) - i128::from(P64)
    };
    let lo = s as i32;
    let hi = ((s - i128::from(lo)) >> 32) as i32;
    [lo, hi]
}

#[inline]
fn split_p128(u: u128, modulus: u128) -> [i32; 4] {
    let mut limbs = [0i32; 4];
    if u <= MAX_POS_128 {
        let mut rem = u;
        for limb in &mut limbs {
            let lo = rem as i32;
            *limb = lo;
            rem = rem.wrapping_sub(i128::from(lo) as u128) >> 32;
        }
    } else {
        let mut neg = modulus - u;
        for limb in &mut limbs {
            let lo = neg.wrapping_neg() as i32;
            *limb = lo;
            neg = neg.wrapping_add(i128::from(lo) as u128) >> 32;
        }
    }
    limbs
}

fn encode_weights<F: Field + CanonicalEncoding, E: FpExtEncoding<F>>(
    kind: WeightKind,
    weights: &[E],
) -> Result<Vec<[i32; 4]>, AkitaError> {
    let mut encoded = Vec::new();
    encoded.try_reserve_exact(weights.len()).map_err(|_| {
        AkitaError::InvalidInput("coefficient-packing weight limb allocation failed".into())
    })?;
    let mismatch =
        || AkitaError::InvalidSetup("coefficient-packing extension encoding width mismatch".into());
    match kind {
        WeightKind::Fp32Ext4 => {
            for weight in weights {
                let [c0, c1, c2, c3] = weight.ext_coords() else {
                    return Err(mismatch());
                };
                let read = |c: &F| {
                    (c as &dyn Any)
                        .downcast_ref::<Prime32Offset99>()
                        .map(|v| center_p32(v.to_limbs()))
                        .ok_or_else(mismatch)
                };
                encoded.push([read(c0)?, read(c1)?, read(c2)?, read(c3)?]);
            }
        }
        WeightKind::Fp64Ext2 => {
            for weight in weights {
                let [c0, c1] = weight.ext_coords() else {
                    return Err(mismatch());
                };
                let read = |c: &F| {
                    (c as &dyn Any)
                        .downcast_ref::<Prime64Offset59>()
                        .map(|v| split_p64(v.to_limbs()))
                        .ok_or_else(mismatch)
                };
                let [a0, a1] = read(c0)?;
                let [b0, b1] = read(c1)?;
                encoded.push([a0, a1, b0, b1]);
            }
        }
        WeightKind::Fp128Offset6A23801F => {
            for weight in weights {
                let [c0] = weight.ext_coords() else {
                    return Err(mismatch());
                };
                let v = (c0 as &dyn Any)
                    .downcast_ref::<Prime128Offset6A23801F>()
                    .ok_or_else(mismatch)?;
                encoded.push(split_p128(v.to_canonical_u128(), P128_6A23801F));
            }
        }
        WeightKind::Fp128Offset275 => {
            for weight in weights {
                let [c0] = weight.ext_coords() else {
                    return Err(mismatch());
                };
                let v = (c0 as &dyn Any)
                    .downcast_ref::<Prime128Offset275>()
                    .ok_or_else(mismatch)?;
                encoded.push(split_p128(v.to_canonical_u128(), P128_275));
            }
        }
    }
    Ok(encoded)
}

#[inline]
fn accumulate_ring(cells: &[i16], weights: &[[i32; 4]], sums: &mut [[i64; 4]]) {
    match weights {
        [w0, w1, w2, w3] => {
            for (acc, chunk) in sums.iter_mut().zip(cells.chunks_exact(4)) {
                let c0 = i64::from(chunk[0]);
                let c1 = i64::from(chunk[1]);
                let c2 = i64::from(chunk[2]);
                let c3 = i64::from(chunk[3]);
                for lane in 0..4 {
                    acc[lane] += i64::from(w0[lane]) * c0
                        + i64::from(w1[lane]) * c1
                        + i64::from(w2[lane]) * c2
                        + i64::from(w3[lane]) * c3;
                }
            }
        }
        [w0, w1] => {
            for (acc, chunk) in sums.iter_mut().zip(cells.chunks_exact(2)) {
                let c0 = i64::from(chunk[0]);
                let c1 = i64::from(chunk[1]);
                for lane in 0..4 {
                    acc[lane] += i64::from(w0[lane]) * c0 + i64::from(w1[lane]) * c1;
                }
            }
        }
        [w0] => {
            for (acc, &cell) in sums.iter_mut().zip(cells) {
                let c0 = i64::from(cell);
                for lane in 0..4 {
                    acc[lane] += i64::from(w0[lane]) * c0;
                }
            }
        }
        _ => {
            let stride = weights.len();
            for (acc, chunk) in sums.iter_mut().zip(cells.chunks_exact(stride)) {
                for (&cell, w) in chunk.iter().zip(weights) {
                    let c = i64::from(cell);
                    for lane in 0..4 {
                        acc[lane] += i64::from(w[lane]) * c;
                    }
                }
            }
        }
    }
}

fn reduce_sums_into<F: Field>(
    kind: WeightKind,
    geometry: SubringCoefficientPackingGeometry,
    sums: &[[i64; 4]],
    output_coordinates: &mut [F],
) -> Result<(), AkitaError> {
    let out_of_bounds = || {
        AkitaError::Internal("coefficient-packing output coordinate is outside its geometry".into())
    };
    match kind {
        WeightKind::Fp32Ext4 => {
            for (subring_index, &[a0, a1, a2, a3]) in sums.iter().enumerate() {
                let coords = [
                    F::from_i64(a0),
                    F::from_i64(a1),
                    F::from_i64(a2),
                    F::from_i64(a3),
                ];
                for (ext_coord, coord) in coords.into_iter().enumerate() {
                    let local_index =
                        geometry.partial_base_field_coordinate_index(ext_coord, subring_index)?;
                    *output_coordinates
                        .get_mut(local_index)
                        .ok_or_else(out_of_bounds)? += coord;
                }
            }
        }
        WeightKind::Fp64Ext2 => {
            for (subring_index, &[a0, a1, a2, a3]) in sums.iter().enumerate() {
                let coords = [
                    F::from_i128(i128::from(a0) + (i128::from(a1) << 32)),
                    F::from_i128(i128::from(a2) + (i128::from(a3) << 32)),
                ];
                for (ext_coord, coord) in coords.into_iter().enumerate() {
                    let local_index =
                        geometry.partial_base_field_coordinate_index(ext_coord, subring_index)?;
                    *output_coordinates
                        .get_mut(local_index)
                        .ok_or_else(out_of_bounds)? += coord;
                }
            }
        }
        WeightKind::Fp128Offset6A23801F | WeightKind::Fp128Offset275 => {
            let two_64 = F::from_u128(1u128 << 64);
            for (subring_index, &[a0, a1, a2, a3]) in sums.iter().enumerate() {
                let lo = F::from_i128(i128::from(a0) + (i128::from(a1) << 32));
                let hi = F::from_i128(i128::from(a2) + (i128::from(a3) << 32));
                let local_index = geometry.partial_base_field_coordinate_index(0, subring_index)?;
                *output_coordinates
                    .get_mut(local_index)
                    .ok_or_else(out_of_bounds)? += lo + hi * two_64;
            }
        }
    }
    Ok(())
}

/// Coefficient-packing partials for an `i16` ring source over a supported
/// Solinas field pair, or `None` when the field pair or stride falls back to
/// the generic kernel.
#[tracing::instrument(skip_all, name = "coefficient_packing_partials_i16")]
pub(crate) fn try_i16_coefficient_packing_partials<F, E, S, const D: usize>(
    source: &S,
    live_coeff_len: usize,
    full_len: usize,
    source_num_vars: usize,
    fused_weights: &FusedPackingWeights<'_, E>,
) -> Option<Result<Vec<F>, AkitaError>>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F> + FpExtEncoding<F>,
    S: RingValueSource<F, D>,
{
    let kind = WeightKind::for_pair::<F, E>()?;
    let plan = SubringCoefficientPackingPlan {
        tables: fused_weights.tables(),
    };
    if let Err(err) = plan.validate::<D>(source_num_vars) {
        return Some(Err(err));
    }
    let point = plan.tables.point();
    let geometry = point.geometry();
    let stride = geometry.subring_embedding_stride();
    if stride == 0 || stride > MAX_TERMS_PER_CHUNK {
        return None;
    }
    Some(run_i16_partials(
        kind,
        source,
        live_coeff_len,
        full_len,
        fused_weights,
    ))
}

fn run_i16_partials<F, E, S, const D: usize>(
    kind: WeightKind,
    source: &S,
    live_coeff_len: usize,
    full_len: usize,
    fused_weights: &FusedPackingWeights<'_, E>,
) -> Result<Vec<F>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F> + FpExtEncoding<F>,
    S: RingValueSource<F, D>,
{
    let point = fused_weights.tables().point();
    let geometry = point.geometry();
    if E::DEGREE != geometry.extension_degree() {
        return Err(AkitaError::InvalidSetup(
            "coefficient-packing field extension degree mismatch".into(),
        ));
    }
    let nonzero_positions = live_coeff_len.div_ceil(D);
    if nonzero_positions > point.num_live_positions() {
        return Err(AkitaError::InvalidSize {
            expected: point.num_live_positions(),
            actual: nonzero_positions,
        });
    }
    let num_blocks = point.num_live_blocks();
    let partial_width = geometry.partial_base_field_width();
    let output_len = num_blocks.checked_mul(partial_width).ok_or_else(|| {
        AkitaError::InvalidInput("coefficient-packing output length overflow".into())
    })?;
    let s = geometry.challenge_subring_dimension();
    let stride = geometry.subring_embedding_stride();
    let positions_per_chunk = (MAX_TERMS_PER_CHUNK / stride).max(1);
    let weight_limbs = encode_weights::<F, E>(kind, fused_weights.values())?;
    let full_live = live_coeff_len == full_len;

    let block_coordinates = cfg_into_iter!(0..num_blocks)
        .map(|block_index| {
            let first_position = block_index
                .checked_mul(point.num_positions_per_block())
                .ok_or_else(|| {
                    AkitaError::InvalidInput("coefficient-packing block offset overflow".into())
                })?;
            let live_in_block = point
                .num_live_positions()
                .checked_sub(first_position)
                .ok_or_else(|| {
                    AkitaError::Internal(
                        "coefficient-packing block starts beyond the live positions".into(),
                    )
                })?
                .min(point.num_positions_per_block())
                .min(nonzero_positions.saturating_sub(first_position));
            let mut output_coordinates = zero_vec::<F>(partial_width)?;
            if live_in_block == 0 {
                return Ok(output_coordinates);
            }
            let mut sums = vec![[0i64; 4]; s];
            for chunk_start in (0..live_in_block).step_by(positions_per_chunk) {
                if chunk_start > 0 {
                    sums.fill([0; 4]);
                }
                let chunk_end = (chunk_start + positions_per_chunk).min(live_in_block);
                for position_in_block in chunk_start..chunk_end {
                    let position =
                        first_position
                            .checked_add(position_in_block)
                            .ok_or_else(|| {
                                AkitaError::Internal(
                                    "i16 coefficient-packing position overflow".into(),
                                )
                            })?;
                    let weights =
                        &weight_limbs[position_in_block * stride..(position_in_block + 1) * stride];
                    let values = source.values(position)?;
                    let ring = values.i16_coeffs().ok_or_else(|| {
                        AkitaError::Internal(
                            "i16 coefficient-packing source omitted i16 ring".into(),
                        )
                    })?;
                    if full_live || (position + 1) * D <= live_coeff_len {
                        accumulate_ring(ring.as_slice(), weights, &mut sums);
                    } else {
                        let live = live_coeff_len.saturating_sub(position * D);
                        let mut masked = [0i16; D];
                        masked[..live].copy_from_slice(&ring[..live]);
                        accumulate_ring(masked.as_slice(), weights, &mut sums);
                    }
                }
                reduce_sums_into(kind, geometry, &sums, &mut output_coordinates)?;
            }
            Ok(output_coordinates)
        })
        .collect::<Result<Vec<_>, AkitaError>>()?;

    let mut output = Vec::new();
    output.try_reserve_exact(output_len).map_err(|_| {
        AkitaError::InvalidInput(format!(
            "coefficient-packing output allocation failed for {output_len} elements"
        ))
    })?;
    for coordinates in block_coordinates {
        output.extend(coordinates);
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolt_field::Ring;

    fn recompose_p64(limbs: [i64; 2]) -> Prime64Offset59 {
        Prime64Offset59::from_i128(i128::from(limbs[0]) + (i128::from(limbs[1]) << 32))
    }

    fn recompose_p128<F: Field>(limbs: [i64; 4]) -> F {
        let two_64 = F::from_u128(1u128 << 64);
        let lo = F::from_i128(i128::from(limbs[0]) + (i128::from(limbs[1]) << 32));
        let hi = F::from_i128(i128::from(limbs[2]) + (i128::from(limbs[3]) << 32));
        lo + hi * two_64
    }

    fn check_p128_modulus<F: Field>(modulus: u128) {
        let samples = [
            0u128,
            1,
            (1u128 << 31) - 1,
            1u128 << 31,
            (1u128 << 32) - 1,
            1u128 << 32,
            (1u128 << 63) - 1,
            1u128 << 63,
            (1u128 << 64) - 1,
            1u128 << 64,
            (1u128 << 95) - 1,
            1u128 << 95,
            (1u128 << 96) - 1,
            1u128 << 96,
            MAX_POS_128 - 2,
            MAX_POS_128 - 1,
            MAX_POS_128,
            MAX_POS_128 + 1,
            MAX_POS_128 + 2,
            MAX_POS_128 + (1u128 << 31),
            MAX_POS_128 + (1u128 << 63),
            MAX_POS_128 + (1u128 << 95),
            modulus - MAX_POS_128 - 1,
            modulus - MAX_POS_128,
            modulus - MAX_POS_128 + 1,
            modulus - (1u128 << 96),
            modulus - (1u128 << 64),
            modulus - (1u128 << 32),
            modulus - (1u128 << 31),
            modulus - 2,
            modulus - 1,
        ];
        for u in samples {
            let limbs = split_p128(u, modulus);
            assert_eq!(recompose_p128::<F>(limbs.map(i64::from)), F::from_u128(u));
            for cell in [i16::MIN, -1, 0, 1, i16::MAX] {
                let scaled = limbs.map(|limb| i64::from(limb) * i64::from(cell));
                assert_eq!(
                    recompose_p128::<F>(scaled),
                    F::from_u128(u) * F::from_i16(cell)
                );
            }
            // Worst-case full-chunk accumulation must not overflow i64.
            let full_chunk = limbs.map(|limb| {
                i64::from(limb)
                    .checked_mul(i64::from(i16::MIN))
                    .and_then(|term| term.checked_mul(MAX_TERMS_PER_CHUNK as i64))
                    .expect("full chunk stays inside i64")
            });
            assert_eq!(
                recompose_p128::<F>(full_chunk),
                F::from_u128(u) * F::from_i16(i16::MIN) * F::from_u64(MAX_TERMS_PER_CHUNK as u64)
            );
        }
    }

    #[test]
    fn i16_weight_limb_split_recompose_boundaries() {
        for u in [
            0u32,
            1,
            HALF_P32 - 1,
            HALF_P32,
            HALF_P32 + 1,
            P32 - 2,
            P32 - 1,
        ] {
            let c = center_p32(u);
            assert_eq!(
                Prime32Offset99::from_i64(i64::from(c)),
                Prime32Offset99::from_u32(u)
            );
            for cell in [i16::MIN, -1, 0, 1, i16::MAX] {
                assert_eq!(
                    Prime32Offset99::from_i64(i64::from(c) * i64::from(cell)),
                    Prime32Offset99::from_u32(u) * Prime32Offset99::from_i16(cell)
                );
            }
        }

        for u in [
            0u64,
            1,
            (1u64 << 31) - 1,
            1u64 << 31,
            (1u64 << 32) - 1,
            1u64 << 32,
            CUT_P64 - 2,
            CUT_P64 - 1,
            CUT_P64,
            CUT_P64 + 1,
            CUT_P64 + 2,
            P64 / 2,
            P64 - (1u64 << 32),
            P64 - (1u64 << 31),
            P64 - 2,
            P64 - 1,
        ] {
            let limbs = split_p64(u);
            assert_eq!(
                recompose_p64(limbs.map(i64::from)),
                Prime64Offset59::from_u64(u)
            );
            for cell in [i16::MIN, -1, 0, 1, i16::MAX] {
                let scaled = limbs.map(|limb| i64::from(limb) * i64::from(cell));
                assert_eq!(
                    recompose_p64(scaled),
                    Prime64Offset59::from_u64(u) * Prime64Offset59::from_i16(cell)
                );
            }
        }

        check_p128_modulus::<Prime128Offset6A23801F>(P128_6A23801F);
        check_p128_modulus::<Prime128Offset275>(P128_275);
    }
}
