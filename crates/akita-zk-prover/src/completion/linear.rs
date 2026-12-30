use super::*;
use akita_algebra::CyclotomicRing;
use akita_types::AkitaExpandedSetup;
use akita_zk_common::pad_commit::RingAdjointKernel;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Rows of the first-message and compression maps start one coefficient
/// after a ring boundary (or half-ring boundary for alternating K1 rows).
/// For W = eta[b..b+D] and w = eta[b+1..=b+D] as ring polynomials,
/// X w = W - eta[b] - eta[b+D] because X^D = -1. Thus the adjoint
/// sigma(M) w is the reversal of (eta[b] + eta[b+D]) M - M sigma(W).
/// The low factors of W are common to all slices and matrix rows.
pub(super) fn add_shifted_transpose<B: Field, E: ExtField<B>, const D: usize>(
    matrix: &[CyclotomicRing<B, D>],
    rows: usize,
    slices: usize,
    eta: &[E],
    weights: &[E],
    start: usize,
    out: &mut [E],
) -> Result<(), AkitaError> {
    let invalid = || AkitaError::InvalidSetup("invalid shifted adjoint geometry".into());
    let cols = akita_error::checked::exact_div(matrix.len(), rows).ok_or_else(invalid)?;
    let len = akita_error::checked::product([slices, D]).ok_or_else(invalid)?;
    let base = start.checked_sub(1).ok_or_else(invalid)?;
    if D < 2 || len == 0 || cols.checked_mul(len) != Some(out.len()) || !base.is_multiple_of(D / 2)
    {
        return Err(invalid());
    }
    let half = !base.is_multiple_of(D);
    let width = if half { D / 2 } else { D };
    let low = eta.get(..width.ilog2() as usize).ok_or_else(invalid)?;
    let kernel = RingAdjointKernel::<E, D>::new(low);
    let size = akita_error::checked::product([rows, len]).ok_or_else(invalid)?;
    let weights = weights
        .get(base..)
        .and_then(|w| w.get(..=size))
        .ok_or_else(invalid)?;
    // Summing a block cancels its low equality factors without division.
    let factors: Vec<_> = weights
        .windows(D + 1)
        .step_by(D)
        .map(|weights| {
            let sum = |w: &[E]| w.iter().copied().sum::<E>();
            (
                weights[0] + weights[D],
                sum(&weights[..width]),
                sum(&weights[width..D]),
            )
        })
        .collect();
    let fill = |(col, dst): (usize, &mut [E])| {
        for row in 0..rows {
            let m = matrix[row * cols + col].coefficients();
            let c = kernel.convolve(&m.map(E::lift_base));
            for (slice, target) in dst.chunks_exact_mut(D).enumerate() {
                let (edge, low, high) = factors[slice * rows + row];
                for ((v, &x), &y) in target.iter_mut().rev().zip(m).zip(&c) {
                    *v += edge.mul_base(x) - low * y;
                }
                if half {
                    // X^(-D/2) rotates the second half of W with a sign on wrap.
                    for (v, &x) in target.iter_mut().rev().zip(&c[width..]) {
                        *v -= high * x;
                    }
                    for (v, &x) in target[..width].iter_mut().rev().zip(&c[..width]) {
                        *v += high * x;
                    }
                }
            }
        }
    };
    #[cfg(feature = "parallel")]
    out.par_chunks_exact_mut(len)
        .enumerate()
        .with_min_len(8)
        .for_each(fill);
    #[cfg(not(feature = "parallel"))]
    out.chunks_exact_mut(len).enumerate().for_each(fill);
    Ok(())
}

/// For aligned rows, contract the matrix with the high equality factors
/// before applying the common low convolution once per output column.
/// The inner residual map uses each ring as a separate column with scale 1.
pub(super) fn aligned_transpose<B: Field + CanonicalEncoding, E: ExtField<B>, const D: usize>(
    setup: &AkitaExpandedSetup<B>,
    cols: usize,
    low: &[E],
    scales: &[E],
    out: &mut [E],
) -> Result<(), AkitaError> {
    if cols.checked_mul(D) != Some(out.len()) || low.len() != D.ilog2() as usize {
        return Err(AkitaError::InvalidSetup(
            "invalid aligned adjoint geometry".into(),
        ));
    }
    let matrix = setup
        .shared_matrix()
        .ring_view::<D>(scales.len(), cols)?
        .as_slice();
    let kernel = RingAdjointKernel::<E, D>::new(low);
    let fill = |(col, dst): (usize, &mut [E])| {
        let mut combined = [E::zero(); D];
        for (row, &scale) in matrix.chunks_exact(cols).zip(scales) {
            for (value, &x) in combined.iter_mut().zip(row[col].coefficients()) {
                *value += scale.mul_base(x);
            }
        }
        let image = CyclotomicRing::from_coefficients(kernel.convolve(&combined)).sigma_m1();
        // The outer residual shares its destination with the negative gadget.
        for (value, &coefficient) in dst.iter_mut().zip(image.coefficients()) {
            *value += coefficient;
        }
    };
    #[cfg(feature = "parallel")]
    out.par_chunks_exact_mut(D)
        .enumerate()
        .with_min_len(8)
        .for_each(fill);
    #[cfg(not(feature = "parallel"))]
    out.chunks_exact_mut(D).enumerate().for_each(fill);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use akita_zk_common::pad_commit::eval_ring_mat_transpose;
    use jolt_field::Prime128Offset6A23801F as F;

    #[test]
    fn sliced_and_half_aligned_weights_match_ring_products() {
        const D: usize = 32;
        let matrix: Vec<CyclotomicRing<F, D>> = (0..6)
            .map(|row| {
                CyclotomicRing::from_coefficients(core::array::from_fn(|i| {
                    F::from_u64((row * D + i + 1) as u64)
                }))
            })
            .collect();
        for low in [0, 1, 13] {
            let mut eta = core::array::from_fn::<_, 10, _>(|j| F::from_u64(j as u64 + 2));
            eta[1] = F::from_u64(low);
            let weights = akita_algebra::eq_evals_mapped(&eta, |w| w * F::from_u64(19)).unwrap();
            for (rows, slices, start) in [(2, 8, D + 1), (1, 1, D / 2 + 1), (1, 1, 1)] {
                let cols = matrix.len() / rows;
                let mut out = vec![F::from_u64(7); cols * slices * D];
                add_shifted_transpose(&matrix, rows, slices, &eta, &weights, start, &mut out)
                    .unwrap();
                for s in 0..slices {
                    let row = &weights[start + s * rows * D..][..rows * D];
                    let expected = eval_ring_mat_transpose(&matrix, cols, row).unwrap();
                    for (col, chunk) in expected.chunks_exact(D).enumerate() {
                        let offset = (col * slices + s) * D;
                        for i in 0..D {
                            assert_eq!(out[offset + i], F::from_u64(7) + chunk[i]);
                        }
                    }
                }
            }
        }
    }
}
