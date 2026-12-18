use super::super::{
    centered_i32_cyclic_rows_device, mat_vec_mul_ntt_single_i8, multi_slice_i8_cyclic_rows_device,
    single_i8_cyclic_rows_device, CyclicMatrixView, CyclicQuotientDevice, MultiSliceCyclicInput,
};
use super::*;
use crate::commitment::for_each_outer_slice_input;
use akita_algebra::ntt::MontCoeff;
use akita_error::AkitaError;
use akita_params::{CommitmentSliceCount, CommitmentSliceGeometry};
use akita_types::prepare_page_aligned_cyclic_ntt_cache;

type F = Fp64<4294967197>;
const D: usize = 64;
const K: usize = Q32_NUM_PRIMES;
const ROWS: usize = 3;
const WIDTH: usize = 12;
const LOG_BASIS: u32 = 3;

/// Decodes the viewed matrix and returns schoolbook cyclic products over `F`.
#[derive(Debug)]
struct SchoolbookDevice<'a> {
    params: &'a CrtNttParamSet<i32, K, D>,
}

impl SchoolbookDevice<'_> {
    fn products(&self, matrix: &CyclicMatrixView<'_>, rhs: &[CyclotomicRing<F, D>]) -> Vec<i32> {
        assert_eq!(
            (matrix.ring_d, matrix.num_primes, matrix.width),
            (D, K, rhs.len())
        );
        let rings = matrix
            .matrix_limbs
            .chunks_exact(K * D)
            .map(|limbs| {
                let mut crt = CyclotomicCrtNtt::<i32, K, D>::zero();
                for (limb, residues) in crt.limbs.iter_mut().zip(limbs.chunks_exact(D)) {
                    for (dst, &residue) in limb.iter_mut().zip(residues) {
                        *dst = MontCoeff::from_raw(residue);
                    }
                }
                crt.to_ring_cyclic::<F>(self.params)
            })
            .collect::<Vec<_>>();
        let mut limbs = Vec::new();
        for row in rings.chunks_exact(matrix.width) {
            let product = row
                .iter()
                .zip(rhs)
                .fold(CyclotomicRing::zero(), |acc, (lhs, rhs)| {
                    acc + cyclic_product(lhs, rhs)
                });
            let crt = CyclotomicCrtNtt::<i32, K, D>::from_ring_cyclic(&product, self.params);
            for (limb, &prime) in crt.limbs.iter().zip(matrix.primes) {
                limbs.extend(limb.iter().map(|coeff| coeff.raw().rem_euclid(prime)));
            }
        }
        limbs
    }
}

fn digit_ring(digits: &[i8]) -> CyclotomicRing<F, D> {
    CyclotomicRing::from_coefficients(std::array::from_fn(|k| F::from_i64(i64::from(digits[k]))))
}

impl CyclicQuotientDevice for SchoolbookDevice<'_> {
    unsafe fn centered_i32_cyclic(
        &self,
        matrix: &CyclicMatrixView<'_>,
        z_flat: &[i32],
        max_allowed_abs: u64,
    ) -> Option<Result<Vec<i32>, AkitaError>> {
        if z_flat
            .iter()
            .any(|z| u64::from(z.unsigned_abs()) > max_allowed_abs)
        {
            return None;
        }
        let rhs = z_flat
            .chunks_exact(D)
            .map(|z| centered_i32_ring(z.try_into().unwrap()))
            .collect::<Vec<_>>();
        Some(Ok(self.products(matrix, &rhs)))
    }

    unsafe fn multi_slice_i8_cyclic(
        &self,
        matrix: &CyclicMatrixView<'_>,
        input: &MultiSliceCyclicInput<'_>,
    ) -> Option<Result<Vec<i32>, AkitaError>> {
        let planes = input.t_hat_flat.chunks_exact(D).collect::<Vec<_>>();
        let mut limbs = Vec::new();
        for &(start, end) in input.slice_block_ranges {
            let mut rhs = Vec::new();
            for claim in planes.chunks(input.planes_per_claim) {
                let live = &claim[start * input.per_block..end * input.per_block];
                rhs.extend(live.iter().map(|plane| digit_ring(plane)));
                let padding = (input.max_blocks - (end - start)) * input.per_block;
                rhs.resize(rhs.len() + padding, CyclotomicRing::zero());
            }
            limbs.extend(self.products(matrix, &rhs));
        }
        Some(Ok(limbs))
    }

    unsafe fn single_i8_ntt(
        &self,
        matrix: &CyclicMatrixView<'_>,
        digits: &[i8],
        _digit_bound: u64,
    ) -> Option<Result<Vec<i32>, AkitaError>> {
        let rhs = digits.chunks_exact(D).map(digit_ring).collect::<Vec<_>>();
        Some(Ok(self.products(matrix, &rhs)))
    }
}

#[derive(Debug)]
struct DecliningDevice;

impl CyclicQuotientDevice for DecliningDevice {
    unsafe fn centered_i32_cyclic(
        &self,
        _: &CyclicMatrixView<'_>,
        _: &[i32],
        _: u64,
    ) -> Option<Result<Vec<i32>, AkitaError>> {
        None
    }

    unsafe fn multi_slice_i8_cyclic(
        &self,
        _: &CyclicMatrixView<'_>,
        _: &MultiSliceCyclicInput<'_>,
    ) -> Option<Result<Vec<i32>, AkitaError>> {
        None
    }
}

/// Page-aligned cyclic and ordinary both-transform caches of one matrix.
fn slots() -> (PreparedNttCache<D>, PreparedNttCache<D>) {
    let rings = (0..ROWS * WIDTH)
        .map(|idx| {
            CyclotomicRing::<F, D>::from_coefficients(std::array::from_fn(|k| {
                F::from_u64((idx as u64 + 1) * 2_654_435_761 + (k as u64) * 40_503)
            }))
        })
        .collect::<Vec<_>>();
    let flat = FlatMatrix::from_ring_slice(&rings);
    let view = || flat.ring_view::<D>(ROWS, WIDTH).unwrap();
    (
        prepare_page_aligned_cyclic_ntt_cache(view()).unwrap(),
        prepare_both_transforms(view()).unwrap(),
    )
}

/// Two slices of two polynomials over `WIDTH` matrix columns. Five live
/// blocks split 2 + 3, so the first slice is zero-padded.
fn two_slice_geometry() -> CommitmentSliceGeometry {
    let geometry =
        CommitmentSliceGeometry::try_new(CommitmentSliceCount::TWO, 5, 2, 1, 2, 1, 1).unwrap();
    assert_eq!(geometry.physical_input_width(), WIDTH);
    geometry
}

fn digits(count: usize, seed: usize) -> Vec<[i8; D]> {
    (0..count)
        .map(|j| std::array::from_fn(|k| ((seed + 5 * j + 3 * k) % 8) as i8 - 4))
        .collect()
}

#[test]
fn device_single_i8_rows_match_cpu_cyclic_matvec() {
    let (page, _) = slots();
    let device = SchoolbookDevice {
        params: page.q32_base().unwrap().params(),
    };
    let digits = digits(WIDTH, 1);
    let expected =
        mat_vec_mul_ntt_single_i8_cyclic::<F, D>(&page, ROWS, WIDTH, &digits, LOG_BASIS).unwrap();
    let got = single_i8_cyclic_rows_device::<F, D>(&device, &page, ROWS, WIDTH, &digits, LOG_BASIS);
    assert_eq!(got.unwrap().unwrap(), expected);
}

#[test]
fn device_multi_slice_rows_match_per_slice_cpu_matvec() {
    let (page, _) = slots();
    let device = SchoolbookDevice {
        params: page.q32_base().unwrap().params(),
    };
    let geometry = two_slice_geometry();
    let t_hat = digits(geometry.logical_input_width(), 2);
    let mut expected = Vec::new();
    for_each_outer_slice_input::<D>(t_hat.chunks(10), &[], &geometry, |input| {
        expected.extend(mat_vec_mul_ntt_single_i8_cyclic::<F, D>(
            &page, ROWS, WIDTH, input, LOG_BASIS,
        )?);
        Ok(())
    })
    .unwrap();
    let got = multi_slice_i8_cyclic_rows_device::<F, D>(
        &device, &page, &t_hat, &geometry, ROWS, LOG_BASIS,
    );
    assert_eq!(got.unwrap().unwrap(), expected);
}

#[test]
fn device_centered_cyclic_rows_recover_cpu_a_quotients() {
    let (page, both) = slots();
    let device = SchoolbookDevice {
        params: page.q32_base().unwrap().params(),
    };
    let z_digits = digits(WIDTH, 3);
    let z = z_digits
        .iter()
        .map(|digits| digits.map(i32::from))
        .collect::<Vec<_>>();
    let cyclic = centered_i32_cyclic_rows_device::<F, D>(&device, &page, ROWS, &z, 4)
        .unwrap()
        .unwrap();
    let negacyclic =
        mat_vec_mul_ntt_single_i8::<F, D>(&both, ROWS, WIDTH, &z_digits, LOG_BASIS).unwrap();
    let quotients = fused_split_eq_quotients::<F, D>(&both, 0, ROWS, &[], &z, 4)
        .unwrap()
        .a_quotients;
    // Cyclic = low + high and negacyclic = low - high halves of each product.
    for ((cyclic, negacyclic), quotient) in cyclic.iter().zip(&negacyclic).zip(&quotients) {
        assert_eq!(*cyclic, *negacyclic + *quotient + *quotient);
    }
    assert_eq!(cyclic.len(), ROWS);
}

#[test]
fn cyclic_device_helpers_decline_to_cpu() {
    let (page, both) = slots();
    let schoolbook = SchoolbookDevice {
        params: page.q32_base().unwrap().params(),
    };
    let geometry = two_slice_geometry();
    let t_hat = digits(geometry.logical_input_width(), 5);
    let digits = digits(WIDTH, 4);
    let z = digits
        .iter()
        .map(|digits| digits.map(i32::from))
        .collect::<Vec<_>>();
    // A declining device, and transforms the device cannot map in place.
    for (device, slot) in [
        (&DecliningDevice as &dyn CyclicQuotientDevice, &page),
        (&schoolbook as &dyn CyclicQuotientDevice, &both),
    ] {
        assert!(single_i8_cyclic_rows_device::<F, D>(
            device, slot, ROWS, WIDTH, &digits, LOG_BASIS
        )
        .is_none());
        assert!(centered_i32_cyclic_rows_device::<F, D>(device, slot, ROWS, &z, 4).is_none());
        assert!(multi_slice_i8_cyclic_rows_device::<F, D>(
            device, slot, &t_hat, &geometry, ROWS, LOG_BASIS
        )
        .is_none());
    }
}
