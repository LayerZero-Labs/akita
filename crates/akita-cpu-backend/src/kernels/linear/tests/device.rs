use super::*;
use crate::kernels::linear::{
    mat_vec_mul_ntt_blocks_i8, mat_vec_mul_packed_digits_shared, DigitMatVecDevice,
    DigitMatVecFieldMatrix, I8CommitPolicy, PackedDigitsMatVec, PackedZeroCopyInput,
};
use crate::sources::block_digits::{DigitShape, PackedDigits};
use crate::sources::packed_digits::PackedSignedDigits;
use akita_error::AkitaError;
use jolt_field::Prime128Offset6A23801F;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    Compute,
    Decline,
    Fail,
}

/// Schoolbook residues of the matrix prefix times digit columns.
#[derive(Debug)]
struct SchoolbookDevice {
    ring_d: usize,
    primes: Vec<u32>,
    /// Matrix coefficient residues, `(element * primes + prime) * ring_d + i`.
    residues: Vec<u32>,
    mode: Mode,
    page_aligned_calls: AtomicUsize,
    copied_calls: AtomicUsize,
}

impl SchoolbookDevice {
    fn new(matrix: DigitMatVecFieldMatrix<'_>, mode: Mode) -> Self {
        let modulus = (-Prime128Offset6A23801F::one())
            .to_u128_checked()
            .expect("fp128 fits u128")
            + 1;
        let mut residues = Vec::with_capacity(matrix.coeffs.len() * matrix.primes.len());
        for ring in matrix.coeffs.chunks_exact(matrix.ring_d) {
            for &prime in matrix.primes {
                residues.extend(ring.iter().map(|coefficient| {
                    let canonical = coefficient.to_u128_checked().expect("fp128 fits u128");
                    let centered = if canonical > modulus / 2 {
                        -((modulus - canonical) as i128)
                    } else {
                        canonical as i128
                    };
                    centered.rem_euclid(i128::from(prime)) as u32
                }));
            }
        }
        Self {
            ring_d: matrix.ring_d,
            primes: matrix.primes.to_vec(),
            residues,
            mode,
            page_aligned_calls: AtomicUsize::new(0),
            copied_calls: AtomicUsize::new(0),
        }
    }

    fn run(
        &self,
        num_rows: usize,
        num_cols: usize,
        tasks: &[Range<usize>],
        digits: impl Fn(usize, usize) -> i8,
    ) -> Result<Vec<u32>, AkitaError> {
        if self.mode == Mode::Fail {
            return Err(AkitaError::Internal("injected device failure".into()));
        }
        let (d, k) = (self.ring_d, self.primes.len());
        let mut out = Vec::with_capacity(tasks.len() * num_rows * k * d);
        for (task_index, task) in tasks.iter().enumerate() {
            for row in 0..num_rows {
                for (prime_index, &prime) in self.primes.iter().enumerate() {
                    let mut product = vec![0i128; d];
                    for (offset, column) in task.clone().enumerate() {
                        let element = row * num_cols + column;
                        let entry = &self.residues[(element * k + prime_index) * d..][..d];
                        let column_digits = (0..d)
                            .map(|j| digits(task_index, offset * d + j))
                            .collect::<Vec<_>>();
                        for (i, &a) in entry.iter().enumerate() {
                            for (j, &digit) in column_digits.iter().enumerate() {
                                let term = i128::from(a) * i128::from(digit);
                                if i + j < d {
                                    product[i + j] += term;
                                } else {
                                    product[i + j - d] -= term;
                                }
                            }
                        }
                    }
                    out.extend(
                        product
                            .iter()
                            .map(|value| value.rem_euclid(i128::from(prime)) as u32),
                    );
                }
            }
        }
        Ok(out)
    }
}

fn packed_digit(storage: &[u8], index: usize, bit_width: u8) -> i8 {
    let bits = usize::from(bit_width);
    let bit = index * bits;
    let byte = |offset: usize| u16::from(storage.get(bit / 8 + offset).copied().unwrap_or(0));
    let field = ((byte(0) | (byte(1) << 8)) >> (bit % 8)) as u8;
    ((field << (8 - bits)) as i8) >> (8 - bits)
}

impl DigitMatVecDevice for SchoolbookDevice {
    fn mat_vec(
        &self,
        num_rows: usize,
        num_cols: usize,
        tasks: &[Range<usize>],
        fill: &mut dyn FnMut(&mut [i8]),
    ) -> Result<Vec<u32>, AkitaError> {
        let task_len = |task: &Range<usize>| task.len() * self.ring_d;
        // Stale digits a reused device buffer could hold.
        let mut digits = vec![0x5a_i8; tasks.iter().map(task_len).sum()];
        fill(&mut digits);
        let starts = tasks
            .iter()
            .scan(0, |start, task| {
                let first = *start;
                *start += task_len(task);
                Some(first)
            })
            .collect::<Vec<_>>();
        self.run(num_rows, num_cols, tasks, |task, index| {
            digits[starts[task] + index]
        })
    }

    fn mat_vec_packed_zero_copy(
        &self,
        input: &PackedZeroCopyInput<'_>,
    ) -> Option<Result<Vec<u32>, AkitaError>> {
        if self.mode == Mode::Decline {
            return None;
        }
        match input.page_aligned {
            Some(page) => {
                assert_eq!(page.as_slice().as_ptr(), input.storage.as_ptr());
                self.page_aligned_calls.fetch_add(1, Ordering::Relaxed);
            }
            None => {
                self.copied_calls.fetch_add(1, Ordering::Relaxed);
            }
        }
        let columns = input
            .tasks
            .iter()
            .map(|(columns, _)| columns.clone())
            .collect::<Vec<_>>();
        Some(
            self.run(input.num_rows, input.num_cols, &columns, |task, index| {
                packed_digit(input.storage, input.tasks[task].1 + index, input.bit_width)
            }),
        )
    }
}

pub(crate) fn mock_schoolbook_field_device_factory(
    matrix: DigitMatVecFieldMatrix<'_>,
) -> Option<Arc<dyn DigitMatVecDevice>> {
    Some(Arc::new(SchoolbookDevice::new(matrix, Mode::Compute)))
}

pub(crate) fn mock_failing_field_device_factory(
    matrix: DigitMatVecFieldMatrix<'_>,
) -> Option<Arc<dyn DigitMatVecDevice>> {
    Some(Arc::new(SchoolbookDevice::new(matrix, Mode::Fail)))
}

#[test]
fn packed_digit_mat_vec_device_matches_cpu_and_falls_back() {
    type F = Prime128Offset6A23801F;
    const D: usize = 64;
    let (num_rows, num_cols) = (2, 6);
    let shape = DigitShape {
        num_digits: 1,
        log_basis: 3,
    };
    let flat_rows = (0..num_rows * num_cols)
        .map(|element| {
            CyclotomicRing::<F, D>::from_coefficients(std::array::from_fn(|i| {
                let small = F::from_u64((element * 131 + i * 17 + 1) as u64);
                if (element + i) % 2 == 0 {
                    -small * small * small
                } else {
                    small * small * small * small
                }
            }))
        })
        .collect::<Vec<_>>();
    let flat = FlatMatrix::from_ring_slice(&flat_rows);
    let slot = prepare_both_transforms(flat.ring_view::<D>(num_rows, num_cols).unwrap()).unwrap();
    let ProtocolCrtNttParams::Q128(params) = select_crt_ntt_params::<F, D>().unwrap() else {
        panic!("fp128 selects the Q128 profile");
    };
    let primes = params.primes.map(|prime| prime.p as u32);
    let device = |mode| -> Arc<SchoolbookDevice> {
        Arc::new(SchoolbookDevice::new(
            DigitMatVecFieldMatrix {
                ring_d: D,
                primes: &primes,
                coeffs: flat.as_field_slice(),
            },
            mode,
        ))
    };

    // A stored partial last ring, then zero rings past the stored digits.
    let stored_rings = 4 * num_cols + 2;
    let padded_rings = stored_rings + num_cols + 3;
    let digits = (0..stored_rings * D - 5)
        .map(|index| ((index * 7 + index / D) % 8) as i8 - 4)
        .collect::<Vec<_>>();
    let packed = PackedSignedDigits::from_i8_digits_auto(digits);
    let page_aligned = packed.to_page_aligned();
    let blocks = (0..padded_rings.div_ceil(num_cols))
        .map(|block| block * num_cols..((block + 1) * num_cols).min(padded_rings))
        .collect::<Vec<_>>();
    fn padded(digits: &PackedSignedDigits, num_rings: usize) -> PackedDigits<'_> {
        PackedDigits {
            digits: digits.zero_padded(num_rings * D).unwrap(),
            num_rings,
        }
    }
    let run_device = |source: &PackedDigits<'_>, device: Arc<SchoolbookDevice>| {
        let req = PackedDigitsMatVec {
            num_rows,
            num_cols,
            source,
            blocks: &blocks,
            shape,
            min_columns: 2 * num_cols,
        };
        mat_vec_mul_packed_digits_shared::<F, D>(&slot, &req, || {
            Ok(Some(device as Arc<dyn DigitMatVecDevice>))
        })
        .unwrap()
    };
    let expected = mat_vec_mul_ntt_blocks_i8::<F, _, D>(
        &slot,
        num_rows,
        num_cols,
        &padded(&packed, padded_rings),
        &blocks,
        shape,
        true,
        I8CommitPolicy::Recursive { raw: false },
    )
    .unwrap();

    let computing = device(Mode::Compute);
    for digits in [&packed, &page_aligned] {
        assert_eq!(
            run_device(&padded(digits, padded_rings), computing.clone()),
            Some(expected.clone())
        );
    }
    assert_eq!(computing.copied_calls.load(Ordering::Relaxed), 1);
    assert_eq!(computing.page_aligned_calls.load(Ordering::Relaxed), 1);
    assert_eq!(
        run_device(&padded(&page_aligned, padded_rings), device(Mode::Decline)),
        None
    );
    assert_eq!(
        run_device(&padded(&page_aligned, padded_rings), device(Mode::Fail)),
        None
    );
}
