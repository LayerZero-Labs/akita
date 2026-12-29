//! Private inner rows use fixed-size scratch. No resize can release a previous
//! batch, and a decoder that unwinds leaves its destination under a guard.

use super::*;
use crate::kernels::linear::decompose_commit_block_rows_into;
use zeroize::{DefaultIsZeroes, Zeroize};

#[cfg(test)]
thread_local! {
    static WIPED_SCRATCH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn wipe<T: DefaultIsZeroes + PartialEq>(values: &mut [T]) {
    #[cfg(test)]
    let populated = values.iter().any(|&v| v != T::default());
    values.zeroize();
    #[cfg(test)]
    if populated {
        assert!(values.iter().all(|&v| v == T::default()));
        WIPED_SCRATCH.with(|count| count.set(count.get() + 1));
    }
}

fn digit_scratch<T: DefaultIsZeroes + PartialEq, const D: usize>(
    shape: DigitShape,
    max_rings: usize,
) -> OpeningData<Vec<[T; D]>> {
    OpeningData::new(
        vec![[T::default(); D]; shape.num_digits * max_rings],
        true,
        |digits| wipe(digits.as_flattened_mut()),
    )
}

pub(super) enum PrivateRows<'a, F: Field + CanonicalEncoding, const D: usize> {
    Dense(&'a [CyclotomicRing<F, D>], BalancedDecomposePow2Params<F>),
    Signed(
        SignedBlocks<'a>,
        AcceptedReach,
        BalancedDecomposePow2Params<F>,
    ),
}

/// Decode only the live prefix. The accepted interval can wrap the signed
/// carrier, so check the centered representative of each value.
fn signed_rows<const D: usize>(
    blocks: SignedBlocks<'_>,
    accepted: AcceptedReach,
    rings: Range<usize>,
    mut emit: impl FnMut(usize, &[i32; D]),
) -> Result<(), AkitaError> {
    let mut raw = OpeningData::new([0i32; D], true, |raw| wipe(raw));
    for (index, ring) in rings.enumerate() {
        let start = ring * D;
        let live = blocks.len().saturating_sub(start).min(D);
        raw[live..].fill(0);
        if live != 0 {
            let range = start..start + live;
            let dst = &mut raw[..live];
            match blocks.values {
                SignedValues::I8(values) => dst
                    .iter_mut()
                    .zip(&values[range])
                    .for_each(|(d, &v)| *d = v.into()),
                SignedValues::I16(values) => dst
                    .iter_mut()
                    .zip(&values[range])
                    .for_each(|(d, &v)| *d = v.into()),
                SignedValues::I32(values) => dst.copy_from_slice(&values[range]),
                SignedValues::DecodedI8(decoder) => {
                    let mut decoded = OpeningData::new([0i8; D], true, |decoded| wipe(decoded));
                    decoder.decode_i8(start, &mut decoded[..live]);
                    for (d, &v) in dst.iter_mut().zip(decoded.iter()) {
                        *d = v.into();
                    }
                }
            }
            for &value in dst.iter() {
                let (negative, positive) = accepted.centered(value.into());
                if accepted.negative_abs.is_some_and(|bound| negative > bound)
                    || accepted.positive.is_some_and(|bound| positive > bound)
                {
                    return Err(AkitaError::InvalidInput(
                        "committed source exceeds the scheduled coefficient bound".into(),
                    ));
                }
            }
        }
        emit(index, &raw);
    }
    Ok(())
}

impl<F: Field + CanonicalEncoding, const D: usize> I8Rows<D> for PrivateRows<'_, F, D> {
    type I8Scratch = OpeningData<Vec<[i8; D]>>;

    fn i8_scratch(&self, shape: DigitShape, max_rings: usize) -> Self::I8Scratch {
        digit_scratch(shape, max_rings)
    }

    fn digit_abs_bound(&self, shape: DigitShape) -> u64 {
        1 << (shape.log_basis - 1)
    }

    fn i8_rows<'a>(
        &'a self,
        _block_index: usize,
        block_start: usize,
        rings: Range<usize>,
        shape: DigitShape,
        scratch: &'a mut Self::I8Scratch,
    ) -> Result<&'a [[i8; D]], AkitaError> {
        let rings = block_start + rings.start..block_start + rings.end;
        let out = &mut scratch[..rings.len() * shape.num_digits];
        match self {
            Self::Dense(coeffs, params) if !rings.is_empty() => {
                decompose_commit_block_rows_into(&coeffs[rings], out, params, true)
            }
            Self::Dense(..) => {}
            Self::Signed(blocks, accepted, params) => {
                signed_rows::<D>(*blocks, *accepted, rings, |index, raw| {
                    let start = index * shape.num_digits;
                    params.decompose_small_signed_into(
                        raw,
                        &mut out[start..start + shape.num_digits],
                    );
                })?;
            }
        }
        Ok(out)
    }
}

impl<F: Field + CanonicalEncoding, const D: usize> I16Rows<D> for PrivateRows<'_, F, D> {
    type I16Scratch = OpeningData<Vec<[i16; D]>>;

    fn i16_scratch(&self, shape: DigitShape, max_rings: usize) -> Self::I16Scratch {
        digit_scratch(shape, max_rings)
    }

    fn i16_rows<'a>(
        &'a self,
        rings: Range<usize>,
        shape: DigitShape,
        scratch: &'a mut Self::I16Scratch,
    ) -> Result<&'a [[i16; D]], AkitaError> {
        let (out, tail) = scratch.split_at_mut(rings.len() * shape.num_digits);
        tail.fill([0; D]);
        match self {
            Self::Dense(coeffs, params) => {
                for (ring, planes) in coeffs[rings].iter().zip(out.chunks_mut(shape.num_digits)) {
                    ring.balanced_decompose_pow2_i16_secret_into(planes, params);
                }
            }
            Self::Signed(blocks, accepted, params) => {
                signed_rows::<D>(*blocks, *accepted, rings, |index, raw| {
                    let start = index * shape.num_digits;
                    params.decompose_small_signed_into(
                        raw,
                        &mut out[start..start + shape.num_digits],
                    );
                })?;
            }
        }
        Ok(scratch)
    }
}

/// One signed radix-256 plane of secret digits wider than i8, as i8 rows for
/// the constant-time kernel. Plane `p` holds `d_p` in `d = Σ_p 256^p · d_p`.
pub(super) struct I8Plane<'s, S> {
    pub(super) source: &'s S,
    /// Shape of the wide digits.
    pub(super) shape: DigitShape,
    pub(super) plane: u32,
}

impl<S: I16Rows<D>, const D: usize> I8Rows<D> for I8Plane<'_, S> {
    type I8Scratch = (S::I16Scratch, OpeningData<Vec<[i8; D]>>);

    fn i8_scratch(&self, shape: DigitShape, max_rings: usize) -> Self::I8Scratch {
        (
            self.source.i16_scratch(self.shape, max_rings),
            digit_scratch(shape, max_rings),
        )
    }

    fn digit_abs_bound(&self, _shape: DigitShape) -> u64 {
        1 << 7
    }

    fn i8_rows<'a>(
        &'a self,
        _block_index: usize,
        block_start: usize,
        rings: Range<usize>,
        _shape: DigitShape,
        (wide, narrow): &'a mut Self::I8Scratch,
    ) -> Result<&'a [[i8; D]], AkitaError> {
        let len = rings.len() * self.shape.num_digits;
        let rings = block_start + rings.start..block_start + rings.end;
        let wide = &self.source.i16_rows(rings, self.shape, wide)?[..len];
        let narrow = &mut narrow[..len];
        for (narrow, wide) in narrow.iter_mut().zip(wide) {
            for (narrow, &wide) in narrow.iter_mut().zip(wide) {
                *narrow = radix_256_digit(wide, self.plane);
            }
        }
        Ok(narrow)
    }
}

/// Digit `plane` of the signed radix-256 expansion of `value`, with no
/// value-dependent branch.
fn radix_256_digit(value: i16, plane: u32) -> i8 {
    let mut rest = i32::from(value);
    for _ in 0..plane {
        rest = (rest - i32::from(rest as i8)) >> 8;
    }
    rest as i8
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commitment::SignedBlockDecoder;
    use jolt_field::{Prime128Offset275 as F, Ring};

    #[test]
    fn private_digit_scratch_wipes_both_widths_and_decoder_unwind() {
        const D: usize = 64;
        let rings = [CyclotomicRing::from_coefficients([F::from_u64(1); D])];
        WIPED_SCRATCH.set(0);
        for log_basis in [3, 9] {
            let shape = DigitShape {
                num_digits: 2,
                log_basis,
            };
            let source = PrivateRows::Dense(&rings, BalancedDecomposePow2Params::new(2, log_basis));
            if log_basis == 3 {
                let mut scratch = source.i8_scratch(shape, 1);
                source.i8_rows(0, 0, 0..1, shape, &mut scratch).unwrap();
            } else {
                let mut scratch = source.i16_scratch(shape, 1);
                source.i16_rows(0..1, shape, &mut scratch).unwrap();
            }
        }
        assert_eq!(WIPED_SCRATCH.get(), 2);

        struct Interrupted;
        impl SignedBlockDecoder for Interrupted {
            fn decode_i8(&self, _: usize, out: &mut [i8]) {
                out.fill(3);
                panic!("interrupt after writing the decoder destination");
            }
        }
        let bounds = AcceptedReach {
            modulus: akita_params::field_modulus::<F>().unwrap(),
            centering_threshold: akita_params::field_modulus::<F>().unwrap() / 2,
            negative_abs: None,
            positive: None,
        };
        struct Nonzero;
        impl SignedBlockDecoder for Nonzero {
            fn decode_i8(&self, _: usize, out: &mut [i8]) {
                out.fill(2);
            }
        }
        let blocks = SignedBlocks::decoded_i8(&Nonzero, D, 6).unwrap();
        let restricted = AcceptedReach {
            positive: Some(1),
            ..bounds
        };
        let error = signed_rows::<D>(blocks, restricted, 0..1, |_, _| unreachable!()).unwrap_err();
        assert!(matches!(error, AkitaError::InvalidInput(_)));
        // Both the decoder destination and the widened raw ring held values.
        assert_eq!(WIPED_SCRATCH.get(), 4);

        let result = std::panic::catch_unwind(|| {
            let blocks = SignedBlocks::decoded_i8(&Interrupted, D, 6).unwrap();
            signed_rows::<D>(blocks, bounds, 0..1, |_, _| {})
        });
        assert!(result.is_err());
        assert_eq!(WIPED_SCRATCH.get(), 5);
    }

    #[test]
    fn radix_256_planes_recompose_every_i16_digit() {
        for value in i16::MIN..=i16::MAX {
            let planes = (0..3).map(|plane| i32::from(radix_256_digit(value, plane)));
            let recomposed = planes.rev().fold(0, |acc, digit| acc * 256 + digit);
            assert_eq!(recomposed, i32::from(value));
            // Digits of 15 bits or fewer never carry into the third plane.
            if (-(1 << 14)..1 << 14).contains(&value) {
                assert_eq!(radix_256_digit(value, 2), 0);
            }
        }
    }
}
