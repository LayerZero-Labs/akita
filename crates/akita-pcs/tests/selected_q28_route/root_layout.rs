//! Fixed-layout arithmetic checks; no smaller security profile or proof provider.
use akita_params::layout::selected_response::*;
use akita_types::binary_source::SelectedRootLayout;
use jolt_field::{Prime128Offset275 as P, Ring};

#[test]
fn selected_root_reuses_exact_frozen_addresses_and_typed_piece_layout() {
    let layout = SelectedRootLayout::new(super::carrier::material()).unwrap();
    let map = layout.repacking();
    assert_eq!(map.domain_len(), 1 << 25);
    assert_eq!(map.destination_ring_dimension(), 256);
    let mut end = 0;
    for (segment, cells) in ROOT_SEGMENT_CELLS.into_iter().enumerate() {
        let range = map.segment_range(segment).unwrap();
        assert_eq!(range.start, end);
        assert_eq!(range.len(), cells);
        end = range.end;
    }
    assert_eq!(end, 32_575_232);
    let typed = layout.typed_prefix().unwrap();
    assert_eq!(typed.natural_len, 37_291_008);
    assert_eq!(typed.domain_len, 1 << 26);
    let mut natural = Vec::new();
    for shape in map.segments() {
        natural.push(vec![
            0i8;
            shape.elements
                * shape.digits
                * shape.geometry.polynomial_modulus_dimension()
        ]);
    }
    for (segment, values) in natural.iter_mut().enumerate() {
        values[0] = if segment == 0 { -8 } else { -4 };
        *values.last_mut().unwrap() = if segment == 0 { 7 } else { 3 };
    }
    let refs = std::array::from_fn(|i| natural[i].as_slice());
    let table = layout.repack(refs).unwrap();
    assert_eq!(table.iter().filter(|&&x| x != 0).count(), 10);
    for (segment, shape) in map.segments().iter().enumerate() {
        let degree = shape.geometry.polynomial_modulus_dimension();
        assert_eq!(
            table[map.coefficient_address(segment, 0, 0, 0).unwrap()],
            if segment == 0 { -8 } else { -4 }
        );
        assert_eq!(
            table[map
                .coefficient_address(segment, shape.elements - 1, shape.digits - 1, degree - 1)
                .unwrap()],
            if segment == 0 { 7 } else { 3 }
        );
    }
    for (segment, bad) in [(0, -9), (0, 8), (1, -5), (1, 4), (2, 4), (3, -5), (4, 4)] {
        let saved = natural[segment][0];
        natural[segment][0] = bad;
        assert!(layout
            .repack(std::array::from_fn(|i| natural[i].as_slice()))
            .is_err());
        natural[segment][0] = saved;
    }
}

#[test]
fn response_radix16_boundary_digits_and_existing_a_product_use_same_radix() {
    let layout = SelectedRootLayout::new(super::carrier::material()).unwrap();
    let mut response = vec![[0i128; 648]; 4096];
    let cases = [-34_952, -23_552, -9, -8, -1, 0, 7, 8, 23_552, 30_583];
    response[0][..cases.len()].copy_from_slice(&cases);
    let digits = SelectedRootLayout::response_digits(&response).unwrap();
    for (coefficient, &expected) in cases.iter().enumerate() {
        let got = (0..4)
            .map(|d| i128::from(digits[d * 648 + coefficient]) * 16i128.pow(d as u32))
            .sum::<i128>();
        assert_eq!(got, expected);
    }
    assert!((0..4).all(|d| digits[d * 648] == -8));
    assert!((0..4).all(|d| digits[d * 648 + cases.len() - 1] == 7));
    for bad in [-34_953, 30_584] {
        response[0][0] = bad;
        assert!(SelectedRootLayout::response_digits(&response).is_err());
    }
    assert!(SelectedRootLayout::response_digits(&response[..4095]).is_err());
    let mut rho = vec![[P::from_u64(0); 648]; 6];
    rho[0][0] = P::from_u64(1);
    let mut point = [P::from_u64(0); 25];
    let prefix_point = [P::from_u64(0); 26];
    for (a, b, power) in [(0, 0, 1), (1, 0, 16), (0, 1, 256), (1, 1, 4096)] {
        point[10] = P::from_u64(a);
        point[11] = P::from_u64(b);
        let product = layout.a_product(&rho, &point).unwrap();
        assert_eq!(product.evaluate(&prefix_point).unwrap(), P::from_u64(power));
    }
}

#[test]
fn separate_typed_source_domain_never_extends_the_admitted_key() {
    let layout = SelectedRootLayout::new(super::carrier::material()).unwrap();
    let mut source = vec![P::from_u64(0); TYPED_PREFIX_DOMAIN_CELLS];
    layout.validate_setup_source_padding(&source).unwrap();
    const { assert!(TYPED_PREFIX_NATURAL_CELLS < 40_370_176 && 40_370_176 < TYPED_PREFIX_DOMAIN_CELLS) };
    for offset in [
        TYPED_PREFIX_NATURAL_CELLS,
        40_370_175,
        40_370_176,
        TYPED_PREFIX_DOMAIN_CELLS - 1,
    ] {
        source[offset] = P::from_u64(1);
        assert!(layout.validate_setup_source_padding(&source).is_err());
        source[offset] = P::from_u64(0);
    }
    assert!(layout
        .validate_setup_source_padding(&source[..TYPED_PREFIX_DOMAIN_CELLS - 1])
        .is_err());
}
#[test]
fn selected_projection_codec_uses_full_fourteen_byte_signed_bound() {
    use akita_types::binary_source::{
        decode_selected_projection as decode, encode_selected_projection as encode,
        BinaryProjectionRows,
    };
    let q = 268_433_353i128;
    let bound = akita_params::layout::selected_response::ROOT_PROJECTION_BOUND as i128;
    let last = bound / q * q;
    for value in [0, q, -q, last, -last] {
        let bytes = encode(value).unwrap();
        assert_eq!(decode(&bytes).unwrap(), value);
        let mut reference = value.unsigned_abs().to_le_bytes()[..14].to_vec();
        if value < 0 {
            reference[13] |= 0x80;
        }
        assert_eq!(bytes.as_slice(), reference);
        assert!(decode(&bytes[..13]).is_err());
        let mut extra = bytes.to_vec();
        extra.push(0);
        assert!(decode(&extra).is_err());
    }
    for value in [1, -1, last + q, -last - q, i128::MIN, i128::MAX] {
        assert!(encode(value).is_err());
    }
    let mut negative_zero = [0; 14];
    negative_zero[13] = 0x80;
    assert!(decode(&negative_zero).is_err());
    let mut beyond = [0xff; 14];
    beyond[13] = 0x7f;
    assert!(decode(&beyond).is_err());
    let mut pool = vec![0; 7 * 6 * 648];
    pool[0] = 268_433_352;
    assert!(BinaryProjectionRows::selected_q28(&pool).is_ok());
    pool[0] += 1;
    assert!(BinaryProjectionRows::selected_q28(&pool).is_err());
    assert!(BinaryProjectionRows::selected_q28(&pool[..pool.len() - 1]).is_err());
    pool.push(0);
    assert!(BinaryProjectionRows::selected_q28(&pool).is_err());
}
