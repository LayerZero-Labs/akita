use super::*;
use crate::binary_source::root_public::reference::residual_envelope;

const P: u128 = u128::MAX - 274;

#[test]
fn projection_bounds_match_independent_integer_arithmetic() {
    for (rows, columns) in [(1, 2), (4096, 256)] {
        let residual = residual_envelope(rows, columns);
        let projection = u128::from(BINARY_SOURCE_Q - 1) * (3 * 648) * residual;
        let bounds = BinaryResidualBounds::new(rows, columns, 3, 1, P).unwrap();
        assert_eq!(bounds.residual_bound(), residual);
        assert_eq!(bounds.projection_bound(), projection);
        assert_eq!(bounds.rank(), 3);
    }
}

#[test]
fn projection_admission_checks_strict_lift_encoding_and_overflow_bounds() {
    let threshold = 2 * u128::from(BINARY_SOURCE_Q - 1) * (3 * 648) * residual_envelope(1, 2);
    assert!(BinaryResidualBounds::new(1, 2, 3, 1, threshold).is_err());
    assert!(BinaryResidualBounds::new(1, 2, 3, 1, threshold + 1).is_ok());
    assert!(BinaryResidualBounds::new(1_000_000_000_000, 2, 3, 1, P).is_err());
    for (rows, columns, rank) in [
        (0, 1, 1),
        (1, 0, 1),
        (1, 1, 0),
        (usize::MAX, 1, 1),
        (1, usize::MAX, 1),
        (1, 1, usize::MAX),
    ] {
        assert!(BinaryResidualBounds::new(rows, columns, rank, 1, P).is_err());
    }
}

#[test]
fn projection_encoding_rejects_noncanonical_bounds_and_lengths() {
    let bounds = BinaryResidualBounds::new(1, 2, 3, 1, P).unwrap();
    let q = i128::from(BINARY_SOURCE_Q);
    let max = (bounds.projection_bound() / q as u128) as i128 * q;
    for value in [0, q, -q, max, -max] {
        let bytes = encode_binary_projection(value, &bounds).unwrap();
        assert_eq!(decode_binary_projection(&bytes, &bounds).unwrap(), value);
        assert!(decode_binary_projection(&bytes[..11], &bounds).is_err());
        let mut extra = bytes.to_vec();
        extra.push(0);
        assert!(decode_binary_projection(&extra, &bounds).is_err());
    }
    assert!(encode_binary_projection(max + q, &bounds).is_err());
    let outside = (max + q).to_le_bytes();
    assert!(decode_binary_projection(&outside[..12], &bounds).is_err());
    assert!(encode_binary_projection(i128::MIN, &bounds).is_err());
    let mut nonmultiple = encode_binary_projection(q, &bounds).unwrap();
    nonmultiple[0] += 1;
    assert!(decode_binary_projection(&nonmultiple, &bounds).is_err());
    let mut negative_zero = [0; 12];
    negative_zero[11] = 0x80;
    assert!(decode_binary_projection(&negative_zero, &bounds).is_err());
    // A bounded sign flip and addition of q are valid integer messages; the
    // authenticated Stage-2 equation must reject those changes in a proof.
    assert!(
        decode_binary_projection(&encode_binary_projection(-q, &bounds).unwrap(), &bounds).is_ok()
    );
    assert!(
        decode_binary_projection(&encode_binary_projection(2 * q, &bounds).unwrap(), &bounds)
            .is_ok()
    );
}

#[test]
fn projection_twelve_bytes_cover_every_current_carry_admitted_geometry() {
    // m = 65536 ring rows at C = 256 (2^26 carriers) is the widest geometry
    // whose parity carry fits ten digits.
    let max = BinaryResidualBounds::new(65536, 256, 3, 1, P).unwrap();
    let residual = residual_envelope(65536, 256);
    let projection = u128::from(BINARY_SOURCE_Q - 1) * (3 * 648) * residual;
    assert_eq!(max.residual_bound(), residual);
    assert_eq!(max.projection_bound(), projection);
    assert!(2 * max.projection_bound() < P);
    assert!(max.projection_bound() < 1u128 << 95);
    for row_log in 0..=16 {
        for column_log in 0..=8 {
            let (rows, columns) = (1 << row_log, 1 << column_log);
            crate::binary_source::BinaryEvaluationBounds::new(4 * rows, columns, P).unwrap();
            let bounds = BinaryResidualBounds::new(rows, columns, 3, 1, P).unwrap();
            assert!(bounds.projection_bound() <= max.projection_bound());
        }
    }
    // Seven value-carry digits admit C up to 2048; the column term of the
    // residual is negligible, so the twelve-byte encoding still holds there.
    let widest = BinaryResidualBounds::new(65536, 2048, 3, 1, P).unwrap();
    assert!(2 * widest.projection_bound() < P);
    assert!(widest.projection_bound() < 1u128 << 95);
    for row_log in 0..=16 {
        for column_log in 9..=11 {
            let (rows, columns) = (1 << row_log, 1 << column_log);
            crate::binary_source::BinaryEvaluationBounds::new(4 * rows, columns, P).unwrap();
            let bounds = BinaryResidualBounds::new(rows, columns, 3, 1, P).unwrap();
            assert!(bounds.projection_bound() <= widest.projection_bound());
        }
    }
    // The next powers of two exceed the ten-digit parity reach (a column of
    // more than one A block, which takes eleven digits as a block row) or the
    // seven-digit value reach (rejected).
    let deeper = crate::binary_source::BinaryEvaluationBounds::new(4 * 131072, 1, P).unwrap();
    assert_eq!(deeper.parity_carry_digits, 11);
    assert!(crate::binary_source::BinaryEvaluationBounds::new(4, 4096, P).is_err());
}

#[test]
fn projection_polynomial_count_admission_starts_rejecting_at_upper_envelope() {
    let per_owner = u128::from(BINARY_SOURCE_Q - 1) * (3 * 648) * residual_envelope(8192, 256);
    // Both admission inequalities are strict; determine the last owner count
    // arithmetically, without searching through the constructor's answers.
    let admitted = (((P - 1) / 2).min((1u128 << 95) - 1) / per_owner) as usize;
    let bounds = BinaryResidualBounds::new(8192, 256, 3, admitted, P).unwrap();
    assert_eq!(bounds.polynomials(), admitted);
    assert_eq!(bounds.residual_rows(), 3 * admitted);
    assert_eq!(bounds.projection_bound(), per_owner * admitted as u128);
    assert!(BinaryResidualBounds::new(8192, 256, 3, admitted + 1, P).is_err());
    assert!(BinaryResidualBounds::new(8192, 256, 3, 0, P).is_err());
    assert!(BinaryResidualBounds::new(8192, 256, 3, usize::MAX, P).is_err());
}

#[test]
fn projection_envelope_limits_the_polynomials_of_the_wide_rows() {
    // U_J = (q-1) * 1944 * polynomials * L_R must stay below 2^95 (twelve-byte
    // messages) and P / 2: C = 1024 at m = 16384, 32768, 65536 (2^26, 2^27,
    // 2^28 carriers) admits 5, 2 and 1 binary polynomials. The root plan
    // builds these bounds (`BinaryResidualBounds::for_profile`) and rejects
    // more polynomials when it is compiled.
    for (rows, admitted) in [(16_384, 5), (32_768, 2), (65_536, 1)] {
        let per_owner = u128::from(BINARY_SOURCE_Q - 1) * (3 * 648) * residual_envelope(rows, 1024);
        let limit = ((P - 1) / 2).min((1u128 << 95) - 1) / per_owner;
        assert_eq!(limit, admitted as u128, "m = {rows}");
        let bounds = BinaryResidualBounds::for_profile(
            rows,
            1024,
            3,
            admitted,
            BinaryFieldProfile::P128,
            binary_projection_max_bytes(rows),
        )
        .unwrap();
        assert_eq!(bounds.projection_bound(), per_owner * admitted as u128);
        assert!(bounds.projection_bound() < 1u128 << 95);
        assert!(BinaryResidualBounds::for_profile(
            rows,
            1024,
            3,
            admitted + 1,
            BinaryFieldProfile::P128,
            binary_projection_max_bytes(rows),
        )
        .is_err());
    }
    // (m, C, polynomials) = (65536, 1024, 2): U_J / 2^95 = 1.49.
    assert!(BinaryResidualBounds::new(65_536, 1024, 3, 2, P).is_err());
}

/// Thirteen-byte messages exist only for block rows: the residual rows of
/// `G = 2..16` A blocks of 65536 rows at C = 1024 (one polynomial, `2^29..2^32`
/// carriers) need 96..99 bits. Columns of at most one A block keep the
/// twelve-byte envelope, and nothing wider than thirteen bytes is admitted.
#[test]
fn thirteen_byte_projections_are_admitted_only_for_block_rows() {
    assert_eq!(binary_projection_max_bytes(1), 12);
    assert_eq!(binary_projection_max_bytes(65_536), 12);
    assert_eq!(binary_projection_max_bytes(131_072), 13);
    assert_eq!(binary_projection_max_bytes(1 << 20), 13);
    let single = BinaryResidualBounds::new(65536, 1024, 3, 1, P).unwrap();
    assert!(single.projection_bound() < 1u128 << 95);
    assert_eq!(single.projection_bytes(), 12);
    for (blocks, bits) in [(2, 96), (4, 97), (8, 98), (16, 99)] {
        // The twelve-byte envelope rejects them.
        assert!(BinaryResidualBounds::new(65536, 1024, 3, blocks, P).is_err());
        let bounds = BinaryResidualBounds::with_max_projection_bytes(
            65536,
            1024,
            3,
            blocks,
            P,
            binary_projection_max_bytes(65_536 * blocks),
        )
        .unwrap();
        assert_eq!(128 - bounds.projection_bound().leading_zeros(), bits);
        assert_eq!(bounds.projection_bytes(), 13);
        let q = i128::from(BINARY_SOURCE_Q);
        let max = (bounds.projection_bound() / q as u128) as i128 * q;
        for value in [0, q, -q, max, -max] {
            let bytes = encode_binary_projection(value, &bounds).unwrap();
            assert_eq!(bytes.len(), 13);
            assert_eq!(decode_binary_projection(&bytes, &bounds).unwrap(), value);
            assert!(decode_binary_projection(&bytes[..12], &bounds).is_err());
            let mut longer = bytes.clone();
            longer.push(0);
            assert!(decode_binary_projection(&longer, &bounds).is_err());
        }
        assert!(encode_binary_projection(max + q, &bounds).is_err());
        // Negative zero is not canonical.
        let mut negative_zero = vec![0u8; 13];
        negative_zero[12] = 0x80;
        assert!(decode_binary_projection(&negative_zero, &bounds).is_err());
    }
    // U_J >= 2^103 is rejected even where 2 U_J < P holds; widths other than
    // twelve or thirteen bytes are not admitted.
    let per_owner = u128::from(BINARY_SOURCE_Q - 1) * (3 * 648) * residual_envelope(65_536, 1024);
    let thirteen = (((1u128 << 103) - 1) / per_owner) as usize;
    assert!(
        BinaryResidualBounds::with_max_projection_bytes(65_536, 1024, 3, thirteen, P, 13).is_ok()
    );
    assert!(2 * per_owner * (thirteen as u128 + 1) < P);
    assert!(
        BinaryResidualBounds::with_max_projection_bytes(65_536, 1024, 3, thirteen + 1, P, 13)
            .is_err()
    );
    for width in [0, 11, 14, 16] {
        assert!(BinaryResidualBounds::with_max_projection_bytes(1, 2, 3, 1, P, width).is_err());
    }
}
