use super::*;

#[test]
fn blinding_cols_match_the_headline_sizes() {
    // Pad commitment: rank 3 over R_256 plus the 64-coefficient row L.
    // Residual commitment: the same published image without row L.
    let pad = HiddenImage {
        rows: 3,
        ring_dim: 256,
        modulus: SisModulusProfileId::Q128Offset6A23801F,
        hidden: HiddenRows::StrideZero,
    };
    let residual = HiddenImage {
        hidden: HiddenRows::None,
        ..pad
    };
    let alphabet = DigitAlphabet { log_basis: 4 };
    assert_eq!(blinding_cols_for(pad, alphabet).unwrap(), 105);
    assert_eq!(blinding_cols_for(residual, alphabet).unwrap(), 97);
}

#[test]
fn pad_sizing_includes_the_stride_zero_image() {
    let pad = HiddenImage {
        rows: 8,
        ring_dim: 128,
        modulus: SisModulusProfileId::Q128Offset6A23801F,
        hidden: HiddenRows::StrideZero,
    };
    let alphabet = DigitAlphabet { log_basis: 4 };
    assert_eq!(blinding_cols_for(pad, alphabet).unwrap(), 273);
    assert_eq!(
        blinding_cols_for(HiddenImage { rows: 9, ..pad }, alphabet).unwrap(),
        305
    );
    assert_eq!(
        blinding_cols_for(
            HiddenImage {
                hidden: HiddenRows::None,
                ..pad
            },
            alphabet,
        )
        .unwrap(),
        257
    );
}

#[test]
fn headline_slice_needs_forty_five_columns() {
    let image = HiddenImage {
        rows: 1,
        ring_dim: 64,
        modulus: SisModulusProfileId::Q128Offset6A23801F,
        hidden: HiddenRows::None,
    };
    assert_eq!(
        blinding_cols_for(image, DigitAlphabet { log_basis: 3 }).unwrap(),
        45
    );
}

#[test]
fn sizing_is_minimal_for_every_profile_and_alphabet() {
    for (modulus, max_log_basis) in [
        (SisModulusProfileId::Q32Offset99, 8),
        (SisModulusProfileId::Q64Offset59, 8),
        (SisModulusProfileId::Q128Offset6A23801F, 6),
    ] {
        for (hidden, extra) in [(HiddenRows::None, 0), (HiddenRows::StrideZero, 64)] {
            for ring_dim in [64, 128, 256] {
                for rows in [0, 1, 3, 8] {
                    for log_basis in 1..=max_log_basis {
                        let columns = blinding_cols_for(
                            HiddenImage {
                                rows,
                                ring_dim,
                                modulus,
                                hidden,
                            },
                            DigitAlphabet { log_basis },
                        )
                        .unwrap();
                        // Compute the entropy inequality independently in u128.
                        let field_bits = u128::BITS - (modulus.modulus() - 1).leading_zeros();
                        let need = (rows * ring_dim + extra) as u128 * u128::from(field_bits)
                            + 2 * 128
                            + 8;
                        let per_column = ring_dim as u128 * u128::from(log_basis);
                        assert!(columns as u128 * per_column >= need);
                        assert!((columns - 1) as u128 * per_column < need);
                    }
                }
            }
        }
    }
}

#[test]
fn q128_short_difference_bound_includes_radix_64() {
    let image = HiddenImage {
        rows: 1,
        ring_dim: 64,
        modulus: SisModulusProfileId::Q128Offset6A23801F,
        hidden: HiddenRows::None,
    };
    for log_basis in [3, 4, 6] {
        assert!(blinding_cols_for(image, DigitAlphabet { log_basis }).is_ok());
    }
    for log_basis in [7, 8] {
        assert!(matches!(
            blinding_cols_for(image, DigitAlphabet { log_basis }),
            Err(AkitaError::InvalidSetup(message)) if message.contains("LS18 short-unit bound")
        ));
    }
    for ring_dim in [8, 48] {
        assert!(matches!(
            blinding_cols_for(HiddenImage { ring_dim, ..image }, DigitAlphabet { log_basis: 4 }),
            Err(AkitaError::InvalidSetup(message)) if message.contains("power-of-two ring dimension")
        ));
    }
}

#[test]
fn rejects_invalid_dimensions_alphabets_and_overflow() {
    let image = HiddenImage {
        rows: 1,
        ring_dim: 64,
        modulus: SisModulusProfileId::Q64Offset59,
        hidden: HiddenRows::None,
    };
    let alphabet = DigitAlphabet { log_basis: 4 };
    assert!(matches!(
        blinding_cols_for(
            HiddenImage {
                modulus: SisModulusProfileId::Q128Offset275,
                ..image
            },
            alphabet,
        ),
        Err(AkitaError::InvalidSetup(_))
    ));
    for log_basis in [0, 9, u32::MAX] {
        assert!(blinding_cols_for(image, DigitAlphabet { log_basis }).is_err());
    }
    assert!(blinding_cols_for(
        HiddenImage {
            ring_dim: 0,
            ..image
        },
        alphabet
    )
    .is_err());
    for invalid in [
        HiddenImage {
            rows: usize::MAX,
            ..image
        },
        // Overflow while adding the hidden output coefficients.
        HiddenImage {
            rows: usize::MAX / 64,
            hidden: HiddenRows::StrideZero,
            ..image
        },
        // Overflow while converting coefficients to bits.
        HiddenImage {
            rows: usize::MAX / 128 + 1,
            ring_dim: 2,
            ..image
        },
        // Overflow only when adding the security margin.
        HiddenImage {
            rows: usize::MAX / 128,
            ring_dim: 2,
            ..image
        },
        // Overflow in per-column entropy even though image rank is zero.
        HiddenImage {
            rows: 0,
            ring_dim: 1 << (usize::BITS - 1),
            ..image
        },
    ] {
        assert!(matches!(
            blinding_cols_for(invalid, alphabet),
            Err(AkitaError::InvalidSetup(message)) if message.contains("overflows usize")
        ));
    }
}

#[test]
fn stride_zero_requires_at_least_sixty_four_coefficients() {
    let alphabet = DigitAlphabet { log_basis: 4 };
    for modulus in [
        SisModulusProfileId::Q32Offset99,
        SisModulusProfileId::Q64Offset59,
        SisModulusProfileId::Q128Offset6A23801F,
    ] {
        // Covers the Q128 rows = 1, ring_dim = 16, log_basis = 4 boundary and ring_dim = 32.
        for ring_dim in [16, 32] {
            let image = HiddenImage {
                rows: 1,
                ring_dim,
                modulus,
                hidden: HiddenRows::StrideZero,
            };
            assert!(matches!(
                blinding_cols_for(image, alphabet),
                Err(AkitaError::InvalidSetup(message)) if message.contains("StrideZero")
            ));
            assert!(blinding_cols_for(
                HiddenImage {
                    hidden: HiddenRows::None,
                    ..image
                },
                alphabet,
            )
            .is_ok());
        }

        let boundary = HiddenImage {
            rows: 1,
            ring_dim: 64,
            modulus,
            hidden: HiddenRows::StrideZero,
        };
        assert!(blinding_cols_for(boundary, alphabet).is_ok());
    }

    assert_eq!(
        blinding_cols_for(
            HiddenImage {
                rows: 1,
                ring_dim: 64,
                modulus: SisModulusProfileId::Q128Offset6A23801F,
                hidden: HiddenRows::StrideZero,
            },
            alphabet,
        )
        .unwrap(),
        66
    );

    for modulus in [
        SisModulusProfileId::Q32Offset99,
        SisModulusProfileId::Q64Offset59,
    ] {
        for ring_dim in [2, 4, 8] {
            let image = HiddenImage {
                rows: 1,
                ring_dim,
                modulus,
                hidden: HiddenRows::StrideZero,
            };
            assert!(matches!(
                blinding_cols_for(image, alphabet),
                Err(AkitaError::InvalidSetup(message)) if message.contains("StrideZero")
            ));
        }
    }
}
