use super::*;
#[test]
fn q28_canonical_storage_rejects_aliases_and_old_width() {
    assert_eq!(core::mem::size_of::<Q28Coefficient>(), 4);
    for value in [-CENTERED_BOUND, -1, 0, 1, CENTERED_BOUND] {
        let coefficient = Q28Coefficient::from_centered(value).unwrap();
        assert_eq!(
            Q28Coefficient::from_bytes(coefficient.bytes())
                .unwrap()
                .centered(),
            value
        );
    }
    for value in [MODULUS, MODULUS + 1, u32::MAX] {
        assert!(Q28Coefficient::from_bytes(value.to_le_bytes()).is_err());
    }
    assert!(Q28Coefficient::from_centered(CENTERED_BOUND + 1).is_err());
    assert!(Q28Coefficient::from_centered(-CENTERED_BOUND - 1).is_err());
    assert!(Q28Polynomial::from_bytes(&vec![0; DEGREE * 3]).is_err());
    let mut output = [99u32; 2];
    let bytes = [0u32.to_le_bytes(), MODULUS.to_le_bytes()].concat();
    assert!(decode_residue_slice(&bytes, &mut output).is_err());
    assert_eq!(output, [99; 2]);
}
#[test]
fn q28_ntt_matches_integer_schoolbook_at_extrema_and_random_coefficients() {
    let domain = TrinomialLimbDomain::new(MODULUS).unwrap();
    let mut state = 0x123456789abcdefu64;
    for trial in 0..4 {
        let mut draw = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % u64::from(MODULUS)) as u32
        };
        let mut left = std::array::from_fn(|_| draw());
        let mut right = std::array::from_fn(|_| draw());
        if trial == 0 {
            left.fill(CENTERED_BOUND as u32);
            right.fill((MODULUS as i32 - CENTERED_BOUND) as u32);
        }
        let left = Q28Polynomial::from_residues(left).unwrap();
        let right = Q28Polynomial::from_residues(right).unwrap();
        assert_eq!(
            left.ntt_mul(&right, &domain).unwrap(),
            left.schoolbook_mul(&right).unwrap()
        );
    }
    let mut x = [0; DEGREE];
    x[647] = 1;
    let mut y = [0; DEGREE];
    y[1] = 1;
    let result = Q28Polynomial::from_residues(x)
        .unwrap()
        .ntt_mul(&Q28Polynomial::from_residues(y).unwrap(), &domain)
        .unwrap()
        .residues();
    let mut expected = [0; DEGREE];
    expected[0] = MODULUS - 1;
    expected[324] = 1;
    assert_eq!(result, expected);
}
#[test]
fn q28_frozen_root_has_exact_order_and_wrong_domains_fail() {
    fn pow(mut value: u64, mut exponent: u64) -> u64 {
        let mut out = 1;
        while exponent > 0 {
            if exponent & 1 != 0 {
                out = out * value % u64::from(MODULUS);
            }
            value = value * value % u64::from(MODULUS);
            exponent >>= 1;
        }
        out
    }
    assert_eq!(
        pow(5, u64::from(MODULUS - 1) / 1944),
        u64::from(PRIMITIVE_ROOT_1944)
    );
    assert_eq!(pow(u64::from(PRIMITIVE_ROOT_1944), 1944), 1);
    assert_ne!(pow(u64::from(PRIMITIVE_ROOT_1944), 972), 1);
    assert_ne!(pow(u64::from(PRIMITIVE_ROOT_1944), 648), 1);
    let zero = Q28Polynomial::from_residues([0; DEGREE]).unwrap();
    assert!(zero
        .ntt_mul(&zero, &TrinomialLimbDomain::new(14_253_409).unwrap())
        .is_err());
}
