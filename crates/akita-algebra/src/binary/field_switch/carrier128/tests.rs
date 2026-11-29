use rand::{rngs::StdRng, Rng, SeedableRng};

use super::super::{batched_weights, partial_evaluations};
use super::*;
use crate::binary::PackedBinary162;

/// Whether this host runs the fused kernels: hosts without carryless
/// multiply use the portable products, except where the kernels are compiled
/// for features the host lacks (AArch64 PMULL; x86-64 PCLMUL, VBMI and GFNI).
fn kernels_run() -> bool {
    available()
        || !cfg!(any(
            all(target_arch = "aarch64", target_endian = "little"),
            target_arch = "x86_64"
        ))
}

fn random_h(rng: &mut StdRng) -> H {
    H::from_words([rng.gen(), rng.gen()])
}

fn random_f(rng: &mut StdRng) -> F {
    F::from_words([rng.gen(), rng.gen(), rng.gen::<u64>() & ((1 << 34) - 1)]).unwrap()
}

/// Dense, sparse (zero carriers and a zero tail) and constant sources.
fn sources(rng: &mut StdRng, len: usize) -> Vec<Vec<u128>> {
    let dense: Vec<u128> = (0..len).map(|_| rng.gen()).collect();
    let sparse: Vec<u128> = (0..len)
        .map(|j| {
            if j >= len - len / 4 || rng.gen_ratio(2, 3) {
                0
            } else {
                rng.gen::<u128>() & (u128::MAX >> 20)
            }
        })
        .collect();
    let constant = vec![0x1234_5678_9abc_def0_0fed_cba9_8765_4321u128; len];
    vec![dense, sparse, constant, vec![0; len]]
}

/// The reference prover's messages, bound tables and terminal value.
struct Reference {
    partials: Vec<u128>,
    messages: Vec<[F; 2]>,
    value: F,
}

fn reference(source: &[u128], point: &[H], batch: &[F], z: &[F]) -> Reference {
    let mut eq = Vec::new();
    let partials = partial_evaluations::<H>(source, point, &mut eq).unwrap();
    let mut a = PackedBinary162::new();
    a.refill_binary_words(source);
    let mut b = PackedBinary162::new();
    batched_weights::<H>(&eq, batch, &mut b).unwrap();
    let mut messages = Vec::new();
    for &r in z {
        let [c0, _, c2] = a.round_product(&b, F::ZERO).unwrap();
        messages.push([c0, c2]);
        a.fold_in_place(r);
        b.fold_in_place(r);
    }
    Reference {
        partials: partials.values().to_vec(),
        messages,
        value: a.get(0).unwrap(),
    }
}

fn fused(source: &[u128], point: &[H], batch: &[F], z: &[F]) -> Reference {
    let columns = CarrierColumns::new(source, point).unwrap();
    let mut messages = vec![columns.first_message(batch).unwrap()];
    let (mut a, mut b, message) = bind_first(source, point, batch, z[0]).unwrap();
    messages.push(message);
    let (mut spare_a, mut spare_b) = (Vec::new(), Vec::new());
    for &r in &z[1..] {
        if a.len() == 2 {
            let value = a[0] + r * (a[0] + a[1]);
            return Reference {
                partials: columns.partials().values().to_vec(),
                messages,
                value,
            };
        }
        messages.push(fold_round(&a, &b, r, &mut spare_a, &mut spare_b).unwrap());
        std::mem::swap(&mut a, &mut spare_a);
        std::mem::swap(&mut b, &mut spare_b);
    }
    unreachable!("the last round folds a length-two table")
}

#[test]
fn fused_kernels_match_the_reference_prover() {
    if !kernels_run() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x5eed_f1e1_d5e1_07c4u64);
    for vars in [2usize, 3, 4, 5, 8, 9, 10, 11, 12, 15] {
        let point: Vec<H> = (0..vars).map(|_| random_h(&mut rng)).collect();
        let batch: Vec<F> = (0..7).map(|_| random_f(&mut rng)).collect();
        let z: Vec<F> = (0..vars).map(|_| random_f(&mut rng)).collect();
        for source in sources(&mut rng, 1 << vars) {
            let expected = reference(&source, &point, &batch, &z);
            let actual = fused(&source, &point, &batch, &z);
            assert_eq!(actual.partials, expected.partials, "partials, vars {vars}");
            assert_eq!(actual.messages, expected.messages, "messages, vars {vars}");
            assert_eq!(actual.value, expected.value, "terminal, vars {vars}");
        }
    }
}

/// [`fused`] with the implicit weight table.
fn fused_implicit(source: &[u128], point: &[H], batch: &[F], z: &[F]) -> Reference {
    let columns = CarrierColumns::new(source, point).unwrap();
    let mut messages = vec![columns.first_message(batch).unwrap()];
    let (mut a, mut weights, message) = bind_first_implicit(source, point, batch, z[0]).unwrap();
    messages.push(message);
    let mut spare = Vec::new();
    for &r in &z[1..] {
        if a.len() == 2 {
            let value = a[0] + r * (a[0] + a[1]);
            return Reference {
                partials: columns.partials().values().to_vec(),
                messages,
                value,
            };
        }
        messages.push(fold_round_implicit(&a, &mut weights, r, &mut spare).unwrap());
        std::mem::swap(&mut a, &mut spare);
    }
    unreachable!("the last round folds a length-two table")
}

#[test]
fn implicit_weight_rounds_match_the_reference_prover() {
    if !kernels_run() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x1a71_c17e);
    for vars in [2usize, 3, 4, 5, 8, 9, 10, 11, 12, 15] {
        let point: Vec<H> = (0..vars).map(|_| random_h(&mut rng)).collect();
        let batch: Vec<F> = (0..7).map(|_| random_f(&mut rng)).collect();
        let z: Vec<F> = (0..vars).map(|_| random_f(&mut rng)).collect();
        for source in sources(&mut rng, 1 << vars) {
            let expected = reference(&source, &point, &batch, &z);
            let actual = fused_implicit(&source, &point, &batch, &z);
            assert_eq!(actual.partials, expected.partials, "partials, vars {vars}");
            assert_eq!(actual.messages, expected.messages, "messages, vars {vars}");
            assert_eq!(actual.value, expected.value, "terminal, vars {vars}");
        }
    }
}

#[test]
fn implicit_weight_kernel_order_binding_matches_logical_order() {
    if !kernels_run() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x1a71_c17f);
    for vars in [2usize, 3, 5, 9, 12] {
        let point: Vec<H> = (0..vars).map(|_| random_h(&mut rng)).collect();
        let batch: Vec<F> = (0..7).map(|_| random_f(&mut rng)).collect();
        let r = random_f(&mut rng);
        for column_bits in 1..=vars.min(9) {
            let columns = 1 << column_bits;
            for logical in sources(&mut rng, 1 << vars) {
                let kernel = to_kernel(&logical, columns);
                let (a, _, message) =
                    bind_first_kernel_implicit(&kernel, columns, &point, &batch, r).unwrap();
                let (expected_a, _, expected_message) =
                    bind_first(&logical, &point, &batch, r).unwrap();
                assert_eq!(a, expected_a, "vars {vars} columns {columns}");
                assert_eq!(message, expected_message, "vars {vars} columns {columns}");
            }
        }
    }
}

#[test]
fn implicit_weight_rounds_reject_bad_shapes() {
    let point = vec![H::ONE; 3];
    let batch = vec![F::ONE; 7];
    assert!(bind_first_implicit(&[0u128; 2], &point[..1], &batch, F::ONE).is_err());
    assert!(bind_first_implicit(&[0u128; 4], &point, &batch, F::ONE).is_err());
    assert!(bind_first_implicit(&[0u128; 8], &point, &batch[..6], F::ONE).is_err());
    if !kernels_run() {
        return;
    }
    let (a, mut weights, _) = bind_first_implicit(&[1u128; 8], &point, &batch, F::ONE).unwrap();
    let mut out = Vec::new();
    // Two coordinates remain: a length-two table cannot fold, and a table of
    // another length does not match the weights.
    assert!(fold_round_implicit(&a[..2], &mut weights, F::ONE, &mut out).is_err());
    assert!(fold_round_implicit(&[F::ONE; 8], &mut weights, F::ONE, &mut out).is_err());
    assert!(fold_round_implicit(&a, &mut weights, F::ONE, &mut out).is_ok());
}

#[test]
fn fused_kernels_reject_bad_shapes() {
    let point = vec![H::ONE; 3];
    assert!(CarrierColumns::new(&[0u128; 4], &point).is_err());
    assert!(CarrierColumns::new(&[], &[]).is_err());
    let batch = vec![F::ONE; 7];
    assert!(bind_first(&[0u128; 2], &point[..1], &batch, F::ONE).is_err());
    assert!(bind_first(&[0u128; 8], &point, &batch[..6], F::ONE).is_err());
    let (mut x, mut y) = (Vec::new(), Vec::new());
    assert!(fold_round(&[F::ONE; 2], &[F::ONE; 2], F::ONE, &mut x, &mut y).is_err());
    assert!(fold_round(&[F::ONE; 8], &[F::ONE; 4], F::ONE, &mut x, &mut y).is_err());
}

/// Kernel column `c` holds logical carriers `r * columns + c`.
fn to_kernel(logical: &[u128], columns: usize) -> Vec<u128> {
    let rows = logical.len() / columns;
    let mut kernel = vec![0u128; logical.len()];
    for (index, &value) in logical.iter().enumerate() {
        kernel[(index % columns) * rows + index / columns] = value;
    }
    kernel
}

#[test]
fn kernel_order_kernels_match_logical_order() {
    if !kernels_run() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x6b65_726e_656c);
    for vars in [2usize, 3, 5, 8, 9, 10, 12, 14] {
        let point: Vec<H> = (0..vars).map(|_| random_h(&mut rng)).collect();
        let batch: Vec<F> = (0..7).map(|_| random_f(&mut rng)).collect();
        let r = random_f(&mut rng);
        for column_bits in 1..=vars.min(9) {
            let columns = 1 << column_bits;
            for logical in sources(&mut rng, 1 << vars) {
                let kernel = to_kernel(&logical, columns);
                let expected = CarrierColumns::new(&logical, &point).unwrap();
                let actual = CarrierColumns::new_kernel(&kernel, columns, &point).unwrap();
                assert_eq!(
                    actual.partials(),
                    expected.partials(),
                    "vars {vars} columns {columns}"
                );
                assert_eq!(
                    actual.first_message(&batch).unwrap(),
                    expected.first_message(&batch).unwrap()
                );
                assert_eq!(
                    bind_first_kernel(&kernel, columns, &point, &batch, r).unwrap(),
                    bind_first(&logical, &point, &batch, r).unwrap(),
                    "vars {vars} columns {columns}"
                );
            }
        }
    }
}

#[test]
fn kernel_order_rejects_bad_column_counts() {
    let point = vec![H::ONE; 3];
    let batch = vec![F::ONE; 7];
    for columns in [0, 1, 3, 16] {
        assert!(CarrierColumns::new_kernel(&[0u128; 8], columns, &point).is_err());
        assert!(bind_first_kernel(&[0u128; 8], columns, &point, &batch, F::ONE).is_err());
    }
    assert!(CarrierColumns::new_kernel(&[0u128; 4], 2, &point).is_err());
}

/// The SIMD bit transpose against a bit-by-bit oracle: random, single-bit,
/// all-ones and zero words.
#[test]
fn column_bytes_transpose_the_eight_words() {
    if !kernels_run() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0xb175);
    let mut cases: Vec<[u128; 8]> = (0..64)
        .map(|_| std::array::from_fn(|_| rng.gen()))
        .collect();
    cases.extend((0..128).map(|bit| std::array::from_fn(|b| 1u128 << ((bit + 17 * b) % 128))));
    cases.push([u128::MAX; 8]);
    cases.push([0; 8]);
    cases.push(std::array::from_fn(|b| if b == 7 { u128::MAX } else { 0 }));
    for words in cases {
        let mut expected = [0u8; 128];
        for (x, byte) in expected.iter_mut().enumerate() {
            for (b, word) in words.iter().enumerate() {
                *byte |= (((word >> x) & 1) as u8) << b;
            }
        }
        // SAFETY: `kernels_run` holds, so the host has the kernels' features.
        let actual = unsafe { column_bytes(&words) };
        assert_eq!(actual, expected, "{words:x?}");
    }
}

/// `column_bytes8` inside a function with the kernels' target features.
#[cfg_attr(
    all(target_arch = "aarch64", target_endian = "little"),
    target_feature(enable = "aes")
)]
#[cfg_attr(
    target_arch = "x86_64",
    target_feature(enable = "pclmulqdq,avx512f,avx512bw,avx512vbmi,gfni")
)]
unsafe fn column_bytes(words: &[u128; 8]) -> [u8; 128] {
    column_bytes8(words)
}
